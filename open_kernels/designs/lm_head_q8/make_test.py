r"""Test vectors for lm_head_q8 from OFLM's captured lm_head pool
($OPEN_KERNELS_CAPS/m0d/000127.bo, or LMHEAD_POOL=<file>; verified byte-exact
against our builder in pools.rs).

    python make_test.py [--bands B] [--x random|ones|onehot:K|act:FILE]

Writes w_<tag>.bin (first B bands of pool-order q8 chunks), x_<tag>.bin,
ref_<tag>.bin (f32, fp64 reference from the same bytes), run_<tag>.cfg (paths
relative to this directory).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import fixture_paths as FX  # noqa: E402
sys.path.insert(0, str(HERE.parent.parent))
from gguf_pool import (CH_Q8 as CH_GGUF, dequant_pool_lmhead as gg_dequant,  # noqa: E402
                       pack_q8_pool_lmhead as gg_pack, random_q8_0_blocks as gg_random)  # noqa: E402
CH = 8704
K = 2048
BAND_ROWS = 128
N_ALL = 248320


def per_band(k: int) -> int:
    """Pool chunks per 128-row band at hidden width K: 4 row quarters per
    256-wide k-tile (lm_head_q8.py's PER_BAND)."""
    return 4 * (k // 256)


def dequant_chunks(b: np.ndarray) -> np.ndarray:
    """(n, 8704) pool chunks -> f32 (n, 32 rows, 256 k)  (q4nx.rs dequant_q8_rows)."""
    n = b.shape[0]
    d = b[:, :512].copy().view(bfloat16).astype(np.float32).reshape(n, 8, 32)      # [kb, r]
    codes = b[:, 512:].copy().view(np.int8).reshape(n, 2, 256, 16)                 # [rb, k, r16]
    w = codes.transpose(0, 1, 3, 2).reshape(n, 32, 256).astype(np.float32)          # [row, k]
    dd = np.repeat(d.transpose(0, 2, 1), 32, axis=2)                                # [row, k]
    return w * dd


def reference(w_bytes: np.ndarray, x: np.ndarray, n: int, batch: int = 2048,
              per_band: int = 32) -> np.ndarray:
    nch = len(w_bytes) // CH
    chunks = w_bytes[: nch * CH].reshape(nch, CH)
    y = np.zeros(n, np.float64)
    xf = x.astype(np.float64)
    c = np.arange(nch)
    band, ci = np.divmod(c, per_band)
    rows0 = BAND_ROWS * band + 32 * (ci % 4)
    cols0 = 256 * (ci // 4)
    for lo in range(0, nch, batch):
        hi = min(lo + batch, nch)
        w = dequant_chunks(chunks[lo:hi]).astype(np.float64)                        # (b, 32, 256)
        xs = xf[cols0[lo:hi, None] + np.arange(256)[None, :]]                       # (b, 256)
        part = np.einsum("brk,bk->br", w, xs)                                       # (b, 32)
        rows = rows0[lo:hi, None] + np.arange(32)[None, :]
        np.add.at(y, rows, part)
    return y.astype(np.float32)


def q4nx_pack_synthetic(n: int, k: int) -> np.ndarray:
    """Synthetic Q8_0 blocks in the q4nx supertile layout: bf16 scales at
    [0:512), int8 codes 16-lane interleaved at [512:8704) (lm_head_q8.h)."""
    rng = np.random.default_rng(0)
    blocks = gg_random(n, k, rng)
    dm = blocks[..., 0:2].copy().view(np.float16).astype(np.float32).reshape(n, k // 32)
    v = blocks[..., 2:].copy().view(np.int8).reshape(n, k)
    d16 = dm.astype(bfloat16).view(np.uint16)
    nch = n * k // (32 * 256)
    ncol = k // 256
    file_chunks = np.empty((nch, CH), np.uint8)
    for f in range(nch):
        r0, c0 = 32 * (f // ncol), 256 * (f % ncol)
        b = np.empty(CH, np.uint8)
        b[0:512] = d16[r0:r0 + 32, c0 // 32:c0 // 32 + 8].T.reshape(-1).view(np.uint8)
        q = v[r0:r0 + 32, c0:c0 + 256].reshape(2, 16, 256).transpose(0, 2, 1).reshape(-1)
        b[512:] = q.view(np.uint8)
        file_chunks[f] = b
    out = np.empty((nch, CH), np.uint8)
    for p in range(nch):
        s_, r_ = divmod(p, 32)
        out[p] = file_chunks[(4 * s_ + r_ % 4) * 8 + r_ // 4]
    return out.reshape(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", type=int, default=None, help="first B bands only (default: all 1940)")
    ap.add_argument("--x", default="random")
    ap.add_argument("--source", default="captured", choices=["captured", "gguf", "synthetic"],
                    help="gguf: synthetic Q8_0 blocks -> f32-scale supertile chunks "
                         "(build with LMHEAD_SCALES_F32=1; CH=9216). synthetic: the same "
                         "Q8_0 blocks in the q4nx supertile layout (bf16 scales, CH=8704)")
    ap.add_argument("--k", type=int, default=None,
                    help="hidden width K (default: LMHEAD_K env or 2048). The captured "
                         "pool is K=2048 only; other widths need --source synthetic|gguf")
    ap.add_argument("--tag", default="",
                    help="output/build tag override (default: derived from bands/source). "
                         "Gates that validate several K values must name each build")
    a = ap.parse_args()
    k = a.k or int(os.environ.get("LMHEAD_K", K))
    if k % 256:
        sys.exit(f"make_test: K={k} is not a whole number of 256-wide k-tiles")
    if a.source == "captured" and k != K:
        sys.exit(f"make_test: the captured pool is K={K}; K={k} needs --source synthetic|gguf")
    pb = per_band(k)
    bands = a.bands or N_ALL // BAND_ROWS
    n = bands * BAND_ROWS
    ch = CH_GGUF if a.source == "gguf" else CH
    nbytes = bands * pb * ch
    tag = a.tag or ("full" if not a.bands else f"b{bands}")
    if a.source == "gguf":
        if not a.tag:
            tag += "_gguf"
        w = gg_pack(gg_random(n, k, np.random.default_rng(0)))[:nbytes]
    elif a.source == "synthetic":
        if not a.tag:
            tag += "_syn"
        w = q4nx_pack_synthetic(n, k)[:nbytes]
    else:
        pool = Path(os.environ["LMHEAD_POOL"]) if os.environ.get("LMHEAD_POOL") else FX.caps("m0d/000127.bo")
        with pool.open("rb") as f:
            w = np.frombuffer(f.read(nbytes), np.uint8)
    assert len(w) == nbytes

    if a.x == "ones":
        x = np.ones(k, np.float32).astype(bfloat16)
    elif a.x.startswith("onehot"):
        x = np.zeros(k, np.float32)
        x[int(a.x.split(":")[1])] = 1.0
        x = x.astype(bfloat16)
    elif a.x.startswith("act:"):
        x = np.fromfile(a.x[4:], np.uint16)[:k].view(bfloat16)
    else:
        x = np.random.default_rng(0).standard_normal(k).astype(np.float32).astype(bfloat16)

    if a.source == "gguf":
        ref = (gg_dequant(w, n, k, bfloat16) @ x.astype(np.float32)).astype(np.float32)
    else:
        ref = reference(w, x, n, per_band=pb)
    (HERE / f"w_{tag}.bin").write_bytes(w.tobytes())
    (HERE / f"x_{tag}.bin").write_bytes(x.tobytes())
    (HERE / f"ref_{tag}.bin").write_bytes(ref.tobytes())
    d = "."
    cfg = "\n".join([
        "device",
        f"xclbin G {d}/build_{tag}/final.xclbin",
        f"kernelx k G {d}/build_{tag}/insts.bin",
        f"buf w {nbytes} {d}/w_{tag}.bin",
        f"buf x {x.nbytes} {d}/x_{tag}.bin",
        f"buf y {ref.nbytes}",
        "run k w x y",
        "run k w x y",
        "run k w x y",
        f"dump y {d}/y_{tag}.bin {ref.nbytes}",
        "",
    ])
    (HERE / f"run_{tag}.cfg").write_text(cfg, newline="\n")
    print(f"{tag}: N={n} bands={bands} w={nbytes} B ref absmax={np.abs(ref).max():.4g} ref[:4]={ref[:4]}")
    print(f"build: LMHEAD_N={n} LMHEAD_K={k} python build_design.py designs/lm_head_q8/lm_head_q8.py designs/lm_head_q8/build_{tag}")
    print(f"run:   open-qwen-npu npu designs/lm_head_q8/run_{tag}.cfg ; python compare.py {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
