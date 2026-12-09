r"""Harness fixture and check for the wide expert stream (wide_expert.py).

    python make_test_wide.py make    --build <build dir> --out <dir> [--k 2304] [--q8] [--repeat 8]
    run_kernel <dir>/run.cfg
    python make_test_wide.py compare --out <dir>

make: random weight frames in the pool's layout for 8 slots (24 bands of K tiles, as make_test_bfp.py writes them),
and random activations for 128 rows a slot as four parts of 32 rows, each a run of bfp16 A tiles (a K 1,152 part
holds its 36 tiles twice). compare: the drained sums against the product of the operands as the core holds them
and against the unrounded product.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "gemm_bfp16"))
from gguf_pool import IQ4_NL_VALUES  # noqa: E402
import pack  # noqa: E402
from make_test_bfp import bf16_bits, bf16_value, converted  # noqa: E402

N, TN, TK, SLOTS, CORES, ROWS, PART_TILES = 2304, 96, 32, 8, 4, 32, 72
BANDS = N // TN


def make(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    tiles_k, m = a.k // TK, CORES * ROWS
    shape = (SLOTS, BANDS, tiles_k)
    scales = rng.uniform(0.002, 0.04, shape + (TN,)).astype(np.float32)
    scales *= np.exp2(rng.integers(-3, 4, shape + (TN,))).astype(np.float32)
    scales[rng.random(scales.shape) < 0.05] *= -1
    scales[rng.random(scales.shape) < 0.01] = 0
    bits = bf16_bits(scales)
    if a.q8:
        values = rng.integers(-127, 128, shape + (TN, TK)).astype(np.int8)
        body = values.reshape(shape + (TN // 8, 8, TK // 8, 8)).transpose(0, 1, 2, 3, 5, 6, 4).reshape(shape + (-1,)).view(np.uint8)
        header = np.zeros(shape + (2 * TN,), np.uint16)
        header[..., :TN] = bits
    else:
        codes = rng.integers(0, 16, shape + (TN, TK)).astype(np.uint8)
        values = IQ4_NL_VALUES.astype(np.int8)[codes]
        nib = codes.reshape(shape + (TN // 8, 8, TK // 8, 8)).transpose(0, 1, 2, 3, 5, 6, 4).reshape(shape + (-1, 2))
        body = (nib[..., 0] | (nib[..., 1] << 4)).astype(np.uint8)
        header = bits
    frame = np.concatenate([header.view(np.uint8).reshape(shape + (-1,)), body.reshape(shape + (-1,))], axis=-1)
    frame.tofile(out / "w.bin")                               # [slot][band][k tile][frame]
    x = (rng.standard_normal((SLOTS, m, a.k)) * rng.uniform(0.2, 3.0, (SLOTS, m, 1))).astype(np.float32)
    x[:, m - 5:] = 0                                          # padding rows
    parts = []
    for s in range(SLOTS):
        for c in range(CORES):
            tiles = pack.pack_a(x[s, c * ROWS:(c + 1) * ROWS], ROWS, TK)
            parts.append(np.tile(tiles, PART_TILES // tiles_k))
    activations = np.concatenate(parts)
    activations.tofile(out / "x.bin")
    np.save(out / "bits.npy", bits)
    np.save(out / "values.npy", values)
    np.save(out / "x.npy", x)
    build = Path(a.build).resolve()
    y_bytes = SLOTS * m * N * 4
    lines = ["device", f"xclbin G {build / 'final.xclbin'}", f"kernelx k G {build / 'insts.bin'}",
             f"buf w {frame.size} w.bin", f"buf x {activations.size} x.bin", f"buf y {y_bytes}"]
    lines += ["run k w x y"] * a.repeat + [f"dump y y.bin {y_bytes}"]
    (out / "run.cfg").write_text("\n".join(lines) + "\n")
    (out / "meta.json").write_text(json.dumps({"k": a.k, "q8": a.q8}))
    print(f"wrote {out / 'run.cfg'} ({activations.size} activation bytes, {frame.size} weight bytes)")


def compare(a):
    out = Path(a.out)
    meta = json.loads((out / "meta.json").read_text())
    k, m = meta["k"], CORES * ROWS
    bits, values, x = np.load(out / "bits.npy"), np.load(out / "values.npy"), np.load(out / "x.npy")
    # Drained [slot][band][core]; a C tile is 8 x 8 blocks, block (z, j) at (z * 12 + j) * 64, row-major.
    y = np.fromfile(out / "y.bin", np.float32).reshape(SLOTS, BANDS, CORES, ROWS // 8, TN // 8, 8, 8)
    y = y.transpose(0, 1, 2, 3, 5, 4, 6).reshape(SLOTS, BANDS, m, TN)
    w_core = converted(bits, values).transpose(0, 1, 3, 2, 4).reshape(SLOTS, BANDS, TN, k)
    w_true = (values.astype(np.float64) * bf16_value(bits).astype(np.float64)[..., None])
    w_true = w_true.transpose(0, 1, 3, 2, 4).reshape(SLOTS, BANDS, TN, k)
    blocks = pack.encode_blocks(x.reshape(SLOTS, m, k // 8, 8))
    x_core = (blocks[..., 1:].view(np.int8).astype(np.float64) * np.exp2(blocks[..., :1].astype(np.float64) - 133)).reshape(SLOTS, m, k)
    core = np.einsum("smk,sbnk->sbmn", x_core, w_core)
    true = np.einsum("smk,sbnk->sbmn", x.astype(np.float64), w_true)

    def rel(u, v):
        return float(np.linalg.norm(u - v) / np.linalg.norm(v))
    worst = max(rel(y[s, b], core[s, b]) for s in range(SLOTS) for b in range(BANDS))
    print(f"kernel vs the operands as the core holds them: rel_fro {rel(y, core):.3e} (worst band {worst:.3e})")
    print(f"kernel vs unrounded weights and activations:   rel_fro {rel(y, true):.3e}")
    print(f"finite {bool(np.isfinite(y).all())}; padding rows zero {bool((y[:, :, m - 5:] == 0).all())}")
    ok = np.isfinite(y).all() and worst < 1e-4 and rel(y, true) < 3e-2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--build", required=True)
    mk.add_argument("--out", required=True)
    mk.add_argument("--k", type=int, default=2304)
    mk.add_argument("--q8", action="store_true")
    mk.add_argument("--repeat", type=int, default=8)
    cp = sub.add_parser("compare")
    cp.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.exit(make(args) if args.command == "make" else compare(args))
