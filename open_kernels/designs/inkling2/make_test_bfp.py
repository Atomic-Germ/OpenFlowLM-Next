r"""Harness fixture and check for the bfp16 grouped expert stream (compact_decode.py with INKLING2_COMPACT_BFP=1).

    python make_test_bfp.py make    --build <build dir> --out <dir> [--k 2304] [--rows 64] [--q8] [--repeat 8]
    run_kernel <dir>/run.cfg
    python make_test_bfp.py compare --out <dir>

make: random weight frames in the pool's layout (96 outputs x 32 inputs: BF16 scales, then 8 x 8 input-major code
blocks; some scales negative or zero) for 8 slots, 4 core stripes and their bands, and random activations as bfp16
A tiles. compare: the drained sums against (a) the product of the operands as the core holds them (the converted
weights, the decoded activations: the kernel's arithmetic but for fp32 sum order) and (b) the product of the
unrounded weights and activations (what the route costs).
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

N, TN, TK, SLOTS, CORE_ROWS = 2304, 96, 32, 8, 4


def bf16_bits(x):
    """float32 -> BF16 bits, round to nearest even."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def converted(bits, values):
    """The core's bfp16 weights. bits [..., 96] BF16 scales, values [..., 96, 32] codes' values (output, input)."""
    sign = np.where(bits & 0x8000, -1, 1).astype(np.int64)
    magnitude = (bits & 0x7FFF).astype(np.int64)
    factor = np.where(magnitude == 0, 0, sign * ((magnitude & 0x7F) + 128))
    product = values.astype(np.int64) * factor[..., None]
    # round half to even of product / 256
    q = (product + 128) >> 8
    tie = (product & 0xFF) == 128
    q = np.where(tie & (q & 1 == 1), q - 1, q)
    exponent = (magnitude >> 7) + 7
    return q.astype(np.float64) * np.exp2((exponent - 133).astype(np.float64))[..., None]


def make(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    tiles_k, bands, m = a.k // TK, N // TN // CORE_ROWS, a.rows
    shape = (SLOTS, CORE_ROWS, bands, tiles_k)
    scales = rng.uniform(0.002, 0.04, shape + (TN,)).astype(np.float32)
    scales *= np.exp2(rng.integers(-3, 4, shape + (TN,))).astype(np.float32)
    scales[rng.random(scales.shape) < 0.05] *= -1
    scales[rng.random(scales.shape) < 0.01] = 0
    bits = bf16_bits(scales)
    if a.q8:
        values = rng.integers(-127, 128, shape + (TN, TK)).astype(np.int8)
    else:
        codes = rng.integers(0, 16, shape + (TN, TK)).astype(np.uint8)
        values = IQ4_NL_VALUES.astype(np.int8)[codes]
    # Code blocks: for each group of 8 outputs, for each 8 inputs: 64 values, input-major.
    blocks = values.reshape(shape + (TN // 8, 8, TK // 8, 8)).transpose(0, 1, 2, 3, 4, 6, 7, 5)  # col, octet, k, n
    if a.q8:
        body = blocks.reshape(shape + (TN * TK,)).view(np.uint8)
        header = np.zeros(shape + (2 * TN,), np.uint16)      # split scale: high then low
        header[..., :TN] = bits
    else:
        nib = codes.reshape(shape + (TN // 8, 8, TK // 8, 8)).transpose(0, 1, 2, 3, 4, 6, 7, 5).reshape(shape + (-1, 2))
        body = (nib[..., 0] | (nib[..., 1] << 4)).astype(np.uint8)
        header = bits
    frame = np.concatenate([header.view(np.uint8).reshape(shape + (-1,)), body.reshape(shape + (-1,))], axis=-1)
    frame.tofile(out / "w.bin")                               # [slot][stripe][band][k tile][frame]
    x = (rng.standard_normal((SLOTS, m, a.k)) * rng.uniform(0.2, 3.0, (SLOTS, m, 1))).astype(np.float32)
    x[:, m - 5:] = 0                                          # padding rows
    np.concatenate([pack.pack_a(x[s], m, TK) for s in range(SLOTS)]).tofile(out / "x.bin")
    np.save(out / "bits.npy", bits)
    np.save(out / "values.npy", values)
    np.save(out / "x.npy", x)
    build = Path(a.build).resolve()
    y_bytes = SLOTS * m * N * 4
    lines = ["device", f"xclbin G {build / 'final.xclbin'}", f"kernelx k G {build / 'insts.bin'}",
             f"buf w {frame.size} w.bin", f"buf x {SLOTS * m * a.k // 8 * 9} x.bin", f"buf y {y_bytes}"]
    lines += ["run k w x y"] * a.repeat + [f"dump y y.bin {y_bytes}"]
    (out / "run.cfg").write_text("\n".join(lines) + "\n")
    (out / "meta.json").write_text(json.dumps({"k": a.k, "rows": m, "q8": a.q8}))
    print(f"wrote {out / 'run.cfg'}")


def compare(a):
    out = Path(a.out)
    meta = json.loads((out / "meta.json").read_text())
    k, m = meta["k"], meta["rows"]
    tiles_k, bands = k // TK, N // TN // CORE_ROWS
    bits, values, x = np.load(out / "bits.npy"), np.load(out / "values.npy"), np.load(out / "x.npy")
    # The drain order is [slot][band][stripe]; a C tile is 8 x 8 blocks, block (z, j) at (z * 12 + j) * 64, row-major.
    y = np.fromfile(out / "y.bin", np.float32).reshape(SLOTS, bands, CORE_ROWS, m // 8, TN // 8, 8, 8)
    y = y.transpose(0, 2, 1, 3, 5, 4, 6).reshape(SLOTS, CORE_ROWS, bands, m, TN)
    w_core = converted(bits, values)                                  # [slot][stripe][band][k tile][96][32]
    w_core = w_core.transpose(0, 1, 2, 4, 3, 5).reshape(SLOTS, CORE_ROWS, bands, TN, k)
    w_true = (values.astype(np.float64) * bf16_value(bits).astype(np.float64)[..., None])
    w_true = w_true.transpose(0, 1, 2, 4, 3, 5).reshape(SLOTS, CORE_ROWS, bands, TN, k)
    blocks = pack.encode_blocks(x.reshape(SLOTS, m, k // 8, 8))
    x_core = blocks[..., 1:].view(np.int8).astype(np.float64) * np.exp2(blocks[..., :1].astype(np.float64) - 133)
    x_core = x_core.reshape(SLOTS, m, k)
    core = np.einsum("smk,srbnk->srbmn", x_core, w_core)
    true = np.einsum("smk,srbnk->srbmn", x.astype(np.float64), w_true)
    def rel(u, v):
        return float(np.linalg.norm(u - v) / np.linalg.norm(v))
    kernel, route = rel(y, core), rel(y, true)
    worst = max(rel(y[s, r, b], core[s, r, b]) for s in range(SLOTS) for r in range(CORE_ROWS) for b in range(bands))
    print(f"kernel vs the operands as the core holds them: rel_fro {kernel:.3e} (worst tile {worst:.3e})")
    print(f"kernel vs unrounded weights and activations:   rel_fro {route:.3e}")
    print(f"finite {bool(np.isfinite(y).all())}; padding rows zero {bool((y[:, :, :, m - 5:] == 0).all())}")
    ok = np.isfinite(y).all() and worst < 1e-4 and route < 3e-2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--build", required=True)
    mk.add_argument("--out", required=True)
    mk.add_argument("--k", type=int, default=2304)
    mk.add_argument("--rows", type=int, default=64)
    mk.add_argument("--q8", action="store_true")
    mk.add_argument("--repeat", type=int, default=8)
    cp = sub.add_parser("compare")
    cp.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.exit(make(args) if args.command == "make" else compare(args))
