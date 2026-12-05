"""Test vectors for router: y = softmax(xm @ W) then top-k with renormalised weights.

    python make_test.py --E 256 --topk 8

Synthetic by default: W bf16[HID][E] and xm bf16[HID] are random, so a router at
ANY expert count / top-k is validated without a captured blob. The fp64 reference
matches router.h's softmax + top-k (RNE, bf16 hi/lo splits). Paths in run.cfg are
relative to this directory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent

HID = 2048


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=256, help="expert count (router.h ROUTER_E)")
    ap.add_argument("--topk", type=int, default=8, help="routed slots (router.h ROUTER_TOPK)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    E, topk = a.E, a.topk
    rng = np.random.default_rng(a.seed)
    W = rng.standard_normal((HID, E)).astype(np.float32).astype(bfloat16)
    xm = (rng.standard_normal(HID) * 0.5).astype(np.float32).astype(bfloat16)

    lg = xm.astype(np.float64) @ W.astype(np.float64)
    p = np.exp(lg - lg.max())
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:topk]
    w = p[top] / p[top].sum()

    # One 4 KB output element: p[E] | idx[topk] | w[topk] | pad (router.h layout).
    ref = np.zeros(1024, np.float32)
    ref[:E] = p
    ref[E:E + topk] = top.astype(np.int32).view(np.float32)
    ref[E + topk:E + 2 * topk] = w

    (HERE / "xm.bin").write_bytes(xm.tobytes())
    (HERE / "w.bin").write_bytes(W.tobytes())
    (HERE / "ref_out.bin").write_bytes(ref.tobytes())
    cfg = "\n".join([
        "device",
        "xclbin G build/final.xclbin",
        "kernelx k G build/insts.bin",
        f"buf xm {xm.nbytes} xm.bin",
        f"buf w {W.nbytes} w.bin",
        "buf out 4096",
        "run k xm w out",
        "run k xm w out",
        "dump out y_out.bin 4096",
        "",
    ])
    (HERE / "run.cfg").write_text(cfg, newline="\n")
    print(f"E={E} topk={topk} top={top.tolist()} w={np.round(w, 4).tolist()} p.max={p.max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
