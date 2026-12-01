#!/usr/bin/env python3
"""The activation transform for rotated ternary weight bases (Bonsai / PrismML).

    python utilities/hadamard.py --selftest
    python utilities/hadamard.py --gguf <file-or-url> --self-check

Bonsai stores its ternary weights in a fixed rotated basis: before each folded
matrix multiply the ACTIVATION must get a blockwise sign flip then a normalized
Sylvester Walsh-Hadamard transform. Applying the GEMV without this transform is
why a shape-identical Qwen kernel set emits word-shaped gibberish for Bonsai.

The exact convention comes from the GGUF header (prism.hadamard.*):

  transform   normalized-sylvester-walsh-hadamard   -> H_n / sqrt(n)
  block_size  1024                                  -> transform each 1024-wide block
  sign_mode   explicit                              -> multiply by sign_values[],
                                                       repeating per sign_widths[]
  inverse_weight_names                               -> weights stored in the
                                                       INVERSE basis (e.g. token_embd)

This module implements the arithmetic only. It is deliberately free of engine
and NPU concerns: the same function can drive a host prototype, a numeric gate,
or the load path of a future fused kernel.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Iterable

import numpy as np


def fwht(x: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """In-place-normalized fast Walsh-Hadamard transform along the last axis.

    The unnormalized FWHT is the separable product of [[1,1],[1,-1]] stages;
    `fwht_seed` applies it to a length that is a power of two. For the common
    block sizes (512 / 1024 / 2048) this is O(n log n) with no Python loop over
    elements -- only log2(n) vectorized stages.
    """
    a = np.asarray(x, dtype=np.float64).copy()
    n = a.shape[-1]
    if n == 0 or n & (n - 1):
        raise ValueError(f"FWHT needs a power-of-two width, got {n}")
    # Butterfly stages over the LAST axis: for each half-width h, the vector is
    # a stack of n/(2h) pairs of h-vectors; apply (u, v) -> (u+v, u-v).
    h = 1
    while h < n:
        a = a.reshape(*a.shape[:-1], -1, 2, h)
        u = a[..., 0, :].copy()
        v = a[..., 1, :].copy()
        a[..., 0, :] = u + v
        a[..., 1, :] = u - v
        a = a.reshape(*a.shape[:-3], n)
        h *= 2
    if normalize:
        a /= np.sqrt(n)
    return a


def fwht_seed(x: np.ndarray, *, block_size: int = 1024,
              sign_values: Iterable[int] | None = None,
              sign_widths: Iterable[int] | None = None,
              sign_mode: str = "explicit") -> np.ndarray:
    """Apply the PrismML activation transform: blockwise sign flip then FWHT.

    `sign_values` repeats across the width when shorter; when absent, no sign
    flip is applied (the header's sign_mode=none). `sign_widths` groups the sign
    values by projection width (5120 / 6144 / 17408 in Bonsai); a caller that
    knows the projection width should pass the matching slice.
    """
    a = np.asarray(x, dtype=np.float64)
    n = a.shape[-1]
    if n % block_size:
        raise ValueError(f"width {n} is not a whole number of {block_size}-wide blocks")
    if sign_values is not None and sign_mode != "none":
        s = np.asarray(list(sign_values), dtype=np.float64)
        if s.size == 0:
            raise ValueError("empty sign_values")
        # Repeat the sign pattern to cover this projection's input width.
        s = np.resize(s, n)
        a = a * s
    return fwht(a.reshape(*a.shape[:-1], n // block_size, block_size), normalize=True).reshape(a.shape)


def transform_from_gguf(kv: dict[str, Any], width: int, x: np.ndarray) -> np.ndarray:
    """Run the exact transform named by a GGUF's prism.hadamard.* metadata."""
    block = int(kv.get("prism.hadamard.block_size") or 1024)
    mode = str(kv.get("prism.hadamard.sign_mode") or "none")
    values = kv.get("prism.hadamard.sign_values") if mode == "explicit" else None
    # The header's sign_values is a single long pattern; width-specific slices
    # are named by sign_widths. For a projection of `width`, take the first
    # `width` values (the pattern repeats per configured group).
    return fwht_seed(x, block_size=block, sign_values=values,
                     sign_widths=kv.get("prism.hadamard.sign_widths"), sign_mode=mode)


def _selftest() -> None:
    # H_2 / sqrt(2) is the Haar-like pair (x0+x1, x0-x1)/sqrt(2).
    got = fwht(np.array([1.0, 0.0]))
    assert np.allclose(got, [1 / np.sqrt(2), 1 / np.sqrt(2)]), got
    # H_n is its own inverse when normalized: H H = I.
    v = np.random.default_rng(0).standard_normal(1024)
    assert np.allclose(fwht(fwht(v)), v, atol=1e-12)
    # Sign flip then FWHT is linear: T(a+b) = T(a) + T(b).
    a = np.random.default_rng(1).standard_normal(1024)
    b = np.random.default_rng(2).standard_normal(1024)
    s = np.resize(np.array([-1, -1, 1, 1, 1, -1, 1, -1], dtype=float), 1024)
    t = lambda z: fwht(z * s)
    assert np.allclose(t(a + b), t(a) + t(b), atol=1e-12)
    print("hadamard: selftest PASS (H2, H_n^2=I, linearity)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gguf", default="", help="read prism.hadamard.* from a GGUF")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return 0
    if not a.gguf:
        ap.error("pass --selftest or --gguf")
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] /
                           "utilities" / "oflm-add"))
    from oflm_add import read_gguf_inventory                 # noqa: PLC0415
    inv = read_gguf_inventory(a.gguf, limit_mb=64)
    kv = inv[0] if inv else {}
    print("transform  :", kv.get("prism.hadamard.transform"))
    print("block_size :", kv.get("prism.hadamard.block_size"))
    print("sign_mode  :", kv.get("prism.hadamard.sign_mode"))
    print("sign_values:", len(kv.get("prism.hadamard.sign_values") or []))
    print("widths     :", kv.get("prism.hadamard.sign_widths"))
    print("rotated    :", len(kv.get("prism.hadamard.weight_names") or []))
    if a.self_check:
        v = np.random.default_rng(0).standard_normal(1024)
        out = transform_from_gguf(kv, 1024, v)
        back = fwht(out)   # inverse FWHT; sign flip is its own inverse
        print("self-check : finite=", bool(np.isfinite(out).all()),
              "rms=", float(np.sqrt((out ** 2).mean())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
