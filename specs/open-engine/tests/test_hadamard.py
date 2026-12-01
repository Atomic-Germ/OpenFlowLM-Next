# Traces: OPEN-FAMILY-BONSAI (ternary rotated basis)
"""The activation transform is the ONLY arithmetic difference from Qwen.

Bonsai stores ternary weights in a rotated basis: w_rot = FWHT(w) (up to the
sign pattern). The engine's q4_1 GEMV computes y = x' @ w_rot. With the
matching activation transform x' = FWHT(x), orthogonality of the normalized
Hadamard matrix gives:

    FWHT(x) @ FWHT(w) = x @ (FWHT^T FWHT) @ w = x @ w

so the rotated GEMV reproduces the unrotated matmul exactly. Without the
transform it computes FWHT(x) @ w_rot, which is word-shaped but meaningless.
This test proves that arithmetic fact -- no engine or model weights needed.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("_hadamard", ROOT / "utilities" / "hadamard.py")
assert SPEC is not None and SPEC.loader is not None
H = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = H
SPEC.loader.exec_module(H)


def test_normalized_hadamard_is_orthogonal():
    for n in (2, 64, 1024):
        m = np.stack([H.fwht(np.eye(n)[i]) for i in range(n)], axis=1)
        assert np.allclose(m.T @ m, np.eye(n), atol=1e-12), n


def test_rotated_gemv_equals_unrotated_matmul():
    """The single fact the engine relies on: T(x) @ T(w) == x @ w."""
    rng = np.random.default_rng(0)
    n, groups = 1024, 4
    w = rng.standard_normal((n, groups)).astype(np.float64)
    x = rng.standard_normal((1, n)).astype(np.float64)
    # The rotation is along the INPUT dimension (axis 0 of w, the last of x).
    w_rot = H.fwht(w.T).T                # weights stored in the rotated basis
    x_t = H.fwht(x)                      # activation transform before the GEMV
    got = x_t @ w_rot
    want = x @ w
    assert np.allclose(got, want, atol=1e-12)
    # Without the transform the result is unrelated -> the observed gibberish.
    wrong = x @ w_rot
    assert not np.allclose(wrong, want, atol=1e-2)


def test_blockwise_with_sign_flip_is_self_inverse():
    """sign-flip then FWHT, applied twice, recovers the input up to scale."""
    v = np.random.default_rng(1).standard_normal(1024)
    signs = np.resize(np.array([-1, -1, 1, 1, 1, -1, 1, -1], dtype=float), 1024)
    t = H.fwht_seed(v, sign_values=signs)
    back = H.fwht(t) * signs
    assert np.allclose(back, v, atol=1e-12)


def test_non_power_of_two_is_refused():
    with pytest.raises(ValueError, match="power-of-two"):
        H.fwht(np.zeros(1000))
