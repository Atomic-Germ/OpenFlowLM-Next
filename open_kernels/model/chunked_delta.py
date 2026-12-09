"""The gated delta rule in chunked (WY / UT) form: the arithmetic an NPU port of block_host.cpp's
per-token phase 2 would run, checked against the per-token recurrence (2026-12-07).

    python open_kernels/model/chunked_delta.py [--tokens 4096] [--chunk 64]
"""
from __future__ import annotations

import argparse

import numpy as np


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).view(np.float32)


def per_token(q, k, v, dec, beta, S):
    """deltanet_block's order: S = dec S; S += beta k (v - S^T k)^T; o = S^T q. S is [dk, dv]."""
    o = np.zeros_like(v, dtype=np.float64)
    S = S.astype(np.float64).copy()
    for t in range(q.shape[0]):
        S *= dec[t]
        S += np.outer(k[t], beta[t] * (v[t] - S.T @ k[t]))
        o[t] = S.T @ q[t]
    return o, S


def chunked(q, k, v, dec, beta, S, chunk=64, mm=lambda a, b: a @ b):
    """Per chunk of n tokens, with G the in-chunk cumulative log decay and D[i, j] = exp(G_i - G_j), i >= j:
    T = (I + tril(beta k k^T * D, -1))^-1 diag(beta); W = T (k e^G); U = T v - W S;
    o = (q e^G) S + tril(q k^T * D) U; S = e^G_n S + (k e^(G_n - G))^T U.
    Only the three S products chain across chunks; the rest is per chunk and can run ahead."""
    T, o = q.shape[0], np.zeros(v.shape, np.float32)
    S = S.astype(np.float32).copy()
    g = np.log(dec.astype(np.float64))
    for c0 in range(0, T, chunk):
        sl = slice(c0, min(T, c0 + chunk))
        n = sl.stop - sl.start
        Q, K, V, b = q[sl], k[sl], v[sl], beta[sl]
        G = np.cumsum(g[sl])
        D = np.tril(np.exp(G[:, None] - G[None, :]))
        A = -np.tril(b[:, None] * mm(K, K.T) * D, -1)
        Tm = np.eye(n)
        for i in range(1, n):                       # forward substitution: the 64 x 64 triangular solve
            Tm[i, :i] = A[i, :i] @ Tm[:i, :i]
        Tb = Tm * b[None, :]
        eG = np.exp(G)[:, None]
        W = mm(Tb, (K * eG).astype(np.float32))
        U = mm(Tb, V) - mm(W, S)
        o[sl] = mm((Q * eG).astype(np.float32), S) + mm(np.tril(mm(Q, K.T) * D), U)
        S = np.exp(G[-1]) * S + mm((K * np.exp(G[-1] - G)[:, None]).astype(np.float32).T, U)
    return o, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    T, d = a.tokens, 128
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    q = unit(rng.standard_normal((T, d))).astype(np.float32)
    k = unit(rng.standard_normal((T, d))).astype(np.float32)
    v = rng.standard_normal((T, d)).astype(np.float32)
    dec = np.exp(-rng.uniform(0.0, 0.5, T)).astype(np.float32)
    dec[::7] = 0.999
    beta = (1 / (1 + np.exp(-rng.standard_normal(T)))).astype(np.float32)
    S0 = (0.1 * rng.standard_normal((d, d))).astype(np.float32)
    o_ref, S_ref = per_token(q, k, v, dec, beta, S0)
    for name, mm in (("fp32", lambda x, y: x.astype(np.float32) @ y.astype(np.float32)),
                     ("bf16 operands, fp32 sums", lambda x, y: bf16(x) @ bf16(y))):
        o, S = chunked(q, k, v, dec, beta, S0, a.chunk, mm)
        eo = np.abs(o - o_ref).max() / np.abs(o_ref).max()
        es = np.abs(S - S_ref).max() / np.abs(S_ref).max()
        print(f"{name:26s} T={T} chunk={a.chunk}: o maxrel {eo:.2e}, S maxrel {es:.2e}")


if __name__ == "__main__":
    main()
