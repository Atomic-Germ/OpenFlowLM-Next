r"""kvbfp: the 8-bit KV cache of Gemma 4 E-series global layers (G4E_KVBFP), and its NumPy reference.

Each cached value is an int8 mantissa times a power of two shared by its whole row: one exponent for a
token's K row of a kv head, one for its V row (`quant`: the largest bf16 exponent of the row, the bf16
value divided by 2^(E - 133), round to nearest even, the exponent bumped if a value would not fit int8).

The decode writer emits one RECORD per token and kv head (`record`):

    [K mantissas int8[HD] | Ek Ev 0 0 0 0 0 0 | V mantissas int8[HD] | 0 x 8]      2 * HD + 16 bytes

and the cache keeps 8 tokens as one BLOCK of the same bytes, re-tiled so the scorer's 8x8 operands are
contiguous (`block`): region r (K, V) of the block holds HD / 8 + 1 chunks of 64 bytes, chunk c holding
8 bytes of each of the 8 tokens in order. So token i's record bytes [r * (HD + 8) + 8 c, + 8) sit at
block offset r * 8 * (HD + 8) + 64 c + 8 i: a DMA pattern of 8-byte pieces, for the writer's drain and the
prefill writers alike. Block b of kv head h sits at cache offset (b * KVH + h) * 8 * RECORD.

The scorer (attn_kvbfp.h) multiplies q (bfp16, 8 dims a block) by K with the native bfp16 8x8x8 mmul,
K's row exponent being every block exponent of its B operand row. For P.V the shared exponent would run
along keys, so V's row exponent is folded into P instead: P' = p * 2^(Ev - 133), converted to bfp16,
against V's mantissas as integers (block exponent 133). `attend` is that arithmetic in float64.
"""
from __future__ import annotations

import numpy as np

E0 = 133          # a block exponent of 133 makes a bfp16 value its integer mantissa
BLOCK = 8         # tokens a cache block


def record_bytes(hd: int) -> int:
    return 2 * hd + 16


def block_bytes(hd: int) -> int:
    return BLOCK * record_bytes(hd)


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    """float -> bf16 bits (round to nearest even), as int64"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.int64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _mantissas(b: np.ndarray, E: np.ndarray) -> np.ndarray:
    e = (b >> 7) & 0xFF
    sig = np.where(e > 0, (b & 0x7F) | 0x80, 0)
    shift = np.minimum(E - e + 1, 9)
    q = sig >> shift
    rem = sig & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) == 1))).astype(np.int64)
    return np.where(b & 0x8000, -q, q)


def quant_bits(b: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """bf16 bits [..., n] -> (int8 mantissas [..., n], int64 exponents [..., n / block]); designs/bfp_cvt's rule"""
    b = b.reshape(b.shape[:-1] + (b.shape[-1] // block, block)).astype(np.int64)
    E = ((b >> 7) & 0xFF).max(axis=-1, keepdims=True)
    q = _mantissas(b, E)
    over = ((q > 127) | (q < -128)).any(axis=-1, keepdims=True)
    E = E + over
    q = np.where(over, _mantissas(b, E), q)
    return np.clip(q, -128, 127).astype(np.int8).reshape(q.shape[:-2] + (-1,)), E[..., 0]


def quant(x: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    return quant_bits(_bf16_bits(x), block)


def dequant(m: np.ndarray, E: np.ndarray, block: int) -> np.ndarray:
    s = np.exp2(E.astype(np.float64) - E0)
    return (m.astype(np.float64).reshape(m.shape[:-1] + (-1, block)) * s[..., None]).reshape(m.shape)


def record(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """k, v [T, HD] (values, or bf16 bits as uint16) -> uint8 [T, record_bytes]"""
    T, hd = k.shape
    bits = (lambda a: a.astype(np.int64)) if k.dtype == np.uint16 else _bf16_bits
    km, ke = quant_bits(bits(k), hd)
    vm, ve = quant_bits(bits(v), hd)
    out = np.zeros((T, record_bytes(hd)), np.uint8)
    out[:, :hd] = km.view(np.uint8)
    out[:, hd] = ke[:, 0]
    out[:, hd + 1] = ve[:, 0]
    out[:, hd + 8:2 * hd + 8] = vm.view(np.uint8)
    return out


def _tile_index(hd: int) -> np.ndarray:
    """block byte offset of record byte j of token i: [8, record_bytes]"""
    j = np.arange(record_bytes(hd))
    r, w = j // (hd + 8), j % (hd + 8)
    i = np.arange(BLOCK)[:, None]
    return r * BLOCK * (hd + 8) + (w // 8) * 64 + i * 8 + w % 8


def block(recs: np.ndarray) -> np.ndarray:
    """records [8, R] -> one cache block [8 * R]"""
    hd = (recs.shape[1] - 16) // 2
    out = np.zeros(block_bytes(hd), np.uint8)
    out[_tile_index(hd)] = recs
    return out


def unblock(blk: np.ndarray, hd: int) -> np.ndarray:
    return blk[_tile_index(hd)]


def cache(recs: np.ndarray) -> np.ndarray:
    """records [T, R] of one kv head -> its blocks, the last padded with zero records"""
    T, R = recs.shape
    pad = (-T) % BLOCK
    r = np.concatenate([recs, np.zeros((pad, R), np.uint8)]) if pad else recs
    return np.concatenate([block(r[i:i + BLOCK]) for i in range(0, len(r), BLOCK)])


def kv(recs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """records [T, R] -> (K, V) float64 [T, HD], the values the scorer sees"""
    hd = (recs.shape[1] - 16) // 2
    k = dequant(recs[:, :hd].view(np.int8), recs[:, hd:hd + 1], hd)
    v = dequant(recs[:, hd + 8:2 * hd + 8].view(np.int8), recs[:, hd + 1:hd + 2], hd)
    return k, v


def attend(q: np.ndarray, recs: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """The scorer's arithmetic for one kv head: q [H, HD] (bf16 values) -> out [H, HD], over every record.
    Exact up to float32 rounding of the scores, p and the online rescale, which the kernel does block by block."""
    T, R = recs.shape
    hd = (R - 16) // 2
    K, _ = kv(recs)
    qm, qe = quant(q, 8)
    s = (dequant(qm, qe, 8) @ K.T) * scale
    p = np.exp(s - s.max(axis=1, keepdims=True))
    l = p.sum(axis=1, keepdims=True)
    pf = p * np.exp2(recs[:, hd + 1].astype(np.float64) - E0)[None, :]
    pad = (-T) % BLOCK
    pm, pe = quant(np.pad(pf, ((0, 0), (0, pad))), 8)
    vm = recs[:, hd + 8:2 * hd + 8].view(np.int8).astype(np.float64)
    return (dequant(pm, pe, 8)[:, :T] @ vm) / l


def attend_exact(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float = 1.0) -> np.ndarray:
    s = (q.astype(np.float64) @ k.astype(np.float64).T) * scale
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p @ v.astype(np.float64)) / p.sum(axis=1, keepdims=True)
