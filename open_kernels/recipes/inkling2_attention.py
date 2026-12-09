"""Buffer layout for the Inkling relative-attention stream."""
from __future__ import annotations

import os

import numpy as np

from recipes.gptoss_pack import bf16_bits, bf16_value
from recipes.inkling2_block import TN

TQ, TK, HD, RD, STRIP = 16, 32, 128, 16, 64
KV_HEADS, GROUP, EXTENT = 8, 3, 1024
HEADS = KV_HEADS * GROUP
# K/V cache format of the image being built: "bf16", or int8 / signed-nibble codes with one BF16 scale per 32
# dims: "q8" (K and V at 8 bits), "k4v8", "k8v4", "k4v4". Decode and verify rows only; relative_attention.cc
# documents the records.
KV_FORMATS = {"bf16": (0, 0), "q8": (8, 8), "k4v8": (4, 8), "k8v4": (8, 4), "k4v4": (4, 4)}
KV_FORMAT = os.environ.get("INKLING2_KV_FORMAT", "bf16")
if KV_FORMAT not in KV_FORMATS:
    raise ValueError("INKLING2_KV_FORMAT must be one of " + ", ".join(KV_FORMATS))
KV_KEY_BITS, KV_VALUE_BITS = KV_FORMATS[KV_FORMAT]
DECODE_ROWS, KV_SCALE_BLOCKS, KV_FRAME = 8, 4, 1280


def quantized_kv_bytes(key_bits, value_bits, bias=True):
    """Codes, their scales and the row bias of a chunk record, padded to whole activation frames."""
    used = TK * HD * (key_bits + value_bits) // 8 + 2 * KV_SCALE_BLOCKS * TK * 2
    used += 4 * DECODE_ROWS * GROUP * TK if bias else 0
    return -(-used // KV_FRAME) * KV_FRAME


def static_kv_chunks(key_bits, value_bits):
    """Chunks of the static tier: the most that keep a column's K/V transfer within the largest BF16 one."""
    return 512 if quantized_kv_bytes(key_bits, value_bits, False) * 512 <= 128 * 20480 else 256


if KV_KEY_BITS:
    # Header, int16 Q for two row tiles and the row scales take 2,208 B. The record keeps the BF16 size: the
    # worker's loop over the further query frames fails the aie.objectfifo check with fewer than two trips.
    QUERY_BYTES = 128 + 4 * (HD + RD) * TQ
    assert 128 + 2 * 16 * 32 * 2 + 4 * DECODE_ROWS <= QUERY_BYTES
    # 12,800 B for q8, 10,240 with one side at 4 bits, 7,680 for k4v4 (20,480 for BF16).
    KV_BYTES = quantized_kv_bytes(KV_KEY_BITS, KV_VALUE_BITS)
    # A static record is a chunk whose keys all lie past the relative extent of every query row in a full
    # attention visit: its bias is zero, so the record ends after the scales (8,960, 7,680 or 5,120 B). The
    # static tier walks 256 or 512 of them in one launch.
    KV_STATIC_BYTES = quantized_kv_bytes(KV_KEY_BITS, KV_VALUE_BITS, False)
    KV_STATIC_CHUNKS = static_kv_chunks(KV_KEY_BITS, KV_VALUE_BITS)
    # A lined stream (one decode row): the row's bias for a core's head rides in its query record 64 bytes after the row
    # scales start, 32 FP32 a chunk, and the chunk records are read up to their scales (relative_attention.cc).
    LINE_AT = 128 + 2 * 16 * 32 * 2 + 64
    LINE_CHUNKS = (QUERY_BYTES - LINE_AT) // (4 * TK)
    # A gated stream (a lined one that goes on to the output projection, designs/inkling2/gated_output.h): the row's
    # gate factors for the head are the record's last 512 bytes, 16 BF16 for each eight, so it has fewer lines.
    GATE_AT = QUERY_BYTES - HD // 8 * 16 * 2
    GATED_CHUNKS = (GATE_AT - LINE_AT) // (4 * TK)
else:
    QUERY_BYTES = 128 + 4 * (HD + RD) * TQ
    KV_BYTES = 4 * (TK * HD + RD * STRIP)
    KV_STATIC_BYTES = KV_STATIC_CHUNKS = 0
    GATED_CHUNKS = 0
    LINE_AT = LINE_CHUNKS = 0
OUT_FLOATS = TQ * (HD + 2)
SHARED_ROWS, SHARED_FRAME_FLOATS = 4, 4 * TN
SHARED_FRAMES = (OUT_FLOATS + SHARED_FRAME_FLOATS - 1) // SHARED_FRAME_FLOATS


def shared_weight_bytes(iq4):
    return TN * (18 if iq4 else 34)


def shared_query_frames(iq4):
    width = shared_weight_bytes(iq4)
    return (QUERY_BYTES + width - 1) // width


def pack_shared_queries(queries, iq4):
    width = shared_weight_bytes(iq4) * shared_query_frames(iq4)
    out = np.zeros((KV_HEADS, SHARED_ROWS, width), np.uint8)
    out[:, :GROUP, :QUERY_BYTES] = queries.reshape(KV_HEADS, GROUP, QUERY_BYTES)
    return out


def unpack_shared_attention(values):
    records = values.reshape(KV_HEADS, SHARED_FRAMES, SHARED_ROWS, SHARED_FRAME_FLOATS)
    records = records[:, :, :GROUP].transpose(0, 2, 1, 3)
    return records.reshape(HEADS, -1)[:, :OUT_FLOATS]


def split_bf16(x):
    hi = bf16_bits(x)
    return hi, bf16_bits(x - bf16_value(hi))


def pack_queries(q, relative, sinks, query_start, key_start, key_end, window, include_sink):
    rows = q.shape[0]
    if not 1 <= rows <= TQ or q.shape != (rows, HEADS, HD):
        raise ValueError("invalid Inkling query shape")
    if relative.shape != (rows, HEADS, RD) or sinks.shape != (rows, HEADS):
        raise ValueError("invalid Inkling relative query or sink shape")
    packed = np.zeros((HEADS, QUERY_BYTES), np.uint8)
    header = packed[:, :64].view("<i4")
    header[:, :5] = (query_start, key_start, key_end, window, include_sink)
    packed[:, 64:128].view("<f4")[:, :rows] = sinks.T
    x = np.zeros((HEADS, HD + RD, TQ), dtype=np.float32)
    x[:, :HD, :rows] = q.transpose(1, 2, 0) * np.float32(1 / np.sqrt(HD))
    x[:, HD:, :rows] = relative.transpose(1, 2, 0)
    hi, lo = split_bf16(x)
    record = packed[:, 128:].view("<u2").reshape(HEADS, 2, HD + RD, TQ)
    record[:, 0] = hi
    record[:, 1] = lo
    return packed


def pack_keys_values(keys, values, table, query_start, key_start, chunks):
    rows = keys.shape[0]
    if keys.shape != (rows, KV_HEADS, HD) or values.shape != keys.shape or rows > chunks * TK:
        raise ValueError("invalid Inkling KV shapes")
    if keys.dtype != np.uint16 or values.dtype != np.uint16 or table.shape != (EXTENT, RD):
        raise ValueError("expected BF16 KV and a full relative table")
    packed = np.zeros((KV_HEADS, chunks, KV_BYTES // 2), dtype="<u2")
    table_hi, table_lo = split_bf16(table)
    matrix_words = TK * HD
    for chunk, row in enumerate(range(0, rows, TK)):
        count = min(rows - row, TK)
        for offset, x in ((0, keys), (matrix_words, values)):
            matrix = packed[:, chunk, offset:offset + matrix_words].reshape(KV_HEADS, TK, HD)
            matrix[:, :count] = x[row:row + count].transpose(1, 0, 2)
        first = query_start - (key_start + row + TK - 1)
        lo, hi = max(0, first), min(EXTENT, first + TK + TQ - 1)
        if lo < hi:
            strip = packed[:, chunk, 2 * matrix_words:].reshape(KV_HEADS, 2, RD, STRIP)
            strip[:, 0, :, lo - first:hi - first] = table_hi[lo:hi].T
            strip[:, 1, :, lo - first:hi - first] = table_lo[lo:hi].T
    return packed
