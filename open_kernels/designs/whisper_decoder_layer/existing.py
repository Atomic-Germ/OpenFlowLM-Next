"""Replay the existing eight-column Whisper kernels with their host boundaries."""
from pathlib import Path
import time

import numpy as np
from ml_dtypes import bfloat16
from scipy.special import erfc

from geometry import (BAND_ROWS, CROSS_BLOCKS, CROSS_HEADER, CROSS_KV, FFN, GROUPS, HEAD_DIM, HEADS, KV_BLOCK,
                      PROJECTIONS, SELF_BLOCKS, SELF_HEADER, SELF_KV, WEIGHT_OFFSETS, WEIGHT_WORDS, WIDTH,
                      projection_bands)
from npu_host import COMPLETED, Stream


class ExistingLayer:
    def __init__(self, npu, path: Path, packed, ops):
        self.ops = ops
        proj = npu.kernel_set("existing-projection", path / "decoder")
        attn = npu.kernel_set("existing-attention", path / "decoder_attention")
        variants = {step: Stream(proj, step, proj.dir / f"insts_{step}.bin")
                    for step in ("qkv", "linear", "ffn")}
        self.projections = {}
        for stage, (_, _, _, rows) in PROJECTIONS.items():
            if stage == "reduce":
                continue
            variant = "qkv" if stage == "qkv" else "ffn" if rows == FFN else "linear"
            chunks = []
            for col, count in enumerate(projection_bands(stage)):
                offset = WEIGHT_OFFSETS[stage, col] + WEIGHT_WORDS
                chunks.append(packed[offset:offset + count * GROUPS * WEIGHT_WORDS])
            weights = np.concatenate(chunks)
            bo = npu.buf(f"existing-{stage}", weights.nbytes)
            bo.write(weights)
            self.projections[stage] = (variants[variant], bo, rows)

        self.packets = np.zeros((8, 16 + WIDTH // 2), dtype=np.int32)
        self.x = npu.buf("existing-proj-activation", self.packets.nbytes)
        self.y = npu.buf("existing-proj-output", FFN * 4)
        self.attentions = {}
        for name, n, file in (("self", SELF_BLOCKS, "insts_self.bin"), ("cross", CROSS_BLOCKS, "insts.bin")):
            stream = Stream(attn, name, attn.dir / file)
            cache = npu.buf(f"existing-{name}-cache", HEADS * n * KV_BLOCK * 2)
            self.attentions[name] = (stream, cache, n)
        self.q = npu.buf("existing-attention-query", HEADS * 80 * 4)
        self.o = npu.buf("existing-attention-output", HEADS * (HEAD_DIM + CROSS_BLOCKS * 32) * 4)

    @staticmethod
    def run(stream, *buffers):
        run = stream.start(*(x.bo for x in buffers))
        if run.wait(15000) != COMPLETED:
            raise RuntimeError(f"existing {stream.name} failed to complete")

    def set_cache(self, cache):
        self.self_cache = cache[SELF_KV:CROSS_HEADER].copy().reshape(HEADS, SELF_BLOCKS, 2, 32, HEAD_DIM)
        self.cross_cache = cache[CROSS_KV:]
        self.rows = int(cache[SELF_HEADER:SELF_HEADER + 4].view(np.int32)[0])
        self.attentions["cross"][1].write(self.cross_cache)

    def linear(self, step, x):
        stream, weights, rows = self.projections[step]
        _, bias, norm, _ = self.ops[step]
        if norm is not None:
            gamma, beta = norm
            centered = x - np.mean(x, dtype=np.float32)
            variance = np.mean(centered * centered, dtype=np.float32)
            x = centered / np.sqrt(variance + np.float32(1e-5)) * gamma + beta
        bands, remainder = divmod(rows // BAND_ROWS, len(self.packets))
        self.packets[:, 0] = bands
        self.packets[:remainder, 0] += 1
        data = self.packets[:, 16:].view(bfloat16)
        if step == "down":
            data[:] = np.repeat(x.reshape(4, WIDTH).astype(bfloat16), 2, axis=0)
        else:
            data[:] = x.astype(bfloat16)
        self.x.write(self.packets)
        self.run(stream, weights, self.x, self.y)
        return self.y.read(np.float32, count=rows) + bias

    def attention(self, step, projected):
        stream, cache, blocks = self.attentions[step]
        rows = self.rows if step == "self" else 1500
        query = np.zeros((HEADS, 80), dtype=np.float32)
        query[:, :HEAD_DIM] = projected[:WIDTH].reshape(HEADS, HEAD_DIM)
        query[:, HEAD_DIM:HEAD_DIM + 2] = rows, blocks
        if step == "self":
            block, row = divmod(rows - 1, 32)
            self.self_cache[:, block, :, row] = projected[WIDTH:].reshape(2, HEADS, HEAD_DIM).transpose(1, 0, 2)
            cache.write(self.self_cache)
        self.q.write(query)
        self.run(stream, self.q, cache, self.o)
        return self.o.read(np.float32).reshape(HEADS, -1)[:, :HEAD_DIM].reshape(WIDTH)

    def execute(self, x):
        start = time.perf_counter_ns()
        a = self.attention("self", self.linear("qkv", x))
        x = x + self.linear("self_out", a)
        a = self.attention("cross", self.linear("cross_q", x))
        x = x + self.linear("cross_out", a)
        up = self.linear("up", x)
        up = (0.5 * up * erfc(-up / np.float32(np.sqrt(2)))).astype(np.float32)
        parts = self.linear("down", up).reshape(4, WIDTH)
        y = x + (((parts[0] + parts[1]) + parts[2]) + parts[3] + self.ops["reduce"][1])
        return (time.perf_counter_ns() - start) / 1e6, y
