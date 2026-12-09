"""Check numerical parity and measure one Whisper decoder layer on the NPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from ml_dtypes import bfloat16
from scipy.special import erfc

from geometry import (AFTER_CROSS, AFTER_SELF, ARENA, ATTENTION_COLUMNS, BAND_ROWS, CACHE, CROSS,
                      CROSS_BLOCKS, CROSS_HEADER, CROSS_KV, CROSS_Q, DOWN, FFN, GROUPS, HEAD_DIM,
                      HEADS, KV_BLOCK, PROJECTION_COLUMNS, PROJECTIONS, Q4K_STAGES, QKV, RESULT, SELF, SELF_BLOCKS,
                      SELF_HEADER, SELF_KV, STAGES, UP, WEIGHT_WORDS, WEIGHTS, WIDTH, projection_bands,
                      weight_groups, weight_layout)
from q4k_pack import CHANNELS, SUPERBLOCK, tile_q4k

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from npu_host import COMPLETED, Npu, Stream  # noqa: E402
from existing import ExistingLayer  # noqa: E402


def round_bf16(value):
    return value.astype(bfloat16).astype(np.float32)


def quantized_projection(tensor):
    rows, width = int(tensor.shape[1]), int(tensor.shape[0])
    if tensor.tensor_type.name == "Q8_0":
        raw = tensor.data.reshape(rows, width // 32, 34)
        scales = raw[:, :, :2].copy().view("<f2")[:, :, 0].astype(np.float32)
        codes = raw[:, :, 2:].view(np.int8).reshape(rows, width)
    else:
        f32 = dequantize(tensor.data, tensor.tensor_type).reshape(rows, width // 32, 32)
        scales = round_bf16(np.max(np.abs(f32), axis=2) / np.float32(127))
        divisor = np.where(scales > 0, scales, 1)
        scaled = f32 * (np.float32(1) / divisor[:, :, None])
        # Match std::lround, including halves.
        codes = np.clip(np.copysign(np.floor(np.abs(scaled).astype(np.float64) + 0.5), scaled),
                        -127, 127).astype(np.int8).reshape(rows, width)
    return codes, scales


def pool(codes, scales):
    n, k = codes.shape
    groups = n // BAND_ROWS, k // 256, 4
    scale_plane = scales.reshape(n // BAND_ROWS, 4, 32, k // 256, 8)
    scale_plane = scale_plane.transpose(0, 3, 1, 4, 2).copy().view(np.int32).reshape(*groups, 256)
    code_plane = codes.reshape(n // BAND_ROWS, 4, 2, 16, k // 256, 256)
    code_plane = code_plane.transpose(0, 4, 1, 2, 5, 3).copy().view(np.int32).reshape(*groups, 2048)
    return np.concatenate((scale_plane, code_plane), axis=-1).reshape(-1)


def load_layer(model, layer=0, *, native_q4k=False, columns=PROJECTION_COLUMNS):
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    prefix = f"dec.blocks.{layer}."

    def values(name):
        t = tensors[name]
        return dequantize(t.data, t.tensor_type).astype(np.float32)

    def norm(name):
        return tuple(values(prefix + name + suffix).reshape(WIDTH) for suffix in (".weight", ".bias"))

    def weights(*names):
        return [tensors[prefix + name + ".weight"] for name in names]

    def bias(name):
        return values(prefix + name + ".bias").reshape(-1)

    operations = {
        "qkv": (weights("self_attn.q", "self_attn.k", "self_attn.v"),
                np.concatenate((bias("self_attn.q"), np.zeros(WIDTH, np.float32), bias("self_attn.v"))),
                norm("norm_self"), 1),
        "self_out": (weights("self_attn.out"), bias("self_attn.out"), None, 2),
        "cross_q": (weights("cross_attn.q"), bias("cross_attn.q"), norm("norm_cross"), 1),
        "cross_out": (weights("cross_attn.out"), bias("cross_attn.out"), None, 2),
        "up": (weights("ffn.fc1"), bias("ffn.fc1"), norm("norm_ffn"), 5),
        "down": (weights("ffn.fc2"), np.zeros(FFN, np.float32), None, 0),
        "reduce": (None, bias("ffn.fc2"), None, 10),
    }
    offsets, words = weight_layout(native_q4k, columns)
    packed = np.zeros(words, dtype=np.int32)
    independent = {}
    for name, (matrix, b, norm_params, flags) in operations.items():
        use_q4k = native_q4k and name in Q4K_STAGES
        if use_q4k:
            if any(t.tensor_type != GGMLQuantizationType.Q4_K for t in matrix):
                raise ValueError(f"{prefix}{name}: expected native Q4_K projections")
            raw = np.concatenate([t.data.reshape(t.shape[1], t.shape[0] // CHANNELS, SUPERBLOCK)
                                  for t in matrix])
            if name == "down":
                raw = raw.reshape(WIDTH, 4, WIDTH // CHANNELS, SUPERBLOCK).transpose(
                    1, 0, 2, 3).reshape(FFN, WIDTH // CHANNELS, SUPERBLOCK)
            independent[name] = dequantize(raw.reshape(len(raw), -1), GGMLQuantizationType.Q4_K).astype(np.float64)
            flags |= 16
        elif matrix is not None:
            codes, scales = (np.concatenate(a) for a in zip(*(quantized_projection(t) for t in matrix)))
            if name == "down":
                codes = codes.reshape(WIDTH, 4, WIDTH).transpose(1, 0, 2).reshape(FFN, WIDTH)
                scales = scales.reshape(WIDTH, 4, WIDTH // 32).transpose(1, 0, 2).reshape(FFN, WIDTH // 32)
            independent[name] = (codes.reshape(len(codes), WIDTH // 32, 32) *
                                 round_bf16(scales)[:, :, None]).reshape(-1, WIDTH).astype(np.float64)
        first = 0
        for col, bands in enumerate(projection_bands(name, columns)):
            if not bands:
                continue
            rows = bands * BAND_ROWS
            offset = offsets[name, col]
            packet = packed[offset:offset + WEIGHT_WORDS]
            packet[:5] = (bands, weight_groups(name, native_q4k), flags, first, 3 if name == "reduce" else 0)
            if norm_params is not None:
                packet[16:16 + 2 * WIDTH].view(np.float32)[:] = np.concatenate(norm_params)
            packet[16 + 2 * WIDTH:16 + 2 * WIDTH + rows].view(np.float32)[:] = b[first:first + rows]
            if matrix is not None:
                if use_q4k:
                    data = tile_q4k(raw[first:first + rows]).view(np.int32).reshape(-1)
                else:
                    data = pool(codes[first:first + rows], scales[first:first + rows])
                packed[offset + WEIGHT_WORDS:offset + WEIGHT_WORDS + len(data)] = data
            first += rows

    ids = np.resize(np.array([50258, 50259, 50360, 50365, 1726, 2293, 11, 8752, 3511, 2789,
                              13, 50499, 50545, 663, 311, 4074, 293, 38756]), 448)
    token = tensors["dec.token_embd.weight"]
    embedded = round_bf16(dequantize(token.data[ids], token.tensor_type).reshape(-1, WIDTH))
    hidden = embedded + values("dec.pos_emb.weight").reshape(-1, WIDTH)
    return packed, operations, independent, hidden


def normalized(x, params):
    if params is None:
        return x
    w, b = params
    d = x - x.mean(axis=-1, keepdims=True)
    return d / np.sqrt(np.mean(d * d, axis=-1, keepdims=True) + 1e-5) * w + b


def narrowed(x, *, fp32_input=False):
    blocks = (x.astype(np.float32) if fp32_input else round_bf16(x)).reshape(*x.shape[:-1], WIDTH // 32, 32)
    _, power = np.frexp(np.max(np.abs(blocks), axis=-1, keepdims=True))
    shift = np.minimum(15 - power, 126)
    q = np.rint(np.ldexp(blocks.astype(np.float64), shift))
    if fp32_input:
        q = q.clip(-32768, 32767)
    return np.ldexp(q, -shift).reshape(x.shape)


def projections(x, name, ops, matrix, *, fp32_input=False):
    _, bias, norm, _ = ops[name]
    return narrowed(normalized(x, norm), fp32_input=fp32_input) @ matrix[name].T + bias


def attend(q, k, v):
    dot = np.einsum("hd,htd->ht", q.reshape(HEADS, HEAD_DIM), k.astype(np.float64)) * 0.125
    probability = np.exp(dot - dot.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    return np.einsum("ht,htd->hd", probability, v.astype(np.float64)).reshape(WIDTH)


def case(position, hidden, inputs, ops, matrix, cross):
    k, v = inputs[:position + 1, 1:].transpose(1, 2, 0, 3)
    qkv = inputs[position].reshape(3 * WIDTH)
    self_weights = (k.astype(bfloat16), v.astype(bfloat16))
    cross_weights = (cross[0].astype(bfloat16), cross[1].astype(bfloat16))
    self_out = attend(qkv[:WIDTH], *self_weights)
    after_self = hidden[position] + projections(self_out, "self_out", ops, matrix)
    cross_q = projections(after_self, "cross_q", ops, matrix)
    cross_out = attend(cross_q, *cross_weights)
    after_cross = after_self + projections(cross_out, "cross_out", ops, matrix)
    up = projections(after_cross, "up", ops, matrix)
    up = 0.5 * up * erfc(-up / np.sqrt(2))
    down = np.concatenate([narrowed(x) @ w.T for x, w in
                           zip(up.reshape(4, WIDTH), matrix["down"].reshape(4, WIDTH, WIDTH))])
    result = after_cross + down.reshape(4, WIDTH).sum(axis=0) + ops["reduce"][1]

    def pack(cache, rows, blocks, is_self, start, offset):
        cache_data[start:start + 8].view(np.int32)[:3] = (rows, blocks, is_self)
        # The device appends the current self-attention row for this step.
        staged_rows = rows - int(is_self)
        values = np.zeros((2, HEADS, blocks * 32, HEAD_DIM), dtype=bfloat16)
        values[:, :, :staged_rows] = np.stack(cache)[:, :, :staged_rows]
        packed = values.reshape(2, HEADS, blocks, 32, HEAD_DIM).transpose(1, 2, 0, 3, 4).reshape(-1)
        cache_data[offset:offset + len(packed)] = packed

    cache_data = np.zeros(CACHE, dtype=bfloat16)
    pack(self_weights, position + 1, SELF_BLOCKS, True, SELF_HEADER, SELF_KV)
    pack(cross_weights, 1500, CROSS_BLOCKS, False, CROSS_HEADER, CROSS_KV)
    arena = np.zeros(ARENA, dtype=np.float32)
    arena[:WIDTH] = hidden[position]
    expected = {QKV: qkv, SELF: self_out, AFTER_SELF: after_self, CROSS_Q: cross_q,
                CROSS: cross_out, AFTER_CROSS: after_cross, UP: up, DOWN: down, RESULT: result}
    return cache_data, arena, expected


def execute(streams, args, readback=None):
    start = time.perf_counter_ns()
    for index, stream in enumerate(streams):
        run = stream.start(*args)
        if run.wait(15000) != COMPLETED:
            raise RuntimeError(f"{stream.name} failed to complete")
        if readback is not None and index + 1 < len(streams):
            stage = stream.name
            if stage in PROJECTIONS:
                _, _, output, count = PROJECTIONS[stage]
            else:
                output, count = (SELF if stage == "self" else CROSS), WIDTH
            offset = output * 4
            readback.write(readback.read(np.float32, offset=offset, count=count), offset=offset)
    return (time.perf_counter_ns() - start) / 1e6


def compare(args):
    packed, ops, matrices, hidden = load_layer(args.gguf)
    qkv = projections(hidden.astype(np.float64), "qkv", ops, matrices).reshape(-1, 3, HEADS, HEAD_DIM)
    cross = np.memmap(args.cross_kv, dtype="<f4", mode="r", shape=(1500, 4, 2, HEADS, HEAD_DIM))
    cross = cross[:, 0].transpose(1, 2, 0, 3)

    npu = Npu()
    shared = npu.kernel_set("shared", args.kernels / "shared")
    full = Stream(shared, "layer", shared.dir / "insts.bin")
    routes = {"shared_fused": [full]}
    if args.compare:
        projection = npu.kernel_set("projection", args.kernels / "separate-qkv")
        attention = npu.kernel_set("attention", args.kernels / "separate-self")
        single = [Stream(shared, s, args.kernels / f"shared-{s}/insts.bin") for s in STAGES]
        multi = [Stream(projection if s in PROJECTIONS else attention, s,
                        args.kernels / f"separate-{s}/insts.bin") for s in STAGES]
        routes = {"separate": multi, "shared_staged_synced": single, "shared_staged": single, **routes}
    existing = ExistingLayer(npu, args.existing, packed, ops) if args.existing else None
    w = npu.buf("weights", WEIGHTS * 4)
    kv = npu.buf("cache", CACHE * 2)
    workspaces = {route: npu.buf(f"{route}-workspace", ARENA * 4) for route in routes}
    w.write(packed)
    report = {"kernel_sha256": hashlib.sha256((shared.dir / "final.xclbin").read_bytes()).hexdigest(),
              "geometry": {"projection_columns": 4, "attention_columns": ATTENTION_COLUMNS}, "positions": {}}
    for pos in args.positions:
        cache, arena, expected = case(pos, hidden.astype(np.float64), qkv, ops, matrices, cross)
        kv.write(cache)
        for workspace in workspaces.values():
            workspace.write(arena)
        errors = {}
        first = None
        original_first = None
        original_error = None
        names = list(routes)
        if existing:
            existing.set_cache(cache)
            names.insert(0, "existing")
        durations = {route: [] for route in names}
        for index in range(args.rounds + 1):
            order = names if index % 2 == 0 else list(reversed(names))
            for route in order:
                if route == "existing":
                    existing.execute(arena[:WIDTH])
                    elapsed, got = existing.execute(arena[:WIDTH])
                    if index:
                        durations[route].append(elapsed)
                    if original_first is None:
                        original_first = got
                        original_error = float(np.linalg.norm(got - expected[RESULT]) /
                                               np.linalg.norm(expected[RESULT]))
                        assert np.isfinite(got).all() and original_error < 0.003, original_error
                    else:
                        np.testing.assert_array_equal(got, original_first, err_msg=f"existing, position {pos + 1}")
                    continue
                workspace = workspaces[route]
                bos = (w.bo, kv.bo, workspace.bo)
                # Enter the route's first context before timing it. The
                # separate route still switches four times inside the layer.
                readback = workspace if route == "shared_staged_synced" else None
                execute(routes[route], bos, readback)
                elapsed = execute(routes[route], bos, readback)
                if index:
                    durations[route].append(elapsed)
                got = workspace.read(np.float32)
                if first is None:
                    first = got
                    for offset, want in expected.items():
                        actual = got[offset:offset + len(want)]
                        assert np.isfinite(actual).all()
                        errors[offset] = float(np.linalg.norm(actual - want) / np.linalg.norm(want))
                    print(pos + 1, "relative L2 by output offset", errors, flush=True)
                    assert max(errors.values()) < 0.003, errors
                else:
                    np.testing.assert_array_equal(got, first, err_msg=f"{route}, position {pos + 1}")
            print(pos + 1, index, {route: round(values[-1], 3) for route, values in durations.items() if values},
                  flush=True)
        report["positions"][pos + 1] = {"relative_l2": errors,
                                       "millis": {key: statistics.median(value) for key, value in durations.items()},
                                       "trials": durations}
        result = report["positions"][pos + 1]
        if args.compare:
            result["separate_over_shared_staged"] = statistics.median(
                x / y for x, y in zip(durations["separate"], durations["shared_staged"], strict=True))
            result["shared_synced_over_staged"] = statistics.median(
                x / y for x, y in zip(durations["shared_staged_synced"], durations["shared_staged"], strict=True))
            result["shared_staged_over_fused"] = statistics.median(
                x / y for x, y in zip(durations["shared_staged"], durations["shared_fused"], strict=True))
        if existing:
            result["existing_relative_l2"] = original_error
            result["existing_over_shared_fused"] = statistics.median(
                x / y for x, y in zip(durations["existing"], durations["shared_fused"], strict=True))
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True, type=Path)
    p.add_argument("--cross-kv", required=True, type=Path)
    p.add_argument("--kernels", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 31, 32, 447])
    p.add_argument("--compare", action="store_true")
    p.add_argument("--existing", type=Path, help="also replay an existing v2 attention and projections export")
    args = p.parse_args()
    if args.rounds < 1 or any(not 0 <= pos < SELF_BLOCKS * 32 for pos in args.positions):
        p.error("use at least one round and zero-based decoder positions from 0 to 447")
    compare(args)
