"""Recurrent replay of all four decoder layers with cache writes on the device."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from ml_dtypes import bfloat16
from scipy.special import erfc

from check import execute, load_layer, narrowed, projections
from geometry import (AFTER_CROSS, AFTER_SELF, ARENA, ATTENTION_COLUMNS, CROSS, CROSS_BLOCKS,
                      CROSS_HEADER, CROSS_KV, CROSS_Q, CROSS_Q8_KV, CROSS_Q8_RECORDS, DOWN, HEAD_DIM,
                      HEAD_ROWS, HEAD_RESIDENT_NORM_WORDS, HEADS, KV_BLOCK, PROJECTION_COLUMNS, QKV, RESULT, SELF, SELF_BLOCKS, SELF_HEADER,
                      SELF_KV, UP, WIDE_COLUMNS, WIDTH,
                      cache_words, cross_records, weight_layout)
from npu_host import Npu, Stream

LAYERS = 4
ROWS_PER_BLOCK = 32
ENCODER_ROWS = 1500


def attention(query, keys, values, *, causal):
    dot = query @ keys.swapaxes(-1, -2) * 0.125
    if causal:
        future = np.triu_indices(dot.shape[-1], 1)
        dot[:, future[0], future[1]] = -np.inf
    p = np.exp(dot - dot.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    output = p @ values
    return output.transpose(1, 0, 2).reshape(-1, WIDTH)


def gelu(up):
    return 0.5 * up * erfc(-up / np.sqrt(2))


def ffn_down(up, matrix, *, fp32_input=False):
    rows = len(up)
    pieces = up.reshape(rows, 4, WIDTH).transpose(1, 0, 2)
    down = narrowed(pieces, fp32_input=fp32_input) @ matrix["down"].reshape(4, WIDTH, WIDTH).transpose(0, 2, 1)
    return down.transpose(1, 0, 2).reshape(rows, -1)


def peak_relative_l2(actual, expected):
    error = np.linalg.norm(actual - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
    return float(np.max(error))


def reference(hidden, ops, matrix, encoder, *, fp32_input=False):
    def project(x, name):
        return projections(x, name, ops, matrix, fp32_input=fp32_input)

    rows = len(hidden)
    qkv = project(hidden, "qkv")
    q, k, v = qkv.reshape(rows, 3, HEADS, HEAD_DIM).transpose(1, 2, 0, 3)
    k, v = [x.astype(bfloat16).astype(np.float64) for x in (k, v)]
    self_out = attention(q, k, v, causal=True)
    after_self = hidden + project(self_out, "self_out")
    cross_q = project(after_self, "cross_q")
    q = cross_q.reshape(rows, HEADS, HEAD_DIM).transpose(1, 0, 2)
    cross_out = attention(q, *encoder, causal=False)
    after_cross = after_self + project(cross_out, "cross_out")
    up = gelu(project(after_cross, "up"))
    down = ffn_down(up, matrix, fp32_input=fp32_input)
    result = after_cross + down.reshape(rows, 4, WIDTH).sum(axis=1) + ops["reduce"][1]
    return {QKV: qkv, SELF: self_out, AFTER_SELF: after_self, CROSS_Q: cross_q, CROSS: cross_out,
            AFTER_CROSS: after_cross, UP: up, DOWN: down, RESULT: result}


def conditioned_projections(observed, ops, matrix, *, fp32_input=False):
    x = observed(0)
    after_self = observed(AFTER_SELF)
    after_cross = observed(AFTER_CROSS)

    def project(input, name):
        return projections(input, name, ops, matrix, fp32_input=fp32_input)

    want = {
        "qkv": (QKV, project(x, "qkv")),
        "self_out": (AFTER_SELF, x + project(observed(SELF), "self_out")),
        "cross_q": (CROSS_Q, project(after_self, "cross_q")),
        "cross_out": (AFTER_CROSS, after_self + project(observed(CROSS), "cross_out")),
        "up": (UP, gelu(project(after_cross, "up"))),
        "down": (DOWN, ffn_down(observed(UP, WIDTH * 4), matrix, fp32_input=fp32_input)),
        "reduce": (RESULT, after_cross + observed(DOWN, WIDTH * 4).reshape(-1, 4, WIDTH).sum(axis=1) +
                   ops["reduce"][1]),
    }
    return {name: peak_relative_l2(observed(offset, expected.shape[-1]), expected)
            for name, (offset, expected) in want.items()}


def pack_cross_blocks(values):
    heads, blocks, rows, channels = values.shape[1:]
    # K has feature-by-frame tiles for QK, V has frame-by-feature tiles for PV.
    tiles = values.reshape(2, heads, blocks, rows // 8, 8, channels // 8, 8)
    keys = tiles[0].transpose(0, 1, 2, 4, 5, 3).reshape(heads, blocks, -1)
    vals = tiles[1].transpose(0, 1, 4, 2, 3, 5).reshape(heads, blocks, -1)
    return np.concatenate((keys, vals), axis=-1)


def unpack_self_blocks(fields):
    heads, blocks, _, rows, channels = fields.shape
    keys = fields[:, :, 0].reshape(heads, blocks, rows // 8, channels // 8, 8, 8)
    vals = fields[:, :, 1].reshape(heads, blocks, channels // 8, rows // 8, 8, 8)
    keys = keys.transpose(0, 1, 2, 5, 3, 4).reshape(heads, blocks, rows, channels)
    vals = vals.transpose(0, 1, 3, 4, 2, 5).reshape(heads, blocks, rows, channels)
    return np.stack((keys, vals), axis=2)


def stage_cache(captures, q8_cross=False, q8_cross_mmac=False):
    words = cache_words(q8_cross, q8_cross_mmac)
    cache = np.zeros((LAYERS, words), dtype=bfloat16)
    decoded = captures.astype(np.float32) if q8_cross_mmac else captures.copy()
    heads_per_col = HEADS // ATTENTION_COLUMNS
    for layer, cross_kv in enumerate(captures):
        records = CROSS_Q8_RECORDS if q8_cross else CROSS_BLOCKS
        padded_blocks = 2 * records if q8_cross else records
        padded = np.zeros((2, HEADS, padded_blocks * ROWS_PER_BLOCK, HEAD_DIM), dtype=bfloat16)
        padded[:, :, :ENCODER_ROWS] = cross_kv
        tiles = padded.reshape(2, HEADS, padded_blocks, ROWS_PER_BLOCK, HEAD_DIM)
        if q8_cross:
            floats = tiles.astype(np.float32)
            axis = -1 if q8_cross_mmac else (-1, -2)
            scale = np.max(np.abs(floats), axis=axis, keepdims=True) / np.float32(127)
            scale = np.where(scale > 0, scale, 1).astype(bfloat16)
            factor = scale.astype(np.float32)
            quant = np.rint(floats / factor).clip(-127, 127).astype(np.int8)
            actual = (quant.astype(np.float32) * factor).reshape(padded.shape)
            decoded[layer] = actual[:, :, :ENCODER_ROWS]
            if q8_cross_mmac:
                packed = pack_cross_blocks(quant).view(np.uint16).reshape(HEADS, -1).view(bfloat16)
                heads = cache[layer, CROSS_Q8_KV:].reshape(HEADS, (records + 1) * KV_BLOCK)
                scales = scale.transpose(1, 0, 2, 3, 4).reshape(HEADS, -1)
                heads[:, :scales.shape[-1]] = scales
                heads[:, KV_BLOCK:] = packed
            else:
                cache[layer, CROSS_Q8_KV:] = quant.transpose(1, 2, 0, 3, 4).copy().view(
                    np.uint16).reshape(-1).view(bfloat16)
            for col in range(ATTENTION_COLUMNS):
                start = CROSS_HEADER + col * KV_BLOCK
                header = cache[layer, start:start + 32].view(np.int32)
                header[:3] = ENCODER_ROWS, records, 0
                if not q8_cross_mmac:
                    heads = slice(col * heads_per_col, (col + 1) * heads_per_col)
                    packed_scales = scale[:, heads].transpose(1, 0, 2, 3, 4).reshape(-1)
                    cache[layer, start + 32:start + 32 + len(packed_scales)] = packed_scales
        else:
            header = cache[layer, CROSS_HEADER:CROSS_HEADER + 8].view(np.int32)
            header[:3] = ENCODER_ROWS, records, 0
            cache[layer, CROSS_KV:] = tiles.transpose(1, 2, 0, 3, 4).reshape(-1)
    return cache, decoded


def write_position(cache, pos, blocks, words):
    metadata = np.array([pos + 1, blocks, 1], dtype=np.int32)
    for layer in range(LAYERS):
        cache.write(metadata, offset=(layer * words + SELF_HEADER) * 2)


def floor_probe(args, npu, streams, weights, cache_data, hidden, encoder, tail=None):
    probes = [b for b in (1, SELF_BLOCKS) if b <= len(streams)]
    floor = npu.kernel_set("dma-only", args.kernels / "floor-1")
    weight_buffers = {"compute": weights, "dma": weights}
    alternate_tails = {}
    controls = {}
    if args.q8_control:
        controls["q8_compute"] = npu.kernel_set("q8-control", args.q8_control / "layers-1")
        q8_data = np.concatenate([load_layer(args.gguf, layer)[0] for layer in range(LAYERS)])
        weight_buffers["q8_compute"] = npu.buf("q8-control-weights", q8_data.nbytes)
        weight_buffers["q8_compute"].write(q8_data)
    if args.compact_control:
        controls["compact_compute"] = npu.kernel_set("compact-control", args.compact_control / "layers-1")
        weight_buffers["compact_compute"] = weights
        if args.q8_cross_cache:
            controls["compact_dma"] = npu.kernel_set("compact-dma", args.compact_control / "floor-1")
            weight_buffers["compact_dma"] = weights
    if args.narrow_control:
        narrow = np.concatenate([load_layer(args.gguf, layer, native_q4k=args.native_q4k)[0] for layer in range(LAYERS)])
        buf = npu.buf("narrow-control-weights", narrow.nbytes)
        buf.write(narrow)
        for name, directory in (("narrow_compute", "layers-1"), ("narrow_dma", "floor-1")):
            controls[name] = npu.kernel_set(name, args.narrow_control / directory)
            weight_buffers[name] = buf
    if args.body_control:
        for name, directory in (("body_compute", "layers-1"), ("body_dma", "floor-1")):
            controls[name] = npu.kernel_set(name, args.body_control / directory)
            weight_buffers[name] = weights
    if args.projection_control:
        name = "projection_compute"
        controls[name] = npu.kernel_set(name, args.projection_control / "layers-1")
        weight_buffers[name] = weights
        if tail:
            alternate_tails[name] = tail
    if args.q6_head_control:
        from head_replay import HeadReplay
        q6 = HeadReplay(npu, args.gguf)
        for name, directory in (("q6_compute", "layers-1"), ("q6_dma", "floor-1")):
            controls[name] = npu.kernel_set(name, args.q6_head_control / directory)
            weight_buffers[name] = weights
            alternate_tails[name] = q6
    stage_controls = {}
    for name, directory in (("attention_dma", args.attention_floor), ("projection_dma", args.projection_floor)):
        if directory:
            stage_controls[name] = npu.kernel_set(name, directory / "floor-1")
            weight_buffers[name] = weights
    cache_images = {name: cache_data for name in weight_buffers}
    if args.q8_cross_cache and (args.q8_control or args.compact_control):
        bf16, _ = stage_cache(encoder)
        bf16[:, :CROSS_HEADER] = cache_data[:, :CROSS_HEADER]
        cache_images.update((name, bf16) for name in controls if name.startswith(("q8_", "compact_")))
    kvs = {name: npu.buf(f"{name}-floor-cache", image.nbytes) for name, image in cache_images.items()}
    base_words = ARENA + (LAYERS - 1) * RESULT
    tails = {name: tail for name in weight_buffers if tail is not None and name not in controls}
    tails.update(alternate_tails)
    arenas = {name: npu.buf(f"{name}-floor-arena", (base_words + (HEAD_RESIDENT_NORM_WORDS if name in tails else 0)) * 4)
              for name in kvs}
    for name, kv in kvs.items():
        kv.write(cache_images[name])
        arenas[name].zero()
        if name in tails:
            arenas[name].write(tails[name].norm, offset=base_words * 4)
    results = {}
    for blocks in probes:
        pos = min(args.positions, blocks * ROWS_PER_BLOCK) - 1
        control = args.kernels / f"floor-{blocks}/insts.bin"
        math_stream = streams[blocks - 1]
        if control.read_bytes() != math_stream.words.tobytes():
            raise RuntimeError(f"{control} changed the DMA instruction stream")
        pair = {"compute": math_stream, "dma": Stream(floor, f"{blocks}-blocks-floor", control)}
        for name, image in controls.items():
            prefix = "floor" if name.endswith("_dma") else "layers"
            instructions = image.dir.parent / f"{prefix}-{blocks}/insts.bin"
            pair[name] = Stream(image, f"{blocks}-blocks-{name}", instructions)
        if args.projection_control and not np.array_equal(pair["projection_compute"].words, math_stream.words):
            raise RuntimeError("the projection control changed the DMA instruction stream")
        for name in ("compact", "narrow", "body", "q6"):
            dma, compute = f"{name}_dma", f"{name}_compute"
            if dma in pair and not np.array_equal(pair[dma].words, pair[compute].words):
                raise RuntimeError(f"the {name} control changed its DMA instruction stream")
        for name, image in stage_controls.items():
            instructions = image.dir.parent / f"floor-{blocks}/insts.bin"
            if instructions.read_bytes() != math_stream.words.tobytes():
                raise RuntimeError(f"{instructions} changed the DMA instruction stream")
            pair[name] = Stream(image, f"{blocks}-blocks-{name}", instructions)
        for name, kv in kvs.items():
            write_position(kv, pos, blocks, cache_images[name].shape[1])
            arenas[name].write(hidden[pos])
        elapsed = {name: [] for name in pair}
        for trial in range(17):
            order = tuple(pair) if trial % 2 == 0 else tuple(reversed(pair))
            for name in order:
                buffers = (weight_buffers[name].bo, kvs[name].bo, arenas[name].bo)
                if name in tails:
                    buffers += tails[name].buffers
                execute([pair[name]], buffers)
                time = execute([pair[name]], buffers)
                if trial:
                    elapsed[name].append(time)
        cross_packets = cross_records(args.q8_cross_cache, args.q8_cross_mmac)
        columns = WIDE_COLUMNS if args.wide else PROJECTION_COLUMNS
        attention_columns = WIDE_COLUMNS if args.wide else ATTENTION_COLUMNS
        weights_and_cache = LAYERS * (weight_layout(args.native_q4k, columns)[1] * 4 + KV_BLOCK * 2 *
                                      (HEADS * (blocks + cross_packets + 1) + 2 * attention_columns))
        results[pos + 1] = {"bytes_weights_and_cache": weights_and_cache,
                            "median_ms": {name: statistics.median(times) for name, times in elapsed.items()},
                            "compute_over_dma": statistics.median(x / y for x, y in
                                                                  zip(elapsed["compute"], elapsed["dma"], strict=True)),
                            "trials_ms": elapsed}
        if tail:
            results[pos + 1]["bytes_head_weights"] = tail.weights.nbytes
        for name in (*controls, *stage_controls):
            candidate = "dma" if name.endswith("_dma") else "compute"
            results[pos + 1][f"{name}_over_candidate"] = statistics.median(
                x / y for x, y in zip(elapsed[name], elapsed[candidate], strict=True))
    return results


def replay(args):
    max_blocks = (args.positions + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
    captures = np.memmap(args.cross_kv, dtype="<f4", mode="r",
                         shape=(ENCODER_ROWS, LAYERS, 2, HEADS, HEAD_DIM))
    encoder = captures.transpose(1, 2, 3, 0, 4).astype(bfloat16)
    cache_image, effective_encoder = stage_cache(encoder, args.q8_cross_cache, args.q8_cross_mmac)
    words = cache_image.shape[1]
    all_weights = []
    expected = []
    bf16_hidden = None
    columns = WIDE_COLUMNS if args.wide else PROJECTION_COLUMNS
    for layer in range(LAYERS):
        packed, ops, matrices, hidden = load_layer(args.gguf, layer, native_q4k=args.native_q4k, columns=columns)
        all_weights.append(packed)
        x = hidden[:args.positions].astype(np.float64) if layer == 0 else expected[-1][RESULT]
        expected.append(reference(x, ops, matrices, effective_encoder[layer].astype(np.float64),
                                  fp32_input=args.fp32_projection))
        if args.bf16_cross_reference:
            bf16_input = x if bf16_hidden is None else bf16_hidden
            bf16_hidden = reference(bf16_input, ops, matrices, encoder[layer].astype(np.float64),
                                    fp32_input=args.fp32_projection)[RESULT]
    offsets = tuple(expected[0])

    npu = Npu()
    family = npu.kernel_set("persistent-decoder", args.kernels / "layers-1")
    streams = [Stream(family, f"{blocks}-blocks", args.kernels / f"layers-{blocks}/insts.bin")
               for blocks in range(1, max_blocks + 1)]
    weights = npu.buf("layer-weights", LAYERS * weight_layout(args.native_q4k, columns)[1] * 4)
    kv = npu.buf("decoder-cache", cache_image.nbytes)
    arena_words = ARENA + (LAYERS - 1) * RESULT
    tail = None
    if args.head:
        from head_replay import HeadReplay
        tail = HeadReplay(npu, args.gguf, args.head_quant, args.head_topk)
    arena = npu.buf("decoder-workspace", (arena_words + (HEAD_RESIDENT_NORM_WORDS if tail else 0)) * 4)
    weights.write(np.concatenate(all_weights))
    arena.zero()
    if tail:
        arena.write(tail.norm, offset=arena_words * 4)
    kv.write(cache_image)
    buffers = (weights.bo, kv.bo, arena.bo)
    if tail:
        buffers += tail.buffers
        observed_logits = np.empty((args.positions, HEAD_ROWS), dtype=np.float32)

    observed_kv = np.zeros((LAYERS, args.positions, 2, HEADS, HEAD_DIM), dtype=bfloat16)
    observed_workspace = np.empty((args.positions, ARENA + (LAYERS - 1) * RESULT), dtype=np.float32)
    errors = np.zeros((LAYERS, args.positions, len(offsets)), dtype=np.float64)
    durations = []
    for pos in range(args.positions):
        blocks = pos // ROWS_PER_BLOCK + 1
        arena.write(hidden[pos])
        write_position(kv, pos, blocks, words)
        durations.append(execute([streams[blocks - 1]], buffers))
        output = arena.read(np.float32, count=arena_words)
        observed_workspace[pos] = output
        if tail:
            observed_logits[pos] = tail.read()
        for layer in range(LAYERS):
            start = layer * RESULT
            qkv = output[start + QKV:start + QKV + 3 * WIDTH]
            observed_kv[layer, pos] = qkv[WIDTH:].reshape(2, HEADS, HEAD_DIM)
            for stage, offset in enumerate(offsets):
                want = expected[layer][offset][pos]
                got = output[start + offset:start + offset + len(want)]
                assert np.isfinite(got).all()
                errors[layer, pos, stage] = np.linalg.norm(got - want) / np.linalg.norm(want)
        if blocks == max_blocks and (pos == args.positions - 1 or pos % ROWS_PER_BLOCK == 0):
            print(f"position {pos + 1}, {durations[-1]:.3f} ms, errors {errors[:, pos, -1]}", flush=True)

    actual = kv.read(bfloat16).reshape(LAYERS, words)
    conditioned = {}
    projection_errors = {}
    cache_approximation = {}
    for layer in range(LAYERS):
        fields = actual[layer, SELF_KV:CROSS_HEADER].reshape(HEADS, SELF_BLOCKS, 2, ROWS_PER_BLOCK, HEAD_DIM)
        if args.self_mmac:
            fields = unpack_self_blocks(fields)
        written = fields.transpose(1, 3, 2, 0, 4).reshape(-1, 2, HEADS, HEAD_DIM)
        np.testing.assert_array_equal(written[:args.positions], observed_kv[layer])
        assert np.count_nonzero(written[args.positions:]) == 0
        np.testing.assert_array_equal(actual[layer, CROSS_HEADER:].view(np.uint16),
                                      cache_image[layer, CROSS_HEADER:].view(np.uint16))
        device_kv = written[:args.positions].transpose(1, 2, 0, 3).astype(np.float64)
        def observed(offset, width=WIDTH):
            start = layer * RESULT + offset
            return observed_workspace[:, start:start + width].astype(np.float64)

        conditioned[layer] = {}
        for name, query, value, cache in (("self", QKV, SELF, device_kv),
                                          ("cross", CROSS_Q, CROSS, effective_encoder[layer].astype(np.float64))):
            q = observed(query).reshape(args.positions, HEADS, HEAD_DIM).transpose(1, 0, 2)
            expected_value = attention(q, *cache, causal=name == "self")
            conditioned[layer][name] = peak_relative_l2(observed(value), expected_value)
            if name == "cross" and args.q8_cross_cache:
                bf16_value = attention(q, *encoder[layer].astype(np.float64), causal=False)
                cache_approximation[layer] = peak_relative_l2(expected_value, bf16_value)
        _, ops, matrix, _ = load_layer(args.gguf, layer, native_q4k=args.native_q4k, columns=columns)
        projection_errors[layer] = conditioned_projections(observed, ops, matrix, fp32_input=args.fp32_projection)
    result = {"positions": args.positions, "layer_count": LAYERS, "one_dispatch_per_position": True,
              "native_q4k": args.native_q4k, "q8_cross_cache": args.q8_cross_cache, "q8_cross_mmac": args.q8_cross_mmac,
              "self_mmac": args.self_mmac, "head_topk": args.head_topk, "wide": args.wide, "fp32_projection": args.fp32_projection, "head_quant": args.head_quant,
              "cross_attention_l2_due_to_cache_quantization": cache_approximation,
              "peak_layer_relative_l2": errors[:, :, -1].max(axis=1).tolist(),
              "last_position_relative_l2": errors[:, -1, -1].tolist(),
              "stage_offsets_f32": offsets,
              "worst_position_by_stage_and_layer": (errors.argmax(axis=1) + 1).tolist(),
              "peak_stage_relative_l2": errors.max(axis=1).tolist(),
              "self_cache_rows_exact": args.positions * LAYERS,
              "attention_l2_conditioned_on_device_inputs": conditioned,
              "projection_l2_conditioned_on_device_inputs": projection_errors,
              "kernel_sha256": hashlib.sha256((family.dir / "final.xclbin").read_bytes()).hexdigest(),
              "workspace_sha256": hashlib.sha256(observed_workspace.tobytes()).hexdigest(),
              "median_dispatch_ms_excluding_first": statistics.median(durations[1:]),
              "dispatch_ms": durations}
    if args.floor:
        result["floor"] = floor_probe(args, npu, streams, weights, actual, hidden, encoder, tail)
    if tail:
        result["head"] = tail.compare(observed_logits, observed_workspace[:, LAYERS * RESULT:],
                                      expected[-1][RESULT], bf16_hidden)
    print(json.dumps({k: v for k, v in result.items() if k != "dispatch_ms"}, indent=2), flush=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    if tail:
        assert result["head"]["conditioned"]["max_relative_l2"] < 0.0003, "head logits exceeded the conditioned FP64 gate"
    assert max(max(row.values()) for row in conditioned.values()) < 0.001, conditioned
    assert errors[:, :, -1].max() < 0.003, "end-to-end layer outputs exceeded the relative L2 gate"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True, type=Path)
    p.add_argument("--cross-kv", required=True, type=Path)
    p.add_argument("--kernels", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--positions", type=int, default=448)
    p.add_argument("--native-q4k", action="store_true", help="stage mixed Q4_K and Q8_0 projections")
    p.add_argument("--q8-cross-cache", action="store_true", help="stage packed INT8 cross-attention blocks")
    p.add_argument("--self-mmac", action="store_true", help="use tiled BF16 self-cache and matrix attention")
    p.add_argument("--q8-cross-mmac", action="store_true", help="use per-row scales and integer matrix tiles")
    p.add_argument("--wide", action="store_true", help="use eight shim columns with packet-switched I/O")
    p.add_argument("--head", action="store_true", help="replay the same dispatch through final normalization and vocabulary scoring")
    p.add_argument("--head-topk", action="store_true", help="emit each column's top 32 raw vocabulary candidates")
    p.add_argument("--head-quant", choices=("q6", "q4", "q2", "q2-256"), default="q6",
                   help="use native Q6_K scores or an experimental Q4 or Q2 shortlist")
    p.add_argument("--fp32-projection", action="store_true", help="use the FP32 projection activation oracle")
    p.add_argument("--bf16-cross-reference", action="store_true",
                   help="also compare head logits to a chained FP64 reference using the original BF16 cross cache")
    p.add_argument("--floor", action="store_true", help="measure matching DMA-only controls after replay")
    p.add_argument("--q8-control", type=Path, help="include the expanded Q8 image in paired floor timings")
    p.add_argument("--compact-control", type=Path, help="include the floating-point Q4_K image")
    p.add_argument("--narrow-control", type=Path, help="compare the same arithmetic on four columns per phase")
    p.add_argument("--body-control", type=Path, help="compare the same eight-column body without the head")
    p.add_argument("--q6-head-control", type=Path, help="pair the shortlist against the original Q6_K decoder")
    p.add_argument("--projection-control", type=Path, help="pair the same layout with different projection arithmetic")
    p.add_argument("--attention-floor", type=Path, help="include the control with DMA-only attention")
    p.add_argument("--projection-floor", type=Path, help="include the control with DMA-only projections")
    args = p.parse_args()
    if args.self_mmac and not args.q8_cross_mmac:
        p.error("--self-mmac requires --q8-cross-mmac")
    if args.q8_cross_mmac and not args.q8_cross_cache:
        p.error("--q8-cross-mmac requires --q8-cross-cache")
    if args.wide and not args.q8_cross_mmac:
        p.error("--wide requires --q8-cross-mmac")
    if args.head and not args.wide:
        p.error("--head requires --wide")
    if args.head_topk and not args.head:
        p.error("--head-topk requires --head")
    if args.head_quant != "q6" and not args.head:
        p.error("shortlist scoring requires --head")
    if args.projection_control and not args.floor:
        p.error("--projection-control requires --floor")
    if args.q6_head_control and not (args.head_quant != "q6" and args.floor):
        p.error("--q6-head-control requires shortlist scoring and --floor")
    if args.bf16_cross_reference and not (args.head and args.q8_cross_cache):
        p.error("--bf16-cross-reference requires --head and --q8-cross-cache")
    if args.body_control and not (args.head and args.floor):
        p.error("--body-control requires --head and --floor")
    if args.wide and (args.q8_control or args.compact_control):
        p.error("the wide layout uses --narrow-control for matched arithmetic")
    if args.narrow_control and not (args.wide and args.floor):
        p.error("--narrow-control requires --wide and --floor")
    if (args.q8_control or args.compact_control) and not (args.native_q4k and args.floor):
        p.error("cross-image comparisons require --native-q4k and --floor")
    if (args.attention_floor or args.projection_floor) and not args.floor:
        p.error("stage controls require --floor")
    if not 2 <= args.positions <= SELF_BLOCKS * ROWS_PER_BLOCK:
        p.error("replay 2 to 448 positions")
    replay(args)
