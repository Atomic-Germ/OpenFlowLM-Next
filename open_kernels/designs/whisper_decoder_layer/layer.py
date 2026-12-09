"""Static projections and attention for a persistent Whisper decoder."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
from ml_dtypes import bfloat16
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.dialects.aie import AIETileType
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction

from geometry import (ARENA, ATTENTION_COLUMNS, BAND_ROWS, CROSS, CROSS_BLOCKS, CROSS_HEADER,
                      CROSS_KV, CROSS_Q, CROSS_Q8_KV, CROSS_Q8_RECORDS, FFN, HEAD_DIM, HEADS,
                      HEAD_RESIDENT_NORM_WORDS, KV_BLOCK, PROJECTION_COLUMNS,
                      PROJECTIONS, QKV, RESULT, SELF, SELF_BLOCKS, SELF_HEADER, SELF_KV, STAGES, WIDE_COLUMNS,
                      WEIGHT_WORDS, WIDTH, cache_words, cross_records, projection_bands, split_extent,
                      weight_groups, weight_layout)
from packet_io import CoreQueue, ShimPort, wire_core
from head_tail import HeadTail

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent
sys.path.insert(0, str(KERNELS.parent))
from ironutil import include_dirs  # noqa: E402

SAMPLING = KERNELS / "whisper_sampling"
sys.path.insert(0, str(SAMPLING))
from sampling_tail import SamplingTail  # noqa: E402


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def decoder_layer(*, steps: CompileTime[tuple[str, ...]], placement: CompileTime[str],
                  layers: CompileTime[int] = 1, self_blocks: CompileTime[int] = 0,
                  dma_only: CompileTime[bool] = False, native_q4k: CompileTime[bool] = False,
                  integer_q4k: CompileTime[bool] = False, q8_cross_cache: CompileTime[bool] = False,
                  q8_cross_mmac: CompileTime[bool] = False, floor_stage: CompileTime[str] = "",
                  wide: CompileTime[bool] = False, with_head: CompileTime[bool] = False,
                  fp32_projection: CompileTime[bool] = False, head_quant: CompileTime[str] = "q6",
                  q4k_acc64: CompileTime[bool] = False, head_topk: CompileTime[bool] = False,
                  q4k_integer_min: CompileTime[bool] = False, self_mmac: CompileTime[bool] = False,
                  head_topk_only: CompileTime[bool] = False, fused_sampling: CompileTime[bool] = False,
                  resident_embedding: CompileTime[bool] = False,
                  resident_history: CompileTime[bool] = False,
                  srchash: CompileTime[int] = 0):
    persist = self_blocks != 0
    if head_topk_only and not (with_head and head_topk):
        raise ValueError("compact vocabulary output requires an on-device shortlist")
    if fused_sampling and not (with_head and wide and head_quant == "q6" and not head_topk):
        raise ValueError("fused sampling requires dense native Q6_K vocabulary scores")
    if resident_embedding and not fused_sampling:
        raise ValueError("resident embedding requires fused sampling")
    if resident_history and not resident_embedding:
        raise ValueError("resident sampled history requires resident embedding")
    if self_mmac and not (persist and q8_cross_mmac):
        raise ValueError("BF16 matrix self-attention requires persistent cache and INT8 cross-attention")
    if q4k_integer_min and not q4k_acc64:
        raise ValueError("integer Q4_K minima require the wide integer accumulator")
    if q4k_acc64 and not (native_q4k and fp32_projection):
        raise ValueError("64-bit Q4_K accumulation requires native Q4_K with FP32 preparation")
    if q8_cross_mmac and not q8_cross_cache:
        raise ValueError("the integer matrix path requires a quantized cross cache")
    kv_words = cache_words(q8_cross_cache, q8_cross_mmac)
    if wide and not (persist and q8_cross_mmac):
        raise ValueError("the wide route requires persistent self-cache and integer cross-attention")
    if with_head and not wide:
        raise ValueError("combined vocabulary scoring requires the eight-column decoder")
    proj_cols = WIDE_COLUMNS if wide else PROJECTION_COLUMNS
    attn_cols = WIDE_COLUMNS if wide else ATTENTION_COLUMNS
    cols_per_ffn_partition = proj_cols // (FFN // WIDTH)
    heads_by_col = split_extent(HEADS, attn_cols)
    if (layers != 1 or persist) and (placement != "shared" or steps != STAGES):
        raise ValueError("persistent and multi-layer streams require a full shared-image layer")
    if not 1 <= layers <= 4 or not 0 <= self_blocks <= SELF_BLOCKS:
        raise ValueError("Whisper Turbo supports four decoder layers and 14 self-cache blocks")
    arena_size = ARENA + (layers - 1) * RESULT
    if with_head:
        arena_size += HEAD_RESIDENT_NORM_WORDS
    weight_offsets, weight_words = weight_layout(native_q4k, proj_cols)
    fp = np.dtype[np.float32]
    i32 = np.dtype[np.int32]
    bf = np.dtype[bfloat16]
    data = np.ndarray[(WIDTH,), fp]
    weight = np.ndarray[(WEIGHT_WORDS,), i32]
    band = np.ndarray[(BAND_ROWS,), fp]
    ctrl = np.ndarray[(16,), i32]
    tab = np.ndarray[(2 * WIDTH + WIDTH // 4,), np.dtype[np.uint8]]
    query = np.ndarray[(3 * HEAD_DIM,), fp]
    cache = np.ndarray[(KV_BLOCK,), bf]
    scale_rows = 32 if q8_cross_mmac else max(heads_by_col)
    scales = np.ndarray[(scale_rows * 2 * CROSS_Q8_RECORDS * 2,), bf]
    pair = np.ndarray[(2 * HEAD_DIM,), bf]
    attention = np.ndarray[(HEAD_DIM,), fp]
    state = np.ndarray[(16,), fp]
    history = np.ndarray[(CROSS_BLOCKS * 32,), fp]
    inc = include_dirs() + [str(KERNELS / "gemv_q4"), str(KERNELS / "whisper_decode_attn")]
    projection_floor = dma_only or floor_stage == "projection"
    attention_floor = dma_only or floor_stage == "attention"
    floor_flags = ["-DWHISPER_LAYER_DMA_ONLY=1"]
    proj_flags = ["-DVECMATH_COMPACT=1", *(floor_flags if projection_floor else [])]
    attn_flags = ["-DVECMATH_COMPACT=1", *(floor_flags if attention_floor else [])]
    proj = str(HERE / "layer.cc")
    attn = str(HERE / "attention.cc")
    head = str(KERNELS / "lm_head_q8" / "lm_head_q8.cc")

    header = ExternalFunction("whisper_layer_header", source_file=proj,
                              arg_types=[weight, ctrl, data], include_dirs=inc, compile_flags=proj_flags + ["-DWHISPER_LAYER_HEADER"])
    prep_flags = proj_flags + ["-DWHISPER_LAYER_PREPARE"]
    if fp32_projection:
        prep_flags += ["-DWHISPER_PROJECTION_F32=1", "-DGEMV_Q4_CONSISTENT_SUM=1"]
    integer_min_flags = ["-DWHISPER_Q4K_INTEGER_MIN=1"] if q4k_integer_min else []
    prep = ExternalFunction("whisper_layer_prepare", source_file=proj,
                            arg_types=[data, weight, ctrl, tab, data], include_dirs=inc, compile_flags=prep_flags + integer_min_flags)
    add = ExternalFunction("whisper_layer_add_partial", source_file=proj,
                           arg_types=[data, data], include_dirs=inc, compile_flags=proj_flags + ["-DWHISPER_LAYER_ADD_PARTIAL"])
    q8_flags = ["-DLMHEAD_PER_CALL=2", "-DLMHEAD_K=1280", "-DLMHEAD_SCALES_F32=1",
                "-DLMHEAD_Q8_PREFIX=lm_head_q8s32", *(["-DLMHEAD_NULL"] if projection_floor else [])]
    if native_q4k:
        gemv = ExternalFunction("whisper_layer_mixed_group", source_file=str(HERE / "q4k.cc"),
                                arg_types=[weight, tab, band, np.int32, ctrl],
                                include_dirs=inc + [str(KERNELS / "lm_head_q8")],
                                compile_flags=proj_flags + q8_flags +
                                (["-DWHISPER_Q4K_INTEGER=1"] if integer_q4k or q4k_acc64 else []) +
                                (["-DWHISPER_Q4K_ACC64=1"] if q4k_acc64 else []) + integer_min_flags)
    else:
        gemv = ExternalFunction("lm_head_q8s32_group", source_file=head,
                                arg_types=[weight, tab, band, np.int32], include_dirs=inc,
                                compile_flags=q8_flags)
    finish = ExternalFunction("whisper_layer_finish_band", source_file=proj,
                              arg_types=[band, data, data, data, ctrl, np.int32],
                              include_dirs=inc, compile_flags=proj_flags + ["-DWHISPER_LAYER_FINISH_BAND"])

    cross_flags = ["-DWHISPER_LAYER_CROSS_Q8=1"] if q8_cross_cache else []
    if q8_cross_mmac:
        cross_flags.append("-DWHISPER_LAYER_CROSS_Q8_MMAC=1")
    attn_header = ExternalFunction("whisper_layer_attn_begin", source_file=attn,
                                   arg_types=[cache, ctrl] + ([scales] if q8_cross_cache else []),
                                   include_dirs=inc, compile_flags=attn_flags + cross_flags + ["-DWHISPER_LAYER_ATTN_BEGIN"])
    attn_query = ExternalFunction("whisper_layer_attn_query", source_file=attn,
                                  arg_types=[query, pair, attention, state, ctrl, ctrl, pair],
                                  include_dirs=inc, compile_flags=attn_flags + cross_flags + ["-DWHISPER_LAYER_ATTN_QUERY"])
    attn_block = ExternalFunction("whisper_layer_attn_block", source_file=attn,
                                  arg_types=[cache, pair, attention, state, history, np.int32, ctrl, pair] +
                                            ([scales, cache, np.int32] if q8_cross_cache else []),
                                  include_dirs=inc, compile_flags=attn_flags + cross_flags + ["-DWHISPER_LAYER_ATTN_BLOCK"] +
                                  (["-Os"] if q8_cross_mmac else []) +
                                  (["-DWHISPER_LAYER_SELF_MMAC"] if self_mmac else []))
    attn_output = ExternalFunction("whisper_layer_attn_output", source_file=attn,
                                   arg_types=[attention, state, attention],
                                   include_dirs=inc, compile_flags=attn_flags + ["-DWHISPER_LAYER_ATTN_OUTPUT"])

    append = ExternalFunction("whisper_layer_attn_store", source_file=attn,
                              arg_types=[cache, cache], include_dirs=inc,
                              compile_flags=attn_flags + ["-DWHISPER_LAYER_ATTN_STORE"])

    copy_scales = ExternalFunction("whisper_layer_attn_copy_scales", source_file=attn,
                                   arg_types=[cache, scales], include_dirs=inc,
                                   compile_flags=attn_flags + cross_flags + ["-DWHISPER_LAYER_ATTN_COPY_SCALES"])

    def project(w_in, x_in, y_out, control, bias, table, partial, read, prepare, accumulate, multiply, end):
        w = w_in.acquire(1)
        read(w, control, bias)
        x = x_in.acquire(1)
        prepare(x, w, control, table, partial)
        x_in.release(1)
        w_in.release(1)
        for _ in range_(control[4]):
            r = x_in.acquire(1)
            accumulate(partial, r)
            x_in.release(1)
        skip = x_in.acquire(1)
        for b in range_(control[0]):
            y = y_out.acquire(1)
            for g in range_(control[1]):
                tile = w_in.acquire(1)
                if native_q4k:
                    multiply(tile, table, y, g, control)
                else:
                    multiply(tile, table, y, g)
                w_in.release(1)
            end(y, bias, skip, partial, control, b)
            y_out.release(1)
        x_in.release(1)

    def attend(q_in, kv_in, out, query_split, current, weighted, stats, mode, control, scores,
               read_mode, init, compute, end, heads_per_col, *extra):
        if q8_cross_cache:
            cross_scales, unpacked = extra[:2]
            persist_args = extra[3:] if q8_cross_mmac else extra[2:]
        else:
            persist_args = extra
        meta = kv_in.acquire(1)
        if q8_cross_cache:
            read_mode(meta, mode, cross_scales)
        else:
            read_mode(meta, mode)
        kv_in.release(1)
        for head in range_(heads_per_col):
            if q8_cross_mmac:
                for _ in range_(mode[3]):
                    meta = kv_in.acquire(1)
                    extra[2](meta, cross_scales)
                    kv_in.release(1)
            q = q_in.acquire(1)
            init(q, query_split, weighted, stats, control, mode, current)
            q_in.release(1)
            for block in range_(control[0] - int(persist)):
                kv = kv_in.acquire(1)
                if q8_cross_cache:
                    compute(kv, query_split, weighted, stats, scores, block, mode, current,
                            cross_scales, unpacked, head)
                else:
                    compute(kv, query_split, weighted, stats, scores, block, mode, current)
                kv_in.release(1)
            if persist:
                updated, copy = persist_args
                kv = kv_in.acquire(1)
                block = control[0] - 1
                if q8_cross_cache:
                    compute(kv, query_split, weighted, stats, scores, block, mode, current,
                            cross_scales, unpacked, head)
                else:
                    compute(kv, query_split, weighted, stats, scores, block, mode, current)
                for _ in range_(mode[2]):
                    dst = updated.acquire(1)
                    copy(kv, dst)
                    updated.release(1)
                kv_in.release(1)
            y = out.acquire(1)
            end(weighted, stats, y)
            out.release(1)

    workers = []
    memories = []
    packet_cores = []
    shared_shims = [Tile(c, 0, tile_type=AIETileType.ShimNOCTile) for c in range(proj_cols)] if wide else []
    for col in range(proj_cols):
        if placement == "attention":
            break
        if wide:
            shim = shared_shims[col]
            core = Tile(col, 2, tile_type=AIETileType.CoreTile)
            counters = Buffer(ctrl, initial_value=np.zeros(16, np.int32))
            w = CoreQueue(core, weight, 2, counters, 8, f"weight{col}")
            x = CoreQueue(core, data, 1, counters, 9, f"activation{col}")
            y = CoreQueue(core, band, 2, counters, 10, f"projection{col}", outgoing=True)
            p_w = ShimPort(shim, core, 0, 1, f"in0_{col}")
            p_x = ShimPort(shim, core, 1, 2, f"in1_{col}")
            p_y = ShimPort(shim, core, 0, 5, f"out0_{col}", outgoing=True)
            packet_cores.append((core, (w, x, y), [(0, p_w), (1, p_x), (0, p_y)]))
            memories.extend((p_w, p_x, p_y))
        else:
            core = Tile(col, 2)
            counters = Buffer(ctrl)
            w = ObjectFifo(weight, name=f"weight{col}", depth=2)
            x = ObjectFifo(data, name=f"activation{col}", depth=1)
            y = ObjectFifo(band, name=f"projection{col}", depth=2)
            shim = Tile(col, 0)
            memories.extend((w.prod(tile=shim), x.prod(tile=shim), y.cons(tile=shim)))
            w, x, y = w.cons(), x.cons(), y.prod()
        workers.append(Worker(project, fn_args=[w, x, y, counters, Buffer(data),
                                               Buffer(tab), Buffer(data), header, prep, add, gemv, finish],
                              tile=core, stack_size=0x1800))
    split = len(memories)
    for col, heads_per_col in enumerate(heads_by_col):
        if placement == "projection":
            break
        if wide:
            shim = shared_shims[col]
            core = Tile(col, 3, tile_type=AIETileType.CoreTile)
            counters = Buffer(ctrl, initial_value=np.zeros(16, np.int32))
            q = CoreQueue(core, query, 2, counters, 8, f"query{col}")
            kv = CoreQueue(core, cache, 2, counters, 9, f"cache{col}")
            y = CoreQueue(core, attention, 2, counters, 10, f"attention{col}", outgoing=True)
            updated = CoreQueue(core, cache, 1, counters, 11, f"updated{col}", outgoing=True)
            p_q = ShimPort(shim, core, 1, 4, f"in1_{col}", declare=False)
            p_k = ShimPort(shim, core, 0, 3, f"in0_{col}", declare=False)
            p_y = ShimPort(shim, core, 0, 6, f"out0_{col}", outgoing=True, declare=False)
            p_u = ShimPort(shim, core, 1, 7, f"out1_{col}", outgoing=True)
            packet_cores.append((core, (q, kv, y, updated), [(1, p_q), (0, p_k), (0, p_y), (1, p_u)]))
            memories.extend((p_q, p_k, p_y, p_u))
        else:
            shim = Tile(col + PROJECTION_COLUMNS, 0)
            core = Tile(col + PROJECTION_COLUMNS, 2)
            counters = Buffer(ctrl)
            q = ObjectFifo(query, name=f"query{col}", depth=2)
            kv = ObjectFifo(cache, name=f"cache{col}", depth=2)
            y = ObjectFifo(attention, name=f"attention{col}", depth=2)
            memories.extend((q.prod(tile=shim), kv.prod(tile=shim), y.cons(tile=shim)))
            q, kv, y = q.cons(), kv.cons(), y.prod()
            if persist:
                updated = ObjectFifo(cache, name=f"updated{col}", depth=1)
                memories.append(updated.cons(tile=shim))
                updated = updated.prod()
        workers.append(Worker(attend, fn_args=[q, kv, y, Buffer(pair), Buffer(pair),
                                               Buffer(attention), Buffer(state), counters, Buffer(ctrl),
                                               Buffer(history), attn_header, attn_query, attn_block, attn_output, heads_per_col,
                                               *([Buffer(scales), Buffer(cache)] if q8_cross_cache else []),
                                               *([copy_scales] if q8_cross_mmac else []),
                                               *([updated, append] if persist else [])],
                              tile=core, stack_size=0x1000))

    def span(total, offset, length):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, length], [0, 0, 0, 1])

    tail = HeadTail(shared_shims, inc, dma_only, head_quant, head_topk, head_topk_only, resident_embedding) if with_head else None
    if tail:
        workers.extend(tail.workers)
    sampler = SamplingTail(shared_shims, inc, dma_only, resident_history) if fused_sampling else None
    if sampler:
        workers.extend(sampler.workers)

    def sequence(w, kv, workspace, *arguments):
        if tail:
            head_weights, logits, *ports = arguments
            if sampler:
                parameters, intermediate, selection, *ports = ports
            if resident_embedding:
                embedding_weights, embedding_positions, *ports = ports
                tail.embed(embedding_weights, embedding_positions, workspace, arena_size)
        else:
            ports = arguments
        for layer in range(layers):
            arena_offset = layer * RESULT
            cache_offset = layer * kv_words
            for step in steps:
                group = TaskGroup()
                if step in PROJECTIONS:
                    a, skip, output, _ = PROJECTIONS[step]
                    cur = 0
                    for col, count in enumerate(projection_bands(step, proj_cols)):
                        if not count:
                            continue
                        w_in, x_in, y_out = ports[3 * col:3 * col + 3]
                        weight_packets = 1 + count * weight_groups(step, native_q4k)
                        w_offset = layer * weight_words + weight_offsets[step, col]
                        w_in.fill(w, tap=span(layers * weight_words, w_offset, WEIGHT_WORDS * weight_packets),
                                  group=group)
                        length = FFN if step == "reduce" else WIDTH
                        a_start = arena_offset + a + (col // cols_per_ffn_partition * WIDTH if step == "down" else 0)
                        x_in.fill(workspace, tap=span(arena_size, a_start, length), group=group)
                        x_in.fill(workspace, tap=span(arena_size, arena_offset + skip, WIDTH), group=group)
                        n = count * BAND_ROWS
                        y_out.drain(workspace, tap=span(arena_size, arena_offset + output + cur, n),
                                    wait=True, group=group)
                        cur += n
                else:
                    q, y, meta, k, blocks = ((QKV, SELF, SELF_HEADER, SELF_KV, SELF_BLOCKS) if step == "self" else
                                             (CROSS_Q, CROSS, CROSS_HEADER, CROSS_KV, CROSS_BLOCKS))
                    active = (self_blocks or blocks) if step == "self" else blocks
                    quantized = q8_cross_cache and step == "cross"
                    if quantized:
                        records = cross_records(q8_cross_cache, q8_cross_mmac)
                        k, blocks, active = CROSS_Q8_KV, records, records
                    head = 0
                    for col, n in enumerate(heads_by_col):
                        i = split + (4 if persist else 3) * col
                        q_in, k_in, y_out = ports[i:i + 3]
                        q_in.fill(workspace, tap=TensorAccessPattern((1, arena_size), arena_offset + q + head * HEAD_DIM,
                                  [1, n, 3, HEAD_DIM], [0, HEAD_DIM, WIDTH, 1]), group=group)
                        meta_start = cache_offset + meta + (col * KV_BLOCK if quantized and not wide else 0)
                        k_in.fill(kv, tap=span(layers * kv_words, meta_start, KV_BLOCK), group=group)
                        head_start = cache_offset + k + head * blocks * KV_BLOCK
                        if active == blocks:
                            data = span(layers * kv_words, head_start, n * blocks * KV_BLOCK)
                        else:
                            data = TensorAccessPattern((1, layers * kv_words), head_start,
                                                       [1, n, active * (KV_BLOCK // 1024), 1024],
                                                       [0, blocks * KV_BLOCK, 1024, 1])
                        k_in.fill(kv, tap=data, group=group)
                        if persist and step == "self":
                            last = head_start + (active - 1) * KV_BLOCK
                            updates = TensorAccessPattern((1, layers * kv_words), last,
                                                          [1, n, KV_BLOCK // 1024, 1024],
                                                          [0, blocks * KV_BLOCK, 1024, 1])
                            ports[i + 3].drain(kv, tap=updates, wait=True, group=group)
                        y_out.drain(workspace, tap=span(arena_size, arena_offset + y + head * HEAD_DIM, n * HEAD_DIM),
                                    wait=True, group=group)
                        head += n
                group.finish()
        if tail:
            tail.emit(head_weights, workspace, logits, arena_size, layers * RESULT)
            if sampler:
                sampler.emit(logits, parameters, intermediate, selection)

    vocabulary = [tail.weights_type, *(sampler.types if sampler else [tail.logits_type])] if tail else []
    if resident_embedding:
        vocabulary.extend(tail.embedding_types)
    runtime = Runtime(sequence, [np.ndarray[(layers * weight_words,), i32], np.ndarray[(layers * kv_words,), bf],
                                 np.ndarray[(arena_size,), fp],
                                 *vocabulary, *memories])
    for core, queues, ports in packet_cores:
        wire_core(runtime, core, queues, ports)
    if tail:
        tail.attach(runtime)
    if sampler:
        sampler.attach(runtime)
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = decoder_layer
placement = os.environ.get("WHISPER_LAYER_PLACEMENT", "shared")
step = os.environ.get("WHISPER_LAYER_STAGE", "layer")
paths = (HERE / "layer.cc", HERE / "attention.cc", HERE / "geometry.py", HERE / "q4k.cc", HERE / "cross_int8.h", HERE / "self_bf16.h",
         HERE / "online_softmax.h", HERE / "packet_io.py",
         KERNELS / "whisper_decode_attn" / "attn.cc", KERNELS.parent / "include" / "vecmath.h",
         KERNELS / "lm_head_q8" / "lm_head_q8.cc", KERNELS / "lm_head_q8" / "lm_head_q8.h",
         KERNELS / "gemv_q4" / "gemv_tab.h", KERNELS / "gemv_q4" / "gemv_q4.h")
source = b"".join(p.read_bytes() for p in paths)
with_head = os.environ.get("WHISPER_LAYER_WITH_HEAD") == "1"
if with_head:
    for filename in ("head_tail.py", "head_q4.cc", "head_q2.cc", "head_q2_pack.py", "head_topk.cc"):
        source += (HERE / filename).read_bytes()
    source += (KERNELS / "lm_head_q8/lm_head_q6_k.cc").read_bytes()
fused_sampling = os.environ.get("WHISPER_LAYER_FUSED_SAMPLING") == "1"
if fused_sampling:
    source += (SAMPLING / "sampling_tail.py").read_bytes() + (SAMPLING / "selection.cc").read_bytes()
resident_embedding = os.environ.get("WHISPER_LAYER_RESIDENT_EMBEDDING") == "1"
if resident_embedding:
    source += (HERE / "head_embedding.cc").read_bytes() + (HERE / "embedding_tile.h").read_bytes()
SPECIALIZE = {"steps": STAGES if step == "layer" else (step,), "placement": placement,
              "layers": int(os.environ.get("WHISPER_LAYER_COUNT", 1)),
              "self_blocks": int(os.environ.get("WHISPER_LAYER_SELF_BLOCKS", 0)),
              "dma_only": os.environ.get("WHISPER_LAYER_DMA_ONLY") == "1",
              "native_q4k": os.environ.get("WHISPER_LAYER_NATIVE_Q4K") == "1",
              "q4k_integer_min": os.environ.get("WHISPER_LAYER_Q4K_INTEGER_MIN") == "1",
              "q4k_acc64": os.environ.get("WHISPER_LAYER_Q4K_ACC64") == "1",
              "integer_q4k": os.environ.get("WHISPER_LAYER_INTEGER_Q4K") == "1",
              "q8_cross_cache": os.environ.get("WHISPER_LAYER_CROSS_Q8") == "1",
              "self_mmac": os.environ.get("WHISPER_LAYER_SELF_MMAC") == "1",
              "q8_cross_mmac": os.environ.get("WHISPER_LAYER_CROSS_Q8_MMAC") == "1",
              "floor_stage": os.environ.get("WHISPER_LAYER_FLOOR_STAGE", ""),
              "wide": os.environ.get("WHISPER_LAYER_WIDE") == "1",
              "with_head": with_head,
              "fused_sampling": fused_sampling,
              "resident_history": os.environ.get("WHISPER_SAMPLING_RESIDENT_HISTORY") == "1",
              "resident_embedding": resident_embedding,
              "head_topk": os.environ.get("WHISPER_LAYER_HEAD_TOPK") == "1",
              "head_topk_only": os.environ.get("WHISPER_LAYER_HEAD_TOPK_ONLY") == "1",
              "fp32_projection": os.environ.get("WHISPER_LAYER_FP32_PROJECTION") == "1",
              "head_quant": os.environ.get("WHISPER_LAYER_HEAD_QUANT", "q6"),
              "srchash": int(hashlib.sha1(source).hexdigest()[:8], 16)}
