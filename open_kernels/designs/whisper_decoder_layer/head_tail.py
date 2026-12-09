"""Final normalization and vocabulary scoring on the decoder's free core rows."""
from pathlib import Path

import numpy as np
from aie.dialects import arith, scf
from aie.ir import InsertionPoint, IntegerType
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction

from geometry import BAND_ROWS, HEAD_ROWS, HEAD_SHORTLIST, VOCAB, WIDTH, split_extent
from head_q2_pack import Q2_GROUP_SIZES, tile_bytes as q2_tile_bytes
from packet_io import CoreQueue, ShimPort, wire_core

EMBEDDING_MARKER = 0x7FC00057
EMBEDDING_WEIGHT_BYTES = 40960
EMBEDDING_POSITION_WORDS = 4096

CHUNKS_PER_CALL = 2
GROUPS = BAND_ROWS // 32 * (WIDTH // 256) // CHUNKS_PER_CALL


def span(total, offset, length):
    return TensorAccessPattern((1, total), offset, [1, 1, 1, length], [0, 0, 0, 1])


class HeadTail:
    def __init__(self, shims, inc, dma_only, quant, with_topk, topk_only, resident_embedding=False):
        self.workers, self.cores = [], []
        self.with_topk = with_topk
        self.topk_only = topk_only
        self.counts = split_extent(HEAD_ROWS // BAND_ROWS, len(shims))
        here = Path(__file__).resolve().parent
        fp = np.dtype[np.float32]
        self.dense_words = 0 if topk_only else HEAD_ROWS
        self.result_words = self.dense_words + (BAND_ROWS * len(shims) if with_topk else 0)
        self.logits_type = np.ndarray[(self.result_words,), fp]
        uq = np.dtype[np.uint8]
        q2_group = Q2_GROUP_SIZES.get(quant)
        tile_bytes = q2_tile_bytes(q2_group) if q2_group else {"q6": 32 * 210, "q4": 5120}[quant]
        call_bytes = tile_bytes * CHUNKS_PER_CALL
        self.band_bytes = GROUPS * call_bytes
        self.weight_bytes = HEAD_ROWS // BAND_ROWS * self.band_bytes
        self.weights_type = np.ndarray[(self.weight_bytes,), uq]
        weight_ty = np.ndarray[(call_bytes,), uq]
        self.embedding_types = [np.ndarray[(EMBEDDING_WEIGHT_BYTES,), uq],
                                np.ndarray[(EMBEDDING_POSITION_WORDS,), fp]]
        self.call_bytes = call_bytes
        activation_ty = np.ndarray[(3 * WIDTH,), fp]
        norm_ty = np.ndarray[(WIDTH,), fp]
        table_ty = np.ndarray[(2 * WIDTH + WIDTH // 4,), uq]
        logits_ty = np.ndarray[(BAND_ROWS,), fp]
        state_ty = np.ndarray[(16,), np.dtype[np.int32]]
        prep = ExternalFunction("whisper_layer_head_prepare", source_file=str(here / "layer.cc"),
                                arg_types=[activation_ty, table_ty, norm_ty], include_dirs=inc,
                                compile_flags=["-DVECMATH_COMPACT=1", "-DWHISPER_LAYER_HEAD_PREPARE",
                                               *(["-DGEMV_Q4_CONSISTENT_SUM=1"] if quant != "q6" else []),
                                               *([f"-DWHISPER_HEAD_Q2_WIDE_GROUP={q2_group}"] if q2_group and q2_group > 32 else []),
                                               *(["-DWHISPER_LAYER_DMA_ONLY=1"] if dma_only else [])])
        if quant == "q4":
            score_name = "whisper_head_q4_group"
            score_file = here / "head_q4.cc"
            flags = [f"-DGEMV_PER_CALL={CHUNKS_PER_CALL}", f"-DGEMV_PER_BAND={GROUPS * CHUNKS_PER_CALL}",
                     "-DGEMV_ROWSPLIT=4", *(["-DGEMV_NULL"] if dma_only else [])]
        elif q2_group:
            score_name = "whisper_head_q2_group"
            score_file = here / "head_q2.cc"
            flags = [f"-DLMHEAD_PER_CALL={CHUNKS_PER_CALL}", f"-DLMHEAD_K={WIDTH}",
                     f"-DLMHEAD_Q2_GROUP={q2_group}", *(["-DGEMV_NULL"] if dma_only else [])]
        else:
            score_name = "lm_head_q6_k_group"
            score_file = here.parent / "lm_head_q8/lm_head_q6_k.cc"
            flags = [f"-DLMHEAD_PER_CALL={CHUNKS_PER_CALL}", f"-DLMHEAD_K={WIDTH}",
                     *(["-DLMHEAD_NULL"] if dma_only else [])]
        score = ExternalFunction(score_name, source_file=str(score_file),
                                 arg_types=[weight_ty, table_ty, logits_ty, np.int32], include_dirs=inc,
                                 compile_flags=flags)

        if with_topk:
            select = ExternalFunction("whisper_head_topk", source_file=str(here / "head_topk.cc"),
                                      arg_types=[logits_ty, logits_ty, np.int32], include_dirs=inc,
                                      compile_flags=["-DVECMATH_COMPACT=1", f"-DWHISPER_VOCAB={VOCAB}",
                                                     f"-DWHISPER_TOP_K={HEAD_SHORTLIST}",
                                                     *(["-DWHISPER_LAYER_DMA_ONLY=1"] if dma_only else [])])

        if resident_embedding:
            embed = ExternalFunction("whisper_head_embedding_part", source_file=str(here / "head_embedding.cc"),
                                     arg_types=[weight_ty, activation_ty, logits_ty, np.int32], include_dirs=inc,
                                     compile_flags=["-DVECMATH_COMPACT=1", "-Os"] +
                                     (["-DWHISPER_LAYER_DMA_ONLY"] if dma_only else []))

        def vocabulary(w_in, x_in, y_out, x, table, norm, bands, prepare, multiply, *selection):
            prepare(x, table, norm)
            x_in.release(1)
            if with_topk:
                rank, heap, first_token, *scratch = selection
                rank(heap, heap, -1)
            for band in range_(bands):
                y = scratch[0] if topk_only else y_out.acquire(1)
                for g in range_(GROUPS):
                    w = w_in.acquire(1)
                    multiply(w, table, y, g)
                    w_in.release(1)
                if with_topk:
                    rank(y, heap, arith.index_cast(IntegerType.get_signless(32), first_token + band * BAND_ROWS))
                if not topk_only:
                    y_out.release(1)
            if with_topk:
                y = y_out.acquire(1)
                rank(y, heap, -2)
                y_out.release(1)

        def worker(w_in, x_in, y_out, table, norm, counters, bands, prepare, multiply, *extra):
            x = x_in.acquire(1)
            vocabulary(w_in, x_in, y_out, x, table, norm, bands, prepare, multiply, *extra)

        def embedding_worker(w_in, x_in, y_out, table, norm, counters, bands, prepare, multiply, embed_part):
            x = x_in.acquire(1)
            i32 = IntegerType.get_signless(32)
            flag = arith.bitcast(i32, x[WIDTH + 1])
            route = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, flag, arith.constant(i32, EMBEDDING_MARKER)),
                             has_else=True)
            with InsertionPoint(route.then_block):
                for packet in range_(3):
                    w = w_in.acquire(1)
                    for half in range_(4):
                        part = packet * 4 + half
                        branch = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, part, arith.constant(part.type, 10)))
                        with InsertionPoint(branch.then_block):
                            y = y_out.acquire(1)
                            embed_part(w, x, y, arith.index_cast(i32, part))
                            y_out.release(1)
                            scf.YieldOp([])
                    w_in.release(1)
                x_in.release(1)
                scf.YieldOp([])
            with InsertionPoint(route.else_block):
                vocabulary(w_in, x_in, y_out, x, table, norm, bands, prepare, multiply)
                scf.YieldOp([])

        first_token = 0
        for col, shim in enumerate(shims):
            core = Tile(col, 4, tile_type=AIETileType.CoreTile)
            w_port = ShimPort(shim, core, 0, 8, f"in0_{col}", declare=False)
            x_port = ShimPort(shim, core, 1, 9, f"in1_{col}", declare=False)
            y_port = ShimPort(shim, core, 0, 12, f"out0_{col}", outgoing=True, declare=False)
            counters = Buffer(state_ty, initial_value=np.zeros(16, np.int32))
            suffix = f"{col}_0"
            w = CoreQueue(core, weight_ty, 2, counters, 0, f"head_weights_{suffix}")
            x = CoreQueue(core, activation_ty, 1, counters, 1, f"head_activation_{suffix}")
            y = CoreQueue(core, logits_ty, 2, counters, 2, f"head_logits_{suffix}", outgoing=True)
            self.cores.append((core, (w, x, y), [(0, w_port), (1, x_port), (0, y_port)]))
            fn = embedding_worker if resident_embedding and col == 0 else worker
            self.workers.append(Worker(fn, [w, x, y, Buffer(table_ty), Buffer(norm_ty), counters,
                                             self.counts[col], prep, score,
                                             *([embed] if fn is embedding_worker else []),
                                             *([select, Buffer(logits_ty), first_token] if with_topk else []),
                                             *([Buffer(logits_ty)] if topk_only else [])],
                                       tile=core, stack_size=0x1000))
            first_token += self.counts[col] * BAND_ROWS

    def attach(self, runtime):
        for core, queues, ports in self.cores:
            wire_core(runtime, core, queues, ports)

    def embed(self, weights, positions, arena, arena_words):
        group = TaskGroup()
        w_port, x_port, y_port = (port for _, port in self.cores[0][2])
        w_port.fill(weights, span(EMBEDDING_WEIGHT_BYTES, 0, 3 * self.call_bytes), group)
        x_port.fill(positions, span(EMBEDDING_POSITION_WORDS, 0, 3 * WIDTH), group)
        y_port.drain(arena, TensorAccessPattern((1, arena_words), 0,
                                               [1, 1, WIDTH // BAND_ROWS, BAND_ROWS],
                                               [0, 0, BAND_ROWS, 1]), wait=True, group=group)
        group.finish()

    def emit(self, weights, workspace, logits, arena_words, hidden_offset):
        group = TaskGroup()
        first_band = 0
        for col, (bands, (_, _, ports)) in enumerate(zip(self.counts, self.cores, strict=True)):
            w_port, x_port, y_port = (port for _, port in ports)
            w_port.fill(weights, span(self.weight_bytes, first_band * self.band_bytes, bands * self.band_bytes), group)
            x_port.fill(workspace, span(arena_words, hidden_offset, 3 * WIDTH), group)
            if not self.topk_only:
                target = TensorAccessPattern((1, self.result_words), first_band * BAND_ROWS,
                                             [1, 1, bands, BAND_ROWS], [0, 0, BAND_ROWS, 1])
                y_port.drain(logits, target, wait=True, group=group)
            if self.with_topk:
                summary = span(self.result_words, self.dense_words + col * BAND_ROWS, BAND_ROWS)
                y_port.drain(logits, summary, wait=True, group=group)
            first_band += bands
        group.finish()
