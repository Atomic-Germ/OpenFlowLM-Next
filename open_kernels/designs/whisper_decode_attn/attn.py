"""Whisper Turbo single-query attention probe for 20 heads of width 64."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction

from geometry import (BLOCKS, COLUMNS, HEADS, KV_BLOCK_ELEMS, KV_ROWS, OUTPUT_FLOATS, QUERY_FLOATS,
                      SELF_BLOCKS, WIDTH)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs  # noqa: E402



@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_decode_attn(queries: In, cache: In, output: Out, *, cache_blocks: CompileTime[int],
                        srchash: CompileTime[int] = 0):
    query_ty = np.ndarray[(QUERY_FLOATS,), np.dtype[np.float32]]
    kv_ty = np.ndarray[(KV_BLOCK_ELEMS,), np.dtype[bfloat16]]
    value_ty = np.ndarray[(WIDTH,), np.dtype[np.float32]]
    output_ty = np.ndarray[(OUTPUT_FLOATS,), np.dtype[np.float32]]
    history_ty = np.ndarray[(KV_ROWS,), np.dtype[np.float32]]
    split_ty = np.ndarray[(2 * WIDTH,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16,), np.dtype[np.float32]]
    control_ty = np.ndarray[(16,), np.dtype[np.int32]]
    source = str(HERE / "attn.cc")
    inc = include_dirs()
    flags = ["-DVECMATH_COMPACT=1"]
    init = ExternalFunction("whisper_decode_attn_init", source_file=source,
                            arg_types=[query_ty, split_ty, value_ty, state_ty, control_ty],
                            include_dirs=inc, compile_flags=flags + ["-DWHISPER_ATTN_INIT=1"])
    block = ExternalFunction("whisper_decode_attn_block", source_file=source,
                             arg_types=[kv_ty, split_ty, value_ty, state_ty, history_ty, np.int32],
                             include_dirs=inc, compile_flags=flags + ["-DWHISPER_ATTN_BLOCK=1"])
    finish = ExternalFunction("whisper_decode_attn_finish", source_file=source,
                              arg_types=[value_ty, state_ty, history_ty, output_ty],
                              include_dirs=inc, compile_flags=flags + ["-DWHISPER_ATTN_FINISH=1"])

    def run_heads(count):
        def core(q_in, kv_in, out, q_split, weighted, state, control, history, init_head, update, finish_head):
            for _ in range_(count):
                q = q_in.acquire(1)
                init_head(q, q_split, weighted, state, control)
                q_in.release(1)
                for block_index in range_(control[0]):
                    kv = kv_in.acquire(1)
                    update(kv, q_split, weighted, state, history, block_index)
                    kv_in.release(1)
                dst = out.acquire(1)
                finish_head(weighted, state, history, dst)
                out.release(1)
        return core

    counts = [HEADS // COLUMNS + (col < HEADS % COLUMNS) for col in range(COLUMNS)]
    query_prods, cache_prods, output_cons, workers = [], [], [], []
    for col, count in enumerate(counts):
        q = ObjectFifo(query_ty, name=f"q{col}", depth=2)
        kv = ObjectFifo(kv_ty, name=f"kv{col}", depth=2)
        dst = ObjectFifo(output_ty, name=f"out{col}", depth=2)
        query_prods.append(q.prod())
        cache_prods.append(kv.prod())
        output_cons.append(dst.cons())
        workers.append(Worker(run_heads(count), fn_args=[q.cons(), kv.cons(), dst.prod(),
                               Buffer(split_ty), Buffer(value_ty), Buffer(state_ty), Buffer(control_ty),
                               Buffer(history_ty),
                               init, block, finish],
                              tile=Tile(col, 2), stack_size=0x1000))

    def span(total, offset, length):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, length], [0, 0, 0, 1])

    def sequence(q, kv, dst, qp, kp, oc):
        pipe = Pipeline(2)
        first = 0
        starts = []
        for col, count in enumerate(counts):
            starts.append(first)
            pipe.drain(oc[col], dst, span(HEADS * OUTPUT_FLOATS, first * OUTPUT_FLOATS, count * OUTPUT_FLOATS))
            pipe.fill(qp[col], q, span(HEADS * QUERY_FLOATS, first * QUERY_FLOATS, count * QUERY_FLOATS))
            first += count
        head_elems = cache_blocks * KV_BLOCK_ELEMS
        for local_head in range(max(counts)):
            for col, count in enumerate(counts):
                if local_head < count:
                    head = starts[col] + local_head
                    pipe.fill(kp[col], kv, span(HEADS * BLOCKS * KV_BLOCK_ELEMS, head * head_elems, head_elems))
        pipe.finish()

    runtime = Runtime(sequence, [np.ndarray[(HEADS * QUERY_FLOATS,), np.dtype[np.float32]],
                                 np.ndarray[(HEADS * BLOCKS * KV_BLOCK_ELEMS,), np.dtype[bfloat16]],
                                 np.ndarray[(HEADS * OUTPUT_FLOATS,), np.dtype[np.float32]],
                                 query_prods, cache_prods, output_cons])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = whisper_decode_attn
_source = (HERE / 'attn.cc').read_bytes() + (HERE.parents[1] / 'include' / 'vecmath.h').read_bytes()
_cache_blocks = int(os.environ.get('WHISPER_DECODER_ATTN_BLOCKS', BLOCKS))
if _cache_blocks not in (SELF_BLOCKS, BLOCKS):
    raise ValueError('Whisper attention supports the 448-position self and 1500-position cross streams')
SPECIALIZE = {'cache_blocks': _cache_blocks, 'srchash': int(hashlib.sha1(_source).hexdigest()[:8], 16)}
