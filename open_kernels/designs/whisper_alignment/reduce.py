"""Accumulate the six Whisper alignment heads in model order."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs

HEADS = 6
PADDED_FRAMES = 1504
MAX_TOKENS = 448


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_alignment_reduce(heads: In, rows: Out, *, tokens: CompileTime[int]):
    row = np.ndarray[(PADDED_FRAMES,), np.dtype[np.float32]]
    matrix = np.ndarray[(MAX_TOKENS * HEADS * PADDED_FRAMES,), np.dtype[np.float32]]
    result = np.ndarray[(MAX_TOKENS * PADDED_FRAMES,), np.dtype[np.float32]]
    add = ExternalFunction("whisper_alignment_accumulate", source_file=str(HERE / "reduce.cc"),
                           arg_types=[row, row, np.int32], include_dirs=include_dirs())

    def core(src, dst, add):
        output = dst.acquire(1)
        first = src.acquire(1)
        add(first, output, 1)
        src.release(1)
        for _ in range_(HEADS - 1):
            head = src.acquire(1)
            add(head, output, 0)
            src.release(1)
        dst.release(1)

    score = ObjectFifo(row, name="filtered_head", depth=2)
    output = ObjectFifo(row, name="aggregate_scores", depth=2)
    worker = Worker(core, [score.cons(), output.prod(), add], tile=Tile(0, 2), stack_size=0x1000)

    def sequence(heads, rows, src, dst):
        def span(total, length):
            return TensorAccessPattern((1, total), 0, [1, 1, 1, length], [0, 0, 0, 1])

        pipe = Pipeline(2)
        pipe.drain(dst, rows, span(MAX_TOKENS * PADDED_FRAMES, tokens * PADDED_FRAMES))
        pipe.fill(src, heads, span(MAX_TOKENS * HEADS * PADDED_FRAMES, tokens * HEADS * PADDED_FRAMES))
        pipe.finish()

    shim = Tile(0, 0)
    runtime = Runtime(sequence, [matrix, result, score.prod(tile=shim), output.cons(tile=shim)])
    return Program(iron.get_current_device(), runtime, workers=[worker]).resolve_program()


DESIGN = whisper_alignment_reduce
SPECIALIZE = {"tokens": int(os.environ.get("WHISPER_ALIGNMENT_TOKENS", "32"))}
