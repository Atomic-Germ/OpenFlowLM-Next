"""Per-head token z-score and reflective median filter for Whisper alignment."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs

HEADS = 6
PADDED_FRAMES = 1504
MAX_TOKENS = 448
TILE_TOKENS = 16


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_alignment_scores(probabilities: In, parameters: In, scores: Out, *,
                             extent: CompileTime[int]):
    row = np.ndarray[(PADDED_FRAMES,), np.dtype[np.float32]]
    config = np.ndarray[(16,), np.dtype[np.int32]]
    scratch = np.ndarray[(PADDED_FRAMES + 64,), np.dtype[np.float32]]
    matrix = np.ndarray[(MAX_TOKENS * HEADS * PADDED_FRAMES,), np.dtype[np.float32]]
    cpp = ExternalFunction("whisper_scores_start", source_file=str(HERE / "scores.cc"),
                           arg_types=[row, config, row, row], include_dirs=include_dirs(),
                           compile_flags=["-DVECMATH_COMPACT=1"])
    obj = cpp.object_file_name
    kernels = [cpp, Kernel("whisper_scores_mean", obj, [row, row, config, np.int32]),
               Kernel("whisper_scores_var", obj, [row, row, row, config, np.int32]),
               Kernel("whisper_scores_finish_mean", obj, [row, config]),
               Kernel("whisper_scores_finish_var", obj, [row, config]),
               Kernel("whisper_scores_filter", obj, [row, row, row, config, scratch, row])]

    def core(inputs, outputs, geometry, mean, variance, temp, start, add, square,
             average, inv_std, filter):
        header = inputs.acquire(1)
        start(header, geometry, mean, variance)
        inputs.release(1)
        for t in range_(geometry[3]):
            x = inputs.acquire(1)
            add(x, mean, geometry, t)
            inputs.release(1)
        average(mean, geometry)
        for t in range_(geometry[3]):
            x = inputs.acquire(1)
            square(x, mean, variance, geometry, t)
            inputs.release(1)
        inv_std(variance, geometry)
        for _ in range_(geometry[3]):
            x = inputs.acquire(1)
            result = outputs.acquire(1)
            filter(x, mean, variance, geometry, temp, result)
            outputs.release(1)
            inputs.release(1)

    workers, reads, writes = [], [], []
    for head in range(HEADS):
        shim = Tile(head, 0)
        inputs = ObjectFifo(row, name=f"alignment_probabilities_{head}", depth=2)
        outputs = ObjectFifo(row, name=f"alignment_scores_{head}", depth=2)
        reads.append(inputs.prod(tile=shim))
        writes.append(outputs.cons(tile=shim))
        workers.append(Worker(core, [inputs.cons(), outputs.prod(), Buffer(config), Buffer(row),
                                     Buffer(row), Buffer(scratch), *kernels],
                              tile=Tile(head, 2), stack_size=0x1000))

    def sequence(probabilities, parameters, scores, *ports):
        reads, writes = ports[:HEADS], ports[HEADS:]
        size = MAX_TOKENS * HEADS * PADDED_FRAMES
        pipe = Pipeline(3)
        for head in range(HEADS):
            pipe.fill(reads[head], parameters, TensorAccessPattern(
                (1, PADDED_FRAMES), 0, [1, 1, 2, PADDED_FRAMES // 2], [0, 0, PADDED_FRAMES // 2, 1]))
        for turn in range(3):
            for first in range(0, extent, TILE_TOKENS):
                count = min(TILE_TOKENS, extent - first)
                for head in range(HEADS):
                    tap = TensorAccessPattern(
                        (1, size), (first * HEADS + head) * PADDED_FRAMES,
                        [1, count, 2, PADDED_FRAMES // 2],
                        [0, HEADS * PADDED_FRAMES, PADDED_FRAMES // 2, 1])
                    if turn == 2:
                        pipe.drain(writes[head], scores, tap)
                    pipe.fill(reads[head], probabilities, tap)
        pipe.finish()

    runtime = Runtime(sequence, [matrix, row, matrix, *reads, *writes])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = whisper_alignment_scores
SPECIALIZE = {"extent": int(os.environ.get("WHISPER_ALIGNMENT_TOKENS", "32"))}
