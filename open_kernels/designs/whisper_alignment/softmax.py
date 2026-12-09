"""Batch normalization of the six Whisper alignment score heads."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs

HEADS = 6
PADDED_FRAMES = 1504
MAX_TOKENS = 448
TILE_TOKENS = 16


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_alignment_softmax(logits: In, probabilities: Out, *, tokens: CompileTime[int], capture: CompileTime[bool] = False):
    row = np.ndarray[(PADDED_FRAMES,), np.dtype[np.float32]]
    matrix = np.ndarray[(MAX_TOKENS * HEADS * PADDED_FRAMES,), np.dtype[np.float32]]
    stride = 2048 if capture else PADDED_FRAMES
    input_words = MAX_TOKENS * HEADS * stride
    input_matrix = np.ndarray[(input_words,), np.dtype[np.float32]]
    normalize = ExternalFunction("whisper_alignment_softmax", source_file=str(HERE / "softmax.cc"),
                                 arg_types=[row, row], include_dirs=include_dirs(),
                                 compile_flags=["-DVECMATH_COMPACT=1"])

    def core(src, dst, apply):
        score = src.acquire(1)
        result = dst.acquire(1)
        apply(score, result)
        dst.release(1)
        src.release(1)

    inputs, outputs, workers = [], [], []
    for head in range(HEADS):
        shim = Tile(head, 0)
        source = ObjectFifo(row, name=f"alignment_logits_{head}", depth=2)
        result = ObjectFifo(row, name=f"alignment_probs_{head}", depth=2)
        inputs.append(source.prod(tile=shim))
        outputs.append(result.cons(tile=shim))
        workers.append(Worker(core, [source.cons(), result.prod(), normalize],
                              tile=Tile(head, 2), stack_size=0x1000))

    def sequence(logits, probabilities, *ports):
        reads, writes = ports[:HEADS], ports[HEADS:]
        pipe = Pipeline(3)
        size = MAX_TOKENS * HEADS * PADDED_FRAMES
        for first in range(0, tokens, TILE_TOKENS):
            count = min(TILE_TOKENS, tokens - first)
            for head in range(HEADS):
                tap = TensorAccessPattern(
                    (1, size), (first * HEADS + head) * PADDED_FRAMES,
                    [1, count, 2, PADDED_FRAMES // 2],
                    [0, HEADS * PADDED_FRAMES, PADDED_FRAMES // 2, 1])
                pipe.drain(writes[head], probabilities, tap)
                source_tap = TensorAccessPattern(
                    (1, input_words), (first * HEADS + head) * stride,
                    [1, count, 2, PADDED_FRAMES // 2],
                    [0, HEADS * stride, PADDED_FRAMES // 2, 1])
                pipe.fill(reads[head], logits, source_tap)
        pipe.finish()

    runtime = Runtime(sequence, [input_matrix, matrix, *inputs, *outputs])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = whisper_alignment_softmax
SPECIALIZE = {"tokens": int(os.environ.get("WHISPER_ALIGNMENT_TOKENS", "32")),
              "capture": os.environ.get("WHISPER_ALIGNMENT_CAPTURE") == "1"}
