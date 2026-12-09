"""Read sampled ByteLevel pieces from their device-resident position records."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline

POSITIONS, POSITION_WORDS = 448, 4096
PIECE_OFFSET, PIECE_WORDS = 3840, 10
POLICY_WORDS = 16 + POSITIONS
RESULT_WORDS = 32
CAPACITY = 15360


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def adaptive_records(scores: In, decision: Out, position_slots: In):
    u32 = np.dtype[np.uint32]
    packet = np.ndarray[(POLICY_WORDS,), u32]
    slots = np.ndarray[((POSITIONS + 1) * POSITION_WORDS,), u32]
    records = np.ndarray[(POSITIONS * PIECE_WORDS,), u32]
    history = np.ndarray[(CAPACITY,), np.dtype[np.uint16]]
    text = np.ndarray[(CAPACITY,), np.dtype[np.uint8]]
    result = np.ndarray[(RESULT_WORDS,), u32]
    apply = ExternalFunction("whisper_adaptive_records", source_file=str(HERE/"deflate.cc"),
                             arg_types=[packet, records, history, history, text, text, result],
                             compile_flags=["-O2"] +
                             (["-DWHISPER_DEFLATE_DMA_ONLY"] if os.environ.get("WHISPER_DEFLATE_DMA_ONLY") else []))
    inputs = ObjectFifo(packet, name="adaptive_scores", depth=1)
    pieces = ObjectFifo(records, name="position_pieces", depth=1)
    outgoing = ObjectFifo(result, name="adaptive_result", depth=1)

    def core(data, pieces, previous, order, raw, normalized, output, apply):
        metadata = data.acquire(1)
        byte_pieces = pieces.acquire(1)
        measured = output.acquire(1)
        apply(metadata, byte_pieces, previous, order, raw, normalized, measured)
        output.release(1)
        pieces.release(1)
        data.release(1)

    def sequence(scores, output, positions, src, text, dst):
        def span(size):
            return TensorAccessPattern((1, size), 0, [1, 1, 1, size], [0, 0, 0, 1])
        runtime = Pipeline(3)
        runtime.fill(src, scores, span(POLICY_WORDS))
        runtime.fill(text, positions, TensorAccessPattern(
            (1, (POSITIONS + 1) * POSITION_WORDS), PIECE_OFFSET,
            [1, 7, 64, PIECE_WORDS], [0, 64 * POSITION_WORDS, POSITION_WORDS, 1],
        ))
        runtime.drain(dst, output, span(RESULT_WORDS))
        runtime.finish()

    local, neighbor, shim = Tile(0, 2), Tile(0, 3), Tile(0, 0)
    worker = Worker(core, [
        inputs.cons(), pieces.cons(), Buffer(history, name="lz_previous", tile=local),
        Buffer(history, name="lz_order", tile=neighbor),
        Buffer(text, name="raw_text", tile=neighbor),
        Buffer(text, name="normalized_text", tile=neighbor), outgoing.prod(), apply,
    ], tile=local, stack_size=0x1800)
    runtime = Runtime(sequence, [packet, result, slots, inputs.prod(tile=shim),
                                 pieces.prod(tile=shim), outgoing.cons(tile=shim)])
    return Program(iron.get_current_device(), runtime, workers=[worker]).resolve_program()


DESIGN = adaptive_records
SPECIALIZE = {}
