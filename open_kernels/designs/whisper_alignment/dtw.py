"""Whisper alignment dynamic programming and traceback on one AIE tile."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.dialects import arith
from aie.ir import IntegerType
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker, Buffer, CompileTime
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs

WIDTH = 464
STRIDE = WIDTH + 16
CHUNK = 8
MAX_BLOCKS = 244
MAX_TOKENS = 448
PADDED_FRAMES = 1504
STRIPE = 8
SKEW_CORES = 7


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_dtw(scores: In, paths: Out, starts: Out, *, blocks: CompileTime[int], device_diagonals: CompileTime[bool] = False):
    # Distinct transfer lengths reuse the same tile program.
    score_type = np.ndarray[(WIDTH,), np.dtype[np.float32]]
    path_type = np.ndarray[(CHUNK * WIDTH,), np.dtype[np.uint16]]
    result_type = np.ndarray[(WIDTH,), np.dtype[np.int32]]
    state_type = np.ndarray[(3 * STRIDE,), np.dtype[np.float32]]
    cursor_type = np.ndarray[(16,), np.dtype[np.int32]]
    inputs = np.ndarray[(WIDTH * (1 + CHUNK * MAX_BLOCKS),), np.dtype[np.float32]]
    directions = np.ndarray[(WIDTH * CHUNK * MAX_BLOCKS,), np.dtype[np.uint16]]
    args = (
        ("start", [score_type, state_type, cursor_type, result_type]),
        ("diagonal", [score_type, state_type, cursor_type, path_type, np.int32]),
        ("trace", [path_type, cursor_type, result_type, np.int32]),
        ("result", [result_type, result_type]),
    )
    source = ExternalFunction("whisper_dtw_start", source_file=str(HERE / "dtw.cc"),
                              arg_types=args[0][1], include_dirs=include_dirs())
    functions = [source] + [
        Kernel(f"whisper_dtw_{name}", source.object_file_name, types)
        for name, types in args[1:]
    ]
    score = ObjectFifo(score_type, name="diagonal_score", depth=2)
    forward = ObjectFifo(path_type, name="forward_path", depth=2)
    reverse = ObjectFifo(path_type, name="reverse_path", depth=2)
    output = ObjectFifo(result_type, name="token_starts", depth=1)

    def core(scores, forward, reverse, out, states, cursor, starts, init, diagonal, trace, result):
        parameters = scores.acquire(1)
        init(parameters, states, cursor, starts)
        # The parameter row carries the transfer extent as raw float bits.
        # The tracker supplies the loop bound to the worker below.
        extent = cursor[4]
        scores.release(1)
        for _ in range_(extent):
            packet = forward.acquire(1)
            for row in range_(CHUNK):
                src = scores.acquire(1)
                diagonal(src, states, cursor, packet, row)
                scores.release(1)
            forward.release(1)
        for i in range_(extent):
            packet = reverse.acquire(1)
            trace(packet, cursor, starts, extent - 1 - i)
            reverse.release(1)
        dst = out.acquire(1)
        result(starts, dst)
        out.release(1)

    shim = Tile(0, 0)
    worker = Worker(core, [score.cons(), forward.prod(), reverse.cons(), output.prod(),
                           Buffer(state_type), Buffer(cursor_type), Buffer(result_type), *functions],
                    tile=Tile(0, 2), stack_size=0x1000)

    if device_diagonals:
        rows_type = np.ndarray[(MAX_TOKENS * PADDED_FRAMES,), np.dtype[np.float32]]
        strip_type = np.ndarray[(STRIPE * PADDED_FRAMES,), np.dtype[np.float32]]
        chunk_type = np.ndarray[(CHUNK * STRIPE,), np.dtype[np.float32]]
        transpose = ExternalFunction("whisper_alignment_diagonals", source_file=str(HERE / "skew.cc"),
                                    arg_types=[strip_type, score_type, chunk_type, np.int32, np.int32],
                                    include_dirs=include_dirs())

        def skew_core(rows, header, diagonals, counts, column, get_geometry, transpose):
            geometry = header.acquire(1)
            get_geometry(geometry, counts)
            i32 = IntegerType.get_signless(32)
            for stripe in range_(column, counts[1], SKEW_CORES):
                scores = rows.acquire(1)
                for block in range_(counts[0]):
                    dst = diagonals.acquire(1)
                    transpose(scores, geometry, dst, arith.index_cast(i32, stripe), arith.index_cast(i32, block))
                    diagonals.release(1)
                rows.release(1)
            header.release(1)

        read_bounds = Kernel("whisper_dtw_skew_bounds", source.object_file_name, [score_type, cursor_type])
        skew_ports, skew_workers = [], []
        for column in range(SKEW_CORES):
            skew_shim = Tile(column + 1, 0)
            scores = ObjectFifo(strip_type, name=f"alignment_strip_{column}", depth=1)
            header = ObjectFifo(score_type, name=f"alignment_meta_{column}", depth=1)
            output_diags = ObjectFifo(chunk_type, name=f"alignment_diags_{column}", depth=2)
            skew_ports.extend((scores.prod(tile=skew_shim), header.prod(tile=skew_shim), output_diags.cons(tile=skew_shim)))
            skew_workers.append(Worker(skew_core, [scores.cons(), header.cons(), output_diags.prod(),
                                                   Buffer(cursor_type), column, read_bounds, transpose],
                                       tile=Tile(column + 1, 2), stack_size=0x1000))

    def sequence(scores, paths, starts, *arguments):
        def span(total, offset, length):
            return TensorAccessPattern((1, total), offset, [1, 1, 1, length], [0, 0, 0, 1])

        total = WIDTH * CHUNK * MAX_BLOCKS
        runtime = Pipeline(2)
        if device_diagonals:
            rows, src, forward, reverse, dst, *ports = arguments
            stripes = min(MAX_TOKENS, blocks * CHUNK) // STRIPE
            for column in range(SKEW_CORES):
                runtime.fill(ports[3 * column + 1], scores, span(WIDTH + total, 0, WIDTH))
            for stripe in range(stripes):
                row, _, diagonals = ports[3 * (stripe % SKEW_CORES):3 * (stripe % SKEW_CORES) + 3]
                tap = TensorAccessPattern((1, WIDTH + total), WIDTH + 1 + stripe * STRIPE,
                                          [1, blocks, CHUNK, STRIPE], [0, CHUNK * WIDTH, WIDTH, 1])
                runtime.drain(diagonals, scores, tap)
                runtime.fill(row, rows, span(MAX_TOKENS * PADDED_FRAMES, stripe * STRIPE * PADDED_FRAMES,
                                             STRIPE * PADDED_FRAMES))
            runtime.finish()
        else:
            src, forward, reverse, dst = arguments
        runtime.fill(src, scores, span(WIDTH + total, 0, WIDTH + WIDTH * CHUNK * blocks))
        runtime.drain(forward, paths, span(total, 0, WIDTH * CHUNK * blocks))
        runtime.finish()
        runtime.drain(dst, starts, span(WIDTH, 0, WIDTH))
        # Each complete path chunk is read in reverse chunk order. AIE
        # traverses its rows backwards from local memory.
        for block in range(blocks - 1, -1, -1):
            runtime.fill(reverse, paths, span(total, block * WIDTH * CHUNK, WIDTH * CHUNK))
        runtime.finish()

    runtime = Runtime(sequence, [inputs, directions, result_type, *([rows_type] if device_diagonals else []),
                                 score.prod(tile=shim), forward.cons(tile=shim), reverse.prod(tile=shim),
                                 output.cons(tile=shim), *(skew_ports if device_diagonals else [])])
    return Program(iron.get_current_device(), runtime, workers=[worker, *(skew_workers if device_diagonals else [])]).resolve_program()


DESIGN = whisper_dtw
SPECIALIZE = {"blocks": int(os.environ.get("WHISPER_DTW_BLOCKS", "16")),
              "device_diagonals": os.environ.get("WHISPER_ALIGNMENT_DEVICE_DIAGONALS") == "1"}
