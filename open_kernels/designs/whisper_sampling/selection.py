"""Eight-column Whisper probability reduction and inverse-CDF sampling."""
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs

COLUMNS = 8
WORDS_PER_COLUMN = 6528
RECORD_WORDS = 32
TABLE_WORDS = COLUMNS * RECORD_WORDS


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_sampling(vocabulary: In, parameters: In, workspace: Out, selected: Out, *,
                     transfer_only: CompileTime[bool], resident_history: CompileTime[bool]):
    logit_row = np.ndarray[(WORDS_PER_COLUMN,), np.dtype[np.float32]]
    control = np.ndarray[(TABLE_WORDS,), np.dtype[np.float32]]
    collective = np.ndarray[(TABLE_WORDS,), np.dtype[np.float32]]
    state = np.ndarray[(RECORD_WORDS,), np.dtype[np.uint32]]
    record = np.ndarray[(RECORD_WORDS,), np.dtype[np.float32]]

    scan = ExternalFunction("whisper_sampling_scan", source_file=str(HERE / "selection.cc"),
                            arg_types=[logit_row, control, record, state, np.int32],
                            include_dirs=include_dirs(), compile_flags=["-DVECMATH_COMPACT=1", "-Oz", "-mllvm",
                                                             "-disable-early-ifcvt"] +
                            (["-DWHISPER_SAMPLING_DMA_ONLY"] if transfer_only else []) +
                            (["-DWHISPER_SAMPLING_RESIDENT_HISTORY"] if resident_history else []))
    mass = Kernel("whisper_sampling_mass", scan.object_file_name,
                  [logit_row, state, collective, record, np.int32])
    choose = Kernel("whisper_sampling_choose", scan.object_file_name,
                    [logit_row, state, collective, record, np.int32])

    advance = Kernel("whisper_sampling_advance", scan.object_file_name, [collective, state]) if resident_history else None

    def core(vocab, packets, out, state, column, scan, mass, choose, *history):
        logits = vocab.acquire(1)
        metadata = packets.acquire(1)
        stat = out.acquire(1)
        scan(logits, metadata, stat, state, column)
        out.release(1)
        packets.release(1)

        statistics = packets.acquire(1)
        sums = out.acquire(1)
        mass(logits, state, statistics, sums, column)
        out.release(1)
        packets.release(1)

        masses = packets.acquire(1)
        choice = out.acquire(1)
        choose(logits, state, masses, choice, column)
        out.release(1)
        packets.release(1)
        vocab.release(1)
        if resident_history:
            results = packets.acquire(1)
            history[0](results, state)
            packets.release(1)

    groups, ports, workers = [], [], []
    for column in range(COLUMNS):
        logit = ObjectFifo(logit_row, name=f"logits_{column}", depth=1)
        packets = ObjectFifo(control, name=f"collective_{column}", depth=2)
        output = ObjectFifo(record, name=f"results_{column}", depth=2)
        shim = Tile(column, 0)
        groups.append((logit.prod(tile=shim), packets.prod(tile=shim), output.cons(tile=shim)))
        ports.extend(groups[-1])
        kernels = [scan, mass, choose]
        if resident_history:
            kernels.append(advance)
        workers.append(Worker(core, [logit.cons(), packets.cons(), output.prod(), Buffer(state),
                                     column, *kernels], tile=Tile(column, 2), stack_size=0x1000))

    def sequence(vocabulary, params, work, selected, *ports):
        def span(total, offset, length):
            return TensorAccessPattern((1, total), offset, [1, 1, 1, length], [0, 0, 0, 1])

        pipe = Pipeline(2)
        for col in range(COLUMNS):
            src, ctrl, dst = ports[3 * col:3 * col + 3]
            pipe.drain(dst, work, span(2 * TABLE_WORDS, col * RECORD_WORDS, RECORD_WORDS))
            pipe.fill(ctrl, params, span(COLUMNS * TABLE_WORDS, col * TABLE_WORDS, TABLE_WORDS))
            pipe.fill(src, vocabulary, span(COLUMNS * WORDS_PER_COLUMN, col * WORDS_PER_COLUMN,
                                            WORDS_PER_COLUMN))
        pipe.finish()
        for col in range(COLUMNS):
            _, ctrl, dst = ports[3 * col:3 * col + 3]
            pipe.drain(dst, work, span(2 * TABLE_WORDS, TABLE_WORDS + col * RECORD_WORDS, RECORD_WORDS))
            pipe.fill(ctrl, work, span(2 * TABLE_WORDS, 0, TABLE_WORDS))
        pipe.finish()
        for col in range(COLUMNS):
            _, ctrl, dst = ports[3 * col:3 * col + 3]
            pipe.drain(dst, selected, span(TABLE_WORDS, col * RECORD_WORDS, RECORD_WORDS))
            pipe.fill(ctrl, work, span(2 * TABLE_WORDS, TABLE_WORDS, TABLE_WORDS))
        pipe.finish()
        if resident_history:
            for col in range(COLUMNS):
                _, ctrl, _ = ports[3 * col:3 * col + 3]
                pipe.fill(ctrl, selected, span(TABLE_WORDS, 0, TABLE_WORDS))
            pipe.finish()

    vocab = np.ndarray[(COLUMNS * WORDS_PER_COLUMN,), np.dtype[np.float32]]
    params = np.ndarray[(COLUMNS * TABLE_WORDS,), np.dtype[np.float32]]
    work = np.ndarray[(2 * TABLE_WORDS,), np.dtype[np.float32]]
    runtime = Runtime(sequence, [vocab, params, work, collective, *ports])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = whisper_sampling
SPECIALIZE = {
    "transfer_only": os.environ.get("WHISPER_SAMPLING_DMA_ONLY") == "1",
    "resident_history": os.environ.get("WHISPER_SAMPLING_RESIDENT_HISTORY") == "1",
}
