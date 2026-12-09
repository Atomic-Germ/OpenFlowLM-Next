"""Probability selection on row five of the dense Whisper decoder."""
from pathlib import Path

from aie.dialects.aie import AIETileType
from aie.iron import Buffer, TaskGroup, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
import numpy as np

from head_tail import span
from packet_io import CoreQueue, ShimPort, wire_core

COLUMNS = 8
WORDS = 6528
RECORD = 32
TABLE = COLUMNS * RECORD

class SamplingTail:
    def __init__(self, shims, includes, transfer_only, resident_history=False):
        self.resident_history = resident_history
        f32 = np.dtype[np.float32]
        u32 = np.dtype[np.uint32]
        logits = np.ndarray[(WORDS,), f32]
        table = np.ndarray[(TABLE,), f32]
        record = np.ndarray[(RECORD,), f32]
        state = np.ndarray[(RECORD,), u32]
        self.types = [np.ndarray[(COLUMNS * WORDS,), f32], np.ndarray[(COLUMNS * TABLE,), f32],
                      np.ndarray[(2 * TABLE,), f32], np.ndarray[(TABLE,), f32]]
        source = Path(__file__).with_name("selection.cc")
        scan = ExternalFunction("whisper_sampling_scan", source_file=str(source),
                                arg_types=[logits, table, record, state, np.int32],
                                include_dirs=includes, compile_flags=["-DVECMATH_COMPACT=1", "-Oz", "-mllvm",
                                "-disable-early-ifcvt"] + (["-DWHISPER_SAMPLING_DMA_ONLY"] if transfer_only else []) +
                                (["-DWHISPER_SAMPLING_RESIDENT_HISTORY"] if resident_history else []))
        mass = Kernel("whisper_sampling_mass", scan.object_file_name, [logits, state, table, record, np.int32])
        choose = Kernel("whisper_sampling_choose", scan.object_file_name, [logits, state, table, record, np.int32])

        kernels = [scan, mass, choose]
        if resident_history:
            kernels.append(Kernel("whisper_sampling_advance", scan.object_file_name, [table, state]))

        def run(input_scores, parameters, output, state, counters, column, scan, mass, choose, *history):
            values = input_scores.acquire(1)
            metadata = parameters.acquire(1, slot=0 if resident_history else None)
            summaries = output.acquire(1)
            scan(values, metadata, summaries, state, column)
            output.release(1)
            parameters.release(1, advance=not resident_history)
            combined = parameters.acquire(1, slot=1 if resident_history else None)
            probabilities = output.acquire(1)
            mass(values, state, combined, probabilities, column)
            output.release(1)
            parameters.release(1, advance=not resident_history)
            combined_masses = parameters.acquire(1, slot=0 if resident_history else None)
            result = output.acquire(1)
            choose(values, state, combined_masses, result, column)
            output.release(1)
            parameters.release(1, advance=not resident_history)
            input_scores.release(1)
            if resident_history:
                selected = parameters.acquire(1, slot=1 if resident_history else None)
                history[0](selected, state)
                parameters.release(1, advance=not resident_history)

        self.workers = []
        self.cores = []
        for col, shim in enumerate(shims):
            core = Tile(col, 5, tile_type=AIETileType.CoreTile)
            counters = Buffer(np.ndarray[(16,), np.dtype[np.int32]], initial_value=np.zeros(16, np.int32))
            queues = (CoreQueue(core, logits, 1, counters, 0, f"sample_scores_{col}"),
                      CoreQueue(core, table, 2, counters, 1, f"sample_policy_{col}"),
                      CoreQueue(core, record, 2, counters, 2, f"sample_records_{col}", outgoing=True))
            ports = (
                (0, ShimPort(shim, core, 0, 13, f"in0_{col}", declare=False)),
                (1, ShimPort(shim, core, 1, 14, f"in1_{col}", declare=False)),
                (1, ShimPort(shim, core, 1, 15, f"out1_{col}", outgoing=True, declare=False)))
            self.cores.append((core, queues, ports))
            self.workers.append(Worker(run, [*queues, Buffer(state), counters, col, *kernels],
                                       tile=core, stack_size=0x1000))

    def attach(self, runtime):
        for core, queues, ports in self.cores:
            wire_core(runtime, core, queues, ports)

    def emit(self, scores, parameters, intermediate, selection):
        summaries = TaskGroup()
        for col, (_, _, ports) in enumerate(self.cores):
            src, ctrl, dst = (port for _, port in ports)
            dst.drain(intermediate, span(2 * TABLE, col * RECORD, RECORD), wait=True, group=summaries)
            ctrl.fill(parameters, span(COLUMNS * TABLE, col * TABLE, TABLE), summaries)
            src.fill(scores, span(COLUMNS * WORDS, col * WORDS, WORDS), summaries)
        summaries.finish()
        masses = TaskGroup()
        for col, (_, _, ports) in enumerate(self.cores):
            _, ctrl, dst = (port for _, port in ports)
            dst.drain(intermediate, span(2 * TABLE, TABLE + col * RECORD, RECORD), wait=True, group=masses)
            ctrl.fill(intermediate, span(2 * TABLE, 0, TABLE), masses)
        masses.finish()
        choose = TaskGroup()
        for col, (_, _, ports) in enumerate(self.cores):
            _, ctrl, dst = (port for _, port in ports)
            dst.drain(selection, span(TABLE, col * RECORD, RECORD), wait=True, group=choose)
            ctrl.fill(intermediate, span(2 * TABLE, TABLE, TABLE), choose)
        choose.finish()
        if self.resident_history:
            history = TaskGroup()
            for _, _, ports in self.cores:
                _, ctrl, _ = (port for _, port in ports)
                ctrl.fill(selection, span(TABLE, 0, TABLE), history, wait=True)
            history.finish()
