"""Pack the Whisper encoder's normalized BF16 activations on the device."""
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.iron import In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs

HERE = Path(__file__).resolve().parent
M, K = 1536, 1280
COLS, ROWS = 8, 4
TM, TK = 96, 64
K_TILES = K // TK
M_TILES_PER_COL = M // (COLS * TM)
A_TILE = TM * TK
P_TILE = TM * TK * 9 // 32  # 32-bit words

@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def pack_fc1_activation(a: In, packed: Out):
    input_tile = np.ndarray[(A_TILE,), np.dtype[np.int16]]
    output_tile = np.ndarray[(P_TILE,), np.dtype[np.uint32]]
    input_plane = np.ndarray[(M*K,), np.dtype[np.int16]]
    output_plane = np.ndarray[(M*K*9//32,), np.dtype[np.uint32]]
    ingress_type = np.ndarray[(ROWS*A_TILE,), np.dtype[np.int16]]
    egress_type = np.ndarray[(ROWS*P_TILE,), np.dtype[np.uint32]]
    pack = ExternalFunction("whisper_pack_fc1_activation", source_file=str(HERE / "pack.cc"),
                            arg_types=[input_tile, output_tile], include_dirs=_include_dirs())

    def core(rx, tx, convert):
        for _ in range_(M_TILES_PER_COL * K_TILES // ROWS):
            data = rx.acquire(1)
            result = tx.acquire(1)
            convert(data, result)
            tx.release(1)
            rx.release(1)

    workers, readers, writers = [], [], []
    for col in range(COLS):
        source = ObjectFifo(ingress_type, name=f"input_{col}", depth=2)
        sink = ObjectFifo(egress_type, name=f"output_{col}", depth=2)
        # Two 8-row blocks for each K step are adjacent inside a row pair.
        layout = [(TM // 16, 16 * TK), (TK // 8, 8), (16, TK), (8, 1)]
        x = source.cons().split([r*A_TILE for r in range(ROWS)], tile=Tile(col,1),
                                obj_types=[input_tile]*ROWS, dims_to_stream=[layout]*ROWS)
        y = sink.prod().join([r*P_TILE for r in range(ROWS)], tile=Tile(col,1),
                             obj_types=[output_tile]*ROWS)
        readers.append(source.prod(tile=Tile(col,0)))
        writers.append(sink.cons(tile=Tile(col,0)))
        for row in range(ROWS):
            workers.append(Worker(core, [x[row].cons(), y[row].prod(), pack], tile=Tile(col,2+row)))

    def sequence(a, packed, *endpoints):
        for group in range(M_TILES_PER_COL):
            tasks = TaskGroup()
            for col in range(COLS):
                tile = col * M_TILES_PER_COL + group
                endpoints[col].fill(a, offset=tile*TM*K, sizes=[K_TILES, TM, TK],
                                    strides=[TK,K,1], group=tasks)
                endpoints[COLS+col].drain(packed, offset=tile*K_TILES*P_TILE,
                                        sizes=[K_TILES,TM,TK*9//32],
                                        strides=[P_TILE,TK*9//32,1], group=tasks, wait=True)
            tasks.finish()

    runtime = Runtime(sequence, [input_plane,output_plane,*readers,*writers])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()

DESIGN = pack_fc1_activation
SPECIALIZE = {}
