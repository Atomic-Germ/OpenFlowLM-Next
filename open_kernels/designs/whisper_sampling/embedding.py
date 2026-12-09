"""Form the next native GGUF embedding in the sampled decoder workspace."""
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline, include_dirs


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_sampling_embedding(weights: In, position_and_token: In, workspace: Out):
    weights_row = np.ndarray[(8400,), np.dtype[np.uint32]]
    position = np.ndarray[(1312,), np.dtype[np.float32]]
    output = np.ndarray[(1344,), np.dtype[np.float32]]
    slab_slot = np.ndarray[(9216,), np.dtype[np.uint32]]
    position_slot = np.ndarray[(2048,), np.dtype[np.float32]]
    arena = np.ndarray[(90880,), np.dtype[np.float32]]
    join = ExternalFunction("whisper_sampling_embedding", source_file=str(HERE / "sampling_embedding.cc"),
                            arg_types=[weights_row, position, output],
                            include_dirs=include_dirs() + [str(HERE.parent / "whisper_decoder_layer")],
                            compile_flags=["-DVECMATH_COMPACT=1", "-Os"])

    def core(native, positions, workspace, apply):
        coeff = native.acquire(1)
        position = positions.acquire(1)
        result = workspace.acquire(1)
        apply(coeff, position, result)
        workspace.release(1)
        positions.release(1)
        native.release(1)

    slab = ObjectFifo(weights_row, name="embedding_q6k", depth=1)
    positions = ObjectFifo(position, name="embedding_position", depth=1)
    activation = ObjectFifo(output, name="embedding_output", depth=1)
    worker = Worker(core, [slab.cons(), positions.cons(), activation.prod(), join],
                    tile=Tile(0, 2), stack_size=0x1000)

    def sequence(slab, position, arena, w, p, out):
        def first(total, length):
            return TensorAccessPattern((1, total), 0, [1, 1, 1, length], [0, 0, 0, 1])

        pipe = Pipeline(1)
        pipe.drain(out, arena, first(90880, 1344))
        pipe.fill(w, slab, first(9216, 8400))
        pipe.fill(p, position, first(2048, 1312))
        pipe.finish()

    shim = Tile(0, 0)
    runtime = Runtime(sequence, [slab_slot, position_slot, arena, slab.prod(tile=shim),
                                 positions.prod(tile=shim), activation.cons(tile=shim)])
    return Program(iron.get_current_device(), runtime, workers=[worker]).resolve_program()


DESIGN = whisper_sampling_embedding
SPECIALIZE = {}
