"""Measure the compressed byte count without storing the zlib stream."""
import os
from pathlib import Path
import sys
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
import aie.iron as iron
from aie.iron import Buffer, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ironutil import Pipeline

@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def deflate(bytes_in: In, sizes_out: Out):
    packet = np.ndarray[(4304,), np.dtype[np.uint32]]
    history = np.ndarray[(15360,), np.dtype[np.uint16]]
    normalized = np.ndarray[(15360,), np.dtype[np.uint8]]
    result = np.ndarray[(32,), np.dtype[np.uint32]]
    f = ExternalFunction("whisper_adaptive_deflate", source_file=str(HERE/"deflate.cc"),
                         arg_types=[packet, history, history, normalized, result], compile_flags=["-O2"] +
                         (["-DWHISPER_DEFLATE_DMA_ONLY=1"] if os.environ.get("WHISPER_DEFLATE_DMA_ONLY") else []))
    incoming = ObjectFifo(packet, name="payload", depth=1)
    outgoing = ObjectFifo(result, name="sizes", depth=1)

    def core(data, previous, orders, normalized, result, count):
        payload = data.acquire(1)
        measured = result.acquire(1)
        count(payload, previous, orders, normalized, measured)
        result.release(1)
        data.release(1)

    def sequence(payload, output, src, dst):
        def span(size):
            return TensorAccessPattern((1, size), 0, [1,1,1,size], [0,0,0,1])
        runtime = Pipeline(2)
        runtime.fill(src, payload, span(4304))
        runtime.drain(dst, output, span(32))
        runtime.finish()

    worker = Worker(core, [incoming.cons(), Buffer(history, name="lz_previous", tile=Tile(0,2)),
                           Buffer(history, name="lz_order", tile=Tile(0,3)),
                           Buffer(normalized, name="utf8_normalized", tile=Tile(0,3)), outgoing.prod(), f],
                    tile=Tile(0, 2), stack_size=0x1800)
    runtime = Runtime(sequence, [packet, result, incoming.prod(tile=Tile(0, 0)), outgoing.cons(tile=Tile(0, 0))])
    return Program(iron.get_current_device(), runtime, workers=[worker]).resolve_program()

DESIGN = deflate
SPECIALIZE = {}
