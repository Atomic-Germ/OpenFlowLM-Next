"""Build the resident Whisper decoder's INT8 cross-attention cache."""
from pathlib import Path
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs

LAYERS = 4
HEADS = 20
DIM = 64
ROWS = 1536
LIVE = 1500
COLS = 8
BLOCK = 32
CHUNK = 64
PROJECTIONS = 2 * LAYERS * HEADS * DIM

# The DDR cache and both output FIFOs use 16-bit words. Each cache record
# has space for two complete blocks of INT8 K and V, or one scale header.
BLOCK_WORDS = BLOCK * DIM
RECORD_WORDS = 2 * BLOCK_WORDS
HEAD_WORDS = RECORD_WORDS + (ROWS // BLOCK) * BLOCK_WORDS
CROSS_OFFSET = (1 + HEADS * 14 + 4) * RECORD_WORDS
LAYER_WORDS = CROSS_OFFSET + HEADS * HEAD_WORDS


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_xkv_pack(projection: In, bias: In, cache: Out):
    input_block = np.ndarray[(BLOCK * DIM,), np.dtype[np.float32]]
    bias_head = np.ndarray[(DIM,), np.dtype[np.float32]]
    code_block = np.ndarray[(BLOCK_WORDS // 2,), np.dtype[np.uint16]]
    scale_block = np.ndarray[(BLOCK,), np.dtype[np.uint16]]
    src = np.ndarray[(ROWS * PROJECTIONS,), np.dtype[np.float32]]
    params = np.ndarray[(PROJECTIONS,), np.dtype[np.float32]]
    dst = np.ndarray[(LAYERS * LAYER_WORDS,), np.dtype[np.uint16]]
    types = [input_block, bias_head, code_block, scale_block, np.int32, np.int32]
    core_op = ExternalFunction("whisper_pack_cross", source_file=str(HERE / "xkv_pack.cc"),
                               arg_types=types, include_dirs=include_dirs())
    pack = Kernel("whisper_pack_cross", core_op.object_file_name, types)

    def core(x, b, y, s, pack_block):
        for kind in range_(2):
            for _ in range_(LAYERS * HEADS // COLS):
                bh = b.acquire(1)
                for frame in range_(ROWS // BLOCK):
                    raw = x.acquire(1)
                    codes = y.acquire(1)
                    scales = s.acquire(1)
                    pack_block(raw, bh, codes, scales, kind, LIVE - frame * BLOCK)
                    s.release(1)
                    y.release(1)
                    x.release(1)
                b.release(1)

    xs, bs, ys, ss, workers = [], [], [], [], []
    for col in range(COLS):
        x = ObjectFifo(input_block, name=f"projection_{col}", depth=2)
        b = ObjectFifo(bias_head, name=f"bias_{col}", depth=2)
        y = ObjectFifo(code_block, name=f"codes_{col}", depth=2)
        s = ObjectFifo(scale_block, name=f"scales_{col}", depth=2)
        workers.append(Worker(core, [x.cons(), b.cons(), y.prod(), s.prod(), pack],
                              tile=Tile(col, 2), stack_size=0x1800))
        xs.append(x.prod(tile=Tile(col, 0)))
        bs.append(b.prod(tile=Tile(col, 0)))
        ys.append(y.cons(tile=Tile(col, 0)))
        ss.append(s.cons(tile=Tile(col, 0)))

    def sequence(x, b, y, *endpoints):
        xs, bs, ys, ss = [endpoints[i:i + COLS] for i in range(0, 4 * COLS, COLS)]
        pipe = Pipeline(3)
        for kind in range(2):
            for group in range(LAYERS * HEADS // COLS):
                for col in range(COLS):
                    layer, head = divmod(group * COLS + col, HEADS)
                    offset = ((2 * layer + kind) * HEADS + head) * DIM
                    base = layer * LAYER_WORDS + CROSS_OFFSET + head * HEAD_WORDS
                    pipe.drain(ys[col], y, TensorAccessPattern(
                        (1, LAYERS * LAYER_WORDS), base + RECORD_WORDS + kind * BLOCK_WORDS // 2,
                        [1, 1, ROWS // BLOCK, BLOCK_WORDS // 2], [0, 0, BLOCK_WORDS, 1]))
                    pipe.drain(ss[col], y, TensorAccessPattern(
                        (1, LAYERS * LAYER_WORDS), base + kind * ROWS,
                        [1, 1, 1, ROWS], [0, 0, 0, 1]))
                    pipe.fill(bs[col], b, TensorAccessPattern(
                        (1, PROJECTIONS), offset, [1, 1, 1, DIM], [0, 0, 0, 1]))
                    pipe.fill(xs[col], x, TensorAccessPattern(
                        (1, ROWS * PROJECTIONS), offset, [1, ROWS // CHUNK, CHUNK, DIM],
                        [0, CHUNK * PROJECTIONS, PROJECTIONS, 1]))
        pipe.finish()

    rt = Runtime(sequence, [src, params, dst, *xs, *bs, *ys, *ss])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = whisper_xkv_pack
SPECIALIZE = {}
