"""Pack QKV GEMM output into Whisper FlashAttention's BF16 head buffers."""
from pathlib import Path
import sys

import aie.iron as iron
import numpy as np
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from aie.helpers.taplib import TensorAccessPattern
from ml_dtypes import bfloat16

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs

ROWS = 1536
LIVE_ROWS = 1500
HEADS = 20
DIM = 64
WIDTH = HEADS * DIM
COLS = 4
CHUNK = 256
BLOCK = 8


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_qkv_pack(projection: In, bias: In, q: Out, k: Out, v: Out):
    src_block = np.ndarray[(BLOCK * DIM,), np.dtype[np.float32]]
    bias_head = np.ndarray[(DIM,), np.dtype[np.float32]]
    dst_block = np.ndarray[(BLOCK * DIM,), np.dtype[bfloat16]]
    src = np.ndarray[(ROWS * 3 * WIDTH,), np.dtype[np.float32]]
    params = np.ndarray[(3 * WIDTH,), np.dtype[np.float32]]
    dst = np.ndarray[(ROWS * WIDTH,), np.dtype[bfloat16]]
    pack_source = ExternalFunction(
        "whisper_qkv_pack", source_file=str(HERE / "qkv_pack.cc"),
        arg_types=[src_block, bias_head, dst_block, np.int32],
        include_dirs=include_dirs(), compile_flags=[f"-DPACK_ROWS={BLOCK}"],
    )

    pack = Kernel("whisper_qkv_pack", pack_source.object_file_name,
                  [src_block, bias_head, dst_block, np.int32])

    def compute(x, b, y, op):
        for _ in range_(3 * HEADS // COLS):
            bh = b.acquire(1)
            for i in range_((LIVE_ROWS + BLOCK - 1) // BLOCK):
                src_tile = x.acquire(1)
                dst_tile = y.acquire(1)
                op(src_tile, bh, dst_tile, LIVE_ROWS - i * BLOCK)
                y.release(1)
                x.release(1)
            for _ in range_((LIVE_ROWS + BLOCK - 1) // BLOCK, ROWS // BLOCK):
                src_tile = x.acquire(1)
                dst_tile = y.acquire(1)
                op(src_tile, bh, dst_tile, 0)
                y.release(1)
                x.release(1)
            b.release(1)

    xs, bs, ys, workers = [], [], [], []
    for col in range(COLS):
        x = ObjectFifo(src_block, name=f"projection_{col}", depth=2)
        b = ObjectFifo(bias_head, name=f"bias_{col}", depth=2)
        y = ObjectFifo(dst_block, name=f"packed_{col}", depth=2)
        workers.append(Worker(compute, [x.cons(), b.cons(), y.prod(), pack],
                              tile=Tile(col, 2)))
        xs.append(x.prod(tile=Tile(col, 0)))
        bs.append(b.prod(tile=Tile(col, 0)))
        ys.append(y.cons(tile=Tile(col, 0)))

    def sequence(x, b, q, k, v, *endpoints):
        xs, bs, ys = [endpoints[i:i + COLS] for i in range(0, 3 * COLS, COLS)]
        pipe = Pipeline(3)
        for projection_id, output in enumerate((q, k, v)):
            for group in range(HEADS // COLS):
                for col in range(COLS):
                    head = group * COLS + col
                    offset = projection_id * WIDTH + head * DIM
                    pipe.drain(ys[col], output, TensorAccessPattern(
                        (1, ROWS * WIDTH), head * ROWS * DIM,
                        [1, 1, 1, ROWS * DIM], [0, 0, 0, 1]))
                    pipe.fill(bs[col], b, TensorAccessPattern(
                        (1, 3 * WIDTH), offset, [1, 1, 1, DIM], [0, 0, 0, 1]))
                    pipe.fill(xs[col], x, TensorAccessPattern(
                        (1, ROWS * 3 * WIDTH), offset, [1, ROWS // CHUNK, CHUNK, DIM],
                        [0, CHUNK * 3 * WIDTH, 3 * WIDTH, 1]))
        pipe.finish()

    rt = Runtime(sequence, [src, params, dst, dst, dst, *xs, *bs, *ys])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = whisper_qkv_pack

SPECIALIZE = {}
