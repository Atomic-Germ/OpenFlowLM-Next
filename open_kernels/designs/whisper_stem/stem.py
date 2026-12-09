"""Whisper Turbo convolution activations and the Conv1-to-Conv2 layout."""
from pathlib import Path
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, In, Out, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from ml_dtypes import bfloat16

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs

ROWS = 1536
LIVE = 1500
WIDTH = 1280
COLS = 8
PART = ROWS // COLS

F32_ROW = np.ndarray[(WIDTH,), np.dtype[np.float32]]
BF16_ROW = np.ndarray[(WIDTH,), np.dtype[bfloat16]]
F32_MATRIX = np.ndarray[(ROWS * WIDTH,), np.dtype[np.float32]]


def flat(total, offset, count):
    return TensorAccessPattern((1, total), offset, [1, 1, 1, count], [0, 0, 0, 1])


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def conv1_pack(projection: In, bias: In, im2col: Out):
    pair = np.ndarray[(2 * WIDTH,), np.dtype[np.float32]]
    window = np.ndarray[(3 * WIDTH,), np.dtype[bfloat16]]
    seed_types = [pair, F32_ROW, BF16_ROW]
    source = ExternalFunction(
        "whisper_stem_previous", source_file=str(HERE / "conv1_pack.cc"),
        arg_types=seed_types, include_dirs=[str(HERE), *include_dirs()],
    )
    seed = Kernel("whisper_stem_previous", source.object_file_name, seed_types)
    seed_zero = Kernel("whisper_stem_zero_previous", source.object_file_name, [BF16_ROW])
    pack = Kernel("whisper_stem_pack", source.object_file_name,
                  [pair, F32_ROW, BF16_ROW, window])
    pad = Kernel("whisper_stem_zero_pack", source.object_file_name, [window])

    def core(x, b, y, prev, has_left, live, operations):
        params = b.acquire(1)
        if has_left:
            previous_pair = x.acquire(1)
            seed(previous_pair, params, prev)
            x.release(1)
        else:
            seed_zero(prev)
        for _ in range_(live):
            projected = x.acquire(1)
            out = y.acquire(1)
            pack(projected, params, prev, out)
            y.release(1)
            x.release(1)
        b.release(1)
        if live < PART:
            for _ in range_(PART - live):
                out = y.acquire(1)
                pad(out)
                y.release(1)

    xs, bs, ys, workers = [], [], [], []
    for col in range(COLS):
        x = ObjectFifo(pair, name=f"pair_{col}", depth=2)
        b = ObjectFifo(F32_ROW, name=f"bias_{col}", depth=1)
        y = ObjectFifo(window, name=f"im2col_{col}", depth=2)
        live = min(PART, LIVE - col * PART)
        workers.append(Worker(core, [x.cons(), b.cons(), y.prod(), Buffer(BF16_ROW), col > 0,
                                     live, [seed, seed_zero, pack, pad]],
                              tile=Tile(col, 2), stack_size=0x1000))
        xs.append(x.prod(tile=Tile(col, 0)))
        bs.append(b.prod(tile=Tile(col, 0)))
        ys.append(y.cons(tile=Tile(col, 0)))

    def sequence(p, b, y, *endpoints):
        xs, bs, ys = [endpoints[i:i + COLS] for i in range(0, 3 * COLS, COLS)]
        pipe = Pipeline(3)
        for col in range(COLS):
            start = col * PART
            end = min(start + PART, LIVE)
            first = max(0, start - 1)
            pipe.drain(ys[col], y, flat(ROWS * 3 * WIDTH, start * 3 * WIDTH, PART * 3 * WIDTH))
            pipe.fill(bs[col], b, flat(WIDTH, 0, WIDTH))
            pipe.fill(xs[col], p, flat(2 * ROWS * WIDTH, first * 2 * WIDTH,
                                      (end - first) * 2 * WIDTH))
        pipe.finish()

    src = np.ndarray[(2 * ROWS * WIDTH,), np.dtype[np.float32]]
    dst = np.ndarray[(3 * ROWS * WIDTH,), np.dtype[bfloat16]]
    rt = Runtime(sequence, [src, F32_ROW, dst, *xs, *bs, *ys])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def conv2_position(projection: In, bias: In, position: In, activated: Out):
    copy = ExternalFunction(
        "whisper_stem_copy_bias", source_file=str(HERE / "conv2_position.cc"),
        arg_types=[F32_ROW, F32_ROW], include_dirs=[str(HERE), *include_dirs()],
    )
    position_add = Kernel("whisper_stem_position", copy.object_file_name, [F32_ROW] * 4)
    pad = Kernel("whisper_stem_zero_position", copy.object_file_name, [F32_ROW])

    def core(x, p, y, bias, live, operations):
        params = x.acquire(1)
        copy(params, bias)
        x.release(1)
        for _ in range_(live):
            projected = x.acquire(1)
            pos = p.acquire(1)
            out = y.acquire(1)
            position_add(projected, bias, pos, out)
            y.release(1)
            p.release(1)
            x.release(1)
        if live < PART:
            for _ in range_(PART - live):
                out = y.acquire(1)
                pad(out)
                y.release(1)

    xs, ps, ys, workers = [], [], [], []
    for col in range(COLS):
        x = ObjectFifo(F32_ROW, name=f"projection_{col}", depth=2)
        p = ObjectFifo(F32_ROW, name=f"position_{col}", depth=2)
        y = ObjectFifo(F32_ROW, name=f"activated_{col}", depth=2)
        live = min(PART, LIVE - col * PART)
        workers.append(Worker(core, [x.cons(), p.cons(), y.prod(), Buffer(F32_ROW),
                                     live, [copy, position_add, pad]],
                              tile=Tile(col, 2), stack_size=0x1000))
        xs.append(x.prod(tile=Tile(col, 0)))
        ps.append(p.prod(tile=Tile(col, 0)))
        ys.append(y.cons(tile=Tile(col, 0)))

    def sequence(p, b, positions, y, *endpoints):
        xs, ps, ys = [endpoints[i:i + COLS] for i in range(0, 3 * COLS, COLS)]
        pipe = Pipeline(3)
        for col in range(COLS):
            start = col * PART
            live = min(PART, LIVE - start)
            pipe.drain(ys[col], y, flat(ROWS * WIDTH, start * WIDTH, PART * WIDTH))
            pipe.fill(xs[col], b, flat(WIDTH, 0, WIDTH))
            pipe.fill(xs[col], p, flat(ROWS * WIDTH, start * WIDTH, live * WIDTH))
            pipe.fill(ps[col], positions, flat(LIVE * WIDTH, start * WIDTH, live * WIDTH))
        pipe.finish()

    positions = np.ndarray[(LIVE * WIDTH,), np.dtype[np.float32]]
    rt = Runtime(sequence, [F32_MATRIX, F32_ROW, positions, F32_MATRIX, *xs, *ps, *ys])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
