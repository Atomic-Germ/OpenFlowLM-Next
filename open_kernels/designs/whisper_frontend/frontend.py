"""Device stages between mono PCM and Whisper's first convolution."""
from pathlib import Path
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from ml_dtypes import bfloat16

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs

COLS = 8
ROWS = 3072
FRAMES = 3000
PART = ROWS // COLS
PCM_SIZE = 491904


def array(size, dtype=np.float32):
    return np.ndarray[(size,), np.dtype[dtype]]


def flat(total, offset, count):
    return TensorAccessPattern((1, total), offset, [1, 1, 1, count], [0, 0, 0, 1])


def rows(total, offset, count, width, stride):
    return TensorAccessPattern((1, total), offset, [1, 1, count, width], [0, 0, stride, 1])


def source(file, op, *types):
    return ExternalFunction(op, source_file=str(HERE / f"{file}.cc"),
                            arg_types=list(types), include_dirs=[str(HERE), *include_dirs()])


def fifo(typ, name, col, depth=2):
    return ObjectFifo(typ, name=f"{name}_{col}", depth=depth)


def row_program(input_width, output_width, output_dtype, kernel):
    input_type = array(input_width)
    output_type = array(output_width, output_dtype)
    inputs, outputs, workers = [], [], []

    def core(src, dst, op):
        for _ in range_(PART):
            row = src.acquire(1)
            result = dst.acquire(1)
            op(row, result)
            dst.release(1)
            src.release(1)

    for col in range(COLS):
        src, dst = fifo(input_type, "src", col), fifo(output_type, "dst", col)
        workers.append(Worker(core, [src.cons(), dst.prod(), kernel], tile=Tile(col, 2)))
        inputs.append(src.prod(tile=Tile(col, 0)))
        outputs.append(dst.cons(tile=Tile(col, 0)))

    def sequence(src, dst, *endpoints):
        pipe = Pipeline(3)
        for c in range(COLS):
            pipe.drain(endpoints[COLS + c], dst,
                       flat(ROWS * output_width, c * PART * output_width, PART * output_width))
            pipe.fill(endpoints[c], src,
                      flat(ROWS * input_width, c * PART * input_width, PART * input_width))
        pipe.finish()

    rt = Runtime(sequence, [array(ROWS * input_width),
                            array(ROWS * output_width, output_dtype),
                            *inputs, *outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def pcm(samples: In, length: In, expanded: Out):
    frame, meta, projected = array(448, np.int16), array(16, np.int32), array(1344, bfloat16)
    expand = source("pcm", "whisper_pcm_frame", frame, meta, projected, np.int32)
    inputs, metadata, outputs, workers = [], [], [], []

    def core(src, header, dst, start, op):
        count = header.acquire(1)
        for i in range_(PART):
            patch = src.acquire(1)
            result = dst.acquire(1)
            op(patch, count, result, start + i)
            dst.release(1)
            src.release(1)
        header.release(1)

    for col in range(COLS):
        src, header, dst = fifo(frame, "pcm", col), fifo(meta, "length", col, 1), fifo(projected, "dft_a", col)
        workers.append(Worker(core, [src.cons(), header.cons(), dst.prod(), col * PART, expand],
                              tile=Tile(col, 2), stack_size=0x1000))
        inputs.append(src.prod(tile=Tile(col, 0)))
        metadata.append(header.prod(tile=Tile(col, 0)))
        outputs.append(dst.cons(tile=Tile(col, 0)))

    def sequence(src, header, dst, *endpoints):
        pipe = Pipeline(3)
        for c in range(COLS):
            pipe.drain(endpoints[2 * COLS + c], dst, flat(ROWS * 1344, c * PART * 1344, PART * 1344))
            pipe.fill(endpoints[COLS + c], header, flat(16, 0, 16))
            tap = TensorAccessPattern((1, PCM_SIZE), 56 + c * PART * 160,
                                      [1, PART // 64, 64, 448], [0, 64 * 160, 160, 1])
            pipe.fill(endpoints[c], src, tap)
        pipe.finish()

    rt = Runtime(sequence, [array(PCM_SIZE, np.int16), meta, array(ROWS * 1344, bfloat16),
                            *inputs, *metadata, *outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def power(spectrum: In, magnitude: Out):
    src, dst = array(512), array(256, bfloat16)
    return row_program(512, 256, bfloat16, source("power", "whisper_dft_power", src, dst))


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def maximum(energies: In, maxima: Out):
    state, row = array(32), array(128)
    initial = source("maximum", "whisper_mel_maximum_init", state)
    update = Kernel("whisper_mel_maximum_update", initial.object_file_name, [row, state])
    finish = Kernel("whisper_mel_maximum_finish", initial.object_file_name, [state, state])
    inputs, outputs, workers = [], [], []

    def core(src, dst, accum, operations):
        initial(accum)
        for _ in range_(PART):
            energy = src.acquire(1)
            update(energy, accum)
            src.release(1)
        out = dst.acquire(1)
        finish(accum, out)
        dst.release(1)

    for col in range(COLS):
        src, dst = fifo(row, "energy", col), fifo(state, "maximum", col, 1)
        workers.append(Worker(core, [src.cons(), dst.prod(), Buffer(state), [initial, update, finish]],
                              tile=Tile(col, 2)))
        inputs.append(src.prod(tile=Tile(col, 0)))
        outputs.append(dst.cons(tile=Tile(col, 0)))

    def sequence(src, dst, *endpoints):
        pipe = Pipeline(3)
        for c in range(COLS):
            pipe.drain(endpoints[COLS + c], dst, flat(32 * COLS, 32 * c, 32))
            pipe.fill(endpoints[c], src, rows(ROWS * 256, c * PART * 256, PART, 128, 256))
        pipe.finish()

    rt = Runtime(sequence, [array(ROWS * 256), array(32 * COLS), *inputs, *outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def conv_input(energies: In, maxima: In, im2col: Out):
    energy, maxima_type, floor = array(128), array(32 * COLS), array(32)
    row, patch = array(128, bfloat16), array(384, bfloat16)
    set_floor = source("conv_input", "whisper_conv_input_floor", maxima_type, floor)
    obj = set_floor.object_file_name
    seed = Kernel("whisper_conv_input_seed", obj, [energy, floor, row])
    zero = Kernel("whisper_conv_input_zero_row", obj, [row])
    advance = Kernel("whisper_conv_input_next", obj, [energy, floor, row, row, patch])
    end = Kernel("whisper_conv_input_end", obj, [row, row, patch])
    pad = Kernel("whisper_conv_input_pad", obj, [patch])
    inputs, headers, outputs, workers = [], [], [], []

    def core(src, header, dst, floor_buf, prev, current, left, right, live, operations):
        m = header.acquire(1)
        set_floor(m, floor_buf)
        header.release(1)
        if left:
            x = src.acquire(1)
            seed(x, floor_buf, prev)
            src.release(1)
        else:
            zero(prev)
        x = src.acquire(1)
        seed(x, floor_buf, current)
        src.release(1)
        for _ in range_(live if right else live - 1):
            x = src.acquire(1)
            y = dst.acquire(1)
            advance(x, floor_buf, prev, current, y)
            dst.release(1)
            src.release(1)
        if not right:
            y = dst.acquire(1)
            end(prev, current, y)
            dst.release(1)
        if live < PART:
            for _ in range_(PART - live):
                y = dst.acquire(1)
                pad(y)
                dst.release(1)

    for col in range(COLS):
        src, header, dst = fifo(energy, "energy", col), fifo(maxima_type, "maxima", col, 1), fifo(patch, "conv", col)
        live = min(PART, FRAMES - col * PART)
        workers.append(Worker(core, [src.cons(), header.cons(), dst.prod(), Buffer(floor),
                                     Buffer(row), Buffer(row), col > 0, col + 1 < COLS, live,
                                     [set_floor, seed, zero, advance, end, pad]],
                              tile=Tile(col, 2), stack_size=0x1000))
        inputs.append(src.prod(tile=Tile(col, 0)))
        headers.append(header.prod(tile=Tile(col, 0)))
        outputs.append(dst.cons(tile=Tile(col, 0)))

    def sequence(src, header, dst, *endpoints):
        pipe = Pipeline(3)
        for c in range(COLS):
            start = c * PART
            first, last = max(0, start - 1), min(FRAMES, start + PART + 1)
            pipe.drain(endpoints[2 * COLS + c], dst, flat(ROWS * 384, start * 384, PART * 384))
            pipe.fill(endpoints[COLS + c], header, flat(32 * COLS, 0, 32 * COLS))
            pipe.fill(endpoints[c], src, rows(ROWS * 256, first * 256, last - first, 128, 256))
        pipe.finish()

    rt = Runtime(sequence, [array(ROWS * 256), maxima_type, array(ROWS * 384, bfloat16),
                            *inputs, *headers, *outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
