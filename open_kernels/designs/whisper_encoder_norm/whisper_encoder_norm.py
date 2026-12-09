"""Whisper encoder FP32 residual/bias add, LayerNorm and BF16 output."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import aie.iron as iron
import numpy as np
from ml_dtypes import bfloat16
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs

ROWS = 1536
REAL_ROWS = 1500
WIDTH = 1280
COLUMNS = 8
PER_COLUMN = ROWS // COLUMNS
PARAM_ROWS = 4


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def whisper_encoder_norm(residual: In, projection: In, params: In, updated: Out,
                         normalized: Out, *, output_stride: CompileTime[int]):
    row = np.ndarray[(WIDTH,), np.dtype[np.float32]]
    bf_row = np.ndarray[(WIDTH,), np.dtype[bfloat16]]
    header = np.ndarray[(PARAM_ROWS * WIDTH,), np.dtype[np.float32]]
    matrix = np.ndarray[(ROWS * WIDTH,), np.dtype[np.float32]]
    bf_matrix = np.ndarray[(ROWS * output_stride,), np.dtype[bfloat16]]
    setup = ExternalFunction("whisper_norm_param", source_file=str(HERE / "norm_param.cc"),
                             arg_types=[row, header, np.int32], include_dirs=include_dirs())
    op = ExternalFunction("whisper_residual_norm", source_file=str(HERE / "residual_norm.cc"),
                          arg_types=[row, row, header, row, bf_row, np.int32],
                          include_dirs=include_dirs())

    def compute(x, p, y, n, saved, live, load, run):
        for index in range_(PARAM_ROWS):
            h = p.acquire(1)
            load(h, saved, index)
            p.release(1)
        for _ in range_(live):
            a, b = x.acquire(1), p.acquire(1)
            yn, nn = y.acquire(1), n.acquire(1)
            run(a, b, saved, yn, nn, 1)
            y.release(1)
            n.release(1)
            x.release(1)
            p.release(1)
        if live < PER_COLUMN:
            for _ in range_(PER_COLUMN - live):
                a, b = x.acquire(1), p.acquire(1)
                yn, nn = y.acquire(1), n.acquire(1)
                run(a, b, saved, yn, nn, 0)
                y.release(1)
                n.release(1)
                x.release(1)
                p.release(1)

    xf, pf, yf, nf, workers = [], [], [], [], []
    for col in range(COLUMNS):
        x = ObjectFifo(row, name=f"x_{col}", depth=2)
        p = ObjectFifo(row, name=f"projection_{col}", depth=2)
        y = ObjectFifo(row, name=f"updated_{col}", depth=2)
        n = ObjectFifo(bf_row, name=f"normalized_{col}", depth=2)
        live = min(PER_COLUMN, REAL_ROWS - col * PER_COLUMN)
        workers.append(Worker(compute, [x.cons(), p.cons(), y.prod(), n.prod(),
                                        Buffer(header), live, setup, op],
                              tile=Tile(col, 2), stack_size=0x1000))
        xf.append(x.prod())
        pf.append(p.prod())
        yf.append(y.cons())
        nf.append(n.cons())

    def sequence(x, p, h, y, n, *endpoints):
        xs, ps, ys, ns = [endpoints[i:i + COLUMNS] for i in range(0, 4 * COLUMNS, COLUMNS)]
        pipe = Pipeline(5)
        ht = TensorAccessPattern((1, PARAM_ROWS * WIDTH), 0,
                                 [1, 1, 1, PARAM_ROWS * WIDTH], [0, 0, 0, 1])
        for col in range(COLUMNS):
            t = TensorAccessPattern((1, ROWS * WIDTH), col * PER_COLUMN * WIDTH,
                                    [1, 1, PER_COLUMN, WIDTH], [0, 0, WIDTH, 1])
            nt = TensorAccessPattern((1, ROWS * output_stride), col * PER_COLUMN * output_stride,
                                     [1, 1, PER_COLUMN, WIDTH], [0, 0, output_stride, 1])
            pipe.drain(ys[col], y, t)
            pipe.drain(ns[col], n, nt)
            pipe.fill(ps[col], h, ht)
            pipe.fill(xs[col], x, t)
            pipe.fill(ps[col], p, t)
        pipe.finish()

    rt = Runtime(sequence, [matrix, matrix, header, matrix, bf_matrix, *xf, *pf, *yf, *nf])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = whisper_encoder_norm
SPECIALIZE = {"output_stride": int(os.environ.get("OW_NORM_STRIDE", "1280"))}
