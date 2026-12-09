r"""kvbfp_probe: one core runs the G4E_KVBFP kernels (attn_kvbfp.h) for Gemma 4 E2B's global geometry.

Inputs: X = five elements of CB bytes: q head 0, q head 1, k, v (f32 rows), then qn | kn | cs | pb;
W = the cached blocks up to and including the one holding pos. Output Y = og (2 heads, bf16) | the new record | the q tiles | ml | the rows the kernels quantized
(q heads f32, k and v bf16).
kvbfp_check.py writes the inputs and scores Y against kvbfp.py.

    python ../../build_design.py kvbfp_probe.py <build dir>     (KVBT_BLOCKS: blocks a run, default 5)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import aie.iron as iron
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker, Buffer
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction

import sys
sys.path.insert(0, str(Path(__file__).parents[2]))
from ironutil import include_dirs  # noqa: E402

HERE = Path(__file__).parent
HD, ROT, NHL = 512, 128, 2
BLOCKS = int(os.environ.get("KVBT_BLOCKS", 5))
REC = 2 * HD + 16
RECB = (REC + 63) // 64 * 64   # the basic-sequential allocator packs buffers 32-aligned; vector stores need 64
BLK = 8 * REC
QT = HD // 8 * 72
CB = 4 * HD + 4 * ROT + 64   # whole 64-byte lines: the row kernels load aligned vectors
DBG = (NHL * HD * 2 + REC + QT + 128 + 63) // 64 * 64
YB = DBG + 20 * HD
FLAGS = [f"-DATTN_NH=8", "-DATTN_KVH=1", f"-DATTN_HD={HD}", f"-DATTN_ROT={ROT}", "-DATTN_GATE=0", "-DATTN_QKNORM=1",
         "-DATTN_QKNORM_POST=0", "-DATTN_EPS=1e-06f", "-DATTN_VEXP=1", f"-DATTN_NHL={NHL}", "-DATTN_RB=8",
         "-DATTN_SCALE=1.0f", "-DATTN_VNORM=1", "-DATTN_INTFP=1", "-DATTN_NORM_SHARED=1", "-DATTN_ROPE_PAIR=256",
         "-DATTN_KVS=1", "-DATTN_EXP32=1"]


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def kvbfp_probe(x_in: In, w_in: In, y_out: Out, *, blocks: CompileTime[int] = BLOCKS):
    u8 = lambda n: np.ndarray[(n,), np.dtype[np.uint8]]
    f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
    i32 = np.ndarray[(8,), np.dtype[np.int32]]
    inc = include_dirs() + [str(HERE)]

    def ef(sym, src, args, extra=()):
        return ExternalFunction(sym, source_file=str(src), arg_types=args, include_dirs=inc,
                                compile_flags=FLAGS + list(extra))
    f_pre = ef("kvbt_pre", HERE / "kvbfp_probe.cc", [u8(CB)] * 5 + [u8(QT), u8(RECB), f32(HD), f32(HD // 8 * 8 * NHL),
                                                                    f32(32), i32, u8(YB)], ["-DKVBT_STEP=1"])
    f_post = ef("kvbt_post", HERE / "kvbfp_probe.cc", [f32(HD // 8 * 8 * NHL), f32(32), u8(QT), u8(RECB), u8(YB)],
                ["-DKVBT_STEP=2"])
    f_w = ef("attn_bfpw", HERE / "attn_bfpw.cc", [u8(BLK), u8(QT), f32(HD // 8 * 8 * NHL), f32(32), i32, np.int32])
    f_t = ef("attn_bfpt", HERE / "attn_bfpt.cc", [u8(BLK), u8(RECB), u8(QT), f32(HD // 8 * 8 * NHL), f32(32), i32, np.int32])
    of_x = ObjectFifo(u8(CB), name="x", depth=5)
    of_w = ObjectFifo(u8(BLK), name="w", depth=1)   # L1: the probe holds y and five x elements too
    of_y = ObjectFifo(u8(YB), name="y", depth=1)
    bufs = [Buffer(u8(QT), name="qa"), Buffer(u8(RECB), name="rec"), Buffer(f32(HD), name="tmp"),
            Buffer(f32(HD // 8 * 8 * NHL), name="oacc"), Buffer(f32(32), name="ml"), Buffer(i32, name="pb")]

    def body(xi, wi, yo, qa, rec, tmp, oacc, ml, pb, f_pre, f_post, f_w, f_t):
        y = yo.acquire(1)
        x = xi.acquire(5)
        f_pre(x[0], x[1], x[2], x[3], x[4], qa, rec, tmp, oacc, ml, pb, y)
        xi.release(5)
        for _ in range_(blocks - 1):
            e = wi.acquire(1)
            f_w(e, qa, oacc, ml, pb, 0)
            wi.release(1)
        e = wi.acquire(1)
        f_t(e, rec, qa, oacc, ml, pb, 0)
        wi.release(1)
        f_post(oacc, ml, qa, rec, y)
        yo.release(1)

    worker = Worker(body, fn_args=[of_x.cons(), of_w.cons(), of_y.prod()] + bufs + [f_pre, f_post, f_w, f_t],
                    stack_size=0x1800)

    def seq(X, W, Y, xp, wp, yc):
        xp.fill(X)
        wp.fill(W)
        yc.drain(Y, wait=True)

    rt = Runtime(seq, [u8(5 * CB), u8(blocks * BLK), u8(YB), of_x.prod(), of_w.prod(), of_y.cons()])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


DESIGN = kvbfp_probe
SPECIALIZE = {"blocks": BLOCKS}
