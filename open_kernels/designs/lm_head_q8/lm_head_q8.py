r"""lm_head on the NPU from phlegm's pool-order q8 chunks:
logits[N] = W[N, K] @ x[K], N = 248320 and K = 2048 for the 27B (1940 bands of
128 rows). K is LMHEAD_K (a compile-time knob of lm_head_q8.h too, since it sizes
the activation table the kernel indexes); Qwen3.5 dense builds it at K = 4096.

Dataflow: n_cores workers, each with its own shim weight stream (elements of
PER_CALL chunks, double-buffered), x broadcast once, one 128-float result per
band. Bands split as evenly as possible over the cores (1940 is not a multiple
of 8), so the taps are hand-built rather than simple_tiler's equal tiles.

Build (WSL):  [LMHEAD_N=<rows>] [LMHEAD_K=<hidden>] python build_design.py designs/lm_head_q8/lm_head_q8.py [out]
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config

HERE = Path(__file__).parent
GEMV = HERE.parent / "gemv_q4"          # gemv_tab.h + the activation prep entry point

# GGUF-direct pool chunks (f32 scales, 9216 B) vs the q4nx ones (bf16, 8704 B);
# see lm_head_q8.h. The entry point is lm_head_q8s32_group in the f32 build.
SCALES_F32 = int(os.environ.get("LMHEAD_SCALES_F32", 0))
Q6 = int(os.environ.get("LMHEAD_Q6", 0))     # OPEN-LMHEAD-Q6: a Q6_K head in its own 6784-B chunks (lm_head_q8.h)
Q6_K = bool(int(os.environ.get("LMHEAD_Q6_K", 0)))
Q6_F32 = bool(int(os.environ.get("LMHEAD_Q6_F32", 0)))
CORES_PER_COLUMN = int(os.environ.get("LMHEAD_CORES_PER_COLUMN", 1))
TILE_BYTES = 32 * 210 if Q6_K else (6784 if Q6 else 9216 if SCALES_F32 else 8704)
KERNEL_SYM = "lm_head_q6_k_group" if Q6_K else ("lm_head_q6_group" if Q6 else "lm_head_q8s32_group" if SCALES_F32 else "lm_head_q8_group")
KERNEL_SOURCE = HERE / ("lm_head_q6_k.cc" if Q6_K else "lm_head_q8.cc")
EXTRA_FLAGS = ["-DLMHEAD_SCALES_F32=1", "-DLMHEAD_Q8_PREFIX=lm_head_q8s32"] if SCALES_F32 else []
if Q6:
    assert not (Q6_K or SCALES_F32), "LM head requires one chunk format"
    EXTRA_FLAGS = ["-DLMHEAD_Q6=1", "-DLMHEAD_Q8_PREFIX=lm_head_q6"]
# debug: LMHEAD_NULL=1 compiles the arithmetic out and keeps every DMA (lm_head_q8.h), for timing the
# head's stream floor; the output is garbage. Not in the build key: give it its own --build-root.
if int(os.environ.get("LMHEAD_NULL", 0)):
    EXTRA_FLAGS = EXTRA_FLAGS + ["-DLMHEAD_NULL"]
BAND_ROWS = 128
ROW_SPLIT = 4           # 32-row quarters per 128-row band (lm_head_q8.h's kRowSplit)
K = int(os.environ.get("LMHEAD_K", 2048))      # the hidden width; 2048 for the 27B, 4096 for Qwen3.5 dense
PER_BAND = ROW_SPLIT * (K // 256)              # chunks per band: K/256 k-tiles x 4 row quarters (32 at K=2048)
BAND_BYTES = PER_BAND * TILE_BYTES             # 278528 at K = 2048

RW = int(os.environ.get("LMHEAD_ROWS", 1))    # token rows a dispatch takes (1 | 2 | 4; 2: gptoss/gx_rows.h's tile)
assert RW in (1, 2, 4) and not (RW == 4 and Q6), "LMHEAD_ROWS: 1, 2 or 4 (4: the q8 chunk only)"
OUTPUT_BANDS = RW == 2 and bool(int(os.environ.get("LMHEAD_OUTPUT_BANDS", 0)))
N = int(os.environ.get("LMHEAD_N", 248320))
N_CORES = int(os.environ.get("LMHEAD_CORES", 8))
PER_COLUMN_INPUT = bool(int(os.environ.get("LMHEAD_PER_COLUMN_INPUT", 0)))
RUNTIME_BANDS = bool(int(os.environ.get("LMHEAD_RUNTIME_BANDS", 0)))
PER_CALL = 2            # 2 x 8704 = 17408 B per element, x2 buffered -> 34 KB of L1
# Probe: LMHEAD_WRING=n puts an n-deep memtile ring between the shim and each core's 2-deep L1 fifo
# (dx.py's DX_WRING, F-0202), so the weight stream keeps going while a core computes. 0 = shim
# straight to the core, the design every head was built with. Measured SLOWER on MiniCPM5-2B (2026-11-16, quiet
# host, 3 rounds at 1k): head 6.6 -> 6.9 ms on 4 cores, 5.9 -> 6.3 on 8. Kept as a probe; not a default.
WRING = int(os.environ.get("LMHEAD_WRING", 0))
# LMHEAD_SPLIT=S (OPEN-LMHEAD-Q6): S cores a column (rows 2 .. 1+S) instead of one. The column's shim stream carries
# whole S-band sets in SPLIT ORDER -- per set, per chunk group, the S bands' call elements one after another, as the
# host packs the pool (pools.cpp) -- into a memtile that splits each S-element object over the S cores, and the S
# cores' band results join there into one object a set. The Q6 tile's dequant needs the cores; q8 keeps S = 1.
SPLIT = int(os.environ.get("LMHEAD_SPLIT", 1))
assert SPLIT in (1, 2, 4) and not (SPLIT > 1 and WRING), "LMHEAD_SPLIT: 1, 2 or 4 cores a column, no ring"
assert WRING <= 24, "lm_head_q8: a memtile ring deeper than 24 does not fit one BD pool"


def _core_bytes(per_call: int) -> int:
    """A core's L1: the 4 KB stack, two weight elements, the activation table, the whole x, two results."""
    activation_bytes = (4 if Q6_F32 else 2) * K
    return 0x1000 + 2 * per_call * TILE_BYTES + (2 * RW * K + max(1, RW // 2) * K // 4) + activation_bytes + 2 * RW * BAND_ROWS * 4


# One chunk per element where two do not fit beside a wide x (Nanbeige4.3, K = 7168: 70 400 B at two,
# 52 992 B at one). Every K that built at two (2048 / 4096 / 5120) still gets two.
if _core_bytes(PER_CALL) > 64 * 1024:
    PER_CALL = 1
if Q6_K and (RW != 1 or SCALES_F32 or K <= 0 or K % 256):
    raise ValueError("native Q6_K requires one activation, whole 256-channel tiles, and raw FP16 factors")
if Q6_F32 and (not Q6_K or PER_COLUMN_INPUT):
    raise ValueError("FP32 activation requires native Q6_K with broadcast input")
if CORES_PER_COLUMN != 1 and (CORES_PER_COLUMN != 2 or not Q6_K or WRING or PER_COLUMN_INPUT):
    raise ValueError("two cores per column require native Q6_K with broadcast activation and no separate weight ring")


def _include_dirs() -> list[str]:
    from aie.iron.kernels._common import _detect_arch, _include_dirs as base

    inc = base()
    root = Path(config.cxx_header_path()) / "aie_kernels"
    inc.append(str(root))
    inc.append(str(root / _detect_arch()))
    inc.append(str(GEMV))
    if Q6_K:
        inc.append(str(HERE.parents[1] / "include"))
    return inc


def split_bands(bands: int, n_cores: int) -> list[int]:
    q, r = divmod(bands, n_cores)
    return [q + (1 if c < r else 0) for c in range(n_cores)]


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def lm_head_q8(w: In, x: In, y: Out, *, n: CompileTime[int],
               n_cores: CompileTime[int], per_call: CompileTime[int], srchash: CompileTime[int] = 0):
    assert n % (BAND_ROWS * CORES_PER_COLUMN) == 0 and PER_BAND % per_call == 0
    bands = n // BAND_ROWS
    n_groups = PER_BAND // per_call
    call_bytes = per_call * TILE_BYTES
    counts = split_bands(bands // CORES_PER_COLUMN, n_cores)
    if PER_COLUMN_INPUT:
        assert RW == 1 and not WRING
    if RUNTIME_BANDS:
        assert PER_COLUMN_INPUT and all(counts) and K % 32 == 0

    elem_ty = np.ndarray[(call_bytes,), np.dtype[np.uint8]]
    # One naturally aligned header precedes each column's BF16 activation.
    x_dtype = np.dtype[np.int32] if RUNTIME_BANDS else (np.dtype[np.float32] if Q6_F32 else np.dtype[bfloat16])
    x_words = K // 2 + 16 if RUNTIME_BANDS else K
    x_ty = np.ndarray[(x_words,), x_dtype]
    tab_ty = np.ndarray[(2 * K + K // 4 if RW == 1 else 2 * RW * K + RW * K // 8,), np.dtype[np.uint8]]   # RW tokens
    acc_ty = np.ndarray[(BAND_ROWS,), np.dtype[np.float32]]
    w_ty = np.ndarray[(bands * BAND_BYTES,), np.dtype[np.uint8]]
    y_ty = np.ndarray[(RW * n,), np.dtype[np.float32]]
    xs_ty = np.ndarray[(RW * K,), np.dtype[bfloat16]]

    kflags = ([f"-DLMHEAD_PER_CALL={per_call}", f"-DLMHEAD_K={K}"] + EXTRA_FLAGS
              + ([f"-DLMHEAD_ROWS={RW}"] if RW > 1 else []))
    kernel = ExternalFunction(
        KERNEL_SYM if RW == 1 else KERNEL_SYM + str(RW),
        source_file=str(KERNEL_SOURCE),
        arg_types=[elem_ty, tab_ty, acc_ty, np.int32] if RW == 1 else [elem_ty, tab_ty, *[acc_ty] * RW, np.int32],
        include_dirs=_include_dirs(),
        compile_flags=kflags,
    )
    # the prep TU is generated on demand (gemv_q4.ensure_prep_entry rewrites it only when the
    # text differs, so the K values already checked in stay byte-identical)
    import importlib.util
    _spec = importlib.util.spec_from_file_location("_gemv_q4_gen", GEMV / "gemv_q4.py")
    _gemv = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_gemv)
    if RUNTIME_BANDS:
        prep = ExternalFunction("lm_head_prepare_column", source_file=str(HERE / "lm_head_prepare_column.cc"),
                                arg_types=[x_ty, tab_ty], include_dirs=_include_dirs(), compile_flags=kflags)
    elif Q6_F32:
        prep = ExternalFunction("lm_head_prepare_f32", source_file=str(HERE / "lm_head_prepare_column.cc"),
                                arg_types=[x_ty, tab_ty], include_dirs=_include_dirs(), compile_flags=kflags)
    elif RW == 1:
        prep = ExternalFunction(f"gemv_q4_prep_k{K}", source_file=str(_gemv.ensure_prep_entry(K)),
                                arg_types=[x_ty, tab_ty], include_dirs=_include_dirs())
    else:
        prep = ExternalFunction(f"lm_head_prep{RW}", source_file=str(HERE / "lm_head_prep2.cc"),
                                arg_types=[x_ty, tab_ty, np.int32], include_dirs=_include_dirs(), compile_flags=kflags)

    if SPLIT > 1:
        assert bands % SPLIT == 0, (bands, SPLIT)
        return _split_program(n, n_cores, per_call, bands, n_groups, call_bytes, elem_ty, x_ty, tab_ty, acc_ty, w_ty,
                              y_ty, xs_ty, kernel, prep)
    n_workers = n_cores * CORES_PER_COLUMN
    of_w = [ObjectFifo(elem_ty, name=f"w{c}", depth=2) for c in range(n_workers)]
    of_y = [ObjectFifo(acc_ty, name=f"y{c}", depth=max(2, RW)) for c in range(n_workers)]
    w_src = of_w
    y_sink = of_y
    if WRING:
        of_wm = [ObjectFifo(elem_ty, name=f"wm{c}", depth=WRING) for c in range(n_cores)]
        for c in range(n_cores):
            ObjectFifoLink(of_wm[c].cons(channel=0), [of_w[c].prod(channel=1)], Tile(c, 1), [], [0])
        w_src = of_wm
    if CORES_PER_COLUMN == 2:
        packed_pair = np.ndarray[(2 * call_bytes,), np.dtype[np.uint8]]
        output_pair = np.ndarray[(2 * BAND_ROWS,), np.dtype[np.float32]]
        w_src = [ObjectFifo(packed_pair, name=f"weight_pair{c}", depth=3) for c in range(n_cores)]
        y_sink = [ObjectFifo(output_pair, name=f"output_pair{c}", depth=2) for c in range(n_cores)]
        for c in range(n_cores):
            mem = Tile(c, 1)
            first, second = 2 * c, 2 * c + 1
            ObjectFifoLink(w_src[c].cons(channel=0), [of_w[first].prod(channel=0), of_w[second].prod(channel=1)],
                           mem, [], [0, call_bytes])
            ObjectFifoLink([of_y[first].cons(channel=1), of_y[second].cons(channel=2)],
                           [y_sink[c].prod(channel=2)], mem, [0, BAND_ROWS], [])
    if PER_COLUMN_INPUT:
        of_x = [ObjectFifo(x_ty, name=f"x{c}", depth=1) for c in range(n_cores)]
    else:
        of_x = [ObjectFifo(x_ty, name="x", depth=1)] * n_workers

    def make_body(nb: int):
        def core_body(win, xin, yout, tab, fprep, fn):
            xe = xin.acquire(1)
            fprep(xe, tab)                       # block-quantise x once (gemv_tab.h)
            for _ in range_(xe[0] if RUNTIME_BANDS else nb):
                ye = yout.acquire(1)
                for g in range_(n_groups):
                    we = win.acquire(1)
                    fn(we, tab, ye, g)
                    win.release(1)
                yout.release(1)
            xin.release(1)
        def core_body2(win, xin, yout, tab, fprep, fn):
            for t in range(RW):
                xe = xin.acquire(1)
                fprep(xe, tab, t)                # token t's block-quantised x into the RW-token table
                xin.release(1)
            for _ in range_(nb):
                ye = yout.acquire(RW)
                for g in range_(n_groups):
                    we = win.acquire(1)
                    fn(we, tab, *[ye[r] for r in range(RW)], g)
                    win.release(1)
                yout.release(RW)
        return core_body if RW == 1 else core_body2

    workers = [
        Worker(make_body(counts[c // CORES_PER_COLUMN]),
               fn_args=[of_w[c].cons(), of_x[c].cons(), of_y[c].prod(), Buffer(tab_ty, name=f"tab{c}"), prep, kernel],
               stack_size=0x1000,
               **({"tile": Tile(c // CORES_PER_COLUMN, 2 + c % CORES_PER_COLUMN)}
                  if WRING or PER_COLUMN_INPUT or CORES_PER_COLUMN > 1 else {}))
        for c in range(n_workers)
    ]

    # Hand-built flat taps (what simple_tiler emits for a (1, L) tensor is a
    # 4-D pattern sizes [1,1,1,len] strides [0,0,0,1]); uneven lengths per core.
    w_taps, y_taps = [], []
    off = 0
    for c in range(n_cores):
        nb = counts[c] * CORES_PER_COLUMN
        w_taps.append(TensorAccessPattern((1, bands * BAND_BYTES), off * BAND_BYTES,
                                          [1, 1, 1, nb * BAND_BYTES], [0, 0, 0, 1]))
        if RW == 1 or OUTPUT_BANDS:
            y_taps.append(TensorAccessPattern((1, RW * n), off * RW * BAND_ROWS,
                                              [1, 1, 1, nb * RW * BAND_ROWS], [0, 0, 0, 1]))
        else:
            y_taps.append(TensorAccessPattern((1, RW * n), off * BAND_ROWS, [1, nb, RW, BAND_ROWS],
                                              [0, BAND_ROWS, n, 1]))
        off += nb

    def sequence(a_w, a_x, c_y, w_prods, x_prod, y_conss):
        tg = TaskGroup()
        x_prod.fill(a_x, group=tg)
        for c in range(n_cores):
            w_prods[c].fill(a_w, tap=w_taps[c], group=tg)
            y_conss[c].drain(c_y, tap=y_taps[c], wait=True, group=tg)
        tg.finish()

    if PER_COLUMN_INPUT:
        x_layout = np.ndarray[(x_words * n_cores,), x_dtype]
        x_taps = [TensorAccessPattern((1, x_words * n_cores), c * x_words, [1, 1, 1, x_words], [0, 0, 0, 1])
                  for c in range(n_cores)]

        def column_sequence(a_w, a_x, c_y, w_prods, x_prods, y_conss):
            tg = TaskGroup()
            for c in range(n_cores):
                x_prods[c].fill(a_x, tap=x_taps[c], group=tg)
                w_prods[c].fill(a_w, tap=w_taps[c], group=tg)
                y_conss[c].drain(c_y, tap=y_taps[c], wait=True, group=tg)
            tg.finish()

        rt = Runtime(column_sequence, [w_ty, x_layout, y_ty,
                     [f.prod(tile=Tile(c, 0)) for c, f in enumerate(of_w)],
                     [f.prod(tile=Tile(c, 0)) for c, f in enumerate(of_x)],
                     [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of_y)]])
    else:
        rt = Runtime(sequence, [w_ty, x_ty if RW == 1 else xs_ty, y_ty,
                                ([f.prod(tile=Tile(c, 0)) for c, f in enumerate(w_src)]
                                 if WRING or CORES_PER_COLUMN > 1 else [f.prod() for f in w_src]),
                                of_x[0].prod(), ([f.cons(tile=Tile(c, 0)) for c, f in enumerate(y_sink)]
                                                 if CORES_PER_COLUMN > 1 else [f.cons() for f in y_sink])])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


def _split_program(n, n_cores, per_call, bands, n_groups, call_bytes, elem_ty, x_ty, tab_ty, acc_ty, w_ty, y_ty, xs_ty,
                   kernel, prep):
    S = SPLIT
    sets = split_bands(bands // S, n_cores)            # S-band sets a column
    elems_ty = np.ndarray[(S * call_bytes,), np.dtype[np.uint8]]
    accs_ty = np.ndarray[(S * BAND_ROWS,), np.dtype[np.float32]]
    of_wm = [ObjectFifo(elems_ty, name=f"wm{c}", depth=2) for c in range(n_cores)]
    of_ym = [ObjectFifo(accs_ty, name=f"ym{c}", depth=2) for c in range(n_cores)]
    of_x = ObjectFifo(x_ty, name="x", depth=1)
    w_parts = [of_wm[c].cons().split([j * call_bytes for j in range(S)], tile=Tile(c, 1), depths=[2] * S,
                                     obj_types=[elem_ty] * S, names=[f"w{c}_{j}" for j in range(S)])
               for c in range(n_cores)]
    y_parts = [of_ym[c].prod().join([j * BAND_ROWS for j in range(S)], tile=Tile(c, 1), depths=[2] * S,
                                    obj_types=[acc_ty] * S, names=[f"y{c}_{j}" for j in range(S)])
               for c in range(n_cores)]

    def make_body(nb: int):
        def core_body(win, xin, yout, tab, fprep, fn):
            xe = xin.acquire(1)
            fprep(xe, tab)
            xin.release(1)
            for _ in range_(nb):
                ye = yout.acquire(1)
                for g in range_(n_groups):
                    we = win.acquire(1)
                    fn(we, tab, ye, g)
                    win.release(1)
                yout.release(1)

        def core_body2(win, xin, yout, tab, fprep, fn):
            for t in range(2):
                xe = xin.acquire(1)
                fprep(xe, tab, t)
                xin.release(1)
            for _ in range_(nb):
                ye = yout.acquire(2)
                for g in range_(n_groups):
                    we = win.acquire(1)
                    fn(we, tab, ye[0], ye[1], g)
                    win.release(1)
                yout.release(2)
        return core_body if RW == 1 else core_body2

    workers = [Worker(make_body(sets[c]),
                      fn_args=[w_parts[c][j].cons(), of_x.cons(), y_parts[c][j].prod(),
                               Buffer(tab_ty, name=f"tab{c}_{j}"), prep, kernel],
                      tile=Tile(c, 2 + j), stack_size=0x1000)
               for c in range(n_cores) for j in range(S)]
    set_bytes, set_rows = S * BAND_BYTES, S * BAND_ROWS
    w_taps, y_taps, off = [], [], 0
    for c in range(n_cores):
        ns = sets[c]
        w_taps.append(TensorAccessPattern((1, bands * BAND_BYTES), off * set_bytes, [1, 1, 1, ns * set_bytes],
                                          [0, 0, 0, 1]))
        y_taps.append(TensorAccessPattern((1, n), off * set_rows, [1, 1, 1, ns * set_rows], [0, 0, 0, 1])
                      if RW == 1 else
                      TensorAccessPattern((1, RW * n), off * set_rows, [1, ns, RW, set_rows], [0, set_rows, n, 1]))
        off += ns

    def sequence(a_w, a_x, c_y, w_prods, x_prod, y_conss):
        tg = TaskGroup()
        x_prod.fill(a_x, group=tg)
        for c in range(n_cores):
            w_prods[c].fill(a_w, tap=w_taps[c], group=tg)
            y_conss[c].drain(c_y, tap=y_taps[c], wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [w_ty, x_ty if RW == 1 else xs_ty, y_ty, [f.prod(tile=Tile(c, 0)) for c, f in enumerate(of_wm)],
                            of_x.prod(), [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of_ym)]])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = lm_head_q8
_src = (b"".join((HERE / f).read_bytes() for f in ("lm_head_q8.h", "lm_head_q8.cc"))
        + (GEMV / "gemv_tab.h").read_bytes() + f"K={K}".encode()
        + (KERNEL_SOURCE.read_bytes() + (HERE.parents[1] / "include/vecmath.h").read_bytes() if Q6_K else b"")
        + ((HERE.parent / "gptoss" / "gx_rows.h").read_bytes() + f"rows{RW}".encode() if RW > 1 else b"")
        + ((HERE / "lm_head_prep2.cc").read_bytes() if RW == 4 else b"")
        + (b"output-bands" if OUTPUT_BANDS else b""))
SPECIALIZE = {"n": N, "n_cores": N_CORES, "per_call": PER_CALL,
              "srchash": int(hashlib.sha1(_src + str(SCALES_F32).encode()
                                          + (b"q6" if Q6 else b"")
                                          + (f"split{SPLIT}".encode() if SPLIT > 1 else b"")
                                          + (b"per_column_input" if PER_COLUMN_INPUT else b"")
                                          + ((HERE / "lm_head_prepare_column.cc").read_bytes()
                                             if RUNTIME_BANDS or Q6_F32 else b"")
                                          + (b"dual-core" if CORES_PER_COLUMN > 1 else b"")
                                          + (f"wring{WRING}".encode() if WRING else b"")).hexdigest()[:8], 16)}
