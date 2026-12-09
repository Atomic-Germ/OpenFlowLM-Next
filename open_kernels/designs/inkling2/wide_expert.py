"""Grouped expert legs with an expert's weights broadcast to a column: 128 rows a weight pass.

A column is a slot. Its four cores read the same weight frames (the expert's 24 output bands, straight from the
shim) and each holds 32 rows, so a pass over an expert's weights serves 128 rows where compact_decode.py's bfp16
stream serves 64. The activations do not come from the shim once for every band: the memtile keeps the slot's
whole operand (four parts of 72 K tiles, 331,776 bytes) and replays each part to its core REPLAYS times as
1,152-byte tiles. A gate/up leg (K 2,304, 24 bands of 72 tiles) fills the memtile twice; a down leg (K 1,152,
24 bands of 36 tiles) fills it once, each part holding its 36 tiles twice.

The cores run grouped_expert_bfp.cc with 32 rows; the weight pools are those of the other expert streams.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import Tile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from gguf_pool import IQ4_NL_PAIRS  # noqa: E402
from ironutil import include_dirs  # noqa: E402

N, TN, TK, SLOTS, CORES, ROWS = 2304, 96, 32, 8, 4, 32
PART_TILES, REPLAYS = 72, 12


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def wide_expert(w: In, x: In, y: Out, *, k: CompileTime[int], iq4: CompileTime[bool],
                split_scale: CompileTime[bool] = False, source_hash: CompileTime[int] = 0):
    if k not in (1152, 2304):
        raise ValueError("expected the Inkling expert widths")
    if split_scale and iq4:
        raise ValueError("the split-scale weight layout is Q8 only")
    tiles_k, bands = k // TK, N // TN
    tile_a = ROWS * (TK // 8) * 9
    tile_b = TN * (4 + TK) if split_scale else TN * (2 + (TK // 2 if iq4 else TK))
    tile_c = ROWS * TN
    part = PART_TILES * tile_a
    big = CORES * part
    fills = bands * tiles_k // (REPLAYS * PART_TILES)
    b_bytes = tile_b * tiles_k * bands
    c_elems = CORES * ROWS * N
    assert fills * REPLAYS * PART_TILES == bands * tiles_k and b_bytes % (729 * 1024) == 0

    def byte_type(count):
        return np.ndarray[(count,), np.dtype[np.uint8]]

    def float_type(count):
        return np.ndarray[(count,), np.dtype[np.float32]]

    a_ty, b_ty, c_ty = byte_type(tile_a), byte_type(tile_b), float_type(tile_c)
    table_ty = np.ndarray[(len(IQ4_NL_PAIRS),), np.dtype[np.int16]]
    rtp_ty = np.ndarray[(2,), np.dtype[np.int32]]
    project = ExternalFunction("inkling_block_expert_bfp", source_file=str(HERE / "grouped_expert_bfp.cc"),
                               arg_types=[a_ty, b_ty, table_ty, table_ty, c_ty, np.int32],
                               include_dirs=include_dirs(),
                               compile_flags=[os.environ.get("INKLING2_EXPERT_OPT", "-O2"),
                                              f"-DIQ4_WEIGHTS={int(iq4)}", f"-DBLOCK_ROWS={ROWS}",
                                              "-DIQ4_PAIR_LUT=1", f"-DSPLIT_SCALE={int(split_scale)}"] +
                                             ([f"-DEXPERT_BFP_SKIP={os.environ['INKLING2_EXPERT_BFP_SKIP']}"]
                                              if os.environ.get("INKLING2_EXPERT_BFP_SKIP") else []) +
                                             ([f"-DEXPERT_CONV_ABL={os.environ['INKLING2_EXPERT_CONV_ABL']}"]
                                              if os.environ.get("INKLING2_EXPERT_CONV_ABL") else []))

    def compute(a, b, c, lut0, lut1, ctrl, leg):
        first_x = a.acquire(1)
        first_w = b.acquire(1)
        # The first records arrive after the RTP writes, so the control word is read after them.
        remaining = ctrl[0] - 1
        out = c.acquire(1)
        leg(first_x, first_w, lut0, lut1, out, 1)
        a.release(1)
        b.release(1)
        for _ in range_(remaining):
            x_tile = a.acquire(1)
            w_tile = b.acquire(1)
            leg(x_tile, w_tile, lut0, lut1, out, 0)
            a.release(1)
            b.release(1)
        c.release(1)

    a_prods, b_prods, c_conss, workers, rtps = [], [], [], [], []
    for col in range(SLOTS):
        mem, shim = Tile(col, 1), Tile(col, 0)
        a = ObjectFifo(byte_type(big), depth=1, name=f"A_{col}")
        parts = [ObjectFifo(byte_type(part), depth=1, name=f"A_{col}_{row}", consumer_obj_type=a_ty,
                            repeat_count=REPLAYS) for row in range(CORES)]
        ObjectFifoLink(a.cons(), [p.prod() for p in parts], mem, [], [row * part for row in range(CORES)])
        b = ObjectFifo(b_ty, depth=2, name=f"B_{col}")
        c = ObjectFifo(float_type(tile_c * CORES), depth=2, name=f"C_{col}")
        c_core = c.prod().join([tile_c * row for row in range(CORES)], tile=mem, obj_types=[c_ty] * CORES,
                               depths=[1] * CORES)
        for row in range(CORES):
            chunks = Buffer(rtp_ty, initial_value=np.zeros(2, np.int32), use_write_rtp=True)
            rtps.append(chunks)
            tables = [Buffer(table_ty, initial_value=IQ4_NL_PAIRS, address=0xA000),
                      Buffer(table_ty, initial_value=IQ4_NL_PAIRS, address=0xC000)]
            workers.append(Worker(compute, tile=Tile(col, 2 + row), stack_size=0x1000, fn_args=[
                parts[row].cons(), b.cons(), c_core[row].prod(), *tables, chunks, project]))
        a_prods.append(a.prod(tile=shim))
        b_prods.append(b.prod(tile=shim))
        c_conss.append(c.cons(tile=shim))

    def sequence(weights, activations, output, ap, bp, cp):
        for chunks in rtps:
            chunks[0] = tiles_k
            chunks[1] = 0
        group = TaskGroup()
        for slot in range(SLOTS):
            cp[slot].drain(output, tap=TensorAccessPattern(
                (SLOTS, c_elems), slot * c_elems, [1, 2, c_elems // 512, 256], [0, c_elems // 2, 256, 1]),
                wait=True, group=group)
            ap[slot].fill(activations, tap=TensorAccessPattern(
                (SLOTS, big), slot * big, [fills, 1, big // 1024, 1024], [0, 0, 1024, 1]), group=group)
            bp[slot].fill(weights, tap=TensorAccessPattern(
                (SLOTS, b_bytes), slot * b_bytes, [1, b_bytes // (729 * 1024), 729, 1024],
                [0, 729 * 1024, 1024, 1]), group=group)
        group.finish()

    runtime = Runtime(sequence, [byte_type(SLOTS * b_bytes), byte_type(SLOTS * big), float_type(SLOTS * c_elems),
                                 a_prods, b_prods, c_conss])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = wide_expert
SPECIALIZE = {
    "k": int(os.environ.get("INKLING2_WIDE_K", N)),
    "iq4": os.environ.get("INKLING2_WIDE_FORMAT", "iq4") == "iq4",
    "split_scale": os.environ.get("INKLING2_WIDE_SPLIT_SCALE", "0") == "1",
    "source_hash": int(hashlib.sha256(IQ4_NL_PAIRS.tobytes() + b"".join((HERE / name).read_bytes() for name in (
        "iq4_lut.h", "grouped_expert_bfp.cc", "../gemm_bfp16/mm_bfp_acc.cc"))).hexdigest()[:8], 16),
}
