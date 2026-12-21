"""Private batch-four GEMM: one packed-Q4 panel for two adjacent token slabs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker, str_to_dtype
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction, Kernel

from dma_schedule import dma_batches
from gemm_q4_prefill import _include_dirs, ensure_dequant_entries
from rotated_layout import (
    BAND_K, C_WORDS, CHUNK_BYTES, K_TILE, ROWS, T, TOKEN_LANES, WEIGHT_LANES,
    X_WORDS, Layout, Tap, output_stream_dims,
)

HERE = Path(__file__).parent


def tap(access: Tap) -> TensorAccessPattern:
    return TensorAccessPattern((access.extent,), access.offset, list(access.sizes), list(access.strides))


@iron.jit(aiecc_flags=["--alloc-scheme=bank-aware"])
def rotated_broadcast(W: In, X: In, Y: Out, *, n: CompileTime[int], k: CompileTime[int],
                      weight_low: CompileTime[bool] = False):
    layout = Layout(n, k)
    bf16, f32 = str_to_dtype("bf16"), np.float32
    w_ty = np.ndarray[(CHUNK_BYTES,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(X_WORDS,), np.dtype[bf16]]
    c_ty = np.ndarray[(C_WORDS,), np.dtype[f32]]
    join_ty = np.ndarray[(TOKEN_LANES * C_WORDS,), np.dtype[f32]]
    nib_ty = np.ndarray[(ROWS * K_TILE,), np.dtype[np.uint8]]
    scratch_ty = np.ndarray[(ROWS * K_TILE,), np.dtype[bf16]]
    rtp_ty = np.ndarray[(2,), np.dtype[np.int32]]
    includes = _include_dirs()
    flags = ["-DGQD_SINGLE_CHUNK"] + (["-DGQD_WEIGHT_LOW"] if weight_low else [])
    dequants = [ExternalFunction(f"gqd_entry_k{i}", source_file=str(src),
                                arg_types=[w_ty, nib_ty, scratch_ty], include_dirs=includes,
                                compile_flags=flags)
                for i, src in enumerate(ensure_dequant_entries())]
    mm_src = str(HERE / "rotated_matmul.cc")
    mm = ExternalFunction("rotated_matmul", source_file=mm_src,
                          arg_types=[scratch_ty, x_ty, c_ty], include_dirs=includes)
    zero = Kernel("rotated_zero", mm.object_file_name, arg_types=[c_ty])

    def broadcast(count, ty, name):
        l3 = [ObjectFifo(ty, name=f"{name}_L3L2_{i}", depth=2) for i in range(count)]
        l1 = [fifo.cons().forward(obj_type=ty, name=f"{name}_L2L1_{i}", depth=2)
              for i, fifo in enumerate(l3)]
        return l3, l1

    # Keep the accepted circuit topology: X now fans out along the eight-way
    # paths, W along the four-way paths. Both hops carry the full same packet.
    x_shim, x_core = broadcast(TOKEN_LANES, x_ty, "A")
    w_shim, w_core = broadcast(WEIGHT_LANES, w_ty, "B")
    c_shim = [ObjectFifo(join_ty, name=f"C_L2L3_{col}", depth=2, dims_to_stream=output_stream_dims())
              for col in range(WEIGHT_LANES)]
    c_core = [fifo.prod().join([C_WORDS * row for row in range(TOKEN_LANES)],
                              obj_types=[c_ty] * TOKEN_LANES, depths=[2] * TOKEN_LANES,
                              names=[f"C_L1L2_{col}_{row}" for row in range(TOKEN_LANES)])
              for col, fifo in enumerate(c_shim)]
    rtps = [[Buffer(rtp_ty, name=f"rtp_{row}_{col}",
                    initial_value=np.zeros(2, dtype=np.int32), use_write_rtp=True)
             for col in range(WEIGHT_LANES)] for row in range(TOKEN_LANES)]

    def worker(w, x, c, params, nib, scratch, clear, pair, *dq):
        def accumulate(chunk):
            for ky in range(BAND_K // K_TILE):
                dq[ky](chunk, nib, scratch)
                slabs = x.acquire(1)
                pair(scratch, slabs, out)
                x.release(1)

        out = c.acquire(1)
        clear(out)
        # The runtime writes the band count before it can fill the first W slot.
        chunk = w.acquire(1)
        bands = params[1]
        accumulate(chunk)
        w.release(1)
        for _ in range_(bands - 1):
            chunk = w.acquire(1)
            accumulate(chunk)
            w.release(1)
        c.release(1)

    def make_worker(row, col):
        return Worker(worker, [w_core[col].cons(), x_core[row].cons(), c_core[col][row].prod(),
                               rtps[row][col], Buffer(nib_ty, name=f"nib_{row}_{col}"),
                               Buffer(scratch_ty, name=f"ascr_{row}_{col}"), zero, mm, *dequants],
                      stack_size=4096)

    workers = Worker.grid(TOKEN_LANES, WEIGHT_LANES, make_worker)

    def sequence(w, x, y, wdma, xdma, ydma):
        for row in rtps:
            for params in row:
                params[0] = 1
                params[1] = layout.bands
        for batch in dma_batches(layout.groups, 1, 4):
            tasks = TaskGroup()
            for group, _ in batch:
                for col in range(WEIGHT_LANES):
                    ydma[col].drain(y, tap=tap(layout.output(group, col)), wait=True, group=tasks)
                for row in range(TOKEN_LANES):
                    xdma[row].fill(x, tap=tap(layout.activation(row)), group=tasks)
                for col in range(WEIGHT_LANES):
                    wdma[col].fill(w, tap=tap(layout.weight(group, col)), group=tasks)
            tasks.finish()

    types = [np.ndarray[(layout.weight_bytes,), np.dtype[np.uint8]],
             np.ndarray[(k * T,), np.dtype[bf16]], np.ndarray[(n * T,), np.dtype[f32]]]
    runtime = Runtime(sequence, [*types, [f.prod() for f in w_shim], [f.prod() for f in x_shim],
                                 [f.cons() for f in c_shim]])
    return Program(iron.get_current_device(), runtime, workers=[w for row in workers for w in row]).resolve_program()


DESIGN = rotated_broadcast
SPECIALIZE = dict(n=int(os.environ["GQP_N"]), k=int(os.environ["GQP_K"]),
                  weight_low=os.environ.get("GQP_WEIGHT_LOW") == "1")
