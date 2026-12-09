"""Standalone NPU gate for two BF16 projection halves of a long BERT FFN."""

import argparse
import hashlib
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from ml_dtypes import bfloat16
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import include_dirs

CHANNELS = 3072
COLUMNS = 8


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def gate(up: In, gates: In, output: Out, *, rows: CompileTime[int], silu: CompileTime[bool],
         source_hash: CompileTime[int]):
    tile = np.ndarray[(CHANNELS,), np.dtype[bfloat16]]
    matrix = np.ndarray[(rows * CHANNELS,), np.dtype[bfloat16]]
    fn = ExternalFunction(
        "bert_gated_epilogue", source_file=str(HERE / "gated_epilogue.cc"),
        arg_types=[tile, tile, tile], include_dirs=include_dirs(),
        compile_flags=["-DBW_GATE=1"] if silu else [],
    )
    rows_per_column = rows // COLUMNS

    def body(up_in, gate_in, out, apply_gate):
        for _ in range_(rows_per_column):
            u = up_in.acquire(1)
            g = gate_in.acquire(1)
            y = out.acquire(1)
            apply_gate(u, g, y)
            up_in.release(1)
            gate_in.release(1)
            out.release(1)

    streams, workers = [], []
    for col in range(COLUMNS):
        u, g, y = [ObjectFifo(tile, name=f"{name}_{col}", depth=2) for name in ("up", "gate", "out")]
        streams.append((u.prod(tile=Tile(col, 0)), g.prod(tile=Tile(col, 0)), y.cons(tile=Tile(col, 0))))
        workers.append(Worker(body, fn_args=[u.cons(), g.cons(), y.prod(), fn],
                              tile=Tile(col, 2), stack_size=0x900))

    def sequence(up, gates, output, endpoints):
        group = TaskGroup()
        span = rows_per_column * CHANNELS
        for col, (u, g, y) in enumerate(endpoints):
            tap = TensorAccessPattern((rows * CHANNELS,), col * span, [1, 1, 1, span], [0, 0, 0, 1])
            y.drain(output, tap=tap, wait=True, group=group)
            u.fill(up, tap=tap, group=group)
            g.fill(gates, tap=tap, group=group)
        group.finish()

    runtime = Runtime(sequence, [matrix, matrix, matrix, streams])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=("gelu", "silu"), required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % COLUMNS:
        parser.error(f"--rows must be a positive multiple of {COLUMNS}")
    args.output.mkdir(parents=True)
    iron.set_current_device(from_name("npu2", n_cols=COLUMNS))
    sources = ("gated_epilogue.cc", "gated_epilogue.py", "bert_wide.h",
               f"{args.gate}_lut.h", "../../include/vecmath.h")
    digest = hashlib.sha256(b"".join((HERE / name).read_bytes() for name in sources))
    gate.specialize(rows=args.rows, silu=args.gate == "silu",
                    source_hash=int(digest.hexdigest()[:8], 16)).compile(
        xclbin_path=str(args.output / "final.xclbin"), inst_path=str(args.output / "insts.bin"))


if __name__ == "__main__":
    main()
