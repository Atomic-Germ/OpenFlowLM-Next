"""Prototype the residual, bias and LayerNorm stage of the long BERT tiers."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from ml_dtypes import bfloat16
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import include_dirs

WIDTH = 768
COLUMNS = 8


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def layernorm(projection: In, residual: In, parameters: In, normalized: Out, next_input: Out,
              *, rows: CompileTime[int], cores_per_column: CompileTime[int], source_hash: CompileTime[int]):
    fp_row = np.ndarray[(WIDTH,), np.dtype[np.float32]]
    bf_row = np.ndarray[(WIDTH,), np.dtype[bfloat16]]
    fp_matrix = np.ndarray[(rows * WIDTH,), np.dtype[np.float32]]
    bf_matrix = np.ndarray[(rows * WIDTH,), np.dtype[bfloat16]]
    fp_group = np.ndarray[(cores_per_column * WIDTH,), np.dtype[np.float32]]
    bf_group = np.ndarray[(cores_per_column * WIDTH,), np.dtype[bfloat16]]
    parameter_count = 3 * cores_per_column * WIDTH
    params = np.ndarray[(parameter_count,), np.dtype[np.float32]]
    fn = ExternalFunction("bert_long_layernorm", source_file=str(HERE / "long_layernorm.cc"),
                          arg_types=[bf_row, fp_row, fp_row, fp_row, fp_row, fp_row, bf_row],
                          include_dirs=include_dirs())
    rows_per_column = rows // COLUMNS

    def body(projection_in, residual_in, fp_out, bf_out, bias, gamma, beta, norm):
        for dest in (bias, gamma, beta):
            p = residual_in.acquire(1)
            for i in range_(WIDTH):
                dest[i] = p[i]
            residual_in.release(1)
        for _ in range_(rows_per_column // cores_per_column):
            projection = projection_in.acquire(1)
            r = residual_in.acquire(1)
            fp = fp_out.acquire(1)
            bf = bf_out.acquire(1)
            norm(projection, r, bias, gamma, beta, fp, bf)
            projection_in.release(1)
            residual_in.release(1)
            fp_out.release(1)
            bf_out.release(1)

    endpoints, workers = [], []
    for col in range(COLUMNS):
        p = ObjectFifo(bf_group, name=f"projection_{col}", depth=2)
        r = ObjectFifo(fp_group, name=f"residual_{col}", depth=2)
        f = ObjectFifo(fp_group, name=f"normalized_{col}", depth=2)
        b = ObjectFifo(bf_group, name=f"next_{col}", depth=2)
        shim = Tile(col, 0)
        endpoints.append((p.prod(tile=shim), r.prod(tile=shim), f.cons(tile=shim), b.cons(tile=shim)))
        if cores_per_column == 1:
            parts = [(p.cons(), r.cons(), f.prod(), b.prod())]
        else:
            mem = Tile(col, 1)
            offsets = [i * WIDTH for i in range(cores_per_column)]
            def split(fifo, row):
                return [child.cons() for child in fifo.cons().split(
                    offsets, tile=mem, obj_types=[row] * cores_per_column)]
            def join(fifo, row):
                return [child.prod() for child in fifo.prod().join(
                    offsets, tile=mem, obj_types=[row] * cores_per_column)]
            parts = zip(split(p, bf_row), split(r, fp_row), join(f, fp_row), join(b, bf_row))
        for row, ends in enumerate(parts):
            cache = [Buffer(fp_row, name=f"{name}_{col}_{row}") for name in ("bias", "gamma", "beta")]
            workers.append(Worker(body, fn_args=[*ends, *cache, fn],
                                  tile=Tile(col, row + 2), stack_size=0x900))

    def sequence(projection, residual, parameters, normalized, next_input, endpoints):
        group = TaskGroup()
        span = rows_per_column * WIDTH
        param = TensorAccessPattern((parameter_count,), 0, [1, 1, 1, parameter_count], [0, 0, 0, 1])
        for col, (p, r, f, b) in enumerate(endpoints):
            tap = TensorAccessPattern((rows * WIDTH,), col * span, [1, 1, 1, span], [0, 0, 0, 1])
            f.drain(normalized, tap=tap, wait=True, group=group)
            b.drain(next_input, tap=tap, wait=True, group=group)
            r.fill(parameters, tap=param, group=group)
            r.fill(residual, tap=tap, group=group)
            p.fill(projection, tap=tap, group=group)
        group.finish()

    runtime = Runtime(sequence, [bf_matrix, fp_matrix, params, fp_matrix, bf_matrix, endpoints])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cores-per-column", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workers = COLUMNS * args.cores_per_column
    if args.rows <= 0 or args.rows % workers:
        parser.error(f"--rows must be a positive multiple of {workers}")
    args.output.mkdir(parents=True)
    iron.set_current_device(from_name("npu2", n_cols=COLUMNS))
    sources = ("long_layernorm.cc", "long_layernorm.py", "bert_wide.h", "../../include/vecmath.h")
    digest = hashlib.sha256(b"".join((HERE / name).read_bytes() for name in sources))
    layernorm.specialize(rows=args.rows, cores_per_column=args.cores_per_column,
                         source_hash=int(digest.hexdigest()[:8], 16)).compile(
        xclbin_path=str(args.output / "final.xclbin"), inst_path=str(args.output / "insts.bin"))
    metadata = {"rows": args.rows, "width": WIDTH, "cores_per_column": args.cores_per_column}
    (args.output / "layernorm.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
