"""Prototype the long BERT attention input preparation and head-major layout."""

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
from ironutil import Pipeline, include_dirs

HEAD_DIM, HEADS, COLUMNS, DRAIN_ROWS = 64, 12, 8, 32
FEATURES = 3 * HEADS * HEAD_DIM


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def qkv(projection: In, bias: In, rotary: In, attention: Out, *,
        rows: CompileTime[int], sequence_length: CompileTime[int], source_hash: CompileTime[int]):
    row = np.ndarray[(FEATURES,), np.dtype[bfloat16]]
    bias_type = np.ndarray[(2 * FEATURES,), np.dtype[bfloat16]]
    rotary_row = np.ndarray[(HEAD_DIM,), np.dtype[np.float32]]
    matrix = np.ndarray[(rows * FEATURES,), np.dtype[bfloat16]]
    rotations = np.ndarray[(rows * HEAD_DIM,), np.dtype[np.float32]]
    prepare = ExternalFunction("bert_long_qkv", source_file=str(HERE / "long_qkv.cc"),
                               arg_types=[row, bias_type, rotary_row, row], include_dirs=include_dirs())
    rows_per_col = rows // COLUMNS

    def body(projected, rope, prepared, cache, run):
        for part in range_(2):
            p = projected.acquire(1)
            for i in range_(FEATURES):
                cache[part * FEATURES + i] = p[i]
            projected.release(1)
        for _ in range_(rows_per_col):
            p = projected.acquire(1)
            r = rope.acquire(1)
            out = prepared.acquire(1)
            run(p, cache, r, out)
            projected.release(1)
            rope.release(1)
            prepared.release(1)

    endpoints, workers = [], []
    for col in range(COLUMNS):
        p = ObjectFifo(row, name=f"projected_{col}", depth=2)
        r = ObjectFifo(rotary_row, name=f"rope_{col}", depth=2)
        out = ObjectFifo(row, name=f"prepared_{col}", depth=2)
        shim = Tile(col, 0)
        endpoints.append((p.prod(tile=shim), r.prod(tile=shim), out.cons(tile=shim)))
        cache = Buffer(bias_type, name=f"bias_{col}")
        workers.append(Worker(body, fn_args=[p.cons(), r.cons(), out.prod(), cache, prepare],
                              tile=Tile(col, 2), stack_size=0x900))

    def sequence(projection, bias, rotary, attention, endpoints):
        fits = TaskGroup()
        for col, (p, r, _) in enumerate(endpoints):
            p.fill(bias, tap=TensorAccessPattern((2 * FEATURES,), 0, [1, 1, 1, 2 * FEATURES], [0, 0, 0, 1]),
                   group=fits)
            for source, fifo, stride in ((projection, p, FEATURES), (rotary, r, HEAD_DIM)):
                span = rows_per_col * stride
                tap = TensorAccessPattern((rows * stride,), col * span, [1, 1, 1, span], [0, 0, 0, 1])
                fifo.fill(source, tap=tap, group=fits)
        pipe = Pipeline(2)
        for start in range(0, rows_per_col, DRAIN_ROWS):
            for col, (_, _, out) in enumerate(endpoints):
                batch, token = divmod(col * rows_per_col + start, sequence_length)
                offset = batch * sequence_length * FEATURES + token * HEAD_DIM
                tap = TensorAccessPattern((rows * FEATURES,), offset,
                                          [1, DRAIN_ROWS, 3 * HEADS, HEAD_DIM],
                                          [0, HEAD_DIM, sequence_length * HEAD_DIM, 1])
                pipe.drain(out, attention, tap)
        pipe.finish()
        fits.finish()

    runtime = Runtime(sequence, [matrix, bias_type, rotations, matrix, endpoints])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % (COLUMNS * DRAIN_ROWS):
        parser.error(f"--rows must be a positive multiple of {COLUMNS * DRAIN_ROWS}")
    if args.seq not in (2048, 4096, 8192) or args.rows % args.seq:
        parser.error("--seq must be 2048, 4096 or 8192 and divide --rows")
    args.output.mkdir(parents=True)
    iron.set_current_device(from_name("npu2", n_cols=COLUMNS))
    sources = ("long_qkv.cc", "long_qkv.py", "../../include/vecmath.h")
    digest = hashlib.sha256(b"".join((HERE / name).read_bytes() for name in sources))
    qkv.specialize(rows=args.rows, sequence_length=args.seq, source_hash=int(digest.hexdigest()[:8], 16)).compile(
        xclbin_path=str(args.output / "final.xclbin"), inst_path=str(args.output / "insts.bin"))
    meta = {"rows": args.rows, "sequence": args.seq, "head_dim": HEAD_DIM, "heads": HEADS,
            "layout": "batch,QKV,head,row,channel"}
    (args.output / "qkv.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
