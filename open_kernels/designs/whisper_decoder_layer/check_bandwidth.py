"""Compare the same Whisper-sized DMA-only weight stream on four and eight columns."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from check import execute
from geometry import BAND_ROWS, GROUPS, WIDTH, WEIGHT_WORDS
from npu_host import Npu, Stream

PADDED_VOCAB = 51968


def measure(args):
    npu = Npu()
    streams = {}
    inputs = {}
    for cols in (4, 8):
        family = npu.kernel_set(f"roof-{cols}", args.kernels / f"roof-{cols}")
        streams[cols] = Stream(family, f"roof-{cols}", family.dir / "insts.bin")
        header = np.zeros((cols, 16 + WIDTH // 2), dtype=np.int32)
        counts, remainder = divmod(PADDED_VOCAB // BAND_ROWS, cols)
        header[:, 0] = counts
        header[:remainder, 0] += 1
        inputs[cols] = npu.buf(f"activation-{cols}", header.nbytes)
        inputs[cols].write(header)

    packed_bytes = PADDED_VOCAB // BAND_ROWS * GROUPS * WEIGHT_WORDS * 4
    weights = npu.buf("weights", packed_bytes)
    output = npu.buf("output", PADDED_VOCAB * 4)
    weights.zero()
    output.zero()

    timings = {cols: [] for cols in (4, 8)}
    for trial in range(17):
        for cols in ((4, 8) if trial % 2 == 0 else (8, 4)):
            buffers = (weights.bo, inputs[cols].bo, output.bo)
            execute([streams[cols]] * 4, buffers)
            elapsed = execute([streams[cols]] * 8, buffers) / 8
            if trial:
                timings[cols].append(elapsed)
    assert np.count_nonzero(output.read(np.float32)) == 0
    result = {"weight_bytes_per_call": packed_bytes, "trials_ms": timings,
              "median_ms": {cols: statistics.median(t) for cols, t in timings.items()},
              "weight_gb_per_s": {cols: packed_bytes / statistics.median(t) / 1e6
                                  for cols, t in timings.items()}}
    print(json.dumps({k: v for k, v in result.items() if k != "trials_ms"}, indent=2))
    args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernels", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    measure(p.parse_args())
