"""Compare native Q6_K vocabulary logits with GGUF FP64 and the matched DMA floor."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from ml_dtypes import bfloat16
import numpy as np

from q6_k_pack import BAND_ROWS, CHANNELS, SUPERBLOCK, TILE_BYTES, tile_q6_k

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from npu_host import Npu, Stream  # noqa: E402


def oracle(tensor, activations, rows, fp32_input):
    precise = activations.astype(np.float64)
    source = activations if fp32_input else activations.astype(bfloat16)
    narrowed = source.astype(np.float64)
    blocks = narrowed.reshape(len(narrowed), -1, 32)
    _, exp = np.frexp(np.max(np.abs(blocks), axis=-1, keepdims=True))
    shift = np.minimum(15 - exp, 126)
    quantized = np.rint(np.ldexp(blocks, shift)).clip(-32768, 32767)
    prepared = np.ldexp(quantized, -shift).reshape(narrowed.shape)
    references = np.zeros((3, len(activations), rows), dtype=np.float64)
    for start in range(0, len(tensor.data), 1024):
        stop = min(len(tensor.data), start + 1024)
        dense = dequantize(tensor.data[start:stop], tensor.tensor_type)
        exact = dense.astype(np.float64)
        references[0, :, start:stop] = prepared @ exact.T
        references[1, :, start:stop] = precise @ exact.T
        references[2, :, start:stop] = precise @ dense.astype(bfloat16).astype(np.float64).T
    return references


def rel_l2(result, expected):
    return float(np.linalg.norm(result - expected) / np.linalg.norm(expected))


def check(args):
    tensor = next(t for t in GGUFReader(args.gguf).tensors if t.name == "dec.token_embd.weight")
    if tensor.tensor_type != GGMLQuantizationType.Q6_K:
        raise ValueError("the tied vocabulary tensor must use Q6_K")
    width, vocab = map(int, tensor.shape)
    rows = (vocab + BAND_ROWS - 1) // BAND_ROWS * BAND_ROWS
    padded = np.zeros((rows, width // CHANNELS, SUPERBLOCK), np.uint8)
    padded[:vocab] = tensor.data.reshape(vocab, width // CHANNELS, SUPERBLOCK)
    single_core = tile_q6_k(padded)
    compact = single_core
    if args.dual_core:
        if rows % (2 * BAND_ROWS):
            raise ValueError("the two-core route needs complete pairs of vocabulary bands")
        call_bytes = 2 * TILE_BYTES
        compact = compact.reshape(rows // (2 * BAND_ROWS), 2, -1, call_bytes).transpose(0, 2, 1, 3).copy()
    activations = np.fromfile(args.activations, dtype="<f4").reshape(-1, width)[args.positions]
    reference, gguf, bf16_weights = oracle(tensor, activations, rows, args.fp32_input)

    npu = Npu()
    streams, weights = {}, {}
    for name in ("head", "floor"):
        root = args.kernels / name
        streams[name] = Stream(npu.kernel_set(name, root), name, root / "insts.bin")
    np.testing.assert_array_equal(streams["head"].words, streams["floor"].words)
    weights["head"] = npu.buf("Q6_K weights", compact.nbytes)
    weights["head"].write(compact)
    weights["floor"] = weights["head"]
    if args.native_control:
        root = args.native_control
        name = "native_control"
        streams[name] = Stream(npu.kernel_set(name, root), name, root / "insts.bin")
        if args.control_dual_core:
            weights[name] = weights["head"]
        else:
            weights[name] = npu.buf("single-core Q6_K weights", single_core.nbytes)
            weights[name].write(single_core)
    if args.q8_kernels:
        streams["q8"] = Stream(npu.kernel_set("q8", args.q8_kernels), "q8", args.q8_kernels / "insts.bin")
        weights["q8"] = npu.buf("Q8 weights", args.q8_weights.stat().st_size)
        weights["q8"].load(args.q8_weights)
    native_dtype = np.float32 if args.fp32_input else bfloat16
    inputs = npu.buf("activation", width * np.dtype(native_dtype).itemsize)
    q8_inputs = npu.buf("Q8 activation", width * 2) if args.fp32_input and "q8" in streams else inputs
    output = npu.buf("logits", rows * 4)
    buffers = {name: (weights[name].bo, (q8_inputs if name == "q8" else inputs).bo, output.bo)
               for name in streams}

    observations = []
    required = []
    for position, x, expected, exact, host in zip(args.positions, activations, reference, gguf, bf16_weights, strict=True):
        inputs.write(x.astype(native_dtype))
        if q8_inputs is not inputs:
            q8_inputs.write(x.astype(bfloat16))
        note = {"position": position}
        for name in streams:
            if name == "floor":
                continue
            streams[name].run(*buffers[name])
            streams[name].run(*buffers[name])
            logits = output.read(np.float32)
            top = int(logits[:vocab].argmax())
            note[name] = {"l2_prepared_q6_k": rel_l2(logits, expected), "l2_fp64_gguf": rel_l2(logits, exact),
                          "l2_bf16_weights": rel_l2(logits, host), "argmax": top}
            required.extend((np.isfinite(logits).all(), np.all(logits[vocab:] == 0)))
            if name in ("head", "native_control"):
                required.append(note[name]["l2_prepared_q6_k"] < 1e-4)
        note["host_argmax"] = int(host[:vocab].argmax())
        note["gguf_argmax"] = int(exact[:vocab].argmax())
        note["prepared_argmax"] = int(expected[:vocab].argmax())
        note["fp64_margin_at_head_argmax"] = float(exact[note["gguf_argmax"]] - exact[note["head"]["argmax"]])
        observations.append(note)

    trials = {name: [] for name in streams}
    for cycle in range(17):
        order = list(streams) if cycle % 2 == 0 else list(reversed(streams))
        for name in order:
            streams[name].run(*buffers[name])
            elapsed = streams[name].run(*buffers[name])
            if cycle:
                trials[name].append(elapsed)
    result = {"cores_per_column": 2 if args.dual_core else 1, "fp32_input": args.fp32_input,
              "weight_bytes": {name: buf.nbytes for name, buf in weights.items()},
              "head_sha256": hashlib.sha256((args.kernels / "head/final.xclbin").read_bytes()).hexdigest(),
              "logits": observations, "median_ms": {name: statistics.median(times) for name, times in trials.items()},
              "paired_head_over_floor": statistics.median(head / floor for head, floor in
                                                          zip(trials["head"], trials["floor"], strict=True)),
              "trials_ms": trials}
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "trials_ms"}, indent=2))
    assert all(required), "native Q6_K failed the finite, padded-vocabulary, or FP64-reference check"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True, help="captured FP32 input vectors")
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 2, 12, 64, 127, 255, 447])
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--dual-core", action="store_true", help="interleave each packet across two 128-row bands")
    parser.add_argument("--fp32-input", action="store_true", help="use the direct FP32 activation build")
    parser.add_argument("--native-control", type=Path, help="compare another native build at the same input precision")
    parser.add_argument("--control-dual-core", action="store_true", help="the native control shares the interleaved weights")
    parser.add_argument("--q8-kernels", type=Path)
    parser.add_argument("--q8-weights", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.q8_kernels) != bool(args.q8_weights):
        parser.error("the Q8 comparison requires both the kernel directory and the packed weights")
    if args.control_dual_core and not (args.dual_core and args.native_control):
        parser.error("the dual-core control requires a dual-core candidate and a native control directory")
    check(args)
