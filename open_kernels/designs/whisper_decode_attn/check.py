"""Compare standalone Whisper decoder attention against FP64 softmax."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
import time

from ml_dtypes import bfloat16
import numpy as np

from geometry import BLOCK_ROWS, BLOCKS, HEADS, KV_ROWS, OUTPUT_FLOATS, QUERY_FLOATS, SELF_BLOCKS, WIDTH

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'harness'))
from npu_host import COMPLETED, Npu, Stream  # noqa: E402


def pack(q, k, v, rows):
    packet = np.zeros((HEADS, QUERY_FLOATS), dtype=np.float32)
    packet[:, :WIDTH] = q
    packet[:, WIDTH] = rows
    blocks = k.shape[1] // BLOCK_ROWS
    packet[:, WIDTH + 1] = blocks
    shape = (HEADS, blocks, BLOCK_ROWS, WIDTH)
    kv = np.stack((k.reshape(shape), v.reshape(shape)), axis=2)
    return packet, kv


def reference(q, k, v, rows):
    scores = np.einsum('hd,htd->ht', q.astype(np.float64), k.astype(np.float64)) * 0.125
    scores[np.arange(scores.shape[1]) >= rows[:, None]] = -np.inf
    prob = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    attended = np.einsum('ht,htd->hd', prob, v.astype(np.float64))
    return attended, np.pad(prob, ((0, 0), (0, KV_ROWS - k.shape[1])))


def real_query(q_path, model_path):
    from gguf import GGUFReader
    from gguf.quants import dequantize

    snapshot = np.fromfile(q_path, '<f4', count=HEADS * WIDTH).astype(np.float64)
    tensors = {tensor.name: tensor for tensor in GGUFReader(model_path).tensors}
    query = tensors['dec.blocks.0.cross_attn.q.weight']
    weights = dequantize(query.data, query.tensor_type).reshape(HEADS * WIDTH, HEADS * WIDTH)
    bias = tensors['dec.blocks.0.cross_attn.q.bias'].data
    return (weights.astype(np.float64) @ snapshot + bias).astype(np.float32).reshape(HEADS, WIDTH)


def check(args):
    rng = np.random.default_rng(417)
    padded = BLOCK_ROWS * (SELF_BLOCKS if args.self_insts else BLOCKS)
    valid_rows = min(padded, 1500)
    q = rng.normal(0, 0.7, (HEADS, WIDTH)).astype(np.float32)
    k = rng.normal(0, 0.8, (HEADS, padded, WIDTH)).astype(bfloat16)
    v = rng.normal(0, 0.6, k.shape).astype(bfloat16)
    boundary = np.minimum(np.resize([1, 31, 32, 33, 447, 448, 1499, 1500], HEADS), valid_rows)
    k_mask = k.copy()
    padded_rows = np.arange(padded) >= boundary[:, None]
    np.copyto(k_mask, (q[:, None, :] * 80).astype(bfloat16), where=padded_rows[:, :, None])
    cases = {
        'full-context': (q, k, v, np.full(HEADS, valid_rows)),
        'masked-boundaries': (q, k_mask, v, boundary),
        'large-scores': (q * 40, k, v, np.full(HEADS, valid_rows)),
    }
    if args.cross_kv:
        xkv = np.memmap(args.cross_kv, dtype='<f4', mode='r', shape=(1500, 4, 2, HEADS, WIDTH))
        real_k, real_v = np.zeros_like(k), np.zeros_like(v)
        real_k[:, :1500] = xkv[:, 0, 0].transpose(1, 0, 2)
        real_v[:, :1500] = xkv[:, 0, 1].transpose(1, 0, 2)
        actual_q = real_query(args.query_activations, args.model) if args.model else q
        cases['captured-cross-kv'] = (actual_q, real_k, real_v, np.full(HEADS, 1500))

    npu = Npu()
    insts = args.self_insts if args.self_insts else args.kernel / 'insts.bin'
    stream = Stream(npu.kernel_set('whisper-attention', args.kernel), 'attention', insts)
    q_buffer = npu.buf('queries', HEADS * QUERY_FLOATS * 4)
    kv_buffer = npu.buf('cache', HEADS * KV_ROWS * WIDTH * 4)
    out = npu.buf('output', HEADS * OUTPUT_FLOATS * 4)
    expected = {name: reference(*case) for name, case in cases.items()}
    first = {}
    metrics = {name: [] for name in cases}
    for _ in range(4):
        for name, case in cases.items():
            query, kv = pack(*case)
            q_buffer.write(query)
            kv_buffer.write(kv)
            out.zero()
            start = time.perf_counter()
            run = stream.start(q_buffer.bo, kv_buffer.bo, out.bo)
            assert run.wait(5000) == COMPLETED, name
            dispatch_ms = (time.perf_counter() - start) * 1000
            actual = out.read(np.float32).reshape(HEADS, OUTPUT_FLOATS)
            np.testing.assert_array_equal(actual, first.setdefault(name, actual), err_msg=name)
            expected_value, expected_probability = expected[name]
            value_error = actual[:, :WIDTH] - expected_value
            probability_error = actual[:, WIDTH:] - expected_probability
            relative_l2 = float(np.linalg.norm(value_error) / np.linalg.norm(expected_value))
            prob_error = float(np.max(np.abs(probability_error)))
            assert np.isfinite(actual).all() and relative_l2 < 0.001, (name, relative_l2)
            assert prob_error < 0.001, (name, prob_error)
            assert (actual[:, WIDTH:][np.arange(KV_ROWS) >= case[-1][:, None]] == 0).all(), name
            metrics[name].append({'relative_l2': relative_l2, 'max_abs': float(np.max(np.abs(value_error))),
                                  'probability_error': prob_error, 'dispatch_ms': dispatch_ms})
    return {
        'heads': HEADS, 'width': WIDTH, 'kv_capacity': padded, 'instruction_sha256': hashlib.sha256(insts.read_bytes()).hexdigest(),
        'xclbin_sha256': hashlib.sha256((args.kernel / 'final.xclbin').read_bytes()).hexdigest(),
        'cases': {name: {'repeats': len(values), 'max_relative_l2': max(v['relative_l2'] for v in values),
                         'max_absolute_error': max(v['max_abs'] for v in values),
                         'max_probability_error': max(v['probability_error'] for v in values),
                         'shared_machine_median_dispatch_ms': statistics.median(v['dispatch_ms'] for v in values)}
                  for name, values in metrics.items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--cross-kv', type=Path)
    parser.add_argument('--self-insts', type=Path, help='run the 448-position instructions on the cross-attention image')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--query-activations', type=Path)
    args = parser.parse_args()
    if args.self_insts and args.cross_kv:
        parser.error('captured encoder K/V belongs to cross-attention')
    if bool(args.model) != bool(args.query_activations) or (args.model and not args.cross_kv):
        parser.error('provide the model and query activations together with cross K/V')
    result = check(args)
    report = json.dumps(result, indent=2) + '\n'
    args.report.write_text(report)
    print(report, end='')
