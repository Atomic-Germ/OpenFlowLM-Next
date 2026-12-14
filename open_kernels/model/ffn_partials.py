"""Strict multi-piece FFN down check, conditioned on captured NPU h.

One layer's down weight is resident at a time. This is an independent FP64
projection from the captured input, not an end-to-end FFN or state reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decode_bundle import load_bundle
from decode_reference import load_reference, read_capture, sfx
from q4nx import Q4NX, bf16_to_f32, f32_to_bf16
from recipes.load import spec_from_model_dir
from recipes.manifest import manifest
from recipes.qwen35 import layout, ffn_geometry
from recipes.spec import FULL

MAXREL = 0.005


def compare_partials(h, weights, res, partials, closed, split, diagnose_bf16=False):
    """FP64 dot products, each normalized by its own reference maximum.

    Checking every piece prevents opposite errors from cancelling in the sum.
    Zero reference vectors require exact zeros. No reference-side BF16 rounding.
    """
    h, weights, res, closed = [np.asarray(x, dtype=np.float64) for x in (h, weights, res, closed)]
    partials = [np.asarray(x, dtype=np.float64) for x in partials]
    split = [int(k) for k in split]
    if (not split or any(k <= 0 for k in split)
            or h.ndim != 1 or res.ndim != 1 or len(partials) != len(split)
            or sum(split) != h.size or weights.shape != (res.size, h.size)
            or closed.shape != res.shape or any(p.shape != res.shape for p in partials)
            or not h.size or not res.size):
        raise ValueError('invalid shapes or piece partition')
    if not all(np.isfinite(x).all() for x in [h, weights, res, closed, *partials]):
        raise ValueError('non-finite FFN input or capture')
    refs, k0 = [], 0
    for k in split:
        refs.append(weights[:, k0:k0 + k] @ h[k0:k0 + k])
        k0 += k
    pairs = {f'partial{i}': (p, r) for i, (p, r) in enumerate(zip(partials, refs))}
    pairs['sum'] = (sum(partials), sum(refs))
    pairs['closing_residual'] = (closed, res + sum(refs))
    metrics = {}
    for name, (got, ref) in pairs.items():
        if not np.isfinite(ref).all():
            raise ValueError('non-finite FP64 reference')
        scale = float(np.max(np.abs(ref)))
        error = float(np.max(np.abs(got - ref)))
        relative = error / scale if scale else (0.0 if error == 0 else None)
        metrics[name] = dict(maxabs=error, reference_maxabs=scale, maxrel=relative,
                             passed=relative is not None and relative < MAXREL)
    result = dict(passed=all(v['passed'] for v in metrics.values()), metrics=metrics)
    if diagnose_bf16:
        rounded = bf16_to_f32(f32_to_bf16(h.astype(np.float32)))
        result['bf16_input_diagnostic'] = compare_partials(rounded, weights, res, partials, closed, split)
    return result


def read_regions(path, offsets, hidden, intermediate, full, npieces=2):
    data = path.read_bytes()
    prefix = 'AA_' if full else 'A_'
    size = getattr(offsets, prefix + 'BYTES')
    if len(data) != size:
        raise ValueError(f'{path.name}: expected {size} bytes, got {len(data)}')

    def region(name, count, off=None):
        if off is None:
            off = getattr(offsets, prefix + name)
        if off < 0 or off + count * 4 > size:
            raise ValueError(f'{path.name}: {name} outside act buffer')
        a = np.frombuffer(data, np.float32, count=count, offset=off).astype(np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f'{path.name}: non-finite {name}')
        return a

    outs = getattr(offsets, prefix + 'OUT2S', None)
    if outs is None:
        outs = tuple(getattr(offsets, prefix + n) for n in ('OUT2', 'OUT2B'))
    if len(outs) != npieces:
        raise ValueError(f'{path.name}: layout has {len(outs)} down outputs, split has {npieces}')
    return dict(res=region('RES', hidden), h=region('H', intermediate),
                partials=[region('OUT2', hidden, off=o) for o in outs])


def check(model_dir, kernel_dir, out, layers, diagnose_bf16=False):
    spec = spec_from_model_dir(model_dir)
    if spec.family != 'qwen35':
        raise ValueError('only the qwen35 dense FFN is supported')
    meta = load_reference(out)
    selected = load_bundle(kernel_dir, manifest(spec, max_ctx=meta['max_ctx']))
    for key in ('spec_hash', 'build_key'):
        if meta[key] != selected[key]:
            raise ValueError(f'fixture {key} differs from verified export')
    if meta['hidden'] != spec.hidden or meta['layers'] > spec.num_layers:
        raise ValueError('fixture dimensions differ from model')
    if not layers or len(set(layers)) != len(layers) or any(l < 0 or l >= meta['layers'] for l in layers):
        raise ValueError('layers must be distinct indices covered by the fixture')
    split = tuple(ffn_geometry(spec).DOWN_SPLIT) or (spec.intermediate,)
    offsets = layout(spec, max_ctx=meta['max_ctx'])
    model = Q4NX(model_dir / 'model.q4nx')
    results = []
    captures = {}
    for layer in layers:
        # No whole-model materialization: release each down matrix before the next.
        weights = model.matmul_w(f'model.layers.{layer}.mlp.down_proj.weight',
                                 spec.hidden, spec.intermediate).astype(np.float64)
        for token in range(meta['tokens']):
            suffix = sfx(token)
            act = out / f'y_act{layer}{suffix}.bin'
            residual = out / f'y_res{layer}{suffix}.bin'
            regions = read_regions(act, offsets, spec.hidden, spec.intermediate,
                                   spec.layer_types[layer] == FULL, len(split))
            closed = read_capture(residual, spec.hidden)
            result = compare_partials(regions['h'], weights, regions['res'],
                                      regions['partials'], closed, split, diagnose_bf16=diagnose_bf16)
            results.append(dict(layer=layer, token=token, **result))
            for path in (act, residual):
                captures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        del weights
    return dict(version=1, passed=all(r['passed'] for r in results),
                scope='FP64 down projection conditioned on captured NPU h and residual; not full FFN/state accuracy',
                spec_hash=selected['spec_hash'], build_key=selected['build_key'],
                fixture_sha256=hashlib.sha256((out / 'decode_reference.json').read_bytes()).hexdigest(),
                split=list(split), maxrel_bound=MAXREL, layers=layers, tokens=meta['tokens'],
                capture_sha256=captures, results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--kernel-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='completed decode fixture with act/residual captures')
    ap.add_argument('--layers', default='0,3', help='comma-separated layer indices (default: linear 0 and attention 3)')
    ap.add_argument('--diagnose-bf16', action='store_true',
                    help='also measure a rounded-input diagnostic; never changes acceptance')
    args = ap.parse_args()
    try:
        result = check(args.model_dir, args.kernel_dir, args.out,
                       [int(n) for n in args.layers.split(',')], diagnose_bf16=args.diagnose_bf16)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result['passed'] else 1
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f'FAIL: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
