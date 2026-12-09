"""Check the fused encoder on the NPU against its CPU model and publisher vectors (2026-11-29)."""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bert_npu import BertNpu  # noqa: E402
from bert_ref import layout, pool  # noqa: E402


def packed_groups(lengths, tokens):
    """First-fit groups of text indexes whose tokens, each text on whole cores, fit one dispatch."""
    groups = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        for g in groups:
            if sum(-(-lengths[j] // 8) * 8 for j in g) + lengths[i] <= tokens:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--packed', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--build', type=Path, default=ROOT / 'build')
    p.add_argument('--reference', type=int, default=4, help='dispatches to compare with the CPU model (slow)')
    p.add_argument('--limit', type=int, help='use only the first texts')
    p.add_argument('--pooling', choices=('mean', 'cls', 'nomic'), default='mean')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    cases = np.load(a.cases)
    ids = [cases['ids'][s:e] for s, e in zip(cases['offsets'][:-1], cases['offsets'][1:])][:a.limit]
    npu = BertNpu(a.build, a.packed)
    cls = {'mean': False, 'cls': True, 'nomic': 'nomic'}[a.pooling]
    layers = npu.meta['layers']
    full = layers == npu.model.layers
    publisher = cases['publisher'][:len(ids)] if full and 'publisher' in cases.files else None
    report = {'build': npu.meta['tag'], 'layers': layers, 'texts': len(ids)}

    single = np.zeros((len(ids), npu.model.g.d), np.float32)
    times = []
    for n, text in enumerate(ids):
        single[n] = npu.encode([text], cls)[0][0]
        times.append(npu.ms)
    report['dispatch_ms_median'] = statistics.median(times)

    groups = packed_groups([len(i) for i in ids], npu.tokens)
    shared = np.zeros_like(single)
    for g in groups:
        shared[g] = npu.encode([ids[i] for i in g], cls)[0]
    report['dispatches_packed'] = len(groups)
    report['packed_vs_single_max_abs_difference'] = float(np.abs(single - shared).max())

    cos, err = [], []
    for g in groups[:a.reference]:
        x, seg, spans = layout(npu.model, [ids[i] for i in g], npu.tokens)
        got = npu.dispatch(x, seg)
        want = npu.model.states(x, seg, layers)
        used = seg != 0
        err.append(float(np.abs(got[used] - want[used]).max()))
        cos += [float(c) for c in np.sum(pool(got, spans, cls) * pool(want, spans, cls), 1)]
    if cos:
        report['cpu_model'] = {'dispatches': len(err), 'vector_cosine_min': min(cos), 'state_abs_error_max': max(err)}
    if publisher is not None:
        for name, v in (('single', single), ('packed', shared)):
            c = np.sum(v * publisher, 1)
            report[f'publisher_{name}'] = {'cosine_min': float(c.min()), 'cosine_mean': float(c.mean())}
    print(json.dumps(report, indent=1))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + '\n')
        np.save(a.out.with_suffix('.npy'), single)


if __name__ == '__main__':
    main()
