"""Validate the four non-target streams against their actual shared high images."""

from __future__ import annotations

import argparse
import filecmp
import os
from pathlib import Path
import re
import statistics as st
import subprocess

import numpy as np

from rotated_trial import (
    ANCHOR, ARMS, HARNESS, MODELS, REFERENCE, Trial, attest, conditions,
    digest, owner_check, output_metrics, provenance, read, require, timings, write,
)
from audit_rotated import audit

GEOMETRIES = ((5120, 6144), (5120, 17408), (14336, 5120), (16384, 5120))
T = 256
PAIRS, WARMUP, RUNS = 6, 1, 10
MAX_REGRESSION = 2.0
CDO_PARTS = ('init', 'elfs', 'enable')


def stream_name(n, k):
    return f'gemm_n{n}_k{k}'


def pdi_payload(path, log):
    headers = subprocess.check_output(['bootgen', '-arch', 'versal', '-read', path], text=True)
    log.write_text(headers)
    offsets = re.findall(r'partition_offset \(0x20\) : 0x([\da-f]+)', headers)
    lengths = re.findall(r'total_length \(0x08\) : 0x([\da-f]+)', headers)
    require(len(offsets) == len(lengths) == 1 and 'partition_type[cdo]' in headers, 'unexpected PDI structure')
    offset, length = 4 * int(offsets[0], 16), 4 * int(lengths[0], 16)
    data = path.read_bytes()
    require(0 < offset < offset + length == len(data), 'PDI partition bounds')
    return data[offset:]


def different_input(source, reference, n, k):
    # Reverse all eight slabs and negate alternating slabs. This is a separate
    # contract on output order, with an independent transformed FP64 reference.
    x = np.fromfile(source, '<u2').reshape(k // 64, 8, 64 * 32)
    y = np.fromfile(reference, '<f4').reshape(n, 8, 32)
    b = x[:, ::-1, :].copy()
    b[:, 1::2, :] ^= np.uint16(0x8000)
    ref_b = y[:, ::-1, :].copy()
    ref_b[:, 1::2, :] *= -1
    return b, ref_b


class Compatibility:
    def __init__(self, build, out):
        self.out, self.build = out, build
        self.control = REFERENCE / 'optimized-kernels'
        self.runner = Trial(build, (build / 'audit-high-final/audit.json', build / 'audit-low-final/audit.json'), out)
        self.images, self.files, self.cases = {}, dict(self.runner.files), {}
        self.images['candidate'] = build / 'high/final.xclbin'
        protocol = read(REFERENCE / 'protocol.json')
        self.files.update({str(self.control / f): h for f, h in protocol['bundle_sha']['optimized'].items()})
        manifest = read(self.control / 'manifest.json')
        self.images['control'] = self.control / manifest['contexts']['gemm']
        require(len(manifest['contexts']) == 11, 'wrong integrated context count')
        ref = self.control / 'gemm_n34816_k5120/final.prj/input_with_addresses.mlir'
        ref_receipt = read(ref.parents[1] / 'build.json')
        self.files[str(ref)] = ref_receipt['resources']['evidence'][str(ref.resolve())]
        self.files[str(REFERENCE / 'protocol.json')] = read(ANCHOR / 'identity.json')['protocol_sha']
        attest(self.files)
        candidate = build / 'high/final.prj'
        shared_pdi = candidate / 'main.pdi'
        require(shared_pdi.read_bytes() in self.images['candidate'].read_bytes(), 'wrong shared image payload')
        payload = pdi_payload(shared_pdi, out / 'shared-pdi.log')
        cfg = REFERENCE / 'optimized-contexts.cfg'
        context_lines = [f'xclbin {name} {self.control / file}' for name, file in manifest['contexts'].items()]
        require(cfg.read_text().splitlines() == ['device', *context_lines], 'wrong integrated capacity fixture')
        self.capacity = cfg.read_text()
        for n, k in GEOMETRIES:
            name = stream_name(n, k)
            entry = manifest['kernels'][name]
            require(entry['context'] == 'gemm' and entry['insts'] == f'{name}/insts.bin', name)
            compat = build / f'compat-{n}-{k}'
            private_audit = out / f'audit-{name}'
            audit(compat, ref, private_audit)
            approved = read(private_audit / 'audit.json')
            require(approved['shape'] == [n, k, T] and not approved['weight_low'], 'wrong audited shape')
            pdi = compat / 'final.prj/main.pdi'
            require(payload == pdi_payload(pdi, private_audit / 'pdi.log'), f'{name}: packaged payload differs')
            for part in CDO_PARTS:
                path = Path(f'cdo_main/main_aie_cdo_{part}.bin')
                require((candidate / path).read_bytes() == (compat / 'final.prj' / path).read_bytes(),
                        f'{name}: shared CDO {part} differs')
            files = approved['artifacts']
            self.files[str(compat / 'insts.bin')] = files[str(compat / 'insts.bin')]
            fixture = MODELS / f'pr3-gemm/fixtures/n{n}_k{k}'
            receipt = read(fixture / 'fixture.json')
            require((receipt['n'], receipt['k'], receipt['tokens']) == (n, k, T), 'fixture shape')
            attest(receipt['files'])
            self.files.update(receipt['files'])
            x, ref_a = fixture / 'activations.bin', fixture / 'reference-high.bin'
            b, ref_b = different_input(x, ref_a, n, k)
            inputs = out / name
            inputs.mkdir()
            b.tofile(inputs / 'B.bin')
            ref_b.tofile(inputs / 'B-reference.bin')
            size = n * T * 4
            (inputs / 'poison.bin').write_bytes(b'\xff' * size + b'\x5a' * 256)
            self.files.update({str(p): digest(p) for p in inputs.iterdir()})
            self.cases[name] = dict(n=n, k=k, size=size, w=fixture / 'weights.bin',
                                    A=x, B=inputs / 'B.bin', ref_A=ref_a, ref_B=inputs / 'B-reference.bin',
                                    poison=inputs / 'poison.bin', candidate=compat / 'insts.bin',
                                    control=self.control / entry['insts'])

    def process(self, folder, cfg):
        folder.mkdir()
        path = folder / 'run.cfg'
        path.write_text(cfg)
        env = self.runner.env
        owner_check(folder / 'before.json', env)
        write(folder / 'conditions.json', conditions() | {'affinity': sorted(os.sched_getaffinity(0))})
        p = provenance.capture([str(HARNESS), str(path)], folder / 'process', env, 65)
        owner_check(folder / 'after.json', env)
        require(p['returncode'] == 0 and p['libraries'] == self.runner.libraries, f'{folder}: failed dispatch or XRT identity')
        return (folder / 'process/stdout.log').read_text()

    def one_context(self, arm):
        folder = self.out / f'resident-{arm}'
        code = ['device', f'xclbin G {self.images[arm]}']
        cases = list(enumerate(self.cases.values()))
        for i, d in cases:
            code += [f'kernelx k{i} G {d[arm]}', f'buf w{i} {d["w"].stat().st_size} {d["w"]}',
                     f'buf x{i} {d["A"].stat().st_size} {d["A"]}', f'buf y{i} {d["size"] + 256}']
        outputs, expected = {}, []
        for step, tag in enumerate('ABA'):
            for i, d in cases[::1 if tag == 'A' else -1]:
                p = folder / f'{i}-{step}.bin'
                code += [f'load x{i} {d[tag]}', f'load y{i} {d["poison"]}', f'run k{i} w{i} x{i} y{i}',
                         f'dump y{i} {p} {d["size"] + 256}']
                outputs[i, step] = (p, d[f'ref_{tag}'], d['size'])
                expected.append((str(i), '4'))
        log = self.process(folder, '\n'.join(code) + '\n')
        require(re.findall(r'^run k(\d) \[3 bufs\] -> state (\d+) ', log, re.M) == expected, 'resident completion/order')
        results = {}
        for (i, step), (p, ref, size) in outputs.items():
            with p.open('r+b') as f:
                f.seek(size)
                require(f.read() == b'\x5a' * 256, f'{p}: output guard')
                f.truncate(size)
            if arm == 'candidate':
                require(filecmp.cmp(p, self.out / 'resident-control' / p.name, shallow=False), f'{p}: exact output')
            results.setdefault(list(self.cases)[i], []).append(output_metrics(p, ref, size // 4))
        for i, _ in cases:
            a, b, aa = (outputs[i, j][0] for j in range(3))
            require(filecmp.cmp(a, aa, shallow=False) and not filecmp.cmp(a, b, shallow=False), f'{a}: A/B/A isolation')
        return results

    def time_shape(self, i, name, d, arm):
        folder = self.out / 'timing' / f'{i}-{name}-{arm}'
        p = folder / 'y.bin'
        cfg = [f'device\nxclbin G {self.images[arm]}\nkernelx k G {d[arm]}',
               f'buf w {d["w"].stat().st_size} {d["w"]}', f'buf x {d["A"].stat().st_size} {d["A"]}',
               f'buf y {d["size"]}', *(['run k w x y'] * (WARMUP + RUNS)), f'dump y {p} {d["size"]}']
        ms = timings(self.process(folder, '\n'.join(cfg) + '\n'), WARMUP + RUNS)
        ref = self.out / 'resident-control' / f'{list(self.cases).index(name)}-0.bin'
        require(filecmp.cmp(p, ref, shallow=False), f'{p}: timed output differs')
        value = dict(warmup=ms[:WARMUP], samples=ms[WARMUP:], median=st.median(ms[WARMUP:]))
        write(folder / 'result.json', value)
        return value

    def run(self):
        write(self.out / 'protocol.json', dict(cases=list(self.cases), pairs=PAIRS, excluded_pairs=1,
              warmup_dispatches=WARMUP, dispatches=RUNS, profiling=False, max_regression_percent=MAX_REGRESSION,
              resamples=100_000, seed=26026, images={a: str(p) for a, p in self.images.items()}, files=self.files,
              xrt=self.runner.libraries, driver_sha=digest(Path(__file__))))
        (self.out / 'timing').mkdir()
        log = self.process(self.out / 'unchanged-contexts', self.capacity)
        require(log.count('\nxclbin ') == 11 and 'DONE runs=0' in log, 'unchanged context capacity failed')
        # Complete every exact numerical check before the first timed process pair.
        correctness = {arm: self.one_context(arm) for arm in ARMS}
        write(self.out / 'correctness.json', correctness)
        rows = {name: [] for name in self.cases}
        for i in range(-1, PAIRS):
            for shape_i, (name, d) in enumerate(self.cases.items()):
                order = ARMS[::-1] if i >= 0 and (i + shape_i) % 2 else ARMS
                row = {arm: self.time_shape(i, name, d, arm) for arm in order}
                if i >= 0:
                    rows[name].append(row | {'order': order})
        attest(self.files)
        summary = {k: summarize(v) for k, v in rows.items()}
        write(self.out / 'result.json', dict(rows=rows, summary=summary, passed=all(v['passed'] for v in summary.values())))
        require(all(v['passed'] for v in summary.values()), 'shared high-stream performance gate')


def summarize(rows):
    require(len(rows) == PAIRS, 'missing matched processes')
    c, a = (np.array([row[arm]['median'] for row in rows]) for arm in ARMS)
    saving = c - a
    percent = 100 * saving / c
    sample = np.random.default_rng(26026).integers(0, PAIRS, (100_000, PAIRS))
    ci = np.percentile(np.median(percent[sample], axis=1), [2.5, 97.5]).tolist()
    return dict(control_ms=float(np.median(c)), candidate_ms=float(np.median(a)),
                paired_ms=float(np.median(saving)), paired_percent=float(np.median(percent)),
                ci_percent=ci, wins=int(np.sum(saving > 0)), losses=int(np.sum(saving < 0)),
                passed=float(np.median(percent)) >= -MAX_REGRESSION and ci[0] >= -MAX_REGRESSION)


if __name__ == '__main__':
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('build', 'out'):
        p.add_argument('--' + arg, type=lambda s: Path(s).resolve(), required=True)
    args = p.parse_args()
    require(args.out.is_relative_to(MODELS), 'private output must be under Models/qwen38-27b')
    args.out.mkdir(parents=True, exist_ok=False)
    compat = Compatibility(args.build, args.out)
    with (MODELS / '.npu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compat.run()
