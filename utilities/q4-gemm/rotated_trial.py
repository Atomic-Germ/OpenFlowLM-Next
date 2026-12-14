"""Locked numerical gates and frozen matched timing for the two-slab Q4 trial."""

from __future__ import annotations

import argparse
import filecmp
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys

import numpy as np
from ml_dtypes import bfloat16

from compare import ROOT, conditions, config, digest, output_metrics, timings
from fixtures import pack_q4_1_pool, tile_b

sys.path.insert(0, str(ROOT / 'utilities/prefill-block'))
import runtime_provenance as provenance

N, K, T = 34816, 5120, 256
Y_BYTES = N * T * 4
MODELS = ROOT / 'Models/qwen38-27b'
REFERENCE = MODELS / 'integrated-baseline-5638ac81'
ANCHOR = MODELS / 'q4-arch-5638ac81-20261205'
CAPTURE = MODELS / 'prefill-upgate-replay/run'
PAIRED = MODELS / 'prefill-paired-weights/replay'
FIXTURE = MODELS / 'pr3-gemm/fixtures/n34816_k5120'
HARNESS = MODELS / 'pr3-gemm/harness/run_kernel'
ROLES = ('high', 'low')
ARMS = ('control', 'candidate')
TARGET = 'gemm_n34816_k5120'
PAIRS, WARMUPS, RUNS = 8, 1, 10
MIN_SAVING, MIN_LOWER, MIN_WINS = 7.0, 6.90, 7
CALLS = dict(high=128, low=128)  # two products per companion, 64 layers per block


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def attest(files):
    for path, sha in files.items():
        require(digest(Path(path)) == sha, f'artifact mismatch: {path}')


def kernel_name(role):
    return TARGET + ('_low' if role == 'low' else '')


def owner_check(path, env):
    owners = subprocess.run(['fuser', '-v', '/dev/accel/accel0'], capture_output=True, text=True, timeout=15)
    parts = subprocess.run(['xrt-smi', 'examine', '-r', 'aie-partitions'], env=env,
                           capture_output=True, text=True, timeout=15)
    write(path, {key: dict(status=p.returncode, stdout=p.stdout, stderr=p.stderr)
                 for key, p in [('fuser', owners), ('partitions', parts)]})
    require(Path('/dev/accel/accel0').is_char_device() and owners.returncode == 1 and
            not (owners.stdout + owners.stderr).strip() and parts.returncode == 0 and
            'No hardware contexts running' in parts.stdout, 'NPU owner present or query incomplete')


def cancellation(out):
    """Halfway weight rounding on even/odd rows; distinct lost addends across K64."""
    row = np.arange(N, dtype=np.float32)
    m = np.float32(1) + (row % 64) / np.float32(128)
    d = np.float32(1 / 256)
    blocks = np.full((N, K // 32, 20), 0x11, dtype=np.uint8)
    blocks[..., :2] = np.full(1, d, dtype='<f2').view(np.uint8)
    blocks[..., 2:4] = m.astype('<f2').view(np.uint8).reshape(N, 1, 2)
    w, hi = m + d, (m + d).astype(bfloat16).astype(np.float32)
    lo = (w - hi).astype(bfloat16).astype(np.float32)
    require(np.all(np.abs(lo) == d) and np.unique(lo).size == 2, 'missing halfway cases')
    pack_q4_1_pool(blocks, rs=2).tofile(out / 'weights.bin')
    del blocks
    result = {}
    for tag, factor in [('A', 1), ('B', -2)]:
        x = np.zeros((T, K), dtype=np.float32)
        tokens = np.arange(T)
        x[:, 0] = factor * (2 ** 25)
        x[tokens, 64 * (1 + tokens % 77)] = factor * (1 + tokens % 2)
        x[:, 4992] = -factor * (2 ** 25)
        x[:, -1] = factor * (2048 + 16 * (tokens % 31))
        tiled = tile_b(np.ascontiguousarray(x.astype(bfloat16).T).view(np.uint16), 64, 32, 8, 8, order='k,n')
        result[tag] = out / f'{tag}-x.bin'
        tiled.tofile(result[tag])
        sums = x.astype(np.float64).sum(axis=1)
        for role, component in [('high', w), ('low', lo)]:
            np.multiply.outer(component.astype(np.float64), sums).astype('<f4').tofile(out / f'{tag}-{role}-ref.bin')
    return out / 'weights.bin', result


def summary(rows):
    def effect(c, a):
        saves = c - a
        pct = 100 * saves / c
        samples = np.random.default_rng(763).integers(0, len(c), size=(100_000, len(c)))
        ci = lambda v: np.percentile(np.median(v[samples], axis=1), [2.5, 97.5]).tolist()
        return dict(control_ms=float(np.median(c)), candidate_ms=float(np.median(a)),
                    saving_ms=float(np.median(saves)), saving_percent=float(np.median(pct)),
                    wins=int(np.count_nonzero(saves > 0)), losses=int(np.count_nonzero(saves < 0)),
                    ties=int(np.count_nonzero(saves == 0)), ci_ms=ci(saves), ci_percent=ci(pct))

    require(len(rows) == PAIRS, f'expected exactly {PAIRS} matched pairs')
    medians = {arm: {role: np.array([row[role][arm]['median_ms'] for row in rows]) for role in ROLES}
               for arm in ARMS}
    require(all(np.all(np.isfinite(x) & (x > 0)) for arm in medians.values() for x in arm.values()),
            'missing process medians')
    result = {role: effect(*(medians[a][role] for a in ARMS)) for role in ROLES}
    # Normalize per HF/LF pair for readability; the absolute full-block effect is also retained.
    weights = {role: CALLS[role] / CALLS['high'] for role in ROLES}
    result['combined'] = effect(*(sum(weights[r] * medians[a][r] for r in ROLES) for a in ARMS))
    c = result['combined']
    result['advance'] = (c['saving_percent'] >= MIN_SAVING and c['ci_percent'][0] > MIN_LOWER and
                         c['wins'] >= MIN_WINS and all(result[r]['saving_percent'] >= 0 for r in ROLES))
    return result


class Trial:
    def __init__(self, build, audits, out):
        self.out = out
        anchor = read(ANCHOR / 'identity.json')
        protocol = read(REFERENCE / 'protocol.json')
        require(anchor['source'] == protocol['source'] == '5638ac817d91197f42d33ef1eaaabc5fd461ab36' and
                digest(REFERENCE / 'protocol.json') == anchor['protocol_sha'], 'wrong integrated reference')
        self.anchor = anchor
        self.images = {arm: {} for arm in ARMS}
        self.files = dict(anchor['fixtures'])
        for role, audit_file in zip(ROLES, audits):
            self.images['control'][role] = REFERENCE / 'optimized-kernels' / kernel_name(role)
            self.images['candidate'][role] = build / role
            audit = read(audit_file)
            require(audit['shape'] == [N, K, T] and audit['weight_low'] == (role == 'low'), 'wrong audited role')
            self.files[str(audit_file)] = digest(audit_file)
            for name in ('final.xclbin', 'insts.bin'):
                self.files[str(build / role / name)] = audit['artifacts'][str(build / role / name)]
                p = self.images['control'][role] / name
                self.files[str(p)] = protocol['bundle_sha']['optimized'][f'{kernel_name(role)}/{name}']
            p = ANCHOR / f'control-{role}.bin'
            self.files[str(p)] = anchor['outputs'][kernel_name(role)]['sha256']
        self.libraries = read(ANCHOR / 'control-high/provenance.json')['libraries']
        require(len(self.libraries) == 3, 'missing pinned XRT identities')
        attest({k: v['sha256'] for k, v in self.libraries.items()})
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('XRT_', 'HARNESS_', 'XCL_'))
                    and k != 'LD_PRELOAD'}
        self.env.update(XRT_INI_PATH='/dev/null', HARNESS_TIMEOUT_MS='30000', OPENBLAS_NUM_THREADS='1')

    def process(self, folder, cfg, runs):
        folder.mkdir()
        path = folder / 'run.cfg'
        path.write_text(cfg)
        owner_check(folder / 'before.json', self.env)
        write(folder / 'conditions.json', conditions() | {'affinity': sorted(os.sched_getaffinity(0))})
        log = provenance.capture([str(HARNESS), str(path)], folder / 'process', self.env, 65)
        owner_check(folder / 'after.json', self.env)
        require(log['returncode'] == 0 and log['libraries'] == self.libraries, f'failed run or runtime differs: {folder}')
        return timings((folder / 'process/stdout.log').read_text(), runs)

    def bind_production(self):
        old, paired = read(CAPTURE / 'audit.json'), read(PAIRED / 'report.json')
        require(old['complete'] and paired['control_valid'] and paired['candidate_passed'] and
                paired['slot_identity'], 'unaccepted retained production captures')
        for p in (CAPTURE / 'weights.bin', *(CAPTURE / f'slot{s}-{a}-x.bin' for s in (7, 135) for a in ROLES)):
            self.files[str(p)] = old['artifacts'][str(p)]
        for role in ROLES:
            prefix = 'control' if role == 'high' else 'low'
            for s in (7, 135):
                for a in ROLES:
                    p = PAIRED / f'{prefix}-slot{s}-{a}.bin'
                    self.files[str(p)] = paired['outputs'][str(p)]
        for s in (7, 135):
            p = PAIRED / f'candidate-slot{s}.bin'
            self.files[str(p)] = paired['outputs'][str(p)]

    def resident(self, arm, role, tag, w, inputs, poison):
        folder = self.out / f'{tag}-{arm}-{role}'
        k = self.images[arm][role]
        cfg = config(k, w, inputs[0], folder / 'unused', N, K, T, 0).split('dump y', 1)[0]
        cfg = cfg.replace(f'buf y {Y_BYTES}\n', f'buf y {Y_BYTES + 256}\n')
        paths = [folder / f'{i}.bin' for i in range(len(inputs))]
        for x, p in zip(inputs, paths):
            cfg += f'load x {x}\nload y {poison}\nrun k w x y\ndump y {p} {Y_BYTES + 256}\n'
        self.process(folder, cfg, len(inputs))
        guard = b'\x5a' * 256
        for p in paths:
            with p.open('r+b') as stream:
                stream.seek(Y_BYTES)
                require(stream.read() == guard, f'device wrote past the output: {p}')
                stream.truncate(Y_BYTES)
            output_metrics(p, None, N * T)
        require(filecmp.cmp(paths[0], paths[-1], shallow=False) and
                not filecmp.cmp(paths[0], paths[1], shallow=False), f'A/B/A isolation: {folder}')
        return paths

    def validate(self):
        self.bind_production()
        attest(self.files)
        synth = self.out / 'cancellation'
        synth.mkdir()
        w, xs = cancellation(synth)
        poison = self.out / 'poison.bin'
        with poison.open('xb') as f:
            f.write(b'\xff' * Y_BYTES + b'\x5a' * 256)
        fixture_files = {str(p): digest(p) for p in (*synth.iterdir(), poison)}
        self.files.update(fixture_files)
        protocol = dict(pairs=PAIRS, excluded_process_pairs=1, warmup_dispatches=WARMUPS,
                        timed_dispatches=RUNS, high_low_calls=CALLS, wins_min=MIN_WINS,
                        saving_min=MIN_SAVING, lower_ci_gt=MIN_LOWER, bootstrap_seed=763,
                        bootstrap_pairs=100_000, profile=False, xrt=self.libraries, files=self.files,
                        driver_sha=digest(Path(__file__)))
        write(self.out / 'protocol.json', protocol)
        results, production, folds = {}, {}, {}
        # All unchanged controls, including the captured four products, qualify first.
        for arm in ARMS:
            for role in ROLES:
                folder = self.out / f'fixture-{arm}-{role}'
                dump = folder / 'y.bin'
                self.process(folder, config(self.images[arm][role], FIXTURE / 'weights.bin',
                                            FIXTURE / 'activations.bin', dump, N, K, T, 1), 1)
                metrics = output_metrics(dump, FIXTURE / f'reference-{role}.bin', N * T)
                require(filecmp.cmp(dump, ANCHOR / f'control-{role}.bin', shallow=False),
                        f'{arm}/{role} did not match the complete pinned fixture output')
                labels = [(7, 'high'), (135, 'low'), (7, 'low'), (135, 'high'), (7, 'high')]
                caps = self.resident(arm, role, 'captured', CAPTURE / 'weights.bin',
                                     [CAPTURE / f'slot{s}-{a}-x.bin' for s, a in labels], poison)
                prefix = 'control' if role == 'high' else 'low'
                for (s, a), p in zip(labels, caps):
                    require(filecmp.cmp(p, PAIRED / f'{prefix}-slot{s}-{a}.bin', shallow=False),
                            f'{arm}/{role} differs at captured slot {s}/{a}')
                    production[arm, role, s, a] = np.memmap(p, dtype='<f4', mode='r', shape=(N, T))
                edge = self.resident(arm, role, 'cancellation', w, [xs['A'], xs['B'], xs['A']], poison)
                edge_metrics = [output_metrics(p, synth / f'{tag}-{role}-ref.bin', N * T)
                                for tag, p in zip('ABA', edge)]
                if arm == 'candidate':
                    require(all(filecmp.cmp(p, self.out / f'cancellation-control-{role}' / p.name, shallow=False)
                                for p in edge), f'{role} cancellation output differs')
                results[arm, role] = dict(fixture=metrics, edge=edge_metrics)
            for s in (7, 135):
                h = np.add(*(production[arm, 'high', s, a] for a in ROLES), dtype=np.float32)
                l = np.add(*(production[arm, 'low', s, a] for a in ROLES), dtype=np.float32)
                folded = np.add(h, l, dtype=np.float32)
                if arm == 'candidate':
                    require(folded.tobytes() == folds[s].tobytes(), 'complete FP32 fold differs')
                inactive = np.arange(T) != s
                require(not np.any(folded[:, inactive]) and folded[:, s].tobytes() ==
                        (PAIRED / f'candidate-slot{s}.bin').read_bytes(), 'retained independent fold mismatch')
                if arm == 'control':
                    folds[s] = folded
        attest(self.files)
        write(self.out / 'validated.json', dict(protocol_sha=digest(self.out / 'protocol.json'),
                                               results={f'{a}-{r}': row for (a, r), row in results.items()}))

    def benchmark(self):
        ready = read(self.out / 'validated.json')
        spec = read(self.out / 'protocol.json')
        require(ready['protocol_sha'] == digest(self.out / 'protocol.json') and
                spec['driver_sha'] == digest(Path(__file__)) and
                all(spec['files'][k] == v for k, v in self.files.items()), 'validated protocol mismatch')
        attest(spec['files'])
        root = self.out / 'timing'
        root.mkdir()
        rows = []
        for i in range(-1, PAIRS):
            row = {}
            for role in ROLES[::1 if i % 2 == 0 else -1]:
                reverse = i >= 0 and (i + ROLES.index(role)) % 2
                arms = ARMS[::-1] if reverse else ARMS
                pair = row[role] = dict(order=arms)
                for arm in arms:
                    folder = root / f'{"warmup" if i < 0 else i}-{role}-{arm}'
                    dump = folder / 'y.bin'
                    ms = self.process(folder, config(self.images[arm][role], FIXTURE / 'weights.bin',
                                                    FIXTURE / 'activations.bin', dump, N, K, T, WARMUPS + RUNS),
                                      WARMUPS + RUNS)
                    sha = digest(dump)
                    require(dump.stat().st_size == Y_BYTES and sha == self.anchor['outputs'][kernel_name(role)]['sha256'],
                            f'timed output differs: {folder}')
                    pair[arm] = dict(warmup_ms=ms[:WARMUPS], ms=ms[WARMUPS:], median_ms=st.median(ms[WARMUPS:]), sha256=sha)
                    write(folder / 'result.json', pair[arm])
            if i >= 0:
                rows.append(row)
        attest(spec['files'])
        write(root / 'result.json', dict(rows=rows, summary=summary(rows)))


def main():
    import fcntl  # hardware driver is Linux-only; summary and fixture checks are portable
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('validate', 'time'))
    for name in ('build', 'audit-high', 'audit-low', 'out'):
        p.add_argument('--' + name, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    if a.phase == 'validate':
        a.out.mkdir(parents=True, exist_ok=False)
    trial = Trial(a.build, (a.audit_high, a.audit_low), a.out)
    with (MODELS / '.npu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.phase == 'validate':
            trial.validate()
        else:
            trial.benchmark()


if __name__ == '__main__':
    main()
