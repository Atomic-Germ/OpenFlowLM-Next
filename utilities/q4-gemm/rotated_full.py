"""Private full-model acceptance of the already audited rotated Q4 artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from rotated_trial import ANCHOR, ARMS, HARNESS, MODELS, REFERENCE, TARGET, attest, digest, owner_check, provenance, read, require, write
from rotated_compat import GEOMETRIES, stream_name

HELPERS = MODELS.parents[1] / 'utilities/prefill-block'
sys.path.insert(0, str(HELPERS))
import pipeline_capture as capture
import pipeline_evidence as evidence
from pipeline_campaign import validate_disabled_log

SOURCE = '5638ac817d91197f42d33ef1eaaabc5fd461ab36'
SHARED = REFERENCE / 'optimized-kernels'
CLI = REFERENCE / 'cli/open_qwen36_cli'
APP = REFERENCE / 'app-buildroot/build/src/oflm'
ADAPTER = REFERENCE / 'application-adapter.py'
ADAPTER_SHA = '81b815bf0f00d192a92210ab352f5f095ea50ae5575552ad27363797b15ec97d'
TIMING = MODELS / 'attention-acceptance-restart-U9bDMV/timing_capture.py'
PAIRS = {256: 6, 1024: 6, 4096: 8}
PROMPTS = (256, 257, 1024, 4095, 4096)
AFFINITY = list(range(20))
IDS, CTX = 18, 8448
POLICY = dict(load1_max=4.0, cpu_busy_max=25.0, sample_s=2, temp_max_c=80,
              pair_temp_delta_max_c=12, ram_min_gib=35, wait_s=600, poll_s=30)
DEVICE = Path('/sys/bus/pci/devices/0000:67:00.1')
GIB = 1024 ** 3


class LaunchBlocked(RuntimeError):
    pass


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_files(bundle):
    return {str(p.relative_to(bundle)): p for p in
            [bundle / 'manifest.json', *(p for p in bundle.glob('*/*') if p.name in ('insts.bin', 'final.xclbin'))]}


def significant_counts(manifest):
    counts = Counter()
    for kind in manifest['layers']:
        graph = manifest['layer_types'][kind]['gemm_block']
        for step in graph['program'] + graph['ffn_program']:
            key = step['kernel']
            counts[key] += 2
            counts[graph['low_kernels'][key]] += 2
    return dict(counts)


def observed_dispatches(text, expected, blocks=1):
    rows = re.findall(r'^\s+(gemm_n\d+_k\d+(?:_low)?)\s+(\d+) calls\s+([\d.]+) ms total', text, re.M)
    width = len(expected)
    require(len(rows) == width * blocks, 'production GEMM dispatch count/coverage differs')
    total = Counter()
    for i in range(0, len(rows), width):
        block = rows[i:i + width]
        require({k: int(n) for k, n, _ in block} == expected, 'production GEMM dispatch count/coverage differs')
        for k, _, ms in block:
            total[k] += float(ms)
    return {k: dict(calls=n * blocks, submit_wait_ms=total[k]) for k, n in expected.items()}


def sample_sysfs():
    cpu = Path('/sys/devices/system/cpu/cpufreq')
    def values(pattern):
        return {str(p): p.read_text().strip() for p in sorted(cpu.glob(pattern))}
    return dict(governor=values('policy*/scaling_governor'), ceiling=values('policy*/scaling_max_freq'),
                floor=values('policy*/scaling_min_freq'), current_khz=values('policy*/scaling_cur_freq'),
                platform=Path('/sys/firmware/acpi/platform_profile').read_text().strip(),
                driver=Path('/sys/module/amdxdna/version').read_text().strip(),
                firmware=(DEVICE / 'fw_version').read_text().strip())


def host_sample(env, wait=0):
    def ticks():
        return np.array([int(a) for a in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]], dtype=np.int64)
    start = ticks()
    if wait:
        time.sleep(wait)
    d = ticks() - start
    temps = {str(f.parent): int(f.read_text()) / 1000 for f in Path('/sys/class/thermal').glob('thermal_zone*/temp')}
    p = subprocess.run(['xrt-smi', 'examine', '-r', 'platform'], env=env, text=True, capture_output=True, check=True, timeout=15)
    mode = re.search(r'Power Mode\s*:\s*(\w+)', p.stdout)
    require(mode, 'NPU power policy not observable')
    mmap = Path('/proc/meminfo').read_text()
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), load=os.getloadavg(),
                busy_percent=100 * float((d.sum() - d[3] - d[4]) / d.sum()) if wait else None,
                mem_available_gib=int(re.search(r'^MemAvailable:\s+(\d+)', mmap, re.M)[1]) / 1024 ** 2,
                temperature_c=temps, sysfs=sample_sysfs(), affinity=sorted(os.sched_getaffinity(0)),
                npu_mode=mode[1], npu=p.stdout,
                processes=subprocess.check_output(['ps', '-eo', 'pid,comm,rss,pcpu', '--sort=-pcpu'], text=True).splitlines()[:16])


def read_power(row):
    return ({k: v for k, v in row['sysfs'].items() if k != 'current_khz'}, row['npu_mode'], row['affinity'])


def effect(control, candidate, samples):
    a, b = map(np.asarray, (control, candidate))
    require(np.all(np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)), 'invalid paired measurement')
    values = a - b
    relative = 100 * values / a
    ci = lambda x: np.quantile(np.median(x[samples], axis=1), [.025, .975]).tolist()
    return dict(control=float(np.median(a)), candidate=float(np.median(b)),
                saving=float(np.median(values)), percent=float(np.median(relative)),
                ci=ci(relative), ci_absolute=ci(values), wins=int(np.sum(values > 0)),
                losses=int(np.sum(values < 0)), ties=int(np.sum(values == 0)))


class Campaign:
    def __init__(self, out):
        self.out = out
        self.bundles = {'control': SHARED, 'candidate': out / 'kernels'}
        self.ref = read(REFERENCE / 'protocol.json')
        require(self.ref['source'] == SOURCE and digest(REFERENCE / 'protocol.json') == read(ANCHOR / 'identity.json')['protocol_sha'],
                'wrong integrated control receipt')
        self.config = read(SHARED / 'manifest.json')
        self.info = evidence.manifest_info(self.config, 64) | {'real_vocab': self.config['spec']['real_vocab']}
        self.counts = significant_counts(self.config)
        require(self.info['block_tokens'] == 256 and len(self.config['contexts']) == 11, 'wrong benchmark geometry')
        self.xrt = {k: v['sha256'] for k, v in read(ANCHOR / 'control-high/provenance.json')['libraries'].items()}
        attest(self.xrt)
        require(digest(TIMING) == self.ref['timing_capture_sha'] and digest(ADAPTER) == ADAPTER_SHA, 'retained helper changed')
        self.timer = load_module('accepted_timing_capture', TIMING)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('OFLM_', 'XRT_', 'XCL_', 'OMP_', 'GOMP_', 'MKL_', 'HARNESS_', 'LD_DEBUG'))
                    and k not in ('LD_PRELOAD', 'LD_AUDIT')}
        self.opts = self.ref['threads'] | self.ref['runtime_opt_ins'] | dict(
            OFLM_OPEN_PREFILL_PRECISION='paired', OFLM_OPEN_LAYER_MAJOR='0',
            LD_LIBRARY_PATH='/opt/xilinx/xrt/lib', XILINX_XRT='/opt/xilinx/xrt', XRT_INI_PATH='/dev/null')
        self.env.update(self.opts)

    def prepare(self, build, compatibility):
        quiet = read(compatibility / 'protocol.json')
        require(read(compatibility / 'result.json')['passed'], 'compatibility not accepted')
        attest(quiet['files'])
        upgate = read(build / 'trial/timing/result.json')
        require(upgate['summary']['advance'], 'target isolated gate not accepted')
        fixed = {str(CLI): self.ref['executable_sha'], str(APP): read(REFERENCE / 'application.json')['executable']['sha256'],
                 str(TIMING): self.ref['timing_capture_sha'], str(ADAPTER): ADAPTER_SHA,
                 str(HARNESS): quiet['files'][str(HARNESS)],
                 **{str(Path(m.__file__)): digest(Path(m.__file__)) for m in (capture, evidence, provenance)},
                 **{str(capture.MODEL / k): v for k, v in self.ref['model_sha'].items()},
                 **{str(REFERENCE / f'prompt-{n}.txt'): self.ref['prompt_sha'][str(n)] for n in PROMPTS}}
        control_files = self.ref['bundle_sha']['optimized']
        attest(fixed | {str(SHARED / name): sha for name, sha in control_files.items()})
        replacements = {self.config['contexts']['gemm']: build / 'high/final.xclbin',
                        self.config['kernels'][TARGET]['insts']: build / 'high/insts.bin',
                        self.config['contexts'][TARGET + '_low']: build / 'low/final.xclbin',
                        self.config['kernels'][TARGET + '_low']['insts']: build / 'low/insts.bin'}
        for n, k in GEOMETRIES:
            name = self.config['kernels'][stream_name(n, k)]
            require(name['context'] == 'gemm', 'not a shared high stream')
            replacements[name['insts']] = build / f'compat-{n}-{k}/insts.bin'
        require(len(replacements) == 8 and replacements.keys() <= control_files.keys(), 'wrong artifact delta')
        attest({str(src): quiet['files'][str(src)] for src in replacements.values()})
        candidate = self.bundles['candidate']
        for name in sorted(control_files):
            dest = candidate / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name == 'manifest.json':
                shutil.copyfile(SHARED / name, dest)
            else:
                dest.symlink_to(replacements.get(name, SHARED / name))
        hashes = {arm: {k: digest(v) for k, v in runtime_files(p).items()} for arm, p in self.bundles.items()}
        require(hashes['control'] == control_files and hashes['candidate'].keys() == control_files.keys() and
                {k for k in control_files if control_files[k] != hashes['candidate'][k]} == replacements.keys(),
                'unexpected runtime artifact difference')
        record = dict(reference=SOURCE, source=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      executable_and_inputs=fixed, xrt=self.xrt, driver_sha=digest(Path(__file__)),
                      replacements={k: str(v) for k, v in replacements.items()}, bundle_sha=hashes,
                      pairs=PAIRS, warmup_process_pairs=1, measured_steps=16, excluded_generated_steps=1,
                      profiling=False, runtime_settings=self.opts, cpu_affinity=AFFINITY, pre_launch=POLICY,
                      limits=dict(primary_percent=2.0, primary_ci_min=0.0, wins={256: 5, 1024: 5, 4096: 7},
                                  short_min_percent=0.0, decode_rss_hwm_max_regression_percent=2.0),
                      compatibility_sha=digest(compatibility / 'result.json'), target_isolated_sha=digest(build / 'trial/timing/result.json'))
        write(self.out / 'protocol.json', record)
        saves = {k: v['paired_ms'] for k, v in read(compatibility / 'result.json')['summary'].items()}
        saves.update({TARGET: upgate['summary']['high']['saving_ms'], TARGET + '_low': upgate['summary']['low']['saving_ms']})
        write(self.out / 'isolated.json', dict(savings_ms=saves, target_joint_ms=upgate['summary']['combined']['saving_ms']))
        print('Frozen 93-file bundles; exactly eight runtime changes', flush=True)

    def load(self):
        self.protocol = read(self.out / 'protocol.json')
        require(self.protocol['driver_sha'] == digest(Path(__file__)) and self.protocol['pre_launch'] == POLICY and
                self.protocol['runtime_settings'] == self.opts and self.protocol['xrt'] == self.xrt, 'campaign implementation changed')
        attest({str(bundle / p): h for arm, bundle in self.bundles.items() for p, h in self.protocol['bundle_sha'][arm].items()})
        attest({k: v for k, v in self.protocol['executable_and_inputs'].items() if not k.endswith('/model.q4nx')})
        os.sched_setaffinity(0, AFFINITY)

    def preflight(self, folder, matched=None):
        deadline = time.monotonic() + POLICY['wait_s']
        samples = []
        while True:
            row = host_sample(self.env, POLICY['sample_s'])
            samples.append(row)
            require(row['affinity'] == AFFINITY and row['npu_mode'] == 'default' and
                    row['sysfs']['platform'] == 'balanced' and row['sysfs']['firmware'] == '1.1.2.64' and
                    row['sysfs']['governor'] and set(row['sysfs']['governor'].values()) == {'powersave'},
                    'hardware policy changed')
            if matched:
                require(read_power(row) == read_power(matched), 'matched arm policy changed')
            max_t = max(row['temperature_c'].values(), default=None)
            peer_t = max(matched['temperature_c'].values(), default=None) if matched else None
            if (row['mem_available_gib'] >= POLICY['ram_min_gib'] and row['load'][0] <= POLICY['load1_max'] and
                row['busy_percent'] <= POLICY['cpu_busy_max'] and (max_t is None or max_t <= POLICY['temp_max_c']) and
                (max_t is None or peer_t is None or abs(max_t - peer_t) <= POLICY['pair_temp_delta_max_c'])):
                write(folder / 'preflight.json', samples)
                return row
            if time.monotonic() + POLICY['poll_s'] > deadline:
                write(folder / 'preflight.json', samples)
                raise LaunchBlocked(f'pre-launch resource envelope did not clear: {folder}')
            print(f'Waiting for launch envelope: {folder.name}, load {row["load"][0]:.2f}, RAM {row["mem_available_gib"]:.1f} GiB', flush=True)
            time.sleep(POLICY['poll_s'])

    def same_runtime(self, row):
        require({k: v['sha256'] for k, v in row['runtime']['after'].items()} == self.xrt,
                'actual XRT mapping differs')

    def capacity(self, arm):
        d = self.out / f'capacity-{arm}'
        d.mkdir()
        cfg = d / 'contexts.cfg'
        cfg.write_text('device\n' + ''.join(f'xclbin {k} {self.bundles[arm] / v}\n' for k, v in self.config['contexts'].items()))
        with capture.lock_exclusive(capture.LOCK):
            owner_check(d / 'before.json', self.env)
            live = provenance.capture([str(HARNESS), str(cfg)], d / 'process', self.env | {'LD_DEBUG': 'libs'}, 65)
            owner_check(d / 'after.json', self.env)
            log = (d / 'process/stdout.log').read_text()
            trace = (d / 'process/stderr.log').read_text()
            libraries = {str(Path(p).resolve()) for p in re.findall(r'calling init:\s+([^\s]+/libxrt_\S+)', trace)}
            require(live['returncode'] == 0 and log.count('\nxclbin ') == 11 and 'DONE runs=0' in log and
                    {p: digest(Path(p)) for p in libraries} == self.xrt, f'{arm} capacity qualification failed')
        print(d.name, 'PASS', flush=True)

    def request(self, arm, n, name, purpose, matched=None):
        d = self.out / name
        d.mkdir()
        env = self.env.copy()
        cmd = [str(CLI), '--model', str(capture.MODEL), '--kernels', str(self.bundles[arm]), '--layers', '64',
               '--max-ctx', str(CTX), '--max-tokens', str(IDS), '--quiet', '--pmode', 'none',
               '--decode-route', 'npu', '--gemm-block', '--block-major']
        ids = REFERENCE / f'prompt-{n}.txt'
        if purpose == 'resident':
            requests = d / 'requests'
            requests.mkdir()
            resident_ids = d / 'ids.txt'
            a = ids.read_text()
            resident_ids.write_text(a + ','.join(map(str, capture.fixture(255, seed=26027))) + '\n' + a)
            cmd += ['--ids-list', str(resident_ids), '--list-out', str(requests)]
        else:
            cmd += ['--ids-file', str(ids)]
        if purpose == 'state':
            cmd += ['--dump-logits', str(d / 'logits')]
            for i in range(64) if n == 256 else (0, 3, 62, 63):
                state = self.config['layer_types'][self.config['layers'][i]]['buffers']['state']
                size = state['bytes'] if state['kind'] == 'linear' else (n + IDS - 1) * state['row']
                cmd += ['--dump-state', f'{i}:0:{size}:{d / f"state-{i}.bin"}']
            if n == 256:
                cmd += ['--dump-act', f'3:0:274432:{d / "act-3.bin"}', '--dump-global', f'ptab:0:559104:{d / "ptab.bin"}']
            if n in (256, 4095):
                env['OFLM_OPEN_DISPATCH_LOG'] = '1'
        write(d / 'invocation.json', dict(argv=cmd, settings=self.opts | ({'OFLM_OPEN_DISPATCH_LOG': '1'} if 'OFLM_OPEN_DISPATCH_LOG' in env else {})))
        monitor = capture if purpose == 'resident' else self.timer
        with capture.lock_exclusive(capture.LOCK):
            start = self.preflight(d, matched)
            owner_check(d / 'before.json', env)
            try:
                record = monitor.capture_process(cmd, env, d / 'run.log', timeout=1500, executable=evidence.fingerprint(CLI), interval=.1)
            finally:
                owner_check(d / 'after.json', env)
        finish = host_sample(env)
        self.same_runtime(record)
        require(read_power(finish) == read_power(start), 'hardware policy changed during capture')
        log = (d / 'run.log').read_text()
        require(not re.search(r'ERROR|TIMEOUT|NOAVAIL|DIFFERS FROM', log), 'execution error in capture')
        record.update(arm=arm, purpose=purpose, conditions_start=start, conditions_end=finish)
        if purpose == 'resident':
            def sample(i, size):
                p = requests / f'p{i}_logits.f32'
                require(p.stat().st_size == size * self.info['real_vocab'] * 4 and
                        np.isfinite(np.fromfile(p, '<f4')).all(), 'resident logits coverage')
                tokens = [int(x) for x in (requests / f'p{i}_gen.txt').read_text().strip().split(',')]
                require(len(tokens) == IDS, 'resident continuation length')
                return dict(logits=digest(p), ids=tokens)
            record['requests'] = [sample(i, size) for i, size in enumerate((257, 255, 257))]
            require(record['requests'][0] == record['requests'][2] != record['requests'][1], 'A/B/A mismatch')
        else:
            # The destructor may append dispatch statistics after the DONE marker.
            end = log.rfind('\nDONE')
            require(end >= 0, 'missing CLI completion')
            record.update(validate_disabled_log(log[:end + 5], 'prefill', n, IDS, self.info))
            steps = record['generated_steps']
            require(len(steps) == IDS - 1, 'genuine generated step count')
            record['steady_ms'] = sum(s['total_ms'] for s in steps[1:]) / 16
            if purpose == 'state':
                record['binaries'] = self.compare_retained_state(d, n, record)
                if 'OFLM_OPEN_DISPATCH_LOG' in env:
                    record['dispatches'] = observed_dispatches(log, self.counts, math.ceil(n / 256))
            else:
                gold = read(REFERENCE / f'timing-{n}-1-optimized/capture.json')
                require(record['generated_ids'] == gold['generated_ids'], 'timed greedy IDs differ from pinned optimized control')
        write(d / 'capture.json', record)
        print(name, 'PASS', flush=True)
        return record

    def compare_retained_state(self, folder, n, record):
        if n == 256:
            source = REFERENCE / 'combined-256'
            require(read(source / 'result.json') == {'exact_binary_files': 85, 'exact_ids': 18, 'layers': 64}, 'unaccepted short state')
            expected = {p.name: digest(p) for p in source.glob('*.bin')}
            require(len(expected) == 85, 'short all-layer state coverage')
            gold_ids = read(REFERENCE / 'timing-256-1-optimized/capture.json')['generated_ids']
        else:
            old = read(REFERENCE / f'state-{n}-optimized/capture.json')
            expected, gold_ids = old['binaries'], old['generated_ids']
            require(len(expected) == 23, 'sampled long state coverage')
        actual = {p.name: digest(p) for p in folder.glob('*.bin')}
        require(actual == expected and record['generated_ids'] == gold_ids, f'{n}-token exact state or logits differ')
        return actual

    def application(self):
        (self.out / 'app-buildroot').symlink_to(REFERENCE / 'app-buildroot', target_is_directory=True)
        # Application provenance inventories everything under the bundle. Give
        # it the same runtime files without the integrated build intermediates.
        app_bundles = self.bundles | {'control': self.out / 'app-control-kernels'}
        for name, origin in runtime_files(self.bundles['control']).items():
            path = app_bundles['control'] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(origin)
        require({k: digest(v) for k, v in runtime_files(app_bundles['control']).items()} ==
                self.protocol['bundle_sha']['control'], 'app control runtime view changed')
        receipts = {}
        for arm in ARMS:
            replies = {}
            for step in ('run', 'serve'):
                d = self.out / f'app-check-{step}-{arm}'
                d.mkdir()
                self.preflight(d)
                owner_check(d / 'before.json', self.env)
                env = self.env | {'INTEGRATED_BUNDLE': str(app_bundles[arm])}
                env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(HELPERS), env.get('PYTHONPATH'))))
                subprocess.run([sys.executable, ADAPTER, '--root', self.out, '--stage', step,
                                '--arm', 'on', f'--label=-{arm}'], env=env, check=True)
                owner_check(d / 'after.json', self.env)
                app = self.out / f'app-{step}-on-{arm}'
                row = read(app / 'capture.json')
                self.same_runtime(row)
                log = (app / 'run.log').read_text()
                require(row['before'] == row['after'] and 'prefill-route block' in log and
                        str(app_bundles[arm]) in log, 'app bundle, route or identity differs')
                if step == 'run':
                    answer = re.findall(r'Model RAW Output:\s*\n(.*?)\n\s*\n', log, re.S)
                    require(len(answer) == 1 and answer[0].strip(), 'missing CLI response')
                else:
                    req = read(app / 'requests.json')
                    require(len(req) == 4 and all('error' not in r and r['status'] == 200 for r in req), 'HTTP request failed')
                    answer = [r['body']['choices'] for r in req if r['method'] == 'POST']
                    require(len(answer) == 3 and answer[0] == answer[2] != answer[1], 'HTTP A/B/A failure')
                replies[step] = answer
            receipts[arm] = replies
        require(receipts['control'] == receipts['candidate'], 'application responses differ')
        write(self.out / 'application.json', receipts)

    def retain_gate(self, previous, scenarios):
        prior = read(previous / 'protocol.json')
        require({k: v for k, v in prior.items() if k != 'driver_sha'} ==
                {k: v for k, v in self.protocol.items() if k != 'driver_sha'},
                'different protocol/artifacts cannot reuse numerical evidence')
        receipts = {}
        for n, purpose in scenarios:
            for arm in ARMS:
                name = f'{purpose}-{n}-{arm}'
                folder = previous / name
                receipt = folder / 'capture.json'
                row = read(receipt)
                self.same_runtime(row)
                invocation = read(folder / 'invocation.json')['argv']
                used = Path(invocation[invocation.index('--kernels') + 1])
                require({k: digest(v) for k, v in runtime_files(used).items()} == self.protocol['bundle_sha'][arm] and
                        row['purpose'] == purpose and row['arm'] == arm and row['returncode'] == 0,
                        'invalid retained capture receipt')
                if purpose == 'state':
                    require(self.compare_retained_state(folder, n, row) == row['binaries'], 'state capture changed')
                    if n in (256, 4095):
                        require(observed_dispatches((folder / 'run.log').read_text(), self.counts,
                                                    math.ceil(n / 256)) == row['dispatches'], 'dispatch evidence changed')
                else:
                    old = read(REFERENCE / 'resident-257-optimized/capture.json')['requests']
                    items = [{'logits': digest(folder / f'requests/p{i}_logits.f32'),
                              'ids': list(map(int, (folder / f'requests/p{i}_gen.txt').read_text().strip().split(',')))}
                             for i in range(3)]
                    require(items == old == row['requests'] and items[0] == items[2] != items[1], 'resident evidence changed')
                receipts[str(receipt)] = digest(receipt)
        return dict(protocol_sha=digest(previous / 'protocol.json'), receipts=receipts)

    def validate(self, previous_short=None, previous_long=None):
        self.capacity('control')
        if previous_short:
            write(self.out / 'prior-short.json', self.retain_gate(previous_short, ((256, 'state'), (257, 'state'))))
        else:
            controls = self.request('control', 256, 'state-256-control', 'state')
            self.capacity('candidate')
            candidate = self.request('candidate', 256, 'state-256-candidate', 'state')
            require(controls['binaries'] == candidate['binaries'], 'all-layer byte identity')
            for arm in ARMS:
                self.request(arm, 257, f'state-257-{arm}', 'state')
        if previous_long:
            self.capacity('candidate')
            write(self.out / 'prior-long.json', self.retain_gate(previous_long, ((4095, 'state'), (257, 'resident'))))
        else:
            for arm in ARMS:
                if previous_short and arm == 'candidate':
                    self.capacity(arm)
                self.request(arm, 4095, f'state-4095-{arm}', 'state')
            old = read(REFERENCE / 'resident-257-optimized/capture.json')['requests']
            for arm in ARMS:
                row = self.request(arm, 257, f'resident-257-{arm}', 'resident')
                require(row['requests'] == old, 'resident result differs from the accepted reference')
        self.application()
        write(self.out / 'validated.json', dict(protocol_sha=digest(self.out / 'protocol.json'),
              state={256: 85, 257: 23, 4095: 23}, resident='A/B/A', contexts=11, application=True))

    def benchmark(self):
        require(read(self.out / 'validated.json')['protocol_sha'] == digest(self.out / 'protocol.json'), 'numerical gates not linked to frozen campaign')
        for n, n_pairs in PAIRS.items():
            for i in range(n_pairs + 1):
                order = ARMS if i % 2 else ARMS[::-1]
                previous = None
                for arm in order:
                    previous = self.request(arm, n, f'timing-{n}-{i}-{arm}', 'time',
                                            previous['conditions_start'] if previous else None)
        attest(self.protocol['executable_and_inputs'])
        self.load()
        report = {}
        rng = np.random.default_rng(26026)
        for n, reps in PAIRS.items():
            rows = {arm: [read(self.out / f'timing-{n}-{i}-{arm}/capture.json') for i in range(1, reps+1)] for arm in ARMS}
            draw = rng.integers(0, reps, (100_000, reps))
            measures = {'prefill_s': lambda r: r['prompt_wall_ms'] / 1000, 'decode_ms': lambda r: r['steady_ms'],
                        'rss_gib': lambda r: r['sampled_rss_peak_bytes']/GIB, 'hwm_gib': lambda r: r['sampled_hwm_peak_bytes']/GIB}
            m = {key: effect(*([func(x) for x in rows[arm]] for arm in ARMS), draw) for key, func in measures.items()}
            for arm in ARMS:
                m['prefill_s'][arm + '_tok_s'] = float(np.median([n * 1000 / r['prompt_wall_ms'] for r in rows[arm]]))
                m['decode_ms'][arm + '_tok_s'] = float(np.median([1000 / r['steady_ms'] for r in rows[arm]]))
            p = m['prefill_s']
            m['passed'] = (p['wins'] >= (7 if n == 4096 else 5) and
                           (p['percent'] >= 2.0 and p['ci'][0] > 0 if n == 4096 else p['percent'] > 0) and
                           all(m[k]['percent'] >= -2 for k in ('decode_ms', 'rss_gib', 'hwm_gib')))
            report[n] = m
            print(n, 'PASS' if m['passed'] else 'FAIL', flush=True)
        write(self.out / 'result.json', dict(scenarios=report, passed=all(v['passed'] for v in report.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'validate', 'time'))
    for name in ('out', 'build', 'compatibility', 'retain-short-from', 'retain-long-from'):
        p.add_argument('--' + name, type=lambda s: Path(s).resolve(), required=name == 'out')
    a = p.parse_args()
    require(a.out.is_relative_to(MODELS), 'private output must be under Models/qwen38-27b')
    if a.phase == 'prepare':
        require(a.build and a.compatibility, 'provide the audited build and compatibility evidence')
        a.out.mkdir(parents=True, exist_ok=False)
    run = Campaign(a.out)
    try:
        if a.phase == 'prepare':
            run.prepare(a.build, a.compatibility)
        else:
            run.load()
            if a.phase == 'validate':
                run.validate(a.retain_short_from, a.retain_long_from)
            else:
                run.benchmark()
    except Exception as exc:
        write(a.out / f'{a.phase}-stopped.json', dict(error_type=type(exc).__name__, detail=str(exc)))
        raise


if __name__ == '__main__':
    main()
