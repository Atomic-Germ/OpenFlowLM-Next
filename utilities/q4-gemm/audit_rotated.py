"""Compile-only audit of a private rotated build and its serialized shim program."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from build import DESIGN, digest

sys.path.insert(0, str(DESIGN))
from rotated_layout import Layout, output_stream_dims

LOWER = ('aie-substitute-shim-dma-allocations,aie-decompose-large-dma-bd,'
         'aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu')
TILE = r'(?P<tile>(?:tile|mem_tile|shim_noc_tile)_\d+_\d+)'
SIZES = dict(bf16=2, f32=4, i32=4, ui8=1)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def buffers_and_locks(text):
    kinds = defaultdict(list)
    buffers, locks = {}, {}
    for symbol, tile, address, bank, shape, dtype in re.findall(
        r'%(\w+) = aie.buffer\(%' + TILE + r'\) \{address = (\d+) : i32, mem_bank = (\d+) : i32,'
        r'[^\n]* : memref<([\dx]+)x(bf16|f32|i32|ui8)>', text
    ):
        size = math.prod(map(int, shape.split('x'))) * SIZES[dtype]
        start, bank = int(address), int(bank)
        core = tile.startswith('tile_')
        chunk, capacity, base = (16384, 65536, 4096) if core else (65536, 524288, 0)
        stop = start + size
        require(start >= base and stop <= capacity and start % 32 == 0 and
                start // chunk == (stop - 1) // chunk == bank, (symbol, start, stop, bank))
        buffers[symbol] = (tile, size, dtype)
        kinds[tile].append((start, stop, symbol, bank))
    require(len(buffers) == 328 and len(kinds) == 40, 'missing local buffers')
    for tile, ranges in kinds.items():
        ordered = sorted(ranges)
        require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), ('overlap', tile))
    ids = defaultdict(set)
    for name, tile, index, init in re.findall(
        r'%(\w+) = aie.lock\(%' + TILE + r', (\d+)\) \{init = (\d+)', text
    ):
        index, init = int(index), int(init)
        require(index < (64 if tile.startswith('mem_') else 16) and index not in ids[tile] and
                init == (2 if '_prod_lock_' in name and not tile.startswith('shim_') else 0), name)
        ids[tile].add(index)
        locks[name] = (tile, init)
    require(sum(len(x) for x in ids.values()) == text.count(' = aie.lock('), 'unparsed lock')
    require(all(v == 'c1_i32' for v in re.findall(r'aie.use_lock\([^,]+, [^,]+, %(\w+)\)', text)),
            'nonunit lock operation')
    return buffers, locks, dict(placements=kinds, lock_counts={t: len(i) for t, i in ids.items()})


def rings(text, buffers, locks):
    endpoints, counts = {}, {}
    lock_use = r'aie.use_lock\(%(\w+), (AcquireGreaterEqual|Release), %c1_i32\)'
    for kind, tile, body in re.findall(
        r'^    %\w+ = aie\.(mem|memtile_dma)\(%' + TILE + r'\) \{\n(.*?)^    }', text, re.M | re.S
    ):
        memory = kind == 'memtile_dma'
        blocks = dict(re.findall(r'^    \^(bb\d+):[^\n]*\n(.*?)(?=^    \^|\Z)', body, re.M | re.S))
        used = set()
        for direction, channel, first in re.findall(r'aie.dma_start\((\w+), (\d+), \^(bb\d+), \^bb\d+\)', body):
            channel = int(channel)
            require(channel < (6 if memory else 2), (tile, direction, channel))
            key = (tile, direction, channel)
            require(key not in endpoints, ('duplicate channel', key))
            chain, labels, at = [], set(), first
            while at not in labels:
                labels.add(at)
                block = blocks[at]
                name, offset, length = re.search(
                    r'aie.dma_bd\(%(\w+) : memref<[^>]+> offset = (\d+) len = (\d+)', block).groups()
                index, successor = map(int, re.search(r'bd_id = (\d+) : i32, next_bd_id = (\d+)', block).groups())
                require(index not in used and index < (48 if memory else 16), ('BD ID', tile, index))
                if memory:
                    require(index // 24 == channel % 2, ('memtile BD pool', tile, index, channel))
                used.add(index)
                before, after = re.findall(lock_use, block)
                acquire, release = ('prod', 'cons') if direction == 'S2MM' else ('cons', 'prod')
                require(before[1] == 'AcquireGreaterEqual' and after[1] == 'Release' and
                        locks[before[0]][0] == locks[after[0]][0] == tile and
                        f'_{acquire}_lock_' in before[0] and
                        before[0].replace(f'_{acquire}_lock_', f'_{release}_lock_') == after[0],
                        (key, before, after))
                owner, bytes_, dtype = buffers[name]
                offset, length = int(offset), int(length)
                size = SIZES[dtype]
                want = {'A': 8192, 'B': 5120, 'C': 8192}[name[0]]
                require(owner == tile and length * size == want and (offset + length) * size <= bytes_,
                        (key, name, offset, length))
                permuted = direction == 'MM2S' and memory and name.startswith('C_')
                require(('sizes = ' in block) == permuted, ('unexpected DMA stride mode', key, name))
                if permuted:
                    sizes, strides = zip(*output_stream_dims())
                    require(f'sizes = {list(sizes)} strides = {list(strides)}' in block, (key, name))
                chain.append((name, offset, length, before[0], after[0], index, successor))
                at = re.search(r'aie.next_bd \^(bb\d+)', block)[1]
            require(at == first and all(a[-1] == b[-2] for a, b in zip(chain, chain[1:] + chain[:1])),
                    ('broken ring', key))
            join = memory and direction == 'MM2S' and chain[0][0].startswith('C_')
            require(len(chain) == (8 if join else 2), ('ring depth', key))
            half = len(chain) // 2
            require(all(a[0].endswith('_0') and b[0] == a[0][:-1] + '1' and a[1:5] == b[1:5]
                        for a, b in zip(chain[:half], chain[half:])), ('ping/pong', key))
            if join:
                require([a[1] for a in chain[:half]] == [0, 2048, 4096, 6144], ('join order', key))
            endpoints[key] = chain
        require(len(used) == body.count('aie.dma_bd('), ('unreachable descriptor', tile))
        counts[tile] = (sum(i < 24 for i in used), sum(i >= 24 for i in used))
    require(len(counts) == 40, 'incomplete tile DMA coverage')
    # Each memory-tile ring must have exactly the inverse S2MM and MM2S
    # credit operations, including each join segment, without shared credits.
    readers, writers = Counter(), Counter()
    for (tile, direction, _), chain in endpoints.items():
        if tile.startswith('mem_'):
            table = readers if direction == 'MM2S' else writers
            for name, offset, length, acquire, release, *_ in chain:
                free, ready = (release, acquire) if direction == 'MM2S' else (acquire, release)
                table[name, offset, length, free, ready] += 1
    require(readers == writers and max(readers.values()) == 1, 'unbalanced memory-tile rings')
    return endpoints, counts


def routing_and_cores(text, reference, endpoints, locks):
    flow = r'aie.flow\(%(\w+), DMA : (\d+), %(\w+), DMA : (\d+)\)'
    flows = re.findall(flow, text)
    require(len(flows) == 116 and set(flows) == set(re.findall(flow, reference)), 'different DMA circuit topology')
    fanout, destinations = Counter(), set()
    for src, a, dst, b in flows:
        s = endpoints.get((src, 'MM2S', int(a)))
        d = endpoints.get((dst, 'S2MM', int(b)))
        require((dst, b) not in destinations, ('multiple stream drivers', dst, b))
        destinations.add((dst, b))
        require(s or src.startswith('shim_'), ('unconfigured source', src, a))
        require(d or dst.startswith('shim_'), ('unconfigured sink', dst, b))
        if s and d:
            require(s[0][0][0] == d[0][0][0] and s[0][2] == d[0][2], ('stream length/type', src, dst))
            if s[0][0].startswith('C_'):
                col, row = map(int, s[0][0].split('_')[2:4])
                require(d[0][0].startswith(f'C_L2L3_{col}_buff_') and d[0][1] == row * 2048,
                        ('join ownership', src, dst))
            else:
                name = s[0][0].split('_')[2]
                require(d[0][0].split('_')[2] == name, ('broadcast lane', src, dst))
                fanout[s[0][0][0], name] += 1
    require(fanout == Counter({**{('A', str(i)): 8 for i in range(4)}, **{('B', str(i)): 4 for i in range(8)}}),
            ('wrong activation/weight fanout', fanout))
    cores = re.findall(r'^    %core_\w+ = aie.core\(%(\w+)\) \{\n(.*?)^    }[^\n]*stack_size = (\d+)', text, re.M | re.S)
    for tile, body, stack in cores:
        require(stack == '4096' and body.count('memref.load %rtp_') == 1, ('stack or RTP', tile))
        require(re.findall(r'func.call @(\w+)', body) == ['rotated_zero'] +
                [op for i in list(range(4)) * 2 for op in (f'gqd_entry_k{i}', 'rotated_matmul')],
                ('conversion or MAC order', tile))
        use = re.findall(r'aie.use_lock\(%(\w+), (\w+), %c1_i32\)', body)
        actual = [(name[0], lock_role, action) for name, action in use
                  for lock_role in ('prod', 'cons') if f'_{lock_role}_lock_' in name]
        x = [('A', 'cons', 'AcquireGreaterEqual'), ('A', 'prod', 'Release')]
        w = [('B', 'cons', 'AcquireGreaterEqual'), *x * 4, ('B', 'prod', 'Release')]
        require(len(actual) == len(use) and all(locks[name][0] == tile for name, _ in use) and
                actual == [('C', 'prod', 'AcquireGreaterEqual'), *w * 2, ('C', 'cons', 'Release')],
                ('worker credits', tile))
        require(body.index(f'%{use[1][0]}, AcquireGreaterEqual') < body.index('memref.load %rtp_'),
                ('RTP loaded before first band', tile))
    require(len(cores) == 32, 'missing workers')
    return dict(circuit_flows=len(flows), fanout={f'{a}{i}': n for (a, i), n in fanout.items()})


def shim_queues(text, layout):
    # There is no input wait token. Keep its descriptor live conservatively
    # until every drain in the batch completes and proves all inputs consumed.
    constants = {name: int(n) for name, n in re.findall(r'(%\w+) = arith.constant (\d+) : i32', text)}
    totals, peak, depth, live, pending = Counter(), Counter(), Counter(), defaultdict(set), Counter()
    index = 0
    for line in text.splitlines():
        if 'aiex.npu.writebd {' in line:
            fields = {k: int(v) for k, v in re.findall(r'(\w+) = (\d+) : i32', line)}
            key = fields['column'], fields['bd_id']
            require(key[1] < 16 and key[1] not in live[key[0]] and fields['row'] == 0 and
                    not any(fields[k] for k in ('enable_packet', 'lock_acq_enable', 'use_next_bd',
                                                'iteration_size', 'lock_rel_val')), ('shim BD', key))
            live[key[0]].add(key[1])
            peak[key[0]] = max(peak[key[0]], len(live[key[0]]))
        elif 'aiex.npu.address_patch' in line:
            group, slot = divmod(index, 20)
            if slot < 8:
                arg, size, access = 2, 4, layout.output(group, slot)
            elif slot < 12:
                arg, size, access = 1, 2, layout.activation(slot - 8)
            else:
                arg, size, access = 0, 1, layout.weight(group, slot - 12)
            s2, s1, s0 = access.sizes
            d2, d1, d0 = access.strides
            require(fields['buffer_length'] * 4 == s0 * s1 * s2 * size and
                    fields['buffer_offset'] == access.offset * size and f'arg_idx = {arg} : i32' in line and
                    (fields['d0_size'], fields['d1_size']) == (s0 * size // 4, s1) and
                    (fields['d0_stride'], fields['d1_stride'], fields['d2_stride']) ==
                    (d0 - 1, d1 * size // 4 - 1, d2 * size // 4 - 1), ('shim tile/address', index))
            totals[arg] += fields['buffer_length'] * 4
        elif 'aiex.npu.push_queue' in line:
            col, direction, channel, bd, repeat = re.search(
                r'push_queue\((\d+), 0, (\w+) : (\d+)\) bd_id (%\w+) repeat (%\w+)', line).groups()
            channel_key = (int(col), int(channel))
            require(key == (int(col), constants[bd]) and constants[repeat] == 0 and
                    (direction == 'S2MM') == (index % 20 < 8) == ('issue_token = true' in line), ('queue', index))
            depth[direction, *channel_key] += 1
            if direction == 'S2MM':
                pending[channel_key] += 1
            index += 1
        elif 'aiex.npu.sync' in line:
            col, row, direction, channel, nc, nr = [constants[s] for s in re.search(r'sync\(([^)]+)\)', line)[1].split(', ')]
            require(row == direction == 0 and nc == nr == 1 and pending[col, channel] > 0 and index % 20 == 0,
                    ('drain sync', index, line))
            pending[col, channel] -= 1
            if not any(pending.values()):
                require(max(depth.values()) <= 4, ('shim channel queue', depth))
                depth.clear()
                live.clear()
    require(index == layout.groups * 20 and not live and max(peak.values()) <= 16, 'shim descriptor bound')
    require(totals == {0: layout.weight_bytes, 1: layout.groups * layout.k * 256 * 2,
                       2: layout.n * 256 * 4}, ('shim DMA bytes', totals))
    return dict(programmed_bds=index, live_bds=peak, requested_bytes=dict(zip(('W', 'X', 'Y'), (totals[i] for i in range(3)))))


def rtp_writes(text, layout):
    begin = text.index('aie.runtime_sequence(')
    seq = text[begin:text.index('aiex.dma_configure_task_for', begin)]
    writes = re.findall(r'aiex.npu.rtp_write\(@rtp_(\d+)_(\d+), (\d), %c(\d+)_i32\)', seq)
    require(len(writes) == 64 and
            {(int(row), int(col), int(slot), int(value)) for row, col, slot, value in writes} ==
            {(row, col, slot, value) for row in range(4) for col in range(8)
             for slot, value in enumerate((1, layout.bands))}, 'missing or misplaced runtime bounds')


def linked_cores(elfs, out):
    objdump = Path(os.environ['PEANO_INSTALL_DIR']) / 'bin/llvm-objdump'
    result = {}
    for elf in elfs:
        asm = subprocess.check_output([objdump, '-d', '--no-show-raw-insn', elf], text=True)
        (out / f'{elf.stem}.asm').write_text(asm)
        blocks = dict(re.findall(r'^\w+ <([^>.][^>]*)>:\n(.*?)(?=^\w+ <[^>.]|\Z)', asm, re.M | re.S))
        mm_address = int(re.search(r'^([0-9a-f]+) <matmul_bf16_f32>:', asm, re.M)[1], 16)
        pair = blocks['rotated_matmul']
        require([(op, int(addr, 16)) for op, addr in re.findall(r'\b(jl|j)\s+#(0x[\da-f]+)', pair)] ==
                [('jl', mm_address), ('j', mm_address)] and '#0x1000' in pair,
                ('linked slab math', elf.name))
        dq = blocks['_Z12gqd_fused_kyPKhjP8bfloat16']
        require('vmac.f' in dq and 'vmac.f' in blocks['matmul_bf16_f32'], ('non-native math', elf.name))
        # Sum all static positive SP moves for a conservative bound (even those
        # on disjoint call paths). Check spills do not use an out-of-frame slot.
        frames = {name: sum(int(n, 16) for n in re.findall(r'paddxm\s+\[sp\], #(0x[\da-f]+)', code))
                  for name, code in blocks.items()}
        require(0 < sum(frames.values()) <= 4096, ('stack high-water bound', elf.name))
        for name, code in blocks.items():
            require(all(0 < -int(x, 0) <= frames[name]
                        for x in re.findall(r'\[sp, #(-?(?:0x[\da-f]+|\d+))\]', code)),
                    ('stack slot', elf.name, name))
        spills = {name: sum(bool(re.search(r'\bv(?:ld\w*|st\w*)\s+.*?\[sp[\],]', line))
                            for line in code.splitlines()) for name, code in blocks.items()}
        result[elf.stem] = dict(frames=frames, static_vector_stack_accesses=spills)
    require(len(result) == 32, 'missing linked core programs')
    return result


def audit(build, reference, out):
    require(not out.exists(), 'audit directory already exists')
    out.mkdir(parents=True)
    receipt = json.loads((build / 'build.json').read_text())
    require(receipt['complete'] and receipt['design'] == 'rotated_broadcast.py' and
            receipt['dma_batch'] == 4 and receipt['tokens'] == 256, 'wrong build receipt')
    layout = Layout(receipt['n'], receipt['k'])
    for files in (receipt['resources']['evidence'], receipt['binaries'], receipt['compiler_dependencies']):
        require(all(digest(Path(p)) == v for p, v in files.items()), 'build inputs or artifacts changed')
    project = build / 'final.prj'
    src = project / 'input_with_addresses.mlir'
    text = src.read_text()
    rtp_writes(text, layout)
    buffers, locks, memory = buffers_and_locks(text)
    endpoints, bds = rings(text, buffers, locks)
    circuits = routing_and_cores(text, reference.read_text(), endpoints, locks)
    queue = out / 'queues.mlir'
    subprocess.run(['aie-opt', src, '--pass-pipeline=any(aie.device(' + LOWER + '))', '-o', queue], check=True)
    shim = shim_queues(queue.read_text(), layout)
    program = out / 'transaction.mlir'
    subprocess.run(['aie-opt', queue, '--pass-pipeline=any(aie.device(aie-dma-to-npu))', '-o', program], check=True)
    txn = out / 'insts.bin'
    subprocess.run(['aie-translate', '--aie-npu-to-binary', '--aie-output-binary', '--aie-npu-fold-ddr-addr-offset',
                    program, '-o', txn], check=True)
    require(digest(txn) == digest(build / 'insts.bin'), 'serialized instructions differ')
    require((project / 'main.pdi').read_bytes() in (build / 'final.xclbin').read_bytes(), 'wrong XCLBIN payload')
    resources = linked_cores(sorted(project.glob('elfs_main_core_*/*.elf')), out)
    result = dict(artifacts=receipt['binaries'], shape=[layout.n, layout.k, 256],
                  weight_low=receipt['weight_low'], text=receipt['resources']['text'],
                  core=resources, memory=memory, tile_bds=bds, routing=circuits, shim=shim,
                  dequantized_values=layout.n * layout.k * 4)
    (out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('build', 'reference', 'out'):
        p.add_argument('--' + arg, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    audit(a.build, a.reference, a.out)
