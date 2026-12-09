# SPDX-License-Identifier: MIT
"""Fuse native Whisper FC1 and FC2 on the FC1 placement and routing graph.

The compiled projections supply the arithmetic, shim schedules and tile
mapping. Only the worker control, shared memory allocations and finite
DMA tasks are generated here.
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess


def pin_paired_buffers(project: Path) -> None:
    """Keep the qualified four-slot layout through the ELF composer's allocation pass."""
    design = project / "aie.mlir"
    placed = subprocess.run(
        ["aie-opt", str(design), "--aie-assign-buffer-addresses=alloc-scheme=basic-sequential"],
        capture_output=True, text=True,
    )
    if placed.returncode:
        raise RuntimeError(f"could not place paired Whisper FFN buffers:\n{placed.stderr}")
    addresses = re.findall(
        r'(?m)^    %\w+ = aie.buffer\([^\n]+?\) \{address = (\d+) : i32, sym_name = "(\w+)"',
        placed.stdout,
    )
    by_name = {name: address for address, name in addresses}
    pinned, count = re.subn(
        r'(?m)^(    %\w+ = aie.buffer\([^\n]+?\) \{)sym_name = "(\w+)"',
        lambda row: f'{row[1]}address = {by_name[row[2]]} : i32, sym_name = "{row[2]}"',
        design.read_text(),
    )
    if count != len(by_name):
        raise RuntimeError("paired Whisper FFN placement omitted buffer addresses")
    design.write_text(pinned)


def prepare_shared_ffn(fc1_path: Path, fc2_path: Path, output: Path, *,
                       paired_objects: Path | None = None) -> Path:
    """Emit a native FFN family project for the configured ELF composer."""
    declarations = (fc1_path / "aie.mlir").read_text()
    objects = dict(re.findall(r'func.func private @(\w+)\([^\n]+\) attributes \{link_with = "([^"/]+)"\}',
                              declarations))
    gelu_symbol, = (name for name in objects if name.startswith("whisper_fc1_gelu_pack"))
    required = ("zero_f32", "whisper_fc1_prepacked_ab", gelu_symbol)
    output.mkdir(parents=True, exist_ok=True)
    for name in required:
        directory = paired_objects if paired_objects is not None and name != "zero_f32" else fc1_path
        shutil.copyfile(directory / objects[name], output / objects[name])
    paired = paired_objects is not None

    routed = (fc1_path / "input_with_addresses.mlir").read_text()
    M = 1536
    D = 1280
    FF = 5120
    A = 1728
    B = 576
    FC1_C = 864
    FC2_C = 3072
    A_POOL = 2 * 20 * A
    B_POOL = 80 * B
    C_POOL = 4 * FC2_C
    ACTIVATION_CHUNK = 8 * A
    MEMTILE_WORDS = 512 * 1024 // 4
    operand_slots = 4 if paired else 2
    result_slots = 2 if paired else 3
    CORE_BYTES = (operand_slots * (A + B) + result_slots * FC2_C) * 4 + 3328 + 8
    a_type, b_type, c_type = "memref<1728xui32>", "memref<64x36xui8>", "memref<3072xf32>"
    projection_types = (a_type, b_type) * (2 if paired else 1) + (c_type,)
    projection_signature = f"({', '.join(projection_types)})"

    def extract(pattern, text=routed):
        return list(re.finditer(pattern, text, re.M))

    tiles = [row[1] for row in extract(r"^    (%\w+ = aie\.tile\(\d+, \d+\)(?: \{controller_id[^}]+\})?) ")]
    flows = [tuple((row[1], int(row[2]), row[3], int(row[4]))) for row in
             extract(r"aie\.flow\((%\w+), DMA : (\d+), (%\w+), DMA : (\d+)\)")]
    shims = {row[1]: (row[2], row[3], int(row[4])) for row in
             extract(r"aie\.shim_dma_allocation @(\w+)_shim_alloc\((%\w+), (MM2S|S2MM), (\d+)\)")}
    assert len(tiles) == 48 and len(shims) == 20 and len(flows) == 116
    cores = {(int(row[1]), int(row[2])): row[3] for row in
             extract(r"%rtp_(\d+)_(\d+) = aie\.buffer\((%\w+)\)")}
    assert len(cores) == 32
    core_rows = {core: row for (row, _), core in cores.items()}
    assert len(core_rows) == 32

    def unique(rows):
        result, = rows
        return result

    def input_port(symbol, core_channel):
        shim, _, shim_channel = shims[symbol]
        _, _, tile, write = unique(link for link in flows if link[:2] == (shim, shim_channel))
        read, = {source_port for source, source_port, target, dest_port in flows
                 if source == tile and target in core_rows and dest_port == core_channel}
        return tile, write, read

    def output_port(symbol):
        shim, _, shim_channel = shims[symbol]
        tile, read, _, _ = unique(link for link in flows if link[2:] == (shim, shim_channel))
        writers = {core_rows[src]: channel for src, _, target, channel in flows
                   if src in core_rows and target == tile}
        assert len(writers) == 4
        return tile, writers, read

    a_ports = {i: input_port(f"A_L3L2_{i}", 0) for i in range(4)}
    b_ports = {i: input_port(f"B_L3L2_{i}", 1) for i in range(8)}
    c_ports = {i: output_port(f"C_L2L3_{i}") for i in range(8)}
    a_by_tile = {x[0]: i for i, x in a_ports.items()}
    b_by_tile = {x[0]: i for i, x in b_ports.items()}
    c_by_tile = {x[0]: i for i, x in c_ports.items()}
    assert len(b_by_tile) == len(c_by_tile) == 8

    parts = ["module {", "  aie.device(npu2) {"]
    parts += ["    " + x for x in tiles]
    parts += [f"    aie.flow({src}, DMA : {sc}, {dst}, DMA : {dc})" for src, sc, dst, dc in flows]
    parts += [f"    aie.shim_dma_allocation @{name} ({tile}, {direction}, {channel})"
              for name, (tile, direction, channel) in shims.items()]
    parts += [f'''    func.func private @zero_f32(memref<3072xf32>) attributes {{link_with = "{objects['zero_f32']}"}}
        func.func private @whisper_fc1_prepacked_ab{projection_signature}
          attributes {{link_with = "{objects['whisper_fc1_prepacked_ab']}"}}
        func.func private @{gelu_symbol}(memref<3072xf32>, memref<64x36xui8>, memref<3072xf32>)
          attributes {{link_with = "{objects[gelu_symbol]}"}}''']

    lock_ids = defaultdict(int)
    buffer_types = {}
    buffer_words = {}

    def buffer(name, tile, typ, words, initial=""):
        buffer_types[name] = typ
        buffer_words[name] = words
        parts.append(f'    %{name} = aie.buffer({tile}) {{sym_name = "{name}"}} : {typ}{initial}')
        return name

    def locks(name, tile, free):
        for kind, initial in (("free", free), ("ready", 0)):
            lock = lock_ids[tile]
            lock_ids[tile] += 1
            parts.append(f"    %{name}_{kind} = aie.lock({tile}, {lock}) {{init = {initial} : i32}}")
        return name

    for i, (tile, _, _) in a_ports.items():
        buffer(f"A{i}", tile, f"memref<{A_POOL}xi32>", A_POOL)
        locks(f"replay_A{i}", tile, 20)
        locks(f"stream_A{i}_0", tile, 1)
        locks(f"stream_A{i}_1", tile, 1)
    for i, (tile, _, _) in b_ports.items():
        buffer(f"B{i}", tile, f"memref<{B_POOL}xi32>", B_POOL)
        locks(f"small_B{i}_0", tile, 2)
        locks(f"small_B{i}_1", tile, 2)
        locks(f"large_B{i}", tile, 4)
    for i, (tile, _, _) in c_ports.items():
        buffer(f"C{i}", tile, f"memref<{C_POOL}xi32>", C_POOL)
        if tile not in a_by_tile:
            buffer(f"Cextra{i}", tile, f"memref<{C_POOL}xi32>", C_POOL)
        for row in range(4):
            locks(f"join_C{i}_{row}", tile, 2)

    def core_parameters(row, col, tile):
        suffix = f"{row}_{col}"
        def slots(kind, typ, words, depth=2):
            names = tuple(f"{kind}{suffix}_{j}" for j in range(depth))
            for name in names:
                buffer(name, tile, typ, words)
                if depth == 2:
                    locks(name, tile, 1)
            return names
        a = slots("core_A", a_type, A, operand_slots)
        b = slots("core_B", b_type, B, operand_slots)
        if paired:
            # Each DMA ring produces records in order. The core consumes two
            # ready credits per projection and one for an FC1 bias record.
            locks(f"ring_A{suffix}", tile, operand_slots)
            locks(f"ring_B{suffix}", tile, operand_slots)
            # Preserve the registered output and request lock IDs.
            lock_ids[tile] = 8
        c = slots("core_C", c_type, FC2_C)
        acc = None if paired else buffer(f"acc{suffix}", tile, c_type, FC2_C)
        rtp = buffer(f"rtp{suffix}", tile, "memref<2xi32>", 2, " = dense<0>")
        go = lock_ids[tile]
        lock_ids[tile] += 1
        parts.append(f"    %go{suffix} = aie.lock({tile}, {go}) {{init = 0 : i32}}")
        return a,b,c,acc,rtp,f"go{suffix}"

    def operand_dma(tile, suffix, a, b):
        parts.append(f"""    aie.mem({tile}) {{
          %one = arith.constant 1 : i32
          %aa = aie.dma_start(S2MM, 0, ^a0, ^next)""")
        for names, kind in ((a,"a"), (b,"b")):
            for slot, name in enumerate(names):
                elements = 2304 if kind == "b" else A
                lock = f"ring_{kind.upper()}{suffix}" if paired else name
                parts.append(f"""    ^{kind}{slot}:
          aie.use_lock(%{lock}_free, AcquireGreaterEqual, %one)
          aie.dma_bd(%{name} : {buffer_types[name]} offset = 0 len = {elements})
          aie.use_lock(%{lock}_ready, Release, %one)
          aie.next_bd ^{kind}{(slot + 1) % len(names)}""")
            if kind == "a":
                parts.append("    ^next:\n      %bb = aie.dma_start(S2MM, 1, ^b0, ^done)")
        parts.append("    ^done:\n      aie.end\n    }")

    def choose(names, odd, action, field, result="", indent=12):
        spaces = " " * indent
        typ = buffer_types[names[0]]
        prefix = f"{result} = scf.if {odd} -> ({typ})" if result else f"scf.if {odd}"
        inst = [spaces + prefix + " {"]
        for i in (1,0):
            inst.append(f"{spaces}  aie.use_lock(%{names[i]}_{field}, {action}, %one_i32)")
            if result:
                inst.append(f"{spaces}  scf.yield %{names[i]} : {typ}")
            if i:
                inst.append(spaces + "} else {")
        inst.append(spaces + "}")
        return "\n".join(inst)

    def choose_ring(names, index, result):
        typ = buffer_types[names[0]]
        lines = [f"""            %{result}_low = arith.cmpi ult, %{index}, %two : index
            %{result}_bit = arith.andi %{index}, %one : index
            %{result}_even = arith.cmpi eq, %{result}_bit, %zero : index
            %{result} = scf.if %{result}_low -> ({typ}) {{"""]
        for base in (0, 2):
            lines.append(f"""              %{result}_bank{base} = scf.if %{result}_even -> ({typ}) {{
                scf.yield %{names[base]} : {typ}
              }} else {{
                scf.yield %{names[base + 1]} : {typ}
              }}
              scf.yield %{result}_bank{base} : {typ}""")
            if base == 0:
                lines.append("            } else {")
        lines.append("            }")
        return "\n".join(lines)

    def paired_projection(a, b, suffix):
        return f"""              func.call @zero_f32(%c_out) : ({c_type}) -> ()
              %two = arith.constant 2 : index
              %three = arith.constant 3 : index
              %two_i32 = arith.constant 2 : i32
              %tile_mod = arith.andi %tile, %three : index
              %bias_index = arith.select %gelu, %tile_mod, %zero : index
              scf.for %k = %zero to %k_tiles step %two {{
                %a_index0 = arith.andi %k, %three : index
                %a_index1 = arith.addi %a_index0, %one : index
                %b_base0 = arith.addi %k, %bias_index : index
                %b_base1 = arith.addi %b_base0, %one : index
                %b_index0 = arith.andi %b_base0, %three : index
                %b_index1 = arith.andi %b_base1, %three : index
                aie.use_lock(%ring_A{suffix}_ready, AcquireGreaterEqual, %two_i32)
                aie.use_lock(%ring_B{suffix}_ready, AcquireGreaterEqual, %two_i32)
{choose_ring(a, "a_index0", "a0")}
{choose_ring(a, "a_index1", "a1")}
{choose_ring(b, "b_index0", "b0")}
{choose_ring(b, "b_index1", "b1")}
                func.call @whisper_fc1_prepacked_ab(%a0, %b0, %a1, %b1, %c_out)
                  : {projection_signature} -> ()
                aie.use_lock(%ring_A{suffix}_free, Release, %two_i32)
                aie.use_lock(%ring_B{suffix}_free, Release, %two_i32)
              }}
              scf.if %gelu {{
                aie.use_lock(%ring_B{suffix}_ready, AcquireGreaterEqual, %one_i32)
{choose_ring(b, "bias_index", "bias")}
                func.call @{gelu_symbol}(%c_out, %bias, %c_out)
                  : ({c_type}, {b_type}, {c_type}) -> ()
                aie.use_lock(%ring_B{suffix}_free, Release, %one_i32)
              }}"""

    def single_projection(a, b, acc):
        return f"""              %out = scf.if %gelu -> (memref<3072xf32>) {{
                scf.yield %{acc} : memref<3072xf32>
              }} else {{
                scf.yield %c_out : memref<3072xf32>
              }}
              func.call @zero_f32(%out) : (memref<3072xf32>) -> ()
              %b_begin = arith.select %gelu, %tile_bit, %zero : index
              scf.for %k = %zero to %k_tiles step %one {{
                %ka = arith.andi %k, %one : index
                %a_odd = arith.cmpi ne, %ka, %zero : index
                %b_index = arith.addi %k, %b_begin : index
                %kb = arith.andi %b_index, %one : index
                %b_odd = arith.cmpi ne, %kb, %zero : index
    {choose(a, "%a_odd", "AcquireGreaterEqual", "ready", "%a_in")}
    {choose(b, "%b_odd", "AcquireGreaterEqual", "ready", "%b_in")}
                func.call @whisper_fc1_prepacked_ab(%a_in, %b_in, %out)
                  : (memref<1728xui32>, memref<64x36xui8>, memref<3072xf32>) -> ()
    {choose(a, "%a_odd", "Release", "free")}
    {choose(b, "%b_odd", "Release", "free")}
              }}
              scf.if %gelu {{
    {choose(b, "%odd_tile", "AcquireGreaterEqual", "ready", "%bias")}
                func.call @{gelu_symbol}(%{acc}, %bias, %c_out)
                  : (memref<3072xf32>, memref<64x36xui8>, memref<3072xf32>) -> ()
    {choose(b, "%odd_tile", "Release", "free")}
              }}"""

    core_modes = {}
    for (row,col), tile in sorted(cores.items()):
        a,b,c,acc,rtp,go = core_parameters(row,col,tile)
        suffix = f"{row}_{col}"
        operand_dma(tile,suffix,a,b)
        core_modes[tile] = (c, rtp, go)
        projection = paired_projection(a,b,suffix) if paired else single_projection(a,b,acc)
        parts.append(f"""    aie.core({tile}) {{
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %twenty = arith.constant 20 : index
          %always = arith.constant 9223372036854775807 : index
          %one_i32 = arith.constant 1 : i32
          scf.for %request = %zero to %always step %one {{
            aie.use_lock(%{go}, AcquireGreaterEqual, %one_i32)
            %k_tiles_i32 = memref.load %{rtp}[%zero] : memref<2xi32>
            %k_tiles = arith.index_cast %k_tiles_i32 : i32 to index
            %outputs_i32 = memref.load %{rtp}[%one] : memref<2xi32>
            %outputs = arith.index_cast %outputs_i32 : i32 to index
            %gelu = arith.cmpi eq, %k_tiles, %twenty : index
            scf.for %tile = %zero to %outputs step %one {{
              %tile_bit = arith.andi %tile, %one : index
              %odd_tile = arith.cmpi ne, %tile_bit, %zero : index
    {choose(c, "%odd_tile", "AcquireGreaterEqual", "free", "%c_out", 10)}
{projection}
    {choose(c, "%odd_tile", "Release", "ready", indent=10)}
            }}
          }}
          aie.end
        }} {{stack_size = 3328 : i32}}""")

    @dataclass
    class Segment:
        buffer: str
        lock: str
        offset: int
        length: int
        take: int = 1
        give: int = 1
        is_matrix: bool = False

    def emit_phase(phase, fc1):
        names = []
        bd_counts = defaultdict(int)
        layouts = []
        constant = {1:"one",2:"two",4:"four",20:"twenty"}
        def dma(label, tile, kind, channel, repeat, segments, inbound=False, is_core=False):
            name = f"{phase}_{label}"
            names.append(name)
            suffix = f" {{repeat_count = {repeat - 1} : i32}}" if repeat > 1 else ""
            parts.append(f"      %{name} = aiex.dma_configure_task({tile}, {kind}, {channel}) {{")
            for i, s in enumerate(segments):
                if i:
                    parts.append(f"      ^ring{i}:")
                pool = channel & 1 if not is_core else 0
                key = (tile, pool)
                index = bd_counts[key]
                bd_counts[key] += 1
                if is_core:
                    bd = 2 * operand_slots + index
                    assert bd < 16
                else:
                    assert index < 24, (phase, name, index)
                    bd = index + pool*24
                first,last = ("free","ready") if inbound else ("ready","free")
                if s.is_matrix:
                    assert not is_core and s.length == 3072 and kind == "MM2S"
                    col = int(tile.split("_")[-2])
                    layouts.append(((col << 25) | (1 << 20) | (0xA0000 + bd*32)))
                assert s.offset + s.length <= buffer_words[s.buffer]
                parts.extend([
                    f"        aie.use_lock(%{s.lock}_{first}, AcquireGreaterEqual, %{constant[s.take]})",
                    f"        aie.dma_bd(%{s.buffer} : {buffer_types[s.buffer]} offset = {s.offset} len = {s.length}) {{bd_id = {bd} : i32}}",
                    f"        aie.use_lock(%{s.lock}_{last}, Release, %{constant[s.give]})",
                    "        aie.end" if i + 1 == len(segments) else f"        aie.next_bd ^ring{i+1}",
                ])
            parts.append("      }"+suffix)

        result_tiles, k, c_words = (80,20,FC1_C) if fc1 else (20,80,FC2_C)
        for i,(mtile, write, read) in a_ports.items():
            if fc1:
                dma(f"A{i}_in", mtile, "S2MM", write, 2, [Segment(f"A{i}", f"replay_A{i}", 0, A_POOL, 20,20)], True)
                dma(f"A{i}_out", mtile, "MM2S", read, 40, [Segment(f"A{i}", f"replay_A{i}", 0, A_POOL)])
            else:
                stream = [Segment(f"A{i}", f"stream_A{i}_{slot}", slot*ACTIVATION_CHUNK, ACTIVATION_CHUNK) for slot in range(2)]
                dma(f"A{i}_in", mtile, "S2MM", write, 100, stream, True)
                dma(f"A{i}_out", mtile, "MM2S", read, 100, stream)

        for i,(mtile,write,read) in b_ports.items():
            if fc1:
                length = 21*B
                filled = [Segment(f"B{i}", f"small_B{i}_{slot}", slot*length, length, 2,2) for slot in range(2)]
                replay = [Segment(s.buffer,s.lock,s.offset,s.length) for s in filled for _ in range(2)]
                dma(f"B{i}_in", mtile, "S2MM", write, 20, filled, True)
                dma(f"B{i}_out", mtile, "MM2S", read, 20, replay)
            else:
                dma(f"B{i}_in", mtile, "S2MM", write, 5, [Segment(f"B{i}", f"large_B{i}", 0, B_POOL,4,4)], True)
                dma(f"B{i}_out", mtile, "MM2S", read, 20, [Segment(f"B{i}", f"large_B{i}", 0, B_POOL)])

        for tile,(outputs,_,_) in core_modes.items():
            payload = [Segment(name, name, 0, c_words) for name in outputs]
            dma(f"C_{tile[1:]}", tile, "MM2S", 0, result_tiles//2, payload, is_core=True)
        for i,(mtile,writers,read) in c_ports.items():
            segments = [[] for _ in range(4)]
            # The second result slot uses memory the active phase no longer
            # needs. FC1 uses only two small weight panels and FC2 streams
            # through two short activation chunks at the base of its A pool.
            for slot in range(2):
                if slot == 0:
                    backing, offset = f"C{i}", 0
                elif fc1:
                    backing, offset = f"B{b_by_tile[mtile]}", 2*21*B
                elif mtile in a_by_tile:
                    backing, offset = f"A{a_by_tile[mtile]}", 2*ACTIVATION_CHUNK
                else:
                    backing, offset = f"Cextra{i}", 0
                for row in range(4):
                    segments[row].append(Segment(backing, f"join_C{i}_{row}", offset + row*c_words, c_words, is_matrix=not fc1))
            for row,received in sorted(writers.items()):
                incoming = [Segment(s.buffer,s.lock,s.offset,s.length) for s in segments[row]]
                dma(f"C{i}_in{row}", mtile, "S2MM", received, result_tiles//2, incoming, True)
            dma(f"C{i}_out", mtile, "MM2S", read, result_tiles//2,
                [segments[row][slot] for slot in range(2) for row in range(4)])

        # This IRON build only accepts shim-style 3-D task sizes in the
        # runtime pass. Preserve FC2's qualified memory-tile 4-D transpose
        # by programming its four documented dimension fields explicitly.
        if layouts:
            dims = ((8, 0x100000, 0x7ffffff), (12, 0x8003f, 0x7ffffff),
                    (16, 0x100007, 0x7ffffff), (20, 0xff, 0x1ffff))
            for slot, base in enumerate(layouts):
                for j, (offset, value, mask) in enumerate(dims):
                    label = f"{phase}_transpose_{slot}_{j}"
                    for key, x in (("addr", base+offset), ("value", value), ("mask",mask)):
                        parts.append(f"      %{label}_{key} = arith.constant {x} : i32")
                    parts.append(f"      aiex.npu.maskwrite32(%{label}_addr, %{label}_value, %{label}_mask) : i32, i32, i32")
        for name in names:
            parts.append(f"      aiex.dma_start_task(%{name})")
        parts.append(f"      %{phase}_k = arith.constant {k} : i32")
        parts.append(f"      %{phase}_n = arith.constant {result_tiles} : i32")
        for _,rtp,go in core_modes.values():
            parts.extend([f"      aiex.npu.rtp_write(@{rtp}, 0, %{phase}_k) : i32",
                      f"      aiex.npu.rtp_write(@{rtp}, 1, %{phase}_n) : i32",
                      f"      aiex.set_lock(%{go}, 1)"])
        source = ((fc1_path if fc1 else fc2_path) / "aie.mlir").read_text()
        start = re.search(r"(?m)^      %\d+ = aiex\.dma_configure_task_for", source).start()
        end = source.index("\n    }\n  }",start)
        arg_map = (0,1,2) if fc1 else (2,3,4)
        def remap(match):
            name = match.group(1)
            return f"%arg{arg_map[int(name[3:])]}" if name.startswith("arg") else f"%{phase}_shim_{name}"
        ops = re.sub(r"%(arg\d+|\d+)\b", remap, source[start:end])
        parts.append(ops)
        parts.extend(f"      aiex.dma_free_task(%{name})" for name in names)

    a_words = M*D*9//32
    b1_bytes = (D+64)*FF*9//8
    handoff_words = M*FF*9//32
    b2_bytes = FF*D*9//8
    c_words = M*D
    parts.extend([f"    aie.runtime_sequence(%arg0: memref<{a_words}xui32>, %arg1: memref<{b1_bytes}xui8>, "
                  f"%arg2: memref<{handoff_words}xui32>, %arg3: memref<{b2_bytes}xui8>, %arg4: memref<{c_words}xf32>) {{",
                  "      %one = arith.constant 1 : i32", "      %two = arith.constant 2 : i32",
                  "      %four = arith.constant 4 : i32", "      %twenty = arith.constant 20 : i32"])
    assert CORE_BYTES < 65536 and A_POOL + B_POOL + C_POOL <= MEMTILE_WORDS
    emit_phase("fc1", True)
    emit_phase("fc2", False)
    parts += ["    }", "  }", "}"]
    (output / "aie.mlir").write_text("\n".join(parts) + "\n")
    return output
