"""Package the Whisper sampled continuation streams with device-addressed embeddings."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compose_elf import build_configured_elf

ADDRESS_MARKER = 0x7fc00058
HEAD = re.compile(r"(?m)^    %core_0_4 = aie.core.*?^    \} \{stack_size = 4096 : i32\}$", re.S)


def lower(source, continuation):
    """Extend the prepared dense Q6_K image while retaining its direct streams."""
    shim = "%logical_shim_noc = aie.logical_tile<ShimNOCTile>(0, 0)"
    if source.count(shim) != 1:
        raise ValueError("unexpected Whisper column-zero shim in the staged stream")
    source = source.replace(
        shim,
        "%logical_shim_noc = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 4>}",
        1,
    )
    anchor = "    aie.packet_flow(1) {\n      aie.packet_source<%logical_shim_noc, DMA : 0>"
    route = """    aie.packet_flow(27) {
      aie.packet_source<%logical_shim_noc, DMA : 1>
      aie.packet_dest<%logical_shim_noc, TileControl : 0>
    }
"""
    if source.count(anchor) != 1:
        raise ValueError("missing initial Whisper shim packet route")
    source = source.replace(anchor, route + anchor, 1)
    head = HEAD.search(source)
    assert head
    first = head.start()
    declarations = """    func.func private @whisper_sampled_head_address(memref<3840xf32>, memref<128xf32>, memref<8xi32>) attributes {link_with = "continuation_embedding.o"}
    func.func private @whisper_sampled_head_apply(memref<3840xf32>, memref<8xi32>) attributes {link_with = "continuation_embedding.o"}
    %head_address_state = aie.buffer(%logical_core_15) {sym_name = "head_address_state"} : memref<8xi32> = dense<0>
"""
    block = head[0]
    anchor = "        scf.if %2 {\n"
    assert block.count(anchor) == 1
    prep = f"""        %address_marker = arith.constant {ADDRESS_MARKER} : i32
        %is_address = arith.cmpi eq, %1, %address_marker : i32
        scf.if %is_address {{
          %address_one = arith.constant 1 : i32
          %address_counter = arith.constant 2 : index
          %address_zero = arith.constant 0 : i32
          aie.use_lock(%head_logits_0_0_free, AcquireGreaterEqual, %address_one)
          %address_slot = memref.load %buf_104[%address_counter] : memref<16xi32>
          %address_first = arith.cmpi eq, %address_slot, %address_zero : i32
          %address_packet = arith.select %address_first, %head_logits_0_0_0, %head_logits_0_0_1 : memref<128xf32>
          func.call @whisper_sampled_head_address(%head_activation_0_0_0, %address_packet, %head_address_state) : (memref<3840xf32>, memref<128xf32>, memref<8xi32>) -> ()
          %address_next = arith.subi %address_one, %address_slot : i32
          memref.store %address_next, %buf_104[%address_counter] : memref<16xi32>
          aie.use_lock(%head_logits_0_0_full, Release, %address_one)
          aie.use_lock(%head_activation_0_0_free, Release, %address_one)
        }} else {{
"""
    apply = """          func.call @whisper_sampled_head_apply(%head_activation_0_0_0, %head_address_state) : (memref<3840xf32>, memref<8xi32>) -> ()
"""
    block = block.replace(anchor, prep + anchor + apply)
    end_loop = "\n      }\n      aie.end"
    assert block.count(end_loop) == 1
    block = block.replace(end_loop, "\n        }" + end_loop)
    source = source[:first] + declarations + block + source[head.end():]

    if not continuation:
        return source
    # The core produces an address patch and a queue write. Separate shim
    # descriptors carry those packets and both complete before scratch is reused.
    runtime = re.search(r"(?m)^    aie.runtime_sequence\(", source)
    configs = """    memref.global "private" constant @sampled_slab_bd : memref<8xi32> = dense<[10080, 0, 0x40400000, 0, 0xc0000000, 0x2000000, 0, 0x2000000]>
    memref.global "private" constant @sampled_control_bd : memref<8xi32> = dense<[3, 0, 0x40d90000, 0, 0x40000000, 0, 0, 0x2000000]>
    memref.global "private" constant @sampled_doorbell_bd : memref<8xi32> = dense<[2, 0, 0x40d90000, 0, 0x40000000, 0, 0, 0x2000000]>
"""
    source = source[:runtime.start()] + configs + source[runtime.start():]
    end_args = "%arg10: memref<12288xf32>) {"
    assert source.count(end_args) == 1
    source = source.replace(end_args, "%arg10: memref<12288xf32>, %arg11: memref<66519040xui8>) {")
    old = re.search(r"(?m)^      %0 = aiex.dma_configure_task_for @in0_0 \{\n"
                    r"        aie.dma_bd\(%arg8[^\n]+\n        aie.end\n      \}\n"
                    r"      aiex.dma_start_task\(%0\)\n", source)
    if not old or "offset = 0 len = 40320" not in old[0]:
        raise ValueError("unexpected Whisper native embedding transfer")
    setup = """      %address_out = aiex.dma_configure_task_for @out0_0 {
        aie.dma_bd(%arg6 : memref<512xf32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%address_out)
      %prior_in = aiex.dma_configure_task_for @in1_0 {
        aie.dma_bd(%arg8 : memref<40960xui8> offset = 0 len = 15360) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 9>}
        aie.end
      }
      aiex.dma_start_task(%prior_in)
      aiex.dma_await_task(%address_out)
      aiex.dma_free_task(%prior_in)
      %slab_init = memref.get_global @sampled_slab_bd : memref<8xi32>
      %control_init = memref.get_global @sampled_control_bd : memref<8xi32>
      aiex.npu.blockwrite(%slab_init) {address = 0x1d1c0 : ui32, column = 0 : i32, row = 0 : i32} : memref<8xi32>
      aiex.npu.blockwrite(%control_init) {address = 0x1d1e0 : ui32, column = 0 : i32, row = 0 : i32} : memref<8xi32>
      %bounce_zero = arith.constant 0 : i32
      %bounce_one = arith.constant 1 : i32
      %bounce_tail = arith.constant 12 : i32
      %bounce_ctrl_reg = arith.constant 0x1d218 : i32
      %bounce_ctrl_id = arith.constant 0x400 : i32
      %bounce_ctrl_mask = arith.constant 0xf00 : i32
      aiex.npu.maskwrite32(%bounce_ctrl_reg, %bounce_ctrl_id, %bounce_ctrl_mask) {column = 0 : i32, row = 0 : i32} : i32, i32, i32
      %bounce_queue = arith.constant 0x1d21c : i32
      %bounce_push = arith.constant 0x8000000f : i32
      aiex.npu.address_patch(%bounce_zero : i32) {addr = 0x1d1c4 : ui32, arg_idx = 11 : i32}
      aiex.npu.address_patch(%bounce_zero : i32) {addr = 0x1d1e4 : ui32, arg_idx = 6 : i32}
      aiex.npu.write32(%bounce_queue, %bounce_push) {column = 0 : i32, row = 0 : i32} : i32, i32
      aiex.npu.sync(%bounce_zero, %bounce_zero, %bounce_one, %bounce_one, %bounce_one, %bounce_one) : i32, i32, i32, i32, i32, i32
      %doorbell_init = memref.get_global @sampled_doorbell_bd : memref<8xi32>
      aiex.npu.blockwrite(%doorbell_init) {address = 0x1d1a0 : ui32, column = 0 : i32, row = 0 : i32} : memref<8xi32>
      aiex.npu.address_patch(%bounce_tail : i32) {addr = 0x1d1a4 : ui32, arg_idx = 6 : i32}
      %doorbell_push = arith.constant 0x8000000d : i32
      aiex.npu.write32(%bounce_queue, %doorbell_push) {column = 0 : i32, row = 0 : i32} : i32, i32
      aiex.npu.sync(%bounce_zero, %bounce_zero, %bounce_one, %bounce_one, %bounce_one, %bounce_one) : i32, i32, i32, i32, i32, i32
"""
    source = source[:old.start()] + setup + source[old.end():]
    free = "      aiex.dma_free_task(%0)\n"
    assert source.count(free) == 1
    return source.replace(free, "")


def pair_continuations(source, capture=False):
    """Replay a continuation twice with adjacent selection and position records."""
    runtime = re.search(r"(?m)^    aie.runtime_sequence\(.*?^    \}", source, re.S)
    if not runtime:
        raise ValueError("missing Whisper continuation runtime sequence")
    signature, body = runtime[0].split("\n", 1)
    body = body.removesuffix("    }")
    shapes = {7: (256, 1280), 9: (4096, 8192)}
    offsets = {7: 1024, 8: 4096, 9: 4096}
    if capture:
        shapes[10] = (12288, 24576)
        offsets[10] = 12288
    for arg, (before, after) in shapes.items():
        signature = signature.replace(f"%arg{arg}: memref<{before}x", f"%arg{arg}: memref<{after}x")
        body = body.replace(f"%arg{arg} : memref<{before}x", f"%arg{arg} : memref<{after}x")

    def advance(match):
        prefix, arg, offset = match.groups()
        return f"{prefix}{int(offset) + offsets.get(int(arg), 0)}"

    second = re.sub(r"(%arg(\d+) : memref<[^>]+> offset = )(\d+)", advance, body)
    second = re.sub(r"%(?!arg\d+\b)([0-9a-zA-Z_]+)", r"%step2_\1", second)
    return source[:runtime.start()] + signature + "\n" + body + second + "    }" + source[runtime.end():]


def add_capture_copy(source):
    """Route one complete alignment record through an idle memory tile."""
    runtime = re.search(r"(?m)^    aie.runtime_sequence\(", source)
    if not runtime:
        raise ValueError("missing Whisper dense runtime sequence")
    route = """    %capture_memory = aie.tile(0, 1)
    %capture_record = aie.buffer(%capture_memory) {sym_name = "capture_record"} : memref<12288xf32>
    %capture_empty = aie.lock(%capture_memory) {init = 1 : i32, sym_name = "capture_empty"}
    %capture_full = aie.lock(%capture_memory) {init = 0 : i32, sym_name = "capture_full"}
    aie.packet_flow(28) {
      aie.packet_source<%logical_shim_noc, DMA : 0>
      aie.packet_dest<%capture_memory, DMA : 0>
    } {keep_pkt_header = false}
    aie.packet_flow(29) {
      aie.packet_source<%capture_memory, DMA : 0>
      aie.packet_dest<%logical_shim_noc, DMA : 0>
    } {keep_pkt_header = false}
    %capture_dma = aie.memtile_dma(%capture_memory) {
      %capture_input = aie.dma_start(S2MM, 0, ^receive, ^output)
    ^receive:
      %one_in = arith.constant 1 : i32
      aie.use_lock(%capture_empty, AcquireGreaterEqual, %one_in)
      aie.dma_bd(%capture_record : memref<12288xf32> offset = 0 len = 12288)
      aie.use_lock(%capture_full, Release, %one_in)
      aie.next_bd ^receive
    ^output:
      %capture_output = aie.dma_start(MM2S, 0, ^send, ^end)
    ^send:
      %one_out = arith.constant 1 : i32
      aie.use_lock(%capture_full, AcquireGreaterEqual, %one_out)
      aie.dma_bd(%capture_record : memref<12288xf32> offset = 0 len = 12288) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 29>}
      aie.use_lock(%capture_empty, Release, %one_out)
      aie.next_bd ^send
    ^end:
      aie.end
    }
"""
    return source[:runtime.start()] + route + source[runtime.start():]


def copy_second_capture(source):
    runtime = re.search(r"(?m)^    aie.runtime_sequence\(.*?^    \}", source, re.S)
    if not runtime:
        raise ValueError("missing Whisper paired capture sequence")
    signature = runtime[0].split("\n", 1)[0]
    body = """      %write = aiex.dma_configure_task_for @out0_0 {
        aie.dma_bd(%arg10 : memref<24576xf32> offset = 0 len = 12288)
        aie.end
      } {issue_token = true}
      %read = aiex.dma_configure_task_for @in0_0 {
        aie.dma_bd(%arg10 : memref<24576xf32> offset = 12288 len = 12288) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 28>}
        aie.end
      }
      aiex.dma_start_task(%write)
      aiex.dma_start_task(%read)
      aiex.dma_await_task(%write)
      aiex.dma_free_task(%read)
    }"""
    return source[:runtime.start()] + signature + "\n" + body + source[runtime.end():]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path, help="prepared extent, capture, prefix and piece AIE projects")
    parser.add_argument("adaptive", type=Path, help="prepared adaptive decide AIE project")
    parser.add_argument("manifest", type=Path, help="the base probability.json manifest")
    parser.add_argument("output", type=Path, help="output directory for probability.elf and probability.json")
    parser.add_argument("--clang", required=True, help="path to the Peano clang++ compiler")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--paired", action="store_true", help="add two-step continuation streams")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if (manifest.get("abi") != 1 or not manifest.get("resident_embedding") or
            not manifest.get("device_capture") or
            manifest.get("sampled_history") != "selector-l1-v1" or
            manifest.get("adaptive_scores") != "selector-position-v1" or
            manifest.get("position_geometry") != "embedding-position-v1"):
        parser.error("the prepared bundle must have resident embedding, history, scores, geometry and capture")
    output = args.output.resolve()
    projects_dir = output / "continuation-projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    obj = projects_dir / "continuation_embedding.o"
    kernel = Path(__file__).with_name("continuation_embedding.cc")
    subprocess.run([args.clang, "--target=aie2p-none-unknown-elf", "-Os", "-std=c++20",
                    "-fstack-usage", "-c", str(kernel), "-o", str(obj)], check=True)
    streams = [("piece", "piece", False)]
    for extent in range(1, 15):
        streams.extend((f"{name}{extent}", f"{base}{extent}", continuation)
                       for name, base, continuation in (("extent", "extent", False),
                                                       ("capture", "capture", False),
                                                       ("prefix", "prefix", False),
                                                       ("next", "extent", True),
                                                       ("device", "capture", True)))
    if args.paired:
        streams.append(("capture_compact", "capture1", True))
        for extent in range(1, 15):
            streams.append((f"pair{extent}", f"extent{extent}", True))
            streams.append((f"pair_capture{extent}", f"capture{extent}", True))
    projects = {("adaptive", "decide"): args.adaptive.resolve(strict=True)}
    for name, base, continuation in streams:
        template = args.dense / base
        project = projects_dir / name
        project.mkdir(exist_ok=True)
        program = lower((template / "aie.mlir").read_text(), continuation)
        if args.paired:
            program = add_capture_copy(program)
        if name.startswith("pair") or name == "capture_compact":
            program = pair_continuations(program, name.startswith("pair_capture") or name == "capture_compact")
        if name == "capture_compact":
            program = copy_second_capture(program)
        (project / "aie.mlir").write_text(program)
        for original in (*template.glob("*.o"), obj):
            link = project / original.name
            link.unlink(missing_ok=True)
            link.symlink_to(original.resolve())
        projects["dense", name] = project
    build_configured_elf(output / "probability.elf", output / "continuation-link", projects, jobs=args.jobs)
    manifest["sampled_embedding"] = "selector-slabs-v1"
    if args.paired:
        manifest["paired_continuations"] = 2
        manifest["paired_score_copy"] = True
    else:
        manifest.pop("paired_continuations", None)
        manifest.pop("paired_score_copy", None)
    (output / "probability.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
