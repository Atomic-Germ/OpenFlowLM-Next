"""Derive resident decoder streams with an optional cross-attention score tap."""
import argparse
from pathlib import Path
import re

from geometry import CROSS, HEAD_DIM, HEADS, RESULT, WIDE_COLUMNS, split_extent

ALIGNMENT_HEADS = ((2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14))
ARENA_WORDS = 90880
RECORD_WORDS = 2048
ALIGNED_ARENA_WORDS = ARENA_WORDS + len(ALIGNMENT_HEADS) * RECORD_WORDS


def _single(pattern: str, text: str) -> re.Match:
    hits = list(re.finditer(pattern, text))
    if len(hits) != 1:
        raise ValueError(f"expected exactly one resident alignment anchor for {pattern}")
    return hits[0]


def alignment_source(source: str, objects: Path, capture: bool, device_capture: bool = False) -> str:
    heads_by_column = split_extent(HEADS, WIDE_COLUMNS)
    source = re.sub(
        r'(?m)^(    func.func private @whisper_layer_attn_.*\{link_with = ")(?:[^"]*/)?([^"/]+\.o)("\})',
        lambda match: match[1] + str(objects / match[2]) + match[3], source)
    output = source.index("    func.func private @whisper_layer_attn_output")
    source = (source[:output] +
              "    func.func private @whisper_layer_attn_capture(memref<1504xf32>, memref<4096xbf16>)"
              f' attributes {{link_with = "{objects / "whisper_layer_attn_output.o"}"}}\n' +
              source[output:])
    head_offset = 0
    for col, count in enumerate(heads_by_column):
        begin = source.index(f"    %core_{col}_3 = aie.core")
        end = source.index("    } {stack_size = 4096 : i32}", begin)
        core = source[begin:end]
        start = _single(r"(?m)^        func.call @whisper_layer_attn_begin\([^,]+, (%buf_\d+),.*\n", core)
        mode = start[1]
        local_mask = f"""        %capture_at = arith.constant 4 : index
        %global_capture_mask = memref.load {mode}[%capture_at] : memref<16xi32>
        %capture_head_offset = arith.constant {head_offset} : i32
        %capture_mask = arith.shrui %global_capture_mask, %capture_head_offset : i32
        memref.store %capture_mask, {mode}[%capture_at] : memref<16xi32>
"""
        core = core[:start.end()] + local_mask + core[start.end():]
        history = re.search(r"func.call @whisper_layer_attn_block\([^,]+, [^,]+, [^,]+, [^,]+, (%buf_\d+),", core)[1]
        release = _single(
            rf"(?m)^          aie.use_lock\(%attention{col}_full, Release, (%[\w]+)\)\n",
            core)
        one = release[1]
        after_result = f"""          %capture_local_head = arith.index_cast %arg1 : index to i32
          %capture_bit = arith.shli {one}, %capture_local_head : i32
          %capture_head = arith.andi %capture_mask, %capture_bit : i32
          %capture_enabled = arith.cmpi ne, %capture_head, %c0_i32 : i32
          scf.if %capture_enabled {{
            aie.use_lock(%updated{col}_free, AcquireGreaterEqual, {one})
            func.call @whisper_layer_attn_capture({history}, %updated{col}_0) : (memref<1504xf32>, memref<4096xbf16>) -> ()
            aie.use_lock(%updated{col}_full, Release, {one})
          }}
"""
        source = source[:begin] + core[:release.end()] + after_result + core[release.end():] + source[end:]
        head_offset += count

    source = source.replace(f"memref<{ARENA_WORDS}xf32>", f"memref<{ALIGNED_ARENA_WORDS}xf32>")
    capture_words = len(ALIGNMENT_HEADS) * RECORD_WORDS
    if device_capture:
        signature = _single(r"(?m)^    aie.runtime_sequence\(([^\n]*)\) \{$", source)
        if "%arg9:" not in signature[1] or "%arg10:" in signature[1]:
            raise ValueError("device capture requires the resident embedding stream ABI")
        source = (source[:signature.end(1)] + f", %arg10: memref<{capture_words}xf32>"
                  + source[signature.end(1):])
    if not capture:
        return source
    for slot, (layer, head) in enumerate(ALIGNMENT_HEADS):
        col = 0
        head_offset = 0
        while head >= head_offset + heads_by_column[col]:
            head_offset += heads_by_column[col]
            col += 1
        count = heads_by_column[col]
        output_offset = layer * RESULT + CROSS + head_offset * HEAD_DIM
        result = _single(
            rf"(?m)^      (%\d+) = aiex.dma_configure_task_for @out0_{col} {{\n"
            rf"        aie.dma_bd\(%arg2 : memref<{ALIGNED_ARENA_WORDS}xf32> offset = {output_offset} len = {count * HEAD_DIM} ",
            source)
        capture_arg = 10 if device_capture else 2
        capture_size = capture_words if device_capture else ALIGNED_ARENA_WORDS
        at = (0 if device_capture else ARENA_WORDS) + slot * RECORD_WORDS
        capture_task = f"""      %capture{slot} = aiex.dma_configure_task_for @out1_{col} {{
        aie.dma_bd(%arg{capture_arg} : memref<{capture_size}xf32> offset = {at} len = {RECORD_WORDS} sizes = [1, 1, 1, {RECORD_WORDS}] strides = [0, 0, 0, 1])
        aie.end
      }} {{issue_token = true}}
      aiex.dma_start_task(%capture{slot})
"""
        source = source[:result.start()] + capture_task + source[result.start():]
        await_result = f"      aiex.dma_await_task({result[1]})\n"
        if source.count(await_result) != 1:
            raise ValueError(f"expected one completion on alignment column {col}")
        source = source.replace(await_result,
                                await_result + f"      aiex.dma_await_task(%capture{slot})\n", 1)
    return source


def greedy_capture_output(source: str, capture: bool) -> str:
    """Give the guarded greedy streams a separate capture output argument."""
    words = len(ALIGNMENT_HEADS) * RECORD_WORDS
    signature = _single(
        r"(?m)^    aie.runtime_sequence\([^\n]*%nr_output: memref<2832xf32>(?=\) \{$)", source)
    source = (source[:signature.end()] + f", %alignment: memref<{words}xf32>"
              + source[signature.end():])
    layout = re.compile(
        r"(?m)^(      %capture(\d+) = aiex.dma_configure_task_for @out1_\d+ \{\n"
        rf"        aie.dma_bd\()%arg2 : memref<{ALIGNED_ARENA_WORDS}xf32> offset = (\d+)"
        rf"( len = {RECORD_WORDS} )")

    def redirect(match: re.Match) -> str:
        row = int(match[2])
        offset = row * RECORD_WORDS
        if row >= len(ALIGNMENT_HEADS) or int(match[3]) != ARENA_WORDS + offset:
            raise ValueError("unexpected guarded greedy capture layout")
        return f"{match[1]}%alignment : memref<{words}xf32> offset = {offset}{match[4]}"

    source, count = layout.subn(redirect, source)
    if count != (len(ALIGNMENT_HEADS) if capture else 0):
        raise ValueError("unexpected number of guarded greedy capture transfers")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resident_mlir", type=Path)
    parser.add_argument("output_mlir", type=Path)
    parser.add_argument("--objects", type=Path,
                        help="directory of the attention objects built with WHISPER_LAYER_ATTN_CAPTURE")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--greedy-device-capture", action="store_true",
                        help="place existing guarded greedy capture transfers in a separate buffer")
    args = parser.parse_args()
    source = args.resident_mlir.read_text()
    if args.greedy_device_capture:
        if args.objects:
            parser.error("--greedy-device-capture takes an already derived alignment stream")
        result = greedy_capture_output(source, args.capture)
    else:
        if not args.objects:
            parser.error("--objects is required to derive the alignment streams")
        result = alignment_source(source, args.objects.resolve(), args.capture)
    args.output_mlir.write_text(result)


if __name__ == "__main__":
    main()
