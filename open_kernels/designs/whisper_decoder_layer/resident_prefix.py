"""Derive forced-prompt streams for the resident greedy image."""
import argparse
from pathlib import Path
import sys

import numpy as np

from geometry import SELF_BLOCKS

# Peano's shim relocation carries the DDR aperture bit. Keep distinct
# placeholder offsets so the exporter can locate the two relocations.
APERTURE = 0x80000000
SLAB_PLACEHOLDER = 11223344
POSITION_PLACEHOLDER = 55667788


def prefix_source(source: str, embedding_only: bool = False) -> str:
    runtime = source.index("    aie.runtime_sequence(")
    vocabulary = source.index("      %1072 = aiex.dma_configure_task_for @in0_0", runtime)
    first_column = source.index("      %nr0_col = arith.constant 0", vocabulary)
    other_columns = source.index("      %nr1_col = arith.constant 1", first_column)
    first_fetch = source.index("      aiex.npu.write32(%nr0_r_s2mm1_q, %nr0_push_result)", other_columns)
    other_fetches = source.index("      aiex.npu.write32(%nr1_r_s2mm1_q, %nr1_push_result)", first_fetch)
    winner = source.index(
        '      "aiex.npu.writebd"() {column = 0 : i32, bd_id = 5 : i32, buffer_length = 16',
        other_fetches,
    )
    wait = ("      aiex.npu.sync(%nr0_col, %nr0_c0, %nr0_c0, %nr0_c1, %nr0_c1, %nr0_c1)"
            " : i32, i32, i32, i32, i32, i32\n")
    fetch = ("      aiex.npu.write32(%nr0_r_mm2s1_q, %nr0_push_fetch)"
             " {column = 0 : i32, row = 0 : i32} : i32, i32\n")

    final = source[winner:]
    slab = final.index('      "aiex.npu.writebd"() {column = 0 : i32, bd_id = 8 : i32, buffer_length = 8400')
    packets = final.index('      "aiex.npu.writebd"() {column = 0 : i32, bd_id = 4 : i32, buffer_length = 3', slab)
    embed_output = final.index(
        '      "aiex.npu.writebd"() {column = 0 : i32, bd_id = 3 : i32, buffer_length = 1280',
        packets,
    )
    # The existing core protocol still consumes three dummy slabs on column
    # zero. The forced choice uses only the generation header. Bind the
    # actual embedding and position transfers directly to the tied BO.
    direct = f"""      %forced_slab = arith.constant {SLAB_PLACEHOLDER} : i32
      %forced_position = arith.constant {POSITION_PLACEHOLDER} : i32
      aiex.npu.address_patch(%forced_slab : i32) {{addr = 0x1d104 : ui32, arg_idx = 5 : i32}}
      aiex.npu.address_patch(%forced_position : i32) {{addr = 0x1d124 : ui32, arg_idx = 5 : i32}}
"""
    body_end = source.index("\n", runtime) + 1 if embedding_only else vocabulary
    return (source[:body_end] + source[first_column:other_columns] + wait +
            source[first_fetch:other_fetches] + fetch + wait +
            final[:packets] + direct + final[embed_output:])


def _instruction_words(path: Path) -> np.ndarray:
    words = np.fromfile(path, dtype="<u4")
    if len(words) < 4 or words[3] != words.nbytes or path.stat().st_size != words.nbytes:
        raise ValueError(f"invalid resident instruction stream {path}")
    return words


def require_same_image(image: Path, variant: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "npu_offload/gemm_rtp"))
    from toolchain_provenance import xclbin_identical_mod_uuid
    same, detail = xclbin_identical_mod_uuid(
        (image / "final.xclbin").read_bytes(), (variant / "final.xclbin").read_bytes()
    )
    if not same:
        raise ValueError(f"{variant} changes the resident static image ({detail})")


def _relocations(words: np.ndarray, earliest: int = 4) -> list[int]:
    relocations = []
    for placeholder, register in ((SLAB_PLACEHOLDER, 0x1D104), (POSITION_PLACEHOLDER, 0x1D124)):
        sites = np.flatnonzero(words == (APERTURE | placeholder))
        if sites.size != 1:
            raise ValueError("missing or duplicate direct embedding relocation")
        site = int(sites[0])
        if site < max(4, earliest) or words[site - 4] != register or words[site - 2] != 5:
            raise ValueError("invalid direct embedding relocation")
        relocations.append(site)
    return relocations


def write_prefix_streams(image: Path, prefix_image: Path, bundle: Path) -> list[list[int]]:
    require_same_image(image, prefix_image)

    full = _instruction_words(image / "layers-1/insts.bin")
    forced = _instruction_words(prefix_image / "insts.bin")
    if len(forced) >= len(full) or not np.array_equal(full[:2], forced[:2]):
        raise ValueError("unexpected header for the forced-prefix instructions")
    differences = np.flatnonzero(full[4:len(forced)] != forced[4:])
    if not differences.size:
        raise ValueError("forced-prefix instructions have no distinct tail")
    cut = int(differences[0]) + 4
    full_tail = len(full) - cut
    op_delta = int(forced[2]) - int(full[2])
    relocations = [site - cut for site in _relocations(forced, cut)]

    manifest = []
    for extent in range(1, SELF_BLOCKS // 2 + 1):
        words = _instruction_words(image / f"layers-{extent}/insts.bin")
        if (not np.array_equal(words[:2], full[:2]) or
            not np.array_equal(words[-full_tail:], full[cut:])):
            raise ValueError(f"resident vocabulary tail differs at extent {extent}")
        body_size = len(words) - full_tail
        result = np.concatenate((words[:body_size], forced[cut:]))
        result[2] = int(words[2]) + op_delta
        result[3] = result.nbytes
        result.tofile(bundle / f"prompt-insts-{extent}.bin")
        manifest.append([body_size + site for site in relocations])
    return manifest


def write_repair_stream(image: Path, repair_image: Path, bundle: Path) -> list[int]:
    require_same_image(image, repair_image)
    full = _instruction_words(image / "layers-1/insts.bin")
    repair = _instruction_words(repair_image / "insts.bin")
    if len(repair) >= len(full) or not np.array_equal(full[:2], repair[:2]):
        raise ValueError("unexpected header for the embedding repair instructions")
    relocations = _relocations(repair)
    repair.tofile(bundle / "repair-insts.bin")
    return relocations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MLIR for the resident forced-prompt instruction tail.")
    parser.add_argument("resident_mlir", type=Path)
    parser.add_argument("prefix_mlir", type=Path)
    parser.add_argument("--embedding-only", action="store_true",
                        help="emit the embedding repair without decoder layers")
    args = parser.parse_args()
    args.prefix_mlir.write_text(prefix_source(args.resident_mlir.read_text(), args.embedding_only))
