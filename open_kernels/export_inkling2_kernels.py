"""Build and package the Inkling 2 Mini v11 text and vision kernels for NPU2."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from recipes.inkling2_routed import (BFP_EXPERT_ROWS, DENSE_BFP16, DENSE_BFP16_ROWS, FORMATS, KV_FORMATS, NEAR_ATTENTION_CHUNKS,
                                     NEAR_ATTENTION_SHORT,
                                     VISION_ATTENTION_ROWS, VISION_PROJECTIONS, WIDE_OLD_ATTENTION_KEYS,
                                     static_kv_chunks)


HERE = Path(__file__).resolve().parent
DESIGNS = HERE / "designs"
# 36 covers a decode or verify window (1,024 keys plus up to 8 rows, chunk-aligned) without padding to 64.
ATTENTION_CHUNKS = (1, 4, 16, 32, 36, 64, 128)
# Tiers also built for one decode row with its bias in the query records (shared_decode.py `lined`; a record holds
# the lines of 55 chunks): a decode step's window is 33 chunks at most.
LINED_ATTENTION_CHUNKS = (1, 4, 16, 32, 36)
SPECIALIZATION_PREFIXES = ("INKLING2_", "LMHEAD_", "AF_", "GB_")


def kernel_builds(wide_old_attention=False, head_pair=False, singleton_decode=False, near_attention=False,
                  int_sums=False, kv_format="bf16", dense_bfp16=False, expert_bfp16=False, head_screen=False):
    for quant in FORMATS:
        for leg, width in (("up", 2304), ("down", 1152)):
            yield f"shared-{quant}-{leg}", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_FORMAT=quant, INKLING2_SHARED_K=width, INKLING2_SHARED_CHUNKS=0)
            # With singleton decode, grouped Q8 prefill reads the same packed experts.
            if expert_bfp16:
                # The bfp16 multiply over 64 rows a slot (grouped_expert_bfp.cc); no fused stream.
                settings = dict(
                    INKLING2_COMPACT_FORMAT=quant, INKLING2_COMPACT_K=width, INKLING2_COMPACT_TOKENS=BFP_EXPERT_ROWS,
                    INKLING2_COMPACT_ROWS=4, INKLING2_COMPACT_BFP=1, INKLING2_COMPACT_BFP_PASS=2,
                    INKLING2_COMPACT_SPLIT_SCALE=int(singleton_decode and quant == "q8"))
                yield f"prefill-{quant}-{leg}", "inkling2/compact_decode.py", settings
                # The same leg with a weight argument a slot, for the prefill ELF (recipes/inkling2_prefill_elf.py).
                yield (f"prefill-{quant}-{leg}-slots", "inkling2/compact_decode.py",
                       dict(settings, INKLING2_COMPACT_SLOT_WEIGHTS=1))
                continue
            yield f"prefill-{quant}-{leg}", "inkling2/compact_decode.py", dict(
                INKLING2_COMPACT_FORMAT=quant, INKLING2_COMPACT_K=width,
                INKLING2_COMPACT_TOKENS=16, INKLING2_COMPACT_ROWS=4, INKLING2_COMPACT_INT_SUMS=int(int_sums),
                INKLING2_COMPACT_SPLIT_SCALE=int(singleton_decode and quant == "q8"))
        if singleton_decode and not expert_bfp16:
            # Gate/up, SiTU and down in one launch; reads the paired gate/up order of the singleton pools.
            yield f"prefill-{quant}-moe", "inkling2/compact_decode.py", dict(
                INKLING2_COMPACT_FORMAT=quant, INKLING2_COMPACT_K=1152, INKLING2_COMPACT_TOKENS=16,
                INKLING2_COMPACT_ROWS=4, INKLING2_COMPACT_SPLIT_SCALE=int(quant == "q8"), INKLING2_COMPACT_MOE=1,
                INKLING2_COMPACT_INT_SUMS=int(int_sums))
        for chunks in ATTENTION_CHUNKS:
            yield f"shared-{quant}-attention-{chunks}", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_FORMAT=quant, INKLING2_SHARED_K=0, INKLING2_SHARED_CHUNKS=chunks)

    if singleton_decode:
        for quant in FORMATS:
            for leg, width in (("up", 2304), ("down", 1152)):
                yield f"singleton-{quant}-{leg}", "inkling2/shared_decode.py", dict(
                    INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT=quant,
                    INKLING2_SHARED_K=width, INKLING2_SHARED_CHUNKS=0)
            yield f"singleton-{quant}-moe", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT=quant, INKLING2_SHARED_K=1152,
                INKLING2_SHARED_CHUNKS=0, INKLING2_SHARED_MOE=1)
        for chunks in ATTENTION_CHUNKS:
            yield f"singleton-attention-{chunks}", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=0,
                INKLING2_SHARED_CHUNKS=chunks)
        if kv_format != "bf16":
            # Chunks past the relative extent of a full-attention visit: shorter records, more of them a launch.
            yield "singleton-static-attention", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=0,
                INKLING2_SHARED_CHUNKS=static_kv_chunks(*KV_FORMATS[kv_format]), INKLING2_SHARED_STATIC=1)
            for chunks in LINED_ATTENTION_CHUNKS:
                yield f"singleton-lined-attention-{chunks}", "inkling2/shared_decode.py", dict(
                    INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=0,
                    INKLING2_SHARED_CHUNKS=chunks, INKLING2_SHARED_LINED=1)
                # The same tier going on to the output projection in one launch (shared_decode.py `merged`), on the
                # six columns of the output stream below.
                yield f"singleton-merged-attention-{chunks}", "inkling2/shared_decode.py", dict(
                    INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=0,
                    INKLING2_SHARED_CHUNKS=chunks, INKLING2_SHARED_LINED=1, INKLING2_SHARED_MERGED=3072,
                    INKLING2_SHARED_SLOTS=6)
        # The screening head in this image (half the padded vocabulary a launch), so that decode stays in its context.
        if head_screen:
            yield "singleton-head", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="iq4", INKLING2_SHARED_K=2304,
                INKLING2_SHARED_CHUNKS=0, INKLING2_SHARED_BANDS=33)
        # The output projection has 24 output tiles (2,304 rows): six columns of four, and two columns not read.
        # The fused input's 8,600 rows are 90 tiles: its last column computes two bands of three (92 tiles, not 96).
        for name, width, bands, columns, last in (("fused", 2304, 3, 8, 2), ("output", 3072, 1, 6, 0)):
            yield f"singleton-{name}", "inkling2/shared_decode.py", dict(
                INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=width,
                INKLING2_SHARED_CHUNKS=0, INKLING2_SHARED_BANDS=bands, INKLING2_SHARED_SLOTS=columns,
                INKLING2_SHARED_LAST_BANDS=last, INKLING2_SHARED_ONE_INPUT=1)
        # The fused input with the attention gate's rows as IQ4_NL on the last three columns: 58 Q8_0 tiles on five
        # columns, the gate's 32 on three (the last with two bands), 18.9 MB a launch where the Q8_0 stream has 22.9.
        yield "singleton-fused-gate4", "inkling2/shared_decode.py", dict(
            INKLING2_SHARED_SINGLETON=1, INKLING2_SHARED_FORMAT="q8", INKLING2_SHARED_K=2304,
            INKLING2_SHARED_CHUNKS=0, INKLING2_SHARED_BANDS=3, INKLING2_SHARED_SLOTS=8,
            INKLING2_SHARED_LAST_BANDS=2, INKLING2_SHARED_ONE_INPUT=1, INKLING2_SHARED_IQ4_COLUMNS=3)

    for name, width, outputs in (("fused", 2304, 9216), ("query", 2304, 6912),
                                 ("kv", 2304, 1536), ("output", 3072, 2304)):
        yield f"dense-{name}", "inkling2/block_expert.py", dict(
            INKLING2_BLOCK_FORMAT="q8", INKLING2_BLOCK_K=width, INKLING2_BLOCK_N=outputs,
            INKLING2_BLOCK_ARRAY_ROWS=4, INKLING2_BLOCK_SPLIT_SCALE=1, INKLING2_BLOCK_INT_SUMS=int(int_sums))
    if dense_bfp16:
        # Prefill blocks: the same projections as whole-block bfp16 GEMMs (one image, a stream a shape).
        for name, (inputs, outputs) in DENSE_BFP16.items():
            yield name, "gemm_bfp16/gemm_bfp16.py", dict(GB_M=DENSE_BFP16_ROWS, GB_K=inputs, GB_N=outputs)
    yield "head", "lm_head_q8/lm_head_q8.py", dict(
        LMHEAD_K=2304, LMHEAD_N=200064, LMHEAD_CORES=8, LMHEAD_ROWS=1, LMHEAD_SCALES_F32=1)
    if head_pair:
        yield "head-pair", "lm_head_q8/lm_head_q8.py", dict(
            LMHEAD_K=2304, LMHEAD_N=200064, LMHEAD_CORES=8, LMHEAD_ROWS=2, LMHEAD_SCALES_F32=1,
            LMHEAD_OUTPUT_BANDS=1)
    if head_screen:
        # A 4-bit plane of the Q8_0 head for a decode row; the host recomputes the largest logits.
        yield "head-screen", "lm_head_q4/lm_head_q4.py", dict(
            LMHEAD_K=2304, LMHEAD_N=200064, LMHEAD_CORES=8, LMHEAD_Q4_0=1)

    for width, outputs in VISION_PROJECTIONS:
        yield f"k{width}-n{outputs}", "gemma4_mm/gemma4_mm.py", dict(
            PHLEGM_M=256, PHLEGM_K=width, PHLEGM_N=outputs)
    for rows in VISION_ATTENTION_ROWS:
        yield f"rows-{rows}", "attn_fa/attn_fa.py", dict(
            AF_MODE="attn", AF_L=rows, AF_HEADS=16, AF_KV_HEADS=16, AF_MAX_ROWS=42496,
            AF_KV_LD=4096, AF_BIDIR=1, AF_QSPLIT=1, AF_KSPLIT=1, AF_VSPLIT=1, AF_PSPLIT=1)
    for name, count, first in (("qkv", 3, 0), ("ffn", 1, 3)):
        yield f"controller-{name}", "inkling2/loop_controller.py", dict(
            INKLING2_CONTROLLER_COUNT=count, INKLING2_CONTROLLER_FIRST=first)
    if near_attention:
        yield "near-attention", "inkling2/near_attention.py", dict(INKLING2_NEAR_CHUNKS=NEAR_ATTENTION_CHUNKS)
        # The segments of blocks that start less than the relative extent into the sequence: the last chunks only.
        for chunks in NEAR_ATTENTION_SHORT:
            yield f"near-attention-{chunks}", "inkling2/near_attention.py", dict(
                INKLING2_NEAR_CHUNKS=chunks, INKLING2_NEAR_TABLE_CHUNKS=NEAR_ATTENTION_CHUNKS)
    if wide_old_attention:
        for keys in WIDE_OLD_ATTENTION_KEYS:
            yield f"wide-old-attention-{keys}", "inkling2/wide_old_attention.py", dict(INKLING2_WIDE_KEYS=keys)


def build_kernels(build_dir: Path, wide_old_attention=False, head_pair=False, singleton_decode=False, near_attention=False,
                  kv_format="bf16", int_sums=False, dense_bfp16=False, expert_bfp16=False, head_screen=False):
    env = {name: value for name, value in os.environ.items() if not name.startswith(SPECIALIZATION_PREFIXES)}
    for name, design, settings in kernel_builds(wide_old_attention, head_pair, singleton_decode, near_attention,
                                                int_sums, kv_format, dense_bfp16, expert_bfp16, head_screen):
        print(f"Building {name}", flush=True)
        stream_env = dict(env, **{key: str(value) for key, value in settings.items()})
        # Every stream of the singleton image is built for the same K/V cache format.
        if name.startswith("singleton-"):
            stream_env["INKLING2_KV_FORMAT"] = kv_format
        subprocess.run([sys.executable, HERE / "build_design.py", DESIGNS / design, build_dir / name],
                       env=stream_env, check=True)


def package(build_dir: Path, out: Path, wide_old_attention=False, head_pair=False, singleton_decode=False,
            reclaim_packed_keys=False, near_attention=False, kv_format="bf16", dense_bfp16=False, head_screen=False,
            prefill_elf=False):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        staged = Path(temp) / "bundle"
        command = [sys.executable, HERE / "recipes/inkling2_routed.py", build_dir, staged,
                   "--compact", "--shared-attention", "--grouped-blocks", build_dir,
                   "--dense", build_dir, "--head", build_dir / "head", "--vision-gemm", build_dir,
                   "--vision-attention", build_dir, "--vision-split-keys", "--vision-split-values",
                   "--loop-controller", build_dir]
        if wide_old_attention:
            command.extend(["--wide-old-attention", build_dir])
        if reclaim_packed_keys:
            command.append("--reclaim-packed-keys")
        if near_attention:
            command.extend(["--near-attention", build_dir / "near-attention"])
        if head_pair:
            command.extend(["--head-pair", build_dir / "head-pair"])
        if head_screen:
            command.extend(["--head-screen", build_dir / "head-screen"])
        if dense_bfp16:
            command.extend(["--dense-bfp16", build_dir])
        if prefill_elf:
            command.append("--prefill-elf")
        if singleton_decode:
            command.extend(["--singleton-decode", build_dir, "--split-prefill-q8", "--fused-experts",
                            "--kv-format", kv_format])
        subprocess.run(command, check=True)
        staged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the Phlegm kernel bundle")
    parser.add_argument("--build-dir", type=Path, help="compiler outputs, defaults to <out>-builds")
    parser.add_argument("--package-only", action="store_true", help="package existing v11 compiler outputs")
    parser.add_argument("--wide-old-attention", action="store_true", help="include the experimental 4K/16K older-key streams")
    parser.add_argument("--reclaim-packed-keys", action="store_true",
                        help="release duplicate raw key pages on Windows with wide older-key attention")
    parser.add_argument("--head-pair", action=argparse.BooleanOptionalAction, default=True,
                        help="include the two-row Q8 verification head (halves the head time of verify passes)")
    parser.add_argument("--head-screen", action=argparse.BooleanOptionalAction, default=True,
                        help="include the screening head for decode rows: a 4-bit plane of the Q8 head on the NPU "
                             "(half of its bytes) and the largest logits from the GGUF rows on the host")
    parser.add_argument("--near-attention", action="store_true",
                        help="include the 256-row near-range block attention stream")
    parser.add_argument("--singleton-decode", action=argparse.BooleanOptionalAction, default=True,
                        help="dense decode projections on the NPU with a shared Q8 prefill pool (about 1 GiB more memory)")
    parser.add_argument("--kv-format", choices=("bf16", "q8", "k4v8", "k8v4", "k4v4"),
                        help="K/V cache format: codes with a BF16 scale per 32 dims (q8: int8 for K and V; k4v4: "
                             "nibbles for both), or bf16 rows. Default k4v4 with singleton decode, the fastest "
                             "at long context (at 16K about 0.012-0.016 mean KL from bf16, q8 0.0025); bf16 without")
    parser.add_argument("--prefill-int-sums", action=argparse.BooleanOptionalAction, default=True,
                        help="the prefill expert legs and dense projections keep int32 sums on the cores; the "
                             "host applies the exponents")
    parser.add_argument("--prefill-dense-bfp16", action=argparse.BooleanOptionalAction, default=True,
                        help="the dense projections of prefill blocks of 16 rows or more as whole-block bfp16 GEMMs "
                             "(designs/gemm_bfp16, about 0.8 GiB more memory); decode and verify keep the Q8 kernels")
    parser.add_argument("--prefill-elf", action=argparse.BooleanOptionalAction, default=True,
                        help="with the bfp16 dense and expert streams and near attention: their kernel sets in one "
                             "full ELF as well, so that a prefill visit stays in one hardware context "
                             "(about 1 ms a set change against about 4 ms a context entry)")
    parser.add_argument("--prefill-expert-bfp16", action=argparse.BooleanOptionalAction, default=True,
                        help="the grouped prefill expert legs on the bfp16 multiply, 64 rows a slot "
                             "(designs/inkling2/grouped_expert_bfp.cc); decode and verify keep their kernels")
    args = parser.parse_args()
    if args.kv_format is None:
        args.kv_format = "k4v4" if args.singleton_decode else "bf16"
    if args.kv_format != "bf16" and not args.singleton_decode:
        parser.error("a quantized --kv-format requires singleton decode")
    if args.reclaim_packed_keys and not args.wide_old_attention:
        parser.error("--reclaim-packed-keys requires --wide-old-attention")
    out = args.out.resolve()
    build_dir = (args.build_dir or out.with_name(out.name + "-builds")).resolve()
    if out.exists():
        parser.error(f"output already exists: {out}")
    if out == build_dir or out in build_dir.parents:
        parser.error("build directory must be outside the bundle output")
    if args.package_only:
        if not build_dir.is_dir():
            parser.error(f"missing build directory: {build_dir}")
    else:
        if build_dir.exists() and (not build_dir.is_dir() or any(build_dir.iterdir())):
            parser.error(f"choose an empty build directory: {build_dir}")
        build_kernels(build_dir, args.wide_old_attention, args.head_pair, args.singleton_decode, args.near_attention,
                      args.kv_format, args.prefill_int_sums, args.prefill_dense_bfp16, args.prefill_expert_bfp16,
                      args.head_screen)
    package(build_dir, out, args.wide_old_attention, args.head_pair, args.singleton_decode, args.reclaim_packed_keys,
            args.near_attention, args.kv_format, args.prefill_dense_bfp16, args.head_screen,
            args.prefill_elf and args.near_attention and args.prefill_dense_bfp16 and args.prefill_expert_bfp16
            and args.singleton_decode)
    print(f"Wrote Inkling 2 Mini v11 kernels to {out}")


if __name__ == "__main__":
    main()
