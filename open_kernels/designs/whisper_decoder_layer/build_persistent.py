"""Build all cache-length streams and the matching DMA-only controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from build_comparison import build, compare_images
from geometry import SELF_BLOCKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--blocks", type=int, nargs="+", default=list(range(1, SELF_BLOCKS + 1)))
    p.add_argument("--floor", type=int, nargs="+", default=[1, SELF_BLOCKS])
    p.add_argument("--only-floor", choices=("attention", "projection"),
                   help="build controls with only the named stage replaced by DMA-only cores")
    p.add_argument("--native-q4k", action="store_true")
    p.add_argument("--q4k-integer-min", action="store_true", help="accumulate the Q4_K affine offset as integers")
    p.add_argument("--q4k-acc64", action="store_true", help="use wider integer Q4_K partials")
    p.add_argument("--integer-q4k", action="store_true", help="accumulate sub-block dot products as integers")
    p.add_argument("--q8-cross-cache", action="store_true", help="read packed INT8 cross-attention blocks")
    p.add_argument("--self-mmac", action="store_true", help="use tiled BF16 self-cache and matrix attention")
    p.add_argument("--q8-cross-mmac", action="store_true", help="use per-row scales and integer matrix tiles")
    p.add_argument("--wide", action="store_true", help="reuse all eight shim columns across projection and attention")
    p.add_argument("--head", action="store_true", help="add final normalization and native Q6_K vocabulary scoring")
    p.add_argument("--fused-sampling", action="store_true", help="select full-vocabulary probabilities in the dense dispatch")
    p.add_argument("--resident-embedding", action="store_true", help="run Q6_K embedding lookup in the fused dispatch")
    p.add_argument("--resident-history", action="store_true", help="keep sampled history and draw counters on the NPU")
    p.add_argument("--head-topk-only", action="store_true", help="return only the device shortlist")
    p.add_argument("--head-topk", action="store_true", help="emit each column's top 32 raw vocabulary candidates")
    p.add_argument("--head-quant", choices=("q6", "q4", "q2", "q2-256"), default="q6",
                   help="use native Q6_K scores or an experimental Q4 or Q2 shortlist")
    p.add_argument("--fp32-projection", action="store_true", help="prepare projection activations directly from FP32")
    args = p.parse_args()
    if args.q4k_integer_min and not args.q4k_acc64:
        p.error("--q4k-integer-min requires --q4k-acc64")
    if args.q4k_acc64 and not (args.native_q4k and args.fp32_projection):
        p.error("--q4k-acc64 requires --native-q4k and --fp32-projection")
    if args.q4k_acc64 and args.integer_q4k:
        p.error("choose one integer Q4_K variant")
    if args.self_mmac and not args.q8_cross_mmac:
        p.error("--self-mmac requires --q8-cross-mmac")
    if args.q8_cross_mmac and not args.q8_cross_cache:
        p.error("--q8-cross-mmac requires --q8-cross-cache")
    if args.integer_q4k and not args.native_q4k:
        p.error("--integer-q4k requires --native-q4k")
    if args.wide and not args.q8_cross_mmac:
        p.error("--wide requires --q8-cross-mmac")
    if args.head and not args.wide:
        p.error("--head requires --wide")
    if args.fused_sampling and not (args.head and args.head_quant == "q6" and not args.head_topk):
        p.error("--fused-sampling requires the dense native Q6_K head")
    if args.resident_embedding and not args.fused_sampling:
        p.error("--resident-embedding requires --fused-sampling")
    if args.resident_history and not args.resident_embedding:
        p.error("--resident-history requires --resident-embedding")
    if args.head_topk_only and not args.head_topk:
        p.error("--head-topk-only requires --head-topk")
    if args.head_topk and not args.head:
        p.error("--head-topk requires --head")
    if args.head_quant != "q6" and not args.head:
        p.error("shortlist scoring requires --head")
    if any(not 1 <= b <= SELF_BLOCKS for b in (*args.blocks, *args.floor)):
        p.error("self-cache frame counts must be between 1 and 14 blocks")
    output = args.output.resolve()
    groups = {True: args.floor} if args.only_floor else {False: args.blocks, True: args.floor}
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        builds = []
        for floor, lengths in groups.items():
            for blocks in lengths:
                name = f"{'floor' if floor else 'layers'}-{blocks}"
                builds.append(workers.submit(build, output, name, "shared", "layer", WHISPER_LAYER_COUNT="4",
                                             WHISPER_LAYER_SELF_BLOCKS=str(blocks),
                                             WHISPER_LAYER_DMA_ONLY=str(int(floor and not args.only_floor)),
                                             WHISPER_LAYER_FLOOR_STAGE=args.only_floor or "",
                                             WHISPER_LAYER_NATIVE_Q4K=str(int(args.native_q4k)),
                                             WHISPER_LAYER_Q4K_INTEGER_MIN=str(int(args.q4k_integer_min)),
                                             WHISPER_LAYER_Q4K_ACC64=str(int(args.q4k_acc64)),
                                             WHISPER_LAYER_INTEGER_Q4K=str(int(args.integer_q4k)),
                                             WHISPER_LAYER_CROSS_Q8=str(int(args.q8_cross_cache)),
                                             WHISPER_LAYER_SELF_MMAC=str(int(args.self_mmac)),
                                             WHISPER_LAYER_CROSS_Q8_MMAC=str(int(args.q8_cross_mmac)),
                                             WHISPER_LAYER_WIDE=str(int(args.wide)),
                                             WHISPER_LAYER_WITH_HEAD=str(int(args.head)),
                                             WHISPER_LAYER_FP32_PROJECTION=str(int(args.fp32_projection)),
                                             WHISPER_LAYER_HEAD_QUANT=args.head_quant,
                                             WHISPER_LAYER_HEAD_TOPK=str(int(args.head_topk)),
                                             WHISPER_LAYER_RESIDENT_EMBEDDING=str(int(args.resident_embedding)),
                                             WHISPER_LAYER_FUSED_SAMPLING=str(int(args.fused_sampling)),
                                             WHISPER_SAMPLING_RESIDENT_HISTORY=str(int(args.resident_history)),
                                             WHISPER_LAYER_HEAD_TOPK_ONLY=str(int(args.head_topk_only))))
        for build_job in builds:
            try:
                build_job.result()
            except subprocess.CalledProcessError as e:
                raise RuntimeError(e.stdout + e.stderr) from e

    for floor, lengths in groups.items():
        prefix = "floor" if floor else "layers"
        images = [output / f"{prefix}-{blocks}" / "final.xclbin" for blocks in lengths]
        compare_images(images[0], images[1:])
    print("Compute and DMA-only streams each use one static image.", flush=True)


if __name__ == "__main__":
    main()
