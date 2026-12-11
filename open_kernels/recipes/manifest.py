"""manifest.json: everything src/open_qwen36 reads about a kernel set.

Written by export_qwen36_kernels.py beside the xclbin / insts pairs. The
driver derives every layout constant, context, kernel, per-layer program and
packing law from it -- no HID, no POOL_*, no lx0 / ax0 names in C++. A model
whose config.json disagrees with `hf_config_check` is refused at startup
(OPEN-MANIFEST). The family recipe (families.py) supplies every block.

    python -m recipes.manifest [--spec FILE | --model-dir DIR] [--out manifest.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import build_key
from .families import for_spec
from .load import spec_from_model_dir
from .spec import ModelSpec, hf_model_types

MANIFEST_VERSION = 1
# 1 plus `split` route steps (OPEN-PREFILL-BATCH). An engine that reads only 1 ignores `split` and
# would read a split weight's hi half alone, so a manifest with a split step says 2 and that engine
# refuses it by name. `out_split` alone stays 1: every engine that reads it folds that step.
SPLIT_MANIFEST_VERSION = 2
# 2 plus the bf16_gemm pack op (OPEN-PACK-PLAN), which an engine that reads 2 cannot pack
GEMM_POOL_MANIFEST_VERSION = 3
PAIRED_PREFILL_MANIFEST_VERSION = 4
GEMM_POOL_OPS = ("bf16_gemm",)
# 3 plus the bfp16_dit pack op (OPEN-PREFILL-GEMM8), likewise
DIT_MANIFEST_VERSION = 4
DIT_OPS = ("bfp16_dit",)
# 4 plus the bfp16_gemm pack op and the `bfp16` step format (OPEN-PREFILL-BFP16)
BFP16_MANIFEST_VERSION = 5
# 5 plus OPEN-PREFILL-BFP16-FFN's glu steps and pack halves, which an engine that reads 5 would misrun
GLU_MANIFEST_VERSION = 6
# 6 plus OPEN-PREFILL-GLUE-PREP: every attn_fa stream takes a fourth buffer, which an engine that reads 6 would not pass
PREP_MANIFEST_VERSION = 7
# 7 plus GPT-OSS (OPEN-FAMILY-GPTOSS): the `gptoss_route` host step and the gx_* pack ops
# (gx_q8 / gx_ug[_mx4] / gx_down[_mx4] / gx_lmhead). An engine that reads 7 has no gx packer
# and no GPT-OSS router, so it must refuse by name. Appended at the end of the ladder: no
# existing version's meaning moves.
GPTOSS_MANIFEST_VERSION = 8
# 8 plus the GPT-OSS block prefill (OPEN-PREFILL-GPTOSS): the `gptoss_prefill` section
# (gp_* GEMM kernels, gp_bfp16/gp_mx4 pack ops, the gxexpert patch). An engine that
# reads 8 would run a prefill prompt token-by-token and never notice the section --
# wrong answers at block-prefill speed claims, so it refuses by name instead.
GPTOSS_PREFILL_MANIFEST_VERSION = 9


def has_attn_fa_prep(layer_types: dict) -> bool:
    return any((g.get("attn_fa") or {}).get("prep") for g in routes(layer_types))


def has_glu_step(layer_types: dict) -> bool:
    return any(st.get("epi") or st.get("a")
               for g in routes(layer_types)
               for key in ("program", "shared_program", "ffn_program")
               for st in g.get(key, []))


def routes(layer_types: dict) -> list[dict]:
    """Every layer type's gemm_block and its variants (OPEN-PREFILL-MODE)."""
    return [g for lt in layer_types.values()
            for g in [lt.get("gemm_block") or {}, *(lt.get("gemm_block_variants") or {}).values()]]


def has_gemm_pool_op(layer_types: dict, ops: tuple = GEMM_POOL_OPS) -> bool:
    return any(op.get("op") in ops
               for g in routes(layer_types)
               for key in ("weights", "shared_weights", "ffn_weights")
               for w in (g.get(key) or {}).values()
               for op in w.get("pack", []))


def has_bfp16_route(layer_types: dict) -> bool:
    return any(op.get("op") == "bfp16_gemm"
               for g in routes(layer_types)
               for key in ("weights", "shared_weights", "ffn_weights")
               for w in (g.get(key) or {}).values()
               for op in w.get("pack", []))


def has_gptoss_route(layer_types: dict) -> bool:
    return any(st.get("op") == "gptoss_route"
               for lt in layer_types.values()
               for st in lt.get("program", []))


def has_gx_pack_op(layer_types: dict) -> bool:
    return any(op.get("op", "").startswith("gx_")
               for lt in layer_types.values()
               for op in (lt.get("pack") or {}).get("pool", []))


def has_split_step(layer_types: dict) -> bool:
    return any(st.get("split")
               for g in routes(layer_types)
               for key in ("program", "shared_program", "ffn_program")
               for st in g.get(key, []))


def manifest(spec: ModelSpec, max_ctx: int = 4096, key: str | None = None) -> dict:
    F = for_spec(spec)
    F.recipe(spec, max_ctx)                 # refuses a spec outside the validated points
    prog = F.programs(spec, max_ctx)
    gguf = prog.pop("gguf", None)           # the quant a GGUF-direct model's section is built under
    check = {"model_type": hf_model_types(spec.family)}
    check.update(F.hf_config_check(spec))
    m = {
        "manifest_version": MANIFEST_VERSION,
        "family": spec.family,
        "spec": spec.to_dict(),
        "spec_hash": spec.spec_hash(),
        "build_key": key if key is not None else build_key(spec),
        "max_ctx_default": max_ctx,
        "hf_config_check": check,
        "hf_config_defaults": getattr(F, "hf_config_defaults", lambda s: {})(spec),
        "layout": F.manifest_layout(spec, max_ctx),
        "layers": list(spec.layer_types),
        "contexts": prog["contexts"],
        "kernels": prog["kernels"],
        "layer_types": prog["layer_types"],
        "tail": prog["tail"],
        "globals": prog["globals"],
        "builds": F.builds(spec),
    }
    if "rows" in prog:
        m["rows"] = prog["rows"]
    if "gptoss_prefill" in prog:
        m["gptoss_prefill"] = prog["gptoss_prefill"]
    plan = F.pack_plan(spec)
    for lt, d in plan.pop("layer_types").items():
        m["layer_types"][lt]["pack"] = d
    m["pack"] = plan          # pool_bytes, chunk_bytes, lm_head {pool_bytes, ops}, embed, norm
    hd = spec.extra.get("hadamard")
    if hd:
        # The Prism/Bonsai rotated-basis convention: the engine un-folds the weights at
        # load time (fold the rotation into the packed weights) so both the fused decode
        # kernel and the block-prefill GEMMs compute the plain W @ x with no activation
        # transform. The config is what `_qwen35_gguf` read off prism.hadamard.*.
        m["hadamard"] = hd
    if gguf:
        # A COMPLETE manifest for a GGUF-direct weight file: the engine parses it with
        # the same code and swaps the whole view at load. The recipe names the quant it
        # wants (gguf.py's GGUF_QUANT: the q4_1 law with GGUF-reading pack ops), and the
        # quant guard keeps the nested manifest from carrying its own gguf section.
        from dataclasses import replace
        m["gguf"] = manifest(replace(spec, quant=gguf), max_ctx, key)
    if has_split_step(m["layer_types"]):
        m["manifest_version"] = SPLIT_MANIFEST_VERSION
    if has_gemm_pool_op(m["layer_types"]):
        m["manifest_version"] = GEMM_POOL_MANIFEST_VERSION
    if any(g.get("low_kernels") for g in routes(m["layer_types"])):
        m["manifest_version"] = PAIRED_PREFILL_MANIFEST_VERSION
    if has_gemm_pool_op(m["layer_types"], DIT_OPS):
        m["manifest_version"] = DIT_MANIFEST_VERSION
    if has_bfp16_route(m["layer_types"]):
        m["manifest_version"] = BFP16_MANIFEST_VERSION
    if has_glu_step(m["layer_types"]):
        m["manifest_version"] = GLU_MANIFEST_VERSION
    if has_attn_fa_prep(m["layer_types"]):
        m["manifest_version"] = PREP_MANIFEST_VERSION
    if has_gptoss_route(m["layer_types"]) or has_gx_pack_op(m["layer_types"]) or \
            any(op.get("op", "").startswith("gx_") for op in m["pack"]["lm_head"]["ops"]):
        m["manifest_version"] = GPTOSS_MANIFEST_VERSION
    if "gptoss_prefill" in m:
        m["manifest_version"] = GPTOSS_PREFILL_MANIFEST_VERSION
    # A family whose GGUF view is the manifest itself (LFM2.5 / LFM3: there is no q4nx
    # container) and whose per-layer type names are not the spec's raw names.
    finalize = getattr(F, "finalize_gguf_manifest", None)
    if finalize:
        finalize(spec, m)
    return m


def dumps(m: dict) -> str:
    return json.dumps(m, indent=1) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--spec", help="a ModelSpec JSON (default: the checked-in 27B spec)")
    g.add_argument("--model-dir", help="a model directory with config.json (+ tokenizer.json)")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--out", help="write here (default: stdout)")
    a = ap.parse_args(argv)
    if a.model_dir:
        spec = spec_from_model_dir(Path(a.model_dir))
    else:
        from .load import default_spec, load_spec
        spec = load_spec(Path(a.spec)) if a.spec else default_spec()
    s = dumps(manifest(spec, a.max_ctx))
    if a.out:
        Path(a.out).write_text(s, encoding="utf-8", newline="\n")
        print(f"wrote {a.out} ({spec.family}, {spec.num_layers} layers, {spec.spec_hash()[:19]})")
    else:
        sys.stdout.write(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
