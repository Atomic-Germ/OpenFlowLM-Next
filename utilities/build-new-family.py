#!/usr/bin/env python3
"""Onboard a HuggingFace/ModelScope repo to the open-kernel pipeline.

    oflm dev build-new-family <user>/<repo>
    python utilities/build-new-family.py --repo Qwen/Qwen3-0.6B --dry-run

This is the ORCHESTRATION layer, not a second kernel pipeline. Geometry is still
decided by the weights (GGUF header first, then the base model's config.json),
and `build-new-spec.py` still owns SPEC -> BUILD -> GATE -> CATALOGUE -> REBUILD
-> REGISTER. What this command adds is the missing front door: it derives the
geometry, decides whether the repo is an already-served size, a buildable size
of a known family, or a genuinely new architecture, runs the scriptable stages,
and prints the rest as an evidence checklist instead of claiming success.

Stages:

  1. SPEC        GGUF-first derivation for the repo (or a local --gguf file).
                 The base model from the repo's README is recorded as the
                 tensors/config authority when one is needed; no q4nx builder
                 is involved (q4nx is deprecated).
  2. CLASSIFY    served (a spec/kernel set already covers this geometry),
                 would_build (known family, new size), or would_extend (an
                 architecture no recipe owns).
  3. UNKNOWN ARCH  read the model's own GGUF header/tensor table, pick the
                 nearest existing recipe by geometry, write a candidate spec
                 against it from the standard GGUF keys, and go straight into
                 the normal BUILD/INSTALL path. RESEARCH.md records what the
                 nearest recipe does NOT explain so the numeric gates can be
                 trusted -- no reservation, no wall, no exit 2.
  4. BUILD       for would_build: promote the derived spec and call
                 build-new-spec.py, then locate the exported kernel set.
  5. INSTALL     for known families: `oflm add <repo>` (or the local GGUF),
                 which links the kernel set and writes settings.json.
  6. VALIDATE    layer dumps / decode gates / test suites are run only when the
                 caller supplies the CLI and reference model; otherwise the
                 exact commands are printed as required next steps.

A successful build is not a support claim: the numeric gates and the production
bar in AGENTS.md (context, profiling, features, bench) still apply. If the
architecture's arithmetic genuinely differs from the nearest recipe, the port
in .agents/skills/open-family-addition/SKILL.md is the remaining work.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "open_kernels" / "recipes" / "specs"
BUILD_SPEC = ROOT / "utilities" / "build-new-spec.py"
GEN_SPEC = ROOT / "utilities" / "gen-kernel-spec.py"
EXPORT = ROOT / "utilities" / "export-kernels.py"
PROBE = ROOT / "utilities" / "probe-family-sizes.py"
CMP_LAYERS = ROOT / "utilities" / "quant-compare" / "cmp_layers.py"
DECODE_GATES = ROOT / "utilities" / "decode-gates" / "decode_gates.py"
REF_DUMP = ROOT / "utilities" / "ref-dump" / "dump_ref"
REF_BUILD = ROOT / "utilities" / "ref-dump" / "build.sh"
RUNTIME_FAMILIES = ROOT / "src" / "include" / "AutoModel" / "model_families.hpp"
FAMILY_PACKAGE = ROOT / "utilities" / "family_package.py"
ADD_POINT = ROOT / "utilities" / "catalogue-add-point.py"


class StageError(RuntimeError):
    """A stage failed with a user-facing reason."""


def run(cmd: list[Any], *, env: dict[str, str] | None = None,
        cwd: Path | None = None, check: bool = True, capture: bool = False,
        quiet: bool = False) -> tuple[int, str]:
    cmd = [str(c) for c in cmd]
    if not quiet:
        print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env or dict(os.environ), cwd=str(cwd or ROOT),
                       text=True, stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None)
    out = ""
    if capture:
        out = (p.stdout or "")
        if p.stderr:
            out += ("\n" if out else "") + p.stderr
    if check and p.returncode != 0:
        raise StageError(f"FAILED: {' '.join(cmd)}")
    return p.returncode, out


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise StageError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_oflm_add():
    path = ROOT / "utilities" / "oflm-add"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return importlib.import_module("oflm_add")


def load_model_spec():
    path = ROOT / "open_kernels"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from recipes.spec import ModelSpec, SpecError  # noqa: PLC0415
    return ModelSpec, SpecError


def load_family_package():
    """The new-family package schema (utilities/family_package.py)."""
    mod = load_module("_family_package", FAMILY_PACKAGE)
    return mod


def load_register_alias():
    """The mechanical name-alias registrar (register-family-alias.py)."""
    return load_module("_register_family_alias",
                       ROOT / "utilities" / "register-family-alias.py")


def prepare_environment(dry_run: bool) -> tuple[str, dict[str, str]]:
    """The Python and PATH the size pipeline expects.

    Dry-run deliberately avoids ensure_venv(): deriving a spec needs only the
    parser dependencies and must not create a toolchain in the tree.
    """
    env = dict(os.environ)
    py = sys.executable
    if dry_run:
        return py, env
    mod = load_module("_export_kernels_for_new_family", EXPORT)
    py = str(mod.ensure_venv())
    parts: list[str] = []
    aie_bin = mod.llvm_aie_bin()
    if aie_bin:
        parts.append(str(aie_bin))
    parts.append(str(mod.XRT_BIN))
    parts.append(env.get("PATH", ""))
    env["PATH"] = os.pathsep.join(parts)
    lib = Path(mod.XRT_ROOT) / "lib"
    if lib.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), env.get("LD_LIBRARY_PATH", "")])
    return py, env


def slugify(value: str) -> str:
    # Dots are meaningful in size names (qwen3-0.6b, gemma-3-1b); keep them.
    return re.sub(r"[^A-Za-z0-9.]+", "-", value).strip("-").lower() or "model"


def model_label(args: argparse.Namespace, repo: str, facts: GGUFFacts | None) -> str:
    """`extra.model` for a derived spec -- the export destination name.

    The weight file's own `general.name` is the model's name; a repo slug or the
    GGUF file stem are fallbacks. Never the empty string, which is how a
    `--gguf` run (no repo) produced a spec named `-NPU2` and a spec stem
    `qwen35-npu2` that named nothing.
    """
    if args.model_name:
        return args.model_name
    if facts and facts.name:
        return slugify(facts.name) + "-NPU2"
    if repo:
        return repo.rstrip("/").split("/")[-1] + "-NPU2"
    if args.gguf:
        return Path(args.gguf).stem + "-NPU2"
    return "model-NPU2"


def display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def split_repo(repo: str, add) -> tuple[str, str]:
    """`repo:QUANT` -> (repo, quant). A URL's port is not a quant."""
    if not repo:
        return "", ""
    return add.split_quant_request(repo)


def base_models_for(repo: str, add) -> list[str]:
    """The README base_model chain: the tensors/config authority when needed."""
    if not repo:
        return []
    kind, bare = add.split_remote_repo(repo)
    if not bare:
        return []
    try:
        return list(add.readme_base_chain(bare, modelscope=(kind == "modelscope")))
    except Exception:  # noqa: BLE001 - a private or offline repo has no README
        return []


def gguf_url_for(repo: str, add, quant: str = "") -> str | None:
    """The GGUF `oflm add` would choose, including quantized subdirectories.

    Unsloth puts dynamic quants in `UD-Q4_K_XL/...`; a root-only scan misses
    them, which is how a split family arrived here without a geometry source.
    A `repo:QUANT` request picks that quant instead of the default preference.
    """
    kind, bare = add.split_remote_repo(repo)
    if kind != "huggingface" or not bare:
        return None
    try:
        tree = add.hf_file_tree(bare)
    except Exception:  # noqa: BLE001 - gated/offline repos are allowed
        return None
    names = add.gguf_file_names(tree)
    chosen, _ = add.choose_gguf_file(names, want=quant or None)
    if not chosen:
        shard = getattr(add, "gguf_shard_info", lambda _n: None)
        model_names = getattr(add, "model_gguf_names", lambda ns: ns)(names)
        singles = [n for n in model_names if not shard(n)]
        chosen = singles[0] if singles else None
    if not chosen:
        return None
    return f"https://huggingface.co/{bare}/resolve/main/{chosen}"


@dataclass
class GGUFFacts:
    """What the model's own weight file says, when no recipe can derive a spec."""
    source: str = ""
    arch: str = ""
    name: str = ""
    size_label: str = ""
    family: str = ""
    model_types: list[str] = field(default_factory=list)
    name_prefixes: list[str] = field(default_factory=list)
    kv: dict[str, Any] = field(default_factory=dict)
    tensors: list[Any] = field(default_factory=list)
    base_model: str = ""
    config: dict[str, Any] = field(default_factory=dict)

    def trimmed_kv(self) -> dict[str, Any]:
        """The metadata without the tokenizer's 200k-element arrays."""
        out: dict[str, Any] = {}
        for key, value in self.kv.items():
            if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                       "tokenizer.ggml.token_type"):
                out[key] = f"<{len(value)} entries>" if isinstance(value, (list, tuple)) else "<array>"
            elif key == "tokenizer.chat_template":
                out[key] = "<chat template>"
            elif isinstance(value, (list, tuple)) and len(value) > 64:
                out[key] = f"<{len(value)} entries: {list(value[:8])}...>"
            else:
                out[key] = value
        return out


@dataclass
class Derived:
    status: str = "error"           # ok | link | error
    path: Path | None = None
    data: dict[str, Any] = field(default_factory=dict)
    family: str = ""
    arch: str = ""
    spec_hash: str = ""
    kernel_hash: str = ""
    matched_spec: str = ""
    output: str = ""


def _hash_of(data: dict[str, Any], attr: str) -> str:
    ModelSpec, _SpecError = load_model_spec()
    try:
        return getattr(ModelSpec.from_dict(data), attr)()
    except Exception:  # noqa: BLE001 - a malformed candidate is reported below
        return ""


def _matching_spec(data: dict[str, Any], family: str) -> str:
    """The checked-in spec whose KERNELS cover this geometry, if any."""
    khash = _hash_of(data, "kernel_hash")
    if not khash or not family:
        return ""
    for path in sorted(SPECS.glob("*.json")):
        try:
            other = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if other.get("family") != family:
            continue
        try:
            if _hash_of(other, "kernel_hash") == khash:
                return path.stem
        except Exception:  # noqa: BLE001 - one bad spec must not hide the rest
            continue
    return ""


def gguf_facts(repo: str, args: argparse.Namespace, add) -> GGUFFacts | None:
    """The model's own GGUF header and tensor table.

    This is the geometry authority when no recipe can name the architecture.
    `gguf_url_for` already skips projectors and draft heads, so the file read
    here is the model's weights, not `dspark-*`'s speculative head.
    """
    source = str(Path(args.gguf).resolve()) if args.gguf else (gguf_url_for(repo, add, "") or "")
    if not source:
        return None
    try:
        inv = add.read_gguf_inventory(source, limit_mb=96)
    except Exception:  # noqa: BLE001 - offline / gated / unreadable
        return None
    if not inv:
        return None
    kv, tensors = inv
    arch = str(kv.get("general.architecture") or "")
    name = str(kv.get("general.name") or kv.get("general.basename") or "")
    facts = GGUFFacts(source=source, arch=arch, name=name,
                      size_label=str(kv.get("general.size_label") or ""),
                      kv=dict(kv), tensors=list(tensors))

    # The HF config supplies the model_type keys a GGUF does not carry. It is a
    # naming hint only: the header remains the geometry authority.
    try:
        gen = load_module("_gen_kernel_spec_facts", GEN_SPEC)
        base, text_cfg, _real = gen.spec_config_via_base_chain(repo) if repo else (None, None, None)
        if base:
            facts.base_model = base
            raw = gen.fetch_config(base)
            facts.config = dict(text_cfg or {})
            for mt in (raw.get("model_type"),
                       (raw.get("text_config") or {}).get("model_type"),
                       (raw.get("llm_config") or {}).get("model_type"),
                       (text_cfg or {}).get("model_type")):
                if isinstance(mt, str) and mt not in facts.model_types:
                    facts.model_types.append(mt)
    except Exception:  # noqa: BLE001 - no base chain / offline
        pass
    if not facts.model_types:
        facts.model_types = [arch, f"{arch}_text"] if arch else []

    for candidate in (name, str(kv.get("general.basename") or "")):
        if not candidate:
            continue
        slug = slugify(candidate)
        if not slug:
            continue
        parts = slug.split("-")
        for prefix in (slug, "-".join(parts[:2]) if len(parts) > 2 else ""):
            if prefix and prefix not in facts.name_prefixes:
                facts.name_prefixes.append(prefix)
    facts.family = (args.family or arch).strip()
    return facts


def candidate_spec(facts: GGUFFacts, family: str = "") -> dict[str, Any]:
    """A ModelSpec candidate from the GGUF's standard keys, under `family`.

    `family` is the nearest recipe chosen by `nearest_recipe()`, not a new
    family name: the candidate is built so `build-new-spec` can extend that
    recipe to this size instead of stopping at a wall.
    """
    ModelSpec, _SpecError = load_model_spec()
    try:
        out = ModelSpec.from_gguf_candidate(facts.kv, family or facts.family,
                                            facts.tensors).to_dict()
        _promote_new_gguf_fields(out, facts)
        return out
    except Exception as exc:  # noqa: BLE001 - the research brief still has the facts
        print(f"warn: could not build a candidate spec: {exc}", file=sys.stderr)
        return {}


# GGUF key suffixes whose values a ModelSpec field can carry. This is a GENERAL
# reader: it is not a family and knows no family names. When a model ships a key
# we have not seen before, adding its suffix here makes every future model of
# that shape derive correctly -- the same way `shared_expert_intermediate` and
# `dense_lead` were added when those headers first showed up.
_GGUF_FIELD_MAP = {
    "expert_shared_feed_forward_length": "shared_expert_intermediate",
    "shared_expert_feed_forward_length": "shared_expert_intermediate",
    "leading_dense_block_count": "dense_lead",
    "embedding_length_per_layer_input": "ple_dim",
    "hidden_size_per_layer_input": "ple_dim",
    "expert_shared_count": "shared_expert_count",
    "attention.shared_kv_layers": "kv_shared_layers",
    "num_kv_shared_layers": "kv_shared_layers",
    "feed_forward_length_shared": "intermediate_shared",
    "expert_feed_forward_length_shared": "intermediate_shared",
}


def _promote_new_gguf_fields(out: dict[str, Any], facts: GGUFFacts) -> None:
    """Copy newly-recognized GGUF keys into the candidate spec's readable fields.

    Values land in the spec top level when ModelSpec has the field; otherwise
    they stay under extra['derived_gguf'] so the recipe generator can use them
    without a hand-written per-family builder.
    """
    extra = out.setdefault("extra", {})
    derived = extra.setdefault("derived_gguf", {})
    arch = str(facts.kv.get("general.architecture") or "")
    ModelSpec, _ = load_model_spec()
    known_fields = {f.name for f in fields(ModelSpec)}
    for suffix, field_name in _GGUF_FIELD_MAP.items():
        for key in (f"{arch}.{suffix}", suffix):
            value = facts.kv.get(key)
            if value is None:
                continue
            if isinstance(value, list):
                # Per-layer arrays carry one value per group; record both the
                # distinct values and the count so a recipe can derive sub-specs.
                derived[field_name] = sorted({int(x) for x in value if isinstance(x, int)})
                continue
            if field_name in known_fields and out.get(field_name, 0) == 0:
                out[field_name] = int(value)
            derived[field_name] = int(value)
            break

    # A shared-expert count with no length key (MiniCPM5-MoE) runs the shared
    # expert at the routed width; without this the candidate reads as a dense
    # model and every MoE recipe refuses it for the wrong reason.
    if (derived.get("shared_expert_count") and not out.get("shared_expert_intermediate")
            and out.get("moe_intermediate")):
        out["shared_expert_intermediate"] = int(out["moe_intermediate"])
        derived["shared_expert_intermediate"] = int(out["moe_intermediate"])

    # General attention-derivation from GGUF header patterns (any arch):
    # a `value_length` equal to `key_length` means V has its own projection
    # (attn_k_eq_v False); distinct SWA/global rope bases and head dims mean
    # per-kind geometry. These are the same facts the HF builders derive.
    if not out.get("attn_k_eq_v") and facts.kv.get(f"{arch}.attention.value_length"):
        kl = facts.kv.get(f"{arch}.attention.key_length")
        out["attn_k_eq_v"] = bool(kl != facts.kv.get(f"{arch}.attention.value_length"))
    gd = facts.kv.get(f"{arch}.attention.key_length")
    hd = out.get("head_dim") or 0
    if gd and gd != hd:
        out["global_head_dim"] = int(gd)
        out["global_rotary_dim"] = 2 * int(0.25 * int(gd) // 2)
        kvs = facts.kv.get(f"{arch}.attention.head_count_kv")
        out["global_kv_heads"] = int(kvs[-1] if isinstance(kvs, list) else kvs) if kvs else out.get("num_kv_heads", 0)
    # Gemma-style attention (V norm + unit score scale) is named by the v_norm
    # payload; a header with `value_length` and an RMSNorm on V carries it.
    if out.get("attn_k_eq_v") is False and facts.kv.get(f"{arch}.attention.value_length"):
        out["v_norm"] = True
        out["attn_scale"] = 1.0

    # General layer-shape derivation from the promoted facts. Any architecture
    # that names shared KV layers gets shared layer kinds and a shared FFN
    # width derived from its per-layer feed_forward_length array -- no
    # family-specific builder needed.
    shared = derived.get("kv_shared_layers") or 0
    ffs = facts.kv.get(f"{arch}.feed_forward_length")
    types = list(out.get("layer_types") or [])
    if shared and types and 0 < shared < len(types):
        from recipes.spec import DENSE, DENSE_LOCAL, DENSE_SHARED, DENSE_LOCAL_SHARED
        first = len(types) - shared
        out["layer_types"] = [
            {DENSE: DENSE_SHARED, DENSE_LOCAL: DENSE_LOCAL_SHARED}.get(t, t)
            if i >= first else t
            for i, t in enumerate(types)]
        if isinstance(ffs, (list, tuple)) and len(ffs) == len(types):
            own = {int(x) for x in ffs[:first]}
            sh = {int(x) for x in ffs[first:]}
            if len(own) == 1:
                out["intermediate"] = own.pop()
                if len(sh) == 1:
                    iv = sh.pop()
                    if iv != out["intermediate"]:
                        out["intermediate_shared"] = iv


# Geometry fields a recipe must match for a candidate to be an easy extension.
# Ordered by how strongly each one determines a kernel layout: a wrong attention
# geometry or expert count changes the kernels, a wrong vocab only the lm_head.
_RECIPE_MATCH_FIELDS = (
    ("head_dim", 3), ("num_heads", 3), ("num_kv_heads", 3),
    ("rotary_dim", 2), ("qk_norm", 2), ("attn_gate", 2),
    ("hidden", 2), ("intermediate", 1), ("sliding_window", 1),
    ("conv_kernel", 1), ("lin_key_heads", 1), ("lin_value_heads", 1),
)


# Families whose RECIPE is a routed-expert recipe. This is a property of the
# module, not of any one spec file: a spec labelled `gemma3` that happens to
# carry num_experts=256 is a mislabelled spec, not evidence that gemma3 has an
# expert datapath. Scoring the spec's field let such a file make a dense family
# win the MoE discriminator (DeepSeek-V3.2 -> gemma3, 55 points).
_MOE_RECIPES = {"qwen36moe", "qwen35moe"}
_CONV_RECIPES = {"qwen35", "qwen35moe", "lfm2", "lfm2moe", "lfm3"}
_GATED_RECIPES = {"qwen35", "qwen35moe", "lfm2", "lfm3"}


def _structural_score(s, data) -> int:
    """Whether the family's RECIPE fits, judged by module capability.

    A model with experts belongs with an expert recipe even when the exact
    expert count is new; a gated-attention model belongs with a family whose
    design has a gate stream. These are hard discriminators worth far more
    than a coincidental head_dim match, because they decide which kernels
    exist at all. A wrong answer here sends the build into a wall instead of
    a usable extension.
    """
    family = getattr(s, "family", "") or ""
    score = 0
    moe = int(data.get("num_experts") or 0) > 0
    if moe == (family in _MOE_RECIPES):
        score += 40          # experts vs. dense is a different kernel set entirely
    gate = bool(data.get("attn_gate"))
    if gate == (family in _GATED_RECIPES):
        score += 15
    conv = int(data.get("conv_kernel") or 0) > 0
    if conv == (family in _CONV_RECIPES):
        score += 10
    swa = int(data.get("sliding_window") or 0) > 0
    if swa == (int(getattr(s, "sliding_window", 0) or 0) > 0):
        score += 3
    return score


def nearest_recipe(data: dict[str, Any], facts: GGUFFacts) -> tuple[str, list[str]]:
    """The existing recipe whose geometry is closest to this candidate.

    Returns (family, reasons). A score is a weighted count of matching spec
    fields; ties go to the family that owns the most checked-in specs at a
    similar size. If nothing scores, `dense` is the fallback: it is the broadest
    recipe and the one most spec extensions land in.

    This never claims the recipes are equivalent -- `RESEARCH.md` lists the
    fields that DID NOT match so the operator knows what the extension must
    change. It picks a STARTING POINT for the build, not a correctness verdict.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    try:
        from recipes import families as F
        from recipes.load import load_spec
    except Exception as exc:  # noqa: BLE001
        return "dense", [f"could not load the recipe registry: {exc}"]
    candidates: list[tuple[int, str]] = []
    for family in F.FAMILIES:
        files = sorted((ROOT / "open_kernels" / "recipes" / "specs").glob("*.json"))
        own = []
        for path in files:
            try:
                s = load_spec(path)
            except Exception:  # noqa: BLE001 - one bad spec must not hide the rest
                continue
            if s.family == family:
                own.append(s)
        if not own:
            continue
        def score_spec(s) -> int:
            total = _structural_score(s, data)
            for field, weight in _RECIPE_MATCH_FIELDS:
                if data.get(field) is not None and getattr(s, field, None) == data[field]:
                    total += weight
            return total
        # The best spec in a family is the evidence; a family with twenty specs
        # should not win just for having twenty.
        candidates.append((max(score_spec(s) for s in own), family))
    if not candidates:
        return "dense", ["no checked-in spec could be scored; using the broadest recipe"]
    candidates.sort(key=lambda x: -x[0])
    top = candidates[0][0]
    best = [f for score, f in candidates if score == top]
    # On a tie, prefer qwen36moe (the broadest MoE recipe) then qwen3 (the
    # broadest dense one): capability is already scored above, so this only
    # resolves equally-capable families deterministically.
    family = "qwen36moe" if "qwen36moe" in best else ("qwen3" if "qwen3" in best else best[0])
    reasons = [f"{f}: {s} geometry/shape points match"
               for s, f in candidates if s > 0][:5]
    if not reasons:
        reasons = [f"no geometry field matched any recipe; using {family} as the starting point"]
    return family, reasons


def name_only_source(kv: dict[str, Any], family: str) -> dict[str, Any] | None:
    """The spec `family`'s GGUF builder derives from this arch's metadata, or None.

    A builder reads `{general.architecture}.*` keys, so a RENAMED architecture
    derives through the family's builder unchanged: `qwen35x`'s keys are
    `qwen35`'s with a different prefix, and `_qwen35_gguf` reads them as-is. When
    it succeeds the arch is a name-only difference from `family`, and this is the
    REAL spec -- the generic candidate (`from_gguf_candidate`) would drop the
    linear/conv/expert geometry the builder knows. Returns None when no builder of
    the family reads the arch (a genuinely different architecture).

    This is the generalisation the nearest-recipe path was missing: qwen4exp,
    qwen3-next and a stream of renames are "almost identical" and should register
    an alias instead of falling into `from_gguf_candidate` and a wall.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import spec as S
    builders = dict.fromkeys(S.GGUF_FAMILIES[a] for a in S.gguf_architectures(family))
    for builder in builders:
        try:
            return builder(kv).to_dict()
        except Exception:  # noqa: BLE001 - a builder for another arch refuses this one
            continue
    return None


def alias_kind(name: str) -> str:
    """Whether `name` is a model_type or an arch, per the spec.py tables.

    A brand-new name defaults to `arch`: the GGUF architecture is the primary
    routing key, and a model_type only matters when a config carries it.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import spec as S
    if name in S.HF_FAMILIES:
        return "model_type"
    if name in S.GGUF_FAMILIES:
        return "arch"
    return "arch"


def resolve_source_family(source: str) -> str | None:
    """The spec.py recipe family a `--source` names, from any of its namespaces.

    `--source` may be the recipe family (`qwen36moe`), an arch (`qwen35moe`), a
    model_type (`qwen3_5_moe`) or the runtime family (`qwen3.6-moe`). All four
    resolve to the same recipe, so accept any and return the spec.py name
    `register()` validates against.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import families as F
    from recipes import spec as S
    if source in F.FAMILIES:
        return source
    for arch, builder in S.GGUF_FAMILIES.items():
        if arch == source:
            return S._FAMILY_OF.get(builder)
    for mt, builder in S.HF_FAMILIES.items():
        if mt == source:
            return S._FAMILY_OF.get(builder)
    add = load_oflm_add()
    for arch, runtime in add.GGUF_ARCH_FAMILIES.items():
        if runtime == source and arch in S.GGUF_FAMILIES:
            return S._FAMILY_OF.get(S.GGUF_FAMILIES[arch])
    for mt, runtime in add.CONFIG_MODEL_FAMILIES.items():
        if runtime == source and mt in S.HF_FAMILIES:
            return S._FAMILY_OF.get(S.HF_FAMILIES[mt])
    return None


def register_explicit_alias(source: str, targets: list[str], dry: bool) -> dict[str, Any]:
    """Register `--target` names as name-only aliases of `--source`.

    The explicit half of the name-only difference: the auto-detection reads the
    repo's arch; this registers names the dev names outright (a model_type that
    spec.py knows but the runtime tables missed, e.g. `qwen3_5_moe`).
    """
    family = resolve_source_family(source)
    if not family:
        raise StageError(f"--source {source!r} is not a known family, arch or model_type")
    model_types: list[str] = []
    arches: list[str] = []
    for t in targets:
        (model_types if alias_kind(t) == "model_type" else arches).append(t)
    reg = load_register_alias()
    result = reg.register(family, model_types=model_types, arches=arches, dry=dry)
    verb = "would register" if dry else "registered"
    print(f"-- name-only difference: {verb} {', '.join(targets)} as aliases of "
          f"{family} ({result['builder']})", flush=True)
    return result


def tensor_suffixes(facts: GGUFFacts) -> list[str]:
    """Tensor-name suffixes outside every role map, i.e. what the port must explain."""
    sys.path.insert(0, str(ROOT / "open_kernels"))
    known: set[str] = {"token_embd.weight", "output_norm.weight", "output.weight"}
    try:
        from recipes import spec as spec_mod  # noqa: PLC0415
        for roles in spec_mod.ROLE_TENSORS.values():
            known.update(roles)
        known.update(spec_mod._GGUF_ROLE)       # GGUF names for the same roles
        block = spec_mod._LAYER_PREFIX          # model.layers.N.
    except Exception:  # noqa: BLE001
        block = re.compile(r"^model\.layers?\.\d+\.")
    out: set[str] = set()
    for name, _ty, _dims in facts.tensors:
        leaf = block.sub("", str(name))
        leaf = re.sub(r"^blk\.\d+\.", "", leaf)
        if not leaf.endswith((".weight", ".bias")):
            continue
        if leaf in known:
            continue
        out.add(leaf)
    return sorted(out)


_SIGNAL_TOKENS = ("activation", "softcap", "sliding_window", "loop.", "sink",
                  "conv", "rel_bias", "relative", "res_query", "clip", "rope.",
                  "expert", "shared", "bias", "situ", "gate_rank", "varying")


def architecture_signals(facts: GGUFFacts) -> list[str]:
    """Metadata keys that name arithmetic no standard ModelSpec field covers."""
    out: list[str] = []
    prefix = facts.arch + "." if facts.arch else ""
    for key, value in sorted(facts.kv.items()):
        if not (key.startswith(prefix) or key.startswith("general.")):
            continue
        # Match the key WITHOUT the architecture name: `inkling2_loop.` contains
        # "loop" itself, which would match every key of that model.
        low = (key[len(prefix):] if prefix and key.startswith(prefix) else key).lower()
        if not any(tok in low for tok in _SIGNAL_TOKENS):
            continue
        if isinstance(value, (list, tuple)) and len(value) > 16:
            value = f"<{len(value)} entries: {list(value[:6])}...>"
        out.append(f"- `{key}` = `{value}`")
    return out


_ARXIV_PATTERNS = (
    re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})"),
    re.compile(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/[0-9]{7})"),
    re.compile(r"\barxiv[:\s]+([0-9]{4}\.[0-9]{4,5})\b", re.I),
    re.compile(r"\barxiv[:\s]+([a-z\-]+/[0-9]{7})\b", re.I),
)


def _arxiv_from_text(text: str) -> str | None:
    """The most-mentioned arXiv id in `text` (ties: earliest). A repo README
    that links arXiv at all is overwhelmingly linking its own paper, so this
    needs no corroboration -- provenance for the port, never a gate."""
    best: tuple[int, int, str] | None = None
    for pat in _ARXIV_PATTERNS:
        for m in pat.finditer(text):
            cand = (sum(1 for _ in pat.finditer(text)), -m.start(), m.group(1))
            if best is None or cand[:2] > best[:2]:
                best = cand
    return f"https://arxiv.org/abs/{best[2]}" if best else None


def find_paper_link(repo: str, args: argparse.Namespace) -> dict[str, Any]:
    """Best-effort paper hunt for the --research stage: the representative
    model's own repo is the only source consulted. Returns the package's
    `research` object; `paper` is None (found_via "none") when nothing
    plausible was found -- the stage proceeds regardless."""
    out: dict[str, Any] = {"paper": None, "source_repo": repo, "found_via": "none"}

    def consider(text: str, via: str) -> bool:
        url = _arxiv_from_text(text)
        if url:
            out.update(paper=url, found_via=via)
            return True
        return False

    local = Path(repo) if repo and Path(repo).is_dir() else None
    if local is not None:
        readme = local / "README.md"
        if readme.is_file():
            try:
                if consider(readme.read_text(encoding="utf-8", errors="replace"), "readme"):
                    return out
            except OSError:
                pass
    if repo and "/" in repo and not local:
        # HF model-card frontmatter first (cardData), then the raw README.
        try:
            with urllib.request.urlopen(
                    f"https://huggingface.co/api/models/{repo}", timeout=15) as r:
                card = json.loads(r.read().decode("utf-8", errors="replace"))
            if consider(json.dumps(card.get("cardData") or {}), "model_card"):
                return out
        except Exception:  # noqa: BLE001 - offline / gated: best-effort only
            pass
        try:
            with urllib.request.urlopen(
                    f"https://huggingface.co/{repo}/raw/main/README.md", timeout=15) as r:
                if consider(r.read().decode("utf-8", errors="replace"), "readme"):
                    return out
        except Exception:  # noqa: BLE001
            pass
    return out


def research_handoff(work: Path, family_name: str, recipe_name: str,
                     research: dict[str, Any], repo: str, pkg_path: Path,
                     research_path: str) -> Path:
    """Scaffold the design-contrib dir and print the neon handoff.

    The scaffold is deliberately minimal: a HANDOFF.md naming the one thing
    only the dev/model can supply (the arithmetic), plus a copy of the nearest
    recipe as the starting point when one exists by that name. Everything
    else stays with the tool -- the resume command re-enters this same front
    door, which installs the contribution and runs the size pipeline."""
    scaffold = work / "design-contrib" / family_name
    scaffold.mkdir(parents=True, exist_ok=True)
    recipe_src = ROOT / "open_kernels" / "recipes" / f"{recipe_name}.py"
    copied = ""
    if recipe_src.is_file():
        shutil.copyfile(recipe_src, scaffold / f"{family_name}.py")
        copied = (f"a copy of the nearest recipe (`{recipe_src.name}`) as your "
                  f"starting point — edit its arithmetic; do not rename it away\n")
    paper = research.get("paper") or "(none found — proceed from the GGUF arithmetic signals)"
    (scaffold / "HANDOFF.md").write_text(
        f"# Handoff: new family `{family_name}`\n\n"
        f"- representative repo: `{repo}`\n"
        f"- paper: {paper} (found via {research.get('found_via')})\n"
        f"- nearest recipe: `{recipe_name}`\n"
        f"- family package: `{pkg_path}`\n"
        f"- build report: `{research_path}`\n\n"
        f"You supply ONLY the arithmetic {family_name} needs that "
        f"`{recipe_name}` does not explain: edit `{family_name}.py` here"
        + (f" ({copied})" if copied else " (starting from the nearest recipe)\n")
        + "and add any new designs under `designs/`.\n\n"
        f"Resume through the same front door:\n\n"
        f"    oflm dev build-new-family {repo} --design-contrib {scaffold} "
        f"--family {family_name}\n\n"
        "Everything else — spec derivation, gates, catalogue, export,\n"
        "registration — is the tool's job. Do not hand-place specs,\n"
        "catalogue entries or recipe files anywhere else.\n",
        encoding="utf-8")
    resume = (f"oflm dev build-new-family {repo} --design-contrib {scaffold} "
              f"--family {family_name}")
    bar = "═" * 64
    print(f"\n╔{bar}╗\n"
          f"  HANDOFF — new family `{family_name}` (nearest recipe `{recipe_name}`)\n"
          f"  paper: {paper}\n"
          f"  You supply ONLY the arithmetic: edit the scaffold at\n"
          f"    {scaffold}\n"
          f"  Then resume through this same front door:\n"
          f"    {resume}\n"
          f"  Spec, gates, catalogue, export and registration are the tool's.\n"
          f"╚{bar}╝\n", flush=True)
    return scaffold


def write_research(work: Path, facts: GGUFFacts, derived: Derived,
                   base: str, install_target: str, recipe: str = "",
                   recipe_reasons: list[str] | None = None,
                   built: bool = False,
                   research: dict[str, Any] | None = None) -> Path:
    """The build report: what recipe was extended, what matched, what to verify."""
    work.mkdir(parents=True, exist_ok=True)
    meta = facts.trimmed_kv()
    (work / "gguf-meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True),
                                         encoding="utf-8")
    with (work / "tensors.tsv").open("w", encoding="utf-8") as fh:
        fh.write("name\tggml_type\tshape\n")
        for tensor_name, ty, dims in facts.tensors:
            fh.write(f"{tensor_name}\t{ty}\t{'x'.join(str(d) for d in dims)}\n")
    first_block = [t for t in facts.tensors if str(t[0]).startswith(("blk.0.", "model.layers.0."))]
    globals_ = [t for t in facts.tensors if not re.search(r"(blk|layers?)\.\d+\.", str(t[0]))]
    unknown = tensor_suffixes(facts)

    refs: list[str] = []
    ref_repo = base or (install_target.split(":")[0] if install_target else "")
    if ref_repo:
        try:
            add = load_oflm_add()
            tree = add.hf_file_tree(ref_repo)
            names = [e.get("path") if isinstance(e, dict) else str(e) for e in tree]
            wanted = [n for n in names if n and (
                n.endswith("config.json") or n.endswith("README.md")
                or re.search(r"(modeling|configuration|modular|tokenization)_.*\.py$", n))]
            refs = [f"https://huggingface.co/{ref_repo}/blob/main/{n}" for n in wanted[:40]]
        except Exception:  # noqa: BLE001 - offline / gated
            pass
    if facts.arch:
        refs.append(f"https://github.com/ggml-org/llama.cpp/search?q={facts.arch}&type=code")
    if (research or {}).get("paper"):
        refs.insert(0, research["paper"])

    lines = [
        f"# Build report: {facts.arch or facts.family}",
        "",
        f"- repo: `{install_target or facts.source}`",
        f"- base / tensor authority: `{base or '(none)'}`",
        f"- weight file: `{facts.source}`",
        f"- `general.architecture`: `{facts.arch}`",
        f"- `general.name`: `{facts.name or '(none)'}`",
        f"- `general.size_label`: `{facts.size_label or '(none)'}`",
        f"- tensors: {len(facts.tensors)}; candidate spec: `{derived.path or '(not written)'}`",
        f"- nearest recipe: `{recipe or '(none)'}`",
        f"- paper: {(research or {}).get('paper') or '(none found)'}",
        f"- built: **{'yes' if built else 'no'}**",
        "",
        "## Nearest recipe",
        "",
        "The architecture has no recipe of its own, so `build-new-family` extended",
        f"the closest existing one, `{recipe or '(unknown)'}`, with a candidate spec",
        "built from the GGUF's standard keys. It did not stop at a wall: the",
        "exact command to rebuild is printed in the plan and in `PLAN.md`.",
        "",
    ]
    lines += [f"- {r}" for r in (recipe_reasons or [])] or ["- (no geometry reasons recorded)"]
    lines += [
        "",
        "The sections below record what the nearest recipe does NOT explain, so",
        "you can verify the build against the real arithmetic instead of trusting",
        "a successful export. `open-family-addition` is the reference if the",
        "differences turn out to need a real port.",
        "",
        "## What the file says",
        "",
        "```json",
        json.dumps(meta, indent=2, sort_keys=True),
        "```",
        "",
        "## Arithmetic signals",
        "",
        "These keys name behavior no standard `ModelSpec` field covers; the port",
        "has to decide where each belongs (a new spec field, a catalogue/attention",
        "switch, or a design-local constant):",
        "",
    ]
    lines += architecture_signals(facts) or ["- (none: the header is all standard keys)"]
    lines += [
        "",
        "## Tensors the role maps do not explain",
        "",
        "These are the names the port has to account for (a standard attention/FFN",
        "role is not among them):",
        "",
    ]
    lines += [f"- `{leaf}`" for leaf in unknown] or ["- (none: every tensor matches a known role)"]
    lines += [
        "",
        "### Layer 0",
        "",
        "| tensor | type | shape |",
        "|---|---|---|",
    ]
    lines += [f"| `{n}` | {ty} | {'x'.join(str(d) for d in dims)} |" for n, ty, dims in first_block]
    lines += ["", "### Global tensors", "", "| tensor | type | shape |", "|---|---|---|"]
    lines += [f"| `{n}` | {ty} | {'x'.join(str(d) for d in dims)} |" for n, ty, dims in globals_[:80]]
    lines += [
        "",
        "## Verify the extension",
        "",
        "- Run the numeric gate: `cmp_layers.py` against a llama.cpp reference dump.",
        "- Check the arithmetic signals above against the recipe's design; a missing",
        "  stage (loop passes, relative bias, convs, sinks) is where a build can",
        "  succeed yet compute the wrong thing.",
        "- If the layers need different geometries, follow Gemma 4's per-layer",
        "  sub-spec pattern in `open-family-addition`.",
        "",
        "## References",
        "",
    ]
    lines += [f"- {url}" for url in refs] or ["- (no repository file list available)"]
    lines += [
        "",
        "## Re-run / verify",
        "",
        "```sh",
        f"oflm dev build-new-family {install_target} --cli <cli> --ref-model <gguf> --install-dir <dir>",
        "```",
        "",
        "With the reference arguments the layer dumps and decode gates run here.",
        "A successful build is not a support claim: the production bar in",
        "`AGENTS.md` still applies.",
        "",
    ]
    path = work / "RESEARCH.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def derive_spec(args: argparse.Namespace, work: Path, py: str,
                env: dict[str, str], repo: str, add) -> Derived:
    candidate = work / "candidate-spec.json"
    cmd = [py, GEN_SPEC]
    if args.gguf:
        cmd += ["--gguf", str(Path(args.gguf).resolve())]
    else:
        cmd += ["--repo", repo]
    if args.model_name:
        cmd += ["--model-name", args.model_name]
    cmd += ["--out", str(candidate)]
    rc, out = run(cmd, env=env, check=False, capture=True)
    print(out.rstrip(), flush=True)
    d = Derived(output=out)
    if rc != 0 or not candidate.is_file():
        m = re.search(r"general\.architecture '([^']+)'", out) or \
            re.search(r"model_type '([^']+)'", out)
        d.arch = m.group(1) if m else ""
        return d
    try:
        d.data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        d.output += f"\n{exc}"
        return d
    d.status = "link" if "link_to" in d.data else "ok"
    d.path = candidate
    if d.status == "link":
        # gen-kernel-spec writes a tiny {"link_to": ...} instead of a full spec
        # when an existing spec already covers this kernel geometry. Read the
        # target so the report can still name the family and hashes it matched.
        link = str(d.data.get("link_to") or "")
        target = Path(link) if link.endswith(".json") else SPECS / f"{link}.json"
        if not target.is_absolute() and not target.is_file():
            target = SPECS / target
        if target.is_file():
            try:
                linked = json.loads(target.read_text(encoding="utf-8"))
                linked["link_to"] = link
                d.data = linked
            except (OSError, ValueError):
                pass
    d.family = str(d.data.get("family") or "")
    extra = d.data.get("extra") or {}
    d.arch = str(extra.get("model_type") or extra.get("general.architecture") or "")
    d.spec_hash = _hash_of(d.data, "spec_hash")
    d.kernel_hash = _hash_of(d.data, "kernel_hash")
    if d.status == "ok":
        d.matched_spec = _matching_spec(d.data, d.family)
    return d


def recipe_facts(family: str) -> tuple[bool, str]:
    if not family:
        return False, "no family was derived"
    sys.path.insert(0, str(ROOT / "open_kernels"))
    try:
        from recipes import families  # noqa: PLC0415
        families.family_module(family)
        return True, ""
    except Exception as exc:  # noqa: BLE001 - report the recipe's own refusal
        return False, str(exc)


def runtime_family_known(family: str) -> bool:
    if not family or not RUNTIME_FAMILIES.is_file():
        return False
    text = RUNTIME_FAMILIES.read_text(encoding="utf-8", errors="ignore")
    return bool(re.search(rf"[\"']{re.escape(family)}[\"']", text))


def installed_gguf_name(output: str) -> str:
    """The GGUF `oflm add --dry-run` actually chose, from its `weights` line.

    `choose_gguf_file` in this process uses a different preference order than
    the installer (which falls through quant types the NPU packers reject), so
    re-picking here can point the study at a file that cannot run. The probe's
    own decision is the authority.
    """
    m = re.search(r"^weights\s*:\s*(\S+\.gguf)\s*->", output, re.M)
    return m.group(1).strip() if m else ""


def classify_probe(output: str, rc: int) -> tuple[str, dict[str, Any]]:
    def xclbin_served(text: str) -> tuple[str, dict[str, Any]] | None:
        m = re.search(r"^xclbin source\s*:\s*(.+)$", text, re.M)
        if not m:
            return None
        value = m.group(1).strip()
        # A configured .q4nx/.npue base model is not an open-kernel set.
        if not value or value.lower().startswith("(") or value.lower().endswith(".q4nx"):
            return None
        return "served", {"kernels": value}

    try:
        mod = load_module("_probe_family_sizes_for_new_family", PROBE)
        status, info = mod.classify(output, rc)
        # The installer's chosen weight file is the geometry evidence; the
        # probe's own classifier does not carry it, so attach it here.
        info = dict(info or {})
        chosen = installed_gguf_name(output)
        if chosen:
            info["gguf"] = chosen
        # probe-family-sizes is GGUF-oriented: a safetensors repo reports its
        # serving set on `xclbin source`, with no `gguf kernels` line to parse.
        if status == "unknown":
            return xclbin_served(output) or (status, info)
        return status, info
    except Exception:  # noqa: BLE001 - the small local fallback keeps this usable
        low = output.lower()
        info: dict[str, Any] = {}
        m = re.search(r"gguf kernels\s*:\s*(.+)", output)
        if m:
            info["kernels"] = m.group(1).strip()
        chosen = installed_gguf_name(output)
        if chosen:
            info["gguf"] = chosen
        if "no open kernel set" in low or "no recipe" in low:
            return "unreadable", info
        if "gguf kernels" in low and "(would build" in low:
            return "would_build", info
        if "gguf kernels" in low and "(none" in low:
            return "no_set", info
        served = xclbin_served(output)
        if served:
            return served
        return ("served" if "gguf kernels" in low else "error"), info


def probe_install(args: argparse.Namespace, install_target: str) -> dict[str, Any]:
    oflm = os.environ.get("OFLM_EXECUTABLE") or shutil.which("oflm")
    if not oflm or not install_target:
        return {"status": "skipped", "detail": "`oflm` not found on PATH; run "
                "`oflm add <repo> --dry-run` manually", "output": ""}
    cmd = [oflm, "add", install_target, "--dry-run"]
    if args.family:
        cmd += ["--family", args.family]
    rc, out = run(cmd, check=False, capture=True)
    status, info = classify_probe(out, rc)
    detail = ""
    for line in out.splitlines():
        if any(k in line for k in ("gguf kernels", "family '", "xclbin source",
                                   "no open kernel", "would build")):
            detail = line.strip()
    print(out.rstrip(), flush=True)
    info["alternatives"] = installable_quants(out)
    info["weight_errors"] = weight_errors(out)
    return {"status": status, "detail": detail, "info": info, "output": out, "rc": rc}


def quant_token(name: str) -> str:
    """The quant request token for a GGUF path, as `repo:QUANT` would name it."""
    path = Path(str(name))
    # Unsloth dynamic quants live in a directory named for the quant.
    for part in path.parts[:-1]:
        if re.fullmatch(r"UD-Q\d.*|Q\d.*|IQ\d.*", part, re.I):
            return part.upper()
    for tok in path.stem.split("-"):
        if re.fullmatch(r"(UD-)?(Q|IQ|TQ|PTQ|PQ|MXFP)\d.*|BF16|F16|F32", tok, re.I):
            return tok.upper()
    return ""


def installable_quants(output: str) -> list[str]:
    """Alternative quant tokens the dry run did NOT refuse, for a retry.

    `oflm add --dry-run` prints a `skipped: <path> (<reason>)` line for every
    file it rejected. A quant whose every file appears only in a refused line
    is unusable; any other named quant is a candidate for `repo:QUANT`.
    """
    refused_quants: set[str] = set()
    seen_quants: set[str] = set()
    for line in output.splitlines():
        m = re.search(r"skipped\s*:\s*(\S+?\.gguf)\s*\((.+)\)", line)
        if not m:
            continue
        name, why = m.group(1), m.group(2)
        q = quant_token(name)
        if not q:
            continue
        seen_quants.add(q)
        # A shard "installed beside part 1" is not itself a quant refusal;
        # treat the quant as refused only for a reason that names the file.
        if ("part " in why and "installed beside part 1" in why):
            continue
        refused_quants.add(q)
    return sorted(seen_quants - refused_quants)


def weight_errors(output: str) -> list[str]:
    """One line per reason the dry run refused a weight file, for the report."""
    errors = []
    for line in output.splitlines():
        if "refused (" in line or "not supported by the open kernels" in line:
            errors.append(line.strip())
    return errors[:12]


def install_with_fallback(args: argparse.Namespace, oflm: str, install_target: str,
                          probe: dict[str, Any], env: dict[str, str]) -> tuple[int, str]:
    """Run `oflm add`; on failure, try each alternative quant the probe named.

    A first failure is not the end: the dry run already told us which files are
    installable, so retrying them is scriptable. Returns (rc, install_dir) --
    the install dir is the numeric-acceptance input -- never a bare `FAILED` line.
    """
    install_dir = ""

    def invoke(target: str) -> int:
        nonlocal install_dir
        cmd = [oflm, "add", target]
        if args.family:
            cmd += ["--family", args.family]
        if args.force:
            cmd += ["--force"]
        if args.verbose:
            cmd += ["--verbose"]
        print("-- install:", " ".join(cmd), flush=True)
        rc, out = run(cmd, env=env, check=False, capture=True)
        print(out.rstrip(), flush=True)
        m = re.search(r"^models dir\s*:\s*(\S+)", out, re.M)
        if m:
            install_dir = m.group(1).strip()
        return rc

    rc = invoke(install_target)
    if rc == 0:
        return 0, install_dir
    # Try the other supported quant tokens the probe listed in its
    # `skipped` lines, as `repo:QUANT` requests.
    bare = install_target.split(":")[0]
    tried = set()
    for quant in (probe.get("info") or {}).get("alternatives", []):
        if quant in tried:
            continue
        tried.add(quant)
        rc = invoke(f"{bare}:{quant}")
        if rc == 0:
            print(f"-- installed with quant {quant}", flush=True)
            return 0, install_dir
    print(f"\n-- install: no compatible GGUF in {install_target}. The probe refused every "
          f"candidate (see its `skipped` lines above); this model cannot be installed "
          f"until it is converted to a supported quant. Geometry matched, but the "
          f"weight file is not loadable.", file=sys.stderr)
    return 1, install_dir


def spec_name_for(family: str, repo: str, data: dict[str, Any]) -> str:
    """A stable spec stem: family + size, without duplicating the family name."""
    model = str((data.get("extra") or {}).get("model") or "")
    raw = model or repo.rstrip("/").split("/")[-1] or "model"
    slug = slugify(raw)
    slug = re.sub(r"-(gguf|q4nx|i1|npu2)$", "", slug)
    slug = re.sub(r"-(gguf|q4nx|i1)$", "", slug)
    fam = slugify(family.replace(".", ""))
    # "Qwen3.8-27B" slugifies to qwen3-8-27b while the family is qwen38; compare
    # compact forms so a punctuation variant still counts as "family + size".
    compact = re.sub(r"[^a-z0-9]", "", slug)
    if fam and (compact.startswith(fam) or fam.startswith(compact)):
        return slug
    return f"{fam}-{slug}" if fam else slug


def next_commands(args: argparse.Namespace, status: str, name: str,
                  install_target: str, bare_repo: str, *, family: str = "",
                  research: str = "", plan_dir: str = "") -> list[str]:
    cmds: list[str] = []
    if status == "weights_blocked":
        cmds.append("# The kernels fit this geometry, but no GGUF in the repo is loadable "
                    "by the installer. Nothing to build or install -- convert the weights "
                    "to a supported quant first.")
        cmds.append(f"# Probe detail: {install_target}")
        return cmds
    if status == "would_extend":
        cmds.append(f"# Unknown architecture: extended the nearest recipe '{family or name}'.")
        if research:
            cmds.append(f"# Build report (nearest recipe, unmatched tensors, references): {research}")
        cmds.append("# The build ran against the nearest recipe; verify the numeric gates "
                    "below before treating it as supported.")
        cmds.append("# If the arithmetic genuinely differs, follow .agents/skills/open-family-addition/SKILL.md.")
    if status in ("would_build", "would_extend"):
        cmds.append(f"oflm dev build-new-spec --spec {name}")
    if install_target:
        cmds.append(f"oflm add {install_target}")
    cmds += [
        "# Numeric acceptance (llama.cpp reference vs NPU layer dumps):",
        "cmake -S src/open_qwen36 -B build-qwen36 && cmake --build build-qwen36 --target open_qwen36_cli",
        "utilities/ref-dump/dump_ref --model <model.gguf> --ids 1,2,3 --out /tmp/ref/y",
        "OFLM_OPEN_LAYER_NAN=1 OFLM_OPEN_LAYER_DUMP=/tmp/npu build-qwen36/open_qwen36_cli "
        "--model <install> --kernels <install>/open_kernels --ids 1,2,3 --prefill-logits",
        "python utilities/quant-compare/cmp_layers.py /tmp/ref/y /tmp/npu",
        "# Then the production bar: full context, profiling, speculative decoding, oflm-test, bench.",
    ]
    return cmds


def build_plan(args: argparse.Namespace, repo: str, quant: str, bases: list[str],
               derived: Derived, probe: dict[str, Any], add,
               facts: GGUFFacts | None = None, research: str = "",
               recipe: str = "", recipe_reasons: list[str] | None = None,
               extending: bool = False, name_only: bool = False) -> dict[str, Any]:
    recipe_ok, recipe_reason = recipe_facts(derived.family)
    probe_bad = probe.get("status") in ("error", "unreadable", "not_found", "no_set")
    if (derived.status == "link" or derived.matched_spec) and not probe_bad:
        status = "served"
        reason = (f"the base already has kernels: {derived.data.get('link_to')}"
                  if derived.status == "link"
                  else f"checked-in spec {derived.matched_spec} covers this kernel geometry")
    elif (derived.status == "link" or derived.matched_spec) and probe_bad:
        # A geometry hash match says the kernels FIT, not that this weight file
        # can be loaded. The installer's own dry run refused every candidate;
        # reporting "served" here would assert an install that cannot succeed.
        status = "weights_blocked"
        errors = (probe.get("info") or {}).get("weight_errors") or []
        # Keep the reason short: the full probe log is in PLAN.md and the
        # installer's own `skipped` lines were printed above.
        short = []
        for e in errors:
            m = re.search(r"refused \(([^;]+)", e) or re.search(r": (quant [^;]+)", e)
            short.append(m.group(1).strip() if m else e[:80])
        reason = (f"geometry matches {derived.matched_spec or derived.family}, but no "
                  f"installable GGUF"
                  + (f": {'; '.join(dict.fromkeys(short))[:300]}" if short else ""))
    elif extending:
        # The architecture has no recipe of its own; the family here is the
        # nearest existing recipe we're extending, whether or not --family was
        # used to pick it.
        status = "would_extend"
        arch = derived.arch or (facts.arch if facts else "")
        why = "; ".join((recipe_reasons or [])[:2])
        named = "explicitly named" if args.family else "nearest"
        reason = (f"architecture {arch or '(unknown)'} has no recipe of its own; "
                  f"extending the {named} recipe '{recipe or derived.family}'"
                  + (f" ({why})" if why else ""))
    elif name_only:
        # A name-only difference: the arch was registered as an alias of an
        # existing family, so it resolves like that family now. It needs kernels
        # only if its size is new.
        arch = derived.arch or (facts.arch if facts else "")
        if probe["status"] == "served":
            status = "served"
            reason = (f"name-only alias of '{recipe or derived.family}' registered; "
                      f"{probe.get('detail', '')}")
        else:
            status = "would_build"
            reason = (f"name-only alias of '{recipe or derived.family}' registered "
                      f"(arch {arch}); its size still needs kernels")
    elif derived.status == "error" or not derived.family:
        # The caller builds a candidate from the GGUF under a nearest recipe before
        # this point; if it could not, say so plainly rather than call it a build.
        status = "would_extend"
        arch = derived.arch or (facts.arch if facts else "")
        reason = (f"architecture {arch or '(unknown)'} could not be derived; "
                  f"a GGUF header is needed to choose a recipe")
    elif probe["status"] in ("served",):
        status = "served"
        reason = f"oflm add --dry-run reports a serving set: {probe.get('detail', '')}"
    else:
        status = "would_build"
        reason = (f"known family '{derived.family}', no checked-in spec covers this geometry "
                  f"({probe.get('status', 'unknown')}: {probe.get('detail', '')})")

    name = args.spec_name or spec_name_for(derived.family or derived.arch,
                                          repo or "model", derived.data)
    install_target = args.gguf if (args.gguf and not repo) else (repo or args.gguf or "")
    tensor_repo = args.tensor_repo or (bases[0] if bases else "")
    if facts and not tensor_repo:
        tensor_repo = facts.base_model
    gguf_url = gguf_url_for(repo, add, quant) if repo and not args.gguf else ""
    # The installer's own choice wins: it falls through quant types the NPU
    # packers reject, which our local `choose_gguf_file` call does not model.
    probed = (probe.get("info") or {}).get("gguf") or ""
    if probed and repo:
        bare = add.split_remote_repo(repo)[1] or repo
        gguf_url = f"https://huggingface.co/{bare}/resolve/main/{probed}"
    plan: dict[str, Any] = {
        "repo": repo,
        "repo_argument": install_target,
        "quant": quant,
        "local_gguf": str(Path(args.gguf).resolve()) if args.gguf else "",
        "gguf_url": gguf_url,
        "base_models": bases,
        "tensor_repo": tensor_repo,
        "tensor_repo_reason": ("--tensor-repo override" if args.tensor_repo else
                               "README base_model (tensors/config authority)" if bases else
                               "the GGUF is the geometry authority; no tensors repo needed"
                               if args.gguf else "no base_model chain found"),
        "status": status,
        "reason": reason,
        "spec_name": name,
        "derived": {
            "status": derived.status,
            "family": derived.family,
            "architecture": derived.arch,
            "spec_hash": derived.spec_hash,
            "kernel_hash": derived.kernel_hash,
            "matched_spec": derived.matched_spec,
            "candidate": str(derived.path) if derived.path else "",
        },
        "recipe": {"supported": recipe_ok, "reason": recipe_reason,
                   "nearest": recipe, "reasons": recipe_reasons or []},
        "research": research,
        "runtime_family_known": runtime_family_known(derived.family),
        "probe": {k: v for k, v in probe.items() if k != "output"},
        "next_commands": next_commands(args, status, name, install_target, repo,
                                       family=derived.family, research=research),
    }
    return plan


def print_report(plan: dict[str, Any]) -> None:
    print("\n== build-new-family ==")
    print(f"  repo:        {plan['repo_argument'] or '(none)'}")
    if plan["quant"]:
        print(f"  quant:       {plan['quant']}")
    print(f"  base model:  {plan['tensor_repo'] or '(not needed / not found)'} "
          f"({plan['tensor_repo_reason']})")
    if plan["gguf_url"]:
        print(f"  gguf:        {plan['gguf_url']}")
    d = plan["derived"]
    print(f"  family:      {d['family'] or plan['derived']['architecture'] or '(unknown)'}")
    print(f"  arch:        {d['architecture'] or '(unknown)'}")
    if d["spec_hash"]:
        print(f"  spec hash:   {d['spec_hash']}")
    if d["matched_spec"]:
        print(f"  matched:     {d['matched_spec']}")
    print(f"  probe:       {plan['probe'].get('status', 'skipped')} "
          f"{plan['probe'].get('detail', '')}")
    print(f"  status:      {plan['status']}")
    print(f"  reason:      {plan['reason']}")
    print("\nnext steps:")
    for cmd in plan["next_commands"]:
        print(f"  {cmd}")


def persist_plan(plan: dict[str, Any], args: argparse.Namespace, work: Path,
                 derived: Derived) -> None:
    """Write the authoring record under the work dir (a temp dir in --dry-run)."""
    work.mkdir(parents=True, exist_ok=True)
    plan_path = work / "build-new-family.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    candidate_out = work / "candidate-spec.json"
    if (derived.path and derived.path.is_file()
            and derived.path.resolve() != candidate_out.resolve()):
        shutil.copyfile(derived.path, candidate_out)
    if derived.output.strip():
        (work / "derivation.log").write_text(derived.output, encoding="utf-8")
    if plan["probe"].get("output"):
        (work / "oflm-add-dry-run.log").write_text(plan["probe"]["output"], encoding="utf-8")
    lines = ["# Onboarding plan", "", f"- repo: `{plan['repo_argument']}`",
             f"- status: **{plan['status']}**", f"- reason: {plan['reason']}",
             f"- base/tensor repo: `{plan['tensor_repo'] or 'none'}`",
             f"- nearest recipe: `{plan['recipe'].get('nearest') or 'n/a'}`", ""]
    if plan.get("research"):
        lines += [f"Architecture study: `{plan['research']}`", ""]
    lines += ["## Commands", "", "```sh"]
    lines += plan["next_commands"]
    lines += ["```", ""]
    (work / "PLAN.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nplan: {plan_path}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"json: {out}")


def promote_spec(derived: Derived, name: str, force: bool) -> Path:
    if not derived.path or not derived.path.is_file():
        raise StageError("no derived spec to promote")
    dest = SPECS / f"{name}.json"
    incoming = json.loads(derived.path.read_text(encoding="utf-8"))
    if dest.is_file():
        try:
            existing = json.loads(dest.read_text(encoding="utf-8"))
        except ValueError:
            existing = None
        if existing == incoming:
            return dest
        if not force:
            raise StageError(f"{display(dest)} already exists with different "
                             "geometry; pass --force to replace it")
    shutil.copyfile(derived.path, dest)
    return dest


def find_exported_set(add, derived: Derived) -> tuple[str, str, list[str]]:
    ModelSpec, _ = load_model_spec()
    try:
        spec = ModelSpec.from_dict(derived.data)
    except Exception:  # noqa: BLE001 - the build already reported its own failure
        return "", "", []
    kdir, name, notes = add.scan_kernel_sets(spec, [add.tree_xclbins()], need_gguf=True)
    return (str(kdir) if kdir else ""), (name or ""), notes


def ensure_ref_dump() -> Path | None:
    if REF_DUMP.is_file():
        return REF_DUMP
    if not REF_BUILD.is_file():
        return None
    run(["bash", REF_BUILD], cwd=REF_BUILD.parent, check=False, capture=True)
    return REF_DUMP if REF_DUMP.is_file() else None


def ensure_cli(env: dict[str, str]) -> Path | None:
    """Build (or find) open_qwen36_cli, the NPU layer-dump tool.

    The numeric acceptance compares this against a llama.cpp reference dump; it
    is the same binary the `next steps` used to print a cmake recipe for. Built
    once, then reused -- the exact thing "if you can tell someone to do it, you
    can script it" is about.
    """
    cli = ROOT / "build-qwen36" / "open_qwen36_cli"
    if cli.is_file():
        return cli
    src = ROOT / "src" / "open_qwen36"
    if not (src / "CMakeLists.txt").is_file():
        return None
    run(["cmake", "-S", str(src), "-B", str(cli.parent), "-DCMAKE_BUILD_TYPE=Release"],
        env=env, check=False, capture=True)
    run(["cmake", "--build", str(cli.parent), "--target", "open_qwen36_cli"],
        env=env, check=False, capture=True)
    return cli if cli.is_file() else None


def catalogue_writes(op: str, kw: dict[str, Any]) -> list[list[str]]:
    """The catalogue-add-point argv tails that register one blocked point.

    Pure mapping over the live catalogue: a values() param outside its set
    becomes a --param write; a valid combination tuple not yet listed becomes
    a --point write (with the combination's index); rule-based params
    (multiple_of / any_positive) are never written. Already-validated points
    produce no writes, so re-running after a partial registration is safe.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes.catalogue import CATALOGUE  # noqa: PLC0415
    tpl = CATALOGUE.get(op)
    if tpl is None:
        return []
    writes: list[list[str]] = []
    grouped = {k for c in tpl.combos for k in c.keys}
    for k, v in kw.items():
        if k in grouped:
            continue
        p = tpl.params.get(k)
        if p is None or p.values is None or v in p.values:
            continue
        writes.append(["--op", op, "--param", k, "--value", repr(v)])
    for i, c in enumerate(tpl.combos):
        if any(k not in kw and k not in c.defaults for k in c.keys):
            continue
        point = c.value(kw)
        if point not in c.points:
            writes.append(["--op", op, "--combo", str(i), "--point",
                           ", ".join(repr(v) for v in point)])
    return writes


def register_blocked_points(spec_name: str, note: str) -> int:
    """Register every point build-new-spec deferred, after whole-layer proof.

    build-new-spec builds with OPEN_KERNELS_UNVALIDATED=1 and records the
    points it could not gate per-geometry in build/attn-gate/<spec>/
    blocked-points.json. A cmp_layers PASS is stronger evidence than any
    single-op fixture, so reaching this function means those points are
    validated by the whole-layer run: write them into the catalogue exactly
    as op-gate would have. Returns how many writes landed.
    """
    if not spec_name:
        return 0
    blocked_path = ROOT / "build" / "attn-gate" / spec_name / "blocked-points.json"
    if not blocked_path.is_file():
        return 0
    try:
        blocked = json.loads(blocked_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    landed = 0
    for entry in blocked:
        op = str(entry.get("op") or "")
        kw = entry.get("kw") or {}
        if op == "op-gate" or not isinstance(kw, dict):
            continue
        for tail in catalogue_writes(op, kw):
            print(f"-- catalogue: register {op} ({' '.join(tail[2:])})", flush=True)
            run([sys.executable, ADD_POINT, *tail, "--note", note])
            landed += 1
    if landed:
        print(f"-- catalogue: {landed} point(s) registered from the whole-layer gate; "
              "the next plain export needs no override", flush=True)
    return landed


def validate(args: argparse.Namespace, env: dict[str, str], derived: Derived,
             set_name: str, install_dir: str = "", py: str = "",
             spec_name: str = "") -> None:
    """Run the numeric acceptance gates, auto-deriving every path it can.

    The reference model is the installed `model.gguf` (the same file the open
    kernels stream), the CLI is built on demand, and the install dir comes from
    `oflm add`. Any of `--cli` / `--ref-model` / `--install-dir` still overrides.
    When a prerequisite is missing the gates stay un-run and the commands print
    as the remaining evidence -- never a silent skip of the numbers.

    On PASS, the points build-new-spec deferred are registered into the
    catalogue and the set is rebuilt without the unvalidated override: the
    whole-layer comparison is the validation those points were waiting for.
    """
    cli = Path(args.cli) if args.cli else ensure_cli(env)
    inst_s = args.install_dir or install_dir or ""
    inst = Path(inst_s) if inst_s else None
    ref = Path(args.ref_model) if args.ref_model else (inst / "model.gguf" if inst else None)
    dump = ensure_ref_dump()

    missing = []
    if cli is None or not cli.is_file():
        missing.append("open_qwen36_cli (--cli)")
    if dump is None:
        missing.append("dump_ref (install libllama / run " + str(REF_BUILD) + ")")
    if inst is None or not inst.is_dir():
        missing.append("the installed model (--install-dir)")
    elif ref is None or not ref.is_file():
        missing.append(f"a reference GGUF at {inst / 'model.gguf'} (--ref-model)")
    if missing:
        print("\nvalidation: not run -- missing " + "; ".join(missing), file=sys.stderr)
        return

    out = Path(args.work or (ROOT / "build" / "new-family")) / "numeric"
    out.mkdir(parents=True, exist_ok=True)
    ids = args.ids or "1,2,3"
    run([dump, "--model", ref, "--ids", ids, "--out", out / "ref"], env=env)
    e = dict(env, OFLM_OPEN_LAYER_NAN="1", OFLM_OPEN_LAYER_DUMP=str(out / "npu"))
    run([cli, "--model", inst, "--kernels", inst / "open_kernels",
         "--ids", ids, "--prefill-logits"], env=e)
    run([sys.executable, CMP_LAYERS, out / "ref", out / "npu"], env=env)
    if args.base_set and set_name:
        for mode in ("logits", "corr", "greedy"):
            run([sys.executable, DECODE_GATES, mode, "--cli", cli,
                 "--model", inst, "--sets", args.base_set, set_name], env=env)
    # cmp_layers passed: the whole-layer run just certified every point
    # build-new-spec deferred (no per-geometry fixture, or a probe that
    # cannot gate this family). Register them, then rebuild through the
    # validated path so the shipped set needs no override -- the same
    # REBUILD step build-new-spec runs after its own gates.
    landed = register_blocked_points(
        spec_name, f"{spec_name} (whole-layer cmp_layers PASS, build-new-family validate)")
    if landed and py and spec_name and not args.skip_build:
        print("-- rebuild through the validated path (no override)", flush=True)
        run([py, EXPORT, "--specs", spec_name, "--skip-bert", "--skip-diffusion"], env=env)


def contribution_from_ref(ref: str, family: str, work: Path) -> Path:
    """Extract a contribution from a git ref (commit/branch) into a work dir.

    A dev can point at a real PR branch without copying files by hand:
      --design-ref FETCH_HEAD --family gemma4e
    Only the family's recipe and the design files it references are extracted.
    """
    out = work / "contribution"
    out.mkdir(parents=True, exist_ok=True)
    wanted = [f"open_kernels/recipes/{family}.py"]
    # Discover design files by name from the recipe's own KERNEL_SOURCES / DESIGN.
    proc = subprocess.run(
        ["git", "show", f"{ref}:open_kernels/recipes/{family}.py"],
        cwd=str(ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise StageError(f"--design-ref {ref} has no open_kernels/recipes/{family}.py: "
                         f"{proc.stderr.strip()}")
    (out / f"{family}.py").write_text(proc.stdout, encoding="utf-8")
    # Bring the design dirs the recipe names plus the family's known design tree.
    ls = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref],
                        cwd=str(ROOT), text=True, stdout=subprocess.PIPE).stdout.splitlines()
    for path in ls:
        if not path.startswith("open_kernels/designs/"):
            continue
        rel = path[len("open_kernels/designs/"):]
        dest_local = ROOT / "open_kernels" / "designs" / rel
        # Extract any design file the contribution needs that this tree lacks:
        # new layer kinds (gx.py / dxkit.py), new attention kernels (fa_wide),
        # new fixtures (ple_ln.cc), etc. Existing files are left to this tree.
        if dest_local.exists():
            continue
        dest = out / "designs" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=str(ROOT),
                              stdout=subprocess.PIPE).stdout
        dest.write_bytes(blob)
    return out


def install_design_contribution(contrib: Path, family: str, dry: bool, force: bool) -> dict[str, Any]:
    """Install a dev-supplied design contribution for a NEW family.

    A contribution dir may carry:
      recipe.py            -> open_kernels/recipes/<family>.py
      designs/...          -> open_kernels/designs/...  (new layer-kind kernels)
      spec.py / oflm_add.py -> optional overlays for builders / install maps
    Everything else the port needs (spec derivation, family registration,
    catalogue, build, gates) is done by THIS tool, not by the contribution.

    Returns what it installed. Idempotent; refuses to overwrite an existing
    recipe unless --force, so an implemented family is never replaced by a stub.
    """
    if not contrib.is_dir():
        raise StageError(f"--design-contrib {contrib} is not a directory")
    result = {"family": family, "recipe": "", "designs": [], "overlays": []}
    # Accept the REAL layout of a contribution: a directory holding files named
    # after the family (gemma4e.py) plus design files (gx.py, dxkit.py, ...),
    # not a contrived recipe.py + designs/ tree. Look in priority order:
    recipe_src = None
    for cand in (contrib / f"{family}.py", contrib / "recipe.py",
                 contrib / "open_kernels" / "recipes" / f"{family}.py"):
        if cand.is_file():
            recipe_src = cand
            break
    if recipe_src is None:
        raise StageError(
            f"{contrib} has no recipe for family {family!r}. Pass a directory "
            f"containing {family}.py (e.g. a checkout's open_kernels/recipes/), "
            "or a git ref via --design-ref.")
    recipe_dst = ROOT / "open_kernels" / "recipes" / f"{family}.py"
    if recipe_dst.is_file() and not force:
        raise StageError(f"{display(recipe_dst)} already exists; pass --force to replace it")
    if not dry:
        recipe_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(recipe_src, recipe_dst)
    result["recipe"] = str(recipe_dst)
    # Register the family in families.py so build-new-spec can find the recipe.
    # Pure mechanical registration: the contribution supplies the arithmetic,
    # never the registry edits.
    fam_py = ROOT / "open_kernels" / "recipes" / "families.py"
    wired = False
    if fam_py.is_file() and f'name == "{family}"' not in fam_py.read_text(encoding="utf-8"):
        ftxt = fam_py.read_text(encoding="utf-8")
        marker = '    if name == "qwen36moe":\n'
        if marker not in ftxt:
            raise StageError("unexpected families.py dispatch shape")
        block = (f'    if name == "{family}":\n'
                 f'        from . import {family}\n'
                 f'        return {family}\n')
        ftxt = ftxt.replace(marker, block + marker, 1)
        m = re.search(r"^FAMILIES = \(([^)]*)\)$", ftxt, re.M)
        if m and f'"{family}"' not in m.group(1):
            ftxt = (ftxt[:m.start()] + "FAMILIES = (" + m.group(1).rstrip() +
                    f', "{family}")' + ftxt[m.end():])
        wired = True
        if not dry:
            fam_py.write_text(ftxt, encoding="utf-8")
    result["families_py"] = "registered" if wired else "already registered"

    # Any family whose recipe delegates to dense.py must be in DENSE_FAMILIES,
    # or dense._check() refuses it. Register mechanically from the recipe's
    # import: `from . import dense as D` / `from . import dense`.
    try:
        dtext = recipe_src.read_text(encoding="utf-8")
        if re.search(r"from \. import dense", dtext):
            dense_py = ROOT / "open_kernels" / "recipes" / "dense.py"
            dtxt = dense_py.read_text(encoding="utf-8")
            m = re.search(r"^DENSE_FAMILIES = \(([^)]*)\)$", dtxt, re.M)
            if m and f'"{family}"' not in m.group(1):
                dtxt = (dtxt[:m.start()] + "DENSE_FAMILIES = (" +
                        m.group(1).rstrip() + f', "{family}")' + dtxt[m.end():])
                if not dry:
                    dense_py.write_text(dtxt, encoding="utf-8")
                result["dense_family"] = "registered"
    except Exception:
        pass

    dsrc = contrib / "designs"
    if dsrc.is_dir():
        for p in sorted(dsrc.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(dsrc)
            dst = ROOT / "open_kernels" / "designs" / rel
            if not dry:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
            result["designs"].append(str(dst))
    for name, dst_rel in (("spec.py", "open_kernels/recipes/spec.py"),
                          ("oflm_add.py", "utilities/oflm-add/oflm_add/__init__.py")):
        src = contrib / name
        if src.is_file():
            dst = ROOT / dst_rel
            # An overlay is a whole-file replacement: only with --force.
            if not force:
                raise StageError(f"{contrib / name} replaces {dst_rel}; pass --force")
            if not dry:
                shutil.copyfile(src, dst)
            result["overlays"].append(dst_rel)
    return result


def consume_package(args: argparse.Namespace, add) -> int:
    """Finish a family from a package (the build-new-family emit output, hand-filled).

    The consume side of the family package. Two cases are consumed today:
      * a rename (base != family, empty delta): register the arch as an alias, derive the
        real spec through the base family's builder, and run build-new-spec;
      * a same-family arithmetic delta (base == family + delta.extra): derive the spec and
        merge the declared extras (the rotated basis, ...), no registration.

    The new-architecture delta (delta.keys / overrides / new_tensors -> a new spec builder +
    recipe) is the next step; the package schema already carries it.
    """
    fp = load_family_package()
    pkg = fp.load(args.package)
    if pkg.research.get("paper"):
        print(f"-- family package ({pkg.family}): paper {pkg.research['paper']} "
              f"(via {pkg.research.get('found_via')}, from {pkg.research.get('source_repo')})")
    if pkg.delta_keys() or pkg.delta_overrides() or pkg.delta_new_tensors():
        raise StageError(
            f"family package {pkg.family!r}: the key-map / override / new-tensor delta is not "
            "consumed yet (a name-only rename and a same-family `delta.extra` are)")

    reg = load_register_alias()
    if pkg.base != pkg.family:
        reg.register(pkg.base,
                     model_types=[pkg.model_type] if pkg.model_type else [],
                     arches=[pkg.architecture] if pkg.architecture else [],
                     prefixes=list(pkg.name_prefixes),
                     dry=args.dry_run)
        verb = "would register" if args.dry_run else "registered"
        print(f"-- family package ({pkg.family}): {verb} {pkg.architecture!r} as a "
              f"name-only alias of {pkg.base!r}")

    if not pkg.gguf_keys:
        print(f"   (the package carries no gguf_keys; once the alias is registered, "
              f"`oflm dev build-new-spec --repo <repo>` derives the spec)")
        return 0

    # The base builder reads the package's keys unchanged and derives the FULL spec (the
    # generic candidate drops linear/conv); it also reads any prism.hadamard.* keys, so a
    # rotated-basis model's extra is already there. delta.extra merges the package's own
    # declaration on top.
    proper = name_only_source(pkg.gguf_keys, pkg.base)
    if proper is None:
        print(f"   warn: {pkg.base}'s builder did not read the package's keys; the alias "
              f"is registered but the spec must derive from the repo's GGUF",
              file=sys.stderr)
        return 0

    extra = pkg.delta_extra()
    if extra:
        proper.setdefault("extra", {})
        proper["extra"].update(extra)
        print(f"   delta.extra: {', '.join(sorted(extra))}")
    proper.setdefault("extra", {})["model"] = (
        pkg.geometry.get("extra", {}).get("model")
        or f"{pkg.family}-NPU2")
    name = args.spec_name or spec_name_for(pkg.base, pkg.family, proper)
    if args.dry_run:
        print(f"   would promote spec {name} (from {pkg.base}'s builder) and run "
              f"build-new-spec")
        return 0

    # Promote the spec and run the size pipeline, exactly as the name-only path in main.
    p = Path(args.work or (ROOT / "build" / "new-family")) / "candidate-spec.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(proper, indent=2), encoding="utf-8")
    derived = Derived(status="ok", path=p, data=proper, family=pkg.base,
                      arch=pkg.architecture, output="")
    promoted = promote_spec(derived, name, args.force)
    print(f"   spec {display(promoted)} (from {pkg.base}'s builder)", flush=True)
    py, env = prepare_environment(dry_run=False)
    rc, _ = run([py, BUILD_SPEC, "--spec", name], env=env, check=False)
    if rc != 0:
        print(f"family package: build-new-spec --spec {name} failed (see above)",
              file=sys.stderr)
        return rc
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", default="", help="the HF/ModelScope repo (user/repo), "
                    "optionally user/repo:QUANT; a URL or local dir is accepted too")
    ap.add_argument("--repo", dest="repo_opt", default="", help="same as the positional repo")
    ap.add_argument("--gguf", default="", help="derive from a local GGUF (gated/private repos)")
    ap.add_argument("--package", default="",
                    help="finish a family from a package (a <family>.json manifest, the "
                         "build-new-family emit output, hand-filled): register the alias / "
                         "install the recipe + designs, derive the spec and build")
    ap.add_argument("--design-contrib", default="",
                    help="a local dir with a dev-supplied new-family design contribution "
                         "(<family>.py, designs/...). This tool does all other port steps")
    ap.add_argument("--design-ref", default="",
                    help="a git ref (commit/branch) holding the contribution, e.g. "
                         "FETCH_HEAD from the PR fork; extracted into the work dir")
    ap.add_argument("--research", action="store_true",
                    help="producer stage for a genuinely new family: on the would_extend "
                         "path, heuristically find the representative repo's paper link, "
                         "record it in the package's research frontmatter + RESEARCH.md, "
                         "scaffold a design-contrib dir from the nearest recipe, print "
                         "the handoff, and stop. Resume by re-running this command with "
                         "--design-contrib <scaffold>. No-op (with a note) when no new "
                         "family is needed")
    ap.add_argument("--family", default="", help="the recipe to build against. For an unknown "
                    "architecture this overrides the nearest recipe chosen by geometry; also "
                    "the conservative oflm add hint")
    ap.add_argument("--family-name", default="",
                    help="the NEW family's name for the emitted package "
                         "(default: slugify(general.architecture)). Distinct from --family, "
                         "which names the base recipe to delegate to")
    ap.add_argument("--source", default="",
                    help="the EXISTING family this architecture is a name-only alias of. "
                         "Registers the arch/model_type as an alias of it (the mechanical "
                         "rename case) and derives the spec through its real builder. "
                         "Auto-detected when the nearest recipe's builder reads the arch's "
                         "keys unchanged; this overrides that choice")
    ap.add_argument("--target", action="append", default=[],
                    help="a name to register as a name-only alias of --source (repeatable; "
                         "arch vs model_type is auto-detected). e.g. "
                         "--source qwen36moe --target qwen3_5_moe")
    ap.add_argument("--tensor-repo", default="", help="tensors/config repo override "
                    "(default: the repo's README base_model chain)")
    ap.add_argument("--spec-name", default="", help="the spec stem (default: family + size)")
    ap.add_argument("--model-name", default="", help="extra.model for the derived spec")
    ap.add_argument("--dry-run", action="store_true", help="derive and classify without "
                    "touching the repo; print the exact commands")
    ap.add_argument("--skip-build", action="store_true", help="do not run build-new-spec")
    ap.add_argument("--skip-install", action="store_true", help="do not run oflm add")
    ap.add_argument("--skip-validate", action="store_true", help="do not run numeric gates")
    ap.add_argument("--force", action="store_true", help="replace a different spec of the same name")
    ap.add_argument("--verbose", action="store_true", help="pass --verbose to oflm add")
    ap.add_argument("--work", default="", help="artifact directory (default: build/new-family/<repo>)")
    ap.add_argument("--json", default="", help="also write the plan as JSON to this path")
    ap.add_argument("--cli", default="", help="open_qwen36_cli for numeric validation")
    ap.add_argument("--ref-model", default="", help="llama.cpp-readable GGUF for the reference dump")
    ap.add_argument("--install-dir", default="", help="installed model dir for numeric validation")
    ap.add_argument("--ids", default="1,2,3", help="token ids for numeric validation")
    ap.add_argument("--base-set", default="", help="baseline kernel set for decode-gates")
    args = ap.parse_args()

    # A design contribution is installed FIRST: derivation and the nearest-recipe
    # check need the new family's recipe to exist. The contribution supplies only
    # kernel arithmetic; registration, spec placement and gates stay in this tool.
    if args.design_ref:
        if not args.family:
            ap.error("--design-ref requires --family <name>")
        work_root = Path(args.work) if args.work else ROOT / "build" / "new-family" / "contrib"
        contrib_path = contribution_from_ref(args.design_ref, args.family, work_root)
        print(f"-- design contribution: extracted from {args.design_ref} into {contrib_path}")
        args.design_contrib = str(contrib_path)
    if args.design_contrib:
        contrib_family = args.family or Path(args.design_contrib).name
        installed = install_design_contribution(
            Path(args.design_contrib), contrib_family, args.dry_run, args.force)
        verb = "would install" if args.dry_run else "installed"
        print(f"-- design contribution: {verb} for family {contrib_family!r} "
              f"from {args.design_contrib}")
        print(f"   recipe: {installed['recipe']} ({len(installed['designs'])} design files)")
        if not args.family:
            args.family = contrib_family

    repo = args.repo_opt or args.repo
    add = load_oflm_add()
    if args.package:
        # The family-package consumer: finish a family from a manifest (the emit
        # output, hand-filled). A separate mode -- it takes a package, not a repo.
        if repo or args.gguf:
            ap.error("--package cannot be combined with a repo or --gguf")
        return consume_package(args, add)
    if args.target:
        # The explicit name-only difference: register the named aliases up front.
        # With a repo this also makes the re-derive below resolve the new names;
        # without one it is a pure registration and the command is done.
        if not args.source:
            ap.error("--target requires --source <existing-family>")
        register_explicit_alias(args.source, args.target, dry=args.dry_run)
    if not repo and not args.gguf:
        if args.target:
            return 0
        ap.error("provide a repo (user/repo) or --gguf <file>")
    repo, quant = split_repo(repo, add)
    bases = base_models_for(repo, add)
    install_target = args.gguf if (args.gguf and not repo) else (args.repo_opt or args.repo or args.gguf)

    slug = slugify(args.repo_opt or args.repo or args.gguf or "model")[:64]
    if args.dry_run:
        tmp = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="oflm-new-family-"))
        tmp.mkdir(parents=True, exist_ok=True)
    else:
        tmp = Path(args.work) if args.work else ROOT / "build" / "new-family" / slug
        tmp.mkdir(parents=True, exist_ok=True)
    py, env = prepare_environment(args.dry_run)

    print("-- spec: geometry comes from the weights (GGUF first)", flush=True)
    derived = derive_spec(args, tmp, py, env, repo, add)

    facts: GGUFFacts | None = None
    research = ""
    recipe_name = ""
    recipe_reasons: list[str] = []
    name_only = False
    recipe_ok, _recipe_reason = recipe_facts(derived.family)
    needs_family = (not recipe_ok) or (derived.status == "error" and not derived.family)
    if args.research and not needs_family:
        print("-- research: not needed (a recipe already owns this architecture); "
              "continuing on the normal path", flush=True)
    if needs_family:
        # No recipe owns this architecture. Read the model's own weights, pick
        # the nearest existing recipe, build a candidate spec against it and go
        # straight into the normal BUILD/INSTALL path. No reservation, no wall.
        print("-- family: no recipe owns this architecture; reading the weight file's facts",
              flush=True)
        facts = gguf_facts(repo, args, add)
        if facts is None:
            print("   no GGUF header was readable; the derivation above is all the evidence there is",
                  file=sys.stderr)
        elif not facts.family:
            print("   the weight file did not name an architecture; pass --family to choose a recipe",
                  file=sys.stderr)
        else:
            if not derived.arch:
                derived.arch = facts.arch
            # Build the geometry first (under a placeholder family), then score
            # the recipes against it. The failed derive_spec left no data.
            data = candidate_spec(facts, args.family or facts.family or "dense")
            recipe_name, recipe_reasons = (
                (args.family, [f"--family {args.family} chosen explicitly"])
                if args.family else nearest_recipe(data or {}, facts))
            # A name-only difference: the nearest recipe's builder reads this
            # arch's keys unchanged (a rename -- qwen35x for qwen35). Register the
            # arch as an alias and derive the REAL spec through that builder
            # instead of the incomplete `from_gguf_candidate` candidate.
            proper = name_only_source(facts.kv, args.source or recipe_name)
            if proper is not None:
                reg = load_register_alias()
                model_types = [m for m in facts.model_types
                               if m not in (facts.arch, f"{facts.arch}_text")]
                print(f"   name-only difference: {facts.arch} is {recipe_name}'s "
                      f"geometry under a new name; registering the alias", flush=True)
                try:
                    reg.register(args.source or recipe_name,
                                 model_types=model_types,
                                 arches=[facts.arch] if facts.arch else [],
                                 prefixes=list(facts.name_prefixes),
                                 dry=args.dry_run)
                except SystemExit as exc:
                    # The family has no HF builder (e.g. a NOT_IMPLEMENTED one):
                    # fall back to the candidate + research path rather than die.
                    print(f"   alias registration failed: {exc}; "
                          f"falling back to the nearest-recipe study", file=sys.stderr)
                    proper = None
            if proper is not None:
                # The registered alias now names the real spec; the candidate, the
                # research brief and the package are all for a genuinely NEW
                # family, not this rename.
                name_only = True
                proper.setdefault("extra", {})["model"] = model_label(args, repo, facts)
                p = tmp / "candidate-spec.json"
                p.write_text(json.dumps(proper, indent=2), encoding="utf-8")
                derived = Derived(status="ok", path=p, data=proper,
                                  family=recipe_name, arch=facts.arch,
                                  output=derived.output)
                print(f"   spec {display(p)} (from {recipe_name}'s builder)",
                      flush=True)
            else:
                if data:
                    data["family"] = recipe_name
                    data.setdefault("extra", {})["nearest_recipe"] = recipe_name
                    data.setdefault("extra", {})["model"] = model_label(args, repo, facts)
                    p = tmp / "candidate-spec.json"
                    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
                    derived = Derived(status="ok", path=p, data=data,
                                      family=recipe_name, arch=facts.arch,
                                      output=derived.output)
                    print(f"   nearest recipe {recipe_name!r}: "
                          f"{'; '.join(recipe_reasons[:2]) or 'no geometry reason'}",
                          flush=True)
                    print(f"   candidate spec {display(p)} (from the GGUF's standard keys)",
                          flush=True)
                base = facts.base_model or (bases[0] if bases else "")
                research_info = find_paper_link(repo, args) if args.research else {}
                if args.research:
                    print(f"   research: paper {research_info.get('paper') or '(none found)'} "
                          f"(via {research_info.get('found_via')})", flush=True)
                research = str(write_research(tmp, facts, derived, base, install_target,
                                              recipe=recipe_name,
                                              recipe_reasons=recipe_reasons,
                                              built=not args.dry_run,
                                              research=research_info or None))
                print(f"   build report {display(Path(research))}", flush=True)
                family_name = (args.family_name
                               or slugify(facts.arch or derived.arch or "model"))
                if family_name and family_name != recipe_name:
                    pkg = load_family_package()
                    # The HF config model_type, not the arch fallback gguf_facts()
                    # invents when no config exists.
                    model_type = ""
                    if facts.model_types:
                        head = facts.model_types[0]
                        if head not in (facts.arch, f"{facts.arch}_text"):
                            model_type = head
                    manifest = pkg.from_parts(
                        family=family_name,
                        architecture=facts.arch or derived.arch or "",
                        base=recipe_name,
                        geometry=derived.data or {},
                        gguf_keys=facts.trimmed_kv(),
                        tensors=facts.tensors,
                        base_reasons=recipe_reasons,
                        model_type=model_type,
                        name_prefixes=list(facts.name_prefixes),
                        research=research_info or None)
                    pkg_path = pkg.save(manifest, tmp / f"{family_name}.json")
                    print(f"   family package {display(pkg_path)} "
                          f"(the contribution artifact; fill `delta` for any arithmetic "
                          f"the base recipe does not explain)", flush=True)
                    if args.research:
                        # The handoff: scaffold + neon banner, then STOP. The dev/model
                        # supplies only the arithmetic; the resume invocation re-enters
                        # this same front door with --design-contrib and the tool does
                        # SPEC -> BUILD -> GATE -> CATALOGUE -> REBUILD -> REGISTER.
                        research_handoff(tmp, family_name, recipe_name,
                                         research_info, repo, pkg_path, research)
                        return 0
        if name_only and not args.dry_run:
            print("-- probe: what oflm add would do (the alias now resolves)", flush=True)
            probe = probe_install(args, install_target)
        elif name_only:
            probe = {"status": "skipped",
                     "detail": f"dry-run: {facts.arch} -> {recipe_name} would be registered; "
                               f"oflm add then resolves it"}
        else:
            probe = {"status": "skipped",
                     "detail": "not run: the architecture has no recipe; extending the nearest one"}
    else:
        print("-- probe: what oflm add would do", flush=True)
        probe = probe_install(args, install_target)

    plan = build_plan(args, repo, quant, bases, derived, probe, add,
                      facts=facts, research=research, recipe=recipe_name,
                      recipe_reasons=recipe_reasons,
                      extending=bool(facts) and not name_only,
                      name_only=name_only)
    print_report(plan)
    persist_plan(plan, args, tmp, derived)

    if args.dry_run:
        print("\n-- dry-run: no spec, kernel set or settings were changed")
        return 0
    if plan["status"] == "would_extend":
        print("\nunknown architecture: building against the nearest recipe. Verify the "
              "numeric gates before treating this as supported; if the arithmetic "
              "genuinely differs, follow .agents/skills/open-family-addition/SKILL.md",
              file=sys.stderr)
    set_name = ""
    if plan["status"] == "served":
        print("\nalready served: no new kernels to build; install with oflm add to link them.")
    else:
        if args.skip_build:
            print("\n-- skip-build: the spec was not promoted")
        else:
            name = plan["spec_name"]
            print(f"-- build: promote {name} and run build-new-spec.py", flush=True)
            promoted = promote_spec(derived, name, args.force)
            print(f"   spec {display(promoted)}", flush=True)
            rc, _ = run([py, BUILD_SPEC, "--spec", name], env=env, check=False)
            if rc != 0:
                # The recipe cannot build this shape: build-new-spec parked the
                # spec in recipes/candidates/ with the reason. That is evidence,
                # not a failed contribution -- report it and stop before an
                # install that would have no kernels to link.
                parked = ROOT / "open_kernels" / "recipes" / "candidates" / f"{name}.json"
                print(f"\n-- build wall: the recipe cannot build this shape. "
                      f"The spec was parked at {display(parked)}; "
                      f"see .agents/skills/open-family-addition/SKILL.md to extend the recipe.",
                      file=sys.stderr)
                return 0
            kdir, set_name, notes = find_exported_set(add, derived)
            if kdir:
                print(f"   kernel set: {set_name} ({kdir})", flush=True)
            for note in notes:
                print(f"   note: {note}", file=sys.stderr)

    if plan["status"] == "weights_blocked":
        print("\nno installable weights: the geometry matches, but every GGUF in the repo "
              "was refused by the installer (see its `skipped` lines above). No build, "
              "install or numeric gate can proceed until the weights are converted.",
              file=sys.stderr)
        return 1
    install_dir = ""
    if not args.skip_install and install_target:
        oflm = os.environ.get("OFLM_EXECUTABLE") or shutil.which("oflm") or "oflm"
        rc, install_dir = install_with_fallback(args, oflm, install_target, probe, env)
        if rc != 0:
            return rc
    if not args.skip_validate:
        validate(args, env, derived, set_name, install_dir=install_dir,
                 py=py, spec_name=plan["spec_name"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StageError as exc:
        print(f"build-new-family: {exc}", file=sys.stderr)
        raise SystemExit(1)
