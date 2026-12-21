"""
`oflm add <user>/<repo>` is the Template, Canonical way to install a model.

It is a first-class installer, not an optional helper for models too obscure for
a curated list. The shipped `src/model_list.json` is a set of SUGGESTIONS -- it
supplies default tags, families and sizes for the models it knows, and the tool
works just as well for a GGUF repo it has never seen. The standard input is a
Hugging Face or ModelScope repo (or its URL, or a local directory), and the
standard weights are GGUF: any repo of a supported family can be installed
directly, with no conversion step and no pre-approved model entry.

WHAT THE WEIGHT FILE SAYS IS THE AUTHORITY
    For a GGUF install the file IS the model. `spec_from_gguf_source()` reads
    its own metadata (general.architecture, widths, rope law, head layout) to
    derive the geometry; config.json -- from the repo or its README `base_model`
    chain -- is a HINT for what a GGUF does not carry (tokenizer, chat template,
    vision tower), never the source of the geometry. Reading config first made a
    translategemma GGUF look like "a different geometry" from the Gemma 3 4B set
    it matches exactly: the config omitted rope_scaling that the GGUF said was
    factor 8.0. The family likewise comes from what the model IS -- the GGUF
    architecture, config model_type, then the base chain -- with the name only a
    weak last resort (a fine-tune's name usually says nothing: Ornith-1.5-9B is
    a Qwen3.5-9B). `derive_family()` documents that precedence; the installed
    kernel set is the final fallback for a model whose own content names none.

WHEN TOKENIZER SOURCES DISAGREE, UNION CONTROL TOKENS BY NAME
    The GGUF wins on geometry, but stopping is different: when tokenizer_config,
    generation_config, config.json, special_tokens_map/added_tokens and the
    GGUF header disagree, a model can be missing a stop token and generate past
    its turn boundary (the "model bug" llama.cpp hacks around). An extra end
    token it never emits is harmless. `normalize_tokenizer_config()` therefore
    unions end-of-turn ids from every source it can reach. An id is local to a
    vocabulary (Bonsai's 248k vs its base's 150k), so only the installed
    tokenizer's own ids are used directly; ids from other files are translated
    by token STRING. Mid-stream markers like <think> are never added -- a
    reasoning model emits those, and stopping on them truncates the answer.
    The BOS id is never added either: "BOS where the EOS belongs" leaves the
    real end-of-turn token out of the engine's stop set, so the model keeps
    generating past its turn.

KERNEL SETS ARE CHOSEN BY GEOMETRY, NOT BY NAME
    `scan_kernel_sets()` asks each installed set whether it SERVES the model via
    `ModelSpec.serves()`: same kernel hash, and a head at least as wide as the
    model's (a set can carry a narrower head by zero-filling the extra rows, but
    cannot stream past rows it was not built for). This is deliberately weaker
    and one-sided than "hash identity for the whole model" -- a padded vocab is
    not a different geometry. Names and `--xclbin-from` are labels, not routes.
    When several sets serve (an installed copy, a per-model sibling, a fresh
    export in the tree), the NEWEST manifest wins so a rebuild cannot be
    shadowed by a stale copy. GGUF installs additionally require the set's
    manifest to carry the f32-scale `gguf` section; a right-geometry set without
    it is reported as such rather than silently linked. Across the system,
    user and in-tree roots the newest manifest by mtime wins.

THE GGUF ITSELF IS SELECTED AND VERIFIED HERE
    A repo may hold many quantizations, split shards, and files that are not the
    model at all: vision projectors (`mmproj-*`), speculative draft heads
    (`dspark-*`, `draft-*`, `mtp-*`) and calibration matrices. `model_gguf_names`
    filters those out before selection -- a Q8 draft head used to outrank the
    model's own Q4 weights and name the wrong architecture (`dflash`).
    `choose_gguf_candidates()` walks compatible quants in preference order and
    verifies tensor types against the header, falling through when a nominally
    good file hides a type the NPU packers reject. `repo:QUANT` pins a quant.
    Preference (`GGUF_QUANT_PREFERENCE`, `NPUE_GGUF_PREFERENCE`) is about how
    many lossy steps the weights take to the q4_1 pool the kernels stream, or,
    for NpuEmbeddings, pure source precision. Projectors are chosen separately
    by `_projectors_in()` and installed beside the model.

WHAT IS INSTALLED AND REGISTERED
    Model files are downloaded (or copied from a local dir) into the models
    root; chat template, tokenizer and config are reconciled from the GGUF and
    the base chain; the matching kernel set is linked at <model dir>/open_kernels.
    A user-level registry and a single xclbin symlink are written -- the system
    `model_list.json` and system xclbins are NEVER changed. The C++ `oflm add`
    front hand-off (src/pull/add_command.cpp) locates this script or the bundled
    package and sets OFLM_EXECUTABLE so the engine resolves links from the same
    tree. GGUF installs never convert through the deprecated q4nx builder; the
    legacy `.q4nx` container repos and the open-whisper safetensors builder are
    the remaining paths that still use it.

Aside from chat models the installer also handles llama.cpp-layout whisper GGUFs
(open whisper_gemm kernel set), gemma embeddings, and NpuEmbeddings safetensors
repos (`bge`, `nomic`, `minilm`, `gte`) whose `.npue` containers are packed on
first load and whose kernels live under a design-set symlink. Each is routed by
what the file IS, not by a name in a catalogue.

Python-3 stdlib only; no pip packages. Run through `oflm add` or directly as
`python utilities/oflm-add/oflm-add.py <repo>` (the `oflm-add.py` shim).
"""

import argparse
import copy
import hashlib
import dataclasses
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REQUIRED_FILES = ["config.json", "modelname-quant.gguf", "tokenizer.json"]
OPTIONAL_FILES = ["tokenizer_config.json", "chat_template.jinja", "mmproj-quant.gguf"]
ALL_FILES = REQUIRED_FILES + OPTIONAL_FILES


def _missing_required(target, required):
    """Required files absent from target. `-quant.gguf` entries are patterns
    (any shipped GGUF file satisfies them), everything else is a literal name."""
    out = []
    for f in required:
        if "-quant.gguf" in f:
            if not list(Path(target).glob("*.gguf")):
                out.append(f)
        elif not (Path(target) / f).is_file():
            out.append(f)
    return out

# The GGUF-direct path: a repo that carries llama.cpp-style quantized weights
# (e.g. mradermacher/*-i1-GGUF, Atomic-Germ/*-GGUF) can install one compatible
# file as model.gguf beside the tokenizer files -- no q4nx conversion needed.
# The open kernel sets ship an f32-scale build for this (see
# open_kernels/gguf_pool.py); incompatible quants are refused here, pointing
# at q4nx-build.
GGUF_FILES = ["config.json", "model.gguf", "tokenizer.json", "tokenizer_config.json"]
GGUF_OPTIONAL = ["chat_template.jinja"]
# Quant families the open kernels ingest (pools.cpp std_perm_gguf): exact
# pools for Q4_1/Q4_0/Q8_0, host requant for Q4_K/Q6_K (validated end to
# end for Q6_K on gemma3-4b). Order is install preference: exact first,
# then K-quants, Q8_0 last (~2x the bytes of the 4-bit files for little
# quality gain on the NPU path).
# Which GGUF to take when a repo offers several, for GGUF-DIRECT.
#
# The pool the kernels stream is q4_1 (recipes/spec.py QUANT_FORMATS), so the source's
# format decides how many quantisation steps the weights take on the way in:
#   * Q4_1 -- packed near-exactly (the file's fp16 d/m widen to f32/bf16). Measured on the
#     Qwen3.5-4B: the engine matched the fp64 reference at cos 0.993 per layer.
#   * Q4_0 -- re-encoded exactly (the implicit -8 becomes q4_1's min), scales widened.
#   * Q6_K / Q8_0 / Q5_K / Q4_K / IQ4_* -- DEQUANTIZED and re-quantized to q4_1, so the
#     source's error is added to q4_1's. The same 4B as Q4_K_M measured cos 0.75: still
#     coherent, but two lossy steps where one would do.
# Hence exact formats first, then the requantized ones by how precise the SOURCE is (Q6_K
# and Q8_0 requantize to something very close to a clean q4_1; IQ4 is the worst of both).
# Size is the trade: Q8_0 is twice the download of Q4_1 for no gain over it.
GGUF_QUANT_PREFERENCE = ["MXFP4", "Q4_1", "Q4_0", "Q6_K", "Q8_0", "Q5_K", "Q4_K", "IQ4",
                         # Q2_0 (llama.cpp type 42, Bonsai ternary): expanded
                         # losslessly to q4_1 at first load, so it ranks with
                         # the requantized families rather than above Q4_1.
                         "Q2_0"]
# MXFP4 sits just above Q4_1: it is GPT-OSS's native expert format, and the
# alternative -- an i1 Q4_1 file whose experts requantize to MXFP4 levels at
# load -- loses enough precision to break coherence (measured: the Q4_1 file
# rambles, the MXFP4 file answers). When a repo offers MXFP4, take it. This is
# general, not GPT-OSS's alone: any family's MXFP4 tensors (an MXFP4_MOE
# Qwen-MoE file's experts, say) dequantize exactly and requantize through the
# same pool path as a Q8_0/K-quant source, so the preference holds wherever
# the file really carries the type. (The name may lie: MXFP4_MOE on a dense
# model converts nothing and ships Q8_0 -- packing follows the file's actual
# types, and the install log says so.)
# The SAME choice for an NpuEmbeddings GGUF (bert / nomic-bert). Those packers
# dequantize every tensor to F32 and pack the checkpoint, so there is no q4_1
# pool to preserve and the source's precision is all that matters. Measured
# against the author's safetensors (cosine of the embeddings, 8 texts):
# Q8_0 0.9996, Q4_0 0.966 (MiniLM) / 0.91 (nomic, which is far more sensitive).
# So Q8_0 first -- half the bytes of F16 for the same result -- then the exact
# floats for a repo that ships no quant, then the coarser quants.
NPUE_GGUF_PREFERENCE = ["Q8_0", "F16", "BF16", "F32",
                        "Q6_K", "Q5_K", "Q4_K", "Q4_1", "Q4_0", "IQ4"]
# Whether a GGUF can be used is NOT a property of the family NAME: it is a
# property of the kernel set the install links. The recipe emits the manifest's
# f32-scale twin ("gguf" section) and the export builds its kernel set; the
# engine swaps that section in when the model ships a model.gguf. So the gate
# is the manifest itself (manifest_supports_gguf), read from the xclbins the
# install links -- one check, no list to keep in step with the recipes, and no
# name namespaces to confuse: the registry's family ("qwen3.5") and the
# recipe's ("qwen35") are different strings for the same model, and a list
# written in one of them silently refuses the other.
# Embedding GGUF (gemma-embedding) loads via the existing bf16 matmul kernels,
# not the f32-scale GGUF-direct pools; the engine reads model.gguf directly and
# dequantizes, so no open_kernels "gguf" manifest section is required.
EMBEDDING_FAMILIES = {"embed-gemma"}
# NPU-embedding models (the NpuEmbeddings engine): a HuggingFace safetensors
# checkpoint plus a pre-tiled `.npue` container packed on first load. They are
# NOT GGUF/q4nx and do not use the chat-model xclbin linking -- their kernels
# live under <xclbin_root>/xclbins/<npue_design_family>/. The authoritative file
# list and npue_design_family come from the template model_list.json entry
# (matched by name); the engine routes by the exact registered tag.
NPU_EMBED_FAMILIES = {"bge", "nomic", "minilm", "gte", "bert"}
NPU_EMBED_FILES = [
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt", "1_Pooling/config.json",
]
# Speech-to-text (the open whisper_gemm engine). Like the embedding families it
# is NOT a chat model -- no chat template, no vision projector, no chat-model
# open-kernel link -- and unlike the .npue packers it needs no design-set
# symlink: the open engine discovers its kernel set (whisper_kernels.json +
# design.json, both written by export_whisper_kernels.py) at the same
# <xclbin_root>/xclbins/<model_name>/open_kernels the chat sets use. The GGUF
# path is just the base-repo climb for config.json + tokenizer +
# generation_config.json, exactly as a text model climbs for its aux files.
WHISPER_FAMILIES = {"whisper-v3"}
WHISPER_AUX = ["config.json", "tokenizer.json", "tokenizer_config.json",
               "generation_config.json"]


def _whisper_gguf_llcpp_layout(source):
    """True when a whisper GGUF uses llama.cpp's tensor names (enc.* / dec.*), the
    layout the open engine reads straight from model.gguf. The HF-layout GGUFs
    (model.encoder.conv1.weight) are not readable by the engine, so the caller
    builds an open container from the HF base checkpoint instead."""
    inv = read_gguf_inventory(source, limit_mb=16)
    if not inv:
        return False
    _, tensors = inv
    names = [t[0] for t in tensors]
    return any(n.startswith("enc.") for n in names) and any(n.startswith("dec.") for n in names)


def _build_open_whisper(target, repo, bases, modelscope, local_dir):
    """Build the open whisper container (model.open.safetensors + weights_manifest.json)
    into `target` from the base HF checkpoint the README names."""
    candidates = list(bases) if bases else []
    if not candidates:
        candidates = ["openai/whisper-large-v3-turbo"]
    for b in candidates:
        try:
            # the bundled q4nx-build's open whisper builder; import the module
            # in-process rather than re-implementing the build
            here = Path(__file__).resolve().parents[2]
            sys.path.insert(0, str(here / "utilities" / "q4nx-build"))
            import q4nx.open_whisper as ow  # type: ignore
            ow.build_open_whisper_repo(b, str(target))
            return True
        except Exception as ex:
            log(f"[WARN] open whisper build from {b} failed: {ex}")
            continue
    raise SystemExit(
        f"{repo}: could not build the open whisper container from any base model the "
        f"README names (tried: {', '.join(candidates)}). Pass --tag with a different "
        f"base, or install a llm.cpp-style GGUF directly.")


# The quant must run to the end of the stem: 'Q4_0_4_4' is a different
# tensor layout (ik_llama matmul shuffles), not Q4_0, and matching only a
# prefix once installed exactly that as Q4_0 pools (silent garbage).
# Plain float formats (F16/BF16/F32, and the FP16/FP32 spellings repos use)
# are whole-file formats rather than named Q families, but they are explicitly
# supported sources (NPUE_GGUF_PREFERENCE) and must be selectable by name.
GGUF_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# Unsloth names its dynamic quants `UD-Q4_K_XL` (and splits big ones into
# `-00001-of-00004.gguf` parts). The quant token is no longer the last thing in
# the name, so match it before the optional shard suffix and keep the UD prefix
# for display / an explicit `:UD-Q4_K_XL` request. gguf_quant_family() strips it
# to the tensor family the packers actually ingest (Q4_K, IQ4_XS, ...).
GGUF_QUANT_RE = re.compile(
    r"(?:^|[.\-_ ])((?:UD[.\-_])?(?:MXFP[0-9]+(?:_[A-Za-z0-9]+)*|I?Q[0-9](?:_[A-Za-z0-9]+)*|F16|BF16|F32|FP16|FP32))"
    r"(?=(?:-\d{5}-of-\d{5})?\.gguf$)",
    re.IGNORECASE,
)
_FLOAT_QUANT_CANON = {"FP16": "F16", "FP32": "F32"}


def _canon_quant_token(token):
    """Fold a quant token to the canonical family spelling used in preferences."""
    if not token:
        return None
    up = token.upper()
    up = _FLOAT_QUANT_CANON.get(up, up)
    if up.startswith("UD_"):
        up = "UD-" + up[3:]
    return up


def gguf_quant_suffix(name):
    """The raw trailing quant-ish token of a GGUF file name, e.g.
    'Model-Q4_K_M.gguf' -> 'Q4_K_M', 'Model-Q4_0_4_4.gguf' -> 'Q4_0_4_4'
    (None when the stem ends in nothing quant-like)."""
    m = GGUF_QUANT_RE.search(name)
    return _canon_quant_token(m.group(1)) if m else None

def gguf_quant_family(suffix, preference=None):
    """A raw suffix folded to its tensor family, or None when unknown.
    K-subtype letters stay with their family ('Q4_K_M' -> 'Q4_K': the tensors
    inside are plain Q4_K), but anything with a digit run past the family
    ('Q4_0_4_4', 'Q4_K_L2'?) is a different layout, not a variant.

    `preference` is the accepted family list: the chat kernels' q4_1-pool law
    by default, or NPUE_GGUF_PREFERENCE for an NpuEmbeddings GGUF (which also
    accepts the plain F16/F32/BF16 files those repos ship)."""
    if not suffix:
        return None
    q = _canon_quant_token(suffix)
    # `UD-Q4_K_XL` is Unsloth's dynamic-mix name: the tensors are ordinary
    # ggml quants (Q4_K, Q5_1 on MoE downs, Q8_0, ...), so the family is the
    # part after UD. The installer verifies the real tensor types separately.
    if q and q.startswith("UD-"):
        q = q[3:]
    for fam in (preference or GGUF_QUANT_PREFERENCE):
        if q == fam:
            return fam
        if q.startswith(fam + "_") and re.fullmatch(r"[A-Z]+", q[len(fam) + 1:]):
            return fam
    return None

def gguf_quant_of(name, preference=None):
    """The quant family in a llama.cpp-style weight file name, e.g.
    unknown -- 'Q4_0_4_4' is NOT 'Q4_0').

    Float formats (F16/BF16/F32) are recognized as their own families even
    when the default chat-pool preference does not list them, because some
    install paths (e.g. NPU embeddings) accept them explicitly."""
    suffix = gguf_quant_suffix(name)
    if suffix in ("F16", "BF16", "F32"):
        return suffix
    return gguf_quant_family(suffix, preference)


def gguf_shard_info(name):
    """(1-based part, total parts, stem) for a `-NNNNN-of-NNNNN.gguf` name."""
    m = GGUF_SHARD_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), name[:m.start()]


def _canonical_shard_info(name):
    """(1-based part, total) for an INSTALLED `model.gguf-NNNNN-of-NNNNN` sibling."""
    leaf = Path(name).name
    if leaf.lower() == "model.gguf":
        return 1, None
    m = re.fullmatch(r"model\.gguf-(\d{5})-of-(\d{5})", leaf, re.IGNORECASE)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def gguf_split_count(kv, name=None):
    """`split.count` from a GGUF's metadata, falling back to its file name."""
    raw = kv.get("split.count") if isinstance(kv, dict) else None
    try:
        count = int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        count = 0
    if count > 1:
        return count
    info = gguf_shard_info(name) if name else None
    return info[1] if info else 0


def gguf_shard_names(name, available=None, count=None):
    """All remote/local names of the split set `name` belongs to, in part order.

    A single-file GGUF yields `[name]`. Missing siblings are still returned by
    their canonical spelling so the downloader reports them as absent instead of
    silently installing half a model. An installed `model.gguf` is understood too:
    its siblings are discovered from `available` (a repo tree or a directory
    listing), or from an explicit `count` read from `split.count` metadata."""
    info = gguf_shard_info(name)
    if info:
        idx, total, stem = info
        if count and count != total:
            raise ValueError(f"{name}: split.count {count} disagrees with the file name")
        out = [f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
        if 1 <= idx <= total:
            out[idx - 1] = name
        return out

    idx, named = _canonical_shard_info(name)
    if idx is None:
        return [name]
    if count is None and available:
        # A repo tree (dict/list) or a local directory listing: find the highest
        # canonical sibling so a plain `model.gguf` still knows it has parts.
        leaves = available.keys() if isinstance(available, dict) else available
        found = [m for n in leaves if (m := re.fullmatch(
            r"(?:.*/)?model\.gguf-(\d{5})-of-(\d{5})", str(n), re.IGNORECASE))]
        if found:
            counts = {int(m.group(2)) for m in found}
            if len(counts) == 1:
                count = counts.pop()
    if count is None or count <= 1:
        return [name]
    if named and named != count:
        raise ValueError(f"{name}: shard name says {named} parts, metadata says {count}")

    parent = Path(name).parent
    out = ["model.gguf"] + [f"model.gguf-{i:05d}-of-{count:05d}"
                            for i in range(2, count + 1)]
    out = [(parent / n).as_posix() if str(parent) != "." else n for n in out]
    if idx > 1:
        out[idx - 1] = name
    return out


def gguf_install_pairs(name, available=None, count=None):
    """[(remote-or-local name, installed name)] for the selected GGUF set.

    Part 1 becomes `model.gguf`, which is what the engine opens; the rest keep
    numbered sibling names beside it (`model.gguf-00002-of-00004`) so
    GgufFile can map them as one logical tensor table."""
    shards = gguf_shard_names(name, available, count)
    if len(shards) == 1:
        return [(name, "model.gguf")]
    total = len(shards)
    return [(remote, "model.gguf" if i == 0 else f"model.gguf-{i + 1:05d}-of-{total:05d}")
            for i, remote in enumerate(shards)]


def split_quant_request(repo_arg: str):
    """`repo:QUANT` -- name the quant to take from a GGUF repo.

    "mradermacher/Qwen3.5-9B-i1-GGUF:IQ4_NL" asks for that file's quant; the
    suffix must LOOK like a quant (letters, digits, underscores) or the argument
    is a repo id or a URL as it stands -- a URL's port would otherwise be read
    as a quant request.
    """
    if ":" not in repo_arg:
        return repo_arg, None
    head, _, tail = repo_arg.rpartition(":")
    # A UD request is hyphenated (`UD-Q4_K_XL`); a bare port number is not a
    # quant, so require at least one letter in the token.
    if not head or not re.fullmatch(r"[A-Za-z0-9_]+(?:[-_][A-Za-z0-9_]+)*", tail) or not re.search(r"[A-Za-z]", tail):
        return repo_arg, None
    return head, _canon_quant_token(tail)


# A GGUF repo can carry files that are not the model's own weights: the vision
# projector (`mmproj-*.gguf`), a speculative-decoding draft head (`dspark-*`,
# `draft-*`, `mtp-*`), or a calibration matrix. They share the extension and
# sometimes a better quant than the model itself (unsloth's `dspark-...Q8_0`
# outranks its `UD-Q4_K_XL`), so without this filter the draft head was chosen
# as the model -- and its `general.architecture` (`dflash`) named the family.
AUX_GGUF_PREFIXES = ("mmproj", "dspark", "draft", "mtp", "eagle", "medusa",
                     "lookahead", "imatrix")
AUX_GGUF_DIRS = {"dspark", "draft", "mtp", "mmproj", "imatrix",
                 "mainline_support", "old_support"}


def is_auxiliary_gguf(name):
    """True for a projector / draft head / calibration GGUF, not model weights."""
    p = Path(str(name))
    if any(part.lower() in AUX_GGUF_DIRS for part in p.parts[:-1]):
        return True
    base = p.name.lower()
    if "mmproj" in base:
        return True
    return base.split("-")[0].split("_")[0].split(".")[0] in AUX_GGUF_PREFIXES


def model_gguf_names(names):
    """The `.gguf` paths that are the model's own weights (aux files removed)."""
    return [n for n in names if str(n).endswith(".gguf") and not is_auxiliary_gguf(n)]


def _gguf_candidates(names, pref):
    """(candidates, refused) from a repo's GGUF paths.

    A split set is one candidate: its first shard. The other shards are noted
    in `refused` only so `--verbose` can say they were not separate downloads;
    they are installed beside part 1, not thrown away.

    The name is a ranking hint, not a gate: a file whose name carries no quant
    the kernels prefer (or none at all) is still a candidate, ranked after the
    preferred ones, so `verify_gguf_choice` can read its header and decide by
    the tensor types it actually holds."""
    refused = {}
    cands = []
    for n in names:
        if not n.endswith(".gguf"):
            continue
        if is_auxiliary_gguf(n):
            refused[n] = ("auxiliary GGUF (vision projector / draft head / "
                          "calibration), not the model's weights")
            continue
        info = gguf_shard_info(n)
        if info and info[0] != 1:
            refused[n] = f"part {info[0]} of a {info[1]}-part GGUF; installed beside part 1"
            continue
        suffix = gguf_quant_suffix(n)
        q = gguf_quant_family(suffix, pref)
        if q in pref:
            rank = pref.index(q)
        else:
            # Unknown or absent quant: keep it as a candidate, after every
            # preferred one. The verifier reads the header to decide.
            rank = len(pref)
            q = None
        cands.append((rank, q, suffix, n))
    # A single-file export wins a tie with the same quant split across shards.
    cands.sort(key=lambda c: (c[0], 1 if gguf_shard_info(c[3]) else 0, c[2] or "", c[3]))
    return cands, refused


def _choose_from_candidates(cands, want, pref, refused):
    if not cands:
        return None, refused
    if want:
        exact = [c for c in cands if (c[2] or "").upper() == str(want).upper()]
        if exact:
            return exact[0][3], refused
        fam = gguf_quant_family(want, pref)
        same = [c for c in cands if c[1] == fam]
        if not same:
            have = ", ".join(sorted({c[2] for c in cands if c[2]})) or "none"
            for c in cands:
                refused[c[3]] = f"the repo has no {want} GGUF (it has: {have})"
            return None, refused
        return same[0][3], refused
    return cands[0][3], refused


def choose_gguf_file(names, want=None, preference=None):
    """Pick the best compatible *.gguf from a repo's file names.

    `want` names the quant the user asked for ("IQ4_NL", "UD-Q4_K_XL"): the
    files whose quant SUFFIX matches it exactly win, and the ones whose FAMILY
    matches are the fallback. Without it the preference order decides (Q4_1
    first -- the one the pool takes byte-exactly), and a file whose name has no
    preferred quant is still returned last (the header decides its real types).
    `preference` replaces that order for an NpuEmbeddings GGUF, whose packer
    dequantizes everything. Multi-part sets are candidates; part 1 stands for
    the whole set."""
    pref = preference or GGUF_QUANT_PREFERENCE
    cands, refused = _gguf_candidates(names, pref)
    chosen, refused = _choose_from_candidates(cands, want, pref, refused)
    if chosen:
        for c in cands:
            if c[3] != chosen and gguf_shard_info(c[3]):
                refused[c[3]] = ("multi-part GGUF set; a single-file export of the same "
                                 "quant was preferred")
    return chosen, refused


def choose_gguf_candidates(names, want=None, preference=None):
    """All compatible *.gguf candidates, best first, like choose_gguf_file.

    Returns (candidates, refused) -- each candidate is (pref_index, q, suffix, name).
    With an explicit `:QUANT` only the files matching it (exact, then family) are
    candidates; without one everything compatible is, so the verifier can fall
    through to the next quant when one repo's Q4_1 happens to hide a stray tensor
    type the NPU packers reject (a single Q5_0/Q6_K embedding row)."""
    pref = preference or GGUF_QUANT_PREFERENCE
    cands, refused = _gguf_candidates(names, pref)
    if not want:
        return cands, refused
    exact = [c for c in cands if (c[2] or "").upper() == str(want).upper()]
    if exact:
        return exact, refused
    fam = gguf_quant_family(want, pref)
    same = [c for c in cands if c[1] == fam]
    if same:
        return same, refused
    have = ", ".join(sorted({c[2] for c in cands if c[2]})) or "none"
    for c in cands:
        refused[c[3]] = f"the repo has no {want} GGUF (it has: {have})"
    return [], refused


def root_file_names(tree):
    """Root file names from an HF tree list or ModelScope's name-keyed dict."""
    names = tree.keys() if isinstance(tree, dict) else (e.get("path") for e in tree)
    return [n for n in names if n and "/" not in n]


def gguf_file_names(tree):
    """Every GGUF path in a repo tree, including quant subdirectories.

    Unsloth puts each dynamic quant in its own folder (`UD-Q4_K_XL/Model-
    00001-of-00004.gguf`); restricting the GGUF scan to root files made those
    repos look like an NPU2/q4nx install with no weights."""
    names = tree.keys() if isinstance(tree, dict) else (e.get("path") for e in tree)
    return [n for n in names if n and n.endswith(".gguf")]


def repo_has_q4nx(tree, cache=None):
    return "model.q4nx" in root_file_names(tree) or bool(
        cache and (cache / "model.q4nx").is_file()
    )


def manifest_supports_gguf(path):
    try:
        return "gguf" in json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def tree_xclbins():
    """The repo's own kernel sets (src/xclbins), when oflm-add runs from a
    checkout: a freshly exported set lives there, and it may be newer than the
    installed one (a rebuild adds the f32-scale twins the GGUF path needs)."""
    root = open_kernels_checkout()
    if root is None:
        return None
    repo = Path(root).parent
    for d in (repo / "src" / "xclbins", repo / "xclbins"):
        if d.is_dir():
            return d
    return None


def gguf_kernel_set(name, roots):
    """The kernel set for an template model that carries the GGUF-direct build.

    Kept for `--xclbin-from NAME`, where the user names a set explicitly. The
    automatic path does NOT use it: a set chosen by NAME was the second matching
    path, and it is what refused a model whose geometry the installed sets
    already served (translategemma: a registry name with no set of that name on
    disk). `scan_kernel_sets` is the one path -- geometry decides, and the name
    is only ever a label.
    """
    if not name:
        return None
    for root in roots:
        if not root:
            continue
        mj = Path(root) / name / "open_kernels" / "manifest.json"
        if manifest_supports_gguf(mj):
            return mj.parent
    return None


def scan_kernel_sets(spec, roots, source=None, need_gguf=False):
    """Every installed kernel set that can run this model, and why the rest cannot.

    Returns (dir, name, notes): the first set that SERVES the model (its geometry
    and at least as many head rows as the model needs), the set's directory name,
    and one line per set that was considered and refused. The notes are what the
    refusal message is built from, so the reason a model does not install is the
    reason it actually does not -- not a name lookup that missed.

    `need_gguf` is the GGUF-direct requirement: the set must carry the nested
    "gguf" manifest section, which is the f32-scale build the GGUF weight file is
    packed for. A set can have the right geometry and predate that build; the
    note says so, because "build this size's kernels" would be wrong.
    """
    ModelSpec = _model_spec_class()
    if spec is None:
        return None, None, ["this model's geometry could not be read from its file "
                            "(no recipe for its architecture, and no config.json)"]
    if ModelSpec is None:
        return None, None, ["no open-kernels checkout to compare a spec with"]
    ignore = rope_ignore(source)
    notes = []
    same_family = []                   # this family, a different geometry
    seen_names = set()                 # the user's xclbins link the system's; count once
    seen = 0
    serving = []                       # every set that serves, newest manifest first
    for root in roots:
        if not root:
            continue
        for m in sorted(Path(root).glob("*/open_kernels/manifest.json")):
            try:
                d = json.loads(m.read_text(encoding="utf-8"))
                laid = d.get("spec")
                if not laid:
                    continue
                gap = ModelSpec.from_dict(laid).serves(spec)
            except (OSError, ValueError):
                continue
            name = m.parents[1].name
            seen += 1
            if gap is None:
                if need_gguf and "gguf" not in d:
                    if name not in seen_names:
                        seen_names.add(name)
                        notes.append(f"{name} has this geometry but no GGUF-direct build "
                                     f"(its manifest has no 'gguf' section)")
                    continue
                try:
                    stamp = m.stat().st_mtime
                except OSError:
                    stamp = 0.0
                serving.append((stamp, m.parent, name))
                continue
            if gap == "a different geometry":
                # Only a set of the SAME family is worth naming: it is the one the
                # user would expect to serve this model, so "same family, different
                # size" is the useful sentence, and an alphabetical neighbour from
                # another family is noise.
                if laid.get("family") == spec.family and name not in seen_names:
                    seen_names.add(name)
                    same_family.append(name)
                continue
            if name not in seen_names:
                seen_names.add(name)
                notes.append(f"{name} has this geometry but {gap}")
    if serving:
        # Several sets can serve one geometry (a per-model sibling, the installed copy, and
        # a freshly exported one in the tree). The NEWEST manifest wins: a kernel fix lands
        # in a rebuild, and a stale installed copy must not shadow it -- which is exactly
        # what a dev tree hits after `export-kernels.py` (the old roots order let the
        # installed set win and silently ran the old pack).
        serving.sort(key=lambda s: s[0], reverse=True)
        _stamp, kdir, name = serving[0]
        return kdir, name, notes
    if same_family:
        shown = ", ".join(same_family[:3]) + (" ..." if len(same_family) > 3 else "")
        notes.insert(0, f"{shown}: this family, a different geometry")
    if not notes:
        notes.append("no installed set has this geometry"
                     if seen else "no kernel sets are installed")
    return None, None, notes


def find_compatible_set(spec, roots, source=None, need_gguf=False):
    """The installed set whose SHAPE the packers can serve this model with,
    when no set serves the exact geometry.

    Compatibility is packer law, not name law: same family, hidden size, head
    count, head dim and layer count, and a vocab at least the model's (the
    packer zero-fills head rows past the file's own, and reads the plan's rows
    from the file tensor where the file is wider). kv width, FFN width, rope
    theta and vocab differences are tolerated and ranked -- a kernel that
    fits by shape is used, deliberately: models run on neighbouring sets in
    practice (a llama2-shape file on llama3.1 kernels, a 40B on 27B kernels),
    and refusing them for a hash mismatch is stricter than the arithmetic.
    Returns (dir, name) or (None, None)."""
    ModelSpec = _model_spec_class()
    if spec is None or ModelSpec is None:
        return None, None
    cands = []
    seen = set()
    for root in roots:
        if not root:
            continue
        for m in sorted(Path(root).glob("*/open_kernels/manifest.json")):
            try:
                d = json.loads(m.read_text(encoding="utf-8"))
                laid = d.get("spec")
                if not laid:
                    continue
                ss = ModelSpec.from_dict(laid)
            except (OSError, ValueError):
                continue
            name = m.parents[1].name
            if name in seen:
                continue
            seen.add(name)
            if need_gguf and "gguf" not in d:
                continue
            if not (ss.family == spec.family and ss.hidden == spec.hidden
                    and ss.num_heads == spec.num_heads and ss.head_dim == spec.head_dim
                    and ss.num_layers == spec.num_layers and ss.vocab >= spec.vocab):
                continue
            diffs = sum((ss.num_kv_heads != spec.num_kv_heads,
                         ss.intermediate != spec.intermediate,
                         ss.moe_intermediate != spec.moe_intermediate,
                         ss.rope_theta != spec.rope_theta,
                         ss.vocab != spec.vocab))
            try:
                stamp = m.stat().st_mtime
            except OSError:
                stamp = 0.0
            cands.append((diffs, -stamp, m.parent, name))
    if not cands:
        return None, None
    cands.sort(key=lambda c: (c[0], c[1]))
    return cands[0][2], cands[0][3]


def kernel_set_refusal(model_name, family, notes, bases=(), build=None):
    """The message when no installed set can run a model -- saying which reason.

    Three cases, and they used to share one message that told the user to build
    kernels even when the kernels were on disk: a geometry nothing covers (a real
    build), a geometry a set covers but cannot carry (a wider head), and a set
    that has the geometry but predates the GGUF-direct build.

    `build` is the build-new-spec command line when this checkout can build the size
    itself -- after `build_geometry` has already tried and failed. Without one (an
    installed package: no recipes, no toolchain) the answer is that the size is ours
    to ship, not the user's to build.
    """
    head = f"{model_name}: no open kernel set can run this model (family '{family}')."
    body = "".join(f"\n  {n}" for n in notes)
    if any("could not be read from its file" in n for n in notes):
        # No recipe for the architecture: there is nothing to match, but the
        # family door exists for exactly this -- build-new-family onboards the
        # architecture (nearest recipe by geometry, capability-scored). Always
        # end a refusal with the next command; a dead end trains users to
        # give up on repos the system could have handled.
        return (f"{head}{body}\n"
                f"This family is not supported yet -- https://github.com/Atomic-Germ/OpenFlowLM-Next to submit a request or PR.\n"
                f"Onboard it mechanically with `oflm dev build-new-family {model_name}`")
    if any("no GGUF-direct build" in n for n in notes):
        return (f"{head}{body}\n"
                f"GGUF not yet implemented for this family.\n"
                + (f"Try `{build}`\n" if build else
                   f"Try `oflm dev build-new-spec --repo {model_name}`\n"))
    if any("row head" in n for n in notes):
        suggestion = build or ("oflm dev build-new-spec --repo " + model_name)
        return (f"{head}{body}\n"
                f"This family is supported, the size needs its own kernels.\n"
                f"Try `{suggestion}`")
    if build:
        return (f"{head}{body}\n"
                f"Assembling kernel failed. See errors above.\n  {build}")
    return (f"{head}{body}\n"
            f"There are no kernels for the shape yet. Build them with "
            f"`oflm dev build-new-spec --repo {model_name}`, or if this is unexpected, "
            f"file a bug report at https://github.com/Atomic-Germ/OpenFlowLM-Next")


# Families whose GGUF-direct numerics are not right yet. A model that installs, loads and
# emits fluent gibberish is worse than one that refuses, so a family lands here until its
# text is measured. Empty today: qwen3.5 came off the list when its three pack bugs were
# fixed (conv_transpose's layout, lmhead_q8's pool raster, and the per-head [q|gate] order)
# and Qwen3.5-0.8B started answering; the sets for 0.8B/2B/4B/9B/27B carry the fixed pack.
GGUF_DIRECT_UNREADY: dict[str, str] = {}


def kernel_set_name(dir_name):
    """The kernel set directory a build for this model is written to.

    The registry's convention (`Qwen3-VL-4B-Instruct-NPU2`) with the repo's container
    suffix removed, because the export takes its destination from the spec's
    `extra.model` and `oflm add` links a converted model's kernels by that directory.
    """
    n = dir_name or ""
    while True:
        stripped = re.sub(r"[-_.](gguf|q4nx|i1)$", "", n, flags=re.IGNORECASE)
        if stripped == n:
            break
        n = stripped
    if not n:
        return ""
    return n if n.lower().endswith("-npu2") else f"{n}-NPU2"


def build_geometry(spec, family, size, dir_name="", quiet=False):
    """Build the kernel set for a geometry nothing installed serves.

    The geometry is already known -- it came out of the model's own file -- so this
    is the scripted form of the advice `oflm add` used to print. The spec is written
    where `build-new-spec.py` looks for it and that script does the rest: build,
    gate against the fixtures, catalogue the validated points, rebuild through the
    validated path, register the frozen hashes.

    Returns the set's open_kernels directory, or None when this tree cannot build (an
    installed package has no recipes and no toolchain -- there the size is ours to
    ship, and `kernel_set_refusal` says so).
    """
    checkout = open_kernels_checkout()
    if checkout is None:
        return None
    root = Path(checkout).parent
    script = root / "utilities" / "build-new-spec.py"
    specs = Path(checkout) / "recipes" / "specs"
    if not script.is_file() or not specs.is_dir():
        return None
    name = f"{family.replace('.', '')}-{size}".lower() if size else family.replace(".", "")
    path = specs / f"{name}.json"
    if not path.is_file():
        import dataclasses
        # `extra.model` is the export destination (src/xclbins/<name>) and the name
        # `oflm add` links a converted model's kernels by: ours to derive from the
        # repo's own name, never something the user is asked to add.
        own = dataclasses.replace(spec, extra=dict(spec.extra, source="gguf",
                                                   model=kernel_set_name(dir_name)))
        path.write_text(own.to_json(), encoding="utf-8")
    log(f"[INFO] no installed kernel set serves this geometry; building it "
        f"({path.relative_to(root)} -- this is the build a release ships, and it "
        f"takes a while)")
    import subprocess
    rc = subprocess.run([sys.executable, str(script), "--spec", name], cwd=str(root)).returncode
    if rc != 0:
        return None
    kdir, _set, _notes = scan_kernel_sets(spec, [tree_xclbins()], need_gguf=True)
    return kdir



SYSTEM_LIST_CANDIDATES = [
    "/opt/openflowlm/share/oflm/model_list.json",
    "/usr/share/oflm/model_list.json",
    "/usr/local/share/oflm/model_list.json",
]

SYSTEM_XCLBIN_PREFIXES = [
    Path("/opt/openflowlm/share/oflm"),
    Path("/usr/share/oflm"),
    Path("/usr/local/share/oflm"),
]

# Dir-name prefix -> runtime details.family, used only when no template entry
# can be matched by name or geometry
FAMILY_ALIASES = [
    ("qwen3.5-omni", "qwen3.5-omni"),
    ("qwen3.6", "qwen3.6-moe"),
    ("qwen3.5-moe", "qwen3.6-moe"),
    ("qwen3.8", "qwen3.5"),      # Qwen3.8-Distilled-*: the Qwen3.5 engine, not Qwen3
    ("qwen3.5", "qwen3.5"),
    ("qwen3", "qwen3"),
    ("qwen2.5vl", "qwen2.5vl"),
    ("qwen2.5", "qwen2"),
    ("qwen2vl", "qwen2vl"),
    ("qwen2", "qwen2"),
    ("gemma4", "gemma4e"),
    ("gemma-4", "gemma4e"),
    ("gemma3", "gemma3"),
    ("llama3", "llama3"),
    ("llama", "llama3"),
    ("meta-llama", "llama3"),
    ("gemma-3", "gemma3"),
    ("phi-4", "phi4"),
    ("granite", "granite"),
    ("hunyuan", "hunyuan"),
    ("crow", "qwen3.5"),
    ("huihui", "qwen3.5"),
    ("qwythos", "qwen3.5"),
    ("qwopus", "qwen3.5"),
    ("darwin", "qwen3.6-moe"),
    ("deepseek-r1-0528", "deepseek-r1-0528"),
    ("deepseek-r1", "deepseek-r1"),
    ("deepseek", "deepseek-r1"),
    ("nanbeige4", "nanbeige"),
    ("nanbeige", "nanbeige"),
    ("gpt-oss", "gpt-oss"),
    ("lfm2moe", "lfm2moe"),
    ("lfm2.5", "lfm2.5-tk"),
    ("lfm2", "lfm2"),
    ("phi4", "phi4"),
    ("whisper-v3", "whisper-v3"),
    ("whisper", "whisper-v3"),
    ("embed-gemma", "embed-gemma"),
    ("embedding-gemma", "embed-gemma"),
    ("embeddinggemma", "embed-gemma"),
    # NPU-embedding (NpuEmbeddings) families: HF safetensors checkpoints, no GGUF.
    ("bge", "bge"),
    ("nomic", "nomic"),
    ("all-minilm", "minilm"),
    ("minilm", "minilm"),
    ("gte", "gte"),
    ("nanbeige4.2-3b-base", "llama3"),
    ("nanbeige4.2-3b", "llama3"),
    ("nanbeige4.2", "llama3"),
    ("qwen4-35b-a3b", "qwen3.6-moe"),
    ("qwen4-35b", "qwen3.6-moe"),
]

# GGUF general.architecture -> runtime details.family, consulted when the repo
# name matches no FAMILY_ALIASES prefix. The name alias above covers the known
# embedding-gemma hosts, but any other repo serving a gemma-embedding GGUF
# (arbitrary org/name) should still resolve without --family. Only arches
# whose shapes an engine here serves are mapped; anything else (moe variants
# with different geometry, one-off merges) must say --family explicitly rather
# than link the wrong kernels.
GGUF_ARCH_FAMILIES = {
    "gemma-embedding": "embed-gemma",
    "qwen3": "qwen3",
    "qwen2": "qwen2",
    "llama": "llama3",
    "gemma3": "gemma3",
    "phi4": "phi4",
    "granite": "granite",
    "hunyuan": "hunyuan",
    "hunyuan-dense": "hunyuan",     # Hy-MT2's own arch name
    "k2-horizon": "k2",             # IFM K2-Horizon (0.9B / 3.7B / 7B)
    "qwen35": "qwen3.5",
    "qwen3next": "qwen3.5",
    "qwen35moe": "qwen3.6-moe",
    "lfm2": "lfm2",                  # the hybrid: conv + GQA, no experts
    "lfm2moe": "lfm2moe",            # LFM2.5: the same hybrid with routed experts
    "lfm3": "lfm3",                  # LFM3: conv + full/sliding attention, sandwich norms
    "qwen3vl": "qwen3vl",            # Qwen3-VL: the VL adapter, on qwen3-shaped kernels
    "qwen3_vl": "qwen3vl",           # the same arch, spelled with the underscore
    "qwen2vl": "qwen2vl",            # Qwen2-VL / Qwen2.5-VL: same idea, on qwen2's
    "whisper": "whisper-v3",         # speech-to-text, on the open whisper_gemm set
    # Gemma 4's open kernels (OPEN-FAMILY-GEMMA4): the marker is the 12B's own arch.
    # The E2B / E4B also call themselves gemma4; nothing serves them yet, and
    # kernel linking fails closed rather than bind the wrong set.
    "gemma4": "gemma4",
    "nanbeige": "llama3",  # oflm dev register-alias,
    "qwen4exp": "qwen3.6-moe",  # oflm dev register-alias
}

# HuggingFace config.json model_type -> runtime details.family, same role as
# the GGUF map for repos whose names carry no family marker (chaotic finetune
# slugs). Conservative for the same reason: an unmapped model_type refuses
# with a --family hint instead of guessing.
CONFIG_MODEL_FAMILIES = {
    "qwen3": "qwen3",
    "qwen2": "qwen2",
    "llama": "llama3",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "phi4": "phi4",
    "phi3": "phi4",
    "granite": "granite",
    "hunyuan": "hunyuan",
    "hunyuan_v1_dense": "hunyuan",
    "k2_horizon": "k2",
    "lfm2": "lfm2",
    "lfm2_moe": "lfm2moe",
    "lfm3": "lfm3",
    "gpt_oss": "gpt-oss",
    "qwen3_5": "qwen3.5",
    "qwen3_5_text": "qwen3.5",
    "qwen3_next": "qwen3.5",
    "qwen3_vl": "qwen3vl",
    "qwen3_vl_text": "qwen3vl",
    "qwen2_vl": "qwen2vl",
    "qwen2_5_vl": "qwen2vl",
    "qwen2_5_vl_text": "qwen2vl",
    "whisper": "whisper-v3",
    # Gemma 4's open kernels (OPEN-FAMILY-GEMMA4): only the 12B (gemma4_unified /
    # gemma4_unified_text) is served -- the E2B / E4B (plain gemma4 / gemma4_text)
    # need per-layer embeddings and KV sharing and stay unmapped.
    "gemma4_unified": "gemma4",
    "gemma4_unified_text": "gemma4",
    "qwen4_moe": "qwen3.6-moe",  # oflm dev register-alias,
    "qwen4_moe_text": "qwen3.6-moe",  # oflm dev register-alias
}


def log(msg):
    print(msg, file=sys.stderr)


def err(msg):
    print(f"[ERROR] {msg}", file=sys.stderr)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_json_atomic(path: Path, data: dict) -> None:
    """Save JSON atomically (temp file + rename)."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except:
        try:
            os.unlink(tmp)
        except:
            pass
        raise


try:
    import fcntl as _fcntl  # POSIX record locks (fcntl/F_SETLK)
except ImportError:  # Windows
    _fcntl = None
    import msvcrt as _msvcrt


class _settings_lock:
    """File lock on <settings.json>.lock, compatible with the C++ SettingsLock.

    The C++ side takes a fcntl record lock (LockFileEx on Windows) on the
    same "<path>.lock" file and holds it for its whole load-modify-save
    cycle. Registration must hold the same lock across read-modify-replace,
    or a concurrent `config set` (C++) and `oflm add` (Python) can lose each
    other's writes: atomic rename only prevents partial JSON, not lost
    updates. Waits up to 2 seconds, like the C++ side; past the deadline it
    proceeds unlocked rather than failing the install.
    """

    def __init__(self, path):
        self.lock_path = Path(str(path) + ".lock")
        self.fd = None
        self.handle = None

    def __enter__(self):
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return self
        try:
            if _fcntl is not None:
                self.fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
                deadline = time.monotonic() + 2.0
                while True:
                    try:
                        _fcntl.lockf(self.fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                        return self
                    except OSError:
                        if time.monotonic() >= deadline:
                            os.close(self.fd)
                            self.fd = None
                            return self  # proceed unlocked, like C++ locked()==false
                        time.sleep(0.1)
            else:
                self.handle = open(str(self.lock_path), "a+b")
                deadline = time.monotonic() + 2.0
                while True:
                    try:
                        self.handle.seek(0)
                        _msvcrt.locking(self.handle.fileno(), _msvcrt.LK_NBLCK, 1)
                        return self
                    except OSError:
                        if time.monotonic() >= deadline:
                            self.handle.close()
                            self.handle = None
                            return self
                        time.sleep(0.1)
        except OSError:
            # Locking is best-effort: an unmanageable lock file must not
            # block an install.
            self.fd = None
            self.handle = None
        return self

    def __exit__(self, *exc):
        try:
            if self.fd is not None:
                _fcntl.lockf(self.fd, _fcntl.LOCK_UN)
                os.close(self.fd)
            elif self.handle is not None:
                self.handle.seek(0)
                _msvcrt.locking(self.handle.fileno(), _msvcrt.LK_UNLCK, 1)
                self.handle.close()
        except OSError:
            pass
        self.fd = None
        self.handle = None


def _engine_dirs():
    """Directories holding an installed engine. An explicit OFLM_EXECUTABLE
    goes before `oflm` on PATH, so a checkout build stays ahead of a release
    install when both are present."""
    out = []
    for exe in (os.environ.get("OFLM_EXECUTABLE"), shutil.which("oflm")):
        if exe:
            d = Path(exe).parent
            if d not in out:
                out.append(d)
    return out


def find_system_model_list(explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"--system-list {p} is not a file")
        return p
    candidates = []
    # The registry oflm itself reads comes first: when it is pointed at
    # another file, that file is the one the tool has to use as well --
    # otherwise a dev tree registers models against a different registry
    # than the one it reads.
    env_registry = os.environ.get("OFLM_CONFIG_PATH")
    if env_registry:
        candidates.append(Path(env_registry))
    for d in _engine_dirs():
        candidates.append(d / "model_list.json")
        candidates.append((d / ".." / "share" / "oflm" / "model_list.json").resolve())
    candidates += [Path(p) for p in SYSTEM_LIST_CANDIDATES]
    for c in candidates:
        if c.is_file():
            return c
    tried = "\n  ".join(str(c) for c in candidates) or "(nowhere - no engine on PATH)"
    raise SystemExit(
        "Could not locate the system model_list.json. Tried:\n  " + tried +
        "\nPass --system-list with the path to it."
    )


def find_system_xclbin_root():
    """Directory whose <root>/xclbins/ holds the per-model kernel folders."""
    candidates = []
    # The xclbin root oflm itself searches comes first: when it is pointed
    # somewhere else, the kernels are there, and a dev tree has its own.
    env_xcl = os.environ.get("OFLM_XCLBIN_PATH")
    if env_xcl:
        candidates.append(Path(env_xcl))
    for d in _engine_dirs():
        candidates.append(d)
        candidates.append((d / ".." / "share" / "oflm").resolve())
    candidates += SYSTEM_XCLBIN_PREFIXES
    for c in candidates:
        if (c / "xclbins").is_dir():
            return c / "xclbins"
    return None


def user_xclbin_dir(arg):
    """Resolve the user-level xclbins directory (where symlinks are added).

    Intentionally ignores OFLM_XCLBIN_PATH: that variable is a runtime search
    path for the engine (and may point at a read-only Nix store path), not a
    writable destination for oflm-add.
    """
    base = Path(arg) if arg else Path.home() / ".config" / "oflm"
    return base if base.name == "xclbins" else base / "xclbins"


def user_settings_path(cli_config: str | None = None) -> Path:
    """Path to the user's settings.json (overlay file, never overwritten by releases).

    It is the file oflm itself reads: the settings of a model store live in
    the store's own directory, NEXT to the models/ directory -- not inside
    it. oflm-add used to write them inside, where oflm never looked, and a
    model registered that way stayed invisible to `oflm list`.
    """
    if cli_config:
        return Path(cli_config)
    env_path = os.environ.get("OFLM_SETTINGS_PATH")
    if env_path:
        return Path(env_path)
    # Next to the models directory: the directory that holds it.
    models_root = models_root_dir(None)
    return models_root.parent / "settings.json"


# Backward compat alias
def user_registry_path(cli_config: str | None = None) -> Path:
    """Deprecated alias for user_settings_path()."""
    return user_settings_path(cli_config)


def models_root_dir(arg):
    if arg:
        return Path(arg)
    env = os.environ.get("OFLM_MODEL_PATH")
    if env:
        return Path(env) / "models"
    return Path.home() / ".config" / "oflm" / "models"


# ---------------------------------------------------------------- tag derivation

def _strip_npu2(name):
    return re.sub(r"-NPU2$", "", name, flags=re.IGNORECASE)


def _extract_size(bare):
    # Trailing size groups like "-A3B" (Qwen3.6-35B-A3B) end in a letter that
    # the digit group must not swallow (previously "-A3B" -> "35b-a3").
    m = re.search(r"(\d+(?:\.\d+)?[Bb](?:-[A-Za-z]+\d+(?:\.\d+)?[A-Za-z]*)*)", bare)
    if not m:
        return None, bare
    size = m.group(1).lower()
    rest = (bare[: m.start()] + " " + bare[m.end():]).strip()
    return size, rest


def derive_tag(dir_name, explicit=None, size_guess=None):
    if explicit:
        return explicit
    size, rest = _extract_size(_strip_npu2(dir_name))
    if not size:
        # Chaotic repo slugs ("My-Finetune-Q4_K_M") carry no size marker; a
        # byte-derived guess keeps the install working (kernel matching keys
        # off the tag size). The bucket stays repo-derived, so two customs of
        # the same size never collide.
        if not size_guess:
            raise SystemExit(
                f"Could not derive a size from '{dir_name}' (no 'NNb' marker). "
                "Pass --tag name:size."
            )
        size, rest = size_guess, _strip_npu2(dir_name)
    tokens = [t for t in re.split(r"[-_ ]+", rest) if t]
    if not tokens:
        raise SystemExit("Could not derive a tag from the repo name. Pass --tag name:size.")
    family = tokens[0].lower()
    variant = None
    for t in tokens[1:]:
        if re.fullmatch(r"\d+(\.\d+)?[MmKk]?", t):
            continue
        variant = t.lower()
        break
    return f"{family}-{variant}:{size}" if variant else f"{family}:{size}"


def _strip_org(name):
    """Registry names carry a leading "Org-" (e.g. "BAAI-bge-base-en-v1.5"); HF
    repo slugs drop it ("bge-base-en-v1.5"). Return the part after it."""
    return name.split("-", 1)[1] if "-" in name else name


def match_npue_template(system_registry, family, dir_name):
    """Best template NPU-embedding entry for `family` whose name best matches
    `dir_name`. Registry names sometimes carry a leading "Org-" prefix the HF
    repo slug omits (e.g. "BAAI-bge-base-en-v1.5" vs "bge-base-en-v1.5"), and
    sometimes do not ("nomic-embed-text-v1.5"). Score BOTH the org-stripped name
    and the full name against the dir tokens and keep the best, requiring a >=2
    token common prefix (tolerant of the prefix, unlike match_template_entry).
    Returns the 4-tuple (common, bucket, size, info) or None."""
    best = None
    dir_tokens = re.split(r"[-_ ]+", dir_name)
    for bucket, sz, info in _template_entries(system_registry, family):
        name = info.get("name", "")
        if not name:
            continue
        candidates = [re.split(r"[-_ ]+", name)]
        stripped = _strip_org(name)
        if stripped != name:
            candidates.append(re.split(r"[-_ ]+", stripped))
        common = 0
        for toks in candidates:
            c = 0
            for x, y in zip(toks, dir_tokens):
                if x.lower() != y.lower():
                    break
                c += 1
            common = max(common, c)
        if common >= 2 and (best is None or common > best[0]):
            best = (common, bucket, sz, info)
    return best


def _derive_npue_design(gguf_source):
    """The BERT design family this GGUF's geometry needs, or None.

    Geometry, not name: (hidden, intermediate, gated-FFN) from the file's own
    metadata and tensor table -- gated iff a `*.ffn_gate.weight` tensor exists.
    The table is npu_offload/gemm_rtp/families.json's bfp16 designs; a geometry
    with no built design returns None and the template path decides."""
    if gguf_source is None:
        return None
    inv = read_gguf_inventory(str(gguf_source))
    if not inv:
        return None
    kv, tensors = inv
    arch = str(kv.get("general.architecture") or "")
    hidden = kv.get(f"{arch}.embedding_length")
    inter = kv.get(f"{arch}.feed_forward_length")
    names = [t[0] if isinstance(t, (list, tuple)) else t for t in tensors]
    # Gated FFN, either spelling: a separate gate tensor, or the fused
    # up_gate tensor whose row count is twice the intermediate width
    # (the `new` conversions fuse gate+up into ffn_up).
    def _dims(n):
        for t in tensors:
            if (t[0] if isinstance(t, (list, tuple)) else t) == n and isinstance(t, (list, tuple)):
                return t[2] if len(t) > 2 else []
        return []
    fused = any(str(n).endswith("ffn_up.weight") and len(_dims(n)) >= 2
                and inter and _dims(n)[1] == 2 * inter for n in names)
    gated = fused or any(str(n).endswith("ffn_gate.weight") for n in names)
    return {
        (384, 1536, False): "BERT-h384-bfp16",
        (768, 3072, False): "BERT-h768-bfp16",
        (768, 3072, True): "BERT-h768-gated-bfp16",
        (1024, 4096, False): "BERT-h1024-bfp16",
    }.get((hidden, inter, gated))


def match_template_entry(system_registry, dir_name):
    """Shipped-list template entry whose directory name shares the longest
    token prefix. A template supplies registry-entry defaults (details, size,
    design family) for a model the list names -- it never supplies kernels:
    those come from the installed set serving the geometry."""
    best = None
    dir_tokens = re.split(r"[-_ ]+", dir_name)
    for bucket, sizes in system_registry.get("models", {}).items():
        for size, info in sizes.items():
            name = info.get("name")
            if not name:
                continue
            common = 0
            for x, y in zip(re.split(r"[-_ ]+", name), dir_tokens):
                if x.lower() != y.lower():
                    break
                common += 1
            if common >= 2 and (best is None or common > best[0]):
                best = (common, bucket, size, info)
    return best


def _template_entries(system_registry, family):
    return [
        (bucket, sz, info)
        for bucket, sizes in system_registry.get("models", {}).items()
        for sz, info in sizes.items()
        if (info.get("details") or {}).get("family") == family
    ]


def derive_family(system_registry, dir_name, explicit=None, base_entry=None,
                  content_families=()):
    """details.family for this install.

    The explicit --family wins; then what the model IS (the content routes:
    the kernels it needs, the base model it was built on); then the shipped
    list's template entry for this exact name; and last the name prefix,
    which is the weakest signal -- a fine-tune's name usually says nothing
    about its family ("Ornith-1.5-9B" is a Qwen3.5-9B). Content outranks the
    template: the list describes models it ships, never this model.
    """
    if explicit:
        return explicit
    for fam in content_families:
        if fam:
            return fam
    if base_entry:
        fam = base_entry.get("details", {}).get("family")
        if fam:
            return fam
    lower = dir_name.lower()
    for prefix, family in FAMILY_ALIASES:
        if lower.startswith(prefix.lower()):
            return family
    raise SystemExit(
        f"Could not determine details.family for '{dir_name}'. "
        "Pass --family (e.g. qwen3.5, qwen3.6-moe, nanbeige, llama3, ...)."
    )


def family_of_template(system_registry, name):
    """The registry's details.family for an template model's name, or None."""
    if not name:
        return None
    for sizes in system_registry.get("models", {}).values():
        for info in sizes.values():
            if info.get("name") == name:
                return (info.get("details") or {}).get("family")
    return None


def _model_key(name):
    """The comparable name of a model: the registry's container name and the
    HF repo slug name the same model ("Qwen3.5-9B-NPU2" / "Qwen3.5-9B")."""
    n = (name or "").split("/")[-1].lower()
    for suf in ("-opennpu2", "-npu2"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    return n


def family_from_base_chain(system_registry, bases):
    """The family of the template model a fine-tune is built on.

    A fine-tune's README names its base model, and the template registry says
    that base's family. The fine-tune needs the base's kernels (the same
    shape, the same engine), so this is where its family comes from when its
    own name says nothing. Returns (family, template name).
    """
    for b in bases or ():
        key = _model_key(b)
        for sizes in system_registry.get("models", {}).values():
            for info in sizes.values():
                name = info.get("name") or ""
                if _model_key(name) != key:
                    continue
                fam = (info.get("details") or {}).get("family")
                if fam:
                    return fam, name
    return None, None


def _model_spec_class():
    """The recipes' ModelSpec, or None when there is no open_kernels checkout."""
    root = open_kernels_checkout()
    if root is None:
        return None
    added = str(root)
    inserted = added not in sys.path
    if inserted:
        sys.path.insert(0, added)
    try:
        from recipes.spec import ModelSpec
        return ModelSpec
    except Exception:
        return None
    finally:
        if inserted:
            try:
                sys.path.remove(added)
            except ValueError:
                pass


def rope_ignore(source) -> tuple[str, ...]:
    """The kernel_hash fields to ignore for THIS model, given its weight file.

    llama.cpp BAKES Llama-3's wavelength scaling into `rope_freqs.weight`; the GGUF's
    metadata then has no rope_scaling at all (and the HF config it was converted from
    is not in the file). The set's position table is the same law, so the geometry
    matches -- comparing the rope_scaling GROUP would only refuse a model the set
    serves. A GGUF WITHOUT the tensor (Meta-Llama-3-8B, plain rope) keeps the field in
    the hash, because then it is the set's table that must be the plain one.
    """
    if source is None:
        return ()
    try:
        inv = read_gguf_inventory(source, limit_mb=96)
        names = [x[0] if isinstance(x, (list, tuple)) else x for x in (inv[1] if inv else [])]
        if any("rope_freqs" in str(n) for n in names):
            return ("rope_scaling",)
    except Exception:
        pass
    return ()


def family_of_set(system_registry, kdir, name):
    """The family a kernel set runs: the registry's for its template name, else
    the family its manifest's spec was built for (a set of ours the registry does
    not list)."""
    fam = family_of_template(system_registry, name)
    if fam:
        return fam
    try:
        laid = json.loads((Path(kdir) / "manifest.json").read_text(encoding="utf-8")).get("spec")
    except (OSError, ValueError):
        laid = None
    return (laid or {}).get("family")


def family_precedence(content_family, content_where, base_family, base_name):
    """Which of the two families a model's own content names to use, and where from.

    The content (a GGUF's architecture, or config.json's model_type) says which
    ARCHITECTURE the file is; the base chain says which MODEL it was built from. The
    registry's families are finer than either: `qwen3-it` is Qwen3-4B-Instruct-2507 and
    `qwen3-tk` is its Thinking sibling, while both GGUFs say arch `qwen3` -- so for a
    finetune the BASE is the better answer, and it is a refinement (same prefix, longer
    name). A VL model whose README names a text base keeps its VL family, because `qwen3`
    is not a refinement of `qwen3vl`: the architecture is the more specific statement
    there.
    """
    if content_family and base_family and base_family != content_family:
        if base_family.lower().startswith(content_family.lower()):
            return base_family, f"the base model '{base_name}' (a {content_family} variant)"
        return content_family, content_where
    if content_family:
        return content_family, content_where
    if base_family:
        return base_family, f"the base model '{base_name}'"
    return None, ""


def family_from_kernels(system_registry, spec, roots, source=None, need_gguf=False):
    """The family of the installed kernel set whose GEOMETRY this model needs.

    The kernels decide the engine, and so the family: a fine-tune of a
    supported model runs on the base model's kernels -- the depth is the
    manifest's business, not the kernels' -- and the installed set's directory
    is named after the template model, which the registry ties to a family.
    The match is `scan_kernel_sets` (geometry plus the head-row requirement),
    so it is the kernels that decide, not the depth, the tokenizer's id count,
    or the model's name. Returns (family, set name).
    """
    kdir, name, _notes = scan_kernel_sets(spec, roots, source=source, need_gguf=need_gguf)
    if kdir is None:
        return None, None
    return family_of_set(system_registry, kdir, name), name


def spec_from_config_dict(cfg):
    """The ModelSpec a config.json describes, or None (no recipes, or a shape
    they do not know)."""
    ModelSpec = _model_spec_class()
    if ModelSpec is None or not isinstance(cfg, dict):
        return None
    try:
        return ModelSpec.from_hf_config(cfg)
    except Exception:
        return None


# ------------------------------------------------------------------- asset fetch

def _hf_headers():
    headers = {"User-Agent": "oflm-add/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _ms_headers():
    # Never forward Hugging Face credentials to ModelScope hosts.
    return {"User-Agent": "oflm-add/1.0"}


def _http_get_json(url, headers=None):
    req = urllib.request.Request(url, headers=headers if headers is not None else _hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


MODELSCOPE_HOSTS = ("modelscope.ai", "modelscope.cn", "modelscope.com")
# Repos live on either hub (the international .ai site and the original .cn
# site are separate registries), so query both before giving up.
MS_DOMAINS = ["modelscope.ai", "modelscope.cn"]


def is_modelscope_host(host):
    host = host.lower()
    return any(host == h or host.endswith("." + h) for h in MODELSCOPE_HOSTS)


URL_PATH_CUTS = ("resolve", "blob", "tree", "commit", "files", "discuss")


def split_remote_repo(raw):
    """Classify an http(s) model URL: returns (host_kind, "Org/Name").

    host_kind is 'modelscope' or 'huggingface'; a ModelScope URL therefore
    implies ModelScope without --modelscope. Bare Org/Name arguments are not
    URLs and must be classified by the caller (default: Hugging Face).
    """
    if not raw.startswith(("https://", "http://")):
        return "huggingface", raw
    host, _, path = raw.split("://", 1)[1].partition("/")
    segs = [s for s in path.split("/") if s]
    for cut in URL_PATH_CUTS:
        if cut in segs:
            segs = segs[: segs.index(cut)]
    if segs and segs[0] == "models":
        segs = segs[1:]
    kind = "modelscope" if is_modelscope_host(host) else "huggingface"
    return kind, "/".join(segs[:2])


def hf_file_tree(repo_id):
    return _http_get_json(f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true")


def hf_model_info(repo_id):
    """The HF model API's `gguf` + `cardData` blocks, without downloading weights.

    HF indexes the GGUF header for the repo: architecture, context length,
    chat_template, bos/eos tokens, imatrix file, total size. It also exposes
    cardData.base_model (the base chain). This is a FAST, authoritative source
    for exactly the fields `oflm add` otherwise range-reads from a GGUF or
    crawls from a base repo -- useful when the quant repo's tokenizer came from
    a base that lacks a template but the quantizer embedded one.
    Returns {} when the API has no GGUF block (gated/offline/non-GGUF repo).
    """
    if not repo_id or Path(str(repo_id)).is_dir():
        return {}
    try:
        d = _http_get_json(f"https://huggingface.co/api/models/{repo_id}")
    except Exception:
        return {}
    out = dict(d.get("gguf") or {})
    card = d.get("cardData") or {}
    if card.get("base_model"):
        out["base_model"] = card["base_model"]
    return out


def ms_file_tree(repo_id):
    """Root-level file listing from ModelScope.

    Returns (domain, {name: meta}) where meta carries Size/Sha256 for download
    verification. Tries each known hub domain; raises SystemExit when the repo
    is found on none of them.
    """
    errors = []
    for domain in MS_DOMAINS:
        url = (
            f"https://{domain}/api/v1/models/{repo_id}"
            "/repo/files?Revision=master&Recursive=false"
        )
        try:
            tree = _http_get_json(url, headers=_ms_headers())
        except Exception as e:
            errors.append(f"{domain}: {e}")
            continue
        files = ((tree.get("Data") or {}).get("Files")) or []
        if tree.get("Code") == 200 and files:
            return domain, {f["Path"]: f for f in files if f.get("Path")}
        errors.append(f"{domain}: {tree.get('Message') or 'not found'}")
    raise SystemExit(
        f"ModelScope repo not found ({repo_id}). Tried: " + "; ".join(errors)
    )


def hf_cache_snapshot(repo_id):
    roots = []
    for env in ("HF_HUB_CACHE", "HF_HOME"):
        if os.environ.get(env):
            p = Path(os.environ[env])
            roots.append(p if p.name == "hub" else p / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    repo_dir_name = "models--" + repo_id.replace("/", "--")
    for root in roots:
        snapshots = root / repo_dir_name / "snapshots"
        if not snapshots.is_dir():
            continue
        for ref in (root / repo_dir_name / "refs").glob("*"):
            try:
                rev = ref.read_text().strip()
            except Exception:
                continue
            d = snapshots / rev
            if d.is_dir():
                return d
        first = next((d for d in snapshots.iterdir() if d.is_dir()), None)
        if first:
            return first
    return None


def ms_cache_snapshot(repo_id):
    """Local ModelScope SDK cache dir holding this repo's files (or None).

    The SDK stores plain files directly under <cache>/models/<org>/<name>
    (newer releases) or <cache>/<org>/<name> (legacy), so unlike the HF flow
    there are no snapshot/blob indirections to resolve.
    """
    org, _, name = repo_id.partition("/")
    roots = []
    env = os.environ.get("MODELSCOPE_CACHE")
    if env:
        roots.append(Path(env))
    roots.append(Path.home() / ".cache" / "modelscope")
    candidates = []
    for root in roots:
        base = root if root.name == "modelscope" else root
        candidates += [base / "models", base]
    for base in candidates:
        d = base / org / name
        if (d / "config.json").is_file():
            return d
    return None


def kernel_manifest_dir(name, roots):
    """The kernel set directory called `name` in any root, or None."""
    if not name:
        return None
    for root in roots:
        if not root:
            continue
        d = Path(root) / name
        if (d / "open_kernels" / "manifest.json").is_file():
            return d
    return None


def template_repo_id(entry, registry=None):
    """The Hugging Face repo id of an template entry ("Atomic-Germ/Nanbeige4.1-3B-NPU2").

    The registry writes its own repositories' urls with `{hf_owner}`; the engine
    fills it from the list's "hf_owner" (or OFLM_HF_OWNER). oflm add has the same
    registry in hand, so the same substitution names the repo to climb to.
    """
    if not entry:
        return None
    url = entry.get("url") or ""
    owner = os.environ.get("OFLM_HF_OWNER") or (registry or {}).get("hf_owner", "")
    url = url.replace("{hf_owner}", owner or "")
    if "huggingface.co/" in url:
        return url.split("huggingface.co/", 1)[1].strip("/")
    return entry.get("name") or None


def _chat_template_from_gguf(target):
    """The GGUF header's own `tokenizer.chat_template`, when the weight file has one.

    A quant repo's tokenizer often comes from its base repo (which is why
    `extract_tokenizer_from_gguf` was skipped), but the QUANTIZER may have
    embedded the real chat template in the GGUF metadata. HF repo structure is
    unreliable; the weight file is the authority for what actually runs.
    """
    gguf = Path(target) / "model.gguf"
    if not gguf.is_file():
        return None
    try:
        inv = read_gguf_inventory(str(gguf), limit_mb=32)
        template = (inv[0] if inv else {}).get("tokenizer.chat_template")
        return template if isinstance(template, str) and template.strip() else None
    except Exception:
        return None


def fill_chat_template(target, repo, bases, modelscope=False):
    """Merge a chat template in from the chain or the GGUF when there is none.

    A quant repo's tokenizer_config.json is often minimal (Nanbeige's has no
    chat_template; its sibling Nanbeige4.2-3B-Base does), and `oflm serve` refuses
    a model with no template -- after the weights have loaded. The aux fetch stops
    at the FIRST base that has the file, which is not necessarily the one with the
    template, so look further only for this one field.

    Provenance order: installed tokenizer_config > chat_template.jinja > the
    HF API's GGUF metadata index > the chain's tokenizer_config > the local
    GGUF's own tokenizer.chat_template. A quantizer that embeds the template in
    the weights wins over a missing or stale base-repo file.
    """
    tc = Path(target) / "tokenizer_config.json"
    if not tc.is_file() or (Path(target) / "chat_template.jinja").is_file():
        return None
    try:
        cfg = json.loads(tc.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if cfg.get("chat_template"):
        return None
    # The HF model API indexes the quantizer's own chat_template in the GGUF
    # block -- no base crawl and no weight download needed. This is the most
    # reliable provenance when the repo's tokenizer came from a stub base.
    api = hf_model_info(repo) if repo and not Path(str(repo)).is_dir() else {}
    if api.get("chat_template"):
        cfg["chat_template"] = api["chat_template"]
        tc.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        log("[INFO] chat_template from the HF GGUF metadata index "
            f"({repo}'s tokenizer.chat_template)")
        return repo

    tmp = Path(target) / ".tokenizer_config.from_base.json"
    try:
        for src in [repo] + list(bases):
            if Path(src).is_dir():
                continue
            tmp.unlink(missing_ok=True)     # fetch_from_repo skips an existing destination
            try:
                got = fetch_from_repo(src, "tokenizer_config.json", tmp, modelscope=modelscope,
                                      force=True)
            except Exception:
                continue
            if not got or not tmp.is_file():
                continue
            try:
                d = json.loads(tmp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            t = d.get("chat_template")
            if t:
                cfg["chat_template"] = t
                tc.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
                log(f"[INFO] chat_template from {src} (the installed tokenizer_config had none)")
                return src
        # Last resort, and often the RIGHT one: the quantizer embedded the
        # template in the weight file itself (Yi's i1 GGUF does). The base
        # repo may be a stub, but the GGUF is what the engine runs.
        t = _chat_template_from_gguf(target)
        if t:
            cfg["chat_template"] = t
            tc.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
            log("[INFO] chat_template from the GGUF's tokenizer.chat_template "
                "(the model's chain had none)")
            return "model.gguf"
        log("[WARN] no chat_template in this model's chain or GGUF; `oflm serve` "
            "will refuse it (add one to tokenizer_config.json or a chat_template.jinja)")
        return None
    finally:
        tmp.unlink(missing_ok=True)


# The projector is a llama.cpp `mmproj-*.gguf`. Preference is by COST, not by size:
# the tower runs on the host as bf16, so BF16/F16 is LOSSLESS and needs no dequant at
# all, while an 8-bit projector is smaller and slower (requant per tensor). f32 works
# too, it is just twice the bytes.
PROJECTOR_PREFERENCE = ["bf16", "f16", "fp16", "f32", "q8_0", "q4"]


def _projector_rank(name):
    low = name.lower()
    for i, q in enumerate(PROJECTOR_PREFERENCE):
        if q in low:
            return i
    return len(PROJECTOR_PREFERENCE)


def projector_sibling(repo):
    """The repo that carries this quant's mmproj, or "" when the name gives none.

    A mradermacher `-i1` repo does NOT ship the projector; the non-i1 repo of the same
    model does, and its id differs by exactly that marker. (`Qwen3-VL-4B-Instruct-i1-GGUF`
    -> `Qwen3-VL-4B-Instruct-GGUF`.) Everything else keeps its own name.
    """
    owner, _, name = (repo or "").partition("/")
    if not owner or not name:
        return ""
    m = re.search(r"-i1(?=-|$)", name)
    if not m:
        return ""
    return f"{owner}/{name[:m.start()]}{name[m.end():]}"


def _projectors_in(repo, modelscope):
    """The `*mmproj*.gguf` file names at a repo's root, or [] when it has none."""
    try:
        if modelscope:
            names = list(ms_file_tree(repo)[1])
        else:
            names = [e.get("path") or "" for e in hf_file_tree(repo)]
    except Exception:
        return []
    return [n for n in names
            if n and n.lower().endswith(".gguf") and "mmproj" in os.path.basename(n).lower()]


# llama.cpp's `clip.projector_type` -> the tower design a person names. The projector is
# how a VLM install says which VISION side it needs; the GGUF's text arch cannot (Qwen3.5's
# VLM says `qwen35` and carries a Qwen3-VL tower).
VISION_TOWERS = {
    "qwen3vl_merger": "the Qwen3-VL tower",
    "qwen2.5vl_merger": "the Qwen2.5-VL tower",
    "qwen2vl_merger": "the Qwen2-VL tower",
    "gemma3": "the Gemma 3 tower",
    "gemma4": "the Gemma 4 tower",
    "gemma4uv": "the Gemma 4 unified vision embedder (patch embed + projection, no blocks)",
    "gemma4v": "the Gemma 4 vision tower",
}


def install_projector(target, repo, modelscope=False, quiet=False, force=False, mmproj_repo=""):
    """Fetch this model's vision projector as `mmproj.gguf`, or return "".

    A GGUF model's tower is a SEPARATE file from the language model, and a quant repo
    often does not carry it at all -- llama.cpp reads the two side by side. The engine
    (open_qwen36/vision/vit.cpp, vision_weights_path) takes `mmproj*.gguf` from the model
    directory when there is no `vision_weight.q4nx`, so this is all the install side has
    to do. The file is verified to BE a projector before it is kept: a language-model
    GGUF downloaded under that name would load as a tower and fail far from here.
    """
    model = Path(target) / "model.gguf"
    if not model.is_file():
        return ""
    # Which repo carries the tower, in order: the one the user named (`--mmproj`), this
    # repo, then the non-i1 sibling of an i1 repo (mradermacher's `-i1` quants leave the
    # projector in the original). `--mmproj` exists because a repo can be structured in a way
    # none of those covers -- the tower in a third repo the user already knows about -- and
    # then the model still runs multi-modal instead of installing text-only.
    source = ""
    names = []
    for cand in (mmproj_repo, repo, projector_sibling(repo)):
        if not cand:
            continue
        names = _projectors_in(cand, modelscope)
        if names:
            source = cand
            break
    if not names:
        if mmproj_repo:
            raise SystemExit(f"--mmproj {mmproj_repo}: no *mmproj*.gguf at the repo root")
        return ""
    names.sort(key=lambda n: (_projector_rank(n), len(n)))
    pick = names[0]
    dest = Path(target) / "mmproj.gguf"
    if not quiet:
        log(f"[INFO] vision projector: {pick} <- {source}")
    got = fetch_from_repo(source, pick, dest, modelscope=modelscope, force=force)
    if not got:
        return ""
    inv = read_gguf_inventory(dest, limit_mb=8)
    kv = (inv[0] if inv else {}) or {}
    arch = str(kv.get("general.architecture") or "")
    if arch != "clip" or not kv.get("clip.has_vision_encoder"):
        log(f"[WARN] {pick} is not a vision projector (arch '{arch}'); ignoring it")
        try:
            dest.unlink()
        except OSError:
            pass
        return ""
    # The projector's own type names the TOWER DESIGN, and that is the useful fact: a
    # Qwen3.5 VLM's README names text checkpoints as its base models, and its tower is
    # Qwen3-VL's (llama.cpp writes `qwen3vl_merger` for it). Without this, an install that
    # lists two text bases and a `qwen3vl_merger` projector reads like it picked the wrong
    # base model.
    # Gemma 4's unified mmproj names its types nested (clip.vision.projector_type /
    # clip.audio.projector_type) and has no blocks at all -- the tower is a patch
    # embedder, so "0-block" is honest but the type must not read as ''.
    ptype = str(kv.get("clip.vision.projector_type") or kv.get("clip.projector_type") or "")
    design = VISION_TOWERS.get(ptype)
    log(f"[INFO]   {pick} is a '{ptype}' projector for a "
        f"{kv.get('clip.vision.embedding_length')}-wide, {kv.get('clip.vision.block_count')}-block tower"
        + (f" ({design}; the base model(s) above are the TEXT checkpoints)" if design else ""))
    if kv.get("clip.has_audio_encoder"):
        atype = str(kv.get("clip.audio.projector_type") or "")
        log(f"[INFO]   audio tower present: '{atype}' ({kv.get('clip.audio.embedding_length')}-wide "
            f"mel features -> {kv.get('clip.audio.projection_dim')})")
    return "mmproj.gguf"


def spec_from_gguf_source(source):
    """The ModelSpec a GGUF file describes, from its own metadata (path or URL).

    A gated base repo (meta-llama/*, google/gemma-*) leaves oflm add with a stub
    config.json -- observed: {"model_type": "mistral"} -- which derives no spec, so
    the open kernels cannot be matched and the engine's sampler is built over
    nothing. The GGUF always names its architecture and geometry, so read it.
    """
    if source is None:
        return None
    ModelSpec = _model_spec_class()
    if ModelSpec is None:
        return None
    inv = read_gguf_inventory(source, limit_mb=96)
    if not inv:
        return None
    names = [x[0] if isinstance(x, (list, tuple)) else x for x in inv[1]]
    try:
        return ModelSpec.from_gguf_metadata(inv[0], inv[1])
    except Exception:
        return None


def projector_vision_config(target, base=None):
    """config.json's `vision_config` for a GGUF install, translated from the projector.

    `base` is whatever the installed config already carries: a repo that ships its own
    `vision_config` (Qwen2.5-VL does) keeps every value it states -- the window's edge and
    the full-attention blocks are NOT in the projector -- and the projector fills the rest.

    Qwen3-VL's adapter reads the tower's geometry from config.json's `vision_config` --
    the container ships one -- while a GGUF model's tower is described in the mmproj, in
    llama.cpp's `clip.vision.*` names. Without this translation an installed VL GGUF
    leaves the adapter with zeros (patch size 0) and images cannot be prepared at all.
    Everything here comes from the file: the metadata for the geometry, the tensor names
    for which blocks the deepstack mergers hang off, and the position table's own shape.
    """
    p = Path(target) / "mmproj.gguf"
    if not p.is_file():
        return {}
    inv = read_gguf_inventory(p, limit_mb=16)
    if not inv:
        return {}
    kv, tensors = inv
    if str((kv or {}).get("general.architecture") or "") != "clip":
        return {}
    names = [t[0] if isinstance(t, (list, tuple)) else t for t in (tensors or [])]
    dims = {t[0]: t[2] for t in (tensors or []) if isinstance(t, (list, tuple)) and len(t) > 2}

    def n(k, default=None):
        v = (kv or {}).get(k, default)
        return int(v) if isinstance(v, (int, float)) else default

    pos = dims.get("v.position_embd.weight") or []
    pe = dims.get("v.patch_embd.weight") or []          # [P, P, C, hidden]
    vc = {
        "model_type": "qwen3_vl",
        "depth": n("clip.vision.block_count"),
        "hidden_size": n("clip.vision.embedding_length"),
        "num_heads": n("clip.vision.attention.head_count"),
        "intermediate_size": n("clip.vision.feed_forward_length"),
        "out_hidden_size": n("clip.vision.projection_dim"),
        "patch_size": n("clip.vision.patch_size"),
        "spatial_merge_size": n("clip.vision.spatial_merge_size"),
        "in_channels": int(pe[2]) if len(pe) >= 3 else 3,
        "hidden_act": "gelu_pytorch_tanh",
        # The preprocessing constants are not in the mmproj (they are the model's
        # smart_resize / normalize defaults, not tower geometry), and the OFLM
        # containers bake them under family-prefixed names. Qwen3-VL and every
        # Qwen that shares its tower use one set; write it so the config is
        # self-describing and the reader does not guess zeros and refuse.
        "shortest_edge": 65536,         # min pixels before the factor rounding
        "longest_edge": 16777216,       # max pixels
        "rescale_factor": 1.0 / 255.0,  # 0..255 -> 0..1
        "rescale_mean": 0.5,
        "rescale_std": 0.5,
    }
    if pos:
        vc["num_position_embeddings"] = int(pos[1])
    # which blocks the deepstack mergers hang off is in the tensor names
    taps = set()
    for nm in names:
        if nm.startswith("v.deepstack."):
            try:
                taps.add(int(nm.split(".")[2]))
            except (IndexError, ValueError):
                pass
    if taps:
        vc["deepstack_visual_indexes"] = sorted(taps)
    # the temporal patch size is the number of patch_embed slices
    t = 1
    while f"v.patch_embd.weight.{t}" in names:
        t += 1
    vc["temporal_patch_size"] = t
    out = dict(base or {})
    for k, v in vc.items():
        if v is not None and not out.get(k):
            out[k] = v
    return out


def projector_special_ids(target):
    """The image/vision special-token ids the adapter needs, from the tokenizer."""
    p = Path(target) / "tokenizer.json"
    try:
        tok = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    want = {"<|image_pad|>": "image_token_id",
            "<|vision_start|>": "vision_start_token_id",
            "<|vision_end|>": "vision_end_token_id"}
    out = {}
    for a in tok.get("added_tokens") or []:
        c = a.get("content")
        if c in want and isinstance(a.get("id"), int):
            out[want[c]] = a["id"]
    return out


def repair_config_from_gguf(target):
    """Write the geometry keys a GGUF names into a stub/absent config.json.

    Done BEFORE the kernel-set reconciliation, because the engine's sampler reads
    vocab_size / hidden_size from config.json: a stub ({"model_type": "mistral"})
    built the sampler over zero features and segfaulted after prefill
    (Meta-Llama-3-8B-Instruct), and derived no spec so no open kernels were linked.
    """
    cfg_path = Path(target) / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    has_projector = (Path(target) / "mmproj.gguf").is_file()
    # The FILE is the authority for a GGUF install, even over a config that looks complete.
    # empero-ai/Qwen3.8-4B ships a config saying 32 layers while its distilled GGUF has 33
    # blocks (the last is an MTP/NextN tail the kernels do not run), and an earlier install
    # can leave a config rebuilt from that count -- either way the engine refuses the model
    # at load ("num_hidden_layers = 33, the kernel set was built for 32"). The keys below are
    # the file's own numbers, so they are written whenever they differ; the vision wrapper is
    # the one thing the GGUF does not carry, which is what `has_projector` is for.
    if not (Path(target) / "model.gguf").is_file():
        return []
    inv = read_gguf_inventory(str(Path(target) / "model.gguf"), limit_mb=96)
    spec = spec_from_gguf_source(str(Path(target) / "model.gguf"))
    if spec is None:
        return []
    sys.path.insert(0, str(open_kernels_checkout() or ""))
    from recipes.spec import hf_model_types
    types = hf_model_types(spec.family)
    built = {
        "model_type": (types[0] if types else None) or cfg.get("model_type") or "unknown",
        "hidden_size": spec.hidden,
        "num_hidden_layers": spec.num_layers,
        "intermediate_size": spec.intermediate,
        "vocab_size": spec.vocab,
        "num_attention_heads": spec.num_heads,
        "num_key_value_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "rope_theta": spec.rope_theta,
        "rms_norm_eps": spec.norm_eps,
    }
    # The recipe's hf_config_check is the authority for what config.json must say
    # (it is what the engine verifies at load). Spec fields alone cannot say it:
    # GPT-OSS's intermediate_size IS its expert width (spec.moe_intermediate, with
    # spec.intermediate == 0), so writing spec.intermediate there built a config
    # the engine refused ("intermediate_size = 0, the kernel set was built for
    # 2880"). Overlay the check; drop a zero intermediate_size the check does not
    # name (the MoE recipes key their widths under moe_intermediate_size instead).
    try:
        from recipes.families import for_spec
        check = for_spec(spec).hf_config_check(spec) or {}
    except Exception:
        check = {}
    for k, v in check.items():
        if v is not None:
            built[k] = v
    if check and "intermediate_size" not in check and built.get("intermediate_size") == 0:
        built.pop("intermediate_size", None)
    # Qwen3-VL's M-RoPE: a text token has one position, an image token three (t, h, w), so
    # the decoder needs the section split. The GGUF states it (`rope.dimension_sections`),
    # and the engine reads it from config.json's rope_parameters (or rope_scaling) -- a
    # config rebuilt from the GGUF would otherwise lose the only description of it, and an
    # image prompt then places its tokens at text positions. The 4th element is the unused
    # tail of rotary_dim/2, which is why mrope_section is the first three.
    md = (inv[0] if inv else {}) or {}
    arch = str(md.get("general.architecture") or "")
    sections = md.get(f"{arch}.rope.dimension_sections")
    if isinstance(sections, list) and len(sections) >= 3 and sum(int(x) for x in sections[:3]) > 0:
        # Qwen3-VL interleaves the three axes' rotary pairs; Qwen2.5-VL does not (it lays
        # them out in sections). A config that states it wins; otherwise the arch decides.
        stated = cfg.get("rope_parameters") or cfg.get("rope_scaling")
        interleaved = (bool(stated["mrope_interleaved"])
                       if isinstance(stated, dict) and "mrope_interleaved" in stated else arch in ("qwen3vl",))
        built["rope_parameters"] = {"rope_type": "default",
                                    "mrope_section": [int(x) for x in sections[:3]],
                                    "mrope_interleaved": interleaved}
    # A GGUF VL model's tower is the mmproj: translate it into the vision_config the
    # adapter reads, and name the file so the engine needs no guessing.
    vc = projector_vision_config(target, cfg.get("vision_config"))
    if vc:
        built["vision_config"] = vc
        built["vision_model_weight"] = "mmproj.gguf"
        built.update(projector_special_ids(target))
    # The GGUF header names the turn-end token the way the weights were
    # actually converted (tokenizer.ggml.eos_token_id). A sidecar or base-repo
    # config can disagree: Jev-Style's healed config carried
    # eos_token_id=248044 (<|endoftext|>, its own padding id) where its GGUF
    # declares 248046 (<|im_end|>). Correct config.json ONLY where it actually
    # disagrees -- missing, or naming the padding token instead of the GGUF
    # eos -- so a config that already lists the GGUF eos among several
    # generation stops (llama3's <|eot_id|>, gemma's <turn|>) keeps its list
    # exactly as healed by degrees. tokenizer_config's eos list is merged
    # separately (merged control-token ids); this is config.json only.
    gguf_eos = md.get("tokenizer.ggml.eos_token_id")
    gguf_pad = md.get("tokenizer.ggml.padding_token_id")
    if isinstance(gguf_eos, int):
        current_eos = cfg.get("eos_token_id")
        eos_ids = current_eos if isinstance(current_eos, list) else [current_eos]
        if gguf_eos not in eos_ids:
            built["eos_token_id"] = gguf_eos
    if isinstance(gguf_pad, int) and cfg.get("pad_token_id") is None:
        built["pad_token_id"] = gguf_pad
    repaired = [k for k, v in built.items() if v is not None and cfg.get(k) != v]
    cfg.update({k: v for k, v in built.items() if v is not None})
    cfg_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    if repaired:
        log(f"[INFO] config.json: rebuilt from the GGUF metadata ({len(repaired)} key(s); "
            f"the repo's config was absent or a stub)")
    return repaired


def reconcile_config_json(target, kernel_dir):
    """Make config.json carry the keys the KERNEL SET validates against.

    A GGUF repo's config.json -- or the finetune base's, which is where add
    takes it from -- is often not the full HF config: empero-ai/Qwen3.8-4B
    ships one without `layer_types` and without `full_attention_interval`, so
    the model INSTALLS (the geometry matched by kernel_hash) and then the
    engine refuses it at load, after the multi-GB download:

        open_qwen36: <model>: config.json lacks 'layer_types'

    The kernel set's manifest already holds the exact values the engine will
    compare against (`hf_config_check`, plus `hf_config_defaults` for a key
    whose absence is legal). A key the config OMITS and the set REQUIRES is
    filled from there: the install already matched this model's geometry, so
    the set is the authority on what it can serve -- and `layer_types` is
    exactly the key a finetune's config drops, because it is redundant for a
    loader that infers the pattern from `full_attention_interval`.

    A key the config CONTRADICTS is never overwritten: that is a different
    model, and the engine must still refuse it. Those are reported instead, at
    install time rather than at the first `oflm run`.

    Returns (filled, conflicting) key lists.
    """
    cfg_path = Path(target) / "config.json"
    mj = Path(kernel_dir) / "open_kernels" / "manifest.json" if kernel_dir else None
    if not cfg_path.is_file() or mj is None or not mj.is_file():
        return [], []
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        man = json.loads(mj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    check = man.get("hf_config_check") or {}
    defaults = man.get("hf_config_defaults") or {}
    if not isinstance(cfg, dict):
        return [], []

    # 1. A MULTIMODAL config wraps the text tower: empero-ai/Qwen3.8-4B (and
    # Qwen/Qwen3.5-4B itself) keep hidden_size, layer_types,
    # full_attention_interval ... under `text_config`, and the engine merges the
    # GGUF's FLAT metadata over the TOP level -- which supplies hidden_size but
    # has no layer_types to supply ("config.json lacks 'layer_types'" at load,
    # after a 2.8 GB install). Lift the tower's keys up where the top level has
    # none; the wrapper is left intact, so a vision engine still finds it.
    flattened = []
    for wrapper in ("text_config", "llm_config", "language_config"):
        inner = cfg.get(wrapper)
        if not isinstance(inner, dict):
            continue
        for k, v in inner.items():
            if k not in cfg:
                cfg[k] = v
                flattened.append(k)
        break

    def expected(key):
        want = check[key]
        return want[0] if isinstance(want, list) else want

    filled, conflicting = [], []
    for key, want in check.items():
        if key == "layer_types":
            got = cfg.get("layer_types")
            if got is None and cfg.get("full_attention_interval") and cfg.get("num_hidden_layers"):
                iv = int(cfg["full_attention_interval"])
                n = int(cfg["num_hidden_layers"])
                if iv > 0:
                    got = ["full_attention" if (l + 1) % iv == 0 else "linear_attention"
                           for l in range(n)]
            if got is None:
                cfg[key] = list(want)
                filled.append(key)
            else:
                # Normalize GGUF/HF-native conv naming to the kernel set's canonical
                # form (short_conv / short_conv_dense) so a config rebuilt from GGUF
                # metadata validates against the set it was linked to. "conv" in a
                # GGUF layer_types means a short-conv mixer; the first num_dense_layers
                # conv slots are the dense-lead (short_conv_dense), the rest MoE
                # (short_conv). Only rewrite when the normalized form matches want --
                # a genuinely different architecture stays conflicting.
                norm = list(got)
                if "conv" in norm and "short_conv" not in "".join(str(x) for x in norm):
                    nd = int(cfg.get("num_dense_layers") or 0)
                    ci = 0
                    for i, t in enumerate(norm):
                        if t == "conv":
                            norm[i] = "short_conv_dense" if ci < nd else "short_conv"
                            ci += 1
                if list(norm) == list(want):
                    if list(got) != list(want):
                        cfg[key] = list(want)
                        filled.append(key)
                elif list(got) != list(want):
                    conflicting.append(key)
            continue
        if key in cfg:
            got = cfg[key]
            ok = got in want if isinstance(want, list) else got == want
            if not ok:
                conflicting.append(key)
            continue
        if key in defaults:                # absence is legal (the manifest names a default)
            continue
        cfg[key] = expected(key)
        filled.append(key)

    if filled or flattened:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if flattened:
        log(f"[INFO] config.json: flattened {len(flattened)} key(s) from text_config "
            f"(the engine validates at the top level)")
    if filled:
        log(f"[INFO] config.json: filled {', '.join(filled)} from the kernel set "
            f"(the model's config omits it; the engine validates against the set)")
    if conflicting:
        log(f"[WARN] config.json disagrees with the kernel set on {', '.join(conflicting)}; "
            f"the engine will refuse this model at load. The set was built for another "
            f"configuration -- check the base model and the quant repo.")
    return filled, conflicting


def token_id_of(target, token):
    """The id of a special token by its STRING, from the installed tokenizer.json.

    A tokenizer_config can name `bos_token` / `eos_token` and never give the id
    (Hy-MT2: `<|startoftext|>` with no bos_token_id), and the engine needs the
    integer. tokenizer.json has both: the added_tokens list and the base vocab.
    """
    if not token or not isinstance(token, str):
        return None
    tj = Path(target) / "tokenizer.json"
    try:
        t = json.loads(tj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for a in t.get("added_tokens", []) or []:
        if a.get("content") == token and isinstance(a.get("id"), int):
            return a["id"]
    v = (t.get("model") or {}).get("vocab")
    if isinstance(v, dict) and isinstance(v.get(token), int):
        return v[token]
    if isinstance(v, list):
        for i, ent in enumerate(v):
            if isinstance(ent, (list, tuple)) and ent and ent[0] == token:
                return i
    return None


def _gguf_vocab_size(target) -> int:
    """The installed model.gguf's own vocabulary size, or 0 when unavailable."""
    gguf = Path(target) / "model.gguf"
    if not gguf.is_file():
        return 0
    try:
        inv = read_gguf_inventory(str(gguf), limit_mb=32)
        return len((inv[0] if inv else {}).get("tokenizer.ggml.tokens") or [])
    except Exception:
        return 0


def _tokenizer_vocab_size(target) -> int:
    """The installed tokenizer.json's vocabulary size (base + added tokens)."""
    path = Path(target) / "tokenizer.json"
    if not path.is_file():
        return 0
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        model = cfg.get("model") or {}
        return len(model.get("vocab") or {}) + len(cfg.get("added_tokens") or [])
    except Exception:
        return 0


def _json_dict(path):
    """A JSON object from a config file, or {} when missing/unreadable."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}


# End-of-turn / end-of-sequence control tokens. Only these join the stop set:
# a reasoning model DOES emit tokens like <think> mid-stream, and stopping on
# those would cut the answer off. An extra end token it never emits is harmless.
_END_TOKEN_RE = re.compile(r"eos|eot|eom|end|stop|turn", re.IGNORECASE)


def _is_end_token(name):
    return isinstance(name, str) and bool(_END_TOKEN_RE.search(name))


def _token_string(value):
    """The string an HF token field holds -- a bare string or a {"content": ...}."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _end_token_strings(doc):
    """End-token STRINGS named by an HF config dict.

    An id is only meaningful inside the vocabulary that defined it; a token
    NAME travels between a GGUF's vocabulary and its base repo's. `eos_token`
    is always included; additional special tokens are included only when
    their name says they end a turn (so <think> is never mistaken for a stop
    token). `bos_token` is deliberately NOT here: the BOS id going into the
    eos array is the "BOS where the EOS belongs" bug -- the engine would stop
    on the beginning of a message and the real end-of-turn token goes on
    generating past its boundary.
    """
    if not isinstance(doc, dict):
        return set()
    out = set()
    eos = _token_string(doc.get("eos_token"))
    if eos:
        out.add(eos)
    for v in doc.get("additional_special_tokens") or []:
        name = _token_string(v) if isinstance(v, dict) else v
        if _is_end_token(name):
            out.add(name)
    return out


def _bos_token_strings(doc):
    """The bos-token STRING a config names, if any (for resolving its id)."""
    return set(filter(None, (_token_string(doc.get("bos_token")),)) if isinstance(doc, dict) else ())


def _end_token_ids(target):
    """Ids of end-of-turn tokens in the installed tokenizer.json's added_tokens.

    These ids are in the INSTALLED vocabulary, so unlike a base repo's raw ids
    they stay correct when a GGUF carries a different vocabulary. Listing an
    extra end token the model never emits is harmless; missing one makes it
    generate past the turn boundary.
    """
    tj = _json_dict(Path(target) / "tokenizer.json")
    return {a["id"] for a in (tj.get("added_tokens") or [])
            if isinstance(a, dict) and isinstance(a.get("id"), int)
            and _is_end_token(a.get("content"))}


def _gguf_control_strings(target):
    """Control-token strings from the GGUF's own tokenizer header (types 2/3/4)."""
    gguf = Path(target) / "model.gguf"
    if not gguf.is_file():
        return set()
    try:
        inv = read_gguf_inventory(str(gguf), limit_mb=32)
    except Exception:
        return set()
    kv = inv[0] if inv else {}
    tokens = kv.get("tokenizer.ggml.tokens") or []
    types = kv.get("tokenizer.ggml.token_type") or []
    return {tok for i, tok in enumerate(tokens)
            if _is_end_token(tok) and (types[i] if i < len(types) else 1) in (2, 3, 4)}


def _eos_ids_in(doc):
    """eos ids from a config dict, whichever spelling HF used (int or array)."""
    if not isinstance(doc, dict):
        return set()
    v = doc.get("eos_token_id")
    if isinstance(v, int):
        return {v}
    if isinstance(v, list):
        return {int(x) for x in v if isinstance(x, int)}
    return set()


def normalize_tokenizer_config(target, repo, bases, modelscope=False, force=False):
    """The engine stops on / filters only the ids in tokenizer_config.json.
    The GGUF header's declared eos and the generation-side configs
    (generation_config, config.json) decide the stop set when either speaks --
    unioning the tokenizer-side lists too would stop on message separators
    (gpt-oss's <|end|> ends an analysis message, not the turn). Only when
    neither source names an eos do the tokenizer-side sweeps apply: the
    installed tokenizer's own end tokens, tokenizer_config, special_tokens_map,
    added_tokens and the GGUF header's control tokens. Extra control tokens
    the model will never emit are harmless in that fallback; a missing one
    makes it generate past the turn boundary.

    A GGUF may carry a vocabulary that differs from its base repo's (Bonsai's
    248k vs Qwen3.5's ~150k). A raw id from the base config then names a
    DIFFERENT token here (the wrong-stop / repetition-loop bug), so ids from
    other files are translated by token STRING through the installed
    tokenizer before being added. When the vocabularies match, raw ids are
    unioned as before (Gemma 4's <turn|> 106 lives only in generation_config).

    `force` (the --refresh path) re-fetches the sidecar configs from the repo
    and the base chain instead of reusing an installed/old copy.
    """
    tc = target / "tokenizer_config.json"
    if not tc.is_file():
        return
    cfg = json.loads(tc.read_text(encoding="utf-8"))
    # A token NAMED but not numbered: resolve the id from tokenizer.json BEFORE any
    # early return, so a repo that has the tokenizer but no generation_config still
    # gets its ids (Hy-MT2: `<|startoftext|>` with no bos_token_id).
    _ids_fixed = False
    for _tok_key, _id_key in (("bos_token", "bos_token_id"), ("eos_token", "eos_token_id")):
        if cfg.get(_id_key) is not None:      # a null id is a MISSING id, not a set one
            continue
        _tok = cfg.get(_tok_key)
        if isinstance(_tok, dict):
            _tok = _tok.get("content")
        _tid = token_id_of(target, _tok) if isinstance(_tok, str) else None
        if _tid is None and (Path(target) / "model.gguf").is_file():
            # The GGUF's own metadata names the ids (Hy-MT2: bos 127958, and the
            # string <|startoftext|> is not in tokenizer.json's vocab to look up).
            inv = read_gguf_inventory(str(Path(target) / "model.gguf"), limit_mb=32)
            _kv = inv[0] if inv else {}
            _gg = _kv.get(f"tokenizer.ggml.{_id_key}")
            if isinstance(_gg, int):
                _tid = _gg
        if _tid is not None:
            cfg[_id_key] = [_tid] if _id_key == "eos_token_id" else _tid
            _ids_fixed = True
    if _ids_fixed:
        # persist BEFORE the need_eos/need_bos early return: a repo whose only gap was
        # the id (Hy-MT2's null bos_token_id) has nothing left to fetch, and returning
        # without writing left the engine to refuse the model.
        tc.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    need_bos = cfg.get("bos_token") is not None and "bos_token_id" not in cfg

    # generation_config.json from the install, the repo and the base chain.
    # A local-directory install passes the dir as `repo`; fetching an HF id
    # from it is meaningless, and gated bases may have nothing to offer.
    gc = target / "generation_config.json"
    repo_gen = None
    if not Path(repo).is_dir():
        try:
            repo_gen = fetch_from_repo(repo, "generation_config.json", gc, modelscope=modelscope,
                                       force=force)
        except Exception:
            repo_gen = None
    base_gens = []
    for b in bases:
        try:
            base_gens.append(fetch_from_repo(b, "generation_config.json", gc, modelscope=modelscope,
                                             force=force))
        except Exception:
            base_gens.append(None)
    gen_docs = [_json_dict(p) for p in [gc, repo_gen] + base_gens if p and Path(p).is_file()]
    picked_gen = next((d for d in gen_docs if isinstance(d.get("eos_token_id"), list) or
                       (need_bos and isinstance(d.get("bos_token_id"), int))), {})
    mcfg = _json_dict(target / "config.json")
    conf_docs = [mcfg, mcfg.get("text_config") or {}]

    # special_tokens_map.json and added_tokens.json name control tokens but
    # are never copied into the model dir (the engine does not read them).
    # Read them from the install and the base chain in a temp dir so they do
    # not become part of the install.
    control_docs = [cfg] + gen_docs + conf_docs
    added_names = set()
    with tempfile.TemporaryDirectory(prefix="oflm-control-") as td:
        td = Path(td)

        def _docs_for(name):
            out = []
            installed = target / name
            if installed.is_file():
                out.append(_json_dict(installed))
            for i, b in enumerate(bases):
                dest = td / f"{i}-{name}"
                try:
                    got = fetch_from_repo(b, name, dest, modelscope=modelscope, force=force)
                except Exception:
                    got = None
                if got and Path(got).is_file():
                    doc = _json_dict(got)
                    out.append(doc)
                    if name == "added_tokens.json":
                        added_names.update(k for k, v in doc.items()
                                           if _is_end_token(k) and isinstance(v, int))
            return out

        control_docs += _docs_for("special_tokens_map.json")
        control_docs += _docs_for("added_tokens.json")

    control_names = added_names | _gguf_control_strings(target)
    for d in control_docs:
        control_names |= _end_token_strings(d)

    # One read of tokenizer.json for all the name -> id translations: a large
    # vocab can be tens of MB, and models name hundreds of control tokens.
    tj = _json_dict(Path(target) / "tokenizer.json")
    name_to_id = {}
    for a in (tj.get("added_tokens") or []):
        if (isinstance(a, dict) and isinstance(a.get("content"), str)
                and isinstance(a.get("id"), int)):
            name_to_id.setdefault(a["content"], a["id"])
    _vocab = (tj.get("model") or {}).get("vocab") or {}
    if isinstance(_vocab, dict):
        for k, v in _vocab.items():
            if isinstance(k, str) and isinstance(v, int):
                name_to_id.setdefault(k, v)
    elif isinstance(_vocab, list):
        # Unigram form ([piece, score] pairs, index = id) -- what an SPM
        # extraction writes; ids are the list positions.
        for i, ent in enumerate(_vocab):
            if isinstance(ent, (list, tuple)) and ent and isinstance(ent[0], str):
                name_to_id.setdefault(ent[0], i)

    gguf_vocab = _gguf_vocab_size(target)
    installed_vocab = _tokenizer_vocab_size(target)
    vocab_mismatch = bool(gguf_vocab and installed_vocab and gguf_vocab != installed_vocab)

    # What ends generation is decided by the FILE and the generation configs, not
    # by unioning every end-shaped name in sight. tokenizer_config's own eos list
    # (and the tokenizer.json/GGUF control-token sweeps below) name message
    # separators as well as turn ends: upstream gpt-oss lists <|end|> (200007)
    # there, and stopping on it cuts generation off after the analysis message,
    # before the final channel. The GGUF header declares the one true eos
    # (tokenizer.ggml.eos_token_id); generation_config/config.json declare the
    # model's generation stops (llama3's <|eot|>, gemma's <turn|>). Those two
    # sources are the authority when either speaks; the tokenizer-side sweeps
    # are the fallback for installs neither reaches.
    gguf_eos = None
    if (Path(target) / "model.gguf").is_file():
        try:
            inv = read_gguf_inventory(str(Path(target) / "model.gguf"), limit_mb=32)
        except Exception:
            inv = None
        v = (inv[0] if inv else {}).get("tokenizer.ggml.eos_token_id")
        if isinstance(v, int):
            gguf_eos = v
    gen_eos = set()
    if not vocab_mismatch:
        for d in gen_docs + conf_docs:
            gen_eos |= _eos_ids_in(d)
    else:
        # A size difference alone does not prove the vocabularies differ (the
        # counters count added tokens differently across formats, and flagged
        # identical vocabs as mismatched -- which then dropped id-only
        # generation stops like llama3's <|eot_id|> 128009, so turns leaked
        # their end token into the stream). Per id, identity is provable: when
        # the GGUF's token at that id is the same string as the installed
        # tokenizer's, the raw id names the same token in both vocabularies.
        gguf_tokens = []
        if (Path(target) / "model.gguf").is_file():
            try:
                _inv2 = read_gguf_inventory(str(Path(target) / "model.gguf"), limit_mb=32)
            except Exception:
                _inv2 = None
            gguf_tokens = ((_inv2[0] if _inv2 else {}) or {}).get("tokenizer.ggml.tokens") or []
        inv_name = {v: k for k, v in name_to_id.items()}
        for d in gen_docs + conf_docs:
            for nm in _end_token_strings(d):
                tid = name_to_id.get(nm)
                if tid is not None:
                    gen_eos.add(tid)
            for gid in _eos_ids_in(d):
                if gid < len(gguf_tokens) and inv_name.get(gid) == gguf_tokens[gid]:
                    gen_eos.add(gid)
    if gguf_eos is not None or gen_eos:
        eos_ids = set(gen_eos)
        if gguf_eos is not None:
            eos_ids.add(gguf_eos)
        et = _token_string(cfg.get("eos_token"))
        if et is not None and name_to_id.get(et) is not None:
            eos_ids.add(name_to_id[et])
        # Turn-end tokens the installed tokenizer itself declares: correct ids by
        # construction (same vocabulary), and the only stop source for GGUF-only
        # repos whose base chain offers no generation_config (llama3's <|eot_id|>
        # lives there). The vocabulary is deliberately turn-end-shaped --
        # eot/im_end/end_of_turn/end_of_text -- NOT bare "end": harmony's
        # <|end|> is a message separator mid-turn and must never join this set
        # (the GGUF's own eos, <|return|>, covers gpt-oss's turn end).
        for a in (tj.get("added_tokens") or []):
            if isinstance(a, dict) and isinstance(a.get("id"), int) \
                    and re.search(r"eot|im_end|end_of_turn|end_of_text|turn_end|endoftext",
                                  a.get("content") or "", re.IGNORECASE):
                eos_ids.add(a["id"])
    else:
        # The installed tokenizer's own control-token ids and every control token
        # NAME from any source (resolved into this vocabulary) are always safe to
        # add -- even when the base repo's raw ids are not.
        eos_ids = _eos_ids_in(cfg) | _end_token_ids(target)
        for name in control_names:
            tid = name_to_id.get(name)
            if tid is not None:
                eos_ids.add(tid)
    if vocab_mismatch:
        log("[INFO] GGUF vocabulary differs from the installed tokenizer; merging "
            "control tokens by name, not by the base repo's ids")

    merged_eos = sorted(eos_ids)
    changed = []
    if merged_eos != sorted(set(cfg.get("eos_token_id") or [])):
        cfg["eos_token_id"] = merged_eos
        changed.append("eos")
    if need_bos:
        bos_id = None
        if not vocab_mismatch:
            b = picked_gen.get("bos_token_id")
            if isinstance(b, int):
                bos_id = b
            if bos_id is None:
                for d in conf_docs:
                    if isinstance(d.get("bos_token_id"), int):
                        bos_id = d["bos_token_id"]
                        break
        if bos_id is None:
            # Translate a named bos token from any config into this vocabulary.
            names = _bos_token_strings(cfg)
            for d in control_docs:
                names |= _bos_token_strings(d)
            for name in names:
                tid = name_to_id.get(name)
                if tid is not None:
                    bos_id = tid
                    break
        if bos_id is not None:
            cfg["bos_token_id"] = bos_id
            changed.append("bos")
    if not changed:
        return
    tc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log("[INFO] merged control-token ids into tokenizer_config.json (union of "
        "tokenizer.json end tokens / config.json / generation_config.json / the GGUF)")


def _parse_base_model_frontmatter(text):
    """base_model id(s) from already-read README.md frontmatter text."""
    lines = text.splitlines()
    # the frontmatter: the first "---" ... "---" block at the top
    if not lines or lines[0].strip() != "---":
        return []
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return []
    bases = []
    in_base = False
    for line in lines[1:end]:
        s = line.strip()
        if s.startswith("base_model:"):
            in_base = True
            v = s[len("base_model:"):].strip()
            if v:
                bases.append(v)
        elif in_base and s.startswith("- "):
            bases.append(s[2:].strip())
        elif in_base and s and not s.startswith("-"):
            in_base = False
    out = []
    for b in bases:
        b = re.sub(r"^\[\[|\]\]$", "", b).strip("\"' ")
        # "org/name (size)" style suffixes occasionally appear
        b = re.sub(r"\s*\(.*$", "", b).strip()
        if b and "/" in b and b not in out:
            out.append(b)
    return out


def readme_base_model(repo_id, modelscope=False):
    """The base model id(s) from the repo's README.md YAML frontmatter.

    GGUF-quant repos (mradermacher etc.) carry no tokenizer/config files, but
    their model card names the original model, whose repo has everything. The
    field is `base_model:` either inline (`[[Org/Name]]` wikilink form or
    plain) or a `- Org/Name` list (merge lineages; the first entry is the
    closest to the quantized checkpoint).

    When ``repo_id`` is a local directory holding a README.md (a local-dir
    install of a quantized model), the frontmatter is parsed from disk so the
    same base_model crawl applies without touching the network.
    """
    local = Path(repo_id)
    if local.is_dir() and (local / "README.md").is_file():
        try:
            return _parse_base_model_frontmatter(
                (local / "README.md").read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return []
    url = (f"https://www.modelscope.ai/models/{repo_id}/resolve/master/README.md" if modelscope
           else f"https://huggingface.co/{repo_id}/raw/main/README.md")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=_hf_headers()), timeout=60) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:
        return []
    return _parse_base_model_frontmatter(text)


def readme_base_chain(repo_id, modelscope=False, max_depth=3):
    """All base models reachable by climbing README frontmatter, in order.

    A quant repo names its finetune; the finetune names ITS base; only the
    base carries the tokenizer/config files. Each level is tried in order, so
    the closest repo wins per file. Cycles and repeats are visited once, and
    the climb stops after max_depth levels -- every level is a network fetch.
    """
    ordered, seen, frontier = [], set(), [repo_id]
    for _ in range(max_depth):
        nxt = []
        for repo in frontier:
            if repo in seen:
                continue
            seen.add(repo)
            for base in readme_base_model(repo, modelscope):
                if base not in seen and base not in ordered:
                    ordered.append(base)
                    nxt.append(base)
        frontier = nxt
        if not frontier:
            break
    return ordered


def peek_config_dict(repo_id, modelscope=False, bases=(), local_dirs=()):
    """config.json contents for detection only (family/size guesses), or None.

    Local files first (the install dir, an HF/MS cache snapshot): no network.
    Then the repo itself, then its base-model chain -- stock quant repos carry
    no config, but the checkpoint they quantize does. Nothing here is
    installed; the real fetch happens later and is verified there."""
    for local in local_dirs:
        if not local:
            continue
        cfg = Path(local) / "config.json"
        if cfg.is_file():
            try:
                return load_json(cfg)
            except Exception:
                pass
    try:
        with tempfile.TemporaryDirectory(prefix="oflm-add-peek-") as tmp:
            dest = Path(tmp) / "config.json"
            for repo in [repo_id, *bases]:
                if not repo:
                    continue
                try:
                    got = fetch_from_repo(repo, "config.json", dest,
                                          modelscope=modelscope, force=True)
                except Exception:
                    got = None
                if got:
                    try:
                        return load_json(got)
                    except Exception:
                        return None
    except Exception:
        pass
    return None


def fetch_from_repo(repo_id, fname, dest, modelscope=False, force=False):
    """One auxiliary file from another repo (local HF cache first, then remote).

    Returns the local path, or None if the file is not available."""
    if dest.is_file() and not force:
        return dest
    snapshot = ms_cache_snapshot(repo_id) if modelscope else hf_cache_snapshot(repo_id)
    src = (snapshot / fname) if snapshot else None
    if src and src.is_file():
        shutil.copyfile(src, dest)
        return dest
    if modelscope:
        tree = ms_file_tree(repo_id)[1]
        if fname not in tree:
            return None
        meta = tree[fname]
        url = f"https://www.modelscope.ai/models/{repo_id}/resolve/master/{fname}"
        headers, sha, size = _ms_headers(), (meta.get("Sha256") or "").lower() or None, meta.get("Size") or None
    else:
        entries = {e.get("path"): e for e in hf_file_tree(repo_id)}
        if fname not in entries:
            return None
        lfs = entries[fname].get("lfs") or {}
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        headers, sha, size = None, lfs.get("oid"), lfs.get("size") or entries[fname].get("size")
    dest.parent.mkdir(parents=True, exist_ok=True)
    download_file(url, dest, expected_size=size, expected_sha=sha, verify=True)
    return dest


def download_file(url, dest, expected_size=None, expected_sha=None, verify=True, quiet=False,
                  headers=None):
    req = urllib.request.Request(url, headers=headers if headers is not None else _hf_headers())
    tmp = str(dest) + ".part"
    written = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        length = int(resp.headers.get("Content-Length") or 0)
        total = expected_size or length or 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
            if total and not quiet:
                pct = int(written * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    log(f"    {pct:3d}% ({written/1e9:.2f} GB / {total/1e9:.2f} GB)")
                    last_pct = pct
    if expected_size and written != expected_size:
        os.unlink(tmp)
        raise SystemExit(f"Size mismatch for {dest.name}: got {written}, expected {expected_size}")
    if expected_sha and verify:
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        if h.hexdigest() != expected_sha:
            os.unlink(tmp)
            raise SystemExit(f"sha256 mismatch for {dest.name}")
    os.replace(tmp, dest)


def _gguf_remote_map(gguf_name, available):
    """{installed name: source repo name} for a GGUF set, siblings included."""
    try:
        return {dest: remote for remote, dest in gguf_install_pairs(gguf_name, available)}
    except ValueError:
        return {"model.gguf": gguf_name}


def fetch_assets(repo_id, target, modelscope=False, verify=True, force=False, quiet=False,
                 gguf_name=None, want=None, keep=None):
    """Populate target/ with the model files; returns the list of files present.

    With gguf_name set (the GGUF-direct path) the wanted set is the tokenizer
    files plus that GGUF SET. A split export's part 1 lands as model.gguf and
    every later part lands beside it as model.gguf-NNNNN-of-NNNNN, which is the
    form GgufFile maps as one logical model. Otherwise the default is ALL_FILES;
    an explicit `want` list overrides it (used by the NPU-embedding path, which
    fetches a safetensors checkpoint, not model.q4nx).

    `keep` names installed files that are never overwritten, even with
    `force=True` -- the `--refresh` path re-fetches everything else while the
    weights (model.gguf and its shards, model.q4nx, ...) stay untouched."""
    keep = keep or set()
    obtained = []
    target.mkdir(parents=True, exist_ok=True)
    domain = None
    entries = {}
    if modelscope:
        domain, entries = ms_file_tree(repo_id)
    if gguf_name:
        if not modelscope:
            for e in hf_file_tree(repo_id):
                p = e.get("path")
                if p:
                    entries[p] = e
        gguf_map = _gguf_remote_map(gguf_name, entries)
        # `want` adds files a GGUF repo needs beyond the chat set -- the
        # NPU-embedding checkpoint's vocab.txt and 1_Pooling/config.json.
        want_list = list(dict.fromkeys(
            [f for f in GGUF_FILES if f != "model.gguf"] + list(gguf_map)
            + GGUF_OPTIONAL + (want or [])))
    else:
        gguf_map = {}
        want_list = want if want is not None else ALL_FILES
    if modelscope:
        for fname in want_list:
            remote = gguf_map.get(fname, fname)
            if remote not in entries:
                continue
            dest = target / fname
            if dest.is_file() and (fname in keep or not force):
                obtained.append(fname)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            meta = entries[remote]
            expected_size = meta.get("Size") or None
            expected_sha = (meta.get("Sha256") or "").lower() or None
            if not quiet:
                gb = f" ({expected_size / 1e9:.2f} GB)" if expected_size else ""
                label = remote if remote != fname else fname
                log(f"Downloading {label}{gb} from ModelScope ({domain})...")
            download_file(
                f"https://{domain}/models/{repo_id}/resolve/master/{remote}",
                dest,
                expected_size=expected_size,
                expected_sha=expected_sha,
                verify=verify,
                quiet=quiet,
                headers=_ms_headers(),
            )
            obtained.append(fname)
        return obtained

    # Hugging Face: local cache first, then the tree API. Keep nested paths too
    # (e.g. 1_Pooling/config.json for NPU-embedding models).
    if not entries:
        for e in hf_file_tree(repo_id):
            p = e.get("path")
            if p:
                entries[p] = e
    for fname in want_list:
        remote = gguf_map.get(fname, fname)
        if remote not in entries:
            continue
        dest = target / fname
        if dest.is_file() and (fname in keep or not force):
            obtained.append(fname)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        lfs = entries[remote].get("lfs") or {}
        expected_sha = lfs.get("oid")
        expected_size = lfs.get("size") or entries[remote].get("size")
        label = remote if remote != fname else fname
        log(f"Downloading {label} ({expected_size/1e9:.2f} GB)...")
        download_file(
            f"https://huggingface.co/{repo_id}/resolve/main/{remote}",
            dest,
            expected_size=expected_size,
            expected_sha=expected_sha,
            verify=verify,
            quiet=quiet,
        )
        obtained.append(fname)
    return obtained


def copy_from_dir(src_dir, target, force=False, gguf_name=None, want=None, keep=None):
    # `keep` (the --refresh path): installed files that are never overwritten,
    # even with force=True -- the weights stay while the rest is rebuilt.
    keep = keep or set()
    src_dir = Path(src_dir)
    if gguf_name:
        available = [str(p.relative_to(src_dir)) for p in src_dir.rglob("*.gguf")]
        gguf_map = _gguf_remote_map(gguf_name, available)
        want_list = list(dict.fromkeys(
            [f for f in GGUF_FILES if f != "model.gguf"] + list(gguf_map)
            + GGUF_OPTIONAL + (want or [])))
    else:
        gguf_map = {}
        want_list = want if want is not None else ALL_FILES
    obtained = []
    for fname in want_list:
        src = src_dir / gguf_map.get(fname, fname)
        if src.is_file():
            dest = target / fname
            if dest.is_file() and (fname in keep or not force or src.resolve() == dest.resolve()):
                obtained.append(fname)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() or dest.is_symlink():
                dest.unlink()
            shutil.copy2(src, dest)
            obtained.append(fname)
    return obtained


# ---------------------------------------------------------------- registry

def size_from_tag(tag):
    """Registry 'size' (bytes) from the tag size marker, e.g. '3b' -> 3000000000,
    '9b-claude-4.8' -> 9000000000, '0.8b' -> 800000000."""
    m = re.match(r".*:(\d+(?:\.\d+)?)b\b", tag, flags=re.IGNORECASE)
    if not m:
        return None
    return int(float(m.group(1)) * 1_000_000_000)


def estimate_size(config_path):
    try:
        cfg = load_json(config_path)
    except Exception:
        return None
    return estimate_size_dict(cfg)


def estimate_size_dict(cfg):
    """Registry 'size' (bytes) from an already-parsed config.json dict.

    A VLM nests the decoder's geometry under `text_config` (Qwen3.5's published form,
    and every VLM derivative of it), so the top level alone says nothing -- which is how
    `Atomic-Germ/GRaPE-1.5-TEST-DONTDL` (a Qwen3.5-4B behind a joke name) ended up with
    no size at all. Read the text tower when there is one, exactly as the recipes do.
    """
    if not isinstance(cfg, dict):
        return None
    try:
        tc = cfg.get("text_config")
        c = tc if isinstance(tc, dict) else cfg
        hidden = c.get("hidden_size")
        layers = c.get("num_hidden_layers")
        if not hidden or not layers:
            return None
        intermediate = c.get("intermediate_size")
        per_layer = 12 * hidden * hidden
        if intermediate:
            per_layer += 3 * hidden * intermediate
        total = per_layer * layers + 2 * hidden * (c.get("vocab_size") or hidden)
        return max(int(round(total / 1e9 * 2) / 2 * 1e9), 1_000_000_000)
    except Exception:
        return None


# safetensors dtype -> bytes per parameter. An index's `metadata.total_size` is in
# BYTES, so the dtype is what turns it into a parameter count.
DTYPE_BYTES_PER_PARAM = {"float32": 4.0, "float16": 2.0, "bfloat16": 2.0,
                         "float8_e4m3fn": 1.0, "float8_e5m2": 1.0,
                         "int8": 1.0, "uint8": 1.0}

# A real model is at least ~100M parameters. Below that the file is a fixture or a
# truncated header, and its tensor list is a worse clue than its byte size.
MIN_PLAUSIBLE_PARAMS = 1e8


def safetensors_params(cfg, repo, modelscope=False, local_dirs=(), tree=None):
    """Parameter count from a repo's safetensors index, or None.

    `model.safetensors.index.json` carries the exact byte total of every shard, and the
    config's dtype says how many bytes a parameter is: that is the real count, not an
    estimate from the geometry. Only an install-time tag/kernel hint -- the weights are
    verified by hash.
    """
    want = "model.safetensors.index.json"
    idx = None
    for d in local_dirs:
        if d and (Path(d) / want).is_file():
            try:
                idx = load_json(Path(d) / want)
            except Exception:
                idx = None
            break
    if idx is None and repo and (tree is None or want in root_file_names(tree)):
        try:
            with tempfile.TemporaryDirectory(prefix="oflm-add-st-") as tmp:
                got = fetch_from_repo(repo, want, Path(tmp) / want,
                                      modelscope=modelscope, force=True)
                if got:
                    idx = load_json(got)
        except Exception:
            idx = None
    total = ((idx or {}).get("metadata") or {}).get("total_size")
    dtype = None
    if isinstance(cfg, dict):
        tc = cfg.get("text_config")
        dtype = (cfg.get("torch_dtype")
                 or (tc.get("torch_dtype") if isinstance(tc, dict) else None)
                 or cfg.get("dtype"))
    bpp = DTYPE_BYTES_PER_PARAM.get(str(dtype))
    if not total or not bpp:
        return None
    return total / bpp


def size_from_set_name(name):
    """The size marker of the kernel set that serves a model ('Qwen3.5-4B-NPU2' -> '4b').

    The geometry already matched, so the set's size IS this model's size -- and it is the
    one signal that needs no extra read at all.
    """
    size, _rest = _extract_size(_strip_npu2(name or ""))
    return size


def model_size_token(cfg=None, gguf_source=None, st_params=None, gguf_bytes=None,
                     quant=None, set_name=None):
    """The tag's size marker from the model's own NUMBERS, never its name.

    In order of exactness, each skipped when its source is absent:
      1. a GGUF's tensors -- every parameter is in the header, so this is the count;
      2. a safetensors index over the dtype's bytes per parameter;
      3. the config's geometry (a VLM's text tower included);
      4. the GGUF's byte size over the quant's bytes per parameter -- last because it is
         the noisy one: a K-quant file mixes formats and an embedded tokenizer is not
         weights, which is how a 1.5B model got tagged 4.4b;
      5. the kernel set that serves it -- the geometry matched, so its size is this
         model's size.

    A count below MIN_PLAUSIBLE_PARAMS is not a model (a fixture, a truncated header),
    and the next source is used instead: a 72-parameter file must not be tagged "0b".
    """
    if gguf_source:
        n = gguf_params(gguf_source)
        if n and n >= MIN_PLAUSIBLE_PARAMS:
            return size_token_from_bytes(n)
    if st_params and st_params >= MIN_PLAUSIBLE_PARAMS:
        return size_token_from_bytes(st_params)
    if cfg:
        est = estimate_size_dict(cfg)
        if est:
            return size_token_from_bytes(est)
    if gguf_bytes and quant:
        tok = gguf_size_token(gguf_bytes, quant)
        if tok:
            return tok
    return size_from_set_name(set_name)


def size_token_from_bytes(num_bytes):
    """A tag size marker ('4.4b', '0.3b') from a byte count, or None."""
    if not num_bytes:
        return None
    return f"{round(num_bytes / 1e9, 1):g}b"


# Bytes per parameter for the GGUF quants the open kernels ingest, used to
# guess a registry size for repos whose names carry no size marker. Only an
# install-time tag/kernel-matching hint (logged as a guess); the real weights
# are verified by hash, never by this number.
GGUF_BYTES_PER_PARAM = {
    "Q4_0": 0.5625,
    "Q4_1": 0.625,
    "Q5_0": 0.6875,
    "Q5_1": 0.75,
    "Q8_0": 1.0625,
    "Q4_K": 0.5625,
    "Q6_K": 0.8125,
}


def gguf_size_token(gguf_bytes, quant):
    """A tag size marker from a GGUF's byte size and quant family, or None."""
    bpp = GGUF_BYTES_PER_PARAM.get(quant)
    if not gguf_bytes or not bpp:
        return None
    return size_token_from_bytes(gguf_bytes / bpp)


def gguf_byte_size(repo, modelscope, local_dir, cache_dir, gguf_name, tree):
    """On-disk or listed byte size of the chosen GGUF SET, or None.

    A split quant's bytes are the sum of every part; a part-1 header alone says
    nothing about the model's size. Local files (install dir, HF/MS cache
    snapshot) stat first: no network. Otherwise sizes come from the repo tree
    already fetched for the GGUF scan."""
    if isinstance(tree, dict):
        available = list(tree.keys())
    elif isinstance(tree, list):
        available = [e.get("path") for e in tree if e.get("path")]
    else:
        available = []
    for d in (local_dir, cache_dir):
        if d is not None and Path(d).is_dir():
            # Installed siblings end in `-NNNNN-of-NNNNN` WITHOUT a .gguf
            # suffix, so a `*.gguf` glob would not see them.
            available += [str(p.relative_to(d)) for p in Path(d).rglob("*") if p.is_file()]
    try:
        pairs = gguf_install_pairs(gguf_name, available)
    except ValueError:
        pairs = [(gguf_name, "model.gguf")]
    total = 0
    found = 0
    for name, installed in pairs:
        size = None
        for d in (local_dir, cache_dir):
            if d is None:
                continue
            for candidate in (name, installed):
                cand = Path(d) / candidate
                try:
                    if cand.is_file():
                        size = cand.stat().st_size
                        break
                except OSError:
                    pass
            if size is not None:
                break
        if size is None:
            try:
                if modelscope and isinstance(tree, dict):
                    size = (tree.get(name) or {}).get("Size")
                elif isinstance(tree, list):
                    for entry in tree:
                        if entry.get("path") == name:
                            size = (entry.get("lfs") or {}).get("size") or entry.get("size")
                            break
            except Exception:
                pass
        if size:
            total += int(size)
            found += 1
    return total if found else None


def link_npue_design(system_prefixes, user_root, design_family, force=False, quiet=False):
    """Symlink the NPU-embedding design set (compiled kernels, keyed by GEMM
    geometry) into the user's xclbins so the NpuEmbeddings engine can find it at
    <xclbin_prefix>/xclbins/<npue_design_family>/gemm_rtp/design.json.

    The design sets ship under one of the system xclbin roots (e.g.
    /usr/local/share/oflm/xclbins); this mirrors the family-kernel symlink the
    chat models get, so an `oflm-add` install needs no manual step to run on NPU."""
    src = None
    for p in system_prefixes:
        cand = Path(p) / "xclbins" / design_family
        if (cand / "gemm_rtp" / "design.json").is_file():
            src = cand
            break
    if src is None:
        if not quiet:
            log(f"[WARN] No npue design set for '{design_family}' under any system "
                 "xclbin root; the engine can pack the container but will not run on "
                 "NPU without it. Build it with npu_offload/gemm_rtp/build.ps1.")
        return
    _link_one(user_root, design_family, str(src), force, quiet)


def link_whisper_set(model_dir, system_prefixes, model_name, force=False, quiet=False):
    """Symlink the open whisper_gemm set into <model_dir>/open_kernels so the
    open whisper engine finds it (whisper_kernels.json + design.json), keyed by
    the template model name exactly where export_whisper_kernels.py writes it:
    <xclbin_root>/xclbins/<model_name>/open_kernels.

    This mirrors link_npue_design: the kernel set ships under a system xclbin
    root and the install links it, so a whisper GGUF install needs no manual
    step to transcribe on NPU."""
    src = None
    for p in system_prefixes:
        cand = Path(p) / "xclbins" / model_name / "open_kernels"
        if (cand / "whisper_kernels.json").is_file() or (cand / "design.json").is_file():
            src = cand
            break
    if src is None:
        if not quiet:
            log(f"[WARN] No open whisper set for '{model_name}' under any system "
                "xclbin root; the engine cannot transcribe without it. Build it with "
                "open_kernels/export_whisper_kernels.py.")
        return
    _link_one(Path(model_dir), "open_kernels", str(src), force, quiet)


def build_entry(base_entry, dir_name, files, size):
    # Deep copy: the new entry shares no nested objects with the registry it
    # was seeded from, so stamping details below cannot corrupt the curated
    # entry it was derived from (a shallow dict() copy once leaked
    # details.format/family back into the overlay's template entry).
    entry = copy.deepcopy(base_entry) if base_entry else {}
    entry["name"] = dir_name
    entry["files"] = list(files)
    entry["url"] = ""
    entry["file_url"] = ""
    entry["ms_url"] = ""
    entry.setdefault("max_prefill_len", 4096)
    entry.setdefault("default_context_length", 8192)
    entry.setdefault("oflm_min_version", "0.9.45")
    entry.setdefault("details", {}).setdefault("format", "NPU2")
    if size:
        entry["size"] = size
    entry["vlm"] = any(f.startswith("vision") for f in files)
    return entry


def register(
    entry: dict,
    settings_path: Path,
    system_registry: dict,
    force: bool = False,
    name_override: str | None = None,
    tag: str | None = None,
) -> str:
    """Register a model in the user's settings.json (not model_list.json).

    Returns the tag the model was registered under.
    Raises SystemExit on collision (without force/name_override).

    ``tag`` is the tag derived in main() from the repo name (including
    --tag); it is used as-is. Reconstructing a tag from the entry metadata
    would be wrong: build_entry() carries no ``type`` and its ``size`` is a
    numeric byte count, not the tag suffix -- such an entry would register
    as ``unknown:3000000000``.
    """
    # Hold the same lock the C++ SettingsLock takes, for the whole
    # read-modify-write: two concurrent `oflm add`s (or an add racing a
    # `config set`) would otherwise both read the old document and the
    # second atomic rename would silently drop the first one's changes.
    with _settings_lock(settings_path):
        # Load user settings (create if missing)
        if settings_path.exists():
            with open(settings_path) as f:
                settings = json.load(f)
        else:
            settings = {
                "version": 1,
                "defaults": {},
                "settings": {},
                "models": {},
            }

        # Determine tag: --name wins, then the tag derived in main();
        # the entry-metadata fallback exists for callers without a derived
        # tag (the tests).
        model_type = entry.get("type", "unknown")
        size = entry.get("size", "unknown")
        final_tag = name_override or tag or f"{model_type}:{size}"

        if ":" in final_tag:
            model_type, size = final_tag.split(":", 1)

        # Collision check: shipped registry -- on the FINAL destination tag,
        # and unconditionally. Checking only when --name was absent let
        # `--name qwen3.8:27b` write a user entry that shadows the shipped
        # one through the merged overlay. Exceptions: the NPU-embedding flow
        # deliberately re-installs the template design under its shipped tag
        # (the engine routes by that exact tag), and a supported Whisper GGUF
        # install may reuse its corresponding template shipped Whisper tag.
        shipped_entry = (system_registry.get("models", {})
                         .get(model_type, {}).get(size))
        if shipped_entry is not None:
            shipped_details = shipped_entry.get("details") or {}
            same_npue_design = (
                entry.get("npue_design_family")
                and shipped_entry.get("npue_design_family")
                and entry["npue_design_family"] == shipped_entry["npue_design_family"]
            )
            same_whisper = (
                shipped_details.get("family") in WHISPER_FAMILIES
                and shipped_entry.get("asr")
                and (entry.get("details") or {}).get("family") == shipped_details.get("family")
            )
            if not same_npue_design and not same_whisper:
                raise SystemExit(
                    f"Model {final_tag} already exists in the shipped registry. "
                    f"Use --name to install under a different name."
                )

        # Collision check: user settings
        if (model_type in settings.get("models", {}) and
            size in settings["models"][model_type]):
            if not force:
                raise SystemExit(
                    f"Model {final_tag} is already installed. Use --force to overwrite."
                )

        # Write complete entry to settings.models
        settings.setdefault("models", {}).setdefault(model_type, {})[size] = entry

        # Ensure parent directory exists
        settings_path.parent.mkdir(parents=True, exist_ok=True)

        # Save atomically
        save_json_atomic(settings_path, settings)

    return final_tag


# ------------------------------------------------------------------- xclbins

def _link_one(user_root, name, target, force, quiet):
    """Create symlink user_root/name -> target, reusing it when already correct.

    The junction fallback covers Windows, where directory symlinks need a
    privilege only admin / developer mode grants; _make_dir_link tries it.
    """
    link = user_root / name
    if link.exists() or link.is_symlink():
        # resolve() covers a junction too, which does not answer to readlink
        if link.resolve() == Path(target).resolve():
            if not quiet:
                log(f"[INFO] xclbins link already in place: {link}")
            return
        if link.is_symlink():
            link.unlink()
        elif force:
            shutil.rmtree(link)
        else:
            raise SystemExit(
                f"{link} already exists and is not a symlink. Remove it or pass --force."
            )
    if not _make_dir_link(link, target):
        detail = ("On Windows, directory symlinks need the privilege granted only to "
                  "admins / developer mode, and the junction fallback also failed."
                  if os.name == "nt" else
                  "Check that the parent directory is writable and the target exists.")
        raise SystemExit(f"Could not link {link} -> {target}. {detail}")
    if not quiet:
        log(f"[INFO] Linked xclbins: {link} -> {target}")


def link_xclbins(system_root, user_root, dir_name, source_name, force=False, quiet=False):
    if not source_name:
        if not quiet:
            log("[WARN] No xclbin source; skipping symlink. Pass --xclbin-from NAME to link an template model's kernels.")
        return
    src = system_root / source_name
    if not src.is_dir():
        # A set built by `oflm add` itself lands in the tree's src/xclbins, not in the
        # installed tree: link the one that exists rather than warning about the one
        # that does not.
        tree = tree_xclbins()
        if tree and (tree / source_name).is_dir():
            src = tree / source_name
    if not src.is_dir():
        if not quiet:
            log(f"[WARN] Template model has no xclbins directory: {source_name}")
        return
    user_root.mkdir(parents=True, exist_ok=True)
    target = str(src)
    # Link under the installed model directory name (used by per-model engine
    # lookups that resolve kernels by the model's directory).
    _link_one(user_root, dir_name, target, force, quiet)
    # Also link under the kernel family/source name. open_embedding's NPU matmul
    # probe looks the matmul kernels up by the family directory (e.g.
    # Embedding-Gemma-300M-OpenNPU2), not by the model directory name, so the
    # family-named link is what makes the NPU path discoverable.
    if source_name != dir_name:
        _link_one(user_root, source_name, target, force, quiet)


# -------------------------------------------------------------- open kernels
#
# Closed kernels are per template model; open kernel sets are per ModelSpec --
# the shape plus the per-role weight format. Two shape-identical models (a
# fine-tune, a distill) share one set. The engine finds a set at
# OFLM_OPEN_KERNELS_DIR, then <model dir>/open_kernels, then
# <xclbins root>/<model name>/open_kernels (open_qwen36::Engine::find_kernels).
# We link into the model directory: it is the one root that does not depend on
# how OFLM_XCLBIN_PATH happens to be set.

def open_kernels_checkout():
    """An `open_kernels/` directory holding recipes/spec.py, or None.

    Looked for at $OPEN_KERNELS_DIR, then next to this checkout (oflm-add lives
    in <repo>/utilities/oflm-add), then under the working directory.
    """
    candidates = []
    env = os.environ.get("OPEN_KERNELS_DIR")
    if env:
        candidates.append(Path(env))
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "open_kernels")
    candidates.append(Path.cwd() / "open_kernels")
    for c in candidates:
        if (c / "recipes" / "spec.py").is_file():
            return c
    return None


def model_spec_hash(model_dir):
    """(spec_hash, note) for an installed model directory; (None, why) on failure.

    The spec is derived the way the recipes do it: from the model's own
    weights where it has them (a GGUF's own metadata) and from config.json
    plus the tokenizer's real vocab otherwise (the model.q4nx safetensors
    header gives the per-role weight format; no weight byte is read).
    """
    spec = model_spec(model_dir)
    if spec is None:
        return None, ("no spec for this model (no open_kernels/recipes checkout, "
                      "or a shape they do not know)")
    return spec.spec_hash(), "spec from the model's own metadata"


def kernel_set_spec_hash(kernel_dir):
    """The manifest's spec_hash for a kernel set directory, or None."""
    try:
        return load_json(Path(kernel_dir) / "manifest.json").get("spec_hash")
    except Exception:
        return None


def find_open_kernels(spec_hash, roots, dir_name):
    """The installed open kernel set whose manifest matches `spec_hash`.

    Roots are xclbins directories (<root>/<model>/open_kernels). A set sitting
    under this model's own name wins; otherwise the first match in root order.
    Returns (Path, source model name) or (None, None).
    """
    if not spec_hash:
        return None, None
    matches = []
    for root in roots:
        if not root or not Path(root).is_dir():
            continue
        for model in sorted(Path(root).iterdir()):
            k = model / "open_kernels"
            if not (k / "manifest.json").is_file():
                continue
            if kernel_set_spec_hash(k) == spec_hash:
                matches.append((k, model.name))
    for k, name in matches:
        if name == dir_name:
            return k, name
    return matches[0] if matches else (None, None)


def _make_dir_link(link, target):
    """Symlink `link` -> `target`; a junction where symlinks need a privilege
    Windows only grants to admins / developer mode. True on success."""
    try:
        # A fresh install has no user xclbins directory yet; os.symlink does
        # not create parents, and the resulting FileNotFoundError used to be
        # misreported as a Windows junction-privilege failure on Linux.
        Path(link).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(target), str(link), target_is_directory=True)
        return True
    except (OSError, NotImplementedError, AttributeError):
        pass
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return True
    except Exception:
        return False


def _link_target(link, target):
    """What the link should point at: a relative path when the two live in
    the same tree, the absolute path otherwise.

    A link from a model directory to a kernel set is inside one tree (a dev
    checkout, or an install), and a relative one survives the tree being
    moved or copied -- an absolute one does not, and a link that points at
    the machine the tree came from is a link to nowhere. When the two are
    in different trees (a user directory and an install prefix), the
    absolute path is the honest one.
    """
    target = Path(target).resolve()
    try:
        common = Path(os.path.commonpath([Path(link).parent.resolve(), target]))
    except ValueError:          # different drives on Windows
        return target
    if str(common) == common.anchor:  # the root: nothing in common but "/"
        return target
    try:
        return Path(os.path.relpath(target, Path(link).parent.resolve()))
    except ValueError:
        return target


def link_open_kernels(model_dir, kernel_dir, force=False, quiet=False):
    """Put the chosen kernel set where find_kernels looks for this model.

    True when <model dir>/open_kernels resolves to `kernel_dir`.
    """
    kernel_dir = Path(kernel_dir).resolve()
    link = Path(model_dir) / "open_kernels"
    if link.exists() and link.resolve() == kernel_dir:
        if not quiet:
            log(f"[INFO] open kernels already in place: {link}")
        return True
    if link.is_symlink() or link.exists():
        if not (force or link.is_symlink()):
            raise SystemExit(
                f"{link} already exists and is not a link. Remove it or pass --force."
            )
        try:
            if link.is_symlink() or link.is_file():
                link.unlink()
            else:
                shutil.rmtree(link)
        except OSError as e:
            log(f"[WARN] could not replace {link}: {e}")
            return False
    target = _link_target(link, kernel_dir)
    if _make_dir_link(link, target):
        if not quiet:
            log(f"[INFO] Linked open kernels: {link} -> {target}")
        return True
    why = ("Windows symlinks need developer mode or admin" if os.name == "nt"
           else "check that the parent directory is writable and the target exists")
    log(f"[WARN] Could not link {link} -> {target} ({why}). Run oflm with:")
    log(f'           OFLM_OPEN_KERNELS_DIR="{kernel_dir}"')
    return False


def model_spec(model_dir):
    """The ModelSpec for an installed model directory, or None (no recipes
    checkout, or a shape they do not know).

    A GGUF-direct model is described by ITS OWN weights. The repo's
    config.json is a claim about the model the repo was built from, and for a
    fine-tune that is often the BASE: empero-ai/Qwen3.8-9B-Distill-GGUF
    ships no config.json at all, and the one its README names (the base's)
    says 32 layers where the file has 33. The geometry that decides which
    kernels serve the model is the file's; the config.json is the fallback for
    a model that has no GGUF.
    """
    root = open_kernels_checkout()
    if root is None:
        return None
    added = str(root)
    inserted = added not in sys.path
    if inserted:
        sys.path.insert(0, added)
    try:
        from recipes.load import spec_from_model_dir
        from recipes.spec import ModelSpec
        gguf = Path(model_dir) / "model.gguf"
        if gguf.is_file():
            try:
                inv = read_gguf_inventory(str(gguf))
                if inv:
                    names = [x[0] if isinstance(x, (list, tuple)) else x for x in inv[1]]
                    spec = ModelSpec.from_gguf_metadata(inv[0], inv[1])
                    # the tokenizer's id count (the logits above it are undefined)
                    try:
                        spec = dataclasses.replace(spec, real_vocab=spec_from_model_dir(Path(model_dir)).real_vocab)
                    except Exception:
                        pass
                    return spec
            except Exception:
                pass
        return spec_from_model_dir(Path(model_dir))
    except Exception:
        return None
    finally:
        if inserted:
            try:
                sys.path.remove(added)
            except ValueError:
                pass


def sibling_spec(base_spec, model_spec):
    """The spec a sibling kernel set's manifest is written for.

    The BASE's compiled geometry -- widths, head layout and `vocab` (the
    row count the head kernel was built for) -- with the MODEL's own loop,
    tokenizer and HOST-SIDE rope law: its depth, its layer sequence, the id
    count the logits are masked at, and its rope theta/local theta (the
    cos/sin table is built host-side from the manifest, so the model's own
    frequencies belong in its manifest even though the kernels are the base's).

    `vocab` is the field that must NOT come from the model. A set built for a
    padded vocabulary serves a narrower head (the pack zero-fills the rest), but
    the head kernel's band count and split are compiled from the SET's row count;
    writing the model's own here would hand the engine a band count the compiled
    kernel does not have.
    """
    import dataclasses
    # `extra` is not hashed, and the manifest's `hf_config_check` is built from it: LFM2
    # publishes its FFN width before transformers' two-thirds adjustment (12288 where the
    # kernels run 8192), and Granite records whether its multiplier was folded. Those are
    # facts about THIS model's config, so the model's own keys win over the base's -- with
    # the base's filling anything the model does not state.
    return dataclasses.replace(base_spec, num_layers=model_spec.num_layers,
                               layer_types=tuple(model_spec.layer_types),
                               real_vocab=model_spec.real_vocab,
                               rope_theta=model_spec.rope_theta,
                               rope_local_theta=model_spec.rope_local_theta,
                               extra={**base_spec.extra, **model_spec.extra})


def sibling_open_kernels(model_dir, roots, quiet=False, prefer=None):
    """A kernel set for this model built from the kernels of an installed set
    that serves the same GEOMETRY, with a manifest for THIS model.

    The kernels are width-keyed: the depth is the manifest's business (the
    layer loop it drives), so a fine-tune of a different depth runs on the base
    model's kernels -- only the manifest differs. A model whose shape no
    installed set covers needs a build; a model whose DEPTH differs does not,
    and asking for a rebuild here would put a kernel build between the user and
    a model that runs today.

    The manifest is the BASE set's spec with this model's own loop: its depth,
    its layer sequence, its tokenizer's id count and its host-side rope law
    (theta/local theta -- the cos/sin table is host-built from the manifest).
    Everything else stays the
    base's, and `vocab` most of all -- that is the row count the head kernel was
    COMPILED for, not a property of the model (the pack zero-fills the rows past
    the model's own). Writing the model's own vocab here would hand the engine a
    band count the compiled kernel does not have.

    The sibling set is a directory of the base's kernel files (hard-linked
    where the filesystem allows it) plus that manifest, and it is what the model
    links to. Returns the directory, or None.
    """
    spec = model_spec(model_dir)
    if spec is None:
        return None
    want = spec.kernel_hash()
    # The preferred base first: the set the GGUF gate picked (the freshest one
    # with the f32-scale twins), so the sibling carries them too.
    manifests = []
    if prefer:
        manifests.append(Path(prefer) / "manifest.json")
    for root in roots:
        if not root:
            continue
        manifests += sorted(Path(root).glob("*/open_kernels/manifest.json"))
    for m in manifests:
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
            s = d.get("spec")
            if not s:
                continue
            ModelSpec = _model_spec_class()
            if ModelSpec is None:
                continue
            base_spec = ModelSpec.from_dict(s)
            if base_spec.serves(spec) is not None:
                continue
        except Exception:
            continue
        base = m.parent
        out = Path(model_dir) / "open_kernels"
        try:
            if out.exists() and not out.is_symlink():
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            for f in base.rglob("*"):
                if not f.is_file():
                    continue
                rel = f.relative_to(base)
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(f, dst)                    # the same bytes, no copy
                except OSError:
                    shutil.copy2(f, dst)
            from recipes.manifest import manifest
            # The base set's spec (the compiled geometry, `vocab` included) with this
            # model's own loop and tokenizer bound. `want` above is the same for both,
            # so the only fields that can differ are the ones the manifest is for.
            own = sibling_spec(base_spec, spec)
            (out / "manifest.json").write_text(json.dumps(manifest(own), indent=1) + "\n",
                                               encoding="utf-8")
        except Exception as exc:
            if not quiet:
                log(f"[WARN] could not build the sibling kernel set: {exc}")
            return None
        if not quiet:
            log(f"[INFO] open kernels: {out} (the kernels of {base.parent.name}, "
                f"with this model's own manifest -- same geometry, "
                f"{spec.num_layers} layers)")
        return out
    return None


def setup_open_kernels(model_dir, dir_name, roots, override=None, force=False, quiet=False, prefer=None):
    """Find and link the open kernel set for this model; say which and why."""
    if override:
        kernel_dir = Path(override)
        if not (kernel_dir / "manifest.json").is_file():
            raise SystemExit(f"--open-kernels {kernel_dir} has no manifest.json")
        log(f"[INFO] open kernels: {kernel_dir} (--open-kernels)")
        return link_open_kernels(model_dir, kernel_dir, force=force, quiet=quiet)

    spec_hash, note = model_spec_hash(model_dir)
    if not spec_hash:
        if not quiet:
            log(f"[INFO] No open-kernel spec for this model ({note}); closed kernels only.")
        return False
    if prefer and kernel_set_spec_hash(prefer) == spec_hash:
        kernel_dir, source = Path(prefer), Path(prefer).parent.name
    else:
        kernel_dir, source = find_open_kernels(spec_hash, roots, dir_name)
    if kernel_dir:
        log(f"[INFO] open kernels from '{source}': its manifest spec_hash matches "
            f"this model's ({spec_hash[:19]})")
        return link_open_kernels(model_dir, kernel_dir, force=force, quiet=quiet)
    # No set was built for this shape exactly. The kernels are width-keyed, so
    # a set that serves the same geometry does: only the manifest (the layer
    # loop) differs, and it is written here -- no build, no kernel set to
    # export, nothing for the user to run.
    sibling = sibling_open_kernels(model_dir, roots, quiet=quiet, prefer=prefer)
    if sibling:
        return True
    checkout = open_kernels_checkout()
    script = (checkout / "export_qwen36_kernels.py") if checkout else Path("open_kernels/export_qwen36_kernels.py")
    log(f"[INFO] No installed open kernel set has spec_hash {spec_hash[:19]}; "
        "the closed kernels stay in charge. Build one with:")
    log(f'           python "{script}" --model-dir "{model_dir}"')
    return False


# ---------------------------------------------------------------------- main

# --------------------------------------------------------------- vision.json
#
# Some containers ship a vision tower and none of the numbers needed to read it.
# Qwen3-VL-4B-Instruct-NPU2 is the one that found this: no `vision_config`, no
# `image_token_id`, no `mrope_section`. Most of the tower's geometry falls out of
# the weight file's own tensor shapes, but two numbers never do -- the attention
# head count (qkv is [3 * hidden, hidden] at any split) and which blocks the
# deepstack mergers hang off -- and neither does the decoder's M-RoPE section.
#
# They cannot be added to config.json. `pull` compares every registry-listed file
# against a REMOTE manifest's byte count and treats a difference as a truncated
# download, so an edited config.json is silently replaced -- on this model that is
# a 4 GB re-pull. vision.json is not in that list, so it survives.
#
# The durable fix is `q4nx-build` writing the keys into the container it converts,
# which is Atomic-Germ's call; see .claude/plans/draft-issue-71-comment.md.

VISION_DEFAULTS = {
    # keyed by the container's own directory name
    "Qwen3-VL-4B-Instruct-NPU2": {
        "vision_heads": 16,
        "vision_deepstack_indexes": [5, 11, 17],
        "rope_scaling": {"rope_type": "default",
                         "mrope_section": [24, 20, 20],
                         "mrope_interleaved": True},
    },
}


def write_vision_sidecar(target, dir_name, quiet=False):
    """Write vision.json when the container declares a tower but omits how to read it.

    Never overwrites one that is already there, and never writes for a container
    whose config.json carries a vision_config -- those describe themselves.
    """
    cfg_path = Path(target) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return
    if not isinstance(cfg, dict) or "vision_model_weight" not in cfg:
        return                                   # not a VLM container
    if cfg.get("vision_config"):
        return                                   # it describes itself
    side = Path(target) / "vision.json"
    if side.exists():
        if not quiet:
            log(f"[INFO] vision.json already present: {side}")
        return
    known = VISION_DEFAULTS.get(dir_name)
    if known is None:
        if not quiet:
            log(f"[WARN] {dir_name} ships a vision tower but no vision_config, and there is no "
                f"known entry for it. Images will be refused until {side} names "
                f"vision_heads and vision_deepstack_indexes (see the model's published config).")
        return
    body = dict(known)
    body["_note"] = (f"What {dir_name} omits. config.json cannot hold this: pull re-fetches any "
                     f"registry-listed file whose size changes. Written by oflm-add.")
    side.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    if not quiet:
        log(f"[INFO] Wrote {side} ({dir_name} carries no vision_config)")
# ------------------------------------------------------- GGUF introspection
#
# Stock quant repos (bartowski/*-GGUF and friends) ship ONLY the GGUFs: no
# config, no tokenizer, and a README whose base_model is often a gated repo
# (meta-llama/* answers 403 anonymously). Two stdlib-only readers make that
# installable anyway:
#
#   1. read_gguf_inventory: header + KV + tensor infos from a byte prefix
#      (Range request for remotes, head read for local files). Verifies the
#      chosen file's tensor types are ones the NPU packers ingest AND match
#      the filename claim -- the Q4_0_4_4 trap (ik_llama matmul shuffles
#      misread as Q4_0) becomes a loud refusal instead of silent garbage.
#   2. extract_tokenizer_from_gguf: tokenizer.json + tokenizer_config.json +
#      chat_template.jinja from the GGUF's embedded tokenizer, the last
#      resort when every base repo is unreachable or gated.
#
# ggml type numbers (llama.cpp ggml.h; cross-checked with
# src/gguf/gguf_file.hpp -- only metadata parsing needs these).
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4",
    32: "Q4_0_4_8", 33: "Q4_0_8_8",
    # llama.cpp b11556+ integer/ternary quants. Bonsai's standard Q2_0
    # packing uses type 42; PQ2_0/PTQ1_0 (Prism fork-only) use 142/143 and
    # are deliberately NOT listed -- they have no upstream decode law.
    41: "Q1_0", 42: "Q2_0",
    # MXFP4 (39): GPT-OSS's experts first (the gx pack ops read the nibbles raw),
    # but every family's tensors ride the generic requant path too (pools.cpp).
    39: "MXFP4",
}
# Tensor types the NPU packers ingest (pools.cpp std_perm_gguf for the
# quants, put/pack_norm for the small float weights).
GGUF_ENGINE_TYPES = {"F32", "F16", "BF16", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                     "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "MXFP4"}


class _GgufTruncated(Exception):
    """The byte prefix ends mid-structure; fetch more or give up."""


class _GgufCursor:
    def __init__(self, buf):
        self.buf = buf
        self.off = 0

    def _take(self, n, what):
        if self.off + n > len(self.buf):
            raise _GgufTruncated(f"ends inside {what}")
        out = self.buf[self.off:self.off + n]
        self.off += n
        return out

    def u8(self):
        return self._take(1, "u8")[0]

    def u16(self):
        return struct.unpack("<H", self._take(2, "u16"))[0]

    def u32(self):
        return struct.unpack("<I", self._take(4, "u32"))[0]

    def u64(self):
        return struct.unpack("<Q", self._take(8, "u64"))[0]

    def i8(self):
        return struct.unpack("<b", self._take(1, "i8"))[0]

    def i16(self):
        return struct.unpack("<h", self._take(2, "i16"))[0]

    def i32(self):
        return struct.unpack("<i", self._take(4, "i32"))[0]

    def i64(self):
        return struct.unpack("<q", self._take(8, "i64"))[0]

    def f32(self):
        return struct.unpack("<f", self._take(4, "f32"))[0]

    def f64(self):
        return struct.unpack("<d", self._take(8, "f64"))[0]

    def bool(self):
        return self.u8() != 0

    def string(self):
        # surrogateescape preserves non-UTF8 token bytes round-trip exactly.
        return self._take(self.u64(), "string").decode("utf-8", "surrogateescape")

    def value(self, typ):
        readers = {0: self.u8, 1: self.i8, 2: self.u16, 3: self.i16,
                   4: self.u32, 5: self.i32, 6: self.f32, 7: self.bool,
                   10: self.u64, 11: self.i64, 12: self.f64}
        if typ == 8:
            return self.string()
        if typ == 9:
            etyp, count = self.u32(), self.u64()
            if etyp == 8:
                return [self.string() for _ in range(count)]
            return [self.value(etyp) for _ in range(count)]
        try:
            return readers[typ]()
        except KeyError:
            raise ValueError(f"unknown GGUF metadata type {typ}")


def parse_gguf_inventory(buf):
    """(kv, [(name, type_number, dims)]) from a GGUF header prefix.
    Raises _GgufTruncated when the prefix ends mid-structure, ValueError on
    a bad magic/version. Tensor DATA is never touched."""
    cur = _GgufCursor(buf)
    if cur._take(4, "magic") != b"GGUF":
        raise ValueError("not a GGUF file (bad magic)")
    version = cur.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = cur.u64(), cur.u64()
    kv = {}
    for _ in range(n_kv):
        key = cur.string()
        typ = cur.u32()
        kv[key] = cur.value(typ)
    tensors = []
    for _ in range(n_tensors):
        name = cur.string()
        n_dims = cur.u32()
        dims = [cur.u64() for _ in range(n_dims)]
        tensors.append((name, cur.u32(), dims))
        cur.u64()  # data offset; the payload itself is never read
    return kv, tensors


def gguf_prefix_bytes(source, limit):
    """First `limit` bytes of a local path or an https URL (Range).
    A server that ignores Range still yields a usable prefix: the read is
    capped either way. Returns b"" when nothing could be read."""
    if isinstance(source, Path) or (isinstance(source, str) and not source.startswith("http")):
        try:
            with open(source, "rb") as f:
                return f.read(limit)
        except OSError:
            return b""
    try:
        req = urllib.request.Request(source, headers={**_hf_headers(), "Range": f"bytes=0-{limit - 1}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = bytearray()
            while len(out) < limit:
                chunk = resp.read(min(1024 * 1024, limit - len(out)))
                if not chunk:
                    break
                out += chunk
            return bytes(out)
    except Exception:
        return b""


def _read_single_gguf_inventory(source, limit):
    buf = gguf_prefix_bytes(source, limit)
    if len(buf) < 24:
        return None
    try:
        return parse_gguf_inventory(buf)
    except (_GgufTruncated, ValueError):
        return None


def _split_sources(source, count):
    """Sibling paths/URLs for a split GGUF whose first part is `source`."""
    text = str(source)
    if text.startswith("http://") or text.startswith("https://"):
        leaf = text.rsplit("/", 1)[-1]
        names = gguf_shard_names(leaf, count=count)
        return [text[:-len(leaf)] + n for n in names]
    p = Path(source)
    try:
        available = [q.name for q in p.parent.iterdir()]
    except OSError:
        available = []
    names = gguf_shard_names(p.name, available=available, count=count)
    return [str(p.parent / Path(n).name) for n in names]


def read_gguf_inventory(source, limit_mb=32):
    """(kv, tensors) for a GGUF or a whole SPLIT set, or None when a header is
    unreachable. `source` is a local path or URL.

    Unsloth's big UD exports put the metadata in part 1 and the tensors in the
    later parts -- reading only the named file sees ZERO tensors and would tag a
    4-part model as empty. Every shard is parsed (a small prefix read) and the
    tensor tables are merged, while the first shard stays the metadata authority.
    """
    limit = int(limit_mb * 1024 * 1024)
    inv = _read_single_gguf_inventory(source, limit)
    if inv is None:
        return None
    kv, tensors = inv
    count = gguf_split_count(kv, str(source))
    if count <= 1:
        return inv
    merged = list(tensors)
    seen = {name for name, _, _ in tensors}
    # Unsloth's split.no is 0-based (0..count-1); llama.cpp's writer is 1-based.
    # The `-NNNNN-of-NNNNN` file name is authoritative for the order, so infer
    # the convention from whichever shard declares it first and require the
    # rest to agree.
    base = None
    first_no = kv.get("split.no")
    if first_no is not None:
        try:
            first_no = int(first_no)
        except (TypeError, ValueError):
            return None
        if first_no in (0, 1):
            base = first_no
    for shard, path in enumerate(_split_sources(source, count)[1:], 2):
        other = _read_single_gguf_inventory(path, limit)
        if other is None:
            return None                 # a half-read set is worse than no claim
        okv, otensors = other
        if str(okv.get("split.count", count)) != str(count):
            return None
        no = okv.get("split.no")
        if no is not None:
            try:
                no = int(no)
            except (TypeError, ValueError):
                return None
            if base is None:
                base = 0 if no == shard - 1 else 1 if no == shard else None
            if base is None or no != shard - 1 + base:
                return None
        for name, ty, dims in otensors:
            if name not in seen:
                seen.add(name)
                merged.append((name, ty, dims))
    return kv, merged


def gguf_params(gguf_source):
    """The parameter count from a GGUF's own tensors, or None.

    Every parameter is in the header, so this is the REAL count, not an estimate from
    the geometry -- which is what a repo named after its author's cat needs, and what
    the bytes-over-quant guess only approximates (a K-quant file mixes formats, and an
    embedded tokenizer is not weights: that guess tagged a 1.5B model 4.4b).
    """
    inv = read_gguf_inventory(gguf_source)
    if not inv:
        return None
    _kv, tensors = inv
    total = 0
    for _name, _type, dims in tensors:
        n = 1
        for d in dims:
            n *= int(d)
        total += n
    return total


def gguf_params_size_token(gguf_source):
    """A tag size marker from the GGUF's own tensors, or None (see gguf_params)."""
    n = gguf_params(gguf_source)
    return size_token_from_bytes(n) if n else None


def family_from_gguf_arch(gguf_source):
    """details.family from a GGUF's general.architecture, or None.

    The repo name is the primary signal (FAMILY_ALIASES); this covers repos
    whose names say nothing about the model (an arbitrary host of an
    embedding-gemma quant). Unreachable metadata yields None, not an error."""
    inv = read_gguf_inventory(gguf_source)
    arch = inv[0].get("general.architecture") if inv else None
    if not arch:
        return None
    arch = str(arch).strip().lower()
    if arch == "new":
        # llama.cpp's renamed BERT arch: the family is BERT iff the tensor
        # layout is BERT's (fused qkv pins it) -- decided by the tensors,
        # never by the string or the repo name.
        names = {str(t[0] if isinstance(t, (list, tuple)) else t) for t in inv[1]}
        if "token_embd.weight" in names and "blk.0.attn_qkv.weight" in names:
            return "bert"
        return None
    return GGUF_ARCH_FAMILIES.get(arch)


def family_from_config_dict(cfg):
    """details.family from a HuggingFace config.json dict, or None.

    model_type only, exact. An architecture class name must NOT be guessed from a
    substring: "Qwen3MoeForCausalLM" contains "qwen3", so a prefix probe routes a
    MoE to the dense recipe. Unknown shapes return None -- the caller asks for
    --family, or scores the recipes by geometry (build-new-family), never trusts
    a name."""
    if not isinstance(cfg, dict):
        return None
    model_type = cfg.get("model_type")
    if isinstance(model_type, str):
        lowered_type = model_type.strip().lower()
        # Vision-language checkpoints need their vision weights and their own
        # kernels; never fold one silently onto a text family. Unknown VL
        # shapes refuse here so the caller passes --family explicitly.
        if "vl" in lowered_type and lowered_type not in CONFIG_MODEL_FAMILIES:
            return None
        family = CONFIG_MODEL_FAMILIES.get(lowered_type)
        if family:
            return family
    return None


def verify_gguf_choice(source, gguf_name, claimed_family):
    """The chosen file holds types the engine can pack. Returns (ok, note):
    unreachable metadata warns and keeps the filename claim; a tensor type the
    packers cannot ingest refuses loudly. A name/type mismatch is a note, not a
    refusal -- the packer keys off the types it reads, not the name."""
    inv = read_gguf_inventory(source)
    if inv is None:
        return True, "metadata unreachable; installing on the filename claim"
    kv, tensors = inv
    unknown = sorted({t for _, t, _ in tensors if t not in GGML_TYPE_NAMES})
    if unknown:
        return False, f"unknown ggml tensor types {unknown}; refusing (see q4nx-build)"
    bad = sorted({GGML_TYPE_NAMES[t] for _, t, _ in tensors
                   if GGML_TYPE_NAMES[t] not in GGUF_ENGINE_TYPES})
    if bad:
        where = [n for n, t, _ in tensors if GGML_TYPE_NAMES.get(t) in bad]
        hint = ""
        if "-UD-" in str(gguf_name) or str(gguf_name).startswith("UD-"):
            # Unsloth's UD names are DYNAMIC MIXES: the title quant is only the
            # dominant type; sensitive tensors may be finer or coarser. A single
            # Q3_K / IQ3_S among Q5_K/Q8_0 is the usual reason a `_XL`/`_M`
            # export is refused while the uniform `Q6_K` of the same repo works.
            hint = (" Unsloth's UD quants are dynamic mixes: the name is the dominant "
                    "type, not every tensor. Try the uniform Q6_K / Q5_K_M of the same "
                    "model, or pass :Q6_K.")
        return False, (f"tensors use {'/'.join(bad)} "
                       f"(e.g. {where[0]}), which the NPU packers do not ingest "
                       "(have F32/F16/BF16/Q2_0/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K/MXFP4/"
                       "IQ4_NL/IQ4_XS)." + hint)
    # llama.cpp's quantizers MIX types by importance: the body at the named quant,
    # the output projection and the attention V at a finer one (a Q4_1 file holds
    # Q6_K beside its Q4_1; an IQ4_XS file holds Q5_K). So the name is a hint, not
    # a contract. When no tensor is of the claimed family, the name was wrong --
    # but the packer keys off the tensor types it reads, so a mis-named file still
    # packs correctly. Note it and go; the goal is to learn what works, not to
    # refuse a file whose contents are fine.
    quants = {GGML_TYPE_NAMES[t] for _, t, _ in tensors
               if GGML_TYPE_NAMES[t] not in ("F32", "F16", "BF16")}
    fams = {gguf_quant_family(q) for q in quants}
    arch = kv.get("general.architecture", "?")
    note = f"{len(tensors)} tensors ({arch}), quant {sorted(quants)}"
    if claimed_family and claimed_family not in fams:
        note = (f"{note} -- the name claims {claimed_family}, which is not among the "
                f"file's quant types; packing by the file's actual types")
    return True, note


def gguf_quant_from_header(source):
    """The dominant quant family of a GGUF's actual tensor types, or None.

    The name is a hint at best -- people name files `model-q4km.gguf` and expect
    them to work -- while the header names every tensor's ggml type, so this is
    the truth the packers will act on. The dominant family is the one with the
    most parameters (float rows are small weights, not the body quant); a
    float-only file names its float type."""
    inv = read_gguf_inventory(source)
    if not inv:
        return None
    _kv, tensors = inv
    weight = {}
    for _name, ty, dims in tensors:
        if ty not in GGML_TYPE_NAMES or GGML_TYPE_NAMES[ty] in ("F32", "F16", "BF16"):
            continue
        n = 1
        for d in dims:
            n *= int(d)
        weight[GGML_TYPE_NAMES[ty]] = weight.get(GGML_TYPE_NAMES[ty], 0) + n
    if not weight:
        flts = {GGML_TYPE_NAMES[ty] for _n, ty, _d in tensors if ty in GGML_TYPE_NAMES}
        return next((f for f in ("F32", "F16", "BF16") if f in flts), None)
    dominant = max(weight, key=weight.get)
    return gguf_quant_family(dominant) or dominant


def _bytes_to_unicode():
    """The GPT-2 byte mapping HF tokenizer.json files store BPE vocabs in.
    Printable bytes map to themselves; whitespace/controls map to U+0100 and
    up. Applied uniformly it is bijective over byte strings, so encode/decode
    round-trips exactly and the emitted file is self-consistent."""
    keep = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    table, extra = {}, 0x100
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(extra)
            extra += 1
    return table


def _map_token(raw, table):
    return "".join(table[b] for b in raw)


def _extract_spm_unigram(kv, tokens, scores, target, force=False):
    """Sentencepiece-style embedded tokenizer (merges absent, scores present)
    -> Unigram tokenizer.json at the GGUF's own token ids.

    llama.cpp encodes these with a priority-merge walk over the stored scores,
    which for BPE-converted files (llama2/3-era conversions, scores reaching
    -1e9) are cumulative merge costs, not log-probs: HF Unigram Viterbi over
    them shreds every word. Uniform scores make Viterbi fewest-pieces, which
    tracks the BPE segmentation the vocabulary was built for (measured: exact
    agreement with the HF tokenizer on ordinary text, round-trip exact).
    Files whose scores are genuine log-probs keep them. Ids are preserved by
    keeping every token in vocab order, specials included as added_tokens.
    """
    types = kv.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    if eos_id is None:
        raise RuntimeError("the GGUF names no eos token; fetch the tokenizer from the base repo")
    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    unk_id = next((i for i, t in enumerate(types) if t == 2),
                  kv.get("tokenizer.ggml.unknown_token_id"))
    if unk_id is None:
        unk_id = eos_id
    real_scores = bool(scores) and min(scores) >= -1000
    vocab = []
    added = []
    for i, tok in enumerate(tokens):
        typ = types[i] if i < len(types) else 1
        sc = float(scores[i]) if real_scores and i < len(scores) else -1.0
        if typ == 5:            # unused slot: keep the id, never let Viterbi pick it
            sc = -1e9
        vocab.append([tok, sc])
        if typ in (2, 3, 4):
            added.append({"id": i, "content": tok, "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False,
                          "special": True})
    bos_tok = tokens[bos_id] if isinstance(bos_id, int) and 0 <= bos_id < len(tokens) else None
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True))
    if add_bos and bos_tok:
        post = {"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": bos_tok, "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": bos_tok, "type_id": 0}},
                         {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": bos_tok, "type_id": 1}},
                         {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {bos_tok: {"id": bos_tok, "ids": [bos_id], "tokens": [bos_tok]}}}
    else:
        post = {"type": "TemplateProcessing",
                "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                         {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {}}
    tokenizer_json = {
        "version": "1.0",
        "truncation": None, "padding": None,
        "added_tokens": sorted(added, key=lambda t: t["id"]),
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
        "pre_tokenizer": None,
        "post_processor": post,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "Unigram", "unk_id": unk_id, "byte_fallback": True,
                  "vocab": vocab},
    }
    config_json = {
        "bos_token": bos_tok,
        "eos_token": tokens[eos_id] if 0 <= eos_id < len(tokens) else None,
        "unk_token": tokens[unk_id] if 0 <= unk_id < len(tokens) else None,
        "bos_token_id": bos_id,
        "eos_token_id": [eos_id],
        "add_bos_token": add_bos,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    template = kv.get("tokenizer.chat_template")
    if template:
        config_json["chat_template"] = template
    written = []
    for name, doc in (("tokenizer.json", tokenizer_json), ("tokenizer_config.json", config_json)):
        dest = target / name
        if dest.is_file() and not force:
            continue
        dest.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(name)
    if template:
        dest = target / "chat_template.jinja"
        if not dest.is_file() or force:
            dest.write_text(template if template.endswith("\n") else template + "\n", encoding="utf-8")
            written.append("chat_template.jinja")
    return written


def extract_tokenizer_from_gguf(gguf_path, target, force=False):
    """tokenizer.json + tokenizer_config.json + chat_template.jinja from the
    GGUF's embedded tokenizer. BPE (merges present) builds a BPE file;
    sentencepiece-style (scores present, no merges) builds a Unigram file at
    the same token ids (see _extract_spm_unigram). Anything else raises.
    Returns the written file names."""
    # The vocab KV dominates the prefix; grow until the tensor infos parse.
    buf, inv = b"", None
    with open(gguf_path, "rb") as f:
        for _ in range(4):  # 8/16/32/64 MB ceiling
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            buf += chunk
            try:
                inv = parse_gguf_inventory(buf)
                break
            except _GgufTruncated:
                continue
    if inv is None:
        raise RuntimeError("could not parse the GGUF metadata (truncated header?)")
    kv, _ = inv

    model = kv.get("tokenizer.ggml.model", "llama")
    tokens = kv.get("tokenizer.ggml.tokens")
    merges = kv.get("tokenizer.ggml.merges") or []
    if not tokens:
        raise RuntimeError("the GGUF carries no tokenizer.ggml.tokens; fetch the tokenizer from the base repo")
    if not merges:
        scores = kv.get("tokenizer.ggml.scores") or []
        if len(scores) == len(tokens):
            return _extract_spm_unigram(kv, tokens, scores, target, force=force)
        raise RuntimeError(
            f"the embedded tokenizer ({model}) has no merges (sentencepiece-style); "
            "a BPE tokenizer.json cannot be derived from it -- fetch the tokenizer "
            "from the base repo named in the GGUF repo's README")
    types = kv.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    table = _bytes_to_unicode()
    # GPT-2 byte-level BPE (Qwen, GPT-2, Llama-3) stores its vocab keys and
    # merges ALREADY byte-mapped (`\u0120` for the space). Re-mapping them a
    # second time turns every space-prefixed token into a nonsense pair of
    # U+0100+ code points, so the reconstructed tokenizer emits a control token
    # between every word. q4nx-build's converter reads these tokens directly;
    # do the same for this family.
    byte_level = model == "gpt2"

    def raw(i):
        return tokens[i].encode("utf-8", "surrogateescape")

    vocab, added, unk_content = {}, [], None
    for i, tok in enumerate(tokens):
        typ = types[i] if i < len(types) else 1
        if typ == 5:  # unused slot
            continue
        content = tok if byte_level else _map_token(raw(i), table)
        if typ in (2, 3, 4):  # unknown / control / user-defined specials
            added.append({"id": i, "content": content, "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False,
                          "special": True})
            if typ == 2:
                unk_content = content
            vocab[content] = i
        else:  # normal (1) and byte (6) tokens live in the BPE vocab
            vocab[content] = i
    hf_merges = []
    for m in merges:
        if byte_level:
            # Already "Ġ t" (the two byte-mapped tokens joined by a plain
            # space), exactly what a HF tokenizer.json merges entry is.
            if not m or " " not in m:
                continue
            hf_merges.append(m)
            continue
        raw_m = m.encode("utf-8", "surrogateescape")
        # Pairs join on ONE space; a side may itself hold 0x20, so split right.
        left, _, right = raw_m.decode("utf-8", "surrogateescape").rpartition(" ")
        if not _:
            continue
        a = _map_token(left.encode("utf-8", "surrogateescape"), table)
        b = _map_token(right.encode("utf-8", "surrogateescape"), table)
        hf_merges.append(f"{a} {b}")

    def tok_content(tid, default=None):
        if tid is None or not (0 <= tid < len(tokens)):
            return default
        return tokens[tid] if byte_level else _map_token(raw(tid), table)

    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    unk_id = kv.get("tokenizer.ggml.unknown_token_id")
    if eos_id is None:
        raise RuntimeError("the GGUF names no eos token; fetch the tokenizer from the base repo")
    eos_content = tok_content(eos_id)
    bos_content = tok_content(bos_id)
    if unk_content is None:
        unk_content = tok_content(unk_id, eos_content)
    template = kv.get("tokenizer.chat_template")

    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
    byte_level_no_trim = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False}
    tokenizer_json = {
        "version": "1.0",
        "truncation": None, "padding": None,
        "added_tokens": sorted(added, key=lambda t: t["id"]),
        "normalizer": byte_level,
        "pre_tokenizer": byte_level,
        "post_processor": byte_level_no_trim,
        "decoder": byte_level_no_trim,
        "model": {"type": "BPE", "dropout": None, "unk_token": unk_content,
                  "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": True, "byte_fallback": False,
                  "vocab": vocab, "merges": hf_merges},
    }
    config_json = {
        "bos_token": bos_content,
        "eos_token": eos_content,
        "unk_token": unk_content,
        "bos_token_id": bos_id,
        "eos_token_id": [eos_id],
        "add_bos_token": bool(kv.get("tokenizer.ggml.add_bos_token", True)),
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    if template:
        config_json["chat_template"] = template

    written = []
    for name, doc in (("tokenizer.json", tokenizer_json), ("tokenizer_config.json", config_json)):
        dest = target / name
        if dest.is_file() and not force:
            continue
        dest.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(name)
    if template:
        dest = target / "chat_template.jinja"
        if not dest.is_file() or force:
            dest.write_text(template if template.endswith("\n") else template + "\n", encoding="utf-8")
            written.append("chat_template.jinja")
    return written


def _bundle_layout(path):
    """The layout hash a bundle declares, or "" when the directory is not one."""
    man = Path(path) / "bundle.json"
    if not man.is_file():
        return ""
    try:
        return json.loads(man.read_text(encoding="utf-8")).get("layout", "")
    except (OSError, ValueError):
        return ""


def find_diffusion_kernels(layout, roots):
    """The kernel set a bundle needs: its own, or one under an xclbins root.

    A diffusion bundle names the kernel workload by a LAYOUT HASH (the stream specs it was
    built against), not by a model geometry, so the match is exact: a set built for another
    resolution or edit list is refused by the engine rather than run.
    """
    for root in roots:
        if not root:
            continue
        for m in sorted(Path(root).glob("*/open_kernels/diffusion_kernels.json")):
            try:
                d = json.loads(m.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if d.get("layout") == layout and d.get("complete"):
                return m.parent
    return None


def is_diffusion_dit(kv, tensors):
    """True when a GGUF is a diffusion transformer, not a language model.

    `general.architecture` is not reliable -- leejet's converter omits it entirely -- so the
    TENSORS decide: FLUX's double/single blocks and its two embedders exist in no
    language-model GGUF, and the pair is unmistakable.
    """
    if str((kv or {}).get("general.architecture", "")).lower() == "flux":
        return True
    names = {t[0] if isinstance(t, (list, tuple)) else t for t in (tensors or [])}
    return ("double_blocks.0.img_attn.qkv.weight" in names
            and "single_blocks.0.linear1.weight" in names)


# FLUX.2 [klein]'s DiT quant preference (Q8_0 first: near-lossless and half the size of
# BF16, measured 0.9946 correlation with the shipped bf16 bundle). The text path's
# GGUF_QUANT_PREFERENCE is about the q4_1 pool law; this one is about image quality.
DIT_QUANTS = ["Q8_0", "BF16", "F16", "Q5_1", "Q5_0", "Q4_1", "Q4_0"]


def _pick_dit_gguf(names, want=None):
    """The DiT file to peek at / convert. An explicit `:QUANT` request selects
    the matching file -- it must not skip the diffusion route, or a Flux repo
    given as `repo:Q4_1` falls into the text path, where arch `flux` has no
    recipe and the install refuses with a geometry it never had."""
    if want:
        cand = sorted(n for n in names if want.lower() in n.lower())
        return cand[0] if cand else None
    for q in DIT_QUANTS:
        cand = sorted(n for n in names if q.lower() in n.lower())
        if cand:
            return cand[0]
    return None


def dit_builder():
    """`export_bundle.py` when this install can build a bundle, else None.

    The diffusion conversion is a BUILD-machine job -- numpy, ml_dtypes, an 8 GB download and
    ~9 minutes of packing -- so it is not part of the runtime install. It is looked for in
    $OFLM_DIT_CHAIN, then beside this package (a source checkout, or a future install that
    ships it), and `oflm add` says exactly that when it is missing instead of failing deep
    inside a build.
    """
    cands = []
    env = os.environ.get("OFLM_DIT_CHAIN")
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve()
    for parent in here.parents:
        cands.append(parent / "dit-chain")
        cands.append(parent / "utilities" / "dit-chain")
    for c in cands:
        if (c / "export_bundle.py").is_file():
            return c / "export_bundle.py"
    return None


LORA_FILENAME = "pytorch_lora_weights.safetensors"


def _read_lora_config(directory):
    """A LoRA directory's config.json dict, or {} when it has none."""
    cfg = Path(directory) / "config.json"
    if cfg.is_file():
        try:
            return json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def _lora_meta_key(meta, *keys, default=None):
    for k in keys:
        if k in meta and meta[k] is not None:
            return meta[k]
    return default


def lora_base_model_size(meta):
    """'4b'/'9b' from a LoRA config's base_model, or None."""
    bm = _lora_meta_key(meta, "base_model", "_base_model")
    if not bm:
        return None
    m = re.search(r"(\d+)[bB]", str(bm))
    return m.group(1).lower() + "b" if m else None


def lora_overdrive_scale(meta):
    """The total scale at diffusers' default adapter_weight 1.0, or None.

    rsLoRA: alpha/sqrt(rank); standard peft: alpha/rank. This is what `load_lora_weights`
    applies at weight 1.0 -- the scale that overdrives a high-alpha LoRA. A LoRA whose config
    carries no alpha/rank is pre-scaled, so there is no such threshold (scale 1.0 is intent).
    """
    rank = _lora_meta_key(meta, "lora_rank", "r", "rank", "network_dim")
    alpha = _lora_meta_key(meta, "lora_alpha", "alpha", "network_alpha")
    if rank is None or alpha is None:
        return None
    try:
        r = float(rank)
        a = float(alpha)
    except (TypeError, ValueError):
        return None
    if not r:
        return None
    return a / math.sqrt(r) if meta.get("use_rslora") else a / r


def _pick_lora_safetensors(paths):
    """The LoRA's safetensors path from a repo's file paths, or None.

    A diffusers LoRA is one safetensors file. Prefer the standard
    `pytorch_lora_weights.safetensors`; otherwise the single `.safetensors` in the repo
    (whatever it is named). Several non-standard safetensors is a strange repo -> None.
    """
    st = [p for p in paths if p.endswith(".safetensors") and not p.endswith(".index.json")]
    if LORA_FILENAME in st:
        return LORA_FILENAME
    return st[0] if len(st) == 1 else None


def resolve_lora(lora_spec, modelscope=False, force=False):
    """A diffusers LoRA -> (safetensors path, config.json dict).

    A diffusers LoRA (what `pipe.load_lora_weights` reads) is one safetensors file -- usually
    `pytorch_lora_weights.safetensors`, but some repos name it otherwise, so the single
    `.safetensors` in the repo is taken as the LoRA. The config.json beside it is {} when the
    LoRA carries none (its keys then decide nothing about rank/alpha).
    """
    p = Path(lora_spec)
    if p.is_dir():
        st = sorted(f for f in p.glob("*.safetensors") if not f.name.endswith(".index.json"))
        if any(f.name == LORA_FILENAME for f in st):
            cand = p / LORA_FILENAME
        elif len(st) == 1:
            cand = st[0]
        else:
            cand = None
        if cand is None:
            raise SystemExit(
                f"{lora_spec}: cannot tell which file is the LoRA ({len(st)} .safetensors). "
                "A LoRA repo is one safetensors file.")
        return cand, _read_lora_config(p)

    try:
        if modelscope:
            _, tree = ms_file_tree(lora_spec)
            paths = list(tree.keys())
        else:
            paths = [e.get("path", "") for e in hf_file_tree(lora_spec)]
    except Exception as ex:
        raise SystemExit(f"{lora_spec}: could not list files ({ex})") from None
    name = _pick_lora_safetensors(paths)
    if name is None:
        st = sorted(p for p in paths if p.endswith(".safetensors") and not p.endswith(".index.json"))
        raise SystemExit(
            f"{lora_spec}: cannot tell which safetensors is the LoRA (several: "
            f"{', '.join(st[:6]) or 'none'}). A LoRA repo is one safetensors file.")
    dest = (Path.home() / ".cache" / "oflm" / "dit-lora"
            / lora_spec.replace("/", "--") / Path(name).name)
    got = fetch_from_repo(lora_spec, name, dest, modelscope=modelscope, force=force)
    if not got:
        raise SystemExit(f"{lora_spec}: could not fetch {name}")
    cfg = {}
    try:
        cfg_dest = dest.with_name("config.json")
        c = fetch_from_repo(lora_spec, "config.json", cfg_dest, modelscope=modelscope, force=force)
        if c:
            cfg = json.loads(c.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    return got, cfg


def _lora_slug(spec):
    slug = (Path(spec).name if Path(spec).is_dir() else spec.split("/")[-1])
    return re.sub(r"[^A-Za-z0-9._-]+", "-", slug).strip("-")


def _auto_tag(base_dir_name, slug):
    """'<bucket>-<slug>:<size>' from the base bundle's directory name, or None."""
    try:
        bucket, _, size = derive_tag(base_dir_name).rpartition(":")
        return f"{bucket}-{slug}:{size}" if bucket and size else None
    except SystemExit:
        return None


def lora_bake_script():
    """`lora_bake.py` (folds a LoRA into an installed bundle's weights), or None."""
    d = dit_builder()
    return d.parent / "lora_bake.py" if d is not None and (d.parent / "lora_bake.py").is_file() else None


def find_installed_klein_bundle(args, size_token=None):
    """An installed FLUX.2 [klein] bundle (a model dir with bundle.json), or None.

    Scores each klein bundle: a plain base (no "-lora-" in the name) wins over a LoRA'd one,
    and `size_token` (e.g. '4b' from the LoRA's base_model) breaks a tie between sizes.
    """
    root = models_root_dir(args.models_root)
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and (d / "bundle.json").is_file()]
    except OSError:
        return None
    scored = []
    for d in dirs:
        try:
            fam = json.loads((d / "bundle.json").read_text(encoding="utf-8")).get("family", "")
        except (OSError, ValueError):
            continue
        if "klein" not in fam.lower():
            continue
        score = (10 if "lora" not in d.name.lower() else 0) \
                + (1 if size_token and size_token in fam.lower() else 0)
        scored.append((score, d))
    return max(scored)[1] if scored else None


def find_dit_gguf(bundle_dir):
    """The cached FLUX DiT GGUF a bundle's DiT came from, or None.

    A bundle does not record its GGUF source, so this reads a sidecar written by
    install_diffusion_gguf, then falls back to scanning the dit-gguf cache for a file whose
    name matches the bundle's family size.
    """
    bundle_dir = Path(bundle_dir)
    sidecar = bundle_dir / "dit_gguf.json"
    if sidecar.is_file():
        try:
            rec = json.loads(sidecar.read_text(encoding="utf-8"))
            p = Path(rec.get("local", ""))
            if p.is_file():
                return p
        except (OSError, ValueError, TypeError):
            pass
    size = None
    try:
        fam = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8")).get("family", "")
        m = re.search(r"(\d+)[bB]", fam)
        if m:
            size = m.group(1).lower() + "b"
    except (OSError, ValueError):
        pass
    cache = Path.home() / ".cache" / "oflm" / "dit-gguf"
    ggufs = sorted(cache.glob("*.gguf")) if cache.is_dir() else []
    if size:
        cands = [g for g in ggufs if size in g.name.lower()]
        if cands:
            return cands[0]
    return ggufs[0] if ggufs else None


def install_lora(args, repo, local_dir, dir_name, modelscope):
    """`oflm add [<base>] --lora <lora>`: fold a LoRA into a FLUX.2 [klein] base at install.

    The base is one of three things, in order: an explicit local bundle directory, an
    explicit FLUX DiT GGUF repo (the normal diffusion path -- a full rebuild), or -- when
    neither is given -- the already-installed klein bundle (the quick path: only the DiT
    weights are repacked, everything else is reused). The merged model installs under a
    distinct directory/tag, auto-named from the base + LoRA unless --tag/--name overrides it.
    """
    lora, meta = resolve_lora(args.lora, modelscope=modelscope, force=args.force)
    scale = args.lora_scale
    slug = _lora_slug(args.lora)
    size_token = lora_base_model_size(meta)
    # a LoRA whose config names alpha/rank has a diffusers-default scale (alpha/sqrt(rank) for
    # rsLoRA) that overdrives at adapter_weight 1.0; a chosen scale at/above it is the collapse
    # case, so say so rather than leave it to a broken image.
    overdrive = lora_overdrive_scale(meta)
    if overdrive and scale >= overdrive:
        log(f"[WARN] --lora-scale {scale:g} is at/above this LoRA's diffusers default {overdrive:g} "
            f"(alpha/sqrt(rank)); that overdrives -- lower it")

    # an explicit local bundle dir: fold straight into it (the quick path)
    if local_dir and (local_dir / "bundle.json").is_file():
        return install_lora_into_bundle(args, local_dir, lora, slug, modelscope)

    # no base given: fold into the installed klein bundle, if there is one
    if repo is None:
        base = find_installed_klein_bundle(args, size_token)
        if base is None:
            bm = _lora_meta_key(meta, "base_model", "_base_model")
            hint = f" (its base_model is {bm})" if bm else ""
            raise SystemExit(
                f"no FLUX.2 [klein] bundle is installed to fold the LoRA into{hint}. "
                "Give a base: oflm add <gguf-repo> --lora <lora>")
        log(f"[INFO] LoRA {args.lora} (scale {scale:g}) folded into installed '{base.name}'")
        return install_lora_into_bundle(args, base, lora, slug, modelscope)

    # explicit base: a FLUX DiT GGUF repo -> the full rebuild path (export_bundle --lora)
    merged_dir = f"{dir_name}-{slug}"
    if not (args.tag or args.name):
        args.tag = _auto_tag(dir_name, slug)
    log(f"[INFO] LoRA {args.lora} (scale {scale:g}) folded into {repo} -> {merged_dir}")
    try:
        tree = ms_file_tree(repo)[1] if modelscope else hf_file_tree(repo)
        names = gguf_file_names(tree)
    except Exception as ex:
        raise SystemExit(f"{repo}: could not list files to find the DiT GGUF ({ex})") from None
    dit_name = _pick_dit_gguf(model_gguf_names(names))
    if dit_name is None:
        raise SystemExit(
            f"{repo}: no FLUX.2 klein DiT GGUF to fold the LoRA into (of the quants "
            f"{'/'.join(DIT_QUANTS)}; the repo carries: {', '.join(sorted(names)) or 'none'})")
    return install_diffusion_gguf(args, repo, dit_name, None, merged_dir,
                                  lora=lora, lora_scale=scale)


def install_lora_into_bundle(args, base_dir, lora, slug, modelscope):
    """Fold `lora` into an already-installed FLUX.2 [klein] bundle (the quick path).

    Only the DiT weights are repacked (lora_bake.py reuses the cached DiT GGUF); the text
    encoder, VAE, schedules and tokenizer are hard-linked from the base. Registers a new tag.
    """
    lora_bake = lora_bake_script()
    if lora_bake is None:
        raise SystemExit("this build has no lora_bake.py to fold a LoRA into an installed bundle")
    gguf = find_dit_gguf(base_dir)
    if gguf is None:
        raise SystemExit(
            f"{base_dir}: cannot find the DiT GGUF to repack. Give the GGUF repo instead: "
            f"oflm add <gguf-repo> --lora {args.lora}")
    base_dir = Path(base_dir)
    models_root = models_root_dir(args.models_root)
    merged_dir = f"{base_dir.name}-{slug}"
    target = models_root / merged_dir
    if not (args.tag or args.name):
        args.tag = _auto_tag(base_dir.name, slug)
    rebuild = args.force or args.refresh
    if args.dry_run:
        print(f"lora           : {args.lora} -> {target}")
        print(f"base           : {base_dir} (DiT GGUF {gguf.name})")
        print(f"scale          : {args.lora_scale:g}")
        print(f"kernels        : the xclbins set whose layout matches")
        return None
    if target.is_symlink():
        if not rebuild:
            raise SystemExit(f"{target} is a link; --force replaces it")
        target.unlink()
    target.mkdir(parents=True, exist_ok=True)
    log(f"[INFO] folding {args.lora} into '{base_dir.name}' (DiT GGUF {gguf.name})")
    # hard-link every base file except the weights and the kernel link (install_bundle
    # re-links the kernel set); lora_bake writes the merged weights.bin in their place.
    for p in base_dir.iterdir():
        if p.name in ("weights.bin", "open_kernels") or not p.is_file():
            continue
        dst = target / p.name
        if dst.exists():
            continue
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy2(p, dst)
    rc = subprocess.run([sys.executable, str(lora_bake),
                         "--bundle", str(base_dir), "--gguf", str(gguf),
                         "--lora", str(lora), "--scale", str(args.lora_scale),
                         "--out", str(target / "weights.bin")]).returncode
    if rc:
        raise SystemExit(f"{args.lora}: the LoRA fold failed (exit {rc})")
    return install_bundle(args, target, merged_dir, modelscope)


def install_diffusion_gguf(args, repo, gguf_name, local_dir, dir_name, lora=None, lora_scale=1.0):
    """A FLUX.2 [klein] DiT GGUF -> a bundle -> an installed, runnable model.

    `oflm add <gguf-repo>` for a diffusion repo is the same promise as for a text one: repo
    in, runnable tag out. The DiT is only one of the three parts (the text encoder and the
    VAE come from the checkpoint the repo's README names), so this builds the bundle with
    export_bundle.py and then installs it through install_bundle() -- one path for the
    registration, the tag and the kernel link.

    `lora`: a diffusers LoRA safetensors to fold into the DiT weights at pack time (see
    `oflm add --lora`). It is passed straight to export_bundle.py --lora.
    """
    builder = dit_builder()
    if builder is None:
        raise SystemExit(
            f"{repo}: this is a diffusion DiT (FLUX.2 [klein]), not a language model, so it has "
            "to be converted into a bundle before it can be installed -- and this build has no "
            "converter.\n"
            "  * use a prebuilt bundle instead: oflm pull flux2-klein:4b, or oflm add <bundle dir>\n"
            "  * or convert it with utilities/dit-chain/klein-from-gguf.py (source checkout), "
            "then oflm add the directory it writes")
    models_root = models_root_dir(args.models_root)
    target = models_root / dir_name
    rebuild = args.force or args.refresh
    if target.is_symlink():
        if not rebuild:
            raise SystemExit(f"{target} is a link to {target.resolve()}; --force replaces it")
        target.unlink()

    # the DiT file: a local one, or the repo's best quant (Q8_0 first)
    quant = gguf_name
    pack_cache = Path.home() / ".cache" / "oflm" / "dit-pack" / f"{repo.replace('/', '--')}--{Path(quant).stem}"
    if lora is not None:
        # the pack cache is stamped with the SOURCE's identity, so a LoRA build must use its
        # own -- otherwise the merged packs overwrite the base's and poison the plain install
        pack_cache = pack_cache.with_name(pack_cache.name + "-lora-" + Path(lora).stem)
    resolutions, edits = "512,1024", "512,1024"   # the shipped kernel set's pair
    if args.dry_run:
        print(f"diffusion      : {repo} ({quant}) -> {target}")
        print(f"bundle         : build with {builder}")
        if lora is not None:
            print(f"lora           : {lora} (scale {lora_scale:g})")
        print(f"resolutions    : {resolutions}   edits {edits}")
        print(f"pack cache     : {pack_cache}")
        print(f"kernels        : the xclbins set whose layout matches (export_dit_kernels.py --install)")
        return None
    if local_dir:
        gguf = Path(local_dir) / quant
    else:
        gguf = Path.home() / ".cache" / "oflm" / "dit-gguf" / f"{repo.replace('/', '--')}--{Path(quant).name}"
        if not gguf.is_file():
            log(f"[INFO] DiT GGUF: {quant} <- {repo}")
            got = fetch_from_repo(repo, quant, gguf, modelscope=args.modelscope, force=args.force)
            if not got:
                raise SystemExit(f"{repo}: could not fetch {quant}")
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"[INFO] converting {quant} into a diffusion bundle (this packs ~8 GiB; 5-15 minutes)")
    cmd = [sys.executable, str(builder),
           "--gguf-repo", repo, "--transformer-gguf", str(gguf),
           "--resolutions", resolutions, "--edits", edits,
           "--out", str(target), "--pack-cache", str(pack_cache),
           "--jobs", "4"]
    if lora is not None:
        cmd += ["--lora", str(lora), "--lora-scale", str(lora_scale)]
    rc = subprocess.run(cmd).returncode
    if rc:
        raise SystemExit(f"{repo}: the bundle build failed (exit {rc})")
    # record the DiT GGUF source so a later `oflm add --lora` can fold into this bundle fast
    # (install_lora_into_bundle's find_dit_gguf reads it before falling back to the cache)
    try:
        (target / "dit_gguf.json").write_text(
            json.dumps({"repo": repo, "file": quant, "local": str(gguf)}), encoding="utf-8")
    except OSError:
        pass
    files = sorted(p.name for p in target.iterdir() if p.is_file())
    log(f"[INFO] bundle: {len(files)} files, layout {_bundle_layout(target)}")
    return install_bundle(args, target, dir_name, args.modelscope)


def install_bundle(args, source, dir_name, modelscope=False):
    """Install a diffusion bundle: FLUX.2 [klein]'s schedules, weights and VAE.

    A bundle is neither a q4nx container nor a GGUF -- it is what `q4nx-build
    --open-diffusion` writes and what `oflm image` replays -- so it gets its own path:
    copy (or fetch) its files, register it with the template `flux2-klein` entry as the
    template, and link the kernel set whose layout hash matches. Returns the tag.
    """
    system_list = Path(args.system_list) if args.system_list else find_system_model_list()
    system_registry = load_json(system_list)
    template = (system_registry.get("models", {}).get("flux2-klein") or {}).get("4b")
    if template is None:
        raise SystemExit(f"{system_list} has no flux2-klein entry to install a bundle against")
    models_root = models_root_dir(args.models_root)
    target = models_root / dir_name
    rebuild = args.force or args.refresh
    # A link here is a previous install that pointed at the build directory (what
    # register-bundle.py does). Writing through it would edit the SOURCE: with --force it
    # even unlinked the source's files one by one. Replace the link with a real directory.
    if target.is_symlink():
        if not rebuild:
            raise SystemExit(f"{target} is a link to {target.resolve()}; --force replaces it "
                             f"with a real directory")
        target.unlink()

    if isinstance(source, Path):
        man = json.loads((source / "bundle.json").read_text(encoding="utf-8"))
        files = sorted(p.name for p in source.iterdir() if p.is_file())
        if args.dry_run:
            print(f"bundle         : {source} -> {target}")
            print(f"files          : {len(files)} ({sum((source / f).stat().st_size for f in files) / 2**30:.2f} GiB)")
            print(f"layout         : {man.get('layout')}")
            print(f"resolutions    : {sorted(man.get('resolutions', {}))}  edits {sorted(man.get('edits', {}))}")
            return None
        if target.resolve() == source.resolve():
            # installed in place: the files are already the model's
            files = sorted(p.name for p in target.iterdir() if p.is_file())
            target_ready = True
        else:
            target_ready = False
        target.mkdir(parents=True, exist_ok=True)
        for f in ([] if target_ready else files):
            dst = target / f
            if dst.exists() and not args.force:
                continue
            # a bundle is gigabytes and the source is usually a build output on the same
            # filesystem: hard-link it, so `oflm add <dir>` costs no space (deleting either
            # side later leaves the other intact). Fall back to a copy across filesystems.
            if dst.exists():
                dst.unlink()
            try:
                os.link(source / f, dst)
            except OSError:
                shutil.copy2(source / f, dst)
        src_kernels = source / "open_kernels"
        if src_kernels.is_dir() and target.resolve() != source.resolve():
            dst = target / "open_kernels"
            if dst.is_symlink() or dst.exists():
                if rebuild:
                    shutil.rmtree(dst, ignore_errors=True)
            if not dst.exists():
                shutil.copytree(src_kernels, dst, copy_function=os.link)
    else:
        if args.dry_run:
            from huggingface_hub import list_repo_files
            print(f"bundle repo    : {source}")
            print(f"files          : {len(list(list_repo_files(source)))}")
            return None
        from huggingface_hub import snapshot_download

        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(source, local_dir=str(target),
                          allow_patterns=None if args.force else None)
        files = sorted(p.name for p in target.iterdir() if p.is_file())

    layout = _bundle_layout(target)
    if not layout:
        raise SystemExit(f"{target} has no readable bundle.json after install")
    bundle = json.loads((target / "bundle.json").read_text(encoding="utf-8"))

    # the kernel set: beside the model wins (the engine looks there first); otherwise link
    # the family's set from an xclbins root when its layout matches
    kernels = target / "open_kernels"
    if not (kernels / "diffusion_kernels.json").is_file() and not args.no_xclbin:
        roots = [find_system_xclbin_root(), tree_xclbins()]
        found = find_diffusion_kernels(layout, roots)
        if found:
            if kernels.is_symlink():
                kernels.unlink()
            elif kernels.is_dir():
                shutil.rmtree(kernels, ignore_errors=True)
            kernels.symlink_to(found)
            log(f"[INFO] Linked diffusion kernels: {kernels} -> {found}")
        else:
            log(f"[WARN] no kernel set with layout {layout} under any xclbins root; "
                f"build it with open_kernels/export_dit_kernels.py")

    entry = copy.deepcopy(template)
    entry["name"] = dir_name
    entry["files"] = sorted(f for f in files if f not in ("open_kernels",))
    entry["size"] = sum((target / f).stat().st_size for f in entry["files"] if (target / f).is_file())
    entry["url"] = entry["file_url"] = entry["ms_url"] = ""
    entry.setdefault("details", {})["family"] = "flux2-klein"
    if bundle.get("resolutions"):
        entry["image_sizes"] = sorted(int(r) for r in bundle["resolutions"])
    entry["image_edit_sizes"] = sorted(int(r) for r in bundle.get("edits", {}))
    tag = derive_tag(dir_name, args.tag or args.name, entry["size"])
    tag = register(entry, user_settings_path(args.config), system_registry,
                   force=rebuild, name_override=args.name, tag=tag)
    log(f"[INFO] Registered tag '{tag}' in {user_settings_path(args.config)}")
    log(f"[INFO] {tag}: {len(entry['files'])} files, {entry['size'] / 2**30:.2f} GiB, "
        f"layout {layout}, sizes {entry.get('image_sizes')}"
        + (f", edits {entry['image_edit_sizes']}" if entry["image_edit_sizes"] else ""))
    log(f"Run:  oflm image {tag} \"a red fox in fresh snow\" --size {(entry.get('image_sizes') or [512])[0]}")
    return tag


def main():
    ap = argparse.ArgumentParser(
        description="Install a pre-converted OFLM (Q4NX) model and register it with OpenFlowLM.",
    )
    ap.add_argument("repo", nargs="?",
                    help="Hugging Face repo id (Org/Name), ModelScope id (with --modelscope), URL, "
                         "or local directory. Omitted with --lora: fold into the installed klein bundle.")
    ap.add_argument("--tag", help="Registry tag (default: derived from the repo name, e.g. qwen3.5-claude:9b)")
    ap.add_argument("--name", help="Install under a custom tag (e.g. my-finetune:3b). Overrides --tag.")
    ap.add_argument("--family", help="details.family for engine dispatch (default: derived from the model's weights)")
    ap.add_argument("--config", help="your settings.json to update (default: $OFLM_SETTINGS_PATH, or next to the models directory)")
    ap.add_argument("--models-root", help="models directory (default: $OFLM_MODEL_PATH or ~/.config/oflm/models)")
    ap.add_argument("--xclbin-dir", help="user xclbins directory (default: ~/.config/oflm/xclbins)")
    ap.add_argument("--xclbin-from", help="installed kernel set to link xclbins from (default: the set serving this geometry, e.g. Qwen3.6-35B-A3B-NPU2)")
    ap.add_argument("--system-list", help="shipped model_list.json for template defaults only, never a kernel route (default: auto-detect)")
    ap.add_argument("--modelscope", action="store_true", help="Treat REPO as a ModelScope repo id (implied by www.modelscope.ai/.cn URLs)")
    ap.add_argument("--open-kernels", help="open kernel set for this model (a directory holding manifest.json); default: the installed set whose manifest spec_hash matches")
    ap.add_argument("--no-xclbin", action="store_true", help="Do not create the xclbins symlink (nor the open-kernels link, unless --open-kernels is given)")
    ap.add_argument("--no-verify", action="store_true", help="Skip sha256 verification of downloads")
    ap.add_argument("--force", action="store_true", help="Overwrite existing model files/links, including the weights")
    ap.add_argument("--refresh", action="store_true",
                    help="Rebuild every model file except the weights: config, tokenizer, chat "
                         "template and links are re-fetched/re-derived, but model.gguf "
                         "(and its shards), model.q4nx and .npue containers are left alone. "
                         "Like --force for everything else, without re-downloading weights.")
    ap.add_argument("--mmproj", default="",
                    help="a repo to take this model's vision projector from, when its own repo "
                         "and its base's do not carry one (a *mmproj*.gguf at the root is used)")
    ap.add_argument("--text-only", action="store_true",
                    help="GGUF installs only: do NOT fetch the vision projector (mmproj). The model runs "
                         "as a text model; images are refused by the engine, which is the same code path a "
                         "text-only checkpoint takes.")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan and exit")
    ap.add_argument("--quiet", action="store_true", help="Less output")
    ap.add_argument("--verbose", action="store_true",
                    help="show which GGUF candidates were passed over, and why")
    ap.add_argument("--lora", default=None,
                    help="a diffusers LoRA (repo id or local directory) to fold into a FLUX.2 [klein] "
                         "base at install time. The positional repo names the base (a DiT GGUF repo). "
                         "Bakes the LoRA into the DiT weights before quantization and installs a new tag.")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="merge scale for --lora (default 1.0: diffusers LoRAs are pre-scaled; an "
                         "rsLoRA LoRA needs adapter_weight * alpha/sqrt(rank), e.g. 0.05 * 16 = 0.8)")
    args = ap.parse_args()
    # --refresh is --force for every file EXCEPT the weights: rebuilt config,
    # tokenizer and links, existing weights left in place. Both flags together
    # mean a full --force (weights included).
    rebuild = args.force or args.refresh
    keep_weights = args.refresh and not args.force

    # Hugging Face is the default hub; --modelscope opts in explicitly and a
    # modelscope.ai/.cn URL implies it on its own.
    modelscope = args.modelscope
    # `oflm add --lora <lora>` with no positional repo folds into the installed klein bundle
    if args.lora and not args.repo:
        return install_lora(args, None, None, None, modelscope)
    if not args.repo:
        raise SystemExit("a model repo id (Org/Name), URL or local directory is required (or pass --lora)")
    repo_arg = args.repo
    # `repo:QUANT` names the quant to take from a GGUF repo (mradermacher's
    # catalogues carry one file per quant). Without it the preference order
    # decides -- Q4_1 first, the one the pool takes byte-exactly.
    repo_arg, gguf_want = split_quant_request(repo_arg)
    local_dir = Path(repo_arg) if os.path.isdir(repo_arg) else None
    if local_dir:
        repo, dir_name = repo_arg, local_dir.name
    else:
        host_kind, repo = split_remote_repo(repo_arg)
        if host_kind == "modelscope":
            modelscope = True
        dir_name = repo.split("/")[-1]
    if not dir_name:
        raise SystemExit("Could not determine a model directory name from the repo.")

    # ---- a LoRA install: oflm add <base> --lora <lora>. Distinct from every path below --
    # it builds a MERGED diffusion bundle (the base's DiT weights with the LoRA folded in)
    # and installs that as a new tag, so it is resolved and dispatched before the scans.
    if args.lora:
        return install_lora(args, repo, local_dir, dir_name, modelscope)

    # ---- a diffusion bundle: `q4nx-build --open-diffusion` writes one, and `oflm image`
    # replays it. It has no q4nx container and no GGUF, so it takes its own path before
    # either scan below.
    _bundle_src = None
    if local_dir and (local_dir / "bundle.json").is_file():
        _bundle_src = local_dir
    elif not local_dir:
        try:
            _tree = ms_file_tree(repo)[1] if modelscope else hf_file_tree(repo)
            _names = set(_tree) if modelscope else {e.get("path") for e in _tree}
            if "bundle.json" in _names:
                _bundle_src = repo
        except Exception:
            pass
    if _bundle_src is not None:
        return install_bundle(args, _bundle_src, dir_name, modelscope)

    # ---- scan the repo for a compatible GGUF (the GGUF-direct path): a repo
    # that carries llama.cpp-style weights installs one of them as model.gguf;
    # repos that ship model.q4nx take the NPU2 path even if a gguf also sits
    # there (the converted container is the curated one).
    gguf_names = []
    tree = {}
    gguf_source = None
    gguf_installed = []
    cache = None
    if local_dir:
        gguf_names = [p.relative_to(local_dir).as_posix()
                      for p in local_dir.rglob("*.gguf") if p.is_file()]
    else:
        try:
            tree = ms_file_tree(repo)[1] if modelscope else hf_file_tree(repo)
            # Unsloth puts each UD quant in its own subdirectory; root_file_names
            # made those repos look like a q4nx install with no weights.
            gguf_names = gguf_file_names(tree)
        except Exception as ex:
            log(f"[WARN] Could not list the repo tree ({ex}); assuming the NPU2 path.")
    # A FLUX DiT is a GGUF repo too, and `choose_gguf_file` would install it as a language
    # model (there is no model.gguf convention for it). Read the chosen file's architecture
    # -- one small range read -- and take the diffusion path when it says `flux`.
    # Auxiliary GGUFs are not model weights: a `dspark-...Q8_0` draft head would rank
    # above the model's Q4 weights and name the speculative architecture instead.
    dit_name = _pick_dit_gguf(model_gguf_names(gguf_names), gguf_want) if gguf_names else None
    if dit_name:
        try:
            if local_dir:
                _inv = read_gguf_inventory(str(local_dir / dit_name), limit_mb=2)
            else:
                _src = (f"https://huggingface.co/{repo}/resolve/main/{dit_name}" if not modelscope
                        else f"https://www.modelscope.ai/models/{repo}/resolve/master/{dit_name}")
                _inv = read_gguf_inventory(_src, limit_mb=2)
        except Exception:
            _inv = None
        if _inv and is_diffusion_dit(*_inv):
            return install_diffusion_gguf(args, repo, dit_name, local_dir, dir_name)

    # An NpuEmbeddings GGUF (bert / nomic-bert) is packed from dequantized F32
    # tensors, not streamed as q4_1 pools, so PRECISION -- not the q4_1-pool law
    # -- is what picks the file (see NPUE_GGUF_PREFERENCE). Every candidate's
    # header names its architecture, so one small range read decides, and the
    # file itself stays the authority, exactly as it is for the family below.
    npue_gguf = False
    if gguf_names:
        probe = gguf_names[0]
        if local_dir:
            probe_src = str(local_dir / probe)
        elif cache and (cache / probe).is_file():
            probe_src = str(cache / probe)
        else:
            probe_src = (f"https://www.modelscope.ai/models/{repo}/resolve/master/{probe}"
                         if modelscope
                         else f"https://huggingface.co/{repo}/resolve/main/{probe}")
        try:
            _inv = read_gguf_inventory(probe_src, limit_mb=2)
            _arch = str((_inv[0] if _inv else {}).get("general.architecture") or "")
            npue_gguf = _arch in ("bert", "nomic-bert")
        except Exception:
            npue_gguf = False
    gguf_pref = NPUE_GGUF_PREFERENCE if npue_gguf else GGUF_QUANT_PREFERENCE
    # Every compatible candidate in preference order, so when the best-named file
    # turns out to hide a tensor type the NPU packers reject (a single Q5_0
    # embedding row inside a Q4_1 elsewhere in the repo), the installer verifies
    # the next one instead of refusing the whole install.
    cands, gguf_refused = choose_gguf_candidates(gguf_names, gguf_want,
                                                 preference=gguf_pref)
    if not gguf_want and "model.gguf" in gguf_names:
        gguf_name = "model.gguf"
        cands = [(0, "model.gguf", "", "model.gguf")] + [c for c in cands if c[3] != "model.gguf"]
        gguf_refused.pop("model.gguf", None)
    elif cands:
        gguf_name = cands[0][3]
    else:
        gguf_name = None
    if gguf_want and gguf_name is None:
        if not gguf_names:
            all_files = sorted(e.name for e in local_dir.iterdir() if e.is_file()) if local_dir else sorted(root_file_names(tree))
            raise SystemExit(
                f"{repo_arg}: ':QUANT' is for GGUF repositories, and this repository has no .gguf files "
                f"(files present: {', '.join(all_files) or 'none'})")
        compat = sorted({(gguf_quant_suffix(n) or "").upper() for n in gguf_names
                         if gguf_quant_family(gguf_quant_suffix(n), gguf_pref) in gguf_pref})
        files = ", ".join(sorted(gguf_names))
        raise SystemExit(
            f"{repo_arg}: no compatible '{gguf_want}' GGUF in that repository.\n"
            f"  supported quants present : {', '.join(compat) or 'none'} "
            f"(open kernels accept {'/'.join(gguf_pref)})\n"
            f"  .gguf files in repo      : {files}")
    cache = None
    if local_dir:
        have_q4nx = (local_dir / "model.q4nx").is_file()
    else:
        cache = ms_cache_snapshot(repo) if modelscope else hf_cache_snapshot(repo)
        have_q4nx = repo_has_q4nx(tree, cache)
    gguf_only = bool(gguf_names) and not have_q4nx
    if gguf_only and gguf_name is None:
        files = ", ".join(sorted(gguf_names))
        raise SystemExit(
            f"{repo_arg}: repository carries only .gguf files, and none uses a quant supported "
            f"by the open kernels (accept {'/'.join(gguf_pref)}).\n"
            f"  .gguf files in repo: {files}")
    gguf_mode = gguf_name is not None and not have_q4nx
    if gguf_mode:
        # The tensor types the NPU packers ingest are what matters; the name is
        # only a ranking hint. Try every candidate (preferred quants first, then
        # the oddballs): each repo's best-named file can still hide one stray
        # tensor of a rejected type (a Q4_1 with a Q5_0 embedding row). Remote
        # metadata is best-effort (Range); a local file is on disk, so a failed
        # parse there refuses the file outright.
        def _source_for(name):
            if local_dir:
                return str(local_dir / name)
            if cache and (cache / name).is_file():
                return str(cache / name)
            if modelscope:
                domain = ms_file_tree(repo)[0]
                return f"https://{domain}/models/{repo}/resolve/master/{name}"
            return f"https://huggingface.co/{repo}/resolve/main/{name}"

        gguf_source = None
        gguf_quant = None
        for _, _q, _suffix, name in ([(0, "", "", gguf_name)] if gguf_name == "model.gguf"
                                     else cands):
            ok, note = verify_gguf_choice(_source_for(name), name,
                                          gguf_quant_of(name, gguf_pref))
            if ok:
                if name != gguf_name:
                    log(f"[INFO] {gguf_name}: refused ({note}); using {name} instead")
                else:
                    log(f"[INFO] {name}: {note}")
                gguf_name, gguf_source = name, _source_for(name)
                # The header names the real quant; the name is a hint. Only read
                # the header a second time when the name gave nothing to go on.
                gguf_quant = gguf_quant_of(name, gguf_pref) or gguf_quant_from_header(gguf_source)
                break
            gguf_refused[name] = note
            log(f"[INFO] {name}: refused ({note}); trying the next compatible quant")
        if gguf_source is None:
            raise SystemExit(
                f"{repo_arg}: no compatible GGUF installs from that repository.\n"
                + "\n".join(f"  {n}: {why}" for n, why in gguf_refused.items() if n.endswith(".gguf")))
        gguf_pairs = gguf_install_pairs(gguf_name, available=gguf_names)
        gguf_sources = [remote for remote, _ in gguf_pairs]
        gguf_installed = [dest for _, dest in gguf_pairs]

    system_list = Path(args.system_list) if args.system_list else find_system_model_list()
    system_registry = load_json(system_list)
    user_list = user_registry_path(args.config)
    models_root = models_root_dir(args.models_root)
    target = models_root / dir_name

    # Detection caches: the failure paths below may each need the base-model
    # chain and a peeked config.json; fetch each at most once per install.
    base_chain = None
    peeked = None
    peeked_done = False

    def get_base_chain():
        nonlocal base_chain
        if base_chain is None:
            base_chain = readme_base_chain(repo if not local_dir else repo_arg,
                                            modelscope)
        return base_chain

    def get_peeked_config():
        nonlocal peeked, peeked_done
        if not peeked_done:
            peeked_done = True
            peeked = peek_config_dict(None if local_dir else repo, modelscope,
                                      bases=get_base_chain(),
                                      local_dirs=[d for d in (local_dir, cache) if d])
        return peeked

    # ---- the family: what the model IS, before what it is CALLED. A fine-tune's
    # name says nothing ("Ornith-1.5-9B"), but the kernels it needs say who it
    # is: the installed set whose geometry matches is the base model's, and the
    # registry ties that base to a family. Then the base chain (the README's
    # base model), then the content (the GGUF header's architecture, the
    # config's model_type), and last the name.
    #
    # Geometry detection and kernel discovery are independent of family inference:
    # --family overrides the model family metadata but must not disable kernel
    # selection or automatic builds for an otherwise compatible install.
    content_families = []
    # The roots the open kernel sets live in. The SHIPPED tree first: when several sets
    # serve one geometry, the one the app ships is the stable answer, and a per-model
    # sibling set or an install symlink in the user's directory (which sorts earlier by
    # name, and is often a duplicate) should not be what a text model links to. Then the
    # user's own (a set they converted), then the tree's src/xclbins (one `oflm add`
    # just built).
    kernel_roots = [find_system_xclbin_root(), user_xclbin_dir(args.xclbin_dir), tree_xclbins()]
    spec = None
    geom_dir = None                     # the set whose GEOMETRY this model needs
    geom_set = None                     # ... and its directory name (a label from here on)
    geom_notes = []                     # why the sets that do not serve it do not
    # THE FILE FIRST. For a GGUF install the weight file is the model: its metadata
    # names the architecture, the widths, the rope law and the head, and llama.cpp
    # already baked the conversion's choices into it. A config.json in the repo (or
    # in its base model's repo) is a HINT for what the GGUF does not carry --
    # tokenizer, chat template, vision tower -- never the source of the geometry.
    # Peeking it first is what made a translategemma GGUF "a different geometry"
    # from the Gemma 3 4B set it matches exactly: the repo's config has no
    # rope_scaling, while the GGUF's metadata says factor 8.0, which is what runs.
    if gguf_mode and gguf_source is not None:
        spec = spec_from_gguf_source(gguf_source)
    if spec is None:
        spec = spec_from_config_dict(get_peeked_config())
    # GPT-OSS's experts must be MXFP4 -- the format GPT-OSS ships. A Q4_1 (i1)
    # file's experts requantize to MXFP4 levels at load, and that snap is lossy
    # enough to destroy coherence (measured on mradermacher's i1 file: rambles,
    # where the MXFP4 file of the same weights answers). No other family makes
    # this demand; refuse by the file's own tensor types, naming the fix.
    if spec is not None and spec.family == "gptoss" and gguf_mode and gguf_source is not None:
        _inv = read_gguf_inventory(str(gguf_source), limit_mb=32)
        if _inv:
            _bad = sorted({GGML_TYPE_NAMES.get(t, str(t)) for _n, t, _d in _inv[1]
                           if "_exps.weight" in _n and GGML_TYPE_NAMES.get(t) != "MXFP4"})
            if _bad:
                raise SystemExit(
                    f"{repo_arg}: this GPT-OSS file's experts are {'/'.join(_bad)}, not MXFP4. "
                    "GPT-OSS experts must be MXFP4 -- requantizing Q4_1 experts to MXFP4 "
                    "levels at load destroys coherence. Install the MXFP4 file of this "
                    "model instead (it is preferred automatically when the repo offers one).")
    # WHAT THE MODEL IS comes first: a vision tower is a property of the checkpoint, not
    # of the kernels it borrows. Qwen2.5-VL runs on the plain Qwen2.5-3B set (same
    # decoder, and the M-RoPE lives in config.json), so the kernel family is `qwen2`
    # while the model is `qwen2vl` -- and the adapter that prepares images is picked by
    # the latter. For a text model the two agree, so this only changes VL installs.
    content_fam, content_where = None, ""
    if gguf_mode and gguf_source is not None:
        content_fam = family_from_gguf_arch(gguf_source)
        content_where = "the GGUF architecture"
    if content_fam is None:
        # No GGUF (or an arch the map does not know): the config's model_type is the
        # file's own statement about itself, and for a VLM it names the wrapper.
        content_fam = family_from_config_dict(get_peeked_config())
        content_where = "config.json model_type"
    geom_dir, geom_set, geom_notes = scan_kernel_sets(
        spec, kernel_roots, source=gguf_source, need_gguf=gguf_mode)
    if args.family is None:
        # The SET names the kernels, never the model. `details.family` is the engine /
        # adapter that runs a MODEL -- qwen3, qwen3-it, qwen3-tk, qwen3vl are four
        # different entries for four different Qwen3 4B containers -- while a kernel
        # set is shared by every model of one geometry. So a text Qwen3-4B fine-tune
        # matches Qwen3-VL-4B-Instruct-NPU2's kernels and is NOT a qwen3vl; taking the
        # set's registry family here is what said it was. The family comes from the
        # model (arch, config, base chain); the set is the LAST resort below, for a
        # model whose own content names nothing.
        fam, base_name = family_from_base_chain(system_registry, get_base_chain())
        chosen, where = family_precedence(content_fam, content_where, fam, base_name)
        if chosen:
            content_families.append(chosen)
            log(f"[INFO] family '{chosen}' from {where}")
    try:
        family = derive_family(system_registry, dir_name, args.family,
                               content_families=content_families)
    except SystemExit:
        # No name marker and no content family: the last thing that knows anything about
        # this model is the kernel set that serves its geometry -- it was built for SOME
        # model, and the registry ties that model to a family. The log says so, rather
        # than presenting the set's model as if the model itself had said it.
        family = None
        if args.family is None and geom_set:
            family = family_of_set(system_registry, geom_dir, geom_set)
            if family:
                log(f"[INFO] family '{family}' from the kernel set '{geom_set}' "
                    f"(its own model -- this model names no family)")
        if family is None:
            raise
    npue_embed = family in NPU_EMBED_FAMILIES
    whisper_model = family in WHISPER_FAMILIES
    # --refresh: force every file EXCEPT the weights. The helpers take `keep`
    # so an existing model.gguf (and its shards), q4nx container or safetensors
    # checkpoint is left byte-for-byte alone while the rest is rebuilt.
    if keep_weights:
        if gguf_mode:
            keep_files = set(gguf_installed)
        elif npue_embed:
            keep_files = {"model.safetensors"}
        else:
            keep_files = {"model.q4nx", "vision_weight.q4nx", "audio_weight.q4nx"}
    else:
        keep_files = set()
    if npue_embed:
        # NPU-embedding (NpuEmbeddings) model: the authoritative registry entry
        # carries `npue_design_family` + the safetensors file list, and the engine
        # routes by the EXACT registered tag -- so default the tag to that entry
        # rather than deriving a numeric size these repos (bge-base:en-v1.5) lack.
        template = match_npue_template(system_registry, family, dir_name)
        # The design family is GEOMETRY, derivable from the GGUF itself: hidden,
        # intermediate, and whether the FFN is gated (a gate tensor). Prefer the
        # derived design when it is installed over the template's claim -- a
        # same-name template can carry the wrong FFN shape for this file
        # (a reranker GGUF has no gate tensor; its template's design does).
        derived_design = _derive_npue_design(gguf_source) if gguf_mode else None
        if template:
            base_entry = template[3]
            if derived_design and derived_design != base_entry.get("npue_design_family"):
                base_entry = copy.deepcopy(base_entry)
                base_entry["npue_design_family"] = derived_design
                log(f"[INFO] npue design family from this GGUF's geometry: {derived_design}")
        elif derived_design:
            base_entry = {"name": derived_design, "npue_design_family": derived_design,
                          "details": {"family": family}}
            template = (0, family, "base", base_entry)
            log(f"[INFO] npue design family from this GGUF's geometry: {derived_design} "
                f"(no shipped-list template needed)")
        else:
            raise SystemExit(
                f"No shipped-list template entry found for npue-embedding family '{family}' "
                f"(repo '{dir_name}'). The npue_design_family metadata is required; "
                "pass --tag if the model is a known variant.")
        xclbin_source = base_entry.get("name")
        tag = f"{template[1]}:{template[2]}" if not args.tag else args.tag
        bucket, size_token = tag.split(":", 1)
        size_value = base_entry.get("size") or size_from_tag(tag)
        if gguf_mode:
            # The template entry's `size` is its safetensors checkpoint (438 MB
            # for bge-base); the install is one GGUF (118 MB). Report the file
            # that is actually on disk.
            size_value = (gguf_byte_size(None if local_dir else repo, modelscope,
                                         local_dir, cache, gguf_name, tree)
                          or size_value)
        # An NpuEmbeddings model may arrive as a GGUF (llama.cpp's `bert` /
        # `nomic-bert` arch) instead of the safetensors checkpoint its packers
        # read. The GGUF path above has already chosen and verified the file;
        # keep it, and the engine stages a checkpoint from it on first load.
        # A repo that ships BOTH keeps the safetensors: that is the packers'
        # native input, and the GGUF is a lossy re-encoding of it.
        if local_dir is not None:
            have_st = (local_dir / "model.safetensors").is_file()
        else:
            have_st = "model.safetensors" in root_file_names(tree)
        if have_st:
            gguf_mode = False
            gguf_name = None
    else:
        # The shipped list is a template source only (registry-entry defaults
        # for a model it names exactly) -- never a kernel route. Kernels come
        # from the installed set that serves this geometry (geom_set above);
        # there is no "template match" to fall back to, nearest-size or
        # otherwise: a Llama and a CPM of one geometry link the SAME installed
        # set, whichever model it was built for, and neither builds the other.
        template = match_template_entry(system_registry, dir_name)
        base_entry = template[3] if template else None
        try:
            tag = derive_tag(dir_name, args.tag)
        except SystemExit:
            # Chaotic slugs carry no size marker: take it from the model's own numbers
            # (a GGUF's tensors, a safetensors index, the config's geometry), and only
            # then from the bytes/quant guess or the set that serves it. Kernel matching
            # keys off the tag size, so a logged guess beats a refusal; --tag still
            # overrides.
            if args.tag is not None:
                raise
            _cfg = get_peeked_config()
            size_guess = model_size_token(
                cfg=_cfg,
                gguf_source=(gguf_source if gguf_mode else None),
                st_params=safetensors_params(_cfg, repo, modelscope,
                                             (local_dir, cache), tree),
                gguf_bytes=(gguf_byte_size(repo, modelscope, local_dir, cache,
                                           gguf_name, tree) if gguf_mode else None),
                quant=gguf_quant if gguf_mode else None,
                set_name=geom_set)
            if size_guess is None:
                raise
            log(f"[INFO] tag size '{size_guess}' read from the model for '{dir_name}'; "
                "pass --tag to override")
            tag = derive_tag(dir_name, None, size_guess)
        bucket, size_token = tag.split(":", 1)
        size_value = (base_entry or {}).get("size") or size_from_tag(tag)
        tmpl_tag = f"{template[1]}:{template[2]}" if template else None
        if whisper_model and template:
            # The open whisper engine's kernel discovery keys off the shipped
            # set's name (xclbins/<name>/open_kernels) and routes by tag the
            # way npue_embed does, so a whisper model installs under the
            # template tag its set ships with, not a slug from the quant repo.
            tag = tmpl_tag
            bucket, size_token = tag.split(":", 1)
        # A set whose KERNELS match this model's geometry is the only right
        # answer. There is no nearest-size fallback: a Qwen3-14B model handed
        # Qwen3-8B's kernels because a list has no 14B entry is a wrong link,
        # not a small one. The template name is a label for the legacy
        # per-model (closed/q4nx) sets only; open sets route by geom_set.
        xclbin_source = args.xclbin_from or geom_set or (base_entry or {}).get("name")

    # ---- the GGUF-direct gate: the engine must read model.gguf AND the linked
    # xclbins must actually carry the GGUF-direct kernel builds (the nested
    # "gguf" manifest section, produced by the *_f32 sets in utilities/
    # build-all.sh). A GGUF repository never carries model.q4nx, so a missing
    # kernel set stops here with a direct error rather than falling back to the
    # q4nx file list.
    #
    # The set comes from the SAME scan that named the family, so this is one
    # path: geometry (and the head-row requirement) decides, and a set found by
    # name is only ever the one the user named with --open-kernels. Before this,
    # a model whose geometry an installed set already served could be refused
    # because the registry named a set that is not on disk.
    gguf_kernel_dir = None
    built_set = None                   # the set this install built for a new size
    if gguf_mode and not npue_embed and not whisper_model:
        # (An NpuEmbeddings model skips this gate: its kernels are the
        # npue_design_family design set, not a chat open-kernels manifest. A
        # whisper model skips it too: the open engine discovers its own
        # whisper_gemm set the same way the chat sets are discovered, and its
        # weights come from the GGUF's host dequant, not a pool law.)
        if family in EMBEDDING_FAMILIES:
            # Embedding GGUF uses the existing bf16 matmul kernels (the engine
            # reads model.gguf and dequantizes); it needs no f32-scale GGUF-direct
            # open_kernels manifest. Just confirm the family is recognized.
            xclbin_source = "Embedding-Gemma-300M-OpenNPU2"
        elif family in GGUF_DIRECT_UNREADY and not rebuild:
            # It would install, load and answer -- wrongly. Refuse by name, and say how
            # to see it anyway (--force), because the numerics work needs to run it.
            raise SystemExit(
                f"{repo_arg}: {family} GGUF-direct is not ready -- "
                f"{GGUF_DIRECT_UNREADY[family]}\n"
                f"Install the container instead, or pass --force to install it anyway "
                f"(it will emit wrong text).")
        else:
            if args.open_kernels:
                kdir = Path(args.open_kernels) if manifest_supports_gguf(
                    Path(args.open_kernels) / "manifest.json") else None
                if kdir is None:
                    raise SystemExit(
                        f"{repo_arg}: --open-kernels {args.open_kernels} has no GGUF-direct "
                        f"build (its manifest has no 'gguf' section)")
            else:
                kdir = geom_dir
                if kdir is None and not args.dry_run and spec is not None:
                    # A shape-compatible installed set serves by packer law
                    # (kv/vocab/rope may differ; the packer pads and slices) --
                    # use it before building anything. Building is for
                    # geometries nothing installed can run.
                    kdir, _compat = find_compatible_set(spec, kernel_roots,
                                                        source=gguf_source, need_gguf=gguf_mode)
                    if kdir:
                        geom_set = _compat
                        geom_notes = []
                        log(f"[INFO] compatible kernel set '{_compat}' serves this "
                            f"geometry by shape (kv/vocab/rope may differ) -- linking "
                            f"it instead of building")
                if kdir is None and not args.dry_run and spec is not None:
                    # The geometry is known and this tree has the recipes, so the build
                    # is ours to run -- not a command to hand the user. `--dry-run` says
                    # it would happen and stops there.
                    kdir = build_geometry(spec, family, size_token, dir_name,
                                          quiet=args.quiet)
                    if kdir:
                        # kdir is <root>/<set name>/open_kernels, so the name is the
                        # directory that CONTAINS open_kernels.
                        geom_set = kdir.parent.name
                        geom_notes = []
                        built_set = geom_set
                        # The closed set for this size does not exist (we just built the
                        # open one), so do not link the nearest template size's xclbins
                        # under this model: a GGUF model runs on the open kernels, and a
                        # symlink to a different geometry would be a lie in the registry.
                        xclbin_source = geom_set
                if kdir is None and not args.dry_run:
                    raise SystemExit(kernel_set_refusal(
                        repo_arg, family, geom_notes, get_base_chain(),
                        build=f"oflm dev build-new-spec --repo {repo_arg}"))
            gguf_kernel_dir = kdir
            if kdir and str(kdir) != str(Path(args.open_kernels) if args.open_kernels else ""):
                log(f"[INFO] GGUF-direct kernels: {kdir}")

    if not args.dry_run:
        if built_set:
            # The shipped list's entry is only the model's template here (size,
            # details); the kernels are the set this install just built.
            log(f"[INFO] xclbins from the set built for this model ({built_set})")
        elif geom_set:
            # The GEOMETRY matched an installed set, and that is where the kernels come from
            # (`xclbin_source` already prefers it). The registry is a suggestion list, not
            # the boundary of what can run: a fine-tune the list does not name still links
            # the set its shape needs. Saying "no xclbins link" here was simply false.
            log(f"[INFO] xclbins from the kernel set that serves this geometry ({geom_set})")
        else:
            log("[WARN] No installed kernel set matches this model's geometry; no xclbins link. "
                "Pass --xclbin-from NAME to link one explicitly.")

    if args.dry_run:
        print(f"repo directory : {dir_name}")
        print(f"tag            : {tag}")
        print(f"details.family : {family}")
        # The kernel match is an INSTALLED set serving this geometry -- the
        # only match that exists. Its name is a label (whichever model it was
        # built for); a same-geometry model links it without building its own.
        _kset = geom_set or (gguf_kernel_dir.parent.name if gguf_kernel_dir else None)
        if _kset:
            print(f"kernel set     : {_kset} (installed, by geometry)")
        else:
            print(f"kernel set     : {xclbin_source or '(none)'}")
        print(f"xclbin source  : {xclbin_source or '(none)'}")
        if gguf_mode and not npue_embed:
            shards = "" if len(gguf_installed) <= 1 else f" (+{len(gguf_installed) - 1} shards)"
            if whisper_model:
                print(f"weights        : {gguf_name} -> model.gguf{shards} (GGUF-direct, host dequant)")
            else:
                print(f"weights        : {gguf_name} -> model.gguf{shards} (GGUF-direct, q4_1 pools)")
            print(f"quant family   : {gguf_quant} (tensor types verified against the GGUF header)")
            # The geometry decision, in the dry run: which set serves this file,
            # or why none does. This is what makes `oflm add --dry-run <repo>` the
            # scripted answer to "will this install?".
            if gguf_kernel_dir:
                print(f"gguf kernels   : {gguf_kernel_dir}")
            elif spec is not None and open_kernels_checkout() is not None:
                print(f"gguf kernels   : (would build {family}-{size_token}: "
                      f"{'; '.join(geom_notes)})")
            else:
                print(f"gguf kernels   : (none: {'; '.join(geom_notes)})")
            for n, why in sorted(gguf_refused.items()):
                print(f"  skipped      : {n} ({why})")
            bases = get_base_chain()
            print(f"base model(s)  : {', '.join(bases) or '(none in README)'}")
            print("tokenizer      : base repo files, else the GGUF's embedded tokenizer")
        elif npue_embed:
            # An NpuEmbeddings model: the checkpoint is packed into a `.npue`
            # container on first load and the engine routes by the exact tag.
            # No chat xclbin linking and no quant family -- the packers read
            # the checkpoint (or the checkpoint the adapter stages from the
            # GGUF), so the `gguf kernels` question does not apply.
            if gguf_mode:
                shards = "" if len(gguf_installed) <= 1 else f" (+{len(gguf_installed) - 1} shards)"
                print(f"weights        : {gguf_name} -> model.gguf{shards} (GGUF-direct; "
                      f"staged as an F32 checkpoint on first load)")
                print(f"design set     : {base_entry.get('npue_design_family')}")
                print("tokenizer      : container vocab.txt (base repo's, else "
                      "rebuilt from the GGUF's WordPiece tokens)")
            else:
                print(f"weights        : safetensors (NPU-embedding: {base_entry.get('npue_design_family')})")
        if npue_embed:
            # No chat-model open-kernel link: the design set printed above is
            # the whole kernel story for an NpuEmbeddings model.
            pass
        elif args.open_kernels:
            print(f"open kernels   : {args.open_kernels} (--open-kernels)")
        elif local_dir:
            sh, note = model_spec_hash(local_dir)
            found, _ = find_open_kernels(sh, kernel_roots, dir_name) if sh else (None, None)
            print(f"spec hash      : {sh or '(' + note + ')'}")
            print(f"open kernels   : {found or '(none installed)'}")
        print(f"models dir     : {target}")
        print(f"registry       : {user_list}")
        return

    if whisper_model and gguf_mode:
        # Prefer the GGUF direct route when it can serve (the open engine reads
        # llm.cpp-style whisper GGUFs straight from model.gguf). Anything else --
        # the HF-Layout whisper GGUFs like unsloth/oxide-lab -- has to go through
        # the bundled open whisper builder instead (build model.open.safetensors
        # from the base HF checkpoint the README names). The installer then
        # proceeds as a container install of that build.
        src = local_dir if local_dir is not None else (
            cache / gguf_name if cache and (cache / gguf_name).is_file()
            else f"https://huggingface.co/{repo}/resolve/main/{gguf_name}")
        llcpp = _whisper_gguf_llcpp_layout(src)
        if not llcpp:
            bases = get_base_chain() or []
            if local_dir is None:
                log(f"[INFO] whisper GGUF not in llm.cpp layout; building open container from "
                    + (bases[0] if bases else "openai/whisper-large-v3-turbo"))
            # Build the open container into target via the bundled q4nx-build
            target.mkdir(parents=True, exist_ok=True)
            _build_open_whisper(target, repo, bases, modelscope, local_dir)
            local_dir = target
            repo_arg = str(target)
            gguf_mode = False
            gguf_name = None
    # --- acquire model files ---
    if gguf_mode and not args.quiet:
        extra = "" if len(gguf_installed) <= 1 else f" (+{len(gguf_installed) - 1} sibling shards)"
        log(f"[INFO] GGUF-direct install: {gguf_name} -> model.gguf{extra}")
        # Which candidates we passed over is our business, not the user's: a dozen lines of
        # "skipping X: quant Y not supported" reads as errors and trains people to ignore
        # the output. Available under --verbose for a dev chasing a repo.
        if getattr(args, "verbose", False):
            for n, why in sorted(gguf_refused.items()):
                log(f"[INFO]   skipping {n}: {why}")
    if local_dir:
        if not args.quiet:
            log(f"[INFO] Using local model directory: {local_dir}")
        target.mkdir(parents=True, exist_ok=True)
        files = copy_from_dir(local_dir, target, force=rebuild,
                              gguf_name=gguf_name if gguf_mode else None,
                              want=NPU_EMBED_FILES if npue_embed else None, keep=keep_files)
    else:
        snapshot = ms_cache_snapshot(repo) if modelscope else hf_cache_snapshot(repo)
        # A cache that holds the repo but not the file we want is no use: the
        # GGUF-direct path asks for ONE file by name, and a snapshot with only
        # the config (or with a different quant) is not it. Fall through to the
        # download then, rather than copying a cache that cannot serve.
        if snapshot and gguf_mode and not all((Path(snapshot) / n).is_file() for n in gguf_sources):
            if not args.quiet:
                log(f"[INFO] The local cache has no complete GGUF set; downloading it.")
            snapshot = None
        if snapshot:
            if not args.quiet:
                log(f"[INFO] Found local {'ModelScope' if modelscope else 'HF'} cache: {snapshot}")
            target.mkdir(parents=True, exist_ok=True)
            files = copy_from_dir(snapshot, target, force=rebuild,
                                  gguf_name=gguf_name if gguf_mode else None,
                                  want=NPU_EMBED_FILES if npue_embed else None, keep=keep_files)
        else:
            if not args.quiet:
                log(f"[INFO] Downloading model files from {'ModelScope' if modelscope else 'Hugging Face'}: {repo}")
            target.mkdir(parents=True, exist_ok=True)
            files = fetch_assets(repo, target, modelscope, verify=not args.no_verify, force=rebuild,
                                 quiet=args.quiet, gguf_name=gguf_name if gguf_mode else None,
                                 want=NPU_EMBED_FILES if npue_embed else None, keep=keep_files)

    # Offline heal: sidecars shipped with the geometry-matched kernel set
    # (tokenizer/config files fetched at spec-build time by build-new-spec)
    # fill whatever the repo climb and the embedded tokenizer could not --
    # gated or vanished bases included. No manual downloads, ever.
    if geom_dir and not npue_embed and not whisper_model:
        _sc = Path(geom_dir) / "sidecars"
        if _sc.is_dir():
            for _f in ("config.json", "tokenizer.json", "tokenizer_config.json",
                       "generation_config.json", "chat_template.jinja", "special_tokens_map.json"):
                if not (target / _f).is_file() and (_sc / _f).is_file():
                    shutil.copy2(_sc / _f, target / _f)
                    if _f not in files:
                        files.append(_f)
                    log(f"[INFO]   {_f} <- kernel set sidecars (offline heal)")

    if npue_embed:
        if gguf_mode:
            # The engine stages a HuggingFace checkpoint from model.gguf on
            # first load, including config.json / vocab.txt / 1_Pooling when
            # the base repo cannot be reached -- so the GGUF is the only file
            # this install cannot do without.
            required = list(gguf_installed or ["model.gguf"])
        else:
            # Core safetensors checkpoint + tokenizer; vocab.txt / 1_Pooling are
            # absent for some families (e.g. gte has no vocab.txt) and are
            # tolerated.
            required = ["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json"]
    else:
        whisper_open = (whisper_model and not gguf_mode
                        and (target / "model.open.safetensors").is_file()
                        and (target / "weights_manifest.json").is_file()
                        and (target / "generation_config.json").is_file())
        weights = gguf_installed or ["model.gguf"]
        required = (weights + ["tokenizer.json", "tokenizer_config.json",
                     "generation_config.json"]   # whisper: the hf-decode protocol needs it
                    if gguf_mode and whisper_model
                    else [] if whisper_open
                    else weights + ["tokenizer.json", "tokenizer_config.json"] if gguf_mode
                    else REQUIRED_FILES)
    missing = _missing_required(target, required)
    if (not gguf_mode and whisper_model
            and missing == ["model.q4nx"]
            and (target / "model.open.safetensors").is_file()
            and (target / "weights_manifest.json").is_file()):
        missing = []
    if gguf_mode:
        # GGUF-quant repos (mradermacher etc.) often ship only the GGUF: take the
        # tokenizer/config files from the original model the README names.
        # config.json too: the curated config beats the GGUF-derived one (and
        # Granite's folded multipliers exist only there). The chain climbs past
        # the quant repo: a quant of a finetune of a base tries each level in
        # order until every file resolves.
        aux_missing = [f for f in missing if f not in gguf_installed]
        if npue_embed:
            # The NpuEmbeddings packer reads vocab.txt and 1_Pooling beside
            # config.json; the base repo has the author's own copies. Missing
            # ones are rebuilt from the GGUF by the engine, so this is an
            # improvement, not a requirement.
            aux_want = ["config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.txt", "1_Pooling/config.json"]
        elif whisper_model:
            # The whisper engine reads config.json + generation_config.json (the
            # hf decode protocol) + tokenizer; the base repo has the author's
            # own copies. generation_config.json is REQUIRED, not optional.
            aux_want = WHISPER_AUX
        else:
            # The full model tree's own tokenizer is the authority -- the root
            # repo has the byte-perfect vocab + template -- and the GGUF's
            # embedded tokenizer is only the fallback (gated/vanished base).
            # Fetch the tokenizer files here, not from the reconstruction below.
            aux_want = ["config.json", "tokenizer.json", "tokenizer_config.json",
                        "chat_template.jinja"]
        # --refresh rebuilds these too, not just the absent ones.
        aux_missing = (list(aux_want) if rebuild
                       else [f for f in aux_want if not (target / f).is_file()])
        if aux_missing:
            bases = get_base_chain()
            gated_warned = set()
            if bases:
                log(f"[INFO] base model(s) from README.md: {', '.join(bases)}")
                for f in aux_missing:
                    got = None
                    for b in bases:
                        try:
                            got = fetch_from_repo(b, f, target / f, modelscope=modelscope,
                                                  force=rebuild)
                        except urllib.error.HTTPError as ex:
                            if ex.code in (401, 403) and b not in gated_warned:
                                gated_warned.add(b)
                                log(f"[WARN] {b} is gated (HTTP {ex.code}); set HF_TOKEN "
                                    "(huggingface-cli login) to fetch from it, or rely on "
                                    "the GGUF-embedded tokenizer below")
                            elif b not in gated_warned:
                                log(f"[WARN] fetching {f} from {b} failed: {ex}")
                            got = None
                        except Exception as ex:
                            log(f"[WARN] fetching {f} from {b} failed: {ex}")
                            got = None
                        if got:
                            log(f"[INFO]   {f} <- {b}")
                            break
            else:
                if npue_embed:
                    log("[INFO] no base_model in the GGUF repo README; the adapter derives "
                        "config.json, vocab.txt and 1_Pooling/config.json from the GGUF")
                else:
                    log("[WARN] no base_model in the GGUF repo README; tokenizer/config must "
                        "come from the GGUF itself")
            # Last resort: the GGUF embeds its own tokenizer (vocab, merges,
            # specials, chat template). Curated base-repo files win when they
            # exist; this covers gated or vanished bases with zero auth.
            if npue_embed:
                # The NpuEmbeddings engine tokenizes from the container's own
                # vocab.txt; a BPE tokenizer.json rebuilt from a WordPiece GGUF
                # would be a different tokenizer than the one packed.
                pass
            elif whisper_model:
                # A whisper GGUF is not a chat model: its GPT-2 tiktoken
                # tokenizer comes from the base repo, and there is no usable
                # chat-vocab path to extract from the GGUF itself.
                pass
            elif gguf_mode and (target / "tokenizer.json").is_file():
                # tokenizer.json already exists (from base repo); skip GGUF extraction
                log("[INFO] tokenizer.json already present from base repo; skipping GGUF extraction")
            elif (target / "model.gguf").is_file():
                try:
                    wrote = extract_tokenizer_from_gguf(target / "model.gguf", target, force=rebuild)
                except Exception as ex:
                    log(f"[WARN] GGUF-embedded tokenizer unusable: {ex}")
                else:
                    log(f"[INFO] tokenizer files from the GGUF itself: {', '.join(wrote)}")
            missing = _missing_required(target, required)
    normalize_tokenizer_config(target, repo, get_base_chain(), modelscope, force=rebuild)
    # The chain ends at the OFFICIAL converted repo: a quant of a base whose own
    # tokenizer_config has no chat_template (Nanbeige 4.3-Base) still finds one in
    # the family's converted container (Nanbeige4.1-3B-NPU2), which is the repo
    # the kernels came from.
    _chain = list(get_base_chain())
    _off_repo = template_repo_id(base_entry, system_registry)
    if _off_repo and _off_repo not in _chain:
        _chain.append(_off_repo)
    if not whisper_model and not npue_embed:
        fill_chat_template(target, repo, _chain, modelscope)
    projector = ""
    if gguf_mode and not args.text_only and not npue_embed and not whisper_model:
        # The tower is a second file, and the engine reads it from the model directory.
        # BEFORE the config repair: the repair translates the projector into the
        # vision_config the adapter reads (a GGUF model has no other description of it).
        # The projector is weights (an mmproj GGUF), so --refresh leaves an
        # installed one alone; only --force re-downloads it.
        projector = install_projector(target, repo, modelscope=modelscope, quiet=args.quiet,
                                      force=args.force, mmproj_repo=args.mmproj)
        if projector and projector not in files:
            files.append(projector)
    if gguf_mode:
        repair_config_from_gguf(target)
    _kset = gguf_kernel_dir or kernel_manifest_dir(xclbin_source, kernel_roots)
    if _kset is not None and (Path(target) / "config.json").is_file():
        reconcile_config_json(target, _kset)
    if missing:
        if gguf_mode and missing == ["config.json"]:
            missing = []
        if missing:
            present = sorted(e.name for e in target.iterdir() if e.is_file())
            raise SystemExit(
                f"Model is missing required files: {missing} (files present: {', '.join(present) or 'none'})\n"
                f"Onboard it mechanically with `oflm dev build-new-family {repo_arg}` "
                f"(climbs the base chain and derives what the repo lacks)")
    if gguf_mode and not npue_embed and not (target / "config.json").is_file():
        log("[WARN] No config.json in the repo; the engine will derive the config from the GGUF "
            "metadata (llama-family shapes only -- Granite etc. need a config.json).")
    elif gguf_mode and npue_embed and not (target / "config.json").is_file():
        log("[INFO] No config.json in the repo; the NpuEmbeddings adapter derives one from the "
            "GGUF's metadata when it stages the checkpoint.")

    if not size_value:
        size_value = estimate_size(target / "config.json")
    entry = build_entry(base_entry, dir_name, files, size_value)
    entry.setdefault("details", {})["family"] = family
    if projector:
        # build_entry infers this from a `vision*` file name; the projector is mmproj.gguf.
        entry["vlm"] = True
    if gguf_mode:
        entry["details"]["weights"] = "gguf"      # the engine loads model.gguf (q4_1 pool law)
        entry.setdefault("flm_min_version", "0.9.45")
    if npue_embed and args.force:
        # A .npue is packed from the checkpoint beside it and named after the
        # model directory, so replacing the weights without dropping the
        # container would leave the OLD weights packed under the new name --
        # correctly sized and silently wrong. --force is the flag that rewrites
        # the weights, so it is the flag that invalidates the pack.
        stale = sorted(target.glob("*.npue"))
        for p in stale:
            try:
                p.unlink()
            except OSError as ex:
                log(f"[WARN] could not remove stale container {p}: {ex}")
        if stale:
            log(f"[INFO] removed {len(stale)} stale .npue container(s); "
                "the model repacks on first load")
    if npue_embed:
        # build_entry copies npue_design_family / details / label from the template
        # entry, but blanks `url`; restore it so the .npue packer attributes the
        # weights to their source repository (a licensing statement, not optional).
        entry["url"] = base_entry.get("url") or f"https://huggingface.co/{repo}"

    settings_path = user_settings_path(args.config)
    # Pass the tag derived in main() (repo name + --tag); register() must not
    # reconstruct it from the entry, whose `size` is a byte count.
    tag = register(
        entry,
        settings_path,
        system_registry,
        force=rebuild,
        name_override=args.name,
        tag=tag,
    )
    log(f"[INFO] Registered tag '{tag}' in {settings_path}")

    system_root = find_system_xclbin_root()
    # A whisper model takes neither the closed container's xclbins nor the chat
    # open-kernels link: the open whisper engine discovers its shipped
    # whisper_gemm set (whisper_kernels.json + design.json) under
    # <xclbin_root>/xclbins/<model_name>/open_kernels, or beside the model at
    # <model>/open_kernels. Link the latter so the repo-slug directory name is
    # irrelevant.
    if not args.no_xclbin and not whisper_model:
        if npue_embed:
            design = base_entry.get("npue_design_family")
            if design:
                link_npue_design(SYSTEM_XCLBIN_PREFIXES, user_xclbin_dir(args.xclbin_dir),
                                 design, force=rebuild, quiet=args.quiet)
        elif system_root is None:
            log("[WARN] Could not locate system xclbins; skipped symlink.")
        else:
            link_xclbins(
                system_root,
                user_xclbin_dir(args.xclbin_dir),
                dir_name,
                xclbin_source,
                force=rebuild,
                quiet=args.quiet,
            )

    # Open kernels: keyed by this model's spec, not by an template model name.
    # NPU-embedding uses the npue_design_family design set (already installed),
    # not the chat-model open-kernel link, so it is skipped here; whisper does
    # the same by discovering its own set.
    if (args.open_kernels or gguf_kernel_dir or not args.no_xclbin) and not npue_embed \
            and not whisper_model:
        setup_open_kernels(
            target,
            dir_name,
            kernel_roots,
            override=args.open_kernels,
            prefer=str(gguf_kernel_dir) if gguf_kernel_dir else None,
            force=rebuild,
            quiet=args.quiet,
        )

    if whisper_model and not args.no_xclbin:
        link_whisper_set(target, SYSTEM_XCLBIN_PREFIXES, (base_entry or {}).get("name"),
                         force=rebuild, quiet=args.quiet)

    write_vision_sidecar(target, dir_name, quiet=args.quiet)

    print()
    print(f"Done: {dir_name} installed to {target}")
    print(f"Run:  oflm run {tag}   (or: oflm serve {tag})")
    print()
    print("OpenFlowLM discovers this model's registry entry and kernels")
    print("automatically; no OFLM_CONFIG_PATH/OFLM_XCLBIN_PATH exports needed.")
