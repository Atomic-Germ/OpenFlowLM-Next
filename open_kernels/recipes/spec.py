"""ModelSpec: the hyperparameter tuple a recipe composes kernels from.

One plain dataclass, JSON on disk, built from either of the two places a model
already publishes its shape: the HF-style `config.json` OFLM ships beside the
`.q4nx` container, or a GGUF's metadata (`general.architecture`,
`<arch>.embedding_length`, ...). Anything a recipe needs that is not here is
a recipe constant (a family property), not a model property.

Traces: OPEN-SPEC-DERIVE (specs/open-engine/spec.md).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Mapping

LINEAR, FULL, DENSE, DENSE_LOCAL = "linear_attention", "full_attention", "dense", "dense_local"
SHORT_CONV = "short_conv"                             # LFM2: a short depthwise causal conv INSTEAD of attention
MAMBA, MOE_BLOCK = "mamba", "moe"                     # Nemotron-H: a Mamba-2 mixer block / a routed-expert block
# Gemma 4's KV-shared layers have no K / V of their own: they read an earlier layer's cache (gemma4.py kv_sources)
DENSE_SHARED, DENSE_LOCAL_SHARED = "dense_shared", "dense_local_shared"
LAYER_TYPES = (LINEAR, FULL, DENSE, DENSE_LOCAL, SHORT_CONV, MAMBA, MOE_BLOCK, DENSE_SHARED, DENSE_LOCAL_SHARED)   # dense_local: a dense layer with sliding-window attention
# Adding a member here is free: `layer_types` is one field and no shipped spec uses the new
# value, so no hash moves. Adding a dataclass FIELD is not - spec_hash() covers every field.

# ---- the per-role weight format (OPEN-QUANT-Q8). A container stores each tensor at
# q4_1 (5120-byte chunks) or q8 (8704), and which of the two a projection is decides
# whether the kernels stream it at q8 or the packer re-quantizes it. Roles, not tensor
# names, so the recipes stay readable; the deriver maps the names once.
#
# `lm_head` is deliberately NOT a role: the family already fixes the head's format (the
# MoE / qwen35 recipes pack it with `lmhead_q8`, the dense recipes with `std_perm`), so
# putting it in the map would move every shipped model's spec_hash for no kernel change.
QUANT_ROLES = ("attn", "linear", "linear_out", "shared", "ffn", "experts")

# The families whose RoPE pairs ADJACENT dims -- (2i, 2i + 1), llama.cpp's NORM layout, which is
# how every GGUF of the family's architecture defines the rotation. The other families (Qwen,
# Gemma, the neox-style archs) pair (i, i + rot/2) -- what the kernels hard-wire, so half-split
# is the default everywhere and this list switches it (dense.py's geometry, attn.h's
# ATTN_ROPE_IL). A measured family property like QKNORM_POST_ROPE: Llama 3.2's GGUF-direct
# garbage was exactly this -- BOS (position 0, an identity rotation) perfect, every other
# position wrong. Phi-3 and Granite are the same llama.cpp NORM law in principle but stay
# half-split here until their GGUF-direct weights are measured against their own reference the
# way llama's were (Phi-3 also rotates only rotary_dim of a head, and llama.cpp keeps that
# tail in the un-rotated neox-style position: verify before moving either family).
ROPE_INTERLEAVED_FAMILIES = ("llama3",)
# q4_1_gguf: the manifest SECTION a GGUF model loads (the q4_1 chunk law, with the
# pack ops in their GGUF-reading form). Not a weight format a container carries --
# see recipes/gguf.py.
QUANT_FORMATS = ("q4_1", "q4_1_f32", "q4_1_gguf", "q4_0", "q8", "mxfp4", "t2")
DEFAULT_QUANT = "q4_1"
NORM_GROUPS = (1, 2, 4)   # the GroupRMSNorm counts the `ln` kernels build (ln.h LN_GROUPS)
CHUNK_FORMAT = {5120: "q4_1", 8704: "q8"}
# 2560 is deliberately NOT in that table: GPT-OSS ships both its q4_1 projections and its
# MXFP4 experts at that size, so the byte count alone does not name the format and only the
# dtype separates them. A caller that has the dtypes gets the right answer; one that does
# not gets a refusal rather than a guess.
AMBIGUOUS_CHUNK = {2560: {"I8": "q4_1", "U8": "mxfp4"}}


class SpecError(ValueError):
    """The metadata cannot be turned into a ModelSpec; the message names the key."""


@dataclass(frozen=True)
class ModelSpec:
    family: str                       # the recipe: "qwen36moe" | "qwen35" | "qwen3" | "llama3" | "gemma3" | "hunyuan" | "granite" | "phi3" | "qwen2" | "gptoss" | "flint"
    hidden: int
    num_layers: int
    layer_types: tuple[str, ...]      # per layer: LINEAR | FULL | DENSE
    vocab: int                        # lm_head rows (padded)
    real_vocab: int                   # the tokenizer's ids; logits above it are undefined
    # full attention
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int                   # partial RoPE: rotated dims per head
    rope_theta: float
    rope_scaling: dict | None = None  # Llama 3: {"factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"};
                                      # Gemma 3: {"rope_type": "linear", "factor"} (the global layers)
    rope_local_theta: float = 0.0     # Gemma 3: the sliding-window layers' theta (unscaled); 0 = one RoPE for every layer
    sliding_window: int = 0           # rows a dense_local layer attends to (the newest W, itself included)
    qk_norm: bool = True
    attn_gate: bool = True            # sigmoid output gate (a second q-width projection)
    # linear attention (Gated DeltaNet); zeros for a family without it
    lin_key_heads: int = 0
    lin_value_heads: int = 0
    lin_key_dim: int = 0
    lin_value_dim: int = 0
    conv_kernel: int = 0
    # dense FFN (act(gate) * up @ down); 0 for a MoE-only family
    intermediate: int = 0
    activation: str = "silu"          # "silu" | "gelu_tanh"
    sandwich_norms: bool = False      # Gemma: post-attention and post-FFN norms on the block outputs, pre-FFN norm on the residual
    # MoE; num_experts == 0 means dense
    num_experts: int = 0
    experts_per_tok: int = 0
    moe_intermediate: int = 0
    shared_expert_intermediate: int = 0   # 0 = no shared expert
    norm_eps: float = 1e-6
    # K2's GroupRMSNorm: one RMS per contiguous hidden/`norm_groups` span; 1 is every other family's single RMS. NOT a family property:
    # it is the norm's own arithmetic, so it lives on the spec like norm_eps -- but it serialises
    # and hashes exactly as the pre-field specs did while it is 1 (to_dict below), the same way
    # canonical_quant keeps a no-q8 model hashing as the bare string.
    norm_groups: int = 1
    # Gemma 4 (OPEN-FAMILY-GEMMA4): the GLOBAL (`dense`) layers' own attention geometry, and
    # four pieces of arithmetic no dense family had. Every one is zero / False on every other
    # family and dropped from to_dict() at that value, exactly as norm_groups is, so no
    # shipped spec's hash moves. The sliding (`dense_local`) layers use the fields above.
    global_head_dim: int = 0          # a `dense` layer's head dim (Gemma 4 12B: 512); 0 = head_dim
    global_kv_heads: int = 0          # ... and its kv heads (1); 0 = num_kv_heads
    global_rotary_dim: int = 0        # proportional RoPE: dims rotated per global head (128 of 512),
                                      # pairs (i, i + global_head_dim/2), theta^(-2i/global_head_dim)
    attn_k_eq_v: bool = False         # the global layers have no v_proj: V is the raw k projection
    v_norm: bool = False              # a weightless RMSNorm on V (every layer)
    attn_scale: float = 0.0           # the score scale; 0 = 1/sqrt(head_dim) (Gemma 4: 1.0)
    final_softcap: float = 0.0        # logits = c * tanh(logits / c); 0 = none
    # the weight format: the string every role is at ("q4_1"), or a role -> format map
    # carrying only the roles that differ from it (`{"attn": "q8"}`). QUANT_ROLES above.
    quant: str | dict = DEFAULT_QUANT
    extra: dict = field(default_factory=dict)   # informational (model name, source)
    # Activation-side Walsh-Hadamard (PrismML's rotated-basis ternary models, Ternary Bonsai 2):
    # {"block": 1024, "og_signs": [+-1 x attention-output width]}. Every projection input goes
    # through H/sqrt(block) per block before its GEMV; the converter folded every other sign
    # into weights (OPEN-HADAMARD). None for every other model, and then absent from to_dict(),
    # so no shipped spec_hash moves. "lm_head": "rotated" when the container's head is the
    # rotated ternary weight itself (its input goes through the transform too; the recipe runs
    # it as t2) -- absent for a container whose head was un-rotated to q8 at conversion.
    hadamard: dict | None = None
    # Flint (OPEN-FAMILY-FLINT): the leading layers whose FFN is a dense `intermediate`-wide MLP
    # instead of the experts (`mlp_only_layers` [0, 1]). 0 on every other family and then absent
    # from to_dict(), as norm_groups is, so no shipped spec_hash moves.
    dense_lead: int = 0
    # Xing 4.0 (OPEN-FAMILY-XING): multi-head latent attention (DeepSeek-V2/V3 MLA: q through a
    # q_lora_rank bottleneck, K / V through a kv_lora_rank latent plus a shared rope key) and the
    # manifold-constrained hyper-connections (mHC: `mult` residual streams mixed by a Sinkhorn
    # matrix around every sublayer). None on every other family and then absent from to_dict(),
    # as hadamard is, so no shipped spec_hash moves.
    mla: dict | None = None           # {"q_lora_rank", "kv_lora_rank", "qk_nope_dim", "qk_rope_dim", "v_head_dim"}
    hyper: dict | None = None         # {"mult", "sinkhorn_iters", "eps", "clamp"}

    # Optional GGUF-named per-tensor carriage, e.g. blk.3.attn_v.weight -> q8.
    # Absent on legacy specs so their serialization and hashes stay unchanged.
    tensor_quant: dict[str, str] = field(default_factory=dict)
    # Gemma 4 E2B / E4B (family gemma4e); dropped from to_dict() at 0 like the fields above
    intermediate_shared: int = 0      # the KV-shared layers' FFN width (E2B doubles it); 0 = intermediate
    ple_dim: int = 0                  # per-layer input width (hidden_size_per_layer_input); 0 = none

    # ---- derived
    @property
    def lin_qkv_dim(self) -> int:
        """Rows of the fused q|k|v projection of a linear layer: 2 key groups + value."""
        return 2 * self.lin_key_heads * self.lin_key_dim + self.lin_value_heads * self.lin_value_dim

    @property
    def lin_value_width(self) -> int:
        return self.lin_value_heads * self.lin_value_dim

    @property
    def attn_q_width(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def attn_kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def has_linear(self) -> bool:
        return LINEAR in self.layer_types

    @property
    def has_full(self) -> bool:
        return FULL in self.layer_types

    @property
    def has_dense(self) -> bool:
        return any(t in self.layer_types for t in (DENSE, DENSE_LOCAL, DENSE_SHARED, DENSE_LOCAL_SHARED))

    @property
    def has_local(self) -> bool:
        return DENSE_LOCAL in self.layer_types or DENSE_LOCAL_SHARED in self.layer_types

    @property
    def has_short_conv(self) -> bool:
        return SHORT_CONV in self.layer_types

    # ---- the weight format, per role
    @property
    def quant_map(self) -> dict[str, str]:
        """role -> format, every role present."""
        if isinstance(self.quant, str):
            return {r: self.quant for r in QUANT_ROLES}
        return {r: self.quant.get(r, DEFAULT_QUANT) for r in QUANT_ROLES}

    @property
    def reads_gguf(self) -> bool:
        """True when the weights come from a GGUF FILE rather than a `.q4nx` container.

        TWO quant names say so, and they are not the same thing: `q4_1_f32` is the old
        f32-scale twin's chunk law, and `q4_1_gguf` is the q4_1 chunk law with the pack
        ops in their GGUF-reading form. The manifest's `gguf` section moved to
        `q4_1_gguf` (the law every container uses), so every decision that means "these
        weights are a GGUF" must ask THIS, not `== "q4_1_f32"` -- the lm_head op and
        Gemma3's embedding scale were both left behind by that move, and a GGUF then
        failed at load with "only std_perm_gguf packs GGUF tensors".
        """
        return self.quant in ("q4_1_f32", "q4_1_gguf", "q4_0")

    def quant_of(self, role: str) -> str:
        if role not in QUANT_ROLES:
            raise SpecError(f"no quant role {role!r} (have {list(QUANT_ROLES)})")
        return self.quant_map[role]

    @property
    def q8_roles(self) -> frozenset:
        return frozenset(r for r, f in self.quant_map.items() if f == "q8")

    def canonical_quant(self):
        """The form that goes on disk and into the hashes: the bare string when every role
        is at the default, else only the roles that differ. This is what keeps a model with
        no q8 projection hashing, and serialising, exactly as it did before roles existed."""
        m = self.quant_map
        if all(f == DEFAULT_QUANT for f in m.values()):
            return DEFAULT_QUANT
        if isinstance(self.quant, str):
            return self.quant
        return {r: m[r] for r in QUANT_ROLES if m[r] != DEFAULT_QUANT}

    def quant_hash(self) -> str:
        """A short stable hash of the quant map; "" when nothing is at q8. Build directory
        names carry it so a q8 variant is a different kernel set without renaming the
        directories every shipped model already builds into."""
        q = self.canonical_quant()
        if self.tensor_quant:
            key = {"quant": q, "tensor_quant": self.tensor_quant}
            return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
        if self.hadamard:
            # a rotated-basis model is a different kernel set at either weight format
            # (OPEN-HADAMARD): its preps carry the transform and the og sign table
            key = {"quant": q, "hadamard": self.hadamard["block"],
                   "og": hashlib.sha256(bytes(v < 0 for v in self.hadamard["og_signs"])).hexdigest()[:16]}
            return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
        if not self.q8_roles:
            return ""
        return hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()[:8]

    @property
    def rope_interleaved(self) -> bool:
        """The RoPE pairing law this family's GGUF uses: True for the interleaved (2i, 2i + 1)
        NORM archs, False for half-split (i, i + rot/2). Family-driven, like qk_norm: the law
        comes from the architecture, never from a per-model field."""
        return self.family in ROPE_INTERLEAVED_FAMILIES

    def rope_inv_freq(self, local: bool = False, ctx: int | None = None) -> list[float]:
        """The inverse frequency of each rotary pair i < rotary_dim/2: theta^(-2i/rot), with Llama 3's
        wavelength-dependent scaling, a linear factor, or Phi-3's longrope factor lists when
        `rope_scaling` says so (HF's _compute_llama3_parameters / _compute_linear_scaling_rope_parameters
        / _compute_longrope_parameters). `local`: the sliding-window layers' table (Gemma:
        rope_local_theta, unscaled). `ctx`: the context the table serves -- longrope takes its
        long factors above original_max_position_embeddings and its short ones otherwise."""
        import math
        if self.global_rotary_dim and not local:
            # Gemma 4's "proportional" RoPE (HF _compute_proportional_rope_parameters): only
            # the first global_rotary_dim/2 pairs turn, at theta^(-2i/HEAD_DIM) -- the head
            # dim, not the rotated width, is the denominator -- and each pairs dim i with
            # i + head_dim/2. The pairs past them have inv_freq 0 (no rotation), so the table
            # stops here and the kernel's pair distance (attn.h ATTN_ROPE_PAIR) carries the rest.
            hd = self.global_head_dim or self.head_dim
            return [self.rope_theta ** (-2 * i / hd) for i in range(self.global_rotary_dim // 2)]
        half = self.rotary_dim // 2
        if local:
            theta = self.rope_local_theta or self.rope_theta
            return [theta ** (-i / half) for i in range(half)]
        inv = [self.rope_theta ** (-i / half) for i in range(half)]
        sc = self.rope_scaling
        if sc and sc.get("rope_type") == "linear":
            return [f / float(sc["factor"]) for f in inv]
        if sc and sc.get("rope_type") == "longrope":
            long = ctx is not None and ctx > float(sc["original_max_position_embeddings"])
            fac = sc["long_factor"] if long else sc["short_factor"]
            return [f / float(x) for f, x in zip(inv, fac)]
        if sc and sc.get("rope_type") == "yarn":
            return _yarn_inv_freq(inv, self.rotary_dim, self.rope_theta, sc)
        if sc:
            factor = float(sc["factor"])
            lo, hi = float(sc["low_freq_factor"]), float(sc["high_freq_factor"])
            old = float(sc["original_max_position_embeddings"])
            low_wl, high_wl = old / lo, old / hi
            out = []
            for f in inv:
                wl = 2 * math.pi / f
                if wl < high_wl:
                    out.append(f)
                elif wl > low_wl:
                    out.append(f / factor)
                else:
                    smooth = (old / wl - lo) / (hi - lo)
                    out.append((1 - smooth) * f / factor + smooth * f)
            inv = out
        return inv

    def rope_scale(self) -> float:
        """What cos and sin are multiplied by: longrope's attention factor
        sqrt(1 + ln(factor) / ln(original_max_position_embeddings)), yarn's
        0.1 * ln(factor) + 1, 1.0 for everyone else."""
        import math
        sc = self.rope_scaling
        if sc and sc.get("rope_type") == "longrope":
            return math.sqrt(1.0 + math.log(float(sc["factor"])) / math.log(float(sc["original_max_position_embeddings"])))
        if sc and sc.get("rope_type") == "yarn":
            if sc.get("attention_factor") is not None:
                return float(sc["attention_factor"])
            factor = float(sc["factor"])
            return 1.0 if factor <= 1.0 else 0.1 * math.log(factor) + 1.0
        return 1.0

    # ---- serialisation
    def to_dict(self) -> dict:
        d = asdict(self)
        d["layer_types"] = list(self.layer_types)
        d["quant"] = self.canonical_quant()
        if d.get("hadamard") is None:
            d.pop("hadamard", None)
        if d["norm_groups"] == 1:
            del d["norm_groups"]   # what every shipped spec serialised before the field existed
        for k in GEMMA4_FIELDS:
            if d[k] == _DEFAULTS[k]:
                del d[k]           # the Gemma 4 fields, likewise: absent on every other family
        if d["dense_lead"] == 0:
            del d["dense_lead"]    # Flint's, likewise
        for k in ("mla", "hyper"):
            if d.get(k) is None:
                d.pop(k, None)     # Xing's, likewise
        if not d["tensor_quant"]:
            del d["tensor_quant"]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ModelSpec":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise SpecError(f"unknown ModelSpec field(s): {unknown}")
        kw = dict(d)
        kw["layer_types"] = tuple(kw["layer_types"])
        q = kw.get("quant", DEFAULT_QUANT)
        if isinstance(q, Mapping):
            bad = sorted(set(q) - set(QUANT_ROLES))
            if bad:
                raise SpecError(f"quant: unknown role(s) {bad} (have {list(QUANT_ROLES)})")
            kw["quant"] = {r: v for r, v in q.items() if v != DEFAULT_QUANT}
        elif not isinstance(q, str):
            raise SpecError("quant must be a format name or a role -> format map")
        for t in kw["layer_types"]:
            if t not in LAYER_TYPES:
                raise SpecError(f"layer_types: unknown layer type {t!r}")
        if len(kw["layer_types"]) != kw["num_layers"]:
            raise SpecError(f"layer_types has {len(kw['layer_types'])} entries, num_layers is {kw['num_layers']}")
        if kw.get("norm_groups", 1) not in NORM_GROUPS:
            raise SpecError(f"norm_groups {kw['norm_groups']!r}: only 1 (a single RMS), 2 or 4 (K2's groups) exist")
        from .dense_precision import validate_selector
        validate_selector(kw.get("tensor_quant", {}), kw["num_layers"])
        return cls(**kw)

    @classmethod
    def from_json(cls, s: str) -> "ModelSpec":
        return cls.from_dict(json.loads(s))

    def spec_hash(self) -> str:
        """Stable hash of the hyperparameters (not of `extra`)."""
        d = self.to_dict()
        d.pop("extra", None)
        return "sha256:" + hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    # The spec fields that do NOT change the compiled kernels: the depth (the
    # manifest drives the layer loop; the kernel is the same for any depth),
    # the layer sequence (WHICH designs a model needs is what matters, not how
    # many of each it stacks), the tokenizer's id count (the real count only
    # masks the logits at runtime) and the informational extras.
    #
    # `vocab` is here for the same reason, and it took a false gate to see it:
    # the head is compiled for the SET's row count, and a model whose head is
    # narrower is packed into it with the rows past its own zero-filled
    # (pools.cpp: "padded rows: zeroed scales/codes"). So a set built for a
    # container whose vocabulary was padded serves a GGUF of the same family
    # whose head is smaller -- Gemma 3 4B is exactly that (the set has 262208
    # rows, the GGUF 262144) -- and a packing choice must not read as
    # geometry. The one direction that is NOT free is the other one: rows the
    # set does not have cannot be packed, so `serves()` below carries the
    # asymmetry the hash cannot. Do not compare vocabs in the hash; ask
    # `serves()`.
    _KERNEL_INDEPENDENT = ("num_layers", "real_vocab", "extra", "layer_types", "vocab")

    def kernel_hash(self, ignore: tuple[str, ...] = ()) -> str:
        """The hash of the geometry the KERNELS depend on.

        Two specs with the same kernel hash need the same compiled xclbins. The
        depth is the manifest's business (the loop it drives), not the
        kernels': so a fine-tune of a model -- a different depth, the same
        width -- runs on the base model's kernels, and this hash is how it
        finds them. The full spec_hash stays the manifest's identity (it names
        the layer loop), so a set of kernels is still matched to a model
        exactly; this is the coarser key that says "these kernels serve you".
        """
        d = self.to_dict()
        for k in (*self._KERNEL_INDEPENDENT, *ignore):
            d.pop(k, None)
        d["layer_types"] = sorted(set(self.layer_types))   # which designs, not how many
        # The eps rides in the norm design's env as f"{eps:g}", so the two
        # spellings of it ("1e-06" and the f32-rounded "9.999999974752427e-07")
        # compile the same kernel -- the hash must not tell them apart.
        d["norm_eps"] = float(f"{self.norm_eps:g}")
        return "sha256:" + hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    def serves(self, model: "ModelSpec") -> str | None:
        """None when a kernel set built for THIS spec can run `model`, else why not.

        `kernel_hash` says two models need the same xclbins. This says whether the set
        that was BUILT for this spec can carry that model's weights, which is a weaker
        and one-sided relation because the pack zero-fills:

          * a model whose head is narrower than the set's is packed into it, the rows
            past the model's own left zero (pools.cpp), so the set serves it;
          * a model whose head is wider is not -- the rows are simply not in the set,
            and the head kernel would stream past its pool.

        A container that padded its vocabulary is therefore not a different geometry
        from the same model's GGUF, which is what a hash over `vocab` claimed (Gemma 3
        4B: set 262208 rows, GGUF 262144, every other field equal). The check belongs
        here, where a set is chosen, not in the hash, where it refused a model the set
        serves.
        """
        if self.kernel_hash() != model.kernel_hash():
            return "a different geometry"
        if self.vocab < model.vocab:
            return (f"a {self.vocab}-row head and this model's is {model.vocab} "
                    f"(the set cannot carry rows it was not built for)")
        return None

    # ---- sources
    @classmethod
    def from_hf_config(cls, cfg: Mapping[str, Any], real_vocab: int | None = None) -> "ModelSpec":
        """From the HF-style config.json OFLM ships with a model.

        `real_vocab` is the tokenizer's id count (tokenizer.json); it defaults
        to vocab_size, which for OFLM's Qwen3.6 containers is the padded lm_head
        row count -- pass the real one when the tokenizer is at hand."""
        mt = cfg.get("model_type")
        if mt not in HF_FAMILIES:
            raise SpecError(f"model_type {mt!r} has no recipe (known: {sorted(HF_FAMILIES)})")
        return HF_FAMILIES[mt](cfg, real_vocab)

    @classmethod
    def from_gguf_metadata(cls, md: Mapping[str, Any], tensors=None, *, tensor_types=None) -> "ModelSpec":
        """From a GGUF's key/value metadata (llama.cpp's key names).

        `tensors` is the file's tensor names, when the caller has them: the
        depth and the layer types are read off the weights, because a fine-tune
        can differ from the pattern the header's interval describes (the
        Qwen3.8-9B distill has two full attention layers at the end where the
        interval says one). `tensor_types`, when supplied, is the complete dense
        tensor-name -> GGML type-name map. It derives explicit per-tensor carriage
        without collapsing a mixed Q4_K_M file to one format per role. Runtime
        export of that selector remains gated on per-layer variant dispatch.
        """
        arch = md.get("general.architecture")
        if arch not in GGUF_FAMILIES:
            raise SpecError(f"general.architecture {arch!r} has no recipe (known: {sorted(GGUF_FAMILIES)})")
        spec = GGUF_FAMILIES[arch](md, tensors)
        if tensor_types is not None:
            from .dense_precision import from_gguf_types, layer_formats
            from .dense import DENSE_FAMILIES
            if spec.family not in DENSE_FAMILIES:
                raise SpecError("tensor_types carriage currently requires a dense family")
            selector = from_gguf_types(tensor_types, spec.num_layers)
            if not selector:
                raise SpecError("tensor_types contains no dense projections")
            spec = replace(spec, tensor_quant=selector)
            for layer in range(spec.num_layers):
                layer_formats(spec, layer)  # a full model derivation must cover every layer
        return spec


GEMMA4_FIELDS = ("global_head_dim", "global_kv_heads", "global_rotary_dim", "attn_k_eq_v", "v_norm",
                 "attn_scale", "final_softcap", "intermediate_shared", "ple_dim")
_DEFAULTS = {f.name: f.default for f in fields(ModelSpec) if f.name in GEMMA4_FIELDS}


def _need(d: Mapping[str, Any], key: str, what: str = "config.json"):
    if key not in d:
        raise SpecError(f"{what} lacks {key!r}")
    return d[key]


def _yarn_inv_freq(inv: list[float], rot: int, theta: float, sc: Mapping[str, Any]) -> list[float]:
    """YaRN's inverse frequencies (HF's _compute_yarn_parameters). Each rotary pair is either
    left alone -- it completes few enough turns inside the original context that the model has
    seen its whole range -- or divided by `factor`, which is plain position interpolation. The
    pairs in between take a linear blend of the two, over the dim range where beta_fast and
    beta_slow rotations fit in `original_max_position_embeddings`.

    HF's `linear_ramp_factor` indexes its rot/2 pairs against bounds computed on the rot
    scale; that asymmetry is reproduced here rather than corrected, because the position
    table has to be the one the weights were trained against."""
    import math
    import os
    factor = float(sc["factor"])
    orig = float(sc["original_max_position_embeddings"])
    beta_fast = float(sc.get("beta_fast") or 32)
    beta_slow = float(sc.get("beta_slow") or 1)

    def corr(rotations: float) -> float:
        return rot * math.log(orig / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low, high = corr(beta_fast), corr(beta_slow)
    if sc.get("truncate", True) or sc.get("truncate_bounds"):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0.0), min(high, rot - 1.0)
    if low == high:
        high += 0.001                      # HF prevents the singularity the same way
    out = []
    for i, f in enumerate(inv):
        ramp = min(max((i - low) / (high - low), 0.0), 1.0)
        extrap = 1.0 - ramp
        out.append(f / factor * (1.0 - extrap) + f * extrap)
    return out


def _layer_types_hf(cfg: Mapping[str, Any], n: int) -> tuple[str, ...]:
    if "layer_types" in cfg:
        lt = tuple(cfg["layer_types"])
        if len(lt) != n:
            raise SpecError(f"layer_types has {len(lt)} entries, num_hidden_layers is {n}")
        bad = sorted({t for t in lt if t not in (LINEAR, FULL)})
        if bad:
            raise SpecError(f"layer_types: unknown layer type(s) {bad}")
        return lt
    interval = _need(cfg, "full_attention_interval")
    if interval <= 0:
        raise SpecError("full_attention_interval must be positive")
    return tuple(FULL if (l + 1) % interval == 0 else LINEAR for l in range(n))


def _qwen36moe_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    # Published Qwen3.5 MoE VLMs keep the decoder under text_config, while
    # converted OFLM containers put the same fields at the top level.  The
    # decoder geometry is shared by text-only fine-tunes of the 35B model.
    if cfg.get("model_type") == "qwen3_5_moe" and "text_config" in cfg:
        text = cfg["text_config"]
        if not isinstance(text, Mapping) or text.get("model_type") != "qwen3_5_moe_text":
            raise SpecError("qwen3_5_moe: text_config must be a qwen3_5_moe_text decoder")
        cfg = {**text, "model_type": cfg["model_type"]}
    n = _need(cfg, "num_hidden_layers")
    rope = cfg.get("rope_parameters", {})
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise SpecError("config.json lacks 'rope_theta' (top level or rope_parameters)")
    prf = rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))
    hd = _need(cfg, "head_dim")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="qwen36moe",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=_layer_types_hf(cfg, n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(cfg, "num_attention_heads"),
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=int(round(hd * prf)),
        rope_theta=float(theta),
        qk_norm=True,
        attn_gate=bool(cfg.get("attn_output_gate", True)),
        lin_key_heads=_need(cfg, "linear_num_key_heads"),
        lin_value_heads=_need(cfg, "linear_num_value_heads"),
        lin_key_dim=_need(cfg, "linear_key_head_dim"),
        lin_value_dim=_need(cfg, "linear_value_head_dim"),
        conv_kernel=_need(cfg, "linear_conv_kernel_dim"),
        num_experts=_need(cfg, "num_experts"),
        experts_per_tok=_need(cfg, "num_experts_per_tok"),
        moe_intermediate=_need(cfg, "moe_intermediate_size"),
        shared_expert_intermediate=cfg.get("shared_expert_intermediate_size", 0),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _layer_types_gguf(tensors, n: int, interval: int) -> tuple[str, ...]:
    """The per-layer types, read off the FILE's tensors.

    The header's full_attention_interval describes the pattern llama.cpp
    assumed; a file can differ from it, and the tensors are the truth: a
    linear layer carries the fused attn_qkv, a full one the separate
    attn_q / attn_k / attn_v. The interval is the fallback for a file whose
    tensor names are not in llama.cpp's convention.
    """
    if not tensors:
        return tuple(FULL if (l + 1) % interval == 0 else LINEAR for l in range(n))
    # the MTP head is a whole extra block whose regular tensors look like a full
    # attention layer's, so whole blocks carrying a nextn tensor are excluded
    nextn = {int(m.group(1)) for nm in tensors
             if ".nextn." in str(nm)
             for m in [re.match(r"blk\.(\d+)\.", str(nm))] if m}
    linear: set[int] = set()
    full: set[int] = set()
    for name in tensors:
        m = re.match(r"blk\.(\d+)\.(attn_qkv|attn_q)\.", str(name))
        if not m or int(m.group(1)) in nextn:
            continue
        (linear if m.group(2) == "attn_qkv" else full).add(int(m.group(1)))
    if not linear and not full:
        return tuple(FULL if (l + 1) % interval == 0 else LINEAR for l in range(n))
    out = []
    for l in range(n):
        if l in linear:
            out.append(LINEAR)
        elif l in full:
            out.append(FULL)
        else:
            out.append(FULL if (l + 1) % interval == 0 else LINEAR)
    return tuple(out)


def _spec_layers(md: Mapping[str, Any], a: str, n: int) -> int:
    """The layers the KERNELS run: `block_count` minus the speculative (MTP / NextN) tail.

    llama.cpp appends a multi-token-prediction block (or a few) to models that ship one and
    records them as `<arch>.nextn_predict_layers` (Qwen3.5 writes `mtp_num_hidden_layers`
    in its config). GGUF-direct does not implement that block yet -- it is a second forward
    pass, not another layer -- so the spec must describe the 32 blocks the kernels run, not
    the 33 in the file: with the file's count, the model matched no set, a sibling was built
    for 33 layers, and the config (32) then disagreed with it at load
    ("config.json layer_types differ from the kernel set's (32 layers)"). The tensors of the
    tail blocks are simply not packed.
    """
    mtp = md.get(f"{a}.nextn_predict_layers")
    if mtp is None:
        mtp = md.get(f"{a}.mtp_num_hidden_layers")
    mtp = int(mtp or 0)
    if mtp < 0 or mtp >= n:
        raise SpecError(f"{a}: nextn/mtp layers {mtp} is not a tail of block_count {n}")
    return n - mtp


def _qwen36moe_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = _spec_layers(md, a, k("block_count"))
    if tensors:
        # the depth the WEIGHTS have -- minus the MTP head. A file can carry one
        # more block than the stack (Qwen3.5's nextn prediction layer: a blk.N
        # whose tensors include nextn.eh_proj / enorm / hnorm), and llama.cpp's
        # block_count counts it. It is repack material, not a stack layer, so
        # the depth and the layer types below read only the real ones.
        nextn = {int(m.group(1)) for nm in tensors
                 if ".nextn." in str(nm)
                 for m in [re.match(r"blk\.(\d+)\.", str(nm))] if m}
        stack = {int(m.group(1)) for m in
                 (re.match(r"blk\.(\d+)\.", str(nm)) for nm in tensors) if m} - nextn
        if stack:
            n = max(stack) + 1
    hd = k("attention.key_length")
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    interval = k("full_attention_interval")
    if interval <= 0:
        raise SpecError(f"{a}.full_attention_interval must be positive")
    conv = k("ssm.conv_kernel")
    key_heads, val_heads = k("ssm.group_count"), k("ssm.time_step_rank")
    key_dim = k("ssm.state_size")
    inner = k("ssm.inner_size")
    if inner % val_heads:
        raise SpecError(f"{a}.ssm.inner_size {inner} is not a multiple of ssm.time_step_rank {val_heads}")
    return ModelSpec(
        family="qwen36moe",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=_layer_types_gguf(tensors, n, interval),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=k("attention.head_count"),
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        qk_norm=True,
        attn_gate=True,
        lin_key_heads=key_heads,
        lin_value_heads=val_heads,
        lin_key_dim=key_dim,
        lin_value_dim=inner // val_heads,
        conv_kernel=conv,
        num_experts=k("expert_count"),
        experts_per_tok=k("expert_used_count"),
        moe_intermediate=k("expert_feed_forward_length"),
        shared_expert_intermediate=md.get(f"{a}.expert_shared_feed_forward_length", 0),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _qwen35_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Qwen3.5 dense: the Qwen3.6-MoE layer with the MoE block replaced by a silu-gated
    dense FFN. Every other field is the MoE's -- `layer_types` (3 linear : 1 full),
    `attn_output_gate`, head_dim 256, partial RoPE 0.25, 16 linear key heads of 128,
    conv kernel 4 -- so the field reads are `_qwen36moe_hf`'s.

    Qwen publishes the tower inside a `text_config` (`model_type: qwen3_5_text`) under a
    `qwen3_5` VLM wrapper; OFLM's containers flatten it. Both are read here.
    Images always route to the closed engine (the open one has no vision path)."""
    tc = cfg.get("text_config", cfg)
    if tc.get("num_experts") or tc.get("moe_intermediate_size"):
        raise SpecError("qwen3_5: num_experts / moe_intermediate_size say this is the MoE "
                        "variant (model_type qwen3_5_moe), not the dense one")
    s = _qwen36moe_hf(dict(tc, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
                           shared_expert_intermediate_size=0, model_type=tc.get("model_type", "qwen3_5")),
                      real_vocab)
    d = s.to_dict()
    d.update(family="qwen35", intermediate=_need(tc, "intermediate_size"),
             activation="silu" if tc.get("hidden_act", "silu") == "silu" else tc["hidden_act"])
    d["extra"] = {"model_type": cfg.get("model_type", tc.get("model_type")), "source": "hf_config"}
    ph = cfg.get("prism_hadamard")
    if ph is not None:
        d["hadamard"] = _prism_hadamard(ph, spec_width=d["lin_value_heads"] * d["lin_value_dim"]
                                        or d["num_heads"] * d["head_dim"])
    spec = ModelSpec.from_dict(d)
    if spec.activation != "silu":
        raise SpecError(f"qwen3_5: hidden_act {spec.activation!r} is not silu")
    return spec


def _prism_hadamard(ph: Mapping[str, Any], spec_width: int) -> dict:
    """The container's `prism_hadamard` block (q4nx-build's Bonsai path) -> ModelSpec.hadamard.
    Only the 1024 block the kernels implement, and an og sign vector as wide as the attention
    output, are accepted -- anything else is a different model than the one this was built for."""
    block = int(ph.get("block_size", 0))
    if block != 1024:
        raise SpecError(f"prism_hadamard.block_size {block}: only 1024 is implemented")
    signs = [int(v) for v in ph.get("og_signs", [])]
    if len(signs) != spec_width or any(v not in (1, -1) for v in signs):
        raise SpecError(f"prism_hadamard.og_signs: want {spec_width} values of +-1, got {len(signs)}")
    hd = {"block": block, "og_signs": signs}
    head = ph.get("lm_head", "unrotated")
    if head == "rotated":
        hd["lm_head"] = "rotated"            # OPEN-QUANT-T2: the head runs as t2 (lm_head_t2)
    elif head != "unrotated":
        raise SpecError(f"prism_hadamard.lm_head {head!r}: 'rotated' or 'unrotated'")
    return hd


def _qwen35_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    """arch `qwen35` (the dense line; the MoE is `qwen35moe`). llama.cpp writes the same
    ssm.* / full_attention_interval keys as the MoE plus `feed_forward_length`, and no
    expert keys -- read off Qwen3.8-9B-Distill-Q8_0.gguf, 2026-09-06."""
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    for bad in ("expert_count", "expert_feed_forward_length"):
        if md.get(f"{a}.{bad}"):
            raise SpecError(f"{a}: {bad} says this is the MoE variant (architecture qwen35moe)")
    base = _qwen36moe_gguf({**md, f"{a}.expert_count": 0, f"{a}.expert_used_count": 0,
                            f"{a}.expert_feed_forward_length": 0}, tensors)
    d = base.to_dict()
    d.update(family="qwen35", intermediate=k("feed_forward_length"))
    return ModelSpec.from_dict(d)


def _qwen3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Qwen3 dense: GQA with q/k RMSNorm, full RoPE, no attention gate, silu-gated FFN."""
    n = _need(cfg, "num_hidden_layers")
    hd = _need(cfg, "head_dim")
    vocab = _need(cfg, "vocab_size")
    if cfg.get("use_sliding_window"):
        raise SpecError("qwen3: use_sliding_window is not supported by the dense recipe")
    return ModelSpec(
        family="qwen3",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(cfg, "num_attention_heads"),
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        qk_norm=True,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _dflash2_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """A DFlash 2 block drafter (q4nx-build --dflash2-drafter): five Qwen3 layers in the 1024-block
    Hadamard basis, every matrix ternary. The kernels see only the matrix shapes; the drafter's own
    constants (taps, conv, selector, mask id) ride in `extra` for the engine (OPEN-DRAFT-DFLASH2)."""
    n = _need(cfg, "num_hidden_layers")
    hd = _need(cfg, "head_dim")
    vocab = _need(cfg, "vocab_size")
    hb = _need(cfg, "hadamard")
    if int(hb.get("block_size", 0)) != 1024:
        raise SpecError(f"dflash2: hadamard.block_size {hb.get('block_size')} (the kernels' transform is 1024-wide)")
    return ModelSpec(
        family="dflash2",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(cfg, "num_attention_heads"),
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        sliding_window=int(cfg.get("sliding_window", 0)),
        qk_norm=True,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        hadamard={"block": 1024, "og_signs": []},
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               "dflash2": {k: cfg[k] for k in ("target_layer_ids", "conv_kernel_size", "conv_group_size",
                                               "selector_rank", "selector_top_k", "mask_token_id")}},
    )


def _qwen3vl_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Qwen3-VL: the decoder is Qwen3 dense, so it derives as one and links to a Qwen3
    bundle of the same geometry. M-RoPE only changes the position table the engine hands
    the kernels, so it does not reach the spec, and neither does the tower -- the vision
    side is VitConfig's, read from `vision_config`.

    Raw HF nests the decoder under `text_config`; the container OFLM ships flattens it."""
    inner = cfg.get("text_config")
    text = {**inner, "model_type": cfg["model_type"]} if isinstance(inner, Mapping) else cfg
    return _qwen3_hf(text, real_vocab)


def _qwen25vl_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Qwen2.5-VL: the decoder is Qwen2.5 dense, so it derives as one and links to a Qwen2
    bundle of the same geometry -- the 3B's text half hashes to exactly what the shipped
    Qwen2.5-3B-Instruct container does. M-RoPE only changes the position records the engine
    builds, never the kernels, so it does not reach the spec; the tower is VitConfig's, read
    from `vision_config`, which this family's container carries in the plain transformers
    keys.

    OFLM's container flattens the decoder to the top level; raw HF nests it under
    `text_config`."""
    inner = cfg.get("text_config")
    text = {**inner, "model_type": cfg["model_type"]} if isinstance(inner, Mapping) else cfg
    return _qwen2_hf(text, real_vocab)


def _qwen2_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Qwen2.5 dense: GQA without q/k norms, full RoPE, silu-gated FFN. The one thing that
    sets it apart -- a per-channel bias on q/k/v -- is a family property the dense recipe
    carries (`dense.QKV_BIAS_FAMILIES`, attn.h's ATTN_QKV_BIAS), not a field here."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hidden = _need(cfg, "hidden_size")
    # Qwen2.5's configs predate the key; Qwen3's always carry it.
    if "head_dim" in cfg:
        hd = cfg["head_dim"]
    elif hidden % heads:
        raise SpecError(f"qwen2: no head_dim in config.json and hidden_size {hidden} is not "
                        f"a multiple of num_attention_heads {heads}")
    else:
        hd = hidden // heads
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="qwen2",
        hidden=hidden,
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        qk_norm=False,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


_LFM2_LAYER_NAMES = {"conv": SHORT_CONV, SHORT_CONV: SHORT_CONV, FULL: FULL}


def _lfm2_layer_types(cfg: Mapping[str, Any], n: int) -> tuple[str, ...]:
    """LFM2 says which layers keep attention one of two ways: `layer_types`, the list
    `Lfm2Config` builds ("conv" / "full_attention"), or `full_attn_idxs`, the index list the
    container ships. Either way the rest are short-conv layers."""
    if "layer_types" in cfg:
        lt = list(cfg["layer_types"])
        if len(lt) != n:
            raise SpecError(f"layer_types has {len(lt)} entries, num_hidden_layers is {n}")
        bad = sorted({t for t in lt if t not in _LFM2_LAYER_NAMES})
        if bad:
            raise SpecError(f"lfm2: layer_types: {bad} is not a layer type this family has "
                            f"(have {sorted(_LFM2_LAYER_NAMES)})")
        return tuple(_LFM2_LAYER_NAMES[t] for t in lt)
    idxs = set(_need(cfg, "full_attn_idxs"))
    return tuple(FULL if l in idxs else SHORT_CONV for l in range(n))


def _lfm2_published_ff(cfg: Mapping[str, Any]) -> int:
    """The FFN width the CONFIG states, before transformers' two-thirds adjustment.

    `Lfm2Config.__post_init__` lets `block_ff_dim` override `intermediate_size`, and
    `Lfm2MLP` then takes two thirds of it. So config.json says 12288 where the kernels run
    8192 on the 1.2B: the manifest's `hf_config_check` has to compare the PUBLISHED value,
    or the engine refuses a correct model at load ("intermediate_size = 12288, the kernel
    set was built for 8192").
    """
    return int(cfg["block_ff_dim"] if "block_ff_dim" in cfg else _need(cfg, "intermediate_size"))


def _lfm2_ff_dim(cfg: Mapping[str, Any]) -> int:
    """The FFN width, by transformers' own rule: `block_ff_dim` overrides `intermediate_size`
    (`Lfm2Config.__post_init__`), then `Lfm2MLP` takes two thirds of it, applies the
    multiplier and rounds up to `block_multiple_of`. The 1.2B's 12288 lands on 8192, which is
    what its gate / up projections hold -- reading `intermediate_size` raw would have worked
    here by luck and given 5632 on a container that ships only the unadjusted width."""
    ff = _lfm2_published_ff(cfg)
    if not cfg.get("block_auto_adjust_ff_dim", True):
        return ff
    ff = int(2 * ff / 3)
    mult = cfg.get("block_ffn_dim_multiplier")
    if mult is not None:
        ff = int(mult * ff)
    m = int(cfg.get("block_multiple_of", 256))
    return m * ((ff + m - 1) // m)


def _lfm2_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """LFM2: a hybrid where the layers that are not attention run a short depthwise causal
    convolution instead. Attention is GQA with q/k RMSNorm over the head, full RoPE and no
    gate -- the dense recipe's shape -- and every layer carries the same silu-gated FFN.

    The conv is `conv_L_cache` taps wide over `conv_dim` channels, and `conv_dim` is the
    hidden size on every LFM2 that ships, so it rides on `hidden` and `conv_kernel` (the
    field DeltaNet already has) rather than on a new field that would move every shipped
    model's hash. A config where that stops being true is refused by name."""
    n = _need(cfg, "num_hidden_layers")
    hidden = _need(cfg, "hidden_size")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or (hidden // heads if hidden % heads == 0 else None)
    if hd is None:
        raise SpecError(f"lfm2: no head_dim in config.json and hidden_size {hidden} is not a "
                        f"multiple of num_attention_heads {heads}")
    for key in ("conv_dim", "conv_dim_out"):
        w = cfg.get(key, hidden)
        if w != hidden:
            raise SpecError(f"lfm2: {key} {w} is not hidden_size {hidden}; the short conv is "
                            f"hidden-wide on every LFM2 that ships and ModelSpec has no "
                            f"separate conv width")
    if cfg.get("conv_bias"):
        raise SpecError("lfm2: conv_bias is set; the short-conv block this recipe implements "
                        "has no bias (no LFM2 container ships one)")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="lfm2",
        hidden=hidden,
        num_layers=n,
        layer_types=_lfm2_layer_types(cfg, n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        qk_norm=True,
        attn_gate=False,
        conv_kernel=int(cfg.get("conv_L_cache", 3)),
        intermediate=_lfm2_ff_dim(cfg),
        norm_eps=float(cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5))),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               # what config.json publishes, for the manifest's hf_config_check (the
               # kernels run the adjusted width; `extra` is not hashed)
               "published_intermediate": _lfm2_published_ff(cfg)},
    )



def _lfm2moe_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """LiquidAI LFM2-MoE (`lfm2_moe`, Lfm2MoeForCausalLM; transformers' modular_lfm2_moe.py over lfm2's
    Lfm2ShortConv / Lfm2Attention, llama.cpp's src/models/lfm2.cpp + lfm-base.cpp for arch lfm2moe):
    LFM2's hybrid -- short depthwise causal conv layers and GQA attention layers with per-head q / k
    RMSNorm and a full-head NEOX RoPE -- with the FFN of every layer past the first `num_dense_layers`
    replaced by routed SiLU experts (no shared expert). Routing: sigmoid scores, a per-expert selection
    bias (the bias picks, the unbiased scores weigh), renormalised over the top k, times
    `routed_scaling_factor` (OPEN-FAMILY-LFM2MOE). The router constants are host arithmetic, so they
    ride in `extra`; a config that routes otherwise is refused, as is a conv with a bias or an untied
    head. The layer types use lfm2's names (short_conv / full_attention)."""
    n = _need(cfg, "num_hidden_layers")
    hidden = _need(cfg, "hidden_size")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or (hidden // heads if hidden % heads == 0 else None)
    if hd is None:
        raise SpecError(f"lfm2_moe: no head_dim in config.json and hidden_size {hidden} is not a "
                        f"multiple of num_attention_heads {heads}")
    rope = cfg.get("rope_parameters") or {}
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise SpecError("lfm2_moe: config.json lacks 'rope_theta' (top level or rope_parameters)")
    kind = rope.get("rope_type", "default")
    if cfg.get("rope_scaling") or kind != "default":
        raise SpecError(f"lfm2_moe: rope scaling {cfg.get('rope_scaling') or kind!r} is not supported")
    for key, want in (("conv_bias", False), ("use_expert_bias", True), ("norm_topk_prob", True),
                      ("tie_word_embeddings", True)):
        if bool(cfg.get(key, want)) != want:
            raise SpecError(f"lfm2_moe: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    for key in ("conv_dim", "conv_dim_out"):
        if cfg.get(key, hidden) != hidden:
            raise SpecError(f"lfm2_moe: {key} {cfg.get(key)} is not hidden_size {hidden}")
    lead = int(cfg.get("num_dense_layers", 0))
    if not 0 <= lead < n:
        raise SpecError(f"lfm2_moe: num_dense_layers {lead} of {n} layers")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="lfm2moe",
        hidden=hidden,
        num_layers=n,
        layer_types=_lfm2_layer_types(cfg, n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(theta),
        qk_norm=True,
        attn_gate=False,
        conv_kernel=int(cfg.get("conv_L_cache", 3)),
        intermediate=int(_need(cfg, "intermediate_size")) if lead else 0,
        activation="silu",
        num_experts=_need(cfg, "num_experts"),
        experts_per_tok=_need(cfg, "num_experts_per_tok"),
        moe_intermediate=int(_need(cfg, "moe_intermediate_size")),
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        dense_lead=lead,
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               "router_scale": float(cfg.get("routed_scaling_factor", 1.0)),
               "router": "sigmoid+bias, renormalised"},
    )


_NEMOTRONH_BLOCKS = {"mamba": MAMBA, "linear_attention": MAMBA, "attention": FULL, "full_attention": FULL,
                     "moe": MOE_BLOCK}


def _nemotronh_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """NVIDIA Nemotron-H with routed experts (`nemotron_h`, NemotronHForCausalLM; transformers'
    models/nemotron_h, llama.cpp's src/models/nemotron-h.cpp + build_mamba2_layer for arch nemotron_h_moe):
    single-mixer pre-norm blocks, `layers_block_type` picking each block's mixer -- a Mamba-2 SSM (grouped
    B / C, a 4-tap causal conv with bias, softplus dt with a per-head bias, A = -exp(A_log), D skip, a
    silu(z) gate then a grouped RMSNorm), GQA attention with NO positional encoding, or routed non-gated
    relu^2 experts with one non-gated shared expert (OPEN-FAMILY-NEMOTRONH). Routing: sigmoid scores, the
    e_score_correction_bias picks, the unbiased scores weigh, renormalised over the top k, times
    `routed_scaling_factor`; host arithmetic, so the constants ride in `extra`. The Mamba geometry rides in
    the linear-attention fields: lin_key_heads = n_groups, lin_key_dim = ssm_state_size, lin_value_heads =
    mamba_num_heads, lin_value_dim = mamba_head_dim. Refused: latent MoE projections (Nemotron 3 Super),
    grouped expert selection, dense MLP blocks, biases on the projections, a tied head, other activations."""
    n_cfg = _need(cfg, "num_hidden_layers")
    raw = cfg.get("layers_block_type") or cfg.get("layer_types")
    if not raw:
        raise SpecError("nemotron_h: config.json lacks 'layers_block_type'")
    bad = sorted({t for t in raw if t not in _NEMOTRONH_BLOCKS})
    if bad:
        raise SpecError(f"nemotron_h: block types {bad} are not implemented (have mamba, attention, moe)")
    layers = tuple(_NEMOTRONH_BLOCKS[t] for t in raw)
    if len(layers) != n_cfg:
        raise SpecError(f"nemotron_h: {len(layers)} block types for num_hidden_layers {n_cfg}")
    if cfg.get("moe_latent_size") is not None:
        raise SpecError("nemotron_h: moe_latent_size (latent expert projections) is not implemented")
    for key, want in (("n_group", 1), ("topk_group", 1)):
        if int(cfg.get(key, want)) != want:
            raise SpecError(f"nemotron_h: {key} {cfg.get(key)!r} (grouped expert selection) is not implemented")
    for key, want in (("attention_bias", False), ("mlp_bias", False), ("mamba_proj_bias", False),
                      ("use_bias", False), ("norm_topk_prob", True), ("tie_word_embeddings", False)):
        if bool(cfg.get(key, want)) != want:
            raise SpecError(f"nemotron_h: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    for key, want in (("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu")):
        if cfg.get(key, want) != want:
            raise SpecError(f"nemotron_h: {key} {cfg.get(key)!r} is not {want!r}")
    if cfg.get("sliding_window"):
        raise SpecError("nemotron_h: a sliding window is not implemented")
    hidden = _need(cfg, "hidden_size")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or hidden // heads
    vocab = _need(cfg, "vocab_size")
    shared = int(cfg.get("moe_shared_expert_intermediate_size", 0)) * int(cfg.get("n_shared_experts", 1))
    return ModelSpec(
        family="nemotronh",
        hidden=hidden,
        num_layers=n_cfg,
        layer_types=layers,
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=0,
        rope_theta=0.0,
        qk_norm=False,
        attn_gate=False,
        lin_key_heads=int(_need(cfg, "n_groups")),
        lin_value_heads=int(_need(cfg, "mamba_num_heads")),
        lin_key_dim=int(_need(cfg, "ssm_state_size")),
        lin_value_dim=int(_need(cfg, "mamba_head_dim")),
        conv_kernel=int(_need(cfg, "conv_kernel")),
        activation="relu2",
        num_experts=int(_need(cfg, "n_routed_experts")),
        experts_per_tok=int(_need(cfg, "num_experts_per_tok")),
        moe_intermediate=int(_need(cfg, "moe_intermediate_size")),
        shared_expert_intermediate=shared,
        norm_eps=float(cfg.get("layer_norm_epsilon", cfg.get("norm_eps", 1e-5))),
        quant="q4_0",
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               "router_scale": float(cfg.get("routed_scaling_factor", 1.0)),
               "router": "sigmoid+bias, renormalised", "conv_bias": bool(cfg.get("use_conv_bias", True))},
    )


def _xing_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Xing 4.0 (`xing4_0`, Xing4_0ForCausalLM; the Hub's modeling_xing4_0.py @ ac0fc307, llama.cpp's
    src/models/xing4-0.cpp, PR #31589): a DeepSeek-V3 decoder -- multi-head latent attention (q through a
    q_lora_rank bottleneck with an RMSNorm; K / V from a kv_lora_rank latent with an RMSNorm plus one shared
    64-dim rope key; interleaved-pair YaRN RoPE), leading dense SiLU MLPs (`first_k_dense_replace`), then
    routed SiLU experts beside a gated shared expert, routed by sigmoid scores with a selection-only
    e_score_correction_bias, renormalised over the top k and scaled by `routed_scaling_factor` -- whose
    residual is DeepSeek's manifold-constrained hyper-connection (mHC): `hc_mult` streams, each sublayer fed
    sum_i pre_i S_i and writing S_i <- post_i y + sum_j C_ij S_j with C a Sinkhorn-normalised 4 x 4 matrix;
    the streams are averaged before the final norm (OPEN-FAMILY-XING).

    Layer types: DENSE for the dense-MLP layers, MOE_BLOCK for the routed ones (every layer has the MLA
    attention). head_dim is the q / k head (nope + rope), rotary_dim the rope part; the latent ranks and the
    hyper-connection constants ride in `mla` / `hyper` (they shape the kernels). attn_scale is the score scale
    192^-0.5 mscale^2 (YaRN mscale_all_dim); cos / sin are unscaled (attention_factor = mscale / mscale_all_dim
    = 1). The router's constants are host arithmetic and ride in `extra`. The MTP layer
    (num_nextn_predict_layers) is not part of the decoder (HF drops it on load) and is recorded in `extra`.
    Refused: grouped expert selection, softmax routing, no renormalisation, biases, a tied head, a q without
    the lora bottleneck, rope_interleave false, other activations."""
    import math
    n = int(_need(cfg, "num_hidden_layers"))
    for key, want in (("n_group", 1), ("topk_group", 1)):
        if int(cfg.get(key, want)) != want:
            raise SpecError(f"xing4_0: {key} {cfg.get(key)!r} (grouped expert selection) is not implemented")
    for key, want in (("attention_bias", False), ("norm_topk_prob", True), ("tie_word_embeddings", False),
                      ("rope_interleave", True)):
        if bool(cfg.get(key, want)) != want:
            raise SpecError(f"xing4_0: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    for key, want in (("hidden_act", "silu"), ("scoring_func", "sigmoid"), ("topk_method", "noaux_tc")):
        if cfg.get(key, want) != want:
            raise SpecError(f"xing4_0: {key} {cfg.get(key)!r} is not {want!r}")
    if not cfg.get("q_lora_rank"):
        raise SpecError("xing4_0: a q projection without the lora bottleneck (q_lora_rank null) is not implemented")
    if int(cfg.get("moe_layer_freq", 1)) != 1:
        raise SpecError("xing4_0: moe_layer_freq other than 1 is not implemented")
    heads = int(_need(cfg, "num_attention_heads"))
    nope, rope_d, vd = int(_need(cfg, "qk_nope_head_dim")), int(_need(cfg, "qk_rope_head_dim")), int(_need(cfg, "v_head_dim"))
    sc = dict(cfg.get("rope_scaling") or {})
    kind = sc.get("rope_type", sc.get("type"))
    if kind != "yarn":
        raise SpecError(f"xing4_0: rope scaling {kind!r} is not implemented (yarn only)")
    factor = float(sc["factor"])
    mall = float(sc.get("mscale_all_dim") or 0.0)
    ms = float(sc.get("mscale") or 0.0)

    def mscale(m: float) -> float:
        return 1.0 if factor <= 1 or not m else 0.1 * m * math.log(factor) + 1.0
    attn_factor = mscale(ms) / mscale(mall) if ms and mall else mscale(ms)
    scale = (nope + rope_d) ** -0.5 * (mscale(mall) ** 2 if mall else 1.0)
    rope_scaling = {"rope_type": "yarn", "factor": factor,
                    "original_max_position_embeddings": int(sc["original_max_position_embeddings"]),
                    "beta_fast": float(sc.get("beta_fast") or 32), "beta_slow": float(sc.get("beta_slow") or 1),
                    "attention_factor": attn_factor}
    lead = int(cfg.get("first_k_dense_replace", 0))
    if not 0 <= lead <= n:
        raise SpecError(f"xing4_0: first_k_dense_replace {lead} of {n} layers")
    hc = int(cfg.get("hc_mult", 4))
    vocab = int(_need(cfg, "vocab_size"))
    return ModelSpec(
        family="xing",
        hidden=int(_need(cfg, "hidden_size")),
        num_layers=n,
        layer_types=tuple([DENSE] * lead + [MOE_BLOCK] * (n - lead)),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=int(cfg.get("num_key_value_heads") or heads),
        head_dim=nope + rope_d,
        rotary_dim=rope_d,
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        rope_scaling=rope_scaling,
        qk_norm=False,
        attn_gate=False,
        intermediate=int(_need(cfg, "intermediate_size")) if lead else 0,
        activation="silu",
        num_experts=int(_need(cfg, "n_routed_experts")),
        experts_per_tok=int(_need(cfg, "num_experts_per_tok")),
        moe_intermediate=int(_need(cfg, "moe_intermediate_size")),
        shared_expert_intermediate=int(_need(cfg, "moe_intermediate_size")) * int(cfg.get("n_shared_experts", 1)),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        attn_scale=scale,
        quant="q4_0",
        mla={"q_lora_rank": int(cfg["q_lora_rank"]), "kv_lora_rank": int(_need(cfg, "kv_lora_rank")),
             "qk_nope_dim": nope, "qk_rope_dim": rope_d, "v_head_dim": vd},
        hyper={"mult": hc, "sinkhorn_iters": int(cfg.get("hc_sinkhorn_iters", 20)),
               "eps": float(cfg.get("hc_eps", 1e-6)), "clamp": float(cfg.get("mhc_h_res_clamp_max", 30))},
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               "router_scale": float(cfg.get("routed_scaling_factor", 1.0)),
               "router": "sigmoid+bias, renormalised", "mtp_layers": int(cfg.get("num_nextn_predict_layers") or 0),
               "max_position_embeddings": int(cfg.get("max_position_embeddings") or 0)},
    )


def _lfm3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """LiquidAI LFM3 (`lfm3`, Lfm3ForCausalLM; the Hub's modeling_lfm3.py, llama.cpp arch lfm3): LFM2's hybrid
    -- gated short depthwise causal convs (here 7 taps) and GQA attention layers with per-head q / k RMSNorm --
    with four changes (OPEN-FAMILY-LFM3): a sandwich norm on every block output (post_operator_norm,
    post_ffn_norm), two attention kinds (`full_attention`: theta 1e6 and the first half of the head rotated;
    `sliding_attention`: theta 1e4, every pair, a 256-row window), a sigmoid output gate of one value a head
    (projected from the layer input), and a dense SiLU FFN on every layer. The half-rotated head is the
    zero-tail progression (HF Lfm3RotaryEmbedding): the first partial * hd / 2 pairs turn at theta^(-2i/hd),
    pair i with i + hd / 2, the rest have frequency 0. Layer types: short_conv, full_attention (FULL) and
    sliding_attention (DENSE_LOCAL)."""
    n = _need(cfg, "num_hidden_layers")
    hidden = _need(cfg, "hidden_size")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or (hidden // heads if hidden % heads == 0 else None)
    if hd is None:
        raise SpecError(f"lfm3: no head_dim in config.json and hidden_size {hidden} is not a "
                        f"multiple of num_attention_heads {heads}")
    rope = cfg.get("rope_parameters") or {}
    full, slide = rope.get("full_attention") or {}, rope.get("sliding_attention") or {}
    if not full or not slide:
        raise SpecError("lfm3: config.json lacks rope_parameters for full_attention and sliding_attention")
    for what, r in (("full_attention", full), ("sliding_attention", slide)):
        if r.get("rope_type", "default") != "default":
            raise SpecError(f"lfm3: {what} rope type {r.get('rope_type')!r} is not supported")
    if float(slide.get("partial_rotary_factor", 1.0)) != 1.0:
        raise SpecError("lfm3: a partial rotation on the sliding layers is not implemented")
    for key, want in (("conv_bias", False), ("tie_word_embeddings", True), ("use_sandwich_norm", True)):
        if bool(cfg.get(key, want)) != want:
            raise SpecError(f"lfm3: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    names = {"conv": SHORT_CONV, "full_attention": FULL, "sliding_attention": DENSE_LOCAL}
    lt = list(_need(cfg, "layer_types"))
    if len(lt) != n or any(t not in names for t in lt):
        raise SpecError(f"lfm3: layer_types {sorted(set(lt) - set(names))} / length {len(lt)} of {n}")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="lfm3",
        hidden=hidden,
        num_layers=n,
        layer_types=tuple(names[t] for t in lt),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(full["rope_theta"]),
        rope_local_theta=float(slide["rope_theta"]),
        sliding_window=int(_need(cfg, "sliding_window")),
        qk_norm=True,
        attn_gate=True,
        conv_kernel=int(_need(cfg, "conv_L_cache")),
        intermediate=int(_need(cfg, "intermediate_size")),
        activation="silu",
        sandwich_norms=True,
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               "partial_rotary_factor": float(full.get("partial_rotary_factor", 1.0))},
    )


# GPT-OSS's own layer-type names. `full_attention` here means a plain dense layer, NOT the
# spec's FULL -- that one is the full-attention half of Qwen3.6's linear/full alternation.
_GPTOSS_LAYER_TYPES = {"sliding_attention": DENSE_LOCAL, "full_attention": DENSE}


def _gptoss_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """GPT-OSS: GQA attention over an MoE FFN, a 128-row sliding window on every other layer,
    YaRN RoPE, and a learned per-head attention sink (`self_attn.sinks`, one scalar per head
    per layer) that joins the softmax denominator with no value vector behind it.

    Two config keys mean something other than what they say. `intermediate_size` is the
    EXPERT width -- there is no dense FFN, so `intermediate` stays 0 and `moe_intermediate`
    takes it. And `hidden_act` says silu while the experts compute a clamped SwiGLU:
    `(up + 1) * gate * sigmoid(1.702 * gate)` with gate clipped above at 7 and up clipped
    both ways, gate and up interleaved down the expert's rows rather than split in half. The
    activation records what they do; alpha and the limit are family constants, not fields.

    The sink and the biases are family properties for the same reason the Qwen2 bias is:
    every GPT-OSS has them and `spec_hash()` covers every field. There is no recipe for this
    family yet -- `families.family_module("gptoss")` says what is missing."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hidden = _need(cfg, "hidden_size")
    rope = cfg.get("rope_parameters") or {}
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise SpecError("gptoss: config.json lacks 'rope_theta' (top level or rope_parameters)")
    sc = cfg.get("rope_scaling") or {k: v for k, v in rope.items() if k != "rope_theta"} or None
    if sc:
        kind = sc.get("rope_type", sc.get("type"))
        if kind != "yarn":
            raise SpecError(f"gptoss: rope_scaling type {kind!r} is not supported (yarn only)")
        if sc.get("mscale") or sc.get("mscale_all_dim"):
            raise SpecError("gptoss: yarn mscale / mscale_all_dim is not supported "
                            "(the attention factor comes from 'factor' alone)")
        for key in ("factor", "original_max_position_embeddings"):
            if sc.get(key) is None:
                raise SpecError(f"gptoss: yarn rope_scaling lacks {key!r}")
        canon = {"rope_type": "yarn", "factor": float(sc["factor"]),
                 "beta_fast": float(sc.get("beta_fast") or 32), "beta_slow": float(sc.get("beta_slow") or 1),
                 "truncate": bool(sc.get("truncate", True)),
                 "original_max_position_embeddings": int(sc["original_max_position_embeddings"]),
                 # llama.cpp floors and ceils the ramp bounds whatever the config says; its perplexity at 4096 tokens: 14.30 -> 13.35 (llama.cpp 12.74)
                 "truncate_bounds": True}
        if sc.get("attention_factor") is not None:
            canon["attention_factor"] = float(sc["attention_factor"])
        sc = canon
    if "head_dim" in cfg and cfg["head_dim"]:
        hd = cfg["head_dim"]
    elif hidden % heads:
        raise SpecError(f"gptoss: no head_dim in config.json and hidden_size {hidden} is not "
                        f"a multiple of num_attention_heads {heads}")
    else:
        hd = hidden // heads
    if "layer_types" in cfg:
        raw = tuple(cfg["layer_types"])
        if len(raw) != n:
            raise SpecError(f"gptoss: layer_types has {len(raw)} entries, num_hidden_layers is {n}")
        bad = sorted({t for t in raw if t not in _GPTOSS_LAYER_TYPES})
        if bad:
            raise SpecError(f"gptoss: layer_types: unknown layer type(s) {bad} "
                            f"(have {sorted(_GPTOSS_LAYER_TYPES)})")
        layers = tuple(_GPTOSS_LAYER_TYPES[t] for t in raw)
    else:
        # HF's own default: the sliding layer comes first (configuration_gpt_oss.py)
        layers = tuple(DENSE_LOCAL if l % 2 == 0 else DENSE for l in range(n))
    window = int(cfg.get("sliding_window") or 0)
    if DENSE_LOCAL in layers and window <= 0:
        raise SpecError("gptoss: the sliding_attention layers need a positive 'sliding_window'")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="gptoss",
        hidden=hidden,
        num_layers=n,
        layer_types=layers,
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(theta),
        rope_scaling=sc,
        sliding_window=window,
        qk_norm=False,
        attn_gate=False,
        intermediate=0,
        activation="clamped_swiglu",
        num_experts=_need(cfg, "num_local_experts"),
        experts_per_tok=_need(cfg, "num_experts_per_tok"),
        moe_intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _flint_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Recursive Flint (`flint`, FlintForCausalLM; transformers' modular_flint.py, llama.cpp's
    src/models/flint.cpp): GQA attention with Qwen3's per-head q / k RMSNorm and GPT-OSS's learned
    per-head sink (`softmax_type` "learnable"), a sliding window on the `sliding_attention` layers
    and NO positional encoding on the `full_attention` ones (RoPE on exactly the sliding layers;
    `no_rope_layer_indices` must name the full ones), `mlp_only_layers` leading dense SiLU MLPs, then
    routed SiLU experts with an UNGATED shared expert always added in full, routed by sigmoid scores
    (no expert bias) renormalised over the top k.

    The sink, the NoPE full layers, the sigmoid router and the ungated shared expert are family
    properties: the derivation refuses a config that says otherwise rather than recording it, so a
    differently-built Flint cannot silently run on these kernels (OPEN-FAMILY-FLINT)."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hidden = _need(cfg, "hidden_size")
    rope = cfg.get("rope_parameters") or {}
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise SpecError("flint: config.json lacks 'rope_theta' (top level or rope_parameters)")
    kind = rope.get("rope_type", "default")
    if cfg.get("rope_scaling") or kind != "default":
        raise SpecError(f"flint: rope scaling {cfg.get('rope_scaling') or kind!r} is not supported (default RoPE only)")
    for key, want in (("softmax_type", "learnable"), ("router_score_function", "sigmoid"),
                      ("hidden_act", "silu"), ("attention_bias", False), ("tie_word_embeddings", False)):
        if cfg.get(key, want) != want:
            raise SpecError(f"flint: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    if cfg.get("router_expert_bias"):
        raise SpecError("flint: router_expert_bias is not implemented (the router has no bias)")
    if not cfg.get("norm_topk_prob", True):
        raise SpecError("flint: norm_topk_prob false is not implemented (the top-k weights are renormalised)")
    if int(cfg.get("decoder_sparse_step", 1)) != 1:
        raise SpecError("flint: decoder_sparse_step != 1 is not implemented")
    hd = cfg.get("head_dim") or None
    if hd is None:
        if hidden % heads:
            raise SpecError(f"flint: no head_dim in config.json and hidden_size {hidden} is not a multiple of "
                            f"num_attention_heads {heads}")
        hd = hidden // heads
    raw = tuple(cfg.get("layer_types") or ())
    if not raw:
        # HF's own default (FlintConfig.__post_init__): full on the first two, every fourth from 1, the last
        raw = tuple("full_attention" if i < 2 or i % 4 == 1 or i == n - 1 else "sliding_attention" for i in range(n))
    if len(raw) != n:
        raise SpecError(f"flint: layer_types has {len(raw)} entries, num_hidden_layers is {n}")
    bad = sorted({t for t in raw if t not in _GPTOSS_LAYER_TYPES})
    if bad:
        raise SpecError(f"flint: layer_types: unknown layer type(s) {bad} (have {sorted(_GPTOSS_LAYER_TYPES)})")
    layers = tuple(_GPTOSS_LAYER_TYPES[t] for t in raw)
    full = [i for i, t in enumerate(raw) if t == "full_attention"]
    if "no_rope_layer_indices" in cfg and sorted(cfg["no_rope_layer_indices"]) != full:
        raise SpecError(f"flint: no_rope_layer_indices {sorted(cfg['no_rope_layer_indices'])} are not the full "
                        f"attention layers {full} (only the sliding layers rotate)")
    window = int(cfg.get("sliding_window") or 0)
    if DENSE_LOCAL in layers and (window <= 0 or cfg.get("use_sliding_window") is False):
        raise SpecError("flint: the sliding_attention layers need a positive 'sliding_window'")
    dense = sorted(int(i) for i in cfg.get("mlp_only_layers", [0, 1]))
    if dense != list(range(len(dense))):
        raise SpecError(f"flint: mlp_only_layers {dense} must be the leading layers (as llama.cpp's converter requires)")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="flint",
        hidden=hidden,
        num_layers=n,
        layer_types=layers,
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(theta),
        sliding_window=window,
        qk_norm=True,
        attn_gate=False,
        intermediate=int(_need(cfg, "intermediate_size")) if dense else 0,
        activation="silu",
        num_experts=_need(cfg, "num_experts"),
        experts_per_tok=_need(cfg, "num_experts_per_tok"),
        moe_intermediate=_need(cfg, "moe_intermediate_size"),
        shared_expert_intermediate=int(cfg.get("shared_expert_intermediate_size") or 0),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        dense_lead=len(dense),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _hyv3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Tencent HY V3 (`hy_v3`, HYV3ForCausalLM; transformers' modular_hy_v3.py, llama.cpp's
    src/models/hy-v3.cpp): GQA attention with Qwen3's per-head q / k RMSNorm before a full-head NEOX
    RoPE on every layer, leading dense SiLU MLPs (`mlp_layer_types` "dense"), then routed SiLU experts
    beside an UNGATED shared expert, routed by sigmoid scores with a per-expert selection bias (the
    bias picks, the unbiased scores weigh), renormalised over the top k and scaled by
    `router_scaling_factor` (OPEN-FAMILY-HYV3).

    The expert width is the STORED one. Hy-Memory-30B-A3B's config says moe_intermediate_size 1536
    but every expert and shared-expert tensor is 768 wide (`expert_hidden_dim` 768; the safetensors
    headers, 2026-10-31), so `expert_hidden_dim` wins when present; the published value is kept in
    `extra`. The router's constants are host arithmetic (no kernel sees them), so they ride in `extra`
    too, and a config that routes otherwise (softmax, no bias, no renormalisation) is refused."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hidden = _need(cfg, "hidden_size")
    rope = cfg.get("rope_parameters") or {}
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise SpecError("hy_v3: config.json lacks 'rope_theta' (top level or rope_parameters)")
    kind = rope.get("rope_type", "default")
    if cfg.get("rope_scaling") or kind != "default":
        raise SpecError(f"hy_v3: rope scaling {cfg.get('rope_scaling') or kind!r} is not supported (default RoPE only)")
    for key, want in (("hidden_act", "silu"), ("attention_bias", False), ("mlp_bias", False),
                      ("tie_word_embeddings", False), ("qk_norm", True), ("moe_router_use_sigmoid", True),
                      ("moe_router_enable_expert_bias", True), ("route_norm", True)):
        if cfg.get(key, want) != want:
            raise SpecError(f"hy_v3: {key} = {cfg.get(key)!r} is not implemented (need {want!r})")
    if int(cfg.get("num_nextn_predict_layers") or 0):
        raise SpecError("hy_v3: MTP (num_nextn_predict_layers) is not implemented")
    hd = cfg.get("head_dim") or None
    if hd is None:
        if hidden % heads:
            raise SpecError(f"hy_v3: no head_dim in config.json and hidden_size {hidden} is not a multiple of "
                            f"num_attention_heads {heads}")
        hd = hidden // heads
    mlp = list(cfg.get("mlp_layer_types") or ())
    if not mlp:
        k = int(cfg.get("first_k_dense_replace", 1))
        mlp = ["dense"] * k + ["sparse"] * (n - k)       # HF's own default (HYV3Config.__post_init__)
    if len(mlp) != n or set(mlp) - {"dense", "sparse"}:
        raise SpecError(f"hy_v3: mlp_layer_types must be {n} entries of dense / sparse")
    lead = mlp.index("sparse") if "sparse" in mlp else n
    if "dense" in mlp[lead:]:
        raise SpecError("hy_v3: the dense-MLP layers must be the leading layers")
    published = int(_need(cfg, "moe_intermediate_size"))
    width = int(cfg.get("expert_hidden_dim") or published)
    if published not in (width, 2 * width):
        raise SpecError(f"hy_v3: moe_intermediate_size {published} vs expert_hidden_dim {width}: not a known pairing")
    shared = int(cfg.get("num_shared_experts", 1) or 0)
    scale = float(cfg.get("router_scaling_factor", 1.0))
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="hyv3",
        hidden=hidden,
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(theta),
        qk_norm=True,
        attn_gate=False,
        intermediate=int(_need(cfg, "intermediate_size")) if lead else 0,
        activation="silu",
        num_experts=_need(cfg, "num_experts"),
        experts_per_tok=_need(cfg, "num_experts_per_tok"),
        moe_intermediate=width,
        shared_expert_intermediate=width * shared,
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        dense_lead=lead,
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config", "router_scale": scale,
               "router": "sigmoid+bias, renormalised", "published_moe_intermediate": published},
    )


def _phi3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Phi-3 / Phi-4-mini: GQA without q/k norms, a PARTIAL rotation (`partial_rotary_factor`
    of the head, 96 of 128 on Phi-4-mini), longrope scaling (a short and a long factor list
    over the same theta, chosen by the context, plus one attention scale on cos / sin), silu
    FFN, tied head. The container materialises `lm_head.weight` and splits the fused
    `qkv_proj` / `gate_up_proj` into the plain names, so the dense recipe reads it as it
    reads Llama. Only the HF derivation exists: a Phi-3 GGUF carries the factor lists as
    tensors, not metadata."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or _need(cfg, "hidden_size") // heads
    rot = int(round(hd * float(cfg.get("partial_rotary_factor", 1.0))))
    vocab = _need(cfg, "vocab_size")
    if cfg.get("hidden_act", "silu") != "silu":
        raise SpecError(f"phi3: hidden_act {cfg.get('hidden_act')!r} is not silu (the dense kernel's FFN)")
    sc = cfg.get("rope_scaling")
    scaling = None
    raw_scaling = None            # the container's own rope_scaling sub-object, verbatim
    if sc:
        kind = sc.get("rope_type", sc.get("type"))
        if kind != "longrope":
            raise SpecError(f"phi3: rope_scaling type {kind!r} is not supported (longrope only)")
        orig = sc.get("original_max_position_embeddings", cfg.get("original_max_position_embeddings"))
        if orig is None:
            raise SpecError("phi3: longrope needs original_max_position_embeddings")
        short, long = sc.get("short_factor"), sc.get("long_factor")
        if not short or not long or len(short) != rot // 2 or len(long) != rot // 2:
            raise SpecError(f"phi3: longrope wants {rot // 2} short and long factors (one per rotary pair)")
        scaling = {"rope_type": "longrope", "short_factor": [float(x) for x in short],
                   "long_factor": [float(x) for x in long],
                   "factor": float(sc.get("factor") or _need(cfg, "max_position_embeddings") / orig),
                   "original_max_position_embeddings": int(orig)}
        raw_scaling = dict(sc)     # what a real container's config.json literally holds at this key
    return ModelSpec(
        family="phi3",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=rot,
        rope_theta=float(_need(cfg, "rope_theta")),
        rope_scaling=scaling,
        qk_norm=False,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config",
               # verbatim, for OPEN-FAMILY-PHI3's load-time compatibility check: the
               # canonical dict above renames keys and adds the derived factor, so it is
               # not what a container's config.json literally holds at this key
               "rope_scaling_raw": raw_scaling},
    )


def _qwen3_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = _spec_layers(md, a, k("block_count"))
    if tensors:
        # the depth the WEIGHTS have -- minus the MTP head. A file can carry one
        # more block than the stack (Qwen3.5's nextn prediction layer: a blk.N
        # whose tensors include nextn.eh_proj / enorm / hnorm), and llama.cpp's
        # block_count counts it. It is repack material, not a stack layer, so
        # the depth and the layer types below read only the real ones.
        nextn = {int(m.group(1)) for nm in tensors
                 if ".nextn." in str(nm)
                 for m in [re.match(r"blk\.(\d+)\.", str(nm))] if m}
        stack = {int(m.group(1)) for m in
                 (re.match(r"blk\.(\d+)\.", str(nm)) for nm in tensors) if m} - nextn
        if stack:
            n = max(stack) + 1
    hd = k("attention.key_length")
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    return ModelSpec(
        family="qwen3",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=k("attention.head_count"),
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        qk_norm=True,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _qwen2_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    """Qwen2 / Qwen2-VL / Qwen2.5-VL from a GGUF's metadata (llama.cpp's key names).

    The same decoder keys as qwen3 without the q/k norms, and `qwen2vl`'s are identical
    apart from the M-RoPE sections -- which are a CONFIG field, not a kernel one (the
    ptab's inv_freq is 1-D data and every manifest's row table is rewritten per row for
    images), so a VL checkpoint hashes to its text sibling and runs on its kernels.
    """
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    heads = k("attention.head_count")
    hd = md.get(f"{a}.attention.key_length", k("embedding_length") // heads)
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    return ModelSpec(
        family="qwen2",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=heads,
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        qk_norm=False,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _llama3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Llama 3: GQA without q/k norms, full RoPE with the llama3 frequency scaling, no gate, silu FFN.

    `tie_word_embeddings` is NOT a refusal. Llama 3.2 (1B / 3B) ties the head to the
    embedding table, but every container the recipe packs from materialises
    `lm_head.weight` as its own q4 tensor -- OFLM's `.q4nx` does it for
    `Llama-3.2-{1,3}B-NPU2` (I8 [32064, 5120] / [48096, 5120], the whole 128256-row
    head), and utilities/q4nx-build does it for a tied GGUF (the HunYuan converter's
    zero-padded head). The derivation sees only config.json, never the container, so
    the invariant is enforced where it is observable: `pack.apply_op` refuses a
    container that lacks the tensor, by name.
    """
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or _need(cfg, "hidden_size") // heads
    vocab = _need(cfg, "vocab_size")
    sc = cfg.get("rope_scaling")
    scaling = None
    if sc:
        if sc.get("rope_type", sc.get("type")) != "llama3":
            raise SpecError(f"llama: rope_scaling type {sc.get('rope_type', sc.get('type'))!r} is not supported (llama3 only)")
        scaling = {k: sc[k] for k in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")}
    return ModelSpec(
        family="llama3",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        rope_scaling=scaling,
        qk_norm=False,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _llama3_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = _spec_layers(md, a, k("block_count"))
    heads = k("attention.head_count")
    hd = md.get(f"{a}.attention.key_length", k("embedding_length") // heads)
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    scaling = None
    if md.get(f"{a}.rope.scaling.type") == "llama3" or f"{a}.rope.scaling.factor" in md:
        scaling = {"factor": md[f"{a}.rope.scaling.factor"],
                   "low_freq_factor": md.get(f"{a}.rope.scaling.low_freq_factor", 1.0),
                   "high_freq_factor": md.get(f"{a}.rope.scaling.high_freq_factor", 4.0),
                   "original_max_position_embeddings": md.get(f"{a}.rope.scaling.original_context_length", 8192)}
    return ModelSpec(
        family="llama3",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=heads,
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        rope_scaling=scaling,
        qk_norm=False,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-5)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _k2_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """K2-Horizon (IFM/K2-Horizon-3.7B and -7B, model_type `k2_horizon`): a generic dense family
    of its own, NOT a qwen2/qwen3 -- K2's RMSNorm normalises contiguous groups separately
    (`layernorm_num_groups`: 2 halves of 1280 on the 3.7B, 4 quarters of 1024 on the 7B;
    the field this builder is the only one to set), its attention has no q/k norm, no gate and no bias, and the RoPE base rides
    under `rope_parameters.rope_theta` rather than at the top level.

    head_dim is read EXPLICITLY (config.json always carries it for K2): the fallback
    hidden/heads would give 80 for the 3.7B and silently mis-shape every attention
    element. `rope_head_dim`, when the config spells it, must agree with head_dim -- a
    partial rotation would be a different kernel. Every field that would change the
    kernels is refused, not defaulted, when the config disagrees: the family's
    contract is exactly this shape and a config that says otherwise is not a K2
    this kernel set serves.
    """
    if cfg.get("num_experts", 0) or cfg.get("mova_num_experts", 0):
        raise SpecError("k2: MoVA/MoE experts need a separate recipe; the dense K2 kernels cannot run them")
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hd = _need(cfg, "head_dim")
    if cfg.get("rope_head_dim", hd) != hd:
        raise SpecError(f"k2: rope_head_dim {cfg.get('rope_head_dim')} != head_dim {hd}: "
                        "a partial rotation is a different kernel")
    groups = _need(cfg, "layernorm_num_groups")
    if groups not in NORM_GROUPS:
        raise SpecError(f"k2: layernorm_num_groups {groups!r} is not one of {NORM_GROUPS}")
    rp = cfg.get("rope_parameters")
    if not isinstance(rp, Mapping) or "rope_theta" not in rp:
        raise SpecError("k2: rope_parameters.rope_theta is missing (K2 keeps the base there, "
                        "not at the top level)")
    if rp.get("rope_type", "default") != "default":
        raise SpecError(f"k2: rope_type {rp.get('rope_type')!r} is not 'default' (no scaling)")
    if cfg.get("query_key_norm"):
        raise SpecError("k2: query_key_norm=true is a qwen3 property; K2's attention has no q/k norm")
    if cfg.get("attention_gate_func") is not None:
        raise SpecError(f"k2: attention_gate_func {cfg.get('attention_gate_func')!r} is not null")
    if cfg.get("attention_bias"):
        raise SpecError("k2: attention_bias=true is a qwen2 property; K2's projections carry none")
    if cfg.get("use_sliding_window") or cfg.get("sliding_window"):
        raise SpecError("k2: a sliding window is a gemma3 property; K2 attends to everything")
    if cfg.get("hidden_act", "silu") != "silu":
        raise SpecError(f"k2: hidden_act {cfg.get('hidden_act')!r} is not 'silu'")
    vocab = _need(cfg, "vocab_size")
    return ModelSpec(
        family="k2",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(rp["rope_theta"]),
        qk_norm=False,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        norm_groups=groups,
        quant=DEFAULT_QUANT,
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _ntk_alpha_base(base: float, alpha: float, head_dim: int) -> float:
    """HunYuan's NTK-aware alpha scaling, applied once at load: the RoPE base is stretched
    to `base * alpha^(d/(d-2))` and the frequencies are otherwise the plain ones. Same
    formula as transformers' HunYuanDenseV1 rotary embedding and llama.cpp's converter
    (conversion/hunyuan.py `scaled_base`), so a GGUF's `rope.freq_base` is already this."""
    return base * (alpha ** (head_dim / (head_dim - 2)))


def _hunyuan_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """HunYuan V1 dense (Hy-MT2-7B, Hunyuan-{1.8,4,7}B): Llama 3's GQA shape with q/k
    RMSNorm applied AFTER RoPE, one static NTK-alpha RoPE base, silu FFN, a tied head.
    The post-rope norm order is a family property of the recipe, not a spec field."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or cfg.get("attention_head_dim") or _need(cfg, "hidden_size") // heads
    vocab = _need(cfg, "vocab_size")
    if cfg.get("norm_type", "rms") != "rms":
        raise SpecError(f"hunyuan: norm_type {cfg.get('norm_type')!r} is not 'rms'")
    if cfg.get("use_cla"):
        raise SpecError("hunyuan: use_cla (cross-layer attention shares KV between layers) is not supported")
    if cfg.get("num_experts") or cfg.get("moe_topk"):
        raise SpecError("hunyuan: the MoE variants are not supported by the dense recipe")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise SpecError("hunyuan: attention_bias / mlp_bias are not supported (the GEMVs have no bias)")
    theta = float(_need(cfg, "rope_theta"))
    sc = cfg.get("rope_scaling")
    if sc:
        kind = sc.get("rope_type", sc.get("type"))
        if kind != "dynamic":
            raise SpecError(f"hunyuan: rope_scaling type {kind!r} is not supported (dynamic/alpha only)")
        if float(sc.get("factor", 1.0)) != 1.0:
            raise SpecError(f"hunyuan: rope_scaling factor {sc.get('factor')} is not 1 (only the NTK alpha is folded in)")
        for k in ("mscale", "mscale_all_dim"):
            if float(sc.get(k, 1.0)) != 1.0:
                raise SpecError(f"hunyuan: rope_scaling {k} {sc[k]} is not 1 (attn.h has no logit rescale)")
        theta = _ntk_alpha_base(theta, float(sc.get("alpha", 1000.0)), hd)
    return ModelSpec(
        family="hunyuan",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=theta,
        qk_norm=bool(cfg.get("use_qk_norm", True)),
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def _hunyuan_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = _spec_layers(md, a, k("block_count"))
    heads = k("attention.head_count")
    hd = md.get(f"{a}.attention.key_length", k("embedding_length") // heads)
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    # llama.cpp folds the NTK alpha into rope.freq_base and writes scaling type NONE, so the
    # base is already the stretched one -- a scaling factor other than 1 would be something new.
    factor = float(md.get(f"{a}.rope.scaling.factor", 1.0))
    if factor != 1.0:
        raise SpecError(f"hunyuan: {a}.rope.scaling.factor {factor} is not 1 (the alpha is folded into freq_base)")
    return ModelSpec(
        family="hunyuan",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=heads,
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        qk_norm=True,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-5)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _gemma3_layer_types(n: int, cfg: Mapping[str, Any]) -> tuple[str, ...]:
    if "layer_types" in cfg:
        m = {"sliding_attention": DENSE_LOCAL, "full_attention": DENSE}
        bad = sorted({t for t in cfg["layer_types"] if t not in m})
        if bad:
            raise SpecError(f"gemma3: unknown layer type(s) {bad}")
        lt = tuple(m[t] for t in cfg["layer_types"])
    else:
        pat = int(cfg.get("sliding_window_pattern", 6))
        lt = tuple(DENSE if (l + 1) % pat == 0 else DENSE_LOCAL for l in range(n))
    if len(lt) != n:
        raise SpecError(f"gemma3: layer_types has {len(lt)} entries, num_hidden_layers is {n}")
    return lt


def _gemma3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Gemma 3 (text): GQA with q/k RMSNorm, GeGLU-tanh FFN, sandwich norms, 5:1 sliding / global layers,
    a local RoPE theta and a linearly scaled global one. The container stores the norms' 1 + w and the
    sqrt(hidden)-scaled embeddings, so neither is a recipe transform."""
    tc = cfg.get("text_config", cfg)
    n = _need(tc, "num_hidden_layers")
    hd = _need(tc, "head_dim")
    vocab = _need(tc, "vocab_size")
    if tc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise SpecError(f"gemma3: hidden_activation {tc.get('hidden_activation')!r} is not gelu_pytorch_tanh")
    if tc.get("final_logit_softcapping") or tc.get("attn_logit_softcapping"):
        raise SpecError("gemma3: logit softcapping is not supported (Gemma 3 has none)")
    qps = tc.get("query_pre_attn_scalar", hd)
    if abs(float(qps) - hd) > 1e-6:
        raise SpecError(f"gemma3: query_pre_attn_scalar {qps} != head_dim {hd} (attn.h scales by 1/sqrt(HD))")
    sc = tc.get("rope_scaling")
    scaling = None
    if sc:
        if sc.get("rope_type", sc.get("type")) != "linear":
            raise SpecError(f"gemma3: rope_scaling type {sc.get('rope_type')!r} is not supported (linear only)")
        scaling = {"rope_type": "linear", "factor": float(sc["factor"])}
    return ModelSpec(
        family="gemma3",
        hidden=_need(tc, "hidden_size"),
        num_layers=n,
        layer_types=_gemma3_layer_types(n, tc),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(tc, "num_attention_heads"),
        num_kv_heads=_need(tc, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(tc, "rope_theta")),
        rope_scaling=scaling,
        rope_local_theta=float(tc.get("rope_local_base_freq", 10000.0)),
        sliding_window=int(_need(tc, "sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=_need(tc, "intermediate_size"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        extra={"model_type": cfg.get("model_type", tc.get("model_type")), "source": "hf_config"},
    )


def _gemma3_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    if tensors:
        # the depth the WEIGHTS have -- minus the MTP head. A file can carry one
        # more block than the stack (Qwen3.5's nextn prediction layer: a blk.N
        # whose tensors include nextn.eh_proj / enorm / hnorm), and llama.cpp's
        # block_count counts it. It is repack material, not a stack layer, so
        # the depth and the layer types below read only the real ones.
        nextn = {int(m.group(1)) for nm in tensors
                 if ".nextn." in str(nm)
                 for m in [re.match(r"blk\.(\d+)\.", str(nm))] if m}
        stack = {int(m.group(1)) for m in
                 (re.match(r"blk\.(\d+)\.", str(nm)) for nm in tensors) if m} - nextn
        if stack:
            n = max(stack) + 1
    hd = k("attention.key_length")
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    pat = int(md.get(f"{a}.attention.sliding_window_pattern", 6))
    factor = md.get(f"{a}.rope.scaling.factor")
    return ModelSpec(
        family="gemma3",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple(DENSE if (l + 1) % pat == 0 else DENSE_LOCAL for l in range(n)),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=k("attention.head_count"),
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        rope_scaling={"rope_type": "linear", "factor": float(factor)} if factor else None,
        rope_local_theta=float(md.get(f"{a}.rope.local_freq_base", 10000.0)),
        sliding_window=int(k("attention.sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )



# Granite's four scalar multipliers, and why the recipe can ignore them.
#
# IBM Granite is Llama plus four scalars that transformers applies at run time:
#
#     attention_multiplier   replaces llama's implicit hd**-0.5 attention scale
#     embedding_multiplier   inputs_embeds = embed(ids) * embedding_multiplier
#     residual_multiplier    h = residual + h * residual_multiplier, both blocks
#     logits_scaling         logits = lm_head(h) / logits_scaling
#
# ModelSpec cannot express any of them and designs/attn/attn.h hard-codes
# kScale = 1/sqrt(HD), so a model that needs them cannot run on this recipe --
# the same wall Gemma 3 hits with query_pre_attn_scalar, and handled the same
# way: refuse rather than approximate.
#
# They do not need expressing, because all four FOLD LOSSLESSLY into the
# quantised weights at conversion time (q4nx-build's granite builder):
# q_proj *= attention_multiplier * sqrt(hd); embed_tokens *= embedding_
# multiplier; o_proj and down_proj *= residual_multiplier; lm_head /=
# logits_scaling. The container's config.json then describes the FOLDED model
# and keeps the originals under "q4nx_folded_multipliers".
#
# For granite-4.2-3b the only non-unit factor is attention_multiplier =
# 0.015625 at hd 64, so the fold is q_proj *= 0.125 and the folded config reads
# attention_multiplier = 0.125 = 64**-0.5 exactly. 0.125 is a power of two, so
# it is exact in bf16.
#
# Hence the checks below: this recipe accepts a folded Granite and refuses an
# unfolded one by name, rather than running it and returning plausible garbage.
def _granite_scale_check(where: str, attn_mult: float | None, hd: int,
                         others: Mapping[str, Any]) -> None:
    want = hd ** -0.5
    # The attention multiplier is REQUIRED, and the other three are not, which
    # looks inconsistent until you ask what an absent key means. All four default
    # to 1.0 in transformers' GraniteConfig. For the other three that default IS
    # what the recipe needs, so absence is the good case. For this one it is not:
    # 1.0 against attn.h's 1/sqrt(HD) is a factor of 8 at head_dim 64, applied
    # silently to every score. And an absent key cannot be told apart from a
    # folded container that simply failed to record the fold -- so it is refused
    # here rather than passed on to fail at load, where the manifest check
    # (dense.py's hf_config_check, which requires this key) can only report that
    # a field is missing.
    if attn_mult is None:
        raise SpecError(
            f"granite: {where} does not state the attention multiplier, and it is not "
            f"optional. attn.h hard-codes 1/sqrt(HD) = {want}; transformers defaults "
            f"GraniteConfig.attention_multiplier to 1.0, so a config that omits it "
            f"describes a model scaling attention by 1.0 -- a silent factor of "
            f"{1.0 / want:g} on every score at head_dim {hd}. A container converted by "
            f"q4nx-build records the post-fold value ({want}) explicitly; convert it, "
            f"or state the multiplier if you know it.")
    if abs(float(attn_mult) - want) > 1e-9:
        raise SpecError(
            f"granite: attention_multiplier {attn_mult} != head_dim**-0.5 {want} "
            f"(attn.h scales by 1/sqrt(HD)). This container looks UNFOLDED; convert it "
            f"with q4nx-build, which folds the multiplier into q_proj -- see {where}.")
    for name, v in others.items():
        if v is not None and abs(float(v) - 1.0) > 1e-9:
            raise SpecError(
                f"granite: {name} {v} != 1.0, so it was not folded into the weights "
                f"(the recipe has nowhere to apply it) -- convert with q4nx-build.")


def _granite_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """IBM Granite dense: Llama geometry with the four multipliers folded into the weights."""
    n = _need(cfg, "num_hidden_layers")
    heads = _need(cfg, "num_attention_heads")
    hd = cfg.get("head_dim") or _need(cfg, "hidden_size") // heads
    vocab = _need(cfg, "vocab_size")
    if cfg.get("rope_scaling"):
        raise SpecError("granite: rope_scaling is not supported (only the unscaled RoPE is validated)")
    if cfg.get("tie_word_embeddings"):
        raise SpecError("granite: tied embeddings are not supported (the head must be its own q4 tensor)")
    _granite_scale_check(
        "config.json's q4nx_folded_multipliers", cfg.get("attention_multiplier"), hd,
        {"embedding_multiplier": cfg.get("embedding_multiplier"),
         "residual_multiplier": cfg.get("residual_multiplier"),
         "logits_scaling": cfg.get("logits_scaling")})
    return ModelSpec(
        family="granite",
        hidden=_need(cfg, "hidden_size"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=heads,
        num_kv_heads=_need(cfg, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(cfg, "rope_theta")),
        rope_scaling=None,
        qk_norm=False,
        attn_gate=False,
        intermediate=_need(cfg, "intermediate_size"),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        quant="q4_1",
        extra={"model_type": cfg["model_type"], "source": "hf_config"},
    )


def granite_gguf_folds(md: Mapping[str, Any]) -> dict[str, float]:
    """OPEN-GGUF-GRANITE-FOLD: the per-tensor factors the engine folds into an unfolded Granite
    GGUF at load (GGUF tensor names, per-layer ones without "blk.N."), only those unequal to 1.
    src/open_qwen36 `granite_folds` is the same rule."""
    a = md["general.architecture"]
    hd = md.get(f"{a}.attention.key_length") or _need(md, f"{a}.embedding_length", "GGUF metadata") // _need(
        md, f"{a}.attention.head_count", "GGUF metadata")
    scale = md.get(f"{a}.attention.scale")
    if scale is None:
        raise SpecError(
            f"granite: '{a}.attention.scale' in the GGUF does not state the attention multiplier, and it is "
            f"not optional: attn.h scales by 1/sqrt(HD) = {hd ** -0.5}, and an absent key cannot be told "
            f"from 1.0.")

    def opt(k: str) -> float:
        v = md.get(f"{a}.{k}")
        return 1.0 if v is None else float(v)

    res = opt("residual_scale")
    want = {"attn_q.weight": float(scale) * math.sqrt(hd), "attn_output.weight": res, "ffn_down.weight": res,
            "token_embd.weight": opt("embedding_scale"), "output.weight": 1.0 / opt("logit_scale")}
    for t, f in want.items():
        if not (f > 0 and math.frexp(f)[0] == 0.5):
            raise SpecError(f"granite: folding the GGUF's multipliers needs a power-of-two factor, and {t} would "
                            f"take {f}; convert the model with q4nx-build")
    return {t: f for t, f in want.items() if f != 1.0}


def _granite_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    heads = k("attention.head_count")
    hd = md.get(f"{a}.attention.key_length", k("embedding_length") // heads)
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    if f"{a}.rope.scaling.factor" in md:
        raise SpecError("granite: rope_scaling is not supported (only the unscaled RoPE is validated)")
    # A raw Granite GGUF is unfolded; the engine folds it at load, so the spec is the folded model's.
    granite_gguf_folds(md)
    return ModelSpec(
        family="granite",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple([DENSE] * n),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=heads,
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        rope_scaling=None,
        qk_norm=False,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-5)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )


def _gemma3_layer_types(n: int, cfg: Mapping[str, Any]) -> tuple[str, ...]:
    if "layer_types" in cfg:
        m = {"sliding_attention": DENSE_LOCAL, "full_attention": DENSE}
        bad = sorted({t for t in cfg["layer_types"] if t not in m})
        if bad:
            raise SpecError(f"gemma3: unknown layer type(s) {bad}")
        lt = tuple(m[t] for t in cfg["layer_types"])
    else:
        pat = int(cfg.get("sliding_window_pattern", 6))
        lt = tuple(DENSE if (l + 1) % pat == 0 else DENSE_LOCAL for l in range(n))
    if len(lt) != n:
        raise SpecError(f"gemma3: layer_types has {len(lt)} entries, num_hidden_layers is {n}")
    return lt


def _gemma3_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Gemma 3 (text): GQA with q/k RMSNorm, GeGLU-tanh FFN, sandwich norms, 5:1 sliding / global layers,
    a local RoPE theta and a linearly scaled global one. The container stores the norms' 1 + w and the
    sqrt(hidden)-scaled embeddings, so neither is a recipe transform."""
    tc = cfg.get("text_config", cfg)
    n = _need(tc, "num_hidden_layers")
    hd = _need(tc, "head_dim")
    vocab = _need(tc, "vocab_size")
    if tc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise SpecError(f"gemma3: hidden_activation {tc.get('hidden_activation')!r} is not gelu_pytorch_tanh")
    if tc.get("final_logit_softcapping") or tc.get("attn_logit_softcapping"):
        raise SpecError("gemma3: logit softcapping is not supported (Gemma 3 has none)")
    qps = tc.get("query_pre_attn_scalar", hd)
    if abs(float(qps) - hd) > 1e-6:
        raise SpecError(f"gemma3: query_pre_attn_scalar {qps} != head_dim {hd} (attn.h scales by 1/sqrt(HD))")
    sc = tc.get("rope_scaling")
    scaling = None
    if sc:
        if sc.get("rope_type", sc.get("type")) != "linear":
            raise SpecError(f"gemma3: rope_scaling type {sc.get('rope_type')!r} is not supported (linear only)")
        scaling = {"rope_type": "linear", "factor": float(sc["factor"])}
    return ModelSpec(
        family="gemma3",
        hidden=_need(tc, "hidden_size"),
        num_layers=n,
        layer_types=_gemma3_layer_types(n, tc),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(tc, "num_attention_heads"),
        num_kv_heads=_need(tc, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(tc, "rope_theta")),
        rope_scaling=scaling,
        rope_local_theta=float(tc.get("rope_local_base_freq", 10000.0)),
        sliding_window=int(_need(tc, "sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=_need(tc, "intermediate_size"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        quant="q4_1",
        extra={"model_type": cfg.get("model_type", tc.get("model_type")), "source": "hf_config"},
    )


def _gemma3_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    if tensors:
        # the depth the WEIGHTS have -- minus the MTP head. A file can carry one
        # more block than the stack (Qwen3.5's nextn prediction layer: a blk.N
        # whose tensors include nextn.eh_proj / enorm / hnorm), and llama.cpp's
        # block_count counts it. It is repack material, not a stack layer, so
        # the depth and the layer types below read only the real ones.
        nextn = {int(m.group(1)) for nm in tensors
                 if ".nextn." in str(nm)
                 for m in [re.match(r"blk\.(\d+)\.", str(nm))] if m}
        stack = {int(m.group(1)) for m in
                 (re.match(r"blk\.(\d+)\.", str(nm)) for nm in tensors) if m} - nextn
        if stack:
            n = max(stack) + 1
    hd = k("attention.key_length")
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    pat = int(md.get(f"{a}.attention.sliding_window_pattern", 6))
    factor = md.get(f"{a}.rope.scaling.factor")
    return ModelSpec(
        family="gemma3",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=tuple(DENSE if (l + 1) % pat == 0 else DENSE_LOCAL for l in range(n)),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=k("attention.head_count"),
        num_kv_heads=k("attention.head_count_kv"),
        head_dim=hd,
        rotary_dim=md.get(f"{a}.rope.dimension_count", hd),
        rope_theta=float(k("rope.freq_base")),
        rope_scaling={"rope_type": "linear", "factor": float(factor)} if factor else None,
        rope_local_theta=float(md.get(f"{a}.rope.local_freq_base", 10000.0)),
        sliding_window=int(k("attention.sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )

def _gemma4_hf(cfg: Mapping[str, Any], real_vocab: int | None, moe: bool = False) -> ModelSpec:
    """Gemma 4 12B (`gemma4_unified`, text tower `gemma4_unified_text`): Gemma 3 12B's
    sliding layers, plus global layers with their own geometry. From transformers 5.15
    `modeling_gemma4.py`: head_dim 512 and ONE kv head on the global layers, whose V is the raw
    k projection (`attention_k_eq_v`); a weightless RMSNorm on V everywhere; score scale 1.0
    (q_norm / k_norm carry it); "proportional" RoPE on the global layers; a per-layer output
    scalar (folded into the post norms by the packer); a tanh cap on the final logits.

    The E2B / E4B (`gemma4` / `gemma4_text`) add per-layer embeddings and KV sharing across
    layers, which nothing here builds -- refused by name rather than run without them."""
    tc = cfg.get("text_config", cfg)
    mt = tc.get("model_type", cfg.get("model_type"))
    if mt != ("gemma4_text" if moe else "gemma4_unified_text"):
        raise SpecError(f"gemma4: text model_type {mt!r}: only the 12B's gemma4_unified_text and the 26B-A4B's "
                        f"gemma4_text are implemented (the E2B / E4B need per-layer embeddings and KV sharing)")
    for key, want in (("num_kv_shared_layers", 0), ("hidden_size_per_layer_input", 0),
                      ("use_double_wide_mlp", False), ("enable_moe_block", moe), ("attention_bias", False)):
        if (tc.get(key) or want) != want:
            raise SpecError(f"gemma4: {key} = {tc.get(key)!r} is not implemented (need {want!r})")
    if tc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise SpecError(f"gemma4: hidden_activation {tc.get('hidden_activation')!r} is not gelu_pytorch_tanh")
    if tc.get("attn_logit_softcapping"):
        raise SpecError("gemma4: attention-logit softcapping is not supported (Gemma 4 has none)")
    n = _need(tc, "num_hidden_layers")
    hd = _need(tc, "head_dim")
    ghd = int(tc.get("global_head_dim") or hd)
    k_eq_v = bool(tc.get("attention_k_eq_v", False))
    gkv = int((tc.get("num_global_key_value_heads") if k_eq_v else None) or _need(tc, "num_key_value_heads"))
    rp = _need(tc, "rope_parameters")
    loc, glob = rp.get("sliding_attention") or {}, rp.get("full_attention") or {}
    if loc.get("rope_type", "default") != "default":
        raise SpecError(f"gemma4: sliding rope_type {loc.get('rope_type')!r} (default only)")
    if glob.get("rope_type") != "proportional" or float(glob.get("factor", 1.0)) != 1.0:
        raise SpecError(f"gemma4: full-attention RoPE {glob!r} (proportional, factor 1, only)")
    grot = 2 * int(float(glob.get("partial_rotary_factor", 1.0)) * ghd // 2)
    m = {"sliding_attention": DENSE_LOCAL, "full_attention": DENSE}
    lt = tuple(m.get(t, t) for t in _need(tc, "layer_types"))
    bad = sorted(set(lt) - {DENSE, DENSE_LOCAL})
    if bad or len(lt) != n:
        raise SpecError(f"gemma4: layer_types {bad or len(lt)} (sliding / full, one per layer)")
    vocab = _need(tc, "vocab_size")
    return ModelSpec(
        family="gemma4",
        hidden=_need(tc, "hidden_size"),
        num_layers=n,
        layer_types=lt,
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(tc, "num_attention_heads"),
        num_kv_heads=_need(tc, "num_key_value_heads"),
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(_need(glob, "rope_theta", "rope_parameters.full_attention")),
        rope_local_theta=float(_need(loc, "rope_theta", "rope_parameters.sliding_attention")),
        sliding_window=int(_need(tc, "sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=_need(tc, "intermediate_size"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        global_head_dim=ghd if ghd != hd else 0,
        global_kv_heads=gkv,
        global_rotary_dim=grot,
        attn_k_eq_v=k_eq_v,
        v_norm=True,
        attn_scale=1.0,
        final_softcap=float(tc.get("final_logit_softcapping") or 0.0),
        # 26B-A4B (OPEN-FAMILY-GEMMA4-MOE): the routed experts beside the dense MLP in every layer
        num_experts=int(_need(tc, "num_experts")) if moe else 0,
        experts_per_tok=int(_need(tc, "top_k_experts")) if moe else 0,
        moe_intermediate=int(_need(tc, "moe_intermediate_size")) if moe else 0,
        quant="q4_1",
        extra={"model_type": cfg.get("model_type", mt), "source": "hf_config"},
    )


def _gemma4_unsupported(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """model_type gemma4: the 26B-A4B (routed experts, no per-layer inputs, no KV sharing) derives
    (OPEN-FAMILY-GEMMA4-MOE); the E2B / E4B are refused."""
    tc = cfg.get("text_config", cfg)
    if tc.get("enable_moe_block") and not tc.get("hidden_size_per_layer_input") and not tc.get("num_kv_shared_layers"):
        return _gemma4_hf(cfg, real_vocab, moe=True)
    return _gemma4e_hf(cfg, real_vocab)


def _gemma4_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    """Gemma 4 12B from the GGUF header (llama.cpp's `gemma4` arch).

    Only the 12B (the gemma4_unified tower) is served: the E2B / E4B also call themselves
    `gemma4`, and nothing builds per-layer embeddings or KV sharing. They are named refused
    by the two keys that say so -- embedding_length_per_layer_input and
    attention.shared_kv_layers -- rather than guessed from a size or a head dim.

    The sliding (SWA) layers are Gemma 3 12B's geometry (head dim 256, 8 kv heads, a 1024-row
    window, theta 10000); the global layers carry their own (head dim 512, one kv head,
    proportional RoPE at theta 1000000, K = V). llama.cpp's header carries the per-layer kv
    heads and the per-layer sliding pattern as ARRAYS; the HF dict nests them instead."""
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    hid = k("embedding_length")
    hd = k("attention.key_length_swa")           # sliding layers' head dim (256)
    ghd = k("attention.key_length")              # global layers' (512)
    vocab = md.get(f"{a}.vocab_size")
    toks = md.get("tokenizer.ggml.tokens")
    if vocab is None:
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    n_heads = k("attention.head_count")
    kv = k("attention.head_count_kv")
    kv_list = list(kv) if isinstance(kv, list) else None
    num_kv = kv_list[0] if kv_list else int(kv)
    gkv = kv_list[-1] if kv_list else 1
    if kv_list:
        full = [int(v) for i, v in enumerate(kv_list)]
        pat0 = md.get(f"{a}.attention.sliding_window_pattern")
        if isinstance(pat0, list) and len(pat0) == n:
            for i, (p, v) in enumerate(zip(pat0, full)):
                want = 1 if not p else 8
                if int(v) != want:
                    raise SpecError(f"gemma4: layer {i} has kv_heads {v}, the pattern says {want}")
        num_kv = 8 if max(full) <= 8 else num_kv
        gkv = 1
    pat = md.get(f"{a}.attention.sliding_window_pattern")
    if isinstance(pat, list):
        if len(pat) != n:
            raise SpecError(f"gemma4: sliding_window_pattern has {len(pat)} entries, block_count is {n}")
        layer_types = tuple(DENSE_LOCAL if bool(p) else DENSE for p in pat)
    else:
        p = int(pat if pat is not None else 6)
        layer_types = tuple(DENSE if (l + 1) % p == 0 else DENSE_LOCAL for l in range(n))
    bad = sorted(set(layer_types) - {DENSE, DENSE_LOCAL})
    if bad:
        raise SpecError(f"gemma4: layer_types {bad} (sliding / full, one per layer)")
    if len(layer_types) != n:
        raise SpecError(f"gemma4: layer_types has {len(layer_types)} entries, block_count is {n}")
    rope_dim = k("rope.dimension_count")
    swa_dim = int(md.get(f"{a}.rope.dimension_count_swa", hd))
    # proportional RoPE on the global layers: the HF config turns 64 pairs of a 512-dim
    # head at theta^(-2i/512); the header says nothing about the partial factor, so it is
    # the 12B's: a quarter of the head.
    grot = 2 * int(0.25 * rope_dim // 2)
    scs = md.get(f"{a}.final_logit_softcapping", 0.0)
    return ModelSpec(
        family="gemma4",
        hidden=hid,
        num_layers=n,
        layer_types=layer_types,
        vocab=vocab,
        real_vocab=len(toks) if toks is not None else vocab,
        num_heads=n_heads,
        num_kv_heads=num_kv,
        head_dim=hd,
        rotary_dim=swa_dim,
        rope_theta=float(k("rope.freq_base")),
        rope_local_theta=float(md.get(f"{a}.rope.freq_base_swa", 10000.0)),
        sliding_window=int(k("attention.sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=k("feed_forward_length"),
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(md.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        global_head_dim=ghd if ghd != hd else 0,
        global_kv_heads=gkv,
        global_rotary_dim=grot,
        attn_k_eq_v=bool(k("attention.value_length") == k("attention.key_length")),
        v_norm=True,
        attn_scale=1.0,
        final_softcap=float(scs or 0.0),
        quant="q4_1",
        extra={"architecture": a, "source": "gguf"},
    )



def _gemma4_layer_types(kinds: list[str], shared: int) -> tuple[str, ...]:
    """sliding / full per layer, the last `shared` of them KV-shared (no K / V of their own)."""
    m = {"sliding_attention": (DENSE_LOCAL, DENSE_LOCAL_SHARED), "full_attention": (DENSE, DENSE_SHARED)}
    bad = sorted({t for t in kinds if t not in m})
    if bad:
        raise SpecError(f"gemma4: unknown layer type(s) {bad}")
    first = len(kinds) - shared
    if shared < 0 or first < 1:
        raise SpecError(f"gemma4: {shared} KV-shared layers out of {len(kinds)}")
    lt = tuple(m[t][i >= first] for i, t in enumerate(kinds))
    for kind, own in ((DENSE_LOCAL_SHARED, DENSE_LOCAL), (DENSE_SHARED, DENSE)):
        if kind in lt and own not in lt[:first]:
            raise SpecError(f"gemma4: a {kind} layer has no earlier {own} layer to share the cache of")
    return lt


def _gemma4e_hf(cfg: Mapping[str, Any], real_vocab: int | None) -> ModelSpec:
    """Gemma 4 E2B / E4B text (`gemma4` / `gemma4_text`): the 12B's attention arithmetic plus KV sharing
    across layers and per-layer inputs. The 12B is _gemma4_hf; the 26B MoE is neither."""
    tc = cfg.get("text_config", cfg)
    n = _need(tc, "num_hidden_layers")
    if tc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise SpecError(f"gemma4: hidden_activation {tc.get('hidden_activation')!r} is not gelu_pytorch_tanh")
    for key, why in (("enable_moe_block", "the MoE block is the 26B's"), ("attention_bias", "no projection bias")):
        if tc.get(key):
            raise SpecError(f"gemma4: {key} is set ({why})")
    # "vision" makes image tokens attend both ways; text decode stays causal, and the open engine takes no images
    if tc.get("use_bidirectional_attention") not in (None, "vision"):
        raise SpecError("gemma4: bidirectional attention over text is not supported (text decode is causal)")
    kvh = _need(tc, "num_key_value_heads")
    k_eq_v = bool(tc.get("attention_k_eq_v"))
    gkvh = int(tc.get("num_global_key_value_heads") or kvh) if k_eq_v else kvh
    hd, ghd = _need(tc, "head_dim"), int(tc.get("global_head_dim") or _need(tc, "head_dim"))
    rp = _need(tc, "rope_parameters")
    full, slide = rp.get("full_attention") or {}, rp.get("sliding_attention") or {}
    if full.get("rope_type") != "proportional" or slide.get("rope_type", "default") != "default":
        raise SpecError(f"gemma4: rope types {full.get('rope_type')!r} / {slide.get('rope_type')!r} "
                        f"(proportional / default only)")
    vocab = _need(tc, "vocab_size")
    if tc.get("vocab_size_per_layer_input", vocab) != vocab:
        raise SpecError("gemma4: a per-layer-input vocabulary different from the main one")
    inter = _need(tc, "intermediate_size")
    shared = int(tc.get("num_kv_shared_layers", 0))
    if not tc.get("hidden_size_per_layer_input"):
        raise SpecError("gemma4e: no per-layer inputs, so not an E2B / E4B (the 12B's model_type is gemma4_unified)")
    return ModelSpec(
        family="gemma4e",
        hidden=_need(tc, "hidden_size"),
        num_layers=n,
        layer_types=_gemma4_layer_types(list(_need(tc, "layer_types")), shared),
        vocab=vocab,
        real_vocab=real_vocab if real_vocab is not None else vocab,
        num_heads=_need(tc, "num_attention_heads"),
        num_kv_heads=kvh,
        head_dim=hd,
        rotary_dim=hd,
        rope_theta=float(full["rope_theta"]),
        rope_local_theta=float(slide.get("rope_theta", 10000.0)),
        sliding_window=int(_need(tc, "sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=inter,
        activation="gelu_tanh",
        sandwich_norms=True,
        norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        quant=_gemma4e_quant(),
        extra={"model_type": cfg.get("model_type", tc.get("model_type")), "source": "hf_config"},
        global_head_dim=ghd if ghd != hd else 0,
        global_rotary_dim=int(float(full.get("partial_rotary_factor", 1.0)) * ghd),
        intermediate_shared=2 * inter if (tc.get("use_double_wide_mlp") and shared) else 0,
        ple_dim=int(tc.get("hidden_size_per_layer_input") or 0),
        global_kv_heads=gkvh,
        attn_k_eq_v=k_eq_v,
        v_norm=True,
        attn_scale=1.0,
        final_softcap=float(tc.get("final_logit_softcapping") or 0.0),
    )


def _gemma4e_quant() -> str:
    """Gemma 4 E-series pools: Q4_0-native (the QAT Q4_0 GGUF's own blocks, a tenth fewer weight bytes than the q4_1
    law; the packer refuses any other tensor type). G4E_Q40=0 keeps the q4_1 law, for a Q4_1 GGUF."""
    import os
    return "q4_1" if os.environ.get("G4E_Q40") == "0" else "q4_0"


GEMMA4_GLOBAL_ROTARY = 0.25   # transformers' partial_rotary_factor for the full layers; llama.cpp carries it as rope_freqs


def _gemma4e_gguf(md: Mapping[str, Any]) -> ModelSpec:
    """llama.cpp's gemma4 keys. The global layers' rotated share is not a key: llama.cpp writes it as the
    `rope_freqs` tensor (1 for a rotated pair, 1e30 for the rest), which a caller may pass as
    `gemma4.rope_freqs`; without it the family's 0.25 applies. K = V (no `attn_v`) likewise: `gemma4.attention.k_eq_v`, else assumed when the two kinds' kv-head counts differ."""
    a = md["general.architecture"]

    def k(name: str):
        return _need(md, f"{a}.{name}", "GGUF metadata")

    n = k("block_count")
    pat = list(k("attention.sliding_window_pattern"))
    if len(pat) != n:
        raise SpecError(f"gemma4: sliding_window_pattern has {len(pat)} entries, block_count is {n}")
    kinds = ["sliding_attention" if p else "full_attention" for p in pat]
    shared = int(md.get(f"{a}.attention.shared_kv_layers", 0))
    hd, ghd = int(k("attention.key_length_swa")), int(k("attention.key_length"))
    if int(md.get(f"{a}.attention.value_length", ghd)) != ghd or int(md.get(f"{a}.attention.value_length_swa", hd)) != hd:
        raise SpecError("gemma4: value width differs from key width")
    rf = md.get(f"{a}.rope_freqs")
    grot = 2 * sum(1 for f in rf if f == 1.0) if rf is not None else int(GEMMA4_GLOBAL_ROTARY * ghd)
    vocab = md.get(f"{a}.vocab_size")
    if vocab is None:
        toks = md.get("tokenizer.ggml.tokens")
        if toks is None:
            raise SpecError(f"GGUF metadata lacks '{a}.vocab_size' and 'tokenizer.ggml.tokens'")
        vocab = len(toks)
    ff = k("feed_forward_length")
    ffs = list(ff) if isinstance(ff, (list, tuple)) else [ff] * n
    if len(ffs) != n:
        raise SpecError(f"gemma4: feed_forward_length has {len(ffs)} entries, block_count is {n}")
    first = n - shared
    own, sh = set(ffs[:first]), set(ffs[first:])
    if len(own) != 1 or len(sh) > 1:
        raise SpecError(f"gemma4: FFN widths {sorted(own | sh)} are not one per (own, shared) layer group")
    inter = own.pop()
    inter_sh = sh.pop() if sh else inter
    kv = k("attention.head_count_kv")                # the 12B lists it per layer: 8 sliding, 1 global
    kvs = [int(x) for x in kv] if isinstance(kv, (list, tuple)) else [int(kv)] * n
    if len(kvs) != n:
        raise SpecError(f"gemma4: head_count_kv has {len(kvs)} entries, block_count is {n}")
    per = {t: {kvs[i] for i in range(n) if kinds[i] == t} for t in ("sliding_attention", "full_attention")}
    if any(len(v) > 1 for v in per.values()):
        raise SpecError(f"gemma4: kv-head counts {kvs} are not one per layer kind")
    kvh = next(iter(per["sliding_attention"] or per["full_attention"]))
    gkvh = next(iter(per["full_attention"] or {kvh}))
    k_eq_v = bool(md.get(f"{a}.attention.k_eq_v", gkvh != kvh))
    return ModelSpec(
        family="gemma4e",
        hidden=k("embedding_length"),
        num_layers=n,
        layer_types=_gemma4_layer_types(kinds, shared),
        vocab=vocab,
        real_vocab=vocab,
        num_heads=k("attention.head_count"),
        num_kv_heads=kvh,
        head_dim=hd,
        rotary_dim=int(md.get(f"{a}.rope.dimension_count_swa", hd)),
        rope_theta=float(k("rope.freq_base")),
        rope_local_theta=float(md.get(f"{a}.rope.freq_base_swa", 10000.0)),
        sliding_window=int(k("attention.sliding_window")),
        qk_norm=True,
        attn_gate=False,
        intermediate=inter,
        activation="gelu_tanh",
        sandwich_norms=True,
        # the file holds an f32: 1e-6 reads back as 9.99999997e-07, and the HF-derived spec says 1e-06
        norm_eps=float(f"{float(md.get(f'{a}.attention.layer_norm_rms_epsilon', 1e-6)):.6g}"),
        quant=_gemma4e_quant(),
        extra={"architecture": a, "source": "gguf"},
        global_head_dim=ghd if ghd != hd else 0,
        global_rotary_dim=grot,
        intermediate_shared=inter_sh if inter_sh != inter else 0,
        ple_dim=int(k("embedding_length_per_layer_input")),
        global_kv_heads=gkvh,
        attn_k_eq_v=k_eq_v,
        v_norm=True,
        attn_scale=1.0,
        final_softcap=float(md.get(f"{a}.final_logit_softcapping", 0.0)),
    )


def _gemma4_any_gguf(md: Mapping[str, Any], tensors=None) -> ModelSpec:
    """llama.cpp names every Gemma 4 `gemma4`: per-layer inputs or KV sharing make it an E-series model."""
    a = md["general.architecture"]
    if md.get(f"{a}.embedding_length_per_layer_input", 0) or md.get(f"{a}.attention.shared_kv_layers", 0):
        return _gemma4e_gguf(md)
    return _gemma4_gguf(md, tensors)


# `qwen3_5_moe_text` is the text-only derivative of the VLM `qwen3_5_moe` (Ornith-1.0-35B-A3B
# and friends: `Qwen3_5MoeForCausalLM`, no vision_config). Every field the recipe and the
# config check read is identical to the VLM's, so it derives through the same builder --
# exactly as `gemma3_text` and `qwen3_5_text` do for their towers.
HF_FAMILIES = {"qwen3_5_moe": _qwen36moe_hf, "qwen3_5_moe_text": _qwen36moe_hf,
               "qwen3_next": _qwen36moe_hf, "qwen3_5": _qwen35_hf,
               "qwen3_5_text": _qwen35_hf, "qwen3": _qwen3_hf, "qwen3_vl": _qwen3vl_hf,
               "qwen3_vl_text": _qwen3vl_hf, "qwen2": _qwen2_hf, "llama": _llama3_hf,
               "qwen2_5_vl": _qwen25vl_hf, "qwen2_5_vl_text": _qwen25vl_hf,
               "gemma3_text": _gemma3_hf, "gemma3": _gemma3_hf, "hunyuan_v1_dense": _hunyuan_hf,
               "granite": _granite_hf, "phi3": _phi3_hf, "lfm2": _lfm2_hf,
               "gpt_oss": _gptoss_hf, "k2_horizon": _k2_hf, "dflash2": _dflash2_hf,
               "gemma4_unified": _gemma4_hf, "gemma4_unified_text": _gemma4_hf,
               "gemma4": _gemma4_unsupported, "gemma4_text": _gemma4_unsupported,
               "flint": _flint_hf, "hy_v3": _hyv3_hf, "lfm2_moe": _lfm2moe_hf, "lfm3": _lfm3_hf,
               "nemotron_h": _nemotronh_hf, "xing4_0": _xing_hf}
GGUF_FAMILIES = {"qwen35moe": _qwen36moe_gguf, "qwen3next": _qwen36moe_gguf, "qwen35": _qwen35_gguf, "qwen3": _qwen3_gguf,
                 # Qwen3-VL: the same decoder as qwen3, and its GGUF carries the same
                 # qwen3vl.* keys -- so the qwen3 builder reads it unchanged. The spec is
                 # family qwen3 (the kernels are qwen3's geometry); the model's own family
                 # stays qwen3vl, which is what picks the vision adapter. Its rope base is
                 # 5e6, not qwen3-4b's 1e6, so it needs its own set (the ptab's inv_freq is
                 # export-time data and kernel_hash keeps rope_theta).
                 "qwen3vl": _qwen3_gguf, "qwen3_vl": _qwen3_gguf,
                 # Qwen2 family: qwen2, and the two VL arches (qwen2vl covers both
                 # Qwen2-VL and Qwen2.5-VL in llama.cpp). Same decoder, no q/k norms; the
                 # M-RoPE sections live in config.json, so the spec hashes as plain qwen2.
                 "qwen2": _qwen2_gguf, "qwen2vl": _qwen2_gguf, "llama": _llama3_gguf,
                 "gemma3": _gemma3_gguf, "hunyuan-dense": _hunyuan_gguf, "granite": _granite_gguf,
                 "gemma4": _gemma4_any_gguf}
_FAMILY_OF = {_qwen36moe_hf: "qwen36moe", _qwen36moe_gguf: "qwen36moe", _qwen35_hf: "qwen35",
              _qwen35_gguf: "qwen35",
              _qwen3_hf: "qwen3", _qwen3_gguf: "qwen3", _qwen3vl_hf: "qwen3", _qwen2_hf: "qwen2",
              _qwen2_gguf: "qwen2",
              _qwen25vl_hf: "qwen2",
              _llama3_hf: "llama3", _llama3_gguf: "llama3", _gemma3_hf: "gemma3", _gemma3_gguf: "gemma3",
              _hunyuan_hf: "hunyuan", _hunyuan_gguf: "hunyuan",
              _granite_hf: "granite", _granite_gguf: "granite", _phi3_hf: "phi3",
              _lfm2_hf: "lfm2", _gptoss_hf: "gptoss", _k2_hf: "k2", _dflash2_hf: "dflash2",
              _gemma4_hf: "gemma4", _gemma4_unsupported: ("gemma4", "gemma4e"), _flint_hf: "flint",
              _hyv3_hf: "hyv3", _lfm2moe_hf: "lfm2moe", _lfm3_hf: "lfm3", _nemotronh_hf: "nemotronh",
              _xing_hf: "xing", _gemma4_gguf: "gemma4", _gemma4_any_gguf: ("gemma4", "gemma4e"),
              _gemma4e_hf: "gemma4e", _gemma4e_gguf: "gemma4e"}


def _builds(f, family: str) -> bool:
    of = _FAMILY_OF[f]
    return family in of if isinstance(of, tuple) else of == family


def hf_model_types(family: str) -> list[str]:
    """The config.json model_type values a family's recipe accepts."""
    return sorted(k for k, f in HF_FAMILIES.items() if _builds(f, family))


def gguf_architectures(family: str) -> list[str]:
    return sorted(k for k, f in GGUF_FAMILIES.items() if _builds(f, family))


# ---- the per-role weight format, derived from what the model file actually holds
# (OPEN-QUANT-Q8). `config.json` does not say; the container's tensor shapes do, and so
# do a GGUF's tensor types. The tables below are the one place tensor names meet roles.
_LAYER_PREFIX = re.compile(r"^model\.layers?\.\d+\.")
_ATTN_HF = {"self_attn.q_proj.weight": "attn", "self_attn.k_proj.weight": "attn",
            "self_attn.v_proj.weight": "attn", "self_attn.o_proj.weight": "attn"}
_FFN_HF = {"mlp.up_proj.weight": "ffn", "mlp.gate_proj.weight": "ffn", "mlp.down_proj.weight": "ffn"}
# `self_attn.gate_proj` is the LINEAR layer's z projection, not an attention tensor: a
# full-attention layer's gate is the second half of the fused `q_proj`.
_LIN_HF = {"linear_attn.qkv_proj.weight": "linear", "self_attn.gate_proj.weight": "linear",
           "linear_attn.ssm_out_proj.weight": "linear_out"}
_MOE_HF = {"mlp.up_exps_proj.weight": "experts", "mlp.gate_exps_proj.weight": "experts",
           "mlp.down_exps_proj.weight": "experts",
           "mlp.share_up_exps_proj.weight": "shared", "mlp.share_gate_exps_proj.weight": "shared",
           "mlp.share_down_exps_proj.weight": "shared"}
ROLE_TENSORS: dict[str, dict[str, str]] = {
    "qwen36moe": {**_ATTN_HF, **_LIN_HF, **_MOE_HF},
    "qwen35": {**_ATTN_HF, **_LIN_HF, **_FFN_HF},
}
# LFM2's short-conv block has the same two roles a DeltaNet layer does -- a fused input
# projection and an output projection -- so it reuses them rather than adding roles that
# would appear in every family's quant map.
ROLE_TENSORS["lfm2"] = {**_ATTN_HF, **_FFN_HF,
                        "shortconv.in_proj.weight": "linear",
                        "shortconv.out_proj.weight": "linear_out"}
for _f in ("qwen3", "llama3", "gemma3", "hunyuan", "granite", "phi3", "qwen2", "k2", "gemma4", "gemma4e"):
    ROLE_TENSORS[_f] = {**_ATTN_HF, **_FFN_HF}
# GPT-OSS's routed experts, under the names q4nx-build writes them
# (utilities/q4nx-build/configs/gpt-oss.json). No shared expert and no dense FFN.
# The split names are what a GGUF source carries; q4nx-build's post_gpt_oss_process deletes
# all three and writes the fused tensor, so a real container only ever shows the last one.
# the DFlash 2 drafter: every matrix is exact-ternary q4_1 and runs as t2, no role at another format
ROLE_TENSORS["dflash2"] = {}
ROLE_TENSORS["gptoss"] = {**_ATTN_HF, "ffn_up_exps.weight": "experts",
                          "ffn_gate_exps.weight": "experts", "ffn_down_exps.weight": "experts",
                          "ffn_gate_up_down_exps.weight": "experts"}
# Flint's GGUF names (the open recipe reads only the GGUF): every matrix one role per kind
ROLE_TENSORS["flint"] = {**_ATTN_HF, **_FFN_HF, "ffn_up_exps.weight": "experts",
                         "ffn_gate_exps.weight": "experts", "ffn_down_exps.weight": "experts",
                         "ffn_up_shexp.weight": "shared", "ffn_gate_shexp.weight": "shared",
                         "ffn_down_shexp.weight": "shared"}
# HY V3's GGUF names likewise (the recipe reads only the GGUF)
ROLE_TENSORS["hyv3"] = dict(ROLE_TENSORS["flint"])
# LFM2-MoE's GGUF names (the recipe reads only the GGUF): lfm2's conv roles, the experts, the dense MLP
ROLE_TENSORS["lfm2moe"] = {**ROLE_TENSORS["flint"], "shortconv.in_proj.weight": "linear",
                           "shortconv.out_proj.weight": "linear_out"}
# LFM3's GGUF names: the conv roles, the attention gate (a second q-width projection, its own role as the
# DeltaNet z is) and the dense FFN
ROLE_TENSORS["lfm3"] = {"attn_q.weight": "attn", "attn_k.weight": "attn", "attn_v.weight": "attn",
                        "attn_output.weight": "attn", "attn_gate.weight": "attn",
                        "ffn_up.weight": "ffn", "ffn_gate.weight": "ffn", "ffn_down.weight": "ffn",
                        "shortconv.in_proj.weight": "linear", "shortconv.out_proj.weight": "linear_out"}
# Nemotron-H's GGUF names (the recipe reads only the GGUF): the Mamba in / out projections take the linear roles
ROLE_TENSORS["nemotronh"] = {"attn_q.weight": "attn", "attn_k.weight": "attn", "attn_v.weight": "attn",
                             "attn_output.weight": "attn", "ssm_in.weight": "linear", "ssm_out.weight": "linear_out",
                             "ffn_up_exps.weight": "experts", "ffn_down_exps.weight": "experts",
                             "ffn_up_shexp.weight": "shared", "ffn_down_shexp.weight": "shared"}

_GGUF_BLOCK = re.compile(r"^blk\.\d+\.")
_GGUF_ROLE = {"attn_q.weight": "attn", "attn_k.weight": "attn", "attn_v.weight": "attn",
              "attn_output.weight": "attn",
              # Qwen3-Next linear layers fuse q/k/v into one tensor; the full
              # layers keep the split names (same roles either way).
              "attn_qkv.weight": "linear",
              "ffn_up.weight": "ffn", "ffn_gate.weight": "ffn", "ffn_down.weight": "ffn",
              "ffn_up_exps.weight": "experts", "ffn_gate_exps.weight": "experts",
              "ffn_down_exps.weight": "experts",
              "ffn_up_shexp.weight": "shared", "ffn_gate_shexp.weight": "shared",
              "ffn_down_shexp.weight": "shared",
              "ssm_in.weight": "linear", "attn_gate.weight": "linear", "ssm_out.weight": "linear_out"}
GGUF_TYPE_FORMAT = {"Q8_0": "q8", "Q4_1": "q4_1", "Q4_0": "q4_1", "Q4_K": "q4_1",
                    "Q6_K": "q8", "Q5_K": "q8", "Q5_0": "q8", "Q5_1": "q8",
                    "F16": "q8", "BF16": "q8"}


def _collapse(found: dict[str, tuple[str, str]]) -> dict[str, str]:
    """Only the roles that are not at the default; sorted, so the map is canonical."""
    return {r: f for r, (f, _) in sorted(found.items()) if f != DEFAULT_QUANT}


def quant_map_from_chunk_sizes(family: str, chunk_bytes: Mapping[str, int],
                               dtypes: Mapping[str, str] | None = None) -> dict[str, str]:
    """tensor name -> quantized chunk size -> the role map.

    Only the roles that are NOT q4_1 come back, so a stock container derives `{}` and the
    spec keeps hashing as the bare string. A role whose tensors disagree is refused naming
    the tensor that broke it -- half a projection at q8 is not something to guess about.

    `dtypes` separates the two formats that share the 2560-byte chunk: GPT-OSS stores its
    attention projections and its head as q4_1 and its fused expert tensor as MXFP4, both at
    2560, and only the dtype tells them apart. Without it a 2560 chunk reads as q4_1, which
    is right for every caller that only has integer tensors.

    A tensor whose role the packer PLACES, at a chunk size this reader does not know, is
    refused by name. It used to be skipped, which left the role sitting at the q4_1 default
    and handed back a map describing a container that does not exist."""
    table = ROLE_TENSORS.get(family)
    if table is None:
        raise SpecError(f"no tensor-role table for family {family!r} (have {sorted(ROLE_TENSORS)})")
    found: dict[str, tuple[str, str]] = {}
    for name, ch in chunk_bytes.items():
        role = table.get(_LAYER_PREFIX.sub("", name))
        if role is None:
            continue                      # not a projection we place
        ch = int(ch)
        fmt = CHUNK_FORMAT.get(ch)
        if fmt is None and ch in AMBIGUOUS_CHUNK:
            by_dtype = AMBIGUOUS_CHUNK[ch]
            dt = dtypes.get(name) if dtypes is not None else None
            fmt = by_dtype.get(dt)
            if fmt is None:
                raise SpecError(
                    f"{name} fills the {role!r} role at {ch}-byte quant chunks, where the byte "
                    f"count does not name the format: {', '.join(f'{k} is {v}' for k, v in by_dtype.items())}. "
                    f"Got dtype {dt!r}; pass the container's dtypes to tell them apart")
        if fmt is None:
            raise SpecError(f"{name} fills the {role!r} role at {ch}-byte quant chunks, which "
                            f"this reader does not know (it reads {sorted(CHUNK_FORMAT)} and "
                            f"{sorted(AMBIGUOUS_CHUNK)}); refusing rather than assuming {DEFAULT_QUANT}")
        prev = found.get(role)
        if prev is None:
            found[role] = (fmt, name)
        elif prev[0] != fmt:
            raise SpecError(f"{name} is {fmt} but {prev[1]} is {prev[0]}: the {role!r} role must be "
                            f"one format across the model")
    return _collapse(found)


def quant_map_from_gguf_types(family: str, tensor_types: Mapping[str, str]) -> dict[str, str]:
    """GGUF tensor name -> ggml type name -> the role map (the same rules)."""
    table = ROLE_TENSORS.get(family)
    if table is None:
        raise SpecError(f"no tensor-role table for family {family!r} (have {sorted(ROLE_TENSORS)})")
    roles = set(table.values())
    found: dict[str, tuple[str, str]] = {}
    for name, ty in tensor_types.items():
        role = _GGUF_ROLE.get(_GGUF_BLOCK.sub("", name))
        fmt = GGUF_TYPE_FORMAT.get(str(ty).upper())
        if role is None or role not in roles:
            continue
        if fmt is None:
            raise SpecError(f"{name}: unsupported GGUF projection type {ty!r}")
        prev = found.get(role)
        if prev is None:
            found[role] = (fmt, name)
        elif prev[0] != fmt:
            raise SpecError(f"{name} is {fmt} but {prev[1]} is {prev[0]}: the {role!r} role must be "
                            f"one format across the model")
    return _collapse(found)
