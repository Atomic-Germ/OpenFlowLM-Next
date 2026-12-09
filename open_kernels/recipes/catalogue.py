"""The op catalogue: each kernel template, the parameters it takes, and the
points it has been VALIDATED at (a design's make_test.py / compare.py, or a
whole-layer run against the fp64 replica). A recipe asking for a point outside
a template's validated set fails here, at generation time, with the constraint
named -- never at run time with garbage.

A template that is parametric in the source but only tested at one point lists
that one point: `attn` takes HD / NH / KVH as compile-time macros, and its set
grows when a new point has been run and compared, not when the macro exists.

Also here: the physical limits a generated design must respect (checked, not
derived -- see the plan's "design geometry" item).

Traces: OPEN-OP-RANGE (specs/open-engine/spec.md).
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable


_WARNED: set = set()


class OpRangeError(ValueError):
    """A recipe asked a template for a parameter outside its validated set."""


@dataclass(frozen=True)
class Param:
    """One parameter of a template: an explicit set of validated values, or a
    predicate with a description of the rule."""
    values: frozenset | None = None
    rule: Callable[[Any], bool] | None = None
    describe: str = ""

    def ok(self, v: Any) -> bool:
        if self.values is not None:
            return v in self.values
        return bool(self.rule(v)) if self.rule else True

    def expected(self) -> str:
        if self.values is not None:
            return "{" + ", ".join(str(x) for x in sorted(self.values)) + "}"
        return self.describe


def values(*vs) -> Param:
    return Param(values=frozenset(vs))


def multiple_of(m: int) -> Param:
    return Param(rule=lambda v: isinstance(v, int) and v > 0 and v % m == 0, describe=f"a positive multiple of {m}")


def any_positive() -> Param:
    return Param(rule=lambda v: v > 0, describe="any positive value (host-side)")


@dataclass(frozen=True)
class Combination:
    """A group of parameters validated only TOGETHER.

    Checking a parameter at a time lets a never-run COMBINATION of individually
    validated values through: (head_dim 128, num_heads 16, num_kv_heads 8) passed
    silently because 128 came from Qwen3-4B, 16 from the 27B and 8 from Qwen3-4B,
    and no model had ever asked for that GQA grouping. A combination lists the
    configurations a family procedure has actually compared, one tuple each.

    `defaults` fills in a key a call site does not pass (older `require` sites
    predate the knob, and its absence means the un-knobbed behaviour).
    """
    keys: tuple[str, ...]
    points: frozenset
    defaults: dict = field(default_factory=dict)

    def value(self, kw: dict) -> tuple:
        return tuple(kw[k] if k in kw else self.defaults[k] for k in self.keys)

    def expected(self) -> str:
        return "{" + ", ".join(str(p) for p in sorted(self.points, key=repr)) + "}"


def combination(*points, defaults: dict | None = None, keys: tuple[str, ...]) -> Combination:
    return Combination(keys=keys, points=frozenset(points), defaults=defaults or {})


_COLLECTING: list | None = None          # set by collecting(): the missing points seen so far


@contextmanager
def collecting():
    """Record every missing point in this block instead of raising on the first.

        with catalogue.collecting() as missing:
            recipe(spec)                  # runs to completion
        for op, kw in missing: ...        # every point the spec needs

    A recipe validates many ops in a row (gemv K, ln width, the attention
    tuple, the head); raising at the first one means a caller has to re-run the
    recipe once per missing point to discover them. utilities/op-gate.py and
    utilities/build-new-spec.py use this to gate them all in one pass.
    """
    global _COLLECTING
    prev = _COLLECTING
    _COLLECTING = []
    try:
        yield _COLLECTING
    finally:
        _COLLECTING = prev


@dataclass(frozen=True)
class Template:
    name: str
    source: str                          # where the kernel lives (open_kernels/designs/...)
    params: dict[str, Param] = field(default_factory=dict)
    note: str = ""
    combos: tuple[Combination, ...] = ()  # groups checked as a whole, not one key at a time

    def _refuse(self, msg: str, op: str = "", kw: dict | None = None) -> None:
        msg = msg + (f" ({self.note})" if self.note else "")
        if _COLLECTING is not None:
            # A caller enumerating what a spec needs (utilities/op-gate.py): record
            # the point and keep going, so ONE recipe() pass yields every missing
            # point instead of only the first.
            if kw is not None:
                _COLLECTING.append((op or self.name, dict(kw)))
            return
        if os.environ.get("OPEN_KERNELS_UNVALIDATED"):
            # the way a new point gets validated: build it, run its fixture, then add it here
            if msg not in _WARNED:
                _WARNED.add(msg)
                print(f"catalogue: UNVALIDATED point allowed by OPEN_KERNELS_UNVALIDATED: {msg}", file=sys.stderr)
            return
        raise OpRangeError(msg)

    def require(self, **kw) -> None:
        grouped = {k for c in self.combos for k in c.keys}
        for k, v in kw.items():
            if k in grouped:
                continue
            if k not in self.params:
                raise OpRangeError(f"{self.name}: no parameter {k!r} "
                                   f"(has {sorted(set(self.params) | grouped)})")
            p = self.params[k]
            if not p.ok(v):
                self._refuse(f"{self.name}: {k}={v!r} is outside the validated set {p.expected()}",
                             self.name, kw)
        for c in self.combos:
            missing = [k for k in c.keys if k not in kw and k not in c.defaults]
            if missing:
                raise OpRangeError(f"{self.name}: require() is missing {missing} -- "
                                   f"{list(c.keys)} are validated as one combination")
            v = c.value(kw)
            if v not in c.points:
                self._refuse(f"{self.name}: {tuple(c.keys)} = {v} is outside the validated "
                             f"combinations {c.expected()}", self.name, kw)


CATALOGUE: dict[str, Template] = {t.name: t for t in [
    Template("gemv_q4", "designs/gemv_q4/gemv_q4.h",
             {"K": values(1024, 2048, 3072, 3584, 3840, 4096, 2560, 5120, 6144, 8192, 9216, 9728, 10240,
                          10752, 11264, 12288, 14336, 15360, 7168, 11776, 10496, 1536, 8960, 5376, 13824, 11520, 13312, 6912, 4608, 768, 11008),
                                                 # 2048 / 4096: the 27B layers; 2560 / 9728: Qwen3-4B;
                                                 # 14336: Llama 3.1 8B; 10240: Gemma 3 4B; 12288: Qwen3-8B;
                                                 # 6144: Qwen3-1.7B; 1024 / 3072: Qwen3-0.6B;
                                                 # 3072 / 8192: Llama 3.2 3B; 8192: Llama 3.2 1B; 8192: Granite 4.2 3B;
                                                 # 9216: Qwen3.5 4B; 6144: Qwen3.5 2B; 3584: Qwen3.5 0.8B;
                                                 # 10752: Nanbeige4.1-3B (OPEN-FAMILY-LLAMA3, 2026-09-10);
                                                 # 3840 / 15360: Gemma 3 12B;
                                                 # 11264: Qwen2.5-3B (OPEN-ATTN-QKV-BIAS, 2026-09-12);
                                                 # 5120: Qwen3.8-27B (OPEN-FAMILY-QWEN35, 2026-10-01; its
                                                 # FF 17408 runs as K 8192 + 9216, qwen36moe.down_split)
                                                 # 7168 / 11776: Nanbeige4.3-33B (hidden 7168; FF 22016 runs as
                                                 # K 10240 + 11776, the last piece partial), its 8-layer slice
                                                 # and whole model against the fp64 GGUF reference
                                                 # (OPEN-FAMILY-NANBEIGE, 2026-11-07)
              "rs": values(2, 4),                # band row split: standard layout / expert stripes
              "rows_per_core": multiple_of(64),  # one y element per 64-row band
              "per_call": values(2, 1)},         # chunks per w element (10 KB; 5 KB when the table is wide)
             note="a new K needs gemv_q4/make_test.py + compare.py at that K first"),
    Template("gemv_q8", "designs/gemv_q4/gemv_q8.h",
             {"K": values(2048, 4096, 5120, 6144, 8192, 9216),
                                                 # 2048: the 35B's qkv / z / q / k / v / gate;
                                                 # 4096: its out and o projections. Both entered with
                                                 # OPEN-QUANT-Q8's hardware pass (Ornith-1.0-35B-A3B).
                                                 # 5120 / 6144 / 8192 + 9216 (the down split): the all-q8
                                                 # Qwen3.8-27B, Underdog Saluki 27B's 8-layer slice against
                                                 # the fp64 GGUF reference (OPEN-FAMILY-SALUKI, 2026-11-06)
              "rs": values(4),                   # a q8 band is four 16-row half-tiles per k-tile
              "rows_per_core": multiple_of(64),  # one y element per 64-row band, as the q4 GEMV
              "per_call": values(2, 1)},         # half-tiles per w element (same 5120 B element)
             note="a q8 projection streams 16-row half-tiles of the container's chunks; a new K needs "
                  "the OPEN-QUANT-Q8 procedure (the 8-layer slice against the container's own q8 values) "
                  "at that K first"),
    Template("gemv_t2", "designs/gemv_q4/gemv_t2.h",
             {"K": values(5120, 6144, 8192, 9216),   # Ternary Bonsai 2 27B (Qwen3.8-27B's widths;
                                                     # FF 17408 as K 8192 + 9216). Probe 0a measured
                                                     # gate [17408 x 5120] and down [5120 x 8192] at
                                                     # their DMA floor (designs/gemv_t2).
              "rs": values(2),
              "rows_per_core": multiple_of(64),
              "per_call": values(1)},                # one 2176 B chunk per w element (probe 0a: same DMA floor)
             note="2-bit ternary chunks from an exact-q4_1 ternary container (OPEN-QUANT-T2)"),
    Template("gemv_t2n", "designs/gemv_t2n/gemv_t2n.cc",
             {"N": multiple_of(64),                  # whole 64-row bands; the plan splits them over cores
              "K": values(4096, 5120, 17408, 25600)},  # the DFlash 2 drafter's widths (OPEN-DRAFT-DFLASH2):
                                                       # o, every hidden-input matrix and the head, down, fc
             note="eight rows on gemv_t2.h's chunks, K sliced at 8 k-tiles with host tables; a new K "
                  "needs designs/gemv_t2n/make_test.py at that K first"),
    Template("gemv_q4_prep_f32", "designs/gemv_q4/gemv_tab.h",
             {"K": values(512)},                 # the expert hidden h (moe_experts' law)
             note="validated through the whole-layer MoE block only"),
    Template("attn", "designs/attn/attn.h",
             {"rope_theta": any_positive()},
             combos=(combination(
                 # (head_dim, num_heads, num_kv_heads, rotary_dim, qk_norm, attn_gate, qk_norm_post_rope, qkv_bias)
                 (256, 16, 2, 64, True, True, False, False),      # the 27B / 35B MoE (OPEN-FAMILY-QWEN36MOE)
                 (128, 32, 8, 128, True, False, False, False),    # Qwen3-4B and Qwen3-8B (OPEN-FAMILY-QWEN3)
                 (128, 32, 8, 128, False, False, False, False),   # Llama 3.1 8B (OPEN-FAMILY-LLAMA3)
                 (256, 8, 4, 256, True, False, False, False),     # Gemma 3 4B, a 1024-row window (OPEN-FAMILY-GEMMA3)
                 (256, 16, 8, 256, True, False, False, False),    # Gemma 3 12B: 16 heads over 8 kv, RB 1 (OPEN-FAMILY-GEMMA3)
                 (128, 32, 8, 128, True, False, True, False),     # Hy-MT2-7B, qk-norm AFTER RoPE (OPEN-FAMILY-HUNYUAN)
                 (128, 16, 8, 128, True, False, False, False),    # Qwen3-1.7B / 0.6B: a GQA group of 2 (OPEN-FAMILY-QWEN3)
                 (128, 16, 8, 128, False, False, False, False),   # validated by #85 as MiniCPM5-2B, whose checkpoint has 2 kv heads (OPEN-FAMILY-LLAMA3)
                 (128, 16, 2, 128, False, False, False, False),   # MiniCPM5-2B: 42-layer llama3, GQA group 8, 2026-11-10 (OPEN-FAMILY-LLAMA3)
                 (128, 24, 8, 128, False, False, False, False),   # Llama 3.2 3B: GQA group 3, OG_AOUT_ELEMS 3 (OPEN-FAMILY-LLAMA3)
                 (64, 32, 8, 64, False, False, False, False),     # Llama 3.2 1B: head dim 64 (OPEN-FAMILY-LLAMA3)
                 (64, 32, 8, 64, True, False, False, False),      # LFM2-1.2B's six attention layers: the Llama 3.2 1B
                                                                 # shape WITH q/k norms, 2026-09-13 (OPEN-SHORT-CONV-KERNEL)
                 (256, 16, 4, 64, True, True, False, False),      # Qwen3.5 4B: gated, partial RoPE 64 (OPEN-FAMILY-QWEN35)
                 (256, 8, 2, 64, True, True, False, False),       # Qwen3.5 2B / 0.8B: the same, 8 heads over 2 kv (OPEN-FAMILY-QWEN35)
                 (64, 40, 8, 64, False, False, False, False),    # Granite 4.2 3B (OPEN-FAMILY-GRANITE)
                 (128, 20, 4, 128, False, False, False, False),  # Nanbeige4.1-3B: GQA group 5, two q heads per element (OPEN-FAMILY-LLAMA3)
                 (128, 24, 8, 96, False, False, False, False),   # Phi4-mini: 96 of 128 dims rotated, the 16-lane tail (OPEN-FAMILY-PHI3)
                 (256, 24, 4, 64, True, True, False, False),     # Qwen3.8-27B: 24 heads over 4 kv, six cores x 4 (OPEN-FAMILY-QWEN35)
                 (128, 16, 2, 128, False, False, False, True),   # Qwen2.5-3B: a q/k/v bias, and the narrowest
                                                                 # attention element yet at 512 B (OPEN-ATTN-QKV-BIAS)
                 (64, 16, 8, 64, True, False, False, False),     # Qwen3-0.6B: head dim 64, a GQA group of 2 (the attention gate)
                 (128, 40, 8, 128, True, False, False, False),   # Qwen3-14B: 40 heads over 8 kv, five cores of eight (the attention gate)
                 (128, 56, 8, 128, False, False, False, False),  # Nanbeige4.3-33B: 56 heads over 8 kv, seven cores of eight on
                                                                 # the row-4 placement (OPEN-FAMILY-NANBEIGE, 2026-11-07)
                 (64, 24, 8, 64, True, False, False, False),     # lfm2-700m-gguf (the attention gate, designs/attn/probe_dense.py)
                 (128, 12, 2, 128, False, False, False, True),   # qwen2.5-1.5b-instruct-gguf (the attention gate, designs/attn/probe_dense.py)
                 (128, 32, 4, 128, True, False, False, False),   # qwen3-coder-30b-a3b-instruct-gguf (the attention gate, designs/attn/probe_dense.py)
                 keys=("head_dim", "num_heads", "num_kv_heads", "rotary_dim",
                       "qk_norm", "attn_gate", "qk_norm_post_rope", "qkv_bias"),
                 # the MoE and Qwen3.5 recipes predate the post-RoPE and bias knobs and never set them
                 defaults={"qk_norm_post_rope": False, "qkv_bias": False}),
                 # Gemma 4's three knobs, checked as their own group: a V norm, a score scale
                 # replacing 1/sqrt(HD), and a RoPE pair distance other than ROT/2. Every point
                 # above has them off; a Gemma 4 layer is therefore a new point even where its
                 # shape is an old one (its sliding layers are Gemma 3 12B's shape), and enters
                 # here only after OPEN-FAMILY-GEMMA4's hardware pass.
                 combination(
                     (False, 0.0, 0),
                     keys=("v_norm", "attn_scale", "rope_pair"),
                     defaults={"v_norm": False, "attn_scale": 0.0, "rope_pair": 0})),
             note="ATTN_* are compile-time macros, and the geometry is validated as a WHOLE "
                  "tuple: checking head_dim / num_heads / num_kv_heads one at a time let "
                  "(128, 16, 8) -- a GQA group of 2 at head dim 128 -- through silently, "
                  "because each value came from a different model. A new tuple needs a family "
                  "procedure run at exactly that configuration"),
    # Gemma 4 E-series kinds: the 12B's knobs (ATTN_SCALE, ATTN_VNORM, ATTN_ROPE_PAIR) plus ATTN_KV_SHARED and one kv head
    Template("attn_gemma4", "designs/attn/attn.h",
             combos=(combination(
                 # E4B's four kinds, 2026-10-16: the 6- and 30-layer slices and the whole model against the fp64 replica
                 (256, 8, 2, 256, False), (512, 8, 2, 128, False), (256, 8, 2, 256, True), (512, 8, 2, 128, True),
                 # E2B's four at one kv head, the same day: its 6- and 20-layer slices and the whole model
                 (256, 8, 1, 256, False), (512, 8, 1, 128, False), (256, 8, 1, 256, True), (512, 8, 1, 128, True),
                 keys=("head_dim", "num_heads", "num_kv_heads", "rotary_dim", "kv_shared")),),
             note="OPEN-FAMILY-GEMMA4's procedure: the replica slice through these kinds"),
    Template("deltanet", "designs/layer_x/dnx.h",
             {"heads": values(16, 32, 48), "dim": values(128), "key_heads": values(16), "conv_kernel": values(4)},
             note="Qwen3-Next / 3.5 / 3.6 families only; heads/key_heads is the value heads per "
                  "key head (dn_glue.h kGrp) and 16 heads pack the alpha/beta projection padded "
                  "to 32 lanes; 16 entered with OPEN-FAMILY-QWEN35's 2B / 0.8B pass, 48 (64 lanes, "
                  "glue_ab_w.cc) with its 27B pass"),
    Template("short_conv", "designs/short_conv/sc.h",
             {"taps": values(3), "width": values(2048, 1536, 1024)},  # lfm2-700m-gguf (utilities/op-gate.py: the short_conv fixture at this geometry)  # lfm2-350m-gguf (utilities/op-gate.py: the short_conv fixture at this geometry)
             note="LFM2's depthwise causal conv, which REPLACES attention in a layer. (3, 2048) is "
                  "LFM2-1.2B, OPEN-SHORT-CONV-KERNEL's procedure through oflm serve on 2026-09-13; "
                  "the core holds taps - 1 state rows, so another tap count is a design change, "
                  "not a knob"),
    Template("ln", "designs/ln/ln.cc",
             {"width": values(1024, 2048, 2560, 3072, 3840, 4096, 5120, 7168, 1536, 5376)},
             combos=(combination(
                 # (width, groups); 1024 / 2048 take the fused single-core path (N <= 2048),
                 # 2560 / 3072 / 4096 the split-output one, 5120 the streamed residual (ln.py
                 # SPLIT; the layer designs' norm_split). (2560, 2) entered with K2's
                 # GroupRMSNorm(2) -- E3, the physical NPU parity pass on the user's
                 # Krackan 2026-09-27 (x86-emu + compile + hardware, byte-identical to
                 # the emulator). A grouped width has to be WIDE: the fused kernel has a
                 # single reduction (ln.py refuses N <= 2048 with groups).
                 # (4096, 4): K2-Horizon-7B's GroupRMSNorm(4), make_test PASS on the NPU 2026-10-08 (OPEN-FAMILY-K2).
                 (1024, 1), (2048, 1), (2560, 1), (2560, 2), (3072, 1), (3840, 1), (4096, 1), (4096, 4),
                 (5120, 1),
                 # (7168, 1): Nanbeige4.3-33B's quarter-element norm (ln_nrq.cc); make_test PASS on
                 # the NPU and the whole model, 2026-11-07 (OPEN-FAMILY-NANBEIGE).
                 (7168, 1),
                 (1536, 1),  # qwen2.5-1.5b-instruct-i1-gguf (utilities/op-gate.py: the ln fixture at this geometry)
                 (5376, 1),  # gemma-3-27b-it-i1-gguf (utilities/op-gate.py: the ln fixture at this geometry)
                 keys=("width", "groups"),
                 defaults={"groups": 1}),),),
    Template("router", "designs/router/router.h",
             {"experts": values(256), "topk": values(8)}),
    Template("moe", "designs/layer_x/moe_*.cc",
             {"ff": values(512), "experts": values(256), "topk": values(8), "shared_expert": values(True),
              "hidden": values(2048), "n_cores": values(8)}),
    Template("lm_head_q8", "designs/lm_head_q8/lm_head_q8.h",
             {"K": values(1024, 2048, 2560, 3584, 4096, 5120, 7168), "vocab": multiple_of(128)},
             note="K is LMHEAD_K, a compile-time knob of the kernel and of the pool's supertile "
                  "order (pack.py lmhead_q8 reads it as in_dim); 2560 entered with OPEN-FAMILY-QWEN35, "
                  "then 4096 (the 9B) and 1024 (the 0.8B) with the rest of that family, 5120 with "
                  "the 27B, 7168 (one chunk a call) with OPEN-FAMILY-NANBEIGE's whole-model pass, "
                  "3584 (f32 scales) with OPEN-FAMILY-XING's whole-model pass"),
    Template("xg", "designs/xing/xg.py",
             combos=(combination((3584, 768, 576, 6144, 4096, 1024, 5, 9),
                                 keys=("hidden", "q_lora", "kv_a", "q_b", "o_k", "ff", "moe_slots", "dense_slots")),),
             note="Xing's one-image program (OPEN-FAMILY-XING): the three attention GEMVs and the gated expert "
                  "streams. Xing4.0-29B-A4B's point passed the stream fixtures (designs/xing/check_xg.py), the "
                  "1-, 3- and 8-layer cuts and the whole model against the fp64 GGUF reference (2026-11-08)"),
    Template("xmb", "designs/xing_batch/xmb.py",
             combos=(combination((3584, 1024, 8, 64),
                                 keys=("hidden", "ff", "nt", "slots_max")),),
             note="Xing's token-batched experts (OPEN-FAMILY-XING block route): mbl on the Q4_0-native pool, read in "
                  "place from POOL_EXP. Xing4.0-29B-A4B's point passed the stream fixtures "
                  "(designs/xing_batch/check_xmb.py, with every q4_0 GEMM shape of the route), the 1-, 3- and 8-layer "
                  "cuts and the whole model against the fp64 GGUF reference (2026-11-08)"),
    Template("lm_head_q4", "designs/lm_head_q4/lm_head_q4.py",
             {"K": values(1024, 2048, 2560, 3072, 3840, 4096, 5120, 1536, 5376), "vocab": multiple_of(64)},  # qwen3-14b (utilities/op-gate.py: the lm_head_q4 fixture at this geometry)  # qwen2.5-1.5b-instruct-i1-gguf (utilities/op-gate.py: the lm_head_q4 fixture at this geometry)  # gemma-3-27b-it-i1-gguf (utilities/op-gate.py: the lm_head_q4 fixture at this geometry)
             note="the q4 head is the gemv_q4 kernel with lm_head_q8's uneven band split; validated per K"),
    Template("lm_head_t2", "designs/lm_head_t2/lm_head_t2.py",
             {"K": values(5120), "vocab": multiple_of(64)},
             note="a rotated-basis ternary head (Ternary Bonsai 2): gemv_t2.h's tile on unpadded 2176 B "
                  "chunks, wht.h's FWHT in the prep (OPEN-QUANT-T2); validated at the 27B's K"),
]}


# A container that MIXES weight formats puts both GEMV bodies on the same main core
# (OPEN-QUANT-Q8's fold), and that core has LIMITS["program_bytes"] of program memory.
# Whether the pair fits is not derivable -- only aiecc can measure it, and it does not
# print the shortfall -- so this is a validated set like any other: the (family, hidden)
# widths whose mixed core HAS been built. Qwen3.5's 4B (hidden 2560) is the one size that
# overflowed, and it is the only width here whose glue side channel carries two unequal
# halves, so lx.py emits two projection walks instead of one. Both flag levers (-Oz on the
# GEMV translation units, then on the whole core) were spent without recovering it.
# See .claude/plans/q8m-hw-results.md section 2.
MIXED_CORE_FITS = frozenset({
    ("qwen35", 4096),    # Qwen3.8-Distilled-9B-NPU2
    ("qwen35", 2048),    # Qwen3.8-Distilled-2B-NPU2
    ("qwen35", 1024),    # Qwen3.5-0.8B-NPU2
})


# A core's IRON control program -- the loops around the kernel calls -- goes through Peano's
# `opt`, which fully unrolls a loop whose trip count is small enough. Qwen3.5's 4B (hidden 2560)
# has 20-element up | gate bands where the 9B has 32, and those unroll: its `lx` main core
# carries 40 call sites of gemv_q4_gms against the 9B's 8, a control program of 8 208 B against
# 5 568, and comes out 96 B over its 16 KB, so the 4B's kernels stopped building (#145). aiecc
# runs `opt` with fixed flags, so the lever is per loop: the band loops are emitted with LLVM's
# unroll.disable (xcommon.band_range). Like the set above this is measured, not derivable: the
# widths whose band loops are kept rolled. A rolled loop adds one compare-and-branch per call,
# and each call streams a 4 KB weight element; the 9B's 32-element bands have always run rolled.
# Every width not listed compiles exactly as it did.
ROLLED_BANDS = frozenset({
    ("qwen35", 2560),    # Qwen3.8-Distilled-4B-NPU2
})


def rolled_bands(family: str, hidden: int) -> bool:
    """Must this width's band loops stay rolled for its main cores to fit program memory?"""
    return (family, hidden) in ROLLED_BANDS


def mixed_core_fits(family: str, hidden: int) -> bool:
    """Has a main core carrying BOTH weight formats' GEMV bodies been built at this width?
    A recipe that cannot answer yes narrows the container's q8 role back to q4_1 rather
    than handing the user an export that dies 60 s into aiecc (recipes/load.py)."""
    return (family, hidden) in MIXED_CORE_FITS


# Physical limits of one whole-layer design on the XDNA2 array (npu2, 8 columns):
# a generated design must CHECK these; they are not tunables.
LIMITS = {
    "max_buffer_args": 8,        # ERT state 6 above that (opcode-3 runs)
    "n_cols": 8,                 # main cores: one per column
    "shim_fills": 13,            # per design (phase 2 whole-layer plan)
    "shim_drains": 11,
    "program_bytes": 16384,      # per core; only the build can measure it
}


def require(op: str, **kw) -> Template:
    t = CATALOGUE.get(op)
    if t is None:
        raise OpRangeError(f"no template {op!r} in the catalogue (has {sorted(CATALOGUE)})")
    t.require(**kw)
    return t


def check_buffer_args(design: str, args: list[str]) -> None:
    if len(args) > LIMITS["max_buffer_args"]:
        raise OpRangeError(f"{design}: {len(args)} buffer arguments {args}, the runtime allows "
                           f"{LIMITS['max_buffer_args']}")
