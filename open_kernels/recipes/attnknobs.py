"""The fast attention path's knobs -- softmax exponentials batched on the vector unit
(ATTN_VEXP), heads split over cores (ATTN_NHL / ACORES), cached rows blocked per call
(ATTN_RB); OPEN-ATTN-CONTEXT -- shared by the dense recipe (designs/dense/dx.py) and the
MoE / Qwen3.5 one (designs/layer_x/ax.py), which compile the same attn.h.

A family joins by measurement (model/sweep_positions.ps1 and the fp64 replica), not by
declaration: every family NOT in FAST_ATTENTION compiles the attention it compiled
before, byte for byte. ATTN_FAST=1 builds an unlisted family on the path for exactly
that measurement; it is a probe variable, so the build key sees it (recipes/cache.py)
and the probe build cannot be shipped as a real one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .catalogue import OpRangeError
from .spec import ModelSpec

# ATTN_NULL, ATTN_ABL, ATTN_RB, ATTN_FAST and the two layer_x ablations change the COMPILED kernel, and cache.build_key
# hashes sources + spec + quant, which cannot see an environment variable. Two exports
# that differ only in a probe would therefore share a key, and export_qwen36_kernels.py
# skips a build whose key the destination already has -- so a probe build could be
# shipped as a real one, silently. `probe_env()` is what cache.py folds in to stop that;
# it returns {} when nothing is set, so an ordinary build's key is unchanged.
# LX_NULL_DN / LX_NULL_GEMV (designs/layer_x/xcommon.py) are the same kind of knob on the
# main cores: LX_NULL_DN compiles the DeltaNet arithmetic away, LX_NULL_GEMV the q4/q8 GEMV
# tile body, both leaving every stream, fifo and DMA -- and so insts.bin -- byte-identical.
PROBE_VARS = ("ATTN_HI_ONLY", "ATTN_G5_MMUL", "ATTN_T8_MMUL_U", "ATTN_T8_MMUL_FIX2", "ATTN_T8_SPLIT", "ATTN_T8_SPLIT_U1", "ATTN_T8_SPLIT_U2", "ATTN_NULL", "ATTN_ABL", "ATTN_RB", "ATTN_FAST", "LX_NULL_DN", "LX_NULL_GEMV", "DXL_NULL_PREP", "DXL_NULL_LN", "ATTN_TREE8", "ATTN_REPEAT",
              "DX_WRING", "DX_WORDER", "DX_ONECTX", "ATTN_KVSLICE", "ATTN_KVCORES", "ATTN_G4CORES", "ATTN_G5_PVROLL", "ATTN_DXL_KVSLICE", "DXL_WRING", "DXL_WDEPTH", "ATTN_EXPA", "DXL_T8_UNROLL", "DXL_NULL_OUT", "ATTN_INTFP",
              "ATTN_G5_JT", "ATTN_G5_JT_U", "ATTN_T8_UNROLL", "ATTN_KVS_BLOCK_ONLY", "ATTN_QWEN_GQA2")

RB_SUPPORTED = (1, 2, 4, 8)   # attn_stepb.cc has bodies for 2 and 4; 1 is the unblocked path; 8 only on the windowed kernels

# Head dim 256 WITH the output gate -- the ax.py families -- had no row block at all until
# 2026-09-22, because the gate's exponential and reciprocal already sit on the attention
# core and the block kernel would not fit beside them AND the single-row kernel. Retiring
# the single-row kernel entirely (attn.h ATTN_BLOCK_ONLY: every row, including the new
# position's, goes through attn_stepb, and the block masks the padding rows) is what pays
# for it. Like FAST_ATTENTION this list is measurement, not declaration -- the retirement
# changes the softmax's rounding, so a family joins after a greedy-continuation compare.
# The paired dense Qwen3.5 GGUF routes use a separate opt-in in knobs().
BLOCK_ONLY_MEASURED = ("qwen36moe",)

# Measured: granite (2026-09-07, hd 64); qwen3 (2026-09-08, the first hd 128 point --
# 5050 -> 258 ms at position 2048, 300/300 greedy tokens identical to the shipped kernel);
# llama3 (2026-09-08, same shape without the qk norm -- 4024 -> 427 ms at 2048 on a loaded
# box, 54 identical greedy tokens then a 0.008-logit near-tie flip); hunyuan (2026-09-08,
# hd 128 with the norm after RoPE -- 3395 -> 165 ms at 2048, 43 identical tokens then a
# 0.05-logit near-tie flip); gemma3 (2026-09-08, hd 256 at RB 2 -- 512 -> 96 ms at 2048,
# 41 identical tokens then a 0.06-logit near-tie flip); qwen35 (2026-09-08, the ax design:
# 4 cores x 2 heads with the gate at RB 1 -- 176 -> 70 ms at 2048 on the 0.8B, 200/200 greedy
# tokens identical); qwen36moe (2026-09-08, 4 x 4 with the gate at RB 1 on a 16-layer prefix
# of the 35B -- 217 -> 43 ms part0 at 2048, 85 identical greedy tokens; the 8-layer prefix
# 60/60 -- the residual corr spread is the routed experts flipping on near-ties, not the
# attention).
# phi3 (2026-09-10, Phi4-mini: hd 128 with a 96-dim rotation, measured on the fast path
# against its slow-path pass -- see specs OPEN-FAMILY-PHI3).
# lfm2 (2026-09-13, the first HYBRID measured: only six of sixteen layers are attention and
# the ten conv ones were already flat, so the sweep moves 527 -> 35.6 ms at position 2048
# purely on those six; 250/250 greedy tokens identical, corr min 0.9999413).
# k2 (2026-09-28, the generic dense family -- K2 Horizon 3.7B, GQA 32/8 at hd 128; the
# ATTN_FAST probe measured against the shipped slow kernel: the decode context slope
# 1.488 -> 0.0251 ms per position-token (59.2x), 463.7 ms at position 16382, 0.52 CPU
# cores at 8192; France 22+12 greedy tokens token-for-token identical, corr min 0.99985,
# argmax 12/12; the 2L boundary hybrids at 8190/16382 and the 16384 capacity guard
# unchanged -- stage 2.9).
# gemma4 (OPEN-FAMILY-GEMMA4) is here WITHOUT the measurement the others have: its global layers
# (head dim 512, 16 heads) cannot be built on the single-core path at all -- the output
# accumulator alone is 16 x 512 fp32 = 32 KB of the core's 64 -- so there is no slow kernel to
# measure against. Its sliding layers are Gemma 3 12B's shape, measured above.
# gemma4e (2026-10-16) likewise has no slow-path build to compare against: OPEN-FAMILY-GEMMA4's replica slice measured it.
FAST_ATTENTION = ("granite", "qwen3", "llama3", "hunyuan", "gemma3", "qwen35", "qwen36moe", "phi3",
                  "qwen2", "lfm2", "k2", "gemma4", "gemma4e")
# Measured bit-identical (OPEN-ATTN-SCORE-TREE); ATTN_TREE8=0 / 1 forces it off / on for an A/B build.
TREE8_MEASURED = ("granite",)
TREE8_STACK = 0x3000       # the tree spills past the usual 0x1800 stack, and the overrun reads back as NaN


# OPEN-ATTN-BLOCK8: Granite's attention takes 8-row blocks and the fused degree-4 exponential (not bit-identical to the 4-row kernel);
# ATTN_RB=4 / ATTN_EXPA=0 give the old kernel back for an A/B build.
BLOCK8_MEASURED = ("granite",)
# OPEN-ATTN-HI-ONLY: bf16 q and p in decode attention (attn.h ATTN_HI_ONLY=1); ATTN_HI_ONLY=0 gives the hi / lo kernel back.
HI_ONLY_MEASURED = ("granite",)


def hi_only_flags(spec: ModelSpec) -> list[str]:
    return [] if "ATTN_HI_ONLY" in os.environ or spec.family not in HI_ONLY_MEASURED else ["-DATTN_HI_ONLY=1"]


def tree8_flags(unroll: int) -> list[str]:
    # 4 rows unrolled fit dx's attention core, only 1 fits dxl's beside its skip and pack kernels.
    fl = ["-DATTN_TREE8=1", f"-DATTN_T8_UNROLL={unroll}", "-DATTN_EXP32=1", "-DATTN_KVH_MUL=1"]
    return fl + ([] if "ATTN_EXPA" in os.environ else ["-DATTN_EXPA=2"])    # tree8() already limits this to the measured family


def t8_split_flags() -> list[str]:
    """dxl's TREE8 scores in two passes (attn.h ATTN_T8_SPLIT), bit-identical; ATTN_T8_SPLIT=0 gives the one-pass loop back."""
    if "ATTN_T8_SPLIT" in os.environ:    # the probe variables are already on the command line
        return []
    return ["-DATTN_T8_SPLIT=1", "-DATTN_T8_SPLIT_U1=2", "-DATTN_T8_SPLIT_U2=4"]


def tree8(spec: ModelSpec, nhl: int, rb: int, hd: int) -> bool:
    forced = os.environ.get("ATTN_TREE8")
    if forced is not None:
        return forced == "1"
    return spec.family in TREE8_MEASURED and nhl == 8 and rb in (4, 8) and hd == 64


# Measured bit-identical (OPEN-ATTN-KVSLICE): each attention core streams its own kv heads of the window; ATTN_KVSLICE=0 / 1 forces it.
KVSLICE_MEASURED = ("granite",)

# Shapes measured with 4 attention cores a kv head (attn.h ATTN_G5 at 2 heads a core) on top of KVSLICE, by
# (family, heads, kv heads, head dim) so a family's other shapes keep their kernels. MiniCPM5-2B (2026-11-15, O7):
# 256 forced decode steps after 4352- and 16320-token prefixes byte-identical to the shipped 4-core broadcast
# kernel; paired decode 65-70 -> 45-48 ms at 1k, 278-288 -> 146-157 ms at 16k (OPEN-FAMILY-LLAMA3).
KVCORES4_MEASURED = (("llama3", 16, 2, 128),)


# (family, heads, kv heads, head dim) whose KVCORES (ATTN_G5) attention takes the fused degree-4 exponential (attn.h
# ATTN_EXPA=2, Granite's measured G5 default; not bit-identical to vexpN). MiniCPM5-2B, 2026-11-17, 2 alternating rounds:
# decode 38.2 -> 37.8 ms/token at 1k, 84.9 -> 81.0 at 8k; greedy 32 tokens identical at both; decgate vs the CPU
# reference at P=4352 cos 0.999870 / argmax 250/256 / KL 8.2e-5 (shipped: 0.999871 / 250 / 9.4e-5) and at P=16320
# 0.999841 / 243 / 6.0e-4 (shipped: 0.999850 / 244 / 5.5e-4).
EXPA2_MEASURED = (("llama3", 16, 2, 128),)


def g5_expa(spec: ModelSpec) -> int:
    """attn.h ATTN_EXPA for a KVCORES (G5) attention core that is not Granite's: 2 for a measured shape, else 0."""
    return 2 if (spec.family, spec.num_heads, spec.num_kv_heads, spec.head_dim) in EXPA2_MEASURED else 0


# (family, heads, kv heads, head dim) whose KVCORES-4 attention (ATTN_G5, 2 heads a core) runs 8 window rows a block
# with the joint-tree scorer (attn.h ATTN_G5_JT, its row loop unrolled by 4) and the KVSLICE walk's tail and new row
# as masked blocks (ATTN_KVS_BLOCK_ONLY: the single-row kernel is not built; dx attention core 12656 of 16384 B).
# MiniCPM5-2B, 2026-11-17, 3 alternating rounds holding NPU + GPU, every round within 0.1 ms: decode 37.7 -> 35.5
# ms/token at 1k, 80.9 -> 62.9 at 8k; greedy 32 tokens identical at both. Not bit-identical (the masked rows'
# exp(-87) weight, 8-row blocks): decgate vs the CPU reference at P=4352 cos 0.999873 / argmax 251/256 / KL 5.2e-5
# (previous: 0.999870 / 250 / 8.2e-5) and at P=16320 0.999848 / 243 / 6.9e-4 (previous: 0.999841 / 243 / 6.0e-4).
# The joint tree alone at RB 4 is byte-identical to the previous scorer at both prefixes; unroll 2/4 byte-identical
# to unroll 1. (8 rows a block was ~40% slower at 8k only while kv_cores fell back to 2 cores a kv head for RB 8.)
G5_RB8_MEASURED = (("llama3", 16, 2, 128),)
G5_RB8_DEFAULTS = (("ATTN_G5_JT", 1), ("ATTN_G5_JT_U", 4), ("ATTN_KVS_BLOCK_ONLY", 1))


def g5_rb8(spec: ModelSpec) -> bool:
    """A G5_RB8_MEASURED shape on its measured 4-cores-a-kv-head attention (ATTN_KVCORES not forced elsewhere)."""
    return ((spec.family, spec.num_heads, spec.num_kv_heads, spec.head_dim) in G5_RB8_MEASURED
            and os.environ.get("ATTN_KVCORES") in (None, "4") and os.environ.get("ATTN_KVSLICE") in (None, "1"))


def g5_rb8_flags(spec: ModelSpec) -> list[str]:
    """The attn.h flags a g5_rb8 shape's G5 core takes by default; a probe variable set in the environment wins."""
    if not g5_rb8(spec):
        return []
    return [f"-D{k}={v}" for k, v in G5_RB8_DEFAULTS if k not in os.environ]


def _kvcores4_measured(spec: ModelSpec) -> bool:
    return (spec.family, spec.num_heads, spec.num_kv_heads, spec.head_dim) in KVCORES4_MEASURED


def kv_slices(nh: int, kvh: int, acores: int, share: int = 1, h0s: list[int] | None = None) -> tuple[int, list[int]]:
    """(kv heads a window slice, each core's first kv head), attn.h attn_kvb's rule: clamped inside the row, or with
    share > 1 aligned so the cores of `share` kv heads read one stream; h0s are the cores' first heads when unequal."""
    grp = nh // kvh
    h0s = h0s or [c * (nh // acores) for c in range(acores)]
    ends = h0s[1:] + [nh]
    spans = [(h0 // grp, (e - 1) // grp) for h0, e in zip(h0s, ends)]
    if share > 1:
        assert all(a == b for a, b in spans) and kvh % share == 0, "kv_slices: sharing needs one kv head a core"
        return share, [a - a % share for a, _ in spans]
    kvs = max(b - a + 1 for a, b in spans)
    return kvs, [min(a, kvh - kvs) for a, _ in spans]


# Granite: 2 (16 cores); its bigger context reload at each ln / lm switch costs what 1 (8 cores) saves at context 0.
KVCORES_MEASURED: dict[str, int] = {"granite": 2}


def kv_cores(spec: ModelSpec, nh: int, kvh: int, hd: int, rb: int, kvsl: int) -> int:
    """Attention cores per kv head: 0 (the head split of attn_cores), 1, 2 or 4 (attn.h ATTN_G5)."""
    forced = os.environ.get("ATTN_KVCORES")
    # An explicit Llama experiment: the existing G5 implementation also handles
    # four heads. Share each two-KV-head stream between two attention cores.
    # Keep the measured family table and the old KVCORES probe unchanged.
    if (os.environ.get("ATTN_G4CORES") == "1" and spec.family == "llama3"
            and kvsl and nh == 32 and kvh == 8 and hd == 64 and rb == 4):
        return 1
    # Qwen3-0.6B: the measured four-row sliced route keeps two query heads on each core.
    qwen_gqa2 = os.environ.get("ATTN_QWEN_GQA2")
    if (spec.family == "qwen3" and kvsl and (nh, kvh, hd) == (16, 8, 128)
            and ((rb == 4 and qwen_gqa2 is None and forced is None)
                 or (rb in (4, 8) and qwen_gqa2 == "1"))):
        return 1
    n = int(forced) if forced is not None else KVCORES_MEASURED.get(spec.family, 0)
    # 4 cores a kv head: each kv head's query heads split evenly over 4 cores (2 a core at 16 over 2) that read
    # that kv head's window slice. The measured shapes by default, ATTN_KVCORES=4 / 0 forces it on / off.
    if ((forced == "4" or (forced is None and _kvcores4_measured(spec))) and spec.family == "llama3" and kvsl
            and kvh * 4 <= 16 and nh % (4 * kvh) == 0 and nh // (4 * kvh) <= 5 and rb in (2, 4, 8)):
        return 4
    return n if n in (1, 2) and kvsl and kvh == 8 and nh == 5 * kvh and hd == 64 and rb in (4, 8) else 0


def kvslice(spec: ModelSpec, acores: int, rb: int, qkv_bias: bool = False, window: int = 0,
            env: str = "ATTN_KVSLICE", measured: tuple[str, ...] | None = None) -> int:
    """Rows a per-core window element holds (the manifest's `kvslice`); 0 keeps the broadcast (bias: no free column)."""
    forced = os.environ.get(env)
    on = (forced == "1") if forced is not None else (spec.family in (KVSLICE_MEASURED if measured is None else measured)
                                                     or (measured is None and _kvcores4_measured(spec)))
    return rb if on and acores > 1 and rb > 1 and not qkv_bias and not window else 0


# Qwen3.5 4B / 9B (2026-12-07, Linux Strix Halo): per-core windows with the ax attention on 8 cores and the G5
# joint-tree scorer (QWEN35_AX_ACORES8 / QWEN35_AX_G5, designs/layer_x/xlayer.py). 32 greedy tokens identical after
# 300- and 2,100-token block prefills; synthetic 32,512-row decode 213 -> 134 ms (4B). QWEN35_AX_KVSLICE=0 restores it.
QWEN35_AX_KVSLICE_MEASURED = ((2560, 9216, 16, 4, 256), (4096, 12288, 16, 4, 256))


def qwen35_ax_kvslice(spec: ModelSpec, a: AttnKnobs, paired: bool = False) -> int:
    """Rows a per-core window element holds on the dense Qwen3.5 ax stream (designs/layer_x/ax.py), 0 for the broadcast.
    One kv head a core (NH / KVH heads each), the four-row block route; on by default for the measured shapes."""
    shape = (spec.hidden, spec.intermediate, spec.num_heads, spec.num_kv_heads, spec.head_dim)
    forced = os.environ.get("QWEN35_AX_KVSLICE")
    on = forced == "1" if forced is not None else shape in QWEN35_AX_KVSLICE_MEASURED
    if not on or spec.family != "qwen35" or spec.num_experts or paired:
        return 0
    return a.RB if a.RB > 1 and a.ACORES == spec.num_kv_heads and a.NHL == spec.num_heads // spec.num_kv_heads else 0


# The merged dense image (designs/layer_x/dux.py, Ternary Bonsai 2 / 2.5): the window in two half-row slices, kv
# heads [0, KVH / 2) to attention cores 0 .. ACORES / 2 - 1 and the rest to the others, each on its own shim channel.
DUX_KVSLICE_MEASURED: tuple[tuple[int, ...], ...] = ((5120, 17408, 24, 4, 256),)   # Ternary Bonsai 2 / 2.5 27B


def qwen35_dux_kvslice(spec: ModelSpec, a: AttnKnobs, paired: bool = False) -> int:
    """Rows a window element holds on dux.py's two slice streams, 0 for its broadcast window (DUX_KVSLICE=0 / 1 forces)."""
    shape = (spec.hidden, spec.intermediate, spec.num_heads, spec.num_kv_heads, spec.head_dim)
    forced = os.environ.get("DUX_KVSLICE")
    on = forced == "1" if forced is not None else shape in DUX_KVSLICE_MEASURED
    t2 = bool(spec.quant_map) and all(f == "t2" for f in spec.quant_map.values())   # the merged image's spec
    if not on or not t2 or spec.family != "qwen35" or spec.num_experts or paired or a.RB < 2 or a.ACORES % 2:
        return 0
    half, kvs, grp = a.ACORES // 2, spec.num_kv_heads // 2, spec.num_heads // spec.num_kv_heads
    # every core's heads lie in its half's kv heads
    ok = spec.num_kv_heads % 2 == 0 and all((c * a.NHL // grp) // kvs == ((c + 1) * a.NHL - 1) // grp // kvs == c // half
                                            for c in range(a.ACORES))
    return a.RB if ok and a.ACORES * a.NHL == spec.num_heads else 0


# dux.py with 12 attention cores of 2 heads (rows 3 and 5, og in two memtile joins): at 32K the 6-core walk is
# compute-bound per core. DUX_ACORES=6 at export gives the 6 x 4 split back.
DUX_ACORES12_SHAPES: tuple[tuple[int, ...], ...] = ((5120, 17408, 24, 4, 256),)


def dux_acores(spec: ModelSpec, a: AttnKnobs) -> AttnKnobs:
    """The knobs with dux.py's attention core count applied (DUX_ACORES: 6 or 12)."""
    shape = (spec.hidden, spec.intermediate, spec.num_heads, spec.num_kv_heads, spec.head_dim)
    t2 = bool(spec.quant_map) and all(f == "t2" for f in spec.quant_map.values())
    want = int(os.environ.get("DUX_ACORES", "12" if shape in DUX_ACORES12_SHAPES else "0"))
    if want != 12 or not t2 or spec.family != "qwen35" or spec.num_experts or a.ACORES != 6 or a.RB < 2:
        return a
    return replace(a, ACORES=12, NHL=spec.num_heads // 12)


# The L-row pass (designs/dxl) joins by its own measurement: ROWS PASS and Uno identical on its kernels.
DXL_KVSLICE_MEASURED: tuple[str, ...] = ("granite",)


def dxl_kvslice(spec: ModelSpec, acores: int, rb: int, qkv_bias: bool = False, window: int = 0) -> int:
    return kvslice(spec, acores, rb, qkv_bias, window, "ATTN_DXL_KVSLICE", DXL_KVSLICE_MEASURED)


# Both designs put attention core c at Tile(2 + c, 3) and its og drain at Tile(3 + c, 0):
# six columns for the split, whatever the head count.
MAX_ATTN_CORES = 6


@dataclass(frozen=True)
class AttnKnobs:
    VEXP: int; MLS: int                  # batched softmax exponentials; the ml stride
    ACORES: int; NHL: int; RB: int       # attention cores; heads each owns; cached rows per call
    BLOCK: int = 0                       # 1: the single-row kernel is retired (attn.h ATTN_BLOCK_ONLY)


def probe_env() -> dict[str, str]:
    """The probe variables that are actually set, for the build key."""
    return {k: os.environ[k] for k in PROBE_VARS if os.environ.get(k)}


def fast_attention(spec: ModelSpec) -> bool:
    return spec.family in FAST_ATTENTION or os.environ.get("ATTN_FAST") == "1"


def attn_cores(nh: int) -> int:
    """Cores for the split: the largest divisor of the HEAD COUNT that fits the columns.

    It used to be the largest divisor of `og_elems = NH // HPO`, because a core had to
    own whole og elements. That made NHL exactly HPO in every family, and it cost
    Gemma 3 two thirds of the fabric: 8 heads over 4 kv is og_elems 2, so two cores, on
    a split that has room for six. attn.h's kOGH lets a core own fewer heads than an og
    element holds, so the only remaining requirement is that the heads divide evenly.
    """
    return max(d for d in range(1, min(nh, MAX_ATTN_CORES) + 1) if nh % d == 0)


def _probe_rb(default: int, nhl: int) -> int:
    """ATTN_RB, validated. Rejected rather than passed on to fail at compile time."""
    raw = os.environ.get("ATTN_RB")
    if raw is None:
        return default
    try:
        rb = int(raw)
    except ValueError:
        raise OpRangeError(f"ATTN_RB={raw!r} is not an integer (expected one of {RB_SUPPORTED})")
    if rb not in RB_SUPPORTED:
        raise OpRangeError(
            f"ATTN_RB={rb} is not supported: attn_stepb.cc has a body for 2 and 4, and 1 is the "
            f"unblocked path. Anything else compiles to `#error` after a full design build.")
    if rb > 1 and (rb * block_lanes(nhl)) not in (8, 16, 32, 64):
        raise OpRangeError(
            f"ATTN_RB={rb} with {nhl} heads per core gives a {rb * block_lanes(nhl)}-lane score block, and the "
            f"block exponential needs 8, 16 or 32. Legal here: "
            f"{[r for r in RB_SUPPORTED if r == 1 or (r * block_lanes(nhl)) in (8, 16, 32, 64)]}.")
    return rb


def block_lanes(nhl: int) -> int:
    """attn.h's kNL: the block kernel pads a core's head vector to 8 lanes, the narrowest
    fp32 vector, so a core owning 2 or 4 heads still exponentiates 8 lanes per row."""
    return max(nhl, 8)


def knobs(spec: ModelSpec, nh: int, hpo: int) -> AttnKnobs:
    """The knobs for a family with `nh` heads and `hpo` heads per og element.

    attn.h's online softmax spends two sexp() per head per position, and sexp is software
    float on the scalar unit. ATTN_VEXP batches them through the vector unit instead --
    same arithmetic, ~1e-7 either way. Attention then runs on ONE core while ~22 of the
    array's 32 sit idle, and it is still the whole decode step; heads are independent,
    so the work splits cleanly over attn_cores(). Rows per kernel call: one row per call
    reloads q for every head and reloads, rescales and stores the whole output
    accumulator at every position; a block pays those once for RB rows and
    exponentiates the whole block in one vector (RB * NHL lanes), which must be a whole
    vector of 8, 16 or 32."""
    fast = fast_attention(spec)
    vexp = 1 if fast else 0
    acores = attn_cores(nh) if fast else 1
    nhl = nh // acores
    mls = ((nhl + 31) // 32) * 32 if vexp else nhl
    rb = 1
    block = 0
    if vexp:
        # Four rows at head dim 64 / 128; two at 256, where the block kernel's unrolled
        # score and V loops are twice as long per row and four rows overflow the core's
        # 16 KB of program memory (Gemma3-4B, 2026-09-08: "Overflow of program memory");
        # none at 256 with the attention gate (the 35B, Qwen3.5), whose sigmoid puts the
        # exponential and the reciprocal on the same core -- the block kernel does not fit
        # beside them (Qwen3.5-0.8B, 2026-09-08). The vector softmax and the core split are
        # the large part of the gain; the block is the rest.
        # ... and none at 256 with EIGHT heads on a core (Gemma 3 12B: 16 heads over 8 kv
        # gives og elements of 8, so ACORES is 2 and NHL is 8). There the block kernel's
        # working set does not fit L1 at all -- `'aie.tile' op allocated buffers exceeded
        # available memory`, before any program-memory limit is reached. RB 1 builds and
        # costs little: RB 1 -> 2 measured 1.22x of the attention ARITHMETIC on granite,
        # and that arithmetic is ~18% of a decode step.
        # ... and, since 2026-09-22, TWO at 256 with the gate on a family that has been
        # measured on the block-only path (BLOCK_ONLY_MEASURED): there the single-row
        # kernel is not built at all, and that pays for the block kernel: the tightest of
        # the 35B's four attention cores went 14,256 -> 15,248 of 16,384 bytes (a plain
        # ATTN_RB=2 beside the single-row kernel overflowed). `ax0` alone, clean box,
        # alternated pairs: ~0.7 ms at position 1 either way, 1.63 -> 1.50 at 1024 and
        # 4.32 -> 3.75 at 4000 -- the per-row cost fell only ~15 %, so what the block
        # amortises was never most of it (an ATTN_NULL build puts the walk ~80 % arithmetic).
        # 48 identical greedy tokens after 1122 of prompt, then a 0.045-logit near-tie.
        # ... and FOUR there since 2026-09-22 (Track E): the attention core's soft-float
        # (__mulsf3 / __divsf3 for three scalar operations) went to attn.h ATTN_INTFP's
        # integer routines, bit-identical, which is what makes RB 4 fit with room to spare.
        # An unmeasured gated family keeps 1.
        # ... except Ternary Bonsai 2 27B (the all-t2 spec, whose layer kernels are the merged
        # image designs/layer_x/dux.py): FOUR, with the single-row kernel retired there too, as
        # attn.h ATTN_BLOCK_WIN (the window in whole blocks, the new row in a block of its own --
        # the block-only walk reordered for dux.py, whose attention cores take the window before the
        # new row's k and v). Measured against RB 1 on the greedy gates (OPEN-ATTN-CONTEXT).
        gated256 = spec.head_dim >= 256 and spec.attn_gate
        # These Qwen3.5 GGUF decode and verifier images were checked together at four rows.
        qwen35_shape = (spec.hidden, spec.intermediate, nh, spec.num_kv_heads, spec.head_dim)
        qwen35_block = (spec.family == "qwen35"
                        and qwen35_shape in ((2048, 6144, 8, 2, 256),
                                             (2560, 9216, 16, 4, 256),
                                             (4096, 12288, 16, 4, 256))
                        and os.environ.get("QWEN35_GGUF_BLOCK") == "1"
                        and os.environ.get("OPEN_LAYER_ONE_CTX") != "1"
                        and os.environ.get("QWEN35_GGUF_AX_BLOCK4") == "1")
        block_ok = gated256 and (spec.family in BLOCK_ONLY_MEASURED or qwen35_block)
        t2 = bool(spec.quant_map) and all(f == "t2" for f in spec.quant_map.values())
        cap = 4 if (spec.head_dim < 256 or block_ok or (spec.attn_gate and t2)) else (1 if (spec.attn_gate or nhl > 2) else 2)
        rb = max((r for r in (4, 2, 1) if r <= cap and (r * block_lanes(nhl)) in (8, 16, 32)), default=1)
        if spec.family in BLOCK8_MEASURED and rb == 4 and nhl == 8 and spec.head_dim == 64:
            rb = 8
        if rb == 4 and g5_rb8(spec):
            rb = 8
        rb = _probe_rb(rb, nhl)
        # The retirement is the block kernel's OWN cost model, so it follows rb: an
        # ATTN_RB=1 probe on a measured family gets the single-row kernel back.
        block = 1 if (block_ok and rb > 1) else 0
    return AttnKnobs(VEXP=vexp, MLS=mls, ACORES=acores, NHL=nhl, RB=rb, BLOCK=block)
