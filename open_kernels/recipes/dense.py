"""The dense recipe (Qwen3 dense, Llama 3, Gemma 3, HunYuan dense, Granite, Phi-3): ModelSpec -> everything
designs/dense/dx.py, the packers and the driver need for a GQA + gated-FFN
decoder layer.

    ln -> gemv q | k | v -> attention ([q/k RMSNorm,] RoPE, no gate) -> gemv o
       -> [post-attention ln] -> +residual -> ln -> gemv up | gate -> act(gate) * up -> gemv down
       -> [post-FFN ln] -> +residual

The family differences are spec fields: Qwen3 has q/k RMSNorm and eps 1e-6;
Llama 3 has no q/k norms, eps 1e-5 and the llama3 RoPE frequency scaling
(host side: the position table takes the spec's inverse frequencies); Gemma 3
has GeGLU-tanh, the sandwich norms in brackets above, and two layer types --
`dense_local` (a 1024-row sliding window, its own RoPE theta) and `dense`
(global, linearly scaled RoPE) -- served by ONE design: the window is a
per-token patch of the KV fill (attnpos), the tables are two `ptab` globals.
HunYuan dense is Llama 3's shape with q/k RMSNorm applied AFTER RoPE, which is
a family property (`QKNORM_POST_ROPE`), not a spec field, and one static RoPE
theta the spec builder folds the NTK alpha into. Qwen2.5 is Llama 3's shape with
a per-channel bias on q, k and v (`QKV_BIAS_FAMILIES`, attn.h's ATTN_QKV_BIAS):
the three vectors ride in `consts` as bf16 and stream into the attention core
beside the projections they belong to. Phi-3 rotates only the first
`rotary_dim` dims of a head (96 of 128) and scales cos / sin by longrope's attention
factor, which rides on the position table (`programs`: the ptab global's `scale`).

One xclbin, ONE instruction stream per layer (no routing read, so no part
split). Same 8 main cores as the MoE designs (w / x / y streams), the ln
helper core, the attention helper core; the same six buffer arguments
(pool, xres, consts, kv, act, ptab). The lm_head is a q4_1 GEMV
(designs/lm_head_q4), the final norm the ln design at this width.

Element sizes, all derived: x-stream elements are 4 KB (ELEM), the ln core's
elements are HID*2 bytes (ELN: x as two f32 halves, w / xn as one bf16
element), the attention core's elements are one KV row half (E_A = KVH*HD
bf16), so a q element carries KVH/2 heads and an og element KVH heads. For
the 27B these rules give the sizes ax.py uses (4096 / 4096 / 1024).
"""
from __future__ import annotations

import copy

import os
from dataclasses import dataclass, replace

from . import gguf as GGUF
from .catalogue import LIMITS, OpRangeError, check_buffer_args, require
from .qwen36moe import ATTN_LMAX  # Path A: the widest attention GEMM stream (window chunk)
from .qwen36moe import (BAND_ROWS, CHUNK, ELEM, GEMM_T, MB, _op_index, band_bytes, chunk_bytes, core_l1,
                        down_split, gguf_direct, norm_split, q4_bytes, proj_op, q4_chunks, mixed_check, NORM_L1,
                        quant_check, require_gemv, role_bytes, roundup, tab_bytes)
from .spec import DENSE, DENSE_LOCAL, DENSE_LOCAL_SHARED, DENSE_SHARED, ModelSpec
from .dense_precision import projection_spec, q8_projections


def _kv_shared(spec: ModelSpec) -> bool:
    """A Gemma 4 E-series layer kind (recipes/gemma4e.py hands dense one kind at a time) that has no
    K / V of its own and attends over an earlier layer's cache."""
    return bool(spec.layer_types) and set(spec.layer_types) <= {DENSE_SHARED, DENSE_LOCAL_SHARED}


@dataclass(frozen=True)
class DenseLayout:
    # consts: [lnw (ELN)][postln (ELN)][meta: qn bf16 HD @0 | kn @HD*2 (E_A)][sandwich: preffn (ELN)][postffn (ELN)]
    #         [qkv bias, bf16: qb (QW) | kb (KVW) | vb (KVW)]  -- only a family that has one; -1 otherwise
    CD_LNW: int; CD_POSTLN: int; CD_META: int; CD_PREFFN: int; CD_POSTFFN: int
    CD_QB: int; CD_KB: int; CD_VB: int; CD_BYTES: int
    # act: the DDR bounce between stages (T / T2: the sandwich norms' outputs, f32 HID)
    AD_XN: int; AD_Q: int; AD_KVN: int; AD_OG: int; AD_OUT: int; AD_RES: int; AD_XM: int
    AD_H: int; AD_OUT2: int; AD_OUT2B: int; AD_JUNK: int; AD_T: int; AD_T2: int; AD_BYTES: int
    # pool
    POOL_Q: int; POOL_K: int; POOL_V: int; POOL_O: int; POOL_UP: int; POOL_GATE: int; POOL_DOWN: int; POOL_BYTES: int
    # KV / ptab / lm_head
    KV_ROW: int; PTAB_ROW: int; MAX_CTX: int; KV_BYTES: int; PTAB_BYTES: int
    LMHEAD_POOL_BYTES: int; LMHEAD_BANDS: int; LMHEAD_BAND_BYTES: int
    ELN: int; E_A: int

    def constants(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class DenseGeometry:
    N_CORES: int; HID: int; FF: int; NH: int; KVH: int; HD: int; ROT: int; GATE: bool; QKNORM: bool
    QKNORM_POST: bool                                               # the norm weight multiplies after RoPE (HunYuan)
    QKVB: bool                                                      # q/k/v carry a per-channel bias (Qwen2)
    PTAB_ELEMS: int; PTAB_CS_ELEM: int                              # fifo elements per position record; which one holds cos / sin
    EPS: float; ACT: str; SANDWICH: bool; WINDOW: int
    PER_CALL: int; CALL_BYTES: int                                  # chunks per weight element (1 when the table is wide)
    QW: int; KVW: int
    Q_PC: int; KV_PC: int; O_PC: int; UP_PC: int; DOWN_PC: int      # bands per core
    XN_ELEMS: int; XN_BLOCKS: int; OG_ELEMS: int; OG_BLOCKS: int    # x-stream elements / 32-blocks of the activations
    H_ELEMS: int; H_BLOCKS: int; XM_ELEMS: int
    HPE: int; HPO: int                                              # heads per ain element / per og element
    Q_AIN_ELEMS: int; K_AIN_ELEMS: int; OG_AOUT_ELEMS: int
    TAB_BYTES: int; KWIDE: int
    MS_U: int; MS_G: int; MS_FLOATS: int                            # the up / gate band scratch
    VEXP: int; MLS: int                                             # batched softmax exponentials; ml stride
    ACORES: int; NHL: int; RB: int                                  # attention cores; heads each owns; rows per call
    DOWN_SPLIT: tuple = ()                                          # the down GEMV's K pieces; () when the FF fits whole
    NORM_SPLIT: bool = False                                        # the norm helper streams instead of holding five elements
    NORM_Q: bool = False                                            # ... in HID-byte quarter elements (norm_quarter)
    # Gemma 4 (OPEN-FAMILY-GEMMA4); the defaults are every other family, whose flags then
    # stay off the build line (dx.py), so their kernels compile byte for byte as before
    VNORM: int = 0                                                  # attn.h ATTN_VNORM: weightless RMSNorm on V
    SCALE: float = 0.0                                              # attn.h ATTN_SCALE; 0 = 1/sqrt(HD)
    ROPE_PAIR: int = 0                                              # attn.h ATTN_ROPE_PAIR; 0 = ROT/2
    QLOCAL: int = 0                                                 # attn.h ATTN_QLOCAL: a core keeps only its q heads
    AWIDE: int = 0                                                  # dx.py: attention cores on row 4, og joined in memtiles
    KVSLICE: int = 0                                                # dx.py: rows a per-core window element holds; 0 = attnknobs.kvslice
    KVSHARE: int = 1                                                # gx.py KVSLICE: kv heads a window stream carries (attnknobs.kv_slices share)
    KVJOIN: int = 0                                                 # dx.py: k | v split as one 2*KVW projection (kv_join_cores)
    PTAB_CS_OFF: int = 512                                          # where cos / sin sit in the position record
    KV_SHARED: bool = False                                         # E-series: no k / v, attend over another layer's cache
    KVBFP: int = 0                                                  # E-series: the 8-bit global cache (designs/attn/kvbfp.py)
    KVB_SPLIT: int = 0                                              # KVBFP at one kv head: cores split the blocks, not the heads


@dataclass(frozen=True)
class DenseRecipe:
    spec: ModelSpec
    layout: DenseLayout
    geo: DenseGeometry
    max_ctx: int = 4096


# families whose q/k RMSNorm weight multiplies AFTER the rotation (HunYuan's
# query_layernorm(apply_rotary_pos_emb(q))); everyone else norms first.
QKNORM_POST_ROPE = ("hunyuan",)
# families whose block prefill runs its attention as the two NPU products (OPEN-PREFILL-ATTN)
# rather than T single-token dxB dispatches. The engine's host half (block_host.cpp
# attention_prep) does exactly one thing before the products: q/k RMSNorm (or none), then the
# half-split rotation over rotary_dim, with no bias, no output gate and no sliding window -- so a family
# joins only if that is its attention, and by measurement against its dxB route, as
# FAST_ATTENTION does. The manifest says so as attn_block.prep, which the engine refuses to
# guess: a dense attn_block without it is left to the dxB route.
BLOCK_ATTN_QKNORM_ROPE = ("qwen3",)
# the same with no q/k norm: the rotation alone (attn_block.prep "rope")
BLOCK_ATTN_ROPE = ("k2", "llama3")
# families whose block attention is one causal flash-attention dispatch a block (OPEN-PREFILL-ATTN-FA,
# designs/attn_fa: head dim 64, full rotary, no q/k norm, no gate, no window), by measurement
# against their host attention
BLOCK_ATTN_FA = ("granite",)
# single-bf16 Q families (OPEN-PREFILL-ATTN-FA); Granite lost the 64k needle with it. AF_QSPLIT forces either
AF_QHI_FAMILIES: tuple[str, ...] = ()


def af_qsplit(spec: ModelSpec) -> bool:
    e = os.environ.get("AF_QSPLIT")
    return e != "0" if e is not None else spec.family not in AF_QHI_FAMILIES
# OPEN-PREFILL-GEMM8: the 8-bit route's block (designs/dit_gemm streams are built per M)
DIT_T = 1024
# families whose q/k/v projections carry a per-channel bias. Like the post-RoPE norm this
# is a family property, not a spec field: every Qwen2 has it, and spec_hash() covers every
# field, so a field would move every shipped model's hash.
# o_proj and the FFN have none on the families listed here. GPT-OSS breaks both halves of
# that - attention_bias covers its o_proj, and all three expert projections carry one - so
# adding it here is not enough on its own; it needs a fourth consts slot (gptoss-bringup.md).
QKV_BIAS_FAMILIES = ("qwen2",)
DENSE_FAMILIES = ("qwen3", "llama3", "gemma3", "hunyuan", "granite", "phi3", "qwen2", "k2", "gemma4", "gemma4e")


def qkv_bias(spec: ModelSpec) -> bool:
    return spec.family in QKV_BIAS_FAMILIES


def attn_elem(spec: ModelSpec) -> int:
    """The attention core's fifo element: half a KV cache row (KVH * HD bf16). With ONE kv
    head that is too narrow for an fp32 head, so the element is the whole row [K_t | V_t]
    (attn.h's ATTN_KVH 1)."""
    if spec.num_kv_heads == 1:
        return spec.head_dim * 4
    return spec.num_kv_heads * spec.head_dim * 2


def _ptab_cs_off(spec: ModelSpec) -> int:
    """Where [cos | sin] start in the position record: 512, unless that would straddle two
    attention elements -- then the next element boundary (Gemma 4's sliding layers: 1024 B
    elements and 1024 B of cos / sin). Only gemma4e moves it, and never at one kv head, where
    attn.h reads across the two elements; everyone else is checked below."""
    e_a = attn_elem(spec)
    if (spec.family == "gemma4e" and spec.num_kv_heads != 1
            and 512 // e_a != (512 + 4 * spec.rotary_dim - 1) // e_a):
        return roundup(512, e_a)
    return 512


def _ptab_row(spec: ModelSpec) -> int:
    """One position record: [pos i32 @0][nf i32 @4][cos f32[ROT/2] @512][sin @512 + 2*ROT].
    It is streamed to the attention core through the same fifo as q / k / v, so it is at
    least one element wide -- and, where the element is narrower, a whole number of them."""
    if spec.num_kv_heads == 1:
        return roundup(max(1024, 512 + 4 * spec.rotary_dim), attn_elem(spec))
    e_a = attn_elem(spec)
    if spec.family == "gemma4e":
        return max(1024, e_a, roundup(_ptab_cs_off(spec) + 4 * spec.rotary_dim, e_a))
    return max(1024, e_a)


def _ptab_check(spec: ModelSpec, e_a: int) -> None:
    """Every family until Qwen2.5-3B had a record exactly one element wide, so the design
    read cos / sin at a fixed offset into the one element it acquired. At 2 kv heads and
    head dim 128 the element is 512 B and the record 1024, which would have desynchronised
    the whole stream by an element. attn.h's ATTN_PTAB_SPLIT covers the case; these are its
    limits. With one kv head cos / sin may run across the record's two elements, which
    attn.h reads vector by vector."""
    row = _ptab_row(spec)
    if row % e_a:
        raise OpRangeError(f"dense: a {row}-byte position record is not a whole number of "
                           f"{e_a}-byte attention elements")
    if row // e_a > 2:
        raise OpRangeError(f"dense: a {row}-byte position record spans {row // e_a} "
                           f"{e_a}-byte elements; attn.h handles one or two")
    cs = _ptab_cs_off(spec)
    if spec.num_kv_heads != 1 and cs // e_a != (cs + 4 * spec.rotary_dim - 1) // e_a:
        raise OpRangeError(f"dense: cos / sin straddle two {e_a}-byte attention elements "
                           f"(record offsets {cs} to {cs + 4 * spec.rotary_dim})")


def lm_rows(spec: ModelSpec) -> int:
    """lm_head rows: the vocabulary rounded up to a whole 64-row band. Every family
    but HunYuan already publishes a padded vocab_size; HunYuan's 128167 is not one,
    and the head's bands (and the logits buffer) are sized by the rounded count while
    `real_vocab` still bounds the ids."""
    return roundup(spec.vocab, BAND_ROWS)


def cores_for(spec: ModelSpec) -> int:
    """Main cores this spec's widths can be split over, at most LIMITS["n_cols"].

    A GEMV band is BAND_ROWS rows and every width has to divide into whole bands per
    core, so the core count is bounded by the geometry rather than chosen. Gemma 3 12B
    is the case that forced this: hidden 3840 is not a multiple of 64*8, while its
    intermediate (15360), q width (4096) and kv width (2048) all are -- so the model
    was unbuildable at a fixed 8 while 4 serves every one of its widths.

    Fewer cores is measured to be nearly free, which is what makes this a widening and
    not a compromise: on gemma3-4b, 8 cores against 4 is 1.18x at position 0 and
    1.06-1.09x with a context, because the weight stream is DMA-bound and the array is
    one memory client whatever its width (T45 / tasks/0151, established there for the
    encoder GEMM and confirmed here for the decoder GEMV).

    Every spec that divides by 64*8 still gets 8 and rebuilds byte-identical.
    """
    widths = (spec.hidden, spec.intermediate, spec.attn_q_width, spec.attn_kv_width)
    for n in range(LIMITS["n_cols"], 0, -1):
        if all(w % (BAND_ROWS * n) == 0 for w in widths):
            return n
    return 1


# (family, hidden, heads, kv heads, head dim) measured faster on 8 joined-kv cores than on
# cores_for's count, logits byte-identical. MiniCPM5-2B, 2026-11-16, quiet host, alternating:
# decode 44.4 -> 41.1 ms/token at 1k, 91.2 -> 88.3 at 8k, 145.1 -> 140.6 at 16k.
KVJOIN_MEASURED = (("llama3", 2048, 16, 2, 128),)


def kv_join_cores(spec: ModelSpec) -> int:
    """Main cores for the decode layer when k | v are split as one 2*KVW-row projection, or 0.

    cores_for caps a spec at the core count whose 64-row bands divide every width, and a
    narrow kv width (MiniCPM5-2B: 2 kv heads x 128 = 256 rows) caps it at 4 while every other
    width divides by 8. k and v sit next to each other in the pool and in the activation
    buffer, so the 2*KVW rows can be banded as one run: core c streams band c of [k | v]
    (cores 0-3 k, 4-7 v at 256). Every core still runs Q_PC + (one run of) kv bands, so the
    core body is unchanged; only the runtime sequence's offsets differ.

    On for the shapes in KVJOIN_MEASURED; DENSE_KVJOIN=1 / 0 (a probe variable) forces it on
    or off. Plain q4 attn role only: a per-tensor q8 v (tensor_quant) has its own band size
    and symbol."""
    forced = os.environ.get("DENSE_KVJOIN")
    on = forced == "1" if forced is not None else (
        (spec.family, spec.hidden, spec.num_heads, spec.num_kv_heads, spec.head_dim) in KVJOIN_MEASURED)
    if not on or spec.tensor_quant or qkv_bias(spec):
        return 0
    base = cores_for(spec)
    widths = (spec.hidden, spec.intermediate, spec.attn_q_width, 2 * spec.attn_kv_width)
    for n in range(LIMITS["n_cols"], base, -1):
        if all(w % (BAND_ROWS * n) == 0 for w in widths):
            return n
    return 0


# (family, hidden, heads, kv heads, head dim) whose Q8_0 lm_head (lm_head_q8, bf16 scales) measured faster
# on all 8 columns than on cores_for's count. MiniCPM5-2B, 2026-11-16, quiet host, 3 alternating rounds at 1k:
# head 6.6 -> 5.9 ms, decode 25.4 -> 25.9 tok/s, greedy tokens identical. The head's bands split unevenly
# (lm_head_q8.split_bands) and its pool is one contiguous run, so the pool layout does not depend on this.
HEAD8_MEASURED = (("llama3", 2048, 16, 2, 128),)


def head_cores(spec: ModelSpec) -> int:
    """Cores for the Q8_0 GGUF head build: all columns for a measured shape, else cores_for."""
    shape = (spec.family, spec.hidden, spec.num_heads, spec.num_kv_heads, spec.head_dim)
    return LIMITS["n_cols"] if shape in HEAD8_MEASURED else cores_for(spec)


def pool_quant(spec: ModelSpec) -> str:
    """The pool's q4 chunk layout; mixed q8 specs retain the ordinary q4 base layout."""
    return spec.quant if gguf_direct(spec.quant) else "q4_1"


def gguf_q8_head(spec: ModelSpec) -> bool:
    """Opt-in dense head avoiding the ordinary GGUF path's Q4 requantization."""
    return (spec.family in DENSE_FAMILIES and spec.quant == "q4_1_f32"
            and os.environ.get("DENSE_GGUF_HEAD_Q8") == "1")


def head_pool_bytes(spec: ModelSpec, layout: DenseLayout) -> int:
    if gguf_q8_head(spec):
        return roundup(lm_rows(spec) * spec.hidden // 8192 * 8704, MB)
    return layout.LMHEAD_POOL_BYTES


def _check(spec: ModelSpec) -> None:
    n = cores_for(spec)
    if spec.family not in DENSE_FAMILIES:
        raise OpRangeError(f"dense recipe given a {spec.family!r} spec")
    if spec.activation not in ("silu", "gelu_tanh"):
        raise OpRangeError(f"dense: activation {spec.activation!r} (silu | gelu_tanh)")
    if spec.has_local and spec.sliding_window <= 0:
        raise OpRangeError("dense: dense_local layers need a positive sliding_window")
    if gguf_direct(spec.quant):
        pass
    else:
        quant_check(spec, "dense")
    mixed_check(spec, "dense", ("attn", "ffn"))
    if spec.tensor_quant:
        if one_context(spec):
            raise OpRangeError("dense tensor selector: compile-only probe requires DX_ONECTX=0")
        # Only the V0/V1 probe is accepted until the q8 up/gate fold is gated.
        if q8_projections(spec) - {"attn_v", "ffn_down"}:
            raise OpRangeError("dense tensor selector: fit probe supports q8 attn_v / ffn_down only")
        for projection, k, rows in (("attn_v", spec.hidden, spec.attn_kv_width // n),
                                    ("ffn_down", spec.intermediate, spec.hidden // n)):
            require_gemv(projection_spec(spec, projection),
                         "attn" if projection == "attn_v" else "ffn", k, rows, per_call(spec))
    if spec.quant_of("experts") == "q8" or spec.quant_of("shared") == "q8" or spec.quant_of("linear") == "q8":
        raise OpRangeError("dense: this family has only the 'attn' and 'ffn' roles")
    if not spec.has_dense or spec.has_linear or spec.has_full or spec.intermediate == 0:
        raise OpRangeError("dense: every layer must be a dense layer with an FFN")
    if spec.attn_gate:
        raise OpRangeError("dense: the attention gate is a MoE-family feature; dx.py has no gate elements")
    for what, v in (("hidden", spec.hidden), ("intermediate", spec.intermediate), ("q width", spec.attn_q_width),
                    ("kv width", spec.attn_kv_width)):
        if v % (BAND_ROWS * n):
            raise OpRangeError(f"dense: {what} {v} is not a multiple of {BAND_ROWS * n} (64-row bands over {n} cores)")
    if spec.hidden % 256 or spec.intermediate % 256:
        raise OpRangeError("dense: hidden and intermediate must be multiples of 256 (one q4 k-tile)")
    if spec.num_kv_heads % 2 and spec.num_kv_heads != 1:
        raise OpRangeError("dense: an odd kv-head count above one does not split into ain elements")
    require("ln", width=spec.hidden, groups=spec.norm_groups)
    if spec.family == "gemma4e":
        require("attn_gemma4", head_dim=spec.head_dim, num_heads=spec.num_heads, num_kv_heads=spec.num_kv_heads,
                rotary_dim=spec.rotary_dim, kv_shared=_kv_shared(spec))
    else:
        require("attn", head_dim=spec.head_dim, num_heads=spec.num_heads, num_kv_heads=spec.num_kv_heads,
                rotary_dim=spec.rotary_dim, rope_theta=spec.rope_theta, qk_norm=spec.qk_norm, attn_gate=spec.attn_gate,
                qk_norm_post_rope=spec.qk_norm and spec.family in QKNORM_POST_ROPE, qkv_bias=qkv_bias(spec))
    pc = per_call(spec)
    require_gemv(spec, "attn", spec.hidden, spec.attn_q_width // n, pc)
    require_gemv(spec, "attn", spec.attn_q_width, spec.hidden // n, pc)
    require_gemv(spec, "ffn", spec.hidden, spec.intermediate // n, pc)
    # The down GEMV reduces over FF: with the split (down_split) it runs as one GEMV per
    # K piece, and each piece is the width the core actually runs -- not the whole FF.
    for k in _ffn_split(spec) or (spec.intermediate,):
        require_gemv(spec, "ffn", k, spec.hidden // n, pc)
    head = "lm_head_q8" if gguf_q41_view(spec) or gguf_q8_head(spec) else "lm_head_q4"
    require(head, K=spec.hidden, vocab=lm_rows(spec))


L1_BUDGET = 60 * 1024      # a main core's 64 KB data memory less IRON's own bookkeeping
STACK = 0x1800


def _ffn_split(spec: ModelSpec) -> tuple[int, ...]:
    """The down GEMV's K pieces for this spec (empty when the FF's table fits whole).

    The chunk size and the stack are the build's own -- the f32-scale build's chunk
    is 6 KB, not 5 -- so the decision and the L1 budget it is measured against agree.

    DENSE_DOWN_SPLIT forces the pieces (a probe: it lets the split be compared against
    the whole path on a model that is already tested end to end).
    """
    forced = os.environ.get("DENSE_DOWN_SPLIT")
    if forced:
        pieces = tuple(int(x) for x in forced.replace("+", ",").split(",") if x.strip())
        if len(pieces) != 2 or sum(pieces) != spec.intermediate:
            raise OpRangeError(f"dense: DENSE_DOWN_SPLIT={forced!r} must be two widths that sum "
                               f"to the FF ({spec.intermediate})")
        return pieces
    ch = chunk_bytes(pool_quant(spec))
    stack = 0x1400 if pool_quant(spec) == "q4_1_f32" else STACK
    return down_split(spec, ch, stack, partial=True)


def per_call(spec: ModelSpec) -> int:
    """Chunks per weight element: 2 (10 KB, as the MoE designs) unless the widest activation table
    leaves no room for two of them beside the x elements -- then 1 (Llama 3 8B: K = 14336 -> 32 KB).

    The widest table is the widest activation the main cores prepare: with the down GEMV
    split (down_split) that is the widest PIECE of the FF, not the FF itself -- which is
    what lets a family with an FF of 17408 (Qwen3-14B) build on a core whose L1 holds 60 KB.
    `extra["per_call"]` caps it (Gemma 4 E2B, whose kinds share one export's generated TUs).
    """
    wide = max(spec.hidden, spec.attn_q_width, *(_ffn_split(spec) or (spec.intermediate,)))
    ch = chunk_bytes(pool_quant(spec))
    # Gemma 3 12B's f32-scale twin is 768 B over physical tile memory with
    # the ordinary 6 KiB stack. The generated main-core body fits the 5 KiB
    # stack used by dx.py for f32 builds, retaining the 4 KiB safety margin.
    stack = 0x1400 if pool_quant(spec) == "q4_1_f32" else STACK
    for pc in (2, 1):
        if core_l1(tab_bytes(wide), 2 * BAND_ROWS, 0, pc, chunk=ch, stack=stack) <= L1_BUDGET:
            cap = (spec.extra or {}).get("per_call")
            return min(pc, int(cap)) if cap else pc
    raise OpRangeError(f"dense: a {wide}-wide activation table does not leave room for the streams in a core's L1")


# ---- the fast attention path's knobs live in recipes/attnknobs.py (shared with the
# MoE / Qwen3.5 recipe, which compiles the same attn.h); re-exported here because the
# dense recipe is where they were first exposed and where cache.py and the tests look.
from .attnknobs import (PROBE_VARS, RB_SUPPORTED, FAST_ATTENTION, MAX_ATTN_CORES,  # noqa: E402,F401
                        fast_attention, attn_cores, knobs as attn_knobs, kvslice as attn_kvslice,
                        dxl_kvslice)

# OPEN-DECODE-STREAM: families measured on dx's memtile weight ring and early weight issue (bit-identical).
STREAM_MEASURED: tuple[str, ...] = ("granite",)
# ... and single shapes (family, hidden, heads, kv heads, head dim) of other families. MiniCPM5-2B,
# 2026-11-16, ring 16 + early issue against none, alternating, logits byte-identical: decode 41.1 ->
# 38.8 ms/token at 1k (5 of 6 pairs; layers 34.2 -> 32.0 ms), 87.9 -> 85.6 at 8k. A GEMV_NULL build
# of the ringless layer ran at the same 34.2 ms: the layer is stream-bound, not arithmetic-bound.
STREAM_MEASURED_SHAPES: tuple[tuple, ...] = (("llama3", 2048, 16, 2, 128),)
WRING_DEPTH = 16


def stream_knobs(spec: ModelSpec) -> tuple[int, bool]:
    """(memtile ring depth in weight elements, 0 = shim straight to the core; early weight issue)."""
    shape = (spec.family, spec.hidden, spec.num_heads, spec.num_kv_heads, spec.head_dim)
    on = ((spec.family in STREAM_MEASURED or shape in STREAM_MEASURED_SHAPES)
          and not spec.sandwich_norms and spec.quant == "q4_1")
    ring = int(os.environ.get("DX_WRING", WRING_DEPTH if on else 0))
    # A sandwich family (Gemma 3 / 4) gets the early issue only when DX_WORDER=1 forces it, for
    # an A/B build: its two extra norm round trips sit between o and up | gate, where no weight
    # await depends on them (o needs xn, up | gate band 0 needs xm). Measured on Gemma 4 12B's
    # compact pools with DX_WRING=16 (2026-10-30, OPEN-FAMILY-GEMMA4): the same bits and no gain,
    # since its layers stream at the rate a GEMV_NULL build does.
    order = os.environ.get("DX_WORDER", "1" if on else "0") == "1"
    return ring, order


# OPEN-DECODE-ONE-CONTEXT-DENSE: families whose final norm + head run as dx's second stream (bit-identical tail).
ONE_CTX_MEASURED: tuple[str, ...] = ("granite",)


def one_context(spec: ModelSpec) -> bool:
    forced = os.environ.get("DX_ONECTX")
    on = forced == "1" if forced is not None else spec.family in ONE_CTX_MEASURED
    return on and spec.quant == "q4_1" and not spec.sandwich_norms and not qkv_bias(spec)

from .attnknobs import probe_env as attn_knobs_probe_env

# The dense recipe's own probe variables. They change the COMPILED kernel, so they
# belong in the build key (recipes/cache.py reads probe_env() off the family module):
#   DENSE_DOWN_SPLIT  "4096+5632" -- force the down GEMV's K pieces on a width whose
#                    FF fits whole, so the split can be compared against the whole path
#                    on a model that is already tested end to end.
#   DENSE_NORM_SPLIT  "1" -- force the streaming norm helper (the same, for the norm).
DENSE_PROBE_VARS = ("DENSE_DOWN_SPLIT", "DENSE_NORM_SPLIT", "DENSE_GGUF_GEMM", "DENSE_GGUF_HEAD_Q8", "DENSE_GGUF_COMPACT", "DENSE_GGUF_BFP16", "DENSE_AG_SHL", "DENSE_GGUF_LAYER", "DENSE_FLASH_PREFILL", "AF_LMAX", "AF_LONG_STREAM", "DENSE_KVJOIN", "DX_KW_DEPTH", "DENSE_BFP16_DEFAULT", "DENSE_BFP16_QKV")
DENSE_PROBE_VARS += ("DENSE_QWEN_FLASH_PREFILL", "DENSE_QWEN_FLASH_LONG")
DENSE_PROBE_VARS += ("DENSE_QWEN_LOOKUP",)


def probe_env() -> dict[str, str]:
    """The probe variables that are set, for the build key: the attention ones and the
    dense ones. A probe build must not share a key with a real one -- that is how a probe
    would ship as if it were a model."""
    env = dict(attn_knobs_probe_env())
    for k in DENSE_PROBE_VARS:
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def geometry(spec: ModelSpec) -> DenseGeometry:
    n = cores_for(spec)
    kvj = kv_join_cores(spec)
    n = kvj or n
    hid, ff, nh, kvh, hd = spec.hidden, spec.intermediate, spec.num_heads, spec.num_kv_heads, spec.head_dim
    qw, kvw = nh * hd, kvh * hd
    e_a = attn_elem(spec)
    _ptab_check(spec, e_a)
    hpe = e_a // (hd * 4)                     # q/k/v heads (f32) per ain element = KVH/2
    hpo = e_a // (hd * 2)                     # og heads (bf16) per aout element = KVH
    split = _ffn_split(spec)                  # the down GEMV's K pieces; () when the FF fits whole
    wide = max(hid, qw, *(split or (ff,)))
    pc = per_call(spec)
    ch = chunk_bytes(pool_quant(spec))
    # The fast attention path (recipes/attnknobs.py): only for the families measured on
    # it; every other family's artifacts stay byte-identical until it has been.
    A = attn_knobs(spec, nh, hpo)
    vexp, acores, nhl, mls, rb = A.VEXP, A.ACORES, A.NHL, A.MLS, A.RB
    aw = wide_attention(nh, hpe, hpo, A)
    if aw:
        acores, nhl, mls, rb = aw.ACORES, aw.NHL, aw.MLS, aw.RB
    return DenseGeometry(
        N_CORES=n, HID=hid, FF=ff, NH=nh, KVH=kvh, HD=hd, ROT=spec.rotary_dim, GATE=spec.attn_gate,
        QKNORM=spec.qk_norm, QKNORM_POST=spec.qk_norm and spec.family in QKNORM_POST_ROPE,
        QKVB=qkv_bias(spec),
        # one kv head: cos / sin end in the record's second element, which dx.py hands attn_meta
        PTAB_ELEMS=_ptab_row(spec) // e_a, PTAB_CS_ELEM=1 if kvh == 1 else _ptab_cs_off(spec) // e_a,
        EPS=spec.norm_eps, ACT=spec.activation, SANDWICH=spec.sandwich_norms,
        WINDOW=spec.sliding_window if spec.has_local else 0, PER_CALL=pc, CALL_BYTES=pc * ch,
        QW=qw, KVW=kvw,
        Q_PC=qw // BAND_ROWS // n, KV_PC=0 if kvj else kvw // BAND_ROWS // n, O_PC=hid // BAND_ROWS // n,
        UP_PC=ff // BAND_ROWS // n, DOWN_PC=hid // BAND_ROWS // n,
        XN_ELEMS=roundup(hid * 2, ELEM) // ELEM, XN_BLOCKS=hid // 32,
        OG_ELEMS=roundup(qw * 2, ELEM) // ELEM, OG_BLOCKS=qw // 32,
        H_ELEMS=roundup(ff * 4, ELEM) // ELEM, H_BLOCKS=ff // 32,
        XM_ELEMS=roundup(hid * 2, ELEM) // ELEM,
        HPE=hpe, HPO=hpo, Q_AIN_ELEMS=nh // hpe, K_AIN_ELEMS=kvh // hpe, OG_AOUT_ELEMS=nh // hpo,
        TAB_BYTES=tab_bytes(wide), KWIDE=wide,
        MS_U=0, MS_G=BAND_ROWS, MS_FLOATS=2 * BAND_ROWS,
        VEXP=vexp, MLS=mls, ACORES=acores, NHL=nhl, RB=rb,
        DOWN_SPLIT=split,
        NORM_SPLIT=os.environ.get("DENSE_NORM_SPLIT") == "1" or norm_split(spec),
        NORM_Q=norm_quarter(spec),
        **({"AWIDE": 1, "QLOCAL": 1} if aw else {}),
        **({"KVJOIN": 1} if kvj else {}),
        PTAB_CS_OFF=_ptab_cs_off(spec), KV_SHARED=_kv_shared(spec),
    )


def wide_attention(nh: int, hpe: int, hpo: int, A):
    """The attention split for a head count the default one cannot serve, or None.

    `attn_cores` takes the largest head-count divisor up to MAX_ATTN_CORES (dx.py's Tile(2 + c, 3)
    row has six free columns). A core then has to emit whole og elements of min(NHL, HPO) heads.
    Nanbeige4.3-33B is where that fails: 56 heads over 8 kv heads put 14 heads on each of 4 cores,
    and 14 is not a whole number of 8-head og elements. The fix is the Gemma 4 placement dx.py
    already has (AWIDE: the attention cores on row 4, their og joined in memtiles) at the smallest
    core count past six that divides the heads into whole og elements, with each core keeping only
    its own q heads (ATTN_QLOCAL: 8 heads of q instead of 56, 4 KB instead of 28 KB of L1 at head
    dim 128), which needs a core's heads to be whole q elements. Every geometry whose default split
    works returns None, so its kernels compile exactly as before."""
    if not A.VEXP or A.NHL % min(A.NHL, hpo) == 0:
        return None
    for cores in range(MAX_ATTN_CORES + 1, LIMITS["n_cols"] + 1):
        if nh % cores:
            continue
        nhl = nh // cores
        if nhl % min(nhl, hpo) or nhl % hpe:
            continue
        lanes = max(nhl, 8)                                  # attnknobs.block_lanes
        rb = max((r for r in (4, 2, 1) if (r * lanes) in (8, 16, 32)), default=1)
        rb = int(os.environ.get("ATTN_RB", rb))              # the probe, as attnknobs._probe_rb
        return replace(A, ACORES=cores, NHL=nhl, MLS=((nhl + 31) // 32) * 32, RB=rb)
    raise OpRangeError(f"dense: {nh} heads split over no core count up to {LIMITS['n_cols']} into whole "
                       f"{hpo}-head og elements and {hpe}-head q elements")


def norm_quarter(spec: ModelSpec) -> bool:
    """True when even the split norm helper does not fit its core. The 2026-10-26 compile probe at
    Nanbeige4.3's 7168 found four HID * 2-byte input buffers (the depth-3 fifo's three-element
    acquire) and one output buffer beside the 0x1800 stack: 5 x 14336 + 6144 B, over the 64 KB.
    The quarter form streams HID-byte elements -- the residual a quarter at a time, the norm
    weights and the output by halves -- and holds at most five inputs and one output
    (designs/ln/ln_nrq.cc). Every width the split form serves (the 27B's 5120: 57 344 B by the
    same count) keeps it."""
    return norm_split(spec) and 5 * spec.hidden * 2 + STACK > NORM_L1


def attn_flags(G: DenseGeometry, probe_env=()) -> list[str]:
    """The compile-time macros attn.h is built with for this geometry.

    One list, two callers: the layer design (designs/dense/dx.py) and the attention
    gate (designs/attn/probe_dense.py) that validates a geometry without a model.
    The gate has to build the SHIPPED kernel's configuration, so the flags live
    here rather than in the design that happens to use them today -- a second copy
    would drift, and a drifted gate validates a kernel nobody ships.

    `probe_env` are the probe overrides (ATTN_NULL / ATTN_ABL / ...): they change
    the compiled kernel, so they belong in the build key, not in a default.
    """
    flags = [f"-DATTN_NH={G.NH}", f"-DATTN_KVH={G.KVH}", f"-DATTN_HD={G.HD}", f"-DATTN_ROT={G.ROT}", "-DATTN_GATE=0",
             f"-DATTN_QKNORM={1 if G.QKNORM else 0}", f"-DATTN_QKNORM_POST={1 if G.QKNORM_POST else 0}",
             f"-DATTN_EPS={G.EPS:g}f", f"-DATTN_VEXP={G.VEXP}", f"-DATTN_NHL={G.NHL}"]
    if G.RB > 1:                                           # attn.h defaults it to 1; adding the flag
        flags.append(f"-DATTN_RB={G.RB}")                 # would change every other family's build line
    if G.QKVB:                                            # same: only a family that has a bias sees the flag
        flags.append("-DATTN_QKV_BIAS=1")
    if G.VNORM:                                           # Gemma 4 (OPEN-FAMILY-GEMMA4); like the two above,
        flags.append("-DATTN_VNORM=1")                    # only a family that has them sees these flags
    if G.SCALE:
        flags.append(f"-DATTN_SCALE={G.SCALE!r}f")
    if G.ROPE_PAIR:
        flags.append(f"-DATTN_ROPE_PAIR={G.ROPE_PAIR}")
    if G.QLOCAL:
        flags.append("-DATTN_QLOCAL=1")
    if G.PTAB_ELEMS > 1:                                 # the position record spans two elements
        flags.append("-DATTN_PTAB_SPLIT=1")
    for k, v in probe_env:
        if k not in ("ATTN_RB", "ATTN_FAST"):             # RB is in the flags above via G.RB; FAST picks G itself.
            flags.append(f"-D{k}={v}")                    # In the build key -- recipes/cache.py.
    return flags


def layout(spec: ModelSpec, max_ctx: int = 4096) -> DenseLayout:
    n = cores_for(spec)
    hid, ff = spec.hidden, spec.intermediate
    G = geometry(spec)
    eln, e_a = hid * 2, attn_elem(spec)
    if 2 * G.HD * 2 > e_a or _ptab_cs_off(spec) + 4 * spec.rotary_dim > _ptab_row(spec):
        raise OpRangeError("dense: qn | kn or the RoPE record do not fit the attention element")
    _ptab_check(spec, e_a)
    # consts
    c = {"lnw": 0, "postln": eln, "meta": 2 * eln, "preffn": 2 * eln + e_a, "postffn": 3 * eln + e_a}
    off = (4 * eln + e_a) if spec.sandwich_norms else (2 * eln + e_a)
    # The bias vectors stream into the attention core beside the projections they belong to,
    # one bias element per q / k / v element. A projection element carries KVH/2 heads as
    # f32 (E_A bytes); the same heads of a bf16 bias are E_A/2, so the two streams run in
    # lockstep for any geometry: QW*2 / (E_A/2) = 2*NH/KVH = Q_AIN_ELEMS, KVW*2 / (E_A/2) = 2.
    if qkv_bias(spec):
        c["qb"], c["kb"], c["vb"] = off, off + G.QW * 2, off + (G.QW + G.KVW) * 2
        off += (G.QW + 2 * G.KVW) * 2
    else:
        c["qb"] = c["kb"] = c["vb"] = -1
    cd_bytes = roundup(off, ELEM)
    # act
    a: dict[str, int] = {}
    off = 0
    for name, size in (("xn", G.XN_ELEMS * ELEM), ("q", G.QW * 4), ("kvn", 2 * G.KVW * 4), ("og", G.QW * 2),
                       ("out", hid * 4), ("res", hid * 4), ("xm", G.XM_ELEMS * ELEM), ("h", G.H_ELEMS * ELEM),
                       ("out2", hid * 4), ("out2b", hid * 4 if G.DOWN_SPLIT else 0),
                       ("junk", eln), ("t", hid * 4), ("t2", hid * 4)):
        a[name] = off
        off += size
    ad_bytes = roundup(off, ELEM)
    # pool
    p: dict[str, int] = {}
    off = 0
    kvp = 0 if G.KV_SHARED else G.KVW        # a KV-shared layer has no k / v projection
    for name, role, rows, cols in (("q", "attn", G.QW, hid), ("k", "attn", kvp, hid),
                                   ("v", "attn", kvp, hid), ("o", "attn", hid, G.QW),
                                   ("up", "ffn", ff, hid), ("gate", "ffn", ff, hid),
                                   ("down", "ffn", hid, ff)):
        p[name] = off
        projection = {"o": "attn_output"}.get(name, ("attn_" if role == "attn" else "ffn_") + name)
        off += role_bytes(projection_spec(spec, projection), role, rows, cols)
    pool_bytes = roundup(off, MB)
    kv_row = 4 * G.KVW                        # [K_t | V_t] bf16
    ptab_row = _ptab_row(spec)
    band = band_bytes(hid, pool_quant(spec))
    bands = lm_rows(spec) // BAND_ROWS
    return DenseLayout(
        CD_LNW=c["lnw"], CD_POSTLN=c["postln"], CD_META=c["meta"], CD_PREFFN=c["preffn"], CD_POSTFFN=c["postffn"],
        CD_QB=c["qb"], CD_KB=c["kb"], CD_VB=c["vb"], CD_BYTES=cd_bytes,
        AD_XN=a["xn"], AD_Q=a["q"], AD_KVN=a["kvn"], AD_OG=a["og"], AD_OUT=a["out"], AD_RES=a["res"], AD_XM=a["xm"],
        AD_H=a["h"], AD_OUT2=a["out2"], AD_OUT2B=a["out2b"], AD_JUNK=a["junk"], AD_T=a["t"], AD_T2=a["t2"],
        AD_BYTES=ad_bytes,
        POOL_Q=p["q"], POOL_K=p["k"], POOL_V=p["v"], POOL_O=p["o"], POOL_UP=p["up"], POOL_GATE=p["gate"],
        POOL_DOWN=p["down"], POOL_BYTES=pool_bytes,
        KV_ROW=kv_row, PTAB_ROW=ptab_row, MAX_CTX=max_ctx, KV_BYTES=max_ctx * kv_row, PTAB_BYTES=max_ctx * ptab_row,
        LMHEAD_POOL_BYTES=roundup(roundup(bands, n) * band, MB), LMHEAD_BANDS=bands, LMHEAD_BAND_BYTES=band,
        ELN=eln, E_A=e_a,
    )


def qkv_segments(G: DenseGeometry, L: DenseLayout, c: int, bb: int) -> list[tuple[int, int, int, int]]:
    """Main core c's q|k|v bands as (pool offset, bytes, act offset, bytes) runs in stream order; `bb` is
    one K = hidden band's bytes. Every kv width splits evenly over the cores, except Gemma 4 E2B's sliding
    kinds in gx.py: 4 kv bands over 8 cores, so cores 0-3 take one k band each and cores 4-7 one v band."""
    yb = BAND_ROWS * 4
    segs = [(L.POOL_Q + c * G.Q_PC * bb, G.Q_PC * bb, L.AD_Q + c * G.Q_PC * yb, G.Q_PC * yb)]
    if G.KV_SHARED:
        return segs
    nkv = G.KVW // BAND_ROWS
    if nkv % G.N_CORES == 0:
        return segs + [(L.POOL_K + c * G.KV_PC * bb, G.KV_PC * bb, L.AD_KVN + c * G.KV_PC * yb, G.KV_PC * yb),
                       (L.POOL_V + c * G.KV_PC * bb, G.KV_PC * bb, L.AD_KVN + G.KVW * 4 + c * G.KV_PC * yb, G.KV_PC * yb)]
    if 2 * nkv != G.N_CORES:
        raise OpRangeError(f"dense: {nkv} kv bands do not split over {G.N_CORES} cores")
    pool, ad = (L.POOL_K, L.AD_KVN) if c < nkv else (L.POOL_V, L.AD_KVN + G.KVW * 4)
    b = c % nkv
    return segs + [(pool + b * bb, bb, ad + b * yb, yb)]


def recipe(spec: ModelSpec, max_ctx: int = 4096) -> DenseRecipe:
    _check(spec)
    return DenseRecipe(spec=spec, layout=layout(spec, max_ctx), geo=geometry(spec), max_ctx=max_ctx)


def pack_plan(spec: ModelSpec) -> dict:
    if spec.tensor_quant:
        raise OpRangeError("tensor_quant is compile-only: GGUF packing and variant dispatch await S1/S2")
    L, G = layout(spec), geometry(spec)
    hid, ff = spec.hidden, spec.intermediate
    pre = "model.layers.{l}."
    kv = [] if G.KV_SHARED else [         # a KV-shared layer has no k / v projection and no k norm
        proj_op(spec, "attn", pre + "self_attn.k_proj.weight", L.POOL_K, G.KVW, hid, hid),
        proj_op(spec, "attn", pre + "self_attn.v_proj.weight", L.POOL_V, G.KVW, hid, hid),
    ]
    kn = [] if G.KV_SHARED else [
        {"op": "put", "tensor": pre + "self_attn.k_norm.weight", "dst": L.CD_META + G.HD * 2, "cap": G.HD * 2},
    ]
    one = {
            "pool": [
                proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_Q, G.QW, hid, hid),
            ] + kv + [
                proj_op(spec, "attn", pre + "self_attn.o_proj.weight", L.POOL_O, hid, G.QW, G.QW),
                proj_op(spec, "ffn", pre + "mlp.up_proj.weight", L.POOL_UP, ff, hid, hid),
                proj_op(spec, "ffn", pre + "mlp.gate_proj.weight", L.POOL_GATE, ff, hid, hid),
                proj_op(spec, "ffn", pre + "mlp.down_proj.weight", L.POOL_DOWN, hid, ff, ff),
            ],
            "consts": [
                {"op": "put", "tensor": pre + "input_layernorm.weight", "dst": L.CD_LNW, "cap": L.ELN},
                {"op": "put", "tensor": pre + "post_attention_layernorm.weight", "dst": L.CD_POSTLN, "cap": L.ELN},
            ] + ([
                {"op": "put", "tensor": pre + "self_attn.q_norm.weight", "dst": L.CD_META, "cap": G.HD * 2},
            ] + kn if spec.qk_norm else []) + ([
                {"op": "put", "tensor": pre + "self_attn.q_proj.bias", "dst": L.CD_QB, "cap": G.QW * 2},
                {"op": "put", "tensor": pre + "self_attn.k_proj.bias", "dst": L.CD_KB, "cap": G.KVW * 2},
                {"op": "put", "tensor": pre + "self_attn.v_proj.bias", "dst": L.CD_VB, "cap": G.KVW * 2},
            ] if G.QKVB else []) + ([
                {"op": "put", "tensor": pre + "pre_feedforward_layernorm.weight", "dst": L.CD_PREFFN, "cap": L.ELN},
                {"op": "put", "tensor": pre + "post_feedforward_layernorm.weight", "dst": L.CD_POSTFFN, "cap": L.ELN},
            ] if spec.sandwich_norms else []),
    }
    return {
        "pool_bytes": L.POOL_BYTES, "chunk_bytes": chunk_bytes(pool_quant(spec)),
        "layer_types": {lt: one for lt in sorted(set(spec.layer_types))},
        "lm_head": {"pool_bytes": head_pool_bytes(spec, L),
                    "ops": ([{"op": "lmhead_q8", "tensor": "lm_head.weight", "dst": 0,
                              "chunk_bytes": 8704, "in_dim": hid}] if gguf_q8_head(spec) else
                            [{"op": "std_perm_gguf" if gguf_direct(spec.quant) else "std_perm",
                             "tensor": "lm_head.weight", "dst": 0,
                              "nch": q4_chunks(lm_rows(spec), hid, pool_quant(spec)), "in_dim": hid}])},
        "embed": {"tensor": "model.embed_tokens.weight", "dim": hid,
                  **({"scale": hid ** 0.5} if gguf_direct(spec.quant) and spec.family == "gemma3" else {})},
        "norm": {"tensor": "model.norm.weight", "bytes": hid * 2},
    }


# ---- the block prefill route (OPEN-PREFILL-BATCH, kind "dense") ---------------------
def gemm_route(spec: ModelSpec, max_ctx: int = 4096) -> dict | None:
    """Per layer type the `gemm_block` the engine reads -- kind "dense": the five-step chain
    (qkv3, o, gate, up, down) with T single-token attention dispatches between the first two
    -- plus the contexts / kernels / globals / builds the route adds. A layer type with its own
    sliding window (Gemma 3's `dense_local`) gets its own attention kernel and position table,
    named in its `gemm_block` (`attn_kernel`, `attn_args`, mirroring `programs()`'s dx/dx_local
    split below); the five GEMM steps, the weight map, the widths and the shared `gact` scratch
    and GEMM contexts are identical across layer types, since `layout()`/`geometry()` don't vary
    by layer type. None means the sequential path, byte for byte what it was, for one of the
    reasons below.

    The block size, the GEMM design and the one-context-per-route rule are the 35B route's
    (`qwen36moe.gemm_route`); what differs is the kind, and that the FFN here is dense rather
    than a set of experts, so the whole layer is five dispatches and a handful of host stages."""
    f32_gemm = spec.quant == "q4_1_f32" and os.environ.get("DENSE_GGUF_GEMM") == "1"
    # A projection streamed at q8 has no route: the GEMM dequantises the q4_1 band law only
    # (OPEN-PREFILL-BATCH), so such a spec keeps exactly the sequential manifest it had.
    if spec.tensor_quant or any(spec.quant_of(r) == "q8" for r in Q8_ROLES):
        return None
    # This route only knows the dense layer shape (`dense`, and Gemma 3's sliding-window
    # `dense_local`) -- a hybrid family's short_conv / full_attention / linear_attention layer
    # types (LFM2, the 35B) get no route here; their own recipe, where they have one, covers them.
    if not set(spec.layer_types) <= {DENSE, DENSE_LOCAL}:
        return None
    if spec.num_kv_heads == 1:                 # dx_attn.py walks two elements per cached row
        return None
    # The block route's host chain (core.cpp step_gemm_block_layer) knows exactly two
    # (activation, residual/norm chain) pairings: plain SiLU (every family without sandwich
    # norms) and Gemma 3's GeGLU-tanh + sandwich norms. A family combining sandwich norms with
    # a different activation, or vice versa, has no route yet -- fail closed rather than emit
    # one the host chain would compute wrong.
    if spec.sandwich_norms != (spec.activation == "gelu_tanh"):
        return None
    L, G, T = layout(spec, max_ctx), geometry(spec), GEMM_T
    # The attention dispatch (designs/dense/dx_attn.py) takes a two-element position record
    # (NPTAB, as dx.py does) but its q/k/v bias path has not been through the block route, so
    # Qwen2 keeps the sequential route rather than failing its export on dx_attn.
    # MiniCPM5-2B (2 kv heads, head dim 128: a 1024-byte record over 512-byte elements)
    # is the first block route with NPTAB == 2; see .plans/minicpm5-2b.md for its gates.
    if G.QKVB:
        return None
    hid, ff, qw, kvw = spec.hidden, spec.intermediate, G.QW, G.KVW
    # ---- the NPU block-attention option (Path A, OPEN-PREFILL-ATTN) ----
    # The same two bf16 GEMMs per kv head the full route rides (designs/attn_block):
    # S = Q_g . K_g^T and O = P_g . V_g with the row softmax on the host
    # (block_host.cpp softmax_chunk). k2: GQA 32/8 -> grp 4, T 256 -> m 1024; head
    # dim 128 is one quarter of the 35B's 256, so the pv product spans 4 of the 8
    # AIE columns (AG_COLS in the design): same (64, 32) tiles, same engine-side
    # tile order -- only the per-column slice the instruction stream walks.
    # Dense-only: a family with a sliding-window layer keeps the dxB route.
    ag_m = (spec.num_heads // spec.num_kv_heads) * T
    ag_tiers = list(range(256, ATTN_LMAX + 1, 256))
    ag_args = ["ag_a", "ag_b", "ag_c"]
    check_buffer_args("attn_block", ag_args)
    attn_block = None
    prep = None
    if (spec.family in BLOCK_ATTN_QKNORM_ROPE and spec.qk_norm and spec.family not in QKNORM_POST_ROPE
            and not spec.attn_gate):
        prep = "qknorm_rope"
    elif (spec.family in BLOCK_ATTN_ROPE and not spec.qk_norm and not spec.attn_gate
          and spec.rotary_dim == spec.head_dim):
        prep = "rope"
    # without a prep the engine never reads it, and its products need not even tile (Granite's 5 row blocks)
    if prep and set(spec.layer_types) == {DENSE} and ag_m % 256 == 0 and spec.head_dim % 64 == 0:
        attn_block = {"m": ag_m, "hd": spec.head_dim, "l_max": ATTN_LMAX, "args": ag_args,
                      "kernels_s": {str(Lw): f"ag_s{Lw}" for Lw in ag_tiers},
                      "kernels_pv": {str(Lw): f"ag_pv{Lw}" for Lw in ag_tiers}, "prep": prep}
    attn_fa = None
    # Explicit experiment for the GGUF Llama route. Keep the measured default
    # score/PV route until independent model/window and paired timing gates pass.
    flash_probe = f32_gemm and spec.family == "llama3" and os.environ.get("DENSE_FLASH_PREFILL") == "1"
    # Build descriptions are also queried without the final context capacity.
    # The explicit GGUF probe therefore fixes its cache shape from AF_LMAX;
    # the runtime separately checks that each requested window fits its cache.
    fa_cap = int(os.environ.get("AF_LMAX", ATTN_LMAX))
    fa_long = flash_probe and os.environ.get("AF_LONG_STREAM") == "1"
    if flash_probe and (fa_cap <= 0 or fa_cap % 256 or fa_cap > (8192 if fa_long else ATTN_LMAX)):
        raise OpRangeError(f"DENSE_FLASH_PREFILL needs AF_LMAX divisible by 256, from 256 up to {8192 if fa_long else 4096}; >4096 requires AF_LONG_STREAM=1")
    fa_rows = fa_cap if flash_probe else max_ctx
    fa_limit = fa_cap if flash_probe else min(ATTN_LMAX, max_ctx, fa_cap)
    fa_tiers = list(range(256, fa_limit + 1, 256))
    if not flash_probe and "AF_LMAX" not in os.environ and max_ctx > ATTN_LMAX:
        # past 4096 a tier every 4096 rows: a block reads at most 4095 masked rows more than it needs
        fa_tiers += list(range(2 * ATTN_LMAX, max_ctx + 1, ATTN_LMAX))
        if max_ctx % ATTN_LMAX and max_ctx % 256 == 0:
            fa_tiers.append(max_ctx)
    if (((spec.family in BLOCK_ATTN_FA and not attn_block) or flash_probe) and set(spec.layer_types) == {DENSE} and T == 256
            and spec.head_dim == 64 and spec.rotary_dim == spec.head_dim and not spec.qk_norm and not spec.attn_gate
            and spec.num_heads % 4 == 0 and fa_tiers):
        attn_block = None
        attn_fa = {"hd": 64, "l_max": fa_tiers[-1], "q_head": 4096 * (9 if af_qsplit(spec) else 5), "qsplit": af_qsplit(spec),
                   **({"psplit": True} if flash_probe else {}),
                   "kernels": {str(Lw): f"af{Lw}" for Lw in fa_tiers}}
        # OPEN-PREFILL-GLUE-PREP: the bfp16 route's rope, Q packing and cache write as one more stream of the same
        # context (Q hi / lo only); n_pad is the qkv GEMM's padded width, the c-tiled y it reads
        if af_qsplit(spec) and not f32_gemm:
            attn_fa["prep"] = {"kernel": "afp", "n_pad": -(-(qw + 2 * kvw) // BFP16_ROWS) * BFP16_ROWS}
    plans = pack_plan(spec)["layer_types"]
    shapes: set[tuple[int, int]] = set()

    def ctx(N: int, K: int) -> str:
        # gemm_q4_prefill tiles N into 256-row blocks (4 rows x 64-row bands) and reads K as
        # 256-wide band groups, so both dims are multiples of 256 or the design will not build.
        if N % 256 or K % 256:
            raise OpRangeError(f"gemm route: [{N}, {K}] is not a multiple of 256 in both dims")
        shapes.add((N, K))
        return f"gemm_n{N}_k{K}" + ("_f32" if f32_gemm else "")

    def run(N: int, K: int, w: str) -> dict:
        return {"op": "run", "kernel": ctx(N, K), "args": [w, f"gemm_x_k{K}", f"gemm_y_n{N}"]}

    # The five steps in the FIXED order the engine reads them (manifest.hpp's
    # GemmBlockProgram): qkv3, o, gate, up, down. q, k and v are three consecutive pack ops
    # at one pool offset, so the fused input projection is ONE dispatch over their bytes;
    # each FFN projection is one op. Every `ops` list must be byte-contiguous in the pool --
    # the engine builds each weight buffer with a single memcpy and says so if it is not.
    # (Identical for every layer type: pack_plan's pool op order doesn't vary by layer type.)
    program = [run(qw + 2 * kvw, hid, "gqkv3_w"), run(hid, qw, "go_w"),
               run(ff, hid, "ggate_w"), run(ff, hid, "gup_w"), run(hid, ff, "gdown_w")]

    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""          # a q8 variant is a different kernel set (OPEN-QUANT-Q8)
    out: dict = {"layer_types": {}, "contexts": {"dxa": "dx_attn/final.xclbin"}, "kernels": {}, "globals": {},
                "builds": {"dx_attn": {"design": "dense/dx_attn.py",
                                       "build_dir": f"dense/build_dxa_{spec.family}_h{hid}{sfx}", "env": {}}}}
    for lt in sorted(set(spec.layer_types)):
        local = lt == DENSE_LOCAL
        pool = plans[lt]["pool"]
        weights = {
            "gqkv3_w": {"from": "pool", "ops": [_op_index(pool, "self_attn.q_proj.weight"),
                                                _op_index(pool, "self_attn.k_proj.weight"),
                                                _op_index(pool, "self_attn.v_proj.weight")]},
            "go_w": {"from": "pool", "ops": [_op_index(pool, "self_attn.o_proj.weight")]},
            "ggate_w": {"from": "pool", "ops": [_op_index(pool, "mlp.gate_proj.weight")]},
            "gup_w": {"from": "pool", "ops": [_op_index(pool, "mlp.up_proj.weight")]},
            "gdown_w": {"from": "pool", "ops": [_op_index(pool, "mlp.down_proj.weight")]},
        }
        # The attention half of the layer as its own dispatch (designs/dense/dx_attn.py: dx.py's
        # single-token attention phase and nothing else, same kernels and same placeholder
        # offsets), so the SAME attnpos patch the sequential layer uses drives it once per token
        # of the block. `pool` and `xres` are dummy arguments there -- the engine passes the
        # layer's six in the sequential order and the design ignores the two it does not read.
        # A layer type with a sliding window gets its OWN kernel entry -- same instruction
        # stream, its own window patch -- and its own table, exactly as the sequential path's
        # dx/dx_local split above.
        kn = "dxB_local" if local else "dxB"
        tab = "ptab_local" if local else "ptab"
        args = ["pool", "xres", "consts", "state", "act", tab]
        check_buffer_args(kn, args)
        out["kernels"][kn] = {"context": "dxa", "insts": "dx_attn/insts.bin", "patch": "attnpos",
                              "build": "dx_attn", "window": spec.sliding_window if local else 0}
        out["layer_types"][lt] = {"kind": "dense", "t": T, "eps": spec.norm_eps,
                                  "program": program, "weights": weights,
                                  "qw": qw, "kvw": kvw, "ff": ff,
                                  "ad_q": L.AD_Q, "ad_kvn": L.AD_KVN, "ad_og": L.AD_OG,
                                  "attn_kernel": kn, "attn_args": args,
                                  "sandwich": spec.sandwich_norms, "act": spec.activation,
                                  "norm_groups": spec.norm_groups}
        if attn_block:
            out["layer_types"][lt]["attn_block"] = attn_block
        if attn_fa:
            out["layer_types"][lt]["attn_fa"] = attn_fa
    # one xclbin serves every window: each tier is an instruction stream over the af context
    if attn_fa:
        out["contexts"]["af"] = f"af{fa_tiers[0]}/final.xclbin"
        for Lw in fa_tiers:
            name = f"af{Lw}"
            out["kernels"][name] = {"context": "af", "insts": f"{name}/insts.bin", "build": name}
            out["builds"][name] = {"design": "attn_fa/attn_fa.py",
                                   "build_dir": f"attn_fa/build_l{Lw}_h{spec.num_heads}_kv{spec.num_kv_heads}{sfx}" + (f"_r{fa_rows}" if flash_probe or fa_rows != ATTN_LMAX else ""),
                                   "env": {"AF_L": str(Lw), "AF_HEADS": str(spec.num_heads),
                                           "AF_KV_HEADS": str(spec.num_kv_heads), "AF_KV_LD": str(L.KV_ROW // 2),
                                           "AF_MAX_ROWS": str(fa_rows), "AF_QSPLIT": str(int(af_qsplit(spec))),
                                           **({"AF_PSPLIT": "1"} if flash_probe else {}),
                                           **({"AF_LONG_STREAM": "1"} if fa_long else {})}}
        if "prep" in attn_fa:
            out["kernels"]["afp"] = {"context": "af", "insts": "afp/insts.bin", "build": "afp"}
            out["builds"]["afp"] = {"design": "attn_fa/attn_fa.py",
                                    "build_dir": f"attn_fa/build_prep_h{spec.num_heads}_kv{spec.num_kv_heads}{sfx}" + (f"_r{max_ctx}" if max_ctx != ATTN_LMAX else ""),
                                    "env": {"AF_L": "256", "AF_HEADS": str(spec.num_heads),
                                            "AF_KV_HEADS": str(spec.num_kv_heads), "AF_KV_LD": str(L.KV_ROW // 2),
                                            "AF_MAX_ROWS": str(max_ctx), "AF_QSPLIT": "1", "AF_MODE": "prep",
                                            "AF_QKV_NPAD": str(attn_fa["prep"]["n_pad"])}}
    # The T-wide attention scratch: the engine writes every token's q/k/v into it, then
    # shuttles one token's slice in and out of the layer's own `act` around each attention
    # dispatch (core.cpp `shuttle_buf`), and reads all T og rows back out at the end. Shared
    # across layer types -- AD_BYTES doesn't vary by layer type.
    out["globals"]["gact"] = T * L.AD_BYTES
    # ONE hardware context for every projection shape: the GEMM core program depends on
    # neither N nor K (the band count K/256 reaches each core as a runtime parameter), so
    # each shape is an instruction stream over one xclbin. Changing context costs ~2.5 ms
    # and the shapes alternate, so this is worth more here than anywhere else in the route.
    if attn_block:
        hd = spec.head_dim
        pv_cols = next((c for c in (8, 4, 2) if hd % (32 * c) == 0), 0)
        # n_aie_cols is structural, not an RTP parameter: s-tiers (cols=8) and
        # pv-tiers (cols=4 at head_dim 128) are incompatible hardware families
        # (a cross-family dispatch hangs, ERT state 8); one xclbin per family
        # serves every tier. ag_s / ag_pv, each kernel wired to its family.
        out["contexts"]["ag_s"] = f"ag_s{ag_tiers[0]}/final.xclbin"
        out["contexts"]["ag_pv"] = f"ag_pv{ag_tiers[0]}/final.xclbin"
        # Both row count and head width shape this image. Llama 1B and Qwen3 4B
        # share M=1024 but have different head widths (64 and 128); M alone
        # would let their score/pv builds overwrite each other.
        msfx = f"_m{ag_m}_h{hd}"
        for Lw in ag_tiers:
            for tag, K, N, cols in (("s", hd, Lw, 8), ("pv", Lw, hd, pv_cols)):
                name = f"ag_{tag}{Lw}"
                out["kernels"][name] = {"context": f"ag_{tag}", "insts": f"{name}/insts.bin", "build": name}
                out["builds"][name] = {"design": "attn_block/attn_gemm.py",
                                       "build_dir": f"attn_block/build_{tag}{Lw}{msfx}{sfx}",
                                       "env": {"AG_M": str(ag_m), "AG_K": str(K),
                                                "AG_N": str(N), "AG_COLS": str(cols)}}
        # a: the Q or P rows [M, K] bf16 (plain, the design streams A); b: the tiled
        # K^T or V [K, N] bf16; c: the fp32 product [M, N] -- sized for the widest window
        out["globals"]["ag_a"] = ag_m * ATTN_LMAX * 2
        out["globals"]["ag_b"] = ATTN_LMAX * hd * 2
        out["globals"]["ag_c"] = ag_m * ATTN_LMAX * 4
        if dense_ag_shl_on():
            # Q's hi and lo halves stacked as one scores product of 2M rows, on the scores image (cols 8): one
            # dispatch instead of two per (block, kv head), as Gemma 4's kernels_shl (core.cpp kind 3)
            attn_block["kernels_shl"] = {str(Lw): f"ag_shl{Lw}" for Lw in ag_tiers}
            attn_block["qsplit"] = True     # what the rope prep does anyway (core.cpp: split = rope || qsplit)
            for Lw in ag_tiers:
                name = f"ag_shl{Lw}"
                out["kernels"][name] = {"context": "ag_s", "insts": f"{name}/insts.bin", "build": name}
                out["builds"][name] = {"design": "attn_block/attn_gemm.py",
                                       "build_dir": f"attn_block/build_shl{Lw}_m{2 * ag_m}_h{hd}{sfx}",
                                       "env": {"AG_M": str(2 * ag_m), "AG_K": str(hd), "AG_N": str(Lw), "AG_COLS": "8"}}
            out["globals"]["ag_c"] = 2 * ag_m * ATTN_LMAX * 4
        # D4 (observer brief 2026-10-01): an experimental n=16 / cols=8 family where BOTH
        # products share one xclbin (n=16 with cols=8 tiles N=128 (pv) and every L tier
        # (s)), so the block's chunk loop never switches hardware context between the
        # scores and pv dispatches (~2.5 ms each today). Off by default: AG16=1 swaps
        # the two-context set above for the unified one -- the canonical export is unchanged.
        # The 16-row/8-column experiment cannot tile a 64-wide Llama 1B head.
        if os.environ.get("AG16") == "1" and hd % 128 == 0:
            for Lw in ag_tiers:
                for tag in ("s", "pv"):
                    out["kernels"].pop(f"ag_{tag}{Lw}", None)
                    out["builds"].pop(f"ag_{tag}{Lw}", None)
            out["contexts"].pop("ag_s", None)
            out["contexts"].pop("ag_pv", None)
            out["contexts"]["ag16"] = f"ag16_s{ag_tiers[0]}/final.xclbin"
            # the unified family threads a 16-row B-tile: the engine reads
            # attn_block.n_tile (validated {16, 32}; absent = 32) -- emitted here so
            # the bank manifest needs no post-build JSON patch.
            attn_block["n_tile"] = 16
            # the layer's stream tables follow the family rename
            attn_block["kernels_s"] = {str(Lw): f"ag16_s{Lw}" for Lw in ag_tiers}
            attn_block["kernels_pv"] = {str(Lw): f"ag16_pv{Lw}" for Lw in ag_tiers}
            for Lw in ag_tiers:
                for tag, K, N in (("s", hd, Lw), ("pv", Lw, hd)):
                    name = f"ag16_{tag}{Lw}"
                    out["kernels"][name] = {"context": "ag16", "insts": f"{name}/insts.bin", "build": name}
                    out["builds"][name] = {"design": "attn_block/attn_gemm.py",
                                       "build_dir": f"attn_block/build16_{tag}{Lw}{msfx}{sfx}",
                                       "env": {"AG_M": str(ag_m), "AG_K": str(K),
                                                "AG_N": str(N), "AG_COLS": "8", "AG_N_TILE": "16"}}

    for N, K in sorted(shapes):
        name = ctx(N, K)
        out["contexts"].setdefault("gemm", f"{name}/final.xclbin")
        out["kernels"][name] = {"context": "gemm", "insts": f"{name}/insts.bin", "build": name}
        out["globals"][f"gemm_x_k{K}"] = K * T * 2      # bf16, pre-tiled [K, T]
        out["globals"][f"gemm_y_n{N}"] = N * T * 4      # f32 [N, T]
        out["builds"][name] = {"design": "gemm_q4_prefill/gemm_q4_prefill.py",
                               "build_dir": f"gemm_q4_prefill/build_n{N}_k{K}_t{T}" + ("_f32" if f32_gemm else ""),
                               "env": {"GQP_N": str(N), "GQP_K": str(K), "GQP_T": str(T),
                                       **({"GQP_SCALES_F32": "1"} if f32_gemm else {})}}
    dit = None if f32_gemm else dit_route(spec, out, plans)
    if dit:
        # the 8-bit route is the default (`fast`); this one stays as `lean`, without its weight copy
        out["variants"] = {"lean": out["layer_types"]}
        out["layer_types"] = dit["layer_types"]
        for k in ("contexts", "kernels", "builds"):
            out[k].update(dit[k])
        out["globals"].update(dit["globals"])
    return out


def dit_route(spec: ModelSpec, q4: dict, plans: dict) -> dict | None:
    """The q4_1 route's projections on dit_gemm at DIT_T (OPEN-PREFILL-GEMM8), or None where it cannot run."""
    hid, ff = spec.hidden, spec.intermediate
    out: dict = {"layer_types": {}, "contexts": {}, "kernels": {}, "builds": {}, "globals": {}}
    for lt, gb in q4["layer_types"].items():
        # The DIT route was measured on q/k-normalized attention. Importing
        # Llama's rope-only attention must not also opt it into this new route.
        if gb.get("attn_block", {}).get("prep") != "qknorm_rope":
            return None
        qw, kvw = gb["qw"], gb["kvw"]
        shapes = [(qw + 2 * kvw, hid), (hid, qw), (ff, hid), (ff, hid), (hid, ff)]
        if any(K % 512 or N % 1024 for N, K in shapes):
            return None
        pool = plans[lt]["pool"]
        program, weights = [], {}
        for st, (N, K) in zip(gb["program"], shapes):
            name = f"dit_n{N}_k{K}"
            wname = "g8" + st["args"][0][1:]
            ops, n0 = [], 0
            for i in gb["weights"][st["args"][0]]["ops"]:
                src = pool[i]
                rows = src["nch"] // (src["in_dim"] // 256) * 32
                if rows % 128 or src["in_dim"] != K:
                    return None
                op = {"op": "bfp16_dit", "tensor": src["tensor"], "dst": n0 * K * 9 // 8,
                      "nch": src["nch"], "in_dim": K}
                if src.get("chunk0"):
                    op["chunk0"] = src["chunk0"]
                ops.append(op)
                n0 += rows
            if n0 != N:
                return None
            weights[wname] = {"from": "pack", "pack": ops}
            program.append({"op": "run", "kernel": name, "args": [wname, "g8_a", "g8_c"]})
            out["contexts"].setdefault("dit", f"{name}/final.xclbin")
            out["kernels"][name] = {"context": "dit", "insts": f"{name}/insts.bin", "build": name}
            out["builds"][name] = {"design": "dit_gemm/dit_gemm.py", "build_dir": f"dit_gemm/build_m{DIT_T}_n{N}_k{K}",
                                   "env": {"DG_M": str(DIT_T), "DG_K": str(K), "DG_N": str(N), "DG_LAYOUT": "{}"}}
            out["globals"]["g8_a"] = max(out["globals"].get("g8_a", 0), DIT_T * K * 2)   # bf16 [T, K] row-major
            out["globals"]["g8_c"] = max(out["globals"].get("g8_c", 0), DIT_T * N * 2)   # bf16 [T, N] row-major
        out["layer_types"][lt] = {**gb, "t": DIT_T, "gemm": "dit", "program": program, "weights": weights}
    return out


# The bfp16 block prefill route (OPEN-PREFILL-BFP16): the same five GEMMs on designs/gemm_bfp16 with the weights
# repacked from the container's q4_1 to bfp16 at load. Only a family whose route has run on hardware gets one.
BFP16_FAMILIES = ("granite",)
BFP16_DEFAULT_FAMILIES = ("granite",)
BFP16_ROWS = 1024       # gemm_bfp16's n * 8 columns: a weight's rows are padded to a whole number of these


def dense_ag_shl_on() -> bool:
    """DENSE_AG_SHL=1: the dense block attention's stacked-scores products (kernels_shl), an experiment until measured."""
    return os.environ.get("DENSE_AG_SHL") == "1"


def gguf_bfp16_on() -> bool:
    """DENSE_GGUF_BFP16=1 (with DENSE_GGUF_COMPACT=1): the compact GGUF view's block prefill runs on gemm_bfp16 as
    `gemm_block`, prefill mode `fast`, and keeps the q4 route as `lean` (`--prefill-mode accurate`), as Gemma 4's
    view does (OPEN-PREFILL-BFP16). Opt-in until its gates pass on the family's hardware runs."""
    return os.environ.get("DENSE_GGUF_BFP16") == "1"


def bfp16_default(spec: ModelSpec) -> bool:
    """Granite's default prefill (`fast`) is the bfp16 route with a precise qkv; `lean` keeps the q4 route and
    `bfp16` the all-bfp16 one (OPEN-PREFILL-BFP16-QKV). DENSE_BFP16_DEFAULT=0 at export keeps the q4 route as `fast`."""
    return spec.family in BFP16_DEFAULT_FAMILIES and os.environ.get("DENSE_BFP16_DEFAULT") != "0"


def bfp16_qkv_mode() -> str:
    """The default route's qkv: split3 (bfp16 hi / lo terms, K tripled), q4 (the q4 GEMM) or bfp16 (DENSE_BFP16_QKV)."""
    mode = os.environ.get("DENSE_BFP16_QKV", "split3")
    if mode not in ("split3", "q4", "bfp16"):
        raise OpRangeError(f"DENSE_BFP16_QKV={mode}: split3, q4 or bfp16")
    return mode


def bfp16_route(spec: ModelSpec, max_ctx: int = 4096, gguf: bool = False, qkv: str = "bfp16") -> dict | None:
    """`gemm_route`'s five steps on gemm_bfp16, as the `bfp16` variant of the route (the user picks it with
    OFLM_OPEN_PREFILL_MODE=bfp16), plus its contexts / kernels / globals / builds; None when the spec has no q4_1
    route or its family is not in BFP16_FAMILIES (`gguf`: or the GGUF view's opt-in, gguf_bfp16_on, is set)."""
    if spec.family not in BFP16_FAMILIES and not (gguf and gguf_bfp16_on() and spec.family in DENSE_FAMILIES):
        return None
    base = gemm_route(spec, max_ctx)
    if not base:
        return None
    base_layers = base.get("variants", {}).get("lean", base["layer_types"])
    T = GEMM_T
    plans = pack_plan(spec)["layer_types"]
    out: dict = {"contexts": {}, "kernels": {}, "globals": {}, "builds": {}, "layer_types": {}}
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""
    names = {"gqkv3_w": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
             "go_w": ["self_attn.o_proj.weight"], "ggate_w": ["mlp.gate_proj.weight"],
             "gup_w": ["mlp.up_proj.weight"], "gdown_w": ["mlp.down_proj.weight"]}
    for lt, gb in base_layers.items():
        pool = plans[lt]["pool"]
        gb = copy.deepcopy(gb)
        weights, pad_of = {}, {}
        for wname, suffixes in names.items():
            ops, row0 = [], 0
            idx = [_op_index(pool, s_) for s_ in suffixes]
            rows = [pool[i]["nch"] // (pool[i]["in_dim"] // 256) * 32 for i in idx]
            n_pad = -(-sum(rows) // BFP16_ROWS) * BFP16_ROWS
            for i, r in zip(idx, rows):
                o = pool[i]
                op = {"op": "bfp16_gemm", "tensor": o["tensor"], "nch": o["nch"], "in_dim": o["in_dim"],
                      "dst": 0, "row0": row0, "n_total": n_pad}
                if wname == "gqkv3_w" and qkv == "split3":
                    op["ksplit"] = 3
                if "chunk0" in o:
                    op["chunk0"] = o["chunk0"]
                ops.append(op)
                row0 += r
            if any(o["in_dim"] % 64 for o in map(pool.__getitem__, idx)):
                raise OpRangeError(f"bfp16 route: {wname} has a K that is not a multiple of 64")
            weights[wname] = {"from": "pack", "pack": ops}
            pad_of[wname] = n_pad
        # OPEN-PREFILL-BFP16-FFN, SwiGLU only: the epilogue computes silu
        ff = gb["ff"]
        # the in-tree engine reads manifest_version <= 4, so the GGUF opt-in keeps gate and up apart (no GLU epilogue)
        glu = spec.activation == "silu" and ff % 512 == 0 and not (gguf and spec.family not in BFP16_FAMILIES)
        if glu:
            gu = [dict(o, row0=0, n_total=2 * ff, glu=half)
                  for o, half in zip(weights.pop("ggate_w")["pack"] + weights.pop("gup_w")["pack"], ("gate", "up"))]
            weights["ggu_w"] = {"from": "pack", "pack": gu}
            pad_of["ggu_w"] = 2 * ff
        gb["weights"] = weights
        steps = []
        for i, st in enumerate(gb["program"]):
            wname = st["args"][0]
            K = int(st["args"][1].removeprefix("gemm_x_k"))
            if glu and i == 3:
                continue                                      # up is inside gate|up
            if glu and i == 2:
                wname = "ggu_w"
            n_pad = pad_of[wname]
            opt = {}
            if i == 0 and qkv == "split3":
                K, opt = 3 * K, {"a": "split3"}             # A [hi | lo | hi] against W [hi | hi | lo]
            env = {"GB_M": str(T), "GB_K": str(K), "GB_N": str(n_pad)}
            x, y, tag = f"gbfp_x_k{K}", f"gbfp_y_n{n_pad}", ""
            if glu and i == 2:
                y, opt, tag = "gbfp_h", {"epi": "glu"}, "_glu"
                env["GB_EPI"] = "glu"
                out["globals"]["gbfp_h"] = (T // 64) * (n_pad // 128) * 8199 * 4   # gemm_bfp16.py H_SLOT_WORDS
            elif glu and i == 4:
                x, opt, tag = "gbfp_h", {"a": "h"}, "_h"
                env["GB_A"] = "h"
            kname = f"gemm_bfp16_n{n_pad}_k{K}{tag}"
            steps.append({"op": "run", "kernel": kname, "args": [wname, x, y], "fmt": "bfp16", "n_pad": n_pad, **opt})
            out["contexts"].setdefault("gemmbfp", f"{kname}/final.xclbin")
            out["kernels"][kname] = {"context": "gemmbfp", "insts": f"{kname}/insts.bin", "build": kname}
            if x != "gbfp_h":
                out["globals"][x] = T * K // 8 * 9
            if y != "gbfp_h":
                out["globals"][y] = n_pad * T * 4
            out["builds"][kname] = {"design": "gemm_bfp16/gemm_bfp16.py",
                                    "build_dir": f"gemm_bfp16/build_n{n_pad}_k{K}_m{T}{tag}{sfx}", "env": env}
        if qkv == "q4":
            # bfp16 on qkv costs most of the route's error (K feeds every score): keep the q4 GEMM there
            steps[0] = copy.deepcopy(base_layers[lt]["program"][0])
            weights["gqkv3_w"] = copy.deepcopy(base_layers[lt]["weights"]["gqkv3_w"])
        gb["program"] = steps
        out["layer_types"][lt] = gb
    return out


def programs(spec: ModelSpec, max_ctx: int = 4096) -> dict:
    """One design serves every dense layer type; a layer type with a sliding window gets its own
    kernel entry (the same instruction stream, its own instruction BO, patched with its window)
    and its own position table (its RoPE frequencies, its window's row counts).

    Phi-3's longrope carries TWO factor lists, chosen by HF per forward call from the running
    sequence length -- a resident table cannot re-select per call, but this engine computes one
    row per token as the context grows (`Core::step`), so the ROW is the right unit to switch
    on: row r took the table a real forward call at sequence length r + 1 would have picked, and
    that decision never moves once made (an earlier row's cached K does not get rewound). Both
    tables are baked (`inv_freq` for rows below `original_max_position_embeddings`,
    `long_inv_freq` at and above it -- `pools.cpp` / `pack.ptab` switch per row against
    `switch_row`) and `max_ctx` plays no part in the choice; every other family's global carries
    neither key, unchanged. The attention scale rides on the table as `scale` for any family that
    has one (Phi-3 only, today)."""
    L, G = layout(spec, max_ctx), geometry(spec)
    sc = spec.rope_scaling
    longrope = bool(sc) and sc.get("rope_type") == "longrope"
    f32 = spec.quant == "q4_1_f32"
    dx_set = "dx_f32" if f32 else "dx"
    lm_set = "lm_head_q8_gguf" if gguf_q8_head(spec) else "lm_head_q4_f32" if f32 else "lm_head_q4"
    out = {
        "contexts": {"dx": f"{dx_set}/final.xclbin", "ln": "ln/final.xclbin", "lm": f"{lm_set}/final.xclbin"},
        "kernels": {"ln": {"context": "ln", "insts": "ln/insts.bin", "build": "ln"},
                    "lm": {"context": "lm", "insts": f"{lm_set}/insts.bin", "build": lm_set}},
        "layer_types": {},
        "tail": [{"op": "run", "kernel": "ln", "args": ["xres", "zero", "normw", "xresf", "hn"]},
                 {"op": "run", "kernel": "lm", "args": ["lmpool", "hn", "logits"]}],
        "globals": {"xres": spec.hidden * 4, "zero": spec.hidden * 4, "normw": spec.hidden * 2,
                    "xresf": spec.hidden * 4, "hn": spec.hidden * 2, "logits": lm_rows(spec) * 4,
                    "lmpool": head_pool_bytes(spec, L)},
    }
    if one_context(spec):
        # the final norm and the head as a second stream over dx's image: no context change in a token
        out["kernels"]["dxh"] = {"context": "dx", "insts": "dxh/insts.bin", "build": "dxh"}
        out["tail"] = [{"op": "run", "kernel": "dxh", "args": ["lmpool", "xres", "normw", "logits", "hn", "zero"]}]
        out["globals"]["hn"] = G.XN_ELEMS * ELEM          # the head's x fill reads whole 4 KB elements
    types = sorted(set(spec.layer_types))
    for lt in types:
        local = lt == DENSE_LOCAL
        kn = "dx_local" if local else "dx"
        tab = "ptab_local" if local else "ptab"
        window = spec.sliding_window if local else 0
        args = ["pool", "xres", "consts", "state", "act", tab]
        check_buffer_args(kn, args)
        out["kernels"][kn] = {"context": "dx", "insts": f"{dx_set}/insts.bin", "patch": "attnpos", "build": dx_set, "window": window}
        ks = attn_kvslice(spec, G.ACORES, G.RB, G.QKVB, G.WINDOW)
        if ks:                                   # per-core window fills of whole blocks (OPEN-ATTN-KVSLICE)
            out["kernels"][kn]["kvslice"] = ks
        out["globals"][tab] = {"per_row": L.PTAB_ROW, "inv_freq": spec.rope_inv_freq(local=local), "window": window}
        if longrope:
            orig = int(sc["original_max_position_embeddings"])
            out["globals"][tab]["long_inv_freq"] = spec.rope_inv_freq(local=local, ctx=orig + 1)
            out["globals"][tab]["switch_row"] = orig
        if spec.rope_scale() != 1.0:
            out["globals"][tab]["scale"] = spec.rope_scale()
        out["layer_types"][lt] = {
            "buffers": {"consts": L.CD_BYTES, "act": L.AD_BYTES, "state": {"kind": "kv", "row": L.KV_ROW}},
            "program": [{"op": "run", "kernel": kn, "args": args}],
        }
    # GGUF block prefill is an opt-in experiment until its independent numerical
    # and model-quality gates pass. Its GEMMs read the 6144 B f32-scale chunks;
    # the ordinary q4nx GEMMs cannot read that layout.
    r = gemm_route(spec, max_ctx) if not f32 or os.environ.get("DENSE_GGUF_GEMM") == "1" else None
    if r:
        for k in ("contexts", "kernels", "globals"):
            out[k].update(r[k])
        for lt, gb in r["layer_types"].items():
            out["layer_types"][lt]["gemm_block"] = gb
        bf = None if f32 else bfp16_route(spec, max_ctx)
        if bf:
            for k in ("contexts", "kernels", "globals"):
                out[k].update(bf[k])
            for lt, gb in bf["layer_types"].items():
                out["layer_types"][lt].setdefault("gemm_block_variants", {})["bfp16"] = gb
        mixed = bf and bfp16_default(spec) and bfp16_route(spec, max_ctx, qkv=bfp16_qkv_mode())
        if mixed:
            for k in ("contexts", "kernels", "globals"):
                out[k].update(mixed[k])
            for lt, gb in mixed["layer_types"].items():
                layer = out["layer_types"][lt]
                layer["gemm_block_variants"]["lean"] = layer["gemm_block"]
                layer["gemm_block"] = gb
        for name, types in r.get("variants", {}).items():
            for lt, gb in types.items():
                out["layer_types"][lt].setdefault("gemm_block_variants", {})[name] = gb
    rr = None if f32 else rows_route(spec)
    if rr:
        out["contexts"].update(rr["contexts"])
        out["kernels"].update(rr["kernels"])
        out["rows"] = rr["rows"]
    sec = GGUF.section(spec, max_ctx, programs, twins_built=f32_twin_fits(spec))
    if sec:
        # the export also builds the f32-scale twins (dx_f32, lm_head_q4_f32); the engine
        # swaps this section in for GGUF-direct models (same weight file family, f32-scale
        # pool chunks, open_kernels/gguf_pool/gguf_pool.py)
        out["gguf"] = sec
    return out


def f32_twin_fits(spec: ModelSpec) -> bool:
    """Whether the f32-scale twin of the layer design fits a core at this shape.

    It does not at a wide FF: the split's piece table plus the wider weight
    elements overflow a main core's allocation ("allocated buffers exceeded
    available memory"), and without the split the f32 build is 36 B of program
    memory over at HID 5120. So a split FF has no twin -- and then the
    manifest must not advertise a "gguf" section that names one (the engine
    would look for a kernel that was never built)."""
    return not geometry(spec).DOWN_SPLIT


# Families whose split-FF GGUF runs as the q4_1-law view: there is no f32-scale twin at a split FF
# (f32_twin_fits), so GGUF.section emits nothing, and without this a model.gguf would not load.
GGUF_Q41_VIEW_FAMILIES = DENSE_FAMILIES


def gguf_q41_view(spec: ModelSpec) -> bool:
    """The manifest's `gguf` section is the q4_1 program itself, packed from the GGUF (OPEN-FAMILY-NANBEIGE).

    `std_perm_gguf` packs a Q4_0 / Q4_1 tensor into the q4_1 law's 5120-B chunk with its codes kept
    and its fp16 scale pair rounded to bf16. A pure Q4_0 GGUF from BF16 has bf16-exact scales
    and m = -8 d, so it packs exactly. The
    runtime un-permutes llama.cpp's Q / K rows there. The head is the GGUF's Q8_0 kept as codes
    (`lmhead_q8` on lm_head_q8 with bf16 scales), not requantized to q4_1. Only a spec that would
    otherwise have no section takes it (split FF, no f32 twin), so every other manifest is unchanged."""
    return (spec.family in GGUF_Q41_VIEW_FAMILIES and spec.quant == "q4_1" and not spec.q8_roles
            and not f32_twin_fits(spec))


def gguf_q41_head_build(spec: ModelSpec) -> dict:
    n = head_cores(spec)
    return {"design": "lm_head_q8/lm_head_q8.py",
            "build_dir": f"lm_head_q8/build_gguf_n{lm_rows(spec)}_k{spec.hidden}_c{n}",
            "env": {"LMHEAD_N": str(lm_rows(spec)), "LMHEAD_K": str(spec.hidden),
                    "LMHEAD_CORES": str(n), "LMHEAD_SCALES_F32": "0"}}


def _gguf_q41_section(spec: ModelSpec, manifest: dict) -> dict:
    """The q4_1 manifest with its projections packed by std_perm_gguf and the Q8_0 head on lm_head_q8."""
    g = copy.deepcopy({k: v for k, v in manifest.items() if k != "gguf"})
    for name, lt in g["layer_types"].items():
        for op in lt["pack"]["pool"]:
            if op["op"] != "std_perm":
                raise OpRangeError(f"gguf q4_1 view: layer type {name} packs {op['tensor']} by {op['op']}")
            op["op"] = "std_perm_gguf"
    head = roundup(lm_rows(spec) * spec.hidden // 8192 * 8704, MB)
    g["pack"]["lm_head"] = {"pool_bytes": head,
                            "ops": [{"op": "lmhead_q8", "tensor": "lm_head.weight", "dst": 0,
                                     "chunk_bytes": 8704, "in_dim": spec.hidden}]}
    g["layout"]["lmhead_pool_bytes"] = head
    g["globals"]["lmpool"] = head
    g["contexts"]["lm"] = "lm_head_q8_gguf/final.xclbin"
    g["kernels"]["lm"] = {"context": "lm", "insts": "lm_head_q8_gguf/insts.bin", "build": "lm_head_q8_gguf"}
    return g


# OPEN-GGUF-BASE-VIEW: families whose GGUF runs the q4nx manifest itself (decode, both prefill routes, the rows pass,
# the one-context tail), with only the q4_1 packs reading the GGUF.
GGUF_BASE_VIEW_FAMILIES = ("granite",)
GGUF_Q4NX_ONLY_OPS = ("std_fuse", "q8_perm", "bf16_gemm")


def gguf_base_view(spec: ModelSpec) -> bool:
    return (spec.family in GGUF_BASE_VIEW_FAMILIES and spec.quant == "q4_1" and not spec.q8_roles
            and os.environ.get("DENSE_GGUF_BASE_VIEW") != "0")


def _gguf_base_section(manifest: dict) -> dict:
    g = copy.deepcopy({k: v for k, v in manifest.items() if k != "gguf"})

    def walk(x):
        if isinstance(x, dict):
            if "op" in x and "tensor" in x and isinstance(x["op"], str):
                if x["op"] in GGUF_Q4NX_ONLY_OPS:
                    raise OpRangeError(f"GGUF base view: pack op {x['op']} reads a q4nx container")
                if x["op"] == "std_perm":
                    x["op"] = "std_perm_gguf"
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(g["pack"])
    for layer in g["layer_types"].values():
        walk(layer["pack"])
        for gb in [layer.get("gemm_block")] + list(layer.get("gemm_block_variants", {}).values()):
            if gb:
                walk(gb.get("weights", {}))
    if "rows" in g:
        # Uno's LoRA ships as a q4nx sidecar; the GGUF view has none
        g["rows"] = {k: v for k, v in g["rows"].items() if not k.startswith("lora_")}
    return g


def finalize_gguf_manifest(spec: ModelSpec, manifest: dict) -> None:
    """Opt-in BF16 scale storage: the same rounding already done by the cores.

    Keep the GGUF Q8 head and attention route while borrowing the ordinary
    Q4 projection kernels and their pool geometry. No source codes are requantized.

    A split-FF Llama (gguf_q41_view) gets its `gguf` section here, the q4_1 program itself.
    """
    if gguf_q41_view(spec) and "gguf" not in manifest:
        manifest["gguf"] = _gguf_q41_section(spec, manifest)
    if gguf_base_view(spec):
        manifest["gguf"] = _gguf_base_section(manifest)
        return
    if os.environ.get("DENSE_GGUF_COMPACT") != "1" or spec.quant == "q4_1_f32":
        return
    if (spec.family not in DENSE_FAMILIES or spec.quant != "q4_1" or spec.q8_roles
            or "gguf" not in manifest):
        raise OpRangeError("DENSE_GGUF_COMPACT needs a pure-Q4 dense GGUF twin")
    if (os.environ.get("DENSE_GGUF_GEMM") != "1"
            or os.environ.get("DENSE_GGUF_HEAD_Q8") != "1"):
        raise OpRangeError("DENSE_GGUF_COMPACT requires DENSE_GGUF_GEMM=1 and DENSE_GGUF_HEAD_Q8=1")
    g = manifest["gguf"]
    g["spec"] = copy.deepcopy(manifest["spec"])
    g["spec_hash"] = manifest["spec_hash"]
    for key in ("chunk_bytes", "pool_bytes"):
        g["layout"][key] = manifest["layout"][key]
        g["pack"][key] = manifest["pack"][key]
    for name, layer in g["layer_types"].items():
        base = manifest["layer_types"][name]
        old, new = layer["pack"], base["pack"]
        if (old["consts"] != new["consts"] or len(old["pool"]) != len(new["pool"])
                or any(a["tensor"] != b["tensor"] or b["op"] != "std_perm"
                       for a, b in zip(old["pool"], new["pool"]))):
            raise OpRangeError("DENSE_GGUF_COMPACT needs matching Q4 pool operations and unchanged constants")
        layer["pack"] = copy.deepcopy(new)
        for op in layer["pack"]["pool"]:
            op["op"] = "std_perm_gguf"
        layer["buffers"] = copy.deepcopy(base["buffers"])
        layer["program"] = copy.deepcopy(base["program"])
        for step in layer["gemm_block"]["program"]:
            old_name = step["kernel"]
            if not old_name.endswith("_f32") or old_name[:-4] not in manifest["kernels"]:
                raise OpRangeError("DENSE_GGUF_COMPACT needs the ordinary Q4 projection GEMMs")
            kernel = old_name[:-4]
            step["kernel"] = kernel
            g["kernels"][kernel] = copy.deepcopy(manifest["kernels"][kernel])
            context = g["kernels"][kernel]["context"]
            g["contexts"][context] = manifest["contexts"][context]
            g["builds"][kernel] = copy.deepcopy(manifest["builds"][kernel])
        for step in layer["program"]:
            if step["op"] != "run":
                continue
            kernel = step["kernel"]
            g["kernels"][kernel] = copy.deepcopy(manifest["kernels"][kernel])
            context = g["kernels"][kernel]["context"]
            g["contexts"][context] = manifest["contexts"][context]
    if gguf_bfp16_on():
        bf = bfp16_route(spec, manifest["max_ctx_default"], gguf=True)
        if not bf:
            raise OpRangeError("DENSE_GGUF_BFP16: this spec has no bfp16 block prefill route")
        for k in ("contexts", "kernels", "globals", "builds"):
            g[k].update(bf[k])
        for name, layer in g["layer_types"].items():
            if "gemm_block" not in layer or name not in bf["layer_types"]:
                raise OpRangeError(f"DENSE_GGUF_BFP16: layer type {name} has no q4 route to keep as lean")
            # fast (the default) is bfp16; the q4 route stays as `lean` (`--prefill-mode accurate`)
            layer["gemm_block_variants"] = {"lean": layer["gemm_block"]}
            layer["gemm_block"] = copy.deepcopy(bf["layer_types"][name])
        from .manifest import BFP16_MANIFEST_VERSION, GLU_MANIFEST_VERSION, has_glu_step
        v = GLU_MANIFEST_VERSION if has_glu_step(g["layer_types"]) else BFP16_MANIFEST_VERSION
        g["manifest_version"] = max(g.get("manifest_version", 1), v)
    if qwen_flash_prefill_on(spec):
        _gguf_qwen_flash_prefill(spec, g)
    if (rows := qwen_lookup_route(spec)) is not None:
        for key in ("contexts", "kernels", "builds"):
            g[key].update(rows[key])
        g["rows"] = rows["rows"]


QWEN_FLASH_TIERS = (512, 1024, 2048, 4096, 8192)


def qwen_flash_tiers() -> tuple[int, ...]:
    if os.environ.get("DENSE_QWEN_FLASH_LONG") == "1":
        return (*QWEN_FLASH_TIERS, 16384, 32768)
    return QWEN_FLASH_TIERS


def qwen_flash_prefill_on(spec: ModelSpec) -> bool:
    return (spec.family == "qwen3" and os.environ.get("DENSE_GGUF_COMPACT") == "1"
            and os.environ.get("DENSE_QWEN_FLASH_PREFILL") == "1")


def qwen_flash_prefill_builds(spec: ModelSpec, max_ctx: int) -> dict:
    if (spec.head_dim != 128 or spec.rotary_dim != 128 or spec.num_heads % 2 or not spec.qk_norm
            or set(spec.layer_types) != {DENSE} or spec.sliding_window or spec.attn_gate):
        raise OpRangeError("DENSE_QWEN_FLASH_PREFILL needs full-rotary ungated Qwen3 attention with 128-wide heads")
    L, G = layout(spec, max_ctx), geometry(spec)
    return {
        f"qwen_prompt_fa_{rows}": {
            "design": "dit_fa/dit_fa.py",
            "build_dir": f"dit_fa/build_causal_l{rows}_h{spec.num_heads}_kv{spec.num_kv_heads}_row{L.KV_ROW}",
            "env": {"DF_L": str(rows), "DF_HEADS": str(spec.num_heads), "DF_KV_HEADS": str(spec.num_kv_heads),
                    "DF_CAUSAL": "1", "DF_CAUSAL_SKIP": "1", "DF_Q_LD": str(G.QW),
                    "DF_QKV_LD": str(L.KV_ROW // 2), "DF_K_COL": "0", "DF_V_COL": str(G.KVW)},
        } for rows in qwen_flash_tiers()
    }


def _gguf_qwen_flash_prefill(spec: ModelSpec, view: dict) -> None:
    """Export the Qwen3 fresh-prefix flash streams alongside the ordinary block route."""
    context = "qwen_prompt_fa"
    tiers = qwen_flash_tiers()
    view["contexts"][context] = f"{context}_{tiers[0]}/final.xclbin"
    kernels = {str(rows): f"{context}_{rows}" for rows in tiers}
    for name in kernels.values():
        view["kernels"][name] = {"context": context, "insts": f"{name}/insts.bin", "build": name}
    bytes_per_buffer = tiers[-1] * geometry(spec).QW * 2
    view["globals"].update(qwen_prompt_q=bytes_per_buffer, qwen_prompt_o=bytes_per_buffer)
    for layer in view["layer_types"].values():
        # The same Q/K preparation and cache layout are used by the fast and lean GEMMs.
        for route in [layer["gemm_block"], *layer.get("gemm_block_variants", {}).values()]:
            route["qwen_prompt_fa"] = kernels


# Only families whose L-row pass (OPEN-DECODE-ROWS) has run on hardware get one.
ROWS_FAMILIES = ("k2", "granite")
ROWS_L = 4
# The L-row head as tile jobs on dxl's own cores (OPEN-DXL-HEAD): no lmhl context, the host takes the argmax. On by
# default (clean unit: 3.7-4.7% faster Uno in every cell); DXL_HEAD_FOLD=0 at export keeps lmhl.
HEAD_FOLD_FAMILIES = ("granite",)


def qwen_lookup_route(spec: ModelSpec) -> dict | None:
    if (os.environ.get("DENSE_QWEN_LOOKUP") != "1"
            or os.environ.get("DENSE_GGUF_COMPACT") != "1"
            or spec.family != "qwen3" or spec.quant != "q4_1"
            or (spec.hidden, spec.head_dim, spec.num_heads, spec.num_kv_heads) != (1024, 128, 16, 8)):
        return None
    from .dxl import XE, head_act_bytes, layout as dxl_layout
    x = dxl_layout(spec, ROWS_L)
    head_cores = 8
    return {
        "contexts": {"dxl": "dxl/final.xclbin", "lmhl_q8": "lmhl_q8/final.xclbin"},
        "kernels": {
            "dxl": {"context": "dxl", "insts": "dxl/insts.bin", "patch": "attnrows", "build": "dxl"},
            "lmhl_q8": {"context": "lmhl_q8", "insts": "lmhl_q8/insts.bin", "build": "lmhl_q8"},
        },
        "rows": {"l": ROWS_L, "kernel": "dxl", "head": "lmhl_q8", "act_bytes": x.AD_BYTES,
                 "mode_off": x.AD_MODE, "mode_elem": XE, "head_act_bytes": head_act_bytes(spec, ROWS_L),
                 "head_cores": head_cores, "head_out_floats": ROWS_L * (lm_rows(spec) + head_cores * 64)},
        "builds": {
            "dxl": {"design": "dxl/dxl.py", "build_dir": f"dxl/build_qwen3_h{spec.hidden}_l{ROWS_L}_rb1",
                    "env": {"DXL_L": str(ROWS_L), "DXL_ATTN_RB": "1"}},
            "lmhl_q8": {"design": "dxl/lmhl.py", "build_dir": f"dxl/build_lmhl_q8_{lm_rows(spec)}_h{spec.hidden}_l{ROWS_L}",
                        "env": {"DXL_L": str(ROWS_L), "LMHL_Q8": "1"}},
        },
    }


def head_fold_on() -> bool:
    return os.environ.get("DXL_HEAD_FOLD") != "0"


def rows_route(spec: ModelSpec) -> dict | None:
    """The L-row pass's kernels (dxl, lmhl) and the manifest's `rows` section for a ROWS_FAMILIES spec, else None."""
    if spec.family not in ROWS_FAMILIES:
        return None
    from .dxl import XE, head_act_bytes, head_plan, layout as dxl_layout, lora_pack_plan
    try:
        X = dxl_layout(spec, ROWS_L)
    except OpRangeError:
        return None
    n_head = 8
    bd = f"dxl/build_{spec.family}_h{spec.hidden}_l{ROWS_L}"
    G = geometry(spec)
    ks = {"kvslice": k} if (k := dxl_kvslice(spec, G.ACORES, G.RB, G.QKVB, G.WINDOW)) else {}
    # dxl_lora is the draft pass's stream for the same core programs: it runs in dxl's context
    hp = head_plan(spec, ROWS_L) if head_fold_on() and spec.family in HEAD_FOLD_FAMILIES else None
    if hp:                                      # dxl_head too: the head's stream over the same image
        lora = {"lora_kernel": "dxl_lora", "lora_file": "uno.q4nx", "lora_pool_bytes": X.LORA_BYTES,
                "lora_pack": lora_pack_plan(spec, ROWS_L)}
        return {
            "contexts": {"dxl": "dxl/final.xclbin"},
            "kernels": {"dxl": {"context": "dxl", "insts": "dxl/insts.bin", "patch": "attnrows", "build": "dxl", **ks},
                        "dxl_lora": {"context": "dxl", "insts": "dxl_lora/insts.bin", "patch": "attnrows",
                                     "build": "dxl_lora", **ks},
                        "dxl_head": {"context": "dxl", "insts": "dxl_head/insts.bin", "build": "dxl_head"}},
            "rows": {"l": ROWS_L, "kernel": "dxl", "head": "dxl_head", "head_fold": True, "act_bytes": X.AD_BYTES,
                     "mode_off": X.AD_MODE, "mode_elem": XE,
                     "head_act_bytes": head_act_bytes(spec, ROWS_L), "head_cores": n_head, "head_out_floats": hp.out_floats,
                     **lora},
            "builds": {"dxl": {"design": "dxl/dxl.py", "build_dir": bd, "env": {"DXL_L": str(ROWS_L)}},
                       "dxl_lora": {"design": "dxl/dxl.py", "build_dir": bd + "_draft",
                                    "env": {"DXL_L": str(ROWS_L), "DXL_DRAFT": "1"}},
                       "dxl_head": {"design": "dxl/dxl.py", "build_dir": bd + "_head",
                                    "env": {"DXL_L": str(ROWS_L), "DXL_HEAD": "1"}}},
        }
    return {
        "contexts": {"dxl": "dxl/final.xclbin", "lmhl": "lmhl/final.xclbin"},
        "kernels": {"dxl": {"context": "dxl", "insts": "dxl/insts.bin", "patch": "attnrows", "build": "dxl", **ks},
                    "dxl_lora": {"context": "dxl", "insts": "dxl_lora/insts.bin", "patch": "attnrows",
                                 "build": "dxl_lora", **ks},
                    "lmhl": {"context": "lmhl", "insts": "lmhl/insts.bin", "build": "lmhl"}},
        "rows": {"l": ROWS_L, "kernel": "dxl", "head": "lmhl", "act_bytes": X.AD_BYTES,
                 "mode_off": X.AD_MODE, "mode_elem": XE,
                 "head_act_bytes": head_act_bytes(spec, ROWS_L), "head_cores": n_head,
                 "head_out_floats": ROWS_L * lm_rows(spec) + n_head * ROWS_L * 64,
                 "lora_kernel": "dxl_lora", "lora_file": "uno.q4nx", "lora_pool_bytes": X.LORA_BYTES,
                 "lora_pack": lora_pack_plan(spec, ROWS_L)},
        "builds": {"dxl": {"design": "dxl/dxl.py", "build_dir": bd, "env": {"DXL_L": str(ROWS_L)}},
                   "dxl_lora": {"design": "dxl/dxl.py", "build_dir": bd + "_draft",
                                "env": {"DXL_L": str(ROWS_L), "DXL_DRAFT": "1"}},
                   # the hidden too: K2-3.7B and K2-7B share the vocab, and one export would overwrite the other's head
                   "lmhl": {"design": "dxl/lmhl.py",
                            "build_dir": f"dxl/build_lmhl_{lm_rows(spec)}_h{spec.hidden}_l{ROWS_L}",
                            "env": {"DXL_L": str(ROWS_L)}}},
    }


def builds(spec: ModelSpec, max_ctx: int = 4096) -> dict[str, dict]:
    """Every kernel set the recipe ships: the q4nx build of each weight-consuming
    design AND its GGUF-direct f32-scale twin (`*_f32`, see programs())."""
    n = cores_for(spec)
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""          # a q8 variant is a different kernel set (OPEN-QUANT-Q8)
    # ln's build dir carries the groups: a width/eps pair is shared by models of DIFFERENT
    # group counts (Qwen3-4B and K2 are both 2560/1e-06), and the two kernel sets are not
    # interchangeable -- without the suffix the second export would overwrite the first's
    # xclbin. A grouped model also needs the env the design reads (ln.py's LN_GROUPS),
    # for the same reason dx gets its groups from the spec through LN_FLAGS below.
    gsfx = f"_g{spec.norm_groups}" if spec.norm_groups != 1 else ""
    genv = {"LN_GROUPS": str(spec.norm_groups)} if spec.norm_groups != 1 else {}
    b = {
        "dx": {"design": "dense/dx.py", "build_dir": f"dense/build_{spec.family}_h{spec.hidden}{sfx}", "env": {}},
        "ln": {"design": "ln/ln.py", "build_dir": f"ln/build_{spec.hidden}_{spec.norm_eps:g}{gsfx}",
               "env": {"LN_N": str(spec.hidden), "LN_EPS": f"{spec.norm_eps:g}", **genv}},
        "lm_head_q4": {"design": "lm_head_q4/lm_head_q4.py", "build_dir": f"lm_head_q4/build_{lm_rows(spec)}",
                       "env": {"LMHEAD_N": str(lm_rows(spec)), "LMHEAD_K": str(spec.hidden), "LMHEAD_CORES": str(n)}},
        "dx_f32": {"design": "dense/dx.py", "build_dir": f"dense/build_{spec.family}_h{spec.hidden}_f32",
                   "env": {"GEMV_SCALES_F32": "1"}},
        "lm_head_q4_f32": {"design": "lm_head_q4/lm_head_q4.py", "build_dir": f"lm_head_q4/build_{lm_rows(spec)}_f32",
                           "env": {"LMHEAD_N": str(lm_rows(spec)), "LMHEAD_K": str(spec.hidden),
                                   "LMHEAD_CORES": str(n), "LMHEAD_SCALES_F32": "1"}},
    }
    if one_context(spec):
        b["dxh"] = {"design": "dense/dx.py", "build_dir": f"dense/build_{spec.family}_h{spec.hidden}{sfx}_head",
                    "env": {"DX_HEAD": "1"}}
    if not f32_twin_fits(spec):
        # The GGUF-direct twin (the f32-scale chunks) is NOT built for a split FF: the
        # piece's table plus the wider weight elements overflow a main core's allocation
        # (aiecc: "allocated buffers exceeded available memory"). It does not fit at this
        # HID either way -- without the split the f32 build is 36 B of program memory over
        # at HID 5120 -- so the shape has never been built that way (the qwen35 family at
        # HID 5120 has no twin at all). The q4_1 set is the one a converted container uses
        # today, so the twin is left out; say so, rather than leaving a silent gap.
        print(f"-- {spec.extra.get('model', spec.family)}: no GGUF-direct twin (dx_f32): the "
              f"f32-scale build does not fit a core at this shape", flush=True)
        del b["dx_f32"]
        del b["lm_head_q4_f32"]     # the head's twin has no section to serve either
    r = gemm_route(spec, max_ctx)
    if r:
        b.update(r["builds"])
        bf = bfp16_route(spec, max_ctx, gguf=gguf_bfp16_on())
        if bf:
            b.update(bf["builds"])
            if bfp16_default(spec):
                b.update(bfp16_route(spec, max_ctx, qkv=bfp16_qkv_mode())["builds"])
    if os.environ.get("DENSE_GGUF_GEMM") == "1" and f32_twin_fits(spec):
        gr = gemm_route(replace(spec, quant="q4_1_f32"), max_ctx)
        if gr:
            b.update(gr["builds"])
    if gguf_q41_view(spec):
        b["lm_head_q8_gguf"] = gguf_q41_head_build(spec)        # the q4_1-law GGUF view's Q8_0 head
    if gguf_q8_head(replace(spec, quant="q4_1_f32")) and f32_twin_fits(spec):
        hn = head_cores(spec)
        b["lm_head_q8_gguf"] = {"design": "lm_head_q8/lm_head_q8.py",
            "build_dir": f"lm_head_q8/build_gguf_n{lm_rows(spec)}_k{spec.hidden}_c{hn}",
            "env": {"LMHEAD_N": str(lm_rows(spec)), "LMHEAD_K": str(spec.hidden),
                    "LMHEAD_CORES": str(hn), "LMHEAD_SCALES_F32": "0"}}
    rr = rows_route(spec)
    if rr:
        b.update(rr["builds"])
    if (rows := qwen_lookup_route(spec)) is not None:
        b.update(rows["builds"])
    if qwen_flash_prefill_on(spec):
        b.update(qwen_flash_prefill_builds(spec, max_ctx))
    return b


def manifest_layout(spec: ModelSpec, max_ctx: int) -> dict:
    L = layout(spec, max_ctx)
    return {"hidden": spec.hidden, "vocab": lm_rows(spec), "real_vocab": spec.real_vocab,
            "chunk_bytes": chunk_bytes(pool_quant(spec)), "pool_bytes": L.POOL_BYTES,
            "lmhead_pool_bytes": head_pool_bytes(spec, L),
            "kv_row": L.KV_ROW, "ptab_row": L.PTAB_ROW, "rotary_dim": spec.rotary_dim, "rope_theta": spec.rope_theta,
            "rope_inv_freq": spec.rope_inv_freq()}     # the global table's short/base table; each ptab
            # global carries its own (both tables, for a longrope family -- see programs())


def _phi3_raw_scaling(spec: ModelSpec):
    """What a Phi-3 container's config.json literally holds at `rope_scaling`: the verbatim
    sub-object the derivation kept (`extra.rope_scaling_raw`), or -- for a spec loaded from
    JSON without it -- the HF-standard shape rebuilt from the canonical fields. None for a
    plain-RoPE Phi."""
    if spec.rope_scaling is None:
        return None
    raw = spec.extra.get("rope_scaling_raw")
    if raw is not None:
        return raw
    return {"type": "longrope", "short_factor": list(spec.rope_scaling["short_factor"]),
            "long_factor": list(spec.rope_scaling["long_factor"])}


def hf_config_defaults(spec: ModelSpec) -> dict:
    """What a key ABSENT from a container's config.json means, for the keys
    `hf_config_check` emits that HF lets a config omit. `Manifest::check_model` compares
    the manifest's expected value against this instead of refusing the config for
    lacking the key -- so an omitted optional field is accepted exactly when it implies
    the value the kernel set was built for, and refused when it does not."""
    if spec.family != "phi3":
        return {}
    raw = _phi3_raw_scaling(spec) or {}
    return {"head_dim": spec.hidden // spec.num_heads,          # HF's own fallback
            "partial_rotary_factor": 1.0,                        # a full rotation
            "rope_scaling": None,                                # plain RoPE
            # the derivation reads it from the sub-object when the top level lacks it
            "original_max_position_embeddings": raw.get("original_max_position_embeddings")}


def hf_config_check(spec: ModelSpec) -> dict:
    d = {"hidden_size": spec.hidden, "num_hidden_layers": spec.num_layers, "vocab_size": spec.vocab,
         "num_attention_heads": spec.num_heads, "num_key_value_heads": spec.num_kv_heads,
         "intermediate_size": spec.intermediate}
    if spec.family in ("qwen3", "gemma3", "hunyuan", "granite", "phi3"):
        d["head_dim"] = spec.head_dim          # Llama configs may omit it (hidden / heads)
    if spec.family == "k2":
        # The three fields the kernels bake in that the shape fields above cannot express:
        # head_dim (K2 configs carry it; a same-shaped container built for 128 must not
        # load against an inferred 80), the RoPE base (the position table's frequencies
        # are export-time data, exactly Phi-3's argument above) and the norm's group
        # count (ln_xn / ln_nr compile different reductions per group). rope_theta is
        # emitted as the NESTED rope_parameters K2 configs actually carry: check_model
        # compares the whole sub-object, so a config that moves the base or the type
        # refuses at load rather than running with the wrong table.
        d["head_dim"] = spec.head_dim
        d["rope_parameters"] = {"rope_theta": spec.rope_theta, "rope_type": "default"}
        d["layernorm_num_groups"] = spec.norm_groups
    if spec.family == "phi3":
        # The rotation width is compiled into the attention core (ATTN_ROT), and the
        # position table's frequencies (rope_theta, longrope's factor lists, the attention
        # scale that max_position_embeddings sets) are baked in at export time -- none of
        # it derivable from the shape fields above, so a same-shaped container with
        # different RoPE parameters would otherwise load silently and run with the wrong
        # table. Every key is emitted, whether or not the source config spelled it out;
        # what an ABSENT key means comes from hf_config_defaults below, so the check is
        # two-way (a kernel set built from a full-rotation config refuses a 0.75 container
        # and vice versa) without refusing a config for omitting an optional field.
        d["partial_rotary_factor"] = spec.rotary_dim / spec.head_dim
        d["rope_theta"] = spec.rope_theta
        d["rope_scaling"] = _phi3_raw_scaling(spec)
        if spec.rope_scaling is not None:
            orig = spec.rope_scaling["original_max_position_embeddings"]
            d["original_max_position_embeddings"] = orig
            if d["rope_scaling"].get("factor") is None:
                # the factor, and with it rope_scale(), came from max_position_embeddings
                d["max_position_embeddings"] = int(round(spec.rope_scaling["factor"] * orig))
    if spec.family == "gemma3":
        d["sliding_window"] = spec.sliding_window
    if spec.family == "granite":
        # The engine refuses an UNFOLDED container at load, not just at spec
        # derivation: Granite's attention_multiplier replaces 1/sqrt(HD), and
        # attn.h hard-codes the latter. A folded config reads head_dim**-0.5
        # exactly (0.125 at hd 64, a power of two). Swapping an unfolded
        # model.q4nx under a built kernel set would otherwise run and return
        # plausible garbage. See spec.py's _granite_scale_check.
        d["attention_multiplier"] = spec.head_dim ** -0.5
    return d


GEN_KERNELS = "designs/dense/gen_kernels.py"      # the design's kernel-TU generator (export_qwen36_kernels.py runs it per spec)
KERNEL_SOURCES = [
    "designs/dense/*.py", "designs/dense/*.h",
    "designs/gemv_q4/gemv_q4.h", "designs/gemv_q4/gemv_tab.h", "designs/gemv_q4/gemv_q4_prep_rt.cc",
    "designs/gemv_q4/gemv_q4_prep_f32_rt.cc",
    "designs/attn/*.cc", "designs/attn/*.h",
    "designs/ln/ln.h", "designs/ln/*.cc", "designs/ln/ln.py", "designs/lin_layer/ln_nr.cc",
    "designs/lm_head_q4/*.py",
    "designs/lm_head_q8/*.py", "designs/lm_head_q8/*.h", "designs/lm_head_q8/*.cc",
    "designs/dxl/*.py", "designs/dxl/*.cc", "designs/dxl/*.h",
    "designs/gptoss/gx_rows.h", "designs/gemv_q4/gemv_mx4.h",
    # the block prefill route's GEMM (gemm_route); dx_attn.py is already in designs/dense/*.py
    "designs/gemm_q4_prefill/*.py", "designs/gemm_q4_prefill/*.cc", "designs/gemm_q4_prefill/*.h",
    "designs/gemm_bfp16/*.py", "designs/gemm_bfp16/*.cc",
    "designs/attn_block/attn_gemm.py", "../npu_offload/gemm_rtp/gemm_pretiled.py", "../npu_offload/gemm_rtp/npue.py",
    "designs/attn_fa/attn_fa.py", "designs/attn_fa/attn_fa.cc",
    "designs/dit_fa/dit_fa.py", "designs/dit_fa/fa_dit.cc",
    # the 8-bit prefill route (dit_route): the GEMM design, its microkernel and the layout its weights are packed to
    "designs/dit_gemm/dit_gemm.py", "designs/dit_gemm/mm_dit.cc", "designs/dit_gemm/pack.py",
    "include/vecmath.h", "include/scalar_fp.h", "ironutil.py", "build_design.py",
]
KERNEL_SOURCES_Q8 = ["designs/gemv_q4/gemv_q8.h"]
Q8_ROLES = frozenset({"attn", "ffn"})     # the only two roles a dense layer has
