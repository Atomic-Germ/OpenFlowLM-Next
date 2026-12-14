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

from dataclasses import dataclass

from . import gguf as GGUF
from .catalogue import LIMITS, OpRangeError, check_buffer_args, require
from .qwen36moe import ATTN_LMAX  # Path A: the widest attention GEMM stream (window chunk)
from .qwen36moe import (BAND_ROWS, CHUNK, ELEM, GEMM_T, MB, _op_index, band_bytes, chunk_bytes, core_l1,
                        down_split, norm_split, q4_bytes, proj_op, q4_chunks, mixed_check, quant_check,
                        require_gemv, role_bytes, roundup, tab_bytes)
from .spec import DENSE, DENSE_LOCAL, DENSE_LOCAL_SHARED, DENSE_SHARED, ModelSpec


def _kv_shared(spec: ModelSpec) -> bool:
    """A layer kind with no K/V projection of its own: it attends over an earlier
    layer's cache (Gemma 4 E-series). The recipe hands dense one kind at a time."""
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
    AD_OUT2S: tuple          # the down pieces' output regions in piece order (AD_OUT2S[0] = AD_OUT2)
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
    ROPE_IL: bool                                                   # interleaved RoPE pairs (llama.cpp's NORM archs)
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
    # Gemma 4 (OPEN-FAMILY-GEMMA4); the defaults are every other family, whose flags then
    # stay off the build line (dx.py / attn_flags), so their kernels compile byte for byte as before
    VNORM: int = 0                                                  # attn.h ATTN_VNORM: weightless RMSNorm on V
    SCALE: float = 0.0                                              # attn.h ATTN_SCALE; 0 = 1/sqrt(HD)
    ROPE_PAIR: int = 0                                              # attn.h ATTN_ROPE_PAIR; 0 = ROT/2
    QLOCAL: int = 0                                                 # attn.h ATTN_QLOCAL: a core keeps only its q heads
    PTAB_CS_OFF: int = 512                                          # where cos / sin sit in the position record
    KV_SHARED: bool = False                                         # no k / v projection, attend over another layer's cache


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
# OPEN-PREFILL-GEMM8: the 8-bit route's block (designs/dit_gemm streams are built per M)
DIT_T = 1024
# the same with no q/k norm: the rotation alone (attn_block.prep "rope")
BLOCK_ATTN_ROPE = ("k2",)
# families whose block attention is one causal flash-attention dispatch a block (OPEN-PREFILL-ATTN-FA,
# designs/attn_fa: head dim 64, full rotary, no q/k norm, no gate, no window), by measurement
# against their host attention
BLOCK_ATTN_FA = ("granite",)
# Q as a bf16 hi / lo pair; AF_QSPLIT=0 exports the single-bf16 Q experiment (its own kernel set)
AF_QSPLIT = os.environ.get("AF_QSPLIT", "1") != "0"# families whose q/k/v projections carry a per-channel bias. Like the post-RoPE norm this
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
    """The attention element: half a KV cache row (KVH * HD bf16). With ONE kv head the
    half row is too narrow for an fp32 head, so the element is the whole [K_t | V_t] row."""
    if spec.num_kv_heads == 1:
        return spec.head_dim * 4
    return spec.num_kv_heads * spec.head_dim * 2


def _ptab_cs_off(spec: ModelSpec) -> int:
    """Where [cos | sin] start: 512, unless that straddles two attention elements --
    then the next element boundary. With one kv head attn.h reads across elements."""
    e_a = attn_elem(spec)
    if (spec.num_kv_heads != 1
            and 512 // e_a != (512 + 4 * spec.rotary_dim - 1) // e_a):
        return roundup(512, e_a)
    return 512


def _ptab_row(spec: ModelSpec) -> int:
    """One position record: [pos i32 @0][nf i32 @4][cos f32[ROT/2] @cs][sin @cs + 2*ROT]."""
    if spec.num_kv_heads == 1:
        return roundup(max(1024, 512 + 4 * spec.rotary_dim), attn_elem(spec))
    e_a = attn_elem(spec)
    return max(1024, e_a, roundup(_ptab_cs_off(spec) + 4 * spec.rotary_dim, e_a))


def _ptab_check(spec: ModelSpec, e_a: int) -> None:
    """Every family until Qwen2.5-3B had a record exactly one element wide, so the design
    read cos / sin at a fixed offset into the one element it acquired. At 2 kv heads and
    head dim 128 the element is 512 B and the record 1024, which would have desynchronised
    the whole stream by an element. attn.h's ATTN_PTAB_SPLIT covers the case; these are its
    limits."""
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


def pool_quant(spec: ModelSpec) -> str:
    """The pool's q4 chunk layout; mixed q8 specs retain the ordinary q4 base layout."""
    return "q4_1_f32" if spec.quant == "q4_1_f32" else "q4_1"


def _check(spec: ModelSpec) -> None:
    n = cores_for(spec)
    if spec.family not in DENSE_FAMILIES:
        raise OpRangeError(f"dense recipe given a {spec.family!r} spec")
    if spec.activation not in ("silu", "gelu_tanh"):
        raise OpRangeError(f"dense: activation {spec.activation!r} (silu | gelu_tanh)")
    if spec.has_local and spec.sliding_window <= 0:
        raise OpRangeError("dense: dense_local layers need a positive sliding_window")
    if spec.quant == "q4_1_f32":
        pass
    else:
        quant_check(spec, "dense")
    mixed_check(spec, "dense", ("attn", "ffn"))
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
        require("attn_gemma4", head_dim=spec.head_dim, num_heads=spec.num_heads,
                num_kv_heads=spec.num_kv_heads, rotary_dim=spec.rotary_dim,
                kv_shared=_kv_shared(spec))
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
    require("lm_head_q4", K=spec.hidden, vocab=lm_rows(spec))


L1_BUDGET = 60 * 1024      # a main core's 64 KB data memory less IRON's own bookkeeping
STACK = 0x1800


def _x_fifo_depth(spec: ModelSpec) -> int:
    """The dense design's x-fifo depth (dx.py `of_x`): the largest activation acquire in
    4 KB x elements -- xn (hidden) and xm (hidden) are acquired whole, og (attn_q_width)
    when it fits two elements. The layer_x designs stream the x and keep the fifo at 2,
    which is `core_l1`'s default; the dense design acquires the whole xn, so its depth is
    `max(2, XN_ELEMS, OG_ELEMS, XM_ELEMS)` and the dense recipe must pass it or the L1 check
    under-counts the fifo (hidden 5120 -> 3 elements -> 4 KB the formula used to miss).
    """
    return max(2, roundup(spec.hidden * 2, ELEM) // ELEM,
               roundup(spec.attn_q_width * 2, ELEM) // ELEM)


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
        if not pieces or sum(pieces) != spec.intermediate:
            raise OpRangeError(f"dense: DENSE_DOWN_SPLIT={forced!r} must be widths that sum "
                               f"to the FF ({spec.intermediate})")
        return pieces
    ch = chunk_bytes(pool_quant(spec))
    stack = 0x1400 if pool_quant(spec) == "q4_1_f32" else STACK
    return down_split(spec, ch, stack, _x_fifo_depth(spec))


def per_call(spec: ModelSpec) -> int:
    """Chunks per weight element: 2 (10 KB, as the MoE designs) unless the widest activation table
    leaves no room for two of them beside the x elements -- then 1 (Llama 3 8B: K = 14336 -> 32 KB).

    The widest table is the widest activation the main cores prepare: with the down GEMV
    split (down_split) that is the widest PIECE of the FF, not the FF itself -- which is
    what lets a family with an FF of 17408 (Qwen3-14B) build on a core whose L1 holds 60 KB.
    """
    wide = max(spec.hidden, spec.attn_q_width, *(_ffn_split(spec) or (spec.intermediate,)))
    ch = chunk_bytes(pool_quant(spec))
    # Gemma 3 12B's f32-scale twin is 768 B over physical tile memory with
    # the ordinary 6 KiB stack. The generated main-core body fits the 5 KiB
    # stack used by dx.py for f32 builds, retaining the 4 KiB safety margin.
    stack = 0x1400 if pool_quant(spec) == "q4_1_f32" else STACK
    x_elems = _x_fifo_depth(spec)
    for pc in (2, 1):
        if core_l1(tab_bytes(wide), 2 * BAND_ROWS, 0, pc, ch, stack, x_elems) <= L1_BUDGET:
            cap = (spec.extra or {}).get("per_call")
            return min(pc, int(cap)) if cap else pc
    raise OpRangeError(f"dense: a {wide}-wide activation table does not leave room for the streams in a core's L1")


# ---- the fast attention path's knobs live in recipes/attnknobs.py (shared with the
# MoE / Qwen3.5 recipe, which compiles the same attn.h); re-exported here because the
# dense recipe is where they were first exposed and where cache.py and the tests look.
from .attnknobs import (PROBE_VARS, RB_SUPPORTED, FAST_ATTENTION, MAX_ATTN_CORES,  # noqa: E402,F401
                        fast_attention, attn_cores, knobs as attn_knobs,
                        kvslice as attn_kvslice, dxl_kvslice)
from .attnknobs import probe_env as attn_knobs_probe_env

# The dense recipe's own probe variables. They change the COMPILED kernel, so they
# belong in the build key (recipes/cache.py reads probe_env() off the family module):
#   DENSE_DOWN_SPLIT  "4096+5632" -- force the down GEMV's K pieces on a width whose
#                    FF fits whole, so the split can be compared against the whole path
#                    on a model that is already tested end to end.
#   DENSE_NORM_SPLIT  "1" -- force the streaming norm helper (the same, for the norm).
DENSE_PROBE_VARS = ("DENSE_DOWN_SPLIT", "DENSE_NORM_SPLIT")


def probe_env() -> dict[str, str]:
    """The probe variables that are set, for the build key: the attention ones and the
    dense ones. A probe build must not share a key with a real one -- that is how a probe
    would ship as if it were a model."""
    env = dict(attn_knobs_probe_env())
    for k in DENSE_PROBE_VARS:
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env

# OPEN-DECODE-STREAM: families measured on dx's memtile weight ring and early weight issue (bit-identical).
STREAM_MEASURED: tuple[str, ...] = ("granite",)
WRING_DEPTH = 16


def stream_knobs(spec: ModelSpec) -> tuple[int, bool]:
    """(memtile ring depth in weight elements, 0 = shim straight to the core; early weight issue)."""
    on = spec.family in STREAM_MEASURED and not spec.sandwich_norms and spec.quant == "q4_1"
    ring = int(os.environ.get("DX_WRING", WRING_DEPTH if on else 0))
    order = os.environ.get("DX_WORDER", "1" if on else "0") == "1"
    if order and spec.sandwich_norms:
        raise OpRangeError("dense: DX_WORDER covers the plain norm sequence only")
    return ring, order


# OPEN-DECODE-ONE-CONTEXT-DENSE: families whose final norm + head run as dx's second stream (bit-identical tail).
ONE_CTX_MEASURED: tuple[str, ...] = ("granite",)


def one_context(spec: ModelSpec) -> bool:
    forced = os.environ.get("DX_ONECTX")
    on = forced == "1" if forced is not None else spec.family in ONE_CTX_MEASURED
    return on and spec.quant == "q4_1" and not spec.sandwich_norms and not qkv_bias(spec)


def geometry(spec: ModelSpec) -> DenseGeometry:
    n = cores_for(spec)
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
    return DenseGeometry(
        N_CORES=n, HID=hid, FF=ff, NH=nh, KVH=kvh, HD=hd, ROT=spec.rotary_dim, GATE=spec.attn_gate,
        QKNORM=spec.qk_norm, QKNORM_POST=spec.qk_norm and spec.family in QKNORM_POST_ROPE,
        QKVB=qkv_bias(spec),
        PTAB_ELEMS=_ptab_row(spec) // e_a, PTAB_CS_ELEM=1 if kvh == 1 else _ptab_cs_off(spec) // e_a,
        EPS=spec.norm_eps, ACT=spec.activation, SANDWICH=spec.sandwich_norms,
        WINDOW=spec.sliding_window if spec.has_local else 0, ROPE_IL=spec.rope_interleaved,
        PER_CALL=pc, CALL_BYTES=pc * ch,
        QW=qw, KVW=kvw,
        Q_PC=qw // BAND_ROWS // n, KV_PC=kvw // BAND_ROWS // n, O_PC=hid // BAND_ROWS // n,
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
        PTAB_CS_OFF=_ptab_cs_off(spec), KV_SHARED=_kv_shared(spec),
    )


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
    # one output region per down piece (the first is `out2`, and the lone region carries the
    # whole down output when the FF fits a core unsplit)
    npieces = len(G.DOWN_SPLIT) or 1
    piece_names = ["out2"] + [f"out2_{i}" for i in range(1, npieces)]
    for name, size in (("xn", G.XN_ELEMS * ELEM), ("q", G.QW * 4), ("kvn", 2 * G.KVW * 4), ("og", G.QW * 2),
                       ("out", hid * 4), ("res", hid * 4), ("xm", G.XM_ELEMS * ELEM), ("h", G.H_ELEMS * ELEM),
                       *[(nm, hid * 4) for nm in piece_names],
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
        off += role_bytes(spec, role, rows, cols)
    pool_bytes = roundup(off, MB)
    kv_row = 4 * G.KVW                        # [K_t | V_t] bf16
    ptab_row = _ptab_row(spec)
    band = band_bytes(hid, pool_quant(spec))
    bands = lm_rows(spec) // BAND_ROWS
    return DenseLayout(
        CD_LNW=c["lnw"], CD_POSTLN=c["postln"], CD_META=c["meta"], CD_PREFFN=c["preffn"], CD_POSTFFN=c["postffn"],
        CD_QB=c["qb"], CD_KB=c["kb"], CD_VB=c["vb"], CD_BYTES=cd_bytes,
        AD_XN=a["xn"], AD_Q=a["q"], AD_KVN=a["kvn"], AD_OG=a["og"], AD_OUT=a["out"], AD_RES=a["res"], AD_XM=a["xm"],
        AD_H=a["h"], AD_OUT2=a["out2"], AD_OUT2B=a[piece_names[1]] if len(piece_names) > 1 else a["junk"],
        AD_OUT2S=tuple(a[nm] for nm in piece_names), AD_JUNK=a["junk"], AD_T=a["t"], AD_T2=a["t2"],
        AD_BYTES=ad_bytes,
        POOL_Q=p["q"], POOL_K=p["k"], POOL_V=p["v"], POOL_O=p["o"], POOL_UP=p["up"], POOL_GATE=p["gate"],
        POOL_DOWN=p["down"], POOL_BYTES=pool_bytes,
        KV_ROW=kv_row, PTAB_ROW=ptab_row, MAX_CTX=max_ctx, KV_BYTES=max_ctx * kv_row, PTAB_BYTES=max_ctx * ptab_row,
        LMHEAD_POOL_BYTES=roundup(roundup(bands, n) * band, MB), LMHEAD_BANDS=bands, LMHEAD_BAND_BYTES=band,
        ELN=eln, E_A=e_a,
    )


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
    if G.ROPE_IL:                                         # same: interleaved RoPE pairs (the NORM archs)
        flags.append("-DATTN_ROPE_IL=1")
    if G.VNORM:                                           # Gemma 4 (OPEN-FAMILY-GEMMA4); same: only a family that has them sees these flags
        flags.append("-DATTN_VNORM=1")
    if G.SCALE:
        flags.append(f"-DATTN_SCALE={G.SCALE!r}f")
    if G.ROPE_PAIR:
        flags.append(f"-DATTN_ROPE_PAIR={G.ROPE_PAIR}")
    if G.QLOCAL:
        flags.append("-DATTN_QLOCAL=1")
    if G.PTAB_ELEMS > 1:                                 # the position record spans two elements
        flags.append("-DATTN_PTAB_SPLIT=1")
    if G.PTAB_CS_OFF != 512:                             # cos / sin moved to an element boundary
        flags.append(f"-DATTN_PTAB_CS_OFF={G.PTAB_CS_OFF}")
    if G.KV_SHARED:                                      # no k / v projection
        flags.append("-DATTN_KV_SHARED=1")
    for k, v in probe_env:
        if k not in ("ATTN_RB", "ATTN_FAST"):             # RB is in the flags above via G.RB; FAST picks G itself.
            flags.append(f"-D{k}={v}")                    # In the build key -- recipes/cache.py.
    return flags


def qkv_segments(G: DenseGeometry, L: DenseLayout, c: int, bb: int) -> list[tuple[int, int, int, int]]:
    """Main core c's q|k|v bands as (pool offset, bytes, act offset, bytes) runs in stream
    order; `bb` is one K = hidden band's bytes. A KV-shared layer has q only."""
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
    L, G = layout(spec), geometry(spec)
    hid, ff = spec.hidden, spec.intermediate
    pre = "model.layers.{l}."
    # Granite's attention_multiplier is folded into q_proj at conversion time; a raw
    # GGUF is NOT folded, so the plan carries the fold as a `scale` and the engine
    # applies it only to a GGUF source (a container is already folded).
    q_op = proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_Q, G.QW, hid, hid)
    _fold = spec.extra.get("granite_attention_multiplier")
    if _fold and abs(float(_fold) - spec.head_dim ** -0.5) > 1e-12:
        # only on the op that APPLIES it: the GGUF-direct (f32-law) plan packs a raw
        # GGUF's weights; a q4nx container was folded by q4nx-build and must not be
        # scaled again. manifest.cpp refuses the field anywhere else, on purpose.
        if q_op["op"] == "std_perm_gguf":
            q_op["fold"] = float(_fold) / (spec.head_dim ** -0.5)
    kv = [] if G.KV_SHARED else [
        proj_op(spec, "attn", pre + "self_attn.k_proj.weight", L.POOL_K, G.KVW, hid, hid),
        proj_op(spec, "attn", pre + "self_attn.v_proj.weight", L.POOL_V, G.KVW, hid, hid),
    ]
    kn = [] if G.KV_SHARED else [
        {"op": "put", "tensor": pre + "self_attn.k_norm.weight", "dst": L.CD_META + G.HD * 2, "cap": G.HD * 2},
    ]
    one = {
            "pool": [
                q_op,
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
        "lm_head": {"pool_bytes": L.LMHEAD_POOL_BYTES,
                    "ops": [{"op": "std_perm_gguf" if spec.reads_gguf else "std_perm",
                             "tensor": "lm_head.weight", "dst": 0,
                              "nch": q4_chunks(lm_rows(spec), hid, pool_quant(spec)), "in_dim": hid}]},
        "embed": {"tensor": "model.embed_tokens.weight", "dim": hid,
                  # Gemma3's container pre-scales the table by sqrt(hidden) at conversion;
                  # a GGUF's token_embd is raw, so the engine applies it here.
                  **({"scale": hid ** 0.5} if spec.reads_gguf and spec.family == "gemma3" else {})},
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
    # A projection streamed at q8 has no route: the GEMM dequantises the q4_1 band law only
    # (OPEN-PREFILL-BATCH), so such a spec keeps exactly the sequential manifest it had.
    if any(spec.quant_of(r) == "q8" for r in Q8_ROLES):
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
    # The attention dispatch (designs/dense/dx_attn.py) has no q/k/v bias stream and acquires
    # a one-element position record, and refuses at build time otherwise -- so Qwen2 (both)
    # keeps the sequential route rather than failing its export on dx_attn.
    if G.QKVB or G.PTAB_ELEMS > 1:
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
    # Not under AG16=1 (below): its kernels take a 16-row B tile, but the engine does not read
    # attn_block.n_tile and block_host.cpp tiles K^T and V by (64, 32), so a K2 export would pair
    # the two layouts. Without a prep it keeps its dxB route until the engine packs n_tile 16.
    elif (spec.family in BLOCK_ATTN_ROPE and not spec.qk_norm and not spec.attn_gate and not qkv_bias(spec)
            and os.environ.get("AG16") != "1"):
        prep = "rope"
    # without a prep the engine never reads it, and its products need not even tile (Granite's 5 row blocks)
    if prep and set(spec.layer_types) == {DENSE} and ag_m % 256 == 0 and spec.head_dim % 64 == 0:
        attn_block = {"m": ag_m, "hd": spec.head_dim, "l_max": ATTN_LMAX, "args": ag_args,
                      "kernels_s": {str(Lw): f"ag_s{Lw}" for Lw in ag_tiers},
                      "kernels_pv": {str(Lw): f"ag_pv{Lw}" for Lw in ag_tiers}, "prep": prep}
    attn_fa = None
    # AF_LMAX narrows the windows for an experimental export; a longer window then takes the host attention
    fa_tiers = list(range(256, min(ATTN_LMAX, max_ctx, int(os.environ.get("AF_LMAX", ATTN_LMAX))) + 1, 256))
    if (spec.family in BLOCK_ATTN_FA and not attn_block and set(spec.layer_types) == {DENSE} and T == 256
            and spec.head_dim == 64 and spec.rotary_dim == spec.head_dim and not spec.qk_norm and not spec.attn_gate
            and spec.num_heads % 4 == 0 and fa_tiers):
        attn_fa = {"hd": 64, "l_max": fa_tiers[-1], "q_head": 4096 * (9 if AF_QSPLIT else 5), "qsplit": AF_QSPLIT,
                   "kernels": {str(Lw): f"af{Lw}" for Lw in fa_tiers}}
        # OPEN-PREFILL-GLUE-PREP: the bfp16 route's rope, Q packing and cache write as one more stream of the same
        # context (Q hi / lo only); n_pad is the qkv GEMM's padded width, the c-tiled y it reads
        if AF_QSPLIT:
            attn_fa["prep"] = {"kernel": "afp", "n_pad": -(-(qw + 2 * kvw) // BFP16_ROWS) * BFP16_ROWS}
    plans = pack_plan(spec)["layer_types"]
    shapes: set[tuple[int, int]] = set()

    def ctx(N: int, K: int) -> str:
        # gemm_q4_prefill tiles N into 256-row blocks (4 rows x 64-row bands) and reads K as
        # 256-wide band groups, so both dims are multiples of 256 or the design will not build.
        if N % 256 or K % 256:
            raise OpRangeError(f"gemm route: [{N}, {K}] is not a multiple of 256 in both dims")
        shapes.add((N, K))
        return f"gemm_n{N}_k{K}"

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
                                   "build_dir": f"attn_fa/build_l{Lw}_h{spec.num_heads}_kv{spec.num_kv_heads}{sfx}",
                                   "env": {"AF_L": str(Lw), "AF_HEADS": str(spec.num_heads),
                                           "AF_KV_HEADS": str(spec.num_kv_heads), "AF_KV_LD": str(L.KV_ROW // 2),
                                           "AF_MAX_ROWS": str(max_ctx), "AF_QSPLIT": str(int(AF_QSPLIT))}}
        if "prep" in attn_fa:
            out["kernels"]["afp"] = {"context": "af", "insts": "afp/insts.bin", "build": "afp"}
            out["builds"]["afp"] = {"design": "attn_fa/attn_fa.py",
                                    "build_dir": f"attn_fa/build_prep_h{spec.num_heads}_kv{spec.num_kv_heads}{sfx}",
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
        # AG_M is a compile-time knob of the design, so it belongs in the build
        # dir name: two dense specs whose head config gives a different ag_m
        # need different kernels, and without this they shared one directory
        # and one overwrote the other's xclbin. The qwen36moe recipe already
        # spelled it this way.
        msfx = "" if ag_m == 2048 else f"_m{ag_m}"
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
        # D4 (observer brief 2026-10-01): an experimental n=16 / cols=8 family where BOTH
        # products share one xclbin (n=16 with cols=8 tiles N=128 (pv) and every L tier
        # (s)), so the block's chunk loop never switches hardware context between the
        # scores and pv dispatches (~2.5 ms each today). Off by default: AG16=1 swaps
        # the two-context set above for the unified one -- the canonical export is unchanged.
        if os.environ.get("AG16") == "1":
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
        name = f"gemm_n{N}_k{K}"
        out["contexts"].setdefault("gemm", f"{name}/final.xclbin")
        out["kernels"][name] = {"context": "gemm", "insts": f"{name}/insts.bin", "build": name}
        out["globals"][f"gemm_x_k{K}"] = K * T * 2      # bf16, pre-tiled [K, T]
        out["globals"][f"gemm_y_n{N}"] = N * T * 4      # f32 [N, T]
        out["builds"][name] = {"design": "gemm_q4_prefill/gemm_q4_prefill.py",
                               "build_dir": f"gemm_q4_prefill/build_n{N}_k{K}_t{T}",
                               "env": {"GQP_N": str(N), "GQP_K": str(K), "GQP_T": str(T)}}
    dit = dit_route(spec, out, plans)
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
        # Keep the measured GEMM8 scope when another family gains block attention.
        # In particular, K2's new rope-only products do not validate its DIT route.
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
BFP16_ROWS = 1024       # gemm_bfp16's n * 8 columns: a weight's rows are padded to a whole number of these


def bfp16_route(spec: ModelSpec, max_ctx: int = 4096) -> dict | None:
    """`gemm_route`'s five steps on gemm_bfp16, as the `bfp16` variant of the route (the user picks it with
    OFLM_OPEN_PREFILL_MODE=bfp16), plus its contexts / kernels / globals / builds; None when the spec has no q4_1
    route or its family is not in BFP16_FAMILIES."""
    if spec.family not in BFP16_FAMILIES:
        return None
    base = gemm_route(spec, max_ctx)
    if not base:
        return None
    T = GEMM_T
    plans = pack_plan(spec)["layer_types"]
    out: dict = {"contexts": {}, "kernels": {}, "globals": {}, "builds": {}, "layer_types": {}}
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""
    names = {"gqkv3_w": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
             "go_w": ["self_attn.o_proj.weight"], "ggate_w": ["mlp.gate_proj.weight"],
             "gup_w": ["mlp.up_proj.weight"], "gdown_w": ["mlp.down_proj.weight"]}
    for lt, gb in base["layer_types"].items():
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
        glu = spec.activation == "silu" and ff % 512 == 0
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
            env = {"GB_M": str(T), "GB_K": str(K), "GB_N": str(n_pad)}
            x, y, opt, tag = f"gbfp_x_k{K}", f"gbfp_y_n{n_pad}", {}, ""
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
    lm_set = "lm_head_q4_f32" if f32 else "lm_head_q4"
    out = {
        "contexts": {"dx": f"{dx_set}/final.xclbin", "ln": "ln/final.xclbin", "lm": f"{lm_set}/final.xclbin"},
        "kernels": {"ln": {"context": "ln", "insts": "ln/insts.bin", "build": "ln"},
                    "lm": {"context": "lm", "insts": f"{lm_set}/insts.bin", "build": lm_set}},
        "layer_types": {},
        "tail": [{"op": "run", "kernel": "ln", "args": ["xres", "zero", "normw", "xresf", "hn"]},
                 {"op": "run", "kernel": "lm", "args": ["lmpool", "hn", "logits"]}],
        "globals": {"xres": spec.hidden * 4, "zero": spec.hidden * 4, "normw": spec.hidden * 2,
                    "xresf": spec.hidden * 4, "hn": spec.hidden * 2, "logits": lm_rows(spec) * 4,
                    "lmpool": L.LMHEAD_POOL_BYTES},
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
    # The block-prefill GEMM route (gemm_q4_prefill / attn_block) reads the pool's 5120 B
    # bf16-scale chunks by a hardcoded law; the GGUF-direct pool is 6144 B f32-scale, so a
    # f32-scale kernel set must NOT advertise it -- the engine then prefills through step()
    # (decode-as-prefill), which is exact. BUILDING THE f32 TWINS of those GEMMs is the way
    # to bring the route back (its GQD_CHUNK_BYTES / scale loads need the SCALES_F32 variant).
    r = None if f32 else gemm_route(spec, max_ctx)
    if r:
        for k in ("contexts", "kernels", "globals"):
            out[k].update(r[k])
        for lt, gb in r["layer_types"].items():
            out["layer_types"][lt]["gemm_block"] = gb
        for name, types in r.get("variants", {}).items():
            for lt, gb in types.items():
                out["layer_types"][lt].setdefault("gemm_block_variants", {})[name] = gb
        bf = bfp16_route(spec, max_ctx)
        if bf:
            for k in ("contexts", "kernels", "globals"):
                out[k].update(bf[k])
            for lt, gb in bf["layer_types"].items():
                out["layer_types"][lt].setdefault("gemm_block_variants", {})["bfp16"] = gb
    rr = None if f32 else rows_route(spec)
    if rr:
        out["contexts"].update(rr["contexts"])
        out["kernels"].update(rr["kernels"])
        out["rows"] = rr["rows"]
    sec = GGUF.section(spec, max_ctx, programs)
    if sec:
        # The GGUF-direct view: the SAME q4_1 builds and chunk law, with the pack ops in
        # their GGUF-reading form (std_perm_gguf). The engine swaps this section in for a
        # model that ships model.gguf; no f32-scale twins are built any more.
        out["gguf"] = sec
    return out


ROWS_FAMILIES = ("k2", "granite")
ROWS_L = 4
# The L-row head as tile jobs on dxl's own cores (OPEN-DXL-HEAD): no lmhl context, the host takes the argmax. On by
# default (clean unit: 3.7-4.7% faster Uno in every cell); DXL_HEAD_FOLD=0 at export keeps lmhl.
HEAD_FOLD_FAMILIES = ("granite",)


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


def builds(spec: ModelSpec) -> dict[str, dict]:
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
    }
    if one_context(spec):
        b["dxh"] = {"design": "dense/dx.py", "build_dir": f"dense/build_{spec.family}_h{spec.hidden}{sfx}_head",
                    "env": {"DX_HEAD": "1"}}
    r = gemm_route(spec)
    if r:
        b.update(r["builds"])
        bf = bfp16_route(spec)
        if bf:
            b.update(bf["builds"])
    rr = rows_route(spec)
    if rr:
        b.update(rr["builds"])
    return b


def manifest_layout(spec: ModelSpec, max_ctx: int) -> dict:
    L = layout(spec, max_ctx)
    return {"hidden": spec.hidden, "vocab": lm_rows(spec), "real_vocab": spec.real_vocab,
            "chunk_bytes": chunk_bytes(pool_quant(spec)), "pool_bytes": L.POOL_BYTES,
            "lmhead_pool_bytes": L.LMHEAD_POOL_BYTES,
            "kv_row": L.KV_ROW, "ptab_row": L.PTAB_ROW, "rotary_dim": spec.rotary_dim, "rope_theta": spec.rope_theta,
            "rope_inv_freq": spec.rope_inv_freq(),          # the global table's short/base table; each ptab
            # global carries its own (both tables, for a longrope family -- see programs())
            # The pairing law the NPU rope does NOT bake into the table: the table itself is
            # pair-ordered [cos ROT/2 | sin ROT/2] under both laws, so the host half (and any
            # later block-attention prep) reads the law from here. Older manifests have no
            # key, which the engine reads as half-split.
            "rope_pairing": "interleaved" if spec.rope_interleaved else "half-split"}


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
        #
        # Both spellings are accepted, because the same kernel set now serves a
        # folded container AND a raw (unfolded) GGUF: the GGUF's q_proj is scaled
        # at pack time by the plan's `scale`.
        d["attention_multiplier"] = [spec.head_dim ** -0.5,
                                     spec.extra.get("granite_attention_multiplier",
                                                    spec.head_dim ** -0.5)]
    return d


GEN_KERNELS = "designs/dense/gen_kernels.py"      # the design's kernel-TU generator (export_qwen36_kernels.py runs it per spec)
KERNEL_SOURCES = [
    "designs/dense/*.py", "designs/dense/*.h",
    "designs/gemv_q4/gemv_q4.h", "designs/gemv_q4/gemv_tab.h", "designs/gemv_q4/gemv_q4_prep_rt.cc",
    "designs/gemv_q4/gemv_q4_prep_f32_rt.cc",
    "designs/attn/*.cc", "designs/attn/*.h",
    "designs/ln/ln.h", "designs/ln/*.cc", "designs/ln/ln.py", "designs/lin_layer/ln_nr.cc",
    "designs/lm_head_q4/*.py",
    # the block prefill route's GEMM (gemm_route); dx_attn.py is already in designs/dense/*.py
    "designs/gemm_q4_prefill/*.py", "designs/gemm_q4_prefill/*.cc", "designs/gemm_q4_prefill/*.h",
    "designs/gemm_bfp16/*.py", "designs/gemm_bfp16/*.cc",
    "designs/attn_block/attn_gemm.py", "../npu_offload/gemm_rtp/gemm_pretiled.py", "../npu_offload/gemm_rtp/npue.py",
    "designs/attn_fa/attn_fa.py", "designs/attn_fa/attn_fa.cc",
    # the 8-bit prefill route (dit_route): the GEMM design, its microkernel and the layout its weights are packed to
    "designs/dit_gemm/dit_gemm.py", "designs/dit_gemm/mm_dit.cc", "designs/dit_gemm/pack.py",
    "include/vecmath.h", "include/scalar_fp.h", "ironutil.py", "build_design.py",
]
KERNEL_SOURCES_Q8 = ["designs/gemv_q4/gemv_q8.h"]
Q8_ROLES = frozenset({"attn", "ffn"})     # the only two roles a dense layer has
