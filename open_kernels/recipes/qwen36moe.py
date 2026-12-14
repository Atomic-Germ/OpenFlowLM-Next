"""The Qwen3.5 / Qwen3.6-MoE recipe: ModelSpec -> everything the whole-layer
designs (designs/layer_x/lx.py, ax.py), the packers and the driver need.

    Layout   the byte layouts of consts / act / state / kv / ptab / pool (designs/layer_x/layout.py)
    Common   the main-core geometry shared by both layer types (designs/layer_x/xcommon.py)
    Linear   the linear-attention layer's dispatch geometry (lx.py)
    Attn     the full-attention layer's dispatch geometry (ax.py)
    pack_plan  which tensor lands at which offset in which chunk order (pool, consts, lm_head)
    programs   the per-layer-type verb sequence the driver runs, and the tail
    builds     the kernel sets to build (design source + compile-time knobs)

Everything is arithmetic on the spec except what the catalogue pins: the
helper-core placement, the shim budget and the 16 KB program memory are
properties of the two hand-placed designs, so `recipe()` checks the spec
against the catalogue's validated points and refuses anything else.

The 27B numbers this reproduces byte-for-byte are frozen in
specs/open-engine/tests/test_recipe_layout.py; a change here that moves an
offset fails that test before it reaches a build.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from . import gguf as GGUF
from .catalogue import LIMITS, OpRangeError, check_buffer_args, require
from .attnknobs import knobs as attn_knobs, probe_env as _attn_probe_env
from .spec import FULL, LINEAR, QUANT_FORMATS, ModelSpec


def one_context() -> bool:
    """The decode layer loop as ONE hardware context: the two whole-layer designs merged into
    designs/layer_x/ux.py's four instruction streams over one image (OPEN-DECODE-ONE-CONTEXT).
    On by default; OPEN_LAYER_ONE_CTX=0 at export rolls back to the two-context lx/ax sets.
    A spec the merged image cannot carry stays on two contexts anyway (`merged_image`)."""
    return os.environ.get("OPEN_LAYER_ONE_CTX", "1") != "0"


def merged_image(spec: ModelSpec) -> bool:
    """Whether this spec's layer kernels are the merged image. It needs both layer types, and
    no q8 projection role: ux.py's main-core program has room for ONE GEMV entry (the main
    cores sit at 16256 of 16384 bytes), so a q8 model of the family keeps lx/ax."""
    return one_context() and spec.has_linear and spec.has_full and not spec.q8_roles


def probe_env() -> dict[str, str]:
    """The build key's probe variables (cache.py reads this off the family module). The
    merged-image flavour joins them: it changes what `builds` compiles and what `programs`
    emits, and nothing else in the key can see it, so without this a merged set and an
    lx/ax set would share a key and the second would be skipped."""
    e = dict(_attn_probe_env())
    if one_context():
        e["OPEN_LAYER_ONE_CTX"] = "1"
    return e

# ---- the q4_1 / q8 pool chunk formats (gemv_q4.h, lm_head_q8.h): format constants, not model ones
CHUNK = 5120                 # q4_1: 32 rows x 256 K (8192 values) + bf16 d, m per 32-block
CHUNK_F32 = 6144             # GGUF-direct (spec.quant "q4_1_f32"): the same tile, the fp16
                             # block scales/mins widened EXACTLY to f32 (open_kernels/gguf_pool.py)
CHUNK_VALUES = 8192
CHUNK_ROWS = 32
CHUNK_COLS = CHUNK_VALUES // CHUNK_ROWS   # 256: the k-tile the band law and std_perm both count in
Q8_CHUNK = 8704              # lm_head q8: 8192 int8 + 256 bf16 scales
Q8_CHUNK_F32 = 9216          # GGUF-direct: the same tile with f32 scales
ELEM = 4096                  # one act / x-stream element
BAND_ROWS = 64               # rows per GEMV band (one y element of 64 floats)
PER_CALL = 2                 # chunks per w element
CALL_BYTES = PER_CALL * CHUNK
MB = 1 << 20
POOL_BYTES = 512 * MB        # one layer's weight pool (fixed BO size; the recipe checks it fits)
PTAB_ROW = 1024              # the position record: [i32 pos | i32 nf | ... cos @512 | sin @640]
PTAB_COS, PTAB_SIN = 512, 640
ROUT_IDX_OFF = 1024          # int32 idx[topk] inside the router record (f32 probs first)
DN_RECORD_FLOATS = 512       # the DeltaNet per-head record [k | q | v | decay | beta | pad] (dnx.h)
AB_LANES = 32                # dn_glue.h's kV: the lanes of one alpha/beta W row and of the
                             # accumulator. A model with fewer value heads is ZERO-PADDED to
                             # this width rather than given a narrower vector type, so the
                             # W element stays 64 rows x 32 bf16 = 4 KB (see glue_ab_tile).


def chunk_bytes(quant: str) -> int:
    """The q4 pool chunk bytes for a scale layout: q4nx bf16 (5120) or GGUF-direct f32 (6144)."""
    if quant in ("q4_1", "q4_1_gguf"):     # q4_1_gguf: GGUF-reading ops, same chunk law
        return CHUNK
    if quant == "q4_1_f32":
        return CHUNK_F32
    raise OpRangeError(f"quant={quant!r}: no open q4 pool chunk layout "
                       f"(have q4_1, q4_1_f32)")


def q8_chunk_bytes(quant: str) -> int:
    """The lm_head q8 chunk bytes: q4nx bf16 scales (8704) or GGUF-direct f32 (9216)."""
    if quant in ("q4_1", "q4_1_f32", "q8_0"):
        return Q8_CHUNK
    if quant == "q8_0_f32":
        return Q8_CHUNK_F32
    raise OpRangeError(f"quant={quant!r}: no open q8 pool chunk layout")


# The MoE family's GGUF-direct twin. The expert weights are 3-D tensors
# ([in, n, experts], llama.cpp's ffn_{up,gate,down}_exps), where a container holds
# one flattened [E*n, k] tensor per projection. The pack ops therefore have a GGUF
# source form (`expert_stripes_gguf`, `expert_down_gguf`, pools.cpp) that reads the
# 3-D raster a row at a time and requantizes to the same q4_1 chunks; the
# DESTINATION stripe / down layout, and every kernel that reads it, is unchanged.
# The shared expert is an ordinary projection (std_perm_gguf) and the router needs
# the transpose the container's conversion bakes in.
GGUF_EXPERT_OPS_READY = True


def pool_quant(spec: ModelSpec) -> str:
    """The q4 pool's scale layout: the q4 roles' quant (q4nx bf16, or the
    GGUF-direct f32). The pool is one pool, so one chunk size."""
    for role in ("attn", "ffn", "linear", "linear_out", "experts", "shared"):
        q = spec.quant_of(role)
        if q != "q8":
            return q
    return "q4_1"


def pool_chunk(spec: ModelSpec) -> int:
    """The q4 pool chunk bytes this spec's pool uses.

    The pool's q4 roles carry the scale layout of their own format: the q4nx
    container's bf16 scales (5120 B a chunk) or the GGUF-direct f32 scales
    (6144 B). The manifest states it, and the engine lays the pool out by it --
    so a GGUF-direct twin must state the f32 chunk, not the bf16 one. The
    designs' own tile size (TILE) is the same number: a stream that reads a
    chunk at the bf16 stride reads the wrong bytes out of an f32 pool.
    """
    return chunk_bytes(pool_quant(spec))


def q4_bytes(rows: int, cols: int, quant: str = "q4_1") -> int:
    n = rows * cols
    if n % CHUNK_VALUES:
        raise OpRangeError(f"q4 tensor [{rows}, {cols}] is not a whole number of {CHUNK_VALUES}-value chunks")
    return n // CHUNK_VALUES * chunk_bytes(quant)


def q4_chunks(rows: int, cols: int, quant: str = "q4_1") -> int:
    return q4_bytes(rows, cols, quant) // chunk_bytes(quant)


def band_bytes(K: int, quant: str = "q4_1") -> int:
    """One 64-row band of a K-wide standard-layout matrix: K/128 chunks."""
    return q4_bytes(BAND_ROWS, K, quant)


def per_band(K: int) -> int:
    """Chunks in one band, the GEMV's runtime band law (gemv_q4_pool_group_rt). The kernel
    derives K back from it as 256 * per_band / rs, so this counts CHUNKS, never w elements:
    handing it the element count reads the activation table at half width.

    The count has to be EVEN. At rs = 2 chunk i of a band covers row half i % 2 and k-tile
    i // 2, two chunks per k-tile, so an odd count is a band no walk can consume. K = 2944 --
    the width GPT-OSS's container actually ships -- is the case that made this worth saying:
    band_bytes returns cleanly on it and hands back 23. The refusal is here rather than in a
    catalogue entry so OPEN_KERNELS_UNVALIDATED cannot soften it (OPEN-WIDTH-PAD)."""
    n = band_bytes(K) // CHUNK
    if n % 2:
        raise OpRangeError(f"a {K}-wide band is {n} chunks, an odd count: the rs=2 band law "
                           f"puts two chunks on every k-tile, so a band is always even. "
                           f"K must be a multiple of 256 (K={K} is {K % 256} over)")
    return n


# ---- the per-role weight format (OPEN-QUANT-Q8). A projection the container stores at q8
# is streamed as 16-row half-tiles of its chunks: the same 64-row band, twice the bytes,
# four half-tiles per k-tile instead of two chunks (designs/gemv_q4/gemv_q8.h).
def role_bytes(spec: ModelSpec, role: str, rows: int, cols: int) -> int:
    # a q8 role is twice the q4_1 band; q4_1 and q4_1_f32 (GGUF-direct) use their own chunk layout
    q = spec.quant_of(role)
    if q == "q8":
        return q4_bytes(rows, cols) * 2
    return q4_bytes(rows, cols, q)


def role_chunks(spec: ModelSpec, role: str, rows: int, cols: int) -> int:
    """Pool elements the projection occupies: q4_1 / q4_1_f32 chunks, or q8 half-tiles (twice as many)."""
    q = spec.quant_of(role)
    if q == "q8":
        return q4_chunks(rows, cols) * 2
    return q4_chunks(rows, cols, q)


def quant_check(spec: ModelSpec, who: str) -> None:
    for fmt in spec.quant_map.values():
        if fmt not in QUANT_FORMATS:
            raise OpRangeError(f"{who}: quant={fmt!r}; the gemv templates read q4_1 chunks "
                               f"({CHUNK} B) and q8 chunks ({Q8_CHUNK} B) only")


def mixed_check(spec: ModelSpec, who: str, roles) -> None:
    """A container that MIXES weight formats puts both GEMV bodies on one main core, and
    16 KB of program memory only holds them because the q4_1 pair -- the band into a y
    element and the band into the act scratch -- is folded into ONE entry point with a
    runtime destination (`gemv_q4_gyms`, designs/*/gen_kernels.py). That fold covers the
    q4_1 side only. A spec that puts the dense FFN's up | gate bands at q8 while some
    other role is still q4_1 would need a SECOND fold on the q8 side, so it is refused by
    name rather than half-supported: put `ffn` back to q4_1, or move every role to q8.
    An all-q4_1 or an all-q8 spec never reaches this check's condition."""
    q8 = spec.q8_roles
    left = sorted(r for r in roles if spec.quant_of(r) != "q8")
    if "ffn" in q8 and left:
        raise OpRangeError(f"{who}: quant ffn=q8 with {left} still q4_1 -- a mixed-format main "
                           f"core folds the q4_1 GEMV pair into one entry (gemv_q4_gyms) and has "
                           f"no room for a second fold on the q8 side (16 KB program memory). "
                           f"Set ffn back to q4_1, or every role to q8")


def proj_op(spec: ModelSpec, role: str, tensor: str, dst: int, rows: int, cols: int,
            in_dim: int, chunk0: int | None = None, qgate: str | None = None) -> dict:
    """The pack op for one weight projection: `std_perm` at q4_1 (unchanged), `q8_perm` at
    q8 (twice the pool elements, 16-row half-tiles). `chunk0` is a SOURCE file-chunk offset
    in either format, so the fused [q | gate] split reads the same way.

    `qgate` ("q" | "gate") marks one half of a FUSED q|gate projection read from a GGUF,
    where llama.cpp orders the rows PER HEAD -- [q_head0 | gate_head0 | q_head1 | ...] --
    while the pool wants [all q | all gate]. A container is already in the pool's order,
    so the flag is only emitted for a GGUF source."""
    q = spec.quant_of(role)
    if q in ("q4_1_f32", "q4_1_gguf"):    # both read a GGUF source; the chunk law differs
        pop = "std_perm_gguf"
    elif q == "q8":
        pop = "q8_perm"
    else:
        pop = "std_perm"
    op: dict = {"op": pop, "tensor": tensor, "dst": dst}
    if chunk0 is not None:
        op["chunk0"] = chunk0
    if qgate and pop == "std_perm_gguf":
        op["qgate_rows"] = spec.head_dim          # rows per head-half: the interleave step
        op["qgate_gate"] = qgate == "gate"
    op["nch"] = role_chunks(spec, role, rows, cols)
    op["in_dim"] = in_dim
    return op


def require_gemv(spec: ModelSpec, role: str, K: int, rows_per_core: int, pc: int, rs: int = 2) -> None:
    """The GEMV point this projection needs, from the role's format. A q4_1 role asks
    exactly what it always asked; a q8 one asks the gemv_q8 template at rs 4."""
    if spec.quant_of(role) == "q8":
        require("gemv_q8", K=K, rs=4, rows_per_core=rows_per_core, per_call=pc)
    else:
        require("gemv_q4", K=K, rs=rs, rows_per_core=rows_per_core, per_call=pc)


def tab_bytes(K: int) -> int:
    """gemv_q4_tab_bytes(K) = 2.25 K (gemv_tab.h)."""
    return 2 * K + K // 8 + K // 8


def roundup(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def pad_width(w: int, n_cores: int) -> int:
    """The smallest width at or above w that a pool can actually be built at.

    Two rules have to hold at once and one rounding satisfies both, because
    BAND_ROWS * 8 = 512 is itself a multiple of the chunk's 256 columns:

      * dense.cores_for wants the width divisible by BAND_ROWS * n_cores, or the
        family drops to fewer cores (GPT-OSS's 2880 falls all the way to one);
      * q4_bytes wants rows * cols a whole number of 8192-value chunks, and
        band_bytes(2880) does not - it raises before any core count matters.

    At eight cores -- and at four -- the first rounding implies the second, because
    BAND_ROWS * 8 is 512 and BAND_ROWS * 4 is 256. Below that it does not: rounding
    2880 to BAND_ROWS * 1 left it at 2880, and to BAND_ROWS * 2 gave 2944, which is
    the worst answer available. 2944 passes band_bytes, and then per_band is 23 and
    pack.std_perm is non-injective. So the rounding is to lcm(BAND_ROWS * n_cores,
    CHUNK_COLS), which is the same 512 at eight cores and 256 at one.

    No shipped family needs this: every one of them is already a multiple of 512,
    so pad_width returns their own width unchanged. It exists for GPT-OSS, whose
    2880 satisfies neither rule.

    Padding a width is NOT the same as being able to build the family at it. The
    norm in particular must keep dividing by the model's own width - ln.h divides
    the sum of squares by the width it was COMPILED at (LN_N), so a 3072-wide norm
    over 2880 real channels scales every residual by sqrt(3072/2880), 3.3% high,
    on every layer. See OPEN-WIDTH-PAD for what this does and does not settle.
    """
    return roundup(w, math.lcm(BAND_ROWS * n_cores, CHUNK_COLS))


def ab_lanes(spec: ModelSpec) -> int:
    """Columns of the packed alpha / beta projection: the value-head count rounded up to
    dn_glue's accumulator width. 32 heads (every validated model) is itself."""
    return roundup(spec.lin_value_heads, AB_LANES)


def ab_banks(spec: ModelSpec) -> int:
    """Number of sequential 32-lane AB projections, not a wider vector primitive."""
    return ab_lanes(spec) // AB_LANES

def glue_fills(xn_elems: int, half_outer: bool) -> int:
    """DMA fills the dense glue's `side` channel issues per linear-attention dispatch, for an
    xn of `xn_elems` 4 KB halves. Accumulator-outer (lx.py's original walk) carries every half
    once per accumulator, with that accumulator's tiles for it: 4 fills a half. Half-outer
    carries the half once and then both accumulators' tiles: 3. Then `small` and the conv
    taps."""
    return (3 if half_outer else 4) * xn_elems + 2


class _Alloc:
    """Sequential byte allocator for a buffer layout: name -> offset, in order."""

    def __init__(self):
        self.off: dict[str, int] = {}
        self.n = 0

    def add(self, name: str, size: int, align: int = 1) -> int:
        self.n = roundup(self.n, align)
        self.off[name] = self.n
        self.n += size
        return self.off[name]


@dataclass(frozen=True)
class Layout:
    # consts, linear layer
    C_LNW: int; C_SIDE: int; C_NW: int; C_POSTLN: int; C_RW: int; C_SGW: int; C_WOUT: int; C_BYTES: int
    GLUE_SIDE_BYTES: int
    SIDE_ALPHA: int; SIDE_BETA: int; SIDE_SMALL: int; SIDE_CONV: int     # inside the glue side blob
    # consts, attention layer
    CA_LNW: int; CA_POSTLN: int; CA_META: int; CA_RW: int; CA_SGW: int; CA_BYTES: int
    # act, linear layer
    A_XN: int; A_QKV: int; A_Z: int; A_VEC: int; A_O: int; A_OG: int; A_OUT: int
    A_RES: int; A_XM: int; A_ROUT: int; A_HP: int; A_BYTES: int
    # act, attention layer
    AA_XN: int; AA_QG: int; AA_KVN: int; AA_OG: int; AA_OUT: int
    AA_RES: int; AA_XM: int; AA_ROUT: int; AA_HP: int; AA_BYTES: int
    # state BO (linear layers)
    S_ROWS: int; S_HEAD_BYTES: int; STATE_S_OFF: int; STATE_BYTES: int
    # pool offsets
    POOL_QKV: int; POOL_Z: int
    POOL_Q: int; POOL_K: int; POOL_V: int; POOL_GATE: int; POOL_O: int
    POOL_DOWN: int; POOL_SHARE_UP: int; POOL_SHARE_GATE: int; POOL_SHARE_DOWN: int
    POOL_BYTES: int
    # KV cache / position table
    KV_ROW: int; PTAB_ROW: int; MAX_CTX: int; KV_BYTES: int; PTAB_BYTES: int
    # lm_head
    LMHEAD_POOL_BYTES: int; LMHEAD_BAND_BYTES: int; LMHEAD_BANDS: int
    # element sizes: the norm helper's (HID*2) and the attention helper's (one KV row half)
    ELN: int = 0; E_A: int = 0
    # ffn="dense" only (the qwen35 composition): the FFN's pool block and the two extra act stages
    POOL_FFN_UP: int = 0; POOL_FFN_GATE: int = 0; POOL_FFN_DOWN: int = 0
    A_H: int = 0; A_OUT2: int = 0; AA_H: int = 0; AA_OUT2: int = 0
    # the down pieces' output regions along K (`down_split`), in piece order: A_OUT2S[0] is
    # A_OUT2 (the unsplit output when there is no split); A_OUT2B / AA_OUT2B name the second
    # piece's region (0 when there is none)
    A_OUT2S: tuple = (); AA_OUT2S: tuple = ()
    A_OUT2B: int = 0; AA_OUT2B: int = 0

    def constants(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Common:
    """xcommon.py's geometry: the main cores' streams, the MoE block, DeltaNet on the main cores."""
    N_CORES: int; HID: int; FF: int; NE: int; NX: int
    TILE: int; PER_CALL: int; CALL_BYTES: int
    STRIPE: int; HALF: int; PAIR: int; DOWN_BAND: int; UP_BYTES: int; DOWN_PER_CORE: int
    BAND_ROWS: int; BAND16: int; BAND32: int; N_HDR: int
    MS_FLOATS: int; DS_FLOATS: int; TAB_BYTES: int; H_TAB_OFF: int; KWIDE: int
    MS_RW: int; MS_XR: int; MS_ACC: int; MS_U: int; MS_G: int; MS_YD: int
    ROWS_PC: int; HID_PC: int            # MoE rows per core (down / block output), hidden per core
    STRIPES_PER_PROJ: int; CORES_PER_STRIPE: int
    UP_ELEMS: int; DOWN_ELEMS: int; OUT_ELEMS: int
    W_ELEMS: int
    DN_ROWS: int; DN_SLICES: int; DN_HEADS_PC: int; DN_DIM: int
    DN_PAD: int = 0                      # DN_SLICES * DN_ROWS: the padded S row count (dnx.h's kPad)
    E: int = 0                           # routed experts (0 for the dense composition, which has no router)


@dataclass(frozen=True)
class Linear:
    """lx.py's geometry."""
    QKV_PC: int; Z_PC: int; OUT_PC: int
    QKV_DIM: int; VW: int                # fused q|k|v rows; the value width (z, o, og)
    NCH: int; NHEAD: int; TILE: int; NT: int; AB_ELEMS: int; G: int; NG: int
    KEY_WIDTH: int; HEADS_PER_TILE: int; VALUE_TILE0: int
    RECORD_BYTES: int; O_HEAD_BYTES: int
    OUT_K: int; QKV_K: int
    OG_ELEMS: int = 0                    # 4 KB x-stream elements the og (bf16[VW]) arrives in
    XN_SIDE_ELEMS: int = 0               # 4 KB side elements the glue's xn copy arrives in
    # The alpha / beta projection's packed width and the rows of it one 4 KB side element
    # holds: 32 lanes x 64 rows for every published size up to 32 value heads, 64 x 32 for
    # the 27B's 48 (glue_ab_w.cc). And the glue's walk order: per accumulator then per xn
    # half (every size that fits the side channel that way), or per half then per
    # accumulator, which carries each half once -- 3 fills a half instead of 4.
    AB_LANES: int = 32
    AB_ROWS: int = 64
    GLUE_HALF_OUTER: bool = False
    XN_F32: bool = False
    CONV_F32: bool = False
    FACTORED_READOUT: bool = False
    # Wide dense Q4 output keeps post-normalization/gating values in FP32.
    POST_F32: bool = False


def paired_attention(spec: ModelSpec) -> bool:
    """The validated wide dense Qwen attention geometry uses paired KV and FP32 OG."""
    return (spec.family == "qwen35" and spec.hidden == 5120 and
            (spec.num_heads, spec.num_kv_heads, spec.head_dim, spec.rotary_dim) == (24, 4, 256, 64))


def linear_fp32(spec: ModelSpec) -> bool:
    """Validated wide dense DeltaNet entry and conv-history storage."""
    return (spec.family == "qwen35" and spec.hidden == 5120 and
            (spec.lin_key_heads, spec.lin_value_heads, spec.lin_key_dim,
             spec.lin_value_dim, spec.conv_kernel) == (16, 48, 128, 128, 4) and
            norm_split(spec) and bool(down_split(spec)))


def attention_entry_fp32(spec: ModelSpec) -> bool:
    """Validated FP32 entry route on the paired, split dense attention geometry."""
    return paired_attention(spec) and norm_split(spec) and bool(down_split(spec))


def factored_recurrence(spec: ModelSpec) -> bool:
    """Compensated readout with validated full-lx program/data memory budgets."""
    return (spec.has_linear and spec.intermediate == 17408 and spec.num_experts == 0 and
            linear_fp32(spec) and all(spec.quant_of(role) == "q4_1"
                                     for role in ("linear", "linear_out", "attn", "ffn")))


def consistent_q4_sum(spec: ModelSpec) -> bool:
    """Validated full-lx Q4 affine terms use the same quantized FP32 activation."""
    return factored_recurrence(spec) and attention_entry_fp32(spec)


def linear_post_fp32(spec: ModelSpec) -> bool:
    """FP32 post/output preparation on the validated wide dense Q4 geometry."""
    return consistent_q4_sum(spec)


@dataclass(frozen=True)
class Attn:
    """ax.py's geometry."""
    NH: int; KVH: int; HD: int; ROT: int
    Q_PC: int; KV_PC: int; O_PC: int
    QW: int; KVW: int                    # q (and gate) width, k (and v) width
    O_K: int; QKV_K: int
    META_BYTES: int                      # [qn | kn] bf16, the first meta element
    HEAD_BYTES: int                      # one f32 head = one ain element
    # the attention helper's element is ONE cache-row half (attn.h): E_A = KVH*HD bf16 bytes,
    # so a q / k / v / gate element carries HPE = KVH/2 f32 heads and an og element HPO = KVH.
    # For the 27B (KVH 2) E_A is HEAD_BYTES and these are 1 / 2 / NH / KVH / NH/2.
    E_A: int = 0; HPE: int = 0; HPO: int = 0
    Q_AIN_ELEMS: int = 0; K_AIN_ELEMS: int = 0; OG_AOUT_ELEMS: int = 0
    OG_ELEMS: int = 0                    # 4 KB x-stream elements the og (bf16[QW]) arrives in
    # the fast attention path (recipes/attnknobs.py); the defaults are the single-core
    # kernel every family compiled before it existed
    VEXP: int = 0; MLS: int = 0; ACORES: int = 1; NHL: int = 0; RB: int = 1
    XN_F32: bool = False                 # full-attention entry norm and projection input
    XN_ELEMS: int = 1                    # 4-KiB entry stream elements
    KV_PAIR: bool = False                # [K hi, K lo, V hi, V lo], with FP32 gated output
    BLOCK: int = 0                       # 1: attn.h ATTN_BLOCK_ONLY -- no single-row kernel is built,
                                         # and the driver pads the streamed row count to a whole
                                         # number of blocks (stream_patch::attn_apply, manifest `rb`)


@dataclass(frozen=True)
class Ffn:
    """The dense FFN tail (ffn="dense", the qwen35 composition): designs/dense/dx.py's
    steps 6-7 -- up | gate per band into `ms`, act, down against h -- on the layer_x fabric.
    The arithmetic is recipes/dense.py's `DenseGeometry`, at this family's widths."""
    FF: int; UP_PC: int; DOWN_PC: int
    MS_U: int; MS_G: int; MS_FLOATS: int
    XN_ELEMS: int; XM_ELEMS: int; H_ELEMS: int
    # The down GEMV's K pieces when FF's activation table does not fit a main core
    # (`down_split`): each piece is a whole number of h's f32 elements and runs as its own
    # GEMV into its own act region. Empty -- one GEMV over FF -- for every size that fits.
    DOWN_SPLIT: tuple = ()
    XM_F32: bool = False  # split dense FFN preserves the post-attention norm input
    CONSISTENT_SUM: bool = False  # direct FP32 table: sum reconstructed INT16 values


@dataclass(frozen=True)
class Recipe:
    spec: ModelSpec
    layout: Layout
    common: Common
    linear: Linear | None
    attn: Attn | None
    max_ctx: int = 4096
    ffn: Ffn | None = None               # ffn="dense": the FFN tail's geometry
    kind: str = "moe"                    # "moe" | "dense": which tail the designs build
    q8: frozenset = frozenset()          # the roles streamed at q8 (OPEN-QUANT-Q8); empty is today
    ln_split: bool = False               # the dense norm helper streams its residual adds (`norm_split`)


def _check(spec: ModelSpec) -> None:
    if spec.family != "qwen36moe":
        raise OpRangeError(f"qwen36moe recipe given a {spec.family!r} spec")
    quant_check(spec, "qwen36moe")
    if spec.quant_of("experts") == "q8":
        raise OpRangeError("qwen36moe: a q8 routed expert -- the expert stripe and down laws are q4_1 "
                           "only, and no published model ships one")
    if spec.quant_of("shared") == "q8":
        raise OpRangeError("qwen36moe: a q8 shared expert -- it rides the routed experts' call sites "
                           "(one nine-slot loop, for program memory), so it runs at the routed format; "
                           "the packer re-quantizes it, as it did before OPEN-QUANT-Q8")
    if spec.num_experts == 0 or spec.shared_expert_intermediate == 0:
        raise OpRangeError("qwen36moe: a dense model or one without a shared expert is not this recipe")
    n = LIMITS["n_cols"]
    require("ln", width=spec.hidden)
    require("router", experts=spec.num_experts, topk=spec.experts_per_tok)
    require("moe", ff=spec.moe_intermediate, experts=spec.num_experts, topk=spec.experts_per_tok,
            shared_expert=True, hidden=spec.hidden, n_cores=n)
    if spec.shared_expert_intermediate != spec.moe_intermediate:
        raise OpRangeError("qwen36moe: the shared expert must have the routed experts' width "
                           f"({spec.shared_expert_intermediate} vs {spec.moe_intermediate})")
    require("gemv_q4_prep_f32", K=spec.moe_intermediate)
    require("lm_head_q8", K=spec.hidden, vocab=spec.vocab)
    if spec.has_linear:
        require("deltanet", heads=spec.lin_value_heads, dim=spec.lin_value_dim, key_heads=spec.lin_key_heads,
                conv_kernel=spec.conv_kernel)
        if spec.lin_key_dim != spec.lin_value_dim:
            raise OpRangeError("qwen36moe: DeltaNet key and value head dims must match")
        require_gemv(spec, "linear", spec.hidden, spec.lin_qkv_dim // n, PER_CALL)
        require_gemv(spec, "linear", spec.hidden, spec.lin_value_width // n, PER_CALL)
        require_gemv(spec, "linear_out", spec.lin_value_width, spec.hidden // n, PER_CALL)
    if spec.has_full:
        require("attn", head_dim=spec.head_dim, num_heads=spec.num_heads, num_kv_heads=spec.num_kv_heads,
                rotary_dim=spec.rotary_dim, rope_theta=spec.rope_theta, qk_norm=spec.qk_norm,
                attn_gate=spec.attn_gate)
        require_gemv(spec, "attn", spec.hidden, spec.attn_q_width // n, PER_CALL)
        require_gemv(spec, "attn", spec.hidden, spec.attn_kv_width // n, PER_CALL)
        require_gemv(spec, "attn", spec.attn_q_width, spec.hidden // n, PER_CALL)
    require("gemv_q4", K=spec.hidden, rs=4, rows_per_core=BAND_ROWS, per_call=PER_CALL)   # expert up / gate halves


# ---- the FFN tail's L1 budget (ffn="dense"): a main core's 64 KB data memory less IRON's
# bookkeeping, the same numbers recipes/dense.py checks -- plus the DeltaNet scratch, which
# the dense-only designs do not carry.
L1_BUDGET = 60 * 1024
STACK = 0x1800
DN_SCRATCH_FLOATS = 1280               # `ds` (dnx.h)
FFN_MS_FLOATS = 2 * BAND_ROWS          # `ms` for the dense tail: u[64] | g[64]


def core_l1(tab: int, ms_floats: int, ds_floats: int, pc: int = PER_CALL,
            chunk: int = CHUNK, stack: int = STACK, x_elems: int = 2) -> int:
    """A main core's L1 bytes for a given scratch layout.

    Every main core carries the same things and nothing else
    (`designs/layer_x/xcommon.py core_buffers`, and the fifo depths in `lx.py` / `dx.py`):
    the activation table, the `ms` and `ds` scratch buffers, then depth-2 fifos for the
    weight elements and the y elements, an `x_elems`-deep x fifo, over a 0x1800 stack.
    Both tails compute it here rather than each restating the sum, for the reason the band
    law is shared -- two copies of a budget drift, and the one that drifts is the one no
    shipped model exercises.

    `x_elems` is 2 for the layer_x designs (they stream the x one element at a time and
    the fifo never holds more than two), but the dense design (`dx.py`) acquires the whole
    xn at once, so its `of_x` depth is `max(2, XN_ELEMS, OG_ELEMS, XM_ELEMS)` -- the dense
    recipe passes that real depth, and everyone else keeps the default.

    `chunk` and `stack` are the two the dense recipe's f32-scale build changes (a 6 KB
    chunk and a 5 KB stack); the MoE tail has one of each.
    """
    return (tab + ms_floats * 4 + ds_floats * 4
            + 2 * pc * chunk + x_elems * ELEM + 2 * BAND_ROWS * 4 + stack)


def per_call(spec: ModelSpec, ffn: str = "moe") -> int:
    """Chunks per weight element. The MoE tail is frozen at 2 (the shipped 27B kernels);
    the dense tail takes 1 when the widest activation table leaves no room for two 10 KB
    elements beside the x elements and the two scratch buffers (the 9B: a 12288-wide down
    table is 27648 B, so 10 KB elements overflow by 7168 B)."""
    if ffn != "dense":
        return PER_CALL
    wide = kwide(spec, ffn)
    ds = DN_SCRATCH_FLOATS if spec.has_linear else 0
    for pc in (2, 1):
        if core_l1(tab_bytes(wide), FFN_MS_FLOATS, ds, pc) <= L1_BUDGET:
            return pc
    raise OpRangeError(f"qwen35: a {wide}-wide activation table does not leave room for the streams "
                       f"in a core's L1 ({tab_bytes(wide)} B of table, {L1_BUDGET} B budget)")


def kwide(spec: ModelSpec, ffn: str = "moe") -> int:
    """The widest K a main core prepares a table for. The MoE keeps the expert hidden's table
    beside xm's (H_TAB_OFF); the dense tail runs its down GEMV after every up | gate band, so
    h's table replaces xm's and FF joins the max instead (designs/dense/dx.py) -- or, when
    the down GEMV is split along K, its widest piece."""
    wide = max(spec.hidden, spec.lin_value_width if spec.has_linear else 0,
               spec.attn_q_width if spec.has_full else 0)
    if ffn != "dense":
        return wide
    return max(wide, *(down_split(spec) or (spec.intermediate,)))


def _balanced_pieces(units: int, n: int, e: int) -> tuple[int, ...]:
    """`units` whole f32 elements cut into n pieces differing by at most one element,
    the remainder elements going to the tail pieces."""
    base, rem = divmod(units, n)
    return tuple((base + (1 if i >= n - rem else 0)) * e for i in range(n))


def down_split(spec: ModelSpec, chunk: int = CHUNK, stack: int = STACK,
               x_elems: int = 2) -> tuple[int, ...]:
    """The dense down GEMV's K pieces, or () when FF's table fits a main core whole.

    The down GEMV reduces over FF, and its activation table is 2.25 FF bytes. At the 27B's
    FF 17408 that is 39 168 B, and the core is over its L1 even at 5 KB weight elements. So
    the reduction runs in pieces, each a GEMV of its own with its own table, results to one
    act region per piece that the norm helper adds. The pieces cut at an f32 element of h
    (1024 values, what `dense_prep_f32` prepares per call) and differ by at most one such
    element; the piece count is the smallest that fits a main core's L1 (two at FF 17408,
    three at FF 32768, more as FF grows). Nothing is repacked: inside a band, pool chunk c
    covers k-tile c / 2 (gemv_q4.h's band law), so a piece is a contiguous run of chunks in
    every FF-wide band, read by a strided DMA tap over the pool the packer already writes.

    Shared with the dense recipe (recipes/dense.py): both tails run the same split, so the
    pieces and the budget they are measured against live in one place. `chunk` and `stack`
    are the build's own (the dense f32-scale build's chunk is 6 KB), so the decision and
    the budget agree. `x_elems` is the x-fifo depth (the dense design's real one, 2 for the
    layer_x designs).
    """
    if not spec.intermediate:
        return ()
    base = max(spec.hidden, spec.lin_value_width if spec.has_linear else 0,
               spec.attn_q_width if spec.has_full else 0)
    ds = DN_SCRATCH_FLOATS if spec.has_linear else 0
    ff = spec.intermediate
    if core_l1(tab_bytes(max(base, ff)), FFN_MS_FLOATS, ds, 1, chunk, stack, x_elems) <= L1_BUDGET:
        return ()
    e = ELEM // 4
    if ff % e:
        # Every piece is a whole f32 element (dense_prep_f32 prepares ELEM/4
        # values per call), and any sum of whole elements is a multiple of e --
        # so NO number of pieces covers a remainder. This is not a split-count
        # limit: the tail needs partial-element prep, which it does not have.
        raise OpRangeError(f"dense: an FF of {ff} is {ff % e} values short of a whole f32 "
                           f"element ({e}); the down GEMV needs partial-element prep, which "
                           f"is not implemented (a different split count cannot help)")
    units = ff // e
    for n in range(2, units + 1):
        pieces = _balanced_pieces(units, n, e)
        if all(core_l1(tab_bytes(max(base, k)), FFN_MS_FLOATS, ds, 1, chunk, stack, x_elems) <= L1_BUDGET
               for k in pieces):
            return pieces
    raise OpRangeError(f"dense: an FF of {ff} does not fit a main core's L1 even split into "
                       f"{units} pieces of one f32 element ({e} values) -- {base} is the widest "
                       f"other table the core prepares, and its table alone leaves no room")


# The dense norm helper (Tile(0, 3)): the residual + norm stage holds [x0 x1 w a0 a1] and one
# output element at once, six ELN-byte elements over a 0x1800 stack. At HID 4096 that is
# 55 296 B; at the 27B's 5120 it is 67 584 B against the core's 64 KB.
NORM_L1 = 64 * 1024


def norm_split(spec: ModelSpec) -> bool:
    """True when the norm helper's fused residual stage does not fit its core. The split
    form streams the residual adds half by half (`ln_add2` / `ln_add3`), sends the sum to DDR
    and normalizes it on the way back through `ln_nr`: never more than four elements held."""
    return 6 * spec.hidden * 2 + STACK > NORM_L1


def common(spec: ModelSpec, ffn: str = "moe") -> Common:
    if ffn == "dense":
        return _common_dense(spec)
    n = LIMITS["n_cols"]
    hid, ff, ne = spec.hidden, spec.moe_intermediate, spec.experts_per_tok
    pq = pool_quant(spec)                           # the pool's scale layout (q4_1 or q4_1_f32)
    chunk = chunk_bytes(pq)                         # ... and so its chunk size
    stripe = q4_bytes(128, hid, pq)                 # 128 rows x HID: one up (or gate) stripe, RS=4
    half = q4_bytes(BAND_ROWS, hid, pq)             # 64 rows x HID
    down_band = q4_bytes(128, ff, pq)               # 128 rows x FF, RS=4
    up_bytes = q4_bytes(ff, hid, pq)                # one expert's up (= gate = down)
    rows_pc, hid_pc = hid // n, ff // n
    # ms scratch (floats): rw[32] | xr[rows_pc] | acc[rows_pc] | u[hid_pc] | g[hid_pc] | yd[rows_pc]
    ms_rw, ms_xr = 0, 32
    ms_acc = ms_xr + rows_pc
    ms_u = ms_acc + rows_pc
    ms_g = ms_u + hid_pc
    ms_yd = ms_g + hid_pc
    ms_floats = ms_yd + rows_pc
    if 8 + ne > 32:
        raise OpRangeError(f"moe: top-k {ne} does not fit the 32-float routing record")
    spp = ff // 128
    if not spp or spp > n or n % spp:
        raise OpRangeError(
            f"moe: an expert width of {ff} is {spp} stripes per projection over {n} cores. "
            f"`moe_sequence` splits ONE 128-row stripe across `n // stripes` cores -- its "
            f"`c // cps` and `c % cps` -- so the stripe count has to divide the core count. "
            f"Here each core would own {spp / n:g} stripes instead and `cps` is {n // spp if spp else 0}. "
            f"That is a different host sequence, not a different constant (OPEN-MOE-WIDE-FF).")
    wide = max(hid, spec.lin_value_width if spec.has_linear else 0, spec.attn_q_width if spec.has_full else 0)
    tab = tab_bytes(wide)
    h_tab = tab_bytes(hid)
    if h_tab + tab_bytes(ff) > tab:
        raise OpRangeError(
            f"moe: the hidden h's table does not fit past xm's in the core scratch -- "
            f"{h_tab} B for K={hid} plus {tab_bytes(ff)} B for K={ff} against a {tab} B "
            f"reservation. `tab` is sized for the WIDEST K a core prepares, which collapses "
            f"to the hidden itself on a family with neither linear-attention nor "
            f"full-attention layers (OPEN-MOE-WIDE-FF).")
    l1 = core_l1(tab, ms_floats, DN_SCRATCH_FLOATS)
    if l1 > L1_BUDGET:
        raise OpRangeError(
            f"moe: a main core's scratch comes to {l1} B against a {L1_BUDGET} B budget, "
            f"{l1 - L1_BUDGET} B over -- {tab} B of table, {ms_floats * 4} B of ms, "
            f"{DN_SCRATCH_FLOATS * 4} B of ds. Program memory only aiecc can measure, but "
            f"L1 is arithmetic, and until now nothing computed it for this tail.")
    dn_dim = spec.lin_value_dim if spec.has_linear else 0
    dn_rows = (PER_CALL * chunk) // (dn_dim * 4) if dn_dim else 0   # S rows per streamed element
    dn_slices = roundup(dn_dim, dn_rows) // dn_rows if dn_dim else 0
    return Common(
        N_CORES=n, HID=hid, FF=ff, NE=ne, NX=ne + 1, E=spec.num_experts,
        TILE=chunk, PER_CALL=PER_CALL, CALL_BYTES=PER_CALL * chunk,
        STRIPE=stripe, HALF=half, PAIR=2 * chunk, DOWN_BAND=down_band, UP_BYTES=up_bytes,
        DOWN_PER_CORE=rows_pc // 128,
        BAND_ROWS=BAND_ROWS, BAND16=band_bytes(hid, pq), BAND32=band_bytes(2 * hid, pq), N_HDR=3,
        MS_FLOATS=ms_floats, DS_FLOATS=1280, TAB_BYTES=tab, H_TAB_OFF=h_tab, KWIDE=wide,
        MS_RW=ms_rw, MS_XR=ms_xr, MS_ACC=ms_acc, MS_U=ms_u, MS_G=ms_g, MS_YD=ms_yd,
        ROWS_PC=rows_pc, HID_PC=hid_pc,
        STRIPES_PER_PROJ=ff // 128, CORES_PER_STRIPE=n // (ff // 128),
        UP_ELEMS=half // CALL_BYTES, DOWN_ELEMS=(rows_pc // 128) * down_band // CALL_BYTES,
        OUT_ELEMS=rows_pc // BAND_ROWS,
        W_ELEMS=hid * spec.num_experts * 2 // ELEM,
        DN_ROWS=dn_rows, DN_SLICES=dn_slices, DN_HEADS_PC=(spec.lin_value_heads // n) if dn_dim else 0,
        DN_DIM=dn_dim, DN_PAD=dn_slices * dn_rows,
    )


def _dn_geometry(spec: ModelSpec, call_bytes: int, n: int):
    """The DeltaNet slicing for a given weight-element size: S rows per element, slices per
    head, the padded row count dnx.h's kPad must be, heads per core. At 10 KB elements and
    dim 128 this is the 27B's 20 / 7 / 140 / 4; at 5 KB it is 10 / 13 / 130 / 4."""
    dim = spec.lin_value_dim if spec.has_linear else 0
    if not dim:
        return 0, 0, 0, 0, 0
    rows = call_bytes // (dim * 4)
    slices = roundup(dim, rows) // rows
    return rows, slices, slices * rows, spec.lin_value_heads // n, dim


def _common_dense(spec: ModelSpec) -> Common:
    """The main-core geometry with the MoE tail replaced by the dense FFN (qwen35). Every
    DeltaNet field is `common()`'s law at this element size; the MoE-only fields are zero."""
    n = LIMITS["n_cols"]
    hid, ff = spec.hidden, spec.intermediate
    pq = pool_quant(spec)                           # the pool's scale layout (q4_1 or q4_1_f32)
    chunk = chunk_bytes(pq)                         # ... and so its chunk size
    pc = per_call(spec, "dense")
    call_bytes = pc * chunk
    wide = kwide(spec, "dense")
    dn_rows, dn_slices, dn_pad, dn_heads_pc, dn_dim = _dn_geometry(spec, call_bytes, n)
    return Common(
        N_CORES=n, HID=hid, FF=ff, NE=0, NX=0,
        TILE=chunk, PER_CALL=pc, CALL_BYTES=call_bytes,
        STRIPE=0, HALF=0, PAIR=2 * chunk, DOWN_BAND=0, UP_BYTES=0, DOWN_PER_CORE=0,
        BAND_ROWS=BAND_ROWS, BAND16=band_bytes(hid, pq), BAND32=band_bytes(2 * hid, pq), N_HDR=0,
        MS_FLOATS=FFN_MS_FLOATS, DS_FLOATS=DN_SCRATCH_FLOATS if dn_dim else 0,
        TAB_BYTES=tab_bytes(wide), H_TAB_OFF=0, KWIDE=wide,
        MS_RW=0, MS_XR=0, MS_ACC=0, MS_U=0, MS_G=BAND_ROWS, MS_YD=0,
        ROWS_PC=hid // n, HID_PC=ff // n,
        STRIPES_PER_PROJ=0, CORES_PER_STRIPE=0,
        UP_ELEMS=0, DOWN_ELEMS=0, OUT_ELEMS=0, W_ELEMS=0,
        DN_ROWS=dn_rows, DN_SLICES=dn_slices, DN_HEADS_PC=dn_heads_pc, DN_DIM=dn_dim, DN_PAD=dn_pad,
    )


def ffn_geometry(spec: ModelSpec) -> Ffn:
    n = LIMITS["n_cols"]
    hid, ff = spec.hidden, spec.intermediate
    fp32 = bool(down_split(spec)) and norm_split(spec)
    return Ffn(
        FF=ff, UP_PC=ff // BAND_ROWS // n, DOWN_PC=hid // BAND_ROWS // n,
        MS_U=0, MS_G=BAND_ROWS, MS_FLOATS=FFN_MS_FLOATS,
        XN_ELEMS=roundup(hid * 2, ELEM) // ELEM, XM_ELEMS=roundup(hid * (4 if fp32 else 2), ELEM) // ELEM,
        H_ELEMS=roundup(ff * 4, ELEM) // ELEM,
        DOWN_SPLIT=down_split(spec), XM_F32=fp32, CONSISTENT_SUM=consistent_q4_sum(spec),
    )


def layout(spec: ModelSpec, max_ctx: int = 4096, ffn: str = "moe") -> Layout:
    if ffn == "dense":
        return _layout_dense(spec, max_ctx)
    n = LIMITS["n_cols"]
    hid, E, ff = spec.hidden, spec.num_experts, spec.moe_intermediate
    C = common(spec)
    rw_bytes = hid * E * 2                            # router W bf16 [HID, E]
    kv = {}

    # ---- consts, linear layer: [lnw][glue side minus xn][nw][postln][router W][sgw][out_proj q4]
    vw = spec.lin_value_width if spec.has_linear else 0
    nch = spec.lin_qkv_dim if spec.has_linear else 0
    if spec.has_linear:
        alpha = hid * ab_lanes(spec) * 2              # alpha / beta projections bf16 [HID, lanes]
        side = _Alloc()
        side.add("alpha", alpha)
        side.add("beta", alpha)
        side.add("small", ELEM)                       # [a f32[heads] | dt_bias f32[heads] | pad]
        side.add("conv", spec.conv_kernel * nch * 2)  # conv1d transposed to [groups][taps][1024] bf16
        glue_side = side.n
        c = _Alloc()
        c.add("lnw", ELEM)
        c.add("side", glue_side)
        c.add("nw", ELEM)
        c.add("postln", ELEM)
        c.add("rw", rw_bytes)
        c.add("sgw", ELEM)
        c.add("wout", 2 * q4_bytes(hid, vw))          # the region is twice the tensor (the captured
        kv.update(C_LNW=c.off["lnw"], C_SIDE=c.off["side"], C_NW=c.off["nw"], C_POSTLN=c.off["postln"],
                  C_RW=c.off["rw"], C_SGW=c.off["sgw"], C_WOUT=c.off["wout"], C_BYTES=c.n,
                  GLUE_SIDE_BYTES=glue_side, SIDE_ALPHA=side.off["alpha"], SIDE_BETA=side.off["beta"],
                  SIDE_SMALL=side.off["small"], SIDE_CONV=side.off["conv"])
        # fixture was; it is a BO size only, kept for byte identity with the shipped builds)
        # ---- act, linear layer
        a = _Alloc()
        a.add("xn", ELEM)
        a.add("qkv", nch * 4)
        a.add("z", vw * 4)
        a.add("vec", spec.lin_value_heads * DN_RECORD_FLOATS * 4)
        a.add("o", vw * 4)
        a.add("og", vw * 2)
        a.add("out", hid * 4)
        a.add("res", roundup((n - 1) * C.ROWS_PC * 4 + CALL_BYTES, ELEM))   # the MoE header reads 10 KB slices
        a.add("xm", ELEM)
        a.add("rout", CALL_BYTES)
        a.add("hp", ELEM)
        kv.update(A_XN=a.off["xn"], A_QKV=a.off["qkv"], A_Z=a.off["z"], A_VEC=a.off["vec"], A_O=a.off["o"],
                  A_OG=a.off["og"], A_OUT=a.off["out"], A_RES=a.off["res"], A_XM=a.off["xm"],
                  A_ROUT=a.off["rout"], A_HP=a.off["hp"], A_BYTES=a.n)
        # ---- state BO: [conv state bf16 (taps-1) x NCH][S: heads x S_ROWS rows x dim f32]
        s_rows = C.DN_SLICES * C.DN_ROWS
        s_head = s_rows * C.DN_DIM * 4
        s_off = (spec.conv_kernel - 1) * nch * 2
        kv.update(S_ROWS=s_rows, S_HEAD_BYTES=s_head, STATE_S_OFF=s_off,
                  STATE_BYTES=s_off + spec.lin_value_heads * s_head)
    else:
        kv.update({k: 0 for k in ("C_LNW", "C_SIDE", "C_NW", "C_POSTLN", "C_RW", "C_SGW", "C_WOUT", "C_BYTES",
                                  "GLUE_SIDE_BYTES", "SIDE_ALPHA", "SIDE_BETA", "SIDE_SMALL", "SIDE_CONV",
                                  "A_XN", "A_QKV", "A_Z", "A_VEC", "A_O", "A_OG", "A_OUT", "A_RES", "A_XM",
                                  "A_ROUT", "A_HP", "A_BYTES", "S_ROWS", "S_HEAD_BYTES", "STATE_S_OFF",
                                  "STATE_BYTES")})

    # ---- consts, attention layer: [lnw][postln][meta: qn | kn][router W][sgw]
    if spec.has_full:
        qw, kvw, hd = spec.attn_q_width, spec.attn_kv_width, spec.head_dim
        c = _Alloc()
        c.add("lnw", ELEM)
        c.add("postln", ELEM)
        c.add("meta", 2048)                            # [qn bf16 HD @0 | kn @HD*2]; 1 KB used of 2
        c.add("rw", rw_bytes)
        c.add("sgw", ELEM)
        if 2 * hd * 2 > 1024:
            raise OpRangeError("attn: qn | kn do not fit the 1 KB meta element")
        kv.update(CA_LNW=c.off["lnw"], CA_POSTLN=c.off["postln"], CA_META=c.off["meta"], CA_RW=c.off["rw"],
                  CA_SGW=c.off["sgw"], CA_BYTES=c.n)
        a = _Alloc()
        a.add("xn", ELEM)
        a.add("qg", 2 * qw * 4)                        # q | gate f32
        a.add("kvn", 2 * kvw * 4)                      # k | v f32
        a.add("og", qw * 2)
        a.add("out", hid * 4)
        a.add("_unused", 2048)                         # kept for byte identity with the shipped builds
        a.add("res", roundup((n - 1) * C.ROWS_PC * 4 + CALL_BYTES, ELEM))
        a.add("xm", ELEM)
        a.add("rout", CALL_BYTES)
        a.add("hp", ELEM)
        kv.update(AA_XN=a.off["xn"], AA_QG=a.off["qg"], AA_KVN=a.off["kvn"], AA_OG=a.off["og"], AA_OUT=a.off["out"],
                  AA_RES=a.off["res"], AA_XM=a.off["xm"], AA_ROUT=a.off["rout"], AA_HP=a.off["hp"], AA_BYTES=a.n)
        kv_row = 2 * kvw * 2                           # [K_t bf16 | V_t bf16]
    else:
        kv.update({k: 0 for k in ("CA_LNW", "CA_POSTLN", "CA_META", "CA_RW", "CA_SGW", "CA_BYTES", "AA_XN", "AA_QG",
                                  "AA_KVN", "AA_OG", "AA_OUT", "AA_RES", "AA_XM", "AA_ROUT", "AA_HP", "AA_BYTES")})
        kv_row = 0

    # ---- the layer pool: experts first (routed up/gate stripes, routed down, shared), then the projections
    p = _Alloc()
    p.add("experts_upgate", E * 2 * C.STRIPES_PER_PROJ * C.STRIPE)
    p.add("experts_down", E * C.UP_BYTES)
    p.add("share_up", C.UP_BYTES)
    p.add("share_gate", C.UP_BYTES)
    p.add("share_down", C.UP_BYTES)
    proj0 = p.n
    kv.update(POOL_DOWN=p.off["experts_down"], POOL_SHARE_UP=p.off["share_up"], POOL_SHARE_GATE=p.off["share_gate"],
              POOL_SHARE_DOWN=p.off["share_down"])
    end = proj0
    if spec.has_linear:
        q = _Alloc(); q.n = proj0
        q.add("qkv", role_bytes(spec, "linear", nch, hid))
        q.add("z", role_bytes(spec, "linear", vw, hid))
        kv.update(POOL_QKV=q.off["qkv"], POOL_Z=q.off["z"])
        end = max(end, q.n)
    else:
        kv.update(POOL_QKV=0, POOL_Z=0)
    if spec.has_full:
        q = _Alloc(); q.n = proj0
        q.add("q", role_bytes(spec, "attn", qw, hid))
        q.add("k", role_bytes(spec, "attn", kvw, hid))
        q.add("v", role_bytes(spec, "attn", kvw, hid))
        q.add("gate", role_bytes(spec, "attn", qw, hid))
        q.add("o", role_bytes(spec, "attn", hid, qw))
        kv.update(POOL_Q=q.off["q"], POOL_K=q.off["k"], POOL_V=q.off["v"], POOL_GATE=q.off["gate"], POOL_O=q.off["o"])
        end = max(end, q.n)
    else:
        kv.update(POOL_Q=0, POOL_K=0, POOL_V=0, POOL_GATE=0, POOL_O=0)
    # The BO is the shipped 512 MB for everything that fits it, byte for byte; a q8 variant
    # of the same shape needs more and rounds up to the next MB (OPEN-QUANT-Q8).
    kv["POOL_BYTES"] = max(POOL_BYTES, roundup(end, MB))

    # ---- lm_head q8: 128-row bands of HID. The pool BO holds a whole number of bands per core
    # (the closed engine's size, 517 MB for the 27B); the design streams exactly `bands`.
    band = 128 * hid // CHUNK_VALUES * Q8_CHUNK
    bands = spec.vocab // 128
    kv.update(KV_ROW=kv_row, PTAB_ROW=PTAB_ROW, MAX_CTX=max_ctx, KV_BYTES=max_ctx * kv_row, PTAB_BYTES=max_ctx * PTAB_ROW,
              LMHEAD_POOL_BYTES=roundup(roundup(bands, n) * band, MB), LMHEAD_BAND_BYTES=band, LMHEAD_BANDS=bands,
              ELN=hid * 2, E_A=kv_row // 2)
    return Layout(**kv)


def _layout_dense(spec: ModelSpec, max_ctx: int = 4096) -> Layout:
    """The qwen35 composition's byte layouts: the MoE recipe's DeltaNet / attention regions
    with the router and MoE ones dropped, and the dense recipe's FFN regions added (an `h`
    stage and a second block output per layer type). Element sizes come from the widths, as
    recipes/dense.py sizes them: the norm helper's ELN = HID*2 (8 KB at HID 4096, so the
    split ln_y / ln_xn entries), the attention helper's E_A = one KV row half."""
    n = LIMITS["n_cols"]
    hid, ff = spec.hidden, spec.intermediate
    C, F = _common_dense(spec), ffn_geometry(spec)
    eln = hid * 2
    kv: dict[str, int] = {}
    vw = spec.lin_value_width if spec.has_linear else 0
    nch = spec.lin_qkv_dim if spec.has_linear else 0
    og_lin = roundup(vw * 2, ELEM) // ELEM * ELEM if vw else 0
    if spec.has_linear:
        alpha = hid * ab_lanes(spec) * 2              # the alpha / beta projections, bf16 [HID, lanes]
        side = _Alloc()
        side.add("alpha", alpha)
        side.add("beta", alpha)
        side.add("small", ELEM)                       # [a f32[heads] | dt_bias f32[heads] | pad]
        side.add("conv", spec.conv_kernel * nch * 2)
        glue_side = side.n
        c = _Alloc()
        c.add("lnw", eln)
        c.add("side", glue_side)
        c.add("nw", ELEM)
        c.add("postln", eln)
        # the region is the tensor: unlike the MoE's, nothing was captured at twice the size
        c.add("wout", role_bytes(spec, "linear_out", hid, vw))
        kv.update(C_LNW=c.off["lnw"], C_SIDE=c.off["side"], C_NW=c.off["nw"], C_POSTLN=c.off["postln"],
                  C_RW=0, C_SGW=0, C_WOUT=c.off["wout"], C_BYTES=c.n,
                  GLUE_SIDE_BYTES=glue_side, SIDE_ALPHA=side.off["alpha"], SIDE_BETA=side.off["beta"],
                  SIDE_SMALL=side.off["small"], SIDE_CONV=side.off["conv"])
        a = _Alloc()
        a.add("xn", roundup(hid * (4 if linear_fp32(spec) else 2), ELEM))
        a.add("qkv", nch * 4)
        a.add("z", vw * 4)
        a.add("vec", spec.lin_value_heads * DN_RECORD_FLOATS * 4)
        a.add("o", vw * 4)
        a.add("og", og_lin)
        a.add("out", hid * 4)
        a.add("res", hid * 4)
        a.add("xm", F.XM_ELEMS * ELEM)
        a.add("h", F.H_ELEMS * ELEM)
        a.add("out2", hid * 4)
        out2s = [a.off["out2"]]
        for i in range(1, len(F.DOWN_SPLIT)):
            out2s.append(a.add(f"out2_{i}", hid * 4))
        # Preserve all existing offsets and the old BF16 slot. The appended
        # FP32 region matches the independently validated full-lx experiment.
        if linear_post_fp32(spec):
            a.add("og_fp32", vw * 4, ELEM)
        kv.update(A_XN=a.off["xn"], A_QKV=a.off["qkv"], A_Z=a.off["z"], A_VEC=a.off["vec"], A_O=a.off["o"],
                  A_OG=a.off.get("og_fp32", a.off["og"]), A_OUT=a.off["out"], A_RES=a.off["res"], A_XM=a.off["xm"],
                  A_ROUT=0, A_HP=0, A_H=a.off["h"], A_OUT2=a.off["out2"], A_OUT2S=tuple(out2s),
                  A_OUT2B=out2s[1] if len(out2s) > 1 else 0,
                  A_BYTES=roundup(a.n, ELEM))
        s_head = C.DN_PAD * C.DN_DIM * 4
        s_off = (spec.conv_kernel - 1) * nch * (4 if linear_fp32(spec) else 2)
        kv.update(S_ROWS=C.DN_PAD, S_HEAD_BYTES=s_head, STATE_S_OFF=s_off,
                  STATE_BYTES=s_off + spec.lin_value_heads * s_head)
    else:
        kv.update({k: 0 for k in ("C_LNW", "C_SIDE", "C_NW", "C_POSTLN", "C_RW", "C_SGW", "C_WOUT", "C_BYTES",
                                  "GLUE_SIDE_BYTES", "SIDE_ALPHA", "SIDE_BETA", "SIDE_SMALL", "SIDE_CONV",
                                  "A_XN", "A_QKV", "A_Z", "A_VEC", "A_O", "A_OG", "A_OUT", "A_RES", "A_XM",
                                  "A_ROUT", "A_HP", "A_H", "A_OUT2", "A_BYTES", "S_ROWS", "S_HEAD_BYTES",
                                  "STATE_S_OFF", "STATE_BYTES")})

    e_a, kv_row = 0, 0
    if spec.has_full:
        qw, kvw, hd = spec.attn_q_width, spec.attn_kv_width, spec.head_dim
        paired = paired_attention(spec)
        e_a, kv_row = kvw * 2, (8 if paired else 4) * kvw
        og_att = roundup(qw * (4 if paired else 2), ELEM) // ELEM * ELEM
        c = _Alloc()
        c.add("lnw", eln)
        c.add("postln", eln)
        meta = max(2048, e_a)                          # [qn bf16 HD @0 | kn @HD*2], one helper element
        c.add("meta", meta)
        if 2 * hd * 2 > meta:
            raise OpRangeError(f"attn: qn | kn ({2 * hd * 2} B) do not fit the {meta} B meta element")
        kv.update(CA_LNW=c.off["lnw"], CA_POSTLN=c.off["postln"], CA_META=c.off["meta"], CA_RW=0, CA_SGW=0,
                  CA_BYTES=c.n)
        a = _Alloc()
        a.add("xn", roundup(hid * (4 if attention_entry_fp32(spec) else 2), ELEM))
        a.add("qg", 2 * qw * 4)                        # q | gate f32
        a.add("kvn", 2 * kvw * 4)                      # k | v f32
        a.add("og", og_att)
        a.add("out", hid * 4)
        a.add("res", hid * 4)
        a.add("xm", F.XM_ELEMS * ELEM)
        a.add("h", F.H_ELEMS * ELEM)
        a.add("out2", hid * 4)
        out2s = [a.off["out2"]]
        for i in range(1, len(F.DOWN_SPLIT)):
            out2s.append(a.add(f"out2_{i}", hid * 4))
        kv.update(AA_XN=a.off["xn"], AA_QG=a.off["qg"], AA_KVN=a.off["kvn"], AA_OG=a.off["og"],
                  AA_OUT=a.off["out"], AA_RES=a.off["res"], AA_XM=a.off["xm"], AA_ROUT=0, AA_HP=0,
                  AA_H=a.off["h"], AA_OUT2=a.off["out2"], AA_OUT2S=tuple(out2s),
                  AA_OUT2B=out2s[1] if len(out2s) > 1 else 0,
                  AA_BYTES=roundup(a.n, ELEM))
    else:
        kv.update({k: 0 for k in ("CA_LNW", "CA_POSTLN", "CA_META", "CA_RW", "CA_SGW", "CA_BYTES", "AA_XN",
                                  "AA_QG", "AA_KVN", "AA_OG", "AA_OUT", "AA_RES", "AA_XM", "AA_ROUT", "AA_HP",
                                  "AA_H", "AA_OUT2", "AA_BYTES")})

    # ---- the layer pool: the FFN first (both layer types see it at the same offsets), then
    # the per-type projections, which overlap because a layer is only ever one type.
    p = _Alloc()
    p.add("up", role_bytes(spec, "ffn", ff, hid))
    p.add("gate", role_bytes(spec, "ffn", ff, hid))
    p.add("down", role_bytes(spec, "ffn", hid, ff))
    proj0 = p.n
    kv.update(POOL_FFN_UP=p.off["up"], POOL_FFN_GATE=p.off["gate"], POOL_FFN_DOWN=p.off["down"],
              POOL_DOWN=0, POOL_SHARE_UP=0, POOL_SHARE_GATE=0, POOL_SHARE_DOWN=0)
    end = proj0
    if spec.has_linear:
        q = _Alloc(); q.n = proj0
        q.add("qkv", role_bytes(spec, "linear", nch, hid))
        q.add("z", role_bytes(spec, "linear", vw, hid))
        kv.update(POOL_QKV=q.off["qkv"], POOL_Z=q.off["z"])
        end = max(end, q.n)
    else:
        kv.update(POOL_QKV=0, POOL_Z=0)
    if spec.has_full:
        q = _Alloc(); q.n = proj0
        q.add("q", role_bytes(spec, "attn", qw, hid))
        q.add("k", role_bytes(spec, "attn", kvw, hid))
        q.add("v", role_bytes(spec, "attn", kvw, hid))
        q.add("gate", role_bytes(spec, "attn", qw, hid))
        q.add("o", role_bytes(spec, "attn", hid, qw))
        kv.update(POOL_Q=q.off["q"], POOL_K=q.off["k"], POOL_V=q.off["v"], POOL_GATE=q.off["gate"],
                  POOL_O=q.off["o"])
        end = max(end, q.n)
    else:
        kv.update(POOL_Q=0, POOL_K=0, POOL_V=0, POOL_GATE=0, POOL_O=0)
    kv["POOL_BYTES"] = roundup(end, MB)

    ptab_row = max(PTAB_ROW, e_a)
    if ptab_row != e_a:
        # ax.py acquires ONE element for the record, as the dense design did until
        # recipes/dense.py's _ptab_check. A wider record would leave the rest of it in
        # the stream to be read as q. No MoE geometry reaches this; say so rather than
        # let the next one find out on hardware.
        raise OpRangeError(f"qwen36moe: a {ptab_row}-byte position record does not fit one "
                           f"{e_a}-byte attention element (see recipes/dense.py _ptab_check)")
    band = 128 * hid // CHUNK_VALUES * Q8_CHUNK
    bands = spec.vocab // 128
    kv.update(KV_ROW=kv_row, PTAB_ROW=ptab_row, MAX_CTX=max_ctx, KV_BYTES=max_ctx * kv_row,
              PTAB_BYTES=max_ctx * ptab_row,
              LMHEAD_POOL_BYTES=roundup(roundup(bands, n) * band, MB), LMHEAD_BAND_BYTES=band,
              LMHEAD_BANDS=bands, ELN=eln, E_A=e_a)
    return Layout(**kv)


def linear(spec: ModelSpec) -> Linear | None:
    if not spec.has_linear:
        return None
    n = LIMITS["n_cols"]
    nch, vw = spec.lin_qkv_dim, spec.lin_value_width
    tile = 1024                                     # dn_glue's channel tile
    key_width = spec.lin_key_heads * spec.lin_key_dim
    lanes = ab_lanes(spec)
    fp32 = linear_fp32(spec)
    xn_elems = roundup(spec.hidden * (4 if fp32 else 2), ELEM) // ELEM
    return Linear(
        AB_LANES=lanes, AB_ROWS=ELEM // (2 * lanes), XN_F32=fp32, CONV_F32=fp32,
        FACTORED_READOUT=factored_recurrence(spec), POST_F32=linear_post_fp32(spec),
        GLUE_HALF_OUTER=glue_fills(xn_elems, False) > LIMITS["shim_fills"],
        QKV_PC=nch // BAND_ROWS // n, Z_PC=vw // BAND_ROWS // n, OUT_PC=spec.hidden // BAND_ROWS // n,
        QKV_DIM=nch, VW=vw,
        NCH=nch, NHEAD=spec.lin_value_heads, TILE=tile, NT=nch // tile,
        AB_ELEMS=spec.hidden * ab_lanes(spec) * 2 // ELEM, G=tile, NG=vw // tile,
        KEY_WIDTH=key_width, HEADS_PER_TILE=tile // spec.lin_value_dim, VALUE_TILE0=2 * key_width // tile,
        RECORD_BYTES=DN_RECORD_FLOATS * 4, O_HEAD_BYTES=spec.lin_value_dim * 4,
        OUT_K=vw, QKV_K=spec.hidden,
        OG_ELEMS=roundup(vw * (4 if linear_post_fp32(spec) else 2), ELEM) // ELEM,
        XN_SIDE_ELEMS=xn_elems,
    )


def attn(spec: ModelSpec) -> Attn | None:
    if not spec.has_full:
        return None
    n = LIMITS["n_cols"]
    qw, kvw, hd = spec.attn_q_width, spec.attn_kv_width, spec.head_dim
    e_a = kvw * 2                                 # one cache-row half, attn.h's fifo element
    hpe, hpo = e_a // (hd * 4), e_a // (hd * 2)   # f32 heads per q/k/v/gate element; bf16 heads per og element
    A = attn_knobs(spec, spec.num_heads, hpo)
    paired = paired_attention(spec)
    if paired:
        if not A.VEXP or A.RB != 1 or A.BLOCK or A.NHL != 4:
            raise OpRangeError("paired Qwen attention requires VEXP=1, RB=1, NHL=4")
        hpo = hpe  # FP32 output heads per EA-byte FIFO element
    return Attn(
        NH=spec.num_heads, KVH=spec.num_kv_heads, HD=hd, ROT=spec.rotary_dim,
        Q_PC=qw // BAND_ROWS // n, KV_PC=kvw // BAND_ROWS // n, O_PC=spec.hidden // BAND_ROWS // n,
        QW=qw, KVW=kvw, O_K=qw, QKV_K=spec.hidden,
        META_BYTES=2 * hd * 2, HEAD_BYTES=hd * 4,
        E_A=e_a, HPE=hpe, HPO=hpo,
        Q_AIN_ELEMS=spec.num_heads // hpe, K_AIN_ELEMS=spec.num_kv_heads // hpe,
        OG_AOUT_ELEMS=spec.num_heads // hpo,
        OG_ELEMS=roundup(qw * (4 if paired else 2), ELEM) // ELEM, KV_PAIR=paired,
        XN_F32=attention_entry_fp32(spec),
        XN_ELEMS=roundup(spec.hidden * (4 if attention_entry_fp32(spec) else 2), ELEM) // ELEM,
        VEXP=A.VEXP, MLS=A.MLS, ACORES=A.ACORES, NHL=A.NHL, RB=A.RB, BLOCK=A.BLOCK,
    )


def recipe(spec: ModelSpec, max_ctx: int = 4096, ffn: str = "moe") -> Recipe:
    if ffn != "dense":
        _check(spec)
    return Recipe(spec=spec, layout=layout(spec, max_ctx, ffn), common=common(spec, ffn), linear=linear(spec),
                  attn=attn(spec), max_ctx=max_ctx, ffn=ffn_geometry(spec) if ffn == "dense" else None,
                  kind=ffn, q8=spec.q8_roles, ln_split=ffn == "dense" and norm_split(spec))


# ---- the packing plan: tensor -> offset -> chunk order. `{l}` is the layer index.
def pack_plan(spec: ModelSpec) -> dict:
    L, C = layout(spec), common(spec)
    E, hid, ff = spec.num_experts, spec.hidden, spec.moe_intermediate
    pre = "model.layer.{l}."
    # A GGUF keeps the routed experts 3-D ([in, n, experts]) instead of flattening them
    # into one [E*n, k] tensor, so only the SOURCE side of the two expert ops differs;
    # the destination layout and every kernel that reads it are unchanged. The shared
    # expert is an ordinary projection and follows the same quant -> op rule as the rest.
    stripes_op = "expert_stripes_gguf" if spec.reads_gguf else "expert_stripes"
    down_op = "expert_down_gguf" if spec.reads_gguf else "expert_down"
    experts = [
        {"op": stripes_op, "up": pre + "mlp.up_exps_proj.weight", "gate": pre + "mlp.gate_exps_proj.weight",
         "dst": 0, "experts": E, "stripes": C.STRIPES_PER_PROJ, "stripe_bytes": C.STRIPE, "in_dim": hid},
        {"op": down_op, "tensor": pre + "mlp.down_exps_proj.weight", "dst": L.POOL_DOWN, "experts": E,
         "expert_bytes": C.UP_BYTES},
        proj_op(spec, "shared", pre + "mlp.share_up_exps_proj.weight", L.POOL_SHARE_UP, ff, hid, hid),
        proj_op(spec, "shared", pre + "mlp.share_gate_exps_proj.weight", L.POOL_SHARE_GATE, ff, hid, hid),
        proj_op(spec, "shared", pre + "mlp.share_down_exps_proj.weight", L.POOL_SHARE_DOWN, hid, ff, ff),
    ]
    # The router is [experts, hidden] in a GGUF (llama.cpp's ffn_gate_inp) and
    # [hidden, experts] in the container (q4nx-build transposes it), so a GGUF source
    # needs the transpose the container's `put` does not.
    def router_op(dst: int) -> dict:
        if spec.reads_gguf:
            return {"op": "transpose", "tensor": pre + "moe_router.weight", "dst": dst,
                    "rows": E, "cols": hid, "elem": 2}
        return {"op": "put", "tensor": pre + "moe_router.weight", "dst": dst, "cap": hid * E * 2}
    plan: dict = {"pool_bytes": L.POOL_BYTES, "chunk_bytes": pool_chunk(spec), "layer_types": {},
                  "lm_head": {"pool_bytes": L.LMHEAD_POOL_BYTES,
                              "ops": [{"op": "lmhead_q8", "tensor": "lm_head.weight", "chunk_bytes": Q8_CHUNK, "in_dim": hid, "dst": 0}]},
                  "embed": {"tensor": "model.embed_tokens.weight", "dim": hid},
                  "norm": {"tensor": "model.norm.weight", "bytes": hid * 2}}
    if spec.has_linear:
        vw, nch = spec.lin_value_width, spec.lin_qkv_dim
        side = L.C_SIDE
        plan["layer_types"][LINEAR] = {
            "pool": experts + [
                proj_op(spec, "linear", pre + "linear_attn.qkv_proj.weight", L.POOL_QKV, nch, hid, hid),
                proj_op(spec, "linear", pre + "self_attn.gate_proj.weight", L.POOL_Z, vw, hid, hid),
            ],
            "consts": [
                {"op": "put", "tensor": pre + "input_layernorm.weight", "dst": L.C_LNW, "cap": ELEM},
                # alpha / beta are quantized in a GGUF (llama.cpp quantizes the 2-D
                # projections), so they are decoded through `transpose` -- which is also
                # the layout a GGUF needs: [heads, hidden] there, [hidden, heads] in the
                # container the conversion writes.
                ({"op": "transpose", "tensor": pre + "linear_attn.ssm_alpha_proj.weight",
                  "dst": side + L.SIDE_ALPHA, "rows": spec.lin_value_heads, "cols": hid, "elem": 2}
                 if spec.reads_gguf else
                 {"op": "put", "tensor": pre + "linear_attn.ssm_alpha_proj.weight", "dst": side + L.SIDE_ALPHA,
                  "cap": L.SIDE_BETA - L.SIDE_ALPHA}),
                ({"op": "transpose", "tensor": pre + "linear_attn.ssm_beta_proj.weight",
                  "dst": side + L.SIDE_BETA, "rows": spec.lin_value_heads, "cols": hid, "elem": 2}
                 if spec.reads_gguf else
                 {"op": "put", "tensor": pre + "linear_attn.ssm_beta_proj.weight", "dst": side + L.SIDE_BETA,
                  "cap": L.SIDE_SMALL - L.SIDE_BETA}),
                {"op": "put", "tensor": pre + "linear_attn.ssm_a", "dst": side + L.SIDE_SMALL,
                 "cap": spec.lin_value_heads * 4},
                {"op": "put", "tensor": pre + "linear_attn.ssm_dt.bias", "dst": side + L.SIDE_SMALL + spec.lin_value_heads * 4,
                 "cap": spec.lin_value_heads * 4},
                {"op": "conv_transpose", "tensor": pre + "linear_attn.ssm_conv1d.weight", "dst": side + L.SIDE_CONV,
                 "taps": spec.conv_kernel, "groups": nch // 1024, "width": 1024},
                {"op": "put", "tensor": pre + "linear_attn.ssm_norm.weight", "dst": L.C_NW, "cap": spec.lin_value_dim * 2},
                {"op": "put", "tensor": pre + "post_attention_layernorm.weight", "dst": L.C_POSTLN, "cap": ELEM},
                router_op(L.C_RW),
                {"op": "put", "tensor": pre + "shared_expert_gate.weight", "dst": L.C_SGW, "cap": ELEM},
                proj_op(spec, "linear_out", pre + "linear_attn.ssm_out_proj.weight", L.C_WOUT,
                        hid, vw, vw),
            ],
        }
    if spec.has_full:
        qw, kvw, hd = spec.attn_q_width, spec.attn_kv_width, spec.head_dim
        nq = q4_chunks(qw, hid)
        plan["layer_types"][FULL] = {
            "pool": experts + [
                # q_proj is the fused [q | gate] rows; the pool splits the halves
                proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_Q, qw, hid, hid,
                        chunk0=0, qgate="q"),
                proj_op(spec, "attn", pre + "self_attn.k_proj.weight", L.POOL_K, kvw, hid, hid),
                proj_op(spec, "attn", pre + "self_attn.v_proj.weight", L.POOL_V, kvw, hid, hid),
                proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_GATE, qw, hid, hid,
                        chunk0=nq, qgate="gate"),
                proj_op(spec, "attn", pre + "self_attn.o_proj.weight", L.POOL_O, hid, qw, qw),
            ],
            "consts": [
                {"op": "put", "tensor": pre + "input_layernorm.weight", "dst": L.CA_LNW, "cap": ELEM},
                {"op": "put", "tensor": pre + "post_attention_layernorm.weight", "dst": L.CA_POSTLN, "cap": ELEM},
                {"op": "put", "tensor": pre + "self_attn.q_norm.weight", "dst": L.CA_META, "cap": hd * 2},
                {"op": "put", "tensor": pre + "self_attn.k_norm.weight", "dst": L.CA_META + hd * 2, "cap": hd * 2},
                router_op(L.CA_RW),
                {"op": "put", "tensor": pre + "shared_expert_gate.weight", "dst": L.CA_SGW, "cap": ELEM},
            ],
        }
    return plan


# ---- the block prefill route (OPEN-PREFILL-BATCH): T tokens through a layer's projections
# as whole-array GEMM dispatches (designs/gemm_q4_prefill), the DeltaNet / attention / router
# stages on the host between them, the MoE block still per token -- on its own dispatch
# (designs/layer_x/mx.py), because lx1 / ax1 are the second half of a per-token core program
# and cannot run alone.
GEMM_T = 256          # gemm_q4_prefill.py's GQP_T: a multiple of tile_n * 8 columns
# moe_batch.py's token slots per expert visit, in bf16 MAC tiles of 8: the number of an
# expert's tokens that one streaming of its 1.97 MB serves. The driver reads it back out of
# the manifest, so the design and the host cannot drift apart, and mb_x / mb_h / mb_y below
# scale with it.
#
# It stays at 8 although 16 builds and passes (.claude/plans/prefill-parity.md, B(1)): the
# kernel turned out to be core-bound, not DMA-bound -- at 16 slots its weight stream alone is
# 0.86-0.91 ms whatever the width and the whole dispatch is already 1.105 ms at 8 -- so 16
# bought 4 % of the expert stage and nothing of the prefill, in exchange for doubling
# mb_x / mb_h / mb_y and spending the core's last 4 KB of L1. Raise it once the core rate is
# up (the plan's B(3)); the design and the driver are ready for it.
MB_NT = 8
ATTN_LMAX = 4096      # the widest attention GEMM stream (rows of window); a longer window is chunked on the host
# The q4_1 GEMM reads the band law; an all-q8 MoE route runs every GEMM on bf16 instead (bf16_route), and
# a q8 projection elsewhere runs as its exact q4_1 split (gemm_weight): every q8 code is 16 hi + lo, so two q4_1 halves sum
# to it exactly. That is how the published q8 containers -- the 35B's attention and DeltaNet,
# Qwen3.5's ssm_out_proj -- get a route at all; re-quantising them to q4_1 flips 13% of the
# 35B's next tokens (utilities/quant-compare/README.md). The shared expert has no q8 form in
# this family (qwen36moe refuses it), so it is the one role that still means "no route".


# the pack op, context and kernel-name prefix of the bf16 GEMM, and its bytes per source chunk (32 x 256 values)
GEMM_FORMATS = {"bf16": ("bf16_gemm", "gemmb", "gemmb_", 2 * CHUNK_VALUES)}


def gemm_format_of(weight: dict) -> str:
    """q4_1 for a weight packed in the band law, else the GEMM format its pack ops build."""
    if weight["from"] != "pack":
        return "q4_1"
    op = weight["pack"][0]["op"]
    return next((f for f, v in GEMM_FORMATS.items() if v[0] == op), "q4_1")


def bf16_route(spec: ModelSpec, dense: bool) -> bool:
    """Every projection q8 on a MoE route: all its GEMMs, the shared expert's too, read bf16 on one context."""
    if dense:
        return False
    roles = (["attn"] if spec.has_full else []) + (["linear", "linear_out"] if spec.has_linear else [])
    return bool(roles) and all(spec.quant_of(r) == "q8" for r in roles)


def bf16_weight(ops: list[dict]) -> dict:
    """Pack ops `ops` (q8_perm or std_perm, in order, stacked along the rows) as one bf16 GEMM weight."""
    pack, dst = [], 0
    for o in ops:
        op = {"op": "bf16_gemm", "tensor": o["tensor"]}
        if "chunk0" in o:
            op["chunk0"] = o["chunk0"]
        op.update(nch=o["nch"] // 2 if o["op"] == "q8_perm" else o["nch"], in_dim=o["in_dim"], dst=dst)
        if o["op"] == "std_perm":
            op["via"] = "q4_1"     # as the sequential path reads it: a q8 source re-quantized, like every q4 op
        pack.append(op)
        dst += op["nch"] * GEMM_FORMATS["bf16"][3]
    return {"from": "pack", "pack": pack}


def gemm_weight(ops: list[dict], idxs: list[int]) -> dict:
    """The route's weight buffer for pack ops `idxs` of a layer type's plan: the ops in place
    when they are q4_1 (what is packed is already the band law the GEMM reads), or, when the
    container stores them at q8, their exact q4_1 split -- every op's hi half, then every op's
    lo half, stacked in one buffer (pools split_q4_1_chunks; one q4_1 chunk per q8 chunk, so
    half the q8 op's half-tile count). The step that reads a split weight runs twice the rows
    and carries `split`, and the host adds the halves. A weight mixing the two formats would
    need a lo half for an op that has none, so it is refused rather than half-split."""
    sel = [ops[i] for i in idxs]
    q8 = [o["op"] == "q8_perm" for o in sel]
    if not any(q8):
        return {"from": "pool", "ops": list(idxs)}
    if not all(q8):
        names = ", ".join(f"{o['tensor']} ({o['op']})" for o in sel)
        raise OpRangeError(f"gemm route: a weight that mixes q8 and q4_1 pack ops has no exact split: {names}")
    pack, dst = [], 0
    for part in ("hi", "lo"):
        for o in sel:
            op = {"op": "std_perm", "tensor": o["tensor"]}
            if "chunk0" in o:
                op["chunk0"] = o["chunk0"]
            op.update(nch=o["nch"] // 2, in_dim=o["in_dim"], dst=dst, split=part)
            pack.append(op)
            dst += op["nch"] * CHUNK
    return {"from": "pack", "pack": pack}


def _op_index(ops: list[dict], suffix: str, chunk0: int | None = None) -> int:
    """The position of the pack op for `suffix` (the fused q_proj appears twice; chunk0 picks)."""
    hits = [i for i, o in enumerate(ops) if o.get("tensor", "").endswith(suffix)
            and (chunk0 is None or o.get("chunk0", 0) == chunk0)]
    if len(hits) != 1:
        raise OpRangeError(f"gemm route: {len(hits)} pack ops end in {suffix!r}, want one")
    return hits[0]


def gemm_route(spec: ModelSpec, ffn: str = "moe", plan: dict | None = None, q8_split: bool = False) -> dict | None:
    """Per layer type the `gemm_block` the driver reads, plus the contexts / kernels / globals /
    builds the route adds. None when a projection is streamed at q8: the GEMM dequantises the
    q4_1 band law only, and the sequential path is then exactly what it was.

    `ffn="dense"` is Qwen3.5 (recipes/qwen35.py): the same linear / full halves, and in place of
    the router, the shared expert and the routed experts an `ffn_program` -- up|gate then down,
    the shared expert's two GEMMs without its sigmoid gate. `plan` is that family's pack plan's
    `layer_types`, since the op indices the weight buffers name are its own. `q8_split` builds an
    all-q8 route as the exact q4_1 split, which the bf16 route carries as `variants.lean` (OPEN-PREFILL-MODE)."""
    dense = ffn == "dense"
    if spec.quant == "q4_1_f32":
        # The GGUF-direct twin's pool is the f32-scale one (6144 B a chunk); the
        # block-prefill GEMM reads the bf16 chunk law by a hardcoded constant,
        # so a f32-scale set must not advertise the route -- the engine then
        # prefills through step() (decode-as-prefill), which is exact.
        return None
    if not dense and spec.quant_of("shared") == "q8":
        return None
    L, T = layout(spec, ffn=ffn), GEMM_T
    hid, ff = spec.hidden, spec.intermediate if dense else spec.moe_intermediate
    plan = plan if plan is not None else pack_plan(spec)["layer_types"]
    shapes: set[tuple[int, int, str]] = set()
    bf16 = bf16_route(spec, dense) and not q8_split

    def weight(ops: list[dict], idxs: list[int]) -> dict:
        return bf16_weight([ops[i] for i in idxs]) if bf16 else gemm_weight(ops, idxs)

    def ctx(N: int, K: int, fmt: str = "q4_1") -> str:
        if N % 256 or K % 256:
            raise OpRangeError(f"gemm route: [{N}, {K}] is not a multiple of 256 in both dims")
        shapes.add((N, K, fmt))
        return f"{GEMM_FORMATS[fmt][2] if fmt != 'q4_1' else 'gemm_'}n{N}_k{K}"

    def run(N: int, K: int, w: str, weights: dict | None = None) -> dict:
        """A GEMM step of N output rows. When its weight (looked up in `weights`) is a split,
        the dispatch is twice the rows and the step says so; a q8 / bf16 GEMM weight runs on its own kernel."""
        if weights is not None and gemm_format_of(weights[w]) != "q4_1":
            return {"op": "run", "kernel": ctx(N, K, gemm_format_of(weights[w])),
                    "args": [w, f"gemm_x_k{K}", f"gemm_y_n{N}"]}
        if weights is not None and weights[w]["from"] == "pack" and weights[w]["pack"][0].get("split"):
            N2 = 2 * N
            return {"op": "run", "kernel": ctx(N2, K), "args": [w, f"gemm_x_k{K}", f"gemm_y_n{N2}"], "split": True}
        return {"op": "run", "kernel": ctx(N, K), "args": [w, f"gemm_x_k{K}", f"gemm_y_n{N}"]}

    # The routed experts stay on mx, one token at a time, until the token-batched expert
    # kernel lands (the plan's stage 2). The SHARED expert does not: it is the same 1.97 MB
    # for every token of the block, so the route runs it once as two GEMMs (up|gate are
    # contiguous in the pool and both std_perm, so the band law the GEMM reads is already
    # what is packed) and folds it into the residual mx is handed. mx closes on xres + acc.
    moe_args = ["pool", "xres", "consts", "state", "act", "ptab"]     # mx.py's six, ax's order
    if not dense:
        check_buffer_args("mx", moe_args)
    sff = spec.shared_expert_intermediate
    # The token-batched expert kernel (OPEN-MOE-BATCH, designs/moe_batch): one dispatch streams
    # every slot's expert once for up to MB_NT of its tokens. One xclbin, one instruction stream
    # per dispatch length; the driver takes the shortest stream that holds the experts still
    # owed tokens and patches the slots' expert offsets (moebatch). A set without it runs the
    # routed experts on mx, one token at a time.
    E = spec.num_experts
    # A binary ladder down from E. The driver takes the shortest stream that holds what is
    # left, so the rungs decide the padding: a 256-token block leaves ~306 visits a layer,
    # which without a 64 rounds up to 256 + 128 and streams 78 experts nobody asked for.
    mb_slots = [s for s in (E >> i for i in range(30)) if s >= 8 and s % 8 == 0]
    mb_args = ["pool", "mb_x", "mb_h", "mb_y"]
    if not dense:
        check_buffer_args("moe_batch", mb_args)
    moe_batch = {"kernels": {str(s): f"mb_s{s}" for s in mb_slots}, "args": mb_args, "nt": MB_NT}

    # Block attention as two bf16 GEMMs per kv head (OPEN-PREFILL-ATTN, designs/attn_block): the
    # group's 8 query heads x T tokens against the window, scores then values, the row softmax on
    # the host between. The GEMM takes M and K as runtime parameters, so one xclbin carries a
    # stream per 256 rows of window up to ATTN_LMAX; the host chunks a longer window.
    ag_m = (spec.num_heads // spec.num_kv_heads) * T
    ag_tiers = list(range(256, ATTN_LMAX + 1, 256))
    ag_args = ["ag_a", "ag_b", "ag_c"]
    check_buffer_args("attn_block", ag_args)
    attn_block = None
    if spec.has_full and ag_m % 256 == 0 and spec.head_dim % 256 == 0:
        attn_block = {"m": ag_m, "hd": spec.head_dim, "l_max": ATTN_LMAX, "args": ag_args,
                      "kernels_s": {str(L): f"ag_s{L}" for L in ag_tiers},
                      "kernels_pv": {str(L): f"ag_pv{L}" for L in ag_tiers}}

    def ffn_of(lt: str) -> dict:
        # up and gate are the pool's first two ops, contiguous and both std_perm, so one GEMM
        # gives [up | gate] -- the layout the shared expert's up|gate GEMM already has
        pool = plan[lt]["pool"]
        w = {"gffn_ug_w": gemm_weight(pool, [_op_index(pool, "mlp.up_proj.weight"),
                                             _op_index(pool, "mlp.gate_proj.weight")]),
             "gffn_down_w": gemm_weight(pool, [_op_index(pool, "mlp.down_proj.weight")])}
        return {"ffn_program": [run(2 * ff, hid, "gffn_ug_w", w), run(hid, ff, "gffn_down_w", w)],
                "ffn_weights": w}

    def moe_of(lt: str, a_xm: int, a_rout: int, a_res: int) -> tuple[dict, dict, dict]:
        """The MoE tail's keys, in the three places the 35B's manifest has always had them."""
        if dense:
            return {}, {}, {}
        kind = "linear" if lt == LINEAR else "full"
        return ({"moe_kernel": f"mx_{kind}", "moe_args": moe_args},
                {"a_xm": a_xm, "a_rout": a_rout, "a_res": a_res},
                {**shared_of(lt), "moe_batch": moe_batch})

    def shared_of(lt: str) -> dict:
        pool = plan[lt]["pool"]
        sw = {"gshare_w": weight(pool, [_op_index(pool, "share_up_exps_proj.weight"),
                                        _op_index(pool, "share_gate_exps_proj.weight")]),
              "gsdown_w": weight(pool, [_op_index(pool, "share_down_exps_proj.weight")])}
        return {"shared_program": [run(2 * sff, hid, "gshare_w", sw), run(hid, sff, "gsdown_w", sw)],
                "shared_ff": sff, "shared_weights": sw}

    types: dict[str, dict] = {}
    if spec.has_linear:
        pool, consts = plan[LINEAR]["pool"], plan[LINEAR]["consts"]
        nch, vw = spec.lin_qkv_dim, spec.lin_value_width
        out_i = _op_index(consts, "linear_attn.ssm_out_proj.weight")
        split = spec.quant_of("linear_out") == "q8" and not bf16
        if bf16:
            gout = bf16_weight([consts[out_i]])
        elif split:
            # The sequential kernel streams this projection at q8 and the GEMM reads q4_1 only.
            # Re-quantising it costs what OPEN-QUANT-Q8 measured (the reason q8 is native), so
            # the route packs the q8 weight as the exact sum of two q4_1 ones (hi and lo codes,
            # pools split_q4_1_chunks) stacked in one buffer: one GEMM of 2 x hid rows, halves
            # added on the host.
            nq = q4_chunks(hid, vw)
            op = {"op": "std_perm", "tensor": consts[out_i]["tensor"], "nch": nq, "in_dim": vw}
            gout = {"from": "pack", "pack": [{**op, "dst": 0, "split": "hi"},
                                             {**op, "dst": nq * CHUNK, "split": "lo"}]}
        else:
            gout = {"from": "consts", "ops": [out_i]}
        m0, m1, m2 = moe_of(LINEAR, L.A_XM, L.A_ROUT, L.A_RES)
        w = {"gqkvz_w": weight(pool, [_op_index(pool, "linear_attn.qkv_proj.weight"),
                                           _op_index(pool, "self_attn.gate_proj.weight")]),
             "gout_w": gout}
        types[LINEAR] = {
            "kind": "linear", "t": T, "eps": spec.norm_eps,
            # the out projection keeps its own `out_split` flag (older engines read only that)
            "program": [run(nch + vw, hid, "gqkvz_w", w),
                        run(2 * hid, vw, "gout_w") if split else run(hid, vw, "gout_w", w)], **m0,
            "weights": w,
            "qkv_dim": nch, "vw": vw, "key_heads": spec.lin_key_heads, "value_heads": spec.lin_value_heads,
            "head_dim": spec.lin_value_dim, "conv_kernel": spec.conv_kernel, "ff": ff, **m1,
            **({"out_split": True} if split else {}),
            "state_s_off": L.STATE_S_OFF, "s_head_bytes": L.S_HEAD_BYTES, "s_rows": L.S_ROWS,
            **({"conv_dtype": "float32"} if linear_fp32(spec) else {}),
            **m2, **(ffn_of(LINEAR) if dense else {}),
        }
    if spec.has_full:
        pool = plan[FULL]["pool"]
        qw, kvw = spec.attn_q_width, spec.attn_kv_width
        nq = q4_chunks(qw, hid)
        m0, m1, m2 = moe_of(FULL, L.AA_XM, L.AA_ROUT, L.AA_RES)
        w = {"gqkvg_w": weight(pool, [_op_index(pool, "self_attn.q_proj.weight", 0),
                                           _op_index(pool, "self_attn.k_proj.weight"),
                                           _op_index(pool, "self_attn.v_proj.weight"),
                                           _op_index(pool, "self_attn.q_proj.weight", nq)]),
             "go_w": weight(pool, [_op_index(pool, "self_attn.o_proj.weight")])}
        types[FULL] = {
            "kind": "full", "t": T, "eps": spec.norm_eps,
            "program": [run(2 * qw + 2 * kvw, hid, "gqkvg_w", w), run(hid, qw, "go_w", w)], **m0,
            "weights": w,
            "qw": qw, "kvw": kvw, "nh": spec.num_heads, "kvh": spec.num_kv_heads, "hd": spec.head_dim,
            "rot": spec.rotary_dim, "ff": ff, **m1, **m2, **(ffn_of(FULL) if dense else {}),
        }
        if attn_block:
            types[FULL]["attn_block"] = attn_block
    out = {"layer_types": types, "contexts": {}, "kernels": {}, "globals": {}, "builds": {}}
    # Hardware contexts are the scarce thing (every design here takes all eight
    # columns, so contexts time-share the array, and changing one costs ~2.5 ms):
    # the two MoE streams share one xclbin, and the GEMM core program depends on
    # neither N nor K, so every projection shape is an instruction stream over one
    # xclbin. The context points at the first build; a kernel set carries one
    # final.xclbin for the whole GEMM route and one insts.bin per shape.
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""
    kinds = [k for lt, k in ((LINEAR, "linear"), (FULL, "full")) if lt in types and not dense]
    for kind in kinds:
        name = f"mx_{kind}"
        if "mx" not in out["contexts"]:
            out["contexts"]["mx"] = f"{name}/final.xclbin"
        out["kernels"][name] = {"context": "mx", "insts": f"{name}/insts.bin", "patch": "moeroute2", "build": name}
        out["builds"][name] = {"design": "layer_x/mx.py", "build_dir": f"layer_x/build_mx_{kind}{sfx}", "env": {"MX_KIND": kind}}
    # the expert streams share one xclbin (the core program does not depend on the slot count);
    # the x / h / y globals are sized for the longest
    for s in ([] if dense else mb_slots):
        out["contexts"].setdefault("mb", f"mb_s{mb_slots[0]}/final.xclbin")
        name = f"mb_s{s}"
        out["kernels"][name] = {"context": "mb", "insts": f"{name}/insts.bin", "patch": "moebatch", "build": name}
        out["builds"][name] = {"design": "moe_batch/moe_batch.py", "build_dir": f"moe_batch/build_s{s}{sfx}",
                               "env": {"MB_SLOTS": str(s), "MB_NT": str(MB_NT), "MB_HID": str(hid), "MB_FF": str(ff),
                                       "MB_EXPERTS": str(E), "MB_POOL_DOWN": str(L.POOL_DOWN),
                                       "MB_POOL_BYTES": str(L.POOL_BYTES)}}
    if not dense:
        out["globals"]["mb_x"] = mb_slots[0] * hid * MB_NT * 2
        out["globals"]["mb_h"] = mb_slots[0] * ff * MB_NT * 2
        out["globals"]["mb_y"] = mb_slots[0] * hid * MB_NT * 4
    if attn_block:
        hd = spec.head_dim
        # AG_M is baked into the build; the 35B's directories keep the names they have always had
        msfx = "" if ag_m == 2048 else f"_m{ag_m}"
        out["contexts"]["ag"] = f"ag_s{ag_tiers[0]}/final.xclbin"
        for Lw in ag_tiers:
            for tag, K, N in (("s", hd, Lw), ("pv", Lw, hd)):
                name = f"ag_{tag}{Lw}"
                out["kernels"][name] = {"context": "ag", "insts": f"{name}/insts.bin", "build": name}
                out["builds"][name] = {"design": "attn_block/attn_gemm.py", "build_dir": f"attn_block/build_{tag}{Lw}{msfx}{sfx}",
                                       "env": {"AG_M": str(ag_m), "AG_K": str(K), "AG_N": str(N)}}
        # a: Q or P rows [m, K] bf16; b: the tiled K^T or V [K, N] bf16; c: [m, N] f32 -- sized for the widest
        out["globals"]["ag_a"] = ag_m * ATTN_LMAX * 2
        out["globals"]["ag_b"] = ATTN_LMAX * hd * 2
        out["globals"]["ag_c"] = ag_m * ATTN_LMAX * 4
    for N, K, fmt in sorted(shapes):
        q4 = fmt == "q4_1"
        name = f"{'gemm_' if q4 else GEMM_FORMATS[fmt][2]}n{N}_k{K}"
        ctx = "gemm" if q4 else GEMM_FORMATS[fmt][1]
        if ctx not in out["contexts"]:
            out["contexts"][ctx] = f"{name}/final.xclbin"
        out["kernels"][name] = {"context": ctx, "insts": f"{name}/insts.bin", "build": name}
        out["globals"][f"gemm_x_k{K}"] = K * T * 2
        out["globals"][f"gemm_y_n{N}"] = max(out["globals"].get(f"gemm_y_n{N}", 0), N * T * 4)
        out["builds"][name] = {"design": "gemm_q4_prefill/gemm_q4_prefill.py",
                               "build_dir": f"gemm_q4_prefill/build_{'' if q4 else fmt + '_'}n{N}_k{K}_t{T}",
                               "env": {"GQP_N": str(N), "GQP_K": str(K), "GQP_T": str(T),
                                       **({} if q4 else {"GQP_FMT": fmt})}}
    if bf16:
        # 1.1 GiB lighter on the 35B and ~20% slower; the engine loads one of the two
        lean = gemm_route(spec, ffn, plan, q8_split=True)
        out["variants"] = {"lean": lean["layer_types"]}
        for k in ("contexts", "kernels", "builds"):
            out[k].update(lean[k])
        for k, v in lean["globals"].items():
            out["globals"][k] = max(out["globals"].get(k, 0), v)
    return out


# ---- the step program (what the driver runs per layer type), and the kernel sets that serve it
def programs(spec: ModelSpec, max_ctx: int = 4096) -> dict:
    L = layout(spec)
    out: dict = {
        "contexts": {}, "kernels": {}, "layer_types": {},
        "tail": [{"op": "run", "kernel": "ln", "args": ["xres", "zero", "normw", "xresf", "hn"]},
                 {"op": "run", "kernel": "lm", "args": ["lmpool", "hn", "logits"]}],
        "globals": {"xres": spec.hidden * 4, "zero": spec.hidden * 4, "normw": spec.hidden * 2,
                    "xresf": spec.hidden * 4, "hn": spec.hidden * 2, "logits": spec.vocab * 4,
                    "lmpool": L.LMHEAD_POOL_BYTES, "ptab": {"per_row": PTAB_ROW}},
    }
    out["contexts"]["ln"] = "ln/final.xclbin"
    out["contexts"]["lm"] = "lm_head_q8/final.xclbin"
    out["kernels"]["ln"] = {"context": "ln", "insts": "ln/insts.bin", "build": "ln"}
    out["kernels"]["lm"] = {"context": "lm", "insts": "lm_head_q8/insts.bin", "build": "lm_head_q8"}
    # The merged image (ux.py) carries both layer types, so both run in the context named
    # here and the linear stream takes the attention layer's six buffer arguments -- one
    # image, one kernel signature; its `ptab` is never touched (OPEN-DECODE-ONE-CONTEXT).
    merged = merged_image(spec)
    lin_ctx, full_ctx = ("layer", "layer") if merged else ("lx", "ax")
    if spec.has_linear:
        args = ["pool", "xres", "consts", "state", "act", "ptab"] if merged else \
               ["pool", "xres", "consts", "state", "act"]
        check_buffer_args("lx", args)
        out["contexts"][lin_ctx] = "lx0/final.xclbin"
        out["kernels"]["lx0"] = {"context": lin_ctx, "insts": "lx0/insts.bin", "build": "lx0"}
        out["kernels"]["lx1"] = {"context": lin_ctx, "insts": "lx1/insts.bin", "patch": "moeroute2", "build": "lx1"}
        out["layer_types"][LINEAR] = {
            "buffers": {"consts": L.C_BYTES, "act": L.A_BYTES, "state": {"kind": "linear", "bytes": L.STATE_BYTES}},
            "program": [{"op": "run", "kernel": "lx0", "args": args},
                        {"op": "moeroute2", "kernel": "lx1", "act_off": L.A_ROUT},
                        {"op": "run", "kernel": "lx1", "args": args}],
        }
    if spec.has_full:
        args = ["pool", "xres", "consts", "state", "act", "ptab"]
        check_buffer_args("ax", args)
        out["contexts"].setdefault(full_ctx, "ax0/final.xclbin")
        ax0 = {"context": full_ctx, "insts": "ax0/insts.bin", "patch": "attnpos", "build": "ax0"}
        _A = attn(spec)
        if _A and _A.BLOCK:
            # The blocked walk consumes cached + new rows in whole blocks of RB, so the
            # driver streams RB*ceil((valid+1)/RB) - 1 cached rows rather than `valid` --
            # the padding rows sit at or past `pos` and the kernel masks them. The count
            # has to come off the manifest: the row count is patched per token by the
            # host, and a kernel built one way against a driver patching the other way
            # deadlocks on the fifo rather than answering wrongly. The merged image
            # (OPEN_LAYER_ONE_CTX) carries the same attention cores, so the same rb.
            ax0["rb"] = _A.RB
        out["kernels"]["ax0"] = ax0
        out["kernels"]["ax1"] = {"context": full_ctx, "insts": "ax1/insts.bin", "patch": "moeroute2", "build": "ax1"}
        out["layer_types"][FULL] = {
            "buffers": {"consts": L.CA_BYTES, "act": L.AA_BYTES, "state": {"kind": "kv", "row": L.KV_ROW}},
            "program": [{"op": "run", "kernel": "ax0", "args": args},
                        {"op": "moeroute2", "kernel": "ax1", "act_off": L.AA_ROUT},
                        {"op": "run", "kernel": "ax1", "args": args}],
        }
    r = gemm_route(spec)
    if r:
        for k in ("contexts", "kernels", "globals"):
            out[k].update(r[k])
        for lt, gb in r["layer_types"].items():
            out["layer_types"][lt]["gemm_block"] = gb
        for name, types in r.get("variants", {}).items():
            for lt, gb in types.items():
                out["layer_types"][lt].setdefault("gemm_block_variants", {})[name] = gb
    sec = GGUF.section(spec, max_ctx, programs, twins_built=GGUF_EXPERT_OPS_READY)
    if sec:
        # The GGUF-direct view: the SAME builds and chunk law, with the pack ops in their
        # GGUF-reading form. Emitted only once the expert pack ops exist
        # (GGUF_EXPERT_OPS_READY, the section's argument).
        out["gguf"] = sec
    return out


def hf_config_check(spec: ModelSpec) -> dict:
    return {"hidden_size": spec.hidden, "num_hidden_layers": spec.num_layers, "vocab_size": spec.vocab,
            "num_experts": spec.num_experts, "num_experts_per_tok": spec.experts_per_tok,
            "moe_intermediate_size": spec.moe_intermediate, "head_dim": spec.head_dim,
            "num_attention_heads": spec.num_heads, "num_key_value_heads": spec.num_kv_heads,
            "layer_types": list(spec.layer_types)}


def manifest_layout(spec: ModelSpec, max_ctx: int) -> dict:
    """The manifest's `layout` block for this family."""
    R = recipe(spec, max_ctx)
    L, C = R.layout, R.common
    return {
        "hidden": spec.hidden, "vocab": spec.vocab, "real_vocab": spec.real_vocab,
        "chunk_bytes": pool_chunk(spec), "pool_bytes": L.POOL_BYTES,
        "lmhead_pool_bytes": L.LMHEAD_POOL_BYTES, "lmhead_chunk_bytes": Q8_CHUNK,
        "kv_row": L.KV_ROW, "ptab_row": L.PTAB_ROW, "rotary_dim": spec.rotary_dim, "rope_theta": spec.rope_theta,
        "rope_inv_freq": spec.rope_inv_freq(),
        "rout_idx_off": spec.num_experts * 4,
        "moe": {"experts": spec.num_experts, "topk": spec.experts_per_tok,
                "stripe": C.STRIPE, "up_bytes": C.UP_BYTES, "down_core": C.DOWN_PER_CORE * C.DOWN_BAND,
                "pool_down": L.POOL_DOWN, "share_up": L.POOL_SHARE_UP, "share_gate": L.POOL_SHARE_GATE,
                "share_down": L.POOL_SHARE_DOWN},
    }


def builds(spec: ModelSpec) -> dict[str, dict]:
    """name -> {design, build_dir, env}: the kernel sets export_qwen36_kernels.py builds (paths
    relative to open_kernels/designs)."""
    b: dict[str, dict] = {}
    # A q8 variant bakes different pool offsets and fill sizes into its instruction streams,
    # so it is a different kernel set. Only then does the directory name change: a model with
    # no q8 role keeps the name every shipped build already uses (OPEN-QUANT-Q8).
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""
    if merged_image(spec):
        # Same four set names, so the manifest, the driver's kernel names and an export's
        # --only list do not move; one design, four parts, one image.
        for name, part in (("lx0", 0), ("lx1", 1), ("ax0", 2), ("ax1", 3)):
            b[name] = {"design": "layer_x/ux.py", "build_dir": f"layer_x/build_ux{part}{sfx}",
                       "env": {"UX_PART": str(part)}}
    else:
        if spec.has_linear:
            b["lx0"] = {"design": "layer_x/lx.py", "build_dir": f"layer_x/build_lx0{sfx}", "env": {"LX_PART": "0"}}
            b["lx1"] = {"design": "layer_x/lx.py", "build_dir": f"layer_x/build_lx1{sfx}", "env": {"LX_PART": "1"}}
        if spec.has_full:
            b["ax0"] = {"design": "layer_x/ax.py", "build_dir": f"layer_x/build_ax0{sfx}", "env": {"AX_PART": "0"}}
            b["ax1"] = {"design": "layer_x/ax.py", "build_dir": f"layer_x/build_ax1{sfx}", "env": {"AX_PART": "1"}}
    b["ln"] = {"design": "ln/ln.py", "build_dir": "ln/build", "env": {}}
    b["lm_head_q8"] = {"design": "lm_head_q8/lm_head_q8.py", "build_dir": "lm_head_q8/build_full",
                       "env": {"LMHEAD_N": str(spec.vocab), "LMHEAD_K": str(spec.hidden),
                               "LMHEAD_CORES": str(LIMITS["n_cols"])}}
    # No f32-scale twins: a GGUF model runs on the q4_1 builds above, with the
    # section's GGUF-reading pack ops (recipes/gguf.py section()).
    r = gemm_route(spec)
    if r:
        b.update(r["builds"])
    return b


# the design sources a build of this recipe depends on (for the build key), relative to open_kernels/
GEN_KERNELS = "designs/layer_x/gen_kernels.py"      # the design's kernel-TU generator (export_qwen36_kernels.py runs it per spec)
KERNEL_SOURCES = [
    "designs/layer_x/*.py", "designs/layer_x/*.h",
    "designs/gemv_q4/gemv_q4.h", "designs/gemv_q4/gemv_tab.h", "designs/gemv_q4/gemv_q4.py",
    "designs/attn/*.cc", "designs/attn/*.h",
    "designs/dn_glue/*.cc", "designs/dn_glue/*.h", "designs/dn_post/*.cc",
    "designs/router/*.cc", "designs/router/*.h",
    "designs/ln/ln.h", "designs/ln/*.cc", "designs/ln/ln.py", "designs/lin_layer/ln_nr.cc",
    "designs/lm_head_q8/*.py", "designs/lm_head_q8/*.cc", "designs/lm_head_q8/*.h",
    "designs/gemm_q4_prefill/*.py", "designs/gemm_q4_prefill/*.cc", "designs/gemm_q4_prefill/*.h",
    "designs/moe_batch/moe_batch.py", "designs/moe_batch/*.cc", "designs/moe_batch/*.h",
    "designs/attn_block/attn_gemm.py", "../npu_offload/gemm_rtp/gemm_pretiled.py", "../npu_offload/gemm_rtp/npue.py",
    "include/vecmath.h", "include/scalar_fp.h", "ironutil.py", "build_design.py",
]
# compiled only when a role is q8, so listing it here does not move a shipped build key
KERNEL_SOURCES_Q8 = ["designs/gemv_q4/gemv_q8.h"]
# the roles this family's designs can stream at q8 (OPEN-QUANT-Q8). The routed experts have
# their own stripe laws, and the shared expert shares their call sites, so both stay q4_1
# and the packer re-quantizes them; `recipes/load.py` downgrades the rest of the container's
# map to match rather than refusing the model.
Q8_ROLES = frozenset({"attn", "linear", "linear_out"})
