r"""dx: a whole Qwen3 dense layer in ONE xclbin context and ONE instruction stream:

    ln -> gemv q | k | v -> [+ q/k/v bias] -> attention (q/k RMSNorm, full RoPE, no gate) -> gemv o
       -> ln (+residual) -> gemv up | gate (per band) -> silu(gate) * up -> gemv down -> +residual

The same fabric as the MoE designs (layer_x): 8 main cores (Tile(c, 2)) fed by
w (10 KB weight elements), x (4 KB broadcast) and y (256 B results) streams;
the ln helper (Tile(0, 3)); the attention core (Tile(2, 3)). No routing read,
so the whole layer is one dispatch. Geometry from recipes/qwen3.py for the
spec named by OPEN_KERNELS_SPEC.

Activations that are not a whole number of 4 KB elements (xn: 2560 bf16 =
1.25 elements; h: 9728 f32 = 9.5 elements) are streamed as whole elements
(junk past the end) and prepared into the GEMV table by element index
(dense_prep / dense_prep_f32 derive the block range).

A family whose q/k/v projections carry a per-channel bias (Qwen2) streams the
three vectors out of `consts` on a second fifo, one bias element per projection
element: a projection element is KVH/2 heads of f32 and the same heads of a bf16
bias are half that, so the two streams stay in step without interleaving the
fills. attn.h adds it before the norm and the rotation (ATTN_QKV_BIAS).

Args: pool (q k v o up gate down at their offsets), xres f32[HID] (in: the
layer input; out: the layer output), consts [lnw | postln | qn kn], kv (the
layer's KV cache, rows of [K_t | V_t]), act (scratch), ptab (position
records). The KV window / new-row / record words are patched per token by the
driver's attnpos (the stream is built for the placeholder position 1).
Build (WSL): OPEN_KERNELS_SPEC=<qwen3 spec> python build_design.py designs/dense/dx.py designs/dense/build_h2560
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker, WorkerRuntimeBarrier
from aie.iron.controlflow import range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction

HERE = Path(__file__).parent
GEMV = HERE.parent / "gemv_q4"
ATTN = HERE.parent / "attn"
LN = HERE.parent / "ln"
LINL = HERE.parent / "lin_layer"
LX = HERE.parent / "layer_x"
sys.path.insert(0, str(HERE.parent.parent))
from ironutil import Pipeline, include_dirs, piece_tap  # noqa: E402
import ln_split as LS  # noqa: E402
from recipes.load import current_spec  # noqa: E402
from recipes.families import for_spec  # noqa: E402
from recipes.attnknobs import TREE8_STACK, kv_cores, kv_slices, kvslice, tree8, tree8_flags  # noqa: E402
from recipes.dense import one_context, stream_knobs  # noqa: E402
from recipes.qwen36moe import BAND_ROWS, ELEM, band_bytes, roundup  # noqa: E402
from aie.helpers.taplib import TensorAccessPattern  # noqa: E402

SPEC = current_spec()
if int(os.environ.get("GEMV_SCALES_F32", 0)) and SPEC.quant != "q4_1_f32":
    # the export builds this design twice: q4nx chunks and GGUF-direct f32-scale chunks
    from dataclasses import replace
    SPEC = replace(SPEC, quant="q4_1_f32")
QR = for_spec(SPEC)      # dense, or lfm2 for its attention layers
R = QR.recipe(SPEC)
L, G = R.layout, R.geo
HID, FF, N_CORES = G.HID, G.FF, G.N_CORES
QW, KVW = G.QW, G.KVW
ELN, E_A = L.ELN, L.E_A
CALL_BYTES = G.CALL_BYTES
OS = ["-Os"]
STOP = int(os.environ.get("DX_STOP", 99))     # debug: 1 = after q/k/v, 2 = after attention, 3 = after the o proj + norm
assert not G.GATE, "dx.py: the Qwen3 dense recipe has no attention gate"

# GGUF-direct pools (spec.quant == "q4_1_f32"): f32-scale chunks, the gemv
# wrappers compiled with the f32-scale define and the gemv_q4s32 symbol prefix.
F32 = SPEC.quant == "q4_1_f32"
CH = QR.chunk_bytes(SPEC.quant)
GEMV_DEF = ["-DGEMV_Q4_SCALES_F32=1", "-DGEMV_Q4_PREFIX=gemv_q4s32"] if F32 else []
GYSYM = "gemv_q4s32_gy" if F32 else "gemv_q4_gy"
GMSYM = "gemv_q4s32_gms" if F32 else "gemv_q4_gms"


Q8 = SPEC.q8_roles              # the roles the container stores at q8 (OPEN-QUANT-Q8); usually empty


def per_band(K):
    return QR.band_bytes(K, SPEC.quant) // CH


def n_groups(K):
    return QR.band_bytes(K, SPEC.quant) // CALL_BYTES


# A q8 projection's band is the same 64 rows and twice the bytes: four 16-row half-tiles
# per k-tile instead of two chunks (designs/gemv_q4/gemv_q8.h). A q4_1 role gets exactly
# today's numbers, so a model with no q8 role builds the design it always built.
def role_band_bytes(role, K):
    # The q4_1 side is F32-aware: the GGUF-direct f32-scale build (SPEC.quant ==
    # "q4_1_f32") uses 6144-byte chunks rather than q4nx's 5120.
    b = QR.band_bytes(K, SPEC.quant)
    return 2 * b if role in Q8 else b


def role_per_band(role, K):
    return role_band_bytes(role, K) // CH


def role_groups(role, K):
    return role_band_bytes(role, K) // CALL_BYTES


def role_rs(role):
    return 4 if role in Q8 else 2


NEED_Q4_GY = any(r not in Q8 for r in ("attn", "ffn"))
NEED_Q4_GMS = "ffn" not in Q8

# A container that MIXES formats needs BOTH GEMV bodies on the main core, and 16 KB of
# program memory does not hold three entries (.claude/plans/q8-hw-results.md section 2).
# On a mixed spec ONLY, the q4_1 pair folds into one `gemv_q4_gyms` with a runtime
# destination (dst < 0 -> the band's y element, dst >= 0 -> ms + dst) and the GEMV TUs are
# compiled -Oz. An all-q4_1 or an all-q8 spec keeps today's entries, flags and call order.
MIXED = bool(Q8) and NEED_Q4_GY and NEED_Q4_GMS
GEMV_OS = ["-Oz"] if MIXED else OS


# The kernels a main core holds, in a fixed order. A q4_1 entry goes in only while some
# projection still needs it (dead code costs 16 KB program memory); the order for a model
# with no q8 role is the one the design always had.
def _knames():
    ns = ["gyms"] if MIXED else [n for n in ("gy", "gms")
                                 if (n == "gy" and NEED_Q4_GY) or (n == "gms" and NEED_Q4_GMS)]
    ns += ["act", "prep", "prepf"]
    if Q8:
        ns.append("gy8")
    if "ffn" in Q8:
        ns.append("gms8")
    return tuple(ns)


KN = _knames()


def bt(total, off, n):
    return TensorAccessPattern((1, total), off, [1, 1, 1, n], [0, 0, 0, 1])


ATTN_FLAGS = QR.attn_flags(G, QR.probe_env().items())  # recipes/dense.py: the one list, shared with the gate
QKVB = G.QKVB
QLOCAL = bool(G.QLOCAL)
NPTAB, CSE = G.PTAB_ELEMS, G.PTAB_CS_ELEM              # elements per position record; which holds cos / sin
if NPTAB > 1:
    ATTN_FLAGS.append("-DATTN_PTAB_SPLIT=1")
for _k, _v in QR.probe_env().items():               # ATTN_NULL / ATTN_ABL: see attn.h.
    if _k not in ("ATTN_RB", "ATTN_FAST", "ATTN_TREE8", "ATTN_KVSLICE", "DX_WRING", "DX_WORDER", "DX_ONECTX"):   # RB is in the flags above via G.RB; FAST picks G itself.
        ATTN_FLAGS.append(f"-D{_k}={_v}")              # In the build key -- recipes/cache.py.
ACORES, NHL, RB = G.ACORES, G.NHL, G.RB
NSHIM = 8                                              # NPU2 shim columns, two MM2S channels each
KVSL = kvslice(SPEC, ACORES, RB, QKVB, G.WINDOW) > 0    # per-core windows on their own channels (OPEN-ATTN-KVSLICE)
KVC = kv_cores(SPEC, G.NH, G.KVH, G.HD, RB, KVSL)       # attention cores per kv head (attn.h ATTN_G5): 0, 1 or 2
GRP = G.NH // G.KVH
if KVC == 2:
    SPLIT = (3, 2)                                     # the 5 heads of a kv head: the longer part sets the pace
    ACORES = 2 * G.KVH
    CORE_NHL = [SPLIT[c % 2] for c in range(ACORES)]
    CORE_H0 = [(c // 2) * GRP + (0 if c % 2 == 0 else SPLIT[0]) for c in range(ACORES)]
    NHL = max(SPLIT)
elif KVC:
    ACORES, NHL = G.KVH, GRP
if KVC:
    ATTN_FLAGS = [f for f in ATTN_FLAGS if not f.startswith("-DATTN_NHL=")] + [f"-DATTN_NHL={NHL}"]
if KVC != 2:
    CORE_NHL, CORE_H0 = [NHL] * ACORES, [c * NHL for c in range(ACORES)]
T8 = tree8(SPEC, NHL, G.RB, G.HD)
if T8:
    ATTN_FLAGS.extend(tree8_flags(4))
elif KVC:                                              # TREE8's companions, the G5 tree in its place
    ATTN_FLAGS.extend([f for f in tree8_flags(4) if not f.startswith("-DATTN_TREE8")] + ["-DATTN_G5=1"])
if KVSL:
    KVS, KVB = kv_slices(G.NH, G.KVH, ACORES, 2 if KVC else 1, CORE_H0)
    KW_GROUPS = sorted(set(KVB))                       # one window stream per distinct slice, read by its cores
    _mm2s = [0] * NSHIM                                # this design's own shim MM2S producers: lni, w_c, x, ain
    for _c in [0, 1, 2] + list(range(N_CORES)):
        _mm2s[_c] += 1
    KW_COLS = [c for c in range(NSHIM) if _mm2s[c] < 2]
    assert len(KW_COLS) >= len(KW_GROUPS), (f"dx.py KVSLICE: {len(KW_GROUPS)} window streams need a free shim MM2S "
                                            f"channel each and only columns {KW_COLS} have one; build with ATTN_KVSLICE=0")
    ATTN_FLAGS.append(f"-DATTN_KVS={KVS}")
    if KVC:
        ATTN_FLAGS.append("-DATTN_KVB_ALIGN=1")
    E_W = RB * 2 * KVS * G.HD * 2                      # one element: RB rows of [K slice | V slice]
ASTACK = TREE8_STACK if (T8 or KVC) else 0x1800
WRING, WORDER = stream_knobs(SPEC)                     # OPEN-DECODE-STREAM
ONE_CTX = one_context(SPEC)                            # the head runs on these cores, as a second stream
HEAD = int(os.environ.get("DX_HEAD", 0))               # 1: build that head stream instead of the layer's
assert ONE_CTX or not HEAD, "DX_HEAD: this spec has no one-context head"
NB_HEAD = L.LMHEAD_BANDS // N_CORES if ONE_CTX else 0
LM_ROWS = L.LMHEAD_BANDS * BAND_ROWS
assert not ONE_CTX or (L.LMHEAD_BANDS % N_CORES == 0 and not G.SANDWICH and NEED_Q4_GY and not MIXED and not G.QKVB
                       and L.LMHEAD_BAND_BYTES == QR.band_bytes(HID, SPEC.quant))
OGH = min(NHL, G.HPO)                                  # heads in one og element (attn.h's kOGH)
N_OG = NHL // OGH                                      # og elements a core emits
LN_FLAGS = [f"-DLN_N={HID}", f"-DLN_EPS={G.EPS:g}f"]
if SPEC.norm_groups != 1:                  # ln.h defaults it to 1; adding the flag would change
    LN_FLAGS.append(f"-DLN_GROUPS={SPEC.norm_groups}")   # every other family's build line (K2: 2)


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def dx(pool: In, xres: InOut, consts: In, kv: InOut, act: InOut, ptab: In, *, stop: CompileTime[int] = 99,
       srchash: CompileTime[int] = 0):
    elem = np.ndarray[(CALL_BYTES,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(ELEM // 2,), np.dtype[bfloat16]]
    y_ty = np.ndarray[(BAND_ROWS,), np.dtype[np.float32]]
    tab_ty = np.ndarray[(G.TAB_BYTES,), np.dtype[np.uint8]]
    ms_ty = np.ndarray[(G.MS_FLOATS,), np.dtype[np.float32]]
    u8_ln = np.ndarray[(ELN,), np.dtype[np.uint8]]
    u8_a = np.ndarray[(E_A,), np.dtype[np.uint8]]
    u8_ab = np.ndarray[(E_A // 2,), np.dtype[np.uint8]]    # the same heads of a bf16 bias
    pool_ty = np.ndarray[(L.POOL_BYTES,), np.dtype[np.uint8]]
    xres_ty = np.ndarray[(HID,), np.dtype[np.float32]]
    consts_ty = np.ndarray[(L.CD_BYTES,), np.dtype[np.uint8]]
    kv_ty = np.ndarray[(L.KV_BYTES,), np.dtype[np.uint8]]
    act_ty = np.ndarray[(L.AD_BYTES,), np.dtype[np.uint8]]
    ptab_ty = np.ndarray[(L.PTAB_BYTES,), np.dtype[np.uint8]]
    pb_ty = np.ndarray[(8 if RB > 1 else 4,), np.dtype[np.int32]]   # the attention parameter block:
                                                                    # [pos, nf, seen, -] + [blocks, remainder] when blocked
    bhd = np.ndarray[(G.HD,), np.dtype[bfloat16]]
    brow = np.ndarray[(KVW,), np.dtype[bfloat16]]
    og_ty = np.ndarray[(OGH * G.HD,), np.dtype[bfloat16]]   # attn_fin writes kOGH heads at a time
    fcs = np.ndarray[(G.ROT,), np.dtype[np.float32]]
    fhd = np.ndarray[(G.HD,), np.dtype[np.float32]]
    QWL = NHL * G.HD if G.QLOCAL else QW               # ATTN_QLOCAL: this core's heads only
    fq = (np.ndarray[(2 * QWL,), np.dtype[bfloat16]]   # ATTN_VEXP: q pre-split, [hi | lo]
          if G.VEXP else np.ndarray[(QWL,), np.dtype[np.float32]])
    fml = np.ndarray[(2 * G.MLS,), np.dtype[np.float32]]   # [m | l], stride MLS (padded when ATTN_VEXP)
    foacc = np.ndarray[(NHL * G.HD,), np.dtype[np.float32]]   # this core's heads only
    i32 = np.int32

    inc = include_dirs() + [str(GEMV), str(ATTN), str(LN), str(LINL)]

    def ef(sym, src, args, flags=OS, prefix=None):
        return ExternalFunction(sym, source_file=str(src), arg_types=args, include_dirs=inc, compile_flags=flags,
                                symbol_prefix=prefix)

    # One ExternalFunction per name in KN, in that order: a q4_1 entry only while a
    # projection still uses it, a q8 one only when a role is q8 -- an ExternalFunction that
    # exists changes the build, so a q4_1 model must see exactly the set it always saw.
    # The q4_1 entries use GYSYM/GMSYM so the GGUF-direct f32-scale build (SPEC.quant ==
    # "q4_1_f32") picks the gemv_q4s32 wrappers and the f32-scale compile defines.
    mk = {"gy": lambda: ef(GYSYM, HERE / "gemv_q4_gy.cc", [elem, tab_ty, y_ty, i32, i32, i32], GEMV_OS + GEMV_DEF),
          "gms": lambda: ef(GMSYM, HERE / "gemv_q4_gms.cc", [elem, tab_ty, ms_ty, i32, i32, i32], GEMV_OS + GEMV_DEF),
          "gyms": lambda: ef("gemv_q4_gyms", HERE / "gemv_q4_gyms.cc",
                             [elem, tab_ty, y_ty, ms_ty, i32, i32, i32], GEMV_OS),
          "act": lambda: ef("dense_act", HERE / "dense_act.cc", [ms_ty, y_ty]),
          "prep": lambda: ef("dense_prep", HERE / "dense_prep.cc", [x_ty, tab_ty, i32, i32]),
          "prepf": lambda: ef("dense_prep_f32", HERE / "dense_prep_f32.cc", [x_ty, tab_ty, i32, i32]),
          "gy8": lambda: ef("gemv_q8_gy", HERE / "gemv_q8_gy.cc", [elem, tab_ty, y_ty, i32, i32, i32], GEMV_OS),
          "gms8": lambda: ef("gemv_q8_gms", HERE / "gemv_q8_gms.cc", [elem, tab_ty, ms_ty, i32, i32, i32], GEMV_OS)}
    KF = [mk[n]() for n in KN]
    f_nr = ef("ln_nr", LINL / "ln_nr.cc", [u8_ln] * 4, LN_FLAGS)
    f_lny = ef("ln_y", LN / "ln_y.cc", [u8_ln] * 5 + [i32], LN_FLAGS)
    f_lnx = ef("ln_xn", LN / "ln_xn.cc", [u8_ln] * 6, LN_FLAGS)
    # The fused norm-close add at this spec's split piece count, generated by
    # gen_kernels.py into HERE (ln_add{pieces+1}: residual + one element per piece, per
    # half). The streamed close accumulates with ln_add2 instead (ln_split.py).
    NP = len(G.DOWN_SPLIT)
    f_add = (ef(f"ln_add{NP + 1}", HERE / f"ln_add{NP + 1}.cc", [u8_ln] * (NP + 2), LN_FLAGS)
             if G.DOWN_SPLIT and not G.NORM_SPLIT else None)
    f_add2 = ef("ln_add2", LN / "ln_add2.cc", [u8_ln] * 3, LN_FLAGS) if G.NORM_SPLIT else None
    f_nr32 = ef("ln_nr32", LN / "ln_nr32.cc", [u8_ln] * 4 + [i32], LN_FLAGS) if G.SANDWICH else None
    # Split down + sandwich: the post-FFN norm sees the pieces' SUM (ln_nr32x{n}, generated).
    f_nr32x = (ef(f"ln_nr32x{NP}", HERE / f"ln_nr32x{NP}.cc", [u8_ln] * (2 * NP + 2) + [i32], LN_FLAGS)
               if G.SANDWICH and G.DOWN_SPLIT else None)
    pz = [u8_a] if NPTAB > 1 else []                        # the record's second element
    f_meta = ef("attn_meta", ATTN / "attn_meta.cc", [u8_a, u8_a] + pz + [bhd, bhd, fcs, pb_ty], ATTN_FLAGS)
    bz = [u8_ab] if QKVB else []                            # the bias element, when the family has one
    f_q = ef("attn_q", ATTN / "attn_q.cc", [u8_a] + bz + [bhd, fcs, fq, i32], ATTN_FLAGS)
    f_k = ef("attn_k", ATTN / "attn_k.cc", [u8_a] + bz + [bhd, fcs, fhd, brow, i32], ATTN_FLAGS)
    f_v = ef("attn_v", ATTN / "attn_v.cc", [u8_a] + bz + [brow, i32], ATTN_FLAGS)
    f_init = ef("attn_init", ATTN / "attn_init.cc", [foacc, fml], ATTN_FLAGS)
    h0_arg = [i32] if ACORES > 1 else []                       # only a split needs the head offset
    if KVSL:                                               # the window from the core's own fifo: blocks, then the tail
        u8_w = np.ndarray[(E_W,), np.dtype[np.uint8]]
        f_step = ef("attn_tailw", ATTN / "attn_tailw.cc", [u8_w, fq, foacc, fml, pb_ty, i32], ATTN_FLAGS)
    else:
        f_step = ef("attn_step", ATTN / "attn_step.cc", [u8_a, u8_a, fq, foacc, fml, pb_ty] + h0_arg, ATTN_FLAGS)
    f_stepn = ef("attn_step_new", ATTN / "attn_step_new.cc", [brow, brow, fq, foacc, fml] + h0_arg, ATTN_FLAGS)
    if KVSL:
        f_stepb = ef("attn_stepw", ATTN / "attn_stepw.cc", [u8_w, fq, foacc, fml, pb_ty, i32], ATTN_FLAGS)
    else:
        f_stepb = (ef("attn_stepb", ATTN / "attn_stepb.cc", [u8_a] * (2 * RB) + [fq, foacc, fml, pb_ty] + h0_arg,
                      ATTN_FLAGS) if RB > 1 else None)
    f_fin = ef("attn_fin_ng", ATTN / "attn_fin_ng.cc", [foacc, fml, og_ty, i32], ATTN_FLAGS)
    # another head count compiles attn.h at its own ATTN_NHL under prefixed symbols; each core links only its own set
    CT = {NHL: (foacc, og_ty, [f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin] + ([f_stepb] if RB > 1 else []))}
    for n in sorted(set(CORE_NHL) - {NHL}):
        fl, px = [f for f in ATTN_FLAGS if not f.startswith("-DATTN_NHL=")] + [f"-DATTN_NHL={n}"], f"h{n}"
        fa, ot = np.ndarray[(n * G.HD,), np.dtype[np.float32]], np.ndarray[(min(n, G.HPO) * G.HD,), np.dtype[bfloat16]]
        CT[n] = (fa, ot, [ef("attn_meta", ATTN / "attn_meta.cc", [u8_a, u8_a] + pz + [bhd, bhd, fcs, pb_ty], fl, px),
                          ef("attn_q", ATTN / "attn_q.cc", [u8_a] + bz + [bhd, fcs, fq, i32], fl, px),
                          ef("attn_k", ATTN / "attn_k.cc", [u8_a] + bz + [bhd, fcs, fhd, brow, i32], fl, px),
                          ef("attn_v", ATTN / "attn_v.cc", [u8_a] + bz + [brow, i32], fl, px),
                          ef("attn_init", ATTN / "attn_init.cc", [fa, fml], fl, px),
                          ef("attn_tailw", ATTN / "attn_tailw.cc", [u8_w, fq, fa, fml, pb_ty, i32], fl, px),
                          ef("attn_step_new", ATTN / "attn_step_new.cc", [brow, brow, fq, fa, fml] + h0_arg, fl, px),
                          ef("attn_fin_ng", ATTN / "attn_fin_ng.cc", [fa, fml, ot, i32], fl, px),
                          ef("attn_stepw", ATTN / "attn_stepw.cc", [u8_w, fq, fa, fml, pb_ty, i32], fl, px)])

    # ---- fifos
    if WRING:
        # channels 0 / 1: aie2p memtiles split their BDs 24 / 24 between even and odd channels
        assert WRING <= 24, "dx: a memtile ring deeper than 24 does not fit one BD pool"
        of_wm = [ObjectFifo(elem, name=f"wm{c}", depth=WRING) for c in range(N_CORES)]
        of_w = [ObjectFifo(elem, name=f"w{c}", depth=2) for c in range(N_CORES)]
        for c in range(N_CORES):
            ObjectFifoLink(of_wm[c].cons(channel=0), [of_w[c].prod(channel=1)], Tile(c, 1), [], [0])
        w_src = of_wm
    else:
        of_w = [ObjectFifo(elem, name=f"w{c}", depth=2) for c in range(N_CORES)]
        w_src = of_w
    of_y = [ObjectFifo(y_ty, name=f"y{c}", depth=2) for c in range(N_CORES)]
    # The x stream: the activation elements the main cores take in one go (the layer's
    # norms and the o projection's table). At HID 4096 that is two elements; at HID 5120
    # (Qwen3-14B) it is three, and the fifo has to hold as many as the largest acquire.
    of_x = ObjectFifo(x_ty, name="x", depth=max(2, G.XN_ELEMS, G.OG_ELEMS, G.XM_ELEMS))
    # the largest acquire the norm body makes: 3 streamed ([x0 x1 w]), or 5 fused
    # ([x0 x1 w a0 a1]) -- the split close acquires NP+1 fused / 2 streamed (ln_split.py)
    _lni_depth = max(3 if G.NORM_SPLIT else 5,
                     (len(G.DOWN_SPLIT) + 1) if (G.DOWN_SPLIT and not G.NORM_SPLIT) else 0,
                     (2 * len(G.DOWN_SPLIT) + 1) if (G.DOWN_SPLIT and G.SANDWICH and not G.NORM_SPLIT) else 0)
    of_lni = ObjectFifo(u8_ln, name="lni", depth=_lni_depth)
    of_lno = ObjectFifo(u8_ln, name="lno", depth=1)      # one output element at a time (8 KB elements at 4096 wide)
    of_ain = ObjectFifo(u8_a, name="ain", depth=max(4, 1 + NPTAB + 1) if KVSL else max(4, 2 * RB + 2, 1 + NPTAB + 1))   # a block is acquired at once
    # Two block elements: the DMA fills the next block while the core computes this one.
    of_kw = [ObjectFifo(u8_w, name=f"kw{g}", depth=2) for g in range(len(KW_GROUPS))] if KVSL else []
    # Attention over ACORES cores: heads are independent, so each core owns NHL of
    # them and drains its own og element. Separate fifos + separate drains at
    # offsets is the pattern the GEMV cores already use below; a memtile join()
    # would do it in one stream, but nothing in this tree uses join yet.
    # of_aout carries the two KV cache rows ONLY. It used to carry core 0's og as well,
    # which is what forced every og element to be KVW wide and so fixed the heads per
    # element at HPO -- and with it ACORES at NH/HPO. An og element is now the core's own
    # heads, and core 0 has a fifo like every other core.
    of_aout = ObjectFifo(brow, name="aout", depth=2)
    if KVC:
        # more og streams than free shim S2MM channels: consecutive cores join in memtiles (at most 6 inputs each)
        # the weight ring holds S2MM channel 0 of every memtile, so a join there takes 5 at most
        OGJ_N = 4 if KVC == 1 or WRING else 6
        OGJ = [list(range(g, min(g + OGJ_N, ACORES))) for g in range(0, ACORES, OGJ_N)]
        ogj_ty = [np.ndarray[(sum(CORE_NHL[c] for c in cs) * G.HD,), np.dtype[bfloat16]] for cs in OGJ]
        of_ogj = [ObjectFifo(ogj_ty[j], name=f"ogj{j}", depth=1) for j in range(len(OGJ))]
        _parts = [of_ogj[j].prod().join([sum(CORE_NHL[c] for c in cs[:i]) * G.HD for i in range(len(cs))], tile=Tile(2 + j, 1),
                                        obj_types=[CT[CORE_NHL[c]][1] for c in cs], names=[f"og{c}" for c in cs],
                                        depths=[1] * len(cs))
                  for j, cs in enumerate(OGJ)]
        of_og = [p for ps in _parts for p in ps]
    else:
        of_og = [ObjectFifo(og_ty, name=f"og{c}", depth=2) for c in range(ACORES)]
    # The bias stream. Its own fifo rather than more elements on `ain`: the core needs bias
    # element i beside projection element i, and one fifo would mean either interleaving the
    # fills (one DMA descriptor per element) or holding the whole bias in the core's L1.
    of_abias = ObjectFifo(u8_ab, name="abias", depth=4) if QKVB else None

    PB_H, NG_H = per_band(HID), n_groups(HID)
    PB_Q, NG_Q = per_band(QW), n_groups(QW)
    PB_F, NG_F = per_band(FF), n_groups(FF)

    def gemv_bands(win, yout, tab, f_gy, nbands, ngroups, pb, rs=2, ms=None):
        """`ms` is passed only by the folded mixed-format entry, which takes both
        destinations and picks between them with dst (-1 = this band's y element)."""
        for _ in range_(nbands):
            ye = yout.acquire(1)
            for g in range_(ngroups):
                we = win.acquire(1)
                if ms is None:
                    f_gy(we, tab, ye, g, pb, rs)
                else:
                    f_gy(we, tab, ye, ms, g, pb, -1)
                win.release(1)
            yout.release(1)

    def role_bands(win, yout, tab, K, role, nbands, KK, ms=None):
        """`nbands` bands of a KK-wide projection of `role`, at that role's weight format."""
        if role in Q8:
            gemv_bands(win, yout, tab, K["gy8"], nbands, role_groups(role, KK), role_per_band(role, KK), 4)
        elif MIXED:
            gemv_bands(win, yout, tab, K["gyms"], nbands, n_groups(KK), per_band(KK), 2, ms)
        else:
            gemv_bands(win, yout, tab, K["gy"], nbands, n_groups(KK), per_band(KK), 2)

    def acq(fifo, n):
        e = fifo.acquire(n)
        return [e] if n == 1 else e            # acquire(1) yields the element itself

    def main_body(win, xin, yout, tab, ms, *rest):
        if not ONE_CTX:
            return layer_main(win, xin, yout, tab, ms, rest)
        mode, bar, fns = rest[0], rest[1], rest[2:]
        bar.wait_for_value(1)
        layer_main(win, xin, yout, tab, ms, fns, mode)

    def layer_main(win, xin, yout, tab, ms, fns, mode=None):
        K = dict(zip(KN, fns))
        f_prep, f_prepf, f_silu = K["prep"], K["prepf"], K["act"]
        if "ffn" in Q8:
            gms, pb_u, ng_u = K["gms8"], role_per_band("ffn", HID), role_groups("ffn", HID)
        else:
            gms, pb_u, ng_u = (K["gyms"] if MIXED else K["gms"]), PB_H, NG_H

        def band(we, ye, g, dst):
            """One up | gate band into ms + dst. The folded entry takes the y pointer too,
            so on a mixed core the band's y element is acquired first -- the shape
            `gemv_bands` already runs (acquire y, stream the w elements, release)."""
            if MIXED:
                gms(we, tab, ye, ms, g, pb_u, dst)
            else:
                gms(we, tab, ms, g, pb_u, dst)
        # q | k | v against xn (K = HID; XN_ELEMS elements)
        xe = acq(xin, G.XN_ELEMS)
        for i in range(G.XN_ELEMS):
            f_prep(xe[i], tab, HID, i)
        if mode is None:
            role_bands(win, yout, tab, K, "attn", G.Q_PC + 2 * G.KV_PC, HID, ms)
        else:
            # read after the x data landed: read at the barrier, it was the previous dispatch's word
            gemv_bands(win, yout, tab, K["gy"], mode[1], n_groups(HID), per_band(HID), 2)
        xin.release(G.XN_ELEMS)
        if stop == 1:
            return
        if mode is not None:
            for _ in range_(mode[0]):
                layer_tail(win, xin, yout, tab, ms, K, band, f_prep, f_prepf, f_silu, ng_u)
            return
        layer_tail(win, xin, yout, tab, ms, K, band, f_prep, f_prepf, f_silu, ng_u)

    def layer_tail(win, xin, yout, tab, ms, K, band, f_prep, f_prepf, f_silu, ng_u):
        # o against og (K = QW)
        if G.OG_ELEMS <= 2:
            oe = acq(xin, G.OG_ELEMS)
            for i in range(G.OG_ELEMS):
                f_prep(oe[i], tab, QW, i)
            role_bands(win, yout, tab, K, "attn", G.O_PC, QW, ms)
            xin.release(G.OG_ELEMS)
        else:
            # Gemma 4's global layers: q is 16 x 512 wide, so og is four x elements and the
            # depth-2 x fifo cannot hold it at once. The prep places each element in the
            # table by its index, so taking them one at a time -- as down's h already does --
            # builds the same table; every family with og <= 2 elements is untouched.
            for i in range(G.OG_ELEMS):
                oe1 = xin.acquire(1)
                f_prep(oe1, tab, QW, i)
                xin.release(1)
            role_bands(win, yout, tab, K, "attn", G.O_PC, QW, ms)
        if stop == 2:
            return
        # up | gate per band against xm (K = HID), silu -> h band
        me = acq(xin, G.XM_ELEMS)
        for i in range(G.XM_ELEMS):
            f_prep(me[i], tab, HID, i)
        for _ in range_(G.UP_PC):
            ye = yout.acquire(1) if MIXED else None
            for g in range_(ng_u):
                we = win.acquire(1)
                band(we, ye, g, G.MS_U)
                win.release(1)
            for g in range_(ng_u):
                we = win.acquire(1)
                band(we, ye, g, G.MS_G)
                win.release(1)
            if not MIXED:
                ye = yout.acquire(1)
            f_silu(ms, ye)
            yout.release(1)
        xin.release(G.XM_ELEMS)
        if stop == 3:
            return
        # down against h (K = FF; H_ELEMS f32 elements). With the split (G.DOWN_SPLIT) the
        # reduction over FF runs in K pieces: each piece's h elements into the table -- which
        # only ever holds one piece -- then that piece's bands, an ordinary GEMV of K = piece
        # into its own y elements. The norm helper adds the pieces' outputs.
        for k in (G.DOWN_SPLIT or (FF,)):
            for i in range_(roundup(k * 4, ELEM) // ELEM):
                he = xin.acquire(1)
                f_prepf(he, tab, k, i)
                xin.release(1)
            role_bands(win, yout, tab, K, "ffn", G.DOWN_PC, k, ms)

    def ln_body(ain, aout, f_nr, f_lny, f_lnx, *rest):
        if not ONE_CTX:
            return layer_ln(ain, aout, f_nr, f_lny, f_lnx, rest)
        mode, bar = rest[0], rest[1]
        bar.wait_for_value(1)
        layer_ln(ain, aout, f_nr, f_lny, f_lnx, (), mode)

    def layer_ln(ain, aout, f_nr, f_lny, f_lnx, rest, mode=None):
        # 1. the layer-entry norm: [x0 x1 lnw] -> [xn]; with w = normw it is the head's final norm
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
        if mode is not None:
            for _ in range_(mode[0]):
                layer_ln_tail(ain, aout, f_lny, f_lnx, rest)
            return
        layer_ln_tail(ain, aout, f_lny, f_lnx, rest)

    def layer_ln_tail(ain, aout, f_lny, f_lnx, rest):

        def post_norm(f_nr32):
            # a sandwich norm on a block output: [o0 o1 w] -> [t0] [t1] (fp32 halves)
            e = ain.acquire(3)
            for i in range(2):
                o = aout.acquire(1)
                f_nr32(e[0], e[1], e[2], o, i)
                aout.release(1)
            ain.release(3)

        def add_norm(with_xn):
            # [x0 x1 w a0 a1] -> [y0] [y1] [xn]
            e = ain.acquire(5)
            for i in range(2):
                o = aout.acquire(1)
                f_lny(e[0], e[1], e[3], e[4], o, i)
                aout.release(1)
            if with_xn:
                o = aout.acquire(1)
                f_lnx(e[0], e[1], e[3], e[4], e[2], o)
                aout.release(1)
            ain.release(5)

        if G.SANDWICH:
            f_nr32 = rest[0]
            if stop >= 3:                      # group 2 runs from the o projection on
                post_norm(f_nr32)              # 2a. t = post_attn_norm(out)
                add_norm(True)                 # 2b. res = x + t; xm = pre_ffn_norm(res)
            if stop >= 99:                     # group 3 only in the full layer
                post_norm(f_nr32)              # 3a. t2 = post_ffn_norm(out2)
                add_norm(False)                # 3b. xres = res + t2
        else:
            if stop >= 3:                      # group 2 runs from the o projection on
                add_norm(True)                 # 2. res = x + out; xm = post_attn_norm(res)
            if stop >= 99:                     # group 3 only in the full layer
                add_norm(True)                 # 3. xres = res + out2 (the xn is junk)

    def ln_body_split(ain, aout, f_nr, f_lny, f_lnx, f_add):
        """The norm helper when the down GEMV ran in K pieces (G.DOWN_SPLIT).

        Step 3 then adds the residual and every piece's partial output per half -- which
        is what the generated `ln_add{k}` does (designs/dense/gen_kernels.py). Steps 1
        and 2 are ln_body's: the split is in the FFN's tail only.

        A separate body, not a defaulted argument: IRON presents the function it is
        given, and a family that does not split must keep the kernel it always built.
        """
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)

        def add_norm(with_xn):
            # [x0 x1 w a0 a1] -> [y0] [y1] [xn]
            e = ain.acquire(5)
            for i in range(2):
                o = aout.acquire(1)
                f_lny(e[0], e[1], e[3], e[4], o, i)
                aout.release(1)
            if with_xn:
                o = aout.acquire(1)
                f_lnx(e[0], e[1], e[3], e[4], e[2], o)
                aout.release(1)
            ain.release(5)

        def add_norm_split():
            # [res_i piece0_i piece1_i ...] -> [xres_i]: the pieces' partial outputs
            # sum to the down projection, and the residual adds to it.
            nin = len(f_add.arg_types()) - 1   # the residual + one element per piece
            for _ in range(2):
                e = ain.acquire(nin)
                o = aout.acquire(1)
                f_add(*e, o)
                aout.release(1)
                ain.release(nin)

        if stop >= 3:                          # group 2 runs from the o projection on
            add_norm(True)                     # 2. res = x + out; xm = post_attn_norm(res)
        if stop >= 99:                         # group 3 only in the full layer
            add_norm_split()                   # 3. xres = res + sum of the piece outputs

    def ln_body_split_sandwich(ain, aout, f_nr, f_lny, f_lnx, f_add, f_nr32, f_nr32x):
        """ln_body_split for a sandwich-norm family (Gemma 4's global layers: the down
        split and the sandwich norms arrive together, driven by the act budget).

        Group 2 is the sandwich sequence layer_ln_tail runs -- t = post_attn_norm(out)
        (ln_nr32, halves to DDR), then res = x + t and xm = pre_ffn_norm(res) --
        because that is what the shim's tg_t/taskgroup sequence feeds and drains
        (see _sequence's G.SANDWICH branch). ln_body_split's plain add_norm here fed
        the ln core a 5-element acquire against tg_t's 3-element fill and
        2-element drain: deadlock, ERT state 8 on the first split layer.
        """
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)

        def post_norm():
            # [o0 o1 w] -> [t0] [t1] (fp32 halves), as in layer_ln_tail
            e = ain.acquire(3)
            for i in range(2):
                o = aout.acquire(1)
                f_nr32(e[0], e[1], e[2], o, i)
                aout.release(1)
            ain.release(3)

        def add_norm(with_xn):
            # [x0 x1 w t0 t1] -> [y0] [y1] [xn]
            e = ain.acquire(5)
            for i in range(2):
                o = aout.acquire(1)
                f_lny(e[0], e[1], e[3], e[4], o, i)
                aout.release(1)
            if with_xn:
                o = aout.acquire(1)
                f_lnx(e[0], e[1], e[3], e[4], e[2], o)
                aout.release(1)
            ain.release(5)

        if stop >= 3:                          # group 2 runs from the o projection on
            post_norm()                        # 2a. t = post_attn_norm(out)
            add_norm(True)                     # 2b. res = x + t; xm = pre_ffn_norm(res)
        def post_norm2():
            # [p0_0 p0_1 p1_0 p1_1 ... w] -> [t2_0] [t2_1]: the down GEMV ran in K pieces, so
            # the post-FFN norm sees their sum (ln_nr32x{n}), never one piece alone.
            nin = len(f_nr32x.arg_types()) - 2   # piece halves + w (y and i are the output/flag)
            e = ain.acquire(nin)
            for i in range(2):
                o = aout.acquire(1)
                f_nr32x(*e, o, i)
                aout.release(1)
            ain.release(nin)

        if stop >= 99:                         # group 3 only in the full layer
            post_norm2()                       # 3a. t2 = post_ffn_norm(sum of the pieces)
            add_norm(False)                    # 3b. xres = res + t2

    def _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
              f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, h0, bias_in=None, kw=None):
        # [qn | kn] then the position record, which is NPTAB elements wide: every family
        # until Qwen2.5-3B had exactly one, and acquiring fewer elements than the fill
        # delivers would leave the rest to be read as q.
        e = ain.acquire(1 + NPTAB)
        if NPTAB > 1:
            f_meta(e[0], e[1], e[1 + CSE], qn, kn, cs, pb)
        else:
            f_meta(e[0], e[1], qn, kn, cs, pb)
        ain.release(1 + NPTAB)
        if QLOCAL:
            # every core still takes every q element off the broadcast, but stores only its
            # own heads' -- numbered from 0, which is where attn.h ATTN_QLOCAL looks for them
            assert bias_in is None and h0 % G.HPE == 0 and NHL % G.HPE == 0
            e0, ne = h0 // G.HPE, NHL // G.HPE
            for n_skip in (e0, None, G.Q_AIN_ELEMS - e0 - ne):
                if n_skip is None:
                    for h in range_(ne):
                        e = ain.acquire(1)
                        f_q(e, qn, cs, qs, h)
                        ain.release(1)
                elif n_skip > 0:
                    for _ in range_(n_skip):
                        ain.acquire(1)
                        ain.release(1)
        else:
            for h in range_(G.Q_AIN_ELEMS):
                e = ain.acquire(1)
                if bias_in is None:
                    f_q(e, qn, cs, qs, h)
                else:
                    b = bias_in.acquire(1)
                    f_q(e, b, qn, cs, qs, h)
                    bias_in.release(1)
                ain.release(1)
        for h in range_(G.K_AIN_ELEMS):
            e = ain.acquire(1)
            if bias_in is None:
                f_k(e, kn, cs, tmp, kout, h)
            else:
                b = bias_in.acquire(1)
                f_k(e, b, kn, cs, tmp, kout, h)
                bias_in.release(1)
            ain.release(1)
        for h in range_(G.K_AIN_ELEMS):
            e = ain.acquire(1)
            if bias_in is None:
                f_v(e, vout, h)
            else:
                b = bias_in.acquire(1)
                f_v(e, b, vout, h)
                bias_in.release(1)
            ain.release(1)
        if aout is not None:                                    # core 0 owns the cache row
            o = aout.acquire(1)
            for j in range_(KVW):
                o[j] = kout[j]
            aout.release(1)
            o = aout.acquire(1)
            for j in range_(KVW):
                o[j] = vout[j]
            aout.release(1)
        f_init(oacc, ml)
        if kw is not None:                                      # KVSLICE: one element a block, then the padded tail block
            for _ in range_(pb[4]):
                e = kw.acquire(1)
                f_stepb(e, qs, oacc, ml, pb, h0)
                kw.release(1)
            for _ in range_(pb[6]):
                e = kw.acquire(1)
                f_step(e, qs, oacc, ml, pb, h0)
                kw.release(1)
        elif RB > 1:
            for _ in range_(pb[4]):                             # whole blocks of RB rows
                e = ain.acquire(2 * RB)
                args = [e[i] for i in range(2 * RB)] + [qs, oacc, ml, pb] + ([h0] if ACORES > 1 else [])
                f_stepb(*args)
                ain.release(2 * RB)
            for _ in range_(pb[5]):                             # what did not fill a block
                e = ain.acquire(2)
                f_step(e[0], e[1], qs, oacc, ml, pb, h0) if ACORES > 1 else f_step(e[0], e[1], qs, oacc, ml, pb)
                ain.release(2)
        else:
            for _ in range_(pb[1]):                             # nf cached rows (K_t, V_t)
                e = ain.acquire(2)
                f_step(e[0], e[1], qs, oacc, ml, pb, h0) if ACORES > 1 else f_step(e[0], e[1], qs, oacc, ml, pb)
                ain.release(2)
        f_stepn(kout, vout, qs, oacc, ml, h0) if ACORES > 1 else f_stepn(kout, vout, qs, oacc, ml)
        for hp in range_(N_OG):
            o = ogout.acquire(1)
            f_fin(oacc, ml, o, hp)
            ogout.release(1)

    # One shape of worker body per combination of knobs, not one with defaulted arguments:
    # a family that does not block, or has no bias, must present IRON the exact function it
    # presented before. The bias fifo is the worker's SECOND argument, before the drains.
    if KVSL:
        def attn_body(ain, kw, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
            _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, 0, None, kw)

        def make_attn_body(c):
            h0 = CORE_H0[c]
            def body(ain, kw, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
                _attn(ain, None, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, h0, None, kw)
            return body
    elif QKVB and RB > 1:
        def attn_body(ain, bias_in, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
            _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, 0, bias_in)

        def make_attn_body(c):
            h0 = c * NHL
            def body(ain, bias_in, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
                _attn(ain, None, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, h0, bias_in)
            return body
    elif QKVB:
        def attn_body(ain, bias_in, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin):
            _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, None, 0, bias_in)

        def make_attn_body(c):
            h0 = c * NHL
            def body(ain, bias_in, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin):
                _attn(ain, None, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, None, h0, bias_in)
            return body
    elif RB > 1:
        def attn_body(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
            _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, 0)

        def make_attn_body(c):
            h0 = c * NHL
            def body(ain, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
                _attn(ain, None, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, h0)
            return body
    else:
        def attn_body(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin):
            _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, None, 0)

        def make_attn_body(c):
            h0 = c * NHL
            def body(ain, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin):
                _attn(ain, None, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, None, h0)
            return body

    # ONE_CTX, per main core and the ln core (last): [layer passes after the first phase, first-phase bands]
    modes = ([Buffer(np.ndarray[(16,), np.dtype[np.int32]], name=f"mode{c}", initial_value=np.zeros(16, np.int32),
                     use_write_rtp=True) for c in range(N_CORES + 1)] if ONE_CTX else [])
    bars = [WorkerRuntimeBarrier() for _ in range(N_CORES + 1)] if ONE_CTX else []
    mode_args = (lambda c: [modes[c], bars[c]]) if ONE_CTX else (lambda c: [])
    if G.NORM_SPLIT:
        # The norm helper streams (open_kernels/ln_split.py): at HID 5120 the fused form's
        # five 10 KB input elements do not fit the norm core's 64 KB.
        if G.DOWN_SPLIT:
            workers = [Worker(LS.ln_split_bodyN, fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_add2, NP],
                              tile=Tile(0, 3), stack_size=0x1800)]
        else:
            workers = [Worker(LS.ln_split_body, fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_add2],
                              tile=Tile(0, 3), stack_size=0x1800)]
    elif G.DOWN_SPLIT and G.SANDWICH:
        workers = [Worker(ln_body_split_sandwich,
                          fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_lny, f_lnx, f_add, f_nr32, f_nr32x],
                          tile=Tile(0, 3), stack_size=0x1800)]
    elif G.DOWN_SPLIT:
        workers = [Worker(ln_body_split, fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_lny, f_lnx, f_add],
                          tile=Tile(0, 3), stack_size=0x1800)]
    else:
        workers = [Worker(ln_body, fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_lny, f_lnx] + ([f_nr32] if G.SANDWICH else [])
                          + mode_args(N_CORES), tile=Tile(0, 3), stack_size=0x1800)]
    for c in range(N_CORES):
        workers.append(Worker(main_body, fn_args=[of_w[c].cons(), of_x.cons(), of_y[c].prod(),
                                                   Buffer(tab_ty, name=f"tab{c}"), Buffer(ms_ty, name=f"ms{c}")]
                               + mode_args(c) + KF, tile=Tile(c, 2), stack_size=0x1400 if F32 else 0x1800))
    def abufs(c):
        s = "" if c == 0 else str(c)
        return [Buffer(bhd, name=f"qn{s}"), Buffer(bhd, name=f"kn{s}"), Buffer(fcs, name=f"cs{s}"),
                Buffer(fq, name=f"qs{s}"), Buffer(fhd, name=f"tmp{s}"), Buffer(brow, name=f"kout{s}"),
                Buffer(brow, name=f"vout{s}"), Buffer(CT[CORE_NHL[c]][0], name=f"oacc{s}"), Buffer(fml, name=f"ml{s}"),
                Buffer(pb_ty, name=f"pb{s}")]

    afns = lambda c: CT[CORE_NHL[c]][2]
    bcons = (lambda: [of_abias.cons()]) if QKVB else (lambda: [])
    kwc = (lambda c: [of_kw[KW_GROUPS.index(KVB[c])].cons()]) if KVSL else (lambda c: [])
    # rows 4 and 5 are idle in dx; at two cores a kv head the pair shares a column
    att_tile = ((lambda c: Tile(c // 2, 4 + c % 2)) if KVC == 2 else (lambda c: Tile(c, 4)) if KVC
                else (lambda c: Tile(2 + c, 3)))
    workers.append(Worker(attn_body, fn_args=[of_ain.cons()] + kwc(0) + bcons() + [of_aout.prod(), of_og[0].prod()] + abufs(0) + afns(0),
                          tile=att_tile(0), stack_size=ASTACK))
    # The rest of the attention cores: same broadcast stream in, their own og out.
    for c in range(1, ACORES):
        workers.append(Worker(make_attn_body(c), fn_args=[of_ain.cons()] + kwc(c) + bcons() + [of_og[c].prod()] + abufs(c) + afns(c),
                              tile=att_tile(c), stack_size=ASTACK))

    BB_H, BB_Q, BB_F = (role_band_bytes("attn", HID), role_band_bytes("attn", QW),
                        role_band_bytes("ffn", FF))
    BB_UG = role_band_bytes("ffn", HID)          # the FFN's up | gate bands (K = HID)
    YB = BAND_ROWS * 4

    def set_mode(head):
        for c in range(N_CORES + 1):
            modes[c][0] = 0 if head else 1
            modes[c][1] = NB_HEAD if head else G.Q_PC + 2 * G.KV_PC
        for c in range(N_CORES + 1):
            bars[c].set(1)

    def head_sequence(a_lm, c_xres, a_normw, c_logits, a_hn, lni, lno, w_prods, x_prod, y_conss):
        # ln_nr is ln_xn's arithmetic at add = 0, and the bands are lm_head_q4's split: the old tail's bits
        set_mode(True)
        tg = TaskGroup()
        lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg)               # [x0 x1]
        lni.fill(a_normw, tap=bt(ELN, 0, ELN), wait=True, group=tg)              # [w]
        lno.drain(a_hn, tap=bt(G.XN_ELEMS * ELEM, 0, ELN), wait=True, group=tg)
        tw = TaskGroup()
        hb = NB_HEAD * BB_H
        for c in range(N_CORES):
            w_prods[c].fill(a_lm, tap=bt(L.LMHEAD_POOL_BYTES, c * hb, hb), wait=True, group=tw)
            y_conss[c].drain(c_logits, tap=bt(LM_ROWS, c * NB_HEAD * BAND_ROWS, NB_HEAD * BAND_ROWS), wait=True, group=tw)
        tg.finish()                                                               # hn is in DDR
        tx = TaskGroup()
        x_prod.fill(a_hn, tap=bt(G.XN_ELEMS * ELEM, 0, G.XN_ELEMS * ELEM), wait=True, group=tx)
        tw.finish()
        tx.finish()

    def _sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss, ain_p, aout_c, og_cs, abias_p,
                  kw_ps=None):
        if ONE_CTX:
            set_mode(False)
        # 1. layer-entry norm: xn -> act
        tg_ln = TaskGroup()
        lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln)
        lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_LNW, ELN), wait=True, group=tg_ln)
        lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_XN, ELN), wait=True, group=tg_ln)
        # 2. q | k | v: weights now, xn after the norm
        pw, py = Pipeline(3), Pipeline(3)
        for c in range(N_CORES):
            pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_Q + c * G.Q_PC * BB_H, G.Q_PC * BB_H))
            pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_K + c * G.KV_PC * BB_H, G.KV_PC * BB_H))
            pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_V + c * G.KV_PC * BB_H, G.KV_PC * BB_H))
            py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_Q + c * G.Q_PC * YB, G.Q_PC * YB))
            py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_KVN + c * G.KV_PC * YB, G.KV_PC * YB))
            py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_KVN + KVW * 4 + c * G.KV_PC * YB, G.KV_PC * YB))
        tg_ln.finish()                                            # xn is in DDR
        tg_x = TaskGroup()
        x_prod.fill(a_act, tap=bt(L.AD_BYTES, L.AD_XN, G.XN_ELEMS * ELEM), wait=True, group=tg_x)

        def o_fills():
            for c in range(N_CORES):
                pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_O + c * G.O_PC * BB_Q, G.O_PC * BB_Q))

        def ug_fills(j):
            for c in range(N_CORES):
                pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_UP + (c * G.UP_PC + j) * BB_UG, BB_UG))
                pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_GATE + (c * G.UP_PC + j) * BB_UG, BB_UG))

        def down_fills():
            for c in range(N_CORES):
                pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_DOWN + c * G.DOWN_PC * BB_F, G.DOWN_PC * BB_F))

        # WORDER: each phase's weights queue ahead of its activation wait; every await below needs no later issue
        if WORDER and stop >= 2:
            o_fills()                                             # awaits q's fill, which needs only xn
        # DX_STOP=1 no longer early-returns: phase 3 (attention) runs for every stop
        # now, fed the placeholder 1-row window at stop=1, so the attention cores
        # complete their bodies and multi-run invocations stay clean (the early
        # return left every attention worker blocked mid-body).
        # 3. attention: meta + record now, q / k / v after the GEMVs, the window, the new row out
        pa_out, pa_in = Pipeline(3), Pipeline(3)
        pa_out.drain(aout_c, a_kv, bt(L.KV_BYTES, L.KV_ROW, L.KV_ROW))          # [k' | v'] -> row pos (attnpos)

        if KVC:                                                             # the joined og rows
            for j, cs in enumerate(OGJ):
                pa_out.drain(og_cs[j], a_act, bt(L.AD_BYTES, L.AD_OG + CORE_H0[cs[0]] * G.HD * 2,
                                                 sum(CORE_NHL[c] for c in cs) * G.HD * 2))
        else:
            for c in range(ACORES):                                         # heads NHL*c ..
                pa_out.drain(og_cs[c], a_act, bt(L.AD_BYTES, L.AD_OG + c * NHL * G.HD * 2, NHL * G.HD * 2))
        pa_in.fill(ain_p, a_consts, bt(L.CD_BYTES, L.CD_META, E_A))            # [qn | kn]
        pa_in.fill(ain_p, a_ptab, bt(L.PTAB_BYTES, L.PTAB_ROW, L.PTAB_ROW))    # the position record (attnpos)
        if kw_ps:                                                           # issued early: it reads only rows earlier tokens wrote
            for g, kvb in enumerate(KW_GROUPS):                             # compiled for one block, sized per token (attnpos)
                pa_in.fill(kw_ps[g], a_kv, TensorAccessPattern((1, L.KV_BYTES), kvb * G.HD * 2,
                                                               [1, RB, 2, KVS * G.HD * 2], [0, L.KV_ROW, L.KV_ROW // 2, 1]))
        py.finish(*y_conss)                                       # q, k, v are in DDR
        pa_in.fill(ain_p, a_act, bt(L.AD_BYTES, L.AD_Q, QW * 4))
        pa_in.fill(ain_p, a_act, bt(L.AD_BYTES, L.AD_KVN, KVW * 4))
        pa_in.fill(ain_p, a_act, bt(L.AD_BYTES, L.AD_KVN + KVW * 4, KVW * 4))
        if abias_p is not None:                                   # one bias element per q / k / v element
            pa_in.fill(abias_p, a_consts, bt(L.CD_BYTES, L.CD_QB, QW * 2))
            pa_in.fill(abias_p, a_consts, bt(L.CD_BYTES, L.CD_KB, KVW * 2))
            pa_in.fill(abias_p, a_consts, bt(L.CD_BYTES, L.CD_VB, KVW * 2))
        if not kw_ps:
            pa_in.fill(ain_p, a_kv, bt(L.KV_BYTES, 0, L.KV_ROW))               # the window: rows [0, nf) (attnpos)
        # 4. o projection against og
        if stop >= 2:
            # at stop=1 the main cores return after q/k/v: nobody would consume
            # the o weights or drain the o results
            for c in range(N_CORES):
                if not WORDER:
                    pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_O + c * G.O_PC * BB_Q, G.O_PC * BB_Q))
                py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_OUT + c * G.O_PC * YB, G.O_PC * YB))
        pa_out.finish()                                           # og (and the new cache row) are in DDR
        if stop >= 2:
            # the og x-fill must PRECEDE the stop<=2 tail: the o gemv consumes
            # it, and the old early return starved it (the cores park in
            # state 8 for seconds waiting on an x fill that never arrives)
            x_prod.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OG, G.OG_ELEMS * ELEM), wait=True, group=tg_x)
        if WORDER and stop >= 3:
            ug_fills(0)                                           # awaits k and v, long consumed; up_1 would await o
        if stop <= 2:
            pa_in.finish()
            py.finish()
            pw.finish()
            tg_x.finish()
            return
        # 5. residual + norms -> res, xm (sandwich: t = post_attn_norm(out) first, then res = x + t,
        #    xm = pre_ffn_norm(res); plain: res = x + out, xm = post_attn_norm(res))
        tg_ln2 = TaskGroup()
        if G.SANDWICH:
            py.finish()                                           # out is in DDR
            tg_t = TaskGroup()
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OUT, HID * 4), wait=True, group=tg_t)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTLN, ELN), wait=True, group=tg_t)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_T, HID * 4), wait=True, group=tg_t)
            tg_t.finish()                                         # t is in DDR
            lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln2)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_PREFFN, ELN), wait=True, group=tg_ln2)
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_T, HID * 4), wait=True, group=tg_ln2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_XM, ELN), wait=True, group=tg_ln2)
        elif G.NORM_SPLIT:
            # The streaming norm helper (open_kernels/ln_split.py): the residual add goes
            # half by half (ln_add2), the sum goes to DDR, and the norm reads it back.
            py.finish()                                           # out is in DDR
            tg_ln2b = TaskGroup()
            hh = HID // 2
            for i in range(2):
                lni.fill(c_xres, tap=bt(HID, i * hh, hh), wait=True, group=tg_ln2)
                lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OUT + i * ELN, ELN), wait=True, group=tg_ln2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln2)
            tg_ln2.finish()                                       # res is in DDR
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln2b)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTLN, ELN), wait=True, group=tg_ln2b)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_XM, ELN), wait=True, group=tg_ln2b)
            tg_ln2b.finish()                                      # xm is in DDR
        else:
            lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln2)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTLN, ELN), wait=True, group=tg_ln2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_XM, ELN), wait=True, group=tg_ln2)
            py.finish()                                           # out is in DDR
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OUT, HID * 4), wait=True, group=tg_ln2)
        tg_ln2.finish()                                           # res, xm are in DDR
        # 6. up | gate per band, silu -> h
        x_prod.fill(a_act, tap=bt(L.AD_BYTES, L.AD_XM, G.XM_ELEMS * ELEM), wait=True, group=tg_x)
        # The drains first (a core blocks on a full y fifo after two bands), then the per-band
        # fills interleaved across the cores so every core streams while the host paces the
        # 38 fills per core three at a time (Pipeline).
        for c in range(N_CORES):
            py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_H + c * G.UP_PC * YB, G.UP_PC * YB))
        for j in range(1 if WORDER else 0, G.UP_PC):
            ug_fills(j)
        if WORDER and stop >= 99:
            down_fills()                                          # awaits the last up/gate fills but one
        py.finish()                                               # h is in DDR
        if stop == 3:
            pw.finish()
            pa_in.finish()
            tg_x.finish()
            return
        # 7. down against h, then the output residual -> xres
        if G.DOWN_SPLIT:
            # The down GEMV in K pieces (recipes/dense.py down_split): each piece's h
            # elements, its strided slice of every band, and its own output region.
            k0 = 0
            for k, dst in zip(G.DOWN_SPLIT, L.AD_OUT2S):
                x_prod.fill(a_act, tap=bt(L.AD_BYTES, L.AD_H + k0 * 4, k * 4), wait=True, group=tg_x)
                for c in range(N_CORES):
                    pw.fill(w_prods[c], a_pool,
                            piece_tap(L.POOL_BYTES,
                                      L.POOL_DOWN + c * G.DOWN_PC * BB_F + role_band_bytes("ffn", k0),
                                      BB_F, role_band_bytes("ffn", k), G.DOWN_PC, CH))
                    py.drain(y_conss[c], a_act, bt(L.AD_BYTES, dst + c * G.DOWN_PC * YB, G.DOWN_PC * YB))
                k0 += k
        else:
            x_prod.fill(a_act, tap=bt(L.AD_BYTES, L.AD_H, G.H_ELEMS * ELEM), wait=True, group=tg_x)
            for c in range(N_CORES):
                if not WORDER:
                    pw.fill(w_prods[c], a_pool, bt(L.POOL_BYTES, L.POOL_DOWN + c * G.DOWN_PC * BB_F, G.DOWN_PC * BB_F))
                py.drain(y_conss[c], a_act, bt(L.AD_BYTES, L.AD_OUT2 + c * G.DOWN_PC * YB, G.DOWN_PC * YB))
        tg_ln3 = TaskGroup()
        if G.SANDWICH:
            py.finish()                                           # out2 is in DDR
            tg_t2 = TaskGroup()
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OUT2, HID * 4), wait=True, group=tg_t2)
            if G.DOWN_SPLIT:
                # every further down piece feeds the same post norm (ln_nr32x{n} sums them)
                for dst in L.AD_OUT2S[1:]:
                    lni.fill(a_act, tap=bt(L.AD_BYTES, dst, HID * 4), wait=True, group=tg_t2)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTFFN, ELN), wait=True, group=tg_t2)
            lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_T2, HID * 4), wait=True, group=tg_t2)
            tg_t2.finish()                                        # t2 is in DDR
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln3)
            lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTFFN, ELN), wait=True, group=tg_ln3)   # unused w
            lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_T2, HID * 4), wait=True, group=tg_ln3)
            lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
        elif G.NORM_SPLIT:
            # xres = res + the pieces' outputs, half by half: the streaming helper's close.
            for i in range(2):
                lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_RES + i * ELN, ELN), wait=True, group=tg_ln3)
                for dst in L.AD_OUT2S:
                    lni.fill(a_act, tap=bt(L.AD_BYTES, dst + i * ELN, ELN), wait=True, group=tg_ln3)
            lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
            py.finish()                                           # the piece outputs are in DDR
        else:
            if G.DOWN_SPLIT:
                # xres = res + the pieces' outputs, half by half (ln_add{k}): the residual
                # and every down piece's partial output. No norm weights: the FFN close is
                # an add, not a norm.
                for i in range(2):
                    lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_RES + i * ELN, ELN), wait=True, group=tg_ln3)
                    for dst in L.AD_OUT2S:
                        lni.fill(a_act, tap=bt(L.AD_BYTES, dst + i * ELN, ELN), wait=True, group=tg_ln3)
                lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
                py.finish()                                       # the piece outputs are in DDR
            else:
                lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_RES, HID * 4), wait=True, group=tg_ln3)
                lni.fill(a_consts, tap=bt(L.CD_BYTES, L.CD_POSTLN, ELN), wait=True, group=tg_ln3)
                lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
                lno.drain(a_act, tap=bt(L.AD_BYTES, L.AD_JUNK, ELN), wait=True, group=tg_ln3)
                py.finish()                                       # out2 is in DDR
                lni.fill(a_act, tap=bt(L.AD_BYTES, L.AD_OUT2, HID * 4), wait=True, group=tg_ln3)
        tg_ln3.finish()
        pw.finish()
        pa_in.finish()
        tg_x.finish()

    if QKVB:
        def sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss, ain_p, abias_p, aout_c, og_cs):
            _sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss,
                      ain_p, aout_c, og_cs, abias_p)
    elif KVSL:
        def sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss, ain_p, aout_c, og_cs, kw_ps):
            _sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss,
                      ain_p, aout_c, og_cs, None, kw_ps)
    else:
        def sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss, ain_p, aout_c, og_cs):
            _sequence(a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod, y_conss,
                      ain_p, aout_c, og_cs, None)
    io_ty = [pool_ty, xres_ty, consts_ty, kv_ty, act_ty, ptab_ty]
    if HEAD:
        # every fifo stays in the Runtime so the image stays dx's: only the stream differs
        def sequence(a_lm, c_xres, a_normw, c_logits, a_hn, a_unused, lni, lno, w_prods, x_prod, y_conss, ain_p, aout_c, og_cs,
                     *kw_ps):
            head_sequence(a_lm, c_xres, a_normw, c_logits, a_hn, lni, lno, w_prods, x_prod, y_conss)
        u8 = np.dtype[np.uint8]
        io_ty = [np.ndarray[(L.LMHEAD_POOL_BYTES,), u8], xres_ty, np.ndarray[(ELN,), u8],
                 np.ndarray[(LM_ROWS,), np.dtype[np.float32]], np.ndarray[(G.XN_ELEMS * ELEM,), u8],
                 np.ndarray[(2 * ELN,), u8]]

    # Tile(3, 0) is the one shim column with a free MM2S channel at every core count: it
    # carries at most w3, while 0, 1 and 2 already pair theirs with lni, x and ain.
    bprod = [of_abias.prod(tile=Tile(3, 0))] if QKVB else []
    rt = Runtime(sequence, [*io_ty,
                            of_lni.prod(tile=Tile(0, 0)), of_lno.cons(tile=Tile(0, 0)),
                            [w_src[c].prod(tile=Tile(c, 0)) for c in range(N_CORES)],
                            of_x.prod(tile=Tile(1, 0)),
                            [of_y[c].cons(tile=Tile(c, 0)) for c in range(N_CORES)],
                            of_ain.prod(tile=Tile(2, 0))] + bprod + [of_aout.cons(tile=Tile(1, 0)),
                            ([of_ogj[j].cons(tile=Tile(2 + j, 0)) for j in range(len(OGJ))] if KVC else
                             [of_og[c].cons(tile=Tile(2 + c, 0)) for c in range(ACORES)])]
                 + ([[of_kw[g].prod(tile=Tile(KW_COLS[g], 0)) for g in range(len(KW_GROUPS))]] if KVSL else []))
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = dx
_src = b"".join(sorted(f.read_bytes() for f in HERE.glob("*.cc")) + sorted(f.read_bytes() for f in HERE.glob("*.py"))
                + sorted(f.read_bytes() for f in ATTN.glob("*.cc")) + sorted(f.read_bytes() for f in ATTN.glob("*.h"))
                + sorted(f.read_bytes() for f in (HERE.parent.parent / "recipes").glob("*.py"))
                + [(LN / "ln.h").read_bytes(), (LN / "ln_y.cc").read_bytes(), (LN / "ln_xn.cc").read_bytes(), (LN / "ln_nr32.cc").read_bytes(), (LINL / "ln_nr.cc").read_bytes(), (GEMV / "gemv_q4.h").read_bytes(),
                   (GEMV / "gemv_tab.h").read_bytes(),
                   (HERE.parent.parent / "include" / "vecmath.h").read_bytes(), (HERE.parent.parent / "include" / "scalar_fp.h").read_bytes(), SPEC.spec_hash().encode()])
SPECIALIZE = {"stop": STOP, "srchash": int(hashlib.sha1(_src).hexdigest()[:8], 16)}
