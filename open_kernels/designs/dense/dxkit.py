"""The dense layer's attention cores, norm helper and host sequence, for one layer kind's geometry.

gx.py (Gemma 4 E-series) builds every kind of a spec into one image, so each piece here takes the kind's
DenseGeometry / DenseLayout instead of reading module globals. These are dx.py's pieces as of 2026-10-20,
when the E-series kernels were validated; dx.py itself has moved on since and does not use them.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import ObjectFifo, TaskGroup, Worker, Buffer
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ironutil import Pipeline  # noqa: E402
from recipes.qwen36moe import BAND_ROWS, ELEM  # noqa: E402
from recipes.dense import qkv_segments  # noqa: E402
from recipes.attnknobs import kv_slices  # noqa: E402

HERE = Path(__file__).parent
ATTN = HERE.parent / "attn"
LN = HERE.parent / "ln"
LINL = HERE.parent / "lin_layer"
OS = ["-Os"]


def bt(total, off, n):
    return TensorAccessPattern((1, total), off, [1, 1, 1, n], [0, 0, 0, 1])


def acq(fifo, n):
    e = fifo.acquire(n)
    return [e] if n == 1 else e            # acquire(1) yields the element itself


def attn_flags(G, probe_env) -> list[str]:
    f = [f"-DATTN_NH={G.NH}", f"-DATTN_KVH={G.KVH}", f"-DATTN_HD={G.HD}", f"-DATTN_ROT={G.ROT}", "-DATTN_GATE=0",
         f"-DATTN_QKNORM={1 if G.QKNORM else 0}", f"-DATTN_QKNORM_POST={1 if G.QKNORM_POST else 0}",
         f"-DATTN_EPS={G.EPS:g}f", f"-DATTN_VEXP={G.VEXP}", f"-DATTN_NHL={G.NHL}"]
    if G.RB > 1:                                           # attn.h defaults it to 1; adding the flag
        f.append(f"-DATTN_RB={G.RB}")                      # would change every other family's build line
    if G.QKVB:                                             # same: only a family that has a bias sees the flag
        f.append("-DATTN_QKV_BIAS=1")
    if G.PTAB_ELEMS > 1:
        f.append("-DATTN_PTAB_SPLIT=1")
    # Gemma 4 E-series attention (recipes/gemma4e.py); the 12B builds through dx.py and dense.attn_flags
    if G.PTAB_CS_OFF != 512:
        f.append(f"-DATTN_PTAB_CS_OFF={G.PTAB_CS_OFF}")
    if G.SCALE:
        f.append(f"-DATTN_SCALE={G.SCALE!r}f")
    if G.VNORM:
        # soft float put the 512-wide core over program memory; the bit-identical integer routines fit
        f += ["-DATTN_VNORM=1", "-DATTN_INTFP=1", "-DATTN_NORM_SHARED=1"]
    if G.ROPE_PAIR:
        f.append(f"-DATTN_ROPE_PAIR={G.ROPE_PAIR}")
    if G.KV_SHARED and G.KVH == 1:                         # this position's row is one fifo element (attn_step_new.cc)
        f.append("-DATTN_KV_SHARED=1")
    if G.KVSLICE:                                          # per-core windows (OPEN-ATTN-KVSLICE, Attn.KVSL)
        f += [f"-DATTN_KVS={kv_slices(G.NH, G.KVH, G.ACORES, G.KVSHARE)[0]}", "-DATTN_EXP32=1"]
        if G.KVSHARE > 1:                                  # slices start at multiples of the share: one stream for its cores
            f.append("-DATTN_KVB_ALIGN=1")
        if not G.VNORM:
            f.append("-DATTN_INTFP=1")
        if G.KVBFP and G.KV_SHARED:                            # attn_bfpt.cc: no record of its own
            f.append("-DATTN_KVBFP_SHARED=1")
        if G.KVB_SPLIT:
            f.append(f"-DATTN_KVB_SPLIT={G.ACORES}")
        if os.environ.get("G4E_G5", "1") == "1" and not G.KVBFP:   # the G5 block scorer (attn.h), its rows unrolled by 4
            f += ["-DATTN_G5=1", "-DATTN_T8_UNROLL=4", "-DATTN_KVH_MUL=1"]
            # bf16 q and p (attn.h ATTN_HI_ONLY): 93 -> 77 ms on E2B at 32K, the same tokens; G4E_HI=0 gives f32 back
            f += ["-DATTN_HI_ONLY=1", "-DATTN_EXPA=3"] if os.environ.get("G4E_HI", "1") == "1" else ["-DATTN_EXPA=0"]
    if G.QLOCAL:
        raise ValueError("dxkit: ATTN_QLOCAL is the 12B's (dx.py); no E-series kind needs it")
    for _k, _v in probe_env.items():                       # ATTN_NULL / ATTN_ABL: see attn.h.
        if _k not in ("ATTN_RB", "ATTN_FAST", "OPEN_LAYER_ONE_CTX"):   # RB: via G.RB; FAST picks G; the layout is no attn flag.
            f.append(f"-D{_k}={_v}")                       # In the build key -- recipes/cache.py.
    return f


def ln_flags(G, norm_groups) -> list[str]:
    f = [f"-DLN_N={G.HID}", f"-DLN_EPS={G.EPS:g}f"]
    if norm_groups != 1:                       # ln.h defaults it to 1; adding the flag would change
        f.append(f"-DLN_GROUPS={norm_groups}")   # every other family's build line (K2: 2)
    return f


# ---- the norm helper (Tile(0, 3))
def ln_kernels(L, G, inc, flags):
    u8_ln = np.ndarray[(L.ELN,), np.dtype[np.uint8]]
    i32 = np.int32

    def ef(sym, src, args):
        return ExternalFunction(sym, source_file=str(src), arg_types=args, include_dirs=inc, compile_flags=flags)
    f_nr = ef("ln_nr", LINL / "ln_nr.cc", [u8_ln] * 4)
    f_lny = ef("ln_y", LN / "ln_y.cc", [u8_ln] * 5 + [i32])
    f_lnx = ef("ln_xn", LN / "ln_xn.cc", [u8_ln] * 6)
    f_nr32 = ef("ln_nr32", LN / "ln_nr32.cc", [u8_ln] * 4 + [i32]) if G.SANDWICH else None
    return f_nr, f_lny, f_lnx, f_nr32


def ln_fifos(L):
    u8_ln = np.ndarray[(L.ELN,), np.dtype[np.uint8]]
    of_lni = ObjectFifo(u8_ln, name="lni", depth=5)
    of_lno = ObjectFifo(u8_ln, name="lno", depth=1)      # one output element at a time (8 KB elements at 4096 wide)
    return of_lni, of_lno


def ple_kernels(L, inc, flags, d):
    """gx.py's per-layer input stages on the norm helper (designs/ln/ple_ln.cc); with no per-layer input
    (d = 0, the 12B) only the layer's output scale."""
    u8_ln = np.ndarray[(L.ELN,), np.dtype[np.uint8]]
    if not d:
        return (ExternalFunction("ple_scale", source_file=str(LN / "ple_ln.cc"), arg_types=[u8_ln] * 4 + [np.int32],
                                 include_dirs=inc, compile_flags=flags + ["-DPLE_SCALE=1"]),)
    f = flags + [f"-DPLE_D={d}"]
    f_act = ExternalFunction("ple_act", source_file=str(LN / "ple_ln.cc"), arg_types=[u8_ln, u8_ln], include_dirs=inc,
                             compile_flags=f)
    f_out = ExternalFunction("ple_out", source_file=str(LN / "ple_ln.cc"), arg_types=[u8_ln] * 6 + [np.int32],
                             include_dirs=inc, compile_flags=f + ["-DPLE_OUT=1"])
    return f_act, f_out


def make_ln_body(G, stop, ple=0):
    """`ple`: how many per-layer input kernels follow f_nr32 -- 0 none, 1 the output scale alone, 2 the full stage."""
    def ln_body(ain, aout, f_nr, f_lny, f_lnx, *rest):
        # 1. the layer-entry norm: [x0 x1 lnw] -> [xn]
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)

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
            if ple == 1:                       # the layer's output scale alone (the 12B in gx.py)
                e = ain.acquire(3)             # 4. [y0 y1 s] -> xres = y * s
                for i in range(2):
                    o = aout.acquire(1)
                    rest[1](e[0], e[1], e[2], o, i)
                    aout.release(1)
                ain.release(3)
            elif ple:                          # Gemma 4's per-layer input (gx.py)
                f_pact, f_pout = rest[1], rest[2]
                e = ain.acquire(1)             # 4a. [g | in] -> z = gelu_tanh(g) * in
                o = aout.acquire(1)
                f_pact(e, o)
                aout.release(1)
                ain.release(1)
                post_norm(f_nr32)              # 4b. r = post_norm(proj(z))
                e = ain.acquire(5)             # 4c. [y0 y1 s r0 r1] -> xres = (y + r) * s
                for i in range(2):
                    o = aout.acquire(1)
                    f_pout(e[0], e[1], e[2], e[3], e[4], o, i)
                    aout.release(1)
                ain.release(5)
        else:
            if stop >= 3:                      # group 2 runs from the o projection on
                add_norm(True)                 # 2. res = x + out; xm = post_attn_norm(res)
            if stop >= 99:                     # group 3 only in the full layer
                add_norm(True)                 # 3. xres = res + out2 (the xn is junk)
    return ln_body


def ln_worker(G, stop, of_lni, of_lno, lnk, tile=Tile(0, 3), ple=None):
    """`ple`: ple_kernels()'s kernels, for gx.py's per-layer input stages (sandwich norms only)."""
    f_nr, f_lny, f_lnx, f_nr32 = lnk
    assert ple is None or G.SANDWICH
    return Worker(make_ln_body(G, stop, len(ple) if ple else 0),
                  fn_args=[of_lni.cons(), of_lno.prod(), f_nr, f_lny, f_lnx] + ([f_nr32] if G.SANDWICH else []) + list(ple or []),
                  tile=tile, stack_size=0x1800)


# ---- the attention cores
class Attn:
    """One layer kind's attention cores: kernels, fifos and workers. `prefix` renames the kernel symbols
    and `sfx` the fifos and buffers, so several kinds can share one image (gx.py); dx.py passes neither."""

    def __init__(self, G, L, flags, inc, prefix=None, sfx=""):
        self.G, self.L, self.flags, self.inc, self.prefix, self.sfx = G, L, flags, inc, prefix, sfx
        self.SHARED, self.QKVB, self.RB = G.KV_SHARED, G.QKVB, G.RB
        self.NPTAB, self.CSE = G.PTAB_ELEMS, G.PTAB_CS_ELEM
        self.ACORES, self.NHL = G.ACORES, G.NHL
        self.ROW = 1 if G.KVH == 1 else 2                  # ain elements per cached row (attn.h's ATTN_KVH 1)
        self.OGH = min(G.NHL, G.HPO)                       # heads in one og element (attn.h's kOGH)
        self.N_OG = G.NHL // self.OGH                      # og elements a core emits
        KVW, HD, QW, RB = G.KVW, G.HD, G.QW, G.RB
        E_A = L.E_A
        self.u8_a = np.ndarray[(E_A,), np.dtype[np.uint8]]
        self.u8_ab = np.ndarray[(E_A // 2,), np.dtype[np.uint8]]    # the same heads of a bf16 bias
        self.pb_ty = np.ndarray[(8 if RB > 1 else 4,), np.dtype[np.int32]]   # the attention parameter block:
                                                                             # [pos, nf, seen, -] + [blocks, remainder] when blocked
        self.bhd = np.ndarray[(HD,), np.dtype[bfloat16]]
        self.brow = np.ndarray[(KVW,), np.dtype[bfloat16]]
        self.og_ty = np.ndarray[(self.OGH * HD,), np.dtype[bfloat16]]   # attn_fin writes kOGH heads at a time
        self.fcs = np.ndarray[(G.ROT,), np.dtype[np.float32]]
        self.fhd = np.ndarray[(HD,), np.dtype[np.float32]]
        self.fq = (np.ndarray[(2 * QW,), np.dtype[bfloat16]]   # ATTN_VEXP: q pre-split, [hi | lo]
                   if G.VEXP else np.ndarray[(QW,), np.dtype[np.float32]])
        self.fml = np.ndarray[(2 * G.MLS,), np.dtype[np.float32]]   # [m | l], stride MLS (padded when ATTN_VEXP)
        self.foacc = np.ndarray[(G.NHL * HD,), np.dtype[np.float32]]   # this core's heads only
        # OPEN-ATTN-KVSLICE: each core reads its own kv heads of the window, RB rows an element, on a stream of
        # its slice's own (KW_GROUPS: one per distinct slice, read by that slice's cores); the tail element padded
        self.KVSL = bool(G.KVSLICE)
        if self.KVSL:
            assert RB > 1 and not self.QKVB and G.KVSLICE == RB, "dxkit KVSLICE: a blocked kind without bias"
            self.KVS, self.KVB = kv_slices(G.NH, G.KVH, G.ACORES, G.KVSHARE)
            self.KW_GROUPS = sorted(set(self.KVB))
            self.u8_w = np.ndarray[(RB * 2 * self.KVS * HD * 2,), np.dtype[np.uint8]]
        # the 8-bit global cache (attn_kvbfp.h): a window element is one 8-row block of one kv head, q is bfp16
        # tiles, a token's k and v leave as one record per kv head
        self.BFP = bool(G.KVBFP)
        if self.BFP:
            assert self.KVSL and RB == 8 and self.KVS in (1, G.KVH) and not self.QKVB, \
                "dxkit KVBFP: 8-row blocks of one kv head or of all of them"
            self.REC = 2 * HD + 16
            self.u8_w = np.ndarray[(8 * self.KVS * self.REC,), np.dtype[np.uint8]]
            # the drained record, padded to 64 bytes so the allocator's next buffer stays aligned: each of its
            # 2 * KVH regions runs PP pieces of 8, the pieces past a region's own landing where later writes go
            # (layer_sequence's drain)
            self.PP = -(-G.KVH * self.REC // 64) * 64 // (G.KVH * 16)
            self.u8_rec = np.ndarray[(G.KVH * 16 * self.PP,), np.dtype[np.uint8]]
            # the core's copy, padded: the basic-sequential allocator packs buffers 32-aligned, the next one's vector
            # stores need 64
            self.u8_recb = np.ndarray[(-(-G.KVH * self.REC // 64) * 64,), np.dtype[np.uint8]]
            self.fq = np.ndarray[(HD // 8 * 72,), np.dtype[np.uint8]]
            self.fml = np.ndarray[(32,), np.dtype[np.float32]]
        # KVB_SPLIT: every core scores all heads on every ACORES-th block; the states merge core c+1 -> c in
        # pieces of 512 floats (attn_kvbfp.h kMG) and core 0 writes every head's og
        self.SPLIT = bool(G.KVB_SPLIT)
        if self.SPLIT:
            assert self.BFP and G.KVH == 1 and G.ACORES > 1, "dxkit KVB_SPLIT: the 8-bit cache at one kv head"
            self.foacc = np.ndarray[(G.NH * HD,), np.dtype[np.float32]]
            self.mg_ty = np.ndarray[(32 + 512,), np.dtype[np.float32]]
            self.MGN = G.NH * HD // 512
            self.og_all = np.ndarray[(G.NH * HD,), np.dtype[bfloat16]]

    def kernels(self):
        if self.BFP:
            return self._kernels_bfp()
        G, u8_a, u8_ab, pb_ty, bhd, brow, og_ty = self.G, self.u8_a, self.u8_ab, self.pb_ty, self.bhd, self.brow, self.og_ty
        fcs, fhd, fq, fml, foacc, i32 = self.fcs, self.fhd, self.fq, self.fml, self.foacc, np.int32
        SHARED, QKVB, RB, ROW, ACORES = self.SHARED, self.QKVB, self.RB, self.ROW, self.ACORES
        kw = {"symbol_prefix": self.prefix} if self.prefix else {}

        def ef(sym, src, args):
            return ExternalFunction(sym, source_file=str(src), arg_types=args, include_dirs=self.inc,
                                    compile_flags=self.flags, **kw)
        pz = [u8_a] if self.NPTAB > 1 else []                   # the record's second element
        self.f_meta = ef("attn_meta", ATTN / "attn_meta.cc", [u8_a, u8_a] + pz + [bhd, bhd, fcs, pb_ty])
        bz = [u8_ab] if QKVB else []                            # the bias element, when the family has one
        self.f_q = ef("attn_q", ATTN / "attn_q.cc", [u8_a] + bz + [bhd, fcs, fq, i32])
        self.f_k = None if SHARED else ef("attn_k", ATTN / "attn_k.cc", [u8_a] + bz + [bhd, fcs, fhd, brow, i32])
        self.f_v = None if SHARED else ef("attn_v", ATTN / "attn_v.cc", [u8_a] + bz + [brow, i32])
        self.f_init = ef("attn_init", ATTN / "attn_init.cc", [foacc, fml])
        h0_arg = [i32] if ACORES > 1 else []                       # only a split needs the head offset
        if self.KVSL:
            self.f_step = ef("attn_tailw", ATTN / "attn_tailw.cc", [self.u8_w, fq, foacc, fml, pb_ty, i32])
        else:
            self.f_step = ef("attn_step", ATTN / "attn_step.cc", [u8_a] * ROW + [fq, foacc, fml, pb_ty] + h0_arg)
        # a KV-shared layer's own row is already in the cache: it arrives as fifo elements, not core scratch
        nrow = [u8_a] * ROW if SHARED else [brow, brow]
        self.f_stepn = ef("attn_step_new", ATTN / "attn_step_new.cc", nrow + [fq, foacc, fml] + h0_arg)
        self.f_stepb = (ef("attn_stepw", ATTN / "attn_stepw.cc", [self.u8_w, fq, foacc, fml, pb_ty, i32]) if self.KVSL else
                        ef("attn_stepb", ATTN / "attn_stepb.cc", [u8_a] * (ROW * RB) + [fq, foacc, fml, pb_ty] + h0_arg)
                        if RB > 1 else None)
        self.f_fin = ef("attn_fin_ng", ATTN / "attn_fin_ng.cc", [foacc, fml, og_ty, i32])

    def _kernels_bfp(self):
        u8_a, pb_ty, bhd, og_ty = self.u8_a, self.pb_ty, self.bhd, self.og_ty
        fcs, fhd, fq, fml, foacc, rec, i32 = self.fcs, self.fhd, self.fq, self.fml, self.foacc, self.u8_recb, np.int32
        kw = {"symbol_prefix": self.prefix} if self.prefix else {}

        def ef(sym, args):
            return ExternalFunction(sym, source_file=str(ATTN / f"{sym}.cc"), arg_types=args, include_dirs=self.inc,
                                    compile_flags=self.flags, **kw)
        pz = [u8_a] if self.NPTAB > 1 else []
        self.f_meta = ef("attn_bfpm", [u8_a, u8_a] + pz + [bhd, bhd, fcs, pb_ty])
        if self.SPLIT:
            self.f_snd = ef("attn_bfps", [self.mg_ty, foacc, fml, i32])
            self.f_mrg = ef("attn_bfpg", [self.mg_ty, foacc, fml, i32])
        # q and k take the core's oacc as scratch: it is free until init, and L1 has no room for more (E4B)
        self.f_q = ef("attn_bfpq", [u8_a, bhd, fcs, fq, foacc, i32, i32])
        self.f_k = None if self.SHARED else ef("attn_bfpk", [u8_a, bhd, fcs, foacc, rec, i32])
        self.f_v = None if self.SHARED else ef("attn_bfpv", [u8_a, rec, i32])
        self.f_init = ef("attn_bfpi", [foacc, fml])
        self.f_stepb = ef("attn_bfpw", [self.u8_w, fq, foacc, fml, pb_ty, i32])
        self.f_step = ef("attn_bfpt", [self.u8_w] + ([] if self.SHARED else [rec]) + [fq, foacc, fml, pb_ty, i32])
        self.f_stepn = None
        self.f_fin = ef("attn_bfpo", [foacc, fml, self.og_all]) if self.SPLIT else ef("attn_bfpf", [foacc, fml, og_ty, i32])

    def fifos(self, join=False, join_tile=None):
        """`join`: the cores' og elements are gathered in a memory tile and drained as one (gx.py, whose
        four kinds would otherwise need 16 og drains)."""
        G, s = self.G, self.sfx
        self.of_ain = ObjectFifo(self.u8_a, name=f"ain{s}", depth=(max(4, 1 + self.NPTAB + 1) if self.KVSL else
                                                                    max(4, 2 * self.RB + 2, 1 + self.NPTAB + 1)))   # a block is acquired at once
        # two window elements a slice: the DMA fills the next block while the cores compute this one
        self.of_kw = [ObjectFifo(self.u8_w, name=f"kw{g}{s}", depth=2) for g in range(len(self.KW_GROUPS))] if self.KVSL else []
        # Attention over ACORES cores: heads are independent, so each core owns NHL of
        # them and drains its own og element (or, joined, one stream for all of them).
        # of_aout carries the two KV cache rows ONLY. It used to carry core 0's og as well,
        # which is what forced every og element to be KVW wide and so fixed the heads per
        # element at HPO -- and with it ACORES at NH/HPO. An og element is now the core's own
        # heads, and core 0 has a fifo like every other core.
        # a KVSLICE core's two 8 KB window elements leave no room for a second row buffer (E4B, one stream a kind)
        self.of_aout = None if self.SHARED else ObjectFifo(self.u8_rec if self.BFP else self.brow, name=f"aout{s}",
                                                           depth=1 if self.KVSL else 2)
        if self.SPLIT:
            assert join, "dxkit KVB_SPLIT: core 0 drains the joined og element itself"
            self.of_ogj = ObjectFifo(self.og_all, name=f"og{s}", depth=1)
            self.of_og = None
            self.of_mg = [ObjectFifo(self.mg_ty, name=f"mg{c}{s}", depth=2) for c in range(self.ACORES - 1)]
        elif join:
            assert self.N_OG == 1, "dxkit: a joined og drain takes one element per core"
            jt = np.ndarray[(self.ACORES * self.OGH * G.HD,), np.dtype[bfloat16]]
            self.of_ogj = ObjectFifo(jt, name=f"og{s}", depth=2)
            self.of_og = self.of_ogj.prod().join([c * self.OGH * G.HD for c in range(self.ACORES)], tile=join_tile,
                                                  obj_types=[self.og_ty] * self.ACORES, depths=[2] * self.ACORES,
                                                  names=[f"og{s}_{c}" for c in range(self.ACORES)])
        else:
            self.of_ogj = None
            self.of_og = [ObjectFifo(self.og_ty, name=f"og{c}{s}", depth=2) for c in range(self.ACORES)]
        # The bias stream. Its own fifo rather than more elements on `ain`: the core needs bias
        # element i beside projection element i, and one fifo would mean either interleaving the
        # fills (one DMA descriptor per element) or holding the whole bias in the core's L1.
        self.of_abias = ObjectFifo(self.u8_ab, name=f"abias{s}", depth=4) if self.QKVB else None

    def _body_fns(self):
        G, SHARED, RB, ACORES, NPTAB, CSE, ROW, N_OG = (self.G, self.SHARED, self.RB, self.ACORES, self.NPTAB,
                                                         self.CSE, self.ROW, self.N_OG)
        KVW = G.KVW

        def _attn_kv(ain, kn, cs, tmp, kout, vout, f_k, f_v, bias_in):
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
            for h in range_(G.Q_AIN_ELEMS):
                e = ain.acquire(1)
                if bias_in is None:
                    f_q(e, qn, cs, qs, h)
                else:
                    b = bias_in.acquire(1)
                    f_q(e, b, qn, cs, qs, h)
                    bias_in.release(1)
                ain.release(1)
            if not SHARED:
                _attn_kv(ain, kn, cs, tmp, kout, vout, f_k, f_v, bias_in)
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
            if kw is not None:                                      # KVSLICE: one element a block, then the padded tail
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
                    e = acq(ain, ROW * RB)
                    args = [e[i] for i in range(ROW * RB)] + [qs, oacc, ml, pb] + ([h0] if ACORES > 1 else [])
                    f_stepb(*args)
                    ain.release(ROW * RB)
                for _ in range_(pb[5]):                             # what did not fill a block
                    e = acq(ain, ROW)
                    row = [e[i] for i in range(ROW)]
                    f_step(*row, qs, oacc, ml, pb, h0) if ACORES > 1 else f_step(*row, qs, oacc, ml, pb)
                    ain.release(ROW)
            else:
                for _ in range_(pb[1]):                             # nf cached rows (K_t, V_t)
                    e = acq(ain, ROW)
                    row = [e[i] for i in range(ROW)]
                    f_step(*row, qs, oacc, ml, pb, h0) if ACORES > 1 else f_step(*row, qs, oacc, ml, pb)
                    ain.release(ROW)
            if SHARED:                                              # this position's row, read back from the cache
                e = acq(ain, ROW)
                row = [e[i] for i in range(ROW)]
                f_stepn(*row, qs, oacc, ml, h0) if ACORES > 1 else f_stepn(*row, qs, oacc, ml)
                ain.release(ROW)
            else:
                f_stepn(kout, vout, qs, oacc, ml, h0) if ACORES > 1 else f_stepn(kout, vout, qs, oacc, ml)
            for hp in range_(N_OG):
                o = ogout.acquire(1)
                f_fin(oacc, ml, o, hp)
                ogout.release(1)
        return _attn

    def _bfp_body_fn(self):
        G, SHARED, NPTAB, CSE, N_OG, REC, PP = self.G, self.SHARED, self.NPTAB, self.CSE, self.N_OG, self.REC, self.PP

        def _attn(ain, aout, kw, ogout, qn, kn, cs, qs, tmp, rec, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_fin, f_stepb, h0):
            e = ain.acquire(1 + NPTAB)
            if NPTAB > 1:
                f_meta(e[0], e[1], e[1 + CSE], qn, kn, cs, pb)
            else:
                f_meta(e[0], e[1], qn, kn, cs, pb)
            ain.release(1 + NPTAB)
            for h in range_(G.Q_AIN_ELEMS):
                e = ain.acquire(1)
                f_q(e, qn, cs, qs, oacc, h, h0)
                ain.release(1)
            if not SHARED:
                for h in range_(G.K_AIN_ELEMS):
                    e = ain.acquire(1)
                    f_k(e, kn, cs, oacc, rec, h)
                    ain.release(1)
                for h in range_(G.K_AIN_ELEMS):
                    e = ain.acquire(1)
                    f_v(e, rec, h)
                    ain.release(1)
            if aout is not None:                                    # core 0 owns the cache record
                o = aout.acquire(1)
                for h in range(G.KVH):
                    for r in range(2):
                        for j in range_(G.HD + 8):
                            o[(2 * h + r) * 8 * PP + j] = rec[h * REC + r * (G.HD + 8) + j]
                aout.release(1)
            f_init(oacc, ml)
            for _ in range_(pb[4]):                                 # the whole blocks before pos's
                e = kw.acquire(1)
                f_stepb(e, qs, oacc, ml, pb, h0)
                kw.release(1)
            e = kw.acquire(1)                                       # pos's block, this position included
            if SHARED:
                f_step(e, qs, oacc, ml, pb, h0)
            else:
                f_step(e, rec, qs, oacc, ml, pb, h0)
            kw.release(1)
            for hp in range_(N_OG):
                o = ogout.acquire(1)
                f_fin(oacc, ml, o, hp)
                ogout.release(1)

        if SHARED:
            def make_attn_body(c):
                def body(ain, kw, ogout, qn, kn, cs, qs, oacc, ml, pb, f_meta, f_q, f_init, f_step, f_fin, f_stepb):
                    _attn(ain, None, kw, ogout, qn, kn, cs, qs, None, None, oacc, ml, pb,
                          f_meta, f_q, None, None, f_init, f_step, f_fin, f_stepb, c * self.NHL)
                return body
            return make_attn_body(0), make_attn_body

        def attn_body(ain, kw, aout, ogout, qn, kn, cs, qs, rec, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step,
                      f_fin, f_stepb):
            _attn(ain, aout, kw, ogout, qn, kn, cs, qs, None, rec, oacc, ml, pb,
                  f_meta, f_q, f_k, f_v, f_init, f_step, f_fin, f_stepb, 0)

        def make_attn_body(c):
            def body(ain, kw, ogout, qn, kn, cs, qs, rec, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step,
                     f_fin, f_stepb):
                _attn(ain, None, kw, ogout, qn, kn, cs, qs, None, rec, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_fin, f_stepb, c * self.NHL)
            return body
        return attn_body, make_attn_body

    def _split_body(self, c):
        """KVB_SPLIT core c: fn_args are ain, kw, [aout], [og], [merge in], [merge out], the buffers, the kernels."""
        G, SHARED, NPTAB, CSE, REC, PP, A, MGN = self.G, self.SHARED, self.NPTAB, self.CSE, self.REC, self.PP, self.ACORES, self.MGN
        own, first, last = not SHARED, c == 0, c == A - 1

        def body(*a):
            a = list(a)
            ain, kw = a.pop(0), a.pop(0)
            aout = a.pop(0) if first and own else None
            ogout = a.pop(0) if first else None
            mgin = a.pop(0) if not last else None
            mgout = a.pop(0) if not first else None
            qn, kn, cs, qs = a.pop(0), a.pop(0), a.pop(0), a.pop(0)
            rec = a.pop(0) if own else None
            oacc, ml, pb = a.pop(0), a.pop(0), a.pop(0)
            f_meta, f_q = a.pop(0), a.pop(0)
            f_k, f_v = (a.pop(0), a.pop(0)) if own else (None, None)
            f_init, f_step, f_stepb = a.pop(0), a.pop(0), a.pop(0)
            f_fin = a.pop(0) if first else None
            f_mrg = a.pop(0) if not last else None
            f_snd = a.pop(0) if not first else None
            e = ain.acquire(1 + NPTAB)
            if NPTAB > 1:
                f_meta(e[0], e[1], e[1 + CSE], qn, kn, cs, pb)
            else:
                f_meta(e[0], e[1], qn, kn, cs, pb)
            ain.release(1 + NPTAB)
            for h in range_(G.Q_AIN_ELEMS):
                e = ain.acquire(1)
                f_q(e, qn, cs, qs, oacc, h, 0)
                ain.release(1)
            if own:
                for h in range_(G.K_AIN_ELEMS):
                    e = ain.acquire(1)
                    f_k(e, kn, cs, oacc, rec, h)
                    ain.release(1)
                for h in range_(G.K_AIN_ELEMS):
                    e = ain.acquire(1)
                    f_v(e, rec, h)
                    ain.release(1)
            if aout is not None:
                o = aout.acquire(1)
                for r in range(2):
                    for j in range_(G.HD + 8):
                        o[r * 8 * PP + j] = rec[r * (G.HD + 8) + j]
                aout.release(1)
            f_init(oacc, ml)
            for _ in range_(pb[4]):
                e = kw.acquire(1)
                f_stepb(e, qs, oacc, ml, pb, c)
                kw.release(1)
            e = kw.acquire(1)
            if own:
                f_step(e, rec, qs, oacc, ml, pb, c)
            else:
                f_step(e, qs, oacc, ml, pb, c)
            kw.release(1)
            if mgin is not None:
                for k in range_(MGN):
                    e = mgin.acquire(1)
                    f_mrg(e, oacc, ml, k)
                    mgin.release(1)
            if mgout is not None:
                for k in range_(MGN):
                    e = mgout.acquire(1)
                    f_snd(e, oacc, ml, k)
                    mgout.release(1)
            if ogout is not None:
                o = ogout.acquire(1)
                f_fin(oacc, ml, o)
                ogout.release(1)
        return body

    def _bodies(self):
        """(core 0's body, make_body(c) for the rest). One shape of worker body per combination of
        knobs, not one with defaulted arguments: a family that does not block, or has no bias, must
        present IRON the exact function it presented before. The bias fifo is the worker's SECOND
        argument, before the drains."""
        if self.BFP:
            return self._bfp_body_fn()
        _attn, NHL, SHARED, QKVB, RB = self._body_fns(), self.NHL, self.SHARED, self.QKVB, self.RB
        if SHARED and self.KVSL:
            def make_attn_body(c):
                h0 = c * NHL
                def body(ain, kw, ogout, qn, kn, cs, qs, oacc, ml, pb, f_meta, f_q, f_init, f_step, f_stepn, f_fin, f_stepb):
                    _attn(ain, None, ogout, qn, kn, cs, qs, None, None, None, oacc, ml, pb,
                          f_meta, f_q, None, None, f_init, f_step, f_stepn, f_fin, f_stepb, h0, None, kw)
                return body
            attn_body = make_attn_body(0)
        elif SHARED:
            # no k / v work: every core, core 0 included, takes the extra cores' shape without the k / v scratch
            def make_attn_body(c):
                h0 = c * NHL
                if RB > 1:
                    def body(ain, ogout, qn, kn, cs, qs, oacc, ml, pb, f_meta, f_q, f_init, f_step, f_stepn, f_fin, f_stepb):
                        _attn(ain, None, ogout, qn, kn, cs, qs, None, None, None, oacc, ml, pb,
                              f_meta, f_q, None, None, f_init, f_step, f_stepn, f_fin, f_stepb, h0)
                else:
                    def body(ain, ogout, qn, kn, cs, qs, oacc, ml, pb, f_meta, f_q, f_init, f_step, f_stepn, f_fin):
                        _attn(ain, None, ogout, qn, kn, cs, qs, None, None, None, oacc, ml, pb,
                              f_meta, f_q, None, None, f_init, f_step, f_stepn, f_fin, None, h0)
                return body
            attn_body = make_attn_body(0)
        elif self.KVSL:
            def attn_body(ain, kw, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb, f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb):
                _attn(ain, aout, ogout, qn, kn, cs, qs, tmp, kout, vout, oacc, ml, pb,
                      f_meta, f_q, f_k, f_v, f_init, f_step, f_stepn, f_fin, f_stepb, 0, None, kw)

            def make_attn_body(c):
                h0 = c * NHL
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
        return attn_body, make_attn_body

    def workers(self, tiles):
        """`tiles[c]`: attention core c's tile."""
        attn_body, make_attn_body = self._bodies()
        s = self.sfx
        bhd, fcs, fq, fhd, brow, foacc, fml, pb_ty = self.bhd, self.fcs, self.fq, self.fhd, self.brow, self.foacc, self.fml, self.pb_ty
        RB, ACORES = self.RB, self.ACORES
        ws = []
        kwc = (lambda c: [self.of_kw[self.KW_GROUPS.index(self.KVB[c])].cons()]) if self.KVSL else (lambda c: [])

        def abufs(c):
            n = s if c == 0 else f"{c}{s}"
            return [Buffer(bhd, name=f"qn{n}"), Buffer(bhd, name=f"kn{n}"), Buffer(fcs, name=f"cs{n}"),
                    Buffer(fq, name=f"qs{n}"), Buffer(fhd, name=f"tmp{n}"), Buffer(brow, name=f"kout{n}"),
                    Buffer(brow, name=f"vout{n}"), Buffer(foacc, name=f"oacc{n}"), Buffer(fml, name=f"ml{n}"),
                    Buffer(pb_ty, name=f"pb{n}")]

        if self.SPLIT:
            for c in range(ACORES):
                n = s if c == 0 else f"{c}{s}"
                own = not self.SHARED
                fa = [self.of_ain.cons()] + kwc(c)
                fa += [self.of_aout.prod()] if c == 0 and own else []
                fa += [self.of_ogj.prod()] if c == 0 else []
                fa += [self.of_mg[c].cons()] if c < ACORES - 1 else []
                fa += [self.of_mg[c - 1].prod()] if c > 0 else []
                fa += [Buffer(bhd, name=f"qn{n}"), Buffer(bhd, name=f"kn{n}"), Buffer(fcs, name=f"cs{n}"), Buffer(fq, name=f"qs{n}")]
                fa += [Buffer(self.u8_recb, name=f"rec{n}")] if own else []
                fa += [Buffer(foacc, name=f"oacc{n}"), Buffer(fml, name=f"ml{n}"), Buffer(pb_ty, name=f"pb{n}")]
                fa += [self.f_meta, self.f_q] + ([self.f_k, self.f_v] if own else []) + [self.f_init, self.f_step, self.f_stepb]
                fa += [self.f_fin] if c == 0 else []
                fa += [self.f_mrg] if c < ACORES - 1 else []
                fa += [self.f_snd] if c > 0 else []
                ws.append(Worker(self._split_body(c), fn_args=fa, tile=tiles[c], stack_size=0x1000))
            return ws
        if self.BFP:
            def bbufs(c):
                n = s if c == 0 else f"{c}{s}"
                own = [] if self.SHARED else [Buffer(self.u8_recb, name=f"rec{n}")]
                return [Buffer(bhd, name=f"qn{n}"), Buffer(bhd, name=f"kn{n}"), Buffer(fcs, name=f"cs{n}"),
                        Buffer(fq, name=f"qs{n}")] + own + [Buffer(foacc, name=f"oacc{n}"), Buffer(fml, name=f"ml{n}"),
                                                           Buffer(pb_ty, name=f"pb{n}")]
            kv_fns = [] if self.SHARED else [self.f_k, self.f_v]
            fns = [self.f_meta, self.f_q] + kv_fns + [self.f_init, self.f_step, self.f_fin, self.f_stepb]
            for c in range(ACORES):
                body = attn_body if (c == 0 and not self.SHARED) else make_attn_body(c)
                drain = [self.of_aout.prod()] if (c == 0 and not self.SHARED) else []
                ws.append(Worker(body, fn_args=[self.of_ain.cons()] + kwc(c) + drain + [self.of_og[c].prod()] + bbufs(c) + fns,
                                 tile=tiles[c], stack_size=0x1000))
            return ws
        if self.SHARED:
            def sbufs(c):
                n = s if c == 0 else f"{c}{s}"
                return [Buffer(bhd, name=f"qn{n}"), Buffer(bhd, name=f"kn{n}"), Buffer(fcs, name=f"cs{n}"),
                        Buffer(fq, name=f"qs{n}"), Buffer(foacc, name=f"oacc{n}"), Buffer(fml, name=f"ml{n}"),
                        Buffer(pb_ty, name=f"pb{n}")]
            sfns = [self.f_meta, self.f_q, self.f_init, self.f_step, self.f_stepn, self.f_fin] + ([self.f_stepb] if RB > 1 else [])
            for c in range(ACORES):
                ws.append(Worker(make_attn_body(c), fn_args=[self.of_ain.cons()] + kwc(c) + [self.of_og[c].prod()] + sbufs(c) + sfns,
                                 tile=tiles[c], stack_size=0x1800))
        else:
            afns = [self.f_meta, self.f_q, self.f_k, self.f_v, self.f_init, self.f_step, self.f_stepn, self.f_fin] + (
                [self.f_stepb] if RB > 1 else [])
            bcons = (lambda: [self.of_abias.cons()]) if self.QKVB else (lambda: [])
            ws.append(Worker(attn_body, fn_args=[self.of_ain.cons()] + kwc(0) + bcons() + [self.of_aout.prod(), self.of_og[0].prod()] + abufs(0) + afns,
                             tile=tiles[0], stack_size=0x1800))
            # The rest of the attention cores: same broadcast stream in, their own og out.
            for c in range(1, ACORES):
                ws.append(Worker(make_attn_body(c), fn_args=[self.of_ain.cons()] + kwc(c) + bcons() + [self.of_og[c].prod()] + abufs(c) + afns,
                                 tile=tiles[c], stack_size=0x1800))
        return ws


class Bands:
    """Bytes of one 64-row band of each projection the sequence streams, at the role's weight format."""

    def __init__(self, BB_H, BB_Q, BB_F, BB_UG):
        self.BB_H, self.BB_Q, self.BB_F, self.BB_UG = BB_H, BB_Q, BB_F, BB_UG


def layer_sequence(G, L, stop, bands, a_pool, c_xres, a_consts, a_kv, a_act, a_ptab, lni, lno, w_prods, x_prod,
                   y_conss, ain_p, aout_c, og_cs, abias_p, *, totals=None, og_joined=False, y_at=None, kw_ps=None, kw_slices=None):
    """One dense layer's host sequence. `totals` widens the taps' buffer bounds to the declared argument
    sizes when several kinds share one image (a tap's total only bounds its offsets); `og_joined`: og_cs
    is the one joined drain of Attn.fifos(join=True); `y_at`: the FFN residual goes to this act offset
    instead of xres (gx.py's per-layer input runs after it; sandwich norms only); `kw_ps` with `kw_slices`
    ((kv heads a slice, first kv head of each stream)): the per-core window fills (OPEN-ATTN-KVSLICE)."""
    T = totals or {}
    P_B, A_B, C_B, K_B, R_B = (T.get("pool", L.POOL_BYTES), T.get("act", L.AD_BYTES), T.get("consts", L.CD_BYTES),
                               T.get("kv", L.KV_BYTES), T.get("ptab", L.PTAB_BYTES))
    HID, KVW, QW, N_CORES = G.HID, G.KVW, G.QW, G.N_CORES
    ELN, E_A = L.ELN, L.E_A
    SHARED, ACORES, NHL = G.KV_SHARED, G.ACORES, G.NHL
    BB_H, BB_Q, BB_F, BB_UG = bands.BB_H, bands.BB_Q, bands.BB_F, bands.BB_UG
    YB = BAND_ROWS * 4
    # 1. layer-entry norm: xn -> act
    tg_ln = TaskGroup()
    lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln)
    lni.fill(a_consts, tap=bt(C_B, L.CD_LNW, ELN), wait=True, group=tg_ln)
    lno.drain(a_act, tap=bt(A_B, L.AD_XN, ELN), wait=True, group=tg_ln)
    # 2. q | k | v: weights now, xn after the norm
    pw, py = Pipeline(3), Pipeline(3)
    for c in range(N_CORES):
        segs = qkv_segments(G, L, c, BB_H)
        for po, pn, _, _ in segs:
            pw.fill(w_prods[c], a_pool, bt(P_B, po, pn))
        for _, _, ao, an in segs:
            py.drain(y_conss[c], a_act, bt(A_B, ao, an))
    tg_ln.finish()                                            # xn is in DDR
    tg_x = TaskGroup()
    x_prod.fill(a_act, tap=bt(A_B, L.AD_XN, G.XN_ELEMS * ELEM), wait=True, group=tg_x)
    # DX_STOP=1 no longer early-returns: phase 3 (attention) runs for every stop
    # now, fed the placeholder 1-row window at stop=1, so the attention cores
    # complete their bodies and multi-run invocations stay clean (the early
    # return left every attention worker blocked mid-body).
    # 3. attention: meta + record now, q / k / v after the GEMVs, the window, the new row out
    pa_out, pa_in = Pipeline(3), Pipeline(3)
    BFP, HD = bool(G.KVBFP), G.HD
    if BFP and not SHARED:
        # the record into its 8-row block, 8 bytes a token (kvbfp.py); a region's padding pieces land on the next
        # region's first chunks, which its own pieces then overwrite, and the last region's on the next block's first
        # K chunks of a later token, rewritten when that token drains (the engine keeps a block of slack)
        pp = -(-L.KV_ROW // 64) * 64 // (G.KVH * 16)
        pa_out.drain(aout_c, a_kv, TensorAccessPattern((1, K_B), L.KV_ROW, [G.KVH, 2, pp, 8],
                                                       [8 * L.KV_ROW // G.KVH, 8 * (HD + 8), 64, 1]))
    elif not SHARED:
        pa_out.drain(aout_c, a_kv, bt(K_B, L.KV_ROW, L.KV_ROW))      # [k' | v'] -> row pos (attnpos)
    if og_joined:
        pa_out.drain(og_cs, a_act, bt(A_B, L.AD_OG, ACORES * NHL * G.HD * 2))
    else:
        for c in range(ACORES):                                             # heads NHL*c ..
            pa_out.drain(og_cs[c], a_act, bt(A_B, L.AD_OG + c * NHL * G.HD * 2, NHL * G.HD * 2))
    pa_in.fill(ain_p, a_consts, bt(C_B, L.CD_META, E_A))            # [qn | kn]
    pa_in.fill(ain_p, a_ptab, bt(R_B, L.PTAB_ROW, L.PTAB_ROW))    # the position record (attnpos)
    if kw_ps:                                                 # issued early: it reads only rows earlier tokens wrote
        kvs, kvbs = kw_slices                                 # compiled for one block, sized per token (attnpos)
        for kp, kvb in zip(kw_ps, kvbs):
            if BFP:                                           # whole blocks of every kv head: contiguous
                assert kvs == G.KVH
                pa_in.fill(kp, a_kv, TensorAccessPattern((1, K_B), 0, [1, 8, 2, L.KV_ROW // 2], [0, L.KV_ROW, L.KV_ROW // 2, 1]))
            else:
                pa_in.fill(kp, a_kv, TensorAccessPattern((1, K_B), kvb * G.HD * 2,
                                                         [1, G.RB, 2, kvs * G.HD * 2], [0, L.KV_ROW, L.KV_ROW // 2, 1]))
    py.finish(*y_conss)                                       # q, k, v are in DDR
    pa_in.fill(ain_p, a_act, bt(A_B, L.AD_Q, QW * 4))
    if not SHARED:
        pa_in.fill(ain_p, a_act, bt(A_B, L.AD_KVN, KVW * 4))
        pa_in.fill(ain_p, a_act, bt(A_B, L.AD_KVN + KVW * 4, KVW * 4))
    if abias_p is not None:                                   # one bias element per q / k / v element
        pa_in.fill(abias_p, a_consts, bt(C_B, L.CD_QB, QW * 2))
        pa_in.fill(abias_p, a_consts, bt(C_B, L.CD_KB, KVW * 2))
        pa_in.fill(abias_p, a_consts, bt(C_B, L.CD_VB, KVW * 2))
    if not kw_ps:
        pa_in.fill(ain_p, a_kv, bt(K_B, 0, L.KV_ROW))               # the window: rows [0, nf) (attnpos)
    if SHARED and not BFP:                                    # BFP: the window's last block holds this position's row
        # this position's row, which the source layer wrote this token; at KV_ROW it takes the row drain's patch
        pa_in.fill(ain_p, a_kv, bt(K_B, L.KV_ROW, L.KV_ROW))
    # 4. o projection against og
    if stop >= 2:
        # at stop=1 the main cores return after q/k/v: nobody would consume
        # the o weights or drain the o results
        for c in range(N_CORES):
            pw.fill(w_prods[c], a_pool, bt(P_B, L.POOL_O + c * G.O_PC * BB_Q, G.O_PC * BB_Q))
            py.drain(y_conss[c], a_act, bt(A_B, L.AD_OUT + c * G.O_PC * YB, G.O_PC * YB))
    pa_out.finish()                                           # og (and the new cache row) are in DDR
    if stop >= 2:
        # the og x-fill must PRECEDE the stop<=2 tail: the o gemv consumes
        # it, and the old early return starved it (the cores park in
        # state 8 for seconds waiting on an x fill that never arrives)
        x_prod.fill(a_act, tap=bt(A_B, L.AD_OG, G.OG_ELEMS * ELEM), wait=True, group=tg_x)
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
        lni.fill(a_act, tap=bt(A_B, L.AD_OUT, HID * 4), wait=True, group=tg_t)
        lni.fill(a_consts, tap=bt(C_B, L.CD_POSTLN, ELN), wait=True, group=tg_t)
        lno.drain(a_act, tap=bt(A_B, L.AD_T, HID * 4), wait=True, group=tg_t)
        tg_t.finish()                                         # t is in DDR
        lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln2)
        lni.fill(a_consts, tap=bt(C_B, L.CD_PREFFN, ELN), wait=True, group=tg_ln2)
        lni.fill(a_act, tap=bt(A_B, L.AD_T, HID * 4), wait=True, group=tg_ln2)
        lno.drain(a_act, tap=bt(A_B, L.AD_RES, HID * 4), wait=True, group=tg_ln2)
        lno.drain(a_act, tap=bt(A_B, L.AD_XM, ELN), wait=True, group=tg_ln2)
    else:
        lni.fill(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln2)
        lni.fill(a_consts, tap=bt(C_B, L.CD_POSTLN, ELN), wait=True, group=tg_ln2)
        lno.drain(a_act, tap=bt(A_B, L.AD_RES, HID * 4), wait=True, group=tg_ln2)
        lno.drain(a_act, tap=bt(A_B, L.AD_XM, ELN), wait=True, group=tg_ln2)
        py.finish()                                           # out is in DDR
        lni.fill(a_act, tap=bt(A_B, L.AD_OUT, HID * 4), wait=True, group=tg_ln2)
    tg_ln2.finish()                                           # res, xm are in DDR
    # 6. up | gate per band, silu -> h
    x_prod.fill(a_act, tap=bt(A_B, L.AD_XM, G.XM_ELEMS * ELEM), wait=True, group=tg_x)
    # The drains first (a core blocks on a full y fifo after two bands), then the per-band
    # fills interleaved across the cores so every core streams while the host paces the
    # 38 fills per core three at a time (Pipeline).
    for c in range(N_CORES):
        py.drain(y_conss[c], a_act, bt(A_B, L.AD_H + c * G.UP_PC * YB, G.UP_PC * YB))
    for j in range(G.UP_PC):
        for c in range(N_CORES):
            pw.fill(w_prods[c], a_pool, bt(P_B, L.POOL_UP + (c * G.UP_PC + j) * BB_UG, BB_UG))
            pw.fill(w_prods[c], a_pool, bt(P_B, L.POOL_GATE + (c * G.UP_PC + j) * BB_UG, BB_UG))
    py.finish()                                               # h is in DDR
    if stop == 3:
        pw.finish()
        pa_in.finish()
        tg_x.finish()
        return
    # 7. down against h, then the output residual -> xres
    x_prod.fill(a_act, tap=bt(A_B, L.AD_H, G.H_ELEMS * ELEM), wait=True, group=tg_x)
    for c in range(N_CORES):
        pw.fill(w_prods[c], a_pool, bt(P_B, L.POOL_DOWN + c * G.DOWN_PC * BB_F, G.DOWN_PC * BB_F))
        py.drain(y_conss[c], a_act, bt(A_B, L.AD_OUT2 + c * G.DOWN_PC * YB, G.DOWN_PC * YB))
    tg_ln3 = TaskGroup()
    if G.SANDWICH:
        py.finish()                                           # out2 is in DDR
        tg_t2 = TaskGroup()
        lni.fill(a_act, tap=bt(A_B, L.AD_OUT2, HID * 4), wait=True, group=tg_t2)
        lni.fill(a_consts, tap=bt(C_B, L.CD_POSTFFN, ELN), wait=True, group=tg_t2)
        lno.drain(a_act, tap=bt(A_B, L.AD_T2, HID * 4), wait=True, group=tg_t2)
        tg_t2.finish()                                        # t2 is in DDR
        lni.fill(a_act, tap=bt(A_B, L.AD_RES, HID * 4), wait=True, group=tg_ln3)
        lni.fill(a_consts, tap=bt(C_B, L.CD_POSTFFN, ELN), wait=True, group=tg_ln3)   # unused w
        lni.fill(a_act, tap=bt(A_B, L.AD_T2, HID * 4), wait=True, group=tg_ln3)
        if y_at is None:
            lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
        else:
            lno.drain(a_act, tap=bt(A_B, y_at, HID * 4), wait=True, group=tg_ln3)
    else:
        assert y_at is None
        lni.fill(a_act, tap=bt(A_B, L.AD_RES, HID * 4), wait=True, group=tg_ln3)
        lni.fill(a_consts, tap=bt(C_B, L.CD_POSTLN, ELN), wait=True, group=tg_ln3)
        lno.drain(c_xres, tap=bt(HID, 0, HID), wait=True, group=tg_ln3)
        lno.drain(a_act, tap=bt(A_B, L.AD_JUNK, ELN), wait=True, group=tg_ln3)
        py.finish()                                           # out2 is in DDR
        lni.fill(a_act, tap=bt(A_B, L.AD_OUT2, HID * 4), wait=True, group=tg_ln3)
    tg_ln3.finish()
    pw.finish()
    pa_in.finish()
    tg_x.finish()
