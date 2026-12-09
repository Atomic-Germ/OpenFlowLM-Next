r"""gemm_q4_prefill: whole-array Y[N_WEIGHT,T] = W(q4_1)[N_WEIGHT,K] @ X^T[K,T]
prefill GEMM on the NPU array (task 0167 stage 14).

Architectural mapping (see the task brief / NpuEmbeddings
experiments/m5-pretiled-gemm/gemm_pretiled.py for the validated whole-array
bf16 GEMM this is structurally derived from):

  * WEIGHT takes the "A" (row) role: not reused across T-tiles (refetched,
    like the reference's own A operand), broadcast across all n_aie_cols=8
    columns of its row via one ObjectFifo with multiple .cons() ports (the
    same broadcast idiom the reference uses for its A operand). Fetched at
    the q4 pool's native granularity -- one 10240 B "band-k-group" (64 output
    rows x 256 K) per DMA element -- and DEQUANTIZED ON-CORE into a bf16
    [64,64] scratch tile immediately before each of the 4 k=64 matmul
    sub-steps that one band covers. See gemm_q4_dequant.h for the dequant
    kernel and why it is split into a scalar integer gather pass and a
    vectorized bf16-arithmetic pass.

  * ACTIVATION takes the "B" (col) role: bf16, pre-tiled offline exactly like
    the reference's B operand (npu_offload/gemm_rtp/npue.py's tile_b(), same
    "k,n" tile order), and reused across ALL row-blocks via `b_reuse="asym"`
    (one mem-tile-resident ObjectFifo, `repeat_count=NRB`) -- the reference's
    own validated mechanism for "this operand does not depend on which
    row-block is currently computing", applied to activation instead of
    weight because here it is the activation, not the weight, that is
    row-block-invariant.

Mem-tile budget check (the brief's own explicit ask -- "verify this is really
free before trusting it"): the asym-reuse mem-tile footprint per column is
T*K*2/n_aie_cols bytes (n and k_tile cancel out of b_slice_tiles*k*n*2), i.e.
T*K/4 at n_aie_cols=8. That exceeds the ~512 KB mem tile at (T=1024,K=2560)
and even at (T=256,K=8192) -- see the printed budget check at import time and
the task report for the actual numbers measured against this build.

Weight is NOT reused across T-tiles (T_TILES = T//tile_n//n_aie_cols > 1): a
row's whole weight column is refetched from DRAM once per T-tile iteration
(a real inefficiency above T=256, reported honestly rather than hidden).

The core program does not depend on N or K: the band count K/256 is a runtime
parameter, so at one T every shape is an instruction stream over one xclbin and
one hardware context. T is still compiled in, and every set this repo emits is
T=256. The rtp_bufs comment below says why that matters.

Build (from this directory, mlir-aie env dot-sourced):
    GQP_N=2560 GQP_K=2560 GQP_T=256 python ../../build_design.py gemm_q4_prefill.py build_qkv_t256
Test:
    python make_test.py --shape qkv --tokens 256
    ..\..\harness\out\run_kernel.exe run_qkv_t256.cfg && python compare.py qkv_t256
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import (Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker,
                      kernels, str_to_dtype)
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D

from dma_schedule import dma_batches

HERE = Path(__file__).parent

# the activation's pre-tiling (npu_offload/gemm_rtp/npue.py's tile_b) is the
# host's job -- make_test.py for the harness, core.cpp's tile_gemm_x in the
# engine; this file only describes the layout it expects
N_AIE_ROWS = 4
N_AIE_COLS = 8
M_TILE = 64        # weight rows per band / per matmul m-tile (= mac_dims-compatible, matches q4 band's 64 rows)
K_TILE = 64        # matmul k-tile (mac_dims s=8 divides it)
BAND_K = 256       # q4 pool band k-width (one q4_1_pack.py "chunk pair")
BAND_BYTES = 10240 # 64 rows x 256 K x 5/8 B/elem

# weight element per fifo slot: (bytes, K covered, matmul k-tiles, pool bytes per weight as num/den)
FORMATS = {
    "q4_1": (BAND_BYTES, BAND_K, 4, 5, 8),
    "q4_1_f32": (12288, BAND_K, 4, 3, 4),  # two GGUF-direct 6144 B chunks
    "q4_0": (9216, BAND_K, 4, 9, 16),      # two Q4_0-native 4608 B chunks (no min plane)
    "bf16": (8192, 64, 1, 2, 1),          # recipes/pack.py pack_bf16_gemm, the A operand as stored
}
FMT = "q4_1_f32" if os.environ.get("GQP_SCALES_F32") == "1" else os.environ.get("GQP_FMT", "q4_1")

# ---- shape this build is specialised to (env-driven, like gemv_q4.py) ----
N_WEIGHT = int(os.environ.get("GQP_N", 2560))
K = int(os.environ.get("GQP_K", 2560))
T = int(os.environ.get("GQP_T", 256))
TILE_N = int(os.environ.get("GQP_TILE_N", 32))
# GQP_BFP16=1: run the bf16 matmul through aie2p's bfp16 datapath (mm.cc's
# AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, mac_dims (8,8,8)). aie2p has no single-
# instruction bf16 mmul: Peano lowers mmul<4,8,8,bf16> to ~8.5 bundles per mmul (35 per
# inner-loop iteration of four, ResMII 34), against 7 bundles for four 8x8x8 bfp16 mmuls
# including the bf16 -> bfp16 conversion of both operands. The conversion rounds each
# block of 8 k values to one shared exponent: exact for the ternary weights (three values
# per scale block), a change of rounding for the activations. OPEN-GEMM-T2.
BFP16 = os.environ.get("GQP_BFP16", "0") == "1"
# GQP_WFMT=t2: the weight is the 2-bit pool (OPEN-QUANT-T2's 2176 B chunks at a GQP_T2_STRIDE
# stride: 2176 since the pools stopped padding, 2560 before), not q4_1. A band (64 rows x 256 K) is
# two consecutive chunks; at a padded stride the tap skips the padding, so a band always arrives in
# L1 as 2 x 2176 B. The dequant (gemm_q4_dequant.h, GQD_T2) needs the bfp16 mmul's (8 x 8) A
# blocks. OPEN-GEMM-T2.
WFMT = os.environ.get("GQP_WFMT", "q4")
T2_STRIDE = int(os.environ.get("GQP_T2_STRIDE", "2176"))
# GQP_KT=128 (t2 only): one matmul call per 128 k instead of 64. The call's C round trip
# (load and store of the 64 x 32 fp32 tile, ~82 of its 138 bundles per 2x2 block at k 64) is
# then paid half as often. It fits L1 only because a t2 band is 4352 B against q4_1's 10240.
KT = int(os.environ.get("GQP_KT", "64"))
# GQP_YT=1 (bfp16 only): y leaves as [T, N], token-major, so the host reads each token's row
# contiguously instead of transposing [N, T]. Each core accumulates in a private tile and turns
# it token-major once per row-block group (gemm_c_tok.cc) into a depth-1 output element.
YT = os.environ.get("GQP_YT", "0") == "1"
# GQP_XBFP=1 (t2, k 128, token-major y): both matmul operands arrive as bfp16ebs8 -- the
# activation from the host (block_host.cpp writes 9 B per 8 values instead of 16), the weight
# from the dequant (GQD_BFPA) -- and gemm_bfp_mm.cc runs mac_8x8_8x8T on them directly, with
# none of mm.cc's per-tile bf16 -> bfp16 conversions. The activation stream drops to 9/16 of
# its bytes. OPEN-GEMM-T2.
XBFP = os.environ.get("GQP_XBFP", "0") == "1"
T2_BODY = 2176
# "auto" (default): pick b_reuse="asym" only if the per-column mem-tile
# footprint (T*K*2/n_aie_cols bytes) leaves a safety margin under the ~512 KB
# mem tile once C's own mem-tile footprint is added. "1"/"0" forces it.
_BREUSE_ENV = os.environ.get("GQP_BREUSE", "auto")


def mem_tile_budget_bytes(k: int, t: int, tile_n: int = TILE_N, n_aie_cols: int = N_AIE_COLS,
                          n_aie_rows: int = N_AIE_ROWS, m: int = M_TILE) -> dict:
    """b_reuse=asym mem-tile bytes per column, plus C's own mem-tile fifo
    bytes, for the safety-margin check. b_slice_tiles*(k_tile*n)*2 collapses
    to t*k*2/n_aie_cols (k_tile, n cancel) -- see the module docstring."""
    b_bytes = t * k * 2 // n_aie_cols
    c_bytes = m * tile_n * n_aie_rows * 4 * 2  # C_l2_ty, itemsize 4 (fp32), depth 2
    return dict(b_bytes=b_bytes, c_bytes=c_bytes, total=b_bytes + c_bytes)


def recommend_b_reuse(k: int, t: int, tile_n: int = TILE_N) -> bool:
    if _BREUSE_ENV in ("1", "0"):
        return _BREUSE_ENV == "1"
    # HARD BLOCKER, confirmed on real hardware (0167 stage 14): at
    # n_aie_cols=8, b_reuse="asym" (a single ObjectFifo whose PRODUCER is a
    # shim tile, consumer_obj_type=B_l1_ty, repeat_count=NRB) fails MLIR
    # verification outright --
    #   error: unknown: `repeat_count` unavailable for shim tiles
    # -- regardless of mem-tile byte budget (this is a HARDWARE CAPABILITY
    # gap, not a capacity one: repeat_count is only legal on an L2->L1
    # forward whose producer is a MEM TILE, and asym's whole point was
    # collapsing the L3->L2 and L2->L1 hops into one fifo, which places the
    # repeat on the shim side instead). This corroborates -- with a more
    # precise root cause -- NpuEmbeddings experiments/m5-pretiled-gemm's own
    # documented verdict (tasks/0046, T48): "'asym' DOES NOT BUILD... at 8
    # columns", there attributed primarily to mem-tile channel/BD-pool
    # exhaustion. The plain b_reuse=True path (L3->L2 fifo depth=b_slice_
    # tiles, repeat_count on nothing -- the WHOLE slice just sits resident)
    # independently fails the mem-tile BD-pool cap (~4-6 at 8 cols) per that
    # same verdict, so no b_reuse form is available at cols=8 today. Always
    # refuse here; GQP_BREUSE=1 overrides for an isolated repro if a future
    # mlir-aie fixes the shim-tile restriction.
    return False


def _include_dirs() -> list[str]:
    from aie.iron.kernels._common import _detect_arch, _include_dirs as base
    from aie.utils import config
    inc = base()
    root = Path(config.cxx_header_path()) / "aie_kernels"
    inc.append(str(root))
    inc.append(str(root / _detect_arch()))
    return inc


def ensure_dequant_entries(bfp: bool = False) -> list[Path]:
    """One .cc per ky (0..3): gqd_dequant_ky's `ky` baked in as a C++
    literal, matching gemv_q4.py's own per-entry-point .cc discipline (an
    ExternalFunction's compiled object comes straight from its own source
    file's signature -- CLAUDE.md trap 8 -- so ky cannot just be an extra
    Python-side argument; it has to be a distinct compiled symbol, or
    a distinct runtime-plumbed RTP buffer, and 4 tiny symbols is far simpler
    than RTP here). gqd_dequant_ky and its two helpers stay `inline` +
    noinline (see gemm_q4_dequant.h): four TUs each emit a copy, and the
    linker COMDAT-folds them to one (trap 9).
    """
    out = []
    for ky in range(4):
        p = HERE / (f"gemm_q4_dequant_entry_bfp_k{ky}.cc" if bfp else f"gemm_q4_dequant_entry_k{ky}.cc")
        src = (
            f"// GENERATED by gemm_q4_prefill.py: dequant entry, ky={ky}\n"
            f'#include "gemm_q4_dequant.h"\n\n'
            f'extern "C" {{\n'
            f"void gqd_entry_k{ky}(const uint8_t *__restrict band, uint8_t *__restrict nib_scr,\n"
            f"                     bfloat16 *__restrict scratch) {{\n"
            f"  gqd_dequant_ky(band, {ky}u, nib_scr, scratch);\n"
            f"}}\n"
            f"}}\n"
        )
        if bfp:   # GQP_XBFP: the A scratch is bfp16ebs8
            src = (
                f"// GENERATED by gemm_q4_prefill.py: dequant entry, ky={ky}, bfp16 A (GQP_XBFP)\n"
                f'#include "gemm_q4_dequant.h"\n\n'
                f'extern "C" {{\n'
                f"void gqd_entry_k{ky}(const uint8_t *__restrict band, uint8_t *__restrict nib_scr,\n"
                f"                     bfp16ebs8 *__restrict scratch) {{\n"
                f"  gqd_dequant_ky_bfp(band, {ky}u, nib_scr, scratch);\n"
                f"}}\n"
                f"}}\n"
            )
        if not p.is_file() or p.read_text(encoding="utf-8") != src:
            p.write_text(src, encoding="utf-8", newline="\n")
        out.append(p)
    return out


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def gemm_q4_prefill(
    W: In, X: In, Y: Out, *,
    n_weight: CompileTime[int], k: CompileTime[int], t: CompileTime[int],
    tile_n: CompileTime[int] = 32, b_reuse: CompileTime[bool] = True,
    srchash: CompileTime[int] = 0, fmt: CompileTime[str] = "q4_1",
    bfp16: CompileTime[bool] = False, wfmt_t2: CompileTime[bool] = False,
    kt: CompileTime[int] = 64, yt: CompileTime[bool] = False, t2_stride: CompileTime[int] = 2176,
    xbfp: CompileTime[bool] = False,
    weight_low: CompileTime[bool] = False,
    dma_batch: CompileTime[int] = 1,
):
    if weight_low and (fmt != "q4_1" or bfp16 or wfmt_t2):
        raise ValueError("weight residual requires the standard q4_1 GEMM")
    m, k_tile = M_TILE, kt
    assert kt in (64, 128) and (kt == 64 or wfmt_t2), "k_tile 128 is the t2 weight path's"
    assert not yt or bfp16, "the token-major C reorder reads the bfp16 mmul's (8 x 8) C blocks"
    assert not xbfp or (bfp16 and wfmt_t2 and kt == 128 and yt), "GQP_XBFP is the t2, k 128, token-major build's"
    assert fmt == "q4_1" or not (bfp16 or wfmt_t2 or xbfp or yt or kt != 64), "the bfp16 / t2 builds read a q4_1-shaped band"
    elem_bytes, elem_k, _, pool_num, pool_den = FORMATS[fmt]
    KPB = elem_k // k_tile               # matmul calls per weight element
    n = tile_n
    n_aie_rows, n_aie_cols = N_AIE_ROWS, N_AIE_COLS

    assert n_weight % (m * n_aie_rows) == 0, "N_WEIGHT must tile into 256-row blocks"
    assert k % elem_k == 0, f"K must be a multiple of {elem_k} (one {fmt} element)"
    assert t % (n * n_aie_cols) == 0, f"T must be a multiple of {n * n_aie_cols}"

    NRB = n_weight // (m * n_aie_rows)   # weight row-block-groups
    NBG = k // elem_k                    # weight elements per row-block (weight DMA granularity)
    NKT = k // k_tile                    # matmul k-tile steps == NBG*KPB
    T_TILES = t // (n * n_aie_cols)      # T-tile iterations per core
    assert NKT == NBG * KPB
    batches = dma_batches(NRB, T_TILES, dma_batch)
    if b_reuse and dma_batch != 1:
        raise ValueError("DMA batching requires the non-reuse activation stream")

    dtype_in = str_to_dtype("bf16")
    dtype_out = str_to_dtype("f32")

    if xbfp:
        r, s, mt = 8, 8, 8                    # gemm_bfp_mm.cc: mac_8x8_8x8T on bfp16ebs8 operands
    else:
        matmul_kernel = kernels.mm(
            dim_m=m, dim_k=k_tile, dim_n=n, input_dtype=dtype_in, output_dtype=dtype_out,
            b_col_maj=False, c_col_maj=False, use_chess=False,
            emulate_bf16_mmul_with_bfp16=bfp16, vectorized=True)
        zero_kernel = matmul_kernel.zero
        r, s, mt = matmul_kernel.mac_dims
        want = (8, 8, 8) if bfp16 else (4, 8, 8)
        assert (r, s, mt) == want, f"unexpected aie2p bf16 mac_dims {(r, s, mt)}, wanted {want}"
    assert m % r == 0 and k_tile % s == 0 and n % mt == 0

    idq = xbfp and os.environ.get("GQP_IDQ") == "1"
    assert not wfmt_t2 or bfp16, "the t2 weight dequant writes the bfp16 mmul's (8 x 8) A blocks"
    band_bytes = 2 * T2_BODY if wfmt_t2 else elem_bytes
    # the two-pass q4_1 dequant's row-major nibble scratch (GQD_TWO_PASS). The t2 path never
    # touches it and needs the L1, so it keeps a token 64 B; q4_1 builds keep theirs as they were.
    # Fused GGUF dequant never touches the two-pass nibble scratch. Its larger
    # weight FIFO needs that space; retain a 64 B placeholder for the entry ABI.
    nib_ty = np.ndarray[(64 if wfmt_t2 or fmt in ("q4_1_f32", "q4_0") else m * k_tile,), np.dtype[np.uint8]]
    # the A operand: bf16, or (GQP_XBFP) 9 B per 8 values of bfp16ebs8
    scratch_ty = (np.ndarray[(m * k_tile * 9 // 8,), np.dtype[np.uint8]] if xbfp
                  else np.ndarray[(m * k_tile,), np.dtype[dtype_in]])
    # bf16 elements go to the matmul as they arrive, so the fifo carries the A operand's own type
    band_ty = scratch_ty if fmt == "bf16" else np.ndarray[(band_bytes,), np.dtype[np.uint8]]
    # 0167 stage 16: GQP_SCALAR_GATHER=1 rebuilds Pass 1 with its original
    # scalar integer gather (gemm_q4_dequant.h's GQD_SCALAR_GATHER branch),
    # for a same-toolchain before/after A-B against the vectorized default.
    _dequant_flags = ["-DGQD_SCALAR_GATHER"] if os.environ.get("GQP_SCALAR_GATHER") == "1" else []
    # Timing-only ablation (0167 stage 16): skip Pass 1 and/or Pass 2's
    # compute to attribute cost. Output is garbage with either set -- never
    # combine with a correctness (compare.py) run.
    if os.environ.get("GQP_NULL_GATHER") == "1":
        _dequant_flags.append("-DGQD_NULL_GATHER")
    if os.environ.get("GQP_NULL_DEQUANT") == "1":
        _dequant_flags.append("-DGQD_NULL_DEQUANT")
    if bfp16:
        _dequant_flags.append("-DGQD_R8")   # the A operand in (8 x 8) blocks, the bfp16 mmul's r
    if wfmt_t2:
        _dequant_flags += ["-DGQD_T2", f"-DGQD_KC={k_tile}"]
    if weight_low:
        _dequant_flags.append("-DGQD_WEIGHT_LOW")
    if xbfp:
        _dequant_flags.append("-DGQD_BFPA")
        # GQP_IDQ=1: integer dequant into mantissa / exponent planes the matmul reads with plain loads
        if idq:
            _dequant_flags.append("-DGQD_IDQ")
    # GQP_NULL_MM=1: timing-only ablation, the matmul call skipped (B still acquired/released)
    null_mm = os.environ.get("GQP_NULL_MM") == "1"
    if fmt in ("q4_1", "q4_1_f32", "q4_0"):
        if fmt == "q4_1_f32":
            _dequant_flags.append("-DGQD_SCALES_F32=1")
        if fmt == "q4_0":
            _dequant_flags.append("-DGQD_Q4_0=1")
        dequant_srcs = ensure_dequant_entries(bfp=xbfp)
        dequant_kernels = [
            ExternalFunction(f"gqd_entry_k{ky}", source_file=str(dequant_srcs[ky]),
                             arg_types=[band_ty, nib_ty, scratch_ty], include_dirs=_include_dirs(),
                             compile_flags=_dequant_flags)
            for ky in range(KPB)
        ]
    else:
        dequant_kernels = []

    # q4_1: 5120 B per 32 x 256 chunk; t2: t2_stride B (the 2176 B body, padded or not)
    assert not wfmt_t2 or (t2_stride >= T2_BODY and t2_stride % 64 == 0), t2_stride
    pool_bytes = n_weight * k // 8192 * t2_stride if wfmt_t2 else n_weight * k * pool_num // pool_den
    # W is addressed in the element's own unit: bytes, or bf16 words for the bf16 format
    w_dtype, w_unit = (dtype_in, 2) if fmt == "bf16" else (np.uint8, 1)
    W_ty = np.ndarray[(pool_bytes // w_unit,), np.dtype[w_dtype]]
    Y_ty = np.ndarray[(n_weight * t,), np.dtype[dtype_out]]
    if xbfp:   # the activation as bfp16 tiles: [K/kt][T/n] tiles of [n/8][kt/8] 72-byte block vectors
        X_ty = np.ndarray[(k * t * 9 // 8,), np.dtype[np.uint8]]
        B_l1_ty = np.ndarray[(k_tile * n * 9 // 8,), np.dtype[np.uint8]]
        B_l2_ty = B_l1_ty
    else:
        X_ty = np.ndarray[(k * t,), np.dtype[dtype_in]]
        B_l1_ty = np.ndarray[(k_tile, n), np.dtype[dtype_in]]
        B_l2_ty = np.ndarray[(k_tile * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    C_out_ty = np.ndarray[(n, m), np.dtype[dtype_out]] if yt else C_l1_ty
    C_acc_ty = np.ndarray[(m * n,), np.dtype[dtype_out]]     # the private tile: mm.cc's flat C type
    ctok = (ExternalFunction("gqp_c_tok_major", source_file=str(HERE / "gemm_c_tok.cc"),
                             arg_types=[C_acc_ty, C_out_ty], include_dirs=_include_dirs()) if yt else None)
    if xbfp:
        # one source, two objects (as mm.cc's MATMUL_ONLY / ZERO_ONLY): one symbol each
        matmul_kernel = ExternalFunction("gqp_mm_bfp", source_file=str(HERE / "gemm_bfp_mm.cc"),
                                         arg_types=[scratch_ty, B_l1_ty, C_acc_ty], include_dirs=_include_dirs(),
                                         compile_flags=[f"-DGQP_KC={k_tile}", "-DGQP_MM_ONLY"]
                                         + (["-DGQP_IDQ"] if idq else []))
        zero_kernel = ExternalFunction("gqp_zero_c", source_file=str(HERE / "gemm_bfp_mm.cc"),
                                       arg_types=[C_acc_ty], include_dirs=_include_dirs(),
                                       compile_flags=[f"-DGQP_KC={k_tile}", "-DGQP_ZERO_ONLY"])

    # ---- WEIGHT (A role): one band-fifo per row, broadcast to all columns ----
    A_l3l2_fifos = [ObjectFifo(band_ty, name=f"A_L3L2_{row}", depth=2) for row in range(n_aie_rows)]
    A_l2l1_fifos = [
        A_l3l2_fifos[row].cons().forward(obj_type=band_ty, name=f"A_L2L1_{row}", depth=2)
        for row in range(n_aie_rows)
    ]

    # ---- ACTIVATION (B role): pre-tiled bf16, b_reuse across row-blocks ----
    b_slice_tiles = T_TILES * NKT
    B_l2_mega_ty = np.ndarray[(b_slice_tiles * k_tile * n,), np.dtype[dtype_in]]
    B_l2l1_fifos = [None] * n_aie_cols
    B_l3l2_fifos = [None] * n_aie_cols
    for col in range(n_aie_cols):
        if b_reuse:
            B_l2l1_fifos[col] = ObjectFifo(
                B_l2_mega_ty, name=f"B_L3L2_{col}", depth=1,
                consumer_obj_type=B_l1_ty, repeat_count=NRB)
            B_l3l2_fifos[col] = B_l2l1_fifos[col]
        else:
            B_l3l2_fifos[col] = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=2)
            B_l2l1_fifos[col] = B_l3l2_fifos[col].cons().forward(
                obj_type=B_l1_ty, name=f"B_L2L1_{col}", depth=2)

    # ---- OUTPUT (C): four rows join per column, exactly as the reference ----
    C_l2l3_fifos = [None] * n_aie_cols
    C_l1l2_fifos = [[None] * n_aie_cols for _ in range(n_aie_rows)]
    for col in range(n_aie_cols):
        # dims_to_stream applies to each joined core's tile on its own (the link verifier bounds
        # it by one input's 2048 elements): the native form de-blocks each tile into [m][n] row
        # order; a yt tile is already [n tokens][m rows], and the shim tap places the four.
        dims = None if yt else [(m // r, r * n), (r, mt), (n // mt, r * mt), (mt, 1)]
        C_l2l3_fifos[col] = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=2, dims_to_stream=dims)
        tmp = C_l2l3_fifos[col].prod().join(
            [m * n * i for i in range(n_aie_rows)],
            obj_types=[C_out_ty] * n_aie_rows,
            names=[f"C_L1L2_{col}_{row}" for row in range(n_aie_rows)],
            depths=[1 if yt else 2] * n_aie_rows,
        )
        for row in range(n_aie_rows):
            C_l1l2_fifos[row][col] = tmp[row]

    def grid(ty, name):
        return [[Buffer(ty, name=f"{name}_{row}_{col}") for col in range(n_aie_cols)] for row in range(n_aie_rows)]

    # per-core L1 the format needs besides the fifos: q4_1 nibble + A scratch, bf16 none
    local_grids = [grid(nib_ty, "nib"), grid(scratch_ty, "ascr")] if fmt != "bf16" else []
    acc_bufs = grid(C_acc_ty, "cacc") if yt else None

    # The band count K/256 was the only thing making each K its own image, and so its own
    # hardware context - the block route pays ~2.5 ms every time it changes one. It arrives
    # here instead, per core, written by the instruction stream. Slot 0 carries T_TILES for
    # symmetry with gemm_pretiled, but core_fn still reads that one at build time.
    # The initial value is ZEROS, not the real bounds: a shape-dependent initializer is baked
    # into the static image and would be exactly the 8 bytes that keep two shapes apart. Same
    # plumbing as npu_offload/gemm_rtp/gemm_pretiled.py's rtp=True path.
    rtp_bufs = [[Buffer(np.ndarray[(2,), np.dtype[np.int32]], name=f"rtp_{row}_{col}",
                        initial_value=np.zeros(2, dtype=np.int32), use_write_rtp=True)
                 for col in range(n_aie_cols)] for row in range(n_aie_rows)]

    # One weight row-block group per pass. The worker body already loops forever (IRON's
    # while_true), and a core cannot see dispatch boundaries -- it blocks on the next
    # element -- so the row-block count is a property of the instruction stream too.
    def core_fn(in_a, in_b, out_c, zero, matmul, *extra):
        n_local = len(local_grids)
        local, my_rtp, rest = extra[:n_local], extra[n_local], extra[n_local + 1:]
        if yt:
            c_acc, c_tok, dequants = rest[0], rest[1], rest[2:]
        else:
            dequants = rest
        for _ in range_(T_TILES):
            if yt:
                elem_out = c_acc
            else:
                elem_out = out_c.acquire(1)
            zero(elem_out)

            def one_band(band):
                for ky in range(KPB):  # compile-time (Python) unroll: distinct entry symbols
                    if fmt in ("q4_1", "q4_1_f32", "q4_0"):
                        dequants[ky](band, local[0], local[1])
                    elem_in_b = in_b.acquire(1)
                    if not null_mm:
                        matmul(band if fmt == "bf16" else local[-1], elem_in_b, elem_out)
                    in_b.release(1)

            # DO NOT reach for a WorkerRuntimeBarrier here to order the rtp read. It is what
            # gemm_pretiled.py's rtp=True path uses and it DEADLOCKS in this design: the
            # runtime releases that barrier once per dispatch, but this body runs once per
            # weight row-block group -- four times for a 1024-row projection -- so from the
            # second group on the core waits on a release that never comes. Verified on
            # hardware: barrier alone hangs (state 8), the rtp buffer alone is fine.
            # attn_block gets away with the same idiom only because its body runs exactly
            # once per dispatch. Two designs have now been written against that assumption.
            #
            # The ordering is free instead: acquire the first band BEFORE reading the count.
            # That acquire cannot complete until the runtime has issued the fill, and it
            # issues the fill after the rtp writes. Checked in the generated MLIR that the
            # AcquireGreaterEqual stays ahead of the memref.load (mlir-aie 1.4.2); if a
            # later toolchain hoists it the build hangs outright rather than going quietly
            # wrong, which is the failure you want.
            band = in_a.acquire(1)
            n_bandgroups = my_rtp[1]
            one_band(band)
            in_a.release(1)
            for _ in range_(n_bandgroups - 1):
                band = in_a.acquire(1)
                one_band(band)
                in_a.release(1)
            if yt:
                elem_c = out_c.acquire(1)
                c_tok(c_acc, elem_c)
            out_c.release(1)

    def _mk(row, col):
        return Worker(
            core_fn,
            [A_l2l1_fifos[row].cons(), B_l2l1_fifos[col].cons(), C_l1l2_fifos[row][col].prod(),
             zero_kernel, matmul_kernel, *[g[row][col] for g in local_grids],
             rtp_bufs[row][col], *([acc_bufs[row][col], ctok] if yt else []), *dequant_kernels],
            stack_size=0x1000,
        )

    workers = Worker.grid(n_aie_rows, n_aie_cols, _mk)

    # Weight taps remain one per (row, row group). Bounded TaskGroups let DMA
    # for the next visit queue before waiting for the current drains. Never
    # submit all visits together: the shim has only 16 BDs per tile. The
    # compiler checks the actual allocation for each selected batch/shape.
    row_k_bytes = NBG * (2 * t2_stride if wfmt_t2 else elem_bytes) // w_unit  # W units for one band_idx across the WHOLE K
    band_idx_stride = n_aie_rows * row_k_bytes

    def a_tap(row: int, rbg: int) -> TensorAccessPattern:
        off = row * row_k_bytes + rbg * band_idx_stride
        if wfmt_t2 and t2_stride != T2_BODY:      # every chunk's 2176 B body, its padding skipped
            return TensorAccessPattern((pool_bytes,), off, [1, 2 * NBG, T2_BODY], [row_k_bytes, t2_stride, 1])
        return TensorAccessPattern((pool_bytes // w_unit,), off, [1, row_k_bytes], [row_k_bytes, 1])

    # ---- activation taps: same "k,n" pre-tiled access pattern as the
    # reference (npu_offload/gemm_rtp/gemm_pretiled.py's B_taps, "pretiled"
    # branch), K/N relabelled to K/T here. Rbg-independent (activation does
    # not depend on which weight row-block is being computed), so ONE tap
    # per column is reused for every (rbg, ntile) refill.
    # The host tiles the activation in k_tile-wide tiles (block_host.cpp tile_x's `tk`: a 128-k
    # build's manifest says x_tile_k 128). Gathering two 64-k tiles per element instead needs a
    # 1024-word inner DMA dimension or a 4-D tap whose outer size (K/128 = 68 at K 17408) is past
    # the shim's 64.
    TE = k_tile * n
    KB, NB = k // k_tile, t // n
    kb_stride, nb_stride = NB * TE, TE  # "k,n" order
    TEB = TE * 9 // 8                   # GQP_XBFP: one tile's bytes (4608 at k 128, n 32)

    def b_tap(col: int, ntile: int) -> TensorAccessPattern:
        if xbfp:   # the same tile order in bytes; the inner run split under the DMA's 1023-word limit
            off = col * TEB + ntile * (n_aie_cols * TEB)
            return TensorAccessPattern((k * t * 9 // 8,), off, [KB, 8, TEB // 8], [NB * TEB, TEB // 8, 1])
        # ONE n-block's worth (NKT k-tiles) -- NOT the column's whole
        # T_TILES-wide compound slice. Column `col`'s ntile-th n-block (its
        # own NBC=T_TILES sequence) is nb = ntile*n_aie_cols + col, matching
        # the "n,k,kt,nt" pre-tiled layout tile_b() wrote. A first attempt
        # filled the WHOLE compound (all T_TILES ntiles) on every (rbg,ntile)
        # refill -- silently overfeeding the B fifo by a factor of T_TILES
        # per refill with no compile-time or run-time error, caught only by
        # the T_TILES>1 correctness gate going from PASS (T=256) to FAIL with
        # a negative per-token cosine (T=512/1024) -- see the task report.
        off = col * nb_stride + ntile * (n_aie_cols * nb_stride)
        return TensorAccessPattern((k * t,), off, [KB, k_tile, n], [kb_stride, n, 1])

    # ---- C drain taps: one per (row-block-group, T-tile, column) output
    # block -- plain row-major [n_weight, t], block shape (m*n_aie_rows, n).
    def c_tap(rbg: int, ntile: int, col: int) -> TensorAccessPattern:
        if yt:   # y [T, N]: core q's [n tokens][m rows] tile at rows (this column's tokens), cols + q * m
            off = (ntile * (n * n_aie_cols) + col * n) * n_weight + rbg * m * n_aie_rows
            return TensorAccessPattern((n_weight * t,), off, [n_aie_rows, n, m], [m, n_weight, 1])
        off = (rbg * m * n_aie_rows) * t + ntile * (n * n_aie_cols) + col * n
        return TensorAccessPattern((n_weight * t,), off, [m * n_aie_rows, n], [t, 1])

    A_prods = [f.prod() for f in A_l3l2_fifos]
    B_prods = [f.prod() for f in B_l3l2_fifos]
    C_conss = [f.cons() for f in C_l2l3_fifos]

    def sequence(a_W, a_X, c_Y, A_prod_hs, B_prod_hs, C_cons_hs):
        # A use_write_rtp Buffer emits its write inline when assigned inside the sequence
        # body; the barrier orders that write before the core reads it.
        for row in range(n_aie_rows):
            for col in range(n_aie_cols):
                rtp_bufs[row][col][0] = T_TILES
                rtp_bufs[row][col][1] = NBG
        for batch in batches:
            tg = TaskGroup()
            for rbg, ntile in batch:
                for row in range(n_aie_rows):
                    A_prod_hs[row].fill(a_W, tap=a_tap(row, rbg), group=tg)
                for col in range(n_aie_cols):
                    B_prod_hs[col].fill(a_X, tap=b_tap(col, ntile), group=tg)
                for col in range(n_aie_cols):
                    C_cons_hs[col].drain(c_Y, tap=c_tap(rbg, ntile, col), wait=True, group=tg)
            tg.finish()

    rt = Runtime(sequence, [W_ty, X_ty, Y_ty, A_prods, B_prods, C_conss])
    program = Program(iron.get_current_device(), rt, workers=[w for row in workers for w in row])
    return program.resolve_program()


DESIGN = gemm_q4_prefill
SPECIALIZE = {
    "n_weight": N_WEIGHT, "k": K, "t": T, "tile_n": TILE_N,
    "b_reuse": recommend_b_reuse(K, T, TILE_N), "fmt": FMT, "bfp16": BFP16, "wfmt_t2": WFMT == "t2", "kt": KT, "yt": YT,
    "t2_stride": T2_STRIDE, "xbfp": XBFP,
}

_weight_low = os.environ.get("GQP_WEIGHT_LOW", "0")
if _weight_low not in ("0", "1"):
    raise ValueError("GQP_WEIGHT_LOW must be 0 or 1")
if _weight_low == "1":
    if FMT != "q4_1":
        raise ValueError("GQP_WEIGHT_LOW requires q4_1")
    SPECIALIZE["weight_low"] = True

_dma_batch = int(os.environ.get("GQP_DMA_BATCH", "1"))
dma_batches(N_WEIGHT // (M_TILE * N_AIE_ROWS), T // (TILE_N * N_AIE_COLS), _dma_batch)
if _dma_batch != 1:
    SPECIALIZE["dma_batch"] = _dma_batch

if __name__ == "__main__":
    b = mem_tile_budget_bytes(K, T, TILE_N)
    print(f"N_WEIGHT={N_WEIGHT} K={K} T={T} tile_n={TILE_N} "
          f"b_reuse={SPECIALIZE['b_reuse']} mem_tile_budget: B={b['b_bytes']} B "
          f"C={b['c_bytes']} B total={b['total']} B (of ~512 KB/col)")
