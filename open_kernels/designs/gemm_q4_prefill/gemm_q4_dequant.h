#pragma once
//===- gemm_q4_dequant.h ------------------------------------*- C++ -*-===//
//
// task 0167 stage 14: dequantize ONE 64-wide K-slice of a 64-row q4_1 pool
// BAND (see ../../q4_1_pack.py / ../gemv_q4/gemv_q4.h for the byte layout --
// identical convention, reused verbatim here, not reproduced from memory) into
// a bf16 [64,64] scratch tile laid out in the EXACT block order aie2p's
// matmul_vectorized_2x2_mmul (mlir-aie aie_kernels/aie2p/mm.cc) reads its A
// operand in: contiguous (r=4)x(s=8) blocks, block_index = row_block*colA +
// col_block, colA = k_tile/s = 8. Confirmed by reading mm.cc directly:
//   pA1 = pA + (z*colA)*MMUL::size_A;               // z = row-block index
//   for (i = 0; i < colA; ++i) { A0 = load_v<size_A>(pA1); pA1 += size_A; }
// i.e. A is a flat run of (dim_m/r * dim_k/s) contiguous r*s=32-element
// blocks, block order row-block-major then col-block, each block itself
// row-major (r rows of s elements) -- exactly what
// NpuEmbeddings/experiments/m5-pretiled-gemm/gemm_pretiled.py's own A-side
// dims_to_stream = [(m//r, r*k), (k//s, s), (r, k), (s, 1)] produces for the
// RAW (non-quantised) A operand via DMA. Here there is no DMA reorder
// available (the source bytes are opaque q4 pool chunks, not a plain [m,k]
// float array) so the SAME permutation is produced by the kernel itself, in
// two passes:
//
//   Pass 1 (gqd_gather_nibbles): pure INTEGER scalar gather of raw nibble
//   VALUES (0..15) into a plain ROW-MAJOR uint8[64,64] scratch. Index math +
//   one byte load + mask/shift + one byte store per element -- no bf16/float
//   anywhere, so this does NOT hit CLAUDE.md trap 5 (scalar float lowers to a
//   1617x-slower __mulsf3 call); integer scalar ops are ordinary instructions.
//
//   Pass 2 (gqd_dequant_block): dequantise (nib*d+m, vectorised bf16
//   arithmetic, 8 lanes at a time) AND perform the block reorder in the SAME
//   pass, using only 8-wide CONTIGUOUS vector loads/stores -- the reorder is
//   expressed entirely through the destination-offset formula
//   (block_index*32 + li*8), never through a vector shuffle/permute. This is
//   the deliberate simplification named in the task brief ("correctness
//   matters far more than peak efficiency here"): it trades some throughput
//   for a permutation that is auditable by inspection rather than by getting
//   an aie::shuffle bit pattern right blind.
//
// Byte layout (q4_1_pack.py / gemv_q4.h, unchanged):
//   one CHUNK = 5120 B = 32 rows x 256 K:
//     d[256] bf16 at [0:512]     index kb*32+rl   (kb=k//32, rl=row-in-chunk)
//     m[256] bf16 at [512:1024]  same index
//     nib[4096] B at [1024:5120] nibble p=(rl/16)*4096+k*16+(rl%16)
//                                p even -> low nibble, odd -> high nibble
//   one BAND (RS=2 standard layout) = 2 chunks stacked: chunk 0 = rows 0..31,
//   chunk 1 = rows 32..63, i.e. band bytes = tile[0:5120] | tile[5120:10240] --
//   and these two chunks are ADJACENT in the pool byte stream for a fixed
//   (row-block, k-group) by construction of pack_q4_1_pool's chunk order
//   (verified against chunk_geometry in q4_1_pack.py: for RS=2, chunk c =
//   band*per_band + ci, and the two RS=2 chunks of one k-group are
//   consecutive chunk indices), so ONE 10240 B contiguous DMA read is exactly
//   one band-k-group -- no host-side repacking needed beyond the existing
//   pack_q4_1_pool(rs=2) pool bytes.
//
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <stdint.h>

#ifndef GQD_SCALES_F32
#define GQD_SCALES_F32 0
#endif
#if GQD_SCALES_F32 && defined(GQD_TWO_PASS)
#error "the GGUF f32-scale format supports the fused dequant path only"
#endif
// GQD_Q4_0=1: Q4_0-native chunks (4608 B: the bf16 d plane at [0:512), the codes at
// [512:4608)); the min is -8 d, formed on the core, which is exact in bf16 and so the value a
// q4_1-law chunk of the same tensor stores (gemv_q4.h GEMV_Q4_0_NATIVE).
#ifndef GQD_Q4_0
#define GQD_Q4_0 0
#endif
#if GQD_Q4_0 && (GQD_SCALES_F32 || defined(GQD_TWO_PASS))
#error "the Q4_0-native format is bf16-scale and supports the fused dequant path only"
#endif

#if defined(GQD_TWO_PASS) && defined(GQD_R8)
#error "GQD_TWO_PASS writes the (4 x 8) A-block layout only; the bfp16 mmul (GQD_R8) needs the fused pass"
#endif

static constexpr unsigned GQD_M = 64;    // rows per band = m (one AIE row's m-tile)
static constexpr unsigned GQD_K64 = 64;  // one matmul k-tile (= s * colA)
static constexpr unsigned GQD_R = 4;     // mac_dims r (aie2p bf16, non-emulated: (4,8,8))
static constexpr unsigned GQD_S = 8;     // mac_dims s
static constexpr unsigned GQD_COLA = GQD_K64 / GQD_S;  // 8 col-blocks per k64-tile
#if GQD_SCALES_F32
static constexpr unsigned GQD_CHUNK_BYTES = 6144;
static constexpr unsigned GQD_META_BYTES = 2048;
static constexpr unsigned GQD_M_OFF = 1024;
using gqd_scale_t = float;
#elif GQD_Q4_0
static constexpr unsigned GQD_CHUNK_BYTES = 4608;
static constexpr unsigned GQD_META_BYTES = 512;
static constexpr unsigned GQD_M_OFF = 0;        // no min plane: m = -8 d
using gqd_scale_t = bfloat16;
#else
static constexpr unsigned GQD_CHUNK_BYTES = 5120;
static constexpr unsigned GQD_META_BYTES = 1024;
static constexpr unsigned GQD_M_OFF = 512;
using gqd_scale_t = bfloat16;
#endif
static constexpr unsigned GQD_D_OFF = 0;
static constexpr unsigned GQD_BAND_BYTES = 2 * GQD_CHUNK_BYTES;  // 10240

// Pass 1: gather nibble VALUES for k-slice `ky` (0..3, each 64 of the band's
// 256 K) into row-major nib_scr[64*64] uint8.
//
// 0167 stage 16, lever 1: this was originally a pure-integer SCALAR gather
// (one byte load + mask/shift + one byte store per element, ~4096 iterations
// per ky call) and measured as the dominant cost of the whole design
// (TFLOPS/ms-per-token flat across T, the signature of a fixed-per-element
// bottleneck -- see 0167 Stage 14/15). Replaced with the SAME masking
// technique ../gemv_q4/gemv_q4.h's `gemv_q4_tile` already uses on this exact
// q4_1 pool byte layout (read there before writing a third form of this
// unpack, per the task brief): raw nibble bytes are packed
// [k_local][row_pair] with row_pair FASTEST (see the file banner's byte
// layout note -- p(r,k) = k*16+r16, so 16 consecutive nibbles = 16 rows at
// one k), so a 64-byte contiguous load covers an 8x8 block of (k_local,
// row_pair). Mask 0x0F/0xF0 in two vector ops (no shift -- exactly
// gemv_q4.h's `e`/`o` split; the high-nibble mask leaves the value as
// nib*16, uncorrected, and Pass 2 divides it back out via `to_float`'s shift
// argument, the SAME "mask + to_float shift" idiom gemv_q4.h's own header
// banner cites as the fix for "aie::downshift on uint8 is an error").
//
// The masked 8x8 block is [k_local][row_pair]-major (row_pair fastest); we
// need [row_pair][k_local]-major (one row's 8 K values contiguous) to store
// it as one vector per row. `aie::transpose(v, 8, 8)` (aie_api's general
// reshape-group transpose, used internally by aie2p's own bf16/fp32 mmul
// operand prep in mmul_bf16_bf16.hpp/mmul_fp32_fp32.hpp -- not a bespoke
// trick) does exactly that reorder in ONE hardware shuffle instruction for
// an 8-bit, 64-element vector at compile-time-constant row=8
// (detail/aie2/transpose.hpp's `transpose_bits_impl<8,T,64>` skips its
// emulated second shuffle when `row` is a compile-time constant not equal to
// 2 or Elems/2) -- so each 8x8 block costs 1 load + 2 masks + 2 transposes,
// then 16 stores of the resulting 8-wide per-row slices (8 even rows via
// `et.extract<8>(rp)`, 8 odd rows via `ot.extract<8>(rp)`). No shuffle or
// permute was needed for the (r,s) BLOCK reorder Pass 2 already does by
// destination-offset formula -- this transpose is a separate, smaller
// reorder (K vs. row-pair inside one raw byte octet) that the raw pool byte
// layout forces regardless of the mm.cc A-operand block order.
//
// GQD_SCALAR_GATHER reverts to the original scalar loop, kept for ablation
// (0167 stage 16 methodology: one lever at a time, before/after measured).
#ifdef GQD_SCALAR_GATHER
__attribute__((noinline)) inline void gqd_gather_nibbles(
    const uint8_t *__restrict band, unsigned ky, uint8_t *__restrict nib_scr) {
#pragma clang loop unroll(disable)
  for (unsigned row = 0; row < GQD_M; ++row) {
    const unsigned part = row / 32;   // which stacked chunk (0/1)
    const unsigned rl = row % 32;     // row within that chunk
    const uint8_t *__restrict chunk = band + part * GQD_CHUNK_BYTES + GQD_META_BYTES;
    const unsigned half = rl / 16;    // nib0 (0) / nib1 (1)
    const unsigned r16 = rl % 16;
    const uint8_t *__restrict nibp = chunk + half * 2048;
#pragma clang loop unroll(disable)
    for (unsigned kl = 0; kl < GQD_K64; ++kl) {
      const unsigned k_abs = ky * GQD_K64 + kl;  // 0..255 within the chunk
      const unsigned p = k_abs * 16 + r16;        // nibble index (half already folded into nibp)
      const uint8_t byte = nibp[p >> 1];
      const uint8_t val = (p & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0F);
      nib_scr[row * GQD_K64 + kl] = val;
    }
  }
}
#else
__attribute__((noinline)) inline void gqd_gather_nibbles(
    const uint8_t *__restrict band, unsigned ky, uint8_t *__restrict nib_scr) {
  // band-relative byte offset of nib0 (rows 0..15 of a chunk); nib1 is +2048.
  //
  // Sub-block width is 16 K (not 8): `aie::vector<uint8_t,8>` does not
  // compile (Stage 14 problem 1 -- aie2p's uint8 vector_storage is only
  // defined at {16,32,64,128+}), so `et.extract<8>(rp)` below is the SAME
  // illegal-width instantiation, just reached via `aie::transpose` instead
  // of the old scalar loop. Loading 128 raw bytes (16 k_local x 8 row_pair)
  // and transposing as a 16x8 matrix gives 16-wide per-row slices instead
  // (a legal uint8 width), which also halves the sub-loop trip count and the
  // store count versus an 8-wide attempt, for the same total bytes moved.
#pragma clang loop unroll(disable)
  for (unsigned part = 0; part < 2; ++part) {
    const uint8_t *__restrict chunk = band + part * GQD_CHUNK_BYTES + GQD_META_BYTES;
#pragma clang loop unroll(disable)
    for (unsigned half = 0; half < 2; ++half) {
      const uint8_t *__restrict nibp = chunk + half * 2048;
#pragma clang loop unroll(disable)
      for (unsigned sub = 0; sub < GQD_K64 / 16; ++sub) {
        // 128 contiguous bytes = 16 k_local x 8 row_pair (row_pair fastest).
        const unsigned k_byte_off = ky * (GQD_K64 * 8) + sub * 128;
        const aie::vector<uint8_t, 128> q = aie::load_v<128>(nibp + k_byte_off);
        const aie::vector<uint8_t, 128> e = aie::bit_and((uint8_t)0x0F, q);  // rows 2*rp    (true value)
        const aie::vector<uint8_t, 128> o = aie::bit_and((uint8_t)0xF0, q);  // rows 2*rp+1  (value*16)
        const aie::vector<uint8_t, 128> et = aie::transpose(e, 16, 8);  // -> [row_pair][k_local], 16-wide groups
        const aie::vector<uint8_t, 128> ot = aie::transpose(o, 16, 8);
        // 0167 stage 16, lever 4: `rp` is a small (8) fixed trip count, but
        // its use as `et.extract<16>(rp)`'s runtime index compiled to an
        // indirect-jump dispatch (a `.LJTI2_0` jump table selecting among 8
        // shuffle variants -- confirmed in the .o disassembly, `mov dj5;
        // lda p5,[p2,dj5]; j p5`), i.e. exactly skill lever #4's "branch
        // inside the inner loop" -- unroll(full) makes every `rp` a compile-
        // time literal so `extract<16>` folds to one fixed shuffle per
        // instance and the jump table disappears (verified in the .o below).
#pragma clang loop unroll(full)
        for (unsigned rp = 0; rp < 8; ++rp) {
          const unsigned row_e = part * 32 + half * 16 + 2 * rp;
          aie::store_v(nib_scr + row_e * GQD_K64 + sub * 16, et.template extract<16>(rp));
          aie::store_v(nib_scr + (row_e + 1) * GQD_K64 + sub * 16, ot.template extract<16>(rp));
        }
      }
    }
  }
}
#endif

// Pass 2: dequantise + block-reorder into scratch_out (bf16, GQD_M*GQD_K64
// elements, in the (r,s)-blocked order mm.cc's A operand expects).
//
// aie2p's minimum native vector width is 16 for uint8 and 8 for bf16
// (aie_api/detail/aie2/vector_native_types.hpp) -- an 8-wide uint8 vector
// does not compile at all (confirmed the hard way: "implicit instantiation
// of undefined template vector_storage<unsigned char,8>"). So nibbles are
// loaded/converted GQD_W=16 at a time (two adjacent jb col-blocks' worth --
// legal since kb_local, hence d/m, is constant across 16 K: 16 divides the
// 32-wide d/m block), then the resulting 16-wide bf16 vector is split into
// two 8-wide halves via .extract<8>() for the two (non-contiguous)
// destination blocks -- bf16 8-wide IS a native width, so this extract/store
// is a real vector op, not a scalar one.
static constexpr unsigned GQD_W = 16;  // load/convert granularity (2 jb-groups)
__attribute__((noinline)) inline void gqd_dequant_block(
    const uint8_t *__restrict band, unsigned ky, const uint8_t *__restrict nib_scr,
    bfloat16 *__restrict scratch_out) {
#pragma clang loop unroll(disable)
  for (unsigned ib = 0; ib < GQD_M / GQD_R; ++ib) {  // 16 row-blocks
    // 0167 stage 16, lever 4: TRIED unroll(full) here too (jp is a small,
    // fixed 4-iteration loop) and REVERTED -- measured flat-to-worse
    // (2.446-2.492ms vs 2.414-2.437ms median warm at qkv/T=256, i.e. inside
    // noise at best), unlike the `rp` loop above. Unsurprising in hindsight:
    // jp's body has no runtime-indexed extract to fold to a compile-time
    // literal (jb0/kb_local are only address arithmetic, already cheap), so
    // there was no branch/dispatch to remove -- unroll(full) here only grew
    // code size. Left disabled; see the task report for the measurement.
#pragma clang loop unroll(disable)
    for (unsigned jp = 0; jp < GQD_COLA / 2; ++jp) {  // 4 pairs of col-blocks (16 K each)
      const unsigned jb0 = jp * 2;
      const unsigned block0 = ib * GQD_COLA + jb0;
      const unsigned block1 = block0 + 1;
      bfloat16 *__restrict dest0 = scratch_out + block0 * (GQD_R * GQD_S);
      bfloat16 *__restrict dest1 = scratch_out + block1 * (GQD_R * GQD_S);
      // kb_local: constant across this 16-wide K run (16 divides the 32-wide
      // d/m block).
      const unsigned kb_local = (ky * GQD_K64 + jb0 * GQD_S) / 32;
#pragma clang loop unroll(full)
      for (unsigned li = 0; li < GQD_R; ++li) {
        const unsigned row = ib * GQD_R + li;
        const unsigned part = row / 32;
        const unsigned rl = row % 32;
        const uint8_t *__restrict chunk = band + part * GQD_CHUNK_BYTES;
        const bfloat16 d_val = *(const bfloat16 *)(chunk + GQD_D_OFF + (kb_local * 32 + rl) * 2);
        const bfloat16 m_val = *(const bfloat16 *)(chunk + GQD_M_OFF + (kb_local * 32 + rl) * 2);

        const aie::vector<uint8_t, GQD_W> nibv =
            aie::load_v<GQD_W>(nib_scr + row * GQD_K64 + jb0 * GQD_S);
        // Gen2 (aie2p) to_float accepts uint8 input directly (values 0..15
        // are exact in bf16, shift=0).
#ifdef GQD_SCALAR_GATHER
        const aie::vector<bfloat16, GQD_W> nibbf = aie::to_float<bfloat16>(nibv, 0);
#else
        // The vectorized gqd_gather_nibbles (default) stores ODD rows as
        // nib*16 (the raw 0xF0-masked byte value, never shifted -- see its
        // own comment) rather than true 0..15 -- `to_float`'s shift argument
        // divides it back out here, the SAME "mask + to_float shift" fix
        // ../gemv_q4/gemv_q4.h's header banner names for this exact
        // aie::downshift-on-uint8 limitation (there folded into a `dsc` bf16
        // multiply instead; either form is equivalent). `row = ib*GQD_R+li`
        // and `ib*GQD_R` is always even (GQD_R=4), so row's parity equals
        // li's -- a compile-time constant under this loop's `unroll(full)`,
        // so the shift folds to a compile-time 0 or 4 per unrolled instance
        // with no runtime branch.
        const aie::vector<bfloat16, GQD_W> nibbf =
            aie::to_float<bfloat16>(nibv, (li & 1) ? 4 : 0);
#endif

        const aie::vector<bfloat16, GQD_W> dscale = aie::broadcast<bfloat16, GQD_W>(d_val);
        const aie::vector<bfloat16, GQD_W> mscale = aie::broadcast<bfloat16, GQD_W>(m_val);
        const aie::vector<bfloat16, GQD_W> prod =
            aie::mul(nibbf, dscale).template to_vector<bfloat16>();
        const aie::vector<bfloat16, GQD_W> val = aie::add(prod, mscale);

        aie::store_v(dest0 + li * GQD_S, val.template extract<GQD_S>(0));
        aie::store_v(dest1 + li * GQD_S, val.template extract<GQD_S>(1));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// One fused pass, in the pool's own orientation (0167 stage 17 / prefill-parity C).
//
// The two passes above walk the band twice: a gather that transposes raw nibble
// bytes into a row-major uint8 scratch, and a dequant that reads that scratch 16
// elements at a time, with the row's d and m arriving as SCALAR loads and
// broadcasts because in row-major order the scale is constant along the vector.
// Ablated on hardware (n8192 k2048 T256, the numbers are in the spec): the gather
// costs 0.50 ms and the dequant 1.87 of a 5.98 ms dispatch -- 39 % of the GEMM
// spent turning q4_1 into bf16.
//
// It is cheaper in the orientation the pool is already in. A 64-byte contiguous
// read of the nibble area is 8 k x 8 row-pairs (byte = k * 8 + rp, the low nibble
// row 2rp and the high row 2rp+1), and in THAT orientation the 8 rows' scales are
// eight strided entries of one 16-wide load -- a vector, not eight scalars. That
// is exactly the shape designs/moe_batch/moe_batch.h works in, and `gqd_scale`
// below is its `mb_scale` (read that file before writing a third form of this).
//
// So: mask, convert, scale and add in 64-lane vectors with no scalar work at all,
// then `aie::transpose` the RESULT into row order and `interleave_zip` the even
// and odd rows back together -- which lands four whole (4 rows x 8 k) A-operand
// blocks, 32 contiguous bf16 each, for four stores instead of sixteen. The
// uint8 scratch disappears with the gather pass, and so does its 4 KB of L1.
//
// The scale is applied as one `mac` seeded with m rather than Pass 2's multiply-
// round-add, so n * d + m rounds to bf16 ONCE instead of twice. That is both
// faster (4.501 -> 4.474 ms) and closer to the reference: rel_fro on the n8192
// k2048 T256 fixture goes 2.202e-3 -> 1.684e-3, maxrel 2.205e-3 -> 1.769e-3.
//
// Measured on that fixture, minima of three runs of the whole dispatch:
//
//   two passes (gather + dequant), as shipped     5.977 ms
//   this                                          4.474      -25.1 %
//   neither pass's compute (GQD_NULL_*)           3.621      the matmul and the streams
//
// so the q4_1 -> bf16 cost went 2.356 -> 0.853 ms, 2.8x. GQD_TWO_PASS builds the
// old path for an A-B.
// ---------------------------------------------------------------------------

// One parity's row scales from the 16 of a (32-k block, 16-row) group, laid out to
// match a [8 k][8 row-pair] nibble load: lane k * 8 + rp is row 2rp's scale (2rp + 1
// for ODD). D16 folds the odd rows' x16 -- their nibbles arrive from the 0xF0 mask
// unshifted -- into the scale. Verbatim from designs/moe_batch/moe_batch.h's
// mb_scale; the two designs read the same pool bytes the same way.
#if !GQD_SCALES_F32
template <bool ODD, bool D16>
static inline aie::vector<bfloat16, 64> gqd_scale(const gqd_scale_t *__restrict p, unsigned kb) {
  const aie::vector<bfloat16, 16> v16 = aie::load_v<16>(p + kb * 32);
  const aie::vector<bfloat16, 32> v32 = aie::concat(v16, v16);
  aie::vector<bfloat16, 16> h = ODD ? aie::filter_odd(v32, 1) : aie::filter_even(v32, 1);
  if constexpr (ODD && D16) h = aie::mul(h, (bfloat16)0.0625f).to_vector<bfloat16>();
  const aie::vector<bfloat16, 32> h32 = aie::concat(h, h);
  return aie::concat(h32, h32);
}
#endif

#if GQD_SCALES_F32
// The f32 planes widen the source Q4_1 fp16 metadata losslessly. Seed the
// accumulator with the original offset, and split each scale into two BF16
// terms so cancellation in q*d+m happens before operand rounding.
// Keep the live accumulators at 16 lanes to fit the producer registers.
template <bool Odd>
__attribute__((noinline)) static aie::vector<bfloat16, 64> gqd_full_dequant(
    const float *dp, const float *mp, unsigned kb,
    const aie::vector<bfloat16, 64> &nibbles) {
  const auto dv = aie::load_v<16>(dp + kb * 32);
  const auto mv = aie::load_v<16>(mp + kb * 32);
  const auto dd = aie::concat(dv, dv);
  const auto mm = aie::concat(mv, mv);
  const auto scale = Odd ? aie::filter_odd(dd, 1) : aie::filter_even(dd, 1);
  const auto offset = Odd ? aie::filter_odd(mm, 1) : aie::filter_even(mm, 1);
  aie::accum<accfloat, 16> scale_acc;
  scale_acc.from_vector(scale);
  const auto high = scale_acc.to_vector<bfloat16>();
  aie::accum<accfloat, 16> high_acc;
  high_acc.from_vector(high);
  const auto residual = aie::sub(scale, high_acc.to_vector<float>());
  aie::accum<accfloat, 16> low_acc;
  low_acc.from_vector(residual);
  const auto low = low_acc.to_vector<bfloat16>();
  const auto eval = [&](const aie::vector<bfloat16, 16> &values) {
    aie::accum<accfloat, 16> result;
    result.from_vector(offset);
    result = aie::mac(result, values, low);
    result = aie::mac(result, values, high);
    return result.to_vector<bfloat16>();
  };
  return aie::concat(aie::concat(eval(nibbles.template extract<16>(0)),
                                 eval(nibbles.template extract<16>(1))),
                     aie::concat(eval(nibbles.template extract<16>(2)),
                                 eval(nibbles.template extract<16>(3))));
}
#endif

// k-slice `ky` (0..3) of `band` -> `scratch`, the bf16 A operand mm.cc reads:
// contiguous (GQD_R=4 rows x GQD_S=8 k) blocks, block index = row_block * 8 + col_block.
__attribute__((noinline)) inline void gqd_fused_ky(const uint8_t *__restrict band, unsigned ky,
                                                   bfloat16 *__restrict scratch) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  AIE_LOOP_RANGE(2, 2)
  for (unsigned part = 0; part < 2; ++part) {          // the band's two stacked chunks
    const uint8_t *__restrict chunk = band + part * GQD_CHUNK_BYTES;
    AIE_LOOP_RANGE(2, 2)
    for (unsigned half = 0; half < 2; ++half) {        // the chunk's two 16-row nibble halves
      const gqd_scale_t *__restrict dp = reinterpret_cast<const gqd_scale_t *>(chunk + GQD_D_OFF) + half * 16;
      const gqd_scale_t *__restrict mp = reinterpret_cast<const gqd_scale_t *>(chunk + GQD_M_OFF) + half * 16;
      const uint8_t *__restrict nibp = chunk + GQD_META_BYTES + half * 2048;
      const unsigned ib0 = part * 8 + half * 4;        // first 4-row block these 16 rows fill
      // The four scale vectors are built inside this loop although d and m only change
      // every 32 k: hoisting them into a kb loop around it was MEASURED slightly slower
      // (4.589 against 4.501 ms), because the compiler already eliminates the repeats and
      // the narrower unrolled window costs more than the hoist saves.
      AIE_LOOP_UNROLL_FULL
      for (unsigned sub = 0; sub < GQD_COLA; ++sub) {  // 8 k at a time = one A-operand column block
        const unsigned k0 = ky * GQD_K64 + sub * GQD_S;
        const unsigned kb = k0 / 32;                   // d / m are constant over a 32-k block
#if GQD_SCALES_F32
        const auto q = aie::load_v<64>(nibp + k0 * 8);
        const auto ne = aie::to_float<bfloat16>(aie::bit_and((uint8_t)0x0F, q), 0);
        const auto no = aie::to_float<bfloat16>(aie::bit_and((uint8_t)0xF0, q), 4);
        const auto we = gqd_full_dequant<false>(dp, mp, kb, ne);
        const auto wo = gqd_full_dequant<true>(dp, mp, kb, no);
#else
        const aie::vector<bfloat16, 64> d_e = gqd_scale<false, false>(dp, kb);
        const aie::vector<bfloat16, 64> d_o = gqd_scale<true, true>(dp, kb);
#if GQD_Q4_0
        (void)mp;
        const aie::vector<bfloat16, 64> m_e = aie::mul(d_e, (bfloat16)-8.0f).template to_vector<bfloat16>();   // exact
        const aie::vector<bfloat16, 64> m_o =
            aie::mul(gqd_scale<true, false>(dp, kb), (bfloat16)-8.0f).template to_vector<bfloat16>();
#else
        const aie::vector<bfloat16, 64> m_e = gqd_scale<false, false>(mp, kb);
        const aie::vector<bfloat16, 64> m_o = gqd_scale<true, false>(mp, kb);
#endif
        // 64 contiguous bytes = 8 k x 8 row-pairs, lane (k - k0) * 8 + rp
        const aie::vector<uint8_t, 64> q = aie::load_v<64>(nibp + k0 * 8);
        const aie::vector<bfloat16, 64> ne = aie::to_float<bfloat16>(aie::bit_and((uint8_t)0x0F, q), 0);
        const aie::vector<bfloat16, 64> no = aie::to_float<bfloat16>(aie::bit_and((uint8_t)0xF0, q), 0);
        aie::accum<accfloat, 64> se, so;
        se.from_vector(m_e);
        so.from_vector(m_o);
        se = aie::mac(se, ne, d_e);
        so = aie::mac(so, no, d_o);
#if defined(GQD_WEIGHT_LOW)
        // BF16 residual of the FP32 dequantization, paired with the normal pass.
        const auto he = se.to_vector<bfloat16>();
        const auto ho = so.to_vector<bfloat16>();
        aie::accum<accfloat, 64> he32, ho32, re, ro;
        he32.from_vector(he);
        ho32.from_vector(ho);
        re.from_vector(aie::sub(se.to_vector<float>(), he32.to_vector<float>()));
        ro.from_vector(aie::sub(so.to_vector<float>(), ho32.to_vector<float>()));
        const aie::vector<bfloat16, 64> we = re.to_vector<bfloat16>();
        const aie::vector<bfloat16, 64> wo = ro.to_vector<bfloat16>();
#else
        const aie::vector<bfloat16, 64> we = se.to_vector<bfloat16>();
        const aie::vector<bfloat16, 64> wo = so.to_vector<bfloat16>();
#endif
#endif
        // [k][row-pair] -> [row-pair][k], then zip the even and odd rows back into
        // natural row order: 8-element groups te0, to0, te1, to1, ... = rows 0, 1, 2, 3, ...
        const aie::vector<bfloat16, 64> te = aie::transpose(we, GQD_S, GQD_S);
        const aie::vector<bfloat16, 64> to = aie::transpose(wo, GQD_S, GQD_S);
        const auto z = aie::interleave_zip(te, to, GQD_S);
#ifdef GQD_R8
        // The bfp16 mmul's A operand is (8 rows x 8 k) blocks (mac_dims r = 8): z.first is
        // rows 0..7 of these 16 and z.second rows 8..15, each already one row-major block.
        bfloat16 *__restrict dst = scratch + sub * (8 * GQD_S);
        const unsigned ib8 = ib0 / 2;
        aie::store_v(dst + (ib8 + 0) * GQD_COLA * (8 * GQD_S), z.first);
        aie::store_v(dst + (ib8 + 1) * GQD_COLA * (8 * GQD_S), z.second);
#else
        bfloat16 *__restrict dst = scratch + sub * (GQD_R * GQD_S);
        aie::store_v(dst + (ib0 + 0) * GQD_COLA * (GQD_R * GQD_S), z.first.template extract<32>(0));
        aie::store_v(dst + (ib0 + 1) * GQD_COLA * (GQD_R * GQD_S), z.first.template extract<32>(1));
        aie::store_v(dst + (ib0 + 2) * GQD_COLA * (GQD_R * GQD_S), z.second.template extract<32>(0));
        aie::store_v(dst + (ib0 + 3) * GQD_COLA * (GQD_R * GQD_S), z.second.template extract<32>(1));
#endif
      }
    }
  }
}

#ifdef GQD_T2
#ifndef GQD_R8
#error "the t2 dequant writes the bfp16 mmul's (8 x 8) A blocks; build it with GQD_R8"
#endif
// ---------------------------------------------------------------------------
// The band as two OPEN-QUANT-T2 chunk bodies (OPEN-GEMM-T2), 2176 B each, rows 0..31 then
// 32..63: [s: 2 x 32 bf16, group g = k / 128, row r | 2048 B of codes]. Code byte
// 128 + k8 * 64 + kk * 8 + p holds rows 8j + p in bits 2j, at k = 8 k8 + kk; the weight is
// (code - 1) * s.
//
// A 64-byte group is [8 k][8 p]. One 8-bit transpose makes it [8 p][8 k], and then field j of
// every byte is already one whole (8 rows x 8 k) A block, rows 8j..8j+7 -- so the four masks of
// one load give four A blocks, with no float shuffles at all (the q4_1 pass above transposes
// and zips every result). The scale is per row and constant over a 128-k group, so each row
// block's 64-lane scale vector (its eight rows' s, each over its eight k lanes) is built once
// per chunk per call. (code - 1) * s is exact in bf16 for code in 0..2.
// ---------------------------------------------------------------------------
static constexpr unsigned GQD_T2_BODY = 2176;
#ifndef GQD_KC
#define GQD_KC 64          // k per matmul call (the design's GQP_KT): 64 or 128
#endif
static constexpr unsigned GQD_T2_COLA = GQD_KC / GQD_S;   // A-operand column blocks per call

// [s0 x8, s1 x8, ..., s7 x8] for the four 8-row blocks of a chunk's 32 row scales
static inline void gqd_t2_scales(const bfloat16 *__restrict sp, aie::vector<bfloat16, 64> (&sv)[4]) {
  const aie::vector<bfloat16, 32> v = aie::load_v<32>(sp);
  const auto l1 = aie::interleave_zip(v, v, 1);                  // rows 0..15 x2 | 16..31 x2
  const auto a = aie::interleave_zip(l1.first, l1.first, 1);     // rows 0..7 x4 | 8..15 x4
  const auto b = aie::interleave_zip(l1.second, l1.second, 1);   // rows 16..23 x4 | 24..31 x4
  const auto a0 = aie::interleave_zip(a.first, a.first, 1);
  const auto a1 = aie::interleave_zip(a.second, a.second, 1);
  const auto b0 = aie::interleave_zip(b.first, b.first, 1);
  const auto b1 = aie::interleave_zip(b.second, b.second, 1);
  sv[0] = aie::concat(a0.first, a0.second);
  sv[1] = aie::concat(a1.first, a1.second);
  sv[2] = aie::concat(b0.first, b0.second);
  sv[3] = aie::concat(b1.first, b1.second);
}

#ifdef GQD_BFPA
// GQP_XBFP: the same A blocks written as bfp16ebs8 (gemm_bfp_mm.cc reads them without converting).
// (code - 1) * s is exact in bf16 and in the fp32 accumulator, so converting the product straight
// to bfp16 here gives the bytes the bf16 path's matmul made from its bf16 copy of it: the same
// accumulator value, the same conversion, the same rounding mode.
__attribute__((noinline)) inline void gqd_t2_ky_bfp(const uint8_t *__restrict band, unsigned ky,
                                                    bfp16ebs8 *__restrict scratch) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const unsigned g = ky * GQD_KC / 128;
  // gemm_bfp_mm.cc's A order is [row block pair][k block][row block % 2], and walking it in that
  // order -- chunk, pair, k block, then the pair's two row blocks -- writes every block where the
  // last one ended, so one output stream serves the whole call with no seeks (a seek per block
  // cost a flush per block and spilled; and sixteen unrolled copies of seek + push crashed
  // Peano's encoder, "Register not in mBMs"). Each pair loads and transposes its code bytes
  // again, 32 extra 64-byte loads a call against 128 blocks of work.
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(scratch);
  AIE_LOOP_RANGE(2, 2)
  for (unsigned c = 0; c < 2; ++c) {
    const uint8_t *__restrict chunk = band + c * GQD_T2_BODY;
    aie::vector<bfloat16, 64> sv[4];
    gqd_t2_scales(reinterpret_cast<const bfloat16 *>(chunk) + g * 32, sv);
    const uint8_t *__restrict codes = chunk + 128 + ky * GQD_T2_COLA * 64;
    AIE_LOOP_UNROLL_FULL
    for (unsigned pr = 0; pr < 2; ++pr) {
      AIE_LOOP_RANGE(GQD_T2_COLA, GQD_T2_COLA)
      for (unsigned kb8 = 0; kb8 < GQD_T2_COLA; ++kb8) {
        const aie::vector<int8_t, 64> q =
            aie::vector_cast<int8_t>(aie::transpose(aie::load_v<64>(codes + kb8 * 64), 8, 8));
        AIE_LOOP_UNROLL_FULL
        for (unsigned jj = 0; jj < 2; ++jj) {
          const unsigned j = 2 * pr + jj;      // row block c * 4 + j: rows 8j..8j+7 of chunk c
          const aie::vector<int8_t, 64> f =
              aie::sub(aie::bit_and((int8_t)(3u << (2 * j)), q), (int8_t)(1u << (2 * j)));
          const aie::vector<bfloat16, 64> cf = aie::to_float<bfloat16>(f, 2 * j);
          out << aie::mul(cf, sv[j]).template to_vector<bfp16ebs8>();
        }
      }
    }
  }
}

#ifdef GQD_IDQ
// GQP_IDQ: some bytes differ from to_v64bfp16ebs8's but encode the same values, so y is bit-identical (OPEN-GEMM-T2).
static constexpr unsigned GQD_IDQ_EXP = 64 * GQD_KC;   // exponent plane, after one 64 B mantissa vector per block

static inline void gqd_idq_rows(const int16_t *__restrict sp, int8_t *__restrict ex,
                                aie::vector<int8_t, 64> (&mv)[4]) {
  const aie::vector<int16_t, 32> b = aie::load_v<32>(sp);
  const aie::vector<int16_t, 32> e = aie::bit_and((int16_t)0xFF, aie::logical_downshift(b, 7));
  const aie::vector<int16_t, 32> m7 = aie::bit_and((int16_t)0x7F, b);
  // round half to even of (128 + m7) / 2: up exactly when m7's low two bits are 11
  const aie::vector<int16_t, 32> up = aie::bit_and((int16_t)1, aie::bit_and(m7, aie::downshift(m7, 1)));
  const aie::vector<int16_t, 32> mag0 = aie::add((int16_t)64, aie::downshift(aie::add(m7, up), 1));
  const auto bump = aie::eq(mag0, (int16_t)128);                  // significand 255
  const auto zero = aie::eq(e, (int16_t)0);                       // s = 0 or subnormal: mantissa 0
  aie::vector<int16_t, 32> mag = aie::select(mag0, aie::broadcast<int16_t, 32>(64), bump);
  mag = aie::select(mag, aie::zeros<int16_t, 32>(), zero);
  const auto neg = aie::lt(b, (int16_t)0);
  const aie::vector<int16_t, 32> m = aie::select(mag, aie::neg(mag), neg);
  const aie::vector<int16_t, 32> E =
      aie::select(aie::select(e, aie::add(e, (int16_t)1), bump), aie::zeros<int16_t, 32>(), zero);
  const aie::vector<int8_t, 32> m8 = aie::filter_even(aie::vector_cast<int8_t>(m), 1);
  const aie::vector<int8_t, 32> E8 = aie::filter_even(aie::vector_cast<int8_t>(E), 1);
  aie::store_v(ex, E8);
  const auto l1 = aie::interleave_zip(m8, m8, 1);                // rows 0..15 x2 | 16..31 x2
  const auto a = aie::interleave_zip(l1.first, l1.first, 1);     // rows 0..7 x4 | 8..15 x4
  const auto c = aie::interleave_zip(l1.second, l1.second, 1);   // rows 16..23 x4 | 24..31 x4
  const auto a0 = aie::interleave_zip(a.first, a.first, 1);
  const auto a1 = aie::interleave_zip(a.second, a.second, 1);
  const auto c0 = aie::interleave_zip(c.first, c.first, 1);
  const auto c1 = aie::interleave_zip(c.second, c.second, 1);
  mv[0] = aie::concat(a0.first, a0.second);
  mv[1] = aie::concat(a1.first, a1.second);
  mv[2] = aie::concat(c0.first, c0.second);
  mv[3] = aie::concat(c1.first, c1.second);
}

__attribute__((noinline)) inline void gqd_t2_ky_int(const uint8_t *__restrict band, unsigned ky,
                                                    int8_t *__restrict scratch) {
  const unsigned g = ky * GQD_KC / 128;
  AIE_LOOP_RANGE(2, 2)
  for (unsigned c = 0; c < 2; ++c) {
    const uint8_t *__restrict chunk = band + c * GQD_T2_BODY;
    aie::vector<int8_t, 64> mv[4];
    gqd_idq_rows(reinterpret_cast<const int16_t *>(chunk) + g * 32, scratch + GQD_IDQ_EXP + c * 32, mv);
    // Plain stores, not an output stream: its push / flush chain bounds the loop at ~8 cycles a block.
    const aie::vector<uint8_t, 64> *__restrict cp =
        reinterpret_cast<const aie::vector<uint8_t, 64> *>(chunk + 128 + ky * GQD_T2_COLA * 64);
    aie::vector<int8_t, 64> *__restrict d0 =
        reinterpret_cast<aie::vector<int8_t, 64> *>(scratch + c * 4 * GQD_T2_COLA * 64);
    aie::vector<int8_t, 64> *__restrict d1 = d0 + GQD_T2_COLA;
    aie::vector<int8_t, 64> *__restrict d2 = d1 + GQD_T2_COLA;
    aie::vector<int8_t, 64> *__restrict d3 = d2 + GQD_T2_COLA;
    // (code << 2j) * m - (m << 2j), shifted down 2j, is (code - 1) * m exactly; the bias is per chunk.
    const aie::accum<acc32, 64> b0 = aie::mul(aie::broadcast<int8_t, 64>(-1), mv[0]);
    const aie::accum<acc32, 64> b1 = aie::mul(aie::broadcast<int8_t, 64>(-4), mv[1]);
    const aie::accum<acc32, 64> b2 = aie::mul(aie::broadcast<int8_t, 64>(-16), mv[2]);
    const aie::accum<acc32, 64> b3 = aie::mul(aie::broadcast<int8_t, 64>(-64), mv[3]);
    AIE_PREPARE_FOR_POSTPIPELINING
    AIE_LOOP_RANGE(GQD_T2_COLA, GQD_T2_COLA)
    for (unsigned kb8 = 0; kb8 < GQD_T2_COLA; ++kb8) {
      const aie::vector<uint8_t, 64> u = aie::transpose(*cp++, 8, 8);
      *d0++ = aie::mac(b0, aie::bit_and((uint8_t)0x03, u), mv[0]).template to_vector<int8_t>(0);
      *d1++ = aie::mac(b1, aie::bit_and((uint8_t)0x0C, u), mv[1]).template to_vector<int8_t>(2);
      *d2++ = aie::mac(b2, aie::bit_and((uint8_t)0x30, u), mv[2]).template to_vector<int8_t>(4);
      *d3++ = aie::mac(b3, aie::bit_and((uint8_t)0xC0, u), mv[3]).template to_vector<int8_t>(6);
    }
  }
}
#endif

__attribute__((noinline)) inline void gqd_dequant_ky_bfp(const uint8_t *__restrict band, unsigned ky,
                                                         uint8_t *__restrict nib_scr, bfp16ebs8 *__restrict scratch) {
  event0();
  (void)nib_scr;
#if !defined(GQD_NULL_GATHER) && !defined(GQD_NULL_DEQUANT)
#ifdef GQD_IDQ
  gqd_t2_ky_int(band, ky, reinterpret_cast<int8_t *>(scratch));
#else
  gqd_t2_ky_bfp(band, ky, scratch);
#endif
#endif
  event1();
}
#endif

__attribute__((noinline)) inline void gqd_t2_ky(const uint8_t *__restrict band, unsigned ky,
                                                bfloat16 *__restrict scratch) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const unsigned g = ky * GQD_KC / 128;                // the call's 128-k scale group
  AIE_LOOP_RANGE(2, 2)
  for (unsigned c = 0; c < 2; ++c) {                   // the band's two chunks: rows 0..31, 32..63
    const uint8_t *__restrict chunk = band + c * GQD_T2_BODY;
    aie::vector<bfloat16, 64> sv[4];
    gqd_t2_scales(reinterpret_cast<const bfloat16 *>(chunk) + g * 32, sv);
    const uint8_t *__restrict codes = chunk + 128 + ky * GQD_T2_COLA * 64;
    AIE_LOOP_UNROLL_FULL
    for (unsigned kb8 = 0; kb8 < GQD_T2_COLA; ++kb8) { // 8 k at a time = one A-operand column block
      const aie::vector<int8_t, 64> q =
          aie::vector_cast<int8_t>(aie::transpose(aie::load_v<64>(codes + kb8 * 64), 8, 8));
      AIE_LOOP_UNROLL_FULL
      for (unsigned j = 0; j < 4; ++j) {
        // field j is code << 2j; minus 1 << 2j (wrapping, so j = 3's 128 - 64 lands on 64) is
        // (code - 1) << 2j, and the conversion's shift leaves code - 1 in {-1, 0, 1}
        const aie::vector<int8_t, 64> f =
            aie::sub(aie::bit_and((int8_t)(3u << (2 * j)), q), (int8_t)(1u << (2 * j)));
        const aie::vector<bfloat16, 64> cf = aie::to_float<bfloat16>(f, 2 * j);
        aie::store_v(scratch + ((c * 4 + j) * GQD_T2_COLA + kb8) * 64,
                     aie::mul(cf, sv[j]).template to_vector<bfloat16>());
      }
    }
  }
}
#endif

// One entry point: dequantise k-slice `ky` (0..3) of `band` (10240 B, one
// pool-order band-k-group) into `scratch` (bf16[64*64], block-ordered A
// operand). `nib_scr` is a caller-provided uint8[64*64] scratch buffer
// (Pass 1's row-major intermediate) -- kept as a separate argument rather
// than a local array so its L1 footprint is visible at the call site.
// 0167 stage 16: GQD_NULL_{GATHER,DEQUANT} skip Pass 1 / Pass 2's compute for
// a TIMING-ONLY ablation (attribution, not correctness -- output is garbage
// with either defined; never build a correctness-gate run with these set).
__attribute__((noinline)) inline void gqd_dequant_ky(
    const uint8_t *__restrict band, unsigned ky, uint8_t *__restrict nib_scr,
    bfloat16 *__restrict scratch) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef GQD_TWO_PASS
#ifndef GQD_NULL_GATHER
  gqd_gather_nibbles(band, ky, nib_scr);
#endif
#ifndef GQD_NULL_DEQUANT
  gqd_dequant_block(band, ky, nib_scr, scratch);
#endif
#else
  (void)nib_scr;
#if !defined(GQD_NULL_GATHER) && !defined(GQD_NULL_DEQUANT)
#ifdef GQD_T2
  gqd_t2_ky(band, ky, scratch);
#else
  gqd_fused_ky(band, ky, scratch);
#endif
#endif
#endif
  event1();
}
