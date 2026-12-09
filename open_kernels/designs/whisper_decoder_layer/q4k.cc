// SPDX-License-Identifier: MIT
#include "vecmath.h"
#define GEMV_Q4_DOT_ONLY 1
#include "gemv_q4.h"
#include "lm_head_q8.cc"

namespace {
constexpr unsigned width = 1280;
constexpr unsigned tile_k = 256;
constexpr unsigned lanes = 32;
constexpr unsigned block_count = width / lanes;
constexpr unsigned quarter_count = 4;
constexpr unsigned tile_bytes = 4608;

// One 32-row by 256-channel chunk keeps GGUF's two FP16 factors, twelve
// scale/min bytes and 128 code bytes per row. Factors and scale bytes are
// transposed into evens-then-odds planes. The nibble layout is the Q4 GEMV's.
__attribute__((noinline)) v16f widen_fp16(const uint16_t *src) {
  constexpr unsigned half = 16;
  const auto raw = aie::load_v<half>(src).unpack().cast_to<uint32_t>();
  const auto abs = aie::bit_and(uint32_t{0x7fff}, raw);
  const auto sign = aie::upshift(aie::bit_and(uint32_t{0x8000}, raw), 16);
  const auto normal = aie::add(aie::upshift(abs, 13), aie::broadcast<uint32_t, half>(0x38000000));
  const auto denorm = aie::to_float<float>(abs.cast_to<int32_t>(), 24).cast_to<uint32_t>();
  const auto bits = aie::select(normal, denorm, aie::lt(abs, uint32_t{0x400}));
  return aie::bit_or(bits, sign).cast_to<float>();
}

__attribute__((noinline)) v32b widen_uint6(const aie::vector<uint16_t, lanes> &u) {
  accf32 x;
  x.from_vector(aie::to_float<float>(u.unpack().cast_to<int32_t>(), 0));
  return x.to_vector<bfloat16>();
}

aie::vector<uint16_t, lanes> scale_bytes(const uint8_t *header, unsigned index) {
  return aie::load_v<lanes>(header + index * lanes).unpack().cast_to<uint16_t>();
}

#ifdef WHISPER_Q4K_INTEGER_MIN
__attribute__((noinline)) v32f from_fixed(const aie::vector<int32_t, lanes> &value, int point) {
  const auto real = aie::to_float<float>(value, point < 0 ? 0 : std::min(point, 126));
  if (point >= 0)
    return real;
  const auto factor = aie::broadcast<int16_t, lanes>((127 - point) << 7).cast_to<bfloat16>();
  return mac_vv<lanes>(aie::zeros<accfloat, lanes>(), real, factor).to_vector<float>();
}
#endif

__attribute__((noinline)) void tile_q4k(const uint8_t *w, const uint8_t *table, unsigned kt, float *output) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *meta = w + 128;
  const auto *codes = w + 512;
  const auto *xi = reinterpret_cast<const int16_t *>(table) + kt * tile_k;
  const auto *shift = reinterpret_cast<const int32_t *>(table + 2 * width) + kt * 8;
  const auto *sum_plane = table + 2 * width + 4 * block_count;
#ifdef WHISPER_Q4K_INTEGER_MIN
  const auto *sums = reinterpret_cast<const int32_t *>(sum_plane) + kt * 8;
  auto min = aie::zeros<acc64, lanes>();
#else
  const auto *sums = reinterpret_cast<const bfloat16 *>(sum_plane) + kt * 8;
  accf32 min = aie::zeros<accfloat, lanes>();
#endif
#ifdef WHISPER_Q4K_INTEGER
  const int common = aie::reduce_min(aie::load_v<8>(shift));
#ifdef WHISPER_Q4K_ACC64
  // After aligning to a common binary point and dropping two bits, the
  // total is bounded by 256 * 32768 * 15 * 63 / 4, which fits int32.
  constexpr int partial_shift = 2;
  using Partial = int32_t;
  auto dot = aie::zeros<acc64, lanes>();
#else
  // The original signed 16-bit partial needs nine bits of headroom.
  constexpr int partial_shift = 9;
  using Partial = int16_t;
  auto dot = aie::zeros<acc32, lanes>();
#endif
#else
  accf32 dot = aie::zeros<accfloat, lanes>();
  const auto odd_scale = aie::concat(aie::broadcast<int16_t, 16>(0x3f80),
                                     aie::broadcast<int16_t, 16>(0x3d80)).cast_to<bfloat16>();
#endif
#pragma clang loop unroll(disable)
  for (unsigned kb = 0; kb < 8; ++kb) {
    aie::vector<uint16_t, lanes> s, m;
    if (kb < 4) {
      s = aie::bit_and(uint16_t{63}, scale_bytes(meta, kb));
      m = aie::bit_and(uint16_t{63}, scale_bytes(meta, kb + 4));
    } else {
      const auto packed = scale_bytes(meta, kb + 4);
      s = aie::bit_or(aie::bit_and(uint16_t{15}, packed),
                      aie::downshift(aie::bit_and(uint16_t{192}, scale_bytes(meta, kb - 4)), 2));
      m = aie::bit_or(aie::downshift(packed, 4),
                      aie::downshift(aie::bit_and(uint16_t{192}, scale_bytes(meta, kb)), 2));
    }
#ifdef WHISPER_Q4K_INTEGER
    const int shift_bits = partial_shift + shift[kb] - common;
    // A 31-bit right shift already rounds the largest valid even-row
    // partial to zero. Cap the instruction's shift operand for zero x.
    const unsigned right = shift_bits > 31 ? 31 : shift_bits;
    const auto v = gemv_q4_dot_block<Partial>(xi + kb * lanes, codes + kb * 256, codes + 2048 + kb * 256,
                                              right, right + 4);
    dot = aie::mac(dot, v, s.cast_to<int16_t>());
#else
    const auto vi = gemv_q4_dot_block(xi + kb * lanes, codes + kb * 256, codes + 2048 + kb * 256);
    v32b hi, lo;
    split32(aie::to_float<float>(vi, shift[kb]), hi, lo);
    const auto scale = aie::mul(widen_uint6(s), odd_scale).to_vector<bfloat16>();
    dot = aie::mac(dot, hi, scale);
    dot = aie::mac(dot, lo, scale);
#endif
#ifdef WHISPER_Q4K_INTEGER_MIN
    // Offset products fit with two extra fractional bits: at most
    // 256 * 32768 * 63 * 4 before conversion to float.
    const int offset_shift = shift[kb] - common;
    const auto sum = aie::downshift(aie::broadcast<int32_t, lanes>(sums[kb] * 4),
                                    offset_shift > 31 ? 31 : offset_shift);
    min = aie::mac(min, sum, m.cast_to<int16_t>());
#else
    const auto minimum = widen_uint6(m);
    min = aie::mac(min, minimum, sums[kb]);
    min = aie::mac(min, minimum, sums[block_count + kb]);
#endif
  }
  const auto *factors = reinterpret_cast<const uint16_t *>(w);
  const auto d = aie::concat(widen_fp16(factors), widen_fp16(factors + 16));
  const auto dm = aie::concat(widen_fp16(factors + 32), widen_fp16(factors + 48));
#ifdef WHISPER_Q4K_INTEGER
  const int binary_point = common - partial_shift;
#ifdef WHISPER_Q4K_INTEGER_MIN
  const auto scaled = from_fixed(dot.to_vector<int32_t>(), binary_point);
#else
  auto scaled = aie::to_float<float>(dot.to_vector<int32_t>(), binary_point < 0 ? 0 : binary_point);
  if (binary_point < 0) {
    // For large activations, multiply by the exact power of two after
    // converting at shift zero. The integer accumulation still uses
    // the selected partial shift to keep every lane in range.
    const auto factor = aie::broadcast<int16_t, lanes>((127 - binary_point) << 7).cast_to<bfloat16>();
    accf32 acc = aie::zeros<accfloat, lanes>();
    scaled = mac_vv<lanes>(acc, scaled, factor).to_vector<float>();
  }
#endif
#else
  const auto scaled = dot.to_vector<float>();
#endif
#ifdef WHISPER_Q4K_INTEGER_MIN
  const auto min_scaled = from_fixed(min.to_vector<int32_t>(), common + 2);
#else
  const auto min_scaled = min.to_vector<float>();
#endif
  auto y = fsubN<lanes>(fmulN<lanes>(scaled, d), fmulN<lanes>(min_scaled, dm));
  if (kt != 0)
    y = faddN<lanes>(y, aie::load_v<lanes>(output));
  if (kt == width / tile_k - 1) {
    const auto [lo, hi] = aie::interleave_zip(y.extract<16>(0), y.extract<16>(1), 1);
    aie::store_v(output, lo);
    aie::store_v(output + 16, hi);
  } else {
    aie::store_v(output, y);
  }
}
}  // namespace

extern "C" void whisper_layer_mixed_group(const uint8_t *weights, const uint8_t *table,
                                           float *output, int group, const int32_t *control) {
  if (control[2] & 16) {
#pragma clang loop unroll(disable)
    for (unsigned quarter = 0; quarter < quarter_count; ++quarter) {
#ifdef WHISPER_LAYER_DMA_ONLY
      if (group == 0)
        aie::store_v(output + quarter * lanes, aie::zeros<float, lanes>());
#else
      tile_q4k(weights + quarter * tile_bytes, table, group, output + quarter * lanes);
#endif
    }
  } else {
    lm_head_q8s32_group(weights, table, output, group);
  }
}
