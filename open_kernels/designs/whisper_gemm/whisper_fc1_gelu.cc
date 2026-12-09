// SPDX-License-Identifier: MIT
#include "vecmath.h"

#include <bit>

namespace {
constexpr unsigned lanes = 32;
constexpr unsigned tile_elems = WHISPER_FC1_TILE_ROWS * 32;
#ifdef WHISPER_FC1_POLYNOMIAL
// Chebyshev interpolation of -x*Phi(-x) on [0, 5.5], converted to
// powers of 2*x/5.5 - 1 for Horner evaluation.
constexpr float correction[] = {
    -0.040060917229f, 0.0398863526061f, 0.168657299107f,
    -0.236876345547f, -0.204903088849f, 0.549465883743f,
    -0.178821312957f, -0.46180075285f, 0.634037548409f,
    -0.2598730352f, -0.179465577892f, 0.308617886814f,
    -0.19125056529f, 0.060580126183f, -0.0081943488964f};

#ifdef WHISPER_FC1_PACK_OUTPUT
// Evaluate both halves of each packed output block together. The MAC order
// within each half is the same as the original 32-lane Horner schedule.
void gelu_pair(const v32f &x0, const v32f &x1, v32b &result0, v32b &result1) {
  const auto zero = aie::zeros<float, lanes>();
  const auto radius = aie::broadcast<float, lanes>(5.5f);
  const auto u0 = aie::abs(x0);
  const auto u1 = aie::abs(x1);
  const auto calculate_t = [&](const v32f &u) {
    return fsubN<lanes>(fscaleN<lanes>(aie::min(u, radius), 2.0f / 5.5f),
                       aie::broadcast<float, lanes>(1.0f));
  };
  v32b th0, tl0, th1, tl1;
  splitN<lanes>(calculate_t(u0), th0, tl0);
  splitN<lanes>(calculate_t(u1), th1, tl1);
  // The first polynomial value is constant, so perform its BF16 split at
  // compile time. Keep the order of the three products in every lane.
  constexpr auto round_to_bf16 = [](float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
  };
  constexpr float leading_high = round_to_bf16(correction[0]);
  constexpr float leading_low = round_to_bf16(correction[0] - leading_high);
  const auto high = aie::broadcast<bfloat16, lanes>(static_cast<bfloat16>(leading_high));
  const auto low = aie::broadcast<bfloat16, lanes>(static_cast<bfloat16>(leading_low));
  const accf32 seed(aie::broadcast<float, lanes>(correction[1]));
  accf32 first0 = aie::mac(seed, high, th0);
  accf32 first1 = aie::mac(seed, high, th1);
  first0 = aie::mac(first0, high, tl0);
  first1 = aie::mac(first1, high, tl1);
  first0 = aie::mac(first0, low, th0);
  first1 = aie::mac(first1, low, th1);
  auto p0 = first0.to_vector<float>();
  auto p1 = first1.to_vector<float>();
#pragma clang loop unroll(disable)
  for (unsigned i = 2; i < sizeof(correction) / sizeof(correction[0]); ++i) {
    v32b ph0, pl0, ph1, pl1;
    splitN<lanes>(p0, ph0, pl0);
    splitN<lanes>(p1, ph1, pl1);
    const auto coefficient = aie::broadcast<float, lanes>(correction[i]);
    accf32 sum0(coefficient), sum1(coefficient);
    sum0 = aie::mac(sum0, ph0, th0);
    sum1 = aie::mac(sum1, ph1, th1);
    sum0 = aie::mac(sum0, ph0, tl0);
    sum1 = aie::mac(sum1, ph1, tl1);
    sum0 = aie::mac(sum0, pl0, th0);
    sum1 = aie::mac(sum1, pl1, th1);
    p0 = sum0.to_vector<float>();
    p1 = sum1.to_vector<float>();
  }
  result0 = accf32(faddN<lanes>(aie::max(x0, zero), aie::select(p0, zero, aie::ge(u0, radius)))).to_vector<bfloat16>();
  result1 = accf32(faddN<lanes>(aie::max(x1, zero), aie::select(p1, zero, aie::ge(u1, radius)))).to_vector<bfloat16>();
}
#else
v32f gelu32(const v32f &x) {
  const auto zero = aie::zeros<float, lanes>();
  const auto radius = aie::broadcast<float, lanes>(5.5f);
  const auto u = aie::abs(x);
  const auto t = fsubN<lanes>(fscaleN<lanes>(aie::min(u, radius), 2.0f / 5.5f),
                             aie::broadcast<float, lanes>(1.0f));
  v32b th, tl;
  splitN<lanes>(t, th, tl);
  auto p = aie::broadcast<float, lanes>(correction[0]);
#pragma clang loop unroll(disable)
  for (unsigned i = 1; i < sizeof(correction) / sizeof(correction[0]); ++i) {
    v32b ph, pl;
    splitN<lanes>(p, ph, pl);
    accf32 sum;
    sum.from_vector(aie::broadcast<float, lanes>(correction[i]));
    sum = aie::mac(sum, ph, th);
    sum = aie::mac(sum, ph, tl);
    sum = aie::mac(sum, pl, th);
    p = sum.to_vector<float>();
  }
  return faddN<lanes>(aie::max(x, zero), aie::select(p, zero, aie::ge(u, radius)));
}
#endif
#else
constexpr float erfc_coef[] = {1.061405429f, -1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f};

v32f gelu32(const v32f &x) {
  const auto zero = aie::zeros<float, lanes>();
  const auto one = aie::broadcast<float, lanes>(1.0f);
  const auto negative = aie::lt(x, zero);
  const auto abs_x = aie::select(x, fsubN<lanes>(zero, x), negative);
  const auto a = fscaleN<lanes>(abs_x, 0.7071067811865475f);
  const auto t = vrecipN<lanes>(faddN<lanes>(one, fscaleN<lanes>(a, 0.3275911f)));
  auto p = aie::broadcast<float, lanes>(erfc_coef[0]);
#pragma clang loop unroll(disable)
  for (unsigned i = 1; i < 5; ++i)
    p = faddN<lanes>(fmulN<lanes>(p, t), aie::broadcast<float, lanes>(erfc_coef[i]));
  const auto erfc = fmulN<lanes>(fmulN<lanes>(p, t),
                                 vexpN<lanes>(fsubN<lanes>(zero, fmulN<lanes>(a, a))));
  const auto half_erfc = fscaleN<lanes>(erfc, 0.5f);
  return fmulN<lanes>(x, aie::select(fsubN<lanes>(one, half_erfc), half_erfc, negative));
}
#endif
}  // namespace

#ifdef WHISPER_FC1_PACK_OUTPUT
#ifdef WHISPER_FC1_INPLACE_PACK
// The shared FFN aliases the projected tile and packed result. Each write
// follows its two input loads and ends before any subsequent input load.
extern "C" void whisper_fc1_gelu_pack(const float *projected,
                                     const bfloat16 *__restrict bias_tile,
                                     bfp16ebs8 *output) {
#else
extern "C" void whisper_fc1_gelu_pack(const float *__restrict projected,
                                     const bfloat16 *__restrict bias_tile,
                                     bfp16ebs8 *__restrict output) {
#endif
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> stream(output);
  const auto *bias = reinterpret_cast<const float *>(bias_tile);
  for (unsigned pair = 0; pair < WHISPER_FC1_TILE_ROWS / 16; ++pair) {
    for (unsigned group = 0; group < 4; ++group) {
      const auto b = aie::load_v<lanes>(bias + group * lanes);
      for (unsigned half = 0; half < 2; ++half) {
        const auto *tile = projected + pair * 512 + group * 64 + half * 256;
#ifdef WHISPER_FC1_POLYNOMIAL
        v32b lo, hi;
        gelu_pair(faddN<lanes>(aie::load_v<lanes>(tile), b),
                  faddN<lanes>(aie::load_v<lanes>(tile + lanes), b), lo, hi);
#else
        const auto lo = aie::accum<accfloat, lanes>(
            gelu32(faddN<lanes>(aie::load_v<lanes>(tile), b))).to_vector<bfloat16>();
        const auto hi = aie::accum<accfloat, lanes>(
            gelu32(faddN<lanes>(aie::load_v<lanes>(tile + lanes), b))).to_vector<bfloat16>();
#endif
        const aie::accum<accfloat, 64> value(aie::concat(lo, hi));
        stream << value.to_vector<bfp16ebs8>();
      }
    }
  }
}
#else
extern "C" void whisper_fc1_gelu_tile(const float *__restrict projected,
                                      const bfloat16 *__restrict bias_tile,
                                      bfloat16 *__restrict output) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *bias = reinterpret_cast<const float *>(bias_tile);
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < tile_elems; i += lanes) {
    accf32 value;
    const auto b = aie::load_v<lanes>(bias + (i / 64 % 4) * lanes);
    const auto x = faddN<lanes>(aie::load_v<lanes>(projected + i), b);
    value.from_vector(gelu32(x));
    aie::store_v(output + i, value.to_vector<bfloat16>());
  }
}
#endif
