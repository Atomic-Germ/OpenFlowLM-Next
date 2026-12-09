// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr int bands = 128, lanes = 32;

// Chebyshev interpolation of log10((t + 3) / 2) on [-1, 1].
constexpr float log_coeff[] = {
    3.39607753753e-05f, -0.000118107900344f, 0.000353808684368f,
    -0.00132819239321f, 0.00536239873209f, -0.0241299532454f,
    0.144764804158f, 0.176091336837f,
};

v32b log_mel(v32f energy, const v32f &floor) {
  energy = aie::max(energy, floor);
  const auto bits = energy.cast_to<uint32_t>();
  const auto exponent = aie::sub(aie::downshift(bits, 23).cast_to<int32_t>(), 127);
  const auto twice_mantissa = aie::bit_or(uint32_t{0x40000000},
                                        aie::bit_and(uint32_t{0x007fffff}, bits)).cast_to<float>();
  const auto t = fsubN<lanes>(twice_mantissa, aie::broadcast<float, lanes>(3.0f));
  v32b th, tl;
  split32(t, th, tl);
  auto p = aie::broadcast<float, lanes>(log_coeff[0]);
#pragma clang loop unroll(disable)
  for (unsigned i = 1; i < sizeof(log_coeff) / sizeof(log_coeff[0]); ++i) {
    v32b ph, pl;
    split32(p, ph, pl);
    accf32 term(aie::broadcast<float, lanes>(log_coeff[i]));
    term = aie::mac(term, ph, th);
    term = aie::mac(term, ph, tl);
    term = aie::mac(term, pl, th);
    p = term.to_vector<float>();
  }
  const auto e = fscaleN<lanes>(aie::to_float<float>(exponent, 0), 0.3010299956639812f);
  const auto normalized = faddN<lanes>(fscaleN<lanes>(faddN<lanes>(p, e), .25f),
                                       aie::broadcast<float, lanes>(1.0f));
  return accf32(normalized).to_vector<bfloat16>();
}
}  // namespace

extern "C" void whisper_conv_input_floor(const float *header, float *out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  auto m = aie::load_v<lanes>(header);
  for (unsigned col = 1; col < 8; ++col)
    m = aie::max(m, aie::load_v<lanes>(header + col * lanes));
  const auto maximum = aie::broadcast<float, lanes>(aie::reduce_max(m));
  const auto f = aie::max(fscaleN<lanes>(maximum, 1e-8f),
                         aie::broadcast<float, lanes>(1e-10f));
  aie::store_v(out, f);
}

extern "C" void whisper_conv_input_seed(const float *energy, const float *floor, bfloat16 *row) {
  const auto f = aie::load_v<lanes>(floor);
  for (unsigned i = 0; i < bands; i += lanes)
    aie::store_v(row + i, log_mel(aie::load_v<lanes>(energy + i), f));
}

extern "C" void whisper_conv_input_zero_row(bfloat16 *row) {
  for (unsigned i = 0; i < bands; i += lanes)
    aie::store_v(row + i, aie::zeros<bfloat16, lanes>());
}

extern "C" void whisper_conv_input_next(const float *energy, const float *floor,
                                        bfloat16 *prev, bfloat16 *current, bfloat16 *im2col) {
  const auto f = aie::load_v<lanes>(floor);
  for (unsigned i = 0; i < bands; i += lanes) {
    const auto left = aie::load_v<lanes>(prev + i);
    const auto center = aie::load_v<lanes>(current + i);
    const auto right = log_mel(aie::load_v<lanes>(energy + i), f);
    aie::store_v(im2col + i, left);
    aie::store_v(im2col + bands + i, center);
    aie::store_v(im2col + 2 * bands + i, right);
    aie::store_v(prev + i, center);
    aie::store_v(current + i, right);
  }
}

extern "C" void whisper_conv_input_end(const bfloat16 *prev, const bfloat16 *current,
                                       bfloat16 *im2col) {
  for (unsigned i = 0; i < bands; i += lanes) {
    aie::store_v(im2col + i, aie::load_v<lanes>(prev + i));
    aie::store_v(im2col + bands + i, aie::load_v<lanes>(current + i));
    aie::store_v(im2col + 2 * bands + i, aie::zeros<bfloat16, lanes>());
  }
}

extern "C" void whisper_conv_input_pad(bfloat16 *im2col) {
  for (unsigned i = 0; i < 3 * bands; i += lanes)
    aie::store_v(im2col + i, aie::zeros<bfloat16, lanes>());
}
