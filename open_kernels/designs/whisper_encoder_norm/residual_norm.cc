// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned width = 1280;
constexpr unsigned lanes = 32;
}

extern "C" void whisper_residual_norm(const float *__restrict residual,
                                     const float *__restrict projection,
                                     const float *__restrict params,
                                     float *__restrict next,
                                     bfloat16 *__restrict normalized,
                                     int valid) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto final = aie::mask<lanes>::from_uint32(params[3 * width] != 0.f ? ~0u : 0u);
  const auto live = aie::mask<lanes>::from_uint32(valid ? ~0u : 0u);
  const float *bias = params, *gamma = params + width, *beta = params + 2 * width;
  auto sum = aie::zeros<float, lanes>();
  for (unsigned i = 0; i < width; i += lanes) {
    const auto biased = faddN<lanes>(aie::load_v<lanes>(projection + i), aie::load_v<lanes>(bias + i));
    const auto x = aie::select(aie::zeros<float, lanes>(),
                               faddN<lanes>(biased, aie::load_v<lanes>(residual + i)), live);
    aie::store_v(next + i, x);
    sum = faddN<lanes>(sum, x);
  }

  const auto mu = aie::broadcast<float, lanes>(aie::reduce_add(sum) * (1.f / width));
  auto sq = aie::zeros<float, lanes>();
  for (unsigned i = 0; i < width; i += lanes) {
    const auto delta = fsubN<lanes>(aie::load_v<lanes>(next + i), mu);
    sq = faddN<lanes>(sq, fmulN<lanes>(delta, delta));
  }
  const float inv = srsqrt(aie::reduce_add(sq) * (1.f / width) + 1.e-5f);
  for (unsigned i = 0; i < width; i += lanes) {
    const auto delta = fsubN<lanes>(aie::load_v<lanes>(next + i), mu);
    const auto scaled = fmulN<lanes>(fscaleN<lanes>(delta, inv), aie::load_v<lanes>(gamma + i));
    accf32 y;
    y.from_vector(faddN<lanes>(scaled, aie::load_v<lanes>(beta + i)));
    aie::store_v(normalized + i, y.to_vector<bfloat16>());
    aie::store_v(next + i, aie::select(aie::load_v<lanes>(next + i), y.to_vector<float>(), final));
  }
}
