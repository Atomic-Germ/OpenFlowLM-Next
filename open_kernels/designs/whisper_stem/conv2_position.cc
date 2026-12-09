// SPDX-License-Identifier: MIT
#include "stem_gelu.h"

namespace {
constexpr unsigned width = 1280, lanes = whisper_gelu::lanes;
}  // namespace

extern "C" void whisper_stem_copy_bias(const float *input, float *bias) {
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(bias + i, aie::load_v<lanes>(input + i));
}

extern "C" void whisper_stem_position(const float *projection, const float *bias,
                                     const float *position, float *output) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned i = 0; i < width; i += lanes) {
    const auto x = faddN<lanes>(aie::load_v<lanes>(projection + i), aie::load_v<lanes>(bias + i));
    const auto p = aie::load_v<lanes>(position + i);
    aie::store_v(output + i, faddN<lanes>(whisper_gelu::gelu32(x), p));
  }
}

extern "C" void whisper_stem_zero_position(float *output) {
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(output + i, aie::zeros<float, lanes>());
}
