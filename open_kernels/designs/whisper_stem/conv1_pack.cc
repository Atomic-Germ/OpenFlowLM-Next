// SPDX-License-Identifier: MIT
#include "stem_gelu.h"

namespace {
constexpr unsigned width = 1280, lanes = whisper_gelu::lanes;

v32b activate(const float *projected, const v32f &bias) {
  const auto x = faddN<lanes>(aie::load_v<lanes>(projected), bias);
  return accf32(whisper_gelu::gelu32(x)).to_vector<bfloat16>();
}
}  // namespace

extern "C" void whisper_stem_previous(const float *pair, const float *bias, bfloat16 *previous) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(previous + i, activate(pair + width + i, aie::load_v<lanes>(bias + i)));
}

extern "C" void whisper_stem_zero_previous(bfloat16 *previous) {
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(previous + i, aie::zeros<bfloat16, lanes>());
}

extern "C" void whisper_stem_pack(const float *pair, const float *bias, bfloat16 *previous,
                                  bfloat16 *im2col) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned i = 0; i < width; i += lanes) {
    const auto b = aie::load_v<lanes>(bias + i);
    const auto center = activate(pair + i, b);
    const auto right = activate(pair + width + i, b);
    aie::store_v(im2col + i, aie::load_v<lanes>(previous + i));
    aie::store_v(im2col + width + i, center);
    aie::store_v(im2col + 2 * width + i, right);
    aie::store_v(previous + i, right);
  }
}

extern "C" void whisper_stem_zero_pack(bfloat16 *im2col) {
  for (unsigned i = 0; i < 3 * width; i += lanes)
    aie::store_v(im2col + i, aie::zeros<bfloat16, lanes>());
}
