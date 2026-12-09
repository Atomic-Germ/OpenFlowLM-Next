// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr int width = 768, head = 64, half = head / 2, lanes = 16;
using Vec = aie::vector<float, lanes>;
using Acc = aie::accum<accfloat, lanes>;

Vec biased(const bfloat16 *input, const float *bias) {
  Acc value;
  value.from_vector(aie::load_v<lanes>(input));
  return faddN<lanes>(value.to_vector<float>(), aie::load_v<lanes>(bias));
}

void store(bfloat16 *output, const Vec &values) {
  Acc value;
  value.from_vector(values);
  aie::store_v(output, value.to_vector<bfloat16>());
}
}

extern "C" void bert_long_qkv(const bfloat16 *__restrict projection,
                              const bfloat16 *__restrict raw_bias,
                              const float *__restrict rotary,
                              bfloat16 *__restrict output) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *bias = reinterpret_cast<const float *>(raw_bias);
  for (int part = 0; part < 2; ++part) {
#pragma clang loop unroll(disable)
    for (int h = 0; h < width; h += head) {
      for (int i = 0; i < half; i += lanes) {
        const int offset = part * width + h + i;
        const auto c = aie::load_v<lanes>(rotary + i);
        const auto s = aie::load_v<lanes>(rotary + half + i);
        const auto a = biased(projection + offset, bias + offset);
        const auto b = biased(projection + offset + half, bias + offset + half);
        auto first = fsubN<lanes>(fmulN<lanes>(a, c), fmulN<lanes>(b, s));
        auto second = faddN<lanes>(fmulN<lanes>(b, c), fmulN<lanes>(a, s));
        if (part == 0) {
          first = fscaleN<lanes>(first, 8.0f);
          second = fscaleN<lanes>(second, 8.0f);
        }
        store(output + offset, first);
        store(output + offset + half, second);
      }
    }
  }
#pragma clang loop unroll(disable)
  for (int i = 2 * width; i < 3 * width; i += lanes)
    store(output + i, biased(projection + i, bias + i));
}
