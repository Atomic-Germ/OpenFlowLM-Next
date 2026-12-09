// SPDX-License-Identifier: MIT
#include "bert_wide.h"

namespace {
constexpr int width = 768;
constexpr int lanes = 16;
using Vec = aie::vector<float, lanes>;
using Acc = aie::accum<accfloat, lanes>;

Vec load_bf16(const bfloat16 *x) {
  Acc a;
  a.from_vector(aie::load_v<lanes>(x));
  return a.to_vector<float>();
}
}

extern "C" void bert_long_layernorm(const bfloat16 *__restrict projection,
                                     const float *__restrict residual,
                                     const float *__restrict bias,
                                     const float *__restrict gamma,
                                     const float *__restrict beta,
                                     float *__restrict normalized,
                                     bfloat16 *__restrict next) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  Acc sum = aie::zeros<accfloat, lanes>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < width; i += lanes) {
    const Vec with_bias = faddN<lanes>(load_bf16(projection + i), aie::load_v<lanes>(bias + i));
    const Vec x = faddN<lanes>(with_bias, aie::load_v<lanes>(residual + i));
    aie::store_v(normalized + i, x);
    sum = aie::add(sum, x);
  }
  const Vec mean = aie::broadcast<float, lanes>(aie::reduce_add(sum.to_vector<float>()) * (1.0f / width));
  Acc squares = aie::zeros<accfloat, lanes>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < width; i += lanes) {
    const Vec d = fsubN<lanes>(aie::load_v<lanes>(normalized + i), mean);
    const Vec squared = fmulN<lanes>(d, d);
    squares = aie::add(squares, squared);
  }
  const float variance = aie::reduce_add(squares.to_vector<float>()) * (1.0f / width);
  const Vec inv = rsqrt(aie::broadcast<float, lanes>(variance + 1e-12f));
#pragma clang loop unroll(disable)
  for (int i = 0; i < width; i += lanes) {
    const Vec centered = fsubN<lanes>(aie::load_v<lanes>(normalized + i), mean);
    const Vec scaled = fmulN<lanes>(fmulN<lanes>(centered, inv), aie::load_v<lanes>(gamma + i));
    Acc result;
    result.from_vector(faddN<lanes>(scaled, aie::load_v<lanes>(beta + i)));
    aie::store_v(normalized + i, result.to_vector<float>());
    aie::store_v(next + i, result.to_vector<bfloat16>());
  }
}
