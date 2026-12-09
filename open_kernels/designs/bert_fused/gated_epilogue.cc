// SPDX-License-Identifier: MIT
#include "bert_wide.h"

static inline auto gated_product(aie::vector<bfloat16, 16> up, aie::vector<bfloat16, 16> gate) {
  const aie::accum<accfloat, 16> value(gelu16_acc(gate));
  const auto hi = value.to_vector<bfloat16>();
  const auto lo = aie::sub(value, hi).to_vector<bfloat16>();
  return aie::mac(aie::mul(up, hi), up, lo).to_vector<bfloat16>();
}

extern "C" void bert_gated_epilogue(const bfloat16 *__restrict up,
                                     const bfloat16 *__restrict gate,
                                     bfloat16 *__restrict output) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 3072; i += 16) {
    aie::store_v(output + i, gated_product(aie::load_v<16>(up + i), aie::load_v<16>(gate + i)));
  }
}

extern "C" void bert_gated_gemm_epilogue(const float *__restrict acc,
                                         bfloat16 *__restrict output, int part) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  if (part == 0) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < 3072; i += 16) {
      aie::accum<accfloat, 16> value;
      value.from_vector(aie::load_v<16>(acc + i));
      aie::store_v(output + i, value.to_vector<bfloat16>());
    }
    return;
  }
#pragma clang loop unroll(disable)
  for (int i = 0; i < 3072; i += 16) {
    aie::accum<accfloat, 16> value;
    value.from_vector(aie::load_v<16>(acc + i));
    aie::store_v(output + i, gated_product(aie::load_v<16>(output + i), value.to_vector<bfloat16>()));
  }
}
