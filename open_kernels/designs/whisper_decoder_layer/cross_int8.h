// SPDX-License-Identifier: MIT
#pragma once

#include "online_softmax.h"

namespace whisper_cross_int8 {
constexpr unsigned width = 64;
constexpr unsigned rows = 32;
constexpr unsigned lanes = 32;
constexpr unsigned tile = 8;

// Convert each input vector once. The scale gives the largest magnitude
// almost 15 bits while leaving the integer tile products in int32 range.
template <unsigned N>
static int quantize(const float *input, int16_t *output) {
  auto maximum = aie::zeros<uint32_t, lanes>();
  for (unsigned i = 0; i < N; i += lanes) {
    const auto words = aie::load_v<lanes>(input + i).template cast_to<uint32_t>();
    maximum = aie::max(maximum, aie::bit_and(uint32_t{0x7fffffff}, words));
  }
  const unsigned largest = aie::reduce_max(maximum);
  const int shift = largest ? 141 - static_cast<int>(largest >> 23) : 0;
  const auto saturation = aie::get_saturation();
  aie::set_saturation(aie::saturation_mode::saturate);
  for (unsigned i = 0; i < N; i += lanes)
    aie::store_v(output + i, aie::to_fixed<int16_t>(aie::load_v<lanes>(input + i), shift));
  aie::set_saturation(saturation);
  return shift;
}

// Keep the int16 load in this function. Inlining forwards the 512-bit
// quantizer result into a 128-bit extraction that LLVM-AIE cannot lower.
template <unsigned K, unsigned N>
__attribute__((noinline))
static void dot(const int16_t *input, const int8_t *weights, int32_t *out) {
  static_assert(N % (2 * tile) == 0);
  // Share each activation load across two output tiles.
#pragma clang loop unroll(disable)
  for (unsigned column = 0; column < N; column += 2 * tile) {
    aie::mmul<4, 8, 8, int16_t, int8_t> left, right;
    const auto activation = aie::load_v<tile>(input).template grow_replicate<32>();
    left.mul(activation, aie::load_v<64>(weights));
    right.mul(activation, aie::load_v<64>(weights + K * tile));
#pragma clang loop unroll(disable)
    for (unsigned k = tile; k < K; k += tile) {
      const auto values = aie::load_v<tile>(input + k).template grow_replicate<32>();
      left.mac(values, aie::load_v<64>(weights + k * tile));
      right.mac(values, aie::load_v<64>(weights + (K + k) * tile));
    }
    aie::store_v(out + column, left.template to_vector<int32_t>().template extract<tile>(0));
    aie::store_v(out + column + tile, right.template to_vector<int32_t>().template extract<tile>(0));
    weights += 2 * K * tile;
  }
}

static v32f scale_rows(const v32f &x, const bfloat16 *scale) {
  accf32 acc = aie::zeros<accfloat, lanes>();
  return mac_vv<lanes>(acc, x, aie::load_v<lanes>(scale)).to_vector<float>();
}

__attribute__((noinline))
static void update(const int8_t *block, const int16_t *query, int query_shift, float *weighted,
                   float *state, const bfloat16 *key_scales, const bfloat16 *value_scales
#ifdef WHISPER_LAYER_ATTN_CAPTURE
                   , float *history
#endif
                   ) {
  const unsigned remaining = static_cast<unsigned>(state[2]);
  const unsigned valid = remaining < rows ? remaining : rows;
  state[2] = static_cast<float>(remaining - valid);

  alignas(64) int32_t dots[width];
  alignas(64) float scores[rows];
  dot<width, rows>(query, block, dots);
  aie::store_v(scores, scale_rows(aie::to_float<float>(aie::load_v<lanes>(dots), query_shift + 3), key_scales));
  bool same_maximum;
  const float previous_scale = whisper_softmax::update(scores, state, valid, same_maximum,
#ifdef WHISPER_LAYER_ATTN_CAPTURE
                                                        history
#else
                                                        nullptr
#endif
                                                        );
  const auto probabilities = aie::load_v<rows>(scores);

  aie::store_v(scores, scale_rows(probabilities, value_scales));
  alignas(64) int16_t quantized[rows];
  const int value_shift = quantize<rows>(scores, quantized);
  dot<rows, width>(quantized, block + width * rows, dots);
  for (unsigned col = 0; col < width; col += lanes) {
    const auto part = aie::to_float<float>(aie::load_v<lanes>(dots + col), value_shift);
    const auto accumulated = aie::load_v<lanes>(weighted + col);
    const auto previous = same_maximum ? accumulated : fscaleN<lanes>(accumulated, previous_scale);
    aie::store_v(weighted + col, faddN<lanes>(previous, part));
  }
}
}  // namespace whisper_cross_int8
