// SPDX-License-Identifier: MIT
#pragma once

#include "vecmath.h"

namespace whisper_softmax {

// Self- and cross-attention use the same online normalization and masks.
__attribute__((noinline)) inline float update(float *scores, float *state, unsigned valid,
                                              bool &same_maximum, float *history) {
  constexpr unsigned rows = 32;
  for (unsigned row = valid; row < rows; ++row)
    scores[row] = -1.0e30f;
  const auto values = aie::load_v<rows>(scores);
  if (history)
    aie::store_v(history, values);
  const float previous_max = state[0];
  const float next_max = std::max(aie::reduce_max(values), previous_max);
  same_maximum = previous_max == next_max;
  const float previous_scale = state[1] == 0.0f ? 0.0f :
                              (same_maximum ? 1.0f : sexp(previous_max - next_max));
  const auto unmasked = vexpN<rows>(fsubN<rows>(values, aie::broadcast<float, rows>(next_max)));
  aie::store_v(scores, unmasked);
  for (unsigned row = valid; row < rows; ++row)
    scores[row] = 0.0f;
  state[0] = next_max;
  state[1] = state[1] * previous_scale + aie::reduce_add(aie::load_v<rows>(scores));
  return previous_scale;
}

}  // namespace whisper_softmax
