// SPDX-License-Identifier: MIT
#include "vecmath.h"

extern "C" void whisper_alignment_softmax(const float *logits, float *probabilities) {
  constexpr unsigned lanes = 32;
  constexpr unsigned frames = 1500, padded_frames = 1504;
  aie::set_rounding(aie::rounding_mode::conv_even);
  auto maximum = aie::broadcast<float, lanes>(-1.0e30f);
  for (unsigned frame = 0; frame < padded_frames; frame += lanes)
    maximum = aie::max(maximum, aie::load_v<lanes>(logits + frame));
  const auto peak = aie::broadcast<float, lanes>(aie::reduce_max(maximum));

  auto sum = aie::zeros<float, lanes>();
  for (unsigned frame = 0; frame < padded_frames; frame += lanes) {
    const auto scores = aie::load_v<lanes>(logits + frame);
    const auto values = vexpN<lanes>(fsubN<lanes>(scores, peak));
    aie::store_v(probabilities + frame, values);
    sum = faddN<lanes>(sum, values);
  }
  const float inverse = 1.0f / aie::reduce_add(sum);
  for (unsigned frame = 0; frame < padded_frames; frame += lanes) {
    const auto values = aie::load_v<lanes>(probabilities + frame);
    aie::store_v(probabilities + frame, fscaleN<lanes>(values, inverse));
  }
  for (unsigned frame = frames; frame < padded_frames; ++frame) probabilities[frame] = 0.0f;
}
