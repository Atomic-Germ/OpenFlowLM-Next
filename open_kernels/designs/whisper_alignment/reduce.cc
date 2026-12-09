// SPDX-License-Identifier: MIT
#include "vecmath.h"

extern "C" void whisper_alignment_accumulate(const float *input, float *scores, int32_t first_head) {
  constexpr unsigned lanes = 32;
  constexpr unsigned padded_frames = 1504;
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned i = 0; i < padded_frames; i += lanes) {
    const auto part = aie::load_v<lanes>(input + i);
    const auto added = first_head ? part : faddN<lanes>(aie::load_v<lanes>(scores + i), part);
    aie::store_v(scores + i, added);
  }
}
