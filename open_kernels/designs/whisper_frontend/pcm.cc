// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr int bins = 448, fft = 400, pad = 200, hop = 160;
constexpr int samples = 480000, frames = 3000, lanes = 32;
}

extern "C" void whisper_pcm_frame(const int16_t *frame, const int32_t *metadata,
                                   bfloat16 *out, int position) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int start = position * hop - pad;
  const int count = metadata[0];
  alignas(64) int16_t reflected[bins];
  if (start < 0 || (position < frames && start + fft > samples)) {
    for (int i = 0; i < fft; ++i) {
      int source = start + i;
      if (source < 0) source = -source;
      if (source >= samples) source = 2 * (samples - 1) - source;
      reflected[i] = source < count ? frame[source - start] : 0;
    }
    for (int i = fft; i < bins; ++i) reflected[i] = 0;
    frame = reflected;
  }

  int live = position < frames ? fft : 0;
  if (frame != reflected && count - start < live) live = std::max(0, count - start);
  const auto zero = aie::zeros<int16_t, lanes>();
  for (int i = 0; i < bins; i += lanes) {
    auto pcm = zero;
    if (i + lanes <= live) {
      pcm = aie::load_v<lanes>(frame + i);
    } else if (i < live) {
      const auto keep = aie::mask<lanes>::from_uint32((1u << (live - i)) - 1);
      pcm = aie::select(zero, aie::load_v<lanes>(frame + i), keep);
    }
    v32b hi, lo;
    split32(aie::to_float<float>(pcm, 15), hi, lo);
    aie::store_v(out + i, hi);
    aie::store_v(out + bins + i, lo);
    aie::store_v(out + 2 * bins + i, hi);
  }
}
