// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned width = 1280;
constexpr unsigned lanes = 32;
}

extern "C" void whisper_norm_param(const float *input, float *params, int index) {
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(params + index * width + i, aie::load_v<lanes>(input + i));
}
