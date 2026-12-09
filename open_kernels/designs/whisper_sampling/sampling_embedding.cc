// SPDX-License-Identifier: MIT
#include "embedding.cc"

extern "C" void whisper_sampling_embedding(const uint32_t* slab, const float* position,
                                           float* output) {
  constexpr unsigned width = 1280, lanes = 32;
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(output + i, aie::load_v<lanes>(position + i));
  aie::store_v(output + width, aie::zeros<float, lanes>());
  aie::store_v(output + width + lanes, aie::zeros<float, lanes>());
  whisper_embed_next(slab, output, position + width);
}
