// SPDX-License-Identifier: MIT
#include "embedding_tile.h"

extern "C" void whisper_head_token_piece(const uint8_t* weights, const float* position, float* output) {
  constexpr unsigned width = 1280, record_bytes = 40;
  const unsigned slot = static_cast<unsigned>(position[width]) & 31;
  // Third embedding packet starts at 26,880. Its last 6,720 bytes
  // are padding after the fifth native weight tile.
  __builtin_memcpy(output, weights + whisper_embedding::tile_bytes + slot * record_bytes, record_bytes);
}

extern "C" void whisper_head_embedding_part(const uint8_t* weights, const float* position,
                                              float* output, int part) {
  using namespace whisper_embedding;
  constexpr unsigned width = 1280, part_width = 128;
  const unsigned row = static_cast<unsigned>(position[width]) & 31;
  const auto* tile = weights + ((part >> 1) & 1) * tile_bytes;
  aie::set_rounding(aie::rounding_mode::conv_even);
#ifndef WHISPER_LAYER_DMA_ONLY
  add_segments(tile, position + part * part_width, output, row,
               (part & 1) * (part_width / segment_width), part_width / segment_width);
#else
  for (unsigned offset = 0; offset < part_width; offset += segment_width)
    aie::store_v(output + offset, aie::zeros<float, segment_width>());
#endif
}
