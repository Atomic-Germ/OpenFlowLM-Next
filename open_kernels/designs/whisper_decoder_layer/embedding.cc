// SPDX-License-Identifier: MIT
#include "embedding_tile.h"

extern "C" void whisper_embed_next(const uint32_t *slab, float *position_and_output,
                                   const float *winner) {
  using namespace whisper_embedding;
  constexpr unsigned width = 1280;
  const auto *weights = reinterpret_cast<const uint8_t *>(slab);
  const unsigned row = static_cast<unsigned>(winner[0]) & 31;
  unsigned factors_seen = 0;
  aie::set_rounding(aie::rounding_mode::conv_even);

#pragma clang loop unroll(disable)
  for (unsigned block = 0; block < width / tile_width; ++block) {
    auto* activation = position_and_output + block * tile_width;
    factors_seen |= add_segments(weights + block * tile_bytes, activation, activation, row, 0, segments);
  }
  // The resident export checks that every vocabulary row has a nonzero factor.
  // The scratch word beyond the returned activation and headers survives
  // until whisper_embed_write_generation commits the new header.
  position_and_output[width + 32] = __builtin_bit_cast(float, factors_seen != 0 ? 1u : 0u);
}

extern "C" void whisper_address_next_embedding(float *winner, const uint32_t *position,
                                               uint32_t base_lo, uint32_t base_hi) {
  constexpr uint32_t slab_bytes = 33600;
  constexpr uint32_t position_bytes = 5120;
  constexpr uint32_t native_head_bytes = 54566400;
  const uint32_t token_block = static_cast<uint32_t>(winner[0]) / 32;
  const uint32_t position_index = position[0] <= 448 ? position[0] : 448;
  const uint32_t offsets[] = {token_block * slab_bytes, native_head_bytes + position_index * position_bytes};
  // The outgoing winner frame has sixteen words. Its first two words
  // are token and score. Words 4–11 carry the following address patches.
  const uint32_t headers[] = {0x0011d104, 0x8011d124};
  for (unsigned i = 0; i < 2; ++i) {
    const uint32_t lo = base_lo + offsets[i];
    const uint32_t hi = base_hi + static_cast<uint32_t>(lo < base_lo);
    winner[4+4*i] = __builtin_bit_cast(float, headers[i]);
    winner[5+4*i] = __builtin_bit_cast(float, lo);
    winner[6+4*i] = __builtin_bit_cast(float, hi | 0x40800000u);
    winner[7+4*i] = 0.0f;
  }
}

extern "C" void whisper_embed_write_position(float *activation, const uint32_t *position) {
  constexpr unsigned width = 1280;
  const uint32_t next = position[0] < 448 ? position[0] + 1 : 448;
  const uint32_t blocks = ((next - 1) >> 5) + 1;
  for (unsigned layer = 0; layer < 4; ++layer) {
    float *header = activation + width + layer * 8;
    header[0] = __builtin_bit_cast(float, next);
    header[1] = __builtin_bit_cast(float, blocks);
    header[2] = __builtin_bit_cast(float, 1u);
    for (unsigned word = 3; word < 8; ++word)
      header[word] = 0.0f;
  }
}

extern "C" void whisper_embed_write_generation(float *activation, const uint32_t *position, const float *winner) {
  constexpr unsigned width = 1280;
  const uint32_t next = position[0] < 448 ? position[0] + 1 : 448;
  const uint32_t blocks = ((next - 1) >> 5) + 1;
  const int count = static_cast<int>(position[3]);
  const uint32_t chosen = static_cast<uint32_t>(winner[0]);
  uint32_t last = chosen;
  uint32_t previous = position[4];
  uint32_t latest = chosen >= 50365 ? chosen : position[6];
  if (count == -2) {
    last = chosen;
    previous = position[5];
    latest = position[6];
  } else if (count == -1) {
    last = previous = latest = 0xffffffffu;
  }
  const uint32_t embedding_valid = __builtin_bit_cast(uint32_t, activation[width + 32]);
  const uint32_t header[] = {next,blocks,embedding_valid,static_cast<uint32_t>(count+1),last,previous,latest,position[7]};
  for (unsigned layer = 0; layer < 4; ++layer)
    for (unsigned word = 0; word < 8; ++word)
      activation[width+layer*8+word] = __builtin_bit_cast(float,header[word]);
}
