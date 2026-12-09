// SPDX-License-Identifier: MIT
#pragma once
#include "vecmath.h"

namespace whisper_embedding {

constexpr unsigned tile_bytes = 6720, tile_width = 256;
constexpr unsigned segment_width = 32, segments = tile_width / segment_width;

static inline uint16_t add_segments(const uint8_t* tile, const float* position, float* output,
                                    unsigned row, unsigned first, unsigned count) {
  constexpr unsigned codes_offset = 576, group_rows = 8;
  const unsigned group = row / group_rows;
  const unsigned lane = row % group_rows;
  const auto *factors = reinterpret_cast<const uint16_t *>(tile);
  const auto *scales = reinterpret_cast<const int8_t *>(tile + 64);
  const uint16_t factor = factors[row];
  const int exponent = (factor >> 10) & 31;
  const int magnitude = (factor & 1023) + (exponent == 0 ? 0 : 1024);
  const int multiplier = (factor & 0x8000) != 0 ? -magnitude : magnitude;
  const int shift = exponent == 0 ? 24 : 25 - exponent;
#pragma clang loop unroll(disable)
  for (unsigned segment = first; segment < first + count; ++segment) {
    const uint8_t *codes = tile + codes_offset + (segment * 4 + group) * 192;
    alignas(64) int32_t products[segment_width];
    for (unsigned octet = 0; octet < 4; ++octet) {
      const uint8_t *low = codes + (octet / 2) * 64;
      const uint8_t *high = codes + 128;
      const int combined_scale = multiplier * scales[(2 * segment + octet / 2) * 32 + row];
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned code_index = i * 8 + lane;
        const unsigned nibble = (low[code_index] >> (4 * (octet % 2))) & 15;
        const unsigned top = (high[code_index] >> (2 * octet)) & 3;
        products[octet*8 + i] = (static_cast<int>(nibble + 16 * top) - 32) * combined_scale;
      }
    }
    const unsigned start = (segment - first) * segment_width;
    auto real = aie::to_float<float>(aie::load_v<segment_width>(products), shift < 0 ? 0 : shift);
    if (shift < 0) {
      const auto factor_bits = aie::broadcast<uint32_t, segment_width>((127u - shift) << 23);
      real = fmulN<segment_width>(real, factor_bits.cast_to<float>());
    }
    accf32 acc;
    acc.from_vector(real);
    acc.from_vector(acc.to_vector<bfloat16>());
    const auto result = faddN<segment_width>(acc.to_vector<float>(), aie::load_v<segment_width>(position + start));
    aie::store_v(output + start, result);
  }
  return factor & 0x7fffu;
}

}  // namespace whisper_embedding
