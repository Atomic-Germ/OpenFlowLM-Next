// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <stdint.h>

namespace whisper_rescale {

// BF16 magnitudes below the first entry round to 1. Above the last
// entry use the vector polynomial to keep the table within tile memory.
inline constexpr uint16_t first = 0x3c74;
inline constexpr uint16_t last = 0x4200;

constexpr uint16_t bf16_rne(uint32_t bits) {
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

constexpr uint16_t evaluate(uint16_t magnitude) {
  const float diff = __builtin_bit_cast(float, (uint32_t{0x8000} | magnitude) << 16);
  // BF16 rounding of log2(e) / sqrt(64), matching exp_up_minus_u.
  const float scale = __builtin_bit_cast(float, uint32_t{0x3e390000});
  const float x = diff * scale;
  const int truncated = static_cast<int>(x);
  const int exponent = truncated - (x < static_cast<float>(truncated));
  const float fraction = x - static_cast<float>(exponent);
  float polynomial = 0.0013333558f;
  for (const float coefficient : {0.0096181291f, 0.0555041087f, 0.2402265069f, 0.6931471805f, 1.0f})
    polynomial = polynomial * fraction + coefficient;
  const uint32_t bits = __builtin_bit_cast(uint32_t, polynomial);
  return bf16_rne(bits + static_cast<uint32_t>(exponent * (1 << 23)));
}

constexpr auto make_table() {
  std::array<uint16_t, last - first + 1> values{};
  for (uint16_t magnitude = first; magnitude <= last; ++magnitude)
    values[magnitude - first] = evaluate(magnitude);
  return values;
}

alignas(32) inline constexpr auto table = make_table();
static_assert(table.front() == 0x3f80);

}  // namespace whisper_rescale
