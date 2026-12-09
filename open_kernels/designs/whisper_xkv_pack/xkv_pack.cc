// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>
#include <stdint.h>

#include <array>

namespace {
constexpr unsigned width = 64, lanes = 32, frames = 32, tile = 8;
using Codes = aie::vector<int8_t, lanes>;
using v32b = aie::vector<bfloat16, lanes>;
using accf32 = aie::accum<accfloat, lanes>;

constexpr uint16_t bf16_bits(float value) {
  const auto bits = __builtin_bit_cast(uint32_t, value);
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

inline bfloat16 bf16_value(uint16_t bits) {
  return __builtin_bit_cast(bfloat16, bits);
}

struct Reciprocal {
  uint16_t hi, lo;
};

constexpr auto reciprocals = [] {
  std::array<Reciprocal, 128> values{};
  for (unsigned i = 0; i < values.size(); ++i) {
    const float r = 128.f / (128 + i);
    const uint16_t hi = bf16_bits(r);
    values[i] = {hi, bf16_bits(r - __builtin_bit_cast(float, uint32_t{hi} << 16))};
  }
  return values;
}();

inline uint16_t scale_bits(uint16_t peak) {
  const unsigned e = peak >> 7;
  const unsigned m = peak & 127;
  // Dividing the BF16 mantissa by 127 rounds up by one or two mantissa
  // steps after subtracting seven from the exponent, including carry.
  if (e > 7 && e < 255)
    return peak - 7 * 128 + (m < 63 ? 1 : 2);
  if (peak == 0)
    return 0x3f80;
  if (e == 255)
    return 0x7f80;
  const unsigned significand = e == 0 ? m : (m + 128) << (e - 1);
  return (significand + 63) / 127;
}

inline Codes quantize(const v32b &values, uint16_t scale) {
  const bfloat16 factor = bf16_value(scale);
  const auto reciprocal = reciprocals[scale & 127];
  const int shift = (127 - (scale >> 7)) * 128;
  const bfloat16 hi = bf16_value(static_cast<uint16_t>(reciprocal.hi + shift));
  const bfloat16 lo = bf16_value(reciprocal.lo == 0 ? 0 : static_cast<uint16_t>(reciprocal.lo + shift));
  const auto abs_values = aie::abs(values);
  accf32 estimate = aie::mul(abs_values, hi);
  estimate = aie::mac(estimate, abs_values, lo);
  const auto initial = aie::min(aie::to_fixed<int16_t>(estimate.to_vector<float>(), 0), int16_t{127});
  const auto twice = aie::add(initial, initial);
  const auto upper = aie::to_float<bfloat16>(aie::add(twice, int16_t{1}), 1);
  const auto lower = aie::to_float<bfloat16>(aie::sub(twice, int16_t{1}), 1);
  const auto exact = accf32(abs_values).to_vector<float>();
  const auto high_bound = aie::mul(upper, factor).to_vector<float>();
  const auto low_bound = aie::mul(lower, factor).to_vector<float>();
  // A product of a BF16 scale and a half-integer needs at most 16
  // significant bits. These comparisons resolve ambiguous ties exactly.
  const auto odd = aie::neq(aie::bit_and(int16_t{1}, initial), int16_t{0});
  const auto up = aie::gt(exact, high_bound) | (odd & aie::eq(exact, high_bound));
  const auto down = aie::lt(exact, low_bound) | (odd & aie::eq(exact, low_bound));
  const auto adjust = aie::select(initial, aie::add(initial, int16_t{1}), up);
  const auto positive = aie::min(aie::select(adjust, aie::sub(initial, int16_t{1}), down), int16_t{127});
  const auto negative = aie::lt(values, bfloat16(0));
  return aie::select(positive, aie::neg(positive), negative).template pack<int8_t>();
}

inline void store_tiles(const int8_t *rows, int8_t *out, unsigned row_tile, bool value) {
  for (unsigned columns = 0; columns < width / (2 * tile); ++columns) {
    aie::vector<int8_t, 128> paired;
#pragma clang loop unroll(full)
    for (unsigned r = 0; r < tile; ++r)
      paired.insert(r, aie::load_v<16>(rows + r * width + columns * 16));
    if (value) {
      const auto [left, right] = aie::interleave_unzip(paired.extract<64>(0), paired.extract<64>(1), 8);
      const size_t base = (columns * 2 * (frames / tile) + row_tile) * 64;
      aie::store_v(out + base, left);
      aie::store_v(out + base + (frames / tile) * 64, right);
    } else {
      const auto transposed = aie::transpose(paired, 8, 16);
      const size_t base = (row_tile * (width / tile) + columns * 2) * 64;
      aie::store_v(out + base, transposed.extract<64>(0));
      aie::store_v(out + base + 64, transposed.extract<64>(1));
    }
  }
}

inline Codes quantize_extreme(const v32b &values, uint16_t scale) {
  alignas(64) uint16_t input[lanes];
  alignas(64) int8_t output[lanes];
  aie::store_v(input, values.template cast_to<uint16_t>());
  const unsigned scale_e = scale >> 7;
  const unsigned denominator = (scale & 127) + (scale_e == 0 ? 0 : 128);
  for (unsigned i = 0; i < lanes; ++i) {
    const unsigned bits = input[i] & 0x7fff;
    const unsigned e = bits >> 7;
    if (scale == 0 || e == 255) {
      output[i] = -127;
    } else if (scale_e == 255) {
      output[i] = 0;
    } else {
      const unsigned mantissa = (bits & 127) + (e == 0 ? 0 : 128);
      const int diff = int(e == 0 ? 1 : e) - int(scale_e == 0 ? 1 : scale_e);
      // The row maximum limits the ratio to about 127. Even for
      // subnormals the difference cannot exceed seven.
      if (diff < -1 || mantissa == 0) {
        output[i] = 0;
      } else {
        const unsigned multiple = diff < 0 ? denominator << 1 : denominator;
        unsigned remainder = diff < 0 ? mantissa : mantissa << diff;
        unsigned quotient = 0;
        for (int bit = 6; bit >= 0; --bit) {
          if (remainder >= (multiple << bit)) {
            quotient |= 1u << bit;
            remainder -= multiple << bit;
          }
        }
        const auto twice = 2 * remainder;
        const unsigned rounded = quotient + (quotient < 127 &&
            (twice > multiple || (twice == multiple && (quotient & 1))));
        output[i] = input[i] & 0x8000 ? -int(rounded) : int(rounded);
      }
    }
  }
  return aie::load_v<lanes>(output);
}
}  // namespace

extern "C" void whisper_pack_cross(const float *projection, const float *bias,
                                    uint16_t *packed, uint16_t *scales,
                                    int kind, int live_rows) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  auto *out = reinterpret_cast<int8_t *>(packed);
  const auto b0 = aie::load_v<lanes>(bias);
  const auto b1 = aie::load_v<lanes>(bias + lanes);
  alignas(64) int8_t rows[tile * width];
  for (int r = 0; r < frames; ++r) {
    int8_t *row = rows + (r & (tile - 1)) * width;
    if (r < live_rows) {
      const auto v0 = aie::accum<accfloat, lanes>(
          aie::add(aie::load_v<lanes>(projection + r * width), b0)).to_vector<bfloat16>();
      const auto v1 = aie::accum<accfloat, lanes>(
          aie::add(aie::load_v<lanes>(projection + r * width + lanes), b1)).to_vector<bfloat16>();
      const uint16_t peak = aie::reduce_max(aie::max(aie::abs(v0), aie::abs(v1)).cast_to<uint16_t>());
      const uint16_t s = scale_bits(peak);
      scales[r] = s;
      const unsigned exponent = s >> 7;
      if (exponent >= 17 && exponent <= 239) {
        aie::store_v(row, quantize(v0, s));
        aie::store_v(row + lanes, quantize(v1, s));
      } else {
        aie::store_v(row, quantize_extreme(v0, s));
        aie::store_v(row + lanes, quantize_extreme(v1, s));
      }
    } else {
      scales[r] = 0x3f80;
      aie::store_v(row, aie::zeros<int8_t, 64>());
    }
    if ((r & (tile - 1)) == tile - 1)
      store_tiles(rows, out, r / tile, kind != 0);
  }
}
