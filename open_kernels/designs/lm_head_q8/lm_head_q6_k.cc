// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned rows = 32;
constexpr unsigned tile_k = 256;
constexpr unsigned tile_bytes = rows * 210;
constexpr unsigned code_offset = rows * (2 + 16);
constexpr unsigned code_stride = 3 * 64;

// Widen the raw GGUF binary16 factor, including its subnormal range.
static v16f widen_factor(const uint16_t *source) {
  const auto bits = aie::load_v<16>(source).unpack().cast_to<uint32_t>();
  const auto magnitude = aie::bit_and(uint32_t{0x7fff}, bits);
  const auto sign = aie::upshift(aie::bit_and(uint32_t{0x8000}, bits), 16);
  const auto normal = aie::add(aie::upshift(magnitude, 13), uint32_t{0x38000000});
  const auto tiny = aie::to_float<float>(magnitude.cast_to<int32_t>(), 24).cast_to<uint32_t>();
  return aie::bit_or(aie::select(normal, tiny, aie::lt(magnitude, uint32_t{0x400})), sign).cast_to<float>();
}

// Shifts work on whole words. The mask drops bits from neighboring bytes.
template <unsigned Shift, uint8_t Mask>
static aie::vector<uint8_t, 64> code_plane(const aie::vector<uint8_t, 64> &bytes) {
  return aie::bit_and(Mask, aie::downshift(bytes.cast_to<uint32_t>(), Shift).cast_to<uint8_t>());
}

template <unsigned Octet>
static aie::vector<int8_t, 64> codes(const aie::vector<uint8_t, 64> &low,
                                     const aie::vector<uint8_t, 64> &high) {
  const aie::vector<uint8_t, 64> nibble = code_plane<4 * (Octet % 2), 15>(low);
  const aie::vector<uint8_t, 64> top = code_plane<2 * Octet, 3>(high);
  return aie::sub(aie::bit_or(nibble, aie::upshift(top.cast_to<uint32_t>(), 4).cast_to<uint8_t>()),
                  uint8_t{32}).cast_to<int8_t>();
}

template <unsigned Half>
static aie::vector<int32_t, rows> dot16(const uint8_t *packet, const int16_t *x) {
  const auto a0 = aie::load_v<8>(x).grow_replicate<32>();
  const auto a1 = aie::load_v<8>(x + 8).grow_replicate<32>();
  aie::vector<int32_t, 8> sums[4];
#pragma clang loop unroll(full)
  for (unsigned row_group = 0; row_group < 4; ++row_group) {
    const uint8_t *record = packet + row_group * code_stride;
    const auto low = aie::load_v<64>(record + Half * 64);
    const auto high = aie::load_v<64>(record + 128);
    aie::mmul<4, 8, 8, int16_t, int8_t> product;
    product.mul(a0, codes<2 * Half>(low, high));
    product.mac(a1, codes<2 * Half + 1>(low, high));
    sums[row_group] = product.to_vector<int32_t>().extract<8>(0);
  }
  return aie::concat(sums[0], sums[1], sums[2], sums[3]);
}

__attribute__((noinline))
static void tile_q6_k(const uint8_t *tile, const uint8_t *table, unsigned k_tile, float *output) {
  if (k_tile == 0)
    aie::store_v(output, aie::zeros<float, rows>());
#ifndef LMHEAD_NULL
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *x = reinterpret_cast<const int16_t *>(table) + k_tile * tile_k;
  const auto *shift = reinterpret_cast<const int32_t *>(table + 2 * LMHEAD_K) + k_tile * (tile_k / 32);
  const auto *scales = reinterpret_cast<const int8_t *>(tile + 2 * rows);
  const auto *packet = tile + code_offset;
  auto acc = aie::zeros<accfloat, rows>();
#pragma clang loop unroll(disable)
  for (unsigned segment = 0; segment < tile_k / 32; ++segment) {
    const auto dot0 = dot16<0>(packet, x);
    const auto s0 = aie::load_v<rows>(scales).unpack();
    const auto dot1 = dot16<1>(packet, x + 16);
    const auto s1 = aie::load_v<rows>(scales + rows).unpack();
    // Signed int64 covers the entire 32-channel weighted sum. Shifting
    // two bits fits int32 and rounds only once before converting to float.
    const auto weighted = aie::mac(aie::mul<acc64>(dot0, s0), dot1, s1);
    accf32 term;
    term.from_vector(aie::to_float<float>(weighted.to_vector<int32_t>(2), shift[segment] - 2));
    acc = aie::add(acc, term);
    scales += 2 * rows;
    packet += 4 * code_stride;
    x += 32;
  }
  const auto *factor = reinterpret_cast<const uint16_t *>(tile);
  const auto d = aie::concat(widen_factor(factor), widen_factor(factor + 16));
  const auto result = fmulN<rows>(acc.to_vector<float>(), d);
  aie::store_v(output, faddN<rows>(aie::load_v<rows>(output), result));
#endif
}
}  // namespace

extern "C" void lm_head_q6_k_group(const uint8_t *tiles, const uint8_t *table, float *output, int group) {
  constexpr unsigned quarters = 4;
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < LMHEAD_PER_CALL; ++i) {
    const unsigned chunk = static_cast<unsigned>(group) * LMHEAD_PER_CALL + i;
    tile_q6_k(tiles + i * tile_bytes, table, chunk / quarters, output + (chunk % quarters) * rows);
  }
}
