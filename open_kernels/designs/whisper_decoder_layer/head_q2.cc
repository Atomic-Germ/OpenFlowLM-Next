// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned lanes = 32;
constexpr unsigned tile_k = 256;
constexpr unsigned group_k = LMHEAD_Q2_GROUP;
constexpr unsigned scale_bytes = tile_k / group_k * lanes * sizeof(bfloat16);
constexpr unsigned tile_bytes = 2048 + 2 * scale_bytes;

// Each packed byte supplies four row groups. Keep independent accumulators
// so all four groups can reuse the same weight and activation loads.
static inline auto dot_packed(const uint8_t *q, const int16_t *x) {
  aie::mmul<4, 8, 8, int16_t, uint8_t> dot0, dot1, dot2, dot3;
  const auto a0 = aie::load_v<8>(x).grow_replicate<32>();
  const auto b0 = aie::load_v<64>(q);
  dot0.mul(a0, aie::bit_and(uint8_t{0x03}, b0));
  dot1.mul(a0, aie::bit_and(uint8_t{0x0c}, b0));
  dot2.mul(a0, aie::bit_and(uint8_t{0x30}, b0));
  dot3.mul(a0, aie::bit_and(uint8_t{0xc0}, b0));
#pragma clang loop unroll_count(8)
  for (unsigned octet = 1; octet < group_k / 8; ++octet) {
    const auto a = aie::load_v<8>(x + 8 * octet).grow_replicate<32>();
    const auto b = aie::load_v<64>(q + 64 * octet);
    dot0.mac(a, aie::bit_and(uint8_t{0x03}, b));
    dot1.mac(a, aie::bit_and(uint8_t{0x0c}, b));
    dot2.mac(a, aie::bit_and(uint8_t{0x30}, b));
    dot3.mac(a, aie::bit_and(uint8_t{0xc0}, b));
  }
  return aie::concat(dot0.to_vector<int32_t>().extract<8>(0),
                     dot1.to_vector<int32_t>().extract<8>(0),
                     dot2.to_vector<int32_t>().extract<8>(0),
                     dot3.to_vector<int32_t>().extract<8>(0));
}

__attribute__((noinline))
static void tile_q2(const uint8_t *tile, const uint8_t *table, unsigned k_tile, float *logits) {
#ifdef GEMV_NULL
  if (k_tile == 0)
    aie::store_v(logits, aie::zeros<float, lanes>());
#else
  constexpr unsigned activation_blocks = LMHEAD_K / group_k;
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *x = reinterpret_cast<const int16_t *>(table) + k_tile * tile_k;
  const auto *shift = reinterpret_cast<const int32_t *>(table + 2 * LMHEAD_K) + k_tile * (tile_k / group_k);
  const auto *sums = reinterpret_cast<const bfloat16 *>(table + 2 * LMHEAD_K + 4 * activation_blocks)
      + k_tile * (tile_k / group_k);
  const auto *d = reinterpret_cast<const bfloat16 *>(tile);
  const auto *m = reinterpret_cast<const bfloat16 *>(tile + scale_bytes);
  const auto *q = tile + 2 * scale_bytes;
  auto acc = aie::zeros<accfloat, lanes>();
  if (k_tile != 0)
    acc.from_vector(aie::load_v<lanes>(logits));
#pragma clang loop unroll(disable)
  for (unsigned group = 0; group < tile_k / group_k; ++group) {
    const auto partial = dot_packed(q, x);
    acc = mac_vv<lanes>(acc, aie::to_float<float>(partial, shift[group]), aie::load_v<lanes>(d));
    const auto offset = aie::load_v<lanes>(m);
    acc = aie::mac(acc, offset, sums[group]);
    acc = aie::mac(acc, offset, sums[activation_blocks + group]);
    x += group_k;
    q += group_k * lanes / 4;
    d += lanes;
    m += lanes;
  }
  auto out = acc.to_vector<float>();
  if (k_tile == LMHEAD_K / tile_k - 1) {
    const auto [even_lo, even_hi] = aie::interleave_zip(out.extract<8>(0), out.extract<8>(2), 1);
    const auto [odd_lo, odd_hi] = aie::interleave_zip(out.extract<8>(1), out.extract<8>(3), 1);
    const auto [q0, q1] = aie::interleave_zip(even_lo, odd_lo, 1);
    const auto [q2, q3] = aie::interleave_zip(even_hi, odd_hi, 1);
    out = aie::concat(q0, q1, q2, q3);
  }
  aie::store_v(logits, out);
#endif
}
}  // namespace

extern "C" void whisper_head_q2_group(const uint8_t *weights, const uint8_t *table, float *logits, int32_t group) {
  constexpr unsigned quarters = 4;
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < LMHEAD_PER_CALL; ++i) {
    const unsigned chunk = static_cast<unsigned>(group) * LMHEAD_PER_CALL + i;
    tile_q2(weights + i * tile_bytes, table, chunk / quarters, logits + (chunk % quarters) * lanes);
  }
}
