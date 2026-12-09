// SPDX-License-Identifier: MIT
#pragma once

#include "online_softmax.h"

namespace whisper_self_bf16 {
constexpr unsigned width = 64;
constexpr unsigned rows = 32;
constexpr unsigned tile = 8;
using Mmul = aie::mmul<4, tile, tile, bfloat16, bfloat16, accfloat>;

// The cache uses the cross-attention matrix tile order, retaining BF16
// values. A new key occupies one lane of each tile; each value segment
// occupies a contiguous row.
static void insert(bfloat16 *block, const bfloat16 *current, unsigned pos) {
  bfloat16 *keys = block + (pos / tile) * width * tile;
  bfloat16 *values = block + rows * width + pos * tile;
  for (unsigned c = 0; c < width; ++c)
    keys[c * tile + pos % tile] = current[c];
  for (unsigned c = 0; c < width; c += tile) {
    const auto row = aie::load_v<tile>(current + width + c);
    aie::store_v(values + c * rows, row);
  }
}

template <unsigned K, unsigned N>
__attribute__((noinline))
static void dot(const bfloat16 *hi, const bfloat16 *lo, const bfloat16 *weights, float *out) {
  static_assert(N % (2 * tile) == 0);
  // The four matrix rows include both the high and low BF16 parts.
  // Two neighboring output tiles share these operands.
  const auto paired = [hi, lo](unsigned k) {
    return aie::concat(aie::load_v<tile>(hi + k), aie::load_v<tile>(lo + k))
        .template grow_replicate<32>();
  };
  const auto store = [](const Mmul &mmul, float *where) {
    const auto sum = mmul.template to_vector<float>();
    aie::store_v(where, faddN<tile>(sum.template extract<tile>(0), sum.template extract<tile>(1)));
  };
#pragma clang loop unroll(disable)
  for (unsigned column = 0; column < N; column += 2 * tile) {
    Mmul left, right;
    const auto activation = paired(0);
    left.mul(activation, aie::load_v<tile * tile>(weights));
    right.mul(activation, aie::load_v<tile * tile>(weights + K * tile));
#pragma clang loop unroll(disable)
    for (unsigned k = tile; k < K; k += tile) {
      const auto values = paired(k);
      left.mac(values, aie::load_v<tile * tile>(weights + k * tile));
      right.mac(values, aie::load_v<tile * tile>(weights + (K + k) * tile));
    }
    store(left, out + column);
    store(right, out + column + tile);
    weights += 2 * K * tile;
  }
}

__attribute__((noinline))
static void update(const bfloat16 *block, const bfloat16 *query, float *weighted, float *state) {
  const unsigned remaining = static_cast<unsigned>(state[2]);
  if (remaining == 0)
    return;
  const unsigned valid = std::min(remaining, rows);
  state[2] = static_cast<float>(remaining - valid);

  alignas(64) float scores[rows];
  dot<width, rows>(query, query + width, block, scores);
  bool same_maximum;
  const float previous_scale = whisper_softmax::update(scores, state, valid, same_maximum, nullptr);
  const auto probabilities = aie::load_v<rows>(scores);

  v32b hi, lo;
  split32(probabilities, hi, lo);
  alignas(64) bfloat16 p_hi[rows], p_lo[rows];
  alignas(64) float partial[width];
  aie::store_v(p_hi, hi);
  aie::store_v(p_lo, lo);
  dot<rows, width>(p_hi, p_lo, block + rows * width, partial);
  for (unsigned col = 0; col < width; col += rows) {
    const auto accumulated = aie::load_v<rows>(weighted + col);
    const auto old = same_maximum ? accumulated : fscaleN<rows>(accumulated, previous_scale);
    aie::store_v(weighted + col, faddN<rows>(old, aie::load_v<rows>(partial + col)));
  }
}
}  // namespace whisper_self_bf16
