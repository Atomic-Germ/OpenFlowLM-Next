// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned lanes = 32;
constexpr unsigned padded_frames = 1504;
constexpr unsigned guard = 32;

unsigned reflect(int index, unsigned frames) {
  if (frames == 1) return 0;
  while (index < 0 || index >= static_cast<int>(frames))
    index = index < 0 ? -index : 2 * (static_cast<int>(frames) - 1) - index;
  return static_cast<unsigned>(index);
}

void order(v32f& a, v32f& b) {
  const auto lo = aie::min(a, b);
  b = aie::max(a, b);
  a = lo;
}

v32f median7(v32f a, v32f b, v32f c, v32f d, v32f e, v32f f, v32f g) {
  // Sort two triples and discard extrema that cannot contribute to the median.
  order(a, b); order(b, c); order(a, b);
  order(d, e); order(e, f); order(d, e);
  // The median of seven is the fourth element of the two sorted triples
  // and the singleton. Merge just enough of each triple to find it.
  const auto lowest = aie::max(a, d);
  const auto highest = aie::min(c, f);
  const auto inner_lo = aie::min(b, e);
  const auto inner_hi = aie::max(b, e);
  const auto a3 = aie::max(lowest, inner_lo);
  const auto a4 = aie::min(highest, inner_hi);
  const auto s3 = aie::min(a3, a4);
  const auto s4 = aie::max(a3, a4);
  return aie::min(aie::max(g, s3), s4);
}
}

extern "C" void whisper_scores_start(const float *header, int32_t *geometry, float *mean,
                                    float *variance) {
  const auto* params = reinterpret_cast<const int32_t*>(header);
  for (unsigned i = 0; i < 4; ++i) geometry[i] = params[i];
  for (unsigned i = 0; i < padded_frames; i += lanes) {
    aie::store_v(mean + i, aie::zeros<float, lanes>());
    aie::store_v(variance + i, aie::zeros<float, lanes>());
  }
  aie::set_rounding(aie::rounding_mode::conv_even);
}

extern "C" void whisper_scores_mean(const float *input, float *mean, const int32_t *geometry, int token) {
  if (token >= geometry[0]) return;
  for (unsigned i = 0; i < padded_frames; i += lanes)
    aie::store_v(mean + i, faddN<lanes>(aie::load_v<lanes>(mean + i), aie::load_v<lanes>(input + i)));
}

extern "C" void whisper_scores_var(const float *input, const float *mean, float *variance,
                                   const int32_t *geometry, int token) {
  if (token >= geometry[0]) return;
  for (unsigned i = 0; i < padded_frames; i += lanes) {
    const auto diff = fsubN<lanes>(aie::load_v<lanes>(input + i), aie::load_v<lanes>(mean + i));
    const auto squared = fmulN<lanes>(diff, diff);
    aie::store_v(variance + i, faddN<lanes>(aie::load_v<lanes>(variance + i), squared));
  }
}

extern "C" void whisper_scores_finish_mean(float *mean, const int32_t *geometry) {
  const float inverse = 1.0f / geometry[0];
  for (unsigned i = 0; i < padded_frames; i += lanes)
    aie::store_v(mean + i, fscaleN<lanes>(aie::load_v<lanes>(mean + i), inverse));
}

extern "C" void whisper_scores_finish_var(float *variance, const int32_t *geometry) {
  const auto floor = aie::broadcast<float, lanes>(1.0e-12f);
  const auto one = aie::broadcast<float, lanes>(1.0f);
  const auto half = aie::broadcast<float, lanes>(0.5f);
  const auto three = aie::broadcast<float, lanes>(3.0f);
  const float inverse = 1.0f / geometry[0];
  for (unsigned i = 0; i < padded_frames; i += lanes) {
    const auto value = fscaleN<lanes>(aie::load_v<lanes>(variance + i), inverse);
    const auto sensible = aie::gt(value, floor);
    const auto positive = aie::select(one, value, sensible);
    auto result = aie::invsqrt(positive);
#pragma clang loop unroll(disable)
    for (unsigned k = 0; k < 2; ++k) {
      const auto correction = fsubN<lanes>(three, fmulN<lanes>(positive, fmulN<lanes>(result, result)));
      result = fmulN<lanes>(fmulN<lanes>(half, result), correction);
    }
    aie::store_v(variance + i, aie::select(aie::zeros<float, lanes>(), result, sensible));
  }
}

extern "C" void whisper_scores_filter(const float *input, const float *mean, const float *inv_std,
                                      const int32_t *geometry, float *scratch, float *output) {
  const unsigned first = geometry[1], frames = geometry[2];
  auto* normalized = scratch + guard;
  unsigned i = 0;
  for (; i + lanes <= frames; i += lanes) {
    const auto center = fsubN<lanes>(aie::load_unaligned_v<lanes>(input + first + i),
                                    aie::load_unaligned_v<lanes>(mean + first + i));
    aie::store_v(normalized + i, fmulN<lanes>(center, aie::load_unaligned_v<lanes>(inv_std + first + i)));
  }
  for (; i < frames; ++i)
    normalized[i] = (input[first + i] - mean[first + i]) * inv_std[first + i];

  for (int j = -3; j < 0; ++j) normalized[j] = normalized[reflect(j, frames)];
  const unsigned rounded = (frames + lanes - 1) & ~(lanes - 1);
  for (unsigned j = frames; j < rounded + 3; ++j) normalized[j] = normalized[reflect(j, frames)];
  for (unsigned k = 0; k < rounded; k += lanes) {
    const auto* p = normalized + k;
    const auto before = aie::load_v<lanes>(p - lanes);
    const auto center = aie::load_v<lanes>(p);
    const auto after = aie::load_v<lanes>(p + lanes);
    aie::store_v(output + k, median7(aie::shuffle_up_fill(center, before, 3),
                                    aie::shuffle_up_fill(center, before, 2),
                                    aie::shuffle_up_fill(center, before, 1),
                                    center,
                                    aie::shuffle_down_fill(center, after, 1),
                                    aie::shuffle_down_fill(center, after, 2),
                                    aie::shuffle_down_fill(center, after, 3)));
  }
  for (unsigned k = rounded; k < padded_frames; k += lanes) aie::store_v(output + k, aie::zeros<float, lanes>());
  for (unsigned k = frames; k < rounded; ++k) output[k] = 0.0f;
}
