// SPDX-License-Identifier: MIT
#include "vecmath.h"
#include "gemv_tab.h"

namespace {
constexpr unsigned width = 1280;
constexpr unsigned lanes = 32;
constexpr unsigned band_rows = 128;
constexpr unsigned header = 16;
constexpr unsigned normalize = 1;
constexpr unsigned residual = 2;
constexpr unsigned activate = 4;
constexpr unsigned reduce = 8;
constexpr unsigned packed_q4k = 16;

template <typename T>
__attribute__((always_inline)) inline void layer_norm(const float *x, const float *gamma, const float *beta, T *out) {
  auto sum = aie::zeros<float, lanes>();
  for (unsigned i = 0; i < width; i += lanes)
    sum = faddN<lanes>(sum, aie::load_v<lanes>(x + i));
  const float mean = aie::reduce_add(sum) * (1.0f / width);
  const auto mu = aie::broadcast<float, lanes>(mean);
  auto square = aie::zeros<float, lanes>();
  for (unsigned i = 0; i < width; i += lanes) {
    const auto d = fsubN<lanes>(aie::load_v<lanes>(x + i), mu);
    square = faddN<lanes>(square, fmulN<lanes>(d, d));
  }
  const float inv = srsqrt(aie::reduce_add(square) * (1.0f / width) + 1.0e-5f);
  for (unsigned i = 0; i < width; i += lanes) {
    const auto d = fsubN<lanes>(aie::load_v<lanes>(x + i), mu);
    const auto scaled = fmulN<lanes>(fscaleN<lanes>(d, inv), aie::load_v<lanes>(gamma + i));
    accf32 y;
    y.from_vector(faddN<lanes>(scaled, aie::load_v<lanes>(beta + i)));
    aie::store_v(out + i, y.to_vector<T>());
  }
}

v32f gelu(const v32f &x) {
  // Abramowitz and Stegun 7.1.26 for erfc. Evaluate the negative tail
  // directly to avoid subtracting a nearly unit erf from one.
  constexpr float coeff[] = {1.061405429f, -1.453152027f, 1.421413741f,
                             -0.284496736f, 0.254829592f};
  const auto zero = aie::zeros<float, lanes>();
  const auto one = aie::broadcast<float, lanes>(1.0f);
  const auto negative = aie::lt(x, zero);
  const auto a = fscaleN<lanes>(aie::abs(x), 0.7071067811865475f);
  const auto t = vrecipN<lanes>(faddN<lanes>(one, fscaleN<lanes>(a, 0.3275911f)));
  auto p = aie::broadcast<float, lanes>(coeff[0]);
#pragma clang loop unroll(disable)
  for (unsigned i = 1; i < 5; ++i)
    p = faddN<lanes>(fmulN<lanes>(p, t), aie::broadcast<float, lanes>(coeff[i]));
  const auto e = vexpN<lanes>(fsubN<lanes>(zero, fmulN<lanes>(a, a)));
  const auto half_erfc = fscaleN<lanes>(fmulN<lanes>(fmulN<lanes>(p, t), e), 0.5f);
  return fmulN<lanes>(x, aie::select(fsubN<lanes>(one, half_erfc), half_erfc, negative));
}
}  // namespace

#ifdef WHISPER_LAYER_HEADER
extern "C" void whisper_layer_header(const int32_t *packet, int32_t *control, float *bias) {
  control[0] = packet[0];  // output bands
  control[1] = packet[1];  // weight packets per band
  control[2] = packet[2];  // elementwise flags
  control[3] = packet[3];  // first output column
  control[4] = packet[4];  // additional split-down inputs
#ifndef WHISPER_LAYER_DMA_ONLY
  const auto *weights = reinterpret_cast<const float *>(packet + header + 2 * width);
  for (unsigned i = 0; i < static_cast<unsigned>(control[0]) * band_rows; i += lanes)
    aie::store_v(bias + i, aie::load_v<lanes>(weights + i));
#endif
}
#endif

#ifdef WHISPER_LAYER_PREPARE
extern "C" void whisper_layer_prepare(const float *x, const int32_t *packet, const int32_t *control,
                                      uint8_t *table, float *partial) {
#ifndef WHISPER_LAYER_DMA_ONLY
  if (control[2] & reduce) {
    for (unsigned i = 0; i < width; i += lanes)
      aie::store_v(partial + i, aie::load_v<lanes>(x + i));
    return;
  }

  aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef WHISPER_PROJECTION_F32
  if (control[2] & normalize) {
    const auto *gamma = reinterpret_cast<const float *>(packet + header);
    layer_norm(x, gamma, gamma + width, partial);
    x = partial;
  }
  gemv_q4_prep_f32_direct_blocks(x, table, width, 0, width / lanes);
#ifdef WHISPER_Q4K_INTEGER_MIN
  if (control[2] & packed_q4k) {
    // The two BF16 sum planes occupy the same bytes as one INT32 plane.
    // Q8_0 stages retain their original table format.
    constexpr unsigned groups = width / lanes;
    const auto *values = reinterpret_cast<const int16_t *>(table);
    auto *sums = reinterpret_cast<int32_t *>(table + 2 * width + 4 * groups);
    for (unsigned g = 0; g < groups; ++g)
      sums[g] = aie::reduce_add(aie::load_v<lanes>(values + g * lanes).unpack());
  }
#endif
#else
  alignas(64) bfloat16 narrow[width];
  if (control[2] & normalize) {
    const auto *gamma = reinterpret_cast<const float *>(packet + header);
    layer_norm(x, gamma, gamma + width, narrow);
  } else {
    for (unsigned i = 0; i < width; i += lanes) {
      accf32 y;
      y.from_vector(aie::load_v<lanes>(x + i));
      aie::store_v(narrow + i, y.to_vector<bfloat16>());
    }
  }
  gemv_q4_prep(narrow, table, width);
#endif
#endif
}
#endif

#ifdef WHISPER_LAYER_HEAD_PREPARE
extern "C" void whisper_layer_head_prepare(const float *packet, uint8_t *table, float *normalized) {
#ifndef WHISPER_LAYER_DMA_ONLY
  aie::set_rounding(aie::rounding_mode::conv_even);
  layer_norm(packet, packet + width, packet + 2 * width, normalized);
#ifdef WHISPER_HEAD_Q2_WIDE_GROUP
  constexpr unsigned group_width = WHISPER_HEAD_Q2_WIDE_GROUP;
  constexpr unsigned groups = width / group_width;
  auto *values = reinterpret_cast<int16_t *>(table);
  auto *shifts = reinterpret_cast<int32_t *>(table + 2 * width);
  auto *sums = reinterpret_cast<bfloat16 *>(shifts + groups);
  aie::set_saturation(aie::saturation_mode::saturate);
  for (unsigned g = 0; g < groups; ++g) {
    const auto *x = normalized + g * group_width;
    auto max_bits = aie::zeros<int32_t, lanes>();
    for (unsigned j = 0; j < group_width; j += lanes) {
      const auto bits = aie::load_v<lanes>(x + j).template cast_to<int32_t>();
      max_bits = aie::max(max_bits, aie::bit_and(bits, aie::broadcast<int32_t, lanes>(0x7fffffff)));
    }
    const int shift = std::min(126, 141 - (aie::reduce_max(max_bits) >> 23));
    shifts[g] = shift;
    auto total = aie::zeros<int32_t, lanes>();
    for (unsigned j = 0; j < group_width; j += lanes) {
      const auto v = aie::to_fixed<int16_t>(aie::load_v<lanes>(x + j), shift);
      aie::store_v(values + g * group_width + j, v);
      total = aie::add(total, v.unpack());
    }
    const auto sum = aie::broadcast<int32_t, lanes>(aie::reduce_add(total));
    accf32 acc;
    acc.from_vector(aie::to_float<float>(sum, shift));
    const auto hi = acc.to_vector<bfloat16>();
    sums[g] = hi[0];
    sums[g + groups] = aie::sub(acc, hi).to_vector<bfloat16>()[0];
  }
#else
  gemv_q4_prep_f32_direct_blocks(normalized, table, width, 0, width / lanes);
#endif
#endif
}
#endif

#ifdef WHISPER_LAYER_ADD_PARTIAL
extern "C" void whisper_layer_add_partial(float *partial, const float *x) {
#ifndef WHISPER_LAYER_DMA_ONLY
  for (unsigned i = 0; i < width; i += lanes)
    aie::store_v(partial + i, faddN<lanes>(aie::load_v<lanes>(partial + i), aie::load_v<lanes>(x + i)));
#endif
}
#endif

#ifdef WHISPER_LAYER_FINISH_BAND
extern "C" void whisper_layer_finish_band(float *result, const float *bias, const float *skip,
                                          const float *partial, const int32_t *control, int band) {
#ifdef WHISPER_LAYER_DMA_ONLY
  for (unsigned i = 0; i < band_rows; i += lanes)
    aie::store_v(result + i, aie::zeros<float, lanes>());
#else
  const unsigned flags = control[2];
  const unsigned begin = band * band_rows;
  for (unsigned i = 0; i < band_rows; i += lanes) {
    const auto *src = (flags & reduce) ? partial + begin + i : result + i;
    auto value = faddN<lanes>(aie::load_v<lanes>(src), aie::load_v<lanes>(bias + begin + i));
    if (flags & activate) value = gelu(value);
    if (flags & residual)
      value = faddN<lanes>(value, aie::load_v<lanes>(skip + control[3] + begin + i));
    aie::store_v(result + i, value);
  }
#endif
}
#endif
