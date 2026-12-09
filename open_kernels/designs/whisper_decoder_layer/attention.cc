// SPDX-License-Identifier: MIT
#ifdef WHISPER_LAYER_ATTN_QUERY
#define WHISPER_ATTN_INIT 1
#endif
#ifdef WHISPER_LAYER_ATTN_BLOCK
#define WHISPER_ATTN_BLOCK 1
#endif
#include "attn.cc"
#ifdef WHISPER_LAYER_SELF_MMAC
#include "self_bf16.h"
#endif
#ifdef WHISPER_LAYER_CROSS_Q8_MMAC
#include "cross_int8.h"
#endif

#ifdef WHISPER_LAYER_CROSS_Q8
namespace {
constexpr unsigned cross_blocks = 47;
constexpr unsigned padded_blocks = 48;
constexpr unsigned heads_per_column = 5;
constexpr unsigned q8_values = 2 * 32 * 64;
constexpr unsigned scale_count = heads_per_column * 2 * padded_blocks;

#if defined(WHISPER_LAYER_ATTN_BLOCK) && !defined(WHISPER_LAYER_CROSS_Q8_MMAC)
__attribute__((noinline)) void dequant_cross(const int8_t *src, bfloat16 *dst, bfloat16 k_scale,
                                             bfloat16 v_scale) {
  for (unsigned side = 0; side < 2; ++side) {
    const bfloat16 scale = side == 0 ? k_scale : v_scale;
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < q8_values / 2; i += 32) {
      const auto q = aie::load_v<32>(src + i).unpack().unpack().cast_to<int32_t>();
      accf32 a;
      a.from_vector(aie::to_float<float>(q, 0));
      aie::store_v(dst + i, aie::mul(a.to_vector<bfloat16>(), scale).to_vector<bfloat16>());
    }
    src += q8_values / 2;
    dst += q8_values / 2;
  }
}
#endif
}  // namespace
#endif

// Query records carry all three projected rows for self-attention. The
// current row is inserted into the last occupied cache block on the core.
#ifdef WHISPER_LAYER_ATTN_BEGIN
extern "C" void whisper_layer_attn_begin(const bfloat16 *header, int32_t *mode
#ifdef WHISPER_LAYER_CROSS_Q8
                                          , bfloat16 *scales
#endif
                                          ) {
  const auto *values = reinterpret_cast<const int32_t *>(header);
  mode[0] = values[0];
  mode[1] = values[1];
  mode[2] = values[2];
#ifdef WHISPER_LAYER_CROSS_Q8_MMAC
  mode[3] = !values[2];
#ifdef WHISPER_LAYER_ATTN_CAPTURE
  mode[4] = values[2] ? 0 : values[3];
#endif
#endif
#if defined(WHISPER_LAYER_CROSS_Q8) && !defined(WHISPER_LAYER_CROSS_Q8_MMAC) && !defined(WHISPER_LAYER_DMA_ONLY)
  if (!mode[2]) {
    const auto *source = header + 32;
    for (unsigned i = 0; i < scale_count; i += 32)
      aie::store_v(scales + i, aie::load_v<32>(source + i));
  }
#endif
}
#endif

#ifdef WHISPER_LAYER_ATTN_QUERY
extern "C" void whisper_layer_attn_query(const float *projected, bfloat16 *split, float *weighted,
                                         float *state, int32_t *control, const int32_t *mode,
                                         bfloat16 *current) {
#ifdef WHISPER_LAYER_DMA_ONLY
  control[0] = mode[1];
#else
  alignas(64) float query[80];
  for (unsigned c = 0; c < 64; c += 32) {
    aie::store_v(query + c, aie::load_v<32>(projected + c));
  }
  query[64] = static_cast<float>(mode[0]);
  query[65] = static_cast<float>(mode[1]);
  whisper_decode_attn_init(query, split, weighted, state, control);
#ifdef WHISPER_LAYER_CROSS_Q8_MMAC
  if (!mode[2]) {
    auto *q15 = reinterpret_cast<int16_t *>(current);
    auto *shift = reinterpret_cast<int32_t *>(current + 64);
    *shift = whisper_cross_int8::quantize<64>(projected, q15);
    return;
  }
#endif
  if (mode[2]) {
    for (unsigned c = 0; c < 128; c += 32) {
      accf32 value;
      value.from_vector(aie::load_v<32>(projected + 64 + c));
      aie::store_v(current + c, value.to_vector<bfloat16>());
    }
  }
#endif
}
#endif

#ifdef WHISPER_LAYER_ATTN_BLOCK
extern "C" void whisper_layer_attn_block(bfloat16 *block, const bfloat16 *split, float *weighted,
                                         float *state, float *history, int block_index,
                                         const int32_t *mode, const bfloat16 *current
#ifdef WHISPER_LAYER_CROSS_Q8
                                         , const bfloat16 *scales, bfloat16 *scratch, int head
#endif
                                         ) {
#ifndef WHISPER_LAYER_DMA_ONLY
#ifdef WHISPER_LAYER_CROSS_Q8
  if (!mode[2]) {
    const auto *src = reinterpret_cast<const int8_t *>(block);
    const unsigned first = block_index * 2;
#ifdef WHISPER_LAYER_CROSS_Q8_MMAC
    const auto *q15 = reinterpret_cast<const int16_t *>(current);
    const int shift = *reinterpret_cast<const int32_t *>(current + 64);
    const auto *key = scales + first * 32;
    const auto *value = key + padded_blocks * 32;
#ifdef WHISPER_LAYER_ATTN_CAPTURE
    float *selected = (mode[4] & (1u << head)) ? history + first * 32 : nullptr;
    whisper_cross_int8::update(src, q15, shift, weighted, state, key, value, selected);
    if (first + 1 < cross_blocks)
      whisper_cross_int8::update(src + q8_values, q15, shift, weighted, state, key + 32, value + 32,
                                selected ? selected + 32 : nullptr);
#else
    whisper_cross_int8::update(src, q15, shift, weighted, state, key, value);
    if (first + 1 < cross_blocks)
      whisper_cross_int8::update(src + q8_values, q15, shift, weighted, state, key + 32, value + 32);
#endif
#else
    const auto *scale = scales + head * 2 * padded_blocks;
    dequant_cross(src, scratch, scale[first], scale[padded_blocks + first]);
    whisper_decode_attn_block(scratch, split, weighted, state, history, first);
    if (first + 1 < cross_blocks) {
      dequant_cross(src + q8_values, scratch, scale[first + 1], scale[padded_blocks + first + 1]);
      whisper_decode_attn_block(scratch, split, weighted, state, history, first + 1);
    }
#endif
    return;
  }
#endif
  const unsigned position = mode[0] - 1;
#ifdef WHISPER_LAYER_SELF_MMAC
  if (mode[2]) {
    if (static_cast<unsigned>(block_index) == position / 32)
      whisper_self_bf16::insert(block, current, position % 32);
    whisper_self_bf16::update(block, split, weighted, state);
    return;
  }
#endif
  if (mode[2] && static_cast<unsigned>(block_index) == position / 32) {
    const unsigned element = position % 32 * 64;
    for (unsigned c = 0; c < 64; c += 32) {
      aie::store_v(block + element + c, aie::load_v<32>(current + c));
      aie::store_v(block + 32 * 64 + element + c, aie::load_v<32>(current + 64 + c));
    }
  }
  whisper_decode_attn_block(block, split, weighted, state, history, block_index);
#endif
}
#endif

#ifdef WHISPER_LAYER_ATTN_OUTPUT
extern "C" void whisper_layer_attn_output(const float *weighted, const float *state, float *output) {
#ifdef WHISPER_LAYER_DMA_ONLY
  aie::store_v(output, aie::zeros<float, 32>());
  aie::store_v(output + 32, aie::zeros<float, 32>());
#elif defined(WHISPER_LAYER_ATTN_CAPTURE)
  // Use the vector Newton reciprocal to fit the capture image in program
  // memory and keep normalization off the scalar software-float path.
  if (state[1] > 0.0f) {
    const auto inv = vrecipN<32>(aie::broadcast<float, 32>(state[1]));
    for (unsigned c = 0; c < 64; c += 32)
      aie::store_v(output + c, fmulN<32>(aie::load_v<32>(weighted + c), inv));
  } else {
    for (unsigned c = 0; c < 64; c += 32)
      aie::store_v(output + c, aie::zeros<float, 32>());
  }
#else
  const float inv = state[1] > 0.0f ? 1.0f / state[1] : 0.0f;
  for (unsigned c = 0; c < 64; c += 32)
    aie::store_v(output + c, fscaleN<32>(aie::load_v<32>(weighted + c), inv));
#endif
}
#endif

#if defined(WHISPER_LAYER_ATTN_OUTPUT) && defined(WHISPER_LAYER_ATTN_CAPTURE)
extern "C" void whisper_layer_attn_capture(const float *history, bfloat16 *record) {
  constexpr unsigned count = cross_blocks * 32;
  auto* output = reinterpret_cast<float*>(record);
#pragma clang loop unroll(disable)
  for (unsigned row = 0; row < count; row += 32)
    aie::store_v(output + row, aie::load_v<32>(history + row));
}
#endif

#ifdef WHISPER_LAYER_ATTN_STORE
extern "C" void whisper_layer_attn_store(const bfloat16 *cache, bfloat16 *out) {
  for (unsigned i = 0; i < 2 * 32 * 64; i += 32)
    aie::store_v(out + i, aie::load_v<32>(cache + i));
}
#endif

#ifdef WHISPER_LAYER_ATTN_COPY_SCALES
extern "C" void whisper_layer_attn_copy_scales(const bfloat16 *cache, bfloat16 *out) {
#ifndef WHISPER_LAYER_DMA_ONLY
  for (unsigned i = 0; i < 2 * padded_blocks * 32; i += 32)
    aie::store_v(out + i, aie::load_v<32>(cache + i));
#endif
}
#endif
