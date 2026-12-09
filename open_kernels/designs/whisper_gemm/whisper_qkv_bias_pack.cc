// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifdef WHISPER_QKV_PACK_QK
// Keep the existing projection DMA. The nine payload rows of each
// 16-row pair contain block-float vectors grouped by inner dimension.
static void pack_attention_qk(const float *__restrict projected, const float *__restrict bias,
                              bfloat16 *__restrict output, int rows_left) {
  constexpr int block = 8, cols = 32;
  alignas(32) uint16_t words[9 * cols];
  const auto zero = aie::zeros<bfloat16, block>();
  for (int pair = 0; pair < WHISPER_QKV_TILE_ROWS / 16; ++pair) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> stream(reinterpret_cast<bfp16ebs8 *>(words));
    for (int dim = 0; dim < 4; ++dim) {
      const auto b = aie::load_v<32>(bias + dim * 32);
      for (int half = 0; half < 2; ++half) {
        auto v0 = aie::zeros<bfloat16, 32>();
        auto v1 = aie::zeros<bfloat16, 32>();
        // The 1,500-row boundary cuts a half-tile at a multiple of four.
        const int live = rows_left - (pair * 16 + half * 8);
        if (live > 0) {
          const auto *p = projected + pair * 512 + dim * 64 + half * 256;
          v0 = aie::accum<accfloat, 32>(aie::add(aie::load_v<32>(p), b)).to_vector<bfloat16>();
          if (live > 4)
            v1 = aie::accum<accfloat, 32>(aie::add(aie::load_v<32>(p + 32), b)).to_vector<bfloat16>();
        }
        const aie::accum<accfloat, 64> input_tile(aie::concat(v0, v1));
        stream << input_tile.to_vector<bfp16ebs8>();
      }
    }
    for (int row = 0; row < 16; ++row)
      for (int dim = 0; dim < 4; ++dim) {
        auto *p = output + pair * 512 + row / 8 * 256 + dim * 64 + (row % 8) * 8;
        if (row < 9)
          aie::store_v(p, aie::load_v<8>(words + row * cols + dim * block).cast_to<bfloat16>());
        else
          aie::store_v(p, zero);
      }
  }
}
#endif

#ifdef WHISPER_QKV_PACK_QK
extern "C" void whisper_qkv_attention_pack(const float *__restrict projected,
                                          const bfloat16 *__restrict bias_tile,
                                          bfloat16 *__restrict output, int rows_left) {
#else
extern "C" void whisper_qkv_bias_pack(const float *__restrict projected,
                                     const bfloat16 *__restrict bias_tile,
                                     bfloat16 *__restrict output, int rows_left) {
#endif
  constexpr int rows = WHISPER_QKV_TILE_ROWS, cols = 32, block = 8, lanes = 16;
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto *bias = reinterpret_cast<const float *>(bias_tile);
#ifdef WHISPER_QKV_PACK_QK
  // The word immediately after the 512-byte bias header selects Q/K.
  if (reinterpret_cast<const uint32_t *>(bias_tile)[128]) {
    pack_attention_qk(projected, bias, output, rows_left);
    return;
  }
#endif
  for (int i = 0; i < rows * cols; i += lanes) {
    const int group = (i / 64) % 4;
    const int row = (i / 256) * block + (i % 64) / block;
    const auto p = aie::load_v<lanes>(projected + i);
    const auto b = aie::load_v<lanes>(bias + group * 32);
    const aie::accum<accfloat, lanes> acc(aie::add(p, b));
    auto out = acc.to_vector<bfloat16>();
    if (row + 1 >= rows_left) {
      const auto mask = aie::mask<lanes>::from_uint32(row < rows_left ? 0xffu : 0);
      out = aie::select(aie::zeros<bfloat16, lanes>(), out, mask);
    }
    aie::store_v(output + i, out);
  }
}
