// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>

// Match the 8x8x8 BF16 emulation path. B is already transposed per
// microtile and converted to the block-vector format used by the MAC.
extern "C" void whisper_qkv_prepacked_b(const bfloat16 *__restrict a,
                                       const bfp16ebs8 *__restrict b,
                                       float *__restrict c) {
  constexpr int rows = 96 / 8;
  constexpr int reduction = 64 / 8;
  constexpr int cols = 32 / 8;
  constexpr int tile = 64;
  const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < rows; i += 2) chess_prepare_for_pipelining chess_loop_range(6, 6) {
    for (int j = 0; j < cols; j += 2) {
      auto *c00 = c + (i * cols + j) * tile;
      auto *c10 = c00 + cols * tile;
      const auto *a0 = a + i * reduction * tile;
      const auto *a1 = a0 + reduction * tile;
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b0(b), b1(b);
      b0.seek(j);
      b1.seek(j + 1);
      aie::accum<accfloat, 64> acc00(aie::load_v<64>(c00)), acc01(aie::load_v<64>(c00 + tile));
      aie::accum<accfloat, 64> acc10(aie::load_v<64>(c10)), acc11(aie::load_v<64>(c10 + tile));
      for (int k = 0; k < reduction; ++k) {
        aie::accum<accfloat, 64> xa0(aie::load_v<64>(a0 + k * tile)),
                                  xa1(aie::load_v<64>(a1 + k * tile));
        const auto A0 = xa0.to_vector<bfp16ebs8>();
        const auto A1 = xa1.to_vector<bfp16ebs8>();
        const auto B0 = b0.pop_seek(cols - 1);
        const auto B1 = b1.pop_seek(cols - 1);
        acc00 = ::mac_8x8_8x8T(A0, B0, acc00);
        acc01 = ::mac_8x8_8x8T(A0, B1, acc01);
        acc10 = ::mac_8x8_8x8T(A1, B0, acc10);
        acc11 = ::mac_8x8_8x8T(A1, B1, acc11);
      }
      aie::store_v(c00, acc00.to_vector<float>());
      aie::store_v(c00 + tile, acc01.to_vector<float>());
      aie::store_v(c10, acc10.to_vector<float>());
      aie::store_v(c10 + tile, acc11.to_vector<float>());
    }
  }
  aie::set_rounding(rounding);
}
