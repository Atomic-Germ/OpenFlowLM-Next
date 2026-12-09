// SPDX-License-Identifier: MIT
// Paired BFP16 operands keep the original FP32 accumulation and K order.
#include <aie_api/aie.hpp>

extern "C" void whisper_fc1_prepacked_ab(const bfp16ebs8 *__restrict a,
                                        const bfp16ebs8 *__restrict b,
#ifdef WHISPER_FC1_PAIRED_K
                                        const bfp16ebs8 *__restrict a_next,
                                        const bfp16ebs8 *__restrict b_next,
#endif
                                        float *__restrict c) {
  constexpr unsigned rows=12, cols=4, steps=8, lanes=64;
  using Stream = aie::block_vector_input_buffer_stream<bfp16ebs8, lanes>;
  using Acc = aie::accum<accfloat, lanes>;
  const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (unsigned row = 0; row < rows; row += 2) chess_prepare_for_pipelining chess_loop_range(6, 6) {
    for (unsigned col = 0; col < cols; col += 2) {
      auto *c00 = c + (row * cols + col) * lanes;
      auto *c10 = c00 + cols * lanes;
      Stream left(a), right(b);
      left.seek(row * steps);
      right.seek(col * steps);
#ifdef WHISPER_FC1_PAIRED_K
      Stream next_left(a_next), next_right(b_next);
      next_left.seek(row * steps);
      next_right.seek(col * steps);
#endif
      Acc v00(aie::load_v<lanes>(c00)), v01(aie::load_v<lanes>(c00 + lanes));
      Acc v10(aie::load_v<lanes>(c10)), v11(aie::load_v<lanes>(c10 + lanes));
      for (unsigned k = 0; k < steps; ++k) chess_prepare_for_pipelining chess_loop_range(8, 8) {
        const auto a0 = left.pop(), a1 = left.pop();
        const auto b0 = right.pop(), b1 = right.pop();
        v00 = ::mac_8x8_8x8T(a0, b0, v00);
        v01 = ::mac_8x8_8x8T(a0, b1, v01);
        v10 = ::mac_8x8_8x8T(a1, b0, v10);
        v11 = ::mac_8x8_8x8T(a1, b1, v11);
      }
#ifdef WHISPER_FC1_PAIRED_K
      // Retain the accumulator registers across the next FIFO record.
      for (unsigned k = 0; k < steps; ++k) chess_prepare_for_pipelining chess_loop_range(8, 8) {
        const auto a0 = next_left.pop(), a1 = next_left.pop();
        const auto b0 = next_right.pop(), b1 = next_right.pop();
        v00 = ::mac_8x8_8x8T(a0, b0, v00);
        v01 = ::mac_8x8_8x8T(a0, b1, v01);
        v10 = ::mac_8x8_8x8T(a1, b0, v10);
        v11 = ::mac_8x8_8x8T(a1, b1, v11);
      }
#endif
      aie::store_v(c00, v00.to_vector<float>());
      aie::store_v(c00 + lanes, v01.to_vector<float>());
      aie::store_v(c10, v10.to_vector<float>());
      aie::store_v(c10 + lanes, v11.to_vector<float>());
    }
  }
  aie::set_rounding(rounding);
}
