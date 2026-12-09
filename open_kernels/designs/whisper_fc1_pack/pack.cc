// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>

extern "C" void whisper_pack_fc1_activation(const bfloat16 *__restrict src,
                                            bfp16ebs8 *__restrict dst) {
  const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(dst);
  // The memory tile orders each 96-by-64 tile into contiguous 8-by-8 blocks.
  for (int i = 0; i < 96 * 64; i += 64)
    chess_prepare_for_pipelining chess_loop_range(96, 96) {
      const aie::accum<accfloat, 64> value(aie::load_v<64>(src + i));
      out << value.to_vector<bfp16ebs8>();
    }
  aie::set_rounding(rounding);
}
