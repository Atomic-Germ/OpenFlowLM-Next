// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>

extern "C" void whisper_qkv_pack(const float *projection, const float *bias,
                                 bfloat16 *out, int rows_left) {
  constexpr int dim = 64;
  constexpr int lanes = 16;
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int chunk = 0; chunk < dim; chunk += lanes) {
    const auto b = aie::load_v<lanes>(bias + chunk);
    for (int row = 0; row < PACK_ROWS; ++row) {
      const int offset = row * dim + chunk;
      const auto p = aie::load_v<lanes>(projection + offset);
      const auto sum = aie::add(p, b);
      const auto acc = aie::accum<accfloat, lanes>(sum);
      const auto bf = acc.to_vector<bfloat16>();
      const auto live = aie::mask<lanes>::from_uint32(row < rows_left ? 0xffffu : 0u);
      aie::store_v(out + offset, aie::select(aie::zeros<bfloat16, lanes>(), bf, live));
    }
  }
}
