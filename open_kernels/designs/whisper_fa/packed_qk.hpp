// SPDX-License-Identifier: MIT
#pragma once

// A 16-row pair stores both blocks for one K step contiguously.
// Keep the original accumulation order and take maxima after BF16 rounding.
static void packed_qk_and_max(const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k,
                              bfloat16 *__restrict score, bfloat16 *__restrict maxima) {
  constexpr unsigned tiles = 8, lanes = 64;
  using Pack = aie::block_vector_input_buffer_stream<bfp16ebs8, lanes>;
  for (unsigned row = 0; row < tiles; row += 2)
    chess_prepare_for_pipelining chess_loop_range(4, 4) {
      auto max0 = aie::broadcast<uint16_t, lanes>(0xff7f).cast_to<bfloat16>();
      auto max1 = max0;
      for (unsigned col = 0; col < tiles; col += 2) {
        auto *c00 = score + (col * tiles + row) * lanes;
        auto *c01 = c00 + tiles * lanes;
        auto *c10 = c00 + lanes;
        auto *c11 = c01 + lanes;
        Pack a(q), b(k);
        a.seek(row * tiles);
        b.seek(col * tiles);
        const auto aq0 = a.pop();
        const auto aq1 = a.pop();
        const auto bk0 = b.pop();
        const auto bk1 = b.pop();
        aie::accum<accfloat, lanes> acc00(::mul_8x8_8x8T(aq0, bk0));
        aie::accum<accfloat, lanes> acc01(::mul_8x8_8x8T(aq0, bk1));
        aie::accum<accfloat, lanes> acc10(::mul_8x8_8x8T(aq1, bk0));
        aie::accum<accfloat, lanes> acc11(::mul_8x8_8x8T(aq1, bk1));
        for (unsigned step = 1; step < tiles; ++step)
          chess_prepare_for_pipelining chess_loop_range(7, 7) {
            const auto a0 = a.pop();
            const auto a1 = a.pop();
            const auto b0 = b.pop();
            const auto b1 = b.pop();
            acc00 = ::mac_8x8_8x8T(a0, b0, acc00);
            acc01 = ::mac_8x8_8x8T(a0, b1, acc01);
            acc10 = ::mac_8x8_8x8T(a1, b0, acc10);
            acc11 = ::mac_8x8_8x8T(a1, b1, acc11);
          }
        const auto v00 = acc00.to_vector<bfloat16>(), v01 = acc01.to_vector<bfloat16>();
        const auto v10 = acc10.to_vector<bfloat16>(), v11 = acc11.to_vector<bfloat16>();
        aie::store_v(c00, v00);
        aie::store_v(c01, v01);
        aie::store_v(c10, v10);
        aie::store_v(c11, v11);
        max0 = aie::max(aie::max(max0, v00), v01);
        max1 = aie::max(aie::max(max1, v10), v11);
      }
      aie::store_v(maxima + row * 8, reduce_8x8_rows(max0));
      aie::store_v(maxima + (row + 1) * 8, reduce_8x8_rows(max1));
    }
}
