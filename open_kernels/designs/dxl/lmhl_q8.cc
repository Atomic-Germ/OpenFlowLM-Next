// The GGUF Q8 head's 128-row weight band goes to two 64-row output elements.
// Each pair of tokens uses the same activation prep and dot products as LMHEAD_ROWS=2.
#include "../lm_head_q8/lm_head_q8.h"
#include "../gptoss/gx_rows.h"

namespace {
constexpr unsigned pair_table_bytes = 4 * kK + kK / 4;
constexpr unsigned output_stride = 64;
}

#ifndef LMHL_TILE
extern "C" void lmhl_q8_prep(const bfloat16 *__restrict x, uint8_t *__restrict tab,
                              int32_t row, int32_t element, int32_t) {
  const unsigned first = 32u * static_cast<unsigned>(element);
  const unsigned remaining = kK / 32 - first;
  gx_prep2_tok<false>(x, tab + (row / 2) * pair_table_bytes, kK, row % 2, first,
                      remaining < 32 ? remaining : 32);
}
#else
extern "C" void lmhl_q8_tile(const uint8_t *__restrict w, const uint8_t *__restrict tab,
                              float *__restrict lo, float *__restrict hi, int32_t chunk) {
  const unsigned quarter = static_cast<unsigned>(chunk) % kRowSplit;
  const unsigned kt = static_cast<unsigned>(chunk) / kRowSplit;
  float *y = (quarter < 2 ? lo : hi) + (quarter % 2) * kRows;
#pragma clang loop unroll(disable)
  for (unsigned pair = 0; pair < DXL_L / 2; ++pair) {
    float *first_row = y + 2 * pair * output_stride;
    gemv_q8_tile2(w, tab + pair * pair_table_bytes, kt, kt == 0, first_row, first_row + output_stride);
  }
}
#endif
