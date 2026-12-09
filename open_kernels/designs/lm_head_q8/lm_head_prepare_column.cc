#include "gemv_tab.h"

extern "C" void lm_head_prepare_column(const int32_t *__restrict packet,
                                       uint8_t *__restrict tab) {
  gemv_q4_prep(reinterpret_cast<const bfloat16 *>(packet + 16), tab, LMHEAD_K);
}

extern "C" void lm_head_prepare_f32(const float *__restrict input, uint8_t *__restrict tab) {
  gemv_q4_prep_f32_direct_blocks(input, tab, LMHEAD_K, 0, LMHEAD_K / 32);
}
