// SPDX-License-Identifier: MIT
#include "gemv_tab.h"

extern "C" void whisper_prepare_timestamp_table(const float *normalized, uint8_t *table) {
  gemv_q4_prep_f32_direct_blocks(normalized, table, 1280, 0, 40);
}
