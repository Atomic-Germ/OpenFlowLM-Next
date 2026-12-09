// SPDX-License-Identifier: MIT
#include "gemv_q4.h"

extern "C" void whisper_head_q4_group(const uint8_t *weights, const uint8_t *table,
                                      float *logits, int32_t group) {
  gemv_q4_pool_group(weights, table, static_cast<unsigned>(group), logits);
}
