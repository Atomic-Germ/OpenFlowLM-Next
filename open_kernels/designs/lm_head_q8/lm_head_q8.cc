// lm_head q8 GEMV entry point: one call = kPerCall consecutive pool-order
// chunks of one 128-row band, chunk group `group` (a RUNTIME value passed from
// the core's loop, so one entry point covers every group).
#include "lm_head_q8.h"

#define LMHEAD_Q8_WRAP__(PFX, NAME) PFX##NAME
#define LMHEAD_Q8_WRAP(PFX, NAME) LMHEAD_Q8_WRAP__(PFX, NAME)

extern "C" {
void LMHEAD_Q8_WRAP(LMHEAD_Q8_PREFIX, _group)(const uint8_t *__restrict t, const uint8_t *__restrict tab,
                      float *__restrict y, int group) {
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < kPerCall; ++i) {
    const unsigned c = (unsigned)group * kPerCall + i;   // index within the band
    const unsigned quarter = c % kRowSplit;
    const unsigned kt = c / kRowSplit;
    gemv_q8_tile(t + i * kTileBytes, tab, kt, kt == 0, y + quarter * kRows);
  }
}
#if LMHEAD_ROWS == 2
void LMHEAD_Q8_WRAP(LMHEAD_Q8_PREFIX, _group2)(const uint8_t *__restrict t, const uint8_t *__restrict tab,
                                               float *__restrict y0, float *__restrict y1, int group) {
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < kPerCall; ++i) {
    const unsigned c = (unsigned)group * kPerCall + i;
    const unsigned quarter = c % kRowSplit;
    const unsigned kt = c / kRowSplit;
    gemv_q8_tile2(t + i * kTileBytes, tab, kt, kt == 0, y0 + quarter * kRows, y1 + quarter * kRows);
  }
}
#endif
#if LMHEAD_ROWS == 4 && !LMHEAD_Q6
void LMHEAD_Q8_WRAP(LMHEAD_Q8_PREFIX, _group4)(const uint8_t *__restrict t, const uint8_t *__restrict tab,
                                               float *__restrict y0, float *__restrict y1, float *__restrict y2,
                                               float *__restrict y3, int group) {
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < kPerCall; ++i) {
    const unsigned c = (unsigned)group * kPerCall + i;
    const unsigned q = (c % kRowSplit) * kRows;
    const unsigned kt = c / kRowSplit;
    gemv_q8_tile4(t + i * kTileBytes, tab, kt, kt == 0, y0 + q, y1 + q, y2 + q, y3 + q);
  }
}
#endif
}
