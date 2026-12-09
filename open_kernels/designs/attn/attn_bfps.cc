// ATTN_KVB_SPLIT: piece k of this core's state into the merge element for the next core.
#include "attn_kvbfp.h"
extern "C" {
void attn_bfps(float *__restrict e, const float *__restrict oacc, const float *__restrict ml, int k) {
  kvb_send_impl(e, oacc, ml, k);
}
}
