// ATTN_KVB_SPLIT: piece k of the previous core's state merged into this core's.
#include "attn_kvbfp.h"
extern "C" {
void attn_bfpg(const float *__restrict e, float *__restrict oacc, float *__restrict ml, int k) {
  kvb_merge_impl(e, oacc, ml, k);
}
}
