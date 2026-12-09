// ATTN_KVB_SPLIT: core 0's merged state as every head's output.
#include "attn_kvbfp.h"
extern "C" {
void attn_bfpo(const float *__restrict oacc, const float *__restrict ml, bfloat16 *__restrict og) {
  kvb_fin_all_impl(oacc, ml, og);
}
}
