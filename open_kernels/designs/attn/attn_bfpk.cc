#include "attn_kvbfp.h"
extern "C" {
void attn_bfpk(const float *__restrict ke, const bfloat16 *__restrict kn, const float *__restrict cs, float *__restrict tmp,
               uint8_t *__restrict rec, int e) {
  kvb_k_impl(ke, kn, cs, tmp, rec, e);
}
}
