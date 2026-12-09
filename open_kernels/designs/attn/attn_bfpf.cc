#include "attn_kvbfp.h"
extern "C" {
void attn_bfpf(const float *__restrict oacc, const float *__restrict ml, bfloat16 *__restrict og, int hp) {
  kvb_fin_impl(oacc, ml, og, hp);
}
}
