#include "attn_kvbfp.h"
extern "C" {
void attn_bfpi(float *__restrict oacc, float *__restrict ml) { kvb_init_impl(oacc, ml); }
}
