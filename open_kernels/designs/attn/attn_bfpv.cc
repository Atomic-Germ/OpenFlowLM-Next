#include "attn_kvbfp.h"
extern "C" {
void attn_bfpv(const float *__restrict ve, uint8_t *__restrict rec, int e) { kvb_v_impl(ve, rec, e); }
}
