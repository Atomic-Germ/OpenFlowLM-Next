// The window's last block, the one holding this position: rows past it are masked. An own-cache layer's
// row is not in DDR yet (this dispatch drains it), so its record goes into the element's slot first.
#include "attn_kvbfp.h"
extern "C" {
#if ATTN_KVBFP_SHARED
void attn_bfpt(uint8_t *__restrict e, const uint8_t *__restrict qa, float *__restrict oacc, float *__restrict ml,
               int32_t *__restrict pb, int h0) {
#if ATTN_KVB_SPLIT
  if (!kvb_mine(pb, h0)) return;
  h0 = 0;
#endif
  e += kvb_eoff(h0);
#else
void attn_bfpt(uint8_t *__restrict e, const uint8_t *__restrict rec, const uint8_t *__restrict qa, float *__restrict oacc,
               float *__restrict ml, int32_t *__restrict pb, int h0) {
#if ATTN_KVB_SPLIT
  if (!kvb_mine(pb, h0)) return;
  h0 = 0;
#endif
  e += kvb_eoff(h0);
  kvb_put(e, rec + attn_kvh((unsigned)h0) * kRec, (unsigned)pb[0] & 7u);
#endif
#if !ATTN_NULL
  kvb_block(e, ((unsigned)pb[0] & 7u) + 1u, qa, oacc, ml);
#endif
}
}
