// The tail element's real rows and the new position's row as ONE block (attn.h ATTN_KVS_FUSE): rows in the
// leading slots, the new row from core scratch in the last, the slots between masked -- the broadcast walk's
// peeled last block (attn_stepb_new), so the KVSLICE walk's logits match it bit for bit.
#include "attn.h"
#if ATTN_KVS && ATTN_KVS_FUSE
extern "C" {
void attn_tailw_new(const bfloat16 *__restrict e, const bfloat16 *__restrict Kt, const bfloat16 *__restrict Vt,
                    const ATTN_QT *__restrict qs, float *__restrict oacc, float *__restrict ml,
                    int32_t *__restrict pb ATTN_H0_PARM) {
  constexpr unsigned kS = ATTN_KVS * kHD;
  const int32_t left = pb[0] - pb[2];
  const unsigned n0 = left <= 0 ? 0u : ((unsigned)left < (unsigned)pb[5] ? (unsigned)left : (unsigned)pb[5]);
  const unsigned n = n0 < kRB - 1u ? n0 : kRB - 1u;
  pb[2] += pb[5];
  const bfloat16 *Kn = Kt + attn_kvb(h0) * kHD, *Vn = Vt + attn_kvb(h0) * kHD;
  const bfloat16 *K[kRB], *V[kRB];
  for (unsigned r = 0; r + 1 < kRB; ++r) {
    K[r] = r < n ? e + 2 * r * kS : Kn;           // a masked slot reads the new row, which is real
    V[r] = r < n ? e + (2 * r + 1) * kS : Vn;
  }
  K[kRB - 1] = Kn;
  V[kRB - 1] = Vn;
#if !ATTN_NULL
  attn_rowb_impl(K, V, qs, oacc, ml, 0x100u | n ATTN_H0_ARG);
#else
  (void)qs; (void)oacc; (void)ml;
#endif
}
}
#endif
