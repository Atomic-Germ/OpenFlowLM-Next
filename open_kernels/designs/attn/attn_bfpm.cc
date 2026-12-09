// attn_meta, and the walk's shape: pos / 8 whole blocks, then the block holding pos (pb[4], pb[6]).
#include "attn_kvbfp.h"
extern "C" {
void attn_bfpm(const uint8_t *__restrict m0, const uint8_t *__restrict m1 ATTN_PTAB2_PARM, bfloat16 *__restrict qn,
               bfloat16 *__restrict kn, float *__restrict cs, int32_t *__restrict pb) {
  attn_meta_impl(m0, m1 ATTN_PTAB2_ARG, qn, kn, cs, pb);
  pb[4] = (int32_t)((uint32_t)pb[0] >> 3);
  pb[6] = 1;
  pb[7] = 0;
}
}
