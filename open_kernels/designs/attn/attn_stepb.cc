// One call, ATTN_RB cached rows. IRON hands each acquired fifo element to the kernel
// as its own argument, so the pointers are gathered back into an array here.
#include "attn.h"
extern "C" {
#if ATTN_KVH == 1 && ATTN_RB == 4
// one kv head: each cached row is ONE element, [K_t | V_t]
void attn_stepb(const bfloat16 *__restrict R0, const bfloat16 *__restrict R1,
                const bfloat16 *__restrict R2, const bfloat16 *__restrict R3,
                const ATTN_QT *__restrict qs, float *__restrict oacc, float *__restrict ml,
                int32_t *__restrict pb ATTN_H0_PARM) {
  const bfloat16 *K[4] = {R0, R1, R2, R3};
  const bfloat16 *V[4] = {R0 + kHD, R1 + kHD, R2 + kHD, R3 + kHD};
#elif ATTN_KVH == 1 && ATTN_RB == 2
void attn_stepb(const bfloat16 *__restrict R0, const bfloat16 *__restrict R1,
                const ATTN_QT *__restrict qs, float *__restrict oacc, float *__restrict ml,
                int32_t *__restrict pb ATTN_H0_PARM) {
  const bfloat16 *K[2] = {R0, R1};
  const bfloat16 *V[2] = {R0 + kHD, R1 + kHD};
#elif ATTN_RB == 4
void attn_stepb(const bfloat16 *__restrict K0, const bfloat16 *__restrict V0,
                const bfloat16 *__restrict K1, const bfloat16 *__restrict V1,
                const bfloat16 *__restrict K2, const bfloat16 *__restrict V2,
                const bfloat16 *__restrict K3, const bfloat16 *__restrict V3,
                const ATTN_QT *__restrict qs, float *__restrict oacc, float *__restrict ml,
                int32_t *__restrict pb ATTN_H0_PARM) {
  const bfloat16 *K[4] = {K0, K1, K2, K3};
  const bfloat16 *V[4] = {V0, V1, V2, V3};
#elif ATTN_RB == 2
void attn_stepb(const bfloat16 *__restrict K0, const bfloat16 *__restrict V0,
                const bfloat16 *__restrict K1, const bfloat16 *__restrict V1,
                const ATTN_QT *__restrict qs, float *__restrict oacc, float *__restrict ml,
                int32_t *__restrict pb ATTN_H0_PARM) {
  const bfloat16 *K[2] = {K0, K1};
  const bfloat16 *V[2] = {V0, V1};
#else
#error "attn_stepb.cc: ATTN_RB must be 2 or 4"
#endif
#if ATTN_BLOCK_WIN
  // a window block: the real rows left are pos - (rows already taken); the rest is padding
  const int32_t left = pb[0] - pb[2];
#endif
  pb[2] += (int32_t)kRB;
#if !ATTN_NULL
#if ATTN_BLOCK_WIN
  if (left <= 0) return;       // position 0's all-padding block: nothing to add
  const unsigned m_lo = left < (int32_t)kRB ? (unsigned)left : kRB, m_hi = kRB;
#endif
#if ATTN_BLOCK_ONLY
  const unsigned nv = kRB;     // a full block off the fifo: every slot is a real cached row
#endif
#ifdef ATTN_REPEAT
  for (int rep = 0; rep < ATTN_REPEAT; ++rep)    // PROBE ONLY: compute the block again, prices pure compute
#endif
  attn_rowb_impl(K, V, qs, oacc, ml ATTN_NV_ARG ATTN_H0_ARG);
#else
  (void)K; (void)V; (void)qs; (void)oacc; (void)ml;   // the probe covers the block path too
#endif
}
}
