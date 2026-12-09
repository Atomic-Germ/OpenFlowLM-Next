// Test-only steps around attn_kvbfp.h for kvbfp_probe.py: the inputs arrive packed, the state leaves packed.
#include "attn_kvbfp.h"
static constexpr unsigned kCB = 4 * kHD + 4 * kRot;   // consts: qn | kn (bf16) | cs (f32 ROT) | pb (int32 x 8)
extern "C" {
#if KVBT_STEP == 1
void kvbt_pre(const uint8_t *__restrict x0, const uint8_t *__restrict x1, const uint8_t *__restrict xk,
              const uint8_t *__restrict xv, const uint8_t *__restrict cst, uint8_t *__restrict qa, uint8_t *__restrict rec, float *__restrict tmp,
              float *__restrict oacc, float *__restrict ml, int32_t *__restrict pb, uint8_t *__restrict y) {
  uint8_t *dbg = y + ((kNHL * kHD * 2 + kRec + kQT + 128 + 63) & ~63u);   // vector stores need 64-byte alignment
  const bfloat16 *qn = (const bfloat16 *)cst, *kn = qn + kHD;
  const float *cs = (const float *)(cst + 4 * kHD);
  for (unsigned i = 0; i < 8; ++i) pb[i] = ((const int32_t *)(cst + kCB))[i];
  kvb_q_impl((const float *)x0, qn, cs, qa, oacc, 0, 0);
  kvb_q_impl((const float *)x1, qn, cs, qa, oacc, 1, 0);
  kvb_k_impl((const float *)xk, kn, cs, tmp, rec, 0);
  kvb_v_impl((const float *)xv, rec, 0);
  kvb_init_impl(oacc, ml);
  // what the kernels quantized, for the checker: q heads (f32), the k and v rows (bf16)
  norm_rope((const float *)x0, qn, cs, (float *)dbg);
  norm_rope((const float *)x1, qn, cs, (float *)dbg + kHD);
  norm_rope((const float *)xk, kn, cs, tmp);
  to_bf16_hd(tmp, (bfloat16 *)(dbg + 16 * kHD));
  rms_to_bf16_hd((const float *)xv, (bfloat16 *)(dbg + 18 * kHD));
}
#elif KVBT_STEP == 2
void kvbt_post(const float *__restrict oacc, const float *__restrict ml, const uint8_t *__restrict qa,
               const uint8_t *__restrict rec, uint8_t *__restrict y) {
  kvb_fin_impl(oacc, ml, (bfloat16 *)y, 0);
  uint8_t *p = y + kNHL * kHD * 2;
  for (unsigned j = 0; j < kRec; j += 4) *(uint32_t *)(p + j) = *(const uint32_t *)(rec + j);
  p += kRec;
  for (unsigned j = 0; j < kQT; j += 4) *(uint32_t *)(p + j) = *(const uint32_t *)(qa + j);
  p += kQT;
  for (unsigned j = 0; j < 32; ++j) ((float *)p)[j] = ml[j];
}
#endif
}
