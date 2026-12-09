// Token `tok`'s K-wide bf16 activation into the 2-token table (gptoss/gx_rows.h's layout) for the two-row head.
#include "lm_head_q8.h"
#include "../gptoss/gx_rows.h"

#if LMHEAD_ROWS == 4
// gx_prep2_tok for the 4-token table: the same block quantisation, each (block, octet) holding four tokens' 8 values.
__attribute__((noinline)) static void prep4_tok(const bfloat16 *__restrict xp, uint8_t *__restrict tab, unsigned tok) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const unsigned NB = kK / 32;
  int16_t *__restrict xg = (int16_t *)tab;
  int32_t *__restrict sh = (int32_t *)(tab + 8 * kK + tok * 4 * NB);
  const aie::vector<uint8_t, 64> absmask = gemv_q4_absmask();
#pragma clang loop unroll(disable)
  for (unsigned kb = 0; kb < NB; ++kb) {
    const aie::vector<bfloat16, 32> xv = aie::load_v<32>(xp + kb * 32);
    const aie::vector<int16_t, 32> ab =
        aie::bit_and(xv.template cast_to<uint8_t>(), absmask).template cast_to<int16_t>();
    const int mx = aie::reduce_max(ab);
    int s = 141 - (mx >> 7);
    if (s > 126) s = 126;
    sh[kb] = s;
    const aie::vector<bfloat16, 32> sc =
        aie::broadcast<int16_t, 32>((int16_t)((127 + s) << 7)).template cast_to<bfloat16>();
    const aie::accum<accfloat, 32> a = aie::mul(xv, sc);
    const aie::vector<int16_t, 32> r = aie::to_fixed<int16_t>(a, 0);
#pragma clang loop unroll(full)
    for (unsigned oc = 0; oc < 4; ++oc) aie::store_v(xg + (kb * 4 + oc) * 32 + tok * 8, r.template extract<8>(oc));
  }
}
#endif

extern "C" {
#if LMHEAD_ROWS == 4
void lm_head_prep4(const bfloat16 *__restrict x, uint8_t *__restrict tab, int tok) { prep4_tok(x, tab, (unsigned)tok); }
#else
void lm_head_prep2(const bfloat16 *__restrict x, uint8_t *__restrict tab, int tok) {
  gx_prep2_tok<false>(x, tab, kK, (unsigned)tok, 0, kK / 32);
}
#endif
}
