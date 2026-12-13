// Split-down sandwich post norm: t = norm(a + b) * w, emitting fp32 half i, where
// a and b are the two K pieces' down outputs (the down GEMV ran in pieces, and the
// sandwich post-FFN norm must see their SUM, not piece 1 alone). Elements are LN_N*2
// bytes: a and b as two fp32 halves each, w bf16[LN_N], y_i one fp32 half. One entry
// per TU, as ln_nr32.cc. The reduction is over the summed vector, in the same order
// and rounding as ln_nr32 over a premade sum.
#include "ln.h"

extern "C" {
void ln_nr32x(const float *__restrict a0, const float *__restrict a1,
              const float *__restrict b0, const float *__restrict b1,
              const bfloat16 *__restrict w, float *__restrict y, int32_t i) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  accf32 ss = aie::zeros<accfloat, kV>();
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < kN; j += kV) {
    const float *ap = (j < kHalf) ? (a0 + j) : (a1 + (j - kHalf));
    const float *bp = (j < kHalf) ? (b0 + j) : (b1 + (j - kHalf));
    const v32f s = fadd32(aie::load_v<kV>(ap), aie::load_v<kV>(bp));
    v32b h, l;
    split32(s, h, l);
    ss = aie::mac(ss, h, h);
    ss = aie::mac(ss, h, l);
    ss = aie::mac(ss, h, l);
  }
  const float inv = srsqrt(aie::reduce_add(ss.template to_vector<float>()) * (1.0f / kN) + LN_EPS);
  const float *x = i ? a1 : a0;
  const float *y_ = i ? b1 : b0;
  const bfloat16 *wh = w + (i ? kHalf : 0);
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < kHalf; j += kV) {
    const v32f s = fadd32(aie::load_v<kV>(x + j), aie::load_v<kV>(y_ + j));
    const v32f t = mul3bv_32(s, aie::load_v<kV>(wh + j));
    const v32f o = mul3_32(t, aie::broadcast<float, kV>(inv));
    aie::store_v(y + j, o);
  }
}
}
