// SPDX-License-Identifier: MIT
// Chebyshev interpolation of -u*Phi(-u), u=abs(x), on [0, 2.5] and [2.5, 5].
// The tables give the degree-eight monomial coefficients in descending order
// after each interval is mapped onto [-1, 1]. Above 5 the correction is zero.
#pragma once
#include "vecmath.h"

namespace whisper_gelu {
constexpr unsigned lanes = 32;
constexpr float near_coeff[] = {
    0.0033893531088f, 0.00019927897058f, -0.024873778543f, 0.020186945431f,
    0.08334263561f, -0.18149833497f, 0.062443423317f, 0.15335226352f, -0.13206221708f};
constexpr float far_coeff[] = {
    0.00019238090882f, -0.00024988184916f, -0.00059626080821f, 0.0021665222971f,
    -0.0037044625877f, 0.0043003967953f, -0.003322887382f, 0.0015445481345f, -0.0003315648195f};

inline v32f gelu32(const v32f &x) {
  const auto zero = aie::zeros<float, lanes>();
  const auto u = aie::abs(x);
  const auto far = aie::ge(u, aie::broadcast<float, lanes>(2.5f));
  const auto bound = aie::broadcast<float, lanes>(5.0f);
  const auto t = fsubN<lanes>(fscaleN<lanes>(aie::min(u, bound), 0.8f),
                             aie::select(aie::broadcast<float, lanes>(1.0f),
                                         aie::broadcast<float, lanes>(3.0f), far));
  v32b th, tl;
  splitN<lanes>(t, th, tl);
  auto p = aie::select(aie::broadcast<float, lanes>(near_coeff[0]),
                       aie::broadcast<float, lanes>(far_coeff[0]), far);
#pragma clang loop unroll(disable)
  for (unsigned i = 1; i < sizeof(near_coeff) / sizeof(near_coeff[0]); ++i) {
    v32b ph, pl;
    splitN<lanes>(p, ph, pl);
    accf32 sum;
    sum.from_vector(aie::select(aie::broadcast<float, lanes>(near_coeff[i]),
                                 aie::broadcast<float, lanes>(far_coeff[i]), far));
    sum = aie::mac(sum, ph, th);
    sum = aie::mac(sum, ph, tl);
    sum = aie::mac(sum, pl, th);
    p = sum.to_vector<float>();
  }
  return faddN<lanes>(aie::max(x, zero), aie::select(p, zero, aie::ge(u, bound)));
}
}  // namespace whisper_gelu
