// SPDX-License-Identifier: MIT
#include "vecmath.h"

extern "C" void whisper_dft_power(const float *spectrum, bfloat16 *power) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  constexpr unsigned stride = 256, valid = 201, lanes = 32;
  for (unsigned i = 0; i < stride; i += lanes) {
    if (i >= valid) {
      aie::store_v(power + i, aie::zeros<bfloat16, lanes>());
    } else {
      v32b re, re_low, im, im_low;
      split32(aie::load_v<lanes>(spectrum + i), re, re_low);
      split32(aie::load_v<lanes>(spectrum + stride + i), im, im_low);
      auto magnitude = aie::mul(re, re);
      magnitude = aie::mac(magnitude, im, im);
      magnitude = aie::mac(magnitude, re, re_low);
      magnitude = aie::mac(magnitude, im, im_low);
      magnitude = aie::mac(magnitude, re, re_low);
      magnitude = aie::mac(magnitude, im, im_low);
      // The DFT matrix supplies exactly zero in the unused lanes of its
      // final tile, so those spectra are already zero here.
      aie::store_v(power + i, magnitude.to_vector<bfloat16>());
    }
  }
}
