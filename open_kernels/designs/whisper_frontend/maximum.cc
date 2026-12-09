// SPDX-License-Identifier: MIT
#include <aie_api/aie.hpp>

extern "C" void whisper_mel_maximum_init(float *state) {
  aie::store_v(state, aie::zeros<float, 32>());
}

extern "C" void whisper_mel_maximum_update(const float *energy, float *state) {
  auto m = aie::load_v<32>(state);
  for (unsigned i = 0; i < 128; i += 32)
    m = aie::max(m, aie::load_v<32>(energy + i));
  aie::store_v(state, m);
}

extern "C" void whisper_mel_maximum_finish(const float *state, float *column) {
  const auto m = aie::reduce_max(aie::load_v<32>(state));
  aie::store_v(column, aie::broadcast<float, 32>(m));
}
