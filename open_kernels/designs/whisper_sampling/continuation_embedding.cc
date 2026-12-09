// SPDX-License-Identifier: MIT
#include <stdint.h>

extern "C" void whisper_sampled_head_address(const uint32_t* previous, uint32_t* packet,
                                              uint32_t* state) {
  unsigned token_tag = 0;
  for (unsigned column = 0; column < 8; ++column) {
    const unsigned tag = previous[column * 32 + 8];
    if (tag > 51866 || (tag && token_tag)) {
      token_tag = 0;
      break;
    }
    if (tag) token_tag = tag;
  }
  const unsigned token = token_tag ? token_tag - 1 : 0;
  state[0] = 1;
  state[1] = __builtin_bit_cast(uint32_t, static_cast<float>(token));
  state[2] = token_tag;
  const uint32_t lo = previous[1282] + (token / 32) * 40960;
  const uint32_t hi = previous[1283] + static_cast<uint32_t>(lo < previous[1282]);
  // The prior selection's padding carries the aperture address and shim commands.
  packet[0] = previous[1284];
  packet[1] = lo;
  packet[2] = hi | previous[1285];
  packet[3] = previous[1286];
  packet[4] = previous[1287];
  for (unsigned i = 5; i < 128; ++i) packet[i] = 0;
}

extern "C" void whisper_sampled_head_apply(float* position, uint32_t* state) {
  if (state[0]) {
    position[1280] = __builtin_bit_cast(float, state[1]);
    state[0] = 0;
  }
}
