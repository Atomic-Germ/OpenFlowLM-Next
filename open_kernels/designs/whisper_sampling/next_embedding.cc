// SPDX-License-Identifier: MIT
#include <stdint.h>

namespace {
constexpr unsigned columns = 8, result_words = 32, token_tag = 8;
constexpr unsigned vocabulary_size = 51866, rows_per_slab = 32;
constexpr unsigned slab_stride = 40960;
constexpr unsigned width = 1280, piece_bytes = 40;
}

extern "C" void whisper_sampled_embedding_address(const uint32_t* selected,
                                                    const uint32_t* base,
                                                    uint32_t* packets,
                                                    float* choice) {
  unsigned tag = 0;
  bool valid = true;
  for (unsigned col = 0; col < columns; ++col) {
    const unsigned value = selected[col * result_words + token_tag];
    if (!value) continue;
    if (tag || value > vocabulary_size) valid = false;
    tag = value;
  }
  tag = valid ? tag : 0;
  const unsigned token = tag ? tag - 1 : 0;
  choice[0] = static_cast<float>(token);
  choice[1] = __builtin_bit_cast(float, tag);
  const uint32_t low = base[0] + token / rows_per_slab * slab_stride;
  const uint32_t high = base[1] + static_cast<uint32_t>(low < base[0]);

  // Patch BD 2 to the chosen slab and enqueue it on shim MM2S channel 1.
  packets[0] = 0x0011d044;
  packets[1] = low;
  packets[2] = high;
  packets[3] = 0x8001d21c;
  packets[4] = 0x80000002;
  packets[5] = packets[6] = packets[7] = 0;
}

extern "C" void whisper_sampled_embedding_metadata(const uint8_t* weights,
                                                    const float* choice,
                                                    uint32_t* output) {
  constexpr unsigned piece_table = 33600;
  const unsigned tag = __builtin_bit_cast(uint32_t, choice[1]);
  const unsigned row = tag ? (tag - 1) % rows_per_slab : 0;
  const uint32_t valid = tag ? output[width + 32] : 0;
  __builtin_memcpy(output + width, weights + piece_table + row * piece_bytes, piece_bytes);
  output[width + piece_bytes / sizeof(uint32_t)] = tag;
  output[width + piece_bytes / sizeof(uint32_t) + 1] = valid;
  for (unsigned i = width + piece_bytes / sizeof(uint32_t) + 2; i < width + 32; ++i)
    output[i] = 0;
}
