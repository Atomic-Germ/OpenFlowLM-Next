// SPDX-License-Identifier: MIT
#define WHISPER_TIMESTAMP_PADDED_SCORES 1664
#define WHISPER_TIMESTAMP_FIRST_SCORE 157
#define WHISPER_GREEDY_SKIP_UNUSED_MASS
#include "timestamp_choice.cc"

namespace {
#define WHISPER_SUPPRESSION_TABLE_ONLY
#include "suppression.h"

void best_in_block(const float *logits, int first, int low, int high, int &best_id, float &best_score) {
  uint32_t bits = prefix_mask(high - first) & ~prefix_mask(low - first);
  unsigned left = 0, right = sizeof(kSuppressed)/sizeof(kSuppressed[0]);
  while (left < right) {
    const unsigned middle = (left + right) / 2;
    if (kSuppressed[middle] < first)
      left = middle + 1;
    else
      right = middle;
  }
  for (; left < sizeof(kSuppressed)/sizeof(kSuppressed[0]) && kSuppressed[left] < first+32; ++left)
    bits &= ~(1u << (kSuppressed[left] - first));
  if (!bits)
    return;
  accf32 fp32;
  fp32.from_vector(aie::load_v<32>(logits));
  fp32.from_vector(fp32.to_vector<bfloat16>());
  const auto allowed = aie::mask<32>::from_uint32(bits);
  const auto scores = aie::select(aie::broadcast<float,32>(-__builtin_inff()),fp32.to_vector<float>(),allowed);
  const float top = aie::reduce_max(scores);
  if (top >= best_score) {
    const uint32_t ties = (aie::eq(scores,top) & allowed).to_uint32();
    if (ties) {
      const int id = first + __builtin_ctz(ties);
      if (top > best_score || id < best_id) {
        best_id = id;
        best_score = top;
      }
    }
  }
}

}

extern "C" void whisper_choose_greedy(uint32_t *arena, const uint32_t *state, float *winner) {
  constexpr unsigned records = 8 * 144;
  constexpr int kEos = 50257;
  constexpr int kSpectrumBegin = 50208;
  const int count = static_cast<int>(state[3]);
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::store_v(winner, aie::zeros<float,16>());
  if (count < 0) {
    int forced = static_cast<int>(state[count == -2 ? 4 : 5]);
#ifdef WHISPER_GREEDY_AUTO_LANGUAGE
    if (count == -2 && forced < 0) {
      const auto* control_scores = reinterpret_cast<const float*>(arena) + records;
      float best = -__builtin_inff();
      for (int offset = 32; offset < 160; offset += 32)
        best_in_block(control_scores + offset, kSpectrumBegin + offset, 50259, 50359, forced, best);
    }
#endif
    winner[0] = static_cast<float>(forced);
    return;
  }
  const auto *scores = reinterpret_cast<const float *>(arena);
  const auto *spectrum = scores + records;
  int text_id = -1, special_id = -1;
  float text_score = -__builtin_inff(), special_score = -__builtin_inff();
  for (unsigned col = 0; col < 8; ++col) {
    const float *record = scores + col*144;
    for (unsigned slab = 0; slab < 3; ++slab) {
      const int offset = 32*static_cast<int>(record[128+slab]);
      best_in_block(record+32*slab,offset,0,kEos,text_id,text_score);
    }
  }
  for (int offset = 32; offset < 157; offset += 32)
    best_in_block(spectrum+offset,kSpectrumBegin+offset,kEos,kTimestampBegin-1,special_id,special_score);
  uint32_t *meta = arena + records + kPadded;
  meta[0] = state[3];
  meta[1] = state[4];
  meta[2] = state[5];
  meta[3] = state[6];
  meta[4] = state[7];
  meta[5] = text_id;
  meta[6] = special_id;
  meta[7] = __builtin_bit_cast(uint32_t,text_score);
  meta[8] = __builtin_bit_cast(uint32_t,special_score);
  for (unsigned i = 0; i < kPadded/32; ++i)
    meta[16+i] = 0xffffffffu;
  uint32_t details[16];
  whisper_timestamp_choice(arena + records, details);
  winner[0] = static_cast<float>(details[0]);
  winner[1] = __builtin_bit_cast(float,details[2]);
}
