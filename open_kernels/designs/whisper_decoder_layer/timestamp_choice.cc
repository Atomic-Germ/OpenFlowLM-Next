// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr int kTimestampBegin = 50365;
constexpr int kTimestampCount = 1501;
constexpr int kLanes = 32;
#ifndef WHISPER_TIMESTAMP_PADDED_SCORES
#define WHISPER_TIMESTAMP_PADDED_SCORES 1536
#endif
constexpr int kPadded = WHISPER_TIMESTAMP_PADDED_SCORES;
#ifndef WHISPER_TIMESTAMP_FIRST_SCORE
#define WHISPER_TIMESTAMP_FIRST_SCORE 0
#endif
constexpr int kFirstScore = WHISPER_TIMESTAMP_FIRST_SCORE;

uint32_t prefix_mask(int count) {
  if (count <= 0)
    return 0;
  if (count >= kLanes)
    return 0xffffffffu;
  return (1u << count) - 1;
}

float rounded_score(uint32_t bits) {
  // Round to BF16, then retain its exact FP32 representation. The caller
  // passes finite scores or negative infinity for suppressed candidates.
  const uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
  return __builtin_bit_cast(float, (bits + bias) & 0xffff0000u);
}
}  // namespace

extern "C" void whisper_timestamp_choice(uint32_t *arena, uint32_t *output) {
  auto *scores = reinterpret_cast<float *>(arena);
  const uint32_t *parameters = arena + kPadded;
  const uint32_t *allowed = parameters + 16;
  const int count = static_cast<int>(parameters[0]);
  const bool last_timestamp = count > 0 && static_cast<int>(parameters[1]) >= kTimestampBegin;
  const bool previous_timestamp = count < 2 || static_cast<int>(parameters[2]) >= kTimestampBegin;
  const int latest = static_cast<int>(parameters[3]);
  const int initial_cap = static_cast<int>(parameters[4]);
  const float absent = -__builtin_inff();

  int first = 0, past = kTimestampCount;
  if (latest >= kTimestampBegin)
    first = latest - kTimestampBegin + ((last_timestamp && !previous_timestamp) ? 0 : 1);
  if (count == 0 && initial_cap >= 0 && initial_cap < past - 1)
    past = initial_cap + 1;
  if (last_timestamp && previous_timestamp)
    past = 0;

  int other = static_cast<int>(parameters[6]);
  float other_score = rounded_score(parameters[8]);
  if (count == 0) {
    other = -1;
    other_score = absent;
  } else if (!(last_timestamp && !previous_timestamp)) {
    const float text_score = rounded_score(parameters[7]);
    const int text_id = static_cast<int>(parameters[5]);
    if (text_score > other_score || (text_score == other_score && text_id < other)) {
      other = text_id;
      other_score = text_score;
    }
  }
  aie::set_rounding(aie::rounding_mode::conv_even);
  const auto hidden = aie::broadcast<float, kLanes>(absent);
  float timestamp_score = absent;
  int timestamp = -1;
#ifdef WHISPER_GREEDY_SKIP_UNUSED_MASS
  const int score_begin = first < past ? (kFirstScore + first) / kLanes * kLanes : 0;
  const int score_end = first < past ? kFirstScore + past : 0;
#else
  constexpr int score_begin = 0, score_end = kPadded;
#endif
#pragma clang loop unroll(disable)
  for (int base = score_begin; base < score_end; base += kLanes) {
    const uint32_t bits = prefix_mask(kFirstScore + past - base) & ~prefix_mask(kFirstScore + first - base) & allowed[base/kLanes];
    const auto valid = aie::mask<kLanes>::from_uint32(bits);
    accf32 fp32;
    fp32.from_vector(aie::load_v<kLanes>(scores + base));
    fp32.from_vector(fp32.to_vector<bfloat16>());
    const auto logits = aie::select(hidden, fp32.to_vector<float>(), valid);
    aie::store_v(scores + base, logits);
    const float local = aie::reduce_max(logits);
    if (local > timestamp_score) {
      timestamp_score = local;
      timestamp = kTimestampBegin - kFirstScore + base + __builtin_ctz((aie::eq(logits, local) & valid).to_uint32());
    }
  }
  float mass = 0.f, threshold = 0.f;
  bool prefer_timestamp = false;
  if (timestamp >= 0) {
    const float gap = other_score - timestamp_score;
#ifdef WHISPER_GREEDY_SKIP_UNUSED_MASS
    // Compute the mass only when neither the timestamp peak nor the
    // maximum possible timestamp mass has settled the comparison.
    prefer_timestamp = other_score == absent || gap < 0.0f;
    const bool need_mass = !prefer_timestamp && gap < 8.0f;
#else
    constexpr bool need_mass = true;
#endif
    if (need_mass) {
      const auto max_logit = aie::broadcast<float, kLanes>(timestamp_score);
      accf32 total = aie::zeros<accfloat, kLanes>();
#pragma clang loop unroll(disable)
      for (int base = score_begin; base < score_end; base += kLanes) {
        const auto logits = aie::load_v<kLanes>(scores + base);
        const auto terms = vexpN<kLanes>(fsubN<kLanes>(logits, max_logit));
        total = aie::add(total, aie::select(aie::zeros<float, kLanes>(), terms, aie::lt(hidden, logits)));
      }
      mass = aie::reduce_add(total.to_vector<float>());
      // Above log(1501), the normalized timestamp mass cannot win.
      threshold = gap >= 8.0f ? 4096.0f : sexp(gap);
      prefer_timestamp = other_score == absent || mass > threshold;
    }
  }
  const bool emit_timestamp = timestamp >= 0 && (prefer_timestamp || timestamp_score > other_score);
  const int chosen = emit_timestamp ? timestamp : (other_score == absent ? 0 : other);
  output[0] = static_cast<uint32_t>(chosen);
  output[1] = static_cast<uint32_t>(timestamp);
  output[2] = __builtin_bit_cast(uint32_t, emit_timestamp ? timestamp_score : other_score);
  output[3] = __builtin_bit_cast(uint32_t, mass);
  output[4] = __builtin_bit_cast(uint32_t, threshold);
  for (unsigned i = 5; i < 16; ++i)
    output[i] = 0;
}
