// SPDX-License-Identifier: MIT
#include "vecmath.h"

#ifndef WHISPER_SAMPLING_DMA_ONLY

namespace {
constexpr int lanes = 32;
constexpr int columns = 8;
constexpr int words = 6528;
constexpr int vocab = 51866;
constexpr int eos = 50257, timestamp = 50365;
constexpr int first_language = 50259, past_language = 50359;
constexpr float absent = -__builtin_inff();

enum Policy { Mode, Count, Last, Previous, Latest, InitialCap, NoSpeech, Language,
              InverseTemp, Unit, UnitTail, DrawMode, DrawKey, DrawLow, DrawHigh };
enum Summary { TextPeak, TextID, TimePeak, TimeID, TimeMass, SpeechScore, LanguagePeak, LanguageID };
enum Result { Token, SelectedLogProbability, NoSpeechProbability, Mass, Peak, Best, TimestampOnly, DeviceDraw };
#ifdef WHISPER_SAMPLING_RESIDENT_HISTORY
constexpr unsigned recurrence = 15, policy_token = 8;
enum Recurrence : unsigned { host_policy, begin_attempt, continue_attempt };
#endif

struct PeakValue {
  float value = absent;
  int token = -1;
};

uint32_t before(int count) {
  if (count <= 0) return 0;
  if (count >= lanes) return 0xffffffffu;
  return (1u << count) - 1;
}

uint32_t within(int first, int past, int at) {
  return before(past - at) & ~before(first - at);
}

void improve(const v32f& v, int first, PeakValue& best) {
  const float peak = aie::reduce_max(v);
  if (peak > best.value) {
    best = {peak, first + __builtin_ctz(aie::eq(v, peak).to_uint32())};
  }
}

void merge(float score, int id, PeakValue& best) {
  if (id >= 0 && (score > best.value || (score == best.value && id < best.token)))
    best = {score, id};
}

__attribute__((noinline))
v32f exp_terms(v32f scores, float peak, float inverse_temp = 1.0f) {
  const auto maximum = aie::broadcast<float, lanes>(peak);
  const auto valid_score = aie::gt(scores, aie::broadcast<float, lanes>(absent));
  // A disabled score must be finite before the BF16-split multiply.
  const auto clean = aie::select(maximum, scores, valid_score);
  const auto minimum = aie::broadcast<float, lanes>(-87.0f);
  const auto delta = aie::max(minimum, fsubN<lanes>(clean, maximum));
  const auto argument = fscaleN<lanes>(delta, inverse_temp);
  const auto valid = valid_score & aie::gt(argument, minimum);
  return aie::select(aie::zeros<float, lanes>(), vexpN<lanes>(aie::max(argument, minimum)), valid);
}

// Materialize one scalar block sum before the next vector exponential.
// No live accumulator vector crosses calls into the transcendental helper.
float sum_blocks(const float* blocks, int count) {
  float sum = 0.0f;
#pragma clang loop unroll(disable)
  for (int index = 0; index < count; ++index)
    sum += blocks[index];
  return sum;
}

struct Selection {
  PeakValue best;
  bool timestamp_only = false;
};

Selection selection(const float* records, bool sot) {
  PeakValue text;
  for (unsigned col = 0; col < columns; ++col) {
    const auto* summary = records + col * lanes;
    merge(summary[TextPeak], static_cast<int>(summary[TextID]), text);
  }
  if (sot) return {text, false};
  const float* times = records + (columns - 1) * lanes;
  const float peak = times[TimePeak];
  const int id = static_cast<int>(times[TimeID]);
  bool only_timestamps = false;
  if (id >= 0) {
    const float gap = text.value - peak;
    only_timestamps = text.token < 0 || gap < 0.0f ||
                      (gap < 8.0f && times[TimeMass] > sexp(gap));
  }
  if (only_timestamps) {
    text = {peak, id};
  } else {
    merge(peak, id, text);
  }
  return {text, only_timestamps};
}

v32f mask_category(v32f scores, int first, bool timestamps_only) {
  if (!timestamps_only) return scores;
  const auto allowed = aie::mask<lanes>::from_uint32(~before(timestamp - first));
  return aie::select(aie::broadcast<float, lanes>(absent), scores, allowed);
}

void rounded(v32f input, float* out) {
  accf32 a;
  a.from_vector(input);
  a.from_vector(a.to_vector<bfloat16>());
  aie::store_v(out, a.to_vector<float>());
}
}

// Philox2x32-10 from Random123. Split the product at 16 bits to keep
// the carry calculation on the AIE's 32-bit scalar path.
extern "C" __attribute__((noinline)) void whisper_sampling_philox_2x32_10(
    uint32_t low, uint32_t high, uint32_t key, float* unit, float* tail) {
  constexpr uint32_t mask = 0xffff;
  constexpr uint32_t multiplier = 0xd256d193;
  constexpr uint32_t key_stride = 0x9e3779b9;
#pragma clang loop unroll(disable)
  for (int round = 0; round < 10; ++round) {
    const uint32_t p0 = (low & mask) * (multiplier & mask);
    const uint32_t p1 = (low & mask) * (multiplier >> 16);
    const uint32_t p2 = (low >> 16) * (multiplier & mask);
    const uint32_t middle = (p0 >> 16) + (p1 & mask) + (p2 & mask);
    const uint32_t upper = (low >> 16) * (multiplier >> 16) + (p1 >> 16) + (p2 >> 16) + (middle >> 16);
    high ^= upper ^ key;
    low = (middle << 16) | (p0 & mask);
    const uint32_t next = high;
    high = low;
    low = next;
    key += key_stride;
  }
  // The 24-bit pieces convert exactly. Form each tail independently
  // before rounding to FP32 so tiny draws near either end survive.
  *unit = static_cast<float>(low >> 8) * 0x1p-24f + static_cast<float>(high >> 8) * 0x1p-48f;
  *tail = static_cast<float>(~low >> 8) * 0x1p-24f + static_cast<float>((~high >> 8) + 1) * 0x1p-48f;
}

extern "C" void whisper_sampling_scan(float* logits, const float* metadata, float* summary, uint32_t* state, int column) {
  const auto* parameters = reinterpret_cast<const uint32_t*>(metadata);
#ifdef WHISPER_SAMPLING_RESIDENT_HISTORY
  // Each attempt starts with an explicit seed and empty history.
  // Continuation packets refresh the suppression mask only.
  if (parameters[recurrence] != continue_attempt)
    aie::store_v(state, aie::load_v<lanes>(parameters));
  const auto* policy = state;
#else
  aie::store_v(state, aie::load_v<lanes>(parameters));
  const auto* policy = parameters;
#endif
  const bool sot = policy[Mode] != 0;
  const int count = policy[Count];
  const bool last = count > 0 && static_cast<int>(policy[Last]) >= timestamp;
  const bool prev = count < 2 || static_cast<int>(policy[Previous]) >= timestamp;
  const int latest = static_cast<int>(policy[Latest]);
  const int cap = static_cast<int>(policy[InitialCap]);
  const int ts_first = latest >= timestamp ? latest + !(last && !prev) : timestamp;
  const int ts_past = last && prev ? timestamp
      : (count == 0 && cap >= 0 && cap < vocab - timestamp - 1 ? timestamp + cap + 1 : vocab);
  const int text_first = last && !prev ? eos : 0;
  const int text_past = count == 0 ? 0 : timestamp;
  const int first = column * words;
  const auto neg = aie::broadcast<float, lanes>(absent);
  PeakValue text, time, language;
  aie::set_rounding(aie::rounding_mode::conv_even);
#pragma clang loop unroll(disable)
  for (int offset = 0; offset < words; offset += lanes) {
    const int at = first + offset;
    uint32_t allowed = before(vocab - at);
    const uint32_t time_bits = sot ? 0 : within(ts_first, ts_past, at);
    const uint32_t text_bits = sot ? allowed : within(text_first, text_past, at);
    if (!sot) allowed &= (text_bits | time_bits) & parameters[lanes + offset / lanes] &
                         ~within(timestamp - 1, timestamp, at);
    rounded(aie::load_v<lanes>(logits + offset), logits + offset);
    const auto scores = aie::select(neg, aie::load_v<lanes>(logits + offset), aie::mask<lanes>::from_uint32(allowed));
    aie::store_v(logits + offset, scores);
    if (text_bits)
      improve(aie::select(neg, scores, aie::mask<lanes>::from_uint32(text_bits)), at, text);
    if (time_bits)
      improve(aie::select(neg, scores, aie::mask<lanes>::from_uint32(time_bits)), at, time);
    if (sot && at < past_language && at + lanes > first_language)
      improve(aie::select(neg, scores, aie::mask<lanes>::from_uint32(within(first_language, past_language, at))), at, language);
  }
  float time_mass = 0.0f;
  if (time.token >= 0) {
    alignas(64) float block_masses[48];
    int size = 0;
    const int begin = (ts_first - first) & ~(lanes - 1);
#pragma clang loop unroll(disable)
    for (int offset = begin; offset < ts_past - first; offset += lanes) {
      const auto x = exp_terms(mask_category(aie::load_v<lanes>(logits + offset), first + offset, true), time.value);
      block_masses[size++] = aie::reduce_add(x);
    }
    time_mass = sum_blocks(block_masses, size);
  }
  const int speech = static_cast<int>(policy[NoSpeech]) - first;
  aie::store_v(summary, aie::zeros<float, lanes>());
  summary[TextPeak] = text.value;
  summary[TextID] = static_cast<float>(text.token);
  summary[TimePeak] = time.value;
  summary[TimeID] = static_cast<float>(time.token);
  summary[TimeMass] = time_mass;
  summary[SpeechScore] = sot && speech >= 0 && speech < words ? logits[speech] : absent;
  summary[LanguagePeak] = language.value;
  summary[LanguageID] = static_cast<float>(language.token);
}

extern "C" void whisper_sampling_mass(const float* logits, const uint32_t* parameters,
                                      const float* statistics, float* masses, int column) {
  const bool sot = parameters[Mode] != 0;
  const float inverse_temp = sot ? 0.0f : __builtin_bit_cast(float, parameters[InverseTemp]);
  const auto pick = selection(statistics, sot);
  const int first = column * words;
  alignas(64) float untempered[words / lanes], tempered[words / lanes];
  int count = 0;
  const bool scale = inverse_temp > 0.0f && inverse_temp != 1.0f;
  const int offset0 = pick.timestamp_only && column == columns - 1 ? (timestamp - first) & ~(lanes - 1) : 0;
  if (pick.best.token >= 0 && (!pick.timestamp_only || column == columns - 1)) {
#pragma clang loop unroll(disable)
    for (int offset = offset0; offset < words; offset += lanes, ++count) {
      const auto logits32 = mask_category(aie::load_v<lanes>(logits + offset), first + offset, pick.timestamp_only);
      untempered[count] = aie::reduce_add(exp_terms(logits32, pick.best.value));
      if (scale)
        tempered[count] = aie::reduce_add(exp_terms(logits32, pick.best.value, inverse_temp));
    }
  }
  aie::store_v(masses, aie::zeros<float, lanes>());
  masses[0] = sum_blocks(untempered, count);
  masses[1] = inverse_temp == 1.0f ? masses[0] : (scale ? sum_blocks(tempered, count) : 0.0f);
  masses[2] = pick.best.value;
  masses[3] = static_cast<float>(pick.best.token);
  masses[4] = pick.timestamp_only ? 1.0f : 0.0f;
  const auto* local = statistics + column * lanes;
  masses[5] = local[SpeechScore];
  masses[6] = local[LanguageID];
}

extern "C" void whisper_sampling_choose(const float* logits, const uint32_t* parameters,
                                        const float* masses, float* result, int column) {
  const bool sot = parameters[Mode] != 0;
  const int first = column * words;
  const float peak = masses[2];
  const int best = static_cast<int>(masses[3]);
  const bool timestamps_only = masses[4] > 0.0f;
  aie::store_v(result, aie::zeros<float, lanes>());
  result[Token] = -1.0f;
  result[Best] = static_cast<float>(best);
  result[TimestampOnly] = timestamps_only ? 1.0f : 0.0f;
  if (best < 0) return;
  float raw_mass = 0.0f, scaled_mass = 0.0f;
  for (unsigned col = 0; col < columns; ++col) {
    raw_mass += masses[col * lanes];
    scaled_mass += masses[col * lanes + 1];
  }
  result[Mass] = raw_mass;
  result[Peak] = peak;
  if (sot) {
    if (column == columns - 1) {
      const int selected = static_cast<int>(parameters[Language]);
      result[Token] = selected >= 0 ? static_cast<float>(selected) : masses[column * lanes + 6];
      const float speech = masses[column * lanes + 5];
      result[NoSpeechProbability] = speech == absent ? 0.0f : sexp(speech - peak) / raw_mass;
    }
    return;
  }
  const float inv_temp = __builtin_bit_cast(float, parameters[InverseTemp]);
  int chosen = -1;
  float unit = __builtin_bit_cast(float, parameters[Unit]);
  float unit_tail = __builtin_bit_cast(float, parameters[UnitTail]);
  const bool device_draw = inv_temp > 0.0f && parameters[DrawMode] == 1;
  if (device_draw)
    whisper_sampling_philox_2x32_10(parameters[DrawLow], parameters[DrawHigh], parameters[DrawKey], &unit, &unit_tail);
  if (inv_temp <= 0.0f || unit_tail <= 0.0f) {
    if (best >= first && best < first + words) chosen = best;
  } else {
    // Use the nearer end of the CDF to avoid losing the low-probability
    // tail while subtracting consecutive masses in FP32.
    const bool reverse = unit >= 0.5f;
    const int direction = reverse ? -1 : 1;
    float target = (reverse ? unit_tail : unit) * scaled_mass;
    int band = reverse ? columns - 1 : 0;
    for (; band >= 0 && band < columns; band += direction) {
      const float mass = masses[band * lanes + 1];
      if (mass > 0.0f && (reverse ? target <= mass : target < mass)) break;
      target -= mass;
    }
    if (band != column) return;
    alignas(64) float weights[lanes];
    int last_eligible = -1;
    const int begin = reverse ? words - lanes : 0;
    const int inc = direction * lanes;
#pragma clang loop unroll(disable)
    for (int offset = begin; offset >= 0 && offset < words && chosen < 0; offset += inc) {
      const auto scores = mask_category(aie::load_v<lanes>(logits + offset), first + offset, timestamps_only);
      const auto term = exp_terms(scores, peak, inv_temp);
      const float total = aie::reduce_add(term);
      if (total <= 0.0f) continue;
      const uint32_t present = aie::gt(term, aie::zeros<float, lanes>()).to_uint32();
      last_eligible = first + offset + (reverse ? __builtin_ctz(present) : 31 - __builtin_clz(present));
      if (reverse ? target > total : target >= total) {
        target -= total;
        continue;
      }
      aie::store_v(weights, term);
      for (int lane = reverse ? lanes - 1 : 0; lane >= 0 && lane < lanes; lane += direction) {
        const float weight = weights[lane];
        if (weight <= 0.0f) continue;
        target -= weight;
        if (reverse ? target <= 0.0f : target < 0.0f) {
          chosen = first + offset + lane;
          break;
        }
      }
    }
    if (chosen < 0) chosen = last_eligible;
  }
  if (chosen >= 0) {
    result[Token] = static_cast<float>(chosen);
#ifdef WHISPER_SAMPLING_RESIDENT_HISTORY
    if (parameters[recurrence] != host_policy)
      result[policy_token] = __builtin_bit_cast(float, static_cast<uint32_t>(chosen + 1));
#endif
    result[SelectedLogProbability] = logits[chosen - first] - peak - slog(raw_mass);
    result[DeviceDraw] = device_draw ? 1.0f : 0.0f;
  }
}
#ifdef WHISPER_SAMPLING_RESIDENT_HISTORY
extern "C" void whisper_sampling_advance(const uint32_t* results, uint32_t* state) {
  if (state[recurrence] == host_policy) return;
  // The chosen column writes token + 1 as a raw word. Other columns
  // have already zeroed their records.
  uint32_t token = 0;
#pragma clang loop unroll(disable)
  for (unsigned col = 0; col < columns; ++col)
    token |= results[col * lanes + policy_token];
  if (!token) return;
  const uint32_t chosen = token - 1;
  ++state[Count];
  state[Previous] = state[Last];
  state[Last] = chosen;
  if (chosen >= timestamp) state[Latest] = chosen;
  if (state[DrawMode] == 1)
    state[DrawHigh] += ++state[DrawLow] == 0;
}
#endif
#else
extern "C" void whisper_sampling_scan(float*, const float*, float* summary, uint32_t*, int) {
  aie::store_v(summary, aie::zeros<float, 32>());
}
extern "C" void whisper_sampling_mass(const float*, const uint32_t*, const float*, float* masses, int) {
  aie::store_v(masses, aie::zeros<float, 32>());
}
extern "C" void whisper_sampling_choose(const float*, const uint32_t*, const float*, float* result, int) {
  aie::store_v(result, aie::zeros<float, 32>());
}
#ifdef WHISPER_SAMPLING_RESIDENT_HISTORY
extern "C" void whisper_sampling_advance(const uint32_t*, uint32_t*) {}
#endif
#endif
