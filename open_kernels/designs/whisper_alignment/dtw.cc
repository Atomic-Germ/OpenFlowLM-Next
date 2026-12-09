// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
constexpr unsigned lanes = 16;
constexpr unsigned width = 464; // 448 token lanes and an aligned boundary
constexpr unsigned stride = width + lanes;
constexpr unsigned chunk = 8;
constexpr float unreachable = -1.0e20f;
enum Move : uint16_t { diagonal, up, left };
}

extern "C" void whisper_dtw_start(const float *parameters, float *states, int32_t *cursor,
                                  int32_t *starts) {
  const auto* geometry = reinterpret_cast<const int32_t*>(parameters);
  const auto missing = aie::broadcast<float, lanes>(unreachable);
  for (unsigned i = 0; i < 3 * stride; i += lanes) aie::store_v(states + i, missing);
  for (unsigned i = 0; i < width; i += lanes) aie::store_v(starts + i, aie::broadcast<int32_t, lanes>(-1));
  states[lanes] = 0.0f;
  cursor[0] = 0;
  cursor[1] = geometry[0] - 1;
  cursor[2] = geometry[1] - 1;
  cursor[3] = (geometry[0] + lanes) & ~(lanes - 1);
  cursor[4] = geometry[2];
}

// Each anti-diagonal depends only on the previous two. This keeps the
// three paths in registers and retains diagonal, up, left tie priority.
extern "C" void whisper_dtw_diagonal(const float *score, float *states, int32_t *cursor,
                                     uint16_t *path, int32_t row) {
  const int phase = cursor[0];
  const int previous = phase == 2 ? 0 : phase + 1;
  const int next = previous == 2 ? 0 : previous + 1;
  const float* d = states + phase * stride + lanes;
  const float* p = states + previous * stride + lanes;
  float* destination = states + next * stride + lanes;
  const unsigned active = static_cast<unsigned>(cursor[3]);
  const auto want_up = aie::broadcast<uint16_t, lanes>(up);
  const auto want_left = aie::broadcast<uint16_t, lanes>(left);
  const auto want_diagonal = aie::zeros<uint16_t, lanes>();

#pragma clang loop unroll(disable)
  for (unsigned lane = 0; lane < active; lane += lanes) {
    const auto stepped = aie::load_unaligned_v<lanes>(d + lane - 1);
    const auto above = aie::load_unaligned_v<lanes>(p + lane - 1);
    const auto beside = aie::load_v<lanes>(p + lane);
    const auto use_up = aie::gt(above, stepped);
    const auto best = aie::select(stepped, above, use_up);
    const auto use_left = aie::gt(beside, best);
    const auto value = faddN<lanes>(aie::select(best, beside, use_left),
                                  aie::load_v<lanes>(score + lane));
    aie::store_v(destination + lane, value);
    const auto move = aie::select(aie::select(want_diagonal, want_up, use_up), want_left, use_left);
    aie::store_v(path + row * width + lane, move);
  }
  cursor[0] = previous;
}

extern "C" void whisper_dtw_trace(const uint16_t *path, int32_t *cursor, int32_t *starts,
                                 int32_t block) {
  int token = cursor[1], frame = cursor[2];
  for (int row = chunk - 1; row >= 0 && token >= 0; --row) {
    if (block * chunk + row != token + frame) continue;
    starts[token] = frame;
    if (token == 0 && frame == 0) break;
    const uint16_t move = path[row * width + token + 1];
    token -= move != left;
    frame -= move != up;
  }
  cursor[1] = token;
  cursor[2] = frame;
}

extern "C" void whisper_dtw_result(const int32_t *starts, int32_t *output) {
  for (unsigned i = 0; i < width; i += lanes) aie::store_v(output + i, aie::load_v<lanes>(starts + i));
}


extern "C" void whisper_dtw_skew_bounds(const float* metadata, int32_t* counts) {
  const auto* geometry = reinterpret_cast<const int32_t*>(metadata);
  counts[0] = geometry[2];
  counts[1] = geometry[3];
}
