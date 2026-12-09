#include "alignment.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ow {
namespace {

constexpr size_t frame_samples = 320;

size_t reflect(int position, int frames) {
  if (frames == 1) return 0;
  const int period = 2 * (frames - 1);
  const int folded = (position % period + period) % period;
  return static_cast<size_t>(std::min(folded, period - folded));
}

// Whisper aligns a median-filtered mean of per-head cross-attention z-scores.
std::vector<float> alignment_scores(const float *attention, size_t tokens,
                                   size_t heads, size_t stride, size_t first,
                                   size_t frames) {
  std::vector<float> scores(tokens * frames, 0.0f);
  std::vector<double> mean(frames), inv_stddev(frames);
  std::vector<float> normalized(frames);
  for (size_t head = 0; head < heads; ++head) {
    const auto row = [&](size_t token) {
      return attention + (token * heads + head) * stride + first;
    };
    for (size_t f = 0; f < frames; ++f) {
      double total = 0.0, squares = 0.0;
      for (size_t t = 0; t < tokens; ++t) {
        const double value = row(t)[f];
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Whisper alignment weight");
        total += value;
        squares += value * value;
      }
      mean[f] = total / tokens;
      const double variance = squares / tokens - mean[f] * mean[f];
      inv_stddev[f] = variance > 1.0e-12 ? 1.0 / std::sqrt(variance) : 0.0;
    }
    for (size_t t = 0; t < tokens; ++t) {
      const auto *values = row(t);
      for (size_t f = 0; f < frames; ++f)
        normalized[f] = static_cast<float>((values[f] - mean[f]) * inv_stddev[f]);
      for (size_t f = 0; f < frames; ++f) {
        std::array<float, 7> window;
        for (int i = 0; i < 7; ++i)
          window[i] = normalized[reflect(static_cast<int>(f) + i - 3, static_cast<int>(frames))];
        std::nth_element(window.begin(), window.begin() + 3, window.end());
        scores[t * frames + f] += window[3];
      }
    }
  }
  return scores;
}

std::vector<size_t> token_starts(const std::vector<float> &scores, size_t tokens, size_t frames) {
  enum Move : uint8_t { diagonal, up, left };
  const float unreachable = -std::numeric_limits<float>::infinity();
  std::vector<Move> path(tokens * frames);
  std::vector<float> prev(frames + 1, unreachable), curr(frames + 1, unreachable);
  prev[0] = 0.0f;
  for (size_t t = 0; t < tokens; ++t) {
    for (size_t f = 0; f < frames; ++f) {
      float best = prev[f];
      Move direction = diagonal;
      if (prev[f + 1] > best) {
        best = prev[f + 1];
        direction = up;
      }
      if (curr[f] > best) {
        best = curr[f];
        direction = left;
      }
      const size_t i = t * frames + f;
      path[i] = direction;
      curr[f + 1] = best + scores[i];
    }
    prev.swap(curr);
    curr[0] = unreachable;
  }
  std::vector<size_t> starts(tokens);
  size_t t = tokens - 1, f = frames - 1;
  for (;;) {
    starts[t] = f;
    if (t == 0 && f == 0) break;
    const Move direction = path[t * frames + f];
    if (direction != left) --t;
    if (direction != up) --f;
  }
  return starts;
}

}  // namespace

std::vector<TokenTiming> align_tokens(const float *attention, size_t tokens,
                                     size_t heads, size_t frames,
                                     size_t begin_sample, size_t end_sample) {
  if (tokens == 0) return {};
  if (!attention || heads == 0 || frames == 0 || end_sample < begin_sample)
    throw std::runtime_error("invalid Whisper alignment geometry");
  const size_t first = std::min(begin_sample / frame_samples, frames - 1);
  const size_t limit = std::min((end_sample + frame_samples - 1) / frame_samples, frames);
  if (limit <= first || tokens == 1)
    return std::vector<TokenTiming>(tokens, {begin_sample, end_sample});
  const auto scores = alignment_scores(attention, tokens, heads, frames, first, limit - first);
  const auto starts = token_starts(scores, tokens, limit - first);
  std::vector<TokenTiming> timing(tokens);
  size_t previous = begin_sample;
  for (size_t t = 0; t < tokens; ++t) {
    const size_t end = t + 1 == tokens ? end_sample
        : std::clamp((first + starts[t + 1]) * frame_samples, previous, end_sample);
    timing[t] = {previous, end};
    previous = end;
  }
  return timing;
}

}  // namespace ow
