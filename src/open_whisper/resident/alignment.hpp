#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace ow {

using TokenTiming = std::array<size_t, 2>;  // begin and end in PCM samples

// Cross-attention probabilities are laid out [token][head][encoder frame].
// Segment timestamps bound the search. One encoder frame spans 320 samples.
std::vector<TokenTiming> align_tokens(const float *attention, size_t tokens,
                                     size_t heads, size_t frames,
                                     size_t begin_sample, size_t end_sample);

}  // namespace ow
