// SPDX-License-Identifier: MIT
#include "vecmath.h"

extern "C" void whisper_alignment_diagonals(const float* rows, const float* metadata,
                                               float* output, int stripe, int block) {
  constexpr int stripe_width = 8, chunk = 8, frames_per_row = 1504;
  constexpr int lanes = 32;
  const auto* geometry = reinterpret_cast<const int32_t*>(metadata);
  const int tokens = geometry[0], frames = geometry[1];
  const int first_token = stripe * stripe_width, first_diagonal = block * chunk;
  const auto padding = aie::broadcast<float, lanes>(-1.0e20f);
  for (unsigned i = 0; i < stripe_width * chunk; i += lanes)
    aie::store_v(output + i, padding);

  for (int column = 0; column < stripe_width; ++column) {
    const int token = first_token + column;
    if (token >= tokens) break;
    const int first_frame = first_diagonal - token;
    const int begin = first_frame < 0 ? -first_frame : 0;
    const int limit = frames - first_frame < chunk ? frames - first_frame : chunk;
    const auto* source = rows + column * frames_per_row;
    for (int row = begin; row < limit; ++row)
      output[row * stripe_width + column] = source[first_frame + row];
  }
}
