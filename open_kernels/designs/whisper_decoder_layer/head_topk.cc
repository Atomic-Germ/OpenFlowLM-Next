// SPDX-License-Identifier: MIT
#include "vecmath.h"

namespace {
#ifdef WHISPER_GREEDY_TIMESTAMP_POLICY
#include "suppression.h"
#endif

constexpr unsigned top_k = WHISPER_TOP_K;
constexpr unsigned lanes = 16;
constexpr unsigned band_rows = 128;
constexpr float invalid = -__builtin_inff();

// Retain the best candidates in a min heap. Bands arrive in token order,
// so an equal score can never displace a lower token at the root.
static inline bool worse(float a, float a_id, float b, float b_id) {
  return a < b || (a == b && a_id > b_id);
}

static inline void keep(float *scores, float *ids, float score, float id) {
  unsigned root = 0;
  while (root < top_k / 2) {
    unsigned child = 2 * root + 1;
    const unsigned other = child + 1;
    if (other < top_k && worse(scores[other], ids[other], scores[child], ids[child]))
      child = other;
    if (!worse(scores[child], ids[child], score, id))
      break;
    scores[root] = scores[child];
    ids[root] = ids[child];
    root = child;
  }
  scores[root] = score;
  ids[root] = id;
}
}  // namespace

extern "C" void whisper_head_topk(float *band, float *heap, int32_t first_token) {
#ifndef WHISPER_LAYER_DMA_ONLY
  float *scores = heap;
  float *ids = heap + top_k;
  if (first_token == -1) {
    aie::store_v(scores, aie::broadcast<float, top_k>(invalid));
    aie::store_v(ids, aie::broadcast<float, top_k>(-1.0f));
  } else if (first_token == -2) {
    aie::store_v(band, aie::load_v<top_k>(scores));
    aie::store_v(band + top_k, aie::load_v<top_k>(ids));
    aie::store_v(band + 2 * top_k, aie::zeros<float, top_k>());
    aie::store_v(band + 3 * top_k, aie::zeros<float, top_k>());
  } else {
    for (unsigned i = 0; i < band_rows; i += lanes) {
      const auto threshold = aie::broadcast<float, lanes>(scores[0]);
      const auto values = aie::load_v<lanes>(band + i);
      unsigned selected = aie::lt(threshold, values).to_uint32();
      while (selected) {
        const unsigned lane = __builtin_ctz(selected);
        selected &= selected - 1;
        const unsigned id = first_token + i + lane;
        const float score = band[i + lane];
#ifdef WHISPER_GREEDY_TIMESTAMP_POLICY
        if (id < 50257 && score > scores[0] && !suppress_token(id))
#else
        if (id < WHISPER_VOCAB && score > scores[0])
#endif
          keep(scores, ids, score, static_cast<float>(id));
      }
    }
  }
#else
  if (first_token == -2)
    for (unsigned i = 0; i < band_rows; i += top_k)
      aie::store_v(band + i, aie::zeros<float, top_k>());
#endif
}
