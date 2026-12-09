// One 64-wide Whisper decoder head. Q and the output stay FP32. K and V
// arrive in 32-row BF16 blocks, with FP32 online softmax state between blocks.
#include "vecmath.h"

namespace {
constexpr unsigned lanes = 32;
constexpr unsigned width = 64;
constexpr unsigned block_rows = 32;
constexpr unsigned kv_rows = 47 * block_rows;
constexpr float masked_score = -1.0e30f;
constexpr float scale = 0.125f;
}

#ifdef WHISPER_ATTN_INIT
extern "C" void whisper_decode_attn_init(const float *__restrict query,
                                          bfloat16 *__restrict q_split,
                                          float *__restrict sum,
                                          float *__restrict state,
                                          int32_t *__restrict control) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned col = 0; col < width; col += lanes) {
    v32b hi, lo;
    split32(aie::load_v<lanes>(query + col), hi, lo);
    aie::store_v(q_split + col, aie::mul(hi, (bfloat16)scale).to_vector<bfloat16>());
    aie::store_v(q_split + width + col, aie::mul(lo, (bfloat16)scale).to_vector<bfloat16>());
    aie::store_v(sum + col, aie::zeros<float, lanes>());
  }
  state[0] = masked_score;
  state[1] = 0.0f;
  state[2] = query[width];
  state[3] = query[width];
  control[0] = static_cast<int32_t>(query[width + 1]);
}

#endif

#ifdef WHISPER_ATTN_BLOCK
extern "C" void whisper_decode_attn_block(const bfloat16 *__restrict block,
                                           const bfloat16 *__restrict q_split,
                                           float *__restrict sum,
                                           float *__restrict state,
                                           float *__restrict history, int block_index) {
  auto *record = history + block_index * block_rows;
  const unsigned remaining = static_cast<unsigned>(state[2]);
  if (remaining == 0) {
    aie::store_v(record, aie::broadcast<float, lanes>(masked_score));
    return;
  }
  const unsigned valid = remaining < block_rows ? remaining : block_rows;
  state[2] = static_cast<float>(remaining - valid);
  alignas(64) float scores[block_rows];
  const auto q0 = aie::load_v<lanes>(q_split);
  const auto q1 = aie::load_v<lanes>(q_split + lanes);
  const auto q0_lo = aie::load_v<lanes>(q_split + width);
  const auto q1_lo = aie::load_v<lanes>(q_split + width + lanes);
#pragma clang loop unroll(disable)
  for (unsigned row = 0; row < block_rows; ++row) {
    const auto k0 = aie::load_v<lanes>(block + row * width);
    const auto k1 = aie::load_v<lanes>(block + row * width + lanes);
    accf32 dot = aie::mul(q0, k0);
    dot = aie::mac(dot, q0_lo, k0);
    dot = aie::mac(dot, q1, k1);
    dot = aie::mac(dot, q1_lo, k1);
    scores[row] = row < valid ? aie::reduce_add(dot.to_vector<float>()) : masked_score;
  }

  const auto block_scores = aie::load_v<lanes>(scores);
  aie::store_v(record, block_scores);
  const float block_max = aie::reduce_max(block_scores);
  const float previous_max = state[0];
  const float next_max = block_max > previous_max ? block_max : previous_max;
  const float previous_scale = state[1] == 0.0f ? 0.0f : sexp(previous_max - next_max);
  const auto p = vexpN<lanes>(fsubN<lanes>(block_scores, aie::broadcast<float, lanes>(next_max)));
  aie::store_v(scores, p);
  for (unsigned row = valid; row < block_rows; ++row) scores[row] = 0.0f;
  state[0] = next_max;
  state[1] = state[1] * previous_scale + aie::reduce_add(aie::load_v<lanes>(scores));

  v32b p_hi, p_lo;
  split32(aie::load_v<lanes>(scores), p_hi, p_lo);
  const auto *values = block + block_rows * width;
  accf32 weighted_lo, weighted_hi;
  weighted_lo.from_vector(fscaleN<lanes>(aie::load_v<lanes>(sum), previous_scale));
  weighted_hi.from_vector(fscaleN<lanes>(aie::load_v<lanes>(sum + lanes), previous_scale));
#pragma clang loop unroll(disable)
  for (unsigned row = 0; row < valid; ++row) {
    const auto left = aie::load_v<lanes>(values + row * width);
    const auto right = aie::load_v<lanes>(values + row * width + lanes);
    weighted_lo = aie::mac(weighted_lo, left, p_hi[row]);
    weighted_lo = aie::mac(weighted_lo, left, p_lo[row]);
    weighted_hi = aie::mac(weighted_hi, right, p_hi[row]);
    weighted_hi = aie::mac(weighted_hi, right, p_lo[row]);
  }
  aie::store_v(sum, weighted_lo.to_vector<float>());
  aie::store_v(sum + lanes, weighted_hi.to_vector<float>());
}

#endif

#ifdef WHISPER_ATTN_FINISH
extern "C" void whisper_decode_attn_finish(const float *__restrict sum,
                                            const float *__restrict state,
                                            const float *__restrict history,
                                            float *__restrict output) {
  const float inv = state[1] > 0.0f ? 1.0f / state[1] : 0.0f;
  for (unsigned col = 0; col < width; col += lanes)
    aie::store_v(output + col, fscaleN<lanes>(aie::load_v<lanes>(sum + col), inv));
  const auto max_score = aie::broadcast<float, lanes>(state[0]);
  const unsigned valid = static_cast<unsigned>(state[3]);
#pragma clang loop unroll(disable)
  for (unsigned row = 0; row < kv_rows; row += lanes) {
    const auto p = row < valid
        ? fscaleN<lanes>(vexpN<lanes>(fsubN<lanes>(aie::load_v<lanes>(history + row), max_score)), inv)
        : aie::zeros<float, lanes>();
    aie::store_v(output + width + row, p);
  }
  if (valid % lanes) {
    const unsigned end = (valid + lanes - 1) & ~(lanes - 1);
    for (unsigned row = valid; row < end; ++row) output[width + row] = 0.0f;
  }
}
#endif
