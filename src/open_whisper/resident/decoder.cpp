//===- decoder.cpp -------------------------------------------*- C++ -*-===//
// open_whisper -- see decoder.hpp. SPDX-License-Identifier: MIT
#include "decoder.hpp"
#include "tensor.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "open_qwen36/gguf_file.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "host_ops.hpp"
#include "kernels.hpp"
#include "nlohmann/json.hpp"

namespace ow {
namespace {

using DG = DecoderGeometry;

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// --- GGUF-direct decoder loading. GgufFile::f32() already returns the
// HF-natural row-major [out, in], so -- unlike the encoder's tiled B -- there
// is no transpose here: just a f32 -> bf16 narrowing and the modern `dec.`
// tensor names.
uint16_t gguf_bf16_rne(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return static_cast<uint16_t>(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFFu);
}

std::vector<uint16_t> gguf_bf16(const std::vector<float>& f32) {
  std::vector<uint16_t> v(f32.size());
  for (size_t i = 0; i < f32.size(); ++i) v[i] = gguf_bf16_rne(f32[i]);
  return v;
}

Linear gguf_linear(const open_qwen36::GgufFile& gf, const std::string& wname,
                   const std::string& bname, int64_t out, int64_t in) {
  std::vector<float> w = tensor_f32(gf, wname, {in, out});
  if (static_cast<int64_t>(w.size()) != out * in)
    throw std::runtime_error("whisper gguf: '" + wname + "' dequantizes to " +
                             std::to_string(w.size()) + " values, expected " + std::to_string(out * in));
  Linear L;
  L.out = out;
  L.in = in;
  L.w = gguf_bf16(w);
  L.b = tensor_f32(gf, bname, {out});
  return L;
}

Linear gguf_linear_nobias(const open_qwen36::GgufFile& gf, const std::string& wname,
                          int64_t out, int64_t in) {
  std::vector<float> w = tensor_f32(gf, wname, {in, out});
  if (static_cast<int64_t>(w.size()) != out * in)
    throw std::runtime_error("whisper gguf: '" + wname + "' dequantizes to " +
                             std::to_string(w.size()) + " values, expected " + std::to_string(out * in));
  Linear L;
  L.out = out;
  L.in = in;
  L.w = gguf_bf16(w);
  L.b.assign(static_cast<size_t>(out), 0.f);
  return L;
}

#if defined(__AVX2__)
// Identical to host_ops.cpp's dot8/axpy8 (also anonymous-namespace there, so
// duplicated rather than shared -- the same choice open_qwen36/vision/vit.cpp
// makes for its own copies of the same pattern).
inline float dot8(const float *a, const float *b, int64_t n) {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  float s = _mm_cvtss_f32(lo);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
inline void axpy8(float *y, const float *x, float alpha, int64_t n) {
  const __m256 av = _mm256_set1_ps(alpha);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  for (; i < n; ++i) y[i] += alpha * x[i];
}
// x (fp32) . w (bf16), widening 8 lanes of w to fp32 at a time -- ported with
// attribution from open_qwen36/vision/vit.cpp's widen_avx2/dot8_avx2 (this is
// the n=1-row specialisation: one output column, not eight).
inline float dot_bf16(const float *x, const uint16_t *w, int64_t n) {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i));
    const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), wf, acc);
  }
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  float s = _mm_cvtss_f32(lo);
  for (; i < n; ++i) s += x[i] * from_bf16(w[i]);
  return s;
}
#else
inline float dot8(const float *a, const float *b, int64_t n) {
  float s = 0.f;
  for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
inline void axpy8(float *y, const float *x, float alpha, int64_t n) {
  for (int64_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}
inline float dot_bf16(const float *x, const uint16_t *w, int64_t n) {
  float s = 0.f;
  for (int64_t i = 0; i < n; ++i) s += x[i] * from_bf16(w[i]);
  return s;
}
#endif

// y[out] = x[in] . W^T + b. Row-parallel over `out` -- pays off at the tied
// lm_head's 51866 outputs, the single largest sweep in a decode step; the
// per-layer projections (out <= 5120) are small enough that at n=1 row this
// is mostly bookkeeping either way, so one function serves both rather than
// adding a size-dependent branch.
void linear(const float *x, const Linear &W, float *y) {
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t o = 0; o < W.out; ++o) y[static_cast<size_t>(o)] = dot_bf16(x, W.w.data() + o * W.in, W.in) + W.b[static_cast<size_t>(o)];
}

// Self-attention's q_proj/k_proj/v_proj against the SAME input `x`, as one
// omp parallel region instead of three: three fork/joins per layer became
// one. Each output element is exactly linear()'s own computation for that
// (W, o) pair -- q, k and v never read or write each other's memory, so
// which of the three sub-ranges a given iteration of a single flattened
// [0, 3*out) loop lands in changes nothing about its value, only how many
// times the thread team is spun up around the group.
void linear_qkv(const float *x, const Linear &Wq, const Linear &Wk, const Linear &Wv, float *q,
                float *k, float *v) {
  const int64_t out = Wq.out;   // == Wk.out == Wv.out == d_model, asserted by the caller's geometry
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t o = 0; o < 3 * out; ++o) {
    if (o < out) {
      q[static_cast<size_t>(o)] = dot_bf16(x, Wq.w.data() + o * Wq.in, Wq.in) + Wq.b[static_cast<size_t>(o)];
    } else if (o < 2 * out) {
      const int64_t oo = o - out;
      k[static_cast<size_t>(oo)] = dot_bf16(x, Wk.w.data() + oo * Wk.in, Wk.in) + Wk.b[static_cast<size_t>(oo)];
    } else {
      const int64_t oo = o - 2 * out;
      v[static_cast<size_t>(oo)] = dot_bf16(x, Wv.w.data() + oo * Wv.in, Wv.in) + Wv.b[static_cast<size_t>(oo)];
    }
  }
}

// One query row against `len` K/V rows, per head, softmax with max
// subtraction. Generalised over TWO strides per side rather than one:
// `k_row_stride` is the float distance from row t's K to row t+1's (same
// head), `k_head_stride` is the float distance from head h's K block to head
// h+1's (same row) -- and likewise for V. This one function serves three
// layouts unchanged: self-attention's cache (row_stride = d_model,
// head_stride = head_dim -- consecutive heads sit inside one row), and
// cross-attention's GATHERED K/V (row_stride = head_dim, head_stride =
// len*head_dim -- consecutive head_dim-wide rows sit inside one head's
// block). Each head's whole computation (dot products, softmax, weighted
// sum) is independent of every other head and writes only its own
// `head_dim`-wide slice of `out`, so parallelising over `h` changes no
// floating-point accumulation order -- see host_ops.cpp's attention() for
// the same argument made about the encoder's own multi-head loop.
// `scores_scratch` is [heads][scores_stride], preallocated by the
// caller; `scores_stride` must be >= len.
void attend_one(const float *q, const float *k_base, int64_t k_row_stride, int64_t k_head_stride,
                const float *v_base, int64_t v_row_stride, int64_t v_head_stride, int64_t len,
                int64_t heads, int64_t head_dim, float scale, float *out, float *scores_scratch,
                int64_t scores_stride) {
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t h = 0; h < heads; ++h) {
    // One scratch row per HEAD, not per thread: indexing by
    // omp_get_thread_num() would overflow if the team grew past the count
    // sized at construction (another component in the same process may call
    // omp_set_num_threads), and heads are few enough (20 x 1500 floats) that
    // the per-thread saving is not worth that failure mode.
    float *scores = scores_scratch + h * scores_stride;
    const float *qh = q + h * head_dim;
    const float *kh = k_base + h * k_head_stride;
    const float *vh = v_base + h * v_head_stride;
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t t = 0; t < len; ++t) {
      const float *krow = kh + t * k_row_stride;
      const float s = dot8(qh, krow, head_dim) * scale;
      scores[t] = s;
      if (s > mx) mx = s;
    }
    float sum = 0.f;
    for (int64_t t = 0; t < len; ++t) {
      const float e = std::exp(scores[t] - mx);
      scores[t] = e;
      sum += e;
    }
    const float inv = 1.0f / sum;
    float *oh = out + h * head_dim;
    std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
    for (int64_t t = 0; t < len; ++t)
      axpy8(oh, vh + t * v_row_stride, scores[t] * inv, head_dim);
  }
}

}  // namespace

void Decoder::finalize() {
  const int64_t D = DG::d_model, FFN = DG::ffn;

  // OPTIONAL precision variants (task 0180 Part 8, defaults changed Parts
  // 11-15 -- see decoder_quant.cpp): read once, strict -- print the VALUE
  // PARSED and its SOURCE (default vs. the env var), matching encoder.cpp's
  // own OW_ATTN startup line.
  xkv_precision_ = parse_xkv_precision();
  weight_precision_ = parse_weight_precision();
  head_precision_ = npu_projections_ ? HeadPrecision::NPU : parse_head_precision();
  auto source = [](const char *var) {
    const char *e = std::getenv(var);
    return (e && *e) ? (std::string(var) + "=" + e) : std::string("default");
  };
  std::fprintf(stderr, "  decoder    xkv=%s (%s) weights=%s (%s) head=%s (%s)\n",
             ow::to_string(xkv_precision_), source("OW_DEC_XKV").c_str(),
             npu_attention_projections_ ? "block-q8" : ow::to_string(weight_precision_),
             source(npu_attention_projections_ ? "OW_DEC_PROJECTIONS" : "OW_DEC_W").c_str(),
             ow::to_string(head_precision_),
             source(npu_projections_ ? "OW_DEC_PROJECTIONS" : "OW_DEC_HEAD").c_str());

  if (weight_precision_ == WeightPrecision::INT8 && !npu_attention_projections_) {
    layers_int8_.resize(static_cast<size_t>(DG::n_layers));
    for (int64_t l = 0; l < DG::n_layers; ++l) {
      auto &W = layers_[static_cast<size_t>(l)];
      auto &Q = layers_int8_[static_cast<size_t>(l)];
      auto convert = [](Linear &w) {
        auto quantized = quantize_int8_rows_bf16(w.w.data(), w.b, w.out, w.in);
        w = {};
        return quantized;
      };
      // Projection boundaries are four-row aligned. Packing them together
      // preserves the row arithmetic and uses one OpenMP team per layer.
      static_assert(DG::d_model % 4 == 0);
      Q.self_qkv.in = D;
      Q.self_qkv.out = 3 * D;
      Q.self_qkv.w.reserve(static_cast<size_t>(3 * D * D));
      Q.self_qkv.scale.reserve(static_cast<size_t>(3 * D));
      Q.self_qkv.b.reserve(static_cast<size_t>(3 * D));
      for (auto *projection : {&W.self_q, &W.self_k, &W.self_v}) {
        const auto q = convert(*projection);
        Q.self_qkv.w.insert(Q.self_qkv.w.end(), q.w.begin(), q.w.end());
        Q.self_qkv.scale.insert(Q.self_qkv.scale.end(), q.scale.begin(), q.scale.end());
        Q.self_qkv.b.insert(Q.self_qkv.b.end(), q.b.begin(), q.b.end());
      }
      Q.self_out = convert(W.self_out);
      Q.cross_q = convert(W.cross_q);
      Q.cross_out = convert(W.cross_out);
      if (!npu_ffn()) {
        Q.fc1 = convert(W.fc1);
        Q.fc2 = convert(W.fc2);
      }
    }
  }
  if (head_precision_ == HeadPrecision::INT8 || head_precision_ == HeadPrecision::INT8X) {
    head_int8_ = quantize_int8_rows_bf16(embed_tokens_.w.data(), embed_tokens_.b, embed_tokens_.out,
                                         embed_tokens_.in);
  }

  if (!npu_self_attention()) {
    self_k_cache_.assign(static_cast<size_t>(DG::n_layers),
                         std::vector<float>(static_cast<size_t>(DG::max_target_positions) *
                                            static_cast<size_t>(D)));
    self_v_cache_ = self_k_cache_;
  }

  x_.resize(static_cast<size_t>(D));
  h_.resize(static_cast<size_t>(D));
  qkv_.resize(static_cast<size_t>(3 * D));
  attn_.resize(static_cast<size_t>(D));
  tmp_.resize(static_cast<size_t>(D));
  ff_.resize(static_cast<size_t>(FFN));

  attn_scratch_stride_ = 1500;   // covers both self's <=448 and cross's 1500
  attn_scores_scratch_.assign(static_cast<size_t>(DG::n_heads) * static_cast<size_t>(attn_scratch_stride_),
                              0.f);

  clear_context();
}

Decoder Decoder::from_gguf(const open_qwen36::GgufFile& gf) {
  return from_gguf(gf, {});
}

Decoder Decoder::from_gguf(const open_qwen36::GgufFile& gf, const std::string &kernels) {
  // Geometry from the GGUF's own metadata -- same discipline as the encoder.
  auto eq = [&](const char* key, int64_t want) {
    if (!gf.kv_has(key))
      throw std::runtime_error(std::string("whisper GGUF: missing metadata '") + key + "'");
    const int64_t got = static_cast<int64_t>(gf.kv_u64(key));
    if (got != want)
      throw std::runtime_error(std::string("whisper GGUF: '") + key + "' is " + std::to_string(got) +
                               ", this decoder only implements " + std::to_string(want));
  };
  eq("stt.whisper.decoder.d_model", DG::d_model);
  eq("stt.whisper.decoder.n_layers", DG::n_layers);
  eq("stt.whisper.decoder.n_heads", DG::n_heads);
  eq("stt.whisper.decoder.ffn_dim", DG::ffn);
  eq("stt.whisper.decoder.max_target_positions", DG::max_target_positions);
  eq("stt.whisper.decoder.vocab_size", DG::vocab);
  if (gf.kv_has("stt.whisper.decoder.scale_embedding") &&
      gf.kv_str("stt.whisper.decoder.scale_embedding") == "True")
    throw std::runtime_error("whisper GGUF: scale_embedding is true");

  Decoder d;
  const int64_t D = DG::d_model, FFN = DG::ffn, V = DG::vocab;
  const char *projection_env = std::getenv("OW_DEC_PROJECTIONS");
  const std::string projection_backend = projection_env ? projection_env : "host";
  if (projection_backend == "npu" || projection_backend == "ffn-head") {
    if (kernels.empty()) throw std::runtime_error("OW_DEC_PROJECTIONS requires a Whisper kernel set");
    d.npu_attention_projections_ = projection_backend == "npu";
    d.npu_projections_ = std::make_unique<NpuDecoderProjections>(gf, kernels, d.npu_attention_projections_);
  } else if (projection_backend != "host") {
    throw std::runtime_error("OW_DEC_PROJECTIONS must be host, ffn-head or npu");
  }
  const char *ffn_env = std::getenv("OW_DEC_FFN");
  const std::string ffn_backend = ffn_env ? ffn_env : "host";
  if (ffn_backend != "host" && ffn_backend != "npu")
    throw std::runtime_error("OW_DEC_FFN must be host or npu");
  if (!d.npu_projections_ && ffn_backend == "npu") {
    if (kernels.empty()) throw std::runtime_error("OW_DEC_FFN=npu requires a Whisper kernel set");
    d.npu_ffn_ = std::make_unique<NpuFfn>(gf, kernels);
  }

  d.embed_tokens_ = gguf_linear_nobias(gf, "dec.token_embd.weight", V, D);
  d.embed_positions_ = tensor_f32(gf, "dec.pos_emb.weight", {D, DG::max_target_positions});
  d.ln_w_ = tensor_f32(gf, "dec.final_norm.weight", {D});
  d.ln_b_ = tensor_f32(gf, "dec.final_norm.bias", {D});

  d.layers_.resize(static_cast<size_t>(DG::n_layers));
  for (int64_t l = 0; l < DG::n_layers; ++l) {
    auto& L = d.layers_[static_cast<size_t>(l)];
    const std::string p = "dec.blocks." + std::to_string(l) + ".";
    L.ln_self_w = tensor_f32(gf, p + "norm_self.weight", {D});
    L.ln_self_b = tensor_f32(gf, p + "norm_self.bias", {D});
    L.ln_cross_w = tensor_f32(gf, p + "norm_cross.weight", {D});
    L.ln_cross_b = tensor_f32(gf, p + "norm_cross.bias", {D});
    L.ln_final_w = tensor_f32(gf, p + "norm_ffn.weight", {D});
    L.ln_final_b = tensor_f32(gf, p + "norm_ffn.bias", {D});
    if (!d.npu_attention_projections_) {
      L.self_q = gguf_linear(gf, p + "self_attn.q.weight", p + "self_attn.q.bias", D, D);
      L.self_k = gguf_linear_nobias(gf, p + "self_attn.k.weight", D, D);
      L.self_v = gguf_linear(gf, p + "self_attn.v.weight", p + "self_attn.v.bias", D, D);
      L.self_out = gguf_linear(gf, p + "self_attn.out.weight", p + "self_attn.out.bias", D, D);
      // The encoder already projected cross-attention K/V.
      L.cross_q = gguf_linear(gf, p + "cross_attn.q.weight", p + "cross_attn.q.bias", D, D);
      L.cross_out = gguf_linear(gf, p + "cross_attn.out.weight", p + "cross_attn.out.bias", D, D);
    }
    if (!d.npu_projections_) {
      if (d.npu_ffn_) {
        L.fc1.b = tensor_f32(gf, p + "ffn.fc1.bias", {FFN});
        L.fc2.b = tensor_f32(gf, p + "ffn.fc2.bias", {D});
      } else {
        L.fc1 = gguf_linear(gf, p + "ffn.fc1.weight", p + "ffn.fc1.bias", FFN, D);
        L.fc2 = gguf_linear(gf, p + "ffn.fc2.weight", p + "ffn.fc2.bias", D, FFN);
      }
    }
  }

  const auto attention_is_npu = [](const char *variable) {
    const char *mode = std::getenv(variable);
    if (!mode || !*mode || std::strcmp(mode, "host") == 0) return false;
    if (std::strcmp(mode, "npu") == 0) return true;
    throw std::runtime_error(std::string(variable) + " must be host or npu");
  };
  const bool cross_attention_npu = attention_is_npu("OW_DEC_CROSS_ATTN");
  const bool self_attention_npu = attention_is_npu("OW_DEC_SELF_ATTN");
  if (cross_attention_npu && parse_xkv_precision() != XkvPrecision::BF16)
    throw std::runtime_error("OW_DEC_CROSS_ATTN=npu requires BF16 cross K/V");
  if (cross_attention_npu || self_attention_npu) {
    if (kernels.empty()) throw std::runtime_error("NPU decoder attention requires a Whisper kernel set");
    d.npu_attention_ = std::make_unique<NpuDecoderAttention>(kernels, cross_attention_npu, self_attention_npu);
  }
  d.finalize();
  if (d.head_precision_ == HeadPrecision::NPU && !d.npu_projections_) {
    if (kernels.empty()) throw std::runtime_error("OW_DEC_HEAD=npu requires a Whisper kernel set");
    d.npu_head_ = std::make_unique<NpuHead>(gf, kernels);
  }
  return d;
}

void Decoder::clear_context() { pos_ = 0; }   // cache rows at/beyond pos_ are never read

DecoderDeviceStats Decoder::device_stats() const {
  return {
      npu_head_ ? npu_head_->dispatch_stats() : DecoderDispatchStats{},
      npu_ffn_ ? npu_ffn_->dispatch_stats() : DecoderDispatchStats{},
      npu_projections_ ? npu_projections_->dispatch_stats() : DecoderDispatchStats{},
      npu_attention_ ? npu_attention_->dispatch_stats() : DecoderDispatchStats{},
  };
}

// Copies xkv_1500x10240's K and V into head-contiguous scratch (see
// decoder.hpp's xkv_gathered_ comment): same VALUES via memcpy, so this
// changes memory ADDRESSES ONLY -- attend_one's arithmetic is untouched.
// Runs once per 30 s window (whenever the caller re-encodes), not per step --
// engine_adapter.cpp's encode_audio() and cli.cpp's run_decode_gate() both
// call this exactly once after encode(), for exactly the window's worth of
// decode steps that follow, so xkv_1500x10240 and this gather are always in
// sync with each other.
void Decoder::set_encoder_output(const float *xkv_1500x10240) {
  xkv_ = xkv_1500x10240;
  const int64_t D = DG::d_model, H = DG::n_heads, HD = DG::head_dim, L = DG::n_layers;
  const int64_t XKV_STRIDE = 2 * L * D;
  const int64_t LEN = 1500;
  const int64_t blocks = L * 2 * H;   // one block per (layer, k-or-v, head)
  const double t0 = now_s();
  if (npu_cross_attention()) {
    npu_attention_->set_encoder_output(xkv_);
    timers.xkv_gather += now_s() - t0;
    return;
  }

  if (xkv_precision_ == XkvPrecision::BF16) {
    // OW_DEC_XKV=bf16: same gather, same addresses, but each 64-float row is
    // converted to bf16 (RNE, host_ops.hpp's bf16_fill) on the way in rather
    // than memcpy'd -- halves xkv_gathered_'s 61.4 MB. This branch touches
    // NOTHING the fp32 branch below reads or writes.
    if (xkv_gathered_bf16_.empty())
      xkv_gathered_bf16_.assign(static_cast<size_t>(L) * 2 * static_cast<size_t>(H) *
                                    static_cast<size_t>(LEN) * static_cast<size_t>(HD),
                                0);
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
    for (int64_t idx = 0; idx < blocks; ++idx) {
      const int64_t l = idx / (2 * H);
      const int64_t kv = (idx / H) % 2;   // 0 = K, 1 = V
      const int64_t h = idx % H;
      const float *src = xkv_ + (2 * l + kv) * D + h * HD;
      uint16_t *dst = xkv_gathered_bf16_.data() +
                     (static_cast<size_t>(l) * 2 + static_cast<size_t>(kv)) * static_cast<size_t>(H) *
                         static_cast<size_t>(LEN) * static_cast<size_t>(HD) +
                     static_cast<size_t>(h) * static_cast<size_t>(LEN) * static_cast<size_t>(HD);
      for (int64_t t = 0; t < LEN; ++t)
        bf16_fill(dst + t * HD, src + t * XKV_STRIDE, static_cast<size_t>(HD));
    }
    timers.xkv_gather += now_s() - t0;
    return;
  }

  // Default (OW_DEC_XKV unset or "fp32"): UNCHANGED from before this task.
  if (xkv_gathered_.empty())
    xkv_gathered_.assign(static_cast<size_t>(L) * 2 * static_cast<size_t>(H) *
                             static_cast<size_t>(LEN) * static_cast<size_t>(HD),
                         0.f);

#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t idx = 0; idx < blocks; ++idx) {
    const int64_t l = idx / (2 * H);
    const int64_t kv = (idx / H) % 2;   // 0 = K, 1 = V
    const int64_t h = idx % H;
    const float *src = xkv_ + (2 * l + kv) * D + h * HD;
    float *dst = xkv_gathered_.data() +
                (static_cast<size_t>(l) * 2 + static_cast<size_t>(kv)) * static_cast<size_t>(H) *
                    static_cast<size_t>(LEN) * static_cast<size_t>(HD) +
                static_cast<size_t>(h) * static_cast<size_t>(LEN) * static_cast<size_t>(HD);
    for (int64_t t = 0; t < LEN; ++t)
      std::memcpy(dst + t * HD, src + t * XKV_STRIDE, static_cast<size_t>(HD) * sizeof(float));
  }
  timers.xkv_gather += now_s() - t0;
}

void Decoder::step(int32_t token_id, float *logits_out) {
  step(token_id, logits_out, nullptr);
}

void Decoder::step(int32_t token_id, float *logits_out, const DecoderAlignment *alignment) {
  // PR #111 review (Copilot 4096191784, finding C): the hf protocol builds every
  // token it feeds here from generation_config.json (now validated at load,
  // GenerationConfig::validate) and from this same step's own logits (argmax over
  // [0, vocab_size)), but this function is the last line of defense against ANY
  // caller -- a bad id would otherwise index straight into embed_tokens_.w below
  // with no check, reading (or with a large enough id, writing past the buffer via
  // the pointer arithmetic that follows) out of bounds.
  if (token_id < 0 || token_id >= DG::vocab)
    throw std::runtime_error("Decoder::step: token_id " + std::to_string(token_id) +
                             " is out of range [0, " + std::to_string(DG::vocab) + ")");
  if (pos_ >= DG::max_target_positions)
    throw std::runtime_error("Decoder::step: position " + std::to_string(pos_) +
                             " has reached max_target_positions (" +
                             std::to_string(DG::max_target_positions) + ")");
  if (!xkv_) throw std::runtime_error("Decoder::step: set_encoder_output() was never called");

  const int64_t D = DG::d_model, H = DG::n_heads, HD = DG::head_dim, FFN = DG::ffn;
  float *q = qkv_.data(), *k = q + D, *v = k + D;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const double t_step0 = now_s();
  double t0;

  // Embed: token lookup (bf16, widened) + learned absolute position.
  t0 = now_s();
  bf16_read(x_.data(), embed_tokens_.w.data() + static_cast<size_t>(token_id) * static_cast<size_t>(D), D);
  const float *posr = embed_positions_.data() + pos_ * D;
  for (int64_t c = 0; c < D; ++c) x_[static_cast<size_t>(c)] += posr[c];
  timers.embed += now_s() - t0;

  for (int64_t l = 0; l < DG::n_layers; ++l) {
    const auto &W = layers_[static_cast<size_t>(l)];

    // h = self_attn_layer_norm(x); q,k,v = proj(h); append k,v to this
    // layer's cache at pos_; attend over cache[0, pos_] (causal by
    // construction -- nothing past pos_ is in the cache yet).
    t0 = now_s();
    layer_norm(x_.data(), W.ln_self_w.data(), W.ln_self_b.data(), 1, D, h_.data());
    timers.layer_norm += now_s() - t0;

    t0 = now_s();
    if (npu_attention_projections_) {
      npu_projections_->linear(l, DecoderProjection::SelfQkv, h_.data(), q);
    } else if (weight_precision_ == WeightPrecision::INT8) {
      const auto &Qi = layers_int8_[static_cast<size_t>(l)];
      linear_int8(h_.data(), Qi.self_qkv, q);
    } else {
      linear_qkv(h_.data(), W.self_q, W.self_k, W.self_v, q, k, v);
    }
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_self_qkv += d;
    }

    t0 = now_s();
    if (npu_self_attention()) {
      npu_attention_->self(l, pos_, q, k, v, attn_.data());
    } else {
      float *kc = self_k_cache_[static_cast<size_t>(l)].data() + pos_ * D;
      float *vc = self_v_cache_[static_cast<size_t>(l)].data() + pos_ * D;
      std::memcpy(kc, k, static_cast<size_t>(D) * sizeof(float));
      std::memcpy(vc, v, static_cast<size_t>(D) * sizeof(float));

      // Self cache layout unchanged: row_stride = D (consecutive positions),
      // head_stride = HD (heads packed inside one row).
      attend_one(q, self_k_cache_[static_cast<size_t>(l)].data(), D, HD,
                self_v_cache_[static_cast<size_t>(l)].data(), D, HD, pos_ + 1, H, HD, scale,
                attn_.data(), attn_scores_scratch_.data(), attn_scratch_stride_);
    }
    {
      const double d = now_s() - t0;
      timers.attention += d;
      timers.attention_self += d;
    }

    t0 = now_s();
    if (npu_attention_projections_)
      npu_projections_->linear(l, DecoderProjection::SelfOut, attn_.data(), tmp_.data());
    else if (weight_precision_ == WeightPrecision::INT8)
      linear_int8(attn_.data(), layers_int8_[static_cast<size_t>(l)].self_out, tmp_.data());
    else
      linear(attn_.data(), W.self_out, tmp_.data());
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_self_out += d;
    }
    for (int64_t c = 0; c < D; ++c) x_[static_cast<size_t>(c)] += tmp_[static_cast<size_t>(c)];

    // h = encoder_attn_layer_norm(x); q = proj(h); attend over the encoder's
    // fixed [1500, D] K/V for this layer -- no mask, no cache append.
    t0 = now_s();
    layer_norm(x_.data(), W.ln_cross_w.data(), W.ln_cross_b.data(), 1, D, h_.data());
    timers.layer_norm += now_s() - t0;

    t0 = now_s();
    if (npu_attention_projections_)
      npu_projections_->linear(l, DecoderProjection::CrossQ, h_.data(), q);
    else if (weight_precision_ == WeightPrecision::INT8)
      linear_int8(h_.data(), layers_int8_[static_cast<size_t>(l)].cross_q, q);
    else
      linear(h_.data(), W.cross_q, q);
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_cross_q += d;
    }

    t0 = now_s();
    // Gathered cross K/V: row_stride = HD (one head's rows are contiguous),
    // head_stride = 1500*HD (distance between head blocks). Same values as
    // xkv_ + 2*l*D / xkv_ + (2*l+1)*D at stride XKV_STRIDE would have given --
    // see set_encoder_output()'s gather comment.
    if (npu_cross_attention()) {
      npu_attention_->cross(l, q, attn_.data(), alignment);
    } else {
      if (xkv_precision_ == XkvPrecision::BF16) {
        const int64_t HB = 1500 * HD;
        const uint16_t *Kg = xkv_gathered_bf16_.data() +
                            (static_cast<size_t>(l) * 2 + 0) * static_cast<size_t>(H) * static_cast<size_t>(HB);
        const uint16_t *Vg = xkv_gathered_bf16_.data() +
                            (static_cast<size_t>(l) * 2 + 1) * static_cast<size_t>(H) * static_cast<size_t>(HB);
        attend_one_xkv_bf16(q, Kg, HD, HB, Vg, HD, HB, 1500, H, HD, scale, attn_.data(),
                            attn_scores_scratch_.data(), attn_scratch_stride_);
      } else {
        const int64_t HB = 1500 * HD;
        const float *Kg = xkv_gathered_.data() + (static_cast<size_t>(l) * 2 + 0) *
                                                     static_cast<size_t>(H) * static_cast<size_t>(HB);
        const float *Vg = xkv_gathered_.data() + (static_cast<size_t>(l) * 2 + 1) *
                                                     static_cast<size_t>(H) * static_cast<size_t>(HB);
        attend_one(q, Kg, HD, HB, Vg, HD, HB, 1500, H, HD, scale, attn_.data(),
                  attn_scores_scratch_.data(), attn_scratch_stride_);
      }
      if (alignment) {
        for (size_t i = 0; i < alignment->heads.size(); ++i) {
          const auto [layer, head] = alignment->heads[i];
          if (layer != l) continue;
          const float *scores = attn_scores_scratch_.data() + head * attn_scratch_stride_;
          const float inv = 1.0f / std::accumulate(scores, scores + 1500, 0.0f);
          for (size_t f = 0; f < alignment->frames; ++f)
            alignment->values[i * alignment->frames + f] = scores[f] * inv;
        }
      }
    }
    {
      const double d = now_s() - t0;
      timers.attention += d;
      timers.attention_cross += d;
    }

    t0 = now_s();
    if (npu_attention_projections_)
      npu_projections_->linear(l, DecoderProjection::CrossOut, attn_.data(), tmp_.data());
    else if (weight_precision_ == WeightPrecision::INT8)
      linear_int8(attn_.data(), layers_int8_[static_cast<size_t>(l)].cross_out, tmp_.data());
    else
      linear(attn_.data(), W.cross_out, tmp_.data());
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_cross_out += d;
    }
    for (int64_t c = 0; c < D; ++c) x_[static_cast<size_t>(c)] += tmp_[static_cast<size_t>(c)];

    // h = final_layer_norm(x); x += fc2(GELU(fc1(h)))
    t0 = now_s();
    layer_norm(x_.data(), W.ln_final_w.data(), W.ln_final_b.data(), 1, D, h_.data());
    timers.layer_norm += now_s() - t0;

    t0 = now_s();
    if (npu_projections_)
      npu_projections_->linear(l, DecoderProjection::FfnUp, h_.data(), ff_.data());
    else if (npu_ffn_)
      npu_ffn_->up(l, h_.data(), W.fc1.b.data(), ff_.data());
    else if (weight_precision_ == WeightPrecision::INT8)
      linear_int8(h_.data(), layers_int8_[static_cast<size_t>(l)].fc1, ff_.data());
    else
      linear(h_.data(), W.fc1, ff_.data());
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_fc1 += d;
    }
    t0 = now_s();
    gelu(ff_.data(), 1, FFN, ff_.data());
    timers.gelu += now_s() - t0;
    t0 = now_s();
    if (npu_projections_)
      npu_projections_->linear(l, DecoderProjection::FfnDown, ff_.data(), tmp_.data());
    else if (npu_ffn_)
      npu_ffn_->down(l, ff_.data(), W.fc2.b.data(), tmp_.data());
    else if (weight_precision_ == WeightPrecision::INT8)
      linear_int8(ff_.data(), layers_int8_[static_cast<size_t>(l)].fc2, tmp_.data());
    else
      linear(ff_.data(), W.fc2, tmp_.data());
    {
      const double d = now_s() - t0;
      timers.linear += d;
      timers.linear_fc2 += d;
    }
    for (int64_t c = 0; c < D; ++c) x_[static_cast<size_t>(c)] += tmp_[static_cast<size_t>(c)];
  }

  t0 = now_s();
  layer_norm(x_.data(), ln_w_.data(), ln_b_.data(), 1, D, h_.data());
  timers.layer_norm += now_s() - t0;

  // Tied head: logits = h . embed_tokens^T (no bias). Pad to vocab_padded
  // with -inf so a caller sampling over the padded width can never pick one
  // of the six unused ids.
  t0 = now_s();
  if (npu_projections_) {
    npu_projections_->score(h_.data(), logits_out);
  } else if (head_precision_ == HeadPrecision::BF16) {
    linear(h_.data(), embed_tokens_, logits_out);
  } else if (npu_head_) {
    npu_head_->score(h_.data(), logits_out);
  } else {
    linear_int8(h_.data(), head_int8_, logits_out);
  }
  if (head_precision_ == HeadPrecision::INT8X || head_precision_ == HeadPrecision::NPU) {
    // Refine the tentative top 64 plus every control and timestamp token
    // against the original tied embedding. The embedding has no bias.
    recompute_top_k_exact(h_.data(), DG::vocab, DG::eos_token_id, D, 64,
                          embed_tokens_.w.data(), nullptr, logits_out);
  }
  {
    const double d = now_s() - t0;
    timers.linear += d;
    timers.linear_head += d;
  }
  for (int64_t i = DG::vocab; i < DG::vocab_padded; ++i)
    logits_out[i] = -std::numeric_limits<float>::infinity();

  ++pos_;
  ++timers.steps;
  timers.total += now_s() - t_step0;
}

}  // namespace ow
