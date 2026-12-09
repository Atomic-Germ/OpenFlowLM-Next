//===- encoder.cpp -------------------------------------------*- C++ -*-===//
// open_whisper -- see encoder.hpp. SPDX-License-Identifier: MIT
#include "encoder.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "open_qwen36/gguf_file.hpp"
#include "host_ops.hpp"

namespace ow {
namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr int64_t D = Geometry::d_model;
constexpr int64_t FFN = Geometry::ffn;
constexpr int64_t H = Geometry::n_heads;
constexpr int64_t HD = Geometry::head_dim;
constexpr int64_t T = Geometry::max_src_pos;   // 1500 real rows
constexpr int64_t M = 1536;                    // padded M every layer GEMM shares
constexpr int64_t NDEC = Geometry::n_dec;
}  // namespace

Encoder::Encoder(const std::string &model_dir, const std::string &kernels_dir_hint,
                 TiledWeights tiled_weights, bool resident_worker) {
  const std::string kdir = KernelSet::resolve_dir(kernels_dir_hint, model_dir);
  const KernelSet::BLayout bl = KernelSet::read_b_layout(kdir);
  std::fprintf(stderr, "  b_layout   tile_k=%lld tile_n=%lld mac=%lld/%lld\n",
             (long long)bl.tile_k, (long long)bl.tile_n, (long long)bl.mac_s, (long long)bl.mac_t);

  const char *fa_override = std::getenv("OW_FA_DIR");
  const bool custom_attention = fa_override && *fa_override;
  const std::string fa_dir = custom_attention ? fa_override : kdir + "/fa";
  const char *context_mode = std::getenv("OW_ONE_CONTEXT");
  const bool require_one_context = context_mode && std::strcmp(context_mode, "1") == 0;
  if (require_one_context && custom_attention)
    throw std::runtime_error("OW_ONE_CONTEXT=1 requires the attention from the same kernel export");

  const AttnMode attn_mode = parse_attn_mode(std::getenv("OW_ATTN"));
  std::string fa_reason;
  const bool fa_ok = fa_kernel_usable(fa_dir, fa_reason);
  use_fa_attn_ = resolve_use_npu_attn(attn_mode, fa_ok, fa_dir, fa_reason);
  host_fast_ = host_fast_enabled();
  const char *device_attn = std::getenv("OW_ENCODER_DEVICE_ATTN");
  const bool enable_device_layout = host_fast_ && (!device_attn || std::strcmp(device_attn, "0") != 0);
  bool prefer_one_context = false;
#ifdef __linux__
  prefer_one_context = !context_mode && use_fa_attn_ && !custom_attention;
#endif
  std::string elf_path;
  if (require_one_context || prefer_one_context)
    elf_path = KernelSet::one_context_path(kdir, require_one_context);

  const auto open_kernels = [&] {
    auto device = std::make_unique<npue::npu::Device>(elf_path);
    const bool use_device_layout = use_fa_attn_ && enable_device_layout;
    auto kernels = std::make_unique<KernelSet>(*device, kdir, model_dir, bl.tile_k, bl.tile_n,
                                               bl.mac_s, bl.mac_t,
                                               resident_worker && use_device_layout, use_device_layout);
    auto attention = use_fa_attn_ ?
        std::make_unique<FaAttention>(*device, fa_dir, kernels->packed_qk_attention()) : nullptr;
    device_ = std::move(device);
    kernels_ = std::move(kernels);
    fa_attn_ = std::move(attention);
  };
  try {
    open_kernels();
  } catch (const std::runtime_error &error) {
    if (!prefer_one_context || elf_path.empty()) throw;
    std::fprintf(stderr, "  encoder    falling back to two NPU contexts: %s\n", error.what());
    elf_path.clear();
    open_kernels();
  }
  if (!elf_path.empty())
    std::fprintf(stderr, "  encoder    one NPU context, %s\n", elf_path.c_str());

  {
    open_qwen36::GgufFile gf(model_dir + "/model.gguf");
    auto stage = [&](const uint16_t *tiled, size_t elements) {
      return kernels_->stage_b(tiled, elements);
    };
    Weights::BiasStager stage_fc1, stage_qkv;
    Weights::NativeStager stage_fc2;
    if (kernels_->fused_fc1())
      stage_fc1 = [&](const auto &tiled, const auto &bias) { return kernels_->stage_fc1(tiled, bias); };
    if (kernels_->fused_qkv_design())
      stage_qkv = [&](const auto &tiled, const auto &bias) { return kernels_->stage_qkv(tiled, bias); };
    if (kernels_->native_ffn_handoff())
      stage_fc2 = [&](const auto &tiled) { return kernels_->stage_fc2(tiled); };
    weights_ = std::make_unique<Weights>(
        Weights::from_gguf(gf, bl.tile_k, bl.tile_n, bl.mac_s, bl.mac_t,
                           stage, tiled_weights == TiledWeights::Retain, stage_fc1, stage_qkv, stage_fc2));
  }
  const bool dual_qkv = kernels_->qkv_native_weights() && !kernels_->qkv_native_only();
  const bool keep_regular_ffn = !(resident_worker && kernels_->resident_package());
  const bool dual_fc1 = kernels_->fc1_native_operands() && keep_regular_ffn;
  const bool dual_fc2 = kernels_->native_ffn_handoff() && keep_regular_ffn;
  std::fprintf(stderr, "  staged     %zu weight buffers on the device\n",
               3 + weights_->layers.size() * (4 + dual_qkv + dual_fc1 + dual_fc2));

  const char *env = std::getenv("OW_ATTN");
  const std::string source = (env && *env) ? (std::string("OW_ATTN=") + env) : "default (auto)";
  if (use_fa_attn_) {
    attn_summary_ = "npu, " + fa_dir + " (" + source + ")";
    std::fprintf(stderr, "  attention  NPU FlashAttention, %s (%s)\n", fa_dir.c_str(), source.c_str());
  } else {
    // attn_mode == Npu with !fa_ok already threw inside resolve_use_npu_attn(),
    // so reaching here means either "host" was requested, or "auto" found no
    // usable kernel at fa_dir -- fa_reason names why (missing files, bad JSON,
    // or the specific geometry mismatch).
    const std::string why = attn_mode == AttnMode::Auto ? fa_reason : source;
    attn_summary_ = "host (" + why + ")";
    std::fprintf(stderr, "  attention  host (%s)\n", why.c_str());
  }

  if (enable_device_layout && fa_attn_ && kernels_->device_attention_available()) {
    fa_attn_->enable_device_layout(*device_, kernels_->design(), *weights_, kernels_->fused_qkv_design());
    std::fprintf(stderr, "  encoder    device-resident QKV packing and attention output\n");
  }
  if (resident_norm()) kernels_->stage_encoder_norm(*weights_);
  if (device_stem()) kernels_->stage_encoder_stem(*weights_);
  if (kernels_->device_cross_cache()) kernels_->stage_cross_cache(*weights_);
  {
    const char *hf_env = std::getenv("OW_HOST_FAST");
    const std::string hf_source =
        (hf_env && *hf_env) ? (std::string("OW_HOST_FAST=") + hf_env) : "default";
    host_fast_summary_ = std::string(host_fast_ ? "fast" : "exact") + " (" + hf_source + ")";
    std::fprintf(stderr, "  host ops   %s\n", host_fast_summary_.c_str());
  }
  const char *verify = std::getenv("OW_VERIFY_A");
  const bool verify_input = verify && *verify && *verify != '0';
  mapped_gemm_input_ = prefer_one_context && !elf_path.empty() && !verify_input;
  if (const char *mode = std::getenv("OW_MAPPED_GEMM_INPUT"); mode && *mode) {
    if (std::strcmp(mode, "1") == 0) mapped_gemm_input_ = true;
    else if (std::strcmp(mode, "0") == 0) mapped_gemm_input_ = false;
    else throw std::runtime_error("OW_MAPPED_GEMM_INPUT must be 0 or 1");
  }
  if (mapped_gemm_input_ && verify_input)
    throw std::runtime_error("OW_VERIFY_A needs the independent host copy of the GEMM input");
}

void Encoder::run_layer(int64_t layer, float *x, int64_t real_rows, int64_t m_padded,
                        bool resident) {
  const auto &W = weights_->layers[static_cast<size_t>(layer)];

  const size_t n_d = static_cast<size_t>(m_padded) * static_cast<size_t>(D);
  const bool device_layout = device_attention();
  if (!device_layout) s_attn_.resize(n_d);
  const bool fused_fc1 = kernels_->fused_fc1();
  const size_t n_ffn = static_cast<size_t>(m_padded) * static_cast<size_t>(FFN);
  if (!host_fast_) {
    s_h_.resize(n_d);
    s_qkv_.resize(n_d * 3);
    s_o_out_.resize(n_d);
    s_fc2_out_.resize(n_d);
    if (!fused_fc1) s_fc1_h_.resize(n_ffn);
  }
  if (!use_fa_attn_) {
    s_attn_scratch_.resize(static_cast<size_t>(3) * static_cast<size_t>(real_rows) *
                          static_cast<size_t>(D));
  }
  std::vector<float> &h = s_h_;
  if (!mapped_gemm_input_) {
    s_a_bf_.resize(n_d);
    if (!fused_fc1) s_a_bf2_.resize(n_ffn);
  }
  auto *a_bf = mapped_gemm_input_ ? kernels_->input_buffer() : s_a_bf_.data();
  std::vector<float> &qkv = s_qkv_;
  std::vector<float> &attn = s_attn_;
  std::vector<float> &o_out = s_o_out_;
  std::vector<float> &fc1_h = s_fc1_h_;
  auto *a_bf2 = mapped_gemm_input_ ? a_bf : s_a_bf2_.data();
  std::vector<float> &fc2_out = s_fc2_out_;

  // task 0180: OW_HOST_FAST=1 fuses several of the passes below (strict
  // parsing, see host_ops.cpp) -- the exact path above is left untouched.
  // The constructor validates OW_HOST_FAST and uses this setting for
  // both staging and dispatch.
  const bool fast = host_fast_;

  double t0 = now_s();
  if (!resident) {
    if (fast) {
      layer_norm_bf16_fast(x, W.ln1_w.data(), W.ln1_b.data(), m_padded, D, a_bf);
    } else {
      layer_norm(x, W.ln1_w.data(), W.ln1_b.data(), m_padded, D, h.data());
    }
    timers.layer_norm += now_s() - t0;
    if (!fast) {
      t0 = now_s();
      bf16_fill(a_bf, h.data(), n_d);
      timers.bf16 += now_s() - t0;
    }
  }
  const auto *qkv_input = resident ? nullptr : a_bf;
  auto &qkv_dispatch = timers.npu_disp_op[static_cast<size_t>(Op::Qkv)];
  const float *qkv_c = nullptr;
  if (device_layout && kernels_->fused_qkv_design()) {
    kernels_->run_fused_qkv(qkv_input, W.qkv_fused_slot, timers.npu_in, qkv_dispatch);
  } else {
    qkv_c = kernels_->run(Op::Qkv, qkv_input, W.qkv_slot, &timers.npu_in, &qkv_dispatch,
                         &timers.npu_out, !device_layout);
  }
  if (!fast) {
    std::memcpy(qkv.data(), qkv_c, qkv.size() * sizeof(float));
    t0 = now_s();
    add_bias(qkv.data(), W.qkv_bias.data(), m_padded, 3 * D);
    timers.bias += now_s() - t0;
  }

  // attention, then x += gemm(attn, o.B) + o.bias
  t0 = now_s();
  static const bool phase_split = [] {
    const char *e = std::getenv("OW_ATTN_PHASES");
    return e && *e && *e != '0';
  }();
  if (device_layout) {
    fa_attn_->run_device_layout(static_cast<size_t>(layer), timers.fa_phases);
  } else if (use_fa_attn_) {
    // NPU FA path. OW_HOST_FAST=1 now reaches this path too: run_fast() fuses
    // the qkv bias add into FaAttention's own repack, reading the GEMM C
    // buffer once instead of the standalone memcpy + add_bias() pass -- no
    // fp32 `qkv` copy is made for this branch at all. The exact (!fast) path
    // is unchanged: the top-of-function `!fast` block above already built the
    // biased fp32 `qkv`, so run() here just uses it -- adding the bias again
    // would double it.
    if (fast) {
      fa_attn_->run_fast(qkv_c, m_padded, real_rows, D, H, HD, W.qkv_bias.data(), attn.data(),
                        &timers.fa_phases);
    } else {
      fa_attn_->run(qkv.data(), m_padded, real_rows, D, H, HD, attn.data(),
                   &timers.fa_phases);
    }
  } else if (fast) {
    // Fused bias-add + head gather, straight off the device C buffer --
    // skips the standalone `qkv` copy and add_bias() pass entirely.
    zero_pad_rows(attn.data(), real_rows, m_padded, D);
    attention_gather_bias_fast(qkv_c, m_padded, real_rows, D, H, HD, W.qkv_bias.data(),
                              s_attn_scratch_.data());
    attention_core(real_rows, D, H, HD, attn.data(), s_attn_scratch_.data(),
                  phase_split ? &timers.attn_phases : nullptr);
  } else {
    attention(qkv.data(), m_padded, real_rows, D, H, HD, attn.data(),
             s_attn_scratch_.data(), phase_split ? &timers.attn_phases : nullptr);
  }
  timers.attention += now_s() - t0;

  if (!device_layout) {
    t0 = now_s();
    if (fast) {
      bf16_fill_parallel(a_bf, attn.data(), n_d);
    } else {
      bf16_fill(a_bf, attn.data(), n_d);
    }
    timers.bf16 += now_s() - t0;
  }
  const float *o_c = kernels_->run(Op::O, device_layout ? nullptr : a_bf,
                                   W.o_slot, &timers.npu_in,
                                   &timers.npu_disp_op[static_cast<size_t>(Op::O)], &timers.npu_out, !resident);
  if (resident) {
    kernels_->run_encoder_norm(static_cast<size_t>(layer), true, timers.encoder_norm);
  } else if (fast) {
    // Fused memcpy + bias + residual: reads the device C buffer ONCE
    // (read-only, trap 27) and writes x once, in the same op order as the
    // three-pass exact path (c+bias, then +x) -- bit-identical, just fewer
    // memory round trips. zero_pad_rows unchanged: padded rows still get
    // discarded after, exactly as the exact path leaves them.
    t0 = now_s();
    add_bias_residual_fast(o_c, W.o_bias.data(), m_padded, D, x);
    zero_pad_rows(x, real_rows, m_padded, D);
    timers.residual += now_s() - t0;
  } else {
    t0 = now_s();
    std::memcpy(o_out.data(), o_c, o_out.size() * sizeof(float));
    add_bias(o_out.data(), W.o_bias.data(), m_padded, D);
    timers.bias += now_s() - t0;
    t0 = now_s();
    add_rows(x, o_out.data(), m_padded, D, x);
    zero_pad_rows(x, real_rows, m_padded, D);
    timers.residual += now_s() - t0;
  }

  // h = LN2(x); fc1 -> GELU -> fc2; x += fc2_out + bias
  auto *fc1_input = a_bf;
  if (!resident) {
    if (fused_fc1) fc1_input = kernels_->fc1_input_buffer();
    const int64_t fc1_stride = fused_fc1 ? kernels_->fc1_input_stride() : D;
    t0 = now_s();
    if (fast) {
      layer_norm_bf16_fast(x, W.ln2_w.data(), W.ln2_b.data(), m_padded, D, fc1_input, fc1_stride);
    } else {
      layer_norm(x, W.ln2_w.data(), W.ln2_b.data(), m_padded, D, h.data());
    }
    timers.layer_norm += now_s() - t0;
    if (!fast) {
      t0 = now_s();
      if (fused_fc1) {
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
        for (int64_t row = 0; row < m_padded; ++row) {
          auto *out = fc1_input + row * fc1_stride;
          bf16_fill(out, h.data() + row * D, D);
          std::fill(out + D, out + fc1_stride, uint16_t{0});
        }
      } else {
        bf16_fill(fc1_input, h.data(), n_d);
      }
      timers.bf16 += now_s() - t0;
    }
  }
  auto &fc1_time = timers.npu_disp_op[static_cast<size_t>(Op::Fc1)];
  auto &fc2_time = timers.npu_disp_op[static_cast<size_t>(Op::Fc2)];
  const float *fc2_c;
  if (fused_fc1) {
    const size_t fc2_slot = kernels_->native_ffn_handoff() ? W.fc2_native_slot : W.fc2_slot;
    fc2_c = kernels_->run_fused_ffn(W.fc1_gelu_slot, fc2_slot,
                                     &timers.npu_in, &fc1_time, &fc2_time, &timers.npu_out,
                                     resident, !resident);
  } else {
    const float *fc1_c = kernels_->run(Op::Fc1, fc1_input, W.fc1_slot,
                                      &timers.npu_in, &fc1_time, &timers.npu_out);
    t0 = now_s();
    if (fast) {
      gelu_bias_bf16_fast(fc1_c, m_padded, FFN, W.fc1_bias.data(), a_bf2);
      timers.gelu += now_s() - t0;
    } else {
      gelu_bias(fc1_c, m_padded, FFN, W.fc1_bias.data(), fc1_h.data());
      timers.gelu += now_s() - t0;
      t0 = now_s();
      bf16_fill(a_bf2, fc1_h.data(), n_ffn);
      timers.bf16 += now_s() - t0;
    }
    fc2_c = kernels_->run(Op::Fc2, a_bf2, W.fc2_slot, &timers.npu_in, &fc2_time, &timers.npu_out);
  }
  if (resident) {
    kernels_->run_encoder_norm(static_cast<size_t>(layer), false, timers.encoder_norm);
  } else if (fast) {
    t0 = now_s();
    add_bias_residual_fast(fc2_c, W.fc2_bias.data(), m_padded, D, x);
    zero_pad_rows(x, real_rows, m_padded, D);
    timers.residual += now_s() - t0;
  } else {
    std::memcpy(fc2_out.data(), fc2_c, fc2_out.size() * sizeof(float));
    t0 = now_s();
    add_bias(fc2_out.data(), W.fc2_bias.data(), m_padded, D);
    timers.bias += now_s() - t0;
    t0 = now_s();
    add_rows(x, fc2_out.data(), m_padded, D, x);
    zero_pad_rows(x, real_rows, m_padded, D);
    timers.residual += now_s() - t0;
  }
}

const std::vector<float> &Encoder::enc_out() const {
  if (enc_out_device_) {
    enc_out_.resize(static_cast<size_t>(T) * static_cast<size_t>(D));
    kernels_->read_encoder_norm(enc_out_.data(), enc_out_.size());
    enc_out_device_ = false;
  }
  return enc_out_;
}

void Encoder::encode(const float *mel, const StageHook &hook, bool pack_cross_cache) {
  encode_window(mel, nullptr, 0, hook, pack_cross_cache);
}

void Encoder::stage_frontend(const Frontend &frontend) {
  if (device_frontend()) kernels_->frontend()->stage_weights(frontend);
}

void Encoder::encode_pcm(const int16_t *pcm, size_t length, bool pack_cross_cache) {
  if (!device_frontend() || !pcm)
    throw std::logic_error("Whisper PCM encode requires the device frontend and stem");
  encode_window(nullptr, pcm, length, {}, pack_cross_cache);
}

void Encoder::encode_window(const float *mel, const int16_t *pcm, size_t length,
                            const StageHook &hook, bool pack_cross_cache) {
  if (pack_cross_cache && (hook || !kernels_->device_cross_cache()))
    throw std::logic_error("Whisper cross cache requires the device packer without stage hooks");
  enc_out_device_ = false;
  const double t_start = now_s();
  device_->reset_encoder_configuration();
  // Every hook call is charged to timers.hook, never to the stage it follows.
  auto H = [&](const std::string &name, const float *d, int64_t r, int64_t c) {
    if (!hook) return;
    const double th = now_s();
    hook(name, d, r, c);
    timers.hook += now_s() - th;
  };
  // Stem: conv1 (M=3072, K=384) -> keep 3000 rows -> conv2 (M=1536, K=3840).
  std::vector<uint16_t> a1_bf;
  double t0 = now_s();
  if (pcm) {
    const double input_before = timers.npu_in;
    kernels_->frontend()->run(pcm, length, timers.npu_in);
    timers.npu_frontend += now_s() - t0 - (timers.npu_in - input_before);
  } else {
    const int64_t n_mel = Geometry::n_mel;
    std::vector<float> mel_tm(static_cast<size_t>(3000) * static_cast<size_t>(n_mel));
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
    for (int64_t t = 0; t < 3000; ++t)
      for (int64_t c = 0; c < n_mel; ++c)
        mel_tm[static_cast<size_t>(t * n_mel + c)] = mel[c * 3000 + t];

    std::vector<float> a1(static_cast<size_t>(3072) * static_cast<size_t>(3 * n_mel));
    im2col(mel_tm.data(), 3000, n_mel, 1, 3072, a1.data());
    timers.im2col += now_s() - t0;

    a1_bf.resize(a1.size());
    t0 = now_s();
    bf16_fill(a1_bf.data(), a1.data(), a1.size());
    timers.bf16 += now_s() - t0;
  }
  // Diagnostic stage hooks still see the FP32 host stem and block intermediates.
  const bool resident = resident_norm() && !hook;
  const bool npu_stem = resident && device_stem();
  std::vector<float> x;
  if (npu_stem) {
    kernels_->run_device_stem(pcm ? nullptr : a1_bf.data(), *weights_, timers.npu_in,
                              timers.npu_disp_op[static_cast<size_t>(Op::Conv1)],
                              timers.npu_disp_op[static_cast<size_t>(Op::Conv2)], timers.encoder_stem);
  } else {
    const float *c1 = kernels_->run(Op::Conv1, a1_bf.data(), weights_->conv1_slot, &timers.npu_in,
                                    &timers.npu_disp_op[static_cast<size_t>(Op::Conv1)], &timers.npu_out);
    std::vector<float> h1(static_cast<size_t>(3000) * static_cast<size_t>(D));
    t0 = now_s();
    // Only the first 3000 rows are ever used downstream, and the C buffer is
    // read-only here -- see gelu_bias() in host_ops.hpp.
    gelu_bias(c1, 3000, D, weights_->conv1_bias.data(), h1.data());
    timers.gelu += now_s() - t0;
    H("conv1", h1.data(), 3000, D);

    std::vector<float> a2(static_cast<size_t>(M) * static_cast<size_t>(3 * D));
    t0 = now_s();
    im2col(h1.data(), 3000, D, 2, M, a2.data());
    timers.im2col += now_s() - t0;
    std::vector<uint16_t> a2_bf(a2.size());
    t0 = now_s();
    bf16_fill(a2_bf.data(), a2.data(), a2.size());
    timers.bf16 += now_s() - t0;
    const float *c2 = kernels_->run(Op::Conv2, a2_bf.data(), weights_->conv2_slot, &timers.npu_in,
                                    &timers.npu_disp_op[static_cast<size_t>(Op::Conv2)], &timers.npu_out);
    x.resize(static_cast<size_t>(M) * static_cast<size_t>(D));
    t0 = now_s();
    gelu_bias(c2, M, D, weights_->conv2_bias.data(), x.data());
    // + positional embedding, rows [0, T) only -- there is no pos[T:].
    for (int64_t r = 0; r < T; ++r) {
      float *xr = x.data() + r * D;
      const float *pr = weights_->pos.data() + r * D;
      for (int64_t c = 0; c < D; ++c) xr[c] += pr[c];
    }
    zero_pad_rows(x.data(), T, M, D);
    timers.gelu += now_s() - t0;
    H("conv2", x.data(), T, D);   // == enc.hidden.0, the input to layer 0
  }
  if (resident)
    kernels_->begin_encoder_norm(npu_stem ? nullptr : x.data(), timers.npu_in, timers.encoder_norm);
  const char *runlist = std::getenv("OW_ENCODER_RUNLIST");
  bool runlist_default = false;
#ifdef __linux__
  runlist_default = kernels_->resident_package();
#endif
  const bool use_runlist = runlist ? std::strcmp(runlist, "1") == 0 : runlist_default;
  const char *double_check = std::getenv("OW_DOUBLE_CHECK");
  const char *phase_profile = std::getenv("OW_ATTN_PHASES");
  const bool batch_layers = resident && fused_qkv() && fused_fc1() && device_->has_encoder_elf() &&
      use_runlist &&
      (!double_check || !*double_check || *double_check == '0') &&
      (!phase_profile || !*phase_profile || *phase_profile == '0');
  for (int64_t i = 0; i < Geometry::n_enc; ++i) {
    if (batch_layers) {
      const auto before_recording = timers;
      device_->record_encoder_layer();
      try {
        run_layer(i, x.data(), T, M, resident);
        device_->finish_encoder_layer();
      } catch (...) {
        device_->cancel_encoder_layer();
        throw;
      }
      // Recording times only host preparation. Report the runlist's
      // aggregate submit-and-wait time separately from the ordinary stages.
      timers = before_recording;
      continue;
    }
    run_layer(i, x.data(), T, M, resident);
    H("enc.hidden." + std::to_string(i + 1), x.data(), T, D);
  }

  std::vector<uint16_t> out_bf;
  if (!resident) {
    enc_out_.resize(static_cast<size_t>(T) * static_cast<size_t>(D));
    std::vector<float> out_full(static_cast<size_t>(M) * static_cast<size_t>(D));
    t0 = now_s();
    layer_norm(x.data(), weights_->ln_w.data(), weights_->ln_b.data(), M, D, out_full.data());
    timers.layer_norm += now_s() - t0;
    std::copy_n(out_full.data(), enc_out_.size(), enc_out_.data());
    H("enc.out", enc_out_.data(), T, D);

    out_bf.resize(out_full.size());
    t0 = now_s();
    bf16_fill(out_bf.data(), out_full.data(), out_bf.size());
    timers.bf16 += now_s() - t0;
  }
  const float *xkv_c = kernels_->run(Op::Xkv, resident ? nullptr : out_bf.data(), weights_->xkv_slot,
                                     &timers.npu_in, &timers.npu_disp_op[static_cast<size_t>(Op::Xkv)],
                                     &timers.npu_out, !pack_cross_cache);
  const int64_t xkv_n = 2 * NDEC * D;
  t0 = now_s();
  if (pack_cross_cache) {
    kernels_->pack_cross_cache();
    xkv_.clear();
    timers.cross_cache += now_s() - t0;
  } else {
    xkv_.assign(static_cast<size_t>(T) * static_cast<size_t>(xkv_n), 0.f);
    for (int64_t r = 0; r < T; ++r)
      std::memcpy(&xkv_[static_cast<size_t>(r) * xkv_n], xkv_c + r * xkv_n, xkv_n * sizeof(float));
    add_bias(xkv_.data(), weights_->xkv_bias.data(), T, xkv_n);
    timers.bias += now_s() - t0;
  }
  enc_out_device_ = resident;

  if (hook) {
    const double th = now_s();
    for (int64_t l = 0; l < NDEC; ++l) {
      std::vector<float> k(static_cast<size_t>(T) * static_cast<size_t>(D));
      std::vector<float> v(static_cast<size_t>(T) * static_cast<size_t>(D));
      for (int64_t r = 0; r < T; ++r) {
        std::memcpy(&k[static_cast<size_t>(r) * D], &xkv_[static_cast<size_t>(r) * xkv_n + 2 * l * D],
                   D * sizeof(float));
        std::memcpy(&v[static_cast<size_t>(r) * D],
                   &xkv_[static_cast<size_t>(r) * xkv_n + (2 * l + 1) * D], D * sizeof(float));
      }
      // Golden's own names (whisper-goldens' dec.<l>.xk / dec.<l>.xv), so the
      // CLI's hook can look them up with no translation table.
      hook("dec." + std::to_string(l) + ".xk", k.data(), T, D);
      hook("dec." + std::to_string(l) + ".xv", v.data(), T, D);
    }
    timers.hook += now_s() - th;
  }

  const auto config = device_->encoder_configuration();
  timers.configuration.runs += config.runs;
  timers.configuration.seconds += config.seconds;
  timers.configuration.batched_runs += config.batched_runs;
  timers.configuration.layer_batches += config.layer_batches;
  timers.configuration.layer_batch_seconds += config.layer_batch_seconds;
  timers.total += now_s() - t_start;
}

int Encoder::stress_qkv(int64_t reps, int64_t n_layers) {
  // Four ops in the order a layer runs them, so the loop also switches
  // instruction streams and A/C transfer sizes between dispatches -- which is
  // what a real encode() does and the 320-dispatch qkv-only version did not.
  const Op ops[4] = {Op::Qkv, Op::O, Op::Fc1, Op::Fc2};
  const int64_t a_k[4] = {D, D, D, FFN};
  const int64_t c_n[4] = {3 * D, D, FFN, D};
  std::vector<std::vector<uint16_t>> a_of(4);
  uint32_t s = 12345;
  for (int j = 0; j < 4; ++j) {
    a_of[j].resize(static_cast<size_t>(M) * static_cast<size_t>(a_k[j]));
    for (size_t i = 0; i < a_of[j].size(); ++i) {   // fixed pseudo-random bf16 pattern
      s = s * 1664525u + 1013904223u;
      a_of[j][i] = static_cast<uint16_t>(0x3B00 | ((s >> 17) & 0xFF));
    }
  }
  std::vector<std::vector<float>> first(static_cast<size_t>(n_layers) * 4);
  int mismatches = 0;
  for (int64_t r = 0; r < reps; ++r) {
    const int64_t layer = (r / 4) % n_layers;
    const int j = static_cast<int>(r % 4);
    const auto &W = weights_->layers[static_cast<size_t>(layer)];
    const size_t slot = j == 0 ? W.qkv_slot : j == 1 ? W.o_slot : j == 2 ? W.fc1_slot : W.fc2_slot;
    const float *c = kernels_->run(ops[j], a_of[j].data(), slot, nullptr, nullptr, nullptr);
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(c_n[j]);
    auto &ref = first[static_cast<size_t>(layer) * 4 + j];
    if (ref.empty()) {
      ref.assign(c, c + n);
      continue;
    }
    for (size_t i = 0; i < n; ++i) {
      if (ref[i] != c[i]) {
        ++mismatches;
        std::fprintf(stderr, "  rep %lld layer %lld: C differs at element %zu (row %zu col %zu): "
                    "%.6f vs %.6f\n", (long long)r, (long long)layer, i, i / (size_t)c_n[j],
                    i % (size_t)c_n[j], (double)ref[i], (double)c[i]);
        break;
      }
    }
  }
  std::fprintf(stderr, "  stress: %lld dispatches over %lld B slots, %d differing from the "
              "layer's first result\n", (long long)reps, (long long)n_layers, mismatches);
  return mismatches;
}

void Encoder::run_layer_from(int64_t layer, const float *input_1500x1280, float *output) {
  std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(D), 0.f);
  for (int64_t r = 0; r < T; ++r)
    std::memcpy(&x[static_cast<size_t>(r) * D], input_1500x1280 + r * D, D * sizeof(float));
  run_layer(layer, x.data(), T, M);
  for (int64_t r = 0; r < T; ++r)
    std::memcpy(output + r * D, &x[static_cast<size_t>(r) * D], D * sizeof(float));
}

}  // namespace ow
