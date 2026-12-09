//===- encoder.hpp -------------------------------------------*- C++ -*-===//
//
// open_whisper -- the Whisper-large-v3-turbo ENCODER: NPU GEMM for every
// matrix product, everything else (im2col, LayerNorm, GELU, attention, bias,
// residual, bf16 rounding) on the host in fp32. Phase 2b, issue #72. No
// decoder here -- see cli.cpp for the layer-by-layer gate this exists for.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fa_attention.hpp"
#include "host_ops.hpp"
#include "kernels.hpp"
#include "npu_device.hpp"
#include "weights.hpp"

namespace ow {

// Host wall-clock only (rule 1 of this project's NPU work: never an NPU
// performance claim). `npu_wait` is submit+wait for every GEMM dispatch --
// dominated by the hardware, but still a HOST observation of how long the
// call took, not a hardware trace.
struct Timers {
  double im2col = 0, bf16 = 0, layer_norm = 0, gelu = 0, bias = 0, residual = 0;
  double attention = 0, encoder_norm = 0, encoder_stem = 0, cross_cache = 0;
  double npu_frontend = 0;
  // attention(), split: the two GEMMs a kernel set could take, and the softmax
  // that stays on the host whatever happens to them. Only filled when
  // OW_ATTN_PHASES=1, because the split costs about 2% of the call.
  AttnPhases attn_phases;
  // NPU attention timings, including either device QKV preparation or
  // host repack and readback.
  FaPhases fa_phases;
  npue::npu::EncoderConfiguration configuration;
  double npu_in = 0, npu_dispatch = 0, npu_out = 0;
  // Dispatch time split by stream, so the array's cost can be compared against
  // each shape's own DRAM traffic rather than against one aggregate.
  double npu_disp_op[static_cast<size_t>(Op::Count)] = {};
  // The StageHook's own cost, which is GATE work and not part of an encode:
  // cli.cpp compares every stage against a float64 golden, 43 tensors (conv1,
  // conv2, 32 layer outputs, enc.out, 8 decoder cross-attention K/V), all
  // [1500, 1280] but conv1's 3000 rows. It runs inside encode(), so before this
  // bucket existed it sat in `total` unattributed -- about a quarter of it --
  // and flattered every other bucket's share. Zero when no hook is passed, which is production.
  double hook = 0;
  double total = 0;
};

// Called after each stage with the FIRST `rows` rows of a [*, cols]
// row-major fp32 buffer -- the caller (cli.cpp) compares these against
// float64 golden tensors. `name` is one of: "conv1", "conv2",
// "enc.hidden.<1..32>" (output of layer <name-1>), "enc.out",
// "dec.<0..3>.xk", "dec.<0..3>.xv" (golden's own names for cross-attention K/V).
using StageHook = std::function<void(const std::string &name, const float *data,
                                     int64_t rows, int64_t cols)>;

class Encoder {
public:
  enum class TiledWeights { Retain, ReleaseAfterStaging };

  // Throws on anything weights.hpp/kernels.hpp throw on: a container this
  // build does not recognise, a kernel set that does not match it, or no
  // usable NPU device.
  Encoder(const std::string &model_dir, const std::string &kernels_dir_hint,
          TiledWeights tiled_weights = TiledWeights::Retain, bool resident_worker = false);

  // Full forward pass over one 30 s window. `mel` is [128, 3000] row-major
  // (channel-major, as Whisper's feature extractor produces it).
  void encode(const float *mel, const StageHook &hook = nullptr, bool pack_cross_cache = false);
  void stage_frontend(const Frontend &frontend);
  void encode_pcm(const int16_t *pcm, size_t length, bool pack_cross_cache = false);
  bool share_cross_cache(npue::npu::Design &decoder, size_t arg) const {
    return kernels_->share_cross_cache(decoder, arg);
  }

  // Teacher forcing: run ONE encoder layer from an externally supplied
  // [1500, 1280] input (e.g. a golden enc.hidden.<i>), independent of
  // whatever encode() last computed. `output` is [1500, 1280].
  void run_layer_from(int64_t layer, const float *input_1500x1280, float *output);

  // Diagnostic: dispatch the SAME qkv GEMM `reps` times, cycling the staged B
  // slot across layers the way encode() does, and report any dispatch whose C
  // differs from that layer's first C. The array itself is bit-deterministic
  // (five identical harness dispatches agree byte for byte), so a mismatch
  // here is this engine's own dispatch path, not the hardware.
  int stress_qkv(int64_t reps, int64_t n_layers);

  // Rows [0,1500) of the cross-attention K|V for decoder layer `l`
  // (0..3), valid after encode(). d_model wide each; xkv() is the raw fused
  // [1500, 10240] = k0|v0|k1|v1|k2|v2|k3|v3.
  const std::vector<float> &xkv() const { return xkv_; }
  const std::vector<float> &enc_out() const;  // [1500,1280], downloads on demand

  const KernelSet &kernel_set() const { return *kernels_; }
  const Weights &weights() const { return *weights_; }

  // Pre-formatted "value (source)" strings for the startup summary
  // (engine_adapter.cpp's config_summary()) -- built once in the
  // constructor, next to the printf that shows the same thing.
  const std::string &attn_summary() const { return attn_summary_; }
  const std::string &host_fast_summary() const { return host_fast_summary_; }
  bool host_fast() const { return host_fast_; }
  bool fused_fc1() const { return kernels_->fused_fc1(); }
  bool device_attention() const { return fa_attn_ && fa_attn_->device_layout(); }
  bool fused_qkv() const { return device_attention() && kernels_->fused_qkv_design(); }
  bool qkv_native_weights() const { return fused_qkv() && kernels_->qkv_native_weights(); }
  bool packed_qk_attention() const { return fused_qkv() && kernels_->packed_qk_attention(); }
  bool fc1_native_operands() const { return resident_norm() && kernels_->fc1_native_operands(); }
  bool native_ffn_handoff() const { return fc1_native_operands() && kernels_->native_ffn_handoff(); }
  bool shared_native_ffn() const { return native_ffn_handoff() && kernels_->shared_native_ffn(); }
  bool device_frontend() const { return device_stem() && kernels_->device_frontend(); }
  bool device_stem() const { return resident_norm() && kernels_->device_stem(); }
  bool resident_norm() const { return host_fast_ && kernels_->resident_norm(); }
  bool mapped_gemm_input() const { return mapped_gemm_input_; }

  Timers timers;

private:
  void encode_window(const float *mel, const int16_t *pcm, size_t length,
                     const StageHook &hook, bool pack_cross_cache);
  // Runs one encoder layer IN PLACE on a [Geometry::max_src_pos-rounded-up,
  // d_model] buffer already zero-padded beyond `real_rows`. Shared by
  // encode()'s chained path and run_layer_from()'s isolated one.
  void run_layer(int64_t layer, float *x /* [m_padded, d_model] */, int64_t real_rows,
                int64_t m_padded, bool resident = false);

  std::unique_ptr<npue::npu::Device> device_;
  std::unique_ptr<Weights> weights_;
  std::unique_ptr<KernelSet> kernels_;

  // NPU FlashAttention. OW_ATTN unset means auto: used whenever a usable
  // kernel is found at <kernels_dir>/fa (fa.json parsed and its geometry
  // checked), otherwise host; OW_ATTN=npu requires it, OW_ATTN=host never
  // uses it. Resident for the Encoder's lifetime, like kernels_'s Design;
  // null when attention runs on the host.
  std::unique_ptr<FaAttention> fa_attn_;
  bool use_fa_attn_ = false;
  std::string attn_summary_, host_fast_summary_;
  bool host_fast_ = false;
  bool mapped_gemm_input_ = false;

  mutable std::vector<float> enc_out_;   // [1500, 1280]
  mutable bool enc_out_device_ = false;
  std::vector<float> xkv_;       // [1500, 10240], set by encode()

  // run_layer()'s scratch, allocated on the first layer and reused by every
  // layer and every later call. It used to be eight local std::vectors, which
  // is 106 MB per layer and 3.4 GB across 32 -- all value-initialised by the
  // vector constructor and then immediately overwritten, and none of it inside
  // any stage timer, so it was most of ENCODE's unattributed time.
  //
  // Reuse is safe because every one of these is written in full before it is
  // read: layer_norm and gelu_bias write all m_padded rows, bf16_fill writes
  // its whole size, three are a full-size memcpy of a GEMM's C, and attention
  // writes rows [0, t) and then zero_pad_rows clears the rest. Nothing here
  // can carry a previous layer's rows forward -- which the per-layer golden
  // cosines would catch, and do.
  std::vector<float> s_h_, s_qkv_, s_attn_, s_o_out_, s_fc1_h_, s_fc2_out_;
  std::vector<uint16_t> s_a_bf_, s_a_bf2_;
  std::vector<float> s_attn_scratch_;   // 3 * t * d, attention()'s head gather
};

}  // namespace ow
