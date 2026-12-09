//===- kernels.hpp -------------------------------------------*- C++ -*-===//
//
// open_whisper -- locate and validate the whisper_gemm kernel set (one
// xclbin, seven instruction streams, over ONE hw_context) and drive it.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "frontend.hpp"
#include "npu_device.hpp"
#include <utility>
#include <vector>

namespace ow {

class Weights;

enum class Op : size_t { Conv1 = 0, Conv2, Qkv, O, Fc1, Fc2, Xkv, Count };

struct StreamShape {
  int64_t M = 0, K = 0, N = 0;
  size_t instr_slot = 0;   // Design::bind_instr() argument
};

const char *op_name(Op op);

// The shape each stream must have: whisper-large-v3-turbo's geometry with its 1500 frames
// padded to 1536. open_kernels/designs/whisper_gemm/whisper_gemm.py's STREAMS is the other
// copy, and the exporter builds every stream from it.
StreamShape expected_shape(Op op);

// Refuse a stream whose recorded shape is not that one. design.json is DATA: the engine
// sizes its A and C buffers from the geometry it was compiled for, while run() takes its
// transfer sizes from these fields -- so a stale or hand-edited design.json would memcpy
// and DMA the wrong number of bytes instead of being refused. Free function, so the guard
// is reachable without a device (guards_test.cpp).
void check_stream_shape(const std::string &where, Op op, int64_t M, int64_t K, int64_t N);

// Finds the kernel set directory (PHLEGM_WHISPER_KERNELS_DIR env var, else
// <model_dir>/open_kernels, else throws), validates whisper_kernels.json
// against model_dir's config.json (hf_config_check), and validates
// design.json's b_layout against the tile tuple the caller tiled its weights
// with. Refuses rather than dispatching against a mismatched kernel set.
class KernelSet {
public:
  KernelSet(npue::npu::Device &dev, const std::string &kernels_dir_hint,
           const std::string &model_dir, int64_t weights_tile_k,
           int64_t weights_tile_n, int64_t weights_mac_s, int64_t weights_mac_t,
           bool allow_native_only = false, bool use_device_layout = false);

  // Resolve the directory the constructor would use, without opening the
  // device -- exposed so the CLI can print it.
  static std::string resolve_dir(const std::string &kernels_dir_hint,
                                 const std::string &model_dir);

  struct BLayout {
    int64_t tile_k = 0, tile_n = 0, mac_s = 0, mac_t = 0;
  };
  // Reads design.json's b_layout tuple, so Weights can tile with the SAME
  // tuple the KernelSet constructor will then check it against -- no device,
  // no xclbin load, just the tuple this depends on before it can be built.
  static BLayout read_b_layout(const std::string &kernels_dir);
  static std::string one_context_path(const std::string &kernels_dir, bool required);

  npue::npu::Design &design() { return *design_; }
  const StreamShape &shape(Op op) const {
    return shapes_[static_cast<size_t>(op)];
  }
  const std::string &dir() const { return dir_; }

  // "bf16", "bf16 via bfp16 emulation", or "UNRECORDED" -- the same string
  // the constructor already prints as "datapath", read from whisper_kernels.json's
  // emulate_bfp16 field rather than assumed (CLAUDE.md rule 8/8b). For the
  // startup summary (engine_adapter.cpp's config_summary()).
  const std::string &datapath() const { return datapath_; }

  // Stage a tiled bf16 [K,N] operand once; returns the slot for run()'s
  // `b_slot`. `elems` is K*N (element count, not bytes).
  size_t stage_b(const uint16_t *tiled, size_t elems);

  bool device_attention_available() const { return device_attention_available_; }
  bool resident_package() const { return resident_package_; }
  npue::npu::Design *fused_qkv_design() const { return qkv_fused_.get(); }
  bool qkv_native_weights() const { return qkv_native_weights_; }
  bool qkv_native_only() const { return qkv_native_only_; }
  bool packed_qk_attention() const { return packed_qk_attention_; }
  std::pair<size_t, size_t> stage_qkv(const std::vector<uint16_t> &tiled,
                                     const std::vector<float> &bias);
  void run_fused_qkv(const uint16_t *input, size_t slot, double &t_in, double &t_dispatch);
  bool fused_fc1() const { return static_cast<bool>(fc1_gelu_); }
  bool fc1_native_operands() const { return static_cast<bool>(fc1_pack_); }
  bool native_ffn_handoff() const { return shared_native_ffn_ || static_cast<bool>(fc2_native_); }
  bool shared_native_ffn() const { return shared_native_ffn_; }
  std::pair<size_t, size_t> stage_fc1(const std::vector<uint16_t> &tiled,
                                     const std::vector<float> &bias);
  std::pair<size_t, size_t> stage_fc2(const std::vector<uint16_t> &tiled);
  uint16_t *fc1_input_buffer();
  int64_t fc1_input_stride() const;
  const float *run_fused_ffn(size_t fc1_slot, size_t fc2_slot, double *t_in,
                            double *t_fc1, double *t_fc2, double *t_out,
                            bool device_input = false, bool read_output = true);
  bool device_cross_cache() const { return static_cast<bool>(cross_cache_); }
  bool share_cross_cache(npue::npu::Design &decoder, size_t arg) const;
  void stage_cross_cache(const Weights &weights);
  void pack_cross_cache();

  NpuFrontend *frontend() { return frontend_.get(); }
  bool device_frontend() const { return static_cast<bool>(frontend_); }
  bool device_stem() const { return static_cast<bool>(stem_conv1_); }
  void stage_encoder_stem(const Weights &weights);
  void run_device_stem(const uint16_t *input, const Weights &weights, double &t_in,
                       double &t_conv1, double &t_conv2, double &t_activation);
  bool resident_norm() const { return static_cast<bool>(encoder_norm_); }
  void stage_encoder_norm(const Weights &weights);
  // A null stem starts from the device-resident Conv2 activation.
  void begin_encoder_norm(const float *stem, double &upload, double &dispatch);
  void run_encoder_norm(size_t layer, bool after_attention, double &dispatch);
  void read_encoder_norm(float *output, size_t elements);

  // The GEMM reads this buffer. The caller can fill it directly before run().
  uint16_t *input_buffer();

  // One GEMM dispatch. `a_bf16` is `shape(op).M * shape(op).K` bf16 values,
  // row-major [M,K] -- the caller must have already zero-filled any padded
  // rows, since a GEMM computes each output row independently and never
  // mixes rows, so padding is a per-row concern the kernel cannot see.
  // A null input consumes the A BO that was filled by a prior device stream.
  // When read_output is true, returns a pointer into the GEMM C buffer
  // (FP32, row-major [M,N]), valid until the next GEMM dispatch.
  const float *run(Op op, const uint16_t *a_bf16, size_t b_slot, double *t_in,
                   double *t_disp, double *t_out, bool read_output = true);

private:
  const float *run_stream(Op op, size_t instr_slot, const uint16_t *a_bf16, size_t b_slot,
                          double *t_in, double *t_disp, double *t_out, bool read_output);
  const float *run_projection(npue::npu::Design &design, Op op, size_t instr_slot,
                              const uint16_t *a_bf16, size_t b_slot, size_t c_slot,
                              double *t_in, double *t_disp, double *t_out, bool read_output);
  std::pair<size_t, size_t> stage_b_with_bias(npue::npu::Design &fused,
                                             const std::vector<uint16_t> &tiled,
                                             const std::vector<float> &bias);
  void dispatch_encoder_norm(size_t projection, size_t params, bool to_fc1, double &seconds);
  std::string dir_;
  std::unique_ptr<npue::npu::Design> design_;
  std::unique_ptr<npue::npu::Design> qkv_fused_;
  std::unique_ptr<npue::npu::Design> fc1_gelu_;
  std::unique_ptr<npue::npu::Design> fc1_pack_;
  std::unique_ptr<npue::npu::Design> fc2_native_;
  std::unique_ptr<npue::npu::Design> encoder_norm_;
  std::unique_ptr<npue::npu::Design> stem_conv1_, stem_conv2_;
  std::unique_ptr<npue::npu::Design> cross_cache_;
  std::unique_ptr<NpuFrontend> frontend_;
  std::array<size_t, 2> norm_input_slots_{}, norm_output_slots_{}, norm_instr_slots_{}, norm_bf16_slots_{};
  std::vector<std::array<size_t, 2>> norm_layer_slots_;
  size_t norm_seed_slot_ = 0, norm_projection_slot_ = 0, norm_current_ = 0;
  size_t gelu_output_slot_ = 0, fused_fc2_instr_slot_ = 0;
  size_t native_fc2_output_slot_ = 0;
  std::array<StreamShape, static_cast<size_t>(Op::Count)> shapes_{};
  std::string datapath_;
  bool device_attention_available_ = false;
  bool qkv_native_weights_ = false;
  bool qkv_native_only_ = false;
  bool packed_qk_attention_ = false;
  bool compact_fc1_input_ = false;
  bool fc1_native_only_ = false;
  bool shared_native_ffn_ = false;
  bool resident_package_ = false;
};

}  // namespace ow
