#pragma once

#include "npu_device.hpp"
#include <array>
#include <initializer_list>
#include <utility>

namespace open_qwen36 { class GgufFile; }

namespace ow {

struct DecoderDispatchStats {
  double submit_s = 0;
  double wait_s = 0;
  int runs = 0;

  static DecoderDispatchStats read(const npue::npu::Design &design) {
    return {design.t_submit, design.t_wait, design.n_dispatch};
  }
};

// The NPU scores the vocabulary once. The decoder still refines the shortlist
// and control tokens with the original tied BF16 embedding.
class NpuHead {
public:
  NpuHead(const open_qwen36::GgufFile &weights, const std::string &kernels);
  void score(const float *input, float *logits);
  DecoderDispatchStats dispatch_stats() const { return DecoderDispatchStats::read(design_); }

private:
  npue::npu::Device device_;
  npue::npu::Design design_;
};

class NpuFfn {
public:
  NpuFfn(const open_qwen36::GgufFile &weights, const std::string &kernels);
  void up(size_t layer, const float *input, const float *bias, float *output);
  void down(size_t layer, const float *input, const float *bias, float *output);
  DecoderDispatchStats dispatch_stats() const { return DecoderDispatchStats::read(design_); }

private:
  const float *project(size_t layer, size_t slices, const float *input);
  npue::npu::Device device_;
  npue::npu::Design design_;
  std::vector<std::array<size_t, 2>> slots_;
};

enum class DecoderProjection { SelfQkv, SelfOut, CrossQ, CrossOut, FfnUp, FfnDown, Count };

class NpuDecoderProjections {
public:
  NpuDecoderProjections(const open_qwen36::GgufFile &weights, const std::string &kernels, bool attention_projections);
  void linear(size_t layer, DecoderProjection projection, const float *input, float *output);
  void score(const float *input, float *logits);
  DecoderDispatchStats dispatch_stats() const { return DecoderDispatchStats::read(design_); }

private:
  struct Projection {
    size_t weight_slot;
    size_t instruction_slot;
    size_t slices;
    std::vector<float> bias;
  };

  Projection stage(const open_qwen36::GgufFile &weights, size_t instruction, size_t rows,
                   size_t slices, std::initializer_list<std::pair<std::string, bool>> names);
  const float *run(size_t weights, size_t instruction, size_t output_rows, size_t slices, const float *input);

  npue::npu::Device device_;
  npue::npu::Design design_;
  std::vector<std::array<Projection, static_cast<size_t>(DecoderProjection::Count)>> layers_;
};

}  // namespace ow
