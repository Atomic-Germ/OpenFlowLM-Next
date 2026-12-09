// SPDX-License-Identifier: MIT
#pragma once

#include "npu_decoder_projections.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ow {
struct DecoderAlignment;

class NpuDecoderAttention {
public:
  NpuDecoderAttention(const std::string &kernels, bool cross, bool self);
  bool cross_enabled() const { return !cross_slots_.empty(); }
  bool self_enabled() const { return !self_slots_.empty(); }
  DecoderDispatchStats dispatch_stats() const { return DecoderDispatchStats::read(design_); }
  void set_encoder_output(const float *xkv);
  void cross(size_t layer, const float *query, float *output, const DecoderAlignment *alignment);
  void self(size_t layer, size_t position, const float *query,
            const float *key, const float *value, float *output);

private:
  const float *dispatch(size_t slot, size_t stream, const float *query, float *output,
                        size_t active_rows, size_t blocks);
  npue::npu::Device device_;
  npue::npu::Design design_;
  size_t self_stream_ = 0;
  std::vector<size_t> cross_slots_, self_slots_;
};
}  // namespace ow
