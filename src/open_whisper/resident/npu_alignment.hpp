// SPDX-License-Identifier: MIT
#pragma once

#include "alignment.hpp"
#include "npu_device.hpp"

#include <array>
#include <filesystem>
#include <optional>

namespace ow {

// The four postprocessing stages share one ELF context. The worker
// supplies decoder scores and segment bounds, and receives frame starts.
class NpuWordAlignment {
public:
  static constexpr size_t heads = 6, padded_frames = 1504, capture_frames = 2048, max_tokens = 448;

  explicit NpuWordAlignment(const std::filesystem::path& elf);
  std::vector<TokenTiming> align(const float* logits, size_t tokens, size_t frames,
                                size_t begin_sample, size_t end_sample);

  bool supports_device_capture() const { return image_.capture; }
  bool device_diagonals() const { return image_.diagonals; }
  size_t share_capture(npue::npu::Design& decoder, size_t arg, bool paired = false) const;
  std::vector<TokenTiming> align_device(size_t capture_row, size_t tokens, size_t frames,
                                       size_t begin_sample, size_t end_sample);

  struct Timings {
    double compute = 0.0;
    double packing = 0.0;
    int segments = 0;
  };
  Timings timings;

private:
  std::vector<TokenTiming> align_rows(const float* logits, std::optional<size_t> capture_row,
                                      size_t tokens, size_t frames, size_t begin_sample, size_t end_sample);
  struct Image { bool capture = false, diagonals = false; };
  static Image read_image(std::filesystem::path path);
  Image image_;
  npue::npu::Device device_;
  npue::npu::Design softmax_;
  npue::npu::Design scores_;
  npue::npu::Design reduce_;
  npue::npu::Design dtw_;
  std::array<size_t, 6> softmax_streams_{};
  std::array<size_t, 6> capture_streams_{};
  size_t capture_first_ = 0;
  std::array<size_t, 6> score_streams_{};
  std::array<size_t, 6> reduce_streams_{};
  std::array<size_t, 6> dtw_streams_{};
};

}  // namespace ow
