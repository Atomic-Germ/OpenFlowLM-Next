// SPDX-License-Identifier: MIT
#pragma once

#include "npu_device.hpp"
#include <array>
#include <filesystem>
#include <optional>
#include <vector>

namespace whisper_hf {
struct GenerationConfig;
}

namespace ow {

class Encoder;
class NpuWordAlignment;

class ResidentGreedyDecoder {
public:
  ResidentGreedyDecoder(const std::filesystem::path& bundle,
                        const std::filesystem::path& model,
                        const whisper_hf::GenerationConfig& config);

  void share_cross_cache(const Encoder &encoder);
  void attach_alignment(const NpuWordAlignment& alignment);
  bool device_alignment_capture() const { return capture_first_ != 0; }
  bool device_cross_cache() const { return device_cross_cache_; }
  void begin_device_window(int language);
  void begin_window(const std::vector<float>& encoder_kv, int language);
  std::vector<int> generate(const std::vector<int>& prompt = {},
                            std::vector<float>* alignment = nullptr, size_t frames = 0, bool raw_alignment = false);
  bool supports_auto_language() const { return supports_auto_language_; }
  bool supports_prompt() const { return !prefix_relocations_.empty(); }
  bool supports_alignment() const { return alignment_enabled_; }
  int language() const { return language_; }

  struct Timings {
    int steps = 0;
    int prompt_steps = 0;
    int readback_retries = 0;
    int embedding_repairs = 0;
    double dispatch = 0;
    double prompt_dispatch = 0;
    double readback = 0;
    double embedding_repair = 0;
    double alignment_readback = 0;
    double alignment_softmax = 0;
  };
  Timings timings;

private:
  void initialize_window(const float *encoder_kv, int language);
  void stage_initial_activation(const float *activation);
  void set_generation_state(int position, int count, int next);
  void dispatch(size_t slot);
  void dispatch_position(int position);
  void dispatch_prompt(int position, int next);
  void patch_embedding(size_t slot, const std::array<size_t, 2>& locations, int position, int next);
  std::array<int32_t, 8> read_state(int position, int count);
  void check_embedding(int position, int next, std::array<int32_t, 8> state);
  void detect_language(int position, bool use_embedding);
  void set_alignment_capture(bool enable);
  void append_alignment(std::vector<float>& output, size_t frames, bool raw);
  bool device_cross_cache_ = false;
  bool supports_auto_language_ = false;
  bool alignment_enabled_ = false;
  bool alignment_argument_ = false;
  std::vector<std::array<size_t, 2>> prefix_relocations_;
  std::optional<std::array<size_t, 2>> repair_relocations_;
  npue::npu::Device device_;
  npue::npu::Design design_;
  std::array<size_t, 14> streams_{};
  std::array<size_t, 14> alignment_streams_{};
  size_t capture_first_ = 0;
  std::array<size_t, 7> prefix_streams_{};
  size_t repair_stream_ = 0;
  int last_position_;
  int task_;
  int language_ = -1;
  int initial_cap_;
  std::vector<float> initial_, prompt_initial_;
};

} // namespace ow
