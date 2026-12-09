// SPDX-License-Identifier: MIT
#pragma once

#include "npu_adaptive.hpp"
#include "npu_device.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <vector>

namespace whisper_hf { struct GenerationConfig; }

namespace ow {
class Encoder;
class NpuWordAlignment;

class NpuSampledDecoder {
public:
  NpuSampledDecoder(const std::filesystem::path& elf, const std::filesystem::path& bundle,
                    const std::filesystem::path& tokenizer, const whisper_hf::GenerationConfig& config);
  void share_cross_cache(const Encoder& encoder);
  void attach_alignment(const NpuWordAlignment& alignment);
  bool device_alignment_capture() const { return capture_first_ != 0; }
  bool supports_alignment() const { return image_.alignment; }
  bool fused_sampling() const { return image_.fused; }
  bool resident_embedding() const { return image_.embedding; }
  bool device_cross_cache() const { return device_cross_cache_; }
  NpuAdaptive* adaptive() { return adaptive_ ? &*adaptive_ : nullptr; }
  void begin_window(const std::vector<float>& encoder_kv);
  void begin_device_window();

  struct Sequence {
    std::vector<int> tokens;
    std::vector<float> logprobs;
    double no_speech = 0.0;
    NpuAdaptive::PieceSpan pieces;
  };
  Sequence generate(const std::vector<int>& prompt, int& language, int no_speech,
                    double temperature, std::vector<float>* alignment);

  struct Timings {
    size_t steps = 0, selections = 0, piece_flushes = 0, device_embedding_steps = 0;
    size_t paired_dispatches = 0, discarded_steps = 0, capture_copies = 0;
    size_t device_draws = 0, host_draws = 0, cache_header_uploads = 0, policy_uploads = 0;
    double embedding = 0, dense = 0, selection = 0, readback = 0, alignment_readback = 0;
  } timings;
  void begin_request();
  npue::npu::EncoderConfiguration configuration() const { return device_.encoder_configuration(); }

private:
  struct Image {
    bool fused = false, alignment = false, embedding = false, capture = false;
    bool device_draw = false, adaptive = false, adaptive_pieces = false, adaptive_scores = false;
    bool position_geometry = false, sampled_history = false, device_embedding = false, paired = false;
    bool paired_capture = false;
  };
  static Image read_image(const std::filesystem::path& elf, const whisper_hf::GenerationConfig& config);

  struct Policy {
    bool sot = false;
    int language = -1, no_speech = -1, count = 0;
    int last = -1, previous = -1, latest = -1;
    double temperature = 0;
  };
  struct DeviceRandom {
    uint32_t key;
    uint64_t counter;
  };
  struct Selection {
    int token;
    float logprob;
    float no_speech;
  };
  void initialize_cache(const float* encoder_kv);
  void set_alignment_capture(bool enable);
  void append_alignment(std::vector<float>& output);
  void bind_embedding(int token, size_t position);
  void step(int token, size_t position, bool capture = false, bool select = false, bool previous_selection = false);
  void prepare_selection(const Policy& policy);
  Selection decode(int token, size_t position, const Policy& policy, bool capture = false);
  Selection read_selection(const Policy& policy);
  Selection parse_selection(const float* selected, const Policy& policy);
  std::array<Selection, 2> decode_pair(size_t position, const Policy& policy, bool capture);

  Image image_;
  npue::npu::Device device_;
  npue::npu::Design dense_;
  std::optional<NpuAdaptive> adaptive_;
  std::optional<npue::npu::Design> embedding_, probability_;
  std::optional<DeviceRandom> device_random_;
  std::optional<std::mt19937> legacy_random_;
  const whisper_hf::GenerationConfig& config_;
  std::array<size_t, 14> streams_{}, capture_streams_{}, prefix_streams_{};
  std::array<size_t, 14> continuation_streams_{}, continuation_capture_streams_{}, paired_streams_{}, paired_capture_streams_{};
  std::array<uint32_t, 8 * 256> allowed_{}, begin_allowed_{};
  size_t slab_first_ = 0, position_first_ = 0, capture_first_ = 0, piece_stream_ = 0, selected_first_ = 0;
  size_t embedding_inputs_first_ = 0;
  size_t paired_positions_first_ = 0, paired_inputs_first_ = 0, paired_selections_first_ = 0;
  size_t paired_capture_first_ = 0, capture_compact_stream_ = 0;
  bool device_cross_cache_ = false;
};
}  // namespace ow
