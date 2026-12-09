// SPDX-License-Identifier: MIT
#include "npu_alignment.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ow {
namespace {
constexpr size_t width = 464, chunk = 8, max_blocks = 244, frame_samples = 320;
constexpr size_t matrix_bytes = NpuWordAlignment::max_tokens * NpuWordAlignment::heads * NpuWordAlignment::padded_frames * sizeof(float);
constexpr size_t capture_row_bytes = NpuWordAlignment::heads * NpuWordAlignment::capture_frames * sizeof(float);
constexpr size_t capture_view_bytes = NpuWordAlignment::max_tokens * capture_row_bytes;
constexpr size_t capture_storage_bytes = (2 * NpuWordAlignment::max_tokens - 1) * capture_row_bytes;
constexpr size_t row_bytes = NpuWordAlignment::padded_frames * sizeof(float);
constexpr std::array<size_t, 6> token_extents{16, 32, 64, 128, 256, 448};
constexpr std::array<size_t, 6> dtw_extents{16, 32, 64, 128, 192, max_blocks};

std::vector<size_t> dtw_buffer_bytes(bool device_diagonals) {
  std::vector<size_t> buffers{(1 + chunk * max_blocks) * width * sizeof(float),
                              chunk * max_blocks * width * sizeof(uint16_t), width * sizeof(int32_t)};
  if (device_diagonals) buffers.push_back(NpuWordAlignment::max_tokens * row_bytes);
  return buffers;
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void load_streams(npue::npu::Design& design, const std::array<size_t, 6>& extents,
                  std::array<size_t, 6>& slots) {
  for (size_t i = 1; i < slots.size(); ++i)
    slots[i] = design.load_instr({}, "extent" + std::to_string(extents[i]));
}

size_t extent_index(const std::array<size_t, 6>& extents, size_t needed) {
  return std::lower_bound(extents.begin(), extents.end(), needed) - extents.begin();
}
}  // namespace

NpuWordAlignment::Image NpuWordAlignment::read_image(std::filesystem::path path) {
  path.replace_extension(".json");
  if (!std::filesystem::exists(path)) return {};
  std::ifstream file(path);
  const auto manifest = nlohmann::json::parse(file);
  return {manifest.value("device_capture", false), manifest.value("device_diagonals", false)};
}

NpuWordAlignment::NpuWordAlignment(const std::filesystem::path& elf)
    : image_(read_image(elf)),
      device_(elf.string()),
      softmax_(device_, {image_.capture ? capture_storage_bytes : matrix_bytes, matrix_bytes}, "softmax", "extent16"),
      scores_(device_, {matrix_bytes, row_bytes, matrix_bytes}, "scores", "extent16"),
      reduce_(device_, {matrix_bytes, max_tokens * row_bytes}, "reduce", "extent16"),
      dtw_(device_, dtw_buffer_bytes(image_.diagonals), "dtw", "extent16") {
  load_streams(softmax_, token_extents, softmax_streams_);
  if (image_.capture) {
    for (size_t i = 0; i < token_extents.size(); ++i)
      capture_streams_[i] = softmax_.load_instr({}, "capture" + std::to_string(token_extents[i]));
    std::memset(softmax_.host_ptr(0), 0, capture_storage_bytes);
    softmax_.sync_to_device(0);
    capture_first_ = softmax_.stage_views(0, softmax_, 0, capture_row_bytes, capture_view_bytes, max_tokens);
  }
  load_streams(scores_, token_extents, score_streams_);
  load_streams(reduce_, token_extents, reduce_streams_);
  load_streams(dtw_, dtw_extents, dtw_streams_);
  scores_.bind(0, scores_.stage_alias(0, softmax_, 1, 0, matrix_bytes));
  reduce_.bind(0, reduce_.stage_alias(0, scores_, 2, 0, matrix_bytes));
  if (image_.diagonals) {
    const size_t bytes = max_tokens * row_bytes;
    dtw_.bind(3, dtw_.stage_alias(3, reduce_, 1, 0, bytes));
    std::fill_n(static_cast<float*>(dtw_.host_ptr(0)), (1 + chunk * max_blocks) * width, -1.0e20f);
    dtw_.sync_to_device(0);
  }
  for (const auto& output : {std::pair{&softmax_, 1}, {&scores_, 2}, {&reduce_, 1}, {&dtw_, 1}, {&dtw_, 2}}) {
    std::memset(output.first->host_ptr(output.second), 0, output.first->info().buffer_bytes[output.second]);
    output.first->sync_to_device(output.second);
  }
}

size_t NpuWordAlignment::share_capture(npue::npu::Design& decoder, size_t arg, bool paired) const {
  if (!image_.capture) throw std::logic_error("word alignment capture streams are unavailable");
  return decoder.stage_views(arg, softmax_, 0, capture_row_bytes,
                             (paired ? 2 : 1) * capture_row_bytes, max_tokens - paired);
}

std::vector<TokenTiming> NpuWordAlignment::align(const float* logits, size_t tokens, size_t frames,
                                                 size_t begin_sample, size_t end_sample) {
  return align_rows(logits, std::nullopt, tokens, frames, begin_sample, end_sample);
}

std::vector<TokenTiming> NpuWordAlignment::align_device(size_t capture_row, size_t tokens, size_t frames,
                                                        size_t begin_sample, size_t end_sample) {
  if (!supports_device_capture() || capture_row > max_tokens || tokens > max_tokens - capture_row)
    throw std::invalid_argument("invalid Whisper alignment capture row range");
  return align_rows(nullptr, capture_row, tokens, frames, begin_sample, end_sample);
}

std::vector<TokenTiming> NpuWordAlignment::align_rows(const float* logits, std::optional<size_t> capture_row,
                                                      size_t tokens, size_t frames, size_t begin_sample,
                                                      size_t end_sample) {
  if (!tokens) return {};
  if ((!logits && !capture_row) || tokens > max_tokens || frames == 0 || frames > 1500 || end_sample < begin_sample)
    throw std::invalid_argument("invalid Whisper device alignment geometry");
  const size_t first = std::min(begin_sample / frame_samples, frames - 1);
  const size_t limit = std::min((end_sample + frame_samples - 1) / frame_samples, frames);
  if (limit <= first || tokens == 1)
    return std::vector<TokenTiming>(tokens, {begin_sample, end_sample});
  const size_t length = limit - first;
  const size_t t = extent_index(token_extents, tokens);
  const size_t d = extent_index(dtw_extents, (tokens + length + chunk - 2) / chunk);

  auto start = now_s();
  if (capture_row) {
    softmax_.bind(0, capture_first_ + *capture_row);
    softmax_.bind_instr(capture_streams_[t]);
  } else {
    softmax_.bind(0, 0);
    softmax_.bind_instr(softmax_streams_[t]);
    auto* softmax_input = static_cast<float*>(softmax_.host_ptr(0));
    const size_t row_words = heads * padded_frames;
    std::copy_n(logits, tokens * row_words, softmax_input);
    std::fill(softmax_input + tokens * row_words, softmax_input + token_extents[t] * row_words, 0.0f);
    softmax_.sync_to_device(0, token_extents[t] * row_words * sizeof(float));
  }
  auto* params = static_cast<int32_t*>(scores_.host_ptr(1));
  std::fill_n(params, padded_frames, 0);
  params[0] = static_cast<int32_t>(tokens);
  params[1] = static_cast<int32_t>(first);
  params[2] = static_cast<int32_t>(length);
  params[3] = static_cast<int32_t>(token_extents[t]);
  scores_.sync_to_device(1);
  timings.packing += now_s() - start;

  start = now_s();
  softmax_.dispatch_only();
  scores_.bind_instr(score_streams_[t]);
  scores_.dispatch_only();
  reduce_.bind_instr(reduce_streams_[t]);
  reduce_.dispatch_only();
  timings.compute += now_s() - start;

  start = now_s();
  auto* diagonals = static_cast<float*>(dtw_.host_ptr(0));
  const size_t blocks = dtw_extents[d];
  constexpr size_t stripe_width = 8;
  const int32_t geometry[] = {static_cast<int32_t>(tokens), static_cast<int32_t>(length),
                              static_cast<int32_t>(blocks),
                              static_cast<int32_t>(std::min(max_tokens, blocks * chunk) / stripe_width)};
  if (image_.diagonals) {
    std::memcpy(diagonals, geometry, sizeof(geometry));
    dtw_.sync_to_device(0, sizeof(geometry));
  } else {
    reduce_.sync_from_device(1, tokens * row_bytes);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const auto* values = static_cast<const float*>(reduce_.host_ptr(1));
    const size_t packed_words = (1 + chunk * blocks) * width;
    std::fill_n(diagonals, packed_words, -1.0e20f);
    std::memcpy(diagonals, geometry, sizeof(geometry));
    for (size_t diagonal = 0; diagonal < tokens + length - 1; ++diagonal) {
      const size_t low = diagonal >= length ? diagonal - length + 1 : 0;
      const size_t high = std::min(diagonal + 1, tokens);
      auto* dst = diagonals + (1 + diagonal) * width + 1;
      for (size_t token = low; token < high; ++token)
        dst[token] = values[token * padded_frames + diagonal - token];
    }
    dtw_.sync_to_device(0, packed_words * sizeof(float));
  }
  timings.packing += now_s() - start;

  start = now_s();
  dtw_.bind_instr(dtw_streams_[d]);
  dtw_.dispatch_only();
  timings.compute += now_s() - start;
  ++timings.segments;
  dtw_.sync_from_device(2);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto* starts = static_cast<const int32_t*>(dtw_.host_ptr(2));
  if (starts[0] != 0 || static_cast<size_t>(starts[tokens - 1]) >= length ||
      !std::is_sorted(starts, starts + tokens))
    throw std::runtime_error("invalid Whisper device alignment traceback");
  std::vector<TokenTiming> timing(tokens);
  size_t previous = begin_sample;
  for (size_t token = 0; token < tokens; ++token) {
    const size_t end = token + 1 == tokens ? end_sample
        : std::clamp((first + static_cast<size_t>(starts[token + 1])) * frame_samples, previous, end_sample);
    timing[token] = {previous, end};
    previous = end;
  }
  return timing;
}
}  // namespace ow
