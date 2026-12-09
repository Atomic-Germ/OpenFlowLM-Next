// SPDX-License-Identifier: MIT
#include "resident_greedy.hpp"
#include "resident_cache.hpp"
#include "npu_alignment.hpp"
#include "encoder.hpp"
#include "generation_hf.hpp"
#include "host_ops.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ow {
namespace {
using namespace resident_cache;
constexpr size_t arena_norm = 88320, arena_words = arena_norm + 2 * width;
constexpr size_t winner_words = 2832;
constexpr size_t alignment_record_words = NpuWordAlignment::capture_frames;
const std::vector<std::pair<int, int>> alignment_heads{
    {2, 4}, {2, 11}, {3, 3}, {3, 6}, {3, 11}, {3, 14}};
const size_t alignment_words = alignment_heads.size() * alignment_record_words;
constexpr int vocab = 51866, eos = 50257, sot = 50258, no_timestamps = 50364;
constexpr int first_language = 50259, past_language = 50359;
constexpr int choose_language = -2, force_token = -1;

std::array<int32_t, 8> generation_state(int position, int count, int language, int next, int cap) {
  return {position + 1, static_cast<int>(position / frames_per_block) + 1, 1,
          count, language, next, -1, cap};
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

enum Buffer { Body, Cache, Arena, Shortlist, Records, Tied, Control, Winner, AlignmentScores };
const std::vector<size_t> buffer_bytes{62595072, layers * cache_words * sizeof(uint16_t),
    (arena_words + alignment_words) * sizeof(float), 17669120, 2048 * sizeof(float), 56865280, 1024,
    winner_words * sizeof(float)};

std::array<size_t, 2> parse_relocations(const nlohmann::json& offsets) {
  if (!offsets.is_array() || offsets.size() != 2 || !offsets[0].is_number_unsigned() ||
      !offsets[1].is_number_unsigned() || offsets[0] == offsets[1])
    throw std::runtime_error("invalid resident Whisper embedding relocations");
  return offsets.get<std::array<size_t, 2>>();
}

npue::npu::Design open_bundle(npue::npu::Device& device, const std::filesystem::path& bundle,
                             const std::filesystem::path& model, const whisper_hf::GenerationConfig& config,
                             bool& supports_auto_language, std::vector<std::array<size_t, 2>>& prefix_relocations,
                             std::optional<std::array<size_t, 2>>& repair_relocations,
                             bool& supports_alignment, bool& alignment_argument) {
  const auto manifest_path = bundle / "resident.json";
  std::ifstream file(manifest_path);
  if (!file) throw std::runtime_error("cannot open resident Whisper manifest " + manifest_path.string());
  const auto manifest = nlohmann::json::parse(file);
  if (manifest.at("abi") != 1 || !std::filesystem::equivalent(bundle / "source.gguf", model) ||
      manifest.at("model_bytes").get<uintmax_t>() != std::filesystem::file_size(model) ||
      std::filesystem::last_write_time(model) > std::filesystem::last_write_time(manifest_path))
    throw std::runtime_error("resident Whisper bundle must be exported for the current model.gguf");
  auto suppressed = config.suppress_tokens;
  std::sort(suppressed.begin(), suppressed.end());
  if (config.eos_token_id != eos || config.decoder_start_token_id != sot ||
      config.no_timestamps_token_id != no_timestamps || config.max_length != self_blocks * frames_per_block ||
      manifest.at("suppress_tokens") != suppressed)
    throw std::runtime_error("resident Whisper bundle and generation policy differ");
  supports_auto_language = manifest.value("auto_language", false);
  if (supports_auto_language) {
    const auto language_ids = config.lang_ids();
    if (language_ids.size() != past_language - first_language)
      throw std::runtime_error("resident Whisper language range differs from the image");
    for (int id = first_language; id < past_language; ++id)
      if (language_ids[id - first_language] != id)
        throw std::runtime_error("resident Whisper language range differs from the image");
  }
  if (manifest.contains("prompt_prefix_relocations")) {
    const auto& relocs = manifest.at("prompt_prefix_relocations");
    if (config.prev_sot_token_id < 0 || config.prev_sot_token_id >= vocab ||
        manifest.at("prompt_start_token_id") != config.prev_sot_token_id ||
        !relocs.is_array() || relocs.size() != self_blocks / 2)
      throw std::runtime_error("resident Whisper prompt bundle differs from the model");
    for (const auto& pair : relocs) prefix_relocations.push_back(parse_relocations(pair));
  }
  if (manifest.contains("embedding_repair_relocations")) {
    repair_relocations = parse_relocations(manifest.at("embedding_repair_relocations"));
  }
  if (manifest.contains("alignment_heads")) {
    if (config.alignment_heads != alignment_heads || manifest.at("alignment_heads") != alignment_heads)
      throw std::runtime_error("resident Whisper alignment heads differ from the image");
    supports_alignment = true;
  }
  alignment_argument = manifest.value("device_capture", false);
  if (alignment_argument && !supports_alignment)
    throw std::runtime_error("resident Whisper device capture requires alignment streams");
  auto sizes = buffer_bytes;
  if (alignment_argument) sizes.push_back(alignment_words * sizeof(float));
  return npue::npu::Design(device, (bundle / "final.xclbin").string(),
                           (bundle / "insts-1.bin").string(), sizes);
}

void read_exact(const std::filesystem::path& path, void* output, size_t bytes) {
  std::ifstream file(path, std::ios::binary);
  if (!file || !file.read(static_cast<char*>(output), bytes) || file.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("invalid resident Whisper buffer " + path.string());
}

}  // namespace

void resident_cache::write_cross_cache(uint16_t* cache, const float* source) {
  #pragma omp parallel for collapse(2) num_threads(omp_threads()) schedule(static)
  for (size_t layer = 0; layer < layers; ++layer) {
    for (size_t head = 0; head < heads; ++head) {
      auto* head_cache = cache + layer * cache_words + cross_data + head * (cross_records + 1) * block_words;
      auto* codes = reinterpret_cast<int8_t*>(head_cache + block_words);
      size_t head_offset = 2 * layer * width + head * head_dim;
      for (size_t kv = 0; kv < 2; ++kv) {
        for (size_t frame = 0; frame < cross_frames; ++frame) {
          uint16_t& scale = head_cache[kv * cross_frames + frame];
          scale = to_bf16(1.0f);
          if (frame >= encoder_frames) continue;
          const float* row = source + frame * (2 * layers * width) + head_offset + kv * width;
          float values[head_dim], peak = 0.0f;
          for (size_t col = 0; col < head_dim; ++col) {
            values[col] = from_bf16(to_bf16(row[col]));
            peak = std::max(peak, std::abs(values[col]));
          }
          if (peak == 0) continue;
          scale = to_bf16(peak / 127.0f);
          const float factor = from_bf16(scale);
          const size_t block_base = frame / frames_per_block * block_words + kv * frames_per_block * head_dim;
          const size_t row_in_block = frame % frames_per_block;
          // The QK tiles transpose each key tile. PV consumes values by row.
          for (size_t col = 0; col < head_dim; ++col) {
            const size_t tile_offset = kv == 0
                ? ((row_in_block / 8 * (head_dim / 8) + col / 8) * 8 + col % 8) * 8 + row_in_block % 8
                : ((col / 8 * (frames_per_block / 8) + row_in_block / 8) * 8 + row_in_block % 8) * 8 + col % 8;
            codes[block_base + tile_offset] = static_cast<int8_t>(
                std::clamp(std::lrintf(values[col] / factor), -127L, 127L));
          }
        }
      }
    }
  }
}

ResidentGreedyDecoder::ResidentGreedyDecoder(const std::filesystem::path& bundle,
                                           const std::filesystem::path& model,
                                           const whisper_hf::GenerationConfig& config)
    : design_(open_bundle(device_, bundle, model, config, supports_auto_language_, prefix_relocations_,
                         repair_relocations_, alignment_enabled_, alignment_argument_)),
      last_position_(config.max_length - 1), task_(config.task_to_id.at("transcribe")),
      initial_cap_(config.has_max_initial_timestamp_index ? config.max_initial_timestamp_index : -1),
      initial_(3 * width) {
  for (size_t i = 1; i < streams_.size(); ++i) {
    streams_[i] = design_.load_instr((bundle / ("insts-" + std::to_string(i + 1) + ".bin")).string());
  }
  for (const auto& item : {std::pair{Body, "decoder.bin"}, {Shortlist, "shortlist.bin"}, {Tied, "tied.bin"}}) {
    read_exact(bundle / item.second, design_.host_ptr(item.first), buffer_bytes[item.first]);
    design_.sync_to_device(item.first);
  }
  read_exact(bundle / "initial.bin", initial_.data(), initial_.size() * sizeof(float));
  if (supports_prompt()) {
    prompt_initial_.resize(width);
    read_exact(bundle / "prompt-initial.bin", prompt_initial_.data(), width * sizeof(float));
    for (size_t i = 0; i < prefix_streams_.size(); ++i)
      prefix_streams_[i] = design_.load_instr((bundle / ("prompt-insts-" + std::to_string(i + 1) + ".bin")).string());
  }
  if (repair_relocations_) repair_stream_ = design_.load_instr((bundle / "repair-insts.bin").string());
  if (supports_alignment()) {
    for (size_t i = 0; i < alignment_streams_.size(); ++i)
      alignment_streams_[i] = design_.load_instr((bundle / ("align-insts-" + std::to_string(i + 1) + ".bin")).string());
  }
  std::memset(design_.host_ptr(Records), 0, buffer_bytes[Records]);
  design_.sync_to_device(Records);
  std::memset(design_.host_ptr(Winner), 0, buffer_bytes[Winner]);
  design_.sync_to_device(Winner);
  if (alignment_argument_) {
    std::memset(design_.host_ptr(AlignmentScores), 0, alignment_words * sizeof(float));
    design_.sync_to_device(AlignmentScores);
  }
}

void ResidentGreedyDecoder::attach_alignment(const NpuWordAlignment& alignment) {
  if (alignment_argument_ && alignment.supports_device_capture())
    capture_first_ = alignment.share_capture(design_, AlignmentScores);
}

void ResidentGreedyDecoder::share_cross_cache(const Encoder &encoder) {
  device_cross_cache_ = encoder.share_cross_cache(design_, Cache);
  if (device_cross_cache_) {
    // Reserve zero values for unused bytes of each cross scale header.
    std::memset(design_.host_ptr(Cache), 0, buffer_bytes[Cache]);
    design_.sync_to_device(Cache);
  }
}

void ResidentGreedyDecoder::begin_window(const std::vector<float>& encoder_kv, int language) {
  if (encoder_kv.size() != 2 * layers * width * encoder_frames)
    throw std::runtime_error("unexpected resident Whisper encoder K/V size");
  initialize_window(encoder_kv.data(), language);
}

void ResidentGreedyDecoder::begin_device_window(int language) {
  if (!device_cross_cache_)
    throw std::logic_error("resident Whisper decoder has no shared cross cache");
  initialize_window(nullptr, language);
}

void ResidentGreedyDecoder::initialize_window(const float *encoder_kv, int language) {
  language_ = language;
  auto* cache = static_cast<uint16_t*>(design_.host_ptr(Cache));
  if (encoder_kv) {
    std::memset(cache, 0, buffer_bytes[Cache]);
    write_cross_cache(cache, encoder_kv);
  }
  const auto state_header = generation_state(0, choose_language, language, task_, initial_cap_);
  const int32_t cross[] = {encoder_frames, cross_records, 0};
  for (size_t layer = 0; layer < layers; ++layer) {
    uint16_t *state = cache + layer * cache_words;
    if (!encoder_kv)
      std::memset(state, 0, cross_data * sizeof(uint16_t));
    std::memcpy(state, state_header.data(), sizeof(state_header));
    for (size_t col = 0; col < attention_columns; ++col)
      std::memcpy(state + cross_header + col * block_words, cross, sizeof(cross));
    if (!encoder_kv)
      design_.sync_to_device(Cache, cross_data * sizeof(uint16_t), layer * cache_words * sizeof(uint16_t));
  }
  if (encoder_kv) design_.sync_to_device(Cache);

  stage_initial_activation(initial_.data());

  auto* control = static_cast<uint32_t*>(design_.host_ptr(Control));
  std::fill_n(control, 8 * 32, 0u);
  // Shim descriptors take the DDR aperture address; XRT returns the BO address.
  const uint64_t tied = design_.buffer_address(Tied) + 0x80000000ull;
  for (size_t col = 0; col < 8; ++col) {
    control[col * 32] = static_cast<uint32_t>(tied);
    control[col * 32 + 1] = static_cast<uint32_t>(tied >> 32);
  }
  design_.sync_to_device(Control);
}

void ResidentGreedyDecoder::stage_initial_activation(const float *activation) {
  auto* arena = static_cast<float*>(design_.host_ptr(Arena));
  std::fill_n(arena, arena_words + alignment_words, 0.0f);
  std::copy_n(activation, width, arena);
  std::copy_n(initial_.data() + width, 2 * width, arena + arena_norm);
  design_.sync_to_device(Arena);
}

void ResidentGreedyDecoder::set_generation_state(int position, int count, int next) {
  const auto header = generation_state(position, count, language_, next, initial_cap_);
  auto* cache = static_cast<uint16_t*>(design_.host_ptr(Cache));
  for (size_t layer = 0; layer < layers; ++layer) {
    const size_t offset = layer * cache_words;
    std::memcpy(cache + offset, header.data(), sizeof(header));
    design_.sync_to_device(Cache, sizeof(header), offset * sizeof(uint16_t));
  }
}

void ResidentGreedyDecoder::dispatch(size_t slot) {
  const auto start = now_s();
  design_.bind_instr(slot);
  design_.dispatch_only();
  timings.dispatch += now_s() - start;
  ++timings.steps;
}

void ResidentGreedyDecoder::dispatch_position(int position) {
  dispatch(streams_[position / frames_per_block]);
}

void ResidentGreedyDecoder::dispatch_prompt(int position, int next) {
  const size_t extent = position / frames_per_block;
  const size_t slot = prefix_streams_[extent];
  patch_embedding(slot, prefix_relocations_[extent], position, next);
  dispatch(slot);
}

void ResidentGreedyDecoder::patch_embedding(size_t slot, const std::array<size_t, 2>& locations,
                                            int position, int next) {
  constexpr uint32_t aperture = 0x80000000u, slab_bytes = 33600u, native_head_bytes = 54566400u;
  const uint32_t slab = (static_cast<uint32_t>(next) / 32) * slab_bytes;
  const uint32_t position_bytes = native_head_bytes + (position + 1) * (width * sizeof(float));
  design_.patch_instr(slot, {{locations[0], aperture + slab}, {locations[1], aperture + position_bytes}});
}

std::array<int32_t, 8> ResidentGreedyDecoder::read_state(int position, int count) {
  const auto start = now_s();
  const auto* state = static_cast<const int32_t*>(design_.host_ptr(Cache));
  for (int attempt = 0; attempt < 4; ++attempt) {
    design_.sync_from_device(Cache, 64);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (state[0] == position + 2 && state[3] == count) {
      std::array<int32_t, 8> result;
      std::copy_n(state, result.size(), result.begin());
      timings.readback += now_s() - start;
      return result;
    }
    ++timings.readback_retries;
  }
  timings.readback += now_s() - start;
  throw std::runtime_error("resident Whisper decoder did not commit state at position " +
                           std::to_string(position));
}

void ResidentGreedyDecoder::check_embedding(int position, int next, std::array<int32_t, 8> state) {
  if (!repair_relocations_ || state[2] == 1) return;

  // The direct tail consumes one metadata header. It overwrites the
  // embedding and output headers without replaying any decoder layer.
  const auto start = now_s();
  const auto forced = generation_state(position, force_token, language_, next, initial_cap_);
  auto* cache = static_cast<uint16_t*>(design_.host_ptr(Cache));
  std::memcpy(cache, forced.data(), sizeof(forced));
  design_.sync_to_device(Cache, sizeof(forced));
  constexpr size_t dummy_offset = 1024 * sizeof(float), dummy_bytes = 128 * sizeof(float);
  auto* records = static_cast<char*>(design_.host_ptr(Records));
  std::memset(records + dummy_offset, 0, dummy_bytes);
  design_.sync_to_device(Records, dummy_bytes, dummy_offset);
  patch_embedding(repair_stream_, *repair_relocations_, position, next);
  design_.bind_instr(repair_stream_);
  const auto dispatched = now_s();
  design_.dispatch_only();
  timings.dispatch += now_s() - dispatched;
  if (read_state(position, 0)[2] != 1)
    throw std::runtime_error("resident Whisper could not recover the embedding at position " +
                             std::to_string(position));

  // Restore the committed language, token history and timestamp policy.
  // The decoder cache rows from the original step are still resident.
  state[2] = 1;
  for (size_t layer = 0; layer < layers; ++layer) {
    const size_t offset = layer * cache_words;
    std::memcpy(cache + offset, state.data(), sizeof(state));
    design_.sync_to_device(Cache, sizeof(state), offset * sizeof(uint16_t));
  }
  ++timings.embedding_repairs;
  timings.embedding_repair += now_s() - start;
}

void ResidentGreedyDecoder::detect_language(int position, bool use_embedding) {
  const auto state = read_state(position, force_token);
  const int id = state[4];
  if (id < first_language || id >= past_language)
    throw std::runtime_error("resident Whisper decoder detected an invalid language token");
  language_ = id;
  if (use_embedding) check_embedding(position, id, state);
}

void ResidentGreedyDecoder::set_alignment_capture(bool enable) {
  std::array<uint32_t, layers> head_masks{};
  if (enable)
    for (const auto& [layer, head] : alignment_heads) head_masks[layer] |= 1u << head;
  auto* cache = static_cast<uint16_t*>(design_.host_ptr(Cache));
  constexpr size_t header_word = 3 * sizeof(uint32_t) / sizeof(uint16_t);
  for (size_t layer = 2; layer < layers; ++layer) {
    // All shim columns use the first cross header in the resident stream.
    const size_t offset = layer * cache_words + cross_header + header_word;
    std::memcpy(cache + offset, &head_masks[layer], sizeof(uint32_t));
    design_.sync_to_device(Cache, sizeof(uint32_t), offset * sizeof(uint16_t));
  }
}

void ResidentGreedyDecoder::append_alignment(std::vector<float>& output, size_t frames, bool raw) {
  const double start = now_s();
  const auto buffer = alignment_argument_ ? AlignmentScores : Arena;
  const size_t offset = alignment_argument_ ? 0 : arena_words;
  design_.sync_from_device(buffer, alignment_words * sizeof(float), offset * sizeof(float));
  std::atomic_thread_fence(std::memory_order_seq_cst);
  timings.alignment_readback += now_s() - start;
  const auto* scores = static_cast<const float*>(design_.host_ptr(buffer)) + offset;
  if (raw) {
    for (size_t head = 0; head < alignment_heads.size(); ++head) {
      const auto* row = scores + head * alignment_record_words;
      output.insert(output.end(), row, row + NpuWordAlignment::padded_frames);
    }
    return;
  }
  const double normalize_start = now_s();
  const auto old_size = output.size();
  output.resize(old_size + alignment_heads.size() * frames);
  for (size_t head = 0; head < alignment_heads.size(); ++head) {
    const auto* row = scores + head * alignment_record_words;
    const double peak = *std::max_element(row, row + encoder_frames);
    auto* probabilities = output.data() + old_size + head * frames;
    double sum = 0.0;
    for (size_t i = 0; i < encoder_frames; ++i) {
      const double response = std::exp(row[i] - peak);
      sum += response;
      if (i < frames) probabilities[i] = static_cast<float>(response);
    }
    if (!std::isfinite(sum) || sum <= 0.0)
      throw std::runtime_error("invalid resident Whisper alignment scores");
    for (size_t i = 0; i < frames; ++i) probabilities[i] /= sum;
  }
  timings.alignment_softmax += now_s() - normalize_start;
}

std::vector<int> ResidentGreedyDecoder::generate(const std::vector<int>& prompt,
                                                 std::vector<float>* alignment, size_t frames, bool raw_alignment) {
  if (alignment && (!supports_alignment() || !frames || frames > encoder_frames))
    throw std::invalid_argument("invalid resident Whisper alignment request");
  int start_position = 0;
  if (!prompt.empty()) {
    if (!supports_prompt() || prompt.size() >= streams_.size() * frames_per_block / 2 ||
        std::any_of(prompt.begin(), prompt.end(), [](int id) { return id < 0 || id >= eos; }))
      throw std::invalid_argument("invalid resident Whisper prompt");
    if (language_ < 0) {
      if (!supports_auto_language_)
        throw std::logic_error("resident Whisper decoder has no language detection");
      // The host path detects language from unconditioned SOT.
      dispatch_position(0);
      detect_language(0, false);
    }
    // Start the conditioned sequence at position zero. The first forward
    // pass overwrites the SOT cache row and later steps only see live rows.
    stage_initial_activation(prompt_initial_.data());
    // Column zero keeps its native DMA handshake. Its dummy shortlist
    // points at slab zero, and forced decisions never consume these scores.
    constexpr size_t dummy_offset = 1024 * sizeof(float), dummy_bytes = 128 * sizeof(float);
    auto* records = static_cast<char*>(design_.host_ptr(Records));
    std::memset(records + dummy_offset, 0, dummy_bytes);
    design_.sync_to_device(Records, dummy_bytes, dummy_offset);
    start_position = static_cast<int>(prompt.size()) + 1;
    const double before_prefix = timings.dispatch;
    for (int pos = 0; pos < start_position; ++pos) {
      const int next = pos < start_position - 1 ? prompt[pos] : sot;
      set_generation_state(pos, force_token, next);
      dispatch_prompt(pos, next);
      if (repair_relocations_) check_embedding(pos, next, read_state(pos, 0));
      ++timings.prompt_steps;
    }
    timings.prompt_dispatch += timings.dispatch - before_prefix;
    set_generation_state(start_position, choose_language, task_);
  }

  std::vector<int> generated;
  bool capture = false;
  const bool direct_capture = alignment && device_alignment_capture();
  size_t capture_row = 0;
  for (int pos = start_position; pos < last_position_; ++pos) {
    const int relative_position = pos - start_position;
    if (alignment && relative_position == 2) {
      set_alignment_capture(true);
      capture = true;
    }
    if (capture) {
      if (direct_capture) design_.bind(AlignmentScores, capture_first_ + capture_row);
      dispatch(alignment_streams_[pos / frames_per_block]);
    } else {
      dispatch_position(pos);
    }
    if (relative_position == 0 && language_ < 0) {
      detect_language(pos, true);
      continue;
    }
    if (relative_position < 2) {
      if (repair_relocations_)
        check_embedding(pos, relative_position == 0 ? language_ : task_,
                        read_state(pos, relative_position - 1));
      continue;
    }
    const auto state = read_state(pos, relative_position - 1);
    const int id = state[4];
    if (id < 0 || id >= vocab)
      throw std::runtime_error("resident Whisper decoder did not return a valid token at position " +
                               std::to_string(pos));
    generated.push_back(id);
    if (id == eos) break;
    if (capture && id < eos) {
      if (direct_capture) ++capture_row;
      else append_alignment(*alignment, frames, raw_alignment);
    }
    if (pos + 1 < last_position_) check_embedding(pos, id, state);
  }
  if (capture) set_alignment_capture(false);
  if (direct_capture) design_.bind(AlignmentScores, 0);
  return generated;
}

} // namespace ow
