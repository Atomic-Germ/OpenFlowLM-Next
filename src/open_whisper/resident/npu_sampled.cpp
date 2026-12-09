// SPDX-License-Identifier: MIT
#include "npu_sampled.hpp"

#include "encoder.hpp"
#include "generation_hf.hpp"
#include "npu_alignment.hpp"
#include "nlohmann/json.hpp"
#include "resident_cache.hpp"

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
constexpr size_t vocab = 51866, q6_tile = 6720, parts = width / 256, quarters = 4, bands = 406;
constexpr size_t slabs = bands * quarters, slab_bytes = 36864, position_bytes = 8192;
constexpr size_t resident_slab_bytes = 40960, resident_position_bytes = 16384;
constexpr uint32_t embedding_marker = 0x7fc00057;
// Leave the position embedding and token metadata in front and the token piece at word 3840.
constexpr size_t position_geometry_word = 1536;
static_assert(position_geometry_word > width + 1);
static_assert(position_geometry_word * sizeof(float) + block_words * sizeof(uint16_t) <= 3840 * sizeof(float));
constexpr size_t tied_bytes = slabs * parts * q6_tile;
constexpr size_t norm_offset = 88320, arena_words = norm_offset + 2 * width;
constexpr size_t alignment_record_words = NpuWordAlignment::capture_frames;
constexpr size_t alignment_words = NpuWordAlignment::heads * alignment_record_words;
const std::vector<std::pair<int, int>> alignment_heads{{2, 4}, {2, 11}, {3, 3}, {3, 6}, {3, 11}, {3, 14}};
constexpr size_t columns = 8, logits_per_column = 6528, lanes = 32, policy_words = 256;
constexpr size_t cache_bytes = layers * cache_words * sizeof(uint16_t);
constexpr size_t positions = self_blocks * frames_per_block + 1;
enum DenseBuffer { Body, Cache, Arena, Head, Logits, Parameters, Workspace, Selected, EmbeddingWeights, EmbeddingPosition, AlignmentScores, EmbeddingSlabTable };
enum ProbabilityBuffer { InputLogits, ProbabilityParameters, ProbabilityWorkspace, ProbabilitySelected };
constexpr size_t parameter_bytes = columns * policy_words * sizeof(uint32_t);
constexpr size_t workspace_bytes = 512 * sizeof(float), selected_bytes = columns * lanes * sizeof(float);
constexpr size_t selection_stride = 4096;
constexpr size_t logits_bytes = columns * logits_per_column * sizeof(float);
constexpr size_t arena_bytes = (arena_words + alignment_words) * sizeof(float);

std::vector<size_t> dense_bytes(bool fused, bool embedding, bool capture, bool device_embedding, bool paired, bool paired_capture) {
  std::vector<size_t> buffers{62595072, cache_bytes, arena_bytes, tied_bytes, logits_bytes};
  if (fused) buffers.insert(buffers.end(), {parameter_bytes, workspace_bytes,
                                           selected_bytes + (paired ? selection_stride : 0)});
  if (embedding) buffers.insert(buffers.end(), {resident_slab_bytes,
                                               (paired ? 2 : 1) * resident_position_bytes});
  if (capture || device_embedding) buffers.push_back((paired_capture ? 2 : 1) * alignment_words * sizeof(float));
  if (device_embedding) buffers.push_back(slabs * resident_slab_bytes);
  return buffers;
}
enum Policy { Mode, Count, Last, Previous, Latest, InitialCap, NoSpeech, Language,
              InverseTemp, Unit, UnitTail, DrawMode, DrawKey, DrawLow, DrawHigh, Recurrence };
enum HistoryMode : uint32_t { HostPolicy, BeginAttempt, ContinueAttempt };
enum Result { Token, SelectedLogProbability, NoSpeechProbability, DeviceDraw = 7, TokenTag = 8 };

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void read_exact(const std::filesystem::path& path, void* output, size_t bytes) {
  std::ifstream file(path, std::ios::binary);
  if (!file || !file.read(static_cast<char*>(output), bytes) || file.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("invalid sampled Whisper buffer " + path.string());
}

void suppress(std::array<uint32_t, columns * policy_words>& mask, const std::vector<int>& ids) {
  for (int id : ids) {
    const size_t local = id % logits_per_column;
    mask[(id / logits_per_column) * policy_words + lanes + local / lanes] &= ~(1u << (local % lanes));
  }
}
}  // namespace

NpuSampledDecoder::Image NpuSampledDecoder::read_image(
    const std::filesystem::path& elf, const whisper_hf::GenerationConfig& config) {
  auto manifest_path = elf;
  manifest_path.replace_extension(".json");
  if (!std::filesystem::exists(manifest_path)) return {};
  std::ifstream file(manifest_path);
  const auto manifest = nlohmann::json::parse(file);
  if (manifest.at("abi") != 1)
    throw std::runtime_error("unexpected sampled Whisper image ABI");
  const auto heads = manifest.at("alignment_heads").get<std::vector<std::pair<int, int>>>();
  if (!heads.empty() && (heads != alignment_heads || config.alignment_heads != heads))
    throw std::runtime_error("sampled Whisper alignment heads differ from the image");
  const bool fused = manifest.value("fused_sampling", false);
  const bool embedding = manifest.value("resident_embedding", false);
  if (embedding && !fused) throw std::runtime_error("resident Whisper embedding requires fused sampling");
  const bool capture = manifest.value("device_capture", false);
  if (capture && (!embedding || heads.empty())) throw std::runtime_error("sampled Whisper capture requires resident alignment");
  const auto draw = manifest.value("sampling_draw", std::string("host"));
  if (draw != "host" && draw != "philox2x32-10")
    throw std::runtime_error("unexpected Whisper sampling draw algorithm");
  const auto adaptive = manifest.value("adaptive_policy", std::string{});
  if (!adaptive.empty() && adaptive != "miniz-oxide-0.9.1")
    throw std::runtime_error("unexpected Whisper adaptive policy");
  const auto pieces = manifest.value("adaptive_pieces", std::string{});
  if (!pieces.empty() && (pieces != "embedding-position-v1" || adaptive.empty() || !embedding))
    throw std::runtime_error("unexpected Whisper adaptive piece layout");
  const auto scores = manifest.value("adaptive_scores", std::string{});
  if (!scores.empty() && (scores != "selector-position-v1" || pieces.empty()))
    throw std::runtime_error("unexpected Whisper adaptive score layout");
  const auto geometry = manifest.value("position_geometry", std::string{});
  if (!geometry.empty() && (geometry != "embedding-position-v1" || !embedding))
    throw std::runtime_error("unexpected sampled Whisper position geometry");
  const auto history = manifest.value("sampled_history", std::string{});
  if (!history.empty() && (history != "selector-l1-v1" || !embedding || draw != "philox2x32-10"))
    throw std::runtime_error("unexpected Whisper sampled history layout");
  const auto device_embedding = manifest.value("sampled_embedding", std::string{});
  if (!device_embedding.empty() &&
      (device_embedding != "selector-slabs-v1" || history.empty() || scores.empty() || geometry.empty() || !capture))
    throw std::runtime_error("unexpected Whisper sampled embedding layout");
  const int paired = manifest.value("paired_continuations", 0);
  if (paired != 0 && (paired != 2 || device_embedding.empty()))
    throw std::runtime_error("unexpected Whisper paired continuation layout");
  const bool paired_capture = manifest.value("paired_score_copy", false);
  if (paired_capture && paired != 2)
    throw std::runtime_error("Whisper paired score copy requires paired continuations");
  return {fused, !heads.empty(), embedding, capture, draw == "philox2x32-10",
          !adaptive.empty(), !pieces.empty(), !scores.empty(), !geometry.empty(), !history.empty(),
          !device_embedding.empty(), paired == 2, paired_capture};
}

NpuSampledDecoder::NpuSampledDecoder(const std::filesystem::path& elf, const std::filesystem::path& bundle,
                                     const std::filesystem::path& tokenizer,
                                     const whisper_hf::GenerationConfig& config)
    : image_(read_image(elf, config)),
      device_(elf.string()),
      dense_(device_, dense_bytes(image_.fused, image_.embedding, image_.capture, image_.device_embedding,
                                image_.paired, image_.paired_capture), "dense", "extent1"),
      config_(config) {
  constexpr int first_language = 50259, past_language = 50359;
  const auto languages = config.lang_ids();
  if (config.eos_token_id != 50257 || config.timestamp_begin() != 50365 ||
      config.max_length != static_cast<int>(positions - 1) || languages.size() != past_language - first_language)
    throw std::runtime_error("sampled Whisper image requires the Turbo generation geometry");
  for (int id = first_language; id < past_language; ++id)
    if (languages[id - first_language] != id)
      throw std::runtime_error("sampled Whisper image requires the Turbo language range");

  for (size_t i = 1; i < streams_.size(); ++i)
    streams_[i] = dense_.load_instr({}, "extent" + std::to_string(i + 1));
  if (image_.alignment)
    for (size_t i = 0; i < capture_streams_.size(); ++i)
      capture_streams_[i] = dense_.load_instr({}, "capture" + std::to_string(i + 1));
  if (image_.fused)
    for (size_t i = 0; i < prefix_streams_.size(); ++i)
      prefix_streams_[i] = dense_.load_instr({}, "prefix" + std::to_string(i + 1));
  if (image_.device_embedding)
    for (size_t i = 0; i < continuation_streams_.size(); ++i) {
      continuation_streams_[i] = dense_.load_instr({}, "next" + std::to_string(i + 1));
      if (image_.paired)
        paired_streams_[i] = dense_.load_instr({}, "pair" + std::to_string(i + 1));
      if (image_.capture)
        continuation_capture_streams_[i] = dense_.load_instr({}, "device" + std::to_string(i + 1));
      if (image_.paired_capture)
        paired_capture_streams_[i] = dense_.load_instr({}, "pair_capture" + std::to_string(i + 1));
    }
  if (image_.paired_capture)
    capture_compact_stream_ = dense_.load_instr({}, "capture_compact");
  if (image_.adaptive)
    adaptive_.emplace(device_, tokenizer, config.eos_token_id, image_.adaptive_pieces,
                      image_.adaptive_scores, image_.device_embedding);
  if (image_.adaptive_pieces)
    piece_stream_ = dense_.load_instr({}, "piece");
  if (image_.adaptive_scores)
    selected_first_ = adaptive_->stage_selections(dense_, Selected);
  if (!image_.embedding) {
    embedding_.emplace(device_, std::vector<size_t>{slab_bytes, position_bytes, arena_bytes}, "embedding", "token");
    embedding_->bind(2, embedding_->stage_alias(2, dense_, Arena, 0, arena_bytes));
  }
  if (!image_.fused) {
    probability_.emplace(device_, std::vector<size_t>{logits_bytes, parameter_bytes, workspace_bytes, selected_bytes},
                         "probability", "sample");
    probability_->bind(InputLogits, probability_->stage_alias(InputLogits, dense_, Logits, 0, logits_bytes));
  }
  read_exact(bundle / "decoder.bin", dense_.host_ptr(Body), dense_.info().buffer_bytes[Body]);
  dense_.sync_to_device(Body);
  std::vector<uint8_t> tied(tied_bytes + positions * width * sizeof(float));
  read_exact(bundle / "tied.bin", tied.data(), tied.size());
  auto* head = static_cast<uint8_t*>(dense_.host_ptr(Head));
  // Embedding slabs group each 32-row quarter's five channel tiles together.
  // The dense vocabulary stream consumes the quarters side by side by channel tile.
  for (size_t band = 0; band < bands; ++band)
    for (size_t part = 0; part < parts; ++part)
      for (size_t quarter = 0; quarter < quarters; ++quarter)
        std::memcpy(head + ((band * parts + part) * quarters + quarter) * q6_tile,
                    tied.data() + ((band * quarters + quarter) * parts + part) * q6_tile, q6_tile);
  dense_.sync_to_device(Head);
  auto& embed = image_.embedding ? dense_ : *embedding_;
  const size_t weight_arg = image_.embedding ? size_t{EmbeddingWeights} : 0;
  const size_t position_arg = image_.embedding ? size_t{EmbeddingPosition} : 1;
  const size_t slab_stride = embed.info().buffer_bytes[weight_arg];
  const size_t position_stride = image_.embedding ? resident_position_bytes : position_bytes;
  {
    std::vector<uint8_t> aligned(slabs * slab_stride);
    for (size_t i = 0; i < slabs; ++i)
      std::memcpy(aligned.data() + i * slab_stride, tied.data() + i * parts * q6_tile, parts * q6_tile);
    if (image_.adaptive_pieces) adaptive_->pack_embedding_pieces(aligned, slab_stride);
    if (image_.device_embedding) {
      std::memcpy(dense_.host_ptr(EmbeddingSlabTable), aligned.data(), aligned.size());
      dense_.sync_to_device(EmbeddingSlabTable);
      slab_first_ = dense_.stage_views(EmbeddingWeights, dense_, EmbeddingSlabTable,
                                      slab_stride, slab_stride, slabs);
      constexpr uint64_t aperture = 0x80000000ull;
      embedding_inputs_first_ = adaptive_->stage_embedding_inputs(
          dense_, EmbeddingWeights, dense_.buffer_address(EmbeddingSlabTable) + aperture);
    } else {
      slab_first_ = embed.stage_slices(weight_arg, aligned.data(), slabs);
    }
  }
  std::vector<uint8_t> table(positions * position_stride);
  for (size_t i = 0; i < positions; ++i) {
    auto* dst = table.data() + i * position_stride;
    std::memcpy(dst, tied.data() + tied_bytes + i * width * sizeof(float), width * sizeof(float));
    if (image_.embedding)
      std::memcpy(dst + (width + 1) * sizeof(float), &embedding_marker, sizeof(embedding_marker));
    if (image_.position_geometry) {
      const int32_t geometry[] = {static_cast<int32_t>(i + 1),
                                  static_cast<int32_t>(i / frames_per_block + 1), 1};
      std::memcpy(dst + position_geometry_word * sizeof(float), geometry, sizeof(geometry));
    }
  }
  position_first_ = image_.adaptive_pieces ? adaptive_->stage_positions(embed, position_arg, table)
                                          : embed.stage_slices(position_arg, table.data(), positions);
  if (image_.paired) {
    paired_positions_first_ = adaptive_->stage_positions(dense_, EmbeddingPosition, table, true);
    paired_inputs_first_ = adaptive_->stage_paired_embedding_inputs(dense_, EmbeddingWeights);
    paired_selections_first_ = adaptive_->stage_selections(dense_, Selected, true);
  }

  std::array<float, 3 * width> initial;
  read_exact(bundle / "initial.bin", initial.data(), initial.size() * sizeof(float));
  auto* arena = static_cast<float*>(dense_.host_ptr(Arena));
  std::fill_n(arena, arena_words + alignment_words, 0.0f);
  std::copy(initial.begin() + width, initial.end(), arena + norm_offset);
  dense_.sync_to_device(Arena);
  if (image_.capture) {
    std::memset(dense_.host_ptr(AlignmentScores), 0, dense_.info().buffer_bytes[AlignmentScores]);
    dense_.sync_to_device(AlignmentScores);
  }
  std::memset(dense_.host_ptr(Logits), 0, logits_bytes);
  dense_.sync_to_device(Logits);
  auto& selector = image_.fused ? dense_ : *probability_;
  for (const size_t buffer : {image_.fused ? size_t{Workspace} : size_t{ProbabilityWorkspace},
                              image_.fused ? size_t{Selected} : size_t{ProbabilitySelected}}) {
    std::memset(selector.host_ptr(buffer), 0, selector.info().buffer_bytes[buffer]);
    selector.sync_to_device(buffer);
  }
  allowed_.fill(0xffffffffu);
  suppress(allowed_, config.suppress_tokens);
  begin_allowed_ = allowed_;
  suppress(begin_allowed_, config.begin_suppress_tokens);
}

void NpuSampledDecoder::attach_alignment(const NpuWordAlignment& alignment) {
  if (image_.capture && alignment.supports_device_capture()) {
    capture_first_ = alignment.share_capture(dense_, AlignmentScores);
    if (image_.paired_capture)
      paired_capture_first_ = alignment.share_capture(dense_, AlignmentScores, true);
  }
}

void NpuSampledDecoder::begin_request() {
  timings = {};
  device_random_.reset();
  legacy_random_.reset();
  device_.reset_encoder_configuration();
}

void NpuSampledDecoder::share_cross_cache(const Encoder& encoder) {
  device_cross_cache_ = encoder.share_cross_cache(dense_, Cache);
}

void NpuSampledDecoder::begin_device_window() {
  if (!device_cross_cache_)
    throw std::logic_error("sampled Whisper decoder has no shared cross cache");
  initialize_cache(nullptr);
}

void NpuSampledDecoder::begin_window(const std::vector<float>& encoder_kv) {
  if (encoder_kv.size() != 2 * layers * width * encoder_frames)
    throw std::runtime_error("unexpected sampled Whisper encoder K/V size");
  initialize_cache(encoder_kv.data());
}

void NpuSampledDecoder::initialize_cache(const float* encoder_kv) {
  // Each new audio window passes through the encoder's separate hardware context.
  if (image_.embedding) device_.invalidate_encoder_configuration();
  auto* cache = static_cast<uint16_t*>(dense_.host_ptr(Cache));
  if (encoder_kv) {
    std::memset(cache, 0, cache_bytes);
    write_cross_cache(cache, encoder_kv);
  }
  const int32_t geometry[] = {encoder_frames, cross_records, 0};
  for (size_t layer = 0; layer < layers; ++layer) {
    auto* base = cache + layer * cache_words;
    if (!encoder_kv) std::fill_n(base, cross_data, 0);
    for (size_t col = 0; col < attention_columns; ++col)
      std::memcpy(base + cross_header + col * block_words, geometry, sizeof(geometry));
    if (!encoder_kv)
      dense_.sync_to_device(Cache, cross_data * sizeof(uint16_t), layer * cache_words * sizeof(uint16_t));
  }
  if (encoder_kv) dense_.sync_to_device(Cache);
}

void NpuSampledDecoder::set_alignment_capture(bool enable) {
  std::array<uint32_t, layers> masks{};
  if (enable)
    for (const auto& [layer, head] : alignment_heads) masks[layer] |= 1u << head;
  auto* cache = static_cast<uint16_t*>(dense_.host_ptr(Cache));
  for (size_t layer = 2; layer < layers; ++layer) {
    const size_t offset = layer * cache_words + cross_header + 3 * sizeof(uint32_t) / sizeof(uint16_t);
    std::memcpy(cache + offset, &masks[layer], sizeof(uint32_t));
    dense_.sync_to_device(Cache, sizeof(uint32_t), offset * sizeof(uint16_t));
  }
}

void NpuSampledDecoder::append_alignment(std::vector<float>& output) {
  const auto start = now_s();
  const size_t buffer = image_.capture ? AlignmentScores : Arena;
  const size_t offset = image_.capture ? 0 : arena_words;
  dense_.sync_from_device(buffer, alignment_words * sizeof(float), offset * sizeof(float));
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto* scores = static_cast<const float*>(dense_.host_ptr(buffer)) + offset;
  for (size_t h = 0; h < NpuWordAlignment::heads; ++h) {
    const auto* row = scores + h * alignment_record_words;
    output.insert(output.end(), row, row + NpuWordAlignment::padded_frames);
  }
  timings.alignment_readback += now_s() - start;
}

void NpuSampledDecoder::bind_embedding(int token, size_t position) {
  auto& embed = image_.embedding ? dense_ : *embedding_;
  const size_t weight_arg = image_.embedding ? size_t{EmbeddingWeights} : 0;
  const size_t position_arg = image_.embedding ? size_t{EmbeddingPosition} : 1;
  embed.bind(weight_arg, slab_first_ + token / 32);
  embed.bind(position_arg, position_first_ + position);
  static_cast<float*>(embed.host_ptr(position_arg))[width] = static_cast<float>(token);
  embed.sync_to_device(position_arg, sizeof(float), width * sizeof(float));
}

void NpuSampledDecoder::step(int token, size_t position, bool capture, bool select, bool previous_selection) {
  auto start = now_s();
  if (previous_selection) {
    dense_.bind(EmbeddingWeights, embedding_inputs_first_ + position - 1);
    dense_.bind(EmbeddingPosition, position_first_ + position);
  } else {
    bind_embedding(token, position);
  }
  if (embedding_) embedding_->dispatch_only();
  timings.embedding += now_s() - start;

  start = now_s();
  const size_t extent = position / frames_per_block;
  if (!image_.position_geometry) {
    const int32_t state[] = {static_cast<int32_t>(position + 1), static_cast<int32_t>(extent + 1), 1};
    auto* cache = static_cast<uint16_t*>(dense_.host_ptr(Cache));
    for (size_t layer = 0; layer < layers; ++layer) {
      const size_t offset = layer * cache_words;
      std::memcpy(cache + offset, state, sizeof(state));
      dense_.sync_to_device(Cache, sizeof(state), offset * sizeof(uint16_t));
    }
    timings.cache_header_uploads += layers;
  }
  const auto& streams = previous_selection ? (capture ? continuation_capture_streams_ : continuation_streams_)
                                          : capture ? capture_streams_
                                          : image_.fused && !select ? prefix_streams_ : streams_;
  dense_.bind_instr(streams[extent]);
  dense_.dispatch_only();
  timings.dense += now_s() - start;
  ++timings.steps;
  timings.device_embedding_steps += previous_selection;
}

void NpuSampledDecoder::prepare_selection(const Policy& policy) {
  const bool recurrent = image_.sampled_history && !policy.sot;
  if (recurrent && policy.count > 1) return;
  const auto history_mode = !recurrent ? HostPolicy : policy.count == 0 ? BeginAttempt : ContinueAttempt;
  auto& selector = image_.fused ? dense_ : *probability_;
  const size_t parameters = image_.fused ? size_t{Parameters} : size_t{ProbabilityParameters};
  auto* metadata = static_cast<uint32_t*>(selector.host_ptr(parameters));
  const auto& mask = policy.count == 0 ? begin_allowed_ : allowed_;
  std::copy(mask.begin(), mask.end(), metadata);
  const int cap = config_.has_max_initial_timestamp_index ? config_.max_initial_timestamp_index : -1;
  const int32_t state[] = {policy.sot, policy.count, policy.last, policy.previous, policy.latest, cap,
                           policy.no_speech, policy.language};
  double unit = 0.0;
  uint32_t random_state[4]{};
  if (policy.temperature > 0.0) {
    if (image_.device_draw) {
      if (!device_random_) {
        std::random_device entropy;
        const uint32_t key = entropy();
        const uint32_t high = entropy();
        const uint32_t low = entropy();
        device_random_ = DeviceRandom{key, (uint64_t{high} << 32) | low};
      }
      const auto counter = device_random_->counter;
      if (!recurrent) ++device_random_->counter;
      random_state[0] = 1;
      random_state[1] = device_random_->key;
      random_state[2] = static_cast<uint32_t>(counter);
      random_state[3] = static_cast<uint32_t>(counter >> 32);
    } else {
      if (!legacy_random_) legacy_random_.emplace(std::random_device{}());
      unit = std::generate_canonical<double, 53>(*legacy_random_);
      ++timings.host_draws;
    }
  }
  const float draw[] = {
      policy.temperature > 0.0 ? static_cast<float>(std::min(1e34, 1.0 / policy.temperature)) : 0.0f,
      static_cast<float>(unit), static_cast<float>(1.0 - unit)};
  for (size_t col = 0; col < columns; ++col) {
    auto* row = metadata + col * policy_words;
    std::memcpy(row + Mode, state, sizeof(state));
    std::memcpy(row + InverseTemp, draw, sizeof(draw));
    std::memcpy(row + DrawMode, random_state, sizeof(random_state));
    row[Recurrence] = history_mode;
  }
  selector.sync_to_device(parameters);
  ++timings.policy_uploads;
}

NpuSampledDecoder::Selection NpuSampledDecoder::decode(int token, size_t position,
                                                       const Policy& policy, bool capture) {
  auto start = now_s();
  prepare_selection(policy);
  if (image_.adaptive_scores) dense_.bind(Selected, selected_first_ + position);
  timings.selection += now_s() - start;
  const bool previous_selection = image_.device_embedding && !policy.sot && policy.count > 0;
  step(token, position, capture, true, previous_selection);
  if (probability_) {
    start = now_s();
    probability_->dispatch_only();
    timings.selection += now_s() - start;
  }
  return read_selection(policy);
}

std::array<NpuSampledDecoder::Selection, 2> NpuSampledDecoder::decode_pair(size_t position, const Policy& policy, bool capture) {
  const auto setup = now_s();
  prepare_selection(policy);
  dense_.bind(Selected, paired_selections_first_ + position);
  dense_.bind(EmbeddingWeights, paired_inputs_first_ + position - 1);
  dense_.bind(EmbeddingPosition, paired_positions_first_ + position);
  const auto& streams = capture ? paired_capture_streams_ : paired_streams_;
  dense_.bind_instr(streams[position / frames_per_block]);
  timings.selection += now_s() - setup;

  const auto launch = now_s();
  dense_.dispatch_only();
  timings.dense += now_s() - launch;
  ++timings.paired_dispatches;
  ++timings.steps;
  ++timings.device_embedding_steps;
  const auto readback = now_s();
  dense_.sync_from_device(Selected, selection_stride + selected_bytes);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto* records = static_cast<const float*>(dense_.host_ptr(Selected));
  const auto first = parse_selection(records, policy);
  if (first.token == config_.eos_token_id) {
    ++timings.discarded_steps;
    timings.readback += now_s() - readback;
    return {first, {}};
  }
  ++timings.steps;
  ++timings.device_embedding_steps;
  const auto second = parse_selection(records + selection_stride / sizeof(float), policy);
  timings.readback += now_s() - readback;
  return {first, second};
}

NpuSampledDecoder::Selection NpuSampledDecoder::read_selection(const Policy& policy) {
  const auto readback = now_s();
  auto& selector = image_.fused ? dense_ : *probability_;
  const size_t result_buffer = image_.fused ? size_t{Selected} : size_t{ProbabilitySelected};
  selector.sync_from_device(result_buffer, selected_bytes);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto result = parse_selection(static_cast<const float*>(selector.host_ptr(result_buffer)), policy);
  timings.readback += now_s() - readback;
  return result;
}

NpuSampledDecoder::Selection NpuSampledDecoder::parse_selection(const float* selected, const Policy& policy) {
  Selection result{-1, 0, 0};
  bool device_draw = false;
  for (size_t col = 0; col < columns; ++col) {
    const auto* row = selected + col * lanes;
    const float id = row[Token];
    uint32_t tag = 0;
    if (image_.device_embedding) std::memcpy(&tag, row + TokenTag, sizeof(tag));
    if (id == -1.0f) {
      if (tag) throw std::runtime_error("unexpected tag in an empty Whisper selection record");
      continue;
    }
    if (!(id >= 0 && id < vocab && std::trunc(id) == id) || result.token >= 0)
      throw std::runtime_error("invalid sampled Whisper token readback");
    result.token = static_cast<int>(id);
    if (image_.device_embedding && !policy.sot && tag != static_cast<uint32_t>(result.token) + 1)
      throw std::runtime_error("sampled Whisper token tag does not match the selection record");
    if (policy.sot) result.no_speech = row[NoSpeechProbability];
    else result.logprob = row[SelectedLogProbability];
    device_draw = row[DeviceDraw] == 1.0f;
  }
  if (result.token < 0 || !std::isfinite(result.logprob) ||
      !(result.no_speech >= 0 && result.no_speech <= 1))
    throw std::runtime_error("invalid sampled Whisper probability readback");
  if (device_draw != (image_.device_draw && policy.temperature > 0.0))
    throw std::runtime_error("Whisper sampling draw does not match the image manifest");
  ++timings.selections;
  timings.device_draws += device_draw;
  return result;
}

NpuSampledDecoder::Sequence NpuSampledDecoder::generate(const std::vector<int>& prompt, int& language,
                                                       int no_speech, double temperature,
                                                       std::vector<float>* alignment) {
  if (alignment && !supports_alignment())
    throw std::logic_error("sampled Whisper image has no alignment capture streams");
  // Each attempt writes positions in order starting at zero. Extent streams do
  // not consume self-cache entries beyond the current position.
  size_t position = 0;
  Sequence sequence;
  if (!prompt.empty()) {
    if (language < 0)
      language = decode(config_.decoder_start_token_id, 0, {true}).token;
    step(config_.prev_sot_token_id, position++);
    for (int token : prompt) step(token, position++);
  }
  if (language < 0 || no_speech >= 0) {
    sequence.pieces.sot = position;
    const auto sot = decode(config_.decoder_start_token_id, position++, {true, language, no_speech});
    language = sot.token;
    sequence.no_speech = sot.no_speech;
  } else {
    step(config_.decoder_start_token_id, position++);
  }
  step(language, position++);
  if (alignment) set_alignment_capture(true);
  size_t capture_row = 0;
  int input = config_.task_to_id.at("transcribe");
  int last = -1, previous = -1, latest = -1;
  const size_t first_piece = position + 1;
  while (position + 1 < static_cast<size_t>(config_.max_length)) {
    const Policy policy{false, language, -1, static_cast<int>(sequence.tokens.size()),
                        last, previous, latest, temperature};
    const bool direct_capture = alignment && device_alignment_capture();
    const bool pair_capture = direct_capture && paired_capture_first_;
    // An end token often follows a closing timestamp. Read that selection
    // before launching another step so the tail of the window does less work.
    const bool paired = image_.paired && (!alignment || pair_capture) && policy.count > 0 &&
                        input < config_.timestamp_begin() &&
                        position + 2 < static_cast<size_t>(config_.max_length) &&
                        (position + 1) / frames_per_block == position / frames_per_block;
    if (paired) {
      if (pair_capture) dense_.bind(AlignmentScores, paired_capture_first_ + capture_row);
      const auto samples = decode_pair(position, policy, pair_capture);
      sequence.tokens.push_back(samples[0].token);
      ++position;
      if (samples[0].token == config_.eos_token_id) break;
      sequence.tokens.push_back(samples[1].token);
      ++position;
      if (pair_capture) {
        const bool first_text = samples[0].token < config_.eos_token_id;
        const bool second_text = samples[1].token < config_.eos_token_id;
        if (!first_text && second_text) {
          const auto start = now_s();
          dense_.bind_instr(capture_compact_stream_);
          dense_.dispatch_only();
          timings.dense += now_s() - start;
          ++timings.capture_copies;
        }
        capture_row += first_text + second_text;
      }
      if (samples[1].token == config_.eos_token_id) break;
      input = samples[1].token;
    } else {
      if (direct_capture) dense_.bind(AlignmentScores, capture_first_ + capture_row);
      const auto sample = decode(input, position++, policy, alignment != nullptr);
      if (no_speech >= 0 && !image_.adaptive_scores) sequence.logprobs.push_back(sample.logprob);
      sequence.tokens.push_back(sample.token);
      if (alignment && sample.token < config_.eos_token_id) {
        if (direct_capture) ++capture_row;
        else append_alignment(*alignment);
      }
      if (sample.token == config_.eos_token_id) break;
      if (!image_.sampled_history) {
        previous = last;
        last = sample.token;
        if (last >= config_.timestamp_begin()) latest = last;
      }
      input = sample.token;
    }
  }
  if (image_.sampled_history && temperature > 0.0 && device_random_)
    device_random_->counter += sequence.tokens.size();
  if (image_.adaptive_pieces && no_speech >= 0 && !sequence.tokens.empty()) {
    // The token selected at position p becomes the embedding input at p+1.
    // The only uncollected piece is the terminal token at the context limit.
    const int final = sequence.tokens.back();
    const bool final_piece = final < config_.eos_token_id;
    if (final_piece) {
      const auto start = now_s();
      bind_embedding(final, position);
      dense_.bind_instr(piece_stream_);
      dense_.dispatch_only();
      ++timings.piece_flushes;
      timings.embedding += now_s() - start;
    }
    sequence.pieces.first = first_piece;
    sequence.pieces.count = sequence.tokens.size() - !final_piece;
  }
  if (alignment) set_alignment_capture(false);
  return sequence;
}
}  // namespace ow
