#include "npu_decoder_projections.hpp"

#include "decoder.hpp"
#include "nlohmann/json.hpp"
#include "open_qwen36/bfp16.hpp"
#include "open_qwen36/gguf_file.hpp"
#include "tensor.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ow {
namespace {
constexpr size_t width = DecoderGeometry::d_model;
constexpr size_t vocab = DecoderGeometry::vocab;
constexpr size_t ffn_width = DecoderGeometry::ffn;
constexpr size_t ffn_columns = 8;
constexpr size_t ffn_slices = ffn_width / width;
constexpr size_t tile_width = 256;
constexpr size_t tile_rows = 32;
constexpr size_t band_rows = 128;
constexpr size_t group = 32;
constexpr size_t q8_block = 34;
constexpr size_t header_words = 16;
constexpr size_t header_bytes = header_words * sizeof(int32_t);
constexpr size_t activation_bytes = width * sizeof(uint16_t);
constexpr size_t packet_bytes = header_bytes + activation_bytes;
constexpr size_t scale_bytes = tile_width / group * tile_rows * sizeof(float);
constexpr size_t tile_bytes = scale_bytes + tile_width * tile_rows;

static_assert(ffn_width % width == 0 && ffn_columns % ffn_slices == 0);

constexpr size_t padded_rows(size_t rows) {
  return (rows + band_rows - 1) / band_rows * band_rows;
}

constexpr size_t packed_bytes(size_t rows) {
  return padded_rows(rows) * (width / tile_width) / tile_rows * tile_bytes;
}

std::string projection_path(const std::string &kernels, const char *artifact,
                            const char *marker_key, const nlohmann::json &expected,
                            const char *export_flag) {
  std::ifstream marker(kernels + "/whisper_kernels.json");
  if (!marker) throw std::runtime_error("cannot open Whisper kernel marker in " + kernels);
  const auto config = nlohmann::json::parse(marker);
  if (!config.contains(marker_key) || config[marker_key] != expected)
    throw std::runtime_error(std::string("Whisper NPU ") + artifact + " requires a matching " + export_flag + " export");
  return kernels + "/" + artifact + "/final.xclbin";
}

// Split a wide input into independent groups of output bands. The down
// projection later sums these partial outputs for each source row.
void pack_weights(const open_qwen36::GgufFile &weights, const std::string &name,
                  size_t source_rows, size_t slices, uint8_t *packed) {
  const size_t stride = width * slices;
  const auto &tensor = weights.tensor(name);
  if (tensor.dims != std::vector<uint64_t>{stride, source_rows})
    throw std::runtime_error("unexpected dimensions for Whisper projection " + name);
  const bool q8 = tensor.type == open_qwen36::GgufFile::Type::Q8_0;
  size_t raw_bytes = 0;
  const auto *raw = q8 ? weights.raw(name, &raw_bytes) : nullptr;
  if (q8 && raw_bytes != source_rows * stride / group * q8_block)
    throw std::runtime_error("unexpected Q8_0 size for Whisper projection " + name);
  std::memset(packed, 0, packed_bytes(source_rows * slices));
  std::vector<float> values(stride);
  for (size_t source_row = 0; source_row < source_rows; ++source_row) {
    if (!q8) weights.embed_row(name, source_row, stride, values.data());
    for (size_t slice = 0; slice < slices; ++slice) {
      const size_t row = slice * source_rows + source_row;
      for (size_t c = 0; c < width; c += group) {
        const size_t tile = ((row / band_rows) * (width / tile_width) + c / tile_width) * 4
                            + row % band_rows / tile_rows;
        uint8_t *chunk = packed + tile * tile_bytes;
        const size_t inner_row = row % tile_rows;
        const size_t inner_col = c % tile_width;
        const size_t source_col = slice * width + c;
        const auto *block = q8 ? raw + (source_row * stride + source_col) / group * q8_block : nullptr;
        float scale = 0.0f;
        if (q8) {
          uint16_t f16;
          std::memcpy(&f16, block, sizeof(f16));
          scale = open_qwen36::fp16_to_f32(f16);
        } else {
          for (size_t i = 0; i < group; ++i)
            scale = std::max(scale, std::abs(values[source_col + i]));
          // Quantize with the BF16 scale used by the device.
          const uint32_t narrowed = static_cast<uint32_t>(bf16_rne(scale / 127.0f)) << 16;
          std::memcpy(&scale, &narrowed, sizeof(scale));
        }
        std::memcpy(chunk + (inner_col / group * tile_rows + inner_row) * sizeof(scale),
                    &scale, sizeof(scale));
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (size_t i = 0; i < group; ++i) {
          const size_t code = (inner_row / 16 * tile_width + inner_col + i) * 16 + inner_row % 16;
          chunk[scale_bytes + code] = q8 ? block[2 + i] : static_cast<uint8_t>(
              std::clamp(std::lround(values[source_col + i] * inv), -127L, 127L));
        }
      }
    }
  }
}
}  // namespace

NpuHead::NpuHead(const open_qwen36::GgufFile &weights, const std::string &kernels)
    : design_(device_, projection_path(kernels, "head", "head_q8",
                  {{"format", "lm_head_q8_f32_v1"}, {"K", width}, {"N", padded_rows(vocab)}}, "--npu-head"),
              kernels + "/head/insts.bin",
              {packed_bytes(vocab), width * sizeof(uint16_t), padded_rows(vocab) * sizeof(float)}) {
  pack_weights(weights, "dec.token_embd.weight", vocab, 1, static_cast<uint8_t *>(design_.host_ptr(0)));
  design_.sync_to_device(0);
}

void NpuHead::score(const float *input, float *logits) {
  auto *mapped = static_cast<uint16_t *>(design_.host_ptr(1));
  for (size_t i = 0; i < width; ++i) mapped[i] = bf16_rne(input[i]);
  design_.sync_to_device(1);
  design_.dispatch_only();
  design_.sync_from_device(2);
  std::memcpy(logits, design_.host_ptr(2), vocab * sizeof(float));
}

NpuFfn::NpuFfn(const open_qwen36::GgufFile &weights, const std::string &kernels)
    : design_(device_, projection_path(kernels, "ffn", "ffn_q8",
                  {{"format", "whisper_ffn_q8_v1"}, {"K", width}, {"N", ffn_width},
                   {"columns", ffn_columns}}, "--npu-ffn"),
              kernels + "/ffn/insts.bin",
              {packed_bytes(ffn_width), width * ffn_columns * sizeof(uint16_t), ffn_width * sizeof(float)}),
      slots_(DecoderGeometry::n_layers) {
  for (size_t l = 0; l < slots_.size(); ++l) {
    const auto prefix = "dec.blocks." + std::to_string(l) + ".ffn.";
    for (size_t op = 0; op < 2; ++op) {
      const size_t slices = op == 0 ? 1 : ffn_slices;
      const size_t slot = design_.stage_alloc(0, packed_bytes(ffn_width));
      auto *packed = static_cast<uint8_t *>(design_.slot_ptr(0, slot));
      pack_weights(weights, prefix + (op == 0 ? "fc1.weight" : "fc2.weight"), ffn_width / slices, slices, packed);
      design_.bind(0, slot);
      design_.sync_to_device(0);
      slots_[l][op] = slot;
    }
  }
}

const float *NpuFfn::project(size_t layer, size_t slices, const float *input) {
  design_.bind(0, slots_[layer][slices == 1 ? 0 : 1]);
  auto *mapped = static_cast<uint16_t *>(design_.host_ptr(1));
  const size_t copies = ffn_columns / slices;
  for (size_t s = 0; s < slices; ++s) {
    auto *first = mapped + s * copies * width;
    for (size_t i = 0; i < width; ++i) first[i] = bf16_rne(input[s * width + i]);
    for (size_t copy = 1; copy < copies; ++copy)
      std::copy_n(first, width, first + copy * width);
  }
  design_.sync_to_device(1);
  design_.dispatch_only();
  design_.sync_from_device(2);
  return static_cast<const float *>(design_.host_ptr(2));
}

void NpuFfn::up(size_t layer, const float *input, const float *bias, float *output) {
  const auto *result = project(layer, 1, input);
  for (size_t i = 0; i < ffn_width; ++i) output[i] = result[i] + bias[i];
}

void NpuFfn::down(size_t layer, const float *input, const float *bias, float *output) {
  const auto *parts = project(layer, ffn_slices, input);
  for (size_t i = 0; i < width; ++i) {
    float sum = parts[i];
    for (size_t s = 1; s < ffn_slices; ++s) sum += parts[s * width + i];
    output[i] = sum + bias[i];
  }
}

NpuDecoderProjections::NpuDecoderProjections(const open_qwen36::GgufFile &weights, const std::string &kernels,
                                             bool attention_projections)
    : design_(device_, projection_path(kernels, "decoder", "decoder_projections_q8",
                  {{"format", "whisper_decoder_projections_q8_v1"}, {"K", width}, {"columns", ffn_columns},
                   {"header_words", header_words},
                   {"streams", {{"head", padded_rows(vocab)}, {"ffn", ffn_width}, {"qkv", 3 * width},
                                {"linear", width}}}}, "--npu-projections"),
              kernels + "/decoder/insts_head.bin",
              {packed_bytes(vocab), ffn_columns * packet_bytes, padded_rows(vocab) * sizeof(float)}),
      layers_(DecoderGeometry::n_layers) {
  pack_weights(weights, "dec.token_embd.weight", vocab, 1, static_cast<uint8_t *>(design_.host_ptr(0)));
  design_.sync_to_device(0);
  std::memset(design_.host_ptr(1), 0, ffn_columns * packet_bytes);
  const size_t qkv = attention_projections ? design_.load_instr(kernels + "/decoder/insts_qkv.bin") : 0;
  const size_t linear = attention_projections ? design_.load_instr(kernels + "/decoder/insts_linear.bin") : 0;
  const size_t ffn = design_.load_instr(kernels + "/decoder/insts_ffn.bin");
  for (size_t l = 0; l < layers_.size(); ++l) {
    const std::string prefix = "dec.blocks." + std::to_string(l) + ".";
    auto &layer = layers_[l];
    layer[static_cast<size_t>(DecoderProjection::FfnUp)] =
        stage(weights, ffn, ffn_width, 1, {{prefix + "ffn.fc1", true}});
    layer[static_cast<size_t>(DecoderProjection::FfnDown)] =
        stage(weights, ffn, width, ffn_slices, {{prefix + "ffn.fc2", true}});
    if (attention_projections) {
      layer[static_cast<size_t>(DecoderProjection::SelfQkv)] =
          stage(weights, qkv, width, 1, {{prefix + "self_attn.q", true}, {prefix + "self_attn.k", false},
                                        {prefix + "self_attn.v", true}});
      layer[static_cast<size_t>(DecoderProjection::SelfOut)] =
          stage(weights, linear, width, 1, {{prefix + "self_attn.out", true}});
      layer[static_cast<size_t>(DecoderProjection::CrossQ)] =
          stage(weights, linear, width, 1, {{prefix + "cross_attn.q", true}});
      layer[static_cast<size_t>(DecoderProjection::CrossOut)] =
          stage(weights, linear, width, 1, {{prefix + "cross_attn.out", true}});
    }
  }
}

NpuDecoderProjections::Projection NpuDecoderProjections::stage(
    const open_qwen36::GgufFile &weights, size_t instruction, size_t rows, size_t slices,
    std::initializer_list<std::pair<std::string, bool>> names) {
  const size_t part_bytes = packed_bytes(rows * slices);
  const size_t bytes = part_bytes * names.size();
  const size_t slot = design_.stage_alloc(0, bytes);
  auto *packed = static_cast<uint8_t *>(design_.slot_ptr(0, slot));
  Projection result{slot, instruction, slices, {}};
  result.bias.reserve(rows * names.size());
  for (const auto &[name, has_bias] : names) {
    pack_weights(weights, name + ".weight", rows, slices, packed);
    packed += part_bytes;
    if (has_bias) {
      const auto bias = tensor_f32(weights, name + ".bias", {static_cast<int64_t>(rows)});
      result.bias.insert(result.bias.end(), bias.begin(), bias.end());
    } else {
      result.bias.insert(result.bias.end(), rows, 0.0f);
    }
  }
  design_.bind(0, slot);
  design_.sync_to_device(0, bytes);
  return result;
}

const float *NpuDecoderProjections::run(size_t weights, size_t instruction, size_t output_rows,
                                       size_t slices, const float *input) {
  design_.bind(0, weights);
  design_.bind_instr(instruction);
  const size_t total_bands = output_rows / band_rows;
  const size_t columns_per_slice = ffn_columns / slices;
  auto *packet = static_cast<uint8_t *>(design_.host_ptr(1));
  const uint16_t *previous = nullptr;
  for (size_t column = 0; column < ffn_columns; ++column, packet += packet_bytes) {
    const int32_t bands = static_cast<int32_t>(total_bands / ffn_columns + (column < total_bands % ffn_columns));
    std::memcpy(packet, &bands, sizeof(bands));
    auto *activation = reinterpret_cast<uint16_t *>(packet + header_bytes);
    if (column % columns_per_slice == 0) {
      const auto *slice = input + column / columns_per_slice * width;
      for (size_t i = 0; i < width; ++i) activation[i] = bf16_rne(slice[i]);
    } else {
      std::copy_n(previous, width, activation);
    }
    previous = activation;
  }
  design_.sync_to_device(1);
  design_.dispatch_only();
  design_.sync_from_device(2, output_rows * sizeof(float));
  return static_cast<const float *>(design_.host_ptr(2));
}

void NpuDecoderProjections::linear(size_t layer, DecoderProjection projection, const float *input, float *output) {
  const auto &p = layers_[layer][static_cast<size_t>(projection)];
  const size_t size = p.bias.size();
  const auto *parts = run(p.weight_slot, p.instruction_slot, size * p.slices, p.slices, input);
  for (size_t i = 0; i < size; ++i) {
    float sum = parts[i];
    for (size_t s = 1; s < p.slices; ++s) sum += parts[s * size + i];
    output[i] = sum + p.bias[i];
  }
}

void NpuDecoderProjections::score(const float *input, float *logits) {
  const auto *output = run(0, 0, padded_rows(vocab), 1, input);
  std::copy_n(output, vocab, logits);
}

}  // namespace ow
