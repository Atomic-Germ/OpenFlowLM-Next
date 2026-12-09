// SPDX-License-Identifier: MIT
#include "npu_decoder_attention.hpp"

#include "decoder.hpp"
#include "host_ops.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ow {
namespace {
constexpr size_t heads = DecoderGeometry::n_heads;
constexpr size_t width = DecoderGeometry::head_dim;
constexpr size_t layers = DecoderGeometry::n_layers;
constexpr size_t encoder_rows = 1500;
constexpr size_t self_rows = DecoderGeometry::max_target_positions;
constexpr size_t block_rows = 32;
constexpr size_t cross_blocks = (encoder_rows + block_rows - 1) / block_rows;
constexpr size_t self_blocks = (self_rows + block_rows - 1) / block_rows;
constexpr size_t query_stride = 80;
constexpr size_t output_stride = width + cross_blocks * block_rows;
constexpr size_t kv_block_elems = 2 * block_rows * width;
constexpr size_t kv_bytes(size_t blocks) { return heads * blocks * kv_block_elems * sizeof(uint16_t); }
constexpr size_t query_bytes = heads * query_stride * sizeof(float);
constexpr size_t output_bytes = heads * output_stride * sizeof(float);

std::string attention_image(const std::string &kernels, bool self) {
  std::ifstream marker(kernels + "/whisper_kernels.json");
  nlohmann::json expected = {{"format", "whisper_decoder_attention_v1"}, {"heads", heads},
                             {"head_dim", width}, {"encoder_rows", encoder_rows},
                             {"block_rows", block_rows}};
  const auto config = marker ? nlohmann::json::parse(marker).value("decoder_attention", nlohmann::json())
                             : nlohmann::json();
  const bool legacy_cross = !self && config == expected;
  expected["format"] = "whisper_decoder_attention_v2";
  expected["self_rows"] = self_rows;
  if (!legacy_cross && config != expected)
    throw std::runtime_error("NPU decoder attention requires a compatible --npu-decoder-attention export");
  return kernels + "/decoder_attention/final.xclbin";
}
}  // namespace

NpuDecoderAttention::NpuDecoderAttention(const std::string &kernels, bool cross, bool self)
    : design_(device_, attention_image(kernels, self), kernels + "/decoder_attention/insts.bin",
              {query_bytes, kv_bytes(cross_blocks), output_bytes}) {
  if (cross) {
    cross_slots_.resize(layers, 0);
    for (size_t layer = 1; layer < layers; ++layer)
      cross_slots_[layer] = design_.stage_alloc(1, kv_bytes(cross_blocks));
  }
  if (self) {
    self_stream_ = design_.load_instr(kernels + "/decoder_attention/insts_self.bin");
    for (size_t layer = 0; layer < layers; ++layer) {
      const size_t slot = !cross && layer == 0 ? 0 : design_.stage_alloc(1, kv_bytes(self_blocks));
      self_slots_.push_back(slot);
      design_.bind(1, slot);
      std::memset(design_.host_ptr(1), 0, kv_bytes(self_blocks));
      design_.sync_to_device(1, kv_bytes(self_blocks));
    }
  }
  std::memset(design_.host_ptr(0), 0, query_bytes);
  std::memset(design_.host_ptr(2), 0, output_bytes);
  design_.sync_to_device(2);
}

void NpuDecoderAttention::set_encoder_output(const float *xkv) {
  constexpr size_t d_model = DecoderGeometry::d_model;
  constexpr size_t xkv_stride = 2 * layers * d_model;
  for (size_t layer = 0; layer < layers; ++layer) {
    design_.bind(1, cross_slots_[layer]);
    auto *packed = static_cast<uint16_t *>(design_.host_ptr(1));
#pragma omp parallel for schedule(static) num_threads(omp_threads())
    for (int head = 0; head < static_cast<int>(heads); ++head) {
      auto *dst = packed + head * cross_blocks * kv_block_elems;
      for (size_t block = 0; block < cross_blocks; ++block) {
        const size_t first = block * block_rows;
        const size_t count = std::min(block_rows, encoder_rows - first);
        for (size_t kv = 0; kv < 2; ++kv) {
          const auto *src = xkv + first * xkv_stride + (layer * 2 + kv) * d_model + head * width;
          for (size_t row = 0; row < count; ++row)
            bf16_fill(dst + row * width, src + row * xkv_stride, width);
          std::fill(dst + count * width, dst + block_rows * width, 0);
          dst += block_rows * width;
        }
      }
    }
    design_.sync_to_device(1);
  }
}

const float *NpuDecoderAttention::dispatch(size_t slot, size_t stream, const float *query, float *output,
                                           size_t active_rows, size_t blocks) {
  design_.bind(1, slot);
  design_.bind_instr(stream);
  auto *packet = static_cast<float *>(design_.host_ptr(0));
  for (size_t head = 0; head < heads; ++head) {
    auto *record = packet + head * query_stride;
    std::copy_n(query + head * width, width, record);
    record[width] = static_cast<float>(active_rows);
    record[width + 1] = static_cast<float>(blocks);
  }
  design_.sync_to_device(0);
  design_.dispatch_only();
  design_.sync_from_device(2);
  const auto *result = static_cast<const float *>(design_.host_ptr(2));
  for (size_t head = 0; head < heads; ++head)
    std::copy_n(result + head * output_stride, width, output + head * width);
  return result;
}

void NpuDecoderAttention::cross(size_t layer, const float *query, float *output,
                                const DecoderAlignment *alignment) {
  const auto *result = dispatch(cross_slots_[layer], 0, query, output, encoder_rows, cross_blocks);
  if (!alignment) return;
  for (size_t i = 0; i < alignment->heads.size(); ++i) {
    const auto [target_layer, head] = alignment->heads[i];
    if (target_layer == static_cast<int>(layer))
      std::copy_n(result + head * output_stride + width, alignment->frames,
                  alignment->values + i * alignment->frames);
  }
}

void NpuDecoderAttention::self(size_t layer, size_t position, const float *query,
                               const float *key, const float *value, float *output) {
  const size_t slot = self_slots_[layer];
  design_.bind(1, slot);
  auto *packed = static_cast<uint16_t *>(design_.host_ptr(1));
  const size_t block_offset = position / block_rows * kv_block_elems + position % block_rows * width;
  for (size_t head = 0; head < heads; ++head) {
    auto *dst = packed + head * self_blocks * kv_block_elems + block_offset;
    bf16_fill(dst, key + head * width, width);
    bf16_fill(dst + block_rows * width, value + head * width, width);
  }
  design_.sync_to_device(1, kv_bytes(self_blocks));
  dispatch(slot, self_stream_, query, output, position + 1, self_blocks);
}
}  // namespace ow
