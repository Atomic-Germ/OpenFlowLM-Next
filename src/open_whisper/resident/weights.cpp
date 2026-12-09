//===- weights.cpp -------------------------------------------*- C++ -*-===//
// open_whisper -- see weights.hpp. SPDX-License-Identifier: MIT
#include "weights.hpp"
#include "tensor.hpp"
#include "host_ops.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "nlohmann/json.hpp"
#include "open_qwen36/gguf_file.hpp"

namespace ow {

uint16_t bf16_rne(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return static_cast<uint16_t>(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFFu);
}

void pack_encoder_bias_tile(void *output, const float *bias) {
  constexpr size_t lanes = 8, copies = 4;
  auto *tile = static_cast<uint8_t *>(output);
  for (size_t group = 0; group < 4; ++group)
    for (size_t copy = 0; copy < copies; ++copy)
      std::memcpy(tile + (group * copies + copy) * lanes * sizeof(float),
                  bias + group * lanes, lanes * sizeof(float));
}

namespace {

unsigned bf16_exponent(uint16_t bits) { return (bits >> 7) & 0xff; }

int bfp16_mantissa(uint16_t bits, unsigned exponent) {
  const unsigned own_exponent = bf16_exponent(bits);
  if (!own_exponent) return 0;
  const unsigned significand = (bits & 0x7f) | 0x80;
  const unsigned shift = std::min(exponent - own_exponent + 1, 9u);
  unsigned magnitude = significand >> shift;
  const unsigned remainder = significand & ((1u << shift) - 1);
  const unsigned half = 1u << (shift - 1);
  magnitude += remainder > half || (remainder == half && (magnitude & 1));
  return bits & 0x8000 ? -static_cast<int>(magnitude) : static_cast<int>(magnitude);
}

void pack_transposed_bfp16_column(const uint16_t *column, uint8_t *packed) {
  unsigned exponent = 0;
  for (size_t row = 0; row < 8; ++row)
    exponent = std::max(exponent, bf16_exponent(column[row * 8]));
  std::array<int, 8> mantissas{};
  bool overflow = false;
  for (size_t row = 0; row < 8; ++row) {
    mantissas[row] = bfp16_mantissa(column[row * 8], exponent);
    overflow |= mantissas[row] > 127;
  }
  if (overflow) {
    ++exponent;
    for (size_t row = 0; row < 8; ++row)
      mantissas[row] = bfp16_mantissa(column[row * 8], exponent);
  }
  packed[0] = static_cast<uint8_t>(exponent);
  for (size_t row = 0; row < 8; ++row)
    packed[row + 1] = static_cast<uint8_t>(mantissas[row]);
}

}  // namespace

std::vector<uint8_t> pack_qkv_bfp16(const std::vector<uint16_t> &tiled,
                                   const std::vector<float> &bias, bool packed_qk) {
  constexpr size_t width = Geometry::d_model, columns = 3 * width;
  constexpr size_t bias_tile_k = 64, bias_tile_n = 32, tile_values = 8 * 8, tile_bytes = 8 * 9;
  if (tiled.size() != width * columns || bias.size() != columns)
    throw std::runtime_error("unexpected native Whisper QKV weight or bias size");
  std::vector<uint8_t> packed((width + bias_tile_k) * columns * 9 / 8);
  // Match the emulation kernel's transpose of each 8x8 B microtile.
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t i = 0; i < static_cast<int64_t>(tiled.size() / tile_values); ++i) {
    const auto *tile = tiled.data() + i * tile_values;
    auto *output = packed.data() + i * tile_bytes;
    for (size_t column = 0; column < 8; ++column)
      pack_transposed_bfp16_column(tile + column, output + column * 9);
  }
  auto *bias_tiles = packed.data() + tiled.size() * 9 / 8;
  for (size_t col = 0; col < bias.size(); col += bias_tile_n) {
    auto *tile = bias_tiles + col * bias_tile_k * 9 / 8;
    pack_encoder_bias_tile(tile, bias.data() + col);
    // The word after the FP32 bias selects the packed Q/K output.
    if (packed_qk && col < 2 * width) tile[512] = 1;
  }
  return packed;
}

namespace {

void pack_paired_bfp16(const uint16_t *tiled, size_t elements, uint8_t *packed) {
  constexpr size_t lanes = 8, pair = 2;
  constexpr size_t block = lanes * lanes, packed_block = lanes * (lanes + 1);
  constexpr size_t k_blocks = 64 / lanes, n_blocks = 32 / lanes;
  constexpr size_t blocks_per_tile = k_blocks * n_blocks;
#pragma omp parallel for schedule(static) num_threads(::ow::omp_threads())
  for (int64_t i = 0; i < static_cast<int64_t>(elements / block); ++i) {
    const size_t within = i % blocks_per_tile;
    // B arrives in K-major order and the paired MAC consumes both N
    // blocks for this K step together, keeping their accumulation order.
    const size_t k = within / pair % k_blocks;
    const size_t n = within / (k_blocks * pair) * pair + within % pair;
    const size_t source_block = i / blocks_per_tile * blocks_per_tile + k * n_blocks + n;
    const auto *tile = tiled + source_block * block;
    auto *output = packed + i * packed_block;
    for (size_t column = 0; column < lanes; ++column)
      pack_transposed_bfp16_column(tile + column, output + column * (lanes + 1));
  }
}

}  // namespace

std::vector<uint8_t> pack_fc1_bfp16(const std::vector<uint16_t> &tiled,
                                   const std::vector<float> &bias) {
  constexpr size_t width = Geometry::d_model, columns = Geometry::ffn;
  constexpr size_t k_tile = 64, n_tile = 32;
  if (tiled.size() != width * columns || bias.size() != columns)
    throw std::runtime_error("unexpected native Whisper FC1 weight or bias size");
  std::vector<uint8_t> packed((width + k_tile) * columns * 9 / 8);
  pack_paired_bfp16(tiled.data(), tiled.size(), packed.data());
  auto *bias_tiles = packed.data() + tiled.size() * 9 / 8;
  for (size_t col = 0; col < bias.size(); col += n_tile)
    pack_encoder_bias_tile(bias_tiles + col * k_tile * 9 / 8, bias.data() + col);
  return packed;
}

std::vector<uint8_t> pack_fc2_bfp16(const std::vector<uint16_t> &tiled) {
  if (tiled.size() != Geometry::ffn * Geometry::d_model)
    throw std::runtime_error("unexpected native Whisper FC2 weight size");
  std::vector<uint8_t> packed(tiled.size() * 9 / 8);
  pack_paired_bfp16(tiled.data(), tiled.size(), packed.data());
  return packed;
}

// Ported with attribution from NpuEmbeddings' src/open_npue/npue_pack.cpp
// (anonymous-namespace `tile_b`, matching npu_offload/gemm_rtp/npue.py's
// tile_b(order="k,n")). See weights.hpp.
std::vector<uint16_t> tile_b(const float *mat, int64_t K, int64_t N, int64_t tk,
                             int64_t tn, int64_t mac_s, int64_t mac_t) {
  if (K % tk || N % tn)
    throw std::runtime_error("tile_b: [" + std::to_string(K) + "," +
                             std::to_string(N) + "] does not tile into (" +
                             std::to_string(tk) + "," + std::to_string(tn) + ")");
  if (tk % mac_s || tn % mac_t)
    throw std::runtime_error("tile_b: tile (" + std::to_string(tk) + "," +
                             std::to_string(tn) + ") not divisible by mac (" +
                             std::to_string(mac_s) + "," + std::to_string(mac_t) + ")");
  const int64_t kb_n = K / tk, nb_n = N / tn;
  std::vector<uint16_t> out(static_cast<size_t>(K) * static_cast<size_t>(N));
  size_t w = 0;
  for (int64_t kb = 0; kb < kb_n; ++kb)
    for (int64_t nb = 0; nb < nb_n; ++nb)
      for (int64_t si = 0; si < tk / mac_s; ++si)
        for (int64_t ti = 0; ti < tn / mac_t; ++ti)
          for (int64_t s = 0; s < mac_s; ++s)
            for (int64_t t = 0; t < mac_t; ++t) {
              const int64_t r = kb * tk + si * mac_s + s;
              const int64_t c = nb * tn + ti * mac_t + t;
              out[w++] = bf16_rne(mat[r * N + c]);
            }
  return out;
}

namespace {

// ggml stores a matmul weight [in, out] with `in` fastest; GgufFile::f32()
// returns it as HF-natural row-major [out, in]. The encoder's B operand is
// W^T = [in, out], so transpose; the host decoder keeps [out, in] as-is.
std::vector<float> transpose_2d(const std::vector<float>& flat, int64_t rows, int64_t cols) {
  if (static_cast<int64_t>(flat.size()) != rows * cols)
    throw std::runtime_error("whisper gguf: expected " + std::to_string(rows * cols) +
                             " values, got " + std::to_string(flat.size()));
  std::vector<float> out(static_cast<size_t>(rows * cols));
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c)
      out[static_cast<size_t>(c * rows + r)] = flat[static_cast<size_t>(r * cols + c)];
  return out;
}

// The conv stem: ggml [kernel=3, C_in, C_out] (kernel fastest) -> the
// container's im2col operand [3*C_in, C_out] with K tap-major
// (K = tap * C_in + channel), exactly conv_b() in q4nx-build/open_whisper.py.
std::vector<float> conv_operand(const std::vector<float>& flat, int64_t C_in, int64_t C_out) {
  std::vector<float> out(static_cast<size_t>(3 * C_in * C_out));
  for (int64_t o = 0; o < C_out; ++o)
    for (int64_t c = 0; c < C_in; ++c)
      for (int64_t k = 0; k < 3; ++k)
        out[static_cast<size_t>((k * C_in + c) * C_out + o)] =
            flat[static_cast<size_t>(k + 3 * c + 3 * C_in * o)];
  return out;
}

// One [IN, OUT] tileable B operand from a gguf matmul weight.
std::vector<float> matmul_B(const open_qwen36::GgufFile& gf, const std::string& name,
                            int64_t IN, int64_t OUT) {
  return transpose_2d(tensor_f32(gf, name, {IN, OUT}), OUT, IN);
}

// qkv / xkv: `names` matrices of [IN, OUT] B operands concatenated along OUT.
std::vector<float> fused_B(const open_qwen36::GgufFile& gf, const std::vector<std::string>& names,
                           int64_t IN, int64_t OUT) {
  const int64_t N = OUT * static_cast<int64_t>(names.size());
  std::vector<float> out(static_cast<size_t>(IN * N));
  int64_t col = 0;
  for (const auto& n : names) {
    const std::vector<float> t = matmul_B(gf, n, IN, OUT);
    for (int64_t r = 0; r < IN; ++r)
      for (int64_t c = 0; c < OUT; ++c)
        out[static_cast<size_t>(r * N + col + c)] = t[static_cast<size_t>(r * OUT + c)];
    col += OUT;
  }
  return out;
}

// A fused bias: `names` give the non-zero halves; the rest are zeros. Each entry
// is [OUT] and the result is [names.size() * OUT]. `zeros` marks a name that is
// an implicit all-zero vector (qkv's k third, xkv's k half).
std::vector<float> fused_bias(const open_qwen36::GgufFile& gf,
                              const std::vector<std::pair<std::string, bool>>& names,
                              int64_t OUT) {
  std::vector<float> out(static_cast<size_t>(OUT * names.size()), 0.0f);
  int64_t col = 0;
  for (const auto& [n, is_zero] : names) {
    if (!is_zero) {
      const std::vector<float> b = gf.f32(n);
      if (static_cast<int64_t>(b.size()) != OUT)
        throw std::runtime_error("whisper gguf: bias '" + n + "' is " +
                                 std::to_string(b.size()) + ", expected " + std::to_string(OUT));
      for (int64_t i = 0; i < OUT; ++i) out[static_cast<size_t>(col + i)] = b[static_cast<size_t>(i)];
    }
    col += OUT;
  }
  return out;
}

int64_t gguf_dim(const open_qwen36::GgufFile& gf, const char* key) {
  if (!gf.kv_has(key))
    throw std::runtime_error(std::string("whisper GGUF: missing metadata '") + key + "'");
  return static_cast<int64_t>(gf.kv_u64(key));
}

}  // namespace

Weights Weights::from_gguf(const open_qwen36::GgufFile& gf, int64_t tile_k, int64_t tile_n,
                           int64_t mac_s, int64_t mac_t, const Stager &stage,
                           bool retain_tiled_weights, const BiasStager &stage_fc1,
                           const BiasStager &stage_qkv, const NativeStager &stage_fc2) {
  // Geometry from the GGUF's own metadata -- refuse anything but
  // whisper-large-v3-turbo's shape, the only one the kernel set serves.
  auto eq = [&](const char* key, int64_t want) {
    const int64_t got = gguf_dim(gf, key);
    if (got != want)
      throw std::runtime_error(std::string("whisper GGUF: '") + key + "' is " +
                               std::to_string(got) + ", this engine only implements " +
                               std::to_string(want));
  };
  eq("stt.whisper.encoder.d_model", Geometry::d_model);
  eq("stt.whisper.encoder.n_layers", Geometry::n_enc);
  eq("stt.whisper.encoder.n_heads", Geometry::n_heads);
  eq("stt.whisper.encoder.ffn_dim", Geometry::ffn);
  eq("stt.whisper.encoder.num_mel_bins", Geometry::n_mel);
  eq("stt.whisper.decoder.d_model", Geometry::d_model);
  eq("stt.whisper.decoder.n_layers", Geometry::n_dec);

  Weights w(tile_k, tile_n, mac_s, mac_t);
  const int64_t D = Geometry::d_model, FFN = Geometry::ffn;
  const int64_t NDEC = Geometry::n_dec;

  auto tile = [&](std::vector<uint16_t> &saved, size_t &slot, const std::vector<float> &B,
                  int64_t K, int64_t N) {
    auto tiled = tile_b(B.data(), K, N, tile_k, tile_n, mac_s, mac_t);
    if (stage) slot = stage(tiled.data(), tiled.size());
    if (retain_tiled_weights) saved = std::move(tiled);
  };

  tile(w.conv1_B, w.conv1_slot,
       conv_operand(tensor_f32(gf, "enc.conv.0.weight", {3, Geometry::n_mel, D}), Geometry::n_mel, D),
       3 * Geometry::n_mel, D);
  w.conv1_bias = tensor_f32(gf, "enc.conv.0.bias", {D});
  tile(w.conv2_B, w.conv2_slot,
       conv_operand(tensor_f32(gf, "enc.conv.1.weight", {3, D, D}), D, D), 3 * D, D);
  w.conv2_bias = tensor_f32(gf, "enc.conv.1.bias", {D});
  w.pos = tensor_f32(gf, "enc.pos_emb.weight", {D, Geometry::max_src_pos});          // ggml [d, pos] -> [pos, d] already
  w.ln_w = tensor_f32(gf, "enc.final_norm.weight", {D});
  w.ln_b = tensor_f32(gf, "enc.final_norm.bias", {D});

  w.layers.resize(static_cast<size_t>(Geometry::n_enc));
  for (int64_t i = 0; i < Geometry::n_enc; ++i) {
    auto& L = w.layers[static_cast<size_t>(i)];
    const std::string p = "enc.blocks." + std::to_string(i) + ".";
    L.qkv_bias = fused_bias(gf, {{p + "attn.q.bias", false}, {"", true}, {p + "attn.v.bias", false}}, D);
    {
      const auto qkv = fused_B(gf, {p + "attn.q.weight", p + "attn.k.weight", p + "attn.v.weight"}, D, D);
      if (stage_qkv) {
        auto tiled = tile_b(qkv.data(), D, 3 * D, tile_k, tile_n, mac_s, mac_t);
        const auto [regular, fused] = stage_qkv(tiled, L.qkv_bias);
        L.qkv_slot = regular;
        L.qkv_fused_slot = fused;
        if (retain_tiled_weights) L.qkv_B = std::move(tiled);
      } else {
        tile(L.qkv_B, L.qkv_slot, qkv, D, 3 * D);
      }
    }
    tile(L.o_B, L.o_slot, matmul_B(gf, p + "attn.out.weight", D, D), D, D);
    L.o_bias = tensor_f32(gf, p + "attn.out.bias", {D});
    L.fc1_bias = tensor_f32(gf, p + "ffn.fc1.bias", {FFN});
    const auto fc1 = matmul_B(gf, p + "ffn.fc1.weight", D, FFN);
    if (stage_fc1) {
      auto tiled = tile_b(fc1.data(), D, FFN, tile_k, tile_n, mac_s, mac_t);
      const auto [regular, fused] = stage_fc1(tiled, L.fc1_bias);
      L.fc1_slot = regular;
      L.fc1_gelu_slot = fused;
      if (retain_tiled_weights) L.fc1_B = std::move(tiled);
    } else {
      tile(L.fc1_B, L.fc1_slot, fc1, D, FFN);
    }
    const auto fc2 = matmul_B(gf, p + "ffn.fc2.weight", FFN, D);
    if (stage_fc2) {
      auto tiled = tile_b(fc2.data(), FFN, D, tile_k, tile_n, mac_s, mac_t);
      const auto [regular, native] = stage_fc2(tiled);
      L.fc2_slot = regular;
      L.fc2_native_slot = native;
      if (retain_tiled_weights) L.fc2_B = std::move(tiled);
    } else {
      tile(L.fc2_B, L.fc2_slot, fc2, FFN, D);
    }
    L.fc2_bias = tensor_f32(gf, p + "ffn.fc2.bias", {D});
    L.ln1_w = tensor_f32(gf, p + "norm_attn.weight", {D});
    L.ln1_b = tensor_f32(gf, p + "norm_attn.bias", {D});
    L.ln2_w = tensor_f32(gf, p + "norm_ffn.weight", {D});
    L.ln2_b = tensor_f32(gf, p + "norm_ffn.bias", {D});
  }

  std::vector<std::string> xnames;
  std::vector<std::pair<std::string, bool>> xbias;
  for (int64_t l = 0; l < NDEC; ++l) {
    const std::string p = "dec.blocks." + std::to_string(l) + ".";
    xnames.push_back(p + "cross_attn.k.weight");
    xnames.push_back(p + "cross_attn.v.weight");
    xbias.emplace_back("", true);
    xbias.emplace_back(p + "cross_attn.v.bias", false);
  }
  tile(w.xkv_B, w.xkv_slot, fused_B(gf, xnames, D, D), D, 2 * NDEC * D);
  w.xkv_bias = fused_bias(gf, xbias, D);

  return w;
}

}  // namespace ow
