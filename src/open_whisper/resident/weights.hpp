//===- weights.hpp -------------------------------------------*- C++ -*-===//
//
// open_whisper -- load Whisper-V3-Turbo-OpenNPU2's model.open.safetensors and
// pre-tile every GEMM operand for the NPU kernel set (phase 2b, issue #72).
// SPDX-License-Identifier: MIT
//
// The container's B tensors are row-major [K, N] bf16 (utilities/q4nx-build/
// q4nx/open_whisper.py's whisper_tensors()) -- NOT pre-tiled, on purpose: the
// tiling depends on the kernel set's (tile_k, tile_n, mac_s, mac_t) tuple, and
// a container baked for one tuple would be silently wrong for another. This
// engine tiles at load, from whatever tuple kernels.cpp reads out of
// design.json.
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace open_qwen36 {
class GgufFile;
}

namespace ow {

// The pre-tiling npu_offload/gemm_rtp/npue.py's tile_b(order="k,n") performs,
// i.e. exactly:
//   [K,N] -> [kb][nb][tk/s][tn/t][s][t]   (kb outer, nb, then the mac sub-tile)
// Ported with attribution from NpuEmbeddings' src/open_npue/npue_pack.cpp
// (function `tile_b`, anonymous namespace, ~line 304) -- that symbol is not
// exported, so it is copied rather than linked (per the phase-2b brief).
// `mat` is row-major [K, N] float; output is bf16 bits (round-to-nearest-even,
// the same rounding tools/npue.py and the container's own writer use).
std::vector<uint16_t> tile_b(const float *mat, int64_t K, int64_t N, int64_t tk,
                             int64_t tn, int64_t mac_s = 8, int64_t mac_t = 8);

// fp32 -> bf16 bits, round-to-nearest-even.
uint16_t bf16_rne(float x);

// The fused encoder epilogues read four eight-channel FP32 bias groups.
void pack_encoder_bias_tile(void *output, const float *bias);
std::vector<uint8_t> pack_qkv_bfp16(const std::vector<uint16_t> &tiled,
                                   const std::vector<float> &bias, bool packed_qk = false);
std::vector<uint8_t> pack_fc1_bfp16(const std::vector<uint16_t> &tiled,
                                   const std::vector<float> &bias);

std::vector<uint8_t> pack_fc2_bfp16(const std::vector<uint16_t> &tiled);

struct LayerWeights {
  std::vector<uint16_t> qkv_B, o_B, fc1_B, fc2_B;      // tiled bf16
  size_t qkv_slot = 0, qkv_fused_slot = 0, o_slot = 0, fc1_slot = 0, fc2_slot = 0, fc1_gelu_slot = 0, fc2_native_slot = 0;
  std::vector<float> qkv_bias, o_bias, fc1_bias, fc2_bias;
  std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
};

// Geometry this build actually implements -- whisper-large-v3-turbo's, and
// the only shape the shipped kernel set (whisper_gemm) was compiled for.
// A model_dir whose config.json disagrees is refused in Weights' constructor,
// before a single tensor is read: reading it anyway would tile weights of
// the wrong width against a kernel set built for another one, and the GEMM
// would return a plausible, wrong answer (this project's "fails open" class).
struct Geometry {
  static constexpr int64_t d_model = 1280;
  static constexpr int64_t n_enc = 32;
  static constexpr int64_t n_dec = 4;
  static constexpr int64_t n_heads = 20;
  static constexpr int64_t head_dim = 64;      // d_model / n_heads
  static constexpr int64_t ffn = 5120;
  static constexpr int64_t n_mel = 128;
  static constexpr int64_t max_src_pos = 1500;
};

class Weights {
public:
  // Copies one tiled matrix into its device slot before returning.
  using Stager = std::function<size_t(const uint16_t *, size_t)>;
  using BiasStager = std::function<std::pair<size_t, size_t>(
      const std::vector<uint16_t> &, const std::vector<float> &)>;
  using NativeStager = std::function<std::pair<size_t, size_t>(const std::vector<uint16_t> &)>;

  // The GGUF-direct path (the same pattern as the other open engines): a
  // llama.cpp `whisper` GGUF read through the shared GgufFile, dequantized on
  // the host, mapped from its modern `enc.`/`dec.` names onto the container's
  // layout, and tiled exactly like the container path. The ggml ordering is
  // already the container's: matmul weights are [in, out] (= B = W^T), the
  // conv stem is [kernel, C_in, C_out] tap-major, and only the position and
  // embedding tables (ggml [d, pos]/[d, vocab]) need a transpose.
  static Weights from_gguf(const open_qwen36::GgufFile &gf,
                           int64_t tile_k, int64_t tile_n,
                           int64_t mac_s, int64_t mac_t,
                           const Stager &stage = {}, bool retain_tiled_weights = true,
                           const BiasStager &stage_fc1 = {}, const BiasStager &stage_qkv = {},
                           const NativeStager &stage_fc2 = {});

  std::vector<uint16_t> conv1_B, conv2_B, xkv_B;        // tiled bf16
  size_t conv1_slot = 0, conv2_slot = 0, xkv_slot = 0;
  std::vector<float> conv1_bias, conv2_bias, pos, ln_w, ln_b, xkv_bias;
  std::vector<LayerWeights> layers;   // size Geometry::n_enc

  // The tile tuple these weights were tiled with -- kernels.cpp compares it
  // against design.json's b_layout before trusting a single dispatch.
  int64_t tile_k, tile_n, mac_s, mac_t;

private:
  Weights(int64_t tk, int64_t tn, int64_t ms, int64_t mt)
      : tile_k(tk), tile_n(tn), mac_s(ms), mac_t(mt) {}
};

}  // namespace ow
