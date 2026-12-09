// DFlash 2 drafter weights from its PrismML GGUF (PQ2_0, prism.hadamard folded) into gemv_t2n pools, 2026-12-06.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace open_qwen36 {
namespace dflash2 {

constexpr size_t kT2Body = 2176;      ///< one 32 x 256 chunk: 64 bf16 scales + 2048 B of 2-bit codes
constexpr size_t kPq2Block = 34;      ///< PQ2_0: fp16 scale + 128 2-bit codes
constexpr uint32_t kTypePq2 = 142;

uint16_t f16_to_bf16(uint16_t h);

/// A PQ2_0 [rows, cols] tensor into `nch` t2 pool chunks in std_perm band order, `stride` bytes apart.
/// Codes 0..2 are -1, 0, +1 times the block scale (the t2 code law); a code 3 throws.
void pack_t2_from_pq2(const uint8_t* pq2, size_t rows, size_t cols, size_t nch, size_t in_dim, size_t stride,
                      uint8_t* dst);

/// Reads a typed metadata array (int8/16/32 or f32) as floats straight from a GGUF file's header.
std::vector<float> gguf_num_array(const std::string& path, const std::string& key);

/// The 5120-wide (or `width`) prism.hadamard signs of a GGUF; all +1 when it has none for that width.
std::vector<float> prism_signs(const std::string& path, size_t width);

}  // namespace dflash2
}  // namespace open_qwen36
