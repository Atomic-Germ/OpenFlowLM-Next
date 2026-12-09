// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace ow::resident_cache {

constexpr size_t layers = 4, width = 1280, head_dim = 64, heads = width / head_dim;
constexpr size_t encoder_frames = 1500, frames_per_block = 32;
constexpr size_t self_blocks = 14, cross_records = 24, attention_columns = 4;
constexpr size_t cross_frames = 2 * cross_records * frames_per_block;
constexpr size_t block_words = 2 * frames_per_block * head_dim;
constexpr size_t cross_header = (1 + heads * self_blocks) * block_words;
constexpr size_t cross_data = cross_header + attention_columns * block_words;
constexpr size_t cache_words = cross_data + heads * (cross_records + 1) * block_words;

void write_cross_cache(uint16_t* cache, const float* source);

}  // namespace ow::resident_cache
