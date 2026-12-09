// SPDX-License-Identifier: MIT
#pragma once

#include "npu_device.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ow {

class NpuAdaptive {
public:
    enum class Decision { accept, retry, skip };

    struct PieceSpan { size_t first = 0, count = 0, sot = 0; };

    NpuAdaptive(npue::npu::Device& device, const std::filesystem::path& tokenizer, int eos,
                bool resident_pieces, bool resident_scores,
                bool device_embedding = false);
    bool resident_pieces() const { return resident_pieces_; }
    bool resident_scores() const { return resident_scores_; }
    void pack_embedding_pieces(std::vector<uint8_t>& weights, size_t stride) const;
    size_t stage_positions(npue::npu::Design& decoder, size_t arg, const std::vector<uint8_t>& table, bool paired = false);
    size_t stage_selections(npue::npu::Design& decoder, size_t arg, bool paired = false);
    size_t stage_embedding_inputs(npue::npu::Design& decoder, size_t arg, uint64_t slab_address);
    size_t stage_paired_embedding_inputs(npue::npu::Design& decoder, size_t arg);
    std::optional<Decision> decide(const std::vector<int>& tokens, const std::vector<float>& logprobs,
                                   float no_speech, PieceSpan pieces);

private:
    int eos_;
    bool resident_pieces_;
    bool resident_scores_;
    std::vector<std::string> pieces_;
    npue::npu::Design policy_;
};

}  // namespace ow
