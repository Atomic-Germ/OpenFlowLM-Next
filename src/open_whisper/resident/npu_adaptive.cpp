// SPDX-License-Identifier: MIT
#include "npu_adaptive.hpp"

#include "nlohmann/json.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ow {
namespace {
constexpr size_t max_bytes = 15360, max_tokens = 448;
constexpr size_t header_words = 16, result_words = 32;
constexpr size_t input_words = header_words + max_bytes / sizeof(uint32_t) + max_tokens;
constexpr size_t position_stride = 16384, positions = max_tokens + 1;
constexpr size_t selection_stride = 4096, selection_bytes = 1024;
constexpr size_t embedding_input_bytes = 16384, embedding_header_word = 1281;
constexpr uint32_t embedding_address_marker = 0x7fc00058;
static_assert(embedding_header_word * sizeof(uint32_t) >= selection_stride + selection_bytes);
static_assert((embedding_header_word + 7) * sizeof(uint32_t) <= 2 * selection_stride);
constexpr size_t weight_bytes = 33600, piece_stride = 40, slab_rows = 32, max_piece = 33;

std::string token_bytes(const std::string& token, const std::array<int, 512>& inverse) {
    std::string result;
    result.reserve(token.size());
    for (size_t i = 0; i < token.size();) {
        const unsigned first = static_cast<unsigned char>(token[i++]);
        unsigned point = first;
        if (first >= 128) {
            if (first < 0xc2 || first >= 0xc8 || i == token.size()) return token;
            const unsigned continuation = static_cast<unsigned char>(token[i++]);
            if ((continuation & 0xc0) != 0x80) return token;
            point = ((first & 31) << 6) | (continuation & 63);
        }
        if (inverse[point] < 0) return token;
        result.push_back(static_cast<char>(inverse[point]));
    }
    return result;
}

std::vector<std::string> load_pieces(const std::filesystem::path& path, int eos) {
    std::ifstream stream(path);
    const auto tokenizer = nlohmann::json::parse(stream);
    if (tokenizer.at("decoder").value("type", "") != "ByteLevel" || eos != 50257)
        throw std::runtime_error("the Whisper adaptive kernel requires the Turbo ByteLevel tokenizer");
    std::array<int, 512> inverse;
    inverse.fill(-1);
    unsigned extended = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        inverse[visible ? byte : extended++] = byte;
    }
    std::vector<std::optional<std::string>> decoded(eos);
    for (const auto& [token, value] : tokenizer.at("model").at("vocab").items()) {
        const int id = value.get<int>();
        if (id >= 0 && id < eos) decoded[id] = token_bytes(token, inverse);
    }
    for (const auto& token : tokenizer.at("added_tokens")) {
        const int id = token.at("id");
        if (id < 0 || id >= eos) continue;
        decoded[id] = token.at("special").get<bool>() ? "" : token_bytes(token.at("content"), inverse);
    }
    std::vector<std::string> pieces;
    pieces.reserve(eos);
    for (auto& item : decoded) {
        if (!item) throw std::runtime_error("missing token bytes in the Whisper ByteLevel tokenizer");
        pieces.push_back(std::move(*item));
    }
    return pieces;
}
}  // namespace

NpuAdaptive::NpuAdaptive(npue::npu::Device& device, const std::filesystem::path& tokenizer, int eos,
                         bool resident_pieces, bool resident_scores, bool device_embedding)
    : eos_(eos), resident_pieces_(resident_pieces), resident_scores_(resident_scores),
      pieces_(load_pieces(tokenizer, eos)),
      policy_(device, resident_scores
          ? std::vector<size_t>{header_words * sizeof(uint32_t), result_words * sizeof(uint32_t),
                                positions * position_stride,
                                max_tokens * selection_stride + (device_embedding
                                    ? embedding_input_bytes - selection_stride : 0)}
          : resident_pieces
          ? std::vector<size_t>{(header_words + max_tokens) * sizeof(uint32_t),
                                result_words * sizeof(uint32_t), positions * position_stride}
          : std::vector<size_t>{input_words * sizeof(uint32_t), result_words * sizeof(uint32_t)},
          "adaptive", "decide") {}

void NpuAdaptive::pack_embedding_pieces(std::vector<uint8_t>& weights, size_t stride) const {
    if (stride < weight_bytes + slab_rows * piece_stride || weights.size() / stride * slab_rows < pieces_.size())
        throw std::runtime_error("invalid Whisper embedding slab for token pieces");
    for (size_t id = 0; id < pieces_.size(); ++id) {
        const auto& piece = pieces_[id];
        if (piece.size() > max_piece) throw std::runtime_error("Whisper token piece exceeds the device record");
        auto* record = weights.data() + (id / slab_rows) * stride + weight_bytes + (id % slab_rows) * piece_stride;
        const uint32_t count = static_cast<uint32_t>(piece.size());
        std::memcpy(record, &count, sizeof(count));
        std::memcpy(record + sizeof(count), piece.data(), piece.size());
    }
}

size_t NpuAdaptive::stage_positions(npue::npu::Design& decoder, size_t arg, const std::vector<uint8_t>& table, bool paired) {
    if (table.size() != positions * position_stride)
        throw std::runtime_error("invalid Whisper embedding positions for adaptive records");
    if (!paired) {
        std::memcpy(policy_.host_ptr(2), table.data(), table.size());
        policy_.sync_to_device(2);
    }
    return decoder.stage_views(arg, policy_, 2, position_stride,
                               (paired ? 2 : 1) * position_stride, positions - paired);
}

size_t NpuAdaptive::stage_selections(npue::npu::Design& decoder, size_t arg, bool paired) {
    return decoder.stage_views(arg, policy_, 3, selection_stride,
                               selection_bytes + (paired ? selection_stride : 0), max_tokens - paired);
}

size_t NpuAdaptive::stage_embedding_inputs(npue::npu::Design& decoder, size_t arg, uint64_t slab_address) {
    // Match the slab and queue registers in the continuation exporter. The
    // raw TileControl words include odd parity for those register addresses.
    const uint32_t header[] = {embedding_address_marker, static_cast<uint32_t>(slab_address),
                               static_cast<uint32_t>(slab_address >> 32),
                               0x0011d1c4, 0x40400000, 0x0001d214, 14};
    auto* table = static_cast<uint8_t*>(policy_.host_ptr(3));
    // The header sits in the padding of the next 4 KiB selection slot.
    for (size_t position = 0; position < max_tokens; ++position)
        std::memcpy(table + position * selection_stride + embedding_header_word * sizeof(uint32_t),
                    header, sizeof(header));
    policy_.sync_to_device(3);
    return decoder.stage_views(arg, policy_, 3, selection_stride, embedding_input_bytes, max_tokens);
}

size_t NpuAdaptive::stage_paired_embedding_inputs(npue::npu::Design& decoder, size_t arg) {
    return decoder.stage_views(arg, policy_, 3, selection_stride,
                               embedding_input_bytes + selection_stride, max_tokens - 1);
}

std::optional<NpuAdaptive::Decision> NpuAdaptive::decide(
        const std::vector<int>& tokens, const std::vector<float>& logprobs, float no_speech, PieceSpan pieces) {
    if (tokens.empty() || tokens.size() > max_tokens || (!resident_scores_ && tokens.size() != logprobs.size()))
        throw std::logic_error("invalid sampled Whisper window for the adaptive kernel");
    auto* packet = static_cast<uint32_t*>(policy_.host_ptr(0));
    auto* score_output = packet + header_words;
    if (resident_pieces_) {
        packet[0] = static_cast<uint32_t>(pieces.first);
        packet[4] = static_cast<uint32_t>(pieces.count);
    } else {
        auto* text = reinterpret_cast<char*>(packet + header_words);
        size_t bytes = 0;
        for (int id : tokens) {
            if (id < 0) throw std::logic_error("invalid sampled Whisper token");
            if (id >= eos_) continue;
            const auto& piece = pieces_[id];
            if (piece.size() > max_bytes - bytes) return std::nullopt;
            std::memcpy(text + bytes, piece.data(), piece.size());
            bytes += piece.size();
        }
        packet[0] = static_cast<uint32_t>(bytes);
        packet[4] = 1;
        score_output += max_bytes / sizeof(uint32_t);
    }
    packet[1] = static_cast<uint32_t>(tokens.size());
    packet[2] = static_cast<uint32_t>(tokens.size() + (tokens.back() != eos_));
    if (resident_scores_) {
        packet[5] = static_cast<uint32_t>(pieces.sot);
    } else {
        std::memcpy(packet + 3, &no_speech, sizeof(no_speech));
        std::memcpy(score_output, logprobs.data(), logprobs.size() * sizeof(float));
    }
    policy_.sync_to_device(0);
    policy_.dispatch_only();
    policy_.sync_from_device(1);
    const auto* output = static_cast<const uint32_t*>(policy_.host_ptr(1));
    switch (output[1]) {
        case 0: return Decision::accept;
        case 1: return Decision::retry;
        case 2: return Decision::skip;
        case 3:
            if (resident_scores_) throw std::runtime_error("invalid Whisper resident adaptive inputs");
            return std::nullopt;
        default: throw std::runtime_error("invalid Whisper adaptive decision readback");
    }
}

}  // namespace ow
