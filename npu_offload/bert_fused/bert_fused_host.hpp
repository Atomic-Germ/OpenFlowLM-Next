// SPDX-License-Identifier: MIT
#pragma once
// Host of the fused BERT encoder (open_kernels/designs/bert_fused): texts to unit vectors, 2026-11-29.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../../src/open_qwen36/weight_file.hpp"
#include "npue.hpp"
#include "tokenizer.hpp"
#include "tokenizer_xlmr.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

namespace npue::fused {

inline constexpr int kRows = 8, kMaxWidth = 1024, kMaxTokens = 2048;
inline constexpr size_t kElement = 8192;
inline constexpr int kQ8Values = 32, kQ8Bytes = 34;
// A core's rotary table: 4096 bytes. A position's part of it: [chunk 4][part 6][8] bf16 (README.md, Rotary).
inline constexpr size_t kRopeCore = 4096, kRopeRow = 4 * 6 * 8;

struct Timing {
    double prepare_s = 0, sync_s = 0, npu_s = 0, pooling_s = 0;
    int dispatches = 0;
};

// A text's index, its final states [tokens][hidden] and its token IDs.
using Inspect = std::function<void(size_t, std::span<const float>, std::span<const int32_t>)>;

inline bool is_design(const std::filesystem::path& design) {
    return std::filesystem::exists(design / "bert_fused" / "design.json");
}

class Encoder {
    struct Placed {
        size_t index;
        int offset, length;
    };
    struct Set {
        xrt::bo mask, x, kv, out;
        xrt::run run;
        std::vector<Placed> texts;
        int cores = 0;
    };

    npue::File pack_;
    std::unique_ptr<npue::Tokenizer> wordpiece_;
    std::unique_ptr<npue::XlmrTokenizer> xlmr_;
    const float *word_ = nullptr, *position_ = nullptr, *type_ = nullptr;
    const int8_t* word_q8_ = nullptr;
    std::vector<uint16_t> rope_;     // [position][kRopeRow], empty without rotary positions
    size_t control_bytes_ = 0;       // the mask buffer's bytes before the rotary tables
    std::string repo_;
    int64_t vocab_ = 0;
    // Width 384: 32 cores, 256 tokens a slot. Width 768 and 1024: 16 cores, 128 tokens a slot (bert_wide.py).
    int width_ = 384, heads_ = 12, cores_ = 32, slot_ = 256, slots_ = 1, capacity_ = 256, context_ = 256;
    size_t out_ = 12 * 576;      // a core's output packet in bytes
    size_t core_floats_ = 0;     // a core's place in the states buffer: padded in the slots designs
    bool cls_ = false;
    std::map<std::string, std::string> prompts_;
    xrt::device device_{0u};
    xrt::hw_context hardware_;
    xrt::kernel kernel_;
    xrt::bo instructions_, weights_;
    std::vector<Set> sets_;

    std::string config_or_empty(const std::string& key) const {
        try {
            return pack_.config_string(key);
        } catch (const std::exception&) {
            return {};      // the pack has no such key
        }
    }

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static std::vector<char> read_file(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (!file || bytes.empty()) throw std::runtime_error("cannot read " + path.string());
        return bytes;
    }

    xrt::bo buffer(size_t bytes, int argument) {
        auto bo = xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(argument));
        std::memset(bo.map<void*>(), 0, bytes);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return bo;
    }

    // Row r of the states, laid out [core][k / 8][token][8].
    template <typename T> T* row_base(T* x, int r) const {
        return x + size_t(r / kRows) * core_floats_ + (r % kRows) * 8;
    }

    void write_row(float* x, int r, int32_t id, int position) const {
        std::array<float, kMaxWidth> decoded;
        const float* w;
        if (word_q8_) {
            const int8_t* block = word_q8_ + size_t(id) * (width_ / kQ8Values) * kQ8Bytes;
            for (int offset = 0; offset < width_; offset += kQ8Values, block += kQ8Bytes) {
                uint16_t scale_bits;
                std::memcpy(&scale_bits, block, sizeof(scale_bits));
                const float scale = open_qwen36::fp16_to_f32(scale_bits);
                for (int j = 0; j < kQ8Values; ++j)
                    decoded[offset + j] = scale * block[sizeof(scale_bits) + j];
            }
            w = decoded.data();
        } else {
            w = word_ + size_t(id) * width_;
        }
        float* base = row_base(x, r);
        if (!position_) {
            for (int g = 0; g < width_ / 8; ++g)
                for (int j = 0; j < 8; ++j) base[g * 64 + j] = w[g * 8 + j] + type_[g * 8 + j];
            return;
        }
        const float* p = position_ + size_t(position) * width_;
        for (int g = 0; g < width_ / 8; ++g)
            for (int j = 0; j < 8; ++j)
                base[g * 64 + j] = w[g * 8 + j] + p[g * 8 + j] + type_[g * 8 + j];
    }

    static uint16_t bf16_bits(float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }

    // cos, sin and -sin of each position and frequency as bf16 high and low parts.
    void build_rope(const float* frequencies) {
        rope_.resize(size_t(context_) * kRopeRow);
        for (int position = 0; position < context_; ++position)
            for (int f = 0; f < 32; ++f) {
                const double angle = position * static_cast<double>(frequencies[f]);
                const double parts[3] = {std::cos(angle), std::sin(angle), -std::sin(angle)};
                uint16_t* chunk = rope_.data() + size_t(position) * kRopeRow + (f / 8) * 48;
                for (int k = 0; k < 3; ++k) {
                    const uint16_t high = bf16_bits(static_cast<float>(parts[k]));
                    const uint32_t wide = uint32_t(high) << 16;
                    float rounded;
                    std::memcpy(&rounded, &wide, sizeof(rounded));
                    chunk[2 * k * 8 + f % 8] = high;
                    chunk[(2 * k + 1) * 8 + f % 8] = bf16_bits(static_cast<float>(parts[k] - rounded));
                }
            }
    }

    // Row r's rotary values into its core's table, laid out [chunk][part][token][8].
    void write_rope(uint16_t* tables, int r, int position) const {
        uint16_t* core = tables + size_t(r / kRows) * (kRopeCore / sizeof(uint16_t));
        const uint16_t* row = rope_.data() + size_t(position) * kRopeRow;
        for (int part = 0; part < 24; ++part) std::memcpy(core + part * 64 + (r % kRows) * 8, row + part * 8, 16);
    }

    // Row r of the final states in natural order.
    void read_row(const float* out, int r, float* state) const {
        const size_t packet_floats = out_ / sizeof(float);
        if (slots_ > 1) {
            const float* base = row_base(out, r);
            for (int g = 0; g < width_ / 8; ++g) std::copy(base + g * 64, base + g * 64 + 8, state + g * 8);
        } else if (width_ == 384) {
            // Output packets [half][core]: tokens 4 * half .. + 3 of the core, [4][384].
            const size_t packet = size_t(r % kRows / 4) * cores_ + r / kRows;
            const float* from = out + packet * packet_floats + (r % 4) * width_;
            std::copy(from, from + width_, state);
        } else {
            // Output packets [half][core]: the core's states in their own layout, split after one packet.
            for (int g = 0; g < width_ / 8; ++g) {
                const size_t at = size_t(g) * 64 + (r % kRows) * 8;
                const size_t half = at >= packet_floats;
                const float* from = out + (half * cores_ + r / kRows) * packet_floats + at - half * packet_floats;
                std::copy(from, from + 8, state + g * 8);
            }
        }
    }

    void start(Set& set, const std::vector<Placed>& texts, const std::vector<std::vector<int32_t>>& ids) {
        const auto begin = now_s();
        std::array<int32_t, kMaxTokens> segment{};
        auto* x = set.x.map<float*>();
        auto* tables = reinterpret_cast<uint16_t*>(set.mask.map<uint8_t*>() + control_bytes_);
        int rows = 0;
        for (size_t k = 0; k < texts.size(); ++k) {
            const auto& text = texts[k];
            for (int t = 0; t < text.length; ++t) {
                segment[text.offset + t] = static_cast<int32_t>(2 * k + 1);
                write_row(x, text.offset + t, ids[text.index][t], t);
                if (!rope_.empty()) write_rope(tables, text.offset + t, t);
            }
            // The spare rows of a text's last core are zero states in their own segment (README.md, Dataflow).
            rows = (text.offset + text.length + kRows - 1) / kRows * kRows;
            for (int r = text.offset + text.length; r < rows; ++r) {
                segment[r] = static_cast<int32_t>(2 * k + 2);
                float* base = row_base(x, r);
                for (int g = 0; g < width_ / 8; ++g) std::fill(base + g * 64, base + g * 64 + 8, 0.0f);
                if (!rope_.empty()) write_rope(tables, r, 0);
            }
        }
        auto* mask = set.mask.map<int32_t*>();
        if (slots_ == 1) {
            std::copy(segment.begin(), segment.begin() + slot_, mask);
        } else {
            // Control elements [first layer or not][slot]: slot, flag, then segment IDs (all slots at width 384, else the slot's own).
            const bool wide = width_ != 384;
            for (int first = 0; first < 2; ++first)
                for (int slot = 0; slot < slots_; ++slot) {
                    auto* element = mask + (first * slots_ + slot) * (kElement / 2 / sizeof(int32_t));
                    element[0] = slot;
                    element[1] = first;
                    const int32_t* from = segment.data() + (wide ? slot * slot_ : 0);
                    std::copy(from, from + (wide ? slot_ : capacity_), element + 16);
                }
            if (wide) {
                // Each K/V place [head][slot][core][2048] carries its 8 keys' segment IDs after the head.
                auto* kv = set.kv.map<uint8_t*>();
                const size_t head = out_ / heads_;
                for (int h = 0; h < heads_; ++h)
                    for (int place = 0; place < slots_ * cores_; ++place)
                        std::memcpy(kv + (size_t(h) * slots_ * cores_ + place) * 2048 + head,
                                    segment.data() + place * kRows, kRows * sizeof(int32_t));
            }
        }
        set.texts = texts;
        set.cores = rows / kRows;
        const auto synced = now_s();
        set.mask.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (slots_ > 1 && width_ != 384) set.kv.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        set.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, set.cores * core_floats_ * sizeof(float), 0);
        set.run.start();
        timing.prepare_s += synced - begin;
        timing.sync_s += now_s() - synced;
        ++timing.dispatches;
    }

    void finish(Set& set, float* vectors, const Inspect& inspect, const std::vector<std::vector<int32_t>>& ids) {
        const auto begin = now_s();
        if (set.run.wait(std::chrono::milliseconds(20000)) != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("fused BERT dispatch failed");
        const auto waited = now_s();
        if (slots_ == 1) {
            for (size_t half = 0; half < 2; ++half)
                set.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, set.cores * out_, half * cores_ * out_);
        } else {
            set.x.sync(XCL_BO_SYNC_BO_FROM_DEVICE, set.cores * core_floats_ * sizeof(float), 0);
        }
        const auto synced = now_s();
        const auto* out = slots_ == 1 ? set.out.map<const float*>() : set.x.map<const float*>();
        std::vector<float> hidden;
        for (const auto& text : set.texts) {
            std::array<double, kMaxWidth> sum{};
            std::array<float, kMaxWidth> state;
            const int rows = cls_ ? 1 : text.length;
            for (int t = 0; t < rows; ++t) {
                read_row(out, text.offset + t, state.data());
                for (int c = 0; c < width_; ++c) sum[c] += state[c];
            }
            if (inspect) {
                hidden.resize(size_t(text.length) * width_);
                for (int t = 0; t < text.length; ++t) read_row(out, text.offset + t, hidden.data() + size_t(t) * width_);
                inspect(text.index, hidden, ids[text.index]);
            }
            double norm = 0;
            for (int c = 0; c < width_; ++c) norm += sum[c] * sum[c];
            norm = std::sqrt(norm);
            if (!(norm > 0) || !std::isfinite(norm)) throw std::runtime_error("fused BERT returned an invalid state");
            float* vector = vectors + text.index * width_;
            for (int c = 0; c < width_; ++c) vector[c] = static_cast<float>(sum[c] / norm);
        }
        timing.npu_s += waited - begin;
        timing.sync_s += synced - waited;
        timing.pooling_s += now_s() - synced;
    }

    // Best-fit decreasing over lengths rounded up to whole cores.
    std::vector<std::vector<Placed>> plan(const std::vector<std::vector<int32_t>>& ids) const {
        const auto span = [&](size_t i) { return (static_cast<int>(ids[i].size()) + kRows - 1) / kRows * kRows; };
        std::vector<size_t> order(ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return span(a) > span(b); });
        std::vector<std::vector<Placed>> slots;
        std::vector<int> used;
        for (const size_t i : order) {
            size_t best = slots.size();
            for (size_t s = 0; s < slots.size(); ++s)
                if (used[s] + span(i) <= capacity_ && (best == slots.size() || used[s] > used[best])) best = s;
            if (best == slots.size()) {
                slots.emplace_back();
                used.push_back(0);
            }
            slots[best].push_back({i, used[best], static_cast<int>(ids[i].size())});
            used[best] += span(i);
        }
        return slots;
    }

public:
    Timing timing;

    Encoder(const std::string& pack, const std::filesystem::path& design, size_t sets = 3) : pack_(pack) {
        if (pack_.has("tokenizer.xlmr_table")) {
            const auto table = pack_.raw("tokenizer.xlmr_table");
            xlmr_ = std::make_unique<npue::XlmrTokenizer>(npue::XlmrTokenizer::from_table_bytes(table.as<char>(), table.bytes));
        } else {
            const auto vocab = pack_.raw("tokenizer.vocab");
            wordpiece_ = std::make_unique<npue::Tokenizer>(npue::Tokenizer::from_vocab_bytes(vocab.as<char>(), vocab.bytes));
        }
        const auto directory = design / "bert_fused";
        std::ifstream file(directory / "design.json");
        if (!file) throw std::runtime_error("no fused BERT design in " + design.string());
        const auto meta = nlohmann::json::parse(file);
        const auto layers = pack_.config_int("num_layers");
        slots_ = meta.value("slots", 1);
        width_ = meta.value("width", 384);
        heads_ = static_cast<int>(pack_.config_int("num_heads"));
        if (width_ != 384) cores_ = 16, slot_ = 128, out_ = size_t(heads_) * 1152;
        capacity_ = slots_ * slot_;
        const size_t pairs = meta.at("elements_per_layer");
        const bool rotary = meta.value("rope", false);
        const std::string gate = meta.contains("gate") && meta.at("gate").is_string() ? meta.at("gate").get<std::string>() : "";
        if (rotary != pack_.has("rope.frequencies") || gate != config_or_empty("ffn_gate") ||
            (rotary && width_ != 768))
            throw std::runtime_error("the embedding pack and the fused BERT design disagree on rotary positions or the FFN gate");
        repo_ = pack_.config_string("source_repo");
        if (pack_.config_string("arch") != "bert_fused_int8" || pack_.config_int("hidden") != width_ ||
            (width_ != 384 && width_ != 768 && width_ != 1024) || heads_ * 64 != (width_ == 384 ? 768 : width_) ||
            (slots_ != 1 && slots_ != 2 && slots_ != 4 && slots_ != 8 && slots_ != 16) ||
            capacity_ > kMaxTokens || meta.at("tokens") != capacity_ || meta.at("layers") != layers)
            throw std::runtime_error("the embedding pack disagrees with the fused BERT design");
        context_ = static_cast<int>((std::min<int64_t>)(capacity_, pack_.config_int("max_seq_len")));
        core_floats_ = slots_ == 1 ? size_t(kRows) * width_ : 2 * out_ / sizeof(float);
        const auto pooling = pack_.config_string("pooling");
        if (pooling != "mean" && pooling != "cls") throw std::runtime_error("unsupported pooling " + pooling);
        cls_ = pooling == "cls";
        const bool q8 = pack_.has("embeddings.word.q8_0");
        const char* word_name = q8 ? "embeddings.word.q8_0" : "embeddings.word";
        const auto& word = pack_.info(word_name);
        const auto word_data = pack_.raw(word_name);
        const int row_bytes = q8 ? (width_ / kQ8Values) * kQ8Bytes : width_ * int(sizeof(float));
        vocab_ = word.logical_shape.at(0);
        // The XLM-R embedding table has spare rows after the tokenizer's pieces.
        const bool vocabulary = wordpiece_ ? static_cast<size_t>(vocab_) == wordpiece_->vocab_size() :
                                             static_cast<size_t>(vocab_) >= xlmr_->vocab_size();
        if (word.logical_shape.size() != 2 || word.logical_shape[1] != (q8 ? row_bytes : width_) ||
            word.dtype != (q8 ? "U8" : "F32") || vocab_ <= 0 || !vocabulary ||
            size_t(vocab_) != word_data.bytes / row_bytes || word_data.bytes % row_bytes != 0 ||
            pack_.raw("embeddings.token_type").bytes != width_ * sizeof(float))
            throw std::runtime_error("the embedding pack has unexpected embedding tables");
        if (q8) word_q8_ = word_data.as<int8_t>();
        else word_ = word_data.as<float>();
        type_ = pack_.raw("embeddings.token_type").as<float>();
        if (rotary) {
            const auto frequencies = pack_.raw("rope.frequencies");
            if (frequencies.bytes != 32 * sizeof(float)) throw std::runtime_error("the embedding pack has unexpected rotary frequencies");
            build_rope(frequencies.as<float>());
        } else {
            const auto& position = pack_.info("embeddings.position");
            if (position.logical_shape.at(1) != width_ || position.logical_shape.at(0) < context_)
                throw std::runtime_error("the embedding pack has an unexpected position table");
            position_ = pack_.raw("embeddings.position").as<float>();
        }
        const auto prompts = config_or_empty("prompts");
        if (!prompts.empty()) {
            const auto table = nlohmann::json::parse(prompts);
            for (const auto& [name, prefix] : table.items()) prompts_[name] = prefix.get<std::string>();
        }

        const auto stream = pack_.raw("fused.weights");
        if (stream.bytes != (1 + layers * pairs) * kElement || stream.bytes != meta.at("weight_bytes"))
            throw std::runtime_error("the fused weight stream has the wrong size");
        hardware_ = xrt::hw_context(device_, device_.register_xclbin(xrt::xclbin((directory / "final.xclbin").string())));
        kernel_ = xrt::kernel(hardware_, "MLIR_AIE");
        const auto words = read_file(directory / "insts.bin");
        if (words.size() % sizeof(uint32_t)) throw std::runtime_error("invalid fused BERT instruction stream");
        instructions_ = xrt::bo(device_, words.size(), xrt::bo::flags::cacheable, kernel_.group_id(1));
        std::memcpy(instructions_.map<void*>(), words.data(), words.size());
        instructions_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        weights_ = xrt::bo(device_, stream.bytes, xrt::bo::flags::host_only, kernel_.group_id(3));
        std::memcpy(weights_.map<void*>(), stream.data, stream.bytes);
        weights_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        control_bytes_ = slots_ == 1 ? kElement : slots_ * kElement;
        for (size_t s = 0; s < sets; ++s) {
            auto& set = sets_.emplace_back();
            set.mask = buffer(control_bytes_ + (rotary ? slots_ * cores_ * kRopeCore : 0), 4);
            set.x = buffer(slots_ * cores_ * core_floats_ * sizeof(float), 5);
            set.kv = buffer(size_t(heads_) * slots_ * 8 * 4096, 6);
            set.run = xrt::run(kernel_);
            set.run.set_arg(0, 3);
            set.run.set_arg(1, instructions_);
            set.run.set_arg(2, static_cast<int>(words.size() / sizeof(uint32_t)));
            set.run.set_arg(3, weights_);
            set.run.set_arg(4, set.mask);
            set.run.set_arg(5, set.x);
            set.run.set_arg(6, set.kv);
            if (slots_ == 1) {
                set.out = buffer(2 * cores_ * out_, 7);
                set.run.set_arg(7, set.out);
            }
        }
    }

    int64_t hidden() const { return width_; }
    int64_t context() const { return context_; }
    const std::string& source_repo() const { return repo_; }
    const npue::File& packed_model() const { return pack_; }

    std::array<int32_t, 4> unigram_special_ids() const {
        if (!xlmr_) throw std::runtime_error("expected an XLM-R tokenizer");
        return {xlmr_->bos_id, xlmr_->eos_id, xlmr_->pad_id, xlmr_->unk_id};
    }

    std::vector<std::string> prompt_names() const {
        std::vector<std::string> names;
        for (const auto& entry : prompts_) names.push_back(entry.first);
        return names;
    }

    const std::string& prefix(const std::string& prompt_name) const {
        static const std::string none;
        if (prompts_.empty()) {
            if (!prompt_name.empty()) throw std::invalid_argument("unsupported prompt_name '" + prompt_name + "'");
            return none;
        }
        const auto it = prompts_.find(prompt_name);
        if (it == prompts_.end())
            throw std::invalid_argument(prompt_name.empty() ? "prompt_name is required" :
                                                              "unsupported prompt_name '" + prompt_name + "'");
        return it->second;
    }

    // Token IDs of each text with its prefix. With fits, a text over the context clears it; without, it throws.
    std::vector<std::vector<int32_t>> tokenize(const std::vector<std::string>& texts, const std::string& prefix,
                                               bool* fits = nullptr) const {
        std::vector<std::vector<int32_t>> ids;
        ids.reserve(texts.size());
        for (size_t i = 0; i < texts.size(); ++i) {
            const auto text = prefix.empty() ? texts[i] : prefix + texts[i];
            std::vector<int32_t> row;
            size_t full = 0;
            if (wordpiece_) {
                auto encoded = wordpiece_->encode(text, context_);
                full = encoded.truncated ? encoded.n_tokens_full : encoded.n_tokens;
                encoded.input_ids.resize(encoded.n_tokens);
                row = std::move(encoded.input_ids);
            } else {
                // The XLM-R tokenizer returns the whole <s> ... </s> sequence; a cut one keeps </s> last.
                row = xlmr_->encode(text);
                full = row.size();
                if (full > static_cast<size_t>(context_)) {
                    row.resize(context_);
                    row.back() = xlmr_->eos_id;
                }
            }
            if (full > static_cast<size_t>(context_)) {
                if (!fits) throw npue::InputTooLong(i, full, context_);
                *fits = false;
            }
            ids.push_back(std::move(row));
        }
        return ids;
    }

    // Unit vectors [ids.size()][hidden()] of token sequences of 1 to context() valid IDs each.
    std::vector<float> embed(const std::vector<std::vector<int32_t>>& ids, int64_t* tokens = nullptr,
                             const Inspect& inspect = {}) {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i].size() > static_cast<size_t>(context_)) throw npue::InputTooLong(i, ids[i].size(), context_);
            if (ids[i].empty() || std::any_of(ids[i].begin(), ids[i].end(),
                                              [this](int32_t id) { return id < 0 || id >= vocab_; }))
                throw std::invalid_argument("input " + std::to_string(i) + " must contain valid model token IDs");
            if (tokens) *tokens += static_cast<int64_t>(ids[i].size());
        }
        timing = {};
        std::vector<float> vectors(ids.size() * width_);
        std::deque<Set*> running;
        size_t next = 0;
        for (const auto& slot : plan(ids)) {
            if (running.size() == sets_.size()) {
                finish(*running.front(), vectors.data(), inspect, ids);
                running.pop_front();
            }
            auto& set = sets_[next++ % sets_.size()];
            start(set, slot, ids);
            running.push_back(&set);
        }
        for (auto* set : running) finish(*set, vectors.data(), inspect, ids);
        return vectors;
    }
};

}  // namespace npue::fused
