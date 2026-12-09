#pragma once

#include "open_qwen36/gguf_file.hpp"
#include "open_qwen36/pools.hpp"
#include "stream_patch.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace open_qwen36::shared_dense {

namespace block = pools::inkling2_block;
inline constexpr size_t columns = block::array_cols, workers = 4, tile = block::tile_n;
inline constexpr size_t activations = block::decode_tile_m, outputs_per_band = columns * workers * tile;

struct Shape {
    size_t inputs, bands;
    // Columns the stream reads and drains (its count of weight transfers). A stream that leaves columns out has
    // its output tiles packed a column at a time, so the tiles it does not compute are whole columns; the
    // buffers keep the layout of all `columns`.
    size_t used = columns;
    // Bands of the last column when it computes fewer (shared_decode.py last_bands; 0: all of them): its tiles in
    // the bands from there hold no output.
    size_t last_bands = 0;
    // Every column reads one copy of the activations at offset 0 (shared_decode.py one_input): read from the
    // stream by check_stream, and the host packs and syncs one copy.
    bool one_input = false;
    // The last `iq4_columns` columns read IQ4_NL records (shared_decode.py iq4_columns): the parts marked iq4 are
    // requantized and placed there, the other parts on the first columns, and the weight buffer holds the Q8_0
    // columns' stripes and then the IQ4_NL columns', which are half as long.
    size_t iq4_columns = 0;
    size_t outputs() const { return outputs_per_band * bands; }
    size_t capacity() const {
        return used * workers * tile * bands - (last_bands ? workers * tile * (bands - last_bands) : 0);
    }
    // Rows that the parts of one format can hold.
    size_t capacity(bool iq4) const {
        if (!iq4_columns) return iq4 ? 0 : capacity();
        if (!iq4) return (columns - iq4_columns) * workers * tile * bands;
        return iq4_columns * workers * tile * bands - (last_bands ? workers * tile * (bands - last_bands) : 0);
    }
    size_t column_bytes(bool iq4) const {
        return (iq4 ? block::weight_bytes(true, outputs(), inputs) : block::weight_bytes(false, outputs(), inputs, true)) /
               columns;
    }
    size_t column_base(size_t col) const {
        const size_t q8 = columns - iq4_columns;
        return col <= q8 ? col * column_bytes(false) : q8 * column_bytes(false) + (col - q8) * column_bytes(true);
    }
    size_t weight_bytes() const { return column_base(columns); }
    size_t input_bytes() const { return (one_input ? 1 : columns) * block::input_bytes(activations, inputs); }
    size_t output_bytes() const { return activations * outputs() * sizeof(float); }
    // The part of the output buffer that the stream drains.
    size_t drained_floats() const { return activations * capacity(); }

    struct Place { size_t col, worker, band; };
    // Where output tile `group` is computed; with IQ4_NL columns, tile `group` of the parts of that format.
    Place place(size_t group, bool iq4 = false) const {
        if (iq4_columns) {
            // Band-major over the format's columns; the last column's tiles of bands last_bands.. are left out.
            const size_t first = iq4 ? columns - iq4_columns : 0, count = iq4 ? iq4_columns : columns - iq4_columns;
            size_t at = group;
            const size_t full = last_bands * count * workers;
            if (iq4 && last_bands && group >= full) {
                const size_t d = group - full;
                at = full + d / (count - 1) * count + d % (count - 1);
            }
            return {first + at % count, at / count % workers, at / (count * workers)};
        }
        if (used == columns && last_bands) {
            // Band-major as below, with the last column's tiles of bands last_bands.. left out.
            const size_t full = last_bands * columns * workers;
            if (group >= full) {
                const size_t d = group - full;
                const size_t at = full + d / (columns - 1) * columns + d % (columns - 1);
                return {at % columns, at / columns % workers, at / (columns * workers)};
            }
        }
        if (used == columns) return {group % columns, group / columns % workers, group / (columns * workers)};
        return {group / (workers * bands), group / bands % workers, group % bands};
    }
};

struct Part {
    const char* tensor;
    size_t outputs, input_row;
    float* destination = nullptr;
    // On a stream with IQ4_NL columns: this part's rows go there (Shape::iq4_columns).
    bool iq4 = false;
};

inline constexpr Shape fused{2304, 3};
inline constexpr Shape output{3072, 1};

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("shared dense Inkling 2: " + message);
}

// True when every activation transfer of the stream starts at offset 0 (Shape::one_input).
inline bool one_input_stream(const std::vector<uint32_t>& words) {
    size_t transfers = 0, at_zero = 0;
    for (size_t at = 4; at < words.size(); at += stream_patch::op_len(words[at]))
        if (words[at] == 0x81 && at + 11 < words.size() && words[at + 8] == 1) {
            ++transfers;
            at_zero += words[at + 10] == 0;
        }
    return transfers > 1 && at_zero == transfers;
}

// Returns the number of columns the stream reads: `columns`, or fewer for a stream built to leave columns out.
// `last_bands` of `bands`: the last column's transfers are that share of the others' (Shape::last_bands).
// `one_input`: the activation transfers all read the one copy at offset 0.
inline size_t check_stream(const std::vector<uint32_t>& words, const std::array<size_t, 3>& spans,
                           size_t last_bands = 0, size_t bands = 1, bool one_input = false) {
    std::array<size_t, 3> covered{};
    size_t weight_transfers = 0;
    size_t bd = 0;
    for (size_t at = 4; at < words.size();) {
        const size_t op_size = stream_patch::op_len(words[at]);
        if (op_size > words.size() - at) fail("truncated instruction stream");
        if (words[at] == 1) {
            if (op_size < 5) fail("truncated DMA descriptor");
            bd = at;
        }
        if (words[at] == 0x81) {
            if (op_size < 12 || !bd || words[bd + 2] + 4 != words[at + 6])
                fail("missing matching DMA descriptor");
            const size_t arg = words[at + 8], offset = words[at + 10];
            const size_t size = static_cast<size_t>(words[bd + 4]) * sizeof(uint32_t);
            // The activations repeat for every band within one transfer, so only the weights and the sums shrink.
            if (one_input && arg == 1) {
                if (offset || size != spans[1] || words[at + 11]) fail("DMA span differs from the shared stream geometry");
                covered[1] += size;
                at += op_size;
                continue;
            }
            const bool last = last_bands && arg != 1 && arg < spans.size() &&
                              offset == spans[arg] / columns * (columns - 1);
            const size_t expected = arg < spans.size() ? (last ? spans[arg] / columns / bands * last_bands
                                                               : spans[arg] / columns) : 0;
            if (arg >= spans.size() || spans[arg] % columns || words[at + 11] ||
                offset != covered[arg] || size != expected || size > spans[arg] - covered[arg])
                fail("DMA span differs from the shared stream geometry");
            // A short last column still accounts for its whole slot, so the coverage check below holds.
            covered[arg] += last ? spans[arg] / columns : size;
            if (arg == 0) ++weight_transfers;
        }
        at += op_size;
    }
    if (!weight_transfers || weight_transfers > columns) fail("incomplete shared stream DMA coverage");
    for (size_t arg = 0; arg < spans.size(); ++arg)
        if (covered[arg] != (one_input && arg == 1 ? spans[1] * weight_transfers : spans[arg] / columns * weight_transfers))
            fail("incomplete shared stream DMA coverage");
    return weight_transfers;
}

// A stream with IQ4_NL columns (Shape::iq4_columns): every column's weights at its own base with its format's
// length, one copy of the activations, and the sums as the Q8_0 stream drains them.
inline void check_mixed_stream(const std::vector<uint32_t>& words, const Shape& shape) {
    const size_t sums = shape.output_bytes() / columns;
    std::array<size_t, 3> seen{};
    size_t bd = 0;
    for (size_t at = 4; at < words.size();) {
        const size_t op_size = stream_patch::op_len(words[at]);
        if (op_size > words.size() - at) fail("truncated instruction stream");
        if (words[at] == 1) bd = at;
        if (words[at] == 0x81) {
            if (op_size < 12 || !bd || words[bd + 2] + 4 != words[at + 6] || words[at + 11])
                fail("missing matching DMA descriptor");
            const size_t arg = words[at + 8], offset = words[at + 10];
            const size_t size = static_cast<size_t>(words[bd + 4]) * sizeof(uint32_t);
            if (arg >= seen.size() || seen[arg] >= columns) fail("DMA span differs from the mixed stream geometry");
            const size_t col = seen[arg]++;
            // The last column computes last_bands of the bands.
            const size_t share = col + 1 == columns && shape.last_bands ? shape.last_bands : shape.bands;
            const bool valid =
                arg == 0 ? offset == shape.column_base(col) &&
                               size == shape.column_bytes(col >= columns - shape.iq4_columns) / shape.bands * share
                : arg == 1 ? offset == 0 && size == shape.input_bytes()
                           : offset == col * sums && size == sums / shape.bands * share;
            if (!valid) fail("DMA span differs from the mixed stream geometry");
        }
        at += op_size;
    }
    if (seen != std::array<size_t, 3>{columns, columns, columns} || !shape.one_input || !shape.iq4_columns ||
        shape.iq4_columns >= columns)
        fail("incomplete mixed stream DMA coverage");
}

// `requant`: Q8_0 blocks of a row to IQ4_NL blocks, for the parts of a stream's IQ4_NL columns.
using Requant = void (*)(const uint8_t* q8, size_t blocks, uint8_t* iq4);

inline void pack_dense(const GgufFile& file, size_t layer, Shape shape, std::initializer_list<Part> parts,
                       uint8_t* destination, Requant requant = nullptr) {
    const size_t row_bytes = block::weight_bytes(false, 1, shape.inputs);
    const size_t row_iq4 = block::weight_bytes(true, 1, shape.inputs), blocks = shape.inputs / block::tile_k;
    std::vector<uint8_t> reordered(shape.outputs() * row_bytes);
    std::vector<uint8_t> reordered_iq4(shape.iq4_columns ? shape.outputs() * row_iq4 : 0);
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::array<size_t, 2> rows{};
    for (const auto& part : parts) {
        const std::string name = prefix + part.tensor + ".weight";
        size_t source_bytes = 0;
        const auto* source = file.raw(name, &source_bytes);
        const auto& weight = file.tensor(name);
        const bool iq4 = shape.iq4_columns && part.iq4;
        size_t& at = rows[iq4];
        if (weight.type != GgufFile::Type::Q8_0 ||
            weight.dims != std::vector<uint64_t>{shape.inputs, part.outputs} ||
            source_bytes != part.outputs * row_bytes || part.outputs > shape.capacity(iq4) - at ||
            (iq4 && !requant))
            fail("unexpected dense tensor " + name);

        // Place each output tile in worker-major order before using the existing GGUF packer.
        const long long count = static_cast<long long>(part.outputs);
#pragma omp parallel for schedule(static) if (iq4)
        for (long long r = 0; r < count; ++r) {
            const size_t row = static_cast<size_t>(r), output_row = at + row, group = output_row / tile;
            const auto [col, worker, band] = shape.place(group, iq4);
            const size_t target_tile = (worker * shape.bands + band) * columns + col;
            const size_t target_row = target_tile * tile + output_row % tile;
            if (iq4) requant(source + row * row_bytes, blocks, reordered_iq4.data() + target_row * row_iq4);
            else std::memcpy(reordered.data() + target_row * row_bytes, source + row * row_bytes, row_bytes);
        }
        at += part.outputs;
    }
    if (!shape.iq4_columns) {
        block::pack_weights(reordered.data(), false, shape.outputs(), shape.inputs, destination, true);
        return;
    }
    // Each format's packer lays out all the columns; the stream reads a column's stripes from its own base.
    std::vector<uint8_t> packed(columns * std::max(shape.column_bytes(false), shape.column_bytes(true)));
    block::pack_weights(reordered.data(), false, shape.outputs(), shape.inputs, packed.data(), true);
    const size_t q8 = columns - shape.iq4_columns;
    std::memcpy(destination, packed.data(), q8 * shape.column_bytes(false));
    block::pack_weights(reordered_iq4.data(), true, shape.outputs(), shape.inputs, packed.data());
    std::memcpy(destination + shape.column_base(q8), packed.data() + q8 * shape.column_bytes(true),
                shape.iq4_columns * shape.column_bytes(true));
}

inline void pack_inputs(Shape shape, const std::array<const float*, 3>& inputs,
                        std::vector<float>& scratch, uint8_t* destination) {
    const bool shared = inputs[0] == inputs[1] && inputs[0] == inputs[2];
    const float* values = inputs[0];
    const size_t rows = shared ? 1 : inputs.size();
    if (!shared) {
        scratch.resize(rows * shape.inputs);
        for (size_t row = 0; row < rows; ++row)
            std::copy_n(inputs[row], shape.inputs, scratch.data() + row * shape.inputs);
        values = scratch.data();
    }
    block::pack_input(values, rows, activations, shape.inputs, destination, true);
    if (shape.one_input) return;
    const size_t bytes = shape.input_bytes() / columns;
    for (size_t col = 1; col < columns; ++col) std::memcpy(destination + col * bytes, destination, bytes);
}

// Several tokens of one shared input, one activation row each (at most `activations`).
inline void pack_token_rows(Shape shape, const float* values, size_t tokens, uint8_t* destination) {
    if (!tokens || tokens > activations) fail("bad singleton token row count");
    block::pack_input(values, tokens, activations, shape.inputs, destination, true);
    if (shape.one_input) return;
    const size_t bytes = shape.input_bytes() / columns;
    for (size_t col = 1; col < columns; ++col) std::memcpy(destination + col * bytes, destination, bytes);
}

// The outputs of activation row `token` into each part's row `token` (parts hold token-major rows).
inline void unpack_token_row(Shape shape, const float* source, size_t token, std::initializer_list<Part> parts) {
    constexpr size_t lanes = 8, frame = activations * tile;
    std::array<size_t, 2> rows{};
    for (const auto& part : parts) {
        const bool iq4 = shape.iq4_columns && part.iq4;
        size_t& at = rows[iq4];
        if (part.outputs % lanes || part.outputs > shape.capacity(iq4) - at || token >= activations)
            fail("bad dense output part");
        float* destination = part.destination + token * part.outputs;
        for (size_t row = 0; row < part.outputs; row += lanes) {
            const size_t output_row = at + row, group = output_row / tile;
            const auto [col, worker, band] = shape.place(group, iq4);
            const size_t wire_frame = (col * shape.bands + band) * workers + worker;
            const size_t offset = wire_frame * frame + (output_row % tile / lanes * activations + token) * lanes;
            std::copy_n(source + offset, lanes, destination + row);
        }
        at += part.outputs;
    }
}

inline void unpack_parts(Shape shape, const float* source, bool separate, std::initializer_list<Part> parts) {
    constexpr size_t lanes = 8, frame = activations * tile;
    std::array<size_t, 2> rows{};
    for (const auto& part : parts) {
        const bool iq4 = shape.iq4_columns && part.iq4;
        size_t& at = rows[iq4];
        if (part.outputs % lanes || part.outputs > shape.capacity(iq4) - at || part.input_row >= activations)
            fail("bad dense output part");
        const size_t activation = separate ? part.input_row : 0;
        for (size_t row = 0; row < part.outputs; row += lanes) {
            const size_t output_row = at + row, group = output_row / tile;
            const auto [col, worker, band] = shape.place(group, iq4);
            const size_t wire_frame = (col * shape.bands + band) * workers + worker;
            const size_t offset = wire_frame * frame + (output_row % tile / lanes * activations + activation) * lanes;
            std::copy_n(source + offset, lanes, part.destination + row);
        }
        at += part.outputs;
    }
}
} // namespace open_qwen36::shared_dense
