// stream_patch: rewrite words of a compiled mlir-aie instruction stream so one
// program per layer type serves every layer and every token.
//
// An instruction stream is a sequence of ops. The ones that matter here are
// op 1 (a BD blockwrite: 8 registers from +4) and op 0x81 (a DDR patch:
// register at +6, host buffer arg index at +8, byte offset into that buffer
// at +10). Every weight fill and every cache transfer is one 0x81, so
// re-pointing a DMA is one word plus an instruction-BO sync.
//
// The pool geometry the tables are decoded against (where the routed experts'
// stripes and down slices lie, the KV row and position-record sizes) is a
// parameter: the engine passes the manifest's (open_kernels/recipes ->
// manifest.json `layout.moe`), the .cfg harness the defaults, which are the
// Qwen3.6-27B's (open_kernels/recipes/qwen36moe.py for the 27B spec).
//
// Shared by open_kernels/harness/run_kernel.cpp (the .cfg driver) and
// src/open_qwen36 (the engine). Header-only, no XRT dependency: callers own
// the instruction BO and pass its mapped words. Ported from phlegm's
// npu-engine/src/decode.rs (moe2_patch_table / attn_patch_table).
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace stream_patch {

/// Layer-pool geometry of the MoE block: routed experts' up/gate as
/// interleaved stripes from 0 (2 * up_bytes per expert), down slices from
/// pool_down (up_bytes each), then the shared expert's up/gate/down.
struct MoeGeometry {
    uint64_t stripe = 163840;        ///< one 128-row up (or gate) stripe
    uint64_t up_bytes = 655360;      ///< one expert's up (= gate = down)
    uint64_t down_core = 81920;      ///< down rows one core streams
    uint64_t pool_down = 335544320;
    uint64_t share_up = 503316480;
    uint64_t share_gate = 503971840;
    uint64_t share_down = 504627200;
    unsigned experts = 256;
    unsigned topk = 8;               ///< routed slots (the placeholder experts 0..topk-1)
    uint64_t expert_stripes() const { return 2 * up_bytes; }     ///< one expert's up + gate stripes
    uint64_t expert_bytes() const { return 3 * up_bytes; }       ///< moe_table's host-concatenated [up | gate | down]
};

/// The KV cache row [K_t | V_t] and the position record (pos, nf, RoPE
/// cos/sin). The cache capacity is not a kernel property: the window length,
/// the new row's offset and the record's offset are all runtime-patched
/// words, so it is whatever the KV and ptab buffers were sized to.
struct AttnGeometry {
    uint64_t kv_row = 2048;
    uint64_t ptab_row = 1024;
    uint64_t window = 0;             ///< rows of a sliding window (0 = every cached row); Gemma's local layers
    /// Cached rows the kernel takes per call when it walks the WINDOW in whole blocks and the new
    /// position's row in a block of its own (attn.h ATTN_BLOCK_WIN, the merged dense layer image).
    /// 1 = every other kernel: the row count is the window's own.
    uint64_t rb_win = 1;
    /// Cached rows the kernel takes per call (attn.h ATTN_RB) when it walks them in whole
    /// blocks AND takes the new position's row as the last block's final slot (attn.h
    /// ATTN_BLOCK_ONLY). 1 = every other kernel: the row count is the window's own.
    uint64_t rb = 1;
    uint64_t kvslice = 0;            ///< rows a per-core window element holds (OPEN-ATTN-KVSLICE); 0 = one window fill
    /// The 8-bit global cache (designs/attn/kvbfp.py): kv_row-byte records kept as 8-row blocks, a record's 8-byte
    /// pieces 64 bytes apart in its block; the window runs through the block holding `pos` (the kernel masks past it).
    uint64_t kvbfp = 0;
};

/// The cached rows position `pos` attends to: [start, pos), streamed as nf rows (>= 1: position 0
/// streams one dummy row the core masks). Mirrors recipes/pack.py window_rows.
inline void attn_window(uint64_t pos, uint64_t window, uint64_t* start, uint64_t* nf) {
    uint64_t s = (window && pos + 1 > window) ? pos + 1 - window : 0;
    *start = s;
    uint64_t valid = pos - s;
    *nf = valid ? valid : 1;
}

/// Word length of the instruction-stream op starting with word `w`.
inline size_t op_len(uint32_t w) {
    switch (w) {
        case 0: return 6;
        case 1: return 12;
        case 3: return 7;
        case 0x80: return 4;
        case 0x81: return 12;
        default: return 1;
    }
}

/// For the eight-column BERT attention design, locate one WRITE32 key-length
/// register per compute tile. The compiled marker identifies the value word.
inline std::vector<size_t> bert_length_table(const std::vector<uint32_t>& words, uint32_t marker) {
    if (words.size() < 4 || words[3] != words.size() * sizeof(uint32_t))
        throw std::runtime_error("bertlength: invalid transaction size");

    std::vector<size_t> patches(32);
    size_t offset = 4;
    for (uint32_t operation = 0; operation < words[2]; ++operation) {
        if (offset >= words.size())
            throw std::runtime_error("bertlength: truncated transaction");
        const auto opcode = words[offset];
        const auto count = op_len(opcode);
        if (count == 1 || count > words.size() - offset)
            throw std::runtime_error("bertlength: unsupported or truncated operation");
        if (opcode == 0 && words[offset + 4] == marker) {
            const auto address = words[offset + 2];
            const auto col = address >> 25;
            const auto row = (address >> 20) & 31;
            if (col >= 8 || row < 2 || row > 5 || words[offset + 3] != 0 ||
                    words[offset + 5] != count * sizeof(uint32_t))
                throw std::runtime_error("bertlength: invalid compute-tile register write");
            auto& patch = patches[4 * col + row - 2];
            if (patch)
                throw std::runtime_error("bertlength: duplicate compute-tile register write");
            patch = offset + 4;
        }
        offset += count;
    }
    if (offset != words.size() || std::find(patches.begin(), patches.end(), 0) != patches.end())
        throw std::runtime_error("bertlength: expected one register write per compute tile");
    return patches;
}

/// One patchable weight fill: the word to rewrite, which routed slot it stands
/// for (bit 8 set = the down slice rather than a gate/up stripe) plus, for
/// `moeroute`, the fill's kind and position inside its stripe.
struct MoePatch {
    size_t word;
    size_t slot;
    uint64_t core = 0;
    uint8_t kind = 0;
    uint64_t intra = 0;
};

/// An `attnpos` patch: the word, and which of the four per-token quantities it
/// carries (0 = the KV window fill's BD length, 1 = the new row's drain offset,
/// 2 = the position record's fill offset, 3 = the KV window fill's offset -- the
/// window's first row, 0 unless the layer has a sliding window) with the offset
/// word's flag bits.
struct AttnPatch {
    size_t word;
    uint8_t kind;
    uint32_t flags;
    uint64_t base = 0;        ///< kind 3 with kvslice: the fill's compiled offset inside a row
    uint64_t row_words = 0;   ///< kind 0 with kvslice: words the fill moves per row
    uint32_t row = 0;         ///< a stream that walks several query rows one after another: the row this patch is for
};

/// `moeroute`'s table: the moe_experts design's weight fills, built against a
/// host-concatenated `[up | gate | down]` per expert slot, so each fill's
/// static offset names its (slot, core, kind) and its position inside that
/// stripe. 144 fills (4 cores x 3) or 216 (the balanced 8-core split).
inline std::vector<MoePatch> moe_table(const std::vector<uint32_t>& w, const std::string& kn,
                                       const MoeGeometry& g = MoeGeometry{}) {
    std::vector<MoePatch> t;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] != 0x81 || i + 11 >= w.size() || w[i + 8] != 0) continue;
        uint64_t off = w[i + 10];
        uint64_t rem = off % g.expert_bytes();
        MoePatch p{i + 10, static_cast<size_t>(off / g.expert_bytes())};
        if (rem < g.up_bytes) {
            p.kind = 0; p.core = rem / g.stripe; p.intra = rem % g.stripe;
        } else if (rem < 2 * g.up_bytes) {
            p.kind = 1; p.core = (rem - g.up_bytes) / g.stripe; p.intra = (rem - g.up_bytes) % g.stripe;
        } else {
            p.kind = 2; p.core = (rem - 2 * g.up_bytes) / g.down_core;
            p.intra = (rem - 2 * g.up_bytes) % g.down_core;
        }
        t.push_back(p);
    }
    if (t.size() != 144 && t.size() != 216)
        throw std::runtime_error("moeroute: " + kn + " has " + std::to_string(t.size()) +
                                 " weight fills, expected 144 or 216");
    return t;
}

/// `moeroute2`'s table: for designs whose fills already read the layer pool
/// (layer_x), routed slot j is compiled as expert j, so every DDR patch on
/// arg 0 landing in expert 0..topk-1's stripe set or down slice is a
/// placeholder; the shared expert, qkv, o, ... are real offsets and are left alone.
inline std::vector<MoePatch> moe2_table(const std::vector<uint32_t>& w, const std::string& kn,
                                        const MoeGeometry& g = MoeGeometry{}) {
    std::vector<MoePatch> t;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] != 0x81 || i + 11 >= w.size() || w[i + 8] != 0) continue;
        uint64_t off = w[i + 10];
        if (off < g.pool_down) {
            uint64_t e = off / g.expert_stripes();
            if (e < g.topk) t.push_back({i + 10, static_cast<size_t>(e), 0, 0, off % g.expert_stripes()});
        } else if (off < g.share_up) {
            uint64_t e = (off - g.pool_down) / g.up_bytes;
            if (e < g.topk)
                t.push_back({i + 10, static_cast<size_t>(e) | 0x100, 0, 0, (off - g.pool_down) % g.up_bytes});
        }
    }
    if (t.empty()) throw std::runtime_error("moeroute2: " + kn + " has no routed-expert fills");
    return t;
}

/// `attnpos`'s table for an `ax0` stream (built for the placeholder position
/// 1): the KV window fill is the patch on arg 3 at offset 0 — its length lives
/// in the BD blockwrite just before it, not in the patch — the new row's drain
/// is arg 3 at one row, the position record is arg 5.
inline std::vector<AttnPatch> attn_table(const std::vector<uint32_t>& w, const std::string& kn,
                                         const AttnGeometry& g = AttnGeometry{}) {
    std::vector<AttnPatch> t;
    size_t bd_write = 0;
    bool have_bd = false;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] == 1) { bd_write = i; have_bd = true; }
        if (w[i] != 0x81 || i + 11 >= w.size()) continue;
        // The firmware translates only the first 5 buffer args into the AIE
        // address space; patches on args 5+ carry that translation folded
        // into the offset word as +0x80000000 (mlir-aie kDDRAIEAddrOffset).
        // Keep the bit, rewrite the low 31.
        uint32_t reg = w[i + 6], arg = w[i + 8];
        uint64_t off = w[i + 10] & 0x7fffffffu;
        uint32_t flags = w[i + 10] & 0x80000000u;
        if (arg == 3 && (off == 0 || (g.kvslice && off < g.kv_row))) {
            if (!have_bd || bd_write + 2 >= w.size() || w[bd_write + 2] + 4 != reg)
                throw std::runtime_error("attnpos: " + kn + ": no BD write before the KV window fill");
            const uint64_t len = w[bd_write + 4];
            if (g.kvslice && (len % g.kvslice || !len))
                throw std::runtime_error("attnpos: " + kn + ": a window fill of " + std::to_string(len) +
                                         " words is not " + std::to_string(g.kvslice) + " whole rows");
            t.push_back({bd_write + 4, 0, 0, 0, g.kvslice ? len / g.kvslice : 0});
            t.push_back({i + 10, 3, flags, off});
        } else if (arg == 3 && off >= g.kv_row && off % g.kv_row == 0) {
            // a stream of several query rows compiles row r's drain at placeholder row r + 1
            AttnPatch p{i + 10, 1, flags};
            p.row = static_cast<uint32_t>(off / g.kv_row - 1);
            t.push_back(p);
        } else if (arg == 3) {
            throw std::runtime_error("attnpos: " + kn + ": unexpected kv transfer at offset " + std::to_string(off));
        } else if (arg == 5) {
            AttnPatch p{i + 10, 2, flags};
            p.row = (g.ptab_row && off >= g.ptab_row) ? static_cast<uint32_t>(off / g.ptab_row - 1) : 0;
            t.push_back(p);
        }
    }
    // query rows walked one after another: one drain and one record fill each, and the window fills of row r come
    // after those of row r - 1 in the stream
    uint32_t rows = 1;
    for (const auto& p : t)
        if (p.kind == 1 || p.kind == 2) rows = std::max(rows, p.row + 1);
    if (rows > 1) {
        size_t n0 = 0;
        for (const auto& p : t) n0 += (p.kind == 0);
        if (!n0 || n0 % rows)
            throw std::runtime_error("attnpos: " + kn + ": " + std::to_string(n0) + " window fills over " +
                                     std::to_string(rows) + " query rows");
        const size_t per_row = n0 / rows;
        size_t k = 0;
        for (size_t j = 0; j < t.size(); ++j)
            if (t[j].kind == 0) {
                t[j].row = t[j + 1].row = static_cast<uint32_t>(k++ / per_row);   // the offset patch follows its length
            }
    }
    for (uint8_t kind = 0; kind < 4; ++kind) {
        size_t n = 0;
        for (const auto& p : t) n += (p.kind == kind);
        // with kvslice each attention core has its own window fill: one length and one offset patch apiece
        const size_t want = rows;
        if (g.kvbfp && kind == 1 && n == 0) continue;     // a KV-shared kvbfp layer reads its row inside the window
        if (g.kvslice && (kind == 0 || kind == 3) ? n == 0 : n != want)
            throw std::runtime_error("attnpos: " + kn + ": " + std::to_string(n) + " patches of kind " +
                                     std::to_string(kind) + ", expected " + (g.kvslice && (kind == 0 || kind == 3) ? "1 or more" : std::to_string(want)) +
                                     " (window length, row drain, record fill, window offset)");
    }
    return t;
}

/// nf padded to whole elements: the kernel takes the last one's real rows singly and never reads the rest
inline uint64_t attn_kvslice_rows(uint64_t nf, uint64_t kvslice) { return kvslice * ((nf + kvslice - 1) / kvslice); }

/// Bytes this instruction stream moves between DDR and the array, per host
/// buffer argument.
///
/// Every DDR transfer is a BD blockwrite (op 1: eight registers from +4, the
/// FIRST of them the transfer length in WORDS) followed by the DDR patch
/// (op 0x81) that points it at a buffer argument -- `attn_table` above relies
/// on exactly that pairing to find the KV window fill's length, and
/// `attn_apply` writes `nf * kv_row / 4` into it. Summing the pairs is a
/// dispatch's own DMA traffic, which is what a GB/s reading needs.
///
/// Read it AFTER patching (`iw()`, not `words`): a runtime-sized transfer --
/// the KV window is the one that matters -- then counts what this position
/// actually streams, not what the stream was compiled for.
///
/// A patch this cannot pair with a blockwrite is skipped rather than guessed
/// at, so the total is a floor. Validate a design's number against something
/// independently known (the q8 lm head's vocab x K, a projection's pack-op
/// chunk count) before quoting a rate off it.
inline std::map<uint32_t, uint64_t> ddr_bytes(const uint32_t* w, size_t n) {
    std::map<uint32_t, uint64_t> per_arg;
    size_t bd_write = 0;
    bool have_bd = false;
    for (size_t i = 4; i < n; i += op_len(w[i])) {
        if (w[i] == 1) { bd_write = i; have_bd = true; continue; }
        if (w[i] != 0x81 || i + 11 >= n) continue;
        if (!have_bd || bd_write + 4 >= n || w[bd_write + 2] + 4 != w[i + 6]) continue;
        per_arg[w[i + 8]] += static_cast<uint64_t>(w[bd_write + 4]) * 4;
    }
    return per_arg;
}

/// The same, totalled over every buffer argument.
inline uint64_t ddr_bytes_total(const uint32_t* w, size_t n) {
    uint64_t t = 0;
    for (const auto& kv : ddr_bytes(w, n)) t += kv.second;
    return t;
}

/// Point a `moeroute` table's fills at experts idx[0..topk-1] (slot topk = the shared expert).
inline void moe_apply(uint32_t* iw, const std::vector<MoePatch>& table, const uint32_t* idx,
                      const MoeGeometry& g = MoeGeometry{}) {
    for (const auto& p : table) {
        uint64_t base;
        if (p.slot < g.topk) {
            uint64_t e = idx[p.slot];
            base = p.kind == 0   ? (e * g.expert_stripes() + 2 * p.core * g.stripe)
                   : p.kind == 1 ? (e * g.expert_stripes() + (2 * p.core + 1) * g.stripe)
                                 : g.pool_down + e * g.up_bytes + p.core * g.down_core;
        } else {
            base = p.kind == 0   ? g.share_up + p.core * g.stripe
                   : p.kind == 1 ? g.share_gate + p.core * g.stripe
                                 : g.share_down + p.core * g.down_core;
        }
        iw[p.word] = static_cast<uint32_t>(base + p.intra);
    }
}

/// Point a `moeroute2` table's fills at experts idx[0..topk-1].
inline void moe2_apply(uint32_t* iw, const std::vector<MoePatch>& table, const uint32_t* idx,
                       const MoeGeometry& g = MoeGeometry{}) {
    for (const auto& p : table) {
        uint64_t e = idx[p.slot & 0xff];
        iw[p.word] = static_cast<uint32_t>((p.slot & 0x100) == 0 ? e * g.expert_stripes() + p.intra
                                                                  : g.pool_down + e * g.up_bytes + p.intra);
    }
}

/// Set the cache position: the window fill reads rows [start, start + nf) (attn_window: every
/// cached row, or the sliding window's), the new row lands at row pos, the RoPE record is ptab
/// row pos (whose [valid | nf] counts match the same window).
inline void attn_walk_rows(uint64_t pos, const AttnGeometry& g, uint64_t* start_out, uint64_t* nf_out) {
    uint64_t start, nf;
    attn_window(pos, g.window, &start, &nf);
    if (g.rb_win > 1) {
        // The window as whole blocks (attn.h ATTN_BLOCK_WIN): ceil(valid / rb) of them, and one
        // all-padding block when there is nothing cached (a fill cannot be empty). The rows past
        // `pos` are padding the kernel masks; the highest is pos + rb - 2 at most, so the KV
        // buffer carries rb rows of slack above the context capacity (Core::load_weights).
        const uint64_t valid = pos - start;
        const uint64_t nb = (valid + g.rb_win - 1) / g.rb_win;
        nf = g.rb_win * (nb ? nb : 1);
    }
    if (g.kvbfp) {
        // whole 8-row blocks through the one holding pos: this position's row is the last block's slot pos % 8
        nf = 8 * ((pos - start) / 8 + 1);
    }
    if (g.rb > 1) {
        // The blocked walk (attn.h ATTN_BLOCK_ONLY) covers the `valid` cached rows AND the
        // new position's row in ceil((valid + 1) / rb) blocks, the last of which takes the
        // new row from core scratch as its final slot. So the stream carries one row less
        // than those blocks hold: rb * (valid / rb + 1) - 1. The extra rows over `valid`
        // sit at or past `pos` and the kernel masks them.
        //
        // The highest row this reads is pos + rb - 2 - (valid % rb), so at rb 2 it is
        // exactly `pos` -- inside the cache, and the row this very dispatch writes. At
        // rb > 2 it can be pos + rb - 2, which needs rb - 2 rows of slack above the
        // context capacity in the KV buffer.
        const uint64_t valid = pos - start;
        nf = g.rb * (valid / g.rb + 1) - 1;
    }
    *start_out = start;
    *nf_out = nf;
}

inline void attn_apply(uint32_t* iw, const std::vector<AttnPatch>& table, uint64_t pos,
                       const AttnGeometry& g = AttnGeometry{}) {
    for (const auto& p : table) {
        const uint64_t ps = pos + p.row;    // a stream of several query rows: row r is position pos + r
        uint64_t start, nf;
        attn_walk_rows(ps, g, &start, &nf);
        uint64_t v = p.kind == 0   ? (g.kvslice ? attn_kvslice_rows(nf, g.kvslice) * p.row_words
                                                : nf * g.kv_row / 4)  // a BD length is in words
                     : p.kind == 1 ? (g.kvbfp ? ps / 8 * 8 * g.kv_row + ps % 8 * 8 : ps * g.kv_row)
                     : p.kind == 2 ? ps * g.ptab_row
                                   : p.base + start * g.kv_row;
        iw[p.word] = static_cast<uint32_t>(v) | p.flags;
    }
}

/// One patch of an L-row stream (designs/dxl): attn_table's kinds, for query row `row`.
struct AttnRowPatch {
    size_t word;
    uint8_t kind;
    uint32_t flags;
    uint32_t row;
    uint64_t base = 0;        ///< kind 3 with kvslice: the fill's compiled offset inside a row
    uint32_t row_words = 0;   ///< kind 0 with kvslice: words the fill moves per row
};

// Placeholder positions 1 .. rows; the one window fill's length (in the BD write before it) becomes pos0 + rows.
inline std::vector<AttnRowPatch> attn_rows_table(const std::vector<uint32_t>& w, const std::string& kn,
                                                 uint32_t rows, const AttnGeometry& g = AttnGeometry{}) {
    std::vector<AttnRowPatch> t;
    size_t bd_write = 0;
    bool have_bd = false;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] == 1) { bd_write = i; have_bd = true; }
        if (w[i] != 0x81 || i + 11 >= w.size()) continue;
        uint32_t reg = w[i + 6], arg = w[i + 8];
        uint64_t off = w[i + 10] & 0x7fffffffu;
        uint32_t flags = w[i + 10] & 0x80000000u;
        if (arg == 3 && (off == 0 || (g.kvslice && off < g.kv_row))) {
            if (!have_bd || bd_write + 2 >= w.size() || w[bd_write + 2] + 4 != reg)
                throw std::runtime_error("attnrows: " + kn + ": no BD write before a KV window fill");
            const uint64_t len = w[bd_write + 4];
            if (g.kvslice && (len % g.kvslice || !len))
                throw std::runtime_error("attnrows: " + kn + ": a window fill of " + std::to_string(len) +
                                         " words is not " + std::to_string(g.kvslice) + " whole rows");
            t.push_back({bd_write + 4, 0, 0, rows, 0, g.kvslice ? static_cast<uint32_t>(len / g.kvslice) : 0});
            t.push_back({i + 10, 3, flags, rows, off});
        } else if (arg == 3) {
            if (off != g.kv_row)
                throw std::runtime_error("attnrows: " + kn + ": unexpected kv transfer at offset " + std::to_string(off));
            t.push_back({i + 10, 1, flags, 0});
        } else if (arg == 5) {
            if (off % g.ptab_row || off / g.ptab_row < 1 || off / g.ptab_row > rows)
                throw std::runtime_error("attnrows: " + kn + ": unexpected record fill at offset " + std::to_string(off));
            t.push_back({i + 10, 2, flags, static_cast<uint32_t>(off / g.ptab_row - 1)});
        }
    }
    auto count = [&](uint8_t kind, uint32_t row) {
        size_t n = 0;
        for (const auto& p : t) n += (p.kind == kind && p.row == row);
        return n;
    };
    auto expect = [&](uint8_t kind, uint32_t row, size_t n) {
        if (count(kind, row) != n)
            throw std::runtime_error("attnrows: " + kn + ": row " + std::to_string(row) + " has " +
                                     std::to_string(count(kind, row)) + " patches of kind " + std::to_string(kind) +
                                     ", expected " + std::to_string(n));
    };
    for (uint32_t r = 0; r < rows; ++r) expect(2, r, 1);
    expect(1, 0, 1);
    // with kvslice every attention core index has its own window fill, one length and one offset patch apiece
    const size_t fills = g.kvslice ? count(0, rows) : 1;
    if (!fills) throw std::runtime_error("attnrows: " + kn + ": no KV window fill");
    expect(0, rows, fills);
    expect(3, rows, fills);
    if (t.size() != rows + 1 + 2 * fills)
        throw std::runtime_error("attnrows: " + kn + ": " + std::to_string(t.size()) + " patches, expected " +
                                 std::to_string(rows + 1 + 2 * fills));
    if (g.window || g.rb > 1)
        throw std::runtime_error("attnrows: " + kn + ": the shared window takes no sliding window or row padding");
    return t;
}

/// Row j of an L-row stream at cache position pos0 + j, each by attn_apply's rule.
inline void attn_rows_apply(uint32_t* iw, const std::vector<AttnRowPatch>& table, uint64_t pos0,
                            const AttnGeometry& g = AttnGeometry{}) {
    for (const auto& p : table) {
        const uint64_t pos = pos0 + p.row;
        uint64_t start, nf;
        attn_window(pos, g.window, &start, &nf);
        if (g.rb > 1) nf = g.rb * ((pos - start) / g.rb + 1) - 1;
        uint64_t v = p.kind == 0   ? (g.kvslice ? attn_kvslice_rows(nf, g.kvslice) * p.row_words : nf * g.kv_row / 4)
                     : p.kind == 1 ? pos * g.kv_row
                     : p.kind == 2 ? pos * g.ptab_row
                                   : p.base + start * g.kv_row;
        iw[p.word] = static_cast<uint32_t>(v) | p.flags;
    }
}

/// `stateslot` (OPEN-DECODE-SPECULATIVE-VERIFY): committed state moves between slots by re-pointing patches, never by a copy.
struct SlotPatch {
    size_t word;
    uint32_t slot;
    uint32_t local;
    uint32_t flags;
};

inline std::vector<SlotPatch> slot_table(const std::vector<uint32_t>& w, const std::string& kn, uint32_t arg,
                                         uint64_t slot_bytes, unsigned nslots) {
    std::vector<SlotPatch> t;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] != 0x81 || i + 11 >= w.size() || w[i + 8] != arg) continue;
        const uint64_t off = w[i + 10] & 0x7fffffffu;
        const uint32_t flags = w[i + 10] & 0x80000000u;
        const uint64_t slot = off / slot_bytes;
        if (slot >= nslots)
            throw std::runtime_error("stateslot: " + kn + ": a state transfer at offset " + std::to_string(off) +
                                     " is past slot " + std::to_string(nslots - 1));
        t.push_back({i + 10, static_cast<uint32_t>(slot), static_cast<uint32_t>(off % slot_bytes), flags});
    }
    if (t.empty()) throw std::runtime_error("stateslot: " + kn + " has no state transfers");
    return t;
}

inline void slot_apply(uint32_t* iw, const std::vector<SlotPatch>& table, const unsigned* perm, uint64_t slot_bytes) {
    for (const auto& p : table)
        iw[p.word] = static_cast<uint32_t>(perm[p.slot] * slot_bytes + p.local) | p.flags;
}

/// `attnposv`: compiled at placeholder position 1, so position j's fill is the j-th arg-3 offset-0 patch and its row/record sit at row 1 + j.
struct AttnPatchV {
    size_t word;
    uint8_t kind;
    uint8_t q;
    uint32_t flags;
};

inline std::vector<AttnPatchV> attnv_table(const std::vector<uint32_t>& w, const std::string& kn, unsigned nq,
                                           const AttnGeometry& g = AttnGeometry{}) {
    std::vector<AttnPatchV> t;
    size_t bd_write = 0;
    bool have_bd = false;
    unsigned nwin = 0;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] == 1) { bd_write = i; have_bd = true; }
        if (w[i] != 0x81 || i + 11 >= w.size()) continue;
        uint32_t reg = w[i + 6], arg = w[i + 8];
        uint64_t off = w[i + 10] & 0x7fffffffu;
        uint32_t flags = w[i + 10] & 0x80000000u;
        if (arg == 3 && off == 0) {
            if (!have_bd || bd_write + 2 >= w.size() || w[bd_write + 2] + 4 != reg)
                throw std::runtime_error("attnposv: " + kn + ": no BD write before a KV window fill");
            t.push_back({bd_write + 4, 0, static_cast<uint8_t>(nwin), 0});
            t.push_back({i + 10, 3, static_cast<uint8_t>(nwin), flags});
            ++nwin;
        } else if (arg == 3 && off % g.kv_row == 0 && off / g.kv_row >= 1 && off / g.kv_row <= nq) {
            t.push_back({i + 10, 1, static_cast<uint8_t>(off / g.kv_row - 1), flags});
        } else if (arg == 3) {
            throw std::runtime_error("attnposv: " + kn + ": unexpected kv transfer at offset " + std::to_string(off));
        } else if (arg == 5) {
            if (off % g.ptab_row || off / g.ptab_row < 1 || off / g.ptab_row > nq)
                throw std::runtime_error("attnposv: " + kn + ": unexpected record fill at offset " + std::to_string(off));
            t.push_back({i + 10, 2, static_cast<uint8_t>(off / g.ptab_row - 1), flags});
        }
    }
    // one window fill for the whole pass: every query walks the last one's window (blocks past its own are padding)
    const bool shared = nwin == 1 && nq > 1;
    if (shared)
        for (auto& p : t)
            if (p.kind == 0 || p.kind == 3) p.q = static_cast<uint8_t>(nq - 1);
    for (uint8_t kind = 0; kind < 4; ++kind)
        for (unsigned q = 0; q < nq; ++q) {
            size_t n = 0;
            for (const auto& p : t) n += (p.kind == kind && p.q == q);
            // kind 1 twice: the new row's drain and its read-back for the query's own step
            const bool ok = (kind == 0 || kind == 3) ? n == (shared && q + 1 < nq ? 0u : 1u) : kind == 1 ? (n == 1 || n == 2) : n == 1;
            if (!ok)
                throw std::runtime_error("attnposv: " + kn + ": " + std::to_string(n) + " patches of kind " +
                                         std::to_string(kind) + " for position " + std::to_string(q));
        }
    return t;
}

/// Must stay in step with attn_apply(pos + j), or verify and decode attend different windows.
inline void attnv_apply(uint32_t* iw, const std::vector<AttnPatchV>& table, uint64_t pos,
                        const AttnGeometry& g = AttnGeometry{}) {
    for (const auto& p : table) {
        const uint64_t ps = pos + p.q;
        uint64_t start, nf;
        attn_window(ps, g.window, &start, &nf);
        if (g.rb_win > 1) {
            const uint64_t valid = ps - start;
            const uint64_t nb = (valid + g.rb_win - 1) / g.rb_win;
            nf = g.rb_win * (nb ? nb : 1);
        }
        uint64_t v = p.kind == 0   ? nf * g.kv_row / 4
                     : p.kind == 1 ? (g.kvbfp ? ps / 8 * 8 * g.kv_row + ps % 8 * 8 : ps * g.kv_row)
                     : p.kind == 2 ? ps * g.ptab_row
                                   : start * g.kv_row;
        iw[p.word] = static_cast<uint32_t>(v) | p.flags;
    }
}

/// OPEN-PREFILL-ATTN-WIDE: an fa_wide stream (designs/fa_wide) built at fa_wide.py's POS0_PLACEHOLDER. Its query rows sit at
/// cache position pos0; pass p (fw_pass_rows(hd) rows) reads the key chunks fw_chunks gives, from the cache rows [K | V].
constexpr uint32_t kFwPlaceholder = 1000, kFwKeyChunk = 32, kFwGroups = 4, kFwRtpC0 = 8;
inline uint64_t fw_pass_rows(uint64_t hd) { return hd == 256 ? 256 : 128; }
/// (first key chunk, chunk count) of pass p: the window's oldest row (or 0) through the pass's last row.
inline void fw_chunks(uint64_t pos0, uint64_t p, uint64_t window, uint64_t pass_rows, uint64_t* c0, uint64_t* n) {
    const uint64_t first = pos0 + p * pass_rows, lo = window && first + 1 > window ? first + 1 - window : 0;
    *c0 = lo / kFwKeyChunk;
    *n = (pos0 + (p + 1) * pass_rows + kFwKeyChunk - 1) / kFwKeyChunk - *c0;
}
/// kind 0: a K / V fill's BD length; 1: its DDR offset (base = the column's byte offset); 2: a core's pos0 RTP;
/// 3: its window RTP; 4: pass p's first-chunk RTP; 5: pass p's chunk-count RTP.
struct FwPatch {
    size_t word;
    uint8_t kind;
    uint32_t pass = 0;
    uint64_t base = 0;
};

/// K and V are buffer args 1 and 2, filled in sequence order (head round, pass, group), so the f-th K fill is pass
/// (f / 4) % passes; each core's RTP buffer is op-0 writes, pos0 in slot 3, the window in slot 4, pass p's first chunk in
/// 8 + p and its count in 8 + passes + p.
inline std::vector<FwPatch> fw_table(const std::vector<uint32_t>& w, const std::string& kn, uint64_t hd, uint64_t kv_ld,
                                     uint64_t passes) {
    if ((hd != 256 && hd != 512) || !kv_ld || !passes) throw std::runtime_error("fawpos: " + kn + ": bad geometry");
    const uint64_t prow = fw_pass_rows(hd);
    std::vector<FwPatch> t;
    std::map<uint32_t, size_t> rtp_at;          // every write32 address -> its value word
    std::vector<uint32_t> pos_addr;
    size_t bd_write = 0, fills[3] = {0, 0, 0};
    bool have_bd = false;
    for (size_t i = 4; i < w.size(); i += op_len(w[i])) {
        if (w[i] == 0 && i + 5 < w.size()) {
            rtp_at[w[i + 2]] = i + 4;
            if (w[i + 4] == kFwPlaceholder) pos_addr.push_back(w[i + 2]);
            continue;
        }
        if (w[i] == 1) { bd_write = i; have_bd = true; continue; }
        if (w[i] != 0x81 || i + 11 >= w.size()) continue;
        const uint32_t arg = w[i + 8];
        if (arg != 1 && arg != 2) continue;
        if (!have_bd || bd_write + 4 >= w.size() || w[bd_write + 2] + 4 != w[i + 6])
            throw std::runtime_error("fawpos: " + kn + ": no BD write before a K / V fill");
        const uint32_t p = static_cast<uint32_t>((fills[arg]++ / kFwGroups) % passes);
        uint64_t c0, n;
        fw_chunks(kFwPlaceholder, p, 0, prow, &c0, &n);
        if (w[bd_write + 4] != n * kFwKeyChunk * hd / 2)
            throw std::runtime_error("fawpos: " + kn + ": a K / V fill of " + std::to_string(w[bd_write + 4]) +
                                     " words is not pass " + std::to_string(p) + " at the placeholder (built with a window?)");
        t.push_back({bd_write + 4, 0, p});
        t.push_back({i + 10, 1, p, static_cast<uint64_t>(w[i + 10]) - c0 * kFwKeyChunk * kv_ld * 2});
    }
    if (pos_addr.empty() || fills[1] != fills[2] || !fills[1] || fills[1] % (kFwGroups * passes))
        throw std::runtime_error("fawpos: " + kn + ": no pos0 RTP writes or unpaired K / V fills (not an fa_wide stream?)");
    for (uint32_t a : pos_addr) {
        const uint32_t base = a - 4 * 3;
        auto slot = [&](uint32_t s) {
            const auto it = rtp_at.find(base + 4 * s);
            if (it == rtp_at.end()) throw std::runtime_error("fawpos: " + kn + ": a core lacks RTP slot " + std::to_string(s));
            return it->second;
        };
        t.push_back({slot(3), 2});
        t.push_back({slot(4), 3});
        for (uint32_t p = 0; p < passes; ++p) {
            t.push_back({slot(kFwRtpC0 + p), 4, p});
            t.push_back({slot(kFwRtpC0 + static_cast<uint32_t>(passes) + p), 5, p});
        }
    }
    return t;
}

/// Point an fa_wide stream at cache position pos0 with a sliding window (0: none).
inline void fw_apply(uint32_t* iw, const std::vector<FwPatch>& table, uint64_t pos0, uint64_t window, uint64_t hd,
                     uint64_t kv_ld) {
    const uint64_t prow = fw_pass_rows(hd);
    for (const auto& p : table) {
        uint64_t c0 = 0, n = 0;
        fw_chunks(pos0, p.pass, window, prow, &c0, &n);
        const uint64_t v = p.kind == 0   ? n * kFwKeyChunk * hd / 2
                           : p.kind == 1 ? p.base + c0 * kFwKeyChunk * kv_ld * 2
                           : p.kind == 2 ? pos0
                           : p.kind == 3 ? window
                           : p.kind == 4 ? c0
                                         : n;
        iw[p.word] = static_cast<uint32_t>(v);
    }
}

}  // namespace stream_patch
