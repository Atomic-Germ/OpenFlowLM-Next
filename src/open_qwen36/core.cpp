/// \file core.cpp
/// \brief The resident open-kernel decode engine: a manifest interpreter (see core.hpp).
#include "open_qwen36/core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>

#include <omp.h>
#include <immintrin.h>

#include <omp.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <immintrin.h>

#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_xclbin.h"

#include "open_qwen36/block_host.hpp"
#include "open_qwen36/kvbfp_host.hpp"

namespace open_qwen36 {
namespace sw = prefill_precision_switch;

namespace fs = std::filesystem;

namespace {

// 0167/#32: the GEMM route's host math reuses this file's own
// open_qwen36::bf16_to_f32 / open_qwen36::f32_to_bf16 (q4nx_file.hpp) --
// both already round-to-nearest-even, matching open_npue/npue_pack.cpp's
// bf16_rne and ml_dtypes.bfloat16's cast exactly (checked: same bit
// arithmetic, `u + 0x7FFF + ((u>>16)&1)`). NOT open_npue's own tile_b,
// which has internal (anonymous-namespace) linkage and is not declared in
// its header, so it is not callable from here; its algorithm is reproduced
// in tile_gemm_x() below instead, using these two conversions.

constexpr int kOpcode = 3;
constexpr size_t kBoAlign = 1u << 20;  // XDNA wants 1 MB-aligned buffer sizes
size_t padup(size_t n) { return (n + kBoAlign - 1) / kBoAlign * kBoAlign; }

std::vector<uint8_t> read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("open_qwen36: cannot read " + p.string());
    std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> v(static_cast<size_t>(n));
    if (n > 0 && !f.read(reinterpret_cast<char*>(v.data()), n)) throw std::runtime_error("open_qwen36: short read " + p.string());
    return v;
}

// OPEN-REQUEST-ISOLATION. Every device-to-host read in this file goes through read_back().
// What xrt::bo::sync(FROM_DEVICE) is on the Windows driver (the shim, xrt_core.dll,
// disassembled 2026-09-23 -- the XRT headers say nothing about it): below the size of the
// L3 cache it is a user-mode CLFLUSH loop over every 64-byte line the range touches (the
// start rounded down, the partial last line included), and above it a call into the kernel
// driver. The loop has no fence after it. CLFLUSH is not ordered against later loads -- AMD's
// manual: "the only way to avoid this situation is to use the MFENCE instruction after the
// CLFLUSH instruction" -- so the caller's first load of a line it just flushed may still be
// served from the stale cached copy. The fence closes that. It does NOT make a record the
// device has not finished writing visible; route() keeps its sentinel for that.
// OFLM_OPEN_READ_FENCE=0 drops the fence, for the A/B only.
bool g_read_fence = true;

void read_back(xrt::bo& bo, size_t bytes, size_t off) {
    bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, off);
    if (g_read_fence) _mm_mfence();
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string fmt_idx(const uint32_t* idx) {
    std::string s;
    for (int i = 0; i < 8; ++i) s += (i ? "," : "") + std::to_string(idx[i]);
    return s;
}

// Busy CPU cores throttle the NPU. Measured on this box (Ryzen AI, .claude/plans/
// prefill-parity.md workstream A): after every `#pragma omp parallel for` in the host
// stages the OpenMP workers spin-wait for the runtime's blocktime, and the NEXT
// dispatch runs while they spin. The CPU, NPU and iGPU share a package power budget,
// so a spinning core pulls the array's clock down -- twelve external spin processes,
// touching no memory at all, slow the q8 lm head from 11.5 to 35.4 ms. Inside the
// prefill block every dispatch ran at 1.6-2.1x its alone-time; threads ASLEEP and
// threads ABSENT gave the same dispatch times, so it is the spinning and not the host
// work, and even four spinning workers throttle it fully (no thread-count sweet spot).
// PASSIVE costs the host stages one wake-up per parallel region (+7 %) and gives back
// 19 % of the block: 2582-token prefill 38.55 -> 29.93 s. Bit-exact either way.
//
// It has to be an environment variable: MSVC's VCOMP140.DLL reads OMP_WAIT_POLICY when it
// initialises, and there is no API for it. A policy already in the environment wins, and
// OFLM_OPEN_OMP_PASSIVE=0 turns this off.
//
// **The link line is part of this.** vcomp initialises when it LOADS, not at the first
// parallel region, and an implicitly linked DLL loads before any of the exe's static
// initialisers run -- so setting the variable here reached a runtime that had already
// read it, and for a year the binary carried a PASSIVE it never applied. What proved it:
// the same trick for OMP_NUM_THREADS set the variable to 10 and `omp_get_max_threads()`
// still said 24. Delay-loading vcomp (`/DELAYLOAD:VCOMP140.DLL delayimp.lib`, see
// build.cmd and CMakeLists.txt) moves its load to the first call into it, which is after
// this initialiser. Measured at 2582 tokens: 20.5 s with the variable unset against
// 17.1 s with it set from outside, the same binary. Any build of this file that drops
// the delay-load silently loses that.
bool g_omp_policy_too_late = false;   ///< vcomp was already loaded when we set the variable

struct OmpWaitPolicy {
    OmpWaitPolicy() {
        if (std::getenv("OMP_WAIT_POLICY")) return;
        const char* off = std::getenv("OFLM_OPEN_OMP_PASSIVE");
        if (off && std::string(off) == "0") return;
#ifdef _WIN32
        // The check that makes the delay-load's absence loud. If vcomp is already in the
        // process at this point it has read its configuration and the _putenv below is a
        // no-op -- which is exactly the state this binary shipped in and nobody noticed.
        g_omp_policy_too_late = GetModuleHandleW(L"VCOMP140.DLL") != nullptr;
        _putenv_s("OMP_WAIT_POLICY", "PASSIVE");
#else
        // Linux installs the default through omp_policy.cpp before libgomp loads.
#endif
    }
};
const OmpWaitPolicy g_omp_wait_policy;

/// Host threads for the block route's stages, or 0 to leave the runtime alone.
///
/// How MANY threads is a separate question from whether they spin, and once the policy
/// above is really in force it is a settled one. While the workers still spun through
/// every dispatch, fewer of them was faster: at the runtime's own count every dispatch ran
/// at 1.4x its `--bench` rate (`mb_s256` 17.5 ms against 12.4, and the same dispatch
/// repeated with no host work in front of it still 17.5), at ten threads every one was at
/// its own rate, and 2582 tokens went 20.4 -> 18.9 s. With PASSIVE applied the ordering
/// reverses -- 17.6 s at the full count against 19.5 at ten -- because sleeping workers
/// cost the package nothing and the host stages want every core. So the default is the
/// runtime's own count; OFLM_OPEN_OMP_THREADS stays as a knob for a box where it isn't.
///
/// This one cannot go through the environment even with the delay-load: vcomp latches its
/// thread count the first time anything asks, which is inside the Core already.
unsigned omp_thread_budget() {
    if (std::getenv("OMP_NUM_THREADS")) return 0;      // the environment has already decided
    if (const char* e = std::getenv("OFLM_OPEN_OMP_THREADS"))
        return static_cast<unsigned>(std::strtoul(e, nullptr, 10));
    return 0;
}

}  // namespace

void Core::apply_thread_budget() const {
    if (omp_threads_ > 0 && omp_get_max_threads() != omp_threads_) omp_set_num_threads(omp_threads_);
}

nlohmann::json derive_config(const GgufFile& g) {
    const std::string arch = g.kv_str("general.architecture");
    auto u = [&](const std::string& k) { return g.kv_u64(arch + "." + k); };
    nlohmann::json c;
    c["model_type"] = arch;
    c["hidden_size"] = u("embedding_length");
    c["num_hidden_layers"] = u("block_count");
    if (g.kv_has(arch + ".vocab_size"))
        c["vocab_size"] = u("vocab_size");
    else
        c["vocab_size"] = g.tensor("token_embd.weight").dims.at(1);
    // A per-layer value is an ARRAY in the metadata (Gemma 4's head_count_kv is 8 on sliding
    // layers, 1 on full ones) and reads back as ""; it has no single value to derive, so it is
    // left to config.json, and check_model refuses by name if nothing supplies it.
    auto scalar = [&](const char* key, const std::string& k) {
        if (g.kv_has(arch + "." + k) && !g.kv_str(arch + "." + k).empty()) c[key] = u(k);
    };
    c["num_attention_heads"] = u("attention.head_count");
    scalar("num_key_value_heads", "attention.head_count_kv");
    // A dense arch has feed_forward_length; a MoE has expert_feed_forward_length and no
    // dense FFN at all. Requiring the dense key refused Qwen3.6-35B-A3B at load ("no
    // metadata key qwen35moe.feed_forward_length") although the install was complete.
    // The open engine reads the FFN width from the manifest's `moe` block, so this is
    // informational: fill it from the expert width when that is what the file has.
    // Gemma 4 E2B lists one FFN width per layer, an array this reader skips: layer 0's tensor says it.
    if (g.kv_has(arch + ".feed_forward_length") && g.kv_str(arch + ".feed_forward_length").empty())
        c["intermediate_size"] = g.tensor("blk.0.ffn_up.weight").dims.at(1);
    else if (g.kv_has(arch + ".feed_forward_length"))
        c["intermediate_size"] = u("feed_forward_length");
    else if (g.kv_has(arch + ".expert_feed_forward_length"))
        c["intermediate_size"] = u("expert_feed_forward_length");
    // The MoE block's geometry, for a GGUF with no config.json at all (the hub's config
    // is merged over this and wins where it has the key). `full_attention_interval` is
    // what check_model derives `layer_types` from when the file has no such list.
    if (g.kv_has(arch + ".expert_count") && u("expert_count") > 0) {
        c["num_experts"] = u("expert_count");
        c["num_experts_per_tok"] = u("expert_used_count");
        c["moe_intermediate_size"] = u("expert_feed_forward_length");
    }
    if (g.kv_has(arch + ".full_attention_interval"))
        c["full_attention_interval"] = u("full_attention_interval");
    if (g.kv_has(arch + ".ssm.time_step_rank"))
        c["linear_num_value_heads"] = u("ssm.time_step_rank");
    if (g.kv_has(arch + ".attention.key_length")) c["head_dim"] = g.kv_u64(arch + ".attention.key_length");
    else c["head_dim"] = u("embedding_length") / u("attention.head_count");
    if (g.kv_has(arch + ".attention.sliding_window"))
        c["sliding_window"] = g.kv_u64(arch + ".attention.sliding_window");
    if (arch == "gemma4") {
        // key_length is the global layers' width; transformers' head_dim is the sliding one
        c["head_dim"] = u("attention.key_length_swa");
        c["global_head_dim"] = u("attention.key_length");
        c["hidden_size_per_layer_input"] =
            g.kv_has(arch + ".embedding_length_per_layer_input") ? u("embedding_length_per_layer_input") : 0;
        c["final_logit_softcapping"] = g.kv_f64(arch + ".final_logit_softcapping");
        if (!c.contains("num_key_value_heads")) {
            // a global layer's q is head_count x key_length wide; one without attn_v is K = V
            const uint64_t nh = u("attention.head_count"), hd = u("attention.key_length_swa"),
                           ghd = u("attention.key_length"), n = u("block_count");
            for (uint64_t l = 0; l < n; ++l) {
                const std::string b = "blk." + std::to_string(l) + ".";
                if (!g.has(b + "attn_k.weight")) continue;
                const bool glob = g.tensor(b + "attn_q.weight").dims.at(1) == nh * ghd;
                const uint64_t kv = g.tensor(b + "attn_k.weight").dims.at(1) / (glob ? ghd : hd);
                if (!glob) {
                    c["num_key_value_heads"] = kv;
                } else if (!c.contains("num_global_key_value_heads")) {
                    c["num_global_key_value_heads"] = kv;
                    c["attention_k_eq_v"] = !g.has(b + "attn_v.weight");
                }
            }
        }
    }
    return c;
}

void Core::log(const std::string& s) const {
    if (cfg_.verbose) std::fprintf(stderr, "open_qwen36: %s\n", s.c_str());
}

bool Core::reads_gguf(const std::string& model_dir) {
    const fs::path md(model_dir);
    return fs::exists(md / "model.gguf") && !fs::exists(md / "model.q4nx");
}

Core::Core(const CoreConfig& cfg, xrt::device* dev) : cfg_(cfg) {
    omp_threads_ = static_cast<int>(omp_thread_budget());
    apply_thread_budget();
    if (g_omp_policy_too_late)
        std::fprintf(stderr, "open_qwen36: WARNING: VCOMP140.DLL was already loaded before "
                             "OMP_WAIT_POLICY could be set, so the host workers will SPIN through "
                             "every dispatch and the prefill will be ~20%% slower. Link with "
                             "/DELAYLOAD:VCOMP140.DLL, or set OMP_WAIT_POLICY=PASSIVE in the "
                             "environment before starting.\n");
    log("host threads: " + std::to_string(omp_get_max_threads()) + " (OMP_WAIT_POLICY=" +
        std::string(std::getenv("OMP_WAIT_POLICY") ? std::getenv("OMP_WAIT_POLICY") : "unset") + ")");
    // ---- the kernel set's manifest, and the model it must agree with
    man_ = Manifest::load((fs::path(cfg_.kernel_dir) / "manifest.json").string());
    // OPEN-PREFILL-MODE: swapped in before the kernel list and the packing, so the other route costs nothing
    // `accurate` names lean by what it buys: the route that stays closest to the reference
    if (cfg_.prefill_mode == "accurate") cfg_.prefill_mode = "lean";
    if (cfg_.prefill_mode != "fast" && cfg_.prefill_mode != "lean" && cfg_.prefill_mode != "bfp16")
        throw std::runtime_error("open_qwen36: prefill mode '" + cfg_.prefill_mode + "' is not fast, lean, accurate or bfp16");
    // in both views: a GGUF-direct set (Gemma 4) carries its routes in the gguf section only
    bool has_variants = false, found = cfg_.prefill_mode == "fast";
    for (Manifest* view : {&man_, man_.gguf.get()}) {
        if (!view) continue;
        for (const auto& [name, t] : view->layer_types) has_variants = has_variants || !t.gemm_block_variants.empty();
        if (view->select_prefill_route(cfg_.prefill_mode == "fast" ? "" : cfg_.prefill_mode)) found = true;
    }
    if (has_variants) prefill_route_ = cfg_.prefill_mode;
    if (!found) log("this kernel set has no " + cfg_.prefill_mode + " prefill route; " + cfg_.prefill_mode + " changes nothing");
    fs::path md(cfg_.model_dir);
    // ---- the weight file: the shipped container (model.q4nx) or a GGUF
    // (model.gguf, the direct path). When both exist the shipped container
    // wins -- it is the curated conversion.
    const bool have_q4nx = fs::exists(md / "model.q4nx");
    const bool have_gguf = fs::exists(md / "model.gguf");
    if (!have_q4nx && !have_gguf)
        throw std::runtime_error("open_qwen36: neither model.q4nx nor model.gguf in " + cfg_.model_dir);
    gguf_ = reads_gguf(cfg_.model_dir);
    w_ = gguf_ ? man_.gguf.get() : &man_;
    if (gguf_ && !w_)
        throw std::runtime_error("open_qwen36: model.gguf needs the kernel set's GGUF-direct build "
                                 "(manifest.json has no gguf section; re-export the kernels)");
    // ---- a GGUF runs on the q4_1 twin by DEFAULT.
    //
    // The GGUF-direct design gave each set an f32-scale twin so a GGUF's weights
    // could be packed with their block scales widened EXACTLY to f32. Measured on
    // the NPU, that twin is not reliable: with weights that pack byte-identically
    // to a container's chunks (verified: 0/5120 bytes differ for gemma3-4b's
    // layer-0 q_proj, consts 0/24576), the f32 twin turns layer 0 into all-NaN for
    // gemma3-4b and Nanbeige, while the q4_1 twin reproduces the container's own
    // per-layer numbers to ~4 significant figures. qwen3 and llama3.2 work on
    // either. The q4_1 twin is also what every shipped q4nx container runs, so a
    // GGUF on it is numerically the same model those containers serve.
    //
    // OFLM_GGUF_POOL_F32=1 opts back into the f32 twin -- the probe that isolates
    // the f32-scale chunk handling from everything else. The two sections' pack ops
    // pair one to one (same tensors, same chunk counts -- only the byte offsets move
    // with the law), so each op takes the base section's geometry under the GGUF
    // packing kind, and the base section's chunk / pool / lx / ax: the packed slots
    // land where the q4_1 designs read them.
    const bool want_f32 = [] { const char* f = std::getenv("OFLM_GGUF_POOL_F32"); return f && *f && *f != '0'; }();
    // The section must ALWAYS be merged for a GGUF, even though it now names the same
    // chunk law and kernels as the base: its pack ops are the GGUF-reading ones
    // (`std_perm_gguf`), and the base's are the container's (`std_perm`). An earlier
    // shortcut here compared chunk_bytes and skipped the merge when they matched --
    // which is exactly the case since the section moved to the q4_1 law -- so a GGUF
    // model then packed through `std_perm` and died with "lm_head.weight is not in a
    // q4nx container".
    if (gguf_ && w_ && !want_f32 && w_->chunk_bytes == 6144 && man_.chunk_bytes == 5120) {
        Manifest& m = *man_.gguf;
        const Manifest& b = man_;
        // A container block can reuse the GGUF pool only if all its GEMM weights come from it.
        bool has_dense_block = false;
        std::string block_refusal;
        for (const auto& [lt, layer] : m.layer_types) {
            const auto found = b.layer_types.find(lt);
            if (found == b.layer_types.end()) continue;
            const auto& gb = found->second.gemm_block;
            if (!gb.t) continue;
            if (gb.kind != "dense") {
                block_refusal = gb.kind;
                break;
            }
            has_dense_block = true;
            for (const auto* weights : {&gb.weights, &gb.shared_weights, &gb.ffn_weights})
                for (const auto& [name, weight] : *weights)
                    if (weight.from != "pool") block_refusal = "GEMM weights outside the layer pool";
            if (!block_refusal.empty()) break;
        }
        const bool enable_gguf_block = has_dense_block && block_refusal.empty();
        if (!block_refusal.empty())
            log("GGUF-direct block prefill unavailable (" + block_refusal + "); using step prefill");
        auto merge = [](std::vector<PackOp>& go, const std::vector<PackOp>& bo,
                        const std::string& lt) {
            if (go.size() != bo.size())
                throw std::runtime_error("OFLM_GGUF_POOL_Q41: layer type " + lt +
                                         ": the sections' pack ops do not pair (" +
                                         std::to_string(go.size()) + " vs " + std::to_string(bo.size()) + ")");
            for (size_t i = 0; i < go.size(); ++i) {
                if (go[i].tensor != bo[i].tensor)
                    throw std::runtime_error("OFLM_GGUF_POOL_Q41: layer type " + lt + " op " + std::to_string(i) +
                                             ": tensors differ (" + go[i].tensor + " vs " + bo[i].tensor + ")");
                // Only the projection pairs move: the base's std_perm becomes the
                // GGUF-reading kind under the base's geometry. The ops whose kind
                // is NOT a chunk law question (put, conv, lm head...) stay exactly
                // as the GGUF section has them -- they work there today.
                if (bo[i].op != "std_perm" || go[i].op != "std_perm_gguf") continue;
                go[i].nch = bo[i].nch;
                go[i].in_dim = bo[i].in_dim;
                go[i].chunk0 = bo[i].chunk0;
                go[i].dst = bo[i].dst;
                go[i].split.clear();
                go[i].via.clear();
            }
        };
        for (auto& [lt, g] : m.layer_types) {
            const auto it = b.layer_types.find(lt);
            if (it == b.layer_types.end())
                throw std::runtime_error("OFLM_GGUF_POOL_Q41: layer type " + lt + " is not in the base section");
            const LayerType& bl = it->second;
            merge(g.pool, bl.pool, lt);
            merge(g.consts, bl.consts, lt);
            g.consts_bytes = bl.consts_bytes;
            g.act_bytes = bl.act_bytes;
            g.state_kind = bl.state_kind;
            g.state_bytes = bl.state_bytes;
            g.state_row = bl.state_row;
            g.program = bl.program;                  // the base builds' step
            g.gemm_block = enable_gguf_block ? bl.gemm_block : GemmBlockProgram{};
        }
        m.chunk_bytes = b.chunk_bytes;
        m.pool_bytes = b.pool_bytes;
        // the decode builds: name lx / ax through the base section's kernels;
        // the head (lm) and the norm (ln) stay the GGUF section's f32 ones
        // the kernels to swap are whatever the LAYER programs name -- derived,
        // not a list: the steps' kernels pair one to one across the sections,
        // and anything else (the tail's norm and head, the prefill GEMM route
        // this section does not have) stays what the GGUF section names. When a
        // name exists in both sections and its context differs, it drives the
        // pool slot law, so it takes the base section's build.
        std::set<std::string> swap_names;
        for (const auto& name_step : m.layer_types) {
            for (const auto& s : name_step.second.program)
                swap_names.insert(s.kernel);
            if (enable_gguf_block) {
                const auto itb = b.layer_types.find(name_step.first);
                if (itb != b.layer_types.end()) {
                    const auto& gb = itb->second.gemm_block;
                    for (const auto& s : gb.program) swap_names.insert(s.kernel);
                    for (const auto& s : gb.shared_program) swap_names.insert(s.kernel);
                    for (const auto& s : gb.ffn_program) swap_names.insert(s.kernel);
                    for (const auto& [_, k] : gb.attn_block.kernels_shl) swap_names.insert(k);
                    if (gb.t && gb.kind == "dense") swap_names.insert(gb.attn_kernel);
                    if (!gb.moe_kernel.empty()) swap_names.insert(gb.moe_kernel);
                    for (const auto& [_, k] : gb.moe_batch.kernels) swap_names.insert(k);
                    for (const auto& [_, k] : gb.attn_block.kernels_s) swap_names.insert(k);
                    for (const auto& [_, k] : gb.attn_block.kernels_pv) swap_names.insert(k);
                    for (const auto& [_, k] : gb.attn_fa.kernels) swap_names.insert(k);
                    if (gb.attn_fa.has_prep()) swap_names.insert(gb.attn_fa.prep_kernel);
                }
            }
        }
        for (const std::string& n : swap_names) {
            const auto bt = b.kernels.find(n);
            if (bt == b.kernels.end()) continue;
            m.contexts[bt->second.context] = b.contexts.at(bt->second.context);
            m.kernels[n] = bt->second;
        }
        // ---- the HEAD is part of the law too. It stays "lm" in the kernels map but
        // the two sections name different BUILDS there (lm_head_q4_f32 vs lm_head_q4),
        // and its pack op carries the chunk geometry -- so swap the build, the op's
        // geometry and the pool size, or the bisect runs a q4_1-packed head through
        // the f32 kernel and every answer is garbage for a reason that is not the
        // layer path. The globals come along: `lmpool` is the head pool's offset, so
        // it (and everything after it) moves with the law.
        {
            const auto kg = m.kernels.find("lm");
            const auto kb = b.kernels.find("lm");
            if (kg != m.kernels.end() && kb != b.kernels.end()) {
                m.contexts[kb->second.context] = b.contexts.at(kb->second.context);
                kg->second = kb->second;
            }
            if (m.lmhead_ops.size() == b.lmhead_ops.size()) {
                for (size_t i = 0; i < m.lmhead_ops.size(); ++i) {
                    m.lmhead_ops[i].nch = b.lmhead_ops[i].nch;
                    m.lmhead_ops[i].in_dim = b.lmhead_ops[i].in_dim;
                    m.lmhead_ops[i].chunk0 = b.lmhead_ops[i].chunk0;
                    m.lmhead_ops[i].dst = b.lmhead_ops[i].dst;
                }
            }
            m.lmhead_pool_bytes = b.lmhead_pool_bytes;
            m.lmhead_chunk_bytes = b.lmhead_chunk_bytes;
            m.globals = b.globals;
        }
        merged_q41_ = true;
        log("GGUF weights on the q4_1 twin (chunk " +
            std::to_string(m.chunk_bytes) + ", pool " + std::to_string(m.pool_bytes >> 20) + " MB) "
            "; OFLM_GGUF_POOL_F32=1 runs the f32-scale twin instead");
    }
    // ---- the model's config: from the model dir when it ships one, else
    // derived from the GGUF metadata (the shapes the manifest checks are all
    // there); anything GGUF does not carry is refused with its name.
    if (gguf_) {
        auto g = std::make_unique<GgufFile>((md / "model.gguf").string());
        if (g->prism_setup()) {
            had_block_ = g->prism_block();
            had_og_ = g->prism_og_signs();
            log("PrismML rotated ternary GGUF: hidden signs folded into the norms and alpha / beta, ffn signs into "
                "ffn_up's rows, the embedding un-rotated (OPEN-CONVERT-PRISM-TERNARY)");
        }
        file_ = std::move(g);
    }
    // OPEN-LMHEAD-Q6: a Q6_K head runs on its own codes (6.6 bits a value, the lm_q6 / lmv_q6 kernels) instead of
    // requantized to q8 -- fewer bytes and the GGUF's values exactly. OFLM_OPEN_LMHEAD_Q6=0 keeps the q8 head.
    if (gguf_ && man_.gguf && !man_.gguf->lmhead_q6_ops.empty()) {
        Manifest& g = *man_.gguf;
        const auto* gf = dynamic_cast<const GgufFile*>(file_.get());
        const char* e = std::getenv("OFLM_OPEN_LMHEAD_Q6");
        const std::string& head = g.lmhead_q6_ops[0].tensor;
        if (gf && gf->has(head) && gf->tensor(head).type == GgufFile::Type::Q6_K && !(e && std::string(e) == "0")) {
            g.kernels["lm"] = g.kernels.at("lm_q6");
            if (g.kernels.count("lmv") && g.kernels.count("lmv_q6")) g.kernels["lmv"] = g.kernels.at("lmv_q6");
            g.lmhead_ops = g.lmhead_q6_ops;
            g.lmhead_pool_bytes = g.lmhead_q6_pool_bytes;
            g.lmhead_chunk_bytes = g.lmhead_q6_chunk_bytes;
            g.globals["lmpool"] = g.lmhead_q6_pool_bytes;
            log("lm_head: the GGUF's Q6_K codes (OPEN-LMHEAD-Q6; OFLM_OPEN_LMHEAD_Q6=0 runs the q8 head)");
        }
    }
    nlohmann::json j;
    std::ifstream cf(md / "config.json");
    // #24: config.json is optional for a GGUF -- the metadata carries it.
    if (cf) {
        j = nlohmann::json::parse(cf, nullptr, false);
        if (!j.is_object()) throw std::runtime_error("open_qwen36: bad config.json in " + cfg_.model_dir);
        // A MULTIMODAL config wraps the text tower: hidden_size, layer_types,
        // full_attention_interval ... live under `text_config` (gemma4_unified, Qwen3.8's
        // wrapper) and the top level carries the vision keys. The checks below are
        // top-level, and the GGUF's derived metadata fills only what it has (it has no
        // layer_types), so an empero-ai/Qwen3.8-4B install failed with "config.json lacks
        // 'layer_types'" although the tower's config had it all along. Lift the tower's
        // keys where the top level has none; the wrapper stays intact.
        for (const char* wrapper : {"text_config", "llm_config", "language_config"}) {
            auto it = j.find(wrapper);
            if (it == j.end() || !it->is_object()) continue;
            for (auto& [key, value] : it->items())
                if (!j.contains(key)) j[key] = value;
            break;
        }
        if (gguf_) {
            const auto derived = derive_config(*static_cast<GgufFile*>(file_.get()));
            for (const auto& [key, value] : derived.items())
                if (!j.contains(key)) j[key] = value;
        }
    } else if (gguf_) {
        j = derive_config(*static_cast<GgufFile*>(file_.get()));
        log("config.json absent; derived from the GGUF metadata");
    } else {
        throw std::runtime_error("open_qwen36: no config.json in " + cfg_.model_dir);
    }
    if (gguf_) static_cast<GgufFile*>(file_.get())->rope_interleaved = w_->rope_interleaved;
    if (gguf_ && j.value("model_type", std::string()) == "granite") {
        // OPEN-GGUF-GRANITE-FOLD: the GGUF's multipliers go into the weights as they are read, so the
        // model the manifest checks is the folded one q4nx-build would have written.
        auto& g = *static_cast<GgufFile*>(file_.get());
        for (const auto& [t, f] : granite_folds(g)) {
            g.set_fold(t, f);
            log("granite: folding x" + std::to_string(f) + " into " + t + " at load");
        }
        j["attention_multiplier"] = std::pow(static_cast<double>(j.at("head_dim").get<size_t>()), -0.5);
        j["embedding_multiplier"] = 1.0;
        j["residual_multiplier"] = 1.0;
        j["logits_scaling"] = 1.0;
    }
    w_->check_model(j, md.filename().string(), !gguf_);
    // The VLM bits: the image token the app expands per merged patch, and how the
    // rotary pairs split over (t, h, w). Absent on text-only models.
    image_token_id_ = j.value("image_token_id", -1);
    video_token_id_ = j.value("video_token_id", -1);
    if (image_token_id_ < 0) {
        // Qwen3-VL-4B-Instruct-NPU2's config.json omits it where Qwen2.5-VL's carries it.
        // The tokenizer has it though, as an added token, so read it there rather than
        // hardcode 151655 the way the closed adapter does - a number that is right for
        // one model and silently wrong for the next.
        std::ifstream tf(md / "tokenizer.json");
        if (tf) {
            auto t = nlohmann::json::parse(tf, nullptr, false);
            if (t.is_object() && t.contains("added_tokens") && t["added_tokens"].is_array()) {
                for (const auto& a : t["added_tokens"]) {
                    if (a.is_object() && a.value("content", std::string()) == "<|image_pad|>") {
                        image_token_id_ = a.value("id", -1);
                        if (image_token_id_ >= 0 && cfg_.verbose)
                            std::fprintf(stderr,
                                         "open_qwen36: config.json has no image_token_id; <|image_pad|> is %d in "
                                         "this model's tokenizer\n", image_token_id_);
                        break;
                    }
                }
            }
        }
    }
    // `rope_parameters` is what transformers calls this now; a container converted before
    // the rename carries `rope_scaling` instead, and Qwen2.5-VL's (transformers 4.41) is
    // one of those. Reading only the new name left the engine reporting that a config with
    // a perfectly good mrope_section had none.
    const char* rope_key = j.contains("rope_parameters") && j["rope_parameters"].is_object() ? "rope_parameters"
                         : (j.contains("rope_scaling") && j["rope_scaling"].is_object() ? "rope_scaling" : nullptr);
    // Qwen3-VL's container carries neither, and config.json cannot be edited to add them:
    // the downloader compares every registry-listed file against a remote manifest's byte
    // count and re-pulls anything that differs. vision.json is not in that list, so that
    // is where oflm-add writes what the container omits.
    nlohmann::json side;
    if (!rope_key) {
        std::ifstream sf(md / "vision.json");
        if (sf) {
            auto parsed = nlohmann::json::parse(sf, nullptr, false);
            if (parsed.is_object() && parsed.contains("rope_scaling") && parsed["rope_scaling"].is_object()) {
                side = parsed;
                rope_key = "rope_scaling";
            }
        }
    }
    if (rope_key) {
        const auto& rp = side.is_object() && side.contains(rope_key) ? side[rope_key] : j[rope_key];
        if (rp.contains("mrope_section") && rp["mrope_section"].is_array() && rp["mrope_section"].size() == 3) {
            size_t sum = 0;
            for (const auto& v : rp["mrope_section"]) { mrope_section_.push_back(v.get<int>()); sum += v.get<int>(); }
            mrope_interleaved_ = rp.value("mrope_interleaved", false);
            if (sum != w_->rotary_dim / 2)
                throw std::runtime_error("open_qwen36: mrope_section sums to " + std::to_string(sum) + ", not the " +
                                         std::to_string(w_->rotary_dim / 2) + " rotary pairs");
        }
    }
    if (!gguf_ && !file_) {
        file_ = std::make_unique<Q4nxFile>((md / "model.q4nx").string());
    }
    int total = static_cast<int>(w_->layers.size());
    nl_ = cfg_.num_layers > 0 && cfg_.num_layers < total ? cfg_.num_layers : total;
    types_.resize(nl_);
    for (int l = 0; l < nl_; ++l) types_[l] = &w_->layer_type(l);
    int nattn = 0;
    for (int l = 0; l < nl_; ++l) nattn += is_attention_layer(l);
    log("model " + md.filename().string() + " (" + man_.family + ", " + man_.spec_hash.substr(0, 19) + "): " +
        std::to_string(nl_) + " of " + std::to_string(total) + " layers, " + std::to_string(nattn) +
        " attention, context capacity " + std::to_string(cfg_.max_ctx));

    // ---- device, contexts, kernels (only the kernels the running layers' programs and the tail name)
    if (dev) {
        dev_ = dev;
    } else {
        owned_dev_ = std::make_unique<xrt::device>(0u);
        dev_ = owned_dev_.get();
    }
    std::map<std::string, bool> wanted;
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_FA")) attn_fa_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_QWEN_PROMPT_FA")) qwen_prompt_fa_on_ = std::string(env) != "0";
    fa256_on_ = attn_fa_on_;
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_FA_MIN")) fa_min_rows_ = std::strtoull(env, nullptr, 10);
    if (const char* env = std::getenv("OFLM_OPEN_PREFILL_PREP")) attn_prep_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_WIDE")) attn_wide_mode_ = std::string(env) == "1" ? 1 : std::string(env) == "auto" ? 2 : 0;
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_WIDE_AFTER")) attn_wide_after_ = static_cast<size_t>(std::strtoull(env, nullptr, 10));
    for (int l = 0; l < nl_; ++l) {
        for (const auto& s : types_[l]->program) wanted[s.kernel] = true;
        // an A/B arm with the host attention does not register the attention context at all
        const AttnFa& fa = types_[l]->gemm_block.attn_fa;
        if (attn_fa_on_)
            for (const auto& [rows, k] : fa.kernels) wanted[k] = true;
        if (attn_fa_on_ && attn_prep_on_ && fa.has_prep()) wanted[fa.prep_kernel] = true;
        if (qwen_prompt_fa_on_)
            for (const auto& [rows, k] : types_[l]->gemm_block.qwen_prompt_fa) wanted[k] = true;
        // 0167/#32: the GEMM-route block's 5 GEMM kernels, plus its attn_kernel
        // (the attention half, driven directly by Core rather than via a
        // Step -- see manifest.hpp's GemmBlockProgram; a layer type with its
        // own sliding window names its own, e.g. Gemma 3's dxB_local) which
        // the manifest parser already required to exist whenever gemm_block
        // is present.
        for (const auto& s : types_[l]->gemm_block.program) wanted[s.kernel] = true;
        for (const auto& s : types_[l]->gemm_block.shared_program) wanted[s.kernel] = true;
        for (const auto& s : types_[l]->gemm_block.ffn_program) wanted[s.kernel] = true;
        for (const auto& entry : types_[l]->gemm_block.low_kernels) wanted[entry.second] = true;
        if (types_[l]->gemm_block.t && types_[l]->gemm_block.kind == "dense") wanted[types_[l]->gemm_block.attn_kernel] = true;
        if (attn_wide_loaded() && types_[l]->gemm_block.attn_wide.present()) wanted[types_[l]->gemm_block.attn_wide.kernel] = true;
        if (!types_[l]->gemm_block.moe_kernel.empty()) wanted[types_[l]->gemm_block.moe_kernel] = true;
        for (const auto& [slots, k] : types_[l]->gemm_block.moe_batch.kernels) wanted[k] = true;
        for (const auto& [rows, k] : types_[l]->gemm_block.attn_block.kernels_s) wanted[k] = true;
        for (const auto& [rows, k] : types_[l]->gemm_block.attn_block.kernels_pv) wanted[k] = true;
        for (const auto& [rows, k] : types_[l]->gemm_block.attn_block.kernels_shl) wanted[k] = true;
    }
    for (const auto& s : w_->tail) wanted[s.kernel] = true;
    // OPEN-PREFILL-GPTOSS: GPT-OSS's own block route, on unless OFLM_OPEN_GPTOSS_PREFILL=0
    if (w_->gptoss.present()) {
        const char* env = std::getenv("OFLM_OPEN_GPTOSS_PREFILL");
        gp_on_ = !(env && std::string(env) == "0");
        if (gp_on_)
            for (const GptossGemm* g : {&w_->gptoss.qkv, &w_->gptoss.o, &w_->gptoss.glu, &w_->gptoss.down,
                                        &w_->gptoss.glu_small, &w_->gptoss.down_small})
                if (!g->kernel.empty()) wanted[g->kernel] = true;
        if (gp_on_ && w_->gptoss.fa.present()) {
            const char* fe = std::getenv("OFLM_OPEN_GPTOSS_ATTN");
            gp_fa_on_ = !(fe && std::string(fe) == "host");
            gp_fa_mode_ = fe && std::string(fe) == "full" ? 1 : fe && std::string(fe) == "window" ? 2 : 0;
            if (gp_fa_on_)
                for (const auto& [rows, k] : w_->gptoss.fa.kernels) wanted[k] = true;
        }
    }
    // OPEN-VERIFY-ROWS-QWEN36MOE: two more hardware contexts, so only on request (cfg_.verify or OFLM_OPEN_VERIFY=1)
    std::set<std::string> verify_kerns;
    const char* ve = std::getenv("OFLM_OPEN_VERIFY");
    bool verify_avail = nl_ > 0;
    for (int l = 0; l < nl_; ++l) verify_avail = verify_avail && types_[l]->verify.rows;
    if ((ve && std::string(ve) == "1") || (cfg_.verify && verify_avail)) {
        for (const auto& [tn, lt] : w_->layer_types)
            if (lt.verify.rows) {
                if (verify_rows_ && verify_rows_ != lt.verify.rows)
                    throw std::runtime_error("open_qwen36: the layer types' verify passes disagree on their rows");
                verify_rows_ = lt.verify.rows;
                for (const auto& s : lt.verify.program) verify_kerns.insert(s.kernel);
            }
        for (int l = 0; l < nl_; ++l)
            if (!types_[l]->verify.rows) throw std::runtime_error("open_qwen36: OFLM_OPEN_VERIFY=1, but layer " +
                                                                std::to_string(l) + " has no verify pass");
        verify_on_ = verify_rows_ > 0;
        for (const auto& s : w_->verify_tail) verify_kerns.insert(s.kernel);
        // narrower passes every layer has, with their tails: three more hardware contexts at most; OFLM_OPEN_VERIFY_NARROW=0 skips them
        const char* vn = std::getenv("OFLM_OPEN_VERIFY_NARROW");
        if (verify_on_ && !(vn && std::string(vn) == "0"))
            for (const auto& [rows, tail] : w_->verify_narrow_tails) {
                bool all = true;
                for (int l = 0; l < nl_ && all; ++l) {
                    bool has = false;
                    for (const auto& v : types_[l]->verify_narrow) has = has || v.rows == rows;
                    all = has;
                }
                if (!all || rows >= verify_rows_) continue;
                verify_narrow_rows_.push_back(rows);
                for (const auto& s : tail) verify_kerns.insert(s.kernel);
                for (const auto& [tn, lt] : w_->layer_types)
                    for (const auto& v : lt.verify_narrow)
                        if (v.rows == rows)
                            for (const auto& s : v.program) verify_kerns.insert(s.kernel);
            }
        for (const auto& n : verify_kerns) wanted[n] = true;
    }
    if (rows_l()) {
        wanted[w_->rows.kernel] = true;
        wanted[w_->rows.head] = true;
        if (cfg_.draft && !w_->rows.lora_kernel.empty()) wanted[w_->rows.lora_kernel] = true;
    }
    for (const auto& [name, d] : w_->kernels)
        if (wanted.count(name)) load_kernel(name, d);
    for (const auto& n : verify_kerns) kerns_.at(n).verify = true;
    // a kind's position table can be narrower than the layout's (the 12B: 2048 global, 4096 sliding)
    for (int l = 0; l < nl_; ++l)
        for (const auto& s : types_[l]->program) {
            auto k = kerns_.find(s.kernel);
            if (k == kerns_.end() || k->second.patch != "attnpos") continue;
            for (const auto& a : s.args) {
                auto g = w_->per_row_globals.find(a);
                if (g != w_->per_row_globals.end()) k->second.geom.ptab_row = g->second.per_row;
            }
        }
    logits_host_.assign(w_->vocab, 0.f);

    // 0167/#32: the GEMM-route block size every loaded layer type agrees on.
    // Disagreement (a mixed dense_local/dense manifest where only one carries
    // a gemm_block program) or no gemm_block program anywhere both read as
    // "unsupported" (0), never a guess at which layer type's T applies --
    // step_gemm_block() refuses. gemm_block_t_ == 0 is not an error (most
    // kernel sets have no gemm_block program), but it silently means every
    // prefill runs one token at a time even on a model that DOES have one, if
    // the kernel_dir actually loaded is a stale copy without it
    // (Engine::find_kernels() prefers <model>/open_kernels over
    // OFLM_OPEN_KERNELS_DIR/OFLM_XCLBIN_PATH -- this project lost real time to
    // exactly that before this log line existed).
    gemm_block_t_ = nl_ > 0 ? types_[0]->gemm_block.t : 0;
    for (int l = 1; l < nl_; ++l)
        if (types_[l]->gemm_block.t != gemm_block_t_) { gemm_block_t_ = 0; break; }
    log("block prefill route: T = " + std::to_string(gemm_block_t_) +
        (gemm_block_t_ ? (prefill_route_.empty() ? "" : " (" + prefill_route_ + ")")
                       : " (no gemm_block program in this kernel set, or its layer types disagree)"));
    if (w_->gptoss.present()) {
        if (const char* env = std::getenv("OFLM_OPEN_GPTOSS_HILO")) gp_hilo_ = std::string(env) != "0";
        gp_hilo_x_ = gp_hilo_;
        if (const char* env = std::getenv("OFLM_OPEN_GPTOSS_HILO_EXPERTS")) gp_hilo_x_ = std::string(env) != "0";
        log(std::string("gpt-oss block prefill: ") +
            (gp_on_ ? std::string(gp_hilo_ ? "attention hi + lo, " : "") + (gp_hilo_x_ ? "experts hi + lo, " : "") : "") +
            (gp_on_ ? "T = " + std::to_string(w_->gptoss.t) + " (q|k|v, o on gemm_bfp16; experts on their MXFP4 GEMM; attention on " +
                          (gp_fa_on_ ? "the NPU, windows to " + std::to_string(w_->gptoss.fa.l_max) + " rows" : "the host") + ")"
                    : "off (OFLM_OPEN_GPTOSS_PREFILL=0)"));
    }
    // the token-batched expert kernel: every stream's slot count must be what the manifest says
    if (const char* env = std::getenv("OFLM_OPEN_MOE_BATCH")) moe_batch_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_BLOCK")) attn_block_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_LAYER_MAJOR")) layer_major_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_STAGE_MAJOR")) stage_major_on_ = std::string(env) != "0";
    for (const auto* type : types_)
        if (!type->gemm_block.low_kernels.empty()) {
            // Stage-major submits raw GEMMs and would bypass the four-product sum.
            stage_major_on_ = false;
            log("paired prefill projections: block-at-a-time dispatch within each layer");
            break;
        }
    if (const char* env = std::getenv("OFLM_OPEN_GELU32")) gelu32_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_ATTN_SHL")) attn_shl_on_ = std::string(env) != "0";
    pipe_log_ = std::getenv("OFLM_OPEN_PIPE_LOG") != nullptr;
    if (const char* env = std::getenv("OFLM_OPEN_DENSE_LAYER_MAJOR")) dense_layer_major_ = std::string(env) != "0";
    dispatch_log_ = std::getenv("OFLM_OPEN_DISPATCH_LOG") != nullptr;
    // OFLM_OPEN_PROFILE=<path>: per-layer accounting as JSONL. Measurement only, and off unless
    // asked for; an open failure is reported once and leaves the run untouched.
    if (const char* env = std::getenv("OFLM_OPEN_PROFILE")) {
        profile_ = std::fopen(env, "w");
        if (profile_) log("layer profile: " + std::string(env));
        else std::fprintf(stderr, "open_qwen36: cannot open OFLM_OPEN_PROFILE=%s; profiling off\n", env);
    }
    // How many sequential steps to profile. A prefill of N tokens is N steps and a decode loop
    // is one per generated id, so the default covers a short prompt and stops; 0 is legal and
    // profiles only the block routes.
    if (const char* env = std::getenv("OFLM_OPEN_PROFILE_STEPS")) {
        const std::string spec(env);
        const size_t colon = spec.find(':');
        if (colon != std::string::npos) {
            // "prefill:N" or "decode:N": only the named phase is profiled, so a
            // sequential prompt cannot consume a decode budget.
            const std::string phase = spec.substr(0, colon);
            profile_steps_left_ = std::atoi(spec.c_str() + colon + 1);
            if (phase == "decode") {
                // Prompt steps must not consume the budget: hold it until the generation loop.
                profile_decode_only_ = true;
                profile_steps_requested_ = profile_steps_left_;
                profile_steps_left_ = 0;
            }
            else if (phase == "prefill") profile_decode_only_ = false;
            else throw std::runtime_error("open_qwen36: OFLM_OPEN_PROFILE_STEPS phase must be prefill or decode");
        } else {
            profile_steps_left_ = std::atoi(env);
        }
    } else if (profile_) {
        profile_steps_left_ = 8;
    }
    if (const char* env = std::getenv("OFLM_OPEN_FOLD_DEDUP_INPUT_SPLIT"))
        fold_dedup_input_split_ = std::string(env) == "1";
    // OFLM_OPEN_FOLD_PROFILE: exclusive host-fold accounting. Opt-in, measurement only;
    // unset leaves the sink null. Arithmetic and dispatch scheduling are unchanged.
    if (const char* env = std::getenv("OFLM_OPEN_FOLD_PROFILE")) {
        fold_profile_ = std::fopen(env, "w");
        fold_profiler_.attach(fold_profile_);
        if (fold_profile_) log("host fold profile: " + std::string(env));
        else std::fprintf(stderr, "open_qwen36: cannot open OFLM_OPEN_FOLD_PROFILE=%s; fold profiling off\n", env);
    }
    // Stage 2.5 Gate A: per-dxB-dispatch phase CSV (layer,pos,patch,prep,submit,wait,read).
    // Measurement only; off (and free) unless the env names a file.
    if (const char* env = std::getenv("OFLM_OPEN_DXB_LOG")) {
        dxb_log_ = std::fopen(env, "w");
        if (dxb_log_) {
            std::fprintf(dxb_log_, "kind,layer,pos,patch_ms,prep_ms,submit_ms,wait_ms,read_ms\n");
            log("dxB phase log: " + std::string(env));
        }
    }
    // Stage 2.5 Gate B: opt-in host attention for the dense block route.
    if (const char* env = std::getenv("OFLM_OPEN_HOST_ATTN")) host_attn_on_ = std::string(env) != "0";
    if (const char* env = std::getenv("OFLM_OPEN_HOST_ATTN_DECODE")) host_attn_decode_on_ = std::string(env) != "0";
    // OPEN-HOST-ATTN-GUARD: refuse at load, not on the first dispatch, and keep Auto off the host route
    host_attn_refusal_ = man_.host_attention_refusal();
    if ((host_attn_on_ || host_attn_decode_on_) && !host_attn_refusal_.empty())
        throw std::runtime_error("open_qwen36: OFLM_OPEN_HOST_ATTN / OFLM_OPEN_HOST_ATTN_DECODE: " + host_attn_refusal_);
    // OPEN-PREFILL-HOST-ATTN: the plain dense shape runs layer-major with host or attn_fa attention unless
    // OFLM_OPEN_HOST_ATTN=0 (or the dense layer-major schedule is off), which keeps the block-major dxB route
    {
        const char* env = std::getenv("OFLM_OPEN_HOST_ATTN");
        fa_route_ = !(env && std::string(env) == "0") && host_attn_refusal_.empty() && dense_fa_fits();
        attn_fa_on_ = attn_fa_on_ && fa_route_ && types_[0]->gemm_block.attn_fa.present();
    }
    if (fa_route_ && attn_fa_on_)
        log("gemm-block attention: NPU (attn_fa: scores, causal mask, softmax and both products in one dispatch a "
            "block; OFLM_OPEN_ATTN_FA=0 takes it to the host)");
    else if (fa_route_ || host_attn_on_)
        log("gemm-block attention: HOST (plain dense shape: no qk-norm, window or gate; "
            "geometry checked against the manifest)");
    if (fa_route_ && attn_fa_on_ && attn_prep_on_ && types_[0]->gemm_block.attn_fa.has_prep() &&
        types_[0]->gemm_block.program[0].fmt == "bfp16")
        log("gemm-block prep: NPU on a bfp16 qkv step (rope, Q pack and the KV-cache write as a stream of the attention "
            "context; OFLM_OPEN_PREFILL_PREP=0 puts them back on the host)");
    // the 4-step glu route has no block-major twin
    for (const auto& t : types_)
        if (t->gemm_block.program.size() == 4 && !fa_route_)
            throw std::runtime_error("open_qwen36: this kernel set's prefill route is gate|up through the glu epilogue "
                                     "(OPEN-PREFILL-BFP16-FFN), which runs on the layer-major attn_fa / host-attention "
                                     "route only, and that route is off (OFLM_OPEN_HOST_ATTN=0, OFLM_OPEN_LAYER_MAJOR=0, "
                                     "OFLM_OPEN_STAGE_MAJOR=0 or OFLM_OPEN_DENSE_LAYER_MAJOR=0); pick another --prefill-mode");
    // Stage 2.6 Gate B: opt-in host DECODE route -- the whole decode step through
    // the 2.5 gemm-block chain at T=1 (host attention forced for those calls
    // only) instead of the fused per-layer dx dispatch. Decode-only: the
    // gemm-block prefill route's own selector stays OFLM_OPEN_HOST_ATTN.
    if (host_attn_decode_on_)
        log("decode route: HOST (OFLM_OPEN_HOST_ATTN_DECODE=1; the 2.5 gemm-block chain at T=1 "
            "with host attention; the NPU GEMMs run padded at the kernel set's compiled T)");
    // Stage 2.7 Gate A: the runtime decode route selector. The env above only
    // picks the INITIAL route (compat/debug); set_decode_route() overrides it
    // at any moment, which is what the one-process mid-stream switch needs.
    // Stage 2.10 P6: with k2 promoted into FAST_ATTENTION (the stage 2.9
    // measurement: decode slope 1.488 -> 0.0251 ms/position-token, 59.2x), the
    // fast NPU route wins at every measured window -- 65 ms at position 512
    // against the ~1073 ms host floor, 463.7 ms at 16382 against the host
    // curve's ~3.2 s and the slow path's ~24.5 s -- so Auto is NPU-first
    // throughout the validated 0-16383 window and the 2.6 crossover thresholds
    // (896 default / 640 at <= 4 OMP threads) are dead. Host stays the explicit
    // oracle/fallback route; windows beyond 16K need a re-derived crossover
    // after 32K/64K measurements. OFLM_DECODE_AUTO_THRESHOLD still forces the
    // old position split for experiments.
    decode_route_ = host_attn_decode_on_ ? DecodeRoute::Host : DecodeRoute::Npu;
    decode_auto_threshold_ = std::numeric_limits<size_t>::max();
    if (const char* env = std::getenv("OFLM_DECODE_AUTO_THRESHOLD"))
        decode_auto_threshold_ = static_cast<size_t>(std::strtoull(env, nullptr, 10));
    log("decode route selector: runtime (npu|host|auto; initial " + decode_route_at(0) +
        ", auto npu-first [fast attention promoted, stage 2.10;"
        " OFLM_DECODE_AUTO_THRESHOLD forces a position split])");
    moe_redispatch_ = std::getenv("OFLM_OPEN_MOE_REDISPATCH") != nullptr;
    route_check_ = std::getenv("OFLM_ROUTE_CHECK") != nullptr;
    if (const char* env = std::getenv("OFLM_OPEN_ROUTE_SENTINEL")) route_sentinel_ = std::atoi(env) != 0;
    if (const char* env = std::getenv("OFLM_OPEN_READ_FENCE")) g_read_fence = std::atoi(env) != 0;
    if (const char* env = std::getenv("OFLM_OPEN_STEP_TRACE")) step_trace_ = std::atoi(env);
    if (const char* env = std::getenv("OFLM_OPEN_LAYER_NAN")) layer_nan_ = std::atoi(env) != 0;
    if (const char* env = std::getenv("OFLM_OPEN_SPIN_US")) spin_us_ = std::atoi(env);
    // OPEN-DECODE-PIPELINE. Level 1 keeps the next layer's first dispatch in flight behind
    // this layer's last one only when the two share a hardware context; level 2 crosses
    // contexts as well (see step_impl for the ordering invariant and what proves it).
    submit_ahead_ = 1;
    if (const char* env = std::getenv("OFLM_OPEN_SUBMIT_AHEAD")) submit_ahead_ = std::atoi(env);
    if (const char* env = std::getenv("OFLM_OPEN_SHARED_OVERLAP")) shared_overlap_ = std::atoi(env) != 0;
    recover_lost_ = std::getenv("OFLM_OPEN_NO_RECOVER") == nullptr;
    if (const char* env = std::getenv("OFLM_OPEN_FORCE_RECOVER")) force_recover_at_ = std::strtoull(env, nullptr, 10);
    if (submit_ahead_ >= 2)
        std::fprintf(stderr, "open_qwen36: WARNING: OFLM_OPEN_SUBMIT_AHEAD=2 queues a dispatch from a second "
                             "hardware context while the first still has one in flight, and this HANGS the array "
                             "(ERT state 8 on the next ax dispatch, twice in two runs). It is kept only as the "
                             "probe that established that; use 1.\n");
    log(std::string("decode route: ") +
        (submit_ahead_ <= 0 ? "serial dispatches (OFLM_OPEN_SUBMIT_AHEAD=0)"
                            : submit_ahead_ == 1 ? "submit-ahead within a hardware context"
                                                 : "submit-ahead across hardware contexts (UNSAFE)") +
        (step_trace_ ? ", step trace on" : "") +
        (spin_us_ > 0 ? ", polling " + std::to_string(spin_us_) + " us before blocking on a dispatch" : ""));
    bool any_batch = false;
    for (int l = 0; l < nl_; ++l)
        for (const auto& [slots, k] : types_[l]->gemm_block.moe_batch.kernels) {
            any_batch = true;
            if (kerns_.at(k).slots != slots)
                throw std::runtime_error("open_qwen36: " + k + " carries " + std::to_string(kerns_.at(k).slots) +
                                         " expert slots, the manifest says " + std::to_string(slots));
        }
    bool any_moe = false;
    for (const auto& t : types_) any_moe = any_moe || !t->gemm_block.moe_kernel.empty();
    if (gemm_block_t_ && any_moe)
        log(std::string("token-batched expert kernel: ") +
            (any_batch ? (moe_batch_on_ ? "on" : "off (OFLM_OPEN_MOE_BATCH=0)") : "not in this kernel set (mx per token)"));
    bool any_attn = false, any_dense = false;
    for (const auto& t : types_) {
        any_attn = any_attn || t->gemm_block.attn_block.present();
        any_dense = any_dense || t->gemm_block.kind == "dense";
    }
    bool any_fa256 = false;
    for (const auto& t : types_) any_fa256 = any_fa256 || (t->gemm_block.kind == "full" && t->gemm_block.attn_fa.present());
    if (gemm_block_t_ && any_fa256)
        log(std::string("full-attention block attention: ") +
            (fa256_on_ ? "attn_fa256 (scores, causal mask, softmax and both products in one dispatch a block, K and V "
                         "from the cache on the device; OFLM_OPEN_ATTN_FA=0 takes it to the attention products)"
                       : "attention products (OFLM_OPEN_ATTN_FA=0)"));
    if (gemm_block_t_ && !fa_route_)
        log(std::string("block attention on the NPU: ") +
            (any_attn ? (attn_block_on_ ? "on" : "off (OFLM_OPEN_ATTN_BLOCK=0)")
                      : any_dense ? "not in this kernel set (one dxB dispatch a token)"
                                  : "not in this kernel set (attention on the host)"));
    if (gemm_block_t_ && types_[0]->gemm_block.kind == "gemma4")
        log(std::string("gemma4 block attention: ") + (types_[0]->gemm_block.attn_wide.present()
                ? (attn_wide_mode_ == 1 ? "fa_wide on the NPU (OFLM_OPEN_ATTN_WIDE=1)" : attn_wide_mode_ == 0 ? "the host (OFLM_OPEN_ATTN_WIDE is set to neither auto nor 1)"
                   : attn_wide_loaded() ? "the host up to " + std::to_string(attn_wide_after_) + " tokens, fa_wide on the NPU past them (auto, the default; OFLM_OPEN_ATTN_WIDE=1 forces fa_wide, anything else but auto the host)"
                   : "the host (auto picks fa_wide only on a model with per-layer inputs)") : "the host (no fa_wide in this set)"));
    if (gemm_block_t_)
        log(std::string("prefill schedule: ") +
            (fa_route_
                 ? std::string("layer-major (the whole prompt through each layer), stage-major inside it (each GEMM step"
                               " over every block, attention per block on ") + (attn_fa_on_ ? "attn_fa)" : "the host)")
             : dense_staged_ok()
                 ? std::string("layer-major (the whole prompt through each layer), step-major inside it (each GEMM and"
                               " the attention products over every block, the host's work under the next dispatch)")
             : dense_layer_major_ok()
                 ? std::string("layer-major (the whole prompt through each layer), stage-major inside it (every block's"
                               " qkv3, then their attention, then the rest: two context switches a layer)")
             : layer_major_ok() ? std::string(any_moe ? "layer-major (the whole prompt through each layer, one MoE pass a layer)"
                                                    : "layer-major (the whole prompt through each layer)") +
                                    (stage_major_on_ ? ", stage-major inside it (the next block's GEMM overlaps the host)"
                                                     : ", block at a time inside it (OFLM_OPEN_STAGE_MAJOR=0)")
                              : std::string(!layer_major_on_ ? "block-major (OFLM_OPEN_LAYER_MAJOR=0)"
                                            : dense_layer_major_ == 0 ? "block-major (OFLM_OPEN_DENSE_LAYER_MAJOR=0)"
                                                                      : "block-major (a MoE kind's or Gemma 4's layer types only)")));
}

bool Core::layer_major_ok() const { return gp_on_ || moe_layer_major_ok() || fa_route_ || dense_layer_major_ok(); }

bool Core::layer_major_preferred() const {
    layer_major::Facts f;
    f.capable = layer_major_ok();
    // What made layer-major worth having is ONE expert pass a layer: the whole prompt goes
    // through the layer before the next one, so a routed expert's ~2 MB streams once per
    // layer instead of once per 256-token block.
    for (int l = 0; l < nl_; ++l)
        if (!types_[l]->gemm_block.moe_kernel.empty() ||
            !types_[l]->gemm_block.moe_batch.kernels.empty()) {
            f.has_routed_experts = true;
            break;
        }
    // No routed experts: the block loop is the better schedule, but only take it where that
    // was actually MEASURED -- the Qwen3.8-27B recipe declares `block_loop_preferred`, and a
    // set that does not declare it keeps the layer-major it shipped with.
    f.block_loop_preferred = man_.block_loop_preferred;
    // The decision itself is a pure function, so it can be tested without a device.
    return layer_major::preferred(layer_major::from_environment(), f);
}


bool Core::dense_fa_fits() const {
    if (!layer_major_on_ || !stage_major_on_ || host_attn_decode_on_ || dense_layer_major_ == 0 || !gemm_block_t_ ||
        nl_ == 0)
        return false;
    const size_t hd = w_->hf_config_check.contains("head_dim") ? w_->hf_config_check.at("head_dim").get<size_t>() : 0;
    if (hd == 0 || hd % 8 || w_->rotary_dim != hd) return false;
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        const GemmBlockProgram& gb = lt.gemm_block;
        if (gb.kind != "dense" || gb.t != gemm_block_t_ || gb.attn_block.present() || gb.sandwich || gb.act != "silu")
            return false;
        const auto k = w_->kernels.find(gb.attn_kernel);
        if (k == w_->kernels.end() || k->second.window != 0) return false;
        for (const PackOp& op : lt.consts)
            if (op.tensor.find("q_norm.weight") != std::string::npos || op.tensor.find("k_norm.weight") != std::string::npos)
                return false;
        for (const Step& st : gb.program)
            if (st.op != "run" || st.split || st.args.size() != 3) return false;
    }
    return true;
}

bool Core::moe_layer_major_ok() const {
    if (!layer_major_on_ || !gemm_block_t_) return false;
    for (int l = 0; l < nl_; ++l) {
        const std::string& kind = types_[l]->gemm_block.kind;
        if (kind != "linear" && kind != "full") return false;
    }
    return nl_ > 0;
}

bool Core::dense_layer_major_ok() const {
    if (fa_route_ || !layer_major_on_ || !gemm_block_t_ || dense_layer_major_ == 0 || nl_ == 0) return false;
    bool gated = true;     // the families this schedule has been held to the block-major one on
    for (int l = 0; l < nl_; ++l) {
        const GemmBlockProgram& gb = types_[l]->gemm_block;
        if (gb.kind != "dense" || gb.gemm == "dit" || gb.t != gemm_block_t_) return false;
        // qkvnorm_rope: Gemma 4; rope: the dense GGUF view's Llama route (MiniCPM5-2B, 2026-11-11: every prefill logit
        // byte-identical to the block-major schedule, about 1.4x faster on the bfp16 route)
        gated = gated && attn_block_on_ && gb.attn_block.present() &&
                (gb.attn_block.prep == "qkvnorm_rope" || gb.attn_block.prep == "rope" ||
                 (qwen_prompt_fa_on_ && !gb.qwen_prompt_fa.empty()));
    }
    return dense_layer_major_ == 1 || gated;
}

Core::~Core() {
    if (dxb_log_) {                      // Stage 2.5 Gate A phase log
        std::fflush(dxb_log_);
        std::fclose(dxb_log_);
        dxb_log_ = nullptr;
    }
    if (profile_) {
        std::fflush(profile_);
        std::fclose(profile_);
        profile_ = nullptr;
    }
    if (fold_profile_) {
        std::fflush(fold_profile_);
        std::fclose(fold_profile_);
        fold_profile_ = nullptr;
    }
}

// ---- OFLM_OPEN_PROFILE: the per-layer rows, taken as differences of the accounting the
// engine already keeps. `kind` / `layer` are the manifest's layer type and index; the row
// carries every StepTiming column that layer moved, so a stage's cost is answerable per
// layer instead of per prompt.
static LayerTiming diff_timing(const StepTiming& a, const StepTiming& b, const char* kind, int layer) {
    LayerTiming r;
    r.kind = kind;
    r.layer = layer;
    r.total_ms = b.total_ms - a.total_ms;
    r.gemm_ms = b.part0_ms - a.part0_ms;
    r.host_ms = b.part1_ms - a.part1_ms;
    r.per_token_ms = b.route_ms - a.route_ms;
    r.lmhead_ms = b.lmhead_ms - a.lmhead_ms;
    r.mid_ms = b.mid_ms - a.mid_ms;
    r.dn_conv_ms = b.dn_conv_ms - a.dn_conv_ms;
    r.dn_rule_ms = b.dn_rule_ms - a.dn_rule_ms;
    r.attn_ms = b.attn_ms - a.attn_ms;
    r.prenorm_ms = b.prenorm_ms - a.prenorm_ms;
    r.gemm_tile_ms = b.gemm_tile_ms - a.gemm_tile_ms;
    r.gemm_tr_ms = b.gemm_tr_ms - a.gemm_tr_ms;
    r.tail_ms = b.tail_ms - a.tail_ms;
    r.state_ms = b.state_ms - a.state_ms;
    r.sync_ms = b.sync_ms - a.sync_ms;
    r.shared_ms = b.shared_ms - a.shared_ms;
    r.setup_ms = b.setup_ms - a.setup_ms;
    r.qkv_scatter_ms = b.qkv_scatter_ms - a.qkv_scatter_ms;
    r.moe_prep_ms = b.moe_prep_ms - a.moe_prep_ms;
    r.moe_patch_ms = b.moe_patch_ms - a.moe_patch_ms;
    r.moe_run_ms = b.moe_run_ms - a.moe_run_ms;
    r.moe_read_ms = b.moe_read_ms - a.moe_read_ms;
    // Host-observed submit-to-completion intervals include queueing and can overlap.
    // This is not device execution time or a measure of NPU utilization.
    r.dispatch_ms = b.dispatch_ms - a.dispatch_ms;
    return r;
}

void Core::profile_begin(const char* what, size_t tokens, size_t blocks) {
    if (!profile_) return;
    profile_what_ = what;
    profile_tokens_ = tokens;
    profile_blocks_ = blocks;
    profile_position_ = pos_;
    profile_rows_.clear();
    profile_base_ = timing_;
    profile_pending_ = -1;
    profile_active_ = true;
    profile_t0_ = std::chrono::steady_clock::now();
    if (profile_first_) {
        profile_first_ = false;
        std::fprintf(profile_, "{\"record\":\"header\",\"version\":1,\"family\":\"%s\",\"spec_hash\":\"%s\","
                               "\"layers\":%d}\n",
                     man_.family.c_str(), man_.spec_hash.c_str(), nl_);
    }
}

void Core::profile_layer(const char* kind, int layer) {
    if (!profile_active_) return;
    LayerTiming r = diff_timing(profile_base_, timing_, kind, layer);
    const auto now = std::chrono::steady_clock::now();
    r.wall_ms = ms_since(profile_t0_);
    profile_t0_ = now;
    profile_rows_.push_back(r);
    profile_base_ = timing_;
}

// The rows are closed at the TOP of a schedule's layer loop rather than after the layer
// call: the layer call is an anchor other tools patch against, and a hook placed between it
// and the loop's closing brace changes the text they look for. Nothing about the timing
// changes -- the wall and the accounting are still measured between two boundaries.
void Core::profile_switch(int layer) {
    if (!profile_active_) return;
    if (profile_pending_ >= 0) profile_layer(types_[profile_pending_]->name.c_str(), profile_pending_);
    profile_pending_ = layer;
    profile_t0_ = std::chrono::steady_clock::now();
}

void Core::profile_close() {
    if (!profile_active_) return;
    if (profile_pending_ >= 0) profile_layer(types_[profile_pending_]->name.c_str(), profile_pending_);
    profile_pending_ = -1;
}

void Core::profile_end() {
    if (!profile_active_) return;
    profile_active_ = false;
    // The request line carries the whole request and the parts that belong to no layer:
    // `embed_ms` and `patch_ms` are the token's own prologue on the sequential route, and
    // `residue_ms` is whatever the layer rows do not account for, so nothing is absorbed.
    double layer_wall = 0;
    for (const LayerTiming& r : profile_rows_) layer_wall += r.wall_ms;
    std::fprintf(profile_, "{\"record\":\"request\",\"what\":\"%s\",\"tokens\":%zu,\"blocks\":%zu,\"position\":%d,"
                           "\"total_ms\":%.3f,\"gemm_ms\":%.3f,\"host_ms\":%.3f,\"per_token_ms\":%.3f,"
                           "\"lmhead_ms\":%.3f,\"setup_ms\":%.3f,\"embed_ms\":%.3f,\"patch_ms\":%.3f,"
                           "\"dispatch_ms\":%.3f,\"layer_wall_ms\":%.3f,\"residue_ms\":%.3f,"
                           "\"layers\":%zu}\n",
                 profile_what_.c_str(), profile_tokens_, profile_blocks_, profile_position_, timing_.total_ms, timing_.part0_ms,
                 timing_.part1_ms, timing_.route_ms, timing_.lmhead_ms, timing_.setup_ms, timing_.embed_ms,
                 timing_.patch_ms, timing_.dispatch_ms, layer_wall, timing_.total_ms - layer_wall,
                 profile_rows_.size());
    for (const LayerTiming& r : profile_rows_)
        std::fprintf(profile_,
                         "{\"record\":\"layer\",\"what\":\"%s\",\"kind\":\"%s\",\"layer\":%d,\"wall_ms\":%.3f,"
                         "\"total_ms\":%.3f,"
                     "\"gemm_ms\":%.3f,\"host_ms\":%.3f,\"per_token_ms\":%.3f,\"lmhead_ms\":%.3f,"
                     "\"mid_ms\":%.3f,\"dn_conv_ms\":%.3f,\"dn_rule_ms\":%.3f,\"attn_ms\":%.3f,"
                     "\"prenorm_ms\":%.3f,\"gemm_tile_ms\":%.3f,\"gemm_tr_ms\":%.3f,\"tail_ms\":%.3f,"
                     "\"state_ms\":%.3f,\"sync_ms\":%.3f,\"shared_ms\":%.3f,\"setup_ms\":%.3f,"
                     "\"qkv_scatter_ms\":%.3f,\"moe_prep_ms\":%.3f,\"moe_patch_ms\":%.3f,"
                     "\"moe_run_ms\":%.3f,\"moe_read_ms\":%.3f,\"dispatch_ms\":%.3f}\n",
                     profile_what_.c_str(), r.kind, r.layer, r.wall_ms, r.total_ms, r.gemm_ms, r.host_ms,
                     r.per_token_ms, r.lmhead_ms, r.mid_ms, r.dn_conv_ms, r.dn_rule_ms, r.attn_ms,
                     r.prenorm_ms, r.gemm_tile_ms, r.gemm_tr_ms, r.tail_ms, r.state_ms, r.sync_ms,
                     r.shared_ms, r.setup_ms, r.qkv_scatter_ms, r.moe_prep_ms, r.moe_patch_ms,
                     r.moe_run_ms, r.moe_read_ms, r.dispatch_ms);
    std::fflush(profile_);
    profile_rows_.clear();
}

xrt::hw_context& Core::context(const std::string& name) {
    auto it = ctxs_.find(name);
    if (it != ctxs_.end()) return *it->second;
    fs::path p = fs::path(cfg_.kernel_dir) / w_->contexts.at(name);
    // Manifest paths use forward slashes, which extended Windows paths do not accept.
    p.make_preferred();
    if (!fs::exists(p)) throw std::runtime_error("open_qwen36: missing kernel " + p.string());
    xrt::xclbin xcl(p.string());
    auto uuid = dev_->register_xclbin(xcl);
    std::unique_ptr<xrt::hw_context> ctx;
    // amdxdna priority: 0x200 normal, 0x180 high; at normal another process's NPU work can hang a full queue (F-0185)
    if (const char* pr = std::getenv("OFLM_OPEN_CTX_PRIORITY"))
        ctx = std::make_unique<xrt::hw_context>(*dev_, uuid, xrt::hw_context::qos_type{{"priority", static_cast<uint32_t>(std::strtoul(pr, nullptr, 0))}});
    else
        ctx = std::make_unique<xrt::hw_context>(*dev_, uuid);
    return *(ctxs_[name] = std::move(ctx));
}

void Core::rebuild_context(const std::string& c) {
    // a new context made after the old one was freed hung on its first dispatch, so the old one is kept
    for (auto& [n, kk] : kerns_)
        if (kk.ctx == c) dead_kerns_.push_back(std::move(kk.k));
    dead_ctxs_.push_back(std::move(ctxs_.at(c)));
    ctxs_.erase(c);
    // an instruction BO made for the old kernel completes as a no-op on the new context
    auto fresh = [this](std::unique_ptr<xrt::bo>& b, xrt::kernel& nk) {
        if (!b) return;
        auto nb = std::make_unique<xrt::bo>(*dev_, b->size(), xrt::bo::flags::cacheable, nk.group_id(1));
        std::memcpy(nb->map<void*>(), b->map<void*>(), b->size());
        nb->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        b = std::move(nb);
    };
    for (auto& [n, kk] : kerns_)
        if (kk.ctx == c) {
            kk.k = std::make_unique<xrt::kernel>(context(c), "MLIR_AIE");
            fresh(kk.instr, *kk.k);
            fresh(kk.instr_alt, *kk.k);
        }
}

void Core::snapshot_state(int l) {
    Snap& s = snap_[l & 1];
    const LayerType& lt = *types_[l];
    if (lt.state_kind != "kv") {
        read_back(state_[l], lt.state_bytes, 0);
        const uint8_t* m = state_[l].map<uint8_t*>();
        s.state.assign(m, m + lt.state_bytes);
    } else {
        s.state.clear();
    }
    s.state_layer = l;
    s.xres_layer = -1;
}

void Core::snapshot_xres(int l) {
    Snap& s = snap_[l & 1];
    if (s.state_layer != l) snapshot_state(l);
    xrt::bo& xr = buffer("xres", 0);
    read_back(xr, w_->hidden * 4, 0);
    const uint8_t* m = xr.map<uint8_t*>();
    s.xres.assign(m, m + w_->hidden * 4);
    s.xres_layer = l;
}

// lx1 alone hangs on a fresh context (it needs lx0's tile state), so the whole layer runs again from its snapshot
void Core::redo_layer(int l, bool with_shared) {
    const std::vector<Step>& prog = types_[l]->program;
    for (int attempt = 0; lost_layer_ == l; ++attempt) {
        if (attempt == 2)
            throw std::runtime_error("open_qwen36: layer " + std::to_string(l) +
                                     " lost its routed dispatch on a new hardware context too");
        lost_layer_ = -1;
        Snap& s = snap_[l & 1];
        if (s.xres_layer != l) throw std::runtime_error("open_qwen36: no snapshot of layer " + std::to_string(l));
        const std::string ctx = kerns_.at(prog.front().kernel).ctx;
        rebuild_context(ctx);
        xrt::bo& xr = buffer("xres", 0);
        std::memcpy(xr.map<uint8_t*>(), s.xres.data(), s.xres.size());
        xr.sync(XCL_BO_SYNC_BO_TO_DEVICE, s.xres.size(), 0);
        if (!s.state.empty()) {
            std::memcpy(state_[l].map<uint8_t*>(), s.state.data(), s.state.size());
            state_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, s.state.size(), 0);
        }
        for (const Step& st : prog) {
            if (st.op == "run") run(kerns_.at(st.kernel), st.args, l);
            else if (st.op != "shared_q8" || with_shared) host_step(st, l);
            if (lost_layer_ >= 0) break;
        }
        ++recovered_;
        std::fprintf(stderr, "open_qwen36:   layer %d ran again on a new %s hardware context%s\n", l, ctx.c_str(),
                     lost_layer_ >= 0 ? ", and lost it again" : "");
        std::fflush(stderr);
    }
}

void Core::load_kernel(const std::string& name, const KernelDesc& d) {
    fs::path p = fs::path(cfg_.kernel_dir) / d.insts;
    p.make_preferred();
    if (!fs::exists(p)) throw std::runtime_error("open_qwen36: missing instruction stream " + p.string());
    Kern& k = kerns_[name];
    k.name = name;
    k.patch = d.patch;
    k.ctx = d.context;
    k.k = std::make_unique<xrt::kernel>(context(d.context), "MLIR_AIE");
    auto insts = read_file(p);
    if (insts.empty() || insts.size() % 4) throw std::runtime_error("open_qwen36: " + p.string() + " is not word-sized");
    k.words.resize(insts.size() / 4);
    std::memcpy(k.words.data(), insts.data(), insts.size());
    k.instr = std::make_unique<xrt::bo>(*dev_, insts.size(), xrt::bo::flags::cacheable, k.k->group_id(1));
    std::memcpy(k.instr->map<void*>(), insts.data(), insts.size());
    k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if (d.patch == "moeroute2") {
        stream_patch::MoeGeometry g = w_->moe;
        g.topk *= static_cast<unsigned>(d.rows);        // row r's slot j is placeholder expert r * topk + j
        k.moe2 = stream_patch::moe2_table(k.words, name, g);
    }
    // two copies of the routed stream: patching the one the last run read lost 1 in ~20k lx1 runs (OPEN-ROUTE-ALT)
    if (d.patch == "moeroute2" && !std::getenv("OFLM_OPEN_ROUTE_ONE")) {
        k.instr_alt = std::make_unique<xrt::bo>(*dev_, insts.size(), xrt::bo::flags::cacheable, k.k->group_id(1));
        std::memcpy(k.instr_alt->map<void*>(), insts.data(), insts.size());
        k.instr_alt->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    else if (d.patch == "moebatch") {
        // every expert fill is a placeholder (slot s compiled as expert s), so the table is
        // moeroute2's with the whole expert range as slots; the stream's length is its highest
        stream_patch::MoeGeometry g = w_->moe;
        g.topk = g.experts;
        k.moe2 = stream_patch::moe2_table(k.words, name, g);
        for (const auto& p : k.moe2) k.slots = std::max(k.slots, static_cast<size_t>((p.slot & 0xff) + 1));
    } else if (d.patch == "attnpos") {
        // the kernel's own rows: Gemma 4's two layer types have different ones
        stream_patch::AttnGeometry g = w_->attn;
        g.kv_row = d.kv_row;
        g.ptab_row = d.ptab_row;
        g.kvslice = d.kvslice;      // per-core window fills (OPEN-ATTN-KVSLICE): the table reads them by it
        g.kvbfp = d.kvbfp;
        k.attn = stream_patch::attn_table(k.words, name, g);
        k.geom = g;
        k.geom.window = d.window;
        k.geom.rb = d.rb;
        k.geom.rb_win = d.rb_win;
    } else if (d.patch == "gxexpert") {
        // every address patch on buffer 0 (the GEMM's B: the layer's expert weights), compiled for expert 0
        for (size_t i = 4; i < k.words.size(); i += stream_patch::op_len(k.words[i]))
            if (k.words[i] == 0x81 && i + 11 < k.words.size() && k.words[i + 8] == 0)
                k.gx_sites.push_back({i + 10, k.words[i + 10]});
        if (k.gx_sites.empty()) throw std::runtime_error("open_qwen36: gxexpert: " + name + " has no buffer-0 fills");
        k.instr_alt = std::make_unique<xrt::bo>(*dev_, insts.size(), xrt::bo::flags::cacheable, k.k->group_id(1));
        std::memcpy(k.instr_alt->map<void*>(), insts.data(), insts.size());
        k.instr_alt->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    } else if (d.patch == "attnposv") {
        stream_patch::AttnGeometry g = w_->attn;
        g.kv_row = d.kv_row;
        g.ptab_row = d.ptab_row;
        unsigned nq = static_cast<unsigned>(d.nq);
        for (const auto& [tn, lt] : w_->layer_types) nq = nq ? nq : static_cast<unsigned>(lt.verify.rows);
        k.attnv = stream_patch::attnv_table(k.words, name, nq, g);
        k.geom = g;
        k.geom.window = d.window;
        k.geom.rb_win = d.rb_win;
    } else if (d.patch == "attnrows") {
        stream_patch::AttnGeometry g = w_->attn;
        g.kv_row = d.kv_row;
        g.ptab_row = d.ptab_row;
        g.kvslice = d.kvslice;
        k.attn_rows = stream_patch::attn_rows_table(k.words, name, static_cast<uint32_t>(w_->rows.l), g);
        k.geom = g;
        k.geom.window = d.window;
        k.geom.rb = d.rb;
    } else if (d.patch == "fawpos") {
        k.fw = stream_patch::fw_table(k.words, name, d.fw_hd, d.fw_kv_ld, d.fw_passes);
        k.fw_hd = d.fw_hd;
        k.fw_kv_ld = d.fw_kv_ld;
    }
}

Core::HostArena::~HostArena() {
#ifndef _WIN32
    if (p) ::munmap(p, n);
#endif
}

Core::HostArena& Core::HostArena::operator=(HostArena&& o) noexcept {
    if (this == &o) return *this;
#ifndef _WIN32
    if (p) ::munmap(p, n);
#endif
    p = o.p;
    n = o.n;
    o.p = nullptr;
    o.n = 0;
    return *this;
}

xrt::bo Core::device_bo(size_t bytes) {
    const size_t n = padup(bytes);
#ifndef _WIN32
    // The BOs xrt::ext::bo(dev, size) creates are shmem-backed. A 35B's 40 x 512 MB
    // expert pools exhaust that heap while the box still has 24 GB free -- the
    // driver's mmap then fails with ENOMEM inside drm_gem_shmem_mmap, which reads
    // as "cannot allocate memory" at the 40th layer. Ordinary process memory
    // registered as a userptr BO is not on the shmem heap, and the NPU reads it
    // through the same HMM path; the pages are pinned, so nothing is copied.
    // Some amdxdna / XRT pairs refuse userptr BOs at every size (Strix Halo, kernel 7.2.15 + XRT 2.21.75:
    // XRT's own mmap of the imported buffer fails with EINVAL, `amdxdna_insert_pages: Failed to mmap dma buf
    // -22`); there the shmem BO is the only kind, so the first refusal switches to it for the process.
    static bool userptr_ok = !std::getenv("OFLM_OPEN_NO_USERPTR");
    if (userptr_ok && n >= (1u << 20)) {
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED)
            throw std::runtime_error("open_qwen36: cannot reserve " + std::to_string(n >> 20) +
                                     " MB of host memory for a device buffer");
        host_arenas_.emplace_back(p, n);
        try {
            return xrt::ext::bo(*dev_, p, n);
        } catch (const std::exception& e) {
            host_arenas_.pop_back();
            userptr_ok = false;
            log(std::string("userptr device buffers refused (") + e.what() + "); shmem buffers from here on");
        }
    }
#endif
    return xrt::ext::bo(*dev_, n);
}

xrt::bo Core::alloc(size_t bytes, const uint8_t* init, size_t init_bytes) {
    xrt::bo bo = device_bo(bytes);
    auto* m = bo.map<uint8_t*>();
    std::memset(m, 0, padup(bytes));
    if (init) std::memcpy(m, init, init_bytes);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return bo;
}

void Core::load_weights(const std::function<void(int, int)>& progress) {
    auto t0 = std::chrono::steady_clock::now();
    pools_.clear(); consts_.clear(); act_.clear(); state_.clear(); globals_.clear();
    state_ring_.clear();
    state_base_ = 0;
    gemm_w_.clear(); hc_.clear();
    gp_host_.assign(gp_on_ ? nl_ : 0, GpHost{});
    lora_.clear(); lora_none_ = xrt::bo();
    host_arenas_.clear();   // the BOs above are gone; the pages they pinned can go
    ln_w_bf16_.clear(); post_ln_w_bf16_.clear(); pre_ffn_w_.clear(); post_ffn_w_.clear();
    pools_.reserve(nl_); consts_.reserve(nl_); act_.reserve(nl_); state_.reserve(nl_);
    if (gemm_block_t_) {
        ln_w_bf16_.resize(nl_); post_ln_w_bf16_.resize(nl_);
        pre_ffn_w_.resize(nl_); post_ffn_w_.resize(nl_);
        hc_.resize(nl_);
    }
    // The compact Qwen3.5 GGUF GEMM streams read the same 5120-byte Q4 chunks as
    // decode. On Windows, share page-aligned regions through XRT sub-buffers.
    // Expanded formats and unaligned regions still have their own buffers.
#ifdef _WIN32
    bool share_q4_weights = gguf_ && man_.family == "qwen35" && w_->chunk_bytes == 5120;
#endif
    size_t shared_weight_bytes = 0;
    auto build_weights = [&](const LayerType& lt, int l, const std::string& from, xrt::bo* parent) {
        if (!(gemm_block_t_ && lt.gemm_block.t)) return;
        std::map<std::string, GemmWeight> all = lt.gemm_block.weights;
        all.insert(lt.gemm_block.shared_weights.begin(), lt.gemm_block.shared_weights.end());
        all.insert(lt.gemm_block.ffn_weights.begin(), lt.gemm_block.ffn_weights.end());
        for (const auto& [name, gw] : all) {
            if (gw.from != from) continue;
            auto& v = gemm_w_[name];
            if (v.size() != static_cast<size_t>(nl_)) v.resize(nl_);
            if (from == "pack") {
                size_t bytes = 0;
                for (const PackOp& o : gw.pack) bytes = std::max<size_t>(bytes, o.dst + pools::op_bytes(o, w_->chunk_bytes));
                xrt::bo w = device_bo(bytes);
                // only what no op writes: a bfp16 weight's ops cover all but its padding rows, and its
                // first touch is then the packers' own, spread over their threads
                for (const auto& [off, len] : pools::unwritten(gw.pack, padup(bytes))) std::memset(w.map<uint8_t*>() + off, 0, len);
                for (const PackOp& o : gw.pack) pools::apply(o, *file_, l, w.map<uint8_t*>(), bytes, w_->chunk_bytes);
                w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                v[l] = std::move(w);
                continue;
            }
            size_t off0 = 0, total = 0;
            for (size_t i = 0; i < gw.ops.size(); ++i) {
                auto [off, bytes] = op_region(lt, from, gw.ops[i]);
                if (i == 0) off0 = off;
                else if (off != off0 + total)
                    throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": the " + from + " ops of " + name +
                                             " are not contiguous -- the route needs one memcpy per weight buffer");
                total += bytes;
            }
#ifdef _WIN32
            constexpr size_t sub_buffer_alignment = 4096;
            if (share_q4_weights && total && off0 % sub_buffer_alignment == 0 &&
                total % sub_buffer_alignment == 0 && off0 <= parent->size() && total <= parent->size() - off0) {
                try {
                    v[l] = xrt::bo(*parent, total, off0);
                    shared_weight_bytes += total;
                    continue;
                } catch (const std::exception& e) {
                    share_q4_weights = false;
                    log(std::string("prefill Q4 weight sub-buffer unavailable, copying weights: ") + e.what());
                }
            }
#endif
            xrt::bo w = device_bo(total);
            std::memcpy(w.map<uint8_t*>(), parent->map<uint8_t*>() + off0, total);
            w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            v[l] = std::move(w);
        }
    };
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        xrt::bo pool = device_bo(w_->pool_bytes);
        uint8_t* pool_host = pool.map<uint8_t*>();
        pools::pack_pool(*w_, lt, *file_, l, pool_host);
        // Bring-up probe (OFLM_OPEN_DUMP_POOLS=<dir>): layer 0's packed pool, so it can
        // be diffed byte-for-byte against a container's chunks for the same model. The
        // packer agrees with its NumPy reference; this is the other end of that check --
        // the bytes the KERNELS actually read.
        if (const char* dp = std::getenv("OFLM_OPEN_DUMP_POOLS"); dp && *dp && l == 0) {
            const std::string tag = gguf_ ? (merged_q41_ ? "q41" : "f32") : "q4nx";
            std::ofstream f(std::filesystem::path(dp) / (tag + "_pool0.bin"), std::ios::binary);
            f.write(reinterpret_cast<const char*>(pool_host), static_cast<std::streamsize>(w_->pool_bytes));
        }
        build_weights(lt, l, "pool", &pool);
        pool.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        pools_.push_back(std::move(pool));
        xrt::bo c = device_bo(lt.consts_bytes);
        std::memset(c.map<uint8_t*>(), 0, padup(lt.consts_bytes));
        uint8_t* c_host = c.map<uint8_t*>();
        pools::pack_consts(*w_, lt, *file_, l, c_host);
        if (const char* dp = std::getenv("OFLM_OPEN_DUMP_POOLS"); dp && *dp && l == 0) {
            const std::string tag = gguf_ ? (merged_q41_ ? "q41" : "f32") : "q4nx";
            std::ofstream f(std::filesystem::path(dp) / (tag + "_consts0.bin"), std::ios::binary);
            f.write(reinterpret_cast<const char*>(c_host), static_cast<std::streamsize>(lt.consts_bytes));
        }
        build_weights(lt, l, "consts", &c);
        build_weights(lt, l, "pack", nullptr);
        if (gemm_block_t_ && lt.gemm_block.t) {
            if (lt.gemm_block.kind == "dense") {
                // the dense route's host RMSNorm reads the two norm weights as bf16;
                // dense.py's consts plan puts input_layernorm at byte 0 and
                // post_attention_layernorm right after it (ELN = hidden * 2 each)
                ln_w_bf16_[l].resize(w_->hidden);
                post_ln_w_bf16_[l].resize(w_->hidden);
                std::memcpy(ln_w_bf16_[l].data(), c_host, w_->hidden * 2);
                std::memcpy(post_ln_w_bf16_[l].data(), c_host + w_->hidden * 2, w_->hidden * 2);
                if (lt.gemm_block.sandwich) {
                    // Read straight from the file by tensor name suffix (the MoE kinds'
                    // pattern, `const_tensor()`), not sliced from packed consts bytes: these
                    // two are additional to the plain chain's two, and pack_plan only ever
                    // packs them into consts.CD_PREFFN/CD_POSTFFN when sandwich_norms is set,
                    // so their offsets are family-specific in a way the other two are not.
                    // ... unless the manifest names their consts offsets (Gemma 4, whose post norms
                    // carry the folded layer_output_scale only there): then the packed bf16 bytes.
                    auto from_consts = [&](int64_t off) {
                        if (off < 0 || static_cast<uint64_t>(off) + w_->hidden * 2 > lt.consts_bytes)
                            throw std::runtime_error("open_qwen36: layer " + std::to_string(l) +
                                                     ": a sandwich norm offset is outside the consts");
                        std::vector<float> v(w_->hidden);
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(c_host + off);
                        for (size_t i = 0; i < w_->hidden; ++i) {
                            const uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                            std::memcpy(&v[i], &u, 4);
                        }
                        return v;
                    };
                    pre_ffn_w_[l] = lt.gemm_block.cd_preffn >= 0 ? from_consts(lt.gemm_block.cd_preffn)
                        : file_->bf16(const_tensor(lt, "pre_feedforward_layernorm.weight", l));
                    post_ffn_w_[l] = lt.gemm_block.cd_postffn >= 0 ? from_consts(lt.gemm_block.cd_postffn)
                        : file_->bf16(const_tensor(lt, "post_feedforward_layernorm.weight", l));
                    if (pre_ffn_w_[l].size() != w_->hidden || post_ffn_w_[l].size() != w_->hidden)
                        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) +
                                                 ": sandwich norm weight is not [hidden]");
                }
                // The attention products' host half (OPEN-PREFILL-ATTN) reads the q/k norms as
                // f32, from the file by name as the full layers' does. The consts plan `put`s the
                // same bf16 bytes for the dxB kernel, so both routes norm with one weight.
                const AttnBlock& ab = lt.gemm_block.attn_block;
                if (ab.prep == "qkvnorm_rope") {
                    // Gemma 4: the consts' bf16 bytes, the very weights dx.py's attention core norms with
                    HostConsts& h = hc_[l];
                    auto head_norm = [&](int64_t off) {
                        if (static_cast<uint64_t>(off) + ab.hd * 2 > lt.consts_bytes)
                            throw std::runtime_error("open_qwen36: layer " + std::to_string(l) +
                                                     ": a q / k norm offset is outside the consts");
                        std::vector<float> v(ab.hd);
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(c_host + off);
                        for (size_t i = 0; i < ab.hd; ++i) {
                            const uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                            std::memcpy(&v[i], &u, 4);
                        }
                        return v;
                    };
                    h.qn = head_norm(ab.cd_qnorm);
                    h.kn = head_norm(ab.cd_knorm);
                } else if (ab.prep == "qknorm_rope") {
                    HostConsts& h = hc_[l];
                    h.qn = file_->bf16(const_tensor(lt, "q_norm.weight", l));
                    h.kn = file_->bf16(const_tensor(lt, "k_norm.weight", l));
                    if (h.qn.size() != ab.hd || h.kn.size() != ab.hd)
                        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": q_norm / k_norm is not [" +
                                                 std::to_string(ab.hd) + "], the head dim the attention products were built for");
                }
            } else if (lt.gemm_block.kind == "gemma4") {
                // the block route's host stages read the sandwich norms and the q / k norms from the file by name
                const GemmBlockProgram& gb = lt.gemm_block;
                auto norm = [&](const char* suffix, size_t n) {
                    std::vector<float> v = file_->bf16(const_tensor(lt, suffix, l));
                    if (v.size() != n)
                        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": " + suffix + " has " +
                                                 std::to_string(v.size()) + " values, the route wants " + std::to_string(n));
                    return v;
                };
                const std::vector<float> a = norm(".attn_norm.weight", w_->hidden), b = norm(".post_attention_norm.weight", w_->hidden);
                ln_w_bf16_[l].resize(w_->hidden);
                post_ln_w_bf16_[l].resize(w_->hidden);
                for (size_t i = 0; i < w_->hidden; ++i) {
                    ln_w_bf16_[l][i] = f32_to_bf16(a[i]);
                    post_ln_w_bf16_[l][i] = f32_to_bf16(b[i]);
                }
                pre_ffn_w_[l] = norm(".ffn_norm.weight", w_->hidden);
                post_ffn_w_[l] = norm(".post_ffw_norm.weight", w_->hidden);
                hc_[l].qn = norm(".attn_q_norm.weight", gb.hd);
                if (gb.kvw) hc_[l].kn = norm(".attn_k_norm.weight", gb.hd);
            } else {
                // the MoE kinds' host stages read their small tensors straight from the
                // file, by the names the consts plan carries (no consts layout knowledge here)
                const GemmBlockProgram& gb = lt.gemm_block;
                HostConsts& h = hc_[l];
                // A GGUF's consts go through the decode pack's own maps (V-head order, transposes), so both routes agree.
                static const std::map<std::string, std::string> gguf_names = {
                    {"input_layernorm.weight", ".attn_norm.weight"},
                    {"post_attention_layernorm.weight", ".post_attention_norm.weight"},
                    {"moe_router.weight", ".ffn_gate_inp.weight"},
                    {"shared_expert_gate.weight", ".ffn_gate_inp_shexp.weight"},
                    {"ssm_alpha_proj", ".ssm_alpha.weight"},
                    {"ssm_beta_proj", ".ssm_beta.weight"},
                    {"ssm_a", ".ssm_a"},
                    {"ssm_dt.bias", ".ssm_dt.bias"},
                    {"ssm_conv1d.weight", ".ssm_conv1d.weight"},
                    {"ssm_norm.weight", ".ssm_norm.weight"},
                    {"q_norm.weight", ".attn_q_norm.weight"},
                    {"k_norm.weight", ".attn_k_norm.weight"}};
                auto gguf_vals = [&](const std::string& suffix) {
                    const std::string& g = gguf_names.at(suffix);
                    for (const PackOp& op : lt.consts)
                        if (op.tensor.size() >= g.size() && op.tensor.compare(op.tensor.size() - g.size(), g.size(), g) == 0)
                            return pools::const_values(op, *file_, l);
                    throw std::runtime_error("open_qwen36: GGUF-direct block prefill: layer type " + lt.name +
                                             " has no consts tensor ending in " + g + " (the '" + gb.kind + "' kind's " + suffix + ")");
                };
                auto bf = [&](const char* suffix) {
                    return gguf_ ? gguf_vals(suffix) : file_->bf16(const_tensor(lt, suffix, l));
                };
                auto want = [&](const std::vector<float>& v, size_t n, const char* what) {
                    if (v.size() != n)
                        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": " + what + " has " +
                                                 std::to_string(v.size()) + " values, the route wants " + std::to_string(n));
                };
                h.ln = bf("input_layernorm.weight");
                h.postln = bf("post_attention_layernorm.weight");
                want(h.ln, w_->hidden, "input_layernorm");
                want(h.postln, w_->hidden, "post_attention_layernorm");
                if (!gb.has_dense_ffn()) {
                    h.router = bf("moe_router.weight");
                    h.sgw = bf("shared_expert_gate.weight");
                    want(h.router, w_->hidden * w_->moe.experts, "moe_router");
                    want(h.sgw, w_->hidden, "shared_expert_gate");
                }
                if (gb.kind == "linear") {
                    // The host reads alpha / beta as [hidden, lanes]. The 35B's container stores
                    // exactly that; Qwen3.5's stores a bf16 [heads, hidden] copy beside the q8
                    // projection, which its consts plan transposes -- so transpose it here too.
                    auto ab = [&](const std::string& stem, std::vector<float>& out) -> size_t {
                        if (gguf_) {
                            out = gguf_vals(stem);   // q35_t writes [hidden][lanes]
                            if (out.empty() || out.size() % w_->hidden)
                                throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": " + stem + " is not [hidden, lanes]");
                            return out.size() / w_->hidden;
                        }
                        const std::string copy = stem + ".bf16.weight";
                        const bool t = std::any_of(lt.consts.begin(), lt.consts.end(), [&](const PackOp& op) {
                            return op.op == "transpose" && op.tensor.size() >= copy.size() &&
                                   op.tensor.compare(op.tensor.size() - copy.size(), copy.size(), copy) == 0;
                        });
                        const std::string name = const_tensor(lt, t ? copy : stem + ".weight", l);
                        const auto& shape = file_->meta(name).shape;
                        const size_t hid_dim = t ? 1 : 0;
                        if (shape.size() != 2 || shape[hid_dim] != w_->hidden)
                            throw std::runtime_error("open_qwen36: " + name + (t ? " is not [heads, hidden]" : " is not [hidden, lanes]"));
                        const size_t lanes = shape[1 - hid_dim];
                        std::vector<float> w = file_->bf16(name);
                        if (t) {
                            out.assign(w_->hidden * lanes, 0.f);
                            host::transpose(w.data(), lanes, w_->hidden, out.data());   // [lanes, hid] -> [hid, lanes]
                        } else {
                            out = std::move(w);
                        }
                        return lanes;
                    };
                    h.lanes = ab("ssm_alpha_proj", h.Wa);
                    if (ab("ssm_beta_proj", h.Wb) != h.lanes)
                        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": alpha and beta disagree on lanes");
                    h.A = gguf_ ? gguf_vals("ssm_a") : file_->f32(const_tensor(lt, "ssm_a", l));
                    h.dtb = gguf_ ? gguf_vals("ssm_dt.bias") : file_->f32(const_tensor(lt, "ssm_dt.bias", l));
                    // q35_conv already writes [taps][channels], the container's layout
                    h.convw = bf("ssm_conv1d.weight");
                    h.nw = bf("ssm_norm.weight");
                    want(h.Wb, w_->hidden * h.lanes, "ssm_beta_proj");
                    want(h.A, gb.value_heads, "ssm_a");
                    want(h.dtb, gb.value_heads, "ssm_dt.bias");
                    want(h.convw, gb.conv_kernel * gb.qkv_dim, "ssm_conv1d");
                    want(h.nw, gb.head_dim, "ssm_norm");
                } else {
                    h.qn = bf("q_norm.weight");
                    h.kn = bf("k_norm.weight");
                    want(h.qn, gb.hd, "q_norm");
                    want(h.kn, gb.hd, "k_norm");
                }
            }
        }
        c.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        consts_.push_back(std::move(c));
        const bool vshared = verify_on_ && lt.verify.shared_act;
        act_.push_back(alloc(vshared ? std::max(lt.act_bytes, lt.verify.act_bytes) : lt.act_bytes));
        vact_.push_back(verify_on_ && !vshared ? alloc(lt.verify.act_bytes) : xrt::bo{});
        // A blocked attention kernel (manifest `rb` > 1) streams its padded window up to row
        // pos + rb - 2 (stream_patch::attn_apply), which at the last position is past the
        // context capacity by rb - 2 rows. The slack is allocated -- and zeroed, so the rows
        // the kernel masks multiply as exact zeros -- rather than clamped: a shorter stream
        // than the kernel's block count deadlocks the fifo.
        uint64_t kv_slack = 0;
        for (const auto& [kn, kd] : w_->kernels)
            if (kd.patch == "attnpos" && kd.rb > 2) kv_slack = std::max<uint64_t>(kv_slack, kd.rb - 2);
        for (const auto& [kn, kd] : w_->kernels)
            if ((kd.patch == "attnpos" || kd.patch == "attnposv") && kd.rb_win > 1)
                kv_slack = std::max<uint64_t>(kv_slack, kd.rb_win);
        for (const auto& [kn, kd] : w_->kernels) {
            // a per-core window is padded to whole elements, up to kvslice - 1 rows past the last cached one
            if (kd.kvslice > 1) kv_slack = std::max<uint64_t>(kv_slack, kd.kvslice - 1);
            // kvbfp: the window's last block, and the next one, where a record drain's padding lands (dxkit.py)
            if (kd.kvbfp) kv_slack = std::max<uint64_t>(kv_slack, 16);
            // an fa_wide pass reads whole 32-key chunks, up to 31 rows past the block
            if (kd.patch == "fawpos") kv_slack = std::max<uint64_t>(kv_slack, 32);
        }
        // gpt-oss NPU prefill attention reads a whole compiled window, so the cache must hold the smallest one past the capacity
        if (gp_on_ && gp_fa_on_ && w_->gptoss.fa.present()) {
            const auto it = w_->gptoss.fa.kernels.lower_bound((cfg_.max_ctx + 255 + 255) / 256 * 256);
            if (it != w_->gptoss.fa.kernels.end()) kv_slack = std::max<uint64_t>(kv_slack, it->first - cfg_.max_ctx);
        }
        const uint64_t slots = verify_on_ && lt.state_kind == "linear" ? lt.verify.state_slots : 1;
        const uint64_t sb = slots > 1 ? slot_stride(lt) : lt.state_bytes;
        if (lt.state_kind == "kv_shared") {
            state_ring_.emplace_back();
            state_.push_back(state_.at(static_cast<size_t>(w_->kv_source.at(static_cast<size_t>(l)))));   // the same BO
        } else if (slots > 1 && slots < kStateRing) {
            state_ring_.push_back(alloc(kStateRing * sb));
            state_.push_back(xrt::bo(state_ring_.back(), slots * sb, 0));
        } else {
            state_ring_.emplace_back();
            state_.push_back(alloc(lt.state_kind == "kv" ? (cfg_.max_ctx + kv_slack + verify_rows_) * lt.state_row
                                                         : slots * sb));
        }
        if (gp_on_) gp_load_layer(l);
        // Release the file pages this layer just read. A 35B's expert tensors are ~450 MB a
        // layer; keeping all 40 layers' pages resident alongside 40 x 512 MB of pool BOs
        // (which XRT maps locked) is what took a 21.8 GB GGUF over a 46 GB box's memory and
        // got the loader OOM-killed. Every layer reads a disjoint range, so dropping here
        // costs nothing -- the pages are never touched again.
        file_->drop_pages();
        if (progress) progress(l + 1, nl_ + 1);
        if ((l + 1) % 10 == 0 || l + 1 == nl_)
            log(std::to_string(l + 1) + "/" + std::to_string(nl_) + " layers resident (" +
                std::to_string(static_cast<int>(ms_since(t0) / 1000)) + " s)");
    }
    if (shared_weight_bytes) log("prefill Q4 weights shared: " + std::to_string(shared_weight_bytes) + " bytes");
    // OPEN-SPEC-MTP-QWEN36MOE: the MTP layer at index nl_, packed with the full-attention type's own ops
    const char* me = std::getenv("OFLM_OPEN_MTP");
    const std::string pre = "blk." + std::to_string(nl_) + ".nextn.";
    if ((me && std::string(me) == "1") || (cfg_.mtp && verify_on_ && gguf_ && file_->has(pre + "eh_proj.weight"))) {
        if (!gguf_ || !file_->has(pre + "eh_proj.weight"))
            throw std::runtime_error("open_qwen36: OFLM_OPEN_MTP=1, but the weights have no " + pre + "eh_proj.weight");
        for (const auto& [tn, t] : w_->layer_types)
            if (t.state_kind == "kv") mtp_type_ = &t;
        if (!mtp_type_) throw std::runtime_error("open_qwen36: the MTP layer needs a full-attention layer type");
        const LayerType& lt = *mtp_type_;
        const int l = nl_;
        xrt::bo pool = device_bo(w_->pool_bytes);
        pools::pack_pool(*w_, lt, *file_, l, pool.map<uint8_t*>());
        pool.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        pools_.push_back(std::move(pool));
        xrt::bo c = device_bo(lt.consts_bytes);
        std::memset(c.map<uint8_t*>(), 0, padup(lt.consts_bytes));
        pools::pack_consts(*w_, lt, *file_, l, c.map<uint8_t*>());
        c.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        consts_.push_back(std::move(c));
        act_.push_back(alloc(lt.act_bytes));
        vact_.push_back(verify_on_ ? alloc(lt.verify.act_bytes) : xrt::bo{});
        state_.push_back(alloc((cfg_.max_ctx + 8 + verify_rows_) * lt.state_row));
        const auto* g = dynamic_cast<const GgufFile*>(file_.get());
        const std::string eh = pre + "eh_proj.weight";
        if (g->tensor(eh).type != GgufFile::Type::Q8_0) throw std::runtime_error("open_qwen36: " + eh + " is not Q8_0");
        const TensorMeta& mt = file_->meta(eh);
        mtp_eh_ = {mt.shape[0], mt.shape[1], std::vector<int8_t>(mt.shape[0] * mt.shape[1]),
                   std::vector<float>(mt.shape[0] * mt.shape[1] / 32)};
        if (mtp_eh_.rows != w_->hidden || mtp_eh_.cols != 2 * w_->hidden)
            throw std::runtime_error("open_qwen36: " + eh + " is not [hidden, 2 hidden]");
        const uint8_t* b = g->raw(eh);
        for (size_t k = 0; k < mtp_eh_.d.size(); ++k, b += 34) {
            uint16_t d;
            std::memcpy(&d, b, 2);
            mtp_eh_.d[k] = fp16_to_f32(d);
            std::memcpy(mtp_eh_.q.data() + k * 32, b + 2, 32);
        }
        mtp_enorm_ = file_->f32(pre + "enorm.weight");
        mtp_hnorm_ = file_->f32(pre + "hnorm.weight");
        // Dense Qwen3.5 feeds the pre-output-norm target state into nextn.hnorm.
        // Keep the established Qwen3.6-MoE drafter input transform.
        if (w_->family != "qwen35") out_norm_ = file_->f32(w_->norm_tensor);
        if (lt.gemm_block.eps > 0) mtp_eps_ = lt.gemm_block.eps;
        std::vector<uint8_t> nw(w_->norm_bytes);
        pools::pack_norm(*file_, pre + "shared_head_norm.weight", w_->norm_bytes, nw.data());
        globals_["mtp_normw"] = alloc(nw.size(), nw.data(), nw.size());
        file_->drop_pages();
        mtp_on_ = true;
        log("MTP layer " + std::to_string(l) + " resident");
    }
    // ---- the globals: the lm_head pool and the final norm's weight from the file, the ptab
    // computed, everything else zero (xres, zero, xresf, hn, logits)
    for (const auto& [name, bytes] : w_->globals) {
        if (name == "lmpool") {
            xrt::bo lm = device_bo(bytes);
            pools::pack_lmhead(*w_, *file_, lm.map<uint8_t*>());
            lm.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            globals_[name] = std::move(lm);
        } else if (name == "normw") {
            if (bytes != w_->norm_bytes) throw std::runtime_error("open_qwen36: global normw is " + std::to_string(bytes) + " B, pack.norm says " + std::to_string(w_->norm_bytes));
            std::vector<uint8_t> nw(bytes);
            pools::pack_norm(*file_, w_->norm_tensor, bytes, nw.data());
            globals_[name] = alloc(bytes, nw.data(), nw.size());
        } else {
            globals_[name] = alloc(bytes);
        }
    }
    // OPEN-PREFILL-GPTOSS: the route's x / y twins, so the host stages one while the NPU reads the other
    // (and the experts' down a pair of its own, "@d": its x is written while the next gate|up runs)
    if (gp_on_)
        for (const std::string& name : {w_->gptoss.x, w_->gptoss.y})
            for (const std::string& t : {name + "#1", name + "@d", name + "@d#1"})
                if (!globals_.count(t)) globals_[t] = alloc(w_->globals.at(name));
    // a "#1" twin per staged GEMM step's x / y, so the host fills or reads one while the NPU uses the other
    // (and, for the dense step-major schedule, of the attention products' a / b / c)
    const bool dense_staged = dense_staged_ok();
    if ((stage_major_on_ && moe_layer_major_ok()) || dense_staged || fa_route_)
        for (int l = 0; l < nl_; ++l) {
            const GemmBlockProgram& gb = types_[l]->gemm_block;
            for (const std::vector<Step>* prog : {&gb.program, &gb.shared_program, &gb.ffn_program})
                for (const Step& s : *prog)
                    for (int a = 1; a <= 2; ++a) {
                        // the glu H operand is one buffer (glu_phase)
                        if ((a == 2 && s.epi == "glu") || (a == 1 && s.a_from == "h")) continue;
                        const std::string& name = s.args[a];
                        if (!globals_.count(name + "#1")) globals_[name + "#1"] = alloc(w_->globals.at(name));
                    }
            if (dense_staged) {
                for (const std::string& name : gb.attn_block.args)
                    if (!globals_.count(name + "#1")) globals_[name + "#1"] = alloc(w_->globals.at(name));
                // up's own output pair where it shares gate's, so gate's post reads up where it landed
                const std::string& yu = gb.program[3].args[2];
                if (yu == gb.program[2].args[2])
                    for (const std::string& name : {yu + "@up", yu + "@up#1"})
                        if (!globals_.count(name)) globals_[name] = alloc(w_->globals.at(yu));
            }
        }
    // attn_fa's per-block Q and O, so the out projection reads a block's O where the dispatch left it; a longer
    // prompt grows the set (ensure_af_blocks)
    af_blocks_ = 0;
    kv_sub_.clear();
    if (attn_fa_on_) {
        const GemmBlockProgram& gb = types_[0]->gemm_block;
        ensure_af_blocks(std::min<size_t>({gb.attn_fa.l_max, cfg_.max_ctx, 4096}) / gb.t);
    }
    for (const auto& [name, rg] : w_->per_row_globals) {
        std::vector<uint8_t> pt(cfg_.max_ctx * rg.per_row);
        pools::build_ptab(*w_, rg, cfg_.max_ctx, pt.data());
        globals_[name] = alloc(pt.size(), pt.data(), pt.size());
    }
    if (rows_l()) {
        const RowsDesc& rd = w_->rows;
        globals_["rows_xres"] = alloc(rd.l * w_->hidden * 4);
        globals_["rows_act"] = alloc(rd.act_bytes);
        globals_["rows_hact"] = alloc(rd.head_act_bytes);
        globals_["rows_out"] = alloc(rd.head_out_floats * 4);
        if (rd.mode_elem) {
            // every dispatch of the L-row pass opens with one of these x elements; its first word is the mode (0 verify, 1 draft, 2 head)
            xrt::bo& ra = globals_.at("rows_act");
            uint8_t* pm = ra.map<uint8_t*>() + rd.mode_off;
            std::memset(pm, 0, 3 * rd.mode_elem);
            const int32_t one = 1, two = 2;
            std::memcpy(pm + rd.mode_elem, &one, 4);
            std::memcpy(pm + 2 * rd.mode_elem, &two, 4);
            ra.sync(XCL_BO_SYNC_BO_TO_DEVICE, 3 * rd.mode_elem, rd.mode_off);
        }
        lora_.clear();
        noise_high_ = 0;
        lora_none_ = alloc(4096);
        const fs::path lf = fs::path(cfg_.model_dir) / rd.lora_file;
        const bool has_draft = !rd.lora_kernel.empty() && fs::exists(lf);
        if (has_draft && !cfg_.draft)
            log("draft pass: " + rd.lora_file + " is present but off; OFLM_SPECULATIVE=1 turns it on");
        if (cfg_.draft && !has_draft)
            // Asked for, and there is none: say so. A switch that turns on
            // nothing, silently, reads like a switch that did not take.
            log("draft pass: asked for, but " + rd.lora_file + " is not there; the model runs without it");
        if (cfg_.draft && has_draft) {
            Q4nxFile uno(lf.string());
            if (const std::string nh = uno.metadata("uno_noise_high"); !nh.empty()) {
                const unsigned long long v = std::stoull(nh);
                if (v < 2 || v > w_->vocab)
                    throw std::runtime_error("draft pass: " + rd.lora_file + "'s uno_noise_high " + nh +
                                             " is outside [2, vocab " + std::to_string(w_->vocab) + "]");
                noise_high_ = static_cast<size_t>(v);
            }
            for (int l = 0; l < nl_; ++l) {
                xrt::bo b = device_bo(rd.lora_pool_bytes);
                std::memset(b.map<uint8_t*>(), 0, rd.lora_pool_bytes);
                for (const PackOp& o : rd.lora_pack)
                    pools::apply(o, uno, l, b.map<uint8_t*>(), rd.lora_pool_bytes, w_->chunk_bytes);
                b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                lora_.push_back(std::move(b));
            }
            log("draft pass: " + rd.lora_file + " packed, " + std::to_string(nl_) + " LoRA pools of " +
                std::to_string(rd.lora_pool_bytes >> 20) + " MB, noise ids [1, " +
                std::to_string(uno_noise_bound()) + ")");
        }
    }
    if (w_->ple.present() || !w_->ple.scalar.empty()) ple_load();
    file_->drop_pages();  // the packers are done with the container; keep only what the steps touch
    if (progress) progress(nl_ + 1, nl_ + 1);
    weights_loaded_ = true;
    pos_ = 0;
    log("weights resident: " + std::to_string(nl_) + " pools + lm_head, " +
        std::to_string(static_cast<int>(ms_since(t0) / 1000)) + " s");
}

void Core::reset() {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: reset before load_weights");
    // The linear layers' state must start at zero. The KV rows need not: the window
    // read is [0, max(pos, 1)) and row 0 at position 0 is a dummy the kernel masks.
    // A blocked attention kernel (manifest `rb`) reads a few rows at or past `pos` as
    // padding and multiplies them by an exact zero, so their CONTENT does not matter --
    // but it must not be a NaN, which Core::alloc's memset and any earlier token's real
    // k'/v' both guarantee.
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        if (lt.state_kind != "linear") continue;
        std::memset(state_[l].map<uint8_t*>(), 0, lt.state_bytes);
        state_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, lt.state_bytes, 0);
    }
    // A request with an image rewrote the position records of the rows it used
    // (write_record); the next request expects row p to say position p again.
    if (ptab_dirty_) {
        for (const auto& [name, rg] : w_->per_row_globals) {
            xrt::bo& bo = globals_.at(name);
            pools::build_ptab(*w_, rg, ptab_dirty_, bo.map<uint8_t*>());
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ptab_dirty_ * rg.per_row, 0);
        }
        ptab_dirty_ = 0;
    }
    mrope_on_ = false;
    mrope_pos_ = 0;
    pos_ = 0;
}

void Core::ensure_af_blocks(size_t B) {
    if (!attn_fa_on_ || nl_ == 0 || B <= af_blocks_) return;
    const GemmBlockProgram& gb = types_[0]->gemm_block;
    const AttnFa& fa = gb.attn_fa;
    for (size_t b = af_blocks_; b < B; ++b) {
        globals_["af_q#" + std::to_string(b)] = alloc(gb.qw / fa.hd * fa.q_head * 2);
        globals_["af_o#" + std::to_string(b)] = alloc(gb.t * gb.qw * 4);
        // a set with prep gives every stream a fourth buffer, the block's table; the qkv y stays here between phases
        if (fa.has_prep()) globals_["af_tbl#" + std::to_string(b)] = alloc(gb.t * 64 * 4);
        if (fa.has_prep() && attn_prep_on_) globals_["af_y#" + std::to_string(b)] = alloc(fa.prep_npad * gb.t * 4);
    }
    af_blocks_ = B;
}

xrt::bo& Core::buffer(const std::string& name, int layer) {
    // the rows block b of this prompt writes in the layer's cache: a window, so the prep stream's addresses stay fixed
    if (name.rfind("afkv#", 0) == 0) {
        const size_t b = std::stoul(name.substr(5)), row = types_[layer]->state_row;
        const auto key = std::make_tuple(layer, b, prep_pos0_);
        auto it = kv_sub_.find(key);
        if (it == kv_sub_.end())
            it = kv_sub_.emplace(key, xrt::bo(state_[layer], gemm_block_t_ * row, (prep_pos0_ + b * gemm_block_t_) * row)).first;
        return it->second;
    }
    if (name == "pool") return pools_[layer];
    if (name == "consts") return consts_[layer];
    if (name == "act") return act_[layer];
    if (name == "vact") return vact_.at(layer);
    if (const size_t at = name.find('@'); at != std::string::npos && verify_on_) {
        // row r of a verify global: an R-row buffer split evenly; "name@r:n" is n rows from row r
        auto it = vrow_sub_.find(name);
        if (it == vrow_sub_.end()) {
            const std::string base = name.substr(0, at), rows = name.substr(at + 1);
            xrt::bo& whole = buffer(base, layer);
            // the manifest's size, not the BO's: an allocation may be rounded up
            const size_t colon = rows.find(':');
            const size_t r = std::stoul(rows.substr(0, colon)), rb = w_->globals.at(base) / verify_rows_;
            const size_t n = colon == std::string::npos ? 1 : std::stoul(rows.substr(colon + 1));
            if (n == 0 || r + n > verify_rows_)
                throw std::runtime_error("open_qwen36: no rows " + rows + " in '" + name + "'");
            it = vrow_sub_.emplace(name, xrt::bo(whole, n * rb, r * rb)).first;
        }
        return it->second;
    }
    if (name == "state") return state_[layer];
    if (name == "kvshadow" && kv_shadow_cur_) return *kv_shadow_cur_;
    if (name == "lora") return layer >= 0 && static_cast<size_t>(layer) < lora_.size() ? lora_[layer] : lora_none_;
    // the block route's per-layer weight buffers (load_weights)
    if (auto g = gemm_w_.find(name); g != gemm_w_.end()) {
        if (layer < 0 || static_cast<size_t>(layer) >= g->second.size() || !g->second[layer])
            throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " has no '" + name + "' (gemm_block) buffer");
        return g->second[layer];
    }
    auto it = globals_.find(name);
    if (it == globals_.end()) throw std::runtime_error("open_qwen36: the program names an unknown buffer '" + name + "'");
    return it->second;
}

Core::Inflight Core::start_run(Kern& k, const std::vector<std::string>& args, int layer) {
    Inflight f;
    f.k = &k;
    f.layer = layer;
    f.t0 = std::chrono::steady_clock::now();
    // How long the HOST sat between the previous dispatch returning and this one
    // starting. If the timeout only ever follows a long gap, the trigger is idleness
    // rather than anything about the dispatch itself.
    f.gap_ms = last_done_.time_since_epoch().count()
                   ? std::chrono::duration<double, std::milli>(f.t0 - last_done_).count()
                   : -1.0;
    f.ctx_change = last_dispatched_ && last_dispatched_->ctx != k.ctx;
    last_dispatched_ = &k;
    ++dispatches_;
    f.id = dispatches_;
    f.r = xrt::run(*k.k);
    f.r.set_arg(0, kOpcode);
    f.r.set_arg(1, k.use_alt && k.instr_alt ? *k.instr_alt : *k.instr);
    f.r.set_arg(2, static_cast<int>(k.words.size()));
    int i = 3;
    for (const auto& a : args) f.r.set_arg(i++, buffer(a, layer));
    f.submit_ms = ms_since(f.t0);
    f.t1 = std::chrono::steady_clock::now();
    f.r.start();
    return f;
}

bool Core::recoverable(const Inflight& f) const {
    return recover_lost_ && in_step_ && !f.k->moe2.empty() && f.id == dispatches_ &&
           snap_[f.layer & 1].xres_layer == f.layer;
}

std::pair<double, double> Core::wait_run(Inflight& f) {
    Kern& k = *f.k;
    const int layer = f.layer;
    const double gap_ms = f.gap_ms;
    const auto t0 = f.t0;
    const auto t1 = f.t1;
    xrt::run& r = f.r;
    const auto tw = std::chrono::steady_clock::now();
    // A blocking wait() sleeps and pays a scheduler wake-up on the way out, and that wake-up
    // lands INSIDE this dispatch's measured time and in front of the next one. Polling the
    // command's state removes it -- at the price of a busy core, which on this box pulls the
    // array's clock down through the shared package budget (the OpenMP note at the top of this
    // file is the same effect). So this is a probe of where the per-dispatch variance is, not
    // a setting: off unless OFLM_OPEN_SPIN_US says otherwise.
    if (spin_us_ > 0) {
        const double limit = spin_us_ / 1000.0;
        while (ms_since(tw) < limit) {
            const auto s = r.state();
            if (s != ERT_CMD_STATE_NEW && s != ERT_CMD_STATE_QUEUED && s != ERT_CMD_STATE_RUNNING &&
                s != ERT_CMD_STATE_SUBMITTED)
                break;
        }
    }
    auto st = cfg_.timeout_ms ? r.wait(std::chrono::milliseconds(cfg_.timeout_ms)) : r.wait();
    if (st != ERT_CMD_STATE_COMPLETED) {
        // Is the command hung, or merely late? Throwing here used to throw that question
        // away with it. Wait a little longer and say which it was.
        //
        // Five seconds, not another sixty. On every occurrence measured so far the driver
        // reported the command as never executed (no fault, nothing in flight), and a
        // command the firmware is not running does not arrive late - so a long second
        // wait buys nothing and costs a minute. Short enough to be free, long enough to
        // catch a genuinely late one and say so. OFLM_OPEN_TIMEOUT_RETRY_MS overrides.
        unsigned extra = 5000;
        if (const char* e = std::getenv("OFLM_OPEN_TIMEOUT_RETRY_MS")) extra = static_cast<unsigned>(std::strtoul(e, nullptr, 10));
        std::fprintf(stderr,
                     "open_qwen36: %s layer %d at position %d: ERT state %d after %.0f ms "
                     "(dispatch #%llu, %.0f ms host gap before it)\n",
                     k.name.c_str(), layer, pos_, static_cast<int>(st), ms_since(t0),
                     static_cast<unsigned long long>(dispatches_), gap_ms);
        // The driver logs its own view of this, and it is the difference between "our
        // dispatch was slow" and "the hardware context faulted". Every occurrence so far
        // had a matching entry; three hours of clean running had none.
        std::fprintf(stderr, "open_qwen36:   the NPU driver logs context errors as pci Event ID 3 in the Windows"
                             " System log; look for one at this moment before blaming the dispatch\n");
        std::fflush(stderr);
        // Only a TIMEOUT can still be in flight. An abort or an error is final, and
        // waiting on it just delays the rebuild by another minute.
        if (extra && st == ERT_CMD_STATE_TIMEOUT) {
            auto st2 = r.wait(std::chrono::milliseconds(extra));
            std::fprintf(stderr, "open_qwen36:   waited %u ms more: ERT state %d%s\n", extra,
                         static_cast<int>(st2),
                         st2 == ERT_CMD_STATE_COMPLETED ? " - it was LATE, not hung" : " - still not done");
            std::fflush(stderr);
            if (st2 == ERT_CMD_STATE_COMPLETED) {
                last_done_ = std::chrono::steady_clock::now();
                f.k = nullptr;
                return {ms_since(t1), ms_since(tw)};
            }
            if (st2 == ERT_CMD_STATE_TIMEOUT && recoverable(f)) {
                // the driver can still touch a lost command, so its run is never freed
                lost_runs_.push_back(std::move(r));
                lost_layer_ = layer;
                f.k = nullptr;
                return {ms_since(t1), ms_since(tw)};
            }
        }
        throw std::runtime_error("open_qwen36: kernel " + k.name + " layer " + std::to_string(layer) +
                                 " at position " + std::to_string(pos_) + " ended in ERT state " +
                                 std::to_string(static_cast<int>(st)) +
                                 (st == ERT_CMD_STATE_TIMEOUT ? " (timeout)" : "") + ", dispatch #" +
                                 std::to_string(dispatches_));
    }
    last_done_ = std::chrono::steady_clock::now();
    // OFLM_OPEN_FORCE_RECOVER=N: treat the first routed dispatch from N on as lost (a probe of the redo)
    if (force_recover_at_ && f.id >= force_recover_at_ && recoverable(f)) {
        force_recover_at_ = 0;
        lost_layer_ = layer;
        std::fprintf(stderr, "open_qwen36: OFLM_OPEN_FORCE_RECOVER: %s layer %d, dispatch #%llu\n", k.name.c_str(), layer,
                     static_cast<unsigned long long>(f.id));
    }
    const double elapsed = ms_since(t1), blocked = ms_since(tw);
    if (step_trace_) trace_.push_back({&k, layer, f.submit_ms, elapsed, blocked, gap_ms, f.ctx_change});
    f.k = nullptr;                                 // waited: active() is false from here
    return {elapsed, blocked};
}

std::pair<double, double> Core::run_split(Kern& k, const std::vector<std::string>& args, int layer) {
    Inflight f = start_run(k, args, layer);
    const double submit = f.submit_ms;
    const auto [elapsed, blocked] = wait_run(f);
    (void)blocked;                                 // nothing runs between start and wait here
    return {submit, elapsed};
}

double Core::run(Kern& k, const std::vector<std::string>& args, int layer) {
    const auto [submit, wait] = run_split(k, args, layer);
    if (dispatch_log_) dispatch_stats_[k.name].add(submit + wait);
    return submit + wait;
}

std::map<std::string, DispatchStat> Core::take_dispatch_stats() {
    auto out = dispatch_stats_;
    dispatch_stats_.clear();
    return out;
}

namespace {
struct BenchStat {
    double min = 1e18, sum = 0, submit = 0;
    int n = 0;
    std::vector<double> all;
    void add(double submit_ms, double wait_ms) {
        const double t = submit_ms + wait_ms;
        min = t < min ? t : min;
        sum += t;
        submit += submit_ms;
        all.push_back(t);
        ++n;
    }
    double mean() const { return n ? sum / n : 0; }
    double mean_submit() const { return n ? submit / n : 0; }
    // one dispatch that loses the box to something else drags the mean several ms - which is
    // how a probe came out reading a negative switch cost. Quote this and the min instead.
    double median() const {
        if (all.empty()) return 0;
        std::vector<double> v = all;
        std::sort(v.begin(), v.end());
        return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    }
};

/// MB a dispatch streams from DDR, and the rate that implies at `ms`.
///
/// Both engines run the same weights through the same array, so at decode this
/// ratio is most of the story: a kernel at the array's rate has nothing left in
/// it and a kernel far below it is where the time is. Read off the PATCHED
/// stream, so a kernel whose transfer sizes depend on the position (ax0's KV
/// window) reports what this position streams.
double stream_mb(const uint32_t* iw, size_t words) {
    return stream_patch::ddr_bytes_total(iw, words) / 1048576.0;
}
double gbps(double mb, double ms) { return ms > 0 ? mb / 1024.0 / (ms / 1000.0) : 0; }
}  // namespace

void Core::bench_dispatch(int layer, int reps) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: bench_dispatch before load_weights");
    if (layer < 0 || layer >= nl_) throw std::runtime_error("open_qwen36: bench_dispatch: no such layer");
    const GemmBlockProgram& gb = types_[layer]->gemm_block;
    if (!gb.t) throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " has no block route to bench");

    // every kernel the route names, with the buffer arguments the manifest gives it
    std::vector<std::pair<std::string, std::vector<std::string>>> jobs;
    for (const auto* prog : {&gb.program, &gb.shared_program, &gb.ffn_program})
        for (const Step& st : *prog) jobs.push_back({st.kernel, st.args});
    for (const auto& [slots, name] : gb.moe_batch.kernels) jobs.push_back({name, gb.moe_batch.args});
    if (!gb.moe_kernel.empty()) jobs.push_back({gb.moe_kernel, gb.moe_args});
    // The attention GEMMs sit on their own context, so a full-attention layer pays a switch into
    // them and another one back out. They read only globals, so a linear layer can still time them.
    for (int l = 0; l < nl_; ++l) {
        const AttnBlock& ab = types_[l]->gemm_block.attn_block;
        if (!ab.present()) continue;
        jobs.push_back({ab.kernels_s.rbegin()->second, ab.args});
        jobs.push_back({ab.kernels_pv.rbegin()->second, ab.args});
        break;
    }

    std::fprintf(stderr, "\nopen_qwen36: dispatch bench, layer %d, %d reps each\n", layer, reps);
    std::fprintf(stderr, "  %-22s %8s %8s %8s %9s %7s %8s\n", "kernel", "min ms", "mean ms", "submit", "MB", "GB/s",
                 "context");
    std::map<std::string, BenchStat> alone;
    for (const auto& [name, args] : jobs) {
        Kern& k = kerns_.at(name);
        run_split(k, args, layer);                       // warm: the first call of a context pays for it
        BenchStat st;
        for (int i = 0; i < reps; ++i) {
            const auto [submit, wait] = run_split(k, args, layer);
            st.add(submit, wait);
        }
        alone[name] = st;
        const double mb = stream_mb(k.iw(), k.words.size());
        std::fprintf(stderr, "  %-22s %8.3f %8.3f %8.3f %9.1f %7.1f %8s\n", name.c_str(), st.min, st.mean(),
                     st.mean_submit(), mb, gbps(mb, st.min), w_->kernels.at(name).context.c_str());
    }

    // Every probe below compares a kernel against its own baseline taken IN THE SAME LOOP, one
    // baseline rep per probe rep. Subtracting the pass above instead -- which is what these did
    // until now -- puts whatever the box did in between straight into the delta: the k35v5 and
    // k35v6 runs of 2026-09-13 disagreed by 5.6 ms on mb_s256 that way, and one of them read a
    // context switch as free. The context-switch probe at the end was fixed first (3b86aac4);
    // this is the same fix for the other five. Deltas are quoted on the minima for the same
    // reason: one dispatch that loses the box drags a mean by several ms.
    //
    // `one_rep` does whatever the probe is measuring and returns (submit, wait); the baseline rep
    // beside it is the same kernel with nothing done to it. `note` is printed after the delta.
    using Rep = std::pair<double, double>;
    auto probe = [&](const char* title,
                     const std::vector<std::pair<std::string, std::vector<std::string>>>& what,
                     const std::function<bool(const std::string&)>& skip,
                     const std::function<Rep(const std::string&, const std::vector<std::string>&, int)>& one_rep,
                     const std::function<std::string(const std::string&)>& note) {
        std::fprintf(stderr, "  %s\n", title);
        for (const auto& [name, args] : what) {
            if (skip(name)) continue;
            Kern& k = kerns_.at(name);
            BenchStat base, st;
            run_split(k, args, layer);                   // warm, outside the timing
            for (int i = 0; i < reps; ++i) {
                { const auto [s, w] = run_split(k, args, layer); base.add(s, w); }
                const auto [s, w] = one_rep(name, args, i);
                st.add(s, w);
            }
            std::fprintf(stderr, "  %-22s %8.3f %8.3f %8.3f  %+.3f vs its own baseline (%.3f)%s\n", name.c_str(),
                         st.min, st.mean(), st.mean_submit(), st.min - base.min, base.min, note(name).c_str());
        }
    };
    auto never = [](const std::string&) { return false; };
    auto no_note = [](const std::string&) { return std::string(); };

    // The same kernels cycling through every layer's own weights. The pass above re-reads
    // layer 0's, which a real block never does: it walks 40 layers once. Whatever this costs
    // over the pass above is the price of reading weights nothing has touched recently.
    // only this layer type's own layers: the two types name different weight buffers
    std::vector<int> same;
    for (int l = 0; l < nl_; ++l)
        if (types_[l]->name == types_[layer]->name) same.push_back(l);
    probe(("cycling the " + std::to_string(same.size()) + " " + types_[layer]->name +
           " layers' weights (the cold-memory probe)").c_str(),
          jobs, never,
          [&](const std::string& n, const std::vector<std::string>& args, int i) {
              return run_split(kerns_.at(n), args, same[i % same.size()]);
          },
          no_note);

    // The same kernels with the CPU busy for ~30 ms first, the gap a real layer has between
    // its dispatches. Same context throughout, so anything here is the cost of an idle NPU.
    probe("after a 30 ms BUSY host gap (the idle probe)", jobs, never,
          [&](const std::string& n, const std::vector<std::string>& args, int) {
              volatile double spin = 0;                   // busy, not asleep: the CPU works in a real block
              auto g0 = std::chrono::steady_clock::now();
              while (ms_since(g0) < 30.0) spin += 1.0;
              return run_split(kerns_.at(n), args, layer);
          },
          no_note);

    // The same gap with the CPU ASLEEP, which is the pair that says what the busy one measured.
    // A sleeping gap leaves the NPU idle exactly as long and takes no package power, so a cost
    // here is the NPU's own clock coming back up and a cost only in the busy probe is the CPU
    // stealing the power budget (which is what A.1's PASSIVE finding turned on). Both matter:
    // a real block's host stages are tens of ms of work between dispatches.
    probe("after a 30 ms SLEEPING host gap (the idle probe's pair)", jobs, never,
          [&](const std::string& n, const std::vector<std::string>& args, int) {
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              return run_split(kerns_.at(n), args, layer);
          },
          no_note);

    // The patched kernels with their instruction stream re-synced first, as the real path does
    // it. The patch itself is a few hundred words; the sync is the whole stream.
    std::vector<uint32_t> ex(w_->moe.experts);
    for (size_t i = 0; i < ex.size(); ++i) ex[i] = static_cast<uint32_t>(i);
    std::map<std::string, BenchStat> sync_only;
    probe("with the expert patch + instruction sync (the patch probe)", jobs,
          [&](const std::string& n) { return kerns_.at(n).moe2.empty(); },
          [&](const std::string& n, const std::vector<std::string>& args, int) {
              Kern& k = kerns_.at(n);
              k.use_alt = false;
              auto p0 = std::chrono::steady_clock::now();
              stream_patch::moe2_apply(k.iw(), k.moe2, ex.data(), w_->moe);
              k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
              sync_only[n].add(ms_since(p0), 0);
              return run_split(k, args, layer);
          },
          [&](const std::string& n) {
              char buf[80];
              std::snprintf(buf, sizeof buf, " (patch+sync itself %.3f, %zu KB)", sync_only[n].mean(),
                            kerns_.at(n).words.size() * 4 / 1024);
              return std::string(buf);
          });

    // The same kernels with the host moving their buffers around each call, as the route does.
    std::map<std::string, BenchStat> traffic;
    volatile double sink = 0;
    probe("with the host reading the output (the buffer-traffic probe)", jobs,
          [&](const std::string& n) {
              for (const auto& [name, args] : jobs)
                  if (name == n) return args.size() < 3;
              return true;
          },
          [&](const std::string& n, const std::vector<std::string>& args, int) {
              xrt::bo& xb = buffer(args[args.size() - 2], layer);   // the input the host fills
              xrt::bo& yb = buffer(args.back(), layer);             // the output the host reads
              auto h0 = std::chrono::steady_clock::now();
              xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, xb.size(), 0);
              const double up = ms_since(h0);
              const auto r = run_split(kerns_.at(n), args, layer);
              auto h1 = std::chrono::steady_clock::now();
              read_back(yb, yb.size(), 0);
              const float* y = yb.map<float*>();
              for (size_t j = 0; j < yb.size() / 4; j += 1024) sink += y[j];
              traffic[n].add(up, ms_since(h1));
              return r;
          },
          [&](const std::string& n) {
              char buf[64];
              std::snprintf(buf, sizeof buf, " (host traffic %.2f ms)", traffic[n].mean());
              return std::string(buf);
          });

    // The layer's real dispatch cycle, and the same cycle with the host writing and reading
    // ~48 MB between dispatches (the size of the tiling, gather and transpose the route does
    // around each one). All three passes -- solo, cycle, cycle+churn -- run inside ONE rep loop,
    // so the two deltas below are differences between things measured seconds apart rather than
    // minutes, and each says one thing: rotation is what the cycle costs over the same kernel
    // repeated, churn is what the host traffic costs over the SAME cycle without it. Reading
    // churn against the solo baseline, as this did before, charged it for the rotation as well.
    {
        std::vector<std::pair<std::string, std::vector<std::string>>> cycle;
        for (const Step& st : gb.program) cycle.push_back({st.kernel, st.args});
        for (const Step& st : gb.shared_program) cycle.push_back({st.kernel, st.args});
        for (const Step& st : gb.ffn_program) cycle.push_back({st.kernel, st.args});
        if (!gb.moe_batch.kernels.empty()) {
            auto big = gb.moe_batch.kernels.rbegin();                 // the widest stream, then the second pass
            cycle.push_back({big->second, gb.moe_batch.args});
            if (gb.moe_batch.kernels.size() > 1)
                cycle.push_back({std::next(big)->second, gb.moe_batch.args});
        }
        std::vector<float> churn(6u << 20), churn2(6u << 20);        // 24 MB written, 24 MB read
        volatile double csink = 0;
        std::map<std::string, BenchStat> solo, rot, chn;
        for (const auto& [name, args] : cycle) run_split(kerns_.at(name), args, layer);   // warm
        for (int i = 0; i < reps; ++i) {
            for (const auto& [name, args] : cycle) {
                run_split(kerns_.at(name), args, layer);              // the rep before pays any switch
                const auto [s, w] = run_split(kerns_.at(name), args, layer);
                solo[name].add(s, w);
            }
            for (const auto& [name, args] : cycle) {
                const auto [s, w] = run_split(kerns_.at(name), args, layer);
                rot[name].add(s, w);
            }
            for (const auto& [name, args] : cycle) {
#pragma omp parallel for
                for (long long j = 0; j < static_cast<long long>(churn.size()); ++j)
                    churn[j] = static_cast<float>(j + i);
                for (size_t j = 0; j < churn2.size(); j += 16) csink += churn2[j] + churn[j];
                const auto [s, w] = run_split(kerns_.at(name), args, layer);
                chn[name].add(s, w);
            }
        }
        std::fprintf(stderr, "  the layer's own cycle of %zu dispatches (the rotation probe) and the same "
                             "cycle with ~48 MB of host churn, both against an interleaved solo baseline\n",
                     cycle.size());
        std::fprintf(stderr, "  %-22s %8s %8s %8s %9s %9s\n", "kernel", "solo min", "cycle", "+churn",
                     "rotation", "churn");
        for (const auto& [name, args] : cycle)
            std::fprintf(stderr, "  %-22s %8.3f %8.3f %8.3f %9.3f %9.3f\n", name.c_str(), solo[name].min,
                         rot[name].min, chn[name].min, rot[name].min - solo[name].min,
                         chn[name].min - rot[name].min);
    }

    // The same kernels alternating with one from another context: if a dispatch costs more
    // here than it did after one of its own, the difference is what switching hardware
    // contexts costs.
    //
    // The baseline is taken inside this loop rather than from the pass at the top of the
    // function. Every other probe here subtracts a number measured minutes earlier, so any
    // drift in what else the box is doing lands straight in the delta - the k35v5 and k35v6
    // runs of 2026-09-13 disagree by 5.6 ms on mb_s256 that way, one of them reading a
    // switch as free. Here a baseline rep and a probe rep alternate, so whatever moves moves
    // both, and the delta is quoted on the minima.
    std::fprintf(stderr, "  alternating with the widest GEMM (the context-switch probe, "
                         "baseline interleaved)\n");
    std::fprintf(stderr, "  %-22s %8s %8s %8s %8s %9s\n", "kernel", "own min", "own med", "sw min",
                 "sw med", "switch");
    std::string other;
    size_t widest = 0;
    for (const auto& [name, args] : jobs)
        if (name.rfind("gemm_n", 0) == 0) {
            const size_t n = std::stoul(name.substr(6, name.find('_', 6) - 6));
            if (n > widest) { widest = n; other = name; }
        }
    if (other.empty()) { std::fprintf(stderr, "  (no GEMM step in this route)\n"); return; }
    const std::vector<std::string>* other_args = nullptr;
    for (const auto& [name, args] : jobs)
        if (name == other) other_args = &args;
    for (const auto& [name, args] : jobs) {
        if (name == other) continue;
        Kern& k = kerns_.at(name);
        Kern& o = kerns_.at(other);
        BenchStat solo, sw;
        run_split(o, *other_args, layer);                // warm both contexts before timing
        run_split(k, args, layer);
        for (int i = 0; i < reps; ++i) {
            run_split(k, args, layer);                   // the rep before this one pays the switch
            { const auto [s, w] = run_split(k, args, layer); solo.add(s, w); }
            run_split(o, *other_args, layer);
            { const auto [s, w] = run_split(k, args, layer); sw.add(s, w); }
        }
        std::fprintf(stderr, "  %-22s %8.3f %8.3f %8.3f %8.3f  %+.3f\n", name.c_str(), solo.min,
                     solo.median(), sw.min, sw.median(), sw.min - solo.min);
    }
    std::fprintf(stderr, "\n");
}

void Core::bench_kernel(const std::string& name, int reps, int layer, int warm_token) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: bench_kernel before load_weights");
    if (layer < 0 || layer >= nl_) throw std::runtime_error("open_qwen36: bench_kernel: no such layer");
    Kern& k = kerns_.at(name);
    // Only a patched kernel needs a real step first to put live values in its stream. An
    // unpatched one does not, and the step would run the whole program -- which is exactly what
    // must not happen when the build under test is a truncated one whose other half would hang.
    if (!k.patch.empty()) step(warm_token, false);
    // the arguments the layer's own program gives it, so the buffers are the real ones
    const std::vector<std::string>* args = nullptr;
    for (const Step& s : types_[layer]->program)
        if (s.op == "run" && s.kernel == name) args = &s.args;
    if (!args)
        for (const Step& s : w_->tail)
            if (s.kernel == name) args = &s.args;
    // the block route's kernels too: the prefill's own dispatches are the ones worth holding
    // at full rate for a whole prefill's worth of seconds (see the window report below)
    const GemmBlockProgram& gb = types_[layer]->gemm_block;
    if (!args)
        for (const auto* prog : {&gb.program, &gb.shared_program, &gb.ffn_program})
            for (const Step& s : *prog)
                if (s.kernel == name) args = &s.args;
    if (!args)
        for (const auto& [slots, kn] : gb.moe_batch.kernels)
            if (kn == name) args = &gb.moe_batch.args;
    if (!args && gb.moe_kernel == name) args = &gb.moe_args;
    if (!args)
        for (int l = 0; l < nl_ && !args; ++l) {
            const AttnBlock& ab = types_[l]->gemm_block.attn_block;
            if (!ab.present()) continue;
            for (const auto* m : {&ab.kernels_s, &ab.kernels_pv, &ab.kernels_shl})
                for (const auto& [len, kn] : *m)
                    if (kn == name) args = &ab.args;
        }
    if (!args) throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " does not run " + name);

    run_split(k, *args, layer);                             // the first call of a context pays for it
    // Windowed, because the question this answers is whether the rate HOLDS. A prefill is tens
    // of seconds of back-to-back dispatches, and every in-block figure is ~1.4x the same
    // kernel's `--bench` minimum even under `--pmode turbo`. If that is the package heating up
    // rather than anything the engine does between dispatches, it shows here as the window
    // minimum drifting up under a load with no host work in it at all.
    BenchStat st;
    BenchStat win;
    const int W = reps >= 200 ? reps / 20 : 0;
    const auto tb0 = std::chrono::steady_clock::now();
    if (W)
        std::fprintf(stderr, "\nopen_qwen36: %s on layer %d, %d reps in windows of %d\n  %8s %9s %9s\n",
                     name.c_str(), layer, reps, W, "at s", "win min", "win mean");
    for (int i = 0; i < reps; ++i) {
        const auto [submit, wait] = run_split(k, *args, layer);
        st.add(submit, wait);
        if (!W) continue;
        win.add(submit, wait);
        if ((i + 1) % W == 0) {
            std::fprintf(stderr, "  %8.1f %9.3f %9.3f\n", ms_since(tb0) / 1000.0, win.min, win.mean());
            win = BenchStat{};
        }
    }
    std::fprintf(stderr, "\nopen_qwen36: %s on layer %d, %d reps: %.3f min, %.3f mean, %.3f submit (context %s)\n\n",
                 name.c_str(), layer, reps, st.min, st.mean(), st.mean_submit(), w_->kernels.at(name).context.c_str());
}

void Core::bench_decode(int reps) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: bench_decode before load_weights");

    // A layer's program is ONE core program issued as two streams (lx0 then lx1, ax0 then ax1):
    // the first half fills the fifos the second drains, so neither half can be repeated on its
    // own -- it hangs. Every probe below replays a whole layer, and attributes per kernel.
    std::map<std::string, std::vector<int>> layers_of;
    for (int l = 0; l < nl_; ++l) layers_of[types_[l]->name].push_back(l);

    auto replay = [&](int l, std::map<std::string, BenchStat>& into) {
        double ms = 0;
        for (const Step& s : types_[l]->program) {
            if (s.op != "run") { host_step(s, l); continue; }
            const auto [submit, wait] = run_split(kerns_.at(s.kernel), s.args, l);
            into[s.kernel].add(submit, wait);
            ms += submit + wait;
        }
        return ms;
    };

    std::fprintf(stderr, "\nopen_qwen36: decode bench at position %d, %d reps each\n", pos_, reps);
    std::fprintf(stderr, "  %-16s %-12s %8s %8s %8s %9s %7s %8s\n", "probe", "kernel", "min ms", "mean ms",
                 "submit", "MB", "GB/s", "context");

    // One layer, over and over: its weights stay in whatever cache holds them and the context
    // never changes, so this is the kernel's own cost with nothing charged on top.
    std::map<std::string, BenchStat> alone;
    std::map<std::string, double> alone_layer_ms;
    for (const auto& [tname, ls] : layers_of) {
        std::map<std::string, BenchStat> warm;
        replay(ls[0], warm);                                // the first call of a context pays for it
        double ms = 0;
        for (int i = 0; i < reps; ++i) ms += replay(ls[0], alone);
        alone_layer_ms[tname] = ms / reps;
        for (const Step& s : types_[ls[0]]->program) {
            if (s.op != "run") continue;
            const BenchStat& st = alone[s.kernel];
            Kern& k = kerns_.at(s.kernel);
            const double mb = stream_mb(k.iw(), k.words.size());
            std::fprintf(stderr, "  %-16s %-12s %8.3f %8.3f %8.3f %9.1f %7.1f %8s\n", ("one " + tname).c_str(),
                         s.kernel.c_str(), st.min, st.mean(), st.mean_submit(), mb, gbps(mb, st.min),
                         w_->kernels.at(s.kernel).context.c_str());
        }
    }

    // What each dispatch streams, per buffer argument. This is the split the rate table needs:
    // ax0's projection weights and its cached-KV walk are two very different numbers behind one
    // dispatch time, and which of them is off the array's rate decides what to fix.
    std::fprintf(stderr, "\n  what each dispatch streams (patched at position %d)\n", pos_);
    for (const auto& [tname, ls] : layers_of)
        for (const Step& s : types_[ls[0]]->program) {
            if (s.op != "run") continue;
            Kern& k = kerns_.at(s.kernel);
            std::string line;
            for (const auto& [arg, bytes] : stream_patch::ddr_bytes(k.iw(), k.words.size())) {
                const char* nm = arg < s.args.size() ? s.args[arg].c_str() : "?";
                char buf[96];
                std::snprintf(buf, sizeof buf, "  %s[%u] %.2f", nm, arg, bytes / 1048576.0);
                line += buf;
            }
            std::fprintf(stderr, "  %-12s %9.2f MB total = %s MB\n", s.kernel.c_str(),
                         stream_mb(k.iw(), k.words.size()), line.c_str());
        }
    std::fprintf(stderr, "\n");

    // The same, cycling every layer of that type: a real step touches each layer's weights once
    // and never comes back, so anything here over the pass above is the price of cold weights.
    std::map<std::string, BenchStat> cold;
    for (const auto& [tname, ls] : layers_of) {
        double ms = 0;
        for (int i = 0; i < reps; ++i) ms += replay(ls[i % ls.size()], cold);
        for (const Step& s : types_[ls[0]]->program) {
            if (s.op != "run") continue;
            const BenchStat& st = cold[s.kernel];
            std::fprintf(stderr, "  %-16s %-12s %8.3f %8.3f %8.3f  %+.3f vs one layer\n", ("cold " + tname).c_str(),
                         s.kernel.c_str(), st.min, st.mean(), st.mean_submit(), st.mean() - alone[s.kernel].mean());
        }
        std::fprintf(stderr, "  %-16s %-12s %8.1f ms per layer (%.1f warm)\n", "", "= layer", ms / reps,
                     alone_layer_ms[tname]);
    }

    // The real walk: layer 0 to nl_ in order, then the tail. The two types interleave, so this
    // is the only probe that pays for changing hardware context, and its total is the floor a
    // decode step cannot go below.
    std::map<std::string, BenchStat> walk;
    double step_ms = 0;
    for (int i = 0; i < reps; ++i) {
        for (int l = 0; l < nl_; ++l) step_ms += replay(l, walk);
        for (const Step& s : w_->tail) {
            const auto [submit, wait] = run_split(kerns_.at(s.kernel), s.args, 0);
            walk[s.kernel].add(submit, wait);
            step_ms += submit + wait;
        }
    }
    double step_mb = 0;
    for (const auto& [name, st] : walk) {
        const auto it = alone.find(name);
        char delta[48] = "";
        if (it != alone.end()) std::snprintf(delta, sizeof delta, "  %+.3f vs one layer", st.mean() - it->second.mean());
        Kern& k = kerns_.at(name);
        const int calls = st.n / reps;
        const double mb = stream_mb(k.iw(), k.words.size());
        step_mb += mb * calls;
        std::fprintf(stderr, "  %-16s %-12s %8.3f %8.3f %8.3f %9.1f %7.1f  %4d calls/step%s\n", "the real walk",
                     name.c_str(), st.min, st.mean(), st.mean_submit(), mb, gbps(mb, st.min), calls, delta);
    }
    // The one number the closed engine can be held against: both stream the same weights through
    // the same array, so a step is bytes / rate and nothing else. A kernel at the array's rate has
    // nothing left in it; the gap lives in whichever ones are not.
    const double step = step_ms / reps;
    std::fprintf(stderr, "  a step's dispatches: %.1f ms, %.0f MB, %.1f GB/s aggregate\n\n", step, step_mb,
                 gbps(step_mb, step));
}

int Core::det_step(int reps, const std::vector<int>& ids, bool full) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: det_step before load_weights");
    if (ids.empty()) throw std::runtime_error("open_qwen36: det_step wants at least one id");
    const int p0 = pos_;
    // One step's observable output. `full`: every buffer a step writes -- each layer's act,
    // the KV row it wrote or a hash of its recurrent state, xres / xresf / hn -- plus the
    // logits; otherwise the logits alone, which is all a decode loop reads, and reads nothing
    // else back that could change the timing being probed.
    struct Buf { std::string name; int layer; std::vector<uint8_t> bytes; };
    auto grab = [&](int pos) {
        std::vector<Buf> out;
        for (auto& [l, rec] : route_log_) out.push_back({"route", l, std::move(rec)});
        route_log_.clear();
        auto take = [&](const std::string& name, int layer, xrt::bo& bo, size_t off, size_t n, bool hash) {
            read_back(bo, n, off);
            const uint8_t* m = bo.map<uint8_t*>() + off;
            if (!hash) {
                out.push_back({name, layer, std::vector<uint8_t>(m, m + n)});
                return;
            }
            uint64_t h = 1469598103934665603ull;       // FNV-1a over 8-byte words
            for (size_t o = 0; o + 8 <= n; o += 8) {
                uint64_t w;
                std::memcpy(&w, m + o, 8);
                h = (h ^ w) * 1099511628211ull;
            }
            std::vector<uint8_t> hb(8);
            std::memcpy(hb.data(), &h, 8);
            out.push_back({name + "(hash)", layer, std::move(hb)});
        };
        if (full)
            for (int l = 0; l < nl_; ++l) {
                const LayerType& lt = *types_[l];
                take("act", l, act_[l], 0, lt.act_bytes, false);
                if (lt.state_kind == "kv")
                    take("kv@" + std::to_string(pos), l, state_[l], static_cast<size_t>(pos) * lt.state_row,
                         lt.state_row, false);
                else
                    take("state", l, state_[l], 0, lt.state_bytes, true);
            }
        if (full)
            for (const char* g : {"xres", "xresf", "hn"})
                if (globals_.count(g))
                    take(g, -1, globals_.at(g), 0, w_->hidden * (std::string(g) == "hn" ? 2 : 4), false);
        std::vector<uint8_t> lg(w_->vocab * 4);
        std::memcpy(lg.data(), logits_host_.data(), lg.size());
        out.push_back({"logits", -1, std::move(lg)});
        return out;
    };
    using Run = std::vector<std::vector<Buf>>;
    auto once = [&]() {
        Run run;
        reset();
        seek(p0);
        for (size_t i = 0; i < ids.size(); ++i) {
            step(ids[i], true);
            run.push_back(grab(p0 + static_cast<int>(i)));
        }
        return run;
    };
    // OFLM_DET_ROUTE=1 also compares every router record -- but syncing the whole record
    // instead of the 32-byte idx changes route()'s timing enough to hide the late-read bug
    // (repeat-bug.md), so it is off by default.
    route_log_on_ = std::getenv("OFLM_DET_ROUTE") && std::string(std::getenv("OFLM_DET_ROUTE")) == "1";
    route_log_.clear();
    once();                                   // warm: the contexts, and the first step's patches
    const Run ref = once();
    std::map<std::string, int> first_at;      // "step s L<l> <buf>" -> reps that first moved there
    int bad = 0;
    std::fprintf(stderr, "open_qwen36: det_step: %d reps of %zu steps from position %d (%s)\n", reps, ids.size(), p0,
                 full ? "every buffer" : "logits only");
    for (int r = 0; r < reps; ++r) {
        const Run got = once();
        bool rep_bad = false;
        for (size_t s = 0; s < ids.size() && !rep_bad; ++s) {
            std::string where, all;
            int nbufs = 0;
            for (size_t i = 0; i < ref[s].size(); ++i) {
                const auto& a = ref[s][i].bytes;
                const auto& b = got[s][i].bytes;
                size_t nw = 0, first = SIZE_MAX, last = 0;
                for (size_t o = 0; o + 4 <= a.size(); o += 4)
                    if (std::memcmp(&a[o], &b[o], 4)) {
                        ++nw;
                        if (first == SIZE_MAX) first = o;
                        last = o;
                    }
                if (!nw) continue;
                ++nbufs;
                char line[256];
                std::snprintf(line, sizeof line, "L%d %s: %zu words differ in [%zu, %zu]", ref[s][i].layer,
                              ref[s][i].name.c_str(), nw, first, last + 4);
                if (where.empty()) {
                    where = line;
                    first_at["step " + std::to_string(s) + " L" + std::to_string(ref[s][i].layer) + " " +
                             ref[s][i].name]++;
                    int shown = 0;
                    for (size_t o = first; o + 4 <= a.size() && shown < 8; o += 4) {
                        if (!std::memcmp(&a[o], &b[o], 4)) continue;
                        float fa, fb;
                        uint32_t ua, ub;
                        std::memcpy(&fa, &a[o], 4);
                        std::memcpy(&fb, &b[o], 4);
                        std::memcpy(&ua, &a[o], 4);
                        std::memcpy(&ub, &b[o], 4);
                        char e[160];
                        std::snprintf(e, sizeof e, "\n        @%zu %08x -> %08x (f32 %g -> %g)", o, ua, ub, fa, fb);
                        where += e;
                        ++shown;
                    }
                }
                if (nbufs <= 16) all += std::string("\n      ") + line;
            }
            if (!nbufs) continue;
            rep_bad = true;
            ++bad;
            std::fprintf(stderr, "  rep %d DIFFERS at step %zu (position %d, id %d): %d buffers; first in walk order: %s%s%s\n",
                         r, s, p0 + static_cast<int>(s), ids[s], nbufs, where.c_str(), all.c_str(),
                         nbufs > 16 ? "\n      ..." : "");
            std::fflush(stderr);
        }
    }
    std::fprintf(stderr, "open_qwen36: det_step: %d of %d reps differed from the reference\n", bad, reps);
    std::fprintf(stderr, "open_qwen36: late router reads caught (OFLM_OPEN_ROUTE_SENTINEL=%d): %llu of %llu\n",
                 route_sentinel_ ? 1 : 0, static_cast<unsigned long long>(route_late_),
                 static_cast<unsigned long long>(route_reads_));
    if (route_check_)
        std::fprintf(stderr, "open_qwen36: route check: %llu of %llu router reads changed on a re-read\n",
                     static_cast<unsigned long long>(route_stale_), static_cast<unsigned long long>(route_checks_));
    for (const auto& [k, n] : first_at) std::fprintf(stderr, "    first moved at %s: %d\n", k.c_str(), n);
    route_log_on_ = false;
    route_log_.clear();
    reset();
    return bad;
}

void Core::bench_step(int reps, int token) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: bench_step before load_weights");
    // The REAL step, not a replay of its dispatches: the host stages, the route's patches and
    // whatever the pipeline does with the gaps are all in it. Every rep starts from the same
    // position, so ax0's window is the same width in all of them; the state and KV rows the
    // steps leave behind are meaningless, exactly as after bench_decode().
    // The three schedules are swept INTERLEAVED -- rep i takes level 0, then 1, then 2 -- so
    // whatever the box does over the sweep lands on all three instead of on whichever ran last.
    // A full decode's own median swings 122-139 ms between runs of the same set on a quiet box;
    // a blocked A/B of one run each says nothing.
    const int p0 = pos_;
    const int configured = submit_ahead_;
    // Serial against same-context submit-ahead. Level 2 (queueing ACROSS hardware contexts) is
    // in the sweep only when it is the configured level, because it HANGS the array: a command
    // queued from a second context while the first still has one in flight took `ax1` into
    // ERT state 8 twice in two runs, at position 1024 and at 4000, both on the first
    // cross-context queue-ahead of the step (c_benchstep_p1024.log, c_benchstep_p4000.log).
    // Stage 2.6: the host decode route has no dispatch pipeline to schedule -- the
    // submit-ahead levels are the NPU route's own knob -- so its bench is serial-only
    // rather than paying two meaningless rows per rep.
    const int nlev = (decode_route_at(static_cast<size_t>(p0 < 0 ? 0 : p0)) == "host") ? 1 : (configured >= 2 ? 3 : 2);
    const int levels[3] = {0, 1, 2};
    std::vector<double> wall[3], disp[3];
    double embed[3] = {0, 0, 0}, patch[3] = {0, 0, 0}, route[3] = {0, 0, 0}, lm[3] = {0, 0, 0};
    double p0ms[3] = {0, 0, 0}, p1ms[3] = {0, 0, 0};
    submit_ahead_ = levels[0];
    seek(p0);
    step(token, true);                                   // warm: the first step of a sweep pays for the contexts
    for (int i = 0; i < reps; ++i)
        for (int j = 0; j < nlev; ++j) {
            submit_ahead_ = levels[j];
            seek(p0);
            auto t = std::chrono::steady_clock::now();
            step(token, true);
            wall[j].push_back(ms_since(t));
            disp[j].push_back(timing_.dispatch_ms);
            embed[j] += timing_.embed_ms;
            patch[j] += timing_.patch_ms;
            route[j] += timing_.route_ms;
            lm[j] += timing_.lmhead_ms;
            p0ms[j] += timing_.part0_ms;
            p1ms[j] += timing_.part1_ms;
        }
    submit_ahead_ = configured;
    seek(p0);
    auto stat = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const double med = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        double sum = 0;
        for (double x : v) sum += x;
        return std::array<double, 3>{v.front(), med, sum / static_cast<double>(v.size())};
    };
    const double n = static_cast<double>(reps);
    std::fprintf(stderr,
                 "  the REAL step, %d reps at position %d, the three schedules interleaved\n"
                 "  (min/median/mean are the step's WALL time -- the number a token costs. `disp` sums each"
                 " dispatch\n   start-to-done, so on the pipelined rows it counts the time a queued-ahead command"
                 " waited\n   for the one in front of it and is NOT comparable to the serial row.)\n",
                 reps, p0);
    std::fprintf(stderr, "  %-26s %8s %8s %8s %9s %9s %8s %8s %8s\n", "schedule", "min", "median", "mean",
                 "disp min", "disp mean", "embed", "patch", "route");
    static const char* kName[3] = {"serial (start; wait)", "submit-ahead, same ctx", "submit-ahead, any ctx"};
    for (int j = 0; j < nlev; ++j) {
        const auto w = stat(wall[j]), d = stat(disp[j]);
        std::fprintf(stderr, "  %-26s %8.1f %8.1f %8.1f %9.1f %9.1f %8.2f %8.2f %8.2f%s\n", kName[j], w[0], w[1], w[2],
                     d[0], d[2], embed[j] / n, patch[j] / n, route[j] / n,
                     levels[j] == configured ? "   <- OFLM_OPEN_SUBMIT_AHEAD" : "");
    }
    {
        const auto w = stat(wall[0]);
        std::fprintf(stderr,
                     "      serial residue (wall - part0 - part1 - route - lm - embed - patch): %.2f ms\n",
                     w[2] - (p0ms[0] + p1ms[0] + route[0] + lm[0] + embed[0] + patch[0]) / n);
    }
    std::fprintf(stderr, "\n");
}

void Core::dump_step_trace(const char* what) {
    if (!step_trace_ || trace_.empty()) return;
    struct Agg {
        const Kern* k = nullptr;
        std::vector<double> el;
        double submit = 0, gap = 0, blocked = 0;
        int n_sw = 0;
        double el_sw = 0, el_same = 0;
    };
    std::map<std::string, Agg> per;
    for (const TraceRec& r : trace_) {
        Agg& a = per[r.k->name];
        a.k = r.k;
        a.el.push_back(r.elapsed_ms);
        a.submit += r.submit_ms;
        a.blocked += r.blocked_ms;
        a.gap += r.gap_ms > 0 ? r.gap_ms : 0;
        if (r.ctx_change) { ++a.n_sw; a.el_sw += r.elapsed_ms; }
        else a.el_same += r.elapsed_ms;
    }
    const double steps = trace_steps_ ? static_cast<double>(trace_steps_) : 1.0;
    std::fprintf(stderr, "\nopen_qwen36: step trace -- %s: %zu dispatches over %d steps\n", what, trace_.size(),
                 trace_steps_);
    // OFLM_OPEN_STEP_TRACE=2 also prints the LAST step dispatch by dispatch, in order, which is
    // how "the slow ones are the first after a context change" is told from "the slow ones are
    // the late layers" -- the per-kernel split below cannot separate those two. The last step,
    // not the first: the first one after a prefill is not a typical step.
    if (step_trace_ > 1) {
        const size_t n = trace_.size() / (trace_steps_ > 1 ? static_cast<size_t>(trace_steps_) : 1);
        std::fprintf(stderr, "  the last step, dispatch by dispatch (%zu of them)\n", n);
        std::fprintf(stderr, "  %4s %-10s %-6s %5s %8s %8s %8s %s\n", "#", "kernel", "ctx", "layer", "gap", "submit",
                     "dispatch", "");
        for (size_t i = trace_.size() - n; i < trace_.size(); ++i) {
            const TraceRec& r = trace_[i];
            std::fprintf(stderr, "  %4zu %-10s %-6s %5d %8.3f %8.3f %8.3f %s\n", i - (trace_.size() - n),
                         r.k->name.c_str(), r.k->ctx.c_str(), r.layer, r.gap_ms, r.submit_ms, r.elapsed_ms,
                         r.ctx_change ? "<- context change" : "");
        }
    }
    std::fprintf(stderr, "  %-10s %-6s %7s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n", "kernel", "ctx", "calls/st",
                 "min", "mean", "p90", "submit", "gap", "blocked", "n(sw)", "mean(sw)", "mean(=)");
    double sum_min = 0, sum_mean = 0;
    for (auto& [name, a] : per) {
        std::sort(a.el.begin(), a.el.end());
        const double n = static_cast<double>(a.el.size());
        double s = 0;
        for (double x : a.el) s += x;
        const double p90 = a.el[static_cast<size_t>(0.9 * (n - 1) + 0.5)];
        const int n_same = static_cast<int>(a.el.size()) - a.n_sw;
        sum_min += a.el.front() * n / steps;
        sum_mean += s / steps;
        std::fprintf(stderr, "  %-10s %-6s %7.1f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8d %8.3f %8.3f\n", name.c_str(),
                     a.k->ctx.c_str(), n / steps, a.el.front(), s / n, p90,
                     a.submit / n, a.gap / n, a.blocked / n, a.n_sw, a.n_sw ? a.el_sw / a.n_sw : 0.0,
                     n_same ? a.el_same / n_same : 0.0);
    }
    std::fprintf(stderr,
                 "  per step: wall %.1f ms; dispatch sum of MINIMA %.1f, sum of MEANS %.1f (variance %.1f);"
                 " host: embed %.2f, patch %.2f, route %.2f, lm read %.2f\n",
                 trace_wall_ms_ / steps, sum_min, sum_mean, sum_mean - sum_min, trace_embed_ms_ / steps,
                 trace_patch_ms_ / steps, trace_route_ms_ / steps, trace_lm_ms_ / steps);
    std::fprintf(stderr, "\n");
    trace_.clear();
    trace_steps_ = 0;
    trace_wall_ms_ = trace_route_ms_ = trace_patch_ms_ = trace_embed_ms_ = trace_lm_ms_ = 0;
}

void Core::route(Kern& k, int layer, uint64_t act_off) {
    auto t0 = std::chrono::steady_clock::now();
    if (k.moe2.empty()) throw std::runtime_error("open_qwen36: moeroute2 on " + k.name + ", which has no routed-expert table");
    xrt::bo& act = act_[layer];
    const size_t off = act_off + w_->rout_idx_off;
    if (route_log_on_) {
        // the whole record: the router's probabilities, then idx and the weights
        const size_t n = w_->rout_idx_off + 64;
        read_back(act, n, act_off);
        const uint8_t* m = act.map<uint8_t*>() + act_off;
        route_log_.push_back({layer, std::vector<uint8_t>(m, m + n)});
    } else {
        read_back(act, 32, off);
    }
    uint32_t idx[8];
    std::memcpy(idx, act.map<uint8_t*>() + off, 32);
    // OPEN-REQUEST-ISOLATION. The wait on this layer's first dispatch returning is NOT
    // enough for the host to see the router record it wrote: roughly one read in 3000 (in
    // the periods where it happens at all) still returns the PREVIOUS step's idx, and a
    // re-sync microseconds later returns the new one (repeat-bug.md). The previous step's
    // idx is a valid expert list, so nothing downstream notices -- the step just runs the
    // wrong experts. arm_route_records() overwrote the slot with a sentinel before this
    // step's dispatches, so a read that still shows it has not landed yet: sync again.
    if (route_sentinel_) {
        auto armed = [&] {
            for (unsigned s = 0; s < w_->moe.topk; ++s)
                if (idx[s] == kRouteSentinel) return true;
            return false;
        };
        ++route_reads_;
        if (armed()) {
            ++route_late_;
            const auto tw = std::chrono::steady_clock::now();
            do {
                if (ms_since(tw) > 1000.0)
                    throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " at position " +
                                             std::to_string(pos_) + ": the router record never landed (1 s after its "
                                             "dispatch completed)");
                read_back(act, 32, off);
                std::memcpy(idx, act.map<uint8_t*>() + off, 32);
            } while (armed());
        }
    }
    if (route_check_) {
        // read it again twice: at once, and a millisecond later, both through a fresh sync
        uint32_t again[8], later[8];
        read_back(act, 32, off);
        std::memcpy(again, act.map<uint8_t*>() + off, 32);
        const auto tw = std::chrono::steady_clock::now();
        while (ms_since(tw) < 1.0) {}
        read_back(act, 32, off);
        std::memcpy(later, act.map<uint8_t*>() + off, 32);
        ++route_checks_;
        if (std::memcmp(idx, later, 32) || std::memcmp(again, later, 32)) {
            ++route_stale_;
            std::fprintf(stderr, "open_qwen36: route layer %d pos %d: idx read %s / again %s / 1 ms later %s\n", layer,
                         pos_, fmt_idx(idx).c_str(), fmt_idx(again).c_str(), fmt_idx(later).c_str());
        }
    }
    for (unsigned s = 0; s < w_->moe.topk; ++s)
        if (idx[s] >= w_->moe.experts) throw std::runtime_error("open_qwen36: router produced expert index " + std::to_string(idx[s]));
    if (k.instr_alt) k.use_alt = !k.use_alt;
    xrt::bo& ibo = k.use_alt ? *k.instr_alt : *k.instr;
    stream_patch::moe2_apply(ibo.map<uint32_t*>(), k.moe2, idx, w_->moe);
    ibo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    timing_.route_ms += ms_since(t0);
}

// OPEN-VERIFY-ROWS-QWEN36MOE: each row's router record, read as route() reads one (the sentinel guard aside: the
// verify pass is serial, so its records are read after their dispatch completed and was waited on)
void Core::route_rows(Kern& k, int layer, const std::vector<uint64_t>& offs, xrt::bo& act) {
    auto t0 = std::chrono::steady_clock::now();
    if (k.moe2.empty()) throw std::runtime_error("open_qwen36: moeroute2 on " + k.name + ", which has no routed-expert table");
    const unsigned topk = w_->moe.topk;
    std::vector<uint32_t> idx(offs.size() * topk);
    for (size_t r = 0; r < offs.size(); ++r) {
        const size_t off = offs[r] + w_->rout_idx_off;
        read_back(act, topk * 4, off);
        std::memcpy(idx.data() + r * topk, act.map<uint8_t*>() + off, topk * 4);
    }
    for (uint32_t e : idx)
        if (e >= w_->moe.experts) throw std::runtime_error("open_qwen36: router produced expert index " + std::to_string(e));
    if (k.instr_alt) k.use_alt = !k.use_alt;     // OPEN-ROUTE-ALT
    xrt::bo& ibo = k.use_alt ? *k.instr_alt : *k.instr;
    stream_patch::moe2_apply(ibo.map<uint32_t*>(), k.moe2, idx.data(), w_->moe);
    ibo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    timing_.route_ms += ms_since(t0);
}

std::vector<size_t> Core::verify_widths() const {
    if (!verify_on_) return {};
    std::vector<size_t> w = verify_narrow_rows_;
    w.push_back(verify_rows_);
    return w;
}

void Core::step_verify(const int* ids, int* argmax, bool want_logits, size_t rows) {
    if (!verify_rows()) throw std::runtime_error("open_qwen36: no verify pass loaded (OFLM_OPEN_VERIFY=1 and a kernel set with one)");
    const size_t R = rows ? rows : verify_rows(), hid = w_->hidden;
    const bool narrow = R != verify_rows_;
    if (narrow && std::find(verify_narrow_rows_.begin(), verify_narrow_rows_.end(), R) == verify_narrow_rows_.end())
        throw std::runtime_error("open_qwen36: no " + std::to_string(R) + "-row verify pass loaded");
    auto program_of = [&](int l) -> const std::vector<Step>& {
        if (!narrow) return types_[l]->verify.program;
        for (const auto& v : types_[l]->verify_narrow)
            if (v.rows == R) return v.program;
        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + " has no " + std::to_string(R) + "-row verify pass");
    };
    const std::vector<Step>& vtail = narrow ? w_->verify_narrow_tails.at(R) : w_->verify_tail;
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step_verify before load_weights");
    if (static_cast<size_t>(pos_) + R > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: verify rows " + std::to_string(pos_) + "+" + std::to_string(R) +
                                 " pass the context capacity " + std::to_string(cfg_.max_ctx));
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    if (tap_ring_.on()) tap_ring_.begin(pos_, R);
    xrt::bo& vx = buffer("vxres", 0);
    for (size_t r = 0; r < R; ++r) {
        if (ids[r] < 0 || static_cast<size_t>(ids[r]) >= w_->vocab)
            throw std::runtime_error("open_qwen36: step_verify token id out of range");
        embedding_row(static_cast<size_t>(ids[r]), vx.map<float*>() + r * hid);
    }
    vx.sync(XCL_BO_SYNC_BO_TO_DEVICE, R * hid * 4, 0);
    // after an image every row turns by the M-RoPE counter (c + r on each axis), as step_impl writes a step's
    // record; R + 1 rows, whichever placeholder offset the stream's rows read
    for (size_t r = 0; mrope_on_ && r <= R && pos_ + r < cfg_.max_ctx; ++r) {
        const double c = static_cast<double>(mrope_pos_ + static_cast<int64_t>(r));
        const double p3[3] = {c, c, c};
        write_record(static_cast<size_t>(pos_) + r, p3);
    }
    for (auto& [name, k] : kerns_) {
        if (!k.verify) continue;
        if (k.patch == "attnpos") stream_patch::attn_apply(k.iw(), k.attn, static_cast<uint64_t>(pos_), k.geom);
        else if (k.patch == "attnposv") stream_patch::attnv_apply(k.iw(), k.attnv, static_cast<uint64_t>(pos_), k.geom);
        else continue;
        k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    std::vector<float> add(R * hid);
    std::map<std::string, double> per_kernel;   // OFLM_VERIFY_PROFILE
    for (int l = 0; l < nl_; ++l) {
        const auto& prog = program_of(l);
        const size_t row_bytes = types_[l]->verify.act_bytes / verify_rows_;
        std::vector<const Step*> shared;
        int nrun = 0;
        for (size_t i = 0; i < prog.size(); ++i) {
            const Step& s = prog[i];
            Kern& k = kerns_.at(s.kernel);
            if (s.op == "run" && i + 1 == prog.size() && !shared.empty()) {
                // as served decode does it (shared_overlap_): the shared expert on the host while the routed MoE
                // runs, added to the block's output after it -- the same float order, so the same bits
                Inflight f = start_run(k, s.args, l);
                for (const Step* sp : shared) shared_q8(*sp, l, add.data() + (sp->a_xm / row_bytes) * hid, &vact_[l]);
                const auto [elapsed, blocked] = wait_run(f);
                per_kernel[s.kernel] += elapsed;
                timing_.part1_ms += elapsed;
                timing_.dispatch_ms += elapsed;
                read_back(vx, R * hid * 4, 0);
                float* x = vx.map<float*>();
                for (size_t j = 0; j < R * hid; ++j) x[j] += add[j];
                vx.sync(XCL_BO_SYNC_BO_TO_DEVICE, R * hid * 4, 0);
            } else if (s.op == "run") {
                const double ms = run(k, s.args, l);
                per_kernel[s.kernel] += ms;
                (nrun++ == 0 ? timing_.part0_ms : timing_.part1_ms) += ms;
                timing_.dispatch_ms += ms;
            } else if (s.op == "moeroute2") {
                route_rows(k, l, s.act_offs, vact_[l]);
            } else if (s.op == "shared_q8" && shared_overlap_) {
                shared.push_back(&s);
            } else if (s.op == "shared_q8") {
                shared_q8(s, l, nullptr, &vact_[l]);
            } else {
                throw std::runtime_error("open_qwen36: a verify program step '" + s.op + "' this engine does not run");
            }
        }
        if (layer_dump_) {
            read_back(vx, R * hid * 4, 0);
            layer_dump_->emplace_back(vx.map<float*>(), vx.map<float*>() + R * hid);
        }
        if (tap_ring_.on() && tap_on(l)) {
            read_back(vx, R * hid * 4, 0);
            for (size_t r = 0; r < R; ++r)
                tap_ring_.put(static_cast<size_t>(tap_index_[l]), pos_ + static_cast<long>(r), vx.map<const float*>() + r * hid);
        }
    }
    if (tap_ring_.on()) tap_ring_.end(pos_, R, true);
    verify_logits_.resize(R);
    const auto th = std::chrono::steady_clock::now();
    if (!vtail.empty()) {
        for (const Step& s : vtail) run(kerns_.at(s.kernel), s.args, 0);
        xrt::bo& lg = buffer("vlogits", 0);
        const size_t nv = w_->vocab;
        read_back(lg, R * nv * 4, 0);
        for (size_t r = 0; r < R; ++r) {
            std::memcpy(logits_host_.data(), lg.map<float*>() + r * nv, nv * 4);
            softcap_logits();
            argmax[r] = host::argmax_bf16_row(logits_host_.data(), w_->real_vocab);
            if (want_logits) verify_logits_[r] = logits_host_;
        }
    } else {
        read_back(vx, R * hid * 4, 0);
        std::vector<float> rows(vx.map<float*>(), vx.map<float*>() + R * hid);
        for (size_t r = 0; r < R; ++r) {
            tail_logits(rows.data() + r * hid);
            argmax[r] = host::argmax_bf16_row(logits_host_.data(), w_->real_vocab);
            if (want_logits) verify_logits_[r] = logits_host_;
        }
    }
    timing_.lmhead_ms = ms_since(th);
    verify_ms_ = ms_since(t0);
    verify_last_rows_ = R;
    timing_.total_ms = verify_ms_;
    if (std::getenv("OFLM_VERIFY_PROFILE"))
        for (const auto& [n, ms] : per_kernel) std::fprintf(stderr, "  verify %-6s %7.2f ms\n", n.c_str(), ms);
}

std::vector<float> Core::hidden_row(bool verify, size_t r) {
    const size_t hid = w_->hidden;
    xrt::bo& x = buffer(verify ? "vxres" : "xres", 0);
    read_back(x, hid * 4, r * hid * 4);
    const float* p = x.map<float*>() + r * hid;
    return std::vector<float>(p, p + hid);
}

int Core::mtp_step(int token, const float* h, int pos, bool want) {
    if (!mtp_on_) throw std::runtime_error("open_qwen36: no MTP layer (OFLM_OPEN_MTP=1 and a GGUF with one)");
    if (pos < 0 || static_cast<size_t>(pos) >= cfg_.max_ctx) throw std::runtime_error("open_qwen36: mtp_step position");
    const size_t hid = w_->hidden;
    // eh_proj takes the normalized embedding first, then the normalized target state.
    std::vector<float> e(hid), cat(2 * hid), x(hid);
    embedding_row(static_cast<size_t>(token), e.data());
    std::vector<float> hn;
    if (!out_norm_.empty()) {
        hn.resize(hid);
        host::rmsnorm_rows(h, 1, hid, out_norm_.data(), mtp_eps_, hn.data());
        h = hn.data();
    }
    host::rmsnorm_rows(e.data(), 1, hid, mtp_enorm_.data(), mtp_eps_, cat.data());
    host::rmsnorm_rows(h, 1, hid, mtp_hnorm_.data(), mtp_eps_, cat.data() + hid);
    host::q8_gemv(mtp_eh_, cat.data(), x.data());
    xrt::bo& xres = buffer("xres", 0);
    std::memcpy(xres.map<float*>(), x.data(), hid * 4);
    xres.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 4, 0);
    for (auto& [name, k] : kerns_) {
        if (k.patch != "attnpos" || k.verify) continue;
        stream_patch::attn_apply(k.iw(), k.attn, static_cast<uint64_t>(pos), k.geom);
        k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (const Step& s : mtp_type_->program) {
        if (s.op == "run") run(kerns_.at(s.kernel), s.args, nl_);
        else host_step(s, nl_);
    }
    if (!want) return -1;
    run(kerns_.at(w_->tail.front().kernel), {"xres", "zero", "mtp_normw", "xresf", "hn"}, 0);
    for (size_t i = 1; i < w_->tail.size(); ++i) run(kerns_.at(w_->tail[i].kernel), w_->tail[i].args, 0);
    xrt::bo& lg = buffer("logits", 0);
    read_back(lg, w_->vocab * 4, 0);
    return host::argmax_bf16_row(lg.map<float*>(), w_->real_vocab);
}

void Core::verify_commit(size_t n) {
    if (n < 1 || n > verify_last_rows_) throw std::runtime_error("open_qwen36: verify_commit of " + std::to_string(n) + " rows");
    tap_ring_.drop(n);
    // slot n holds the state after row n - 1 and becomes slot 0: the view moves, and copies back only at the ring's end
    const size_t slots = verify_rows_ + 1, nb = state_base_ + n;
    const bool wrap = nb + slots > kStateRing;
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        if (lt.state_kind != "linear") continue;
        const uint64_t sb = slot_stride(lt);
        if (!state_ring_[l]) {
            state_[l].copy(state_[l], lt.state_bytes, n * sb, 0);
            continue;
        }
        if (wrap) state_ring_[l].copy(state_ring_[l], lt.state_bytes, nb * sb, 0);
        state_[l] = xrt::bo(state_ring_[l], slots * sb, (wrap ? 0 : nb) * sb);
    }
    state_base_ = wrap ? 0 : nb;
    pos_ += static_cast<int>(n);
    if (mrope_on_) mrope_pos_ += static_cast<int64_t>(n);
}

void Core::host_step(const Step& s, int layer) {
    if (s.op == "gptoss_route") gptoss_route(s, layer);
    else if (s.op == "shared_q8") shared_q8(s, layer);
    else route(kerns_.at(s.kernel), layer, s.act_off);
}

void Core::shared_q8(const Step& s, int layer, float* add, xrt::bo* actp) {
    auto t0 = std::chrono::steady_clock::now();
    const size_t hid = w_->hidden;
    auto it = shared_q8_.find(layer);
    if (it == shared_q8_.end()) {
        auto name = [&](const std::string& t) {
            std::string n = t;
            for (size_t p = n.find("{l}"); p != std::string::npos; p = n.find("{l}")) n.replace(p, 3, std::to_string(layer));
            return n;
        };
        const auto* g = dynamic_cast<const GgufFile*>(file_.get());
        auto load = [&](const std::string& t) {
            const std::string n = name(t);
            const TensorMeta& mt = file_->meta(n);
            if (mt.shape.size() != 2) throw std::runtime_error("open_qwen36: shared_q8: " + n + " is not a matrix");
            const size_t rows = mt.shape[0], cols = mt.shape[1];
            if (g && g->tensor(n).type == GgufFile::Type::Q8_0) {
                // Q8_0 blocks are [fp16 d | 32 int8]: kept as they are, the scale widened exactly
                host::Q8Rows m{rows, cols, std::vector<int8_t>(rows * cols), std::vector<float>(rows * cols / 32)};
                const uint8_t* b = g->raw(n);
                for (size_t k = 0; k < rows * cols / 32; ++k, b += 34) {
                    uint16_t d;
                    std::memcpy(&d, b, 2);
                    m.d[k] = fp16_to_f32(d);
                    std::memcpy(m.q.data() + k * 32, b + 2, 32);
                }
                return m;
            }
            const std::vector<float> v = file_->f32(n);
            return host::q8_rows(v.data(), rows, cols);
        };
        SharedQ8 q;
        host::Q8Rows up = load(s.up), gate = load(s.gate);
        q.down = load(s.down);
        if (up.cols != hid || gate.rows != up.rows || gate.cols != hid || q.down.rows != hid || q.down.cols != up.rows)
            throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + ": shared_q8's up / gate / down are not "
                                     "[ff, hidden] / [ff, hidden] / [hidden, ff]");
        q.ug = {2 * up.rows, hid, std::move(up.q), std::move(up.d)};
        q.ug.q.insert(q.ug.q.end(), gate.q.begin(), gate.q.end());
        q.ug.d.insert(q.ug.d.end(), gate.d.begin(), gate.d.end());
        q.gw = file_->f32(name(s.gate_inp));
        if (q.gw.size() != hid) throw std::runtime_error("open_qwen36: shared_q8: " + name(s.gate_inp) + " is not [hidden]");
        it = shared_q8_.emplace(layer, std::move(q)).first;
    }
    xrt::bo& act = actp ? *actp : act_[layer];
    read_back(act, hid * 2, s.a_xm);
    if (!add) read_back(act, hid * 4, s.a_res);
    uint8_t* a = act.map<uint8_t*>();
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(a + s.a_xm);
    std::vector<float> xm(hid);
    for (size_t i = 0; i < hid; ++i) xm[i] = bf16_to_f32(xb[i]);
    if (add) std::fill(add, add + hid, 0.f);
    host::shared_expert_q8(it->second.ug, it->second.down, it->second.gw.data(), xm.data(),
                           add ? add : reinterpret_cast<float*>(a + s.a_res));
    if (!add) act.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 4, s.a_res);
    timing_.shared_ms += ms_since(t0);
}

void Core::gptoss_route(const Step& s, int layer) {
    // GPT-OSS's router (OPEN-FAMILY-GPTOSS), on the host because the host has to read the choice
    // anyway to point gx_moe's fills: logits = W xm + b over xm as gx_att wrote it (bf16), the
    // top `topk` (ties to the lower expert, torch.topk's order on equal values in practice),
    // softmax over the chosen logits only. The weights go beside xm, inside the x element gx_moe's
    // cores already take (gx_wgrab); the chosen experts' down biases, weighted, go to `bsum`, which
    // gx_moe's norm helper adds with the residual -- the routing weight scales the activation, so
    // a pool-side down bias would come out unweighted.
    auto t0 = std::chrono::steady_clock::now();
    Kern& k = kerns_.at(s.kernel);
    if (k.moe2.empty()) throw std::runtime_error("open_qwen36: gptoss_route on " + k.name + ", which has no routed-expert table");
    const size_t hr = s.hidden_real, E = w_->moe.experts, K = w_->moe.topk;
    if (hr > w_->hidden || K > 8 || K > E) throw std::runtime_error("open_qwen36: gptoss_route geometry");
    auto it = gx_router_.find(layer);
    if (it == gx_router_.end()) {
        auto name = [&](const std::string& t) {
            std::string n = t;
            for (size_t p = n.find("{l}"); p != std::string::npos; p = n.find("{l}")) n.replace(p, 3, std::to_string(layer));
            return n;
        };
        GxRouter r{file_->f32(name(s.router)), file_->f32(name(s.router_bias)), file_->f32(name(s.down_bias))};
        if (r.w.size() != E * hr || r.bias.size() != E || r.down_bias.size() != E * hr)
            throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + ": gptoss_route's router / biases are not [" +
                                     std::to_string(E) + ", " + std::to_string(hr) + "]");
        it = gx_router_.emplace(layer, std::move(r)).first;
    }
    const GxRouter& R = it->second;
    xrt::bo& act = act_[layer];
    read_back(act, hr * 2, s.a_xm);
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(act.map<uint8_t*>() + s.a_xm);
    std::vector<float> x(hr);
    for (size_t i = 0; i < hr; ++i) x[i] = bf16_to_f32(xb[i]);
    std::vector<double> logit(E);
    for (size_t e = 0; e < E; ++e) {
        const float* wr = R.w.data() + e * hr;
        double acc = 0.0;
        for (size_t i = 0; i < hr; ++i) acc += static_cast<double>(wr[i]) * x[i];
        logit[e] = acc + R.bias[e];
    }
    std::vector<uint32_t> order(E);
    for (size_t e = 0; e < E; ++e) order[e] = static_cast<uint32_t>(e);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return logit[a] > logit[b]; });
    uint32_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float wv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double mx = logit[order[0]], sum = 0.0;
    for (size_t j = 0; j < K; ++j) sum += std::exp(logit[order[j]] - mx);
    for (size_t j = 0; j < K; ++j) {
        idx[j] = order[j];
        wv[j] = static_cast<float>(std::exp(logit[order[j]] - mx) / sum);
    }
    uint8_t* a = act.map<uint8_t*>();
    std::memcpy(a + s.a_w, wv, sizeof wv);
    float* bs = reinterpret_cast<float*>(a + s.a_bsum);
    std::fill(bs, bs + w_->hidden, 0.0f);
    for (size_t j = 0; j < K; ++j) {
        const float* db = R.down_bias.data() + idx[j] * hr;
        for (size_t i = 0; i < hr; ++i) bs[i] += wv[j] * db[i];
    }
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE, sizeof wv, s.a_w);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE, w_->hidden * 4, s.a_bsum);
    if (route_log_on_) {
        std::vector<uint8_t> rec(sizeof idx + sizeof wv);
        std::memcpy(rec.data(), idx, sizeof idx);
        std::memcpy(rec.data() + sizeof idx, wv, sizeof wv);
        route_log_.push_back({layer, rec});
    }
    stream_patch::moe2_apply(k.iw(), k.moe2, idx, w_->moe);
    k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    timing_.route_ms += ms_since(t0);
}

void Core::arm_route_records() {
    // Every router record's idx slot -> the sentinel, so route() can tell a record this step's
    // dispatch wrote from one it has not landed yet. Called with nothing outstanding; the
    // first dispatch of each layer overwrites the whole record before anything reads it.
    for (int l = 0; l < nl_; ++l)
        for (const Step& s : types_[l]->program) {
            if (s.op != "moeroute2") continue;
            const size_t off = s.act_off + w_->rout_idx_off;
            uint32_t* p = reinterpret_cast<uint32_t*>(act_[l].map<uint8_t*>() + off);
            for (int i = 0; i < 8; ++i) p[i] = kRouteSentinel;
            act_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, 32, off);
        }
}

void Core::step(int token, bool want_logits) { step_impl(token, nullptr, want_logits, nullptr); }

void Core::embedding_row(size_t token, float* out) const {
    file_->embed_row(w_->embed_tensor, token, w_->hidden, out);
    if (w_->embed_scale != 1.0)
        for (size_t i = 0; i < w_->hidden; ++i)
            out[i] = static_cast<float>(out[i] * w_->embed_scale);
}

void Core::step_embed(const float* x, bool want_logits, const int64_t mpos[3],
                      const float* deepstack, int n_deepstack) {
    if (!has_mrope()) throw std::runtime_error("open_qwen36: step_embed on a model without M-RoPE");
    if (n_deepstack > nl_)
        throw std::runtime_error("open_qwen36: " + std::to_string(n_deepstack) +
                                 " deepstack features but only " + std::to_string(nl_) + " layers are running");
    step_impl(-1, x, want_logits, mpos, deepstack, n_deepstack);
}

void Core::mrope_begin() {
    if (mrope_on_) return;
    mrope_on_ = true;
    mrope_pos_ = pos_;
}

void Core::write_record(size_t row, const double pos[3]) {
    for (const auto& [name, rg] : w_->per_row_globals) {
        xrt::bo& bo = globals_.at(name);
        uint8_t* r = bo.map<uint8_t*>() + row * rg.per_row;
        pools::build_ptab_record(*w_, rg, row, pos, mrope_section_, mrope_interleaved_, r);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, rg.per_row, row * rg.per_row);
    }
    if (row + 1 > ptab_dirty_) ptab_dirty_ = row + 1;
}

void Core::layer_nan_check(xrt::bo& xres, int layer) {
    xres.sync(XCL_BO_SYNC_BO_FROM_DEVICE, w_->hidden * 4, 0);
    const float* x = xres.map<float*>();
    int nnan = 0;
    float mx = 0.f;
    for (size_t i = 0; i < w_->hidden; ++i) {
        if (!std::isfinite(x[i])) ++nnan;
        else mx = std::max(mx, std::fabs(x[i]));
    }
    char detail[24] = "";
    if (nnan == 0 && mx < 1.f) std::snprintf(detail, sizeof detail, " (small)");
    log("layer " + std::to_string(layer) + " (" + types_[layer]->name + ") xres nan=" +
        std::to_string(nnan) + " maxabs=" + std::to_string(mx) + detail);
    // bring-up (OFLM_OPEN_LAYER_DUMP=<prefix>): also write the layer's xres row
    // as raw f32 hidden floats, one file per (step, layer) — the step index is
    // the dump sequence, so the first prompt token's layer 0 is _0_l0 etc.
    if (const char* pfx = std::getenv("OFLM_OPEN_LAYER_DUMP")) {
        char path[512];
        std::snprintf(path, sizeof path, "%s_%zu_l%d.bin", pfx, dump_seq_++, layer);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(x), w_->hidden * 4);
        f.close();
    }
}

void Core::step_impl(int token, const float* x, bool want_logits, const int64_t* mpos,
                     const float* deepstack, int n_deepstack) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step before load_weights");
    if (static_cast<size_t>(pos_) >= cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: position " + std::to_string(pos_) + " reached the context capacity " +
                                 std::to_string(cfg_.max_ctx));
    if (!x && (token < 0 || static_cast<size_t>(token) >= w_->vocab)) throw std::runtime_error("open_qwen36: token id out of range");
    // ---- Stage 2.6 Gate B / Stage 2.7 Gate A: the decode route. Runtime-
    // selectable (npu / host / auto against the measured threshold); the
    // whole step runs as the 2.5 gemm-block chain at T=1 with host attention,
    // or as the fused per-layer dx dispatch walk below. The NPU route itself
    // is untouched -- route npu with the env off is the byte-anchored 2.2/2.3
    // path, which is what makes every A/B one binary with one switch.
    if (decode_step_is_host()) {
        if (deepstack || mpos || mrope_on_)
            throw std::runtime_error("open_qwen36: host decode route does not "
                                     "implement this step's deepstack/mrope inputs (refusing rather than "
                                     "silently falling back to the NPU route)");
        step_host_decode(token, x, want_logits);
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};

    xrt::bo& xres = buffer("xres", 0);
    if (x)
        std::memcpy(xres.map<float*>(), x, w_->hidden * 4);
    else
        embedding_row(static_cast<size_t>(token), xres.map<float*>());
    if (cfg_.verbose && !x) {
        const float* e = xres.map<float*>();
        int nnan = 0;
        float mx = 0.f;
        for (size_t i = 0; i < w_->hidden; ++i) {
            if (!std::isfinite(e[i])) ++nnan;
            else mx = std::max(mx, std::fabs(e[i]));
        }
        log("embed t=" + std::to_string(token) + " nan=" + std::to_string(nnan) + " maxabs=" + std::to_string(mx));
    }
    if (w_->ple.present()) {
        if (x) throw std::runtime_error("open_qwen36: per-layer inputs need the token id, not an embedding");
        ple_prepare(static_cast<size_t>(token), xres.map<float*>());
    }
    xres.sync(XCL_BO_SYNC_BO_TO_DEVICE, w_->hidden * 4, 0);
    if (mpos) {
        const double p3[3] = {static_cast<double>(mpos[0]), static_cast<double>(mpos[1]), static_cast<double>(mpos[2])};
        write_record(static_cast<size_t>(pos_), p3);
    } else if (mrope_on_) {
        const double cpos = static_cast<double>(mrope_pos_);
        const double p3[3] = {cpos, cpos, cpos};
        write_record(static_cast<size_t>(pos_), p3);
    }
    timing_.embed_ms = ms_since(t0);
    auto tp = std::chrono::steady_clock::now();
    for (auto& [name, k] : kerns_) {
        if (k.patch != "attnpos" || k.verify) continue;
        stream_patch::attn_apply(k.iw(), k.attn, static_cast<uint64_t>(pos_), k.geom);
        k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    timing_.patch_ms = ms_since(tp);
    if (route_sentinel_) arm_route_records();

    // ---- the layer walk (OPEN-DECODE-PIPELINE)
    //
    // Serially this is `start(); wait();` for each of a step's ~82 dispatches, so the array
    // sits idle for a host turnaround at every one of them. Pipelined, layer l + 1's FIRST
    // dispatch is queued behind layer l's LAST one before the host waits on anything, and the
    // device starts it the instant the previous command retires.
    //
    // The ordering invariant, and the exact wait that earns each part of it:
    //
    //  1. A kernel's instruction BO is shared by every layer that runs it (core.hpp's Kern),
    //     so route() must never patch one while a run on it may still be executing. route()
    //     patches the layer's SECOND kernel (lx1 / ax1) -- which is the same object as the
    //     PREVIOUS layer's second kernel whenever the two layers share a type -- so the loop
    //     waits `tail_in` (layer l - 1's second dispatch) before calling route() for layer l.
    //     attn_apply patches ax0 once per step, above, with nothing outstanding at all.
    //  2. route() reads the router's top-k out of act[l], which layer l's first dispatch
    //     writes, so `head` is waited before route() too.
    //  3. Per-layer buffers (pool / consts / act / state) are distinct per layer. `xres` is
    //     the one buffer every layer writes, and layer l + 1's first dispatch reads what
    //     layer l's second one wrote. Nothing on the host orders those two: it holds only
    //     because the device executes the commands in submission order. xrt_kernel.h promises
    //     no such thing -- start() is documented as "asynchronous" and nothing in the header
    //     says two outstanding runs retire in order -- so the guarantee here is EMPIRICAL.
    //     Level 1 therefore queues ahead only within one hardware context, where the two
    //     commands share a queue, and OPEN-DECODE-PIPELINE's gate is what proves it: a reorder
    //     would read a stale xres and every logit after it would move, and none of them does
    //     (max |diff| 0.0). Level 2 crosses contexts and is NOT safe -- it does not merely risk
    //     a reorder, it hangs the array (ERT state 8 on the next `ax` dispatch, twice in two
    //     runs, both on the step's first cross-context queue-ahead). It stays only as the probe
    //     that established that.
    //
    // Deepstack (Qwen3-VL) reads xres back between layers, which needs the layer's last
    // dispatch to have landed; the pipeline is off for that path rather than special-cased.
    const bool taps = tap_ring_.on();
    if (taps) tap_ring_.begin(pos_, 1);
    const bool host_ple = !ple_w_.scalar.empty() && !w_->ple.on_npu;   // per-layer input and / or layer scalar
    const bool pipe = submit_ahead_ > 0 && !layer_nan_ && !deepstack && !layer_dump_ && !host_ple;   // both read xres between layers
    // a tap layer whose last dispatch is still in flight; its residual is copied once it lands
    int tap_pending = -1;
    auto tap_flush = [&] {
        if (tap_pending < 0) return;
        read_back(xres, w_->hidden * 4, 0);
        tap_ring_.put(static_cast<size_t>(tap_index_[tap_pending]), pos_, xres.map<const float*>());
        tap_pending = -1;
    };
    // OFLM_OPEN_PROFILE: one row per layer of this token, for at most OFLM_OPEN_PROFILE_STEPS
    // steps. A prompt is stepped and a decode loop is stepped, and the second is thousands of
    // records long, so the budget is what keeps a profile of a request's first tokens small
    // enough to read. want_logits does not identify the phase: the final prompt position
    // and every sampled-token step both need logits. Keep the label phase-neutral.
    if (profile_ && profile_steps_left_ > 0) {
        --profile_steps_left_;
        profile_begin("step", 1, 1);
    }
    in_step_ = true;
    struct ClearFlag { bool& b; ~ClearFlag() { b = false; } } clear_in_step{in_step_};
    Inflight head, tail_in;                 // layer l's first dispatch; layer l - 1's last
    for (int l = 0; l < nl_; ++l) {
        const std::vector<Step>& prog = types_[l]->program;
        const bool shape_ok = !prog.empty() && prog.front().op == "run" && prog.back().op == "run";
        if (!pipe || !shape_ok) {
            // the serial path, unchanged: every step of this layer start-to-wait
            if (tail_in.active()) {
                const auto [elapsed, blocked] = wait_run(tail_in);
                timing_.part1_ms += blocked;
                timing_.dispatch_ms += elapsed;
            }
            tap_flush();
            if (lost_layer_ >= 0) redo_layer(lost_layer_, true);
            if (recover_lost_) snapshot_xres(l);
            int nrun = 0;
            for (const Step& s : prog) {
                Kern& k = kerns_.at(s.kernel);
                if (s.op == "run") {
                    const double ms = run(k, s.args, l);
                    (nrun++ == 0 ? timing_.part0_ms : timing_.part1_ms) += ms;
                    timing_.dispatch_ms += ms;
                } else {
                    host_step(s, l);
                }
            }
            if (lost_layer_ >= 0) redo_layer(lost_layer_, true);
            if (deepstack && l < n_deepstack) {
                read_back(xres, w_->hidden * 4, 0);
                float* r = xres.map<float*>();
                const float* f = deepstack + static_cast<size_t>(l) * w_->hidden;
                for (size_t i = 0; i < w_->hidden; ++i) r[i] += f[i];
                xres.sync(XCL_BO_SYNC_BO_TO_DEVICE, w_->hidden * 4, 0);
            }
            if (host_ple) ple_layer(l);
            if (layer_nan_) layer_nan_check(xres, l);
            if (layer_dump_) {
                read_back(xres, w_->hidden * 4, 0);
                layer_dump_->emplace_back(xres.map<float*>(), xres.map<float*>() + w_->hidden);
            }
            if (taps && tap_on(l)) {
                read_back(xres, w_->hidden * 4, 0);
                tap_ring_.put(static_cast<size_t>(tap_index_[l]), pos_, xres.map<const float*>());
            }
            profile_layer(types_[l]->name.c_str(), l);
            continue;
        }
        // (1) the previous layer's last dispatch, so its instruction BO is free to patch and
        // the xres it writes is final. Where this layer's first dispatch was NOT queued ahead
        // (layer 0, or a hardware-context boundary at level 1), it must land BEFORE that
        // dispatch is even submitted -- starting it first is exactly the reorder level 1
        // refuses to rely on.
        if (!head.active() && tail_in.active()) {
            const auto [elapsed, blocked] = wait_run(tail_in);
            timing_.part1_ms += blocked;
            timing_.dispatch_ms += elapsed;
            if (lost_layer_ >= 0) redo_layer(lost_layer_, true);
            tap_flush();
        }
        if (!head.active()) {
            if (recover_lost_) snapshot_xres(l);
            head = start_run(kerns_.at(prog.front().kernel), prog.front().args, l);
            timing_.part0_ms += head.submit_ms;
            timing_.dispatch_ms += head.submit_ms;
        }
        if (tail_in.active()) {
            const auto [elapsed, blocked] = wait_run(tail_in);
            timing_.part1_ms += blocked;
            timing_.dispatch_ms += elapsed;
        }
        // Everything layer l - 1 dispatched has now completed (its last one was `tail_in`),
        // so its profile row can be closed. The pipelined path cannot close it inside its own
        // iteration without waiting there, which is the whole thing the pipeline avoids.
        if (profile_pending_ >= 0) {
            profile_layer(types_[profile_pending_]->name.c_str(), profile_pending_);
            profile_pending_ = -1;
        }
        if (prog.size() == 1) {
            // A dense family's layer is ONE dispatch with nothing on the host after it, so it
            // is itself what the next layer queues behind -- there is no second half to wait
            // for and no instruction stream to patch between the two.
            tail_in = std::move(head);
            head.k = nullptr;
        } else {
            // (2) this layer's first dispatch, so act[l] holds the router record
            {
                const auto [elapsed, blocked] = wait_run(head);
                timing_.part0_ms += blocked;
                timing_.dispatch_ms += elapsed;
            }
            // whatever sits between the two dispatches (the router), then the last one
            const Step* shared = nullptr;
            for (size_t i = 1; i + 1 < prog.size(); ++i) {
                const Step& s = prog[i];
                if (s.op == "shared_q8" && shared_overlap_) {
                    shared = &s;
                } else if (s.op == "run") {
                    const double ms = run(kerns_.at(s.kernel), s.args, l);
                    timing_.part1_ms += ms;
                    timing_.dispatch_ms += ms;
                } else {
                    host_step(s, l);
                }
            }
            tail_in = start_run(kerns_.at(prog.back().kernel), prog.back().args, l);
            timing_.part1_ms += tail_in.submit_ms;
            timing_.dispatch_ms += tail_in.submit_ms;
            if (shared) {
                // the shared expert on the host while the routed MoE runs; added to the residual it wrote
                const size_t hid = w_->hidden;
                shared_add_.resize(hid);
                shared_q8(*shared, l, shared_add_.data());
                if (recover_lost_ && l + 1 < nl_) snapshot_state(l + 1);   // while the routed MoE runs
                const auto [elapsed, blocked] = wait_run(tail_in);
                timing_.part1_ms += blocked;
                timing_.dispatch_ms += elapsed;
                if (lost_layer_ >= 0) redo_layer(lost_layer_, false);
                const auto t0 = std::chrono::steady_clock::now();
                xrt::bo& xr = buffer("xres", 0);
                read_back(xr, hid * 4, 0);
                float* x = xr.map<float*>();
                for (size_t i = 0; i < hid; ++i) x[i] += shared_add_[i];
                xr.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 4, 0);
                timing_.shared_ms += ms_since(t0);
                tail_in = Inflight{};
            }
        }
        if (taps && tap_on(l)) {
            tap_pending = l;
            if (!tail_in.active()) tap_flush();
        }
        // (3) and the next layer's first dispatch, queued behind it (not past a tap: it would overwrite xres)
        if (l + 1 < nl_ && tap_pending < 0) {
            const std::vector<Step>& next = types_[l + 1]->program;
            const bool next_ok = !next.empty() && next.front().op == "run" && next.back().op == "run";
            if (next_ok && (!tail_in.active() || submit_ahead_ >= 2 ||
                            kerns_.at(next.front().kernel).ctx == tail_in.k->ctx)) {
                Kern& nk = kerns_.at(next.front().kernel);
                if (recover_lost_) snapshot_xres(l + 1);
                head = start_run(nk, next.front().args, l + 1);
                timing_.part0_ms += head.submit_ms;
                timing_.dispatch_ms += head.submit_ms;
            }
        }
        // The last layer has no successor to wait for its tail, so its row stays open and is
        // closed below; the others were closed at the top of the next iteration.
        profile_pending_ = l;
    }
    // The tail's first dispatch reads the same xres: level 1 queues it behind the last layer only from the
    // same hardware context (gemma4e's folded head), level 2 from any.
    Inflight tail0;
    if (want_logits && tap_pending < 0 && tail_in.active() && !w_->tail.empty() && w_->tail.front().op == "run" &&
        (submit_ahead_ >= 2 || (submit_ahead_ >= 1 && kerns_.at(w_->tail.front().kernel).ctx == tail_in.k->ctx))) {
        tail0 = start_run(kerns_.at(w_->tail.front().kernel), w_->tail.front().args, 0);
        timing_.dispatch_ms += tail0.submit_ms;
    }
    if (tail_in.active()) {
        const auto [elapsed, blocked] = wait_run(tail_in);
        timing_.part1_ms += blocked;
        timing_.dispatch_ms += elapsed;
    }
    tap_flush();
    // the last layer's row, now that everything it dispatched has completed
    if (profile_pending_ >= 0) {
        profile_layer(types_[profile_pending_]->name.c_str(), profile_pending_);
        profile_pending_ = -1;
    }
    if (want_logits) {
        if (cfg_.verbose) {
            xres.sync(XCL_BO_SYNC_BO_FROM_DEVICE, w_->hidden * 4, 0);
            const float* x = xres.map<float*>();
            int nnan = 0;
            float mx = 0.f;
            for (size_t i = 0; i < w_->hidden; ++i) {
                if (!std::isfinite(x[i])) ++nnan;
                else mx = std::max(mx, std::fabs(x[i]));
            }
            log("xres after layers nan=" + std::to_string(nnan) + " maxabs=" + std::to_string(mx));
        }
        auto t1 = std::chrono::steady_clock::now();
        size_t first = 0;
        if (tail0.active()) {
            timing_.dispatch_ms += wait_run(tail0).first;
            first = 1;
        }
        for (size_t i = first; i < w_->tail.size(); ++i)
            timing_.dispatch_ms += run(kerns_.at(w_->tail[i].kernel), w_->tail[i].args, 0);
        xrt::bo& lg = buffer("logits", 0);
        read_back(lg, w_->vocab * 4, 0);
        std::memcpy(logits_host_.data(), lg.map<uint8_t*>(), w_->vocab * 4);
        softcap_logits();
        timing_.lmhead_ms = ms_since(t1);
    }
    if (taps) tap_ring_.end(pos_, 1, false);
    ++pos_;
    if (!mpos && mrope_on_) ++mrope_pos_;      // a text token after an image: (c, c, c), then c + 1
    timing_.total_ms = ms_since(t0);
    profile_end();
    if (step_trace_) {
        ++trace_steps_;
        trace_wall_ms_ += timing_.total_ms;
        trace_route_ms_ += timing_.route_ms;
        trace_patch_ms_ += timing_.patch_ms;
        trace_embed_ms_ += timing_.embed_ms;
        trace_lm_ms_ += timing_.lmhead_ms;
    }
}

// ============================================================================
// Stage 2.7 Gate A: the runtime decode route selector. The 2.6 env remains as
// the constructor-time default; set_decode_route() overrides it at any moment
// -- including between steps of one process, which is the mid-stream switch
// this stage exists to test. Since the stage 2.10 promotion Auto is NPU-first
// (the fast attention path wins at every measured window; see the constructor
// comment), and OFLM_DECODE_AUTO_THRESHOLD is the experimental escape hatch
// that forces the old position split.
// ============================================================================

void Core::set_decode_route(const std::string& route) {
    const std::string prev = decode_route_at(static_cast<size_t>(pos_ < 0 ? 0 : pos_));
    if (route == "npu") decode_route_ = DecodeRoute::Npu;
    else if (route == "host") {
        if (!host_attn_refusal_.empty()) throw std::runtime_error("open_qwen36: set_decode_route: host route refused: " + host_attn_refusal_);
        decode_route_ = DecodeRoute::Host;
    }
    else if (route == "auto") decode_route_ = DecodeRoute::Auto;
    else throw std::runtime_error("open_qwen36: set_decode_route: unknown route '" + route + "' (npu | host | auto)");
    const std::string now = decode_route_at(static_cast<size_t>(pos_ < 0 ? 0 : pos_));
    if (now != prev) log("decode route: " + now + " (runtime switch at position " + std::to_string(pos_) + ")");
}

std::string Core::decode_route_at(size_t pos) const {
    switch (decode_route_) {
        case DecodeRoute::Host: return "host";
        case DecodeRoute::Npu: return "npu";
        case DecodeRoute::Auto: return pos < decode_auto_threshold_ || !host_attn_refusal_.empty() ? "npu" : "host";
    }
    return "npu";
}

// ============================================================================
// Stage 2.6 Gate B (OFLM_OPEN_HOST_ATTN_DECODE=1): the decode step through the
// 2.5 gemm-block chain at T=1 with host attention, instead of the fused
// per-layer dx dispatch. One binary, one env: the NPU decode route (step_impl's
// layer walk) is untouched, and this route never runs unless the env names it,
// so the A/B is the same binary with the flag flipped. The projections and the
// FFN ride the same five NPU gemm_q4_prefill dispatches the prefill route uses
// (padded to the kernel set's compiled T, real token in column 0), the
// attention is host_attn_layer (2.5's implementation, unchanged), and the tail
// is the same NPU ln+lm pair -- so the route's cost splits cleanly into
// part0_ms (NPU GEMM), route_ms (host attention) and lmhead_ms for Gate B.
// ============================================================================

void Core::step_host_decode(int token, const float* x, bool want_logits) {
    apply_thread_budget();
    // Fail-closed: this route IS the dense gemm-block chain, so every layer must
    // carry one, all at the kernel set's compiled block T. host_attn_layer()
    // then does its own geometry check against the manifest's hf_config_check
    // and refuses anything that is not the full-rotary no-qknorm no-gate dense
    // shape, exactly as in 2.5.
    if (!gemm_block_t_)
        throw std::runtime_error("open_qwen36: host decode route: this kernel set has no gemm_block program");
    for (int l = 0; l < nl_; ++l) {
        const GemmBlockProgram& gb = types_[l]->gemm_block;
        if (gb.t != gemm_block_t_ || gb.kind != "dense" || gb.program.size() != 5)
            throw std::runtime_error("open_qwen36: host decode route: layer " + std::to_string(l) + " (" +
                                     types_[l]->name + ") is not a dense gemm-block type (refusing rather than "
                                     "computing it wrong)");
    }
    const size_t hid = w_->hidden;
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};

    // The residual row, host fp64 like the gemm-block route's own stream. The
    // previous step left it in the xres global -- the NPU route's own running
    // stream: tail_logits writes it there after a prefill, every host step
    // below puts it back -- so a mid-stream switch of routes reads the same
    // state in either direction.
    std::vector<double> xres(hid);
    {
        auto te = std::chrono::steady_clock::now();
        if (x) {
            for (size_t c = 0; c < hid; ++c) xres[c] = static_cast<double>(x[c]);
        } else {
            std::vector<float> row(hid);
            file_->bf16_row(w_->embed_tensor, static_cast<size_t>(token), hid, row.data());
            for (size_t c = 0; c < hid; ++c) xres[c] = static_cast<double>(row[c]);
        }
        timing_.embed_ms += ms_since(te);
    }
    // The attention must come from the host on this route: in_host_decode_
    // forces the 2.5 branch in step_gemm_block_layer for these calls only,
    // leaving the gemm-block PREFILL route (OFLM_OPEN_HOST_ATTN) untouched.
    in_host_decode_ = true;
    for (int l = 0; l < nl_; ++l) step_gemm_block_layer(l, xres, 1);
    in_host_decode_ = false;

    // Publish the residual where every route keeps it, then the NPU tail
    // (ln g2 + lm) exactly as the dx route's own last dispatches do.
    std::vector<float> row(hid);
    for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xres[c]);
    if (want_logits) {
        tail_logits(row.data());
    } else {
        auto te = std::chrono::steady_clock::now();
        xrt::bo& xb = buffer("xres", 0);
        std::memcpy(xb.map<uint8_t*>(), row.data(), hid * 4);
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 4, 0);
        timing_.state_ms += ms_since(te);
    }
    ++pos_;
    timing_.total_ms = ms_since(t0);
}

// ============================================================================
// 0167/#32: the GEMM prefill route. See manifest.hpp's GemmBlockProgram
// docstring for the shape of the chain; core.hpp's field comments explain
// each buffer's lifetime and why it is per-layer vs global.
// ============================================================================

std::pair<size_t, size_t> Core::op_region(const LayerType& lt, const std::string& from, size_t idx) const {
    const auto& ops = from == "pool" ? lt.pool : lt.consts;
    if (idx >= ops.size())
        throw std::runtime_error("open_qwen36: op_region: " + from + " op " + std::to_string(idx) + " out of range (" +
                                 std::to_string(ops.size()) + " ops)");
    const PackOp& op = ops[idx];
    // the GEMM dequantises the q4_1 band law, which is what std_perm writes; a q8_perm
    // projection has no route (the recipe does not emit one) and is refused here too
    if (op.op != "std_perm" && op.op != "std_perm_gguf" && op.op != "q35_mat")
        throw std::runtime_error("open_qwen36: op_region: " + from + " op " + std::to_string(idx) + " is a " + op.op +
                                 ", not a band-law projection the GEMM reads");
    return {static_cast<size_t>(op.dst), static_cast<size_t>(op.nch) * w_->chunk_bytes};
}

std::string Core::const_tensor(const LayerType& lt, const std::string& suffix, int layer) const {
    for (const PackOp& op : lt.consts) {
        const std::string& t = op.tensor;
        if (t.size() >= suffix.size() && t.compare(t.size() - suffix.size(), suffix.size(), suffix) == 0) {
            std::string name = t;
            const size_t at = name.find("{l}");
            if (at != std::string::npos) name.replace(at, 3, std::to_string(layer));
            return name;
        }
    }
    throw std::runtime_error("open_qwen36: layer type " + lt.name + " has no consts tensor ending in " + suffix);
}

sw::Role Core::gemm_role(const Step& s, int layer) const {
    // Identity, not a kernel name: the export fuses several logical projections into
    // one GEMM (qkv+z, q+k+v+gate, up+gate), so a name can belong to a role this
    // projection is not. Pointer identity into the exported program cannot drift.
    const auto& gb = types_.at(layer)->gemm_block;
    if (!gb.program.empty() && &s == &gb.program[0]) {
        // program[0] is the layer's input projection: fused qkv+z on a DeltaNet
        // layer, fused q+k+v+gate on a full-attention layer. Kind, not the model
        // name, decides which -- the same rule the packer used.
        return gb.kind == "linear" ? sw::Role::qkvz : sw::Role::attn_in;
    }
    if (gb.program.size() > 1 && &s == &gb.program[1]) return sw::Role::out;
    if (!gb.ffn_program.empty() && &s == &gb.ffn_program[0]) return sw::Role::ffn_up;
    if (gb.ffn_program.size() > 1 && &s == &gb.ffn_program[1]) return sw::Role::ffn_down;
    return sw::Role::none;
}

sw::Mode Core::gemm_mode_for(sw::Role role) const {
    // `prefill_role_precision` names the roles that run `prefill_role_mode`; every
    // other role stays on the accepted arithmetic. With no roles named this is the
    // global mode, unchanged.
    if (cfg_.prefill_role_precision.empty()) return cfg_.prefill_precision;
    return sw::selects(cfg_.prefill_role_precision, role) ? cfg_.prefill_role_mode
                                                          : sw::Mode::paired;
}

const float* Core::gemm_run(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer) {
    const sw::Mode mode = gemm_mode_for(gemm_role(s, layer));
    const auto& lows = types_.at(layer)->gemm_block.low_kernels;
    const auto companion = lows.find(s.kernel);
    // A set that ships no `_low` kernel has one product to run and the mode cannot add one.
    // This is the pre-existing path for every set that never had a companion: unchanged.
    if (companion == lows.end() || mode == sw::Mode::single)
        return gemm_dispatch(s, x, T, K, N, layer);
    // OPEN-PREFILL-PRECISION: the set ships the weight residual; the run may decline it.
    // Declining it gives up no accuracy the weights had -- see prefill_precision_switch.hpp:
    // `_low` carries the bf16 ROUNDING of the dequantised weight, not its int4 quantisation
    // error. It is what Phase 20 accepted, though, so only an explicit mode drops it.
    if (!sw::uses_weight_residual(mode))
        // `Workspace::high`, NOT `Workspace`: the four-product fold would run the high
        // weight against both input halves AND then repeat it for the low half, issuing
        // four dispatches where this mode promises two. Measured on hardware: the first
        // version did exactly that and cost 68576.5 ms where two products cost 36132.9.
        return precision_workspaces_[s.args.at(2)].high.run(x, T * K, T * N,
            [&](const float* input) { return gemm_dispatch(s, input, T, K, N, layer); },
            fold_profiler_.timing());
    Step residual = s;
    residual.kernel = companion->second;
    prefill_precision::Workspace& ws = precision_workspaces_[s.args.at(2)];
    if (!sw::needs_low_input(mode)) {
        // W_hi X_hi + W_hi X_lo + W_lo X_hi: the same fold with the input's residual
        // removed from the W_lo pass only. The order of the first three additions is
        // unchanged, so the accepted route's sum is a strict superset of this one.
        const float* h = ws.high.run(x, T * K, T * N,
            [&](const float* input) { return gemm_dispatch(s, input, T, K, N, layer); },
            fold_profiler_.timing());
        ws.output.assign(h, h + T * N);
        const float* l = gemm_dispatch(residual, x, T, K, N, layer);
        for (size_t i = 0; i < T * N; ++i) ws.output[i] += l[i];
        return ws.output.data();
    }
    return ws.run(x, T * K, T * N,
        [&](bool low_weight, const float* input) {
            return gemm_dispatch(low_weight ? residual : s, input, T, K, N, layer);
        },
        fold_profiler_.timing(), fold_dedup_input_split_);
}

const float* Core::gemm_dispatch(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer) {
    // A split step's weight is [hi | lo] of a q8 projection's exact q4_1 split (OPEN-PREFILL-BATCH):
    // the dispatch returns 2N rows, and rows N.. are added into rows 0.. below, so every caller
    // sees the projection's [N, T] whether its weight was split or not.
    const size_t rows = s.split ? 2 * N : N;
    xrt::bo& xb = buffer(s.args[1], 0);
    xrt::bo& yb = buffer(s.args[2], 0);
    const GemmBlockProgram& gbp = types_[layer]->gemm_block;
    const size_t xbytes = gbp.x_bfp ? K * T * 9 / 8 : K * T * 2;
    if (xb.size() < xbytes || yb.size() < rows * T * 4)
        throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": the x / y globals are smaller than [" +
                                 std::to_string(K) + "] x " + std::to_string(T) + " -> [" + std::to_string(rows) + "]");
    if (gbp.x_bfp && !had_block_)
        throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": bfp16 activation tiles are the rotated route's only");
    auto t0 = std::chrono::steady_clock::now();
    if (had_block_) {
        // OPEN-HADAMARD: the rotated weights want H(x)/32 per block, the attention output sign-flipped first, as the decode preps do
        const float* sg = K == had_og_.size() ? had_og_.data() : nullptr;
        if (gbp.x_bfp) host::hadamard_tile_x_bfp(x, T, K, had_block_, sg, xb.map<uint8_t*>());
        else host::hadamard_tile_x(x, T, K, had_block_, sg, xb.map<uint16_t*>(), gbp.x_tile_k);
    } else {
        host::tile_x(x, T, K, xb.map<uint16_t*>(), gbp.x_tile_k);   // straight into the mapped buffer
    }
    timing_.part1_ms += ms_since(t0);
    timing_.gemm_tile_ms += ms_since(t0);
    auto ts = std::chrono::steady_clock::now();
    xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, xbytes, 0);
    timing_.sync_ms += ms_since(ts);
    timing_.part1_ms += ms_since(ts);
    timing_.part0_ms += run(kerns_.at(s.kernel), s.args, layer);
    ts = std::chrono::steady_clock::now();
    read_back(yb, rows * T * 4, 0);
    timing_.sync_ms += ms_since(ts);
    timing_.part1_ms += ms_since(ts);
    const float* y = yb.map<const float*>();
    if (!s.split) return y;
    // The sum goes to host memory, never back into the mapped y: the next read_back's
    // CLFLUSH writes a dirty line back over whatever the device wrote there since, so
    // folding in place corrupts a later dispatch's output -- by how much depends on what
    // got evicted in between, and the route stops being deterministic.
    ts = std::chrono::steady_clock::now();
    std::vector<float>& sum = split_y_[s.args[2]];       // one per y global, so it lives as long as y would
    if (sum.size() < N * T) sum.resize(N * T);
    const float* lo = y + N * T;
    float* o = sum.data();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(N * T); ++i) o[i] = y[i] + lo[i];
    timing_.part1_ms += ms_since(ts);
    timing_.gemm_tr_ms += ms_since(ts);
    return o;
}

void Core::gemm(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer,
                std::vector<float>& out) {
    const float* y = gemm_run(s, x, T, K, N, layer);
    auto t1 = std::chrono::steady_clock::now();
    if (out.size() < T * N) out.resize(T * N);             // grow-only, so only the first block pays for it
    if (types_[layer]->gemm_block.y_tn) std::memcpy(out.data(), y, T * N * 4);   // OPEN-GEMM-T2: already [T, N]
    else host::transpose(y, N, T, out.data());             // [N, T] on the device -> [T, N]
    timing_.part1_ms += ms_since(t1);
    timing_.gemm_tr_ms += ms_since(t1);
}

void Core::tail_logits(const float* row) {
    auto t1 = std::chrono::steady_clock::now();
    xrt::bo& xres1 = buffer("xres", 0);
    std::memcpy(xres1.map<uint8_t*>(), row, w_->hidden * 4);
    xres1.sync(XCL_BO_SYNC_BO_TO_DEVICE, w_->hidden * 4, 0);
    for (const Step& s : w_->tail) run(kerns_.at(s.kernel), s.args, 0);
    xrt::bo& lg = buffer("logits", 0);
    read_back(lg, w_->vocab * 4, 0);
    std::memcpy(logits_host_.data(), lg.map<uint8_t*>(), w_->vocab * 4);
    softcap_logits();
    timing_.lmhead_ms = ms_since(t1);
}

// Gemma 4's final_logit_softcapping: c * tanh(z / c), on the host, on the real logits. Monotone,
// so a greedy argmax is the same with or without it; sampling at temperature is not.
void Core::softcap_logits() {
    const double c = w_->final_logit_softcapping;
    if (c <= 0.0) return;
    const float cf = static_cast<float>(c), inv = static_cast<float>(1.0 / c);
    // ~1 ms a token serially over a 262,144-row vocab; the same per-element function on every thread
    float* z = logits_host_.data();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(logits_host_.size()); ++i) z[i] = cf * std::tanh(z[i] * inv);
}

namespace {
inline double gelu_tanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
std::string at_layer(const std::string& name, int l) {
    std::string s = name;
    const auto p = s.find("{l}");
    if (p != std::string::npos) s.replace(p, 3, std::to_string(l));
    return s;
}
}  // namespace

void Core::ple_load() {
    const PleSpec& p = w_->ple;
    const size_t L = w_->layers.size(), D = p.dim, H = w_->hidden;
    auto take = [&](const std::string& name, size_t n) {
        std::vector<float> v = file_->f32(name);
        if (v.size() != n)
            throw std::runtime_error("open_qwen36: " + name + " has " + std::to_string(v.size()) + " values, the per-layer inputs want " +
                                     std::to_string(n));
        return v;
    };
    ple_w_.scalar.assign(nl_, 1.f);
    for (int l = 0; l < nl_; ++l)
        if (!p.scalar.empty()) ple_w_.scalar[l] = take(at_layer(p.scalar, l), 1)[0];
    if (!p.present()) {             // the 12B: the layer scalars without per-layer inputs
        log(p.on_npu ? "layer output scalars applied in the layer programs (no per-layer inputs)"
                     : "layer output scalars on the host (no per-layer inputs)");
        return;
    }
    ple_w_.model_proj = take(p.model_proj, L * D * H);
    ple_w_.model_norm = take(p.model_norm, D);
    ple_in_.assign(L * D, 0.f);
    if (p.on_npu) {
        log("per-layer inputs: " + std::to_string(L) + " x " + std::to_string(D) + " prepared on the host, applied in the layer programs");
        if (gemm_block_t_ && types_[0]->gemm_block.kind == "gemma4") {      // the block route applies them on the host between its GEMMs
            ple_w_.norm.resize(nl_);
            for (int l = 0; l < nl_; ++l) {
                ple_w_.norm[l] = file_->bf16(at_layer(p.norm, l));
                if (ple_w_.norm[l].size() != H) throw std::runtime_error("open_qwen36: " + at_layer(p.norm, l) + " is not [hidden]");
            }
        }
        return;
    }
    ple_w_.gate.resize(nl_);
    ple_w_.proj.resize(nl_);
    ple_w_.norm.resize(nl_);
    for (int l = 0; l < nl_; ++l) {
        ple_w_.gate[l] = take(at_layer(p.gate, l), D * H);
        ple_w_.proj[l] = take(at_layer(p.proj, l), H * D);
        ple_w_.norm[l] = take(at_layer(p.norm, l), H);
    }
    log("per-layer inputs: " + std::to_string(L) + " x " + std::to_string(D) + " on the host (" +
        std::to_string((ple_w_.model_proj.size() + nl_ * 2 * D * H) * 4 >> 20) + " MB f32)");
}

void Core::ple_prepare(size_t token, const float* emb) {
    const PleSpec& p = w_->ple;
    const size_t L = w_->layers.size(), D = p.dim, H = w_->hidden;
    std::vector<float> tok(L * D);
    file_->embed_row(p.embed, token, L * D, tok.data());
    std::vector<double> proj(L * D);
    const float* W = ple_w_.model_proj.data();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(L * D); ++i) {
        const float* w = W + static_cast<size_t>(i) * H;
        double s = 0.0;
        for (size_t k = 0; k < H; ++k) s += static_cast<double>(w[k]) * emb[k];
        proj[static_cast<size_t>(i)] = s * p.model_proj_scale;
    }
    for (size_t l = 0; l < L; ++l) {
        double ss = 0.0;
        for (size_t j = 0; j < D; ++j) ss += proj[l * D + j] * proj[l * D + j];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + p.eps);
        for (size_t j = 0; j < D; ++j)
            ple_in_[l * D + j] = static_cast<float>((proj[l * D + j] * inv * ple_w_.model_norm[j] +
                                                     static_cast<double>(tok[l * D + j]) * p.embed_scale) * p.input_scale);
    }
    if (!p.on_npu) return;
    for (int l = 0; l < nl_; ++l) {
        const size_t off = static_cast<size_t>(types_[l]->ple_in);
        std::memcpy(act_[l].map<uint8_t*>() + off, ple_in_.data() + static_cast<size_t>(l) * D, D * 4);
        act_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, D * 4, off);
    }
}

void Core::ple_layer(int l) {
    const PleSpec& p = w_->ple;
    const size_t D = p.dim, H = w_->hidden;
    xrt::bo& xres = buffer("xres", 0);
    read_back(xres, H * 4, 0);
    float* h = xres.map<float*>();
    if (!p.present()) {
        const double s = ple_w_.scalar[l];
        for (size_t i = 0; i < H; ++i) h[i] = static_cast<float>(static_cast<double>(h[i]) * s);
        xres.sync(XCL_BO_SYNC_BO_TO_DEVICE, H * 4, 0);
        return;
    }
    std::vector<double> g(D), y(H);
    const float* G = ple_w_.gate[l].data();
    const float* P = ple_w_.proj[l].data();
    const float* in = ple_in_.data() + static_cast<size_t>(l) * D;
    // One output row per iteration, each summed in the same order as serially, so threading keeps the bits.
#pragma omp parallel for
    for (long long j = 0; j < static_cast<long long>(D); ++j) {
        double s = 0.0;
        for (size_t k = 0; k < H; ++k) s += static_cast<double>(G[j * H + k]) * h[k];
        g[j] = gelu_tanh(s) * in[j];
    }
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(H); ++i) {
        double s = 0.0;
        for (size_t j = 0; j < D; ++j) s += static_cast<double>(P[i * D + j]) * g[j];
        y[i] = s;
    }
    double ss = 0.0;
    for (size_t i = 0; i < H; ++i) ss += y[i] * y[i];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + p.eps);
    const double sc = ple_w_.scalar[l];
    for (size_t i = 0; i < H; ++i)
        h[i] = static_cast<float>((static_cast<double>(h[i]) + y[i] * inv * ple_w_.norm[l][i]) * sc);
    xres.sync(XCL_BO_SYNC_BO_TO_DEVICE, H * 4, 0);
}

// ---- Gemma 4's block (OPEN-PREFILL-G4)

void Core::ple_block(const std::vector<int>& ids, const std::vector<double>& xres, size_t T, std::vector<float>& out) {
    const PleSpec& p = w_->ple;
    const size_t L = w_->layers.size(), D = p.dim, H = w_->hidden;
    std::vector<float> emb(T * H), proj(T * L * D), tok(L * D);
    for (size_t i = 0; i < T * H; ++i) emb[i] = static_cast<float>(xres[i]);
    host::matmul_nt(ple_w_.model_proj.data(), L * D, H, emb.data(), T, proj.data());
    out.resize(T * L * D);
    for (size_t t = 0; t < T; ++t) {
        file_->embed_row(p.embed, static_cast<size_t>(ids[t]), L * D, tok.data());
#pragma omp parallel for
        for (long long l = 0; l < static_cast<long long>(L); ++l) {
            const float* pr = proj.data() + t * L * D + static_cast<size_t>(l) * D;
            double ss = 0.0;
            for (size_t j = 0; j < D; ++j) {
                const double v = static_cast<double>(pr[j]) * p.model_proj_scale;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + p.eps);
            for (size_t j = 0; j < D; ++j)
                out[t * L * D + static_cast<size_t>(l) * D + j] = static_cast<float>(
                    (static_cast<double>(pr[j]) * p.model_proj_scale * inv * ple_w_.model_norm[j] +
                     static_cast<double>(tok[static_cast<size_t>(l) * D + j]) * p.embed_scale) * p.input_scale);
        }
    }
}

void Core::gemma4_layer(int l, std::vector<double>& xres, size_t T, size_t t_real, const std::vector<float>& ple) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const size_t hid = w_->hidden, qw = gb.qw, kvw = gb.kvw, ff = gb.ff, hd = gb.hd, D = gb.ple_dim;
    const size_t L = static_cast<size_t>(nl_);
    const bool shared = kvw == 0;
    std::vector<float> xn;
    rmsnorm_host(xres, T, hid, ln_w_bf16_[l], gb.eps, xn);
    const float* y = gemm_run(gb.program[0], xn.data(), T, hid, qw + 2 * kvw, l);          // [qw + 2 kvw, T]
    float* q = BlockScratch::fit(bs_.part[0], T * qw);
    float* k = BlockScratch::fit(bs_.part[1], T * kvw);
    float* v = BlockScratch::fit(bs_.part[2], T * kvw);
    const host::TransposePart parts[3] = {{q, 0, qw}, {k, qw, kvw}, {v, qw + kvw, kvw}};
    host::transpose_parts(y, T, parts, shared ? 1 : 3);

    auto ta = std::chrono::steady_clock::now();
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row, pos0 = static_cast<size_t>(pos_);
    host::G4AttnGeom g;
    g.T = T; g.t_real = t_real; g.nh = qw / hd; g.kvh = gb.kvh; g.hd = hd; g.rot = gb.rot;
    g.pos0 = pos0; g.window = gb.window; g.eps = gb.eps;
    float* og = BlockScratch::fit(bs_.og, T * qw);
    const double* inv_freq = w_->per_row_globals.at(gb.ptab).inv_freq.data();
    const AttnWide& aw = gb.attn_wide;
    const bool wide_now = host::gemma4_use_wide(attn_wide_mode_, w_->ple.present(), pos0 + t_real, attn_wide_after_);
    if (lt.state_bfp && wide_now && aw.present() && T == gb.t) {
        // the 8-bit cache under fa_wide: it reads a bf16 copy of the cache, kept for the prefill and rounded to what
        // the cache holds, so its scores match decode's
        const size_t kvh = gb.kvh, cw = kvh * hd, re = 4 * cw, end = pos0 + t_real;
        KvShadow& sh = kv_shadow_[st.address()];
        const size_t need = pos0 + T + 32;
        if (sh.rows > pos0) sh.rows = pos0;
        size_t lo = sh.rows;                       // rows from here on go to the device this block
        if (need > sh.cap) {
            const size_t cap = (std::max(need, sh.cap * 2) + 4095) & ~size_t{4095};
            xrt::bo nb = alloc(cap * re);
            if (sh.rows) std::memcpy(nb.map<uint8_t*>(), sh.bo.map<const uint8_t*>(), sh.rows * re);
            sh.bo = nb;
            sh.cap = cap;
            lo = 0;                                 // the copied rows are only in the host's cache
        }
        uint16_t* s16 = sh.bo.map<uint16_t*>();
        const size_t have = shared ? end : pos0;
        size_t b0, b1;
        if (sh.rows < have) {
            kvbfp::block_span(row, sh.rows, have, &b0, &b1);
            read_back(st, b1 - b0, b0);
            const uint8_t* c = st.map<const uint8_t*>();
#pragma omp parallel for
            for (long long r = static_cast<long long>(sh.rows); r < static_cast<long long>(have); ++r) {
                std::vector<float> kf(hd), vf(hd);
                for (size_t h = 0; h < kvh; ++h) {
                    kvbfp::get(c, row, hd, static_cast<size_t>(r), h, kf.data(), vf.data());
                    uint16_t* d = s16 + static_cast<size_t>(r) * (re / 2) + h * hd;
                    for (size_t j = 0; j < hd; ++j) {
                        d[j] = f32_to_bf16(kf[j]);
                        d[cw + j] = f32_to_bf16(vf[j]);
                    }
                }
            }
        }
        xrt::bo& qb = globals_.at(aw.q);
        host::gemma4_attention_prep(g, q, shared ? nullptr : k, shared ? nullptr : v, hc_[l].qn.data(),
                                    shared ? nullptr : hc_[l].kn.data(), inv_freq, s16, re / 2, qb.map<uint16_t*>());
        if (!shared) {
            uint8_t* c = st.map<uint8_t*>();
#pragma omp parallel for
            for (long long r = static_cast<long long>(pos0); r < static_cast<long long>(end); ++r) {
                int8_t m[1024];
                uint16_t* d = s16 + static_cast<size_t>(r) * (re / 2);
                for (size_t h = 0; h < kvh; ++h) {
                    kvbfp::round_row(d + h * hd, hd, m);
                    kvbfp::round_row(d + cw + h * hd, hd, m);
                    kvbfp::put(c, row, hd, static_cast<size_t>(r), h, d + h * hd, d + cw + h * hd, m);
                }
            }
            kvbfp::block_span(row, pos0, end, &b0, &b1);
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, b1 - b0, b0);
        }
        // rows past the prompt are masked, but must not be NaN for P.V
        lo = std::min(lo, have);
        std::memset(s16 + end * (re / 2), 0, (need - end) * re);
        sh.rows = end;
        sh.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (need - lo) * re, lo * re);
        qb.sync(XCL_BO_SYNC_BO_TO_DEVICE, T * qw * 2, 0);
        Kern& kw = kerns_.at(aw.kernel);
        if (kw.fw_pos0 != pos0 || kw.fw_win != aw.window) {
            stream_patch::fw_apply(kw.iw(), kw.fw, pos0, aw.window, kw.fw_hd, kw.fw_kv_ld);
            kw.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            kw.fw_pos0 = pos0;
            kw.fw_win = aw.window;
        }
        kv_shadow_cur_ = &sh.bo;
        timing_.part0_ms += run(kw, {aw.q, "kvshadow", "kvshadow", aw.o}, l);
        kv_shadow_cur_ = nullptr;
        xrt::bo& ob = globals_.at(aw.o);
        read_back(ob, T * qw * 2, 0);
        const uint16_t* o16 = ob.map<const uint16_t*>();
        std::fill(og, og + T * qw, 0.f);
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(t_real * qw); ++i) og[i] = bf16_to_f32(o16[i]);
    } else if (lt.state_bfp) {
        // the 8-bit cache (kvbfp_host.hpp): the host attends over its rows as bf16 in a scratch, the block's own rows
        // rounded to what the cache keeps, then packs them into their 8-row blocks
        const size_t kvh = gb.kvh, cw = kvh * hd, re = 4 * cw, end = pos0 + t_real;   // a shared layer has kvw 0
        std::vector<uint16_t>& sc = bs_.kvb;
        BlockScratch::fit(sc, end * re / 2);
        const size_t have = shared ? end : pos0;
        size_t b0, b1;
        kvbfp::block_span(row, 0, std::max(have, end), &b0, &b1);
        b1 = std::min(b1, st.size());
        read_back(st, b1, 0);
        uint8_t* c = st.map<uint8_t*>();
#pragma omp parallel for
        for (long long r = 0; r < static_cast<long long>(have); ++r) {
            std::vector<float> kf(hd), vf(hd);
            for (size_t h = 0; h < kvh; ++h) {
                kvbfp::get(c, row, hd, static_cast<size_t>(r), h, kf.data(), vf.data());
                uint16_t* d = sc.data() + static_cast<size_t>(r) * (re / 2) + h * hd;
                for (size_t j = 0; j < hd; ++j) {
                    d[j] = f32_to_bf16(kf[j]);
                    d[cw + j] = f32_to_bf16(vf[j]);
                }
            }
        }
        g.kv_bfp = true;
        host::gemma4_attention(g, q, shared ? nullptr : k, shared ? nullptr : v, hc_[l].qn.data(),
                               shared ? nullptr : hc_[l].kn.data(), inv_freq, sc.data(), re / 2, og);
        if (!shared) {
#pragma omp parallel for
            for (long long r = static_cast<long long>(pos0); r < static_cast<long long>(end); ++r) {
                int8_t m[1024];
                const uint16_t* d = sc.data() + static_cast<size_t>(r) * (re / 2);
                for (size_t h = 0; h < kvh; ++h)
                    kvbfp::put(c, row, hd, static_cast<size_t>(r), h, d + h * hd, d + cw + h * hd, m);
            }
            kvbfp::block_span(row, pos0, end, &b0, &b1);
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, b1 - b0, b0);
        }
    } else if (wide_now && aw.present() && T == gb.t) {
        // OPEN-PREFILL-ATTN-WIDE: the host norms, rotates and writes the cache rows; scores, softmax and values are one
        // fa_wide dispatch over the cache (a shared layer's state is its source layer's buffer)
        xrt::bo& qb = globals_.at(aw.q);
        host::gemma4_attention_prep(g, q, shared ? nullptr : k, shared ? nullptr : v, hc_[l].qn.data(),
                                    shared ? nullptr : hc_[l].kn.data(), inv_freq, st.map<uint16_t*>(), row / 2,
                                    qb.map<uint16_t*>());
        if (!shared) st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, pos0 * row);
        qb.sync(XCL_BO_SYNC_BO_TO_DEVICE, T * qw * 2, 0);
        Kern& kw = kerns_.at(aw.kernel);
        if (kw.fw_pos0 != pos0 || kw.fw_win != aw.window) {
            stream_patch::fw_apply(kw.iw(), kw.fw, pos0, aw.window, kw.fw_hd, kw.fw_kv_ld);
            kw.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            kw.fw_pos0 = pos0;
            kw.fw_win = aw.window;
        }
        timing_.part0_ms += run(kw, {aw.q, "state", "state", aw.o}, l);
        xrt::bo& ob = globals_.at(aw.o);
        read_back(ob, T * qw * 2, 0);
        const uint16_t* o16 = ob.map<const uint16_t*>();
        std::fill(og, og + T * qw, 0.f);
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(t_real * qw); ++i) og[i] = bf16_to_f32(o16[i]);
    } else {
        const size_t lo = gb.window && pos0 + 1 > gb.window ? pos0 + 1 - gb.window : 0;
        const size_t need = (shared ? pos0 + t_real : pos0) - lo;                           // rows the host has not written
        if (need) read_back(st, need * row, lo * row);
        host::gemma4_attention(g, q, shared ? nullptr : k, shared ? nullptr : v, hc_[l].qn.data(),
                               shared ? nullptr : hc_[l].kn.data(), inv_freq, st.map<uint16_t*>(), row / 2, og);
        if (!shared) st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, pos0 * row);
    }
    timing_.attn_ms += ms_since(ta);

    gemm(gb.program[1], og, T, qw, hid, l, bs_.d_o);
    auto th = std::chrono::steady_clock::now();
    std::vector<double>& rows = bs_.d_row;
    std::vector<double>& res1 = bs_.d_res;
    BlockScratch::fit(rows, T * hid);
    BlockScratch::fit(res1, T * hid);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i) rows[static_cast<size_t>(i)] = bs_.d_o[static_cast<size_t>(i)];
    std::vector<float> t_attn, xm;
    rmsnorm_host(rows, T, hid, post_ln_w_bf16_[l], gb.eps, t_attn);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i)
        res1[static_cast<size_t>(i)] = xres[static_cast<size_t>(i)] + static_cast<double>(t_attn[static_cast<size_t>(i)]);
    rmsnorm_host(res1, T, hid, pre_ffn_w_[l], gb.eps, xm);
    timing_.tail_ms += ms_since(th);

    gemm(gb.program[2], xm.data(), T, hid, ff, l, bs_.d_gate);
    gemm(gb.program[3], xm.data(), T, hid, ff, l, bs_.d_up);
    th = std::chrono::steady_clock::now();
    float* h = BlockScratch::fit(bs_.d_h, T * ff);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * ff); ++i)
        h[i] = static_cast<float>(gelu_tanh(static_cast<double>(bs_.d_gate[static_cast<size_t>(i)])) *
                                  static_cast<double>(bs_.d_up[static_cast<size_t>(i)]));
    timing_.tail_ms += ms_since(th);
    gemm(gb.program[4], h, T, ff, hid, l, bs_.d_down);

    th = std::chrono::steady_clock::now();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i) rows[static_cast<size_t>(i)] = bs_.d_down[static_cast<size_t>(i)];
    std::vector<float> t_ffn;
    rmsnorm_host(rows, T, hid, post_ffn_w_[l], gb.eps, t_ffn);
    std::vector<float>& xf = bs_.xn;
    BlockScratch::fit(xf, T * hid);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i) {
        const size_t u = static_cast<size_t>(i);
        xres[u] = res1[u] + static_cast<double>(t_ffn[u]);
        xf[u] = static_cast<float>(xres[u]);
    }
    timing_.tail_ms += ms_since(th);

    const double sc = ple_w_.scalar[static_cast<size_t>(l)];
    if (D == 0) {                                  // the 12B: no per-layer input, only the layer scalar
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(T * hid); ++i) xres[static_cast<size_t>(i)] *= sc;
        return;
    }
    // the per-layer input: gate, GELU against this layer's input, projection, norm, residual, layer scalar
    gemm(gb.program[5], xf.data(), T, hid, D, l, bs_.d_gate);
    th = std::chrono::steady_clock::now();
    std::vector<float> gg(T * D);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * D); ++i) {
        const size_t t = static_cast<size_t>(i) / D, j = static_cast<size_t>(i) % D;
        gg[static_cast<size_t>(i)] = static_cast<float>(gelu_tanh(static_cast<double>(bs_.d_gate[static_cast<size_t>(i)])) *
                                                        static_cast<double>(ple[t * L * D + static_cast<size_t>(l) * D + j]));
    }
    timing_.tail_ms += ms_since(th);
    gemm(gb.program[6], gg.data(), T, D, hid, l, bs_.d_down);
    th = std::chrono::steady_clock::now();
    const std::vector<float>& pn = ple_w_.norm[static_cast<size_t>(l)];
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const float* pr = bs_.d_down.data() + static_cast<size_t>(t) * hid;
        double ss = 0.0;
        for (size_t c = 0; c < hid; ++c) ss += static_cast<double>(pr[c]) * pr[c];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hid) + w_->ple.eps);
        double* xr = xres.data() + static_cast<size_t>(t) * hid;
        for (size_t c = 0; c < hid; ++c) xr[c] = (xr[c] + static_cast<double>(pr[c]) * inv * pn[c]) * sc;
    }
    timing_.tail_ms += ms_since(th);
}

void Core::step_block_gemma4(const std::vector<int>& ids, size_t t_real, bool want_logits) {
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    const size_t T = ids.size(), hid = w_->hidden;
    std::vector<double> xres(T * hid);
    {
        std::vector<float> row(hid);
        for (size_t t = 0; t < T; ++t) {
            embedding_row(static_cast<size_t>(ids[t]), row.data());
            for (size_t c = 0; c < hid; ++c) xres[t * hid + c] = static_cast<double>(row[c]);
        }
    }
    // any other step since the last block may have changed the cache under the bf16 copies
    if (static_cast<size_t>(pos_) != kv_shadow_end_) kv_shadow_.clear();
    std::vector<float> ple;
    if (w_->ple.present()) ple_block(ids, xres, T, ple);
    for (int l = 0; l < nl_; ++l) {
        if (types_[l]->gemm_block.t == 0 || types_[l]->gemm_block.kind != "gemma4")
            throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + " (" + types_[l]->name + ") has no gemma4 block route");
        gemma4_layer(l, xres, T, t_real, ple);
    }
    pos_ += static_cast<int>(t_real);
    kv_shadow_end_ = static_cast<size_t>(pos_);
    if (want_logits) kv_shadow_.clear();     // the prompt is in; decode reads the 8-bit cache only
    block_logits_.clear();
    std::vector<float> row(hid);
    if (block_logits_all_)
        for (size_t t = 0; t < t_real; ++t) {
            for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xres[t * hid + c]);
            tail_logits(row.data());
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) {
        for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xres[(t_real - 1) * hid + c]);
        tail_logits(row.data());
    }
    timing_.total_ms = ms_since(t0);
}

void Core::shuttle_buf(xrt::bo& wide, xrt::bo& scratch1, size_t token, size_t act_bytes, bool wide_to_scratch,
                       size_t region_off, size_t region_bytes) {
    // `wide` is an explicit argument rather than a fixed per-layer buffer
    // because the GEMM route's T-wide attention scratch ("gact") is a
    // GLOBAL, not per-layer (act_bytes is uniform across every Granite dense
    // layer, so a per-layer copy would only cost memory).
    //
    // Only [region_off, region_off + region_bytes) moves. The attention dispatch reads
    // q / k / v and writes og and touches nothing else in `act` (designs/dense/dx_attn.py
    // says so in its own header), so shuttling the WHOLE buffer moved about nine bytes
    // for every one that mattered -- 590 KB per token per layer, which at T x layers
    // dispatches a block is gigabytes of sync traffic for nothing. region_bytes == 0
    // keeps the original whole-buffer behaviour for any other caller.
    const size_t n = region_bytes ? region_bytes : act_bytes;
    const size_t r = region_bytes ? region_off : 0;
    const size_t off = token * act_bytes + r;
    if (wide_to_scratch) {
        read_back(wide, n, off);
        std::memcpy(scratch1.map<uint8_t*>() + r, wide.map<uint8_t*>() + off, n);
        scratch1.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, r);
    } else {
        read_back(scratch1, n, r);
        std::memcpy(wide.map<uint8_t*>() + off, scratch1.map<uint8_t*>() + r, n);
        wide.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, off);
    }
}

void Core::rmsnorm_host(const std::vector<double>& x, size_t T, size_t hid, const std::vector<uint16_t>& w_bf16,
                        double eps, std::vector<float>& out, size_t groups) {
    // Reduction AND the final multiply both in fp64 (trap 11: a fp32
    // reduction over 2560+ terms is not a safe correctness metric at this
    // width). out[t,k] = x[t,k]/sqrt(mean_k(x^2)+eps)*w[k].
    // groups > 1 (K2's GroupRMSNorm, Stage 2.2): each row splits into `groups`
    // equal groups, the mean runs over the group alone, eps stays inside the
    // sqrt -- the LN_GROUPS semantics the `ln` design bakes into the NPU
    // kernel (E3's variant C). groups = 1 runs the identical single-group
    // loop the plain form had, so pre-2.2 behaviour is bit-exact.
    out.assign(T * hid, 0.f);
    // Over tokens, which are independent: each row's reduction and its own rms stay
    // exactly where they were, so this is bit-exact against the serial form (the same
    // argument, and the same gate, as the 35B's host DeltaNet conv).
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const double* row = &x[static_cast<size_t>(t) * hid];
        float* orow = &out[static_cast<size_t>(t) * hid];
        const size_t gw = hid / groups;   // the manifest gate guarantees groups divides hid
        for (size_t gi = 0; gi < groups; ++gi) {
            const double* grp = row + gi * gw;
            double ss = 0;
            for (size_t k = 0; k < gw; ++k) ss += grp[k] * grp[k];
            const double rms = std::sqrt(ss / static_cast<double>(gw) + eps);
            for (size_t k = 0; k < gw; ++k) {
                const double w = static_cast<double>(bf16_to_f32(w_bf16[gi * gw + k]));
                orow[gi * gw + k] = static_cast<float>((grp[k] / rms) * w);
            }
        }
    }
}

void Core::rmsnorm_host(const std::vector<double>& x, size_t T, size_t hid, const std::vector<float>& w_f32,
                        double eps, std::vector<float>& out, size_t groups) {
    // Same reduction as the bf16 overload; the weight arrives already dequantised to f32
    // (read straight from the file, not sliced from packed consts bytes -- see its caller).
    // groups carries the same GroupRMSNorm split as the bf16 overload.
    out.assign(T * hid, 0.f);
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const double* row = &x[static_cast<size_t>(t) * hid];
        float* orow = &out[static_cast<size_t>(t) * hid];
        const size_t gw = hid / groups;
        for (size_t gi = 0; gi < groups; ++gi) {
            const double* grp = row + gi * gw;
            double ss = 0;
            for (size_t k = 0; k < gw; ++k) ss += grp[k] * grp[k];
            const double rms = std::sqrt(ss / static_cast<double>(gw) + eps);
            for (size_t k = 0; k < gw; ++k)
                orow[gi * gw + k] = static_cast<float>((grp[k] / rms) * static_cast<double>(w_f32[gi * gw + k]));
        }
    }
}

void Core::tile_gemm_x(const std::vector<float>& x_tk, size_t T, size_t K, std::vector<uint16_t>& out) {
    out.assign(K * T, 0);
    host::tile_x(x_tk.data(), T, K, out.data());
}

void Core::tile_gemm_x_reference(const std::vector<float>& x_tk, size_t T, size_t K, std::vector<uint16_t>& out) {
    // [T,K] fp32 -> bf16, pre-tiled [K,T] "k,n" order (K_TILE=64, MAC 8x8,
    // tile_n=32 -- gemm_q4_prefill.py's own GQP_TILE_N default), matching
    // open_npue/npue_pack.cpp's tile_b algorithm exactly (copied, not
    // called -- that function has internal linkage in its own translation
    // unit). `x_tk` is [T,K] row-major (T rows of K elements, this route's
    // own natural RMSNorm-output layout); the transpose to logical [K,T] is
    // done by indexing, not a separate pass.
    constexpr size_t TK = 64, MAC = 8, TN = 32;
    if (K % TK || T % TN)
        throw std::runtime_error("open_qwen36: gemm-route tile_gemm_x: K=" + std::to_string(K) + " or T=" +
                                 std::to_string(T) + " does not tile by (" + std::to_string(TK) + "," + std::to_string(TN) + ")");
    out.assign(K * T, 0);
    size_t w = 0;
    for (size_t kb = 0; kb < K / TK; ++kb)
        for (size_t nb = 0; nb < T / TN; ++nb)
            for (size_t si = 0; si < TK / MAC; ++si)
                for (size_t ti = 0; ti < TN / MAC; ++ti)
                    for (size_t s = 0; s < MAC; ++s)
                        for (size_t t = 0; t < MAC; ++t) {
                            const size_t r = kb * TK + si * MAC + s;  // K index
                            const size_t c = nb * TN + ti * MAC + t;  // T index
                            out[w++] = f32_to_bf16(x_tk[c * K + r]);
                        }
}

void Core::host_attn_layer(int l, const std::vector<float>& y_qkv3, size_t T, std::vector<float>& og) {
    // Stage 2.5 Gate B (OFLM_OPEN_HOST_ATTN=1). The dxB dispatch's semantics on the
    // host (attn.h line 22): for head h (kv head h / (nh/kvh)), s_t = q'_h . K_t /
    // sqrt(hd) over t in [0, pos] -- cache rows plus the block's own new rows --
    // softmax with an fp32 max / fp64 denominator, and o = softmax(s) V in fp32.
    // RoPE: half-split pairs (i, i + rot/2) over the head's first rot dims, the
    // manifest's own rope_inv_freq, exactly what the ptab records were built
    // from (pools.cpp build_ptab_record) and what block_host's rope() applies.
    // No qk-norm, no output gate: the K2 dense shape. The new cache rows are
    // written bf16, and the row the softmax sees IS the rounded one (the
    // kernel reads the bf16 cache, so the host path rounds identically here).
    if (!host_attn_refusal_.empty()) throw std::runtime_error("open_qwen36: host attention: " + host_attn_refusal_);
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const size_t qw = gb.qw, kvw = gb.kvw;
    // Geometry from the manifest's own check data -- the same numbers
    // check_model compares config.json against, so they cannot drift from
    // the model the engine was built for. Anything else: refuse (fail-closed).
    const size_t nh = w_->hf_config_check.at("num_attention_heads").get<size_t>();
    const size_t kvh = w_->hf_config_check.at("num_key_value_heads").get<size_t>();
    const size_t hd = w_->hf_config_check.at("head_dim").get<size_t>();
    const size_t half = w_->rotary_dim / 2;
    if (qw != nh * hd || kvw != kvh * hd || nh % kvh || w_->rotary_dim > hd ||
        half != w_->rope_inv_freq.size() || half * 2 != hd)
        throw std::runtime_error("open_qwen36: host attention: this model's attention geometry is "
                                 "not the full-rotary no-qknorm no-gate dense shape this path "
                                 "implements (refusing rather than computing it wrong)");
    const size_t grp = nh / kvh, P0 = static_cast<size_t>(pos_), rows = P0 + T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const std::vector<double>& inv_freq = w_->rope_inv_freq;

    xrt::bo& st = buffer(gb.attn_args[3], l);          // "state" under its manifest name
    const size_t row_elems = lt.state_row / 2;          // bf16 elements per row: [K kvw | V kvw]
    uint16_t* kv = st.map<uint16_t*>();

    auto th = std::chrono::steady_clock::now();
    if (P0 > 0) read_back(st, P0 * lt.state_row, 0);    // the cached window, once per layer

    // K/V window as f32: rows [0, P0) from the bf16 cache, [P0, rows) filled below.
    std::vector<float> K(rows * kvw), V(rows * kvw), Q(T * qw);
#pragma omp parallel for
    for (long long r = 0; r < static_cast<long long>(P0); ++r)
        for (size_t j = 0; j < kvw; ++j) {
            K[static_cast<size_t>(r) * kvw + j] = bf16_to_f32(kv[static_cast<size_t>(r) * row_elems + j]);
            V[static_cast<size_t>(r) * kvw + j] = bf16_to_f32(kv[static_cast<size_t>(r) * row_elems + kvw + j]);
        }

    // Phase A (per token, disjoint cache rows): rope q into Q, rope k and round
    // it into the bf16 cache row, round v likewise. The manifest's pairing law:
    // half-split pairs (i, i + half) by default; an interleaved family
    // (rope_pairing "interleaved" -- llama.cpp's NORM layout) pairs (2i, 2i + 1).
    // Padding tokens are computed
    // too -- the NPU path dispatches them as well, and real columns never read
    // rows behind them, so the real outputs do not depend on the padding.
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const size_t tk = static_cast<size_t>(t), p = P0 + tk;
        for (size_t h = 0; h < nh; ++h) {
            float* qh = Q.data() + tk * qw + h * hd;   // y_qkv3 is [n_qkv3, T]: column tk
            for (size_t j = 0; j < hd; ++j) qh[j] = y_qkv3[(h * hd + j) * T + tk];
            for (size_t i = 0; i < half; ++i) {
                const double a = static_cast<double>(p) * inv_freq[i];
                const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
                const size_t b1 = w_->rope_interleaved ? 2 * i : i;
                const size_t b2 = w_->rope_interleaved ? b1 + 1 : i + half;
                const float x1 = qh[b1], x2 = qh[b2];
                qh[b1] = x1 * c - x2 * s;
                qh[b2] = x2 * c + x1 * s;
            }
        }
        for (size_t h = 0; h < kvh; ++h)
            for (size_t i = 0; i < half; ++i) {
                const double a = static_cast<double>(p) * inv_freq[i];
                const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
                const size_t b1 = w_->rope_interleaved ? 2 * i : i;
                const size_t b2 = w_->rope_interleaved ? b1 + 1 : i + half;
                const float x1 = y_qkv3[(qw + h * hd + b1) * T + tk];
                const float x2 = y_qkv3[(qw + h * hd + b2) * T + tk];
                K[p * kvw + h * hd + b1] = x1 * c - x2 * s;
                K[p * kvw + h * hd + b2] = x2 * c + x1 * s;
            }
        for (size_t j = 0; j < kvw; ++j) {
            const float vj = y_qkv3[(qw + kvw + j) * T + tk];
            const uint16_t kb = f32_to_bf16(K[p * kvw + j]), vb = f32_to_bf16(vj);
            kv[p * row_elems + j] = kb;
            kv[p * row_elems + kvw + j] = vb;
            K[p * kvw + j] = bf16_to_f32(kb);         // the softmax sees the rounded row
            V[p * kvw + j] = bf16_to_f32(vb);
        }
    }

    // Phase B (per (head, token) pair, disjoint og slices): the causal window
    // [0, p] inclusive, max-softmax in the same numerics block_host's
    // attention_block uses (fp32 dots, fp64 denominator).
    const long long pairs = static_cast<long long>(nh) * static_cast<long long>(T);
#pragma omp parallel for schedule(dynamic, 8)
    for (long long pr = 0; pr < pairs; ++pr) {
        const size_t h = static_cast<size_t>(pr) / T;
        const size_t tk = static_cast<size_t>(pr) % T, p = P0 + tk;
        const float* qv = Q.data() + tk * qw + h * hd;
        const size_t kh_off = (h / grp) * hd;
        std::vector<float> s(p + 1);
        float mx = -1e30f;
        for (size_t r = 0; r <= p; ++r) {
            const float* kr = K.data() + r * kvw + kh_off;
            float acc = 0;
            for (size_t j = 0; j < hd; ++j) acc += kr[j] * qv[j];
            s[r] = acc * scale;
            mx = std::max(mx, s[r]);
        }
        double denom = 0;
        for (size_t r = 0; r <= p; ++r) {
            s[r] = std::exp(s[r] - mx);
            denom += s[r];
        }
        const float inv = static_cast<float>(1.0 / denom);
        float* out = og.data() + tk * qw + h * hd;
        for (size_t j = 0; j < hd; ++j) out[j] = 0;
        for (size_t r = 0; r <= p; ++r) {
            const float* vr = V.data() + r * kvw + kh_off;
            const float a = s[r] * inv;
            for (size_t j = 0; j < hd; ++j) out[j] += a * vr[j];
        }
    }
    st.sync(XCL_BO_SYNC_BO_TO_DEVICE, T * lt.state_row, P0 * lt.state_row);
    timing_.route_ms += ms_since(th);
}

void Core::dense_attention_block(int l, const std::vector<float>& y_qkv3, size_t T, size_t t_real,
                                 std::vector<float>& og) {
    const auto t0 = std::chrono::steady_clock::now();
    const double mid0 = timing_.mid_ms;
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const AttnBlock& ab = gb.attn_block;
    const HostConsts& hc = hc_[l];
    const size_t qw = gb.qw, kvw = gb.kvw, hd = ab.hd;
    // The geometry the products were built for, against what this layer's projection produces;
    // attention_npu checks m against the group size times T. qkvnorm_rope (Gemma 4) carries its
    // own rotation, scale and window per layer type; the others take the layout's rotation.
    const bool g4 = ab.prep == "qkvnorm_rope";
    const bool qknorm = ab.prep == "qknorm_rope" || g4;
    const size_t rot = g4 ? ab.rot : w_->rotary_dim;
    if ((!qknorm && ab.prep != "rope") || qw % hd || kvw % hd || (qw / hd) % (kvw / hd) || rot > hd ||
        (qknorm && (hc.qn.size() != hd || hc.kn.size() != hd)))
        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": the dense attention products were built for "
                                 "head dim " + std::to_string(hd) + ", which this layer's q / k / v widths do not divide into");
    // y [n_qkv3, T] straight into the [T, width] parts attention_prep reads
    auto tt = std::chrono::steady_clock::now();
    float* q = BlockScratch::fit(bs_.part[0], T * qw);
    float* k = BlockScratch::fit(bs_.part[1], T * kvw);
    float* v = BlockScratch::fit(bs_.part[2], T * kvw);
    const host::TransposePart parts[3] = {{q, 0, qw}, {k, qw, kvw}, {v, qw + kvw, kvw}};
    host::transpose_parts(y_qkv3.data(), T, parts, 3);
    timing_.gemm_tr_ms += ms_since(tt);
    // The window's cached rows on the host map. A decode step (or a dxB block) writes them on
    // the device, so read them back on every block that has any.
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row, pos0 = static_cast<size_t>(pos_);
    host::AttnGeom g;
    g.T = T; g.t_real = t_real; g.nh = qw / hd; g.kvh = kvw / hd; g.hd = hd; g.rot = rot;
    g.pos0 = pos0; g.eps = gb.eps; g.rope_il = w_->rope_interleaved;
    g.kv_pair = w_->attn_kv_pair;
    if (g4) {
        g.scale = ab.scale; g.pair = ab.rope_pair; g.window = ab.window; g.vnorm = true;
    }
    // only the rows a window reaches: [first, pos0)
    const size_t first = host::attn_first_row(g);
    tt = std::chrono::steady_clock::now();
    if (pos0 > first) read_back(st, (pos0 - first) * row, first * row);
    timing_.state_ms += ms_since(tt);
    tt = std::chrono::steady_clock::now();
    float* Q = BlockScratch::fit(bs_.qrope, T * qw);
    host::attention_prep(g, q, k, v, qknorm ? hc.qn.data() : nullptr, qknorm ? hc.kn.data() : nullptr,
                         g4 ? ab.inv_freq.data() : w_->rope_inv_freq.data(), st.map<uint16_t*>(), row / 2, Q);
    timing_.mid_ms += ms_since(tt);
    og.assign(T * qw, 0.f);
    // attention_npu books its dispatches as part0 and its host stages as part1, the full layers'
    // columns; on this route the GEMM column is the five projections and the attention column
    // (route_ms, below) holds all of the attention, so the stage line compares with the dxB loop's
    const double p0 = timing_.part0_ms, p1 = timing_.part1_ms;
    attention_npu(l, g, Q, nullptr, st.map<uint16_t*>(), row / 2, og.data());
    timing_.part0_ms = p0;
    timing_.part1_ms = p1;
    tt = std::chrono::steady_clock::now();
    st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, pos0 * row);
    timing_.state_ms += ms_since(tt);
    timing_.attn_ms += timing_.mid_ms - mid0;
    timing_.route_ms += ms_since(t0);       // the dense route's attention column, as the dxB loop's
}

void Core::step_gemm_block_layer(int l, std::vector<double>& xres, size_t T, size_t t_real, int stages,
                                 std::vector<float>* y_io, std::vector<float>* og_io) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const size_t hid = w_->hidden, qw = gb.qw, kvw = gb.kvw, ff = gb.ff;
    const size_t n_qkv3 = qw + 2 * kvw;
    if (t_real == 0) t_real = T;

    // One GEMM dispatch: tile `x` [T,K] -> upload -> run -> download `y` [N,T].
    // Timing: part0_ms sums ALL 5 GEMM dispatches
    // (qkv3, o, gate, up, down); route_ms (otherwise unused by a dense/Granite
    // layer type -- no MoE routing here) is repurposed for the T attention
    // (dxB) dispatches below, so the two are cleanly separable instead of
    // both landing in part1_ms.
    // Tile x [T, K] (padded to the compiled gb.t columns) into step idx's x global and sync it.
    auto stage_x = [&](size_t idx, const std::vector<float>& x, size_t K) {
        const Step& s = gb.program[idx];
        auto tt = std::chrono::steady_clock::now();
        // Stage 2.6 Gate B: the GEMM's instruction stream is compiled for gb.t
        // tokens (256 in every set this repo emits -- gemm_q4_prefill.py: "T is
        // still compiled in"), so a T < gb.t call (the host decode route's T=1)
        // runs the SAME dispatch with the real tokens in columns [0, T) and
        // zeros in the padding columns -- the padding invariance the block
        // route already relies on for short tails (hardware-proven: 2.1/2.2's
        // C gates ran 22 real columns against 234 padding ones and matched the
        // sequential route). The output side reads back the kernel's whole
        // [N, gb.t] and keeps the T real columns.
        if (T > gb.t)
            throw std::runtime_error("open_qwen36: gemm route: T=" + std::to_string(T) +
                                     " exceeds the kernel set's compiled " + std::to_string(gb.t));
        xrt::bo& xb = buffer(s.args[1], 0);
        // OPEN-PREFILL-BFP16: a bfp16 step's x is gemm_bfp16's A operand, nine bytes per eight values
        const bool bfp = s.fmt == "bfp16";
        if (s.a_from == "split3")
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": a split3 step runs on the layer-major route only");
        const size_t x_bytes = bfp ? gb.t * K / 8 * BFP16_BLOCK_BYTES : gb.t * K * 2;
        if (xb.size() < x_bytes)
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": the x global " + s.args[1] + " is smaller than [" +
                                     std::to_string(gb.t) + ", " + std::to_string(K) + "]");
        auto pack = [&](const float* xs) {
            if (bfp) host::bfp16_pack_a(xs, gb.t, K, Bfp16Tiling{}, xb.map<uint8_t*>());
            else host::tile_x(xs, gb.t, K, xb.map<uint16_t*>());
        };
        if (T == gb.t) {
            pack(x.data());      // straight into the mapped buffer
        } else {
            std::vector<float> xp(gb.t * K, 0.f);
            for (size_t r = 0; r < T; ++r)
                for (size_t c = 0; c < K; ++c) xp[r * K + c] = x[r * K + c];
            pack(xp.data());
        }
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, x_bytes, 0);
        timing_.gemm_tile_ms += ms_since(tt);
    };
    // Stage x (unless x is null: the step's x global already holds it, tiled and on the device),
    // run step idx, and pull its output [N, Tk] back into the step's y buffer; returns Tk, the
    // columns the kernel wrote.
    auto gemm_dispatch = [&](size_t idx, const std::vector<float>* x, size_t K, size_t N) -> size_t {
        const Step& s = gb.program[idx];
        if (x) stage_x(idx, *x, K);
        Kern& k = kerns_.at(s.kernel);
        // a bfp16 step's y is c-tiled over the weight's padded rows
        const size_t rows = s.fmt == "bfp16" ? s.n_pad : N;
        xrt::bo& yb = buffer(s.args[2], 0);
        if (rows < N || yb.size() < rows * gb.t * 4)
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": the y global " + s.args[2] + " is smaller than [" +
                                     std::to_string(rows) + ", " + std::to_string(gb.t) + "]");
        timing_.part0_ms += run(k, s.args, l);
        auto tt = std::chrono::steady_clock::now();
        read_back(yb, rows * gb.t * 4, 0);
        timing_.gemm_tr_ms += ms_since(tt);
        return static_cast<size_t>(gb.t);
    };
    // dit_gemm (OPEN-PREFILL-GEMM8): x [T, K] as bf16 rows in, bf16 [gb.t, N] rows back, args (x, weight, y)
    auto dit_dispatch = [&](size_t idx, const std::vector<float>& x, size_t K, size_t N) -> const uint16_t* {
        const Step& s = gb.program[idx];
        auto tt = std::chrono::steady_clock::now();
        xrt::bo& ab = buffer(s.args[1], 0);
        xrt::bo& cb = buffer(s.args[2], 0);
        if (T > gb.t || ab.size() < gb.t * K * 2 || cb.size() < gb.t * N * 2)
            throw std::runtime_error("open_qwen36: dit gemm " + s.kernel + ": T " + std::to_string(T) + " or its buffers do not fit");
        uint16_t* a = ab.map<uint16_t*>();
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(T * K); ++i) a[i] = f32_to_bf16(x[static_cast<size_t>(i)]);
        if (T < gb.t) std::memset(a + T * K, 0, (gb.t - T) * K * 2);
        ab.sync(XCL_BO_SYNC_BO_TO_DEVICE, gb.t * K * 2, 0);
        timing_.gemm_tile_ms += ms_since(tt);
        timing_.part0_ms += run(kerns_.at(s.kernel), {s.args[1], s.args[0], s.args[2]}, l);
        tt = std::chrono::steady_clock::now();
        read_back(cb, gb.t * N * 2, 0);
        timing_.gemm_tr_ms += ms_since(tt);
        return cb.map<const uint16_t*>();
    };
    const bool dit = gb.gemm == "dit";
    // The output as the kernel wrote it, [N, T]: the fused input projection, whose three parts
    // the attention paths split by row range.
    auto run_gemm = [&](size_t idx, const std::vector<float>& x, size_t K, size_t N, std::vector<float>& y_out) {
        const Step& s = gb.program[idx];
        if (dit) {
            const uint16_t* c = dit_dispatch(idx, x, K, N);
            auto tt = std::chrono::steady_clock::now();
            y_out.resize(N * T);
#pragma omp parallel for
            for (long long n = 0; n < static_cast<long long>(N); ++n)
                for (size_t t = 0; t < T; ++t) y_out[static_cast<size_t>(n) * T + t] = bf16_to_f32(c[t * N + static_cast<size_t>(n)]);
            timing_.gemm_tr_ms += ms_since(tt);
            return;
        }
        const size_t Tk = gemm_dispatch(idx, &x, K, N);
        auto tt = std::chrono::steady_clock::now();
        const float* y = buffer(s.args[2], 0).map<float*>();
        y_out.resize(N * T);
        if (s.fmt == "bfp16") {
            float* un = Tk == T ? y_out.data() : BlockScratch::fit(bs_.d_un, N * Tk);
            host::bfp16_untile_c(y, Tk, s.n_pad, Bfp16Tiling{}, N, un);
            y = un;
        }
        if (Tk == T) {
            if (y != y_out.data()) std::memcpy(y_out.data(), y, N * T * 4);
        } else {
            for (size_t n = 0; n < N; ++n)
                for (size_t t = 0; t < T; ++t) y_out[n * T + t] = y[n * Tk + t];
        }
        timing_.gemm_tr_ms += ms_since(tt);
    };
    // The output as token rows, [T, N] (rows past T are padding): everything after the attention
    // reads a token's row at a time, which over [N, T] is a T-float stride per element.
    auto run_gemm_rows = [&](size_t idx, const std::vector<float>* x, size_t K, size_t N, std::vector<float>& out) {
        const Step& s = gb.program[idx];
        if (dit) {
            const uint16_t* c = dit_dispatch(idx, *x, K, N);
            auto tt = std::chrono::steady_clock::now();
            float* o = BlockScratch::fit(out, gb.t * N);
#pragma omp parallel for
            for (long long i = 0; i < static_cast<long long>(gb.t * N); ++i) o[i] = bf16_to_f32(c[static_cast<size_t>(i)]);
            timing_.gemm_tr_ms += ms_since(tt);
            return;
        }
        const size_t Tk = gemm_dispatch(idx, x, K, N);
        auto tt = std::chrono::steady_clock::now();
        const float* y = buffer(s.args[2], 0).map<float*>();
        if (s.fmt == "bfp16") host::bfp16_rows_c(y, Tk, s.n_pad, Bfp16Tiling{}, Tk, N, BlockScratch::fit(out, Tk * N));
        else host::transpose(y, N, Tk, BlockScratch::fit(out, Tk * N));
        timing_.gemm_tr_ms += ms_since(tt);
    };

    // The stages a call runs (kStageQkv | kStageAttn | kStageRest, all by default): a layer-major
    // prompt runs each one over every block before the next, carrying the qkv3 output and og
    // between them in y_io / og_io; a call of all three keeps both local.
    std::vector<float> y_local, og_local;
    std::vector<float>& y_qkv3 = y_io ? *y_io : y_local;  // [n_qkv3, T] row-major f32
    std::vector<float>& og = og_io ? *og_io : og_local;

    // ---- entry RMSNorm, GEMM A' (qkv3, real q|k|v pool weight, ONE dispatch) ----
    if (stages & kStageQkv) {
    std::vector<float>& xnorm = bs_.d_xn;
    {
        // Stage 2.5 Gate A: the entry norm was the one stage without its own clock
        // (it lived in the residue). Measurement only, code untouched.
        auto tn = std::chrono::steady_clock::now();
        rmsnorm_host(xres, T, hid, ln_w_bf16_[l], gb.eps, xnorm, gb.norm_groups);
        timing_.prenorm_ms += ms_since(tn);
    }
    run_gemm(0, xnorm, hid, n_qkv3, y_qkv3);
    }

    // ---- Stage 2.5 Gate B: the attention half either on the host (opt-in; the
    // Stage 2.6 decode route forces the same branch via in_host_decode_) or
    // as the T single-token dxB dispatches. The NPU path below is untouched.
    if (stages & kStageAttn) {
    og.assign(T * qw, 0.f);
    if (host_attn_on_ || in_host_decode_) {
        host_attn_layer(l, y_qkv3, T, og);
    } else if (attn_block_on_ && gb.attn_block.present() && !gb.attn_block.prep.empty()) {
        // the two NPU products per kv head (OPEN-PREFILL-ATTN), for a family whose set declares
        // the host half they need; OFLM_OPEN_ATTN_BLOCK=0 keeps the dxB dispatches below
        dense_attention_block(l, y_qkv3, T, t_real, og);
    } else {
    // ---- T single-token dxB dispatches, position-patched, through a GLOBAL
    // T-wide "gact" scratch buffer, shuttled one token at a time via
    // shuttle_buf() -- proven on hardware before this was wired in. ----
    xrt::bo& gact = buffer("gact", 0);
    xrt::bo& act1 = buffer("act", l);
    const size_t AD = lt.act_bytes;
    {
        // Fill gact's Q/K/V region for every token from y_qkv3's columns
        // (f32 bytes, matching the T=1 "act" buffer's own AD_Q/AD_KVN format
        // -- the SAME format Core::step() writes there today).
        auto tq = std::chrono::steady_clock::now();
        uint8_t* gbase = gact.map<uint8_t*>();
        std::memset(gbase, 0, T * AD);
#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(T); ++t) {
            const size_t tk = static_cast<size_t>(t);
            uint8_t* base = gbase + tk * AD;
            float* qd = reinterpret_cast<float*>(base + gb.ad_q);
            float* kd = reinterpret_cast<float*>(base + gb.ad_kvn);
            float* vd = reinterpret_cast<float*>(base + gb.ad_kvn + kvw * 4);
            for (size_t c = 0; c < qw; ++c) qd[c] = y_qkv3[c * T + tk];
            for (size_t c = 0; c < kvw; ++c) kd[c] = y_qkv3[(qw + c) * T + tk];
            for (size_t c = 0; c < kvw; ++c) vd[c] = y_qkv3[(qw + kvw + c) * T + tk];
        }
        gact.sync(XCL_BO_SYNC_BO_TO_DEVICE, T * AD, 0);
        timing_.qkv_scatter_ms += ms_since(tq);   // Stage 2.5: split out of gemm_tr_ms
    }
    // The attention dispatch reads q / k / v and writes og, so only those two ranges of a
    // token's slice move between the wide scratch and the layer's own act. q, k and v are
    // laid out consecutively (ad_q -> ad_kvn -> ad_og), so the read side is one range.
    const size_t qkv_off = gb.ad_q, qkv_bytes = gb.ad_og - gb.ad_q, og_bytes = qw * 2;
    {
        Kern& dxb = kerns_.at(gb.attn_kernel);
        const std::vector<std::string>& attn_args = gb.attn_args;
        for (size_t tk = 0; tk < T; ++tk) {
            const uint64_t pos = static_cast<uint64_t>(pos_) + tk;
            // Stage 2.5 Gate A: the four phases of one dxB dispatch, each with its
            // own clock, so the per-window regression comes out of a single run.
            double p_ms, prep_ms, sub_ms = 0, wait_ms = 0, r_ms;
            auto tp = std::chrono::steady_clock::now();
            stream_patch::attn_apply(dxb.iw(), dxb.attn, pos, dxb.geom);
            dxb.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            p_ms = ms_since(tp);
            timing_.moe_patch_ms += p_ms;
            auto ts = std::chrono::steady_clock::now();
            shuttle_buf(gact, act1, tk, AD, /*wide_to_scratch=*/true, qkv_off, qkv_bytes);
            prep_ms = ms_since(ts);
            timing_.moe_prep_ms += prep_ms;
            // run_split instead of run -- the SAME code path (run() is run_split's
            // halves summed), but submit and device-wait land in the phase log
            // separately. timing_.route_ms semantics unchanged (submit + wait).
            std::tie(sub_ms, wait_ms) = run_split(dxb, attn_args, l);
            timing_.route_ms += sub_ms + wait_ms;
            if (dispatch_log_) dispatch_stats_[dxb.name].add(sub_ms + wait_ms);  // run() did this; run_split does not
            ts = std::chrono::steady_clock::now();
            shuttle_buf(gact, act1, tk, AD, /*wide_to_scratch=*/false, gb.ad_og, og_bytes);
            r_ms = ms_since(ts);
            timing_.moe_read_ms += r_ms;
            if (dxb_log_)
                std::fprintf(dxb_log_, "dxb,%d,%llu,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                             l, static_cast<unsigned long long>(pos), p_ms, prep_ms, sub_ms, wait_ms, r_ms);
        }
    }
    // ---- read back AD_OG (bf16, qw elements/token) as [T,qw] f32 -----------
    {
        auto to = std::chrono::steady_clock::now();
        const uint8_t* base = gact.map<uint8_t*>();   // the og ranges are already host-side
#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(T); ++t) {
            const size_t tk = static_cast<size_t>(t);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(base + tk * AD + gb.ad_og);
            for (size_t c = 0; c < qw; ++c) og[tk * qw + c] = bf16_to_f32(src[c]);
        }
        timing_.mid_ms += ms_since(to);
    }
    }  // end of the NPU dxB path (the host branch filled og above)
    }  // end of the attention stage
    if (!(stages & kStageRest)) return;

    // ---- GEMM O (o_proj, real weight, reusing the "qkv"-shaped context) ---
    // From here on every intermediate is token rows in scratch kept across layers and blocks:
    // the values are what the [N, T] form gave, read contiguously and never re-zeroed.
    std::vector<float>& y_o = bs_.d_o;       // [T, hid]
    run_gemm_rows(1, &og, qw, hid, y_o);

    // ---- host: residual add, post-attention RMSNorm ------------------------
    // Plain: res1 = xres + y_o; xm = post_attn_norm(res1). Sandwich (Gemma 3): the norm sits
    // on the attention OUTPUT before it joins the residual, and a SEPARATE weight
    // (pre_feedforward_layernorm) norms the resulting residual to produce xm --
    // post_attention_layernorm and pre_feedforward_layernorm are different tensors here,
    // where the plain chain has only the one.
    auto th = std::chrono::steady_clock::now();
    std::vector<double>& res1 = bs_.d_res;   // [T, hid]
    BlockScratch::fit(res1, T * hid);
    std::vector<float>& xm = bs_.d_xm;
    if (gb.sandwich) {
        // the norm, the join and the next norm in one pass over each token row (sandwich_rows:
        // the same reductions and products as the three passes it replaced, so the same bits)
        float* w_post = BlockScratch::fit(bs_.d_w, hid);
        for (size_t c = 0; c < hid; ++c) w_post[c] = bf16_to_f32(post_ln_w_bf16_[l][c]);
        host::sandwich_rows(y_o.data(), xres.data(), T, hid, gb.norm_groups, w_post, pre_ffn_w_[l].data(), gb.eps,
                            res1.data(), BlockScratch::fit(xm, T * hid));
    } else {
#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(T); ++t)
            for (size_t c = 0; c < hid; ++c)
                res1[static_cast<size_t>(t) * hid + c] =
                    xres[static_cast<size_t>(t) * hid + c] + static_cast<double>(y_o[static_cast<size_t>(t) * hid + c]);
        rmsnorm_host(res1, T, hid, post_ln_w_bf16_[l], gb.eps, xm, gb.norm_groups);
    }
    timing_.tail_ms += ms_since(th);

    // ---- GEMM gate_proj + up_proj (SAME context, zero switch between them) -
    const bool gelu_tanh = gb.act == "gelu_tanh";
    std::vector<float>& y_down = bs_.d_down;  // [T, hid]
    if (T == gb.t) {
        // A whole block: the activation's fp64 half (the tanh or exp, most of the host FFN) runs
        // while the up projection does, and h = act * up goes straight into the down projection's
        // x global in its tiled layout. The values are the [T, ff] path's below, bit for bit.
        const Step& sg = gb.program[2];
        const Step& su = gb.program[3];
        const Step& sd = gb.program[4];
        gemm_dispatch(2, &xm, hid, ff);
        // gate's output, [ff, T], out of the y global before up writes over it (they share one)
        th = std::chrono::steady_clock::now();
        float* gate = BlockScratch::fit(bs_.d_gate, ff * T);
        std::memcpy(gate, buffer(sg.args[2], 0).map<const float*>(), ff * T * 4);
        timing_.gemm_tr_ms += ms_since(th);
        if (su.args[1] != sg.args[1]) stage_x(3, xm, hid);   // else up's x is gate's, already on the device
        // the bfp16 route's gate and up are c-tiled; act_fp64 is elementwise, so act is too, and
        // act_bfp16_a reads both in that order straight into down's A operand -- or gelu_bfp16_a
        // does the act in fp32 there, after up, in place of both
        const bool bfp = sd.fmt == "bfp16";
        if (bfp != (sg.fmt == "bfp16") || bfp != (su.fmt == "bfp16") || (bfp && (sg.n_pad != ff || su.n_pad != ff)))
            throw std::runtime_error("open_qwen36: gemm route: gate, up and down are not one GEMM format, or gate / up "
                                     "is padded past ff");
        const bool g32 = bfp && gelu_tanh && gelu32_on_;
        Kern& ku = kerns_.at(su.kernel);
        Inflight f = start_run(ku, su.args, l);
        th = std::chrono::steady_clock::now();
        double* act = g32 ? nullptr : BlockScratch::fit(bs_.d_act, ff * T);
        if (!g32) host::act_fp64(gate, ff * T, gelu_tanh, act);
        timing_.tail_ms += ms_since(th);                       // under the up dispatch
        const double submit = f.submit_ms;
        const double elapsed = wait_run(f).first;
        timing_.part0_ms += submit + elapsed;
        if (dispatch_log_) dispatch_stats_[ku.name].add(submit + elapsed);
        th = std::chrono::steady_clock::now();
        xrt::bo& yu = buffer(su.args[2], 0);
        read_back(yu, ff * T * 4, 0);
        timing_.gemm_tr_ms += ms_since(th);
        th = std::chrono::steady_clock::now();
        xrt::bo& xd = buffer(sd.args[1], 0);
        const size_t xd_bytes = bfp ? T * ff / 8 * BFP16_BLOCK_BYTES : ff * T * 2;
        if (xd.size() < xd_bytes)
            throw std::runtime_error("open_qwen36: gemm route: the down projection's x global is smaller than [" +
                                     std::to_string(ff) + "] x " + std::to_string(T));
        if (g32) host::gelu_bfp16_a(gate, yu.map<const float*>(), T, ff, Bfp16Tiling{}, xd.map<uint8_t*>());
        else if (bfp) host::act_bfp16_a(act, yu.map<const float*>(), T, ff, Bfp16Tiling{}, xd.map<uint8_t*>());
        else host::act_tile(act, yu.map<const float*>(), T, ff, xd.map<uint16_t*>());
        timing_.tail_ms += ms_since(th);
        th = std::chrono::steady_clock::now();
        xd.sync(XCL_BO_SYNC_BO_TO_DEVICE, xd_bytes, 0);
        timing_.gemm_tile_ms += ms_since(th);
        run_gemm_rows(4, nullptr, ff, hid, y_down);
    } else {
    std::vector<float>& y_gate = bs_.d_gate;  // both [T, ff]
    std::vector<float>& y_up = bs_.d_up;
    run_gemm_rows(2, &xm, hid, ff, y_gate);
    run_gemm_rows(3, &xm, hid, ff, y_up);

    // ---- host gated FFN: silu(gate) * up, or Gemma 3's gelu_tanh(gate) * up ------------
    th = std::chrono::steady_clock::now();
    std::vector<float>& h = bs_.d_h;          // [T, ff], the down projection's x
    h.resize(T * ff);                          // exactly T rows: run_gemm pads a short one itself
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const size_t tk = static_cast<size_t>(t);
        for (size_t c = 0; c < ff; ++c) {
            const double g = static_cast<double>(y_gate[tk * ff + c]);
            const double u = static_cast<double>(y_up[tk * ff + c]);
            // tanh-approximate GELU (HF's "gelu_pytorch_tanh"): sqrt(2/pi) = 0.7978845608028654
            const double act = gelu_tanh ? 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
                                         : (g / (1.0 + std::exp(-g)));
            h[tk * ff + c] = static_cast<float>(act * u);
        }
    }
    timing_.tail_ms += ms_since(th);

    // ---- GEMM down_proj, then residual -> next layer's xres -----------------
    // Plain: xres = res1 + y_down. Sandwich: y_down is normed (post_feedforward_layernorm)
    // before it joins the residual, mirroring the attention side above.
    run_gemm_rows(4, &h, ff, hid, y_down);
    }  // end of the [T, ff] path (a short block: the host decode route's T = 1)
    th = std::chrono::steady_clock::now();
    if (gb.sandwich) {
        host::sandwich_rows(y_down.data(), res1.data(), T, hid, gb.norm_groups, post_ffn_w_[l].data(), nullptr, gb.eps,
                            xres.data(), nullptr);
    } else {
#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(T); ++t)
            for (size_t c = 0; c < hid; ++c)
                xres[static_cast<size_t>(t) * hid + c] =
                    res1[static_cast<size_t>(t) * hid + c] + static_cast<double>(y_down[static_cast<size_t>(t) * hid + c]);
    }
    timing_.tail_ms += ms_since(th);
}

bool Core::gemm_block_pads_cache() const {
    // the same test step_gemm_block_layer uses to pick dense_attention_block, the one path that caches only real rows
    if (host_attn_on_ || in_host_decode_ || !attn_block_on_) return true;
    for (int l = 0; l < nl_; ++l) {
        const GemmBlockProgram& gb = types_[l]->gemm_block;
        if (gb.kind != "dense" || !gb.attn_block.present() || gb.attn_block.prep.empty()) return true;
    }
    return false;
}

void Core::step_gemm_block(const std::vector<int>& ids, size_t t_real, bool want_logits) {
    apply_thread_budget();
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step_gemm_block before load_weights");
    if (mrope_on_)
        throw std::runtime_error("open_qwen36: step_gemm_block writes no M-RoPE positions; after an image use "
                                 "step_gemm_prompt or decode steps");
    const size_t T = ids.size();
    if (T == 0) return;
    if (gemm_block_t_ == 0 || T != gemm_block_t_)
        throw std::runtime_error("open_qwen36: step_gemm_block called with " + std::to_string(T) +
                                 " tokens, but this kernel set's gemm-route block size is " +
                                 std::to_string(gemm_block_t_) + " (0 = no gemm_block program loaded)");
    if (t_real == 0 || t_real > T) throw std::runtime_error("open_qwen36: step_gemm_block: t_real must be in (0, T]");
    if (std::any_of(types_.begin(), types_.end(), [](const LayerType* type) {
            return type->gemm_block.program.size() == 4;
        })) {
        // A caller requesting one block can use the staged GLU route with just its real rows.
        step_gemm_prompt_fa(std::vector<int>(ids.begin(), ids.begin() + t_real), want_logits);
        return;
    }
    const size_t rows = gemm_block_pads_cache() ? T : t_real;
    if (static_cast<size_t>(pos_) + rows > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: gemm-block [" + std::to_string(pos_) + ", " +
                                 std::to_string(pos_ + rows) + ") would exceed the context capacity " +
                                 std::to_string(cfg_.max_ctx));
    for (int tok : ids)
        if (tok < 0 || static_cast<size_t>(tok) >= w_->vocab) throw std::runtime_error("open_qwen36: token id out of range");
    FoldProfile::Scope fold(fold_profiler_, "gemm-block", t_real, T, &profile_active_);
    if (types_[0]->gemm_block.kind == "gemma4") {
        step_block_gemma4(ids, t_real, want_logits);
        fold.complete();
        return;
    }
    if (types_[0]->gemm_block.kind != "dense") {
        step_block_moe(ids, t_real, want_logits);
        fold.complete();
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};

    // ---- embed all T tokens (padding included) into a HOST-resident fp64
    // xres[T,hidden] -- this route's running residual stream lives on the
    // HOST between GEMM dispatches (RMSNorm/residual/SwiGLU are host-side,
    // not fused on-core), so there is no device-resident T-wide buffer for
    // it, unlike the per-layer weight/activation buffers below. ------------
    std::vector<double> xres(T * w_->hidden);
    {
        std::vector<float> row(w_->hidden);
        for (size_t tk = 0; tk < T; ++tk) {
            embedding_row(static_cast<size_t>(ids[tk]), row.data());
            for (size_t c = 0; c < w_->hidden; ++c) xres[tk * w_->hidden + c] = static_cast<double>(row[c]);
        }
    }

    profile_begin("gemm-block", t_real, 1);
    const size_t tap_keep = tap_ring_.on() ? std::min(t_real, tap_ring_.window()) : 0;
    if (tap_keep) tap_ring_.begin(pos_ + static_cast<long>(t_real - tap_keep), tap_keep);
    for (int l = 0; l < nl_; ++l) {
        profile_switch(l);
        if (types_[l]->gemm_block.t == 0)
            throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + " (" + types_[l]->name + ") has no gemm_block program");
        step_gemm_block_layer(l, xres, T, t_real);
        if (tap_keep && tap_on(l))
            tap_rows(l, xres.data() + (t_real - tap_keep) * w_->hidden, tap_keep, pos_ + static_cast<long>(t_real - tap_keep));
    }
    if (tap_keep) tap_ring_.end(pos_ + static_cast<long>(t_real - tap_keep), tap_keep, false);
    profile_close();
    pos_ += static_cast<int>(t_real);

    block_logits_.clear();
    if (block_logits_all_) {
        std::vector<float> row(w_->hidden);
        for (size_t t = 0; t < t_real; ++t) {
            for (size_t c = 0; c < w_->hidden; ++c) row[c] = static_cast<float>(xres[t * w_->hidden + c]);
            tail_logits(row.data());
            block_logits_.push_back(logits_host_);
        }
    }
    if (want_logits) {
        // only the last REAL token's logits, as step() does for a prefill
        std::vector<float> last_row(w_->hidden);
        for (size_t c = 0; c < w_->hidden; ++c) last_row[c] = static_cast<float>(xres[(t_real - 1) * w_->hidden + c]);
        tail_logits(last_row.data());
    }
    timing_.total_ms = ms_since(t0);
    profile_end();
    fold.complete();
}

// ---- the MoE families' block: kinds linear and full. Timing: part0 = the GEMM
// dispatches, part1 = the host stages, route = the per-token MoE (routing + kernel).

void Core::moe_stage_resize(size_t rows) {
    const size_t hid = w_->hidden, E = w_->moe.experts, topk = w_->moe.topk;
    if (moe_.res.size() >= rows * hid) return;
    moe_.res.resize(rows * hid);
    moe_.xm.resize(rows * hid);
    moe_.probs.resize(rows * E);
    moe_.idx.resize(rows * topk);
    moe_.w.resize(rows * topk);
}

void Core::block_layer_moe(int l, size_t rows, size_t t_real, float* xres) {
    const GemmBlockProgram& gb = types_[l]->gemm_block;
    if (gb.has_dense_ffn()) return;                 // the layer's own FFN already wrote xres
    const size_t hid = w_->hidden, E = w_->moe.experts, topk = w_->moe.topk;
    if (moe_batch_on_ && gb.moe_batch.present()) {
        moe_block(l, moe_.xm.data(), moe_.res.data(), moe_.idx.data(), moe_.w.data(), rows, t_real, xres);
        return;
    }
    for (size_t t = 0; t < rows; ++t) {
        if (t < t_real)
            moe_token(l, moe_.xm.data() + t * hid, moe_.res.data() + t * hid, moe_.probs.data() + t * E,
                      moe_.idx.data() + t * topk, moe_.w.data() + t * topk, xres + t * hid);
        else
            std::memcpy(xres + t * hid, moe_.res.data() + t * hid, hid * 4);   // padding: carried, never read
    }
}

void Core::step_block_moe(const std::vector<int>& ids, size_t t_real, bool want_logits) {
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    const size_t T = ids.size(), hid = w_->hidden;
    std::vector<float> xres(T * hid);
    for (size_t t = 0; t < T; ++t) embedding_row(static_cast<size_t>(ids[t]), xres.data() + t * hid);
    moe_stage_resize(T);
    // the prompt's embedding rows happen once a request, outside any layer
    timing_.setup_ms += ms_since(t0);
    timing_.part1_ms += ms_since(t0);
    profile_begin("gemm-block", t_real, 1);
    for (int l = 0; l < nl_; ++l) {
        profile_switch(l);
        const std::string& kind = types_[l]->gemm_block.kind;
        if (kind == "linear") block_layer_linear(l, xres.data(), T, t_real, 0, true, true);
        else if (kind == "full") block_layer_full(l, xres.data(), T, t_real, static_cast<size_t>(pos_), 0, true);
        else throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + " (" + types_[l]->name + ") has no block route");
        block_layer_moe(l, T, t_real, xres.data());
    }
    profile_close();
    pos_ += static_cast<int>(t_real);
    block_logits_.clear();
    if (block_logits_all_)
        for (size_t t = 0; t < t_real; ++t) {
            tail_logits(xres.data() + t * hid);
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) tail_logits(xres.data() + (t_real - 1) * hid);
    timing_.total_ms = ms_since(t0);
    profile_end();
}

// ---- B(2) of .claude/plans/prefill-parity.md: the same layers in the other order.
//
// The block-major loop above runs one block of T tokens through all 40 layers, so a
// layer's MoE sees only that block's ~8 tokens per expert and streams each expert's
// 1.97 MB for them alone -- 25.9 GB a block, which at the array's ceiling is most of
// what a block costs. Closed prefills the whole prompt in ONE weight pass; forced to
// our batch size it runs at 59 tok/s against our 86, so the per-pass kernel work was
// never the gap. This is the schedule that closes it: all blocks through layer l, then
// layer l's MoE once over every token of the prompt, then layer l + 1.
//
// Nothing about a layer's arithmetic changes. Each layer's device state -- the KV rows,
// the DeltaNet S and conv rows -- is still written block by block in position order,
// and layer l still reads the residual layer l - 1 produced for the same block, because
// layer l - 1 finished every block before layer l started. The MoE's own accumulation
// order per token is ascending expert index either way (the visit list is sorted by
// expert), and a token's expert output does not depend on which other tokens share its
// slot, so the result is bit-for-bit the block-major one.
void Core::step_gemm_prompt_dense(const std::vector<int>& ids, bool want_logits) {
    apply_thread_budget();
    if (!dense_layer_major_ok()) throw std::runtime_error("open_qwen36: step_gemm_prompt_dense: the dense layer-major schedule is off");
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step_gemm_prompt_dense before load_weights");
    if (ids.empty()) throw std::runtime_error("open_qwen36: step_gemm_prompt_dense with no tokens");
    for (int tok : ids)
        if (tok < 0 || static_cast<size_t>(tok) >= w_->vocab) throw std::runtime_error("open_qwen36: token id out of range");
    const size_t T = gemm_block_t_, hid = w_->hidden;
    const size_t N = ids.size(), B = (N + T - 1) / T;
    FoldProfile::Scope fold(fold_profiler_, "gemm-prompt", N, B * T, &profile_active_);
    const size_t pos0 = static_cast<size_t>(pos_);
    // every block touches T positions, its padding included, as step_gemm_block's own check says
    if (pos0 + B * T > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: prompt of " + std::to_string(N) + " at position " + std::to_string(pos0) +
                                 " in blocks of " + std::to_string(T) + " is past the context capacity of " +
                                 std::to_string(cfg_.max_ctx));
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    // Each block's residual rows as step_gemm_block embeds them, the tail block padded with the
    // last id as the block-major caller pads it. The blocks run the block-major schedule's
    // operations on the same data in the same order within a block; the attention of block b
    // reads the KV rows blocks 0 .. b-1 of the same layer wrote, as it does there.
    auto tsetup = std::chrono::steady_clock::now();
    std::vector<std::vector<double>> x(B, std::vector<double>(T * hid));
    std::vector<std::vector<float>> y(B), og(B);
    {
        std::vector<float> row(hid);
        for (size_t b = 0; b < B; ++b)
            for (size_t tk = 0; tk < T; ++tk) {
                embedding_row(static_cast<size_t>(ids[std::min(b * T + tk, N - 1)]), row.data());
                for (size_t c = 0; c < hid; ++c) x[b][tk * hid + c] = static_cast<double>(row[c]);
            }
    }
    timing_.setup_ms += ms_since(tsetup);
    auto t_real = [&](size_t b) { return std::min(T, N - b * T); };
    const bool staged = dense_staged_ok();
    pipe_stats_.clear();
    profile_begin("gemm-prompt", N, B);
    for (int l = 0; l < nl_; ++l) {
        profile_switch(l);
        if (staged) {
            dense_layer_staged(l, x, B, T, N, pos0);
            continue;
        }
        for (size_t b = 0; b < B; ++b) step_gemm_block_layer(l, x[b], T, t_real(b), kStageQkv, &y[b], nullptr);
        for (size_t b = 0; b < B; ++b) {
            pos_ = static_cast<int>(pos0 + b * T);       // the attention reads its block's position from pos_
            step_gemm_block_layer(l, x[b], T, t_real(b), kStageAttn, &y[b], &og[b]);
        }
        pos_ = static_cast<int>(pos0);
        for (size_t b = 0; b < B; ++b) step_gemm_block_layer(l, x[b], T, t_real(b), kStageRest, nullptr, &og[b]);
    }
    profile_close();
    pos_ = static_cast<int>(pos0 + N);
    block_logits_.clear();
    std::vector<float> row(hid);
    auto last_row = [&](size_t t) {
        const std::vector<double>& xb = x[t / T];
        for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xb[(t % T) * hid + c]);
    };
    if (block_logits_all_)
        for (size_t t = 0; t < N; ++t) {
            last_row(t);
            tail_logits(row.data());
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) {
        last_row(N - 1);
        tail_logits(row.data());
    }
    timing_.total_ms = ms_since(t0);
    profile_end();
    if (pipe_log_ && !pipe_stats_.empty()) {
        std::fprintf(stderr, "open_qwen36: pipeline steps (host stage / post, blocked on the NPU, start to wait's return; ms)\n");
        std::fprintf(stderr, "  %-20s %6s %9s %9s %9s %9s\n", "step", "jobs", "stage", "post", "blocked", "elapsed");
        for (const auto& [tag, ps] : pipe_stats_)
            std::fprintf(stderr, "  %-20s %6zu %9.1f %9.1f %9.1f %9.1f\n", tag.c_str(), ps.n, ps.stage_ms, ps.post_ms,
                         ps.blocked_ms, ps.elapsed_ms);
    }
    fold.complete();
}

bool Core::dense_staged_ok() const {
    if (!stage_major_on_ || !dense_layer_major_ok() || host_attn_on_ || !attn_block_on_) return false;
    for (int l = 0; l < nl_; ++l) {
        const GemmBlockProgram& gb = types_[l]->gemm_block;
        if (gb.program.size() != 5 || !gb.attn_block.present() || gb.attn_block.prep.empty() ||
            gb.attn_block.args.size() != 3)
            return false;
        for (const Step& s : gb.program)
            if (s.op != "run" || s.split || s.args.size() != 3) return false;
    }
    return true;
}

void Core::pipeline(int l, const std::vector<PipeJob>& jobs, const std::function<void(size_t)>& stage,
                    const std::function<void(size_t)>& post, double& wait_ms) {
    if (jobs.empty()) return;
    auto launch = [&](size_t j) {
        Inflight f = start_run(*jobs[j].k, jobs[j].args, l);
        wait_ms += f.submit_ms;
        return f;
    };
    // the host's halves, timed per step for OFLM_OPEN_PIPE_LOG
    auto timed = [&](const std::function<void(size_t)>& f, size_t j, double PipeStat::*field) {
        if (!pipe_log_) return f(j);
        const auto t0 = std::chrono::steady_clock::now();
        f(j);
        pipe_stats_[jobs[j].tag].*field += ms_since(t0);
    };
    // One run outstanding: a second run of a kernel queued behind the first gave different bits run to run.
    timed(stage, 0, &PipeStat::stage_ms);
    Inflight cur = launch(0);
    for (size_t j = 0; j < jobs.size(); ++j) {
        const bool more = j + 1 < jobs.size();
        const bool ahead = more && jobs[j + 1].dep != static_cast<long>(j);
        if (ahead) timed(stage, j + 1, &PipeStat::stage_ms);
        const double submit = cur.submit_ms;
        const auto [elapsed, blocked] = wait_run(cur);
        wait_ms += blocked;
        if (dispatch_log_) dispatch_stats_[jobs[j].k->name].add(submit + elapsed);
        if (pipe_log_) {
            PipeStat& ps = pipe_stats_[jobs[j].tag];
            ++ps.n;
            ps.blocked_ms += submit + blocked;
            ps.elapsed_ms += elapsed;
        }
        auto ts = std::chrono::steady_clock::now();
        read_back(buffer(jobs[j].out, l), jobs[j].out_bytes, 0);
        timing_.sync_ms += ms_since(ts);
        if (ahead) cur = launch(j + 1);
        timed(post, j, &PipeStat::post_ms);
        if (more && !ahead) {
            timed(stage, j + 1, &PipeStat::stage_ms);
            cur = launch(j + 1);
        }
    }
}

void Core::dense_layer_staged(int l, std::vector<std::vector<double>>& x, size_t B, size_t T, size_t N, size_t pos0) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const AttnBlock& ab = gb.attn_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = w_->hidden, qw = gb.qw, kvw = gb.kvw, ff = gb.ff, n_qkv3 = qw + 2 * kvw, hd = ab.hd;
    if (T != gb.t || x.size() < B || B * T < N)
        throw std::runtime_error("open_qwen36: dense_layer_staged: " + std::to_string(B) + " blocks of " + std::to_string(T) +
                                 " for " + std::to_string(N) + " tokens, GEMMs built for " + std::to_string(gb.t));
    auto t_real = [&](size_t b) { return std::min(T, N - b * T); };
    auto twin = [](const std::string& name, size_t j) { return j & 1 ? name + "#1" : name; };
    const Bfp16Tiling bt;
    auto now = [] { return std::chrono::steady_clock::now(); };

    // ---- a GEMM step as a pipeline job in twin p, and its x in / y out as stage_x and run_gemm_rows move them
    auto gemm_job = [&](size_t idx, size_t K, size_t Nout, size_t p, long dep) {
        const Step& s = gb.program[idx];
        if (s.a_from == "split3")
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": a split3 step runs on the layer-major route only");
        PipeJob j;
        j.k = &kerns_.at(s.kernel);
        j.args = {s.args[0], twin(s.args[1], p), twin(s.args[2], p)};
        j.out = j.args[2];
        const size_t rows = s.fmt == "bfp16" ? s.n_pad : Nout;
        const size_t x_bytes = s.fmt == "bfp16" ? T * K / 8 * BFP16_BLOCK_BYTES : T * K * 2;
        j.out_bytes = rows * T * 4;
        j.dep = dep;
        if (rows < Nout || buffer(j.args[1], 0).size() < x_bytes || buffer(j.out, 0).size() < j.out_bytes)
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": the x / y globals " + j.args[1] + " / " + j.out +
                                     " are smaller than [" + std::to_string(T) + ", " + std::to_string(K) + "] -> [" +
                                     std::to_string(rows) + ", " + std::to_string(T) + "]");
        return j;
    };
    auto stage_x = [&](size_t idx, const PipeJob& j, const float* xs, size_t K) {
        const Step& s = gb.program[idx];
        const auto tt = now();
        xrt::bo& xb = buffer(j.args[1], 0);
        const bool bfp = s.fmt == "bfp16";
        if (bfp) host::bfp16_pack_a(xs, T, K, bt, xb.map<uint8_t*>());
        else host::tile_x(xs, T, K, xb.map<uint16_t*>());
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, bfp ? T * K / 8 * BFP16_BLOCK_BYTES : T * K * 2, 0);
        timing_.gemm_tile_ms += ms_since(tt);
    };
    auto y_rows = [&](size_t idx, const PipeJob& j, size_t Nout, std::vector<float>& out) {
        const Step& s = gb.program[idx];
        const auto tt = now();
        const float* y = buffer(j.out, 0).map<const float*>();
        float* o = BlockScratch::fit(out, T * Nout);
        if (s.fmt == "bfp16") host::bfp16_rows_c(y, T, s.n_pad, bt, T, Nout, o);
        else host::transpose(y, Nout, T, o);
        timing_.gemm_tr_ms += ms_since(tt);
        return o;
    };

    // ---- the attention's geometry per block, as dense_attention_block sets it
    const bool g4 = ab.prep == "qkvnorm_rope";
    const bool qknorm = ab.prep == "qknorm_rope" || g4;
    const size_t rot = g4 ? ab.rot : w_->rotary_dim;
    if ((!qknorm && ab.prep != "rope") || qw % hd || kvw % hd || (qw / hd) % (kvw / hd) || rot > hd ||
        (qknorm && (hc.qn.size() != hd || hc.kn.size() != hd)))
        throw std::runtime_error("open_qwen36: layer " + std::to_string(l) + ": the dense attention products were built for "
                                 "head dim " + std::to_string(hd) + ", which this layer's q / k / v widths do not divide into");
    auto geom = [&](size_t b) {
        host::AttnGeom g;
        g.T = T; g.t_real = t_real(b); g.nh = qw / hd; g.kvh = kvw / hd; g.hd = hd; g.rot = rot;
        g.pos0 = pos0 + b * T; g.eps = gb.eps;
        if (g4) {
            g.scale = ab.scale; g.pair = ab.rope_pair; g.window = ab.window; g.vnorm = true;
        }
        return g;
    };
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row, kv_row_elems = row / 2;
    const auto flash_tier = gb.qwen_prompt_fa.lower_bound(N);
    const bool flash = qwen_prompt_fa_on_ && pos0 == 0 && rot == hd && flash_tier != gb.qwen_prompt_fa.end() &&
                       flash_tier->first <= cfg_.max_ctx && flash_tier->first <= st.size() / row;
    uint16_t* flash_q = flash ? globals_.at("qwen_prompt_q").map<uint16_t*>() : nullptr;
    {
        // the cached rows before the prompt that any block's window reaches; the prompt's own the
        // host writes below, and nothing on the device touches this layer's rows until the sync
        const size_t first = host::attn_first_row(geom(0));
        const auto tt = now();
        if (pos0 > first) read_back(st, (pos0 - first) * row, first * row);
        timing_.state_ms += ms_since(tt);
    }
    const size_t q_blocks = flash ? 1 : B;
    if (ds_.q.size() < q_blocks) ds_.q.resize(q_blocks);
    if (ds_.og.size() < B) ds_.og.resize(B);
    double gemm_wait = 0;

    // ---- qkv3 over the blocks; block b's attention host half (norms, rotation, its KV rows) under b + 1's GEMM
    {
        std::vector<PipeJob> jobs(B);
        for (size_t b = 0; b < B; ++b) {
            jobs[b] = gemm_job(0, hid, n_qkv3, b, -1);
            jobs[b].tag = ab.window ? "qkv3 local" : "qkv3 global";
        }
        pipeline(l, jobs,
                 [&](size_t b) {
                     const auto tn = now();
                     rmsnorm_host(x[b], T, hid, ln_w_bf16_[l], gb.eps, bs_.d_xn, gb.norm_groups);
                     timing_.prenorm_ms += ms_since(tn);
                     stage_x(0, jobs[b], bs_.d_xn.data(), hid);
                 },
                 [&](size_t b) {
                     const auto tt = now();
                     float* q = BlockScratch::fit(bs_.part[0], T * qw);
                     float* k = BlockScratch::fit(bs_.part[1], T * kvw);
                     float* v = BlockScratch::fit(bs_.part[2], T * kvw);
                     const host::TransposePart parts[3] = {{q, 0, qw}, {k, qw, kvw}, {v, qw + kvw, kvw}};
                     const float* y = buffer(jobs[b].out, 0).map<const float*>();
                     if (gb.program[0].fmt == "bfp16") host::bfp16_rows_parts(y, T, gb.program[0].n_pad, bt, T, parts, 3);
                     else host::transpose_parts(y, T, parts, 3);
                     timing_.gemm_tr_ms += ms_since(tt);
                     const auto ta = now();
                     host::AttnGeom g = geom(b);
                     if (flash) g.scale = 1.0;    // dit_fa applies 1/sqrt(head_dim) inside softmax
                     float* prepared_q = BlockScratch::fit(ds_.q[flash ? 0 : b], T * qw);
                     host::attention_prep(g, q, k, v, qknorm ? hc.qn.data() : nullptr, qknorm ? hc.kn.data() : nullptr,
                                          g4 ? ab.inv_freq.data() : w_->rope_inv_freq.data(), st.map<uint16_t*>(),
                                          kv_row_elems, prepared_q);
                     if (flash)
                         for (size_t i = 0; i < g.t_real * qw; ++i)
                             flash_q[b * T * qw + i] = f32_to_bf16(prepared_q[i]);
                     timing_.mid_ms += ms_since(ta);
                     timing_.attn_ms += ms_since(ta);
                 },
                 gemm_wait);
    }

    // ---- the attention products over every (block, kv head): attention_npu's one-chunk order per block
    const auto t_attn = now();
    if (flash) {
        const size_t rows = flash_tier->first;
        uint16_t* kv = st.map<uint16_t*>();
        std::fill(kv + N * kv_row_elems, kv + rows * kv_row_elems, uint16_t{0});
        std::fill(flash_q + N * qw, flash_q + rows * qw, uint16_t{0});
        st.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * row, 0);
        globals_.at("qwen_prompt_q").sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * qw * 2, 0);
        timing_.state_ms += ms_since(t_attn);
        timing_.attn_ms += run(kerns_.at(flash_tier->second), {"qwen_prompt_q", "state", "state", "qwen_prompt_o"}, l);
        const auto tt = now();
        xrt::bo& output = globals_.at("qwen_prompt_o");
        read_back(output, N * qw * 2, 0);
        const uint16_t* values = output.map<const uint16_t*>();
        for (size_t b = 0; b < B; ++b) {
            ds_.og[b].assign(T * qw, 0.f);
            for (size_t i = 0; i < t_real(b) * qw; ++i)
                ds_.og[b][i] = bf16_to_f32(values[b * T * qw + i]);
        }
        timing_.gemm_tr_ms += ms_since(tt);
    } else {
        const size_t kvh = kvw / hd, grp = (qw / hd) / kvh, M = grp * T;
        const bool split = ab.prep == "rope" || ab.qsplit;
        bool one_chunk = M == ab.m;
        for (size_t b = 0; b < B; ++b) {
            const host::AttnGeom g = geom(b);
            one_chunk = one_chunk && g.pos0 + g.t_real - host::attn_first_row(g) <= ab.l_max;
            ds_.og[b].assign(T * qw, 0.f);
        }
        if (!one_chunk) {
            // a window past the widest stream: attention_npu's chunked loop, a block at a time
            const double p0 = timing_.part0_ms, p1 = timing_.part1_ms;
            for (size_t b = 0; b < B; ++b)
                attention_npu(l, geom(b), ds_.q[b].data(), nullptr, st.map<uint16_t*>(), kv_row_elems, ds_.og[b].data());
            timing_.part0_ms = p0;
            timing_.part1_ms = p1;
        } else {
            // per job: its block, kv head and kind (0 scores, 1 scores of Q's lo half, 2 values, 3 the
            // scores of both halves stacked, 2 M rows: hi's M then lo's)
            const bool shl = split && attn_shl_on_ && !ab.kernels_shl.empty();
            struct AJ { size_t b, gh; int kind; size_t L; };
            std::vector<AJ> aj;
            std::vector<PipeJob> jobs;
            for (size_t b = 0; b < B; ++b) {
                const host::AttnGeom g = geom(b);
                const size_t L = (g.pos0 + g.t_real - host::attn_first_row(g) + 255) / 256 * 256;
                std::vector<long> last_s(kvh);
                for (size_t gh = 0; gh < kvh; ++gh)
                    for (int kind : shl ? std::vector<int>{3} : split ? std::vector<int>{0, 1} : std::vector<int>{0}) {
                        last_s[gh] = static_cast<long>(aj.size());
                        aj.push_back({b, gh, kind, L});
                    }
                for (size_t gh = 0; gh < kvh; ++gh) aj.push_back({b, gh, 2, L});
                for (size_t j = jobs.size(); j < aj.size(); ++j) {
                    PipeJob p;
                    const int kind = aj[j].kind;
                    p.k = &kerns_.at(kind == 2 ? ab.kernels_pv.at(L) : kind == 3 ? ab.kernels_shl.at(L) : ab.kernels_s.at(L));
                    for (const std::string& a : ab.args) p.args.push_back(twin(a, j));
                    p.out = p.args[2];
                    p.out_bytes = kind == 2 ? M * hd * 4 : kind == 3 ? 2 * M * L * 4 : M * L * 4;
                    p.dep = aj[j].kind == 2 ? last_s[aj[j].gh] : -1;
                    static const char* const tags[2][4] = {{"scores global", "scores lo global", "values global", "scores hi+lo global"},
                                                           {"scores local", "scores lo local", "values local", "scores hi+lo local"}};
                    p.tag = tags[ab.window ? 1 : 0][kind];
                    jobs.push_back(std::move(p));
                }
            }
            for (size_t p = 0; p < 2; ++p) {
                if (buffer(twin(ab.args[0], p), 0).size() < std::max(M * ab.l_max, shl ? 2 * M * hd : 0) * 2 ||
                    buffer(twin(ab.args[1], p), 0).size() < ab.l_max * hd * 2 ||
                    buffer(twin(ab.args[2], p), 0).size() < (shl ? 2 : 1) * M * ab.l_max * 4)
                    throw std::runtime_error("open_qwen36: the attn_block globals are smaller than the widest window");
            }
            uint16_t* qb = BlockScratch::fit(bs_.qb, M * hd);
            uint16_t* ql = split ? BlockScratch::fit(bs_.qlo, M * hd) : nullptr;
            float* acc = BlockScratch::fit(bs_.acc, M * hd);
            float* m_all = BlockScratch::fit(bs_.m, kvh * M);
            float* l_all = BlockScratch::fit(bs_.lsum, kvh * M);
            size_t* pos = BlockScratch::fit(bs_.pos, M);
            size_t l_widest = 0;
            for (const AJ& a : aj) l_widest = std::max(l_widest, a.L);
            uint16_t* p_all = BlockScratch::fit(bs_.p_all, kvh * M * l_widest);
            float* s_hi = BlockScratch::fit(ds_.s_hi, M * l_widest);
            const uint16_t* kv0 = st.map<uint16_t*>();
            double attn_wait = 0;
            pipeline(l, jobs,
                     [&](size_t j) {
                         const AJ& a = aj[j];
                         const auto th = now();
                         const host::AttnGeom g = geom(a.b);
                         const size_t first = host::attn_first_row(g), nrows = g.pos0 + g.t_real - first;
                         const uint16_t* kv = kv0 + first * kv_row_elems;
                         xrt::bo& ba = buffer(jobs[j].args[0], 0);
                         xrt::bo& bb = buffer(jobs[j].args[1], 0);
                         if (a.kind == 0 || a.kind == 3) {
                             // the kv group's queries as the scores' A operand: row hl * T + t is query head hl at token t;
                             // stacked (kind 3), straight into A with the lo half's M rows after the hi half's
                             const float* Q = ds_.q[a.b].data();
                             uint16_t* hi_rows = a.kind == 3 ? ba.map<uint16_t*>() : qb;
                             uint16_t* lo_rows = a.kind == 3 ? hi_rows + M * hd : ql;
#pragma omp parallel for
                             for (long long rr = 0; rr < static_cast<long long>(M); ++rr) {
                                 const size_t hl = static_cast<size_t>(rr) / T, t = static_cast<size_t>(rr) % T;
                                 const float* src = Q + t * qw + (a.gh * grp + hl) * hd;
                                 uint16_t* dst = hi_rows + (hl * T + t) * hd;
                                 for (size_t i = 0; i < hd; ++i) dst[i] = f32_to_bf16(src[i]);
                                 if (lo_rows) {
                                     uint16_t* lo = lo_rows + (hl * T + t) * hd;
                                     for (size_t i = 0; i < hd; ++i) lo[i] = f32_to_bf16(src[i] - bf16_to_f32(dst[i]));
                                 }
                             }
                             if (a.kind == 0) std::memcpy(ba.map<uint16_t*>(), qb, M * hd * 2);
                             host::tile_rows_as_bt(kv + a.gh * hd, kv_row_elems, nrows, a.L, hd, bb.map<uint16_t*>());
                             ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, (a.kind == 3 ? 2 : 1) * M * hd * 2, 0);
                             bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, hd * a.L * 2, 0);
                         } else if (a.kind == 1) {
                             // the same K^T the hi half (the job before, in the other twin) went in with
                             std::memcpy(ba.map<uint16_t*>(), ql, M * hd * 2);
                             std::memcpy(bb.map<uint16_t*>(), buffer(jobs[j - 1].args[1], 0).map<const uint16_t*>(), hd * a.L * 2);
                             ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * hd * 2, 0);
                             bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, hd * a.L * 2, 0);
                         } else {
                             std::memcpy(ba.map<uint16_t*>(), p_all + a.gh * M * a.L, M * a.L * 2);
                             host::tile_rows_as_b(kv + kvw + a.gh * hd, kv_row_elems, nrows, a.L, hd, bb.map<uint16_t*>());
                             ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * a.L * 2, 0);
                             bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, a.L * hd * 2, 0);
                         }
                         timing_.mid_ms += ms_since(th);
                         timing_.attn_ms += ms_since(th);
                     },
                     [&](size_t j) {
                         const AJ& a = aj[j];
                         const auto th = now();
                         const host::AttnGeom g = geom(a.b);
                         const size_t first = host::attn_first_row(g);
                         const float* c = buffer(jobs[j].out, 0).map<const float*>();
                         const size_t ML = M * a.L;
                         auto softmax = [&](const float* s) {
                             for (size_t r = 0; r < M; ++r) pos[r] = g.pos0 + r % T;
                             float* m = m_all + a.gh * M;
                             float* lsum = l_all + a.gh * M;
                             std::fill(m, m + M, -std::numeric_limits<float>::infinity());
                             std::fill(lsum, lsum + M, 0.f);
                             // acc only takes a rescale from an earlier chunk, and there is none
                             host::softmax_chunk(M, a.L, hd, first, s, pos, m, lsum, acc, p_all + a.gh * ML, g.window);
                         };
                         if (a.kind == 0 && split) {
#pragma omp parallel for
                             for (long long i = 0; i < static_cast<long long>(ML); ++i) s_hi[i] = c[i];
                         } else if (a.kind == 0) {
                             softmax(c);
                         } else if (a.kind == 1) {
                             // summed on the host side, never into c's map (the next read_back would flush it over the device's)
#pragma omp parallel for
                             for (long long i = 0; i < static_cast<long long>(ML); ++i) s_hi[i] += c[i];
                             softmax(s_hi);
                         } else if (a.kind == 3) {
                             // hi + lo as kinds 0 and 1 add them, from the stacked product's two halves, as the softmax reads them
                             for (size_t r = 0; r < M; ++r) pos[r] = g.pos0 + r % T;
                             float* m = m_all + a.gh * M;
                             float* lsum = l_all + a.gh * M;
                             std::fill(m, m + M, -std::numeric_limits<float>::infinity());
                             std::fill(lsum, lsum + M, 0.f);
                             host::softmax_chunk_sum(M, a.L, hd, first, c, c + ML, pos, m, lsum, acc, p_all + a.gh * ML, g.window);
                         } else {
                             // og for the group's real tokens: the merged sum (0 + the product, as attention_npu
                             // accumulates its one chunk) over the denominator
                             const float* lsum = l_all + a.gh * M;
                             float* og = ds_.og[a.b].data();
#pragma omp parallel for
                             for (long long rr = 0; rr < static_cast<long long>(grp * g.t_real); ++rr) {
                                 const size_t hl = static_cast<size_t>(rr) / g.t_real, t = static_cast<size_t>(rr) % g.t_real;
                                 const size_t r = hl * T + t, h = a.gh * grp + hl;
                                 const float inv = 1.0f / lsum[r];
                                 float* out = og + t * qw + h * hd;
                                 for (size_t i = 0; i < hd; ++i) out[i] = (0.f + c[r * hd + i]) * inv;
                             }
                         }
                         timing_.mid_ms += ms_since(th);
                         timing_.attn_ms += ms_since(th);
                     },
                     attn_wait);
        }
        const auto tt = now();
        st.sync(XCL_BO_SYNC_BO_TO_DEVICE, N * row, pos0 * row);
        timing_.state_ms += ms_since(tt);
    }
    timing_.route_ms += ms_since(t_attn);       // the attention column: the products, their host work and waits

    // ---- o, up, gate and down over the blocks in pairs: O b, O b+1, U b, U b+1, G b, G b+1, D b, D b+1.
    // Each block's operations are step_gemm_block_layer's rest stage, in its order (gate and up
    // only swap dispatches); a pair's blocks keep their rows in slot b & 1. Up writes its own
    // output pair (`@up`) where it shares gate's, gate's post encodes h straight into the input
    // of its block's down job, and gate takes up's x where up left it in the same twin.
    const Step& sg = gb.program[2];
    const Step& su = gb.program[3];
    const Step& sd = gb.program[4];
    const bool bfp = sd.fmt == "bfp16";
    if (bfp != (sg.fmt == "bfp16") || bfp != (su.fmt == "bfp16") || (bfp && (sg.n_pad != ff || su.n_pad != ff)))
        throw std::runtime_error("open_qwen36: gemm route: gate, up and down are not one GEMM format, or gate / up "
                                 "is padded past ff");
    const bool gelu_tanh = gb.act == "gelu_tanh";
    const bool g32 = bfp && gelu_tanh && gelu32_on_;
    const size_t a_bytes = bfp ? T * ff / 8 * BFP16_BLOCK_BYTES : ff * T * 2;
    const bool up_own_y = su.args[2] == sg.args[2] && globals_.count(su.args[2] + "@up");
    if (gb.sandwich) {
        float* w = BlockScratch::fit(ds_.w_post, hid);
        for (size_t c = 0; c < hid; ++c) w[c] = bf16_to_f32(post_ln_w_bf16_[l][c]);
    }
    struct RJ { size_t step, b; };
    std::vector<RJ> rj;
    std::vector<PipeJob> jobs;
    std::vector<long> up_job(B), down_job(B);
    for (size_t b0 = 0; b0 < B; b0 += 2) {
        const size_t nb = std::min<size_t>(2, B - b0), j0 = rj.size();
        // job index of step s (0 o, 1 up, 2 gate, 3 down) of the pair's block i
        auto at = [&](size_t s, size_t i) { return static_cast<long>(j0 + s * nb + i); };
        for (size_t s = 0; s < 4; ++s)
            for (size_t i = 0; i < nb; ++i) {
                static const size_t step[4] = {1, 3, 2, 4};
                const size_t idx = step[s], K = idx == 1 ? qw : idx == 4 ? ff : hid, Nout = idx == 2 || idx == 3 ? ff : hid;
                // up and gate read the o post's xm, down the gate post's operand
                const long dep = s == 1 || s == 2 ? at(0, i) : s == 3 ? at(2, i) : -1;
                jobs.push_back(gemm_job(idx, K, Nout, rj.size(), dep));
                if (idx == 3 && up_own_y) {
                    jobs.back().args[2] = twin(su.args[2] + "@up", rj.size());
                    jobs.back().out = jobs.back().args[2];
                }
                static const char* const tags[2][5] = {{"", "o global", "gate global", "up global", "down global"},
                                                       {"", "o local", "gate local", "up local", "down local"}};
                jobs.back().tag = tags[ab.window ? 1 : 0][idx];
                if (idx == 3) up_job[b0 + i] = static_cast<long>(rj.size());
                if (idx == 4) down_job[b0 + i] = static_cast<long>(rj.size());
                rj.push_back({idx, b0 + i});
            }
    }
    for (size_t s = 0; s < 2; ++s) {
        if (!up_own_y) BlockScratch::fit(ds_.up[s], ff * T);
        if (gb.sandwich) BlockScratch::fit(ds_.xm[s], T * hid);
    }
    // which block's xm each x twin holds, so gate reuses up's when they share one
    std::map<std::string, size_t> xm_in;
    pipeline(l, jobs,
             [&](size_t j) {
                 const RJ& r = rj[j];
                 const size_t sl = r.b & 1;
                 if (r.step == 1) {
                     stage_x(1, jobs[j], ds_.og[r.b].data(), qw);
                 } else if (r.step == 2 || r.step == 3) {
                     // the NPU only reads x, so a twin that already holds this block's xm is ready as it is
                     auto held = xm_in.find(jobs[j].args[1]);
                     if (held != xm_in.end() && held->second == r.b) return;
                     stage_x(r.step, jobs[j], ds_.xm[sl].data(), hid);
                     xm_in[jobs[j].args[1]] = r.b;
                 } else {
                     // the gate post encoded h into this job's x already
                     const auto tt = now();
                     buffer(jobs[j].args[1], 0).sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);
                     timing_.gemm_tile_ms += ms_since(tt);
                 }
             },
             [&](size_t j) {
                 const RJ& r = rj[j];
                 const size_t sl = r.b & 1;
                 std::vector<double>& res = ds_.res[sl];
                 if (r.step == 1) {
                     const float* y_o = y_rows(1, jobs[j], hid, bs_.d_o);
                     const auto th = now();
                     BlockScratch::fit(res, T * hid);
                     if (gb.sandwich) {
                         host::sandwich_rows(y_o, x[r.b].data(), T, hid, gb.norm_groups, ds_.w_post.data(), pre_ffn_w_[l].data(),
                                             gb.eps, res.data(), ds_.xm[sl].data());
                     } else {
                         const std::vector<double>& xr = x[r.b];
#pragma omp parallel for
                         for (long long i = 0; i < static_cast<long long>(T * hid); ++i)
                             res[static_cast<size_t>(i)] = xr[static_cast<size_t>(i)] + static_cast<double>(y_o[i]);
                         rmsnorm_host(res, T, hid, post_ln_w_bf16_[l], gb.eps, ds_.xm[sl], gb.norm_groups);
                     }
                     timing_.tail_ms += ms_since(th);
                 } else if (r.step == 3) {
                     if (up_own_y) return;          // gate's post reads it from up's own output
                     const auto tt = now();
                     std::memcpy(ds_.up[sl].data(), buffer(jobs[j].out, 0).map<const float*>(), ff * T * 4);
                     timing_.gemm_tr_ms += ms_since(tt);
                 } else if (r.step == 2) {
                     const auto th = now();
                     const float* gate = buffer(jobs[j].out, 0).map<const float*>();
                     const float* up = up_own_y ? buffer(jobs[static_cast<size_t>(up_job[r.b])].out, 0).map<const float*>()
                                                : ds_.up[sl].data();
                     xrt::bo& xd = buffer(jobs[static_cast<size_t>(down_job[r.b])].args[1], 0);
                     if (xd.size() < a_bytes)
                         throw std::runtime_error("open_qwen36: gemm route: the down projection's x global is smaller than [" +
                                                  std::to_string(ff) + "] x " + std::to_string(T));
                     uint8_t* a = xd.map<uint8_t*>();
                     if (g32) {
                         host::gelu_bfp16_a(gate, up, T, ff, bt, a);
                     } else {
                         double* act = BlockScratch::fit(bs_.d_act, ff * T);
                         host::act_fp64(gate, ff * T, gelu_tanh, act);
                         if (bfp) host::act_bfp16_a(act, up, T, ff, bt, a);
                         else host::act_tile(act, up, T, ff, reinterpret_cast<uint16_t*>(a));
                     }
                     timing_.tail_ms += ms_since(th);
                 } else {
                     const float* y_down = y_rows(4, jobs[j], hid, bs_.d_down);
                     const auto th = now();
                     std::vector<double>& xr = x[r.b];
                     if (gb.sandwich) {
                         host::sandwich_rows(y_down, res.data(), T, hid, gb.norm_groups, post_ffn_w_[l].data(), nullptr, gb.eps,
                                             xr.data(), nullptr);
                     } else {
#pragma omp parallel for
                         for (long long i = 0; i < static_cast<long long>(T * hid); ++i)
                             xr[static_cast<size_t>(i)] = res[static_cast<size_t>(i)] + static_cast<double>(y_down[i]);
                     }
                     timing_.tail_ms += ms_since(th);
                 }
             },
             gemm_wait);
    timing_.part0_ms += gemm_wait;
}

void Core::block_mrope(size_t pos0, host::AttnGeom& g) const {
    if (!mpos_block_) return;
    if (pos0 < mpos_base_) throw std::runtime_error("open_qwen36: a block before the M-RoPE prompt's start");
    g.mpos = mpos_block_ + 3 * (pos0 - mpos_base_);
    g.msec = mrope_section_.data();
    g.mrope_il = mrope_interleaved_;
}

void Core::step_gemm_prompt_mrope(const std::vector<int>& ids, const std::vector<const float*>& embeds,
                                  const std::vector<int64_t>& mpos, int64_t next_mpos, bool want_logits) {
    if (!has_mrope()) throw std::runtime_error("open_qwen36: step_gemm_prompt_mrope on a model without M-RoPE");
    if (gp_on_ || fa_route_ || dense_layer_major_ok() || !moe_layer_major_ok())
        throw std::runtime_error("open_qwen36: M-RoPE block prefill runs on the MoE layer-major route only");
    if (embeds.size() != ids.size() || mpos.size() != 3 * ids.size())
        throw std::runtime_error("open_qwen36: step_gemm_prompt_mrope: embeds / mpos do not match the prompt");
    mrope_begin();
    mpos_block_ = mpos.data();
    mpos_base_ = static_cast<size_t>(pos_);
    embeds_ = &embeds;
    struct Clear {
        Core* c;
        ~Clear() { c->mpos_block_ = nullptr; c->embeds_ = nullptr; }
    } clear{this};
    step_gemm_prompt(ids, want_logits);
    mrope_pos_ = next_mpos;
}

void Core::step_gemm_prompt(const std::vector<int>& ids, bool want_logits) {
    if (gp_on_) return step_gptoss_prompt(ids, want_logits);
    apply_thread_budget();
    if (fa_route_) {
        step_gemm_prompt_fa(ids, want_logits);
        return;
    }
    if (dense_layer_major_ok()) {
        step_gemm_prompt_dense(ids, want_logits);
        return;
    }
    if (!layer_major_ok()) throw std::runtime_error("open_qwen36: step_gemm_prompt on a kernel set without a MoE block route");
    if (ids.empty()) throw std::runtime_error("open_qwen36: step_gemm_prompt with no tokens");
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    const size_t T = gemm_block_t_, hid = w_->hidden;
    const size_t N = ids.size(), B = (N + T - 1) / T, TOT = B * T;
    FoldProfile::Scope fold(fold_profiler_, "gemm-prompt", N, TOT, &profile_active_);
    if (static_cast<size_t>(pos_) + N > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: prompt of " + std::to_string(N) + " at position " + std::to_string(pos_) +
                                 " is past the context capacity of " + std::to_string(cfg_.max_ctx));
    const size_t pos0 = static_cast<size_t>(pos_);
    // A text prompt after an image (OPEN-VISION-BLOCK): every row on the M-RoPE counter, (c + t) on each axis.
    std::vector<int64_t> text_mpos;
    if (mrope_on_ && !mpos_block_) {
        text_mpos.resize(3 * N);
        for (size_t t = 0; t < N; ++t)
            for (int a = 0; a < 3; ++a) text_mpos[3 * t + a] = mrope_pos_ + static_cast<int64_t>(t);
        mpos_block_ = text_mpos.data();
        mpos_base_ = pos0;
    }
    struct ClearMpos {
        Core* c; bool own;
        ~ClearMpos() { if (own) { c->mpos_block_ = nullptr; } }
    } clear_mpos{this, !text_mpos.empty()};
    // The padded rows carry the last real id, exactly as the block-major caller padded
    // the tail block; they never touch the state and never reach the position.
    auto tsetup = std::chrono::steady_clock::now();
    std::vector<float> xres(TOT * hid);
    for (size_t t = 0; t < TOT; ++t) {
        const size_t r = std::min(t, N - 1);
        if (embeds_ && (*embeds_)[r]) std::memcpy(xres.data() + t * hid, (*embeds_)[r], hid * 4);
        else file_->bf16_row(w_->embed_tensor, static_cast<size_t>(ids[r]), hid, xres.data() + t * hid);
    }
    const bool stage_major = stage_major_on_;
    if (!stage_major || man_.has_moe || man_.family != "qwen35") moe_stage_resize(TOT);
    timing_.setup_ms += ms_since(tsetup);
    timing_.part1_ms += ms_since(tsetup);
    profile_begin("gemm-prompt", N, B);
    const size_t tap_keep = tap_ring_.on() ? std::min(N, tap_ring_.window()) : 0;
    if (tap_keep) tap_ring_.begin(static_cast<long>(pos0 + N - tap_keep), tap_keep);
    for (int l = 0; l < nl_; ++l) {
        profile_switch(l);
        const std::string& kind = types_[l]->gemm_block.kind;
        if (stage_major) {
            if (kind == "linear") layer_linear_staged(l, xres.data(), B, T, N);
            else layer_full_staged(l, xres.data(), B, T, N, pos0);
            block_layer_moe(l, TOT, N, xres.data());
        } else {
            for (size_t b = 0; b < B; ++b) {
                const size_t row0 = b * T, t_real = std::min(T, N - row0);
                if (kind == "linear") block_layer_linear(l, xres.data() + row0 * hid, T, t_real, row0, b == 0, b + 1 == B);
                else block_layer_full(l, xres.data() + row0 * hid, T, t_real, pos0 + row0, row0, b == 0);
            }
            block_layer_moe(l, TOT, N, xres.data());
        }
        if (tap_keep && tap_on(l)) tap_rows(l, xres.data() + (N - tap_keep) * hid, tap_keep, static_cast<long>(pos0 + N - tap_keep));
    }
    if (tap_keep) tap_ring_.end(static_cast<long>(pos0 + N - tap_keep), tap_keep, false);
    profile_close();
    if (mpos_block_) {
        // the decode kernels never read a prefilled row's record, but the MTP draft reads the last one's
        const int64_t* m = mpos_block_ + 3 * (pos0 + N - 1 - mpos_base_);
        const double p3[3] = {static_cast<double>(m[0]), static_cast<double>(m[1]), static_cast<double>(m[2])};
        write_record(pos0 + N - 1, p3);
    }
    pos_ += static_cast<int>(N);
    if (!text_mpos.empty()) mrope_pos_ += static_cast<int64_t>(N);
    block_logits_.clear();
    if (block_logits_all_)
        for (size_t t = 0; t < N; ++t) {
            tail_logits(xres.data() + t * hid);
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) tail_logits(xres.data() + (N - 1) * hid);
    timing_.total_ms = ms_since(t0);
    profile_end();
    fold.complete();
}

// OPEN-PREFILL-HOST-ATTN / OPEN-PREFILL-ATTN-FA: the plain dense kind layer-major, each GEMM step over every block
// so the NPU runs b + 1 while the host works b
namespace {
// with w, rmsnorm_rows_d's arithmetic at one group while the row is still in cache
void add_c_rows(const float* y, size_t T, size_t n_pad, size_t hid, const double* src, double* dst, const uint16_t* w,
                double eps, float* out) {
    const Bfp16Tiling bt;
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(T); ++tt) {
        const size_t t = static_cast<size_t>(tt);
        const double* s = src + t * hid;
        double* d = dst + t * hid;
        for (size_t ct = 0; ct < hid / bt.n; ++ct) {
            const float* c = host::bfp16_c_row(y, T, n_pad, bt, t, ct);
            for (size_t j = 0; j < bt.n; ++j) d[ct * bt.n + j] = s[ct * bt.n + j] + static_cast<double>(c[j]);
        }
        if (!w) continue;
        double ss = 0;
        for (size_t k = 0; k < hid; ++k) ss += d[k] * d[k];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hid) + eps);
        float* o = out + t * hid;
        for (size_t k = 0; k < hid; ++k) o[k] = static_cast<float>((d[k] * inv) * static_cast<double>(bf16_to_f32(w[k])));
    }
}

void rmsnorm_rows_d(const double* x, size_t T, size_t hid, const uint16_t* w, double eps, size_t groups, float* out) {
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        const double* row = x + static_cast<size_t>(t) * hid;
        float* orow = out + static_cast<size_t>(t) * hid;
        const size_t gw = hid / groups;
        for (size_t gi = 0; gi < groups; ++gi) {
            const double* grp = row + gi * gw;
            double ss = 0;
            for (size_t k = 0; k < gw; ++k) ss += grp[k] * grp[k];
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(gw) + eps);
            for (size_t k = 0; k < gw; ++k)
                orow[gi * gw + k] = static_cast<float>((grp[k] * inv) * static_cast<double>(bf16_to_f32(w[gi * gw + k])));
        }
    }
}
}  // namespace

void Core::layer_fa_staged(int l, std::vector<double>& xres, size_t B, size_t T, size_t N, size_t pos0) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const size_t hid = w_->hidden, qw = gb.qw, kvw = gb.kvw, ff = gb.ff, nq3 = qw + 2 * kvw, TOT = B * T;
    const size_t hd = w_->hf_config_check.at("head_dim").get<size_t>();
    const size_t nh = qw / hd, kvh = kvw / hd, grp = nh / kvh, half = w_->rotary_dim / 2;
    if (qw != nh * hd || kvw != kvh * hd || nh % kvh || half * 2 != hd || hd % 8 || hd > 256 ||
        half != w_->rope_inv_freq.size())
        throw std::runtime_error("open_qwen36: host attention: this model's attention geometry is not the full-rotary "
                                 "no-qknorm dense shape this path implements");
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const double* inv_freq = w_->rope_inv_freq.data();
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row, row_elems = row / 2;
    // Round each block's real end to a stream. Padded queries never contribute to real outputs.
    const AttnFa& fa = gb.attn_fa;
    auto af_window = [&](size_t b) {
        const size_t real_end = pos0 + std::min(N, (b + 1) * T);
        return (real_end + 255) / 256 * 256;
    };
    const auto widest = fa.kernels.lower_bound(af_window(B - 1));
    // a short window pays the two context switches a layer more than the host attention costs (512 rows: 746 / 705 ms)
    const bool npu_attn = attn_fa_on_ && fa.present() && T == 256 && hd == fa.hd && B <= af_blocks_ &&
                          widest != fa.kernels.end() && widest->first * row <= st.size() && pos0 + N > fa_min_rows_;
    std::vector<xrt::bo*> af_q(npu_attn ? B : 0), af_o(npu_attn ? B : 0);
    for (size_t b = 0; b < af_q.size(); ++b) {
        af_q[b] = &globals_.at("af_q#" + std::to_string(b));
        af_o[b] = &globals_.at("af_o#" + std::to_string(b));
    }
    auto af_kernel = [&](size_t b) -> const std::string& { return fa.kernels.lower_bound(af_window(b))->second; };
    auto af_args = [&](size_t b) {
        std::vector<std::string> a{"af_q#" + std::to_string(b), "state", "af_o#" + std::to_string(b)};
        if (fa.has_prep()) a.push_back("af_tbl#" + std::to_string(b));
        return a;
    };
    // OPEN-PREFILL-GLUE-PREP: the qkv y stays on the device and the prep stream rotates, packs Q and writes the cache rows
    const bool prep = npu_attn && prep_run_ && fa.has_prep() && gb.program[0].fmt == "bfp16";
    std::vector<std::string> y_names(prep ? B : 0);
    for (size_t b = 0; b < y_names.size(); ++b) y_names[b] = "af_y#" + std::to_string(b);
    Inflight af_early;
    const std::string af_early_name = npu_attn ? af_kernel(0) : std::string();
    float* og_all = npu_attn ? nullptr : BlockScratch::fit(fs_.og, TOT * qw);
    float* xm_all = BlockScratch::fit(fs_.xm, TOT * hid);
    float* g_all = gb.program.size() == 4 ? nullptr : BlockScratch::fit(fs_.gate, TOT * ff);
    double* res1 = BlockScratch::fit(fs_.res1, TOT * hid);
    const size_t rows = npu_attn ? 0 : pos0 + TOT;     // padding tokens write no cache row, the map may still hold them
    float* Kf = BlockScratch::fit(fs_.K, rows * kvw);
    float* Vf = BlockScratch::fit(fs_.V, rows * kvw);
    float* Qr = BlockScratch::fit(fs_.q, T * qw);
    // y arrives [N, T], or [T, N] token rows from a bfp16 step (y_rows_)
    auto to_rows = [&](const float* y, size_t Nn, float* out) {
        if (y_rows_) std::memcpy(out, y, Nn * T * 4);
        else host::transpose(y, Nn, T, out);
    };
    // a bfp16 step's c-tiled y read in place by the stage after it, where every range it reads is whole 128-column tiles
    const Bfp16Tiling bt;
    const bool raw_qkv = gb.program[0].fmt == "bfp16" && qw % bt.n == 0 && kvw % bt.n == 0;
    const bool raw_o = gb.program[1].fmt == "bfp16" && hid % bt.n == 0;
    // OFLM_OPEN_FUSED_NORM=0 runs each residual's norm as its own pass (bit-identical, for the A/B)
    static const bool fuse_env = [] { const char* e = std::getenv("OFLM_OPEN_FUSED_NORM"); return !e || std::string(e) != "0"; }();
    const bool fuse = fuse_env && raw_o && gb.norm_groups == 1;
    const bool fuse_next = fuse && l + 1 < nl_ && types_[l + 1]->gemm_block.norm_groups == 1;
    float* xn_next = fuse_next ? BlockScratch::fit(fs_.xn_next, TOT * hid) : nullptr;

    uint16_t* kv = st.map<uint16_t*>();
    auto ts = std::chrono::steady_clock::now();
    // the NPU reads the cached rows where the device has them; only the host attention wants them back
    if (pos0 > 0 && !npu_attn) read_back(st, pos0 * row, 0);
    timing_.state_ms += ms_since(ts);
    if (pos0 > 0 && !npu_attn) {
#pragma omp parallel for
        for (long long r = 0; r < static_cast<long long>(pos0); ++r)
            for (size_t j = 0; j < kvw; ++j) {
                Kf[static_cast<size_t>(r) * kvw + j] = bf16_to_f32(kv[static_cast<size_t>(r) * row_elems + j]);
                Vf[static_cast<size_t>(r) * kvw + j] = bf16_to_f32(kv[static_cast<size_t>(r) * row_elems + kvw + j]);
            }
    }
    const double mid0 = timing_.mid_ms;

    gemm_phase(l, gb.program[0], B, T, hid, nq3,
               [&](size_t b) -> const float* {
                   if (xn_ready_ == l) return fs_.xn_next.data() + b * T * hid;     // the layer before normed it (fuse)
                   auto tn = std::chrono::steady_clock::now();
                   float* xn = BlockScratch::fit(bs_.xn, T * hid);
                   rmsnorm_rows_d(xres.data() + b * T * hid, T, hid, ln_w_bf16_[l].data(), gb.eps, gb.norm_groups, xn);
                   timing_.part1_ms += ms_since(tn);
                   timing_.prenorm_ms += ms_since(tn);
                   return xn;
               },
               [&](size_t b, const float* y) {
                   float* q = BlockScratch::fit(bs_.part[0], T * qw);
                   float* k = BlockScratch::fit(bs_.part[1], T * kvw);
                   float* v = BlockScratch::fit(bs_.part[2], T * kvw);
                   auto tt = std::chrono::steady_clock::now();
                   const host::TransposePart parts[3] = {{q, 0, qw}, {k, qw, kvw}, {v, qw + kvw, kvw}};
                   if (raw_qkv) {
                       const size_t np = gb.program[0].n_pad;
#pragma omp parallel for
                       for (long long t2 = 0; t2 < static_cast<long long>(T); ++t2)
                           for (const auto& pt : parts)
                               for (size_t c0 = 0; c0 < pt.width; c0 += bt.n)
                                   std::memcpy(pt.dst + static_cast<size_t>(t2) * pt.width + c0,
                                               host::bfp16_c_row(y, T, np, bt, static_cast<size_t>(t2), (pt.off + c0) / bt.n),
                                               bt.n * 4);
                   } else if (y_rows_) {
#pragma omp parallel for
                       for (long long t2 = 0; t2 < static_cast<long long>(T); ++t2)
                           for (const auto& pt : parts)
                               std::memcpy(pt.dst + static_cast<size_t>(t2) * pt.width, y + static_cast<size_t>(t2) * nq3 + pt.off,
                                           pt.width * 4);
                   } else {
                       host::transpose_parts(y, T, parts, 3);
                   }
                   timing_.part1_ms += ms_since(tt);
                   timing_.gemm_tr_ms += ms_since(tt);
                   const size_t t_real = std::min(T, N - b * T), p0 = pos0 + b * T;
                   auto t0 = std::chrono::steady_clock::now();
                   // attn_fa's Q: per head the record (p0), then per core (32 tokens) Q^T [64 dims][32 tokens] in log2
                   // units, bf16 hi (then lo)
                   uint16_t* qa = npu_attn ? af_q[b]->map<uint16_t*>() : nullptr;
                   const size_t q_rec = 4096, q_lo = q_rec + T * hd;
                   const float qs = scale * 1.4426950408889634f;
                   // one cos/sin table per token for every head; k and v go through their bf16 cache row
#pragma omp parallel for
                   for (long long tt2 = 0; tt2 < static_cast<long long>(T); ++tt2) {
                       const size_t t = static_cast<size_t>(tt2), p = p0 + t;
                       if (t >= t_real) {
                           if (qa) std::fill(Qr + t * qw, Qr + (t + 1) * qw, 0.f);
                           continue;
                       }
                       float cs[128], sn[128];
                       for (size_t i = 0; i < half; ++i) {
                           const double a = static_cast<double>(p) * inv_freq[i];
                           cs[i] = static_cast<float>(std::cos(a));
                           sn[i] = static_cast<float>(std::sin(a));
                       }
                       for (size_t h = 0; h < nh; ++h) {
                           const float* src = q + t * qw + h * hd;
                           float* dst = Qr + t * qw + h * hd;
                           for (size_t i = 0; i < half; ++i) {
                               dst[i] = src[i] * cs[i] - src[i + half] * sn[i];
                               dst[i + half] = src[i + half] * cs[i] + src[i] * sn[i];
                           }
                       }
                       uint16_t* kr = kv + p * row_elems;
                       for (size_t h = 0; h < kvh; ++h) {
                           const float* src = k + t * kvw + h * hd;
                           for (size_t i = 0; i < half; ++i) {
                               const uint16_t lo = f32_to_bf16(src[i] * cs[i] - src[i + half] * sn[i]);
                               const uint16_t hi = f32_to_bf16(src[i + half] * cs[i] + src[i] * sn[i]);
                               kr[h * hd + i] = lo;
                               kr[h * hd + i + half] = hi;
                               if (qa) continue;
                               Kf[p * kvw + h * hd + i] = bf16_to_f32(lo);
                               Kf[p * kvw + h * hd + i + half] = bf16_to_f32(hi);
                           }
                       }
                       for (size_t j = 0; j < kvw; ++j) {
                           const uint16_t vb = f32_to_bf16(v[t * kvw + j]);
                           kr[kvw + j] = vb;
                           if (!qa) Vf[p * kvw + j] = bf16_to_f32(vb);
                       }
                   }
                   timing_.rope_ms += ms_since(t0);
                   if (qa) {
                       const auto tqp = std::chrono::steady_clock::now();
                       // each thread packs whole 32-token tiles: Q^T [64 dims][32 tokens], hi then lo, in log2 units
#pragma omp parallel for
                       for (long long hc = 0; hc < static_cast<long long>(nh * (T / 32)); ++hc) {
                           const size_t h = static_cast<size_t>(hc) / (T / 32), c = static_cast<size_t>(hc) % (T / 32);
                           uint16_t* hi = qa + h * fa.q_head + q_rec + c * 32 * hd;
                           uint16_t* lo = qa + h * fa.q_head + q_lo + c * 32 * hd;
                           for (size_t i = 0; i < hd; ++i)
                               for (size_t r = 0; r < 32; ++r) {
                                   const float x = Qr[(c * 32 + r) * qw + h * hd + i] * qs;
                                   const uint16_t xh = f32_to_bf16(x);
                                   hi[i * 32 + r] = xh;
                                   if (fa.qsplit) lo[i * 32 + r] = f32_to_bf16(x - bf16_to_f32(xh));
                               }
                       }
                       timing_.qpack_ms += ms_since(tqp);
                       const auto tsy = std::chrono::steady_clock::now();
                       const int32_t rec = static_cast<int32_t>(p0);
                       for (size_t h = 0; h < nh; ++h) std::memcpy(qa + h * fa.q_head, &rec, 4);
                       af_q[b]->sync(XCL_BO_SYNC_BO_TO_DEVICE, nh * fa.q_head * 2, 0);
                       // this block's cache rows go now, so its attention can start before the phase ends
                       st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, p0 * row);
                       timing_.qsync_ms += ms_since(tsy);
                       timing_.part1_ms += ms_since(t0);
                       timing_.mid_ms += ms_since(t0);
                       return;
                   }
                   float* og = og_all + b * T * qw;
                   std::memset(og + t_real * qw, 0, (T - t_real) * qw * 4);
                   // causal softmax(q . K / sqrt(hd)) V per (head, token): fp32 dots, fp64 denominator
                   const long long pairs = static_cast<long long>(nh * t_real);
#pragma omp parallel
                   {
                       std::vector<float> s(p0 + t_real);
                       float acc[256];
#pragma omp for schedule(dynamic, 8)
                       for (long long pr = 0; pr < pairs; ++pr) {
                           const size_t h = static_cast<size_t>(pr) / t_real, t = static_cast<size_t>(pr) % t_real, p = p0 + t;
                           const float* qv = Qr + t * qw + h * hd;
                           const size_t off = (h / grp) * hd;
                           const float mx = host::scores_f32(Kf + off, kvw, qv, hd, p + 1, scale, s.data());
                           const double denom = host::exp_sum_f32(s.data(), p + 1, mx);
                           const float inv = static_cast<float>(1.0 / denom);
                           std::fill(acc, acc + hd, 0.f);
                           for (size_t r = 0; r <= p; ++r) host::axpy_f32(acc, s[r] * inv, Vf + r * kvw + off, hd);
                           std::memcpy(og + t * qw + h * hd, acc, hd * 4);
                       }
                   }
                   timing_.part1_ms += ms_since(t0);
                   timing_.mid_ms += ms_since(t0);
               }, 0, raw_qkv,
               // block 0's attention (and the switch into its context) runs while the host finishes the last block
               [&]() {
                   if (!npu_attn || prep || B < 2) return;
                   af_early = start_run(kerns_.at(af_kernel(0)), af_args(0), l);
                   timing_.part0_ms += af_early.submit_ms;
                   timing_.attn_ms += af_early.submit_ms;
               }, prep ? &y_names : nullptr);
    if (!npu_attn) {
        ts = std::chrono::steady_clock::now();
        st.sync(XCL_BO_SYNC_BO_TO_DEVICE, N * row, pos0 * row);
        timing_.state_ms += ms_since(ts);
    }
    timing_.attn_ms += timing_.mid_ms - mid0;
    if (npu_attn) {
        // every block's attention in one visit to the af context: one switch in, one back out
        // prep and attention of a block are queued back to back, and the next block's before this one's read-back
        auto launch = [&](size_t b) {
            Inflight p = start_run(kerns_.at(fa.prep_kernel),
                                   {"af_q#" + std::to_string(b), "afkv#" + std::to_string(b), y_names[b],
                                    "af_tbl#" + std::to_string(b)}, l);
            Inflight a = start_run(kerns_.at(af_kernel(b)), af_args(b), l);
            timing_.part0_ms += p.submit_ms + a.submit_ms;
            timing_.prep_ms += p.submit_ms;
            timing_.attn_ms += a.submit_ms;
            return std::make_pair(std::move(p), std::move(a));
        };
        std::pair<Inflight, Inflight> cur;
        if (prep) cur = launch(0);
        for (size_t b = 0; b < B; ++b) {
            double ms = 0;
            if (prep) {
                const double pm = wait_run(cur.first).second;
                ms = wait_run(cur.second).second;
                timing_.part0_ms += pm;
                timing_.prep_ms += pm;
                if (b + 1 < B) cur = launch(b + 1);
            } else if (b == 0 && af_early.k) {
                const double submit = af_early.submit_ms;
                const auto [elapsed, blocked] = wait_run(af_early);
                ms = blocked;
                if (dispatch_log_) dispatch_stats_[af_early_name].add(submit + elapsed);
            } else {
                ms = run(kerns_.at(af_kernel(b)), af_args(b), l);
            }
            timing_.part0_ms += ms;
            timing_.attn_ms += ms;
            auto tr = std::chrono::steady_clock::now();
            read_back(*af_o[b], T * qw * 4, 0);
            timing_.sync_ms += ms_since(tr);
            timing_.part1_ms += ms_since(tr);
        }
    }

    gemm_phase(l, gb.program[1], B, T, qw, hid,
               [&](size_t b) -> const float* { return npu_attn ? af_o[b]->map<const float*>() : og_all + b * T * qw; },
               [&](size_t b, const float* y) {
                   const double* xr = xres.data() + b * T * hid;
                   double* r1 = res1 + b * T * hid;
                   auto t1 = std::chrono::steady_clock::now();
                   if (raw_o) {
                       add_c_rows(y, T, gb.program[1].n_pad, hid, xr, r1, fuse ? post_ln_w_bf16_[l].data() : nullptr, gb.eps,
                                  xm_all + b * T * hid);
                   } else {
                       auto tt = std::chrono::steady_clock::now();
                       float* yo = BlockScratch::fit(bs_.d_o, T * hid);
                       to_rows(y, hid, yo);
                       timing_.part1_ms += ms_since(tt);
                       timing_.gemm_tr_ms += ms_since(tt);
                       t1 = std::chrono::steady_clock::now();
#pragma omp parallel for
                       for (long long i = 0; i < static_cast<long long>(T * hid); ++i)
                           r1[i] = xr[i] + static_cast<double>(yo[i]);
                   }
                   if (!fuse)
                       rmsnorm_rows_d(r1, T, hid, post_ln_w_bf16_[l].data(), gb.eps, gb.norm_groups, xm_all + b * T * hid);
                   timing_.part1_ms += ms_since(t1);
                   timing_.tail_ms += ms_since(t1);
               }, 1, raw_o);
    if (gb.program.size() == 4) {
        // OPEN-PREFILL-BFP16-FFN: down's residual pass also norms the next layer's input (fuse)
        glu_phase(l, gb.program[2], gb.program[3], B, T, hid,
                  [&](size_t b) -> const float* { return xm_all + b * T * hid; },
                  [&](size_t b, const float* yd) {
                      auto t1 = std::chrono::steady_clock::now();
                      add_c_rows(yd, T, gb.program[3].n_pad, hid, res1 + b * T * hid, xres.data() + b * T * hid,
                                 fuse_next ? ln_w_bf16_[l + 1].data() : nullptr,
                                 fuse_next ? types_[l + 1]->gemm_block.eps : 0.0, fuse_next ? xn_next + b * T * hid : nullptr);
                      timing_.part1_ms += ms_since(t1);
                      timing_.tail_ms += ms_since(t1);
                  });
        xn_ready_ = fuse_next ? l + 1 : -1;
        return;
    }
    gemm_phase(l, gb.program[2], B, T, hid, ff,
               [&](size_t b) -> const float* { return xm_all + b * T * hid; },
               [&](size_t b, const float* y) {
                   auto tt = std::chrono::steady_clock::now();
                   to_rows(y, ff, g_all + b * T * ff);
                   timing_.part1_ms += ms_since(tt);
                   timing_.gemm_tr_ms += ms_since(tt);
               }, 2);
    gemm_phase(l, gb.program[3], B, T, hid, ff,
               [&](size_t b) -> const float* { return xm_all + b * T * hid; },
               [&](size_t b, const float* y) {
                   auto tt = std::chrono::steady_clock::now();
                   float* yu = BlockScratch::fit(bs_.d_up, T * ff);
                   to_rows(y, ff, yu);
                   timing_.part1_ms += ms_since(tt);
                   timing_.gemm_tr_ms += ms_since(tt);
                   auto t1 = std::chrono::steady_clock::now();
                   float* h = g_all + b * T * ff;
#pragma omp parallel for
                   for (long long i = 0; i < static_cast<long long>(T * ff); ++i) {
                       const double g = static_cast<double>(h[i]), u = static_cast<double>(yu[i]);
                       h[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
                   }
                   timing_.part1_ms += ms_since(t1);
                   timing_.tail_ms += ms_since(t1);
               }, 3);
    gemm_phase(l, gb.program[4], B, T, ff, hid,
               [&](size_t b) -> const float* { return g_all + b * T * ff; },
               [&](size_t b, const float* y) {
                   auto tt = std::chrono::steady_clock::now();
                   float* yd = BlockScratch::fit(bs_.d_down, T * hid);
                   to_rows(y, hid, yd);
                   timing_.part1_ms += ms_since(tt);
                   timing_.gemm_tr_ms += ms_since(tt);
                   auto t1 = std::chrono::steady_clock::now();
                   double* xo = xres.data() + b * T * hid;
                   const double* r1 = res1 + b * T * hid;
#pragma omp parallel for
                   for (long long i = 0; i < static_cast<long long>(T * hid); ++i)
                       xo[i] = r1[i] + static_cast<double>(yd[i]);
                   timing_.part1_ms += ms_since(t1);
                   timing_.tail_ms += ms_since(t1);
               }, 4);
}

void Core::prep_setup(size_t B, size_t T, size_t N, size_t pos0) {
    (void)N;
    prep_run_ = false;
    if (!attn_fa_on_ || !attn_prep_on_ || nl_ == 0 || !layer_major_ok()) return;
    const GemmBlockProgram& gb = types_[0]->gemm_block;
    const AttnFa& fa = gb.attn_fa;
    if (!fa.present() || !fa.has_prep() || gb.kind != "dense" || T != 256 || fa.hd != 64 || gb.program.empty() ||
        gb.program[0].fmt != "bfp16" || gb.program[0].n_pad != fa.prep_npad || !globals_.count("af_y#0"))
        return;
    const size_t hd = fa.hd, nh = gb.qw / hd, kvh = gb.kvw / hd, row = types_[0]->state_row;
    // the stream is built for 8 kv heads over 4 groups, full rotary, one layer type
    if (kvh != 8 || nh % 4 || w_->rotary_dim != hd || w_->rope_inv_freq.size() != hd / 2) return;
    for (int l = 1; l < nl_; ++l)
        if (types_[l] != types_[0]) return;
    const size_t fa_lmax = (pos0 + B * T + 255) / 256 * 256;
    // a sub-buffer of the cache starts on a 4 KiB boundary
    const auto widest = fa.kernels.lower_bound(fa_lmax);
    if (B > af_blocks_ || widest == fa.kernels.end() || widest->first * row > state_[0].size() ||
        (pos0 + B * T) * row > state_[0].size() || (pos0 * row) % 4096)
        return;
    if (pos0 != prep_pos0_) kv_sub_.clear();
    prep_pos0_ = pos0;
    try {
        buffer("afkv#0", 0);
    } catch (const std::exception& e) {
        log(std::string("prefill prep: a sub-buffer of the KV cache is refused (") + e.what() + "); host rotation");
        return;
    }
    const double* inv_freq = w_->rope_inv_freq.data();
    for (size_t b = 0; b < B; ++b) {
        xrt::bo& tb = globals_.at("af_tbl#" + std::to_string(b));
        float* tp = tb.map<float*>();
#pragma omp parallel for
        for (long long tt = 0; tt < static_cast<long long>(T); ++tt) {
            const double p = static_cast<double>(pos0 + b * T + static_cast<size_t>(tt));
            for (size_t i = 0; i < hd / 2; ++i) {
                const double a = p * inv_freq[i];
                tp[tt * hd + i] = static_cast<float>(std::cos(a));
                tp[tt * hd + hd / 2 + i] = static_cast<float>(std::sin(a));
            }
        }
        tb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        xrt::bo& q = globals_.at("af_q#" + std::to_string(b));
        uint8_t* qa = q.map<uint8_t*>();
        const int32_t rec = static_cast<int32_t>(pos0 + b * T);
        for (size_t h = 0; h < nh; ++h) std::memcpy(qa + h * fa.q_head * 2, &rec, 4);
        q.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    prep_run_ = true;
}

void Core::step_gemm_prompt_fa(const std::vector<int>& ids, bool want_logits) {
    apply_thread_budget();
    if (ids.empty()) throw std::runtime_error("open_qwen36: step_gemm_prompt with no tokens");
    auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    const size_t T = gemm_block_t_, hid = w_->hidden;
    const size_t N = ids.size(), B = (N + T - 1) / T, TOT = B * T;
    if (static_cast<size_t>(pos_) + N > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: prompt of " + std::to_string(N) + " at position " + std::to_string(pos_) +
                                 " is past the context capacity of " + std::to_string(cfg_.max_ctx));
    for (int tok : ids)
        if (tok < 0 || static_cast<size_t>(tok) >= w_->vocab) throw std::runtime_error("open_qwen36: token id out of range");
    const size_t pos0 = static_cast<size_t>(pos_);
    auto tsetup = std::chrono::steady_clock::now();
    std::vector<double> xres(TOT * hid);
    {
        std::vector<float> row(hid);
        for (size_t t = 0; t < TOT; ++t) {
            embedding_row(static_cast<size_t>(ids[std::min(t, N - 1)]), row.data());
            for (size_t c = 0; c < hid; ++c) xres[t * hid + c] = static_cast<double>(row[c]);
        }
    }
    timing_.setup_ms += ms_since(tsetup);
    timing_.part1_ms += ms_since(tsetup);
    xn_ready_ = -1;
    ensure_af_blocks(B);
    prep_setup(B, T, N, pos0);
    profile_begin("attn-fa-prefill", N, B);
    for (int l = 0; l < nl_; ++l) {
        profile_switch(l);
        layer_fa_staged(l, xres, B, T, N, pos0);
    }
    profile_close();
    xn_ready_ = -1;
    pos_ += static_cast<int>(N);
    block_logits_.clear();
    std::vector<float> row(hid);
    if (block_logits_all_)
        for (size_t t = 0; t < N; ++t) {
            for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xres[t * hid + c]);
            tail_logits(row.data());
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) {
        for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(xres[(N - 1) * hid + c]);
        tail_logits(row.data());
    }
    timing_.total_ms = ms_since(t0);
    profile_end();
}

void Core::moe_token(int l, const float* xm, const float* res, const float* probs, const int32_t* idx, const float* w,
                     float* out) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const size_t hid = w_->hidden, E = w_->moe.experts, topk = w_->moe.topk;
    xrt::bo& act = act_[l];
    uint8_t* a = act.map<uint8_t*>();
    auto tp = std::chrono::steady_clock::now();
    // what the sequential layer's first dispatch would have left in act: xm (bf16), the
    // router record [probs f32[E] | idx i32[8] @rout_idx_off | w f32[8]], the residual (f32)
    uint16_t* xmb = reinterpret_cast<uint16_t*>(a + gb.a_xm);
    for (size_t i = 0; i < hid; ++i) xmb[i] = f32_to_bf16(xm[i]);
    std::memcpy(a + gb.a_rout, probs, E * 4);
    int32_t* ri = reinterpret_cast<int32_t*>(a + gb.a_rout + w_->rout_idx_off);
    float* rw = reinterpret_cast<float*>(a + gb.a_rout + w_->rout_idx_off + 8 * 4);
    for (size_t s = 0; s < 8; ++s) {
        ri[s] = s < topk ? idx[s] : 0;
        rw[s] = s < topk ? w[s] : 0.f;
    }
    std::memcpy(a + gb.a_res, res, hid * 4);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 2, gb.a_xm);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE, E * 4 + 16 * 4, gb.a_rout);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE, hid * 4, gb.a_res);
    timing_.moe_prep_ms += ms_since(tp);
    // the MoE-only dispatch (mx.py): the routed slots patched from the ids we just wrote
    // (no readback of the record), then run
    auto t0 = std::chrono::steady_clock::now();
    Kern& mk = kerns_.at(gb.moe_kernel);
    if (mk.moe2.empty()) throw std::runtime_error("open_qwen36: " + gb.moe_kernel + " has no routed-expert table");
    uint32_t slots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t s = 0; s < topk; ++s) {
        if (idx[s] < 0 || static_cast<unsigned>(idx[s]) >= E) throw std::runtime_error("open_qwen36: router produced expert index " + std::to_string(idx[s]));
        slots[s] = static_cast<uint32_t>(idx[s]);
    }
    stream_patch::moe2_apply(mk.iw(), mk.moe2, slots, w_->moe);
    mk.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    timing_.moe_patch_ms += ms_since(t0);
    timing_.moe_run_ms += run(mk, gb.moe_args, l);
    auto t1 = std::chrono::steady_clock::now();
    xrt::bo& xr = buffer("xres", 0);
    read_back(xr, hid * 4, 0);
    std::memcpy(out, xr.map<uint8_t*>(), hid * 4);
    timing_.moe_read_ms += ms_since(t1);
    timing_.route_ms += ms_since(tp);
}

// The shared expert, once over the block instead of once per token: up|gate (one GEMM --
// the two are contiguous in the pool and both band-law) then down, with silu, the sigmoid
// gate and the add on the host. The kernels' own formula, from moe_silu32 / moe_hdr2 /
// moe_accfin: h = silu(g) * u, out += sigmoid(xm . sgw) * down(h). xm is rounded to bf16
// first because that is what the dispatch would have seen.
void Core::ffn_block(int l, const std::vector<Step>& prog, size_t ff, const float* xm, float* res, size_t T,
                     size_t t_real, const std::vector<float>* gate_w) {
    const size_t hid = w_->hidden;
    gemm(prog[0], xm, T, hid, 2 * ff, l, sg_ug_);
    const std::vector<float>& ug = sg_ug_;
    auto t0 = std::chrono::steady_clock::now();
    float* h = BlockScratch::fit(bs_.sh, T * ff);
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(T); ++tt) {
        const float* u = ug.data() + static_cast<size_t>(tt) * 2 * ff;
        const float* g = u + ff;
        float* ho = h + static_cast<size_t>(tt) * ff;
        for (size_t j = 0; j < ff; ++j) ho[j] = g[j] / (1.f + std::exp(-g[j])) * u[j];
    }
    timing_.shared_ms += ms_since(t0);
    gemm(prog[1], h, T, ff, hid, l, sg_y_);
    const std::vector<float>& y = sg_y_;
    auto t1 = std::chrono::steady_clock::now();
    if (!gate_w) {
        // a dense FFN: every row, padding included, so the block's residual stays defined
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(T * hid); ++i) res[i] += y[static_cast<size_t>(i)];
        timing_.shared_ms += ms_since(t1);
        return;
    }
    const std::vector<float>& sgw = *gate_w;
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(t_real); ++tt) {
        const size_t t = static_cast<size_t>(tt);
        const float* x = xm + t * hid;
        double d = 0;
        for (size_t i = 0; i < hid; ++i) d += static_cast<double>(bf16_to_f32(f32_to_bf16(x[i]))) * sgw[i];
        const float gate = 1.f / (1.f + std::exp(-static_cast<float>(d)));
        const float* yr = y.data() + t * hid;
        float* r = res + t * hid;
        for (size_t i = 0; i < hid; ++i) r[i] += gate * yr[i];
    }
    timing_.shared_ms += ms_since(t1);
}

void Core::block_layer_linear(int l, float* xres, size_t T, size_t t_real, size_t row0, bool first, bool last) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = w_->hidden, nch = gb.qkv_dim, vw = gb.vw, E = w_->moe.experts, topk = w_->moe.topk;
    float* res = moe_.res.data() + row0 * hid;
    float* xm = moe_.xm.data() + row0 * hid;

    auto tn = std::chrono::steady_clock::now();
    float* xn = BlockScratch::fit(bs_.xn, T * hid);
    host::rmsnorm_rows(xres, T, hid, hc.ln.data(), gb.eps, xn);
    timing_.part1_ms += ms_since(tn);
    timing_.prenorm_ms += ms_since(tn);
    const size_t nab = 2 * gb.ab_lanes * gb.ab_planes;   // OPEN-GEMM-T2-AB rows after qkv | z
    const float* yq = gemm_run(gb.program[0], xn, T, hid, nch + vw + nab, l);
    float* qkv = BlockScratch::fit(bs_.part[0], T * nch);
    float* z = BlockScratch::fit(bs_.part[1], T * vw);
    {
        auto tt = std::chrono::steady_clock::now();
        const host::TransposePart parts[2] = {{qkv, 0, nch}, {z, nch, vw}};
        if (gb.y_tn) host::split_rows(yq, T, nch + vw + nab, parts, 2);
        else host::transpose_parts(yq, T, parts, 2);
        timing_.part1_ms += ms_since(tt);
        timing_.gemm_tr_ms += ms_since(tt);
    }
    // the conv rows and S live in the state BO; the recurrence runs on the host in place
    // The recurrence runs in the host map. On the layer-major route nothing between one
    // block and the next touches this layer's state BO, so it is pulled off the device
    // once at the layer's first block and pushed back once at its last.
    xrt::bo& st = state_[l];
    auto ts = std::chrono::steady_clock::now();
    if (first) read_back(st, lt.state_bytes, 0);
    timing_.state_ms += ms_since(ts);
    uint8_t* sp = st.map<uint8_t*>();
    host::DeltaGeom g;
    g.T = T; g.t_real = t_real; g.hid = hid;
    g.key_heads = gb.key_heads; g.value_heads = gb.value_heads; g.head_dim = gb.head_dim; g.taps = gb.conv_kernel;
    g.key_head_tiled = gb.key_head_tiled;
    g.lanes = hc.lanes; g.s_rows = gb.s_rows; g.eps = gb.eps; g.conv_f32 = gb.conv_f32;
    if (nab) {
        g.ab = yq + nch + vw;
        g.ab_ld = nch + vw + nab; g.ab_planes = gb.ab_planes; g.ab_lanes = gb.ab_lanes;
    }
    float* og = BlockScratch::fit(bs_.og, T * vw);
    auto t0 = std::chrono::steady_clock::now();
    double phase[2] = {0, 0};
    host::deltanet_block(g, qkv, z, xn, hc.convw.data(), hc.Wa.data(), hc.Wb.data(), hc.A.data(),
                         hc.dtb.data(), hc.nw.data(), reinterpret_cast<uint16_t*>(sp),
                         reinterpret_cast<float*>(sp + gb.state_s_off), og, phase);
    timing_.dn_conv_ms += phase[0];
    timing_.dn_rule_ms += phase[1];
    timing_.part1_ms += ms_since(t0);
    timing_.mid_ms += ms_since(t0);
    ts = std::chrono::steady_clock::now();
    if (last) st.sync(XCL_BO_SYNC_BO_TO_DEVICE, lt.state_bytes, 0);
    timing_.state_ms += ms_since(ts);
    auto t1 = std::chrono::steady_clock::now();
    {
        // a q8 out projection is a split step (out_split marks it) and gemm() adds its halves
        gemm(gb.program[1], og, T, vw, hid, l, gout_);
        t1 = std::chrono::steady_clock::now();
        const std::vector<float>& out = gout_;
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(T * hid); ++i) res[i] = xres[i] + out[i];
    }
    host::rmsnorm_rows(res, T, hid, hc.postln.data(), gb.eps, xm);
    if (gb.has_dense_ffn()) {
        timing_.part1_ms += ms_since(t1);
        timing_.tail_ms += ms_since(t1);
        ffn_block(l, gb.ffn_program, gb.ff, xm, res, T, t_real, nullptr);
        std::memcpy(xres, res, T * hid * 4);         // the layer's output; block_layer_moe has nothing to add
        return;
    }
    host::router_block(t_real, hid, E, topk, xm, hc.router.data(), moe_.probs.data() + row0 * E,
                       moe_.idx.data() + row0 * topk, moe_.w.data() + row0 * topk);
    timing_.part1_ms += ms_since(t1);
    timing_.tail_ms += ms_since(t1);
    ffn_block(l, gb.shared_program, gb.shared_ff, xm, res, T, t_real, &hc.sgw);
}

void Core::attention_npu(int l, const host::AttnGeom& g, const float* Q, const float* gate, const uint16_t* kv,
                         size_t kv_row_elems, float* og) {
    const AttnBlock& ab = types_[l]->gemm_block.attn_block;
    const size_t T = g.T, hd = g.hd, grp = g.nh / g.kvh, M = grp * T, qw = g.nh * hd, kvw = g.kvh * hd;
    if (M != ab.m || hd != ab.hd)
        throw std::runtime_error("open_qwen36: attn_block was built for " + std::to_string(ab.m) + " rows of head dim " +
                                 std::to_string(ab.hd) + ", this layer has " + std::to_string(M) + " of " + std::to_string(hd));
    const size_t rows = g.pos0 + g.t_real;                  // the window: every cached row and the block's own
    const size_t first = host::attn_first_row(g);           // ... from the first one a sliding window reaches
    kv += first * kv_row_elems;
    xrt::bo& ba = buffer(ab.args[0], 0);
    xrt::bo& bb = buffer(ab.args[1], 0);
    xrt::bo& bc = buffer(ab.args[2], 0);
    if (ba.size() < M * ab.l_max * 2 || bb.size() < ab.l_max * hd * 2 || bc.size() < M * ab.l_max * 4)
        throw std::runtime_error("open_qwen36: the attn_block globals are smaller than the widest window");
    // row r of a product is query head r / T of the group at token r % T
    size_t* pos = BlockScratch::fit(bs_.pos, M);
    for (size_t r = 0; r < M; ++r) pos[r] = g.pos0 + r % T;
    uint16_t* qb = BlockScratch::fit(bs_.qb, M * hd);
    // no q/k norm leaves the scores unbounded, so Q goes in as a bf16 hi/lo pair, as attn.h's decode does
    // (and as Gemma 4's decode takes it at score scale 1, `qsplit`)
    uint16_t* ql = ab.prep == "rope" || ab.qsplit ? BlockScratch::fit(bs_.qlo, M * hd) : nullptr;
    float* acc = BlockScratch::fit(bs_.acc, M * hd);
    std::fill(og, og + T * qw, 0.f);
    // The kv group's queries as the scores' A operand: row hl * T + t is query head hl of the group
    // (every loop over the products' rows below is elementwise, so spread over the host threads)
    auto group_queries = [&](size_t gh) {
#pragma omp parallel for
        for (long long rr = 0; rr < static_cast<long long>(M); ++rr) {
            const size_t hl = static_cast<size_t>(rr) / T, t = static_cast<size_t>(rr) % T;
            const float* src = Q + t * qw + (gh * grp + hl) * hd;
            uint16_t* dst = qb + (hl * T + t) * hd;
            for (size_t j = 0; j < hd; ++j) dst[j] = f32_to_bf16(src[j]);
            if (ql) {
                uint16_t* lo = ql + (hl * T + t) * hd;
                for (size_t j = 0; j < hd; ++j) lo[j] = f32_to_bf16(src[j] - bf16_to_f32(dst[j]));
            }
        }
    };
    // The scores the softmax reads, after the lo half's pass over the same K^T where Q is split
    auto with_lo = [&](size_t L) -> const float* {
        if (!ql) return bc.map<float*>();
        const auto th = std::chrono::steady_clock::now();
        float* sh = BlockScratch::fit(bs_.s_hi, M * L);
        const float* hi = bc.map<float*>();
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(M * L); ++i) sh[i] = hi[i];
        std::memcpy(ba.map<uint16_t*>(), ql, M * hd * 2);
        ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * hd * 2, 0);
        const double r = run(kerns_.at(ab.kernels_s.at(L)), ab.args, l);
        read_back(bc, M * L * 4, 0);
        // summed on the host side: a write into bc's map leaves dirty lines the next read_back flushes over the device's output
        const float* c = bc.map<float*>();
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(M * L); ++i) sh[i] += c[i];
        timing_.part0_ms += r;
        timing_.mid_ms += ms_since(th) - r;
        timing_.part1_ms += ms_since(th) - r;
        return sh;
    };
    // og for the group's real tokens: the merged sum over the denominator, gated when the layer is
    auto group_out = [&](size_t gh, const float* lsum_g) {
#pragma omp parallel for
        for (long long rr = 0; rr < static_cast<long long>(grp * g.t_real); ++rr) {
            const size_t hl = static_cast<size_t>(rr) / g.t_real, t = static_cast<size_t>(rr) % g.t_real;
            const size_t r = hl * T + t, h = gh * grp + hl;
            const float inv = 1.0f / lsum_g[r];
            float* out = og + t * qw + h * hd;
            if (!gate) {
                for (size_t j = 0; j < hd; ++j) out[j] = acc[r * hd + j] * inv;
                continue;
            }
            const float* gt = gate + t * qw + h * hd;
            for (size_t j = 0; j < hd; ++j) out[j] = acc[r * hd + j] * inv / (1.0f + std::exp(-gt[j]));
        }
    };
    // A window that fits the widest stream is one chunk: every group's scores, then every group's
    // values. Per group this is the chunked loop below with one chunk, so the output is the same
    // bit for bit; only the dispatch order differs. It matters where the two products sit on
    // different xclbins (a dense head dim of 128: scores 8 columns wide, values 4), which the
    // per-group order switches between twice a group.
    if (rows - first <= ab.l_max) {
        const size_t L = (rows - first + 255) / 256 * 256;
        float* m_all = BlockScratch::fit(bs_.m, g.kvh * M);
        float* l_all = BlockScratch::fit(bs_.lsum, g.kvh * M);
        uint16_t* p_all = BlockScratch::fit(bs_.p_all, g.kvh * M * L);
        for (size_t gh = 0; gh < g.kvh; ++gh) {
            auto th = std::chrono::steady_clock::now();
            group_queries(gh);
            std::fill(m_all + gh * M, m_all + (gh + 1) * M, -std::numeric_limits<float>::infinity());
            std::fill(l_all + gh * M, l_all + (gh + 1) * M, 0.f);
            std::memcpy(ba.map<uint16_t*>(), qb, M * hd * 2);
            host::tile_rows_as_bt(kv + gh * hd, kv_row_elems, rows - first, L, hd, bb.map<uint16_t*>());
            ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * hd * 2, 0);
            bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, hd * L * 2, 0);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            timing_.part0_ms += run(kerns_.at(ab.kernels_s.at(L)), ab.args, l);
            th = std::chrono::steady_clock::now();
            read_back(bc, M * L * 4, 0);
            timing_.sync_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            const float* s = with_lo(L);
            th = std::chrono::steady_clock::now();
            // acc only takes a rescale from an earlier chunk, and there is none
            host::softmax_chunk(M, L, hd, first, s, pos, m_all + gh * M, l_all + gh * M, acc, p_all + gh * M * L,
                                g.window);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
        }
        for (size_t gh = 0; gh < g.kvh; ++gh) {
            auto th = std::chrono::steady_clock::now();
            std::memcpy(ba.map<uint16_t*>(), p_all + gh * M * L, M * L * 2);
            host::tile_rows_as_b(kv + kvw + gh * hd, kv_row_elems, rows - first, L, hd, bb.map<uint16_t*>());
            ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * L * 2, 0);
            bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, L * hd * 2, 0);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            timing_.part0_ms += run(kerns_.at(ab.kernels_pv.at(L)), ab.args, l);
            th = std::chrono::steady_clock::now();
            read_back(bc, M * hd * 4, 0);
            timing_.sync_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            th = std::chrono::steady_clock::now();
            const float* c = bc.map<float*>();
#pragma omp parallel for
            for (long long i = 0; i < static_cast<long long>(M * hd); ++i) {
                acc[i] = 0.f;
                acc[i] += c[i];
            }
            group_out(gh, l_all + gh * M);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
        }
        return;
    }
    float* m = BlockScratch::fit(bs_.m, M);
    float* lsum = BlockScratch::fit(bs_.lsum, M);
    for (size_t gh = 0; gh < g.kvh; ++gh) {
        auto th = std::chrono::steady_clock::now();
        group_queries(gh);
        std::fill(m, m + M, -std::numeric_limits<float>::infinity());
        std::fill(lsum, lsum + M, 0.f);
        std::fill(acc, acc + M * hd, 0.f);
        timing_.mid_ms += ms_since(th);
        timing_.part1_ms += ms_since(th);
        // the window in chunks of the widest stream, the softmax merged across them
        for (size_t c0 = first; c0 < rows; c0 += ab.l_max) {
            const size_t lreal = std::min(ab.l_max, rows - c0);
            const size_t L = (lreal + 255) / 256 * 256;
            th = std::chrono::steady_clock::now();
            std::memcpy(ba.map<uint16_t*>(), qb, M * hd * 2);
            host::tile_rows_as_bt(kv + (c0 - first) * kv_row_elems + gh * hd, kv_row_elems, lreal, L, hd, bb.map<uint16_t*>());
            ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * hd * 2, 0);
            bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, hd * L * 2, 0);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            timing_.part0_ms += run(kerns_.at(ab.kernels_s.at(L)), ab.args, l);
            th = std::chrono::steady_clock::now();
            read_back(bc, M * L * 4, 0);   // the whole M x L score matrix
            timing_.sync_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            const float* s = with_lo(L);
            th = std::chrono::steady_clock::now();
            host::softmax_chunk(M, L, hd, c0, s, pos, m, lsum, acc, ba.map<uint16_t*>(), g.window);
            host::tile_rows_as_b(kv + (c0 - first) * kv_row_elems + kvw + gh * hd, kv_row_elems, lreal, L, hd, bb.map<uint16_t*>());
            ba.sync(XCL_BO_SYNC_BO_TO_DEVICE, M * L * 2, 0);
            bb.sync(XCL_BO_SYNC_BO_TO_DEVICE, L * hd * 2, 0);
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            timing_.part0_ms += run(kerns_.at(ab.kernels_pv.at(L)), ab.args, l);
            th = std::chrono::steady_clock::now();
            read_back(bc, M * hd * 4, 0);
            timing_.sync_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
            th = std::chrono::steady_clock::now();
            const float* c = bc.map<float*>();
#pragma omp parallel for
            for (long long i = 0; i < static_cast<long long>(M * hd); ++i) acc[i] += c[i];
            timing_.mid_ms += ms_since(th);
            timing_.part1_ms += ms_since(th);
        }
        th = std::chrono::steady_clock::now();
        group_out(gh, lsum);
        timing_.mid_ms += ms_since(th);
        timing_.part1_ms += ms_since(th);
    }
}

const std::string* Core::fa256_tier(int l, size_t rows) {
    const GemmBlockProgram& gb = types_[l]->gemm_block;
    const AttnFa& fa = gb.attn_fa;
    if (!fa256_on_ || gb.kind != "full" || !fa.present() || fa.hd != gb.hd || gb.t != 256) return nullptr;
    const auto it = fa.kernels.lower_bound((rows + 255) / 256 * 256);
    // the stream reads every row of its window, masked or not
    if (it == fa.kernels.end() || it->first * types_[l]->state_row > state_[l].size()) return nullptr;
    return &it->second;
}

void Core::attention_fa256(int l, const host::AttnGeom& g, const float* Q, const float* gate, float* og) {
    const AttnFa& fa = types_[l]->gemm_block.attn_fa;
    const size_t T = g.T, hd = g.hd, nh = g.nh, qw = nh * hd;
    const std::string* kname = fa256_tier(l, g.pos0 + g.t_real);
    if (!kname || T != 256 || g.window || hd != fa.hd)
        throw std::runtime_error("open_qwen36: attn_fa256 has no stream for a window of " + std::to_string(g.pos0 + g.t_real) +
                                 " rows at head dim " + std::to_string(hd));
    xrt::bo& qb = globals_.at("fa_q");
    xrt::bo& ob = globals_.at("fa_o");
    auto t0 = std::chrono::steady_clock::now();
    // Per head: 64 record rows (p0 at the first int32), then the block's rows in log2 units.
    // Q may alias og: this loop reads every query before the output is written.
    uint16_t* qa = qb.map<uint16_t*>();
    const float ls = 1.4426950408889634f;
#pragma omp parallel for
    for (long long ht = 0; ht < static_cast<long long>(nh * T); ++ht) {
        const size_t h = static_cast<size_t>(ht) / T, t = static_cast<size_t>(ht) % T;
        uint16_t* dst = qa + h * fa.q_head + (64 + t) * hd;
        const float* src = Q + t * qw + h * hd;
        for (size_t j = 0; j < hd; ++j) dst[j] = f32_to_bf16(src[j] * ls);
    }
    const int32_t rec = static_cast<int32_t>(g.pos0);
    for (size_t h = 0; h < nh; ++h) std::memcpy(qa + h * fa.q_head, &rec, 4);
    qb.sync(XCL_BO_SYNC_BO_TO_DEVICE, nh * fa.q_head * 2, 0);
    timing_.qpack_ms += ms_since(t0);
    timing_.mid_ms += ms_since(t0);
    timing_.part1_ms += ms_since(t0);
    timing_.part0_ms += run(kerns_.at(*kname), {"fa_q", "state", "fa_o"}, l);
    auto th = std::chrono::steady_clock::now();
    read_back(ob, T * qw * 4, 0);
    timing_.sync_ms += ms_since(th);
    timing_.part1_ms += ms_since(th);
    th = std::chrono::steady_clock::now();
    const float* o = ob.map<const float*>();
    std::fill(og + g.t_real * qw, og + T * qw, 0.f);
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(g.t_real); ++tt) {
        const size_t base = static_cast<size_t>(tt) * qw;
        if (!gate) {
            std::memcpy(og + base, o + base, qw * 4);
            continue;
        }
        for (size_t j = 0; j < qw; ++j) og[base + j] = o[base + j] / (1.0f + std::exp(-gate[base + j]));
    }
    timing_.mid_ms += ms_since(th);
    timing_.part1_ms += ms_since(th);
}

void Core::block_layer_full(int l, float* xres, size_t T, size_t t_real, size_t pos0, size_t row0, bool first) {
    const double mid0 = timing_.mid_ms;   // whatever this layer adds to mid is the attention half
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = w_->hidden, qw = gb.qw, kvw = gb.kvw, nf = 2 * qw + 2 * kvw;
    const size_t E = w_->moe.experts, topk = w_->moe.topk;
    float* res = moe_.res.data() + row0 * hid;
    float* xm = moe_.xm.data() + row0 * hid;

    auto tn = std::chrono::steady_clock::now();
    float* xn = BlockScratch::fit(bs_.xn, T * hid);
    host::rmsnorm_rows(xres, T, hid, hc.ln.data(), gb.eps, xn);
    timing_.part1_ms += ms_since(tn);
    timing_.prenorm_ms += ms_since(tn);
    const float* yf = gemm_run(gb.program[0], xn, T, hid, nf, l);
    float* q = BlockScratch::fit(bs_.part[0], T * qw);
    float* k = BlockScratch::fit(bs_.part[1], T * kvw);
    float* v = BlockScratch::fit(bs_.part[2], T * kvw);
    float* gate = BlockScratch::fit(bs_.part[3], T * qw);
    {
        auto tt = std::chrono::steady_clock::now();
        const host::TransposePart parts[4] = {{q, 0, qw},
                                              {k, qw, kvw},
                                              {v, qw + kvw, kvw},
                                              {gate, qw + 2 * kvw, qw}};
        if (gb.y_tn) host::split_rows(yf, T, nf, parts, 4);
        else host::transpose_parts(yf, T, parts, 4);
        timing_.part1_ms += ms_since(tt);
        timing_.gemm_tr_ms += ms_since(tt);
    }
    // the KV rows: [0, pos0) read, [pos0, pos0 + t_real) written by the host attention.
    // The read is only needed for the layer's FIRST block -- the blocks after it want the
    // rows the blocks before them just wrote into this same host map, and pulling the
    // whole window back per block is a cost that grows with the square of the prompt.
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row;
    const bool fa256 = fa256_tier(l, pos0 + t_real) != nullptr;
    auto ts = std::chrono::steady_clock::now();
    if (first && pos0 > 0 && !fa256) read_back(st, pos0 * row, 0);
    timing_.state_ms += ms_since(ts);
    host::AttnGeom g;
    g.T = T; g.t_real = t_real; g.nh = gb.nh; g.kvh = gb.kvh; g.hd = gb.hd; g.rot = gb.rot;
    g.pos0 = pos0; g.eps = gb.eps; g.rope_il = w_->rope_interleaved;
    g.kv_pair = w_->attn_kv_pair;
    block_mrope(pos0, g);
    float* og = BlockScratch::fit(bs_.og, T * qw);
    auto t0 = std::chrono::steady_clock::now();
    if (fa256 || (attn_block_on_ && gb.attn_block.present())) {
        float* Q = BlockScratch::fit(bs_.qrope, T * qw);
        host::attention_prep(g, q, k, v, hc.qn.data(), hc.kn.data(), w_->rope_inv_freq.data(),
                             st.map<uint16_t*>(), row / 2, Q);
        timing_.part1_ms += ms_since(t0);
        timing_.mid_ms += ms_since(t0);
        if (fa256) {
            ts = std::chrono::steady_clock::now();
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, pos0 * row);
            timing_.state_ms += ms_since(ts);
            attention_fa256(l, g, Q, gate, og);
        } else {
            attention_npu(l, g, Q, gate, st.map<uint16_t*>(), row / 2, og);
        }
    } else {
        host::attention_block(g, q, k, v, gate, hc.qn.data(), hc.kn.data(), w_->rope_inv_freq.data(),
                              st.map<uint16_t*>(), row / 2, og);
        timing_.part1_ms += ms_since(t0);
        timing_.mid_ms += ms_since(t0);
    }
    ts = std::chrono::steady_clock::now();
    st.sync(XCL_BO_SYNC_BO_TO_DEVICE, t_real * row, pos0 * row);
    timing_.state_ms += ms_since(ts);
    timing_.attn_ms += timing_.mid_ms - mid0;
    gemm(gb.program[1], og, T, qw, hid, l, gout_);
    const std::vector<float>& out = gout_;

    auto t1 = std::chrono::steady_clock::now();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i) res[i] = xres[i] + out[i];
    host::rmsnorm_rows(res, T, hid, hc.postln.data(), gb.eps, xm);
    if (gb.has_dense_ffn()) {
        timing_.part1_ms += ms_since(t1);
        timing_.tail_ms += ms_since(t1);
        ffn_block(l, gb.ffn_program, gb.ff, xm, res, T, t_real, nullptr);
        std::memcpy(xres, res, T * hid * 4);         // the layer's output; block_layer_moe has nothing to add
        return;
    }
    host::router_block(t_real, hid, E, topk, xm, hc.router.data(), moe_.probs.data() + row0 * E,
                       moe_.idx.data() + row0 * topk, moe_.w.data() + row0 * topk);
    timing_.part1_ms += ms_since(t1);
    timing_.tail_ms += ms_since(t1);
    ffn_block(l, gb.shared_program, gb.shared_ff, xm, res, T, t_real, &hc.sgw);
}

void Core::gemm_phase(int l, const Step& s, size_t B, size_t T, size_t K, size_t N,
                      const std::function<const float*(size_t)>& prep,
                      const std::function<void(size_t, const float*)>& post, int slot, bool raw,
                      const std::function<void()>& before_last_post, const std::vector<std::string>* y_dev) {
    StepTiming::GemmStageMs dummy;
    StepTiming::GemmStageMs& gs = slot >= 0 && slot < 6 ? timing_.gemm_stage[slot] : dummy;
    const bool bfp = s.fmt == "bfp16";
    const Bfp16Tiling bt;
    if (bfp && (T % (bt.m * bt.rows) || K % bt.k))
        throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": T=" + std::to_string(T) + " K=" + std::to_string(K) +
                                 " do not tile for the bfp16 GEMM");
    const size_t rows = s.split ? 2 * N : (bfp ? s.n_pad : N);
    const bool split3 = s.a_from == "split3";
    const GemmBlockProgram& gbp = types_[l]->gemm_block;
    const size_t x_bytes = bfp ? T * (split3 ? 3 * K : K) / 8 * BFP16_BLOCK_BYTES : gbp.x_bfp ? K * T * 9 / 8 : K * T * 2;
    Step twin = s;
    twin.args[1] += "#1";
    twin.args[2] += "#1";
    const Step* step[2] = {&s, &twin};
    std::vector<Step> blk;
    if (y_dev) {
        blk.assign(B, s);
        for (size_t b = 0; b < B; ++b) {
            blk[b] = *step[b & 1];
            blk[b].args[2] = y_dev->at(b);
        }
    }
    auto step_of = [&](size_t b) -> const Step& { return y_dev ? blk[b] : *step[b & 1]; };
    for (const Step* p : step) {
        xrt::bo& xb = buffer(p->args[1], 0);
        xrt::bo& yb = buffer(p->args[2], 0);
        if (xb.size() < x_bytes || yb.size() < rows * T * 4)
            throw std::runtime_error("open_qwen36: gemm " + s.kernel + ": the x / y globals " + p->args[1] + " / " +
                                     p->args[2] + " are smaller than [" + std::to_string(K) + "] x " +
                                     std::to_string(T) + " -> [" + std::to_string(rows) + "]");
    }
    Kern& k = kerns_.at(s.kernel);
    auto stage_in = [&](size_t b) {
        xrt::bo& xb = buffer(step_of(b).args[1], 0);
        auto tp = std::chrono::steady_clock::now();
        const float* x = prep(b);
        gs.prep += ms_since(tp);
        auto t0 = std::chrono::steady_clock::now();
        if (split3) host::bfp16_pack_a_split3(x, T, K, bt, xb.map<uint8_t*>());
        else if (bfp) host::bfp16_pack_a(x, T, K, bt, xb.map<uint8_t*>());
        else if (had_block_) {
            // OPEN-HADAMARD / OPEN-GEMM-T2: gemm_run's rotated tiling
            const float* sg = K == had_og_.size() ? had_og_.data() : nullptr;
            if (gbp.x_bfp) host::hadamard_tile_x_bfp(x, T, K, had_block_, sg, xb.map<uint8_t*>());
            else host::hadamard_tile_x(x, T, K, had_block_, sg, xb.map<uint16_t*>(), gbp.x_tile_k);
        } else host::tile_x(x, T, K, xb.map<uint16_t*>(), gbp.x_tile_k);
        timing_.part1_ms += ms_since(t0);
        timing_.gemm_tile_ms += ms_since(t0);
        gs.pack += ms_since(t0);
        auto ts = std::chrono::steady_clock::now();
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, x_bytes, 0);
        timing_.sync_ms += ms_since(ts);
        timing_.part1_ms += ms_since(ts);
        gs.sync += ms_since(ts);
    };
    auto launch = [&](size_t b) {
        Inflight f = start_run(k, step_of(b).args, l);
        timing_.part0_ms += f.submit_ms;
        return f;
    };
    // One run outstanding: a second run of a kernel queued behind the first gave different bits run to run.
    stage_in(0);
    Inflight cur = launch(0);
    for (size_t b = 0; b < B; ++b) {
        if (b + 1 < B) stage_in(b + 1);
        const double submit = cur.submit_ms;
        // blocked, not elapsed: only the time the host sat waiting adds to the prefill
        const auto [elapsed, blocked] = wait_run(cur);
        timing_.part0_ms += blocked;
        gs.wait += blocked;
        if (dispatch_log_) dispatch_stats_[k.name].add(submit + elapsed);
        xrt::bo& yb = buffer(step_of(b).args[2], 0);
        if (y_dev) {
            if (b + 1 < B) cur = launch(b + 1);
            else if (before_last_post) before_last_post();
            continue;
        }
        auto ts = std::chrono::steady_clock::now();
        read_back(yb, rows * T * 4, 0);
        timing_.sync_ms += ms_since(ts);
        timing_.part1_ms += ms_since(ts);
        gs.sync += ms_since(ts);
        if (b + 1 < B) cur = launch(b + 1);
        // the phase's last GEMM is done: the NPU is free for another context while the host finishes
        else if (before_last_post) before_last_post();
        const float* y = yb.map<const float*>();
        bool rows_out = gbp.y_tn;   // OPEN-GEMM-T2: the GEMM wrote [T, N] token rows
        if (bfp && !raw) {
            // the c-tiled [T, n_pad] result back to the [N, T] the stages after the GEMM read
            ts = std::chrono::steady_clock::now();
            std::vector<float>& un = split_y_[step[b & 1]->args[2]];
            if (un.size() < N * T) un.resize(N * T);
            rows_out = N % bt.n == 0;
            if (rows_out) host::bfp16_untile_rows(y, T, s.n_pad, bt, N, un.data());
            else host::bfp16_untile_c(y, T, s.n_pad, bt, N, un.data());
            timing_.part1_ms += ms_since(ts);
            timing_.gemm_tr_ms += ms_since(ts);
            gs.untile += ms_since(ts);
            y = un.data();
        }
        if (s.split) {
            // gemm_run's fold, into host memory and never back into the mapped y
            ts = std::chrono::steady_clock::now();
            std::vector<float>& sum = split_y_[step[b & 1]->args[2]];
            if (sum.size() < N * T) sum.resize(N * T);
            const float* lo = y + N * T;
            float* o = sum.data();
#pragma omp parallel for
            for (long long i = 0; i < static_cast<long long>(N * T); ++i) o[i] = y[i] + lo[i];
            timing_.part1_ms += ms_since(ts);
            timing_.gemm_tr_ms += ms_since(ts);
            y = o;
        }
        y_rows_ = rows_out;
        auto tq = std::chrono::steady_clock::now();
        post(b, y);
        gs.post += ms_since(tq);
        y_rows_ = false;
    }
}

void Core::glu_phase(int l, const Step& gu, const Step& dn, size_t B, size_t T, size_t hid,
                     const std::function<const float*(size_t)>& prep,
                     const std::function<void(size_t, const float*)>& post) {
    StepTiming::GemmStageMs& gs = timing_.gemm_stage[2];
    StepTiming::GemmStageMs& ds = timing_.gemm_stage[3];
    const Bfp16Tiling bt;
    const size_t ff = gu.n_pad / 2, x_bytes = T * hid / 8 * BFP16_BLOCK_BYTES, y_bytes = dn.n_pad * T * 4;
    if (T % (bt.m * bt.rows) || hid % bt.k || hid % bt.n)
        throw std::runtime_error("open_qwen36: glu " + gu.kernel + ": T=" + std::to_string(T) + " hidden=" +
                                 std::to_string(hid) + " do not tile");
    Step gtw = gu, dtw = dn;
    gtw.args[1] += "#1";
    dtw.args[2] += "#1";
    const Step* g_step[2] = {&gu, &gtw};
    const Step* d_step[2] = {&dn, &dtw};
    for (int i = 0; i < 2; ++i)
        if (buffer(g_step[i]->args[1], 0).size() < x_bytes || buffer(gu.args[2], 0).size() < bfp16_h_bytes(T, ff, bt) ||
            buffer(d_step[i]->args[2], 0).size() < y_bytes)
            throw std::runtime_error("open_qwen36: glu " + gu.kernel + ": the x / H / y globals are short of T " +
                                     std::to_string(T) + ", ff " + std::to_string(ff));
    Kern& kg = kerns_.at(gu.kernel);
    Kern& kd = kerns_.at(dn.kernel);
    auto stage_in = [&](size_t b) {
        xrt::bo& xb = buffer(g_step[b & 1]->args[1], 0);
        auto tp = std::chrono::steady_clock::now();
        const float* x = prep(b);
        gs.prep += ms_since(tp);
        auto t0 = std::chrono::steady_clock::now();
        host::bfp16_pack_a(x, T, hid, bt, xb.map<uint8_t*>());
        timing_.part1_ms += ms_since(t0);
        timing_.gemm_tile_ms += ms_since(t0);
        gs.pack += ms_since(t0);
        auto ts = std::chrono::steady_clock::now();
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, x_bytes, 0);
        timing_.sync_ms += ms_since(ts);
        timing_.part1_ms += ms_since(ts);
        gs.sync += ms_since(ts);
    };
    auto finish = [&](Inflight& f, StepTiming::GemmStageMs& st) {
        const double submit = f.submit_ms;
        const std::string& name = f.k->name;      // wait_run clears f.k
        const auto [elapsed, blocked] = wait_run(f);
        timing_.part0_ms += blocked;
        st.wait += blocked;
        if (dispatch_log_) dispatch_stats_[name].add(submit + elapsed);
    };
    auto post_of = [&](size_t b) {
        auto tq = std::chrono::steady_clock::now();
        post(b, buffer(d_step[b & 1]->args[2], 0).map<const float*>());
        ds.post += ms_since(tq);
    };
    // the host packs block b + 1 under gate|up(b) and runs block b - 1's post under down(b)
    stage_in(0);
    Inflight cur = start_run(kg, g_step[0]->args, l);
    timing_.part0_ms += cur.submit_ms;
    for (size_t b = 0; b < B; ++b) {
        if (b + 1 < B) stage_in(b + 1);
        finish(cur, gs);
        Inflight d = start_run(kd, d_step[b & 1]->args, l);
        timing_.part0_ms += d.submit_ms;
        if (b > 0) post_of(b - 1);
        finish(d, ds);
        auto ts = std::chrono::steady_clock::now();
        read_back(buffer(d_step[b & 1]->args[2], 0), y_bytes, 0);
        timing_.sync_ms += ms_since(ts);
        timing_.part1_ms += ms_since(ts);
        ds.sync += ms_since(ts);
        if (b + 1 < B) {
            cur = start_run(kg, g_step[(b + 1) & 1]->args, l);
            timing_.part0_ms += cur.submit_ms;
        }
    }
    post_of(B - 1);
}

void Core::staged_tail(int l, size_t b, size_t T, size_t N, const float* y, float* xres) {
    const GemmBlockProgram& gb = types_[l]->gemm_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = man_.hidden, E = man_.moe.experts, topk = man_.moe.topk;
    const size_t row0 = b * T, t_real = std::min(T, N - row0);
    const bool in_place = man_.family == "qwen35" && gb.has_dense_ffn();
    float* res = in_place ? xres : moe_.res.data() + row0 * hid;
    auto tt = std::chrono::steady_clock::now();
    const float* out = y;
    if (!y_rows_) {
        float* tr = BlockScratch::fit(gout_, T * hid);
        host::transpose(y, hid, T, tr);
        out = tr;
    }
    timing_.part1_ms += ms_since(tt);
    timing_.gemm_tr_ms += ms_since(tt);
    auto t1 = std::chrono::steady_clock::now();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(T * hid); ++i) res[i] = xres[i] + out[i];
    if (!in_place) {
        float* xm = moe_.xm.data() + row0 * hid;
        host::rmsnorm_rows(res, T, hid, hc.postln.data(), gb.eps, xm);
        if (!gb.has_dense_ffn())
            host::router_block(t_real, hid, E, topk, xm, hc.router.data(), moe_.probs.data() + row0 * E,
                               moe_.idx.data() + row0 * topk, moe_.w.data() + row0 * topk);
    }
    timing_.part1_ms += ms_since(t1);
    timing_.tail_ms += ms_since(t1);
}

void Core::ffn_staged(int l, const std::vector<Step>& prog, size_t ff, float* xres, size_t B, size_t T, size_t N,
                      const std::vector<float>* gate_w) {
    const size_t hid = man_.hidden;
    const bool in_place = !gate_w && man_.family == "qwen35";
    // The two projections of a dense Qwen3.5 FFN share their GEMM context.
    // Interleave them in windows so only the current window's gated up rows
    // stay live, while both phases still pipeline blocks within that context.
    const bool windowed = in_place &&
        w_->kernels.at(prog[0].kernel).context == w_->kernels.at(prog[1].kernel).context;
    constexpr size_t ffn_window_blocks = 16;
    const size_t window = windowed ? std::min(B, ffn_window_blocks) : B;
    float* h_window = BlockScratch::fit(ss_.h, window * T * ff);
    float* xn = in_place ? BlockScratch::fit(bs_.d_xm, T * hid) : nullptr;
    for (size_t base = 0; base < B; base += window) {
        const size_t blocks = std::min(window, B - base);
        gemm_phase(l, prog[0], blocks, T, hid, 2 * ff,
                   [&](size_t b) -> const float* {
                       const size_t offset = (base + b) * T * hid;
                       if (!in_place) return moe_.xm.data() + offset;
                       // tile_x consumes this block's norm before the next prep reuses it.
                       const auto tn = std::chrono::steady_clock::now();
                       host::rmsnorm_rows(xres + offset, T, hid, hc_[l].postln.data(), types_[l]->gemm_block.eps, xn);
                       timing_.part1_ms += ms_since(tn);
                       timing_.tail_ms += ms_since(tn);
                       return xn;
                   },
                   [&](size_t b, const float* y) {
                       auto tt = std::chrono::steady_clock::now();
                       const float* ug = y;
                       if (!y_rows_) {
                           float* tr = BlockScratch::fit(sg_ug_, T * 2 * ff);
                           host::transpose(y, 2 * ff, T, tr);
                           ug = tr;
                       }
                       timing_.part1_ms += ms_since(tt);
                       timing_.gemm_tr_ms += ms_since(tt);
                       auto t0 = std::chrono::steady_clock::now();
                       float* h = h_window + b * T * ff;
#pragma omp parallel for
                       for (long long tk = 0; tk < static_cast<long long>(T); ++tk) {
                           const float* u = ug + static_cast<size_t>(tk) * 2 * ff;
                           const float* g = u + ff;
                           float* ho = h + static_cast<size_t>(tk) * ff;
                           for (size_t j = 0; j < ff; ++j) ho[j] = g[j] / (1.f + std::exp(-g[j])) * u[j];
                       }
                       timing_.shared_ms += ms_since(t0);
                   });
        gemm_phase(l, prog[1], blocks, T, ff, hid,
                   [&](size_t b) -> const float* { return h_window + b * T * ff; },
                   [&](size_t b, const float* yd) {
                       const size_t row0 = (base + b) * T, t_real = std::min(T, N - row0);
                       float* res = (in_place ? xres : moe_.res.data()) + row0 * hid;
                       auto tt = std::chrono::steady_clock::now();
                       const float* y = yd;
                       if (!y_rows_) {
                           float* tr = BlockScratch::fit(sg_y_, T * hid);
                           host::transpose(yd, hid, T, tr);
                           y = tr;
                       }
                       timing_.part1_ms += ms_since(tt);
                       timing_.gemm_tr_ms += ms_since(tt);
                       auto t1 = std::chrono::steady_clock::now();
                       if (!gate_w) {
                           // a dense FFN: every row, padding included, then the layer's output
#pragma omp parallel for
                           for (long long i = 0; i < static_cast<long long>(T * hid); ++i) res[i] += y[static_cast<size_t>(i)];
                           if (!in_place) std::memcpy(xres + row0 * hid, res, T * hid * 4);
                           timing_.shared_ms += ms_since(t1);
                           return;
                       }
                       const std::vector<float>& sgw = *gate_w;
                       const float* xm = moe_.xm.data() + row0 * hid;
#pragma omp parallel for
                       for (long long tk = 0; tk < static_cast<long long>(t_real); ++tk) {
                           const size_t t = static_cast<size_t>(tk);
                           const float* x = xm + t * hid;
                           double d = 0;
                           for (size_t i = 0; i < hid; ++i) d += static_cast<double>(bf16_to_f32(f32_to_bf16(x[i]))) * sgw[i];
                           const float gate = 1.f / (1.f + std::exp(-static_cast<float>(d)));
                           const float* yr = y + t * hid;
                           float* r = res + t * hid;
                           for (size_t i = 0; i < hid; ++i) r[i] += gate * yr[i];
                       }
                       timing_.shared_ms += ms_since(t1);
                   });
    }
}

static size_t dense_prefill_stage_blocks(size_t blocks, bool fresh_dense_qwen35) {
    constexpr size_t stage_blocks = 64;
    return fresh_dense_qwen35 ? std::min(blocks, stage_blocks) : blocks;
}

void Core::layer_linear_staged(int l, float* xres, size_t B, size_t T, size_t N) {
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = man_.hidden, nch = gb.qkv_dim, vw = gb.vw;
    // gemm_phase prepares b+1 before consuming b, and cannot prepare b+2
    // until b's DeltaNet update has read its normalized input.
    float* xn_ring = BlockScratch::fit(ss_.xn, std::min<size_t>(2, B) * T * hid);
    const size_t window = dense_prefill_stage_blocks(
        B, pos_ == 0 && gguf_ && man_.family == "qwen35" && gb.has_dense_ffn());
    float* og = BlockScratch::fit(ss_.og, window * T * vw);
    // the conv rows and S, off the device once for the layer and back once after its last block
    xrt::bo& st = state_[l];
    auto ts = std::chrono::steady_clock::now();
    read_back(st, lt.state_bytes, 0);
    timing_.state_ms += ms_since(ts);
    uint8_t* sp = st.map<uint8_t*>();
    host::DeltaGeom g;
    g.T = T; g.hid = hid;
    g.key_heads = gb.key_heads; g.value_heads = gb.value_heads; g.head_dim = gb.head_dim; g.taps = gb.conv_kernel;
    g.key_head_tiled = gb.key_head_tiled;
    g.lanes = hc.lanes; g.s_rows = gb.s_rows; g.eps = gb.eps; g.conv_f32 = gb.conv_f32;
    const size_t nab = 2 * gb.ab_lanes * gb.ab_planes;   // OPEN-GEMM-T2-AB rows after qkv | z
    g.ab_ld = nch + vw + nab; g.ab_planes = gb.ab_planes; g.ab_lanes = gb.ab_lanes;
    for (size_t base = 0; base < B; base += window) {
        const size_t count = std::min(window, B - base);
        // DeltaNet still goes block by block in order: S and the conv rows chain through it
        gemm_phase(l, gb.program[0], count, T, hid, nch + vw + nab,
                   [&](size_t slot) -> const float* {
                       const size_t b = base + slot;
                       auto tn = std::chrono::steady_clock::now();
                       float* xn = xn_ring + (slot & 1) * T * hid;
                       host::rmsnorm_rows(xres + b * T * hid, T, hid, hc.ln.data(), gb.eps, xn);
                       timing_.part1_ms += ms_since(tn);
                       timing_.prenorm_ms += ms_since(tn);
                       return xn;
                   },
                   [&](size_t slot, const float* yq) {
                       const size_t b = base + slot;
                       float* qkv = BlockScratch::fit(bs_.part[0], T * nch);
                       float* z = BlockScratch::fit(bs_.part[1], T * vw);
                       auto tt = std::chrono::steady_clock::now();
                       const host::TransposePart parts[2] = {{qkv, 0, nch}, {z, nch, vw}};
                       if (nab && !y_rows_) throw std::runtime_error("open_qwen36: alpha / beta GEMM rows need token-major y");
                       if (y_rows_) host::split_rows(yq, T, nch + vw + nab, parts, 2);
                       else host::transpose_parts(yq, T, parts, 2);
                       timing_.part1_ms += ms_since(tt);
                       timing_.gemm_tr_ms += ms_since(tt);
                       g.t_real = std::min(T, N - b * T);
                       g.ab = nab ? yq + nch + vw : nullptr;
                       auto t0 = std::chrono::steady_clock::now();
                       double phase[2] = {0, 0};
                       host::deltanet_block(g, qkv, z, xn_ring + (slot & 1) * T * hid, hc.convw.data(), hc.Wa.data(), hc.Wb.data(),
                                            hc.A.data(), hc.dtb.data(), hc.nw.data(), reinterpret_cast<uint16_t*>(sp),
                                            reinterpret_cast<float*>(sp + gb.state_s_off), og + slot * T * vw, phase);
                       timing_.dn_conv_ms += phase[0];
                       timing_.dn_rule_ms += phase[1];
                       timing_.part1_ms += ms_since(t0);
                       timing_.mid_ms += ms_since(t0);
                   });
        if (base + count == B) {
            ts = std::chrono::steady_clock::now();
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, lt.state_bytes, 0);
            timing_.state_ms += ms_since(ts);
        }
        // out (a q8 out projection is a split step, and gemm_phase adds its halves)
        gemm_phase(l, gb.program[1], count, T, vw, hid,
                   [&](size_t slot) -> const float* { return og + slot * T * vw; },
                   [&](size_t slot, const float* y) {
                       const size_t b = base + slot;
                       staged_tail(l, b, T, N, y, xres + b * T * hid);
                   });
    }
    if (gb.has_dense_ffn()) ffn_staged(l, gb.ffn_program, gb.ff, xres, B, T, N, nullptr);
    else ffn_staged(l, gb.shared_program, gb.shared_ff, xres, B, T, N, &hc.sgw);
}

void Core::layer_full_staged(int l, float* xres, size_t B, size_t T, size_t N, size_t pos0) {
    const double mid0 = timing_.mid_ms;   // whatever this layer adds to mid is the attention half
    const LayerType& lt = *types_[l];
    const GemmBlockProgram& gb = lt.gemm_block;
    const HostConsts& hc = hc_[l];
    const size_t hid = man_.hidden, qw = gb.qw, kvw = gb.kvw, nf = 2 * qw + 2 * kvw;
    // the last block's window decides: every earlier block's is narrower
    const bool fa256 = fa256_tier(l, pos0 + N) != nullptr;
    const bool npu_attn = fa256 || (attn_block_on_ && gb.attn_block.present());
    const size_t window = dense_prefill_stage_blocks(
        B, pos0 == 0 && gguf_ && man_.family == "qwen35" && gb.has_dense_ffn());
    float* gate_all = BlockScratch::fit(ss_.gate, window * T * qw);
    float* og_all = BlockScratch::fit(ss_.og, window * T * qw);
    // The flash path packs a block's entire Q into its input BO before it
    // reads back the result. Keep the prepared queries in the output buffer.
    float* q_all = fa256 ? og_all : npu_attn ? BlockScratch::fit(ss_.q, window * T * qw) : nullptr;
    // the KV rows: [0, pos0) cached on the device, [pos0, pos0 + N) written here on the host
    xrt::bo& st = state_[l];
    const size_t row = lt.state_row;
    auto ts = std::chrono::steady_clock::now();
    if (pos0 > 0 && !fa256) read_back(st, pos0 * row, 0);
    timing_.state_ms += ms_since(ts);
    auto geom = [&](size_t b) {
        host::AttnGeom g;
        g.T = T; g.t_real = std::min(T, N - b * T); g.nh = gb.nh; g.kvh = gb.kvh; g.hd = gb.hd; g.rot = gb.rot;
        g.pos0 = pos0 + b * T; g.eps = gb.eps; g.rope_il = w_->rope_interleaved;
        block_mrope(g.pos0, g);
        return g;
    };
    for (size_t base = 0; base < B; base += window) {
        const size_t count = std::min(window, B - base);
        // Each block reads only its causal prefix. Earlier windows leave their rows in the state BO.
        gemm_phase(l, gb.program[0], count, T, hid, nf,
                   [&](size_t slot) -> const float* {
                       const size_t b = base + slot;
                       auto tn = std::chrono::steady_clock::now();
                       float* xn = BlockScratch::fit(bs_.xn, T * hid);   // tiled before the next prep runs
                       host::rmsnorm_rows(xres + b * T * hid, T, hid, hc.ln.data(), gb.eps, xn);
                       timing_.part1_ms += ms_since(tn);
                       timing_.prenorm_ms += ms_since(tn);
                       return xn;
                   },
                   [&](size_t slot, const float* yf) {
                       const size_t b = base + slot;
                       float* q = BlockScratch::fit(bs_.part[0], T * qw);
                       float* k = BlockScratch::fit(bs_.part[1], T * kvw);
                       float* v = BlockScratch::fit(bs_.part[2], T * kvw);
                       float* gate = gate_all + slot * T * qw;
                       auto tt = std::chrono::steady_clock::now();
                       const host::TransposePart parts[4] = {
                           {q, 0, qw}, {k, qw, kvw}, {v, qw + kvw, kvw}, {gate, qw + 2 * kvw, qw}};
                       if (y_rows_) host::split_rows(yf, T, nf, parts, 4);
                       else host::transpose_parts(yf, T, parts, 4);
                       timing_.part1_ms += ms_since(tt);
                       timing_.gemm_tr_ms += ms_since(tt);
                       const host::AttnGeom g = geom(b);
                       auto t0 = std::chrono::steady_clock::now();
                       if (npu_attn)
                           host::attention_prep(g, q, k, v, hc.qn.data(), hc.kn.data(), man_.rope_inv_freq.data(),
                                                st.map<uint16_t*>(), row / 2, q_all + slot * T * qw);
                       else
                           host::attention_block(g, q, k, v, gate, hc.qn.data(), hc.kn.data(), man_.rope_inv_freq.data(),
                                                 st.map<uint16_t*>(), row / 2, og_all + slot * T * qw);
                       timing_.part1_ms += ms_since(t0);
                       timing_.mid_ms += ms_since(t0);
                   });
        // attn_fa256 reads the block's rows from the device, so they go first
        if (fa256) {
            ts = std::chrono::steady_clock::now();
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, std::min(count * T, N - base * T) * row, (pos0 + base * T) * row);
            timing_.state_ms += ms_since(ts);
        }
        // Run the window's attention in one context visit before its output projection.
        for (size_t slot = 0; npu_attn && slot < count; ++slot) {
            const size_t b = base + slot;
            if (fa256)
                attention_fa256(l, geom(b), q_all + slot * T * qw, gate_all + slot * T * qw, og_all + slot * T * qw);
            else
                attention_npu(l, geom(b), q_all + slot * T * qw, gate_all + slot * T * qw, st.map<uint16_t*>(), row / 2,
                              og_all + slot * T * qw);
        }
        gemm_phase(l, gb.program[1], count, T, qw, hid,
                   [&](size_t slot) -> const float* { return og_all + slot * T * qw; },
                   [&](size_t slot, const float* y) {
                       const size_t b = base + slot;
                       staged_tail(l, b, T, N, y, xres + b * T * hid);
                   });
    }
    if (!fa256) {
        ts = std::chrono::steady_clock::now();
        st.sync(XCL_BO_SYNC_BO_TO_DEVICE, N * row, pos0 * row);
        timing_.state_ms += ms_since(ts);
    }
    timing_.attn_ms += timing_.mid_ms - mid0;
    if (gb.has_dense_ffn()) ffn_staged(l, gb.ffn_program, gb.ff, xres, B, T, N, nullptr);
    else ffn_staged(l, gb.shared_program, gb.shared_ff, xres, B, T, N, &hc.sgw);
}

// The routed experts over the block on the token-batched kernel. Every expert's tokens are
// cut into visits of NT (a hot expert takes several slots of the same dispatch, since a slot
// can be patched to any expert); a pass fills the shortest stream that holds the visits still
// pending, gathers their tokens into x[slot] = the kernel's A tiles, runs, and scatters
// y[slot] back with the router weights. Three passes serve a block: 256 slots, then ~105
// of the 128-stream, then a handful (Poisson(8) tokens per expert).
void Core::moe_block(int l, const float* xm, const float* res, const int32_t* idx, const float* w, size_t T, size_t t_real,
                     float* out) {
    const MoeBatch& mb = types_[l]->gemm_block.moe_batch;
    const size_t hid = w_->hidden, E = w_->moe.experts, topk = w_->moe.topk, NT = mb.nt;
    auto tp = std::chrono::steady_clock::now();
    std::memcpy(out, res, T * hid * 4);
    std::vector<std::vector<std::pair<int, float>>> owed(E);   // per expert: its (token, weight) pairs
    for (size_t t = 0; t < t_real; ++t)
        for (size_t s = 0; s < topk; ++s) {
            const int32_t e = idx[t * topk + s];
            if (e < 0 || static_cast<size_t>(e) >= E) throw std::runtime_error("open_qwen36: router produced expert index " + std::to_string(e));
            owed[e].push_back({static_cast<int>(t), w[t * topk + s]});
        }
    std::vector<std::pair<uint32_t, size_t>> visits;             // (expert, first token of its NT)
    for (size_t e = 0; e < E; ++e)
        for (size_t off = 0; off < owed[e].size(); off += NT) visits.push_back({static_cast<uint32_t>(e), off});
    static const bool log_passes = std::getenv("OFLM_OPEN_MOE_BATCH_LOG") != nullptr;
    // OPEN-MOE-PIPE: two x / y buffer pairs, so the host gathers pass i + 1 and scatters pass i - 1 while the NPU
    // runs pass i. The scatter still adds each pass into a token's row in pass order, so the bits do not change.
    // OFLM_OPEN_MOE_PIPE=0 (or the redispatch probe) runs the passes one after another as before.
    static const bool pipe = [] { const char* e = std::getenv("OFLM_OPEN_MOE_PIPE"); return !e || std::string(e) != "0"; }();
    const bool piped = pipe && !moe_redispatch_;
    std::vector<std::string> args[2] = {mb.args, mb.args};
    if (piped)
        for (int a : {1, 3}) {
            const std::string alt = mb.args[a] + "#2";
            if (!globals_.count(alt)) globals_.emplace(alt, alloc(buffer(mb.args[a], 0).size()));
            args[1][a] = alt;
        }
    struct Pass {
        size_t n = 0, slots = 0;
        const std::string* kname = nullptr;
        std::vector<uint32_t> ex;
        std::vector<std::vector<std::pair<size_t, float>>> per_token;   // (slot * NT + column, weight)
    };
    // the shortest stream that holds the visits still owed, else the longest; gather x[slot] as the kernel's
    // A tiles: [hid / 8][NT tokens][8 k] bf16, which is already the kernel's [k-block][NG sub-tiles][8 tokens][8 k]
    // -- the sub-tile axis is the high bits of the token index (designs/moe_batch/layout.py)
    auto prepare = [&](size_t done, int buf, Pass& ps) {
        auto t0 = std::chrono::steady_clock::now();
        const size_t left = visits.size() - done;
        for (const auto& [sl, k] : mb.kernels) {
            ps.slots = sl;
            ps.kname = &k;
            if (sl >= left) break;
        }
        ps.n = std::min(left, ps.slots);
        ps.ex.assign(ps.slots, 0);    // unused slots stream expert 0: a valid read, ignored
        ps.per_token.resize(t_real);
        for (auto& v : ps.per_token) v.clear();
        for (size_t i = 0; i < ps.n; ++i) {
            const auto& [e, off] = visits[done + i];
            ps.ex[i] = e;
            for (size_t j = 0; j < std::min(NT, owed[e].size() - off); ++j)
                ps.per_token[owed[e][off + j].first].push_back({i * NT + j, owed[e][off + j].second});
        }
        xrt::bo& xb = buffer(args[buf][1], 0);
        uint16_t* xh = xb.map<uint16_t*>();
#pragma omp parallel for
        for (long long i = 0; i < static_cast<long long>(ps.n); ++i) {
            const auto& [e, off] = visits[done + i];
            uint16_t* xs = xh + i * hid * NT;
            // A visit with fewer than NT tokens owed leaves the rest of its columns holding
            // the previous pass's activations. They are deliberately not cleared: the mmul's
            // token lanes are independent, and zeroing them was measured (2026-09-20, 600
            // tokens x 1 layer) to change not one bit of the output.
            for (size_t j = 0; j < std::min(NT, owed[e].size() - off); ++j) {
                const float* row = xm + owed[e][off + j].first * hid;
                for (size_t kb = 0; kb < hid / 8; ++kb)
                    for (size_t kl = 0; kl < 8; ++kl) xs[(kb * NT + j) * 8 + kl] = f32_to_bf16(row[kb * 8 + kl]);
            }
        }
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, ps.n * hid * NT * 2, 0);
        timing_.moe_prep_ms += ms_since(t0);
    };
    auto patch = [&](const Pass& ps) -> Kern& {
        auto t1 = std::chrono::steady_clock::now();
        Kern& mk = kerns_.at(*ps.kname);
        stream_patch::moe2_apply(mk.iw(), mk.moe2, ps.ex.data(), w_->moe);
        mk.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        timing_.moe_patch_ms += ms_since(t1);
        return mk;
    };
    // y[slot] comes back as C tiles: per 64-row band, [4 groups][even / odd rows][NG mmul sub-tiles][8 tokens][8];
    // row 64 band + 16 g + 2 jj + p, token 8 sub + tt. A column belongs to exactly one token, so the un-interleave
    // is the scatter -- read the tiles straight into the token's row rather than staging 20 MB a layer.
    auto scatter = [&](int buf, const Pass& ps) {
        auto t2 = std::chrono::steady_clock::now();
        xrt::bo& yb = buffer(args[buf][3], 0);
        read_back(yb, ps.n * hid * NT * 4, 0);
        const float* yh = yb.map<float*>();
        const size_t NG = NT / 8;                      // mmul sub-tiles a slot holds
#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(t_real); ++t) {
            float* o = out + t * hid;
            for (const auto& [col, wt] : ps.per_token[t]) {
                const size_t tt = col % NT;
                const float* base = yh + (col / NT) * hid * NT + (tt / 8) * 64 + (tt % 8) * 8;
                for (size_t band = 0; band < hid / 64; ++band)
                    for (size_t g = 0; g < 4; ++g) {
                        const float* even = base + ((band * 4 + g) * 2 * NG) * 64;
                        const float* odd = even + NG * 64;
                        float* d = o + band * 64 + g * 16;
                        for (size_t jj = 0; jj < 8; ++jj) {
                            d[2 * jj] += wt * even[jj];
                            d[2 * jj + 1] += wt * odd[jj];
                        }
                    }
            }
        }
        timing_.moe_read_ms += ms_since(t2);
    };
    if (!piped) {
        Pass ps;
        for (size_t done = 0; done < visits.size(); done += ps.n) {
            prepare(done, 0, ps);
            Kern& mk = patch(ps);
            const double run_ms = run(mk, args[0], l);
            timing_.moe_run_ms += run_ms;
            // Why the same dispatch costs 17.4 ms here and 12.4 ms under `--bench`: run it a
            // SECOND time, same stream, same buffers, no host work in between. If the repeat is
            // the bench's figure then what the first one pays for is the host work before it; if
            // both are 17.4 the hardware really is in a different state during a prefill.
            if (moe_redispatch_) {
                const double again = run(mk, args[0], l);
                std::fprintf(stderr, "open_qwen36: layer %d moe redispatch: %.3f then %.3f ms\n", l, run_ms, again);
            }
            if (log_passes)
                std::fprintf(stderr, "open_qwen36: layer %d moe pass: %zu of %zu visits on %s, %.2f ms\n", l, ps.n,
                             visits.size(), ps.kname->c_str(), run_ms);
            scatter(0, ps);
        }
        timing_.route_ms += ms_since(tp);
        return;
    }
    // piped: pass [cur] runs on the NPU while the host scatters the pass before it (its y is the other buffer)
    // and then gathers the pass after it into the other x (the scatter reads only y, so x is free)
    Pass ps[2];
    size_t done = 0;
    int cur = 0;
    bool pending = false;
    if (!visits.empty()) prepare(0, 0, ps[0]);
    while (!visits.empty()) {
        Kern& mk = patch(ps[cur]);                     // every earlier dispatch has been waited for
        Inflight f = start_run(mk, args[cur], l);
        if (pending) scatter(1 - cur, ps[1 - cur]);
        const size_t next = done + ps[cur].n;
        const bool more = next < visits.size();
        if (more) prepare(next, 1 - cur, ps[1 - cur]);
        const auto [elapsed, blocked] = wait_run(f);
        timing_.moe_run_ms += blocked;                 // what the host waited, not the overlapped dispatch time
        if (log_passes)
            std::fprintf(stderr, "open_qwen36: layer %d moe pass: %zu of %zu visits on %s, %.2f ms (waited %.2f)\n", l,
                         ps[cur].n, visits.size(), ps[cur].kname->c_str(), elapsed, blocked);
        if (!more) {
            scatter(cur, ps[cur]);
            break;
        }
        pending = true;
        done = next;
        cur = 1 - cur;
    }
    timing_.route_ms += ms_since(tp);
}

void Core::step_rows(const int* ids, int* argmax, bool want_logits, bool draft) {
    const size_t L = w_->rows.l, hid = w_->hidden;
    if (!L) throw std::runtime_error("open_qwen36: this kernel set has no L-row pass (manifest `rows`)");
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step_rows before load_weights");
    if (draft && lora_.empty())
        throw std::runtime_error("open_qwen36: a draft pass needs " + w_->rows.lora_file + " beside model.q4nx");
    if (static_cast<size_t>(pos_) + L > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: rows " + std::to_string(pos_) + "+" + std::to_string(L) +
                                 " pass the context capacity " + std::to_string(cfg_.max_ctx));
    const auto t0 = std::chrono::steady_clock::now();
    rows_phase_ = RowsPhase{};
    xrt::bo& xr = buffer("rows_xres", 0);
    float* x = xr.map<float*>();
    for (size_t j = 0; j < L; ++j) {
        if (ids[j] < 0 || static_cast<size_t>(ids[j]) >= w_->vocab)
            throw std::runtime_error("open_qwen36: step_rows token id out of range");
        file_->bf16_row(w_->embed_tensor, static_cast<size_t>(ids[j]), hid, x + j * hid);
    }
    xr.sync(XCL_BO_SYNC_BO_TO_DEVICE, L * hid * 4, 0);
    rows_phase_.embed_ms = ms_since(t0);
    const auto tp = std::chrono::steady_clock::now();
    Kern& k = kerns_.at(draft ? w_->rows.lora_kernel : w_->rows.kernel);
    stream_patch::attn_rows_apply(k.iw(), k.attn_rows, static_cast<uint64_t>(pos_), k.geom);
    k.instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    // One stream on per-layer buffers: nothing is patched between layers, so layer l + 1 can queue behind l.
    const std::vector<std::string> args = {"pool", "rows_xres", "consts", "state", "rows_act", "ptab", "lora"};
    rows_phase_.patch_ms = ms_since(tp);
    const auto tl = std::chrono::steady_clock::now();
    Inflight prev;
    for (int l = 0; l < nl_; ++l) {
        Inflight f = start_run(k, args, l);
        rows_phase_.submit_ms += f.submit_ms;
        if (prev.active()) rows_phase_.blocked_ms += wait_run(prev).second;
        prev = std::move(f);
    }
    if (prev.active()) rows_phase_.blocked_ms += wait_run(prev).second;
    rows_phase_.layers_ms = ms_since(tl);
    const auto th = std::chrono::steady_clock::now();
    xrt::bo& out = buffer("rows_out", 0);
    const size_t lb = L * w_->vocab * 4, cores = w_->rows.head_cores, el = L * 64;
    if (w_->rows.head_fold) {
        // the head's stream over dxl's image: slot 3 (an InOut one) takes the logits [L][vocab], 5 is the layer act (the mode element), 6 is unused
        run(kerns_.at(w_->rows.head), {"lmpool", "rows_xres", "normw", "rows_out", "rows_hact", "rows_act", "rows_hact"}, 0);
        rows_phase_.head_ms = ms_since(th);
        read_back(out, lb, 0);
        const float* lg = out.map<float*>();
        for (size_t j = 0; j < L; ++j) argmax[j] = host::argmax_bf16_row(lg + j * w_->vocab, w_->real_vocab);
        rows_phase_.head_ms = ms_since(th);
    } else {
        run(kerns_.at(w_->rows.head), {"lmpool", "rows_xres", "normw", "rows_hact", "rows_out"}, 0);
        rows_phase_.head_ms = ms_since(th);
        read_back(out, cores * el * 4, lb);
        const int32_t* am = reinterpret_cast<const int32_t*>(out.map<uint8_t*>() + lb);
        for (size_t j = 0; j < L; ++j) {
            int32_t best = INT32_MIN, tok = -1;
            for (size_t c = 0; c < cores; ++c)                   // a core's rows precede the next's: first on a tie
                if (am[c * el + j] > best) { best = am[c * el + j]; tok = am[c * el + L + j]; }
            argmax[j] = tok;
        }
        if (want_logits) read_back(out, lb, 0);
    }
    rows_phase_.total_ms = rows_ms_ = ms_since(t0);
}

const float* Core::rows_logits(size_t j) {
    if (j >= w_->rows.l) throw std::runtime_error("open_qwen36: rows_logits row out of range");
    return buffer("rows_out", 0).map<float*>() + j * w_->vocab;
}

void Core::seek(int pos) {
    if (pos < 0 || static_cast<size_t>(pos) >= cfg_.max_ctx) throw std::runtime_error("open_qwen36: seek out of range");
    if (mrope_on_) mrope_pos_ += static_cast<int64_t>(pos) - pos_;   // within the text after the last image
    pos_ = pos;
}

Snapshot Core::checkpoint() const {
    return checkpoint_impl(true);
}

Snapshot Core::checkpoint_recurrent() const {
    return checkpoint_impl(false);
}

Snapshot Core::checkpoint_impl(bool include_kv) const {
    Snapshot s;
    s.pos = pos_;
    s.mrope_pos = mrope_pos_;
    s.mrope_on = mrope_on_;
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        xrt::bo& bo = const_cast<xrt::bo&>(state_[l]);
        if (lt.state_kind == "kv") {
            const size_t n = include_kv ? static_cast<size_t>(lt.state_bfp ? (pos_ + 7) / 8 * 8 : pos_) * lt.state_row : 0;   // whole blocks
            std::vector<uint8_t> rows(n);
            if (n) {
                read_back(bo, n, 0);
                std::memcpy(rows.data(), bo.map<uint8_t*>(), n);
            }
            s.kv.push_back(std::move(rows));
        } else {
            std::vector<uint8_t> st(lt.state_bytes);
            read_back(bo, lt.state_bytes, 0);
            std::memcpy(st.data(), bo.map<uint8_t*>(), lt.state_bytes);
            s.states.push_back(std::move(st));
        }
    }
    return s;
}

void Core::restore(const Snapshot& s) {
    size_t il = 0, ia = 0;
    for (int l = 0; l < nl_; ++l) {
        const LayerType& lt = *types_[l];
        if (lt.state_kind == "kv") {
            const auto& rows = s.kv.at(ia++);
            if (!rows.empty()) {
                std::memcpy(state_[l].map<uint8_t*>(), rows.data(), rows.size());
                state_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, rows.size(), 0);
            }
        } else {
            const auto& st = s.states.at(il++);
            if (st.size() != lt.state_bytes) throw std::runtime_error("open_qwen36: snapshot state size mismatch");
            std::memcpy(state_[l].map<uint8_t*>(), st.data(), lt.state_bytes);
            state_[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, lt.state_bytes, 0);
        }
    }
    pos_ = s.pos;
    tap_ring_.truncate(s.pos);
    mrope_pos_ = s.mrope_pos;
    mrope_on_ = s.mrope_on;
}

void Core::kv_row(int layer, int row, bool value, uint16_t* out) {
    if (layer < 0 || layer >= nl_ || !is_attention_layer(layer)) throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " has no KV cache");
    if (row < 0 || static_cast<size_t>(row) >= cfg_.max_ctx) throw std::runtime_error("open_qwen36: KV row out of range");
    const size_t kv_row = types_[layer]->state_row;
    if (types_[layer]->state_bfp) {                 // the 8-bit cache's row, as the scorer sees it, in bf16
        const size_t hd = (kv_row / types_[layer]->gemm_block.kvh - 16) / 2, b = static_cast<size_t>(row) / 8 * 8 * kv_row;
        read_back(state_[layer], 8 * kv_row, b);
        std::vector<float> k(hd), v(hd);
        for (size_t h = 0; h < types_[layer]->gemm_block.kvh; ++h) {
            kvbfp::get(state_[layer].map<uint8_t*>(), kv_row, hd, static_cast<size_t>(row), h, k.data(), v.data());
            for (size_t j = 0; j < hd; ++j) out[h * hd + j] = f32_to_bf16(value ? v[j] : k[j]);
        }
        return;
    }
    size_t off = static_cast<size_t>(row) * kv_row + (value ? kv_row / 2 : 0);
    read_back(state_[layer], kv_row / 2, off);
    std::memcpy(out, state_[layer].map<uint8_t*>() + off, kv_row / 2);
}

void Core::read_act(int layer, size_t off, size_t n, uint8_t* dst) {
    if (layer < 0 || layer >= nl_) throw std::runtime_error("open_qwen36: read_act: layer " + std::to_string(layer) + " out of range");
    const size_t bytes = types_[layer]->act_bytes;
    if (off + n > bytes)
        throw std::runtime_error("open_qwen36: read_act: [" + std::to_string(off) + ", " + std::to_string(off + n) +
                                 ") is outside the layer's " + std::to_string(bytes) + "-byte act buffer");
    read_back(act_[layer], n, off);
    std::memcpy(dst, act_[layer].map<uint8_t*>() + off, n);
}

// ======================================================================================
// OPEN-PREFILL-GPTOSS: GPT-OSS's block prefill (manifest gptoss_prefill, recipes/gptoss.py prefill_route).
// The whole prompt goes through each layer before the next. The four projections run as whole-array GEMM
// dispatches of T tokens -- q|k|v and o on gemm_bfp16, the experts' gate|up and down on its MXFP4 variant,
// one dispatch per (expert, T of its tokens) -- and every other stage runs on the host in fp32, as
// open_kernels/model/gptoss_gguf_reference.py computes it.
// ======================================================================================

namespace {

std::string gp_layer_name(const std::string& pattern, int l) {
    std::string n = pattern;
    for (size_t p = n.find("{l}"); p != std::string::npos; p = n.find("{l}")) n.replace(p, 3, std::to_string(l));
    return n;
}

template <class T>
T* gp_fit(std::vector<T>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

// The host stages' inner loops in AVX2 (the runtime builds with -mavx2 -mfma and no fast-math, so the compiler
// vectorizes neither expf nor a float max / sum): exp to ~2^-23 (Cody-Waite reduction, degree-6 polynomial),
// a float dot product accumulated in double, and the sink softmax. Scalar fallbacks without AVX2.
#ifdef __AVX2__
inline __m256 gp_exp8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 q = _mm256_set1_ps(1.3888889e-3f);
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(8.3333333e-3f));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(4.1666667e-2f));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.6666667e-1f));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(0.5f));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(q), e));
}
#endif

double gp_dot(const float* a, const float* b, size_t n) {
    size_t i = 0;
    double acc = 0.0;
#ifdef __AVX2__
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i), vb = _mm256_loadu_ps(b + i);
        a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va)), _mm256_cvtps_pd(_mm256_castps256_ps128(vb)), a0);
        a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1)), a1);
    }
    alignas(32) double t[4];
    _mm256_store_pd(t, _mm256_add_pd(a0, a1));
    acc = (t[0] + t[1]) + (t[2] + t[3]);
#endif
    for (; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
    return acc;
}

// s[j] -> exp(s[j] - m) over j < n, m = max(sink, max s); returns their sum plus exp(sink - m)
float gp_softmax_sink(float* s, size_t n, float sink) {
    float m = sink;
    size_t j = 0;
#ifdef __AVX2__
    __m256 vm = _mm256_set1_ps(sink);
    for (; j + 8 <= n; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(s + j));
    alignas(32) float t[8];
    _mm256_store_ps(t, vm);
    for (float v : t) m = std::max(m, v);
#endif
    for (; j < n; ++j) m = std::max(m, s[j]);
    float den = std::exp(sink - m);
    j = 0;
#ifdef __AVX2__
    const __m256 mv = _mm256_set1_ps(m);
    __m256 vs = _mm256_setzero_ps();
    for (; j + 8 <= n; j += 8) {
        const __m256 e = gp_exp8(_mm256_sub_ps(_mm256_loadu_ps(s + j), mv));
        _mm256_storeu_ps(s + j, e);
        vs = _mm256_add_ps(vs, e);
    }
    _mm256_store_ps(t, vs);
    for (float v : t) den += v;
#endif
    for (; j < n; ++j) {
        s[j] = std::exp(s[j] - m);
        den += s[j];
    }
    return den;
}

// One kv group's attention products for one query, its 8 query heads together, register-blocked (the plain loops
// load and store a score per FMA): S[h][j] = qs[h] . K[j] over n keys -- K transposed, row d at kt + d * L -- in tiles
// of 8 heads x 8 keys held across all hd dims; o[h] = sum_j P[h][j] V[j] in tiles of 4 heads x 16 dims over the n rows
// of V (ldv apart). Without AVX2, or for another group size, the plain loops.
void gp_qk(const float* qs, size_t grp, const float* kt, size_t L, size_t n, size_t hd, float* S) {
    size_t j = 0;
#ifdef __AVX2__
    if (grp == 8)
        for (; j + 8 <= n; j += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (size_t d = 0; d < hd; ++d) {
                const __m256 k = _mm256_loadu_ps(kt + d * L + j);
                const float* q = qs + d;
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(q), k, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + hd), k, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 2 * hd), k, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 3 * hd), k, a3);
                a4 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 4 * hd), k, a4);
                a5 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 5 * hd), k, a5);
                a6 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 6 * hd), k, a6);
                a7 = _mm256_fmadd_ps(_mm256_broadcast_ss(q + 7 * hd), k, a7);
            }
            _mm256_storeu_ps(S + j, a0);
            _mm256_storeu_ps(S + n + j, a1);
            _mm256_storeu_ps(S + 2 * n + j, a2);
            _mm256_storeu_ps(S + 3 * n + j, a3);
            _mm256_storeu_ps(S + 4 * n + j, a4);
            _mm256_storeu_ps(S + 5 * n + j, a5);
            _mm256_storeu_ps(S + 6 * n + j, a6);
            _mm256_storeu_ps(S + 7 * n + j, a7);
        }
#endif
    if (j == n) return;
    for (size_t hh = 0; hh < grp; ++hh) std::fill(S + hh * n + j, S + hh * n + n, 0.f);
    for (size_t d = 0; d < hd; ++d)
        for (size_t hh = 0; hh < grp; ++hh) {
            const float qd = qs[hh * hd + d];
            for (size_t jj = j; jj < n; ++jj) S[hh * n + jj] += qd * kt[d * L + jj];
        }
}

void gp_pv(const float* P, size_t grp, size_t n, const float* v, size_t ldv, size_t hd, float* o) {
#ifdef __AVX2__
    if (grp % 4 == 0 && hd % 16 == 0) {
        for (size_t h0 = 0; h0 < grp; h0 += 4)
            for (size_t d0 = 0; d0 < hd; d0 += 16) {
                __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
                const float* p0 = P + h0 * n;
                for (size_t j = 0; j < n; ++j) {
                    const float* vr = v + j * ldv + d0;
                    const __m256 v0 = _mm256_loadu_ps(vr), v1 = _mm256_loadu_ps(vr + 8);
                    __m256 pj = _mm256_broadcast_ss(p0 + j);
                    a00 = _mm256_fmadd_ps(pj, v0, a00);
                    a01 = _mm256_fmadd_ps(pj, v1, a01);
                    pj = _mm256_broadcast_ss(p0 + n + j);
                    a10 = _mm256_fmadd_ps(pj, v0, a10);
                    a11 = _mm256_fmadd_ps(pj, v1, a11);
                    pj = _mm256_broadcast_ss(p0 + 2 * n + j);
                    a20 = _mm256_fmadd_ps(pj, v0, a20);
                    a21 = _mm256_fmadd_ps(pj, v1, a21);
                    pj = _mm256_broadcast_ss(p0 + 3 * n + j);
                    a30 = _mm256_fmadd_ps(pj, v0, a30);
                    a31 = _mm256_fmadd_ps(pj, v1, a31);
                }
                float* oo = o + h0 * hd + d0;
                _mm256_storeu_ps(oo, a00);
                _mm256_storeu_ps(oo + 8, a01);
                _mm256_storeu_ps(oo + hd, a10);
                _mm256_storeu_ps(oo + hd + 8, a11);
                _mm256_storeu_ps(oo + 2 * hd, a20);
                _mm256_storeu_ps(oo + 2 * hd + 8, a21);
                _mm256_storeu_ps(oo + 3 * hd, a30);
                _mm256_storeu_ps(oo + 3 * hd + 8, a31);
            }
        return;
    }
#endif
    std::fill(o, o + grp * hd, 0.f);
    for (size_t j = 0; j < n; ++j)
        for (size_t hh = 0; hh < grp; ++hh) {
            const float pj = P[hh * n + j];
            for (size_t d = 0; d < hd; ++d) o[hh * hd + d] += pj * v[j * ldv + d];
        }
}

// out = x / sqrt(mean(x^2) + eps) * w per row of H, the mean in double (the reference's rms)
void gp_rms(const float* x, size_t N, size_t H, const float* w, double eps, float* out) {
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(N); ++tt) {
        const float* xr = x + tt * H;
        const double ss = gp_dot(xr, xr, H);
        const double r = 1.0 / std::sqrt(ss / static_cast<double>(H) + eps);
        float* o = out + tt * H;
        for (size_t i = 0; i < H; ++i) o[i] = static_cast<float>(xr[i] * r) * w[i];
    }
}

// row(r) for r < rows (K values each) as the A operand of an M-row gemm_bfp16 GEMM, straight into its tiles, zero
// blocks past them; under hilo the rows take M / 2 tokens and row r + M / 2 holds what bfp16 leaves of row r --
// each block encoded once as hi, its remainder (x - the hi block's value) once as lo
void gp_pack_a(size_t M, size_t K, size_t rows, bool hilo, const std::function<const float*(size_t)>& row,
               const Bfp16Tiling& t, uint8_t* out) {
    const size_t half = hilo ? M / 2 : M;
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(half); ++rr) {
        const size_t r = static_cast<size_t>(rr);
        const float* x = r < rows ? row(r) : nullptr;
        for (size_t cb = 0; cb < K / 8; ++cb) {
            uint8_t* hi = out + bfp16_a_offset(r, cb, K, t);
            uint8_t* lo = hilo ? out + bfp16_a_offset(r + half, cb, K, t) : nullptr;
            if (!x) {
                std::memset(hi, 0, BFP16_BLOCK_BYTES);
                if (lo) std::memset(lo, 0, BFP16_BLOCK_BYTES);
                continue;
            }
            bfp16_encode_block(x + cb * 8, hi);
            if (lo) {
                const float sc = std::ldexp(1.0f, static_cast<int>(hi[0]) - 133);
                float rem[8];
                for (size_t i = 0; i < 8; ++i) rem[i] = x[cb * 8 + i] - static_cast<float>(static_cast<int8_t>(hi[1 + i])) * sc;
                bfp16_encode_block(rem, lo);
            }
        }
    }
}

// columns [col0, col0 + width) of an M x Ntot gemm_bfp16 product's c-tiled C, token rows [0, rows), summed over its
// copies -- row r + M / 2 too when the activations went in as [hi ; lo] (asplit), column c + Ntot / 2 too when the
// weight is stacked [hi ; lo] (wsplit) -- into out [rows, ld]. col0 a multiple of the 128-column tile.
void gp_collect(const float* y, size_t M, size_t Ntot, const Bfp16Tiling& t, size_t rows, size_t col0, size_t width,
                bool asplit, bool wsplit, float* out, size_t ld) {
    const size_t hm = M / 2, hn = Ntot / 2;
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(rows); ++rr) {
        const size_t r = static_cast<size_t>(rr);
        for (size_t c0 = 0; c0 < width; c0 += t.n) {
            const size_t n = col0 + c0, len = std::min(t.n, width - c0);
            float* o = out + r * ld + c0;
            const float* a = y + bfp16_c_offset(r, n, M, Ntot, t);
            for (size_t j = 0; j < len; ++j) o[j] = a[j];
            if (wsplit) {
                const float* b = y + bfp16_c_offset(r, n + hn, M, Ntot, t);
                for (size_t j = 0; j < len; ++j) o[j] += b[j];
            }
            if (asplit) {
                const float* c = y + bfp16_c_offset(r + hm, n, M, Ntot, t);
                for (size_t j = 0; j < len; ++j) o[j] += c[j];
                if (wsplit) {
                    const float* d = y + bfp16_c_offset(r + hm, n + hn, M, Ntot, t);
                    for (size_t j = 0; j < len; ++j) o[j] += d[j];
                }
            }
        }
    }
}

// GPT-OSS's clamped SwiGLU: (clip(u, -limit, limit) + 1) * g' * sigmoid(alpha g'), g' = min(g, limit), with the
// gate and up biases added first, over a row of n
void gp_swiglu_row(const float* g, const float* bg, const float* u, const float* bu, size_t n, float alpha, float limit,
                   float* h) {
    size_t i = 0;
#ifdef __AVX2__
    const __m256 lim = _mm256_set1_ps(limit), nlim = _mm256_set1_ps(-limit), one = _mm256_set1_ps(1.0f);
    const __m256 na = _mm256_set1_ps(-alpha);
    for (; i + 8 <= n; i += 8) {
        const __m256 gv = _mm256_min_ps(_mm256_add_ps(_mm256_loadu_ps(g + i), _mm256_loadu_ps(bg + i)), lim);
        const __m256 uv = _mm256_max_ps(_mm256_min_ps(_mm256_add_ps(_mm256_loadu_ps(u + i), _mm256_loadu_ps(bu + i)), lim), nlim);
        const __m256 sg = _mm256_div_ps(gv, _mm256_add_ps(one, gp_exp8(_mm256_mul_ps(na, gv))));
        _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_add_ps(uv, one), sg));
    }
#endif
    for (; i < n; ++i) {
        const float gi = std::min(g[i] + bg[i], limit), ui = std::max(std::min(u[i] + bu[i], limit), -limit);
        h[i] = (ui + 1.0f) * (gi / (1.0f + std::exp(-alpha * gi)));
    }
}

}  // namespace

void Core::gp_load_layer(int l) {
    const GptossPrefill& G = w_->gptoss;
    // the route's weight buffers, packed from the GGUF for this layer
    for (const auto& [name, ops] : G.weights) {
        auto& v = gemm_w_[name];
        if (v.size() != static_cast<size_t>(nl_)) v.resize(nl_);
        size_t bytes = 0;
        for (const PackOp& o : ops) bytes = std::max<size_t>(bytes, o.dst + pools::op_bytes(o, w_->chunk_bytes));
        xrt::bo w = xrt::ext::bo(*dev_, padup(bytes));
        std::memset(w.map<uint8_t*>(), 0, padup(bytes));
        for (const PackOp& o : ops) pools::apply(o, *file_, l, w.map<uint8_t*>(), bytes, w_->chunk_bytes);
        w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        v[l] = std::move(w);
    }
    // and its small tensors (norms, biases, sinks, router), F32 in the GGUF
    const size_t H = G.hidden_real, F = G.ff_real, E = G.experts, QW = G.nh * G.hd, KVW = G.kvh * G.hd;
    auto get = [&](const char* role, size_t n) {
        const std::string name = gp_layer_name(G.tensors.at(role), l);
        std::vector<float> v = file_->f32(name);
        if (v.size() != n)
            throw std::runtime_error("open_qwen36: gpt-oss prefill: " + name + " has " + std::to_string(v.size()) +
                                     " values, the route wants " + std::to_string(n));
        return v;
    };
    GpHost& h = gp_host_[l];
    h.ln = get("attn_norm", H);
    h.post = get("post_norm", H);
    h.bqkv = get("q_bias", QW);
    for (const char* role : {"k_bias", "v_bias"}) {
        const std::vector<float> b = get(role, KVW);
        h.bqkv.insert(h.bqkv.end(), b.begin(), b.end());
    }
    h.bo = get("o_bias", H);
    h.sinks = get("sinks", G.nh);
    h.router = get("router", E * H);
    h.router_b = get("router_bias", E);
    h.bg = get("gate_bias", E * F);
    h.bu = get("up_bias", E * F);
    h.bd = get("down_bias", E * H);
}

void Core::gp_expert(Kern& k, uint64_t e, uint64_t stride) {
    // the other copy of the stream: the run before may still be executing the one it was patched into
    if (k.instr_alt) k.use_alt = !k.use_alt;
    xrt::bo& bo = k.use_alt ? *k.instr_alt : *k.instr;
    uint32_t* iw = bo.map<uint32_t*>();
    for (const auto& [word, off] : k.gx_sites) {
        const uint64_t v = off + e * stride;
        if (v >> 32) throw std::runtime_error("open_qwen36: gxexpert: expert " + std::to_string(e) + " is past a 32-bit offset");
        iw[word] = static_cast<uint32_t>(v);
    }
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

void Core::step_gptoss_prompt(const std::vector<int>& ids, bool want_logits) {
    apply_thread_budget();
    const GptossPrefill& G = w_->gptoss;
    if (!gp_on_) throw std::runtime_error("open_qwen36: step_gptoss_prompt: the set carries no gpt-oss route, or it is off");
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: step_gptoss_prompt before load_weights");
    if (ids.empty()) throw std::runtime_error("open_qwen36: step_gptoss_prompt with no tokens");
    for (int tok : ids)
        if (tok < 0 || static_cast<size_t>(tok) >= w_->vocab) throw std::runtime_error("open_qwen36: token id out of range");
    const size_t N = ids.size(), H = G.hidden_real, pos0 = static_cast<size_t>(pos_);
    if (pos0 + N > cfg_.max_ctx)
        throw std::runtime_error("open_qwen36: prompt of " + std::to_string(N) + " at position " + std::to_string(pos0) +
                                 " is past the context capacity of " + std::to_string(cfg_.max_ctx));
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = StepTiming{};
    pipe_stats_.clear();
    std::vector<float> x(N * H);
    {
        std::vector<float> row(w_->hidden);
        for (size_t t = 0; t < N; ++t) {
            embedding_row(static_cast<size_t>(ids[t]), row.data());
            std::memcpy(x.data() + t * H, row.data(), H * 4);
        }
    }
    timing_.setup_ms += ms_since(t0);
    for (int l = 0; l < nl_; ++l) gp_layer(l, x, N, pos0);
    pos_ = static_cast<int>(pos0 + N);
    block_logits_.clear();
    std::vector<float> row(w_->hidden, 0.f);
    auto put = [&](size_t t) { std::memcpy(row.data(), x.data() + t * H, H * 4); };
    if (block_logits_all_)
        for (size_t t = 0; t < N; ++t) {
            put(t);
            tail_logits(row.data());
            block_logits_.push_back(logits_host_);
        }
    if (want_logits) {
        put(N - 1);
        tail_logits(row.data());
    }
    timing_.total_ms = ms_since(t0);
    if (pipe_log_ && !pipe_stats_.empty()) {
        std::fprintf(stderr, "open_qwen36: pipeline steps (host stage / post, blocked on the NPU, start to wait's return; ms)\n");
        std::fprintf(stderr, "  %-20s %6s %9s %9s %9s %9s\n", "step", "jobs", "stage", "post", "blocked", "elapsed");
        for (const auto& [tag, ps] : pipe_stats_)
            std::fprintf(stderr, "  %-20s %6zu %9.1f %9.1f %9.1f %9.1f\n", tag.c_str(), ps.n, ps.stage_ms, ps.post_ms,
                         ps.blocked_ms, ps.elapsed_ms);
    }
}

void Core::gp_layer(int l, std::vector<float>& x, size_t N, size_t pos0) {
    const GptossPrefill& G = w_->gptoss;
    const GpHost& hw = gp_host_[l];
    const size_t H = G.hidden_real, T = G.t, F = G.ff_real;
    // Under hi / lo the activations go in as [hi ; lo] rows, so a dispatch takes T / 2 tokens
    const bool as = gp_hilo_, ax = gp_hilo_x_;
    const size_t Tt = as ? T / 2 : T, B = (N + Tt - 1) / Tt, Tx = ax ? T / 2 : T;
    const size_t nh = G.nh, kvh = G.kvh, hd = G.hd, QW = nh * hd, KVW = kvh * hd, E = G.experts, TK = G.topk;
    const size_t grp = nh / kvh, half = hd / 2;
    const auto wit = G.window.find(types_[l]->name);
    const size_t window = wit == G.window.end() ? 0 : wit->second;
    const Bfp16Tiling bt;
    const size_t wq = G.qkv.split ? 2 : 1, wo = G.o.split ? 2 : 1;
    if (hd > 512 || G.qkv.k != H || G.o.k != QW || G.glu.k != H || G.down.k != F || G.qkv.n < wq * (QW + 2 * KVW) ||
        G.o.n < wo * H || G.glu.n < 2 * F || G.down.n < H)
        throw std::runtime_error("open_qwen36: gpt-oss prefill: the GEMMs' shapes do not fit the model's widths");
    auto twin = [](const std::string& n, size_t j) { return j & 1 ? n + "#1" : n; };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto rows_of = [&](size_t b) { return std::min(Tt, N - b * Tt); };
    double wait_ms = 0;
    auto job = [&](const GptossGemm& s, size_t p, long dep, const char* tag, size_t M = 0) {
        PipeJob j;
        j.k = &kerns_.at(s.kernel);
        j.args = {s.w, twin(G.x, p), twin(G.y, p)};
        j.out = j.args[2];
        j.out_bytes = (M ? M : T) * s.n * 4;
        j.dep = dep;
        j.tag = tag;
        if (buffer(j.args[1], 0).size() < T * s.k / 8 * BFP16_BLOCK_BYTES || buffer(j.out, 0).size() < j.out_bytes)
            throw std::runtime_error("open_qwen36: gpt-oss prefill: " + s.kernel + "'s x / y globals are too small");
        return j;
    };
    auto stage_a = [&](const std::string& xname, size_t rows, size_t K, const std::function<const float*(size_t)>& row,
                       size_t M = 0, const Bfp16Tiling* tl = nullptr, int hilo = -1) {
        const auto ts = now();
        const size_t m = M ? M : T;
        xrt::bo& xb = buffer(xname, 0);
        gp_pack_a(m, K, rows, hilo < 0 ? as : hilo != 0, row, tl ? *tl : bt, xb.map<uint8_t*>());
        xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, m * K / 8 * BFP16_BLOCK_BYTES, 0);
        timing_.gemm_tile_ms += ms_since(ts);
    };

    // ---- 1-4. the attention half as one pipeline: q|k|v of block b, then o of block b - 1, and so on. Block b's
    //      rotation, cache rows and attention (its queries read cache rows up to their own only) run in q|k|v b's post,
    //      while the NPU does the next job; o b's residual and post-attention norm in o b's post. q|k|v takes the x / y
    //      twins, o the "@d" pair, so no post writes what a running job reads.
    xrt::bo& st = state_[l];
    const size_t row_bytes = types_[l]->state_row, re = row_bytes / 2;
    if (row_bytes < 4 * KVW) throw std::runtime_error("open_qwen36: gpt-oss prefill: the KV row is narrower than [K | V]");
    const size_t first = window && pos0 + 1 > window ? pos0 + 1 - window : 0;   // the first row any query reads
    // NPU attention (attn_fa_gx): a 256-token block a dispatch, K and V read in place from the layer's cache. A sliding
    // layer's window starts at the 64-row boundary at or below its first query's first row, and the record's p0 is
    // relative to it; every window is one of the compiled streams, else this layer attends on the host.
    const GptossAttnFa& fa = G.fa;
    constexpr size_t FT = 256;
    const size_t BF = (N + FT - 1) / FT, cache_rows = st.size() / row_bytes;
    struct FaPlan { size_t w0 = 0, p0 = 0, L = 0; const std::string* kernel = nullptr; };
    auto fa_plan = [&](size_t fb) {
        FaPlan p;
        const size_t pb = pos0 + fb * FT;
        if (window) p.w0 = (pb + 1 > window ? pb + 1 - window : 0) / 64 * 64;
        p.p0 = pb - p.w0;
        p.L = (p.p0 + FT + 255) / 256 * 256;
        auto it = fa.kernels.lower_bound(p.L);                // the smallest stream that holds the window
        if (it != fa.kernels.end() && p.w0 + it->first <= cache_rows) {
            p.L = it->first;
            p.kernel = &it->second;
        }
        return p;
    };
    bool npu = gp_fa_on_ && fa.present() && hd == fa.hd && nh * fa.q_head * 2 <= buffer("af_q0", 0).size() &&
               (gp_fa_mode_ == 0 || (gp_fa_mode_ == 1) == (window == 0));
    for (size_t fb = 0; npu && fb < BF; ++fb) npu = fa_plan(fb).kernel != nullptr;
    {
        const auto ts = now();
        if (!npu && pos0 > first) read_back(st, (pos0 - first) * row_bytes, first * row_bytes);
        timing_.state_ms += ms_since(ts);
    }
    uint16_t* kvc = st.map<uint16_t*>();
    const size_t L = pos0 + N - first;
    std::vector<float> xn(N * H), q(N * QW), k(N * KVW), v(N * KVW), og(N * QW), res(N * H), xm(N * H);
    std::vector<float> KT(npu ? 0 : kvh * hd * L), Vf(npu ? 0 : L * KVW);   // the cache rows as f32, K transposed per kv head: [g][d][row]
    auto rows_to_f32 = [&](size_t j0, size_t j1) {
#pragma omp parallel for
        for (long long jj = static_cast<long long>(j0); jj < static_cast<long long>(j1); ++jj) {
            const uint16_t* row = kvc + (first + jj) * re;
            for (size_t c = 0; c < KVW; ++c) {
                KT[c * L + jj] = bf16_to_f32(row[c]);
                Vf[jj * KVW + c] = bf16_to_f32(row[KVW + c]);
            }
        }
    };
    {
        const auto ts = now();
        gp_rms(x.data(), N, H, hw.ln.data(), G.eps, xn.data());
        if (!npu) rows_to_f32(0, pos0 - first);
        timing_.prenorm_ms += ms_since(ts);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // block b's queries and keys turned (half split; YaRN's frequencies, cos / sin times its attention factor), its
    // K / V into the cache rows as the decode kernels keep them (bf16, [K | V]), then its queries' attention over the
    // cache (causal, the sliding window on its layers), the learned sink in the softmax's denominator and its max
    auto attend = [&](size_t blk) {
        const size_t r0 = blk * Tt, nb = rows_of(blk);
        const auto ts = now();
#pragma omp parallel for
        for (long long tt = static_cast<long long>(r0); tt < static_cast<long long>(r0 + nb); ++tt) {
            const size_t t = static_cast<size_t>(tt), p = pos0 + t;
            float cs[256], sn[256];
            for (size_t i = 0; i < half; ++i) {
                const double ang = static_cast<double>(p) * G.inv_freq[i];
                cs[i] = static_cast<float>(std::cos(ang) * G.rope_scale);
                sn[i] = static_cast<float>(std::sin(ang) * G.rope_scale);
            }
            auto rot = [&](float* u) {
                for (size_t i = 0; i < half; ++i) {
                    const float a = u[i], b = u[i + half];
                    u[i] = a * cs[i] - b * sn[i];
                    u[i + half] = b * cs[i] + a * sn[i];
                }
            };
            for (size_t h = 0; h < nh; ++h) rot(q.data() + t * QW + h * hd);
            for (size_t g = 0; g < kvh; ++g) rot(k.data() + t * KVW + g * hd);
            uint16_t* row = kvc + p * re;
            for (size_t j = 0; j < KVW; ++j) {
                row[j] = f32_to_bf16(k[t * KVW + j]);
                row[KVW + j] = f32_to_bf16(v[t * KVW + j]);
            }
        }
        if (!npu) rows_to_f32(pos0 + r0 - first, pos0 + r0 + nb - first);
        timing_.mid_ms += ms_since(ts);
        if (npu) return;                                   // the NPU attends after every block's rows are in the cache
        const auto ta = now();
        // one task per (kv head, query): its group's grp query heads together, so each K / V row is read once for all
#pragma omp parallel
        {
            std::vector<float> sc(grp * L), o(grp * hd), qs(grp * hd), den(grp);
#pragma omp for schedule(dynamic, 8)
            for (long long it = 0; it < static_cast<long long>(kvh * nb); ++it) {
                const size_t g = static_cast<size_t>(it) / nb, t = r0 + static_cast<size_t>(it) % nb, p = pos0 + t;
                const size_t lo = window && p + 1 > window ? p + 1 - window : 0, j0 = lo - first, n = p - lo + 1;
                for (size_t i = 0; i < grp * hd; ++i) qs[i] = q[t * QW + g * grp * hd + i] * scale;
                gp_qk(qs.data(), grp, KT.data() + g * hd * L + j0, L, n, hd, sc.data());
                for (size_t hh = 0; hh < grp; ++hh) den[hh] = gp_softmax_sink(sc.data() + hh * n, n, hw.sinks[g * grp + hh]);
                gp_pv(sc.data(), grp, n, Vf.data() + j0 * KVW + g * hd, KVW, hd, o.data());
                for (size_t hh = 0; hh < grp; ++hh) {
                    const float inv = 1.0f / den[hh];
                    float* out = og.data() + t * QW + (g * grp + hh) * hd;
                    for (size_t d = 0; d < hd; ++d) out[d] = o[hh * hd + d] * inv;
                }
            }
        }
        timing_.attn_ms += ms_since(ta);
    };
    {
        struct AJ { size_t b; bool qkv; };
        std::vector<AJ> aj;
        std::vector<PipeJob> jobs;
        std::vector<long> qkv_at(B);
        auto o_job = [&](size_t blk) {
            PipeJob o = job(G.o, blk, qkv_at[blk], "o");
            o.args = {G.o.w, twin(G.x + "@d", blk), twin(G.y + "@d", blk)};
            o.out = o.args[2];
            jobs.push_back(o);
            aj.push_back({blk, false});
        };
        for (size_t blk = 0; blk < B; ++blk) {
            qkv_at[blk] = static_cast<long>(jobs.size());
            jobs.push_back(job(G.qkv, blk, -1, "qkv"));
            aj.push_back({blk, true});
            if (!npu && blk > 0) o_job(blk - 1);
        }
        if (!npu) o_job(B - 1);
        auto stage_fn = [&](size_t j) {
                     const size_t blk = aj[j].b;
                     if (aj[j].qkv)
                         stage_a(jobs[j].args[1], rows_of(blk), H, [&](size_t r) { return xn.data() + (blk * Tt + r) * H; });
                     else
                         stage_a(jobs[j].args[1], rows_of(blk), QW, [&](size_t r) { return og.data() + (blk * Tt + r) * QW; });
                 };
        auto post_fn = [&](size_t j) {
                     const size_t blk = aj[j].b, r0 = blk * Tt, n = rows_of(blk);
                     const float* y = buffer(jobs[j].out, 0).map<const float*>();
                     const auto tp = now();
                     if (aj[j].qkv) {
                         gp_collect(y, T, G.qkv.n, bt, n, 0, QW, as, G.qkv.split, q.data() + r0 * QW, QW);
                         gp_collect(y, T, G.qkv.n, bt, n, QW, KVW, as, G.qkv.split, k.data() + r0 * KVW, KVW);
                         gp_collect(y, T, G.qkv.n, bt, n, QW + KVW, KVW, as, G.qkv.split, v.data() + r0 * KVW, KVW);
                         const float* bq = hw.bqkv.data();
#pragma omp parallel for
                         for (long long rr = 0; rr < static_cast<long long>(n); ++rr) {
                             float* qr = q.data() + (r0 + rr) * QW;
                             float* kr = k.data() + (r0 + rr) * KVW;
                             float* vr = v.data() + (r0 + rr) * KVW;
                             for (size_t c = 0; c < QW; ++c) qr[c] += bq[c];
                             for (size_t c = 0; c < KVW; ++c) {
                                 kr[c] += bq[QW + c];
                                 vr[c] += bq[QW + KVW + c];
                             }
                         }
                         timing_.gemm_tr_ms += ms_since(tp);
                         attend(blk);
                         return;
                     }
                     float* yo = gp_fit(gp_scr_.y, T * H);
                     gp_collect(y, T, G.o.n, bt, n, 0, H, as, G.o.split, yo, H);
                     timing_.gemm_tr_ms += ms_since(tp);
                     const auto tt = now();
#pragma omp parallel for
                     for (long long rr = 0; rr < static_cast<long long>(n); ++rr) {
                         const float* xr = x.data() + (r0 + rr) * H;
                         const float* yr = yo + rr * H;
                         float* o = res.data() + (r0 + rr) * H;
                         for (size_t c = 0; c < H; ++c) o[c] = xr[c] + (yr[c] + hw.bo[c]);
                     }
                     gp_rms(res.data() + r0 * H, n, H, hw.post.data(), G.eps, xm.data() + r0 * H);
                     timing_.tail_ms += ms_since(tt);
                 };
        pipeline(l, jobs, stage_fn, post_fn, wait_ms);
        {
            const auto ts = now();
            st.sync(XCL_BO_SYNC_BO_TO_DEVICE, N * row_bytes, pos0 * row_bytes);
            timing_.state_ms += ms_since(ts);
        }
        if (npu) {
            // every block's K / V rows are in the cache: one visit to the attention context, a 256-token block a dispatch
            const auto tb = now();
            const float qs = scale * 1.4426950408889634f;            // log2(e) / sqrt(hd): the scores come out in log2 units
            constexpr size_t QE = 4096;                              // bf16 in a Q element (a head's record is one)
            for (size_t fb = 0; fb < BF; ++fb) {
                const FaPlan pl = fa_plan(fb);
                const std::string qn = "af_q" + std::to_string(fb & 1), on = "af_o" + std::to_string(fb & 1);
                xrt::bo& qb = buffer(qn, 0);
                uint16_t* qa = qb.map<uint16_t*>();
                const size_t t0r = fb * FT, nbk = std::min(FT, N - t0r), hq = fa.q_head;
                const int32_t p0 = static_cast<int32_t>(pl.p0), wn = static_cast<int32_t>(window);
#pragma omp parallel for
                for (long long hh = 0; hh < static_cast<long long>(nh); ++hh) {
                    uint16_t* ph = qa + static_cast<size_t>(hh) * hq;
                    std::memset(ph, 0, hq * 2);
                    const float sk = hw.sinks[static_cast<size_t>(hh)];
                    std::memcpy(ph, &p0, 4);                         // record word 0: the block's first position
                    std::memcpy(ph + 2, &sk, 4);                     // word 1: the head's sink logit
                    std::memcpy(ph + 4, &wn, 4);                     // word 2: the sliding window (0 = none)
                    for (size_t c = 0; c < FT / 32; ++c)             // core c: tokens 32c .. 32c + 31, Q^T [dim][token]
                        for (size_t t = 0; t < 32 && c * 32 + t < nbk; ++t) {
                            const float* qrow = q.data() + (t0r + c * 32 + t) * QW + static_cast<size_t>(hh) * hd;
                            for (size_t d = 0; d < hd; ++d) {
                                const float xq = qrow[d] * qs;
                                const uint16_t hi = f32_to_bf16(xq);
                                const uint16_t lo = f32_to_bf16(xq - bf16_to_f32(hi));
                                ph[QE + c * 2048 + d * 32 + t] = hi;
                                ph[QE * 5 + c * 2048 + d * 32 + t] = lo;
                            }
                        }
                }
                qb.sync(XCL_BO_SYNC_BO_TO_DEVICE, nh * hq * 2, 0);
                globals_.erase("af_kv");
                globals_.emplace("af_kv", xrt::bo(st, pl.L * row_bytes, pl.w0 * row_bytes));
                run(kerns_.at(*pl.kernel), {qn, "af_kv", on}, l);
                xrt::bo& ob = buffer(on, 0);
                read_back(ob, FT * QW * 4, 0);
                std::memcpy(og.data() + t0r * QW, ob.map<const float*>(), nbk * QW * 4);
            }
            timing_.attn_ms += ms_since(tb);
            jobs.clear();
            aj.clear();
            qkv_at.assign(B, -1);
            for (size_t blk = 0; blk < B; ++blk) o_job(blk);
            pipeline(l, jobs, stage_fn, post_fn, wait_ms);
        }
    }

    if (const char* dp = std::getenv("GX_DUMP_OG")) {            // bring-up: the attention output of every layer
        const std::string fn = std::string(dp) + "_L" + std::to_string(l) + ".bin";
        if (FILE* f = std::fopen(fn.c_str(), "wb")) {
            std::fwrite(og.data(), 4, N * QW, f);
            std::fclose(f);
        }
    }
    // ---- 5. the router over every token: the top-k of W xm + b (the lower expert on a tie), softmax over them
    std::vector<int32_t> idx(N * TK);
    std::vector<float> wt(N * TK);
    {
        const auto ts = now();
#pragma omp parallel
        {
            std::vector<double> lg(E);
            std::vector<uint32_t> order(E);
#pragma omp for
            for (long long tt = 0; tt < static_cast<long long>(N); ++tt) {
                const float* xr = xm.data() + tt * H;
                for (size_t e = 0; e < E; ++e) {
                    lg[e] = gp_dot(hw.router.data() + e * H, xr, H) + hw.router_b[e];
                    order[e] = static_cast<uint32_t>(e);
                }
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
                const double mx = lg[order[0]];
                double sum = 0.0;
                for (size_t j = 0; j < TK; ++j) sum += std::exp(lg[order[j]] - mx);
                for (size_t j = 0; j < TK; ++j) {
                    idx[tt * TK + j] = static_cast<int32_t>(order[j]);
                    wt[tt * TK + j] = static_cast<float>(std::exp(lg[order[j]] - mx) / sum);
                }
            }
        }
        timing_.tail_ms += ms_since(ts);
    }

    // ---- 6. the routed experts: per expert, T of its tokens a dispatch, gate | up (the SwiGLU between, on the
    //         host, into down's A) then down, each added into the residual with its routing weight
    std::vector<std::vector<std::pair<uint32_t, float>>> owed(E);
    for (size_t t = 0; t < N; ++t)
        for (size_t j = 0; j < TK; ++j) owed[static_cast<size_t>(idx[t * TK + j])].push_back({static_cast<uint32_t>(t), wt[t * TK + j]});
    // Chunk i's gate|up, then chunk i - 1's down: so gate|up i's post (the SwiGLU into down's operand) runs while
    // the NPU does down i - 1, and down i - 1's post while it does gate|up i + 1. gate|up chunk i takes the x / y
    // twin i % 2, down chunk i the "@d" pair's; each expert kernel alternates its two stream copies (gp_expert).
    // An expert's tokens go in whole chunks of Tt on the T-row GEMMs, and what is left over on the t_small-row ones
    // when it fits half of t_small (the chunks a full T-row dispatch would mostly pad), every small chunk first: one
    // change of context between the two each layer.
    const bool has_small = G.t_small != 0;
    const size_t Ms = G.t_small, Ts_tok = ax ? Ms / 2 : Ms;
    Bfp16Tiling bts;
    bts.m = Ms / bts.rows;
    struct XJ { size_t e, off, n; bool glu, is_small; };
    std::vector<XJ> chunks, xj;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t e = 0; e < E; ++e)
            for (size_t off = 0; off < owed[e].size(); off += Tx) {
                const size_t n = std::min(Tx, owed[e].size() - off);
                const bool is_small = has_small && n <= Ts_tok;
                if (is_small == (pass == 0)) chunks.push_back({e, off, n, true, is_small});
            }
    std::vector<PipeJob> jobs;
    std::vector<long> glu_at(chunks.size());
    auto down_job = [&](size_t i) {
        const bool sm = chunks[i].is_small;
        PipeJob d = job(sm ? G.down_small : G.down, i, glu_at[i], sm ? "expert down (small)" : "expert down", sm ? Ms : T);
        d.args = {d.args[0], twin(G.x + "@d", i), twin(G.y + "@d", i)};
        d.out = d.args[2];
        jobs.push_back(d);
        xj.push_back({chunks[i].e, chunks[i].off, chunks[i].n, false, sm});
    };
    for (size_t i = 0; i < chunks.size(); ++i) {
        const bool sm = chunks[i].is_small;
        glu_at[i] = static_cast<long>(jobs.size());
        jobs.push_back(job(sm ? G.glu_small : G.glu, i, -1, sm ? "expert gate|up (small)" : "expert gate|up", sm ? Ms : T));
        xj.push_back(chunks[i]);
        if (i > 0) down_job(i - 1);
    }
    if (!chunks.empty()) down_job(chunks.size() - 1);
    std::vector<float>& out = res;          // x for the next layer: res plus the experts
    const size_t hn = G.glu.n / 2;          // where the up rows start in gate | up
    const float alpha = static_cast<float>(G.alpha), limit = static_cast<float>(G.limit);
    pipeline(l, jobs,
             [&](size_t j) {
                 const XJ& a = xj[j];
                 const size_t M = a.is_small ? Ms : T;
                 if (a.glu) {
                     stage_a(jobs[j].args[1], a.n, H, [&](size_t r) { return xm.data() + owed[a.e][a.off + r].first * H; },
                             M, a.is_small ? &bts : &bt, ax ? 1 : 0);
                 } else {
                     // gate | up's post encoded h into this job's x already
                     const auto ts = now();
                     buffer(jobs[j].args[1], 0).sync(XCL_BO_SYNC_BO_TO_DEVICE, M * F / 8 * BFP16_BLOCK_BYTES, 0);
                     timing_.gemm_tile_ms += ms_since(ts);
                 }
                 const auto tp = now();
                 gp_expert(*jobs[j].k, a.e, a.glu ? G.glu.expert_bytes : G.down.expert_bytes);
                 timing_.moe_patch_ms += ms_since(tp);
             },
             [&](size_t j) {
                 const XJ& a = xj[j];
                 const size_t M = a.is_small ? Ms : T;
                 const Bfp16Tiling& tl = a.is_small ? bts : bt;
                 const float* y = buffer(jobs[j].out, 0).map<const float*>();
                 const auto tp = now();
                 if (a.glu) {
                     float* gate = gp_fit(gp_scr_.gate, T * hn);
                     float* up = gp_fit(gp_scr_.up, T * hn);
                     gp_collect(y, M, G.glu.n, tl, a.n, 0, F, ax, false, gate, hn);
                     gp_collect(y, M, G.glu.n, tl, a.n, hn, F, ax, false, up, hn);
                     float* hs = gp_fit(gp_scr_.y, T * F);
                     const float* bg = hw.bg.data() + a.e * F;
                     const float* bu = hw.bu.data() + a.e * F;
#pragma omp parallel for
                     for (long long rr = 0; rr < static_cast<long long>(a.n); ++rr)
                         gp_swiglu_row(gate + rr * hn, bg, up + rr * hn, bu, F, alpha, limit, hs + rr * F);
                     // down's operand, in the x of the down job of this chunk (its "@d" twin)
                     const size_t ci = static_cast<size_t>(std::find(glu_at.begin(), glu_at.end(), static_cast<long>(j)) - glu_at.begin());
                     gp_pack_a(M, F, a.n, ax, [&](size_t r) { return hs + r * F; }, tl,
                               buffer(twin(G.x + "@d", ci), 0).map<uint8_t*>());
                     timing_.moe_prep_ms += ms_since(tp);
                 } else {
                     float* yd = gp_fit(gp_scr_.y, T * H);
                     gp_collect(y, M, G.down.n, tl, a.n, 0, H, ax, false, yd, H);
                     const float* bd = hw.bd.data() + a.e * H;
#pragma omp parallel for
                     for (long long rr = 0; rr < static_cast<long long>(a.n); ++rr) {
                         const auto [tok, w] = owed[a.e][a.off + static_cast<size_t>(rr)];
                         float* o = out.data() + static_cast<size_t>(tok) * H;
                         const float* yr = yd + rr * H;
                         for (size_t i = 0; i < H; ++i) o[i] += w * (yr[i] + bd[i]);
                     }
                     timing_.moe_read_ms += ms_since(tp);
                 }
             },
             wait_ms);
    x.swap(out);
    timing_.part0_ms += wait_ms;
}


// ---- DFlash 2 drafter hook (OPEN-DECODE-TAPS)
void Core::set_taps(const std::vector<int>& layers, size_t window) {
    if (!weights_loaded_) throw std::runtime_error("open_qwen36: set_taps before load_weights");
    std::vector<int> index(static_cast<size_t>(nl_), -1);
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i] < 0 || layers[i] >= nl_)
            throw std::runtime_error("open_qwen36: tap layer " + std::to_string(layers[i]) + " is outside the model");
        if (index[layers[i]] >= 0) throw std::runtime_error("open_qwen36: tap layer listed twice");
        index[layers[i]] = static_cast<int>(i);
    }
    tap_layers_ = layers;
    tap_index_ = std::move(index);
    tap_ring_.configure(layers.size(), weights().hidden, layers.empty() ? 0 : window);
}

void Core::tap_rows(int l, const double* x, size_t n, long pos0) {
    const size_t hid = w_->hidden;
    std::vector<float> row(hid);
    for (size_t t = 0; t < n; ++t) {
        for (size_t c = 0; c < hid; ++c) row[c] = static_cast<float>(x[t * hid + c]);
        tap_ring_.put(static_cast<size_t>(tap_index_[l]), pos0 + static_cast<long>(t), row.data());
    }
}

void Core::tap_rows(int l, const float* x, size_t n, long pos0) {
    for (size_t t = 0; t < n; ++t)
        tap_ring_.put(static_cast<size_t>(tap_index_[l]), pos0 + static_cast<long>(t), x + t * w_->hidden);
}
}  // namespace open_qwen36
