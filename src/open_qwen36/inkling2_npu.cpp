#include "open_qwen36/inkling2_npu.hpp"

#include "open_qwen36/gguf_file.hpp"
#include "open_qwen36/pools.hpp"
#include "open_qwen36/bfp16.hpp"
#include "open_qwen36/weight_file.hpp"
#include "open_qwen36/q4nx_file.hpp"
#include "open_qwen36/inkling2_wide_attention.hpp"
#include "nlohmann/json.hpp"
#include "stream_patch.hpp"
#include "open_qwen36/inkling2_singleton_io.hpp"

#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#include <sys/prctl.h>
#include <sys/times.h>
#include <unistd.h>
#endif
#include <atomic>

#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace open_qwen36 {
namespace {

constexpr size_t width = 2304, expert_width = 1152, experts = 128, slots = 8, layers = Inkling2Host::layer_count;
constexpr size_t values = slots * width;
constexpr size_t vocab = Inkling2Host::vocabulary_size, file_vocab = 201024, head_band = 128;
constexpr size_t head_rows = (vocab + head_band - 1) / head_band * head_band;
// The screening head (manifest kernels "head-screen", format inkling2-head-screen-v1): a 4-bit plane of the Q8_0
// head as Q4_0-native chunks of the 4-bit head kernel (designs/lm_head_q4, 32 rows x 256 inputs in 4,608 bytes,
// 64-row bands). A code is round(q / screen_step) in [-8, 7] and a block's scale is its Q8_0 scale times
// screen_step as BF16, so every Q8_0 code is within half a step. The stream is half the head's bytes; the host
// then computes the largest logits from the GGUF rows.
constexpr size_t screen_band = 64, screen_chunk = 4608;
constexpr size_t screen_rows = (vocab + screen_band - 1) / screen_band * screen_band;
constexpr size_t screen_bytes = (screen_rows / 32) * (width / 256) * screen_chunk;
constexpr float screen_step = 127.0f / 7.5f;
// The plane's largest logits are recomputed: at least screen_exact of them (all of the eighth-of-a-unit bin
// that completes the count). The plane's error is about 0.35 (its standard deviation over the vocabulary on real
// rows), and on 24 real rows the exact top token was the plane's top token; with the 1,024 largest exact, the
// KL from the exact head was 4e-5.
constexpr size_t screen_exact = 1024, screen_bins = 512;
constexpr float screen_bin = 0.125f;
constexpr size_t head_bytes = (head_rows / 32) * (width / 256) * 9216;
constexpr size_t align_bo = 1u << 20;  // XDNA buffer alignment
namespace block_layout = pools::inkling2_block;
constexpr size_t compact_m = slots * block_layout::decode_tile_m;

size_t padded_bo(size_t n) { return (n + align_bo - 1) / align_bo * align_bo; }

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("Inkling 2 NPU: " + message); }

std::vector<uint32_t> read_stream(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (bytes < 16 || bytes > 1024 * 1024 || bytes % 4) fail("invalid stream size for " + path.string());
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(words.data()), bytes)) fail("could not read " + path.string());
    return words;
}

struct Stream {
    xrt::bo instruction;
    size_t count = 0, expert_bytes = 0;
    std::vector<stream_patch::MoePatch> fills;

    Stream(const xrt::device& device, uint32_t group, const std::filesystem::path& path,
           size_t cores, size_t padded_k, bool iq4) {
        const auto words = read_stream(path);
        expert_bytes = (width / 64) * (padded_k / 64) * (iq4 ? 2560 : 5120);
        const size_t per_core = expert_bytes / cores;
        std::vector<bool> seen(slots * cores);
        size_t bd_write = 0;
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (words[i] == 1) bd_write = i;
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size()) fail("truncated DMA patch in " + path.string());
            if (words[i + 8] != 0) continue;
            const size_t offset = words[i + 10], slot = offset / expert_bytes, within = offset % expert_bytes;
            const size_t stripe = slot * cores + within / per_core;
            if (slot >= slots || within % per_core || words[i + 11] || seen[stripe] || !bd_write ||
                words[bd_write + 2] + 4 != words[i + 6] || words[bd_write + 4] != per_core / 4)
                fail("invalid weight fill in " + path.string());
            seen[stripe] = true;
            fills.push_back({i + 10, slot, 0, 0, within});
        }
        if (fills.size() != seen.size()) fail("missing weight fills in " + path.string());
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
    }
};

// The prefill streams as kernel sets of one hardware context (manifest prefill_elf, format
// inkling2-prefill-elf-v1; recipes/inkling2_prefill_elf.py). A prefill visit launches on four images in turn (a
// full-attention visit on five), and entering an xclbin context costs about 4 ms whatever its size; as sets of one
// full ELF a set change is a configure-only kernel of 0.6-0.9 ms. A stream the manifest names is run as its ELF kernel, with its buffers as
// arguments 0.., after the set's configure kernel when another set (or another context of this process) ran last.
// The two variants of a configure kernel are issued in turn: each starts by loading an empty image, and the
// firmware skips a load of the image it loaded last (open_kernels/compose_elf.py).
//
// A run of an ELF kernel is never destroyed while the context lives: take() hands out a kernel's idle run (or makes
// one), give() returns it after its wait, and its arguments are bound again for the next launch. Destroying a
// completed run after a later run had been made (`run = next`) hung a later launch of the context (state 8; measured
// on XRT 2.27 under Linux with any of the kernels); runs that stay alive, and runs reused, did not. A reused
// configure run is also about 0.3 ms faster than a new one, which copies the set's control code.
struct ElfSets {
    struct Route {
        xrt::kernel kernel;
        std::string set;
        std::vector<xrt::run> idle;
    };
    struct Configure {
        xrt::kernel kernel;
        xrt::run run;
        bool pending = false;

        bool finish(std::chrono::milliseconds timeout) {
            if (pending && run.wait(timeout) != ERT_CMD_STATE_COMPLETED) return false;
            pending = false;
            return true;
        }
    };
    xrt::hw_context context;
    std::map<std::string, Route> routes;  // by the bundle's instruction file
    std::map<std::string, std::array<Configure, 2>> configure;
    std::string current;
    unsigned turn = 0;

    ElfSets(xrt::device& device, const std::filesystem::path& root, const nlohmann::json& info) {
        if (info.at("format").get<std::string>() != "inkling2-prefill-elf-v1")
            throw std::runtime_error("Inkling 2 NPU: unknown prefill ELF format");
        const xrt::elf elf((root / info.at("file").get<std::string>()).string());
        context = xrt::hw_context(device, elf);
        for (const auto& [set, names] : info.at("configure").items())
            for (size_t variant = 0; variant < 2; ++variant)
                configure[set][variant].kernel = xrt::ext::kernel(context, names.at(variant).get<std::string>());
        // Test-only: INKLING2_TEST_PREFILL_ELF_SETS=<set>,<set> keeps the other sets' streams in their xclbin contexts.
        const char* only = std::getenv("INKLING2_TEST_PREFILL_ELF_SETS");
        for (const auto& [file, name] : info.at("streams").items()) {
            const auto kernel = name.get<std::string>();
            const auto set = kernel.substr(0, kernel.find(':'));
            if (!configure.count(set)) throw std::runtime_error("Inkling 2 NPU: prefill ELF stream without its set");
            if (only && ("," + std::string(only) + ",").find("," + set + ",") == std::string::npos) continue;
            routes[file] = Route{xrt::ext::kernel(context, kernel), set, {}};
        }
    }

    Route* find(const std::string& file) {
        const auto found = routes.find(file);
        return found == routes.end() ? nullptr : &found->second;
    }

    static xrt::run take(Route& route) {
        if (route.idle.empty()) return xrt::run(route.kernel);
        xrt::run run = std::move(route.idle.back());
        route.idle.pop_back();
        return run;
    }

    // After the run's wait has returned.
    static void give(Route& route, xrt::run& run) {
        route.idle.push_back(std::move(run));
        run = xrt::run{};
    }

    // Issues the set's configure kernel when another set (or nothing of this context) ran last. It does not wait:
    // the context runs its commands in order, so the set's next launch starts after it, and the host packs that
    // launch's operands meanwhile. A configure run is restarted two set changes later, after its wait.
    // Test-only: INKLING2_TEST_SYNC_CONFIGURE=1 waits for every configure kernel.
    void enter(const std::string& set, std::chrono::milliseconds timeout) {
        if (set == current) return;
        static const bool sync = std::getenv("INKLING2_TEST_SYNC_CONFIGURE") != nullptr;
        current.clear();
        auto& command = configure.at(set)[turn & 1];
        if (!command.run) command.run = xrt::run(command.kernel);
        if (!command.finish(timeout))
            throw std::runtime_error("Inkling 2 NPU: could not configure the prefill set " + set);
        command.run.start();
        command.pending = true;
        if (sync && !command.finish(timeout))
            throw std::runtime_error("Inkling 2 NPU: could not configure the prefill set " + set);
        ++turn;
        current = set;
    }

    void retire_configures(std::chrono::milliseconds timeout) noexcept {
        // XRT needs an explicit completion check on the last configure runs,
        // even after the kernels that followed them have finished.
        for (auto& entry : configure) {
            for (auto& command : entry.second) {
                try {
                    if (command.finish(timeout)) continue;
                } catch (...) {}
                try { command.run.abort(); } catch (...) {}
            }
        }
    }
};

struct Pool {
    xrt::bo bo;
    std::bitset<experts> packed;
    // block_layout::scale_shift of each packed expert, for the integer sums of grouped prefill.
    std::array<int16_t, experts> shift{};
};

struct CompactStream {
    xrt::bo instruction;
    size_t count = 0, bytes = 0, stride = 0;
    std::vector<std::pair<size_t, uint32_t>> fills;

    CompactStream(const xrt::device& device, uint32_t group, const std::filesystem::path& path,
                  size_t rows, size_t cols, bool iq4, bool grouped, size_t outputs = width, bool split_scale = false,
                  bool bfp = false) {
        const auto words = read_stream(path);
        bytes = block_layout::weight_bytes(iq4, outputs, cols, split_scale);
        stride = (bytes + 4095) / 4096 * 4096;
        // bfp16 activations: nine bytes for eight inputs of a row.
        const std::array<size_t, 3> spans{bytes * (grouped ? slots : 1),
                                         bfp ? rows * cols / 8 * BFP16_BLOCK_BYTES : block_layout::input_bytes(rows, cols),
                                         rows * outputs * sizeof(float)};
        const std::array<size_t, 3> slices = grouped
            ? std::array<size_t, 3>{slots, slots, slots}
            : std::array<size_t, 3>{block_layout::array_cols, rows / block_layout::tile_m, block_layout::array_cols};
        std::array<size_t, 3> covered{};
        size_t bd_write = 0;
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (words[i] == 1) bd_write = i;
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size() || !bd_write || words[bd_write + 2] + 4 != words[i + 6])
                fail("invalid projection DMA patch in " + path.string());
            const size_t arg = words[i + 8], offset = words[i + 10];
            const size_t length = static_cast<size_t>(words[bd_write + 4]) * 4;
            if (arg >= covered.size() || words[i + 11] || offset != covered[arg] ||
                length != spans[arg] / slices[arg] || length > spans[arg] - covered[arg])
                fail("projection DMA does not match the model dimensions in " + path.string());
            covered[arg] += length;
            if (arg == 0) fills.emplace_back(i + 10, static_cast<uint32_t>(offset));
        }
        if (covered != spans) fail("incomplete projection DMA coverage in " + path.string());
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
    }
};

// One launch for 8 routed experts: gate/up, SiTU on the cores, and down. Singleton decode sends one
// token row to every column; grouped prefill and verify send 16 rows per slot.
// Buffers: gate/up pool, packed rows, down pool, then [down output of all slots | SiTU wire].
struct FusedExpertStream {
    static constexpr size_t output_bytes(size_t rows) {
        return slots * (width * rows + shared_dense::workers * 3 * rows * shared_dense::tile) * sizeof(float);
    }
    xrt::bo instruction;
    size_t count = 0, up_bytes = 0, up_stride = 0, down_bytes = 0, down_stride = 0, rows = 0;
    // Instruction words that take each column's expert offset, in the up and down pools.
    std::vector<std::pair<size_t, size_t>> up_fills, down_fills;

    FusedExpertStream(const xrt::device& device, uint32_t group, const std::filesystem::path& path, bool iq4,
                      bool split, size_t token_rows) : rows(token_rows) {
        const auto words = read_stream(path);
        up_bytes = block_layout::weight_bytes(iq4, width, width, split);
        down_bytes = block_layout::weight_bytes(iq4, width, expert_width, split);
        up_stride = (up_bytes + 4095) / 4096 * 4096;
        down_stride = (down_bytes + 4095) / 4096 * 4096;
        const size_t tile_rows = std::max(rows, block_layout::decode_tile_m);
        const size_t token_bytes = block_layout::input_bytes(tile_rows, width);
        // Singleton decode packs its one row once for every column.
        const bool shared_token = rows == 1;
        std::array<size_t, 4> patches{};
        size_t bd = 0;
        for (size_t at = 4; at < words.size(); at += stream_patch::op_len(words[at])) {
            if (stream_patch::op_len(words[at]) > words.size() - at) fail("truncated fused expert stream");
            if (words[at] == 1) bd = at;
            if (words[at] != 0x81) continue;
            if (at + 11 >= words.size() || !bd || words[bd + 2] + 4 != words[at + 6] || words[at + 11])
                fail("invalid fused expert DMA patch in " + path.string());
            const size_t arg = words[at + 8], offset = words[at + 10];
            const size_t length = static_cast<size_t>(words[bd + 4]) * 4;
            bool valid = arg < patches.size();
            if (arg == 0 || arg == 2) {
                const size_t bytes = arg ? down_bytes : up_bytes;
                auto& fills = arg ? down_fills : up_fills;
                valid = length == bytes && offset == fills.size() * bytes;
                fills.emplace_back(at + 10, fills.size());
            } else if (arg == 1) {
                valid = length == token_bytes && offset == (shared_token ? 0 : patches[1] * token_bytes);
            } else if (valid) {
                valid = offset + length <= output_bytes(tile_rows);
            }
            if (!valid) fail("fused expert DMA does not match the model dimensions in " + path.string());
            ++patches[arg];
        }
        if (patches != std::array<size_t, 4>{slots, slots, slots, 3 * slots})
            fail("incomplete fused expert DMA coverage in " + path.string());
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
    }

    void patch(const std::array<size_t, slots>& ids) {
        auto* words = instruction.map<uint32_t*>();
        for (const auto& [word, slot] : up_fills) words[word] = static_cast<uint32_t>(ids[slot] * up_stride);
        for (const auto& [word, slot] : down_fills) words[word] = static_cast<uint32_t>(ids[slot] * down_stride);
        instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

struct CompactFormat {
    xrt::hw_context context;
    xrt::kernel kernel;
    std::vector<CompactStream> streams;
    std::unique_ptr<FusedExpertStream> fused;

    CompactFormat(xrt::device& device, const std::filesystem::path& root, const char* prefix, size_t rows,
                  bool iq4, bool grouped, const xrt::kernel* singleton = nullptr, bool shared_q8 = false,
                  bool with_fused = false, bool bfp = false) {
        const std::string name = std::string(prefix) + (iq4 ? "-iq4" : "-q8");
        if (singleton) {
            kernel = *singleton;
        } else {
            const xrt::xclbin image((root / (name + ".xclbin")).string());
            context = xrt::hw_context(device, device.register_xclbin(image));
            kernel = xrt::kernel(context, "MLIR_AIE");
        }
        const auto group = kernel.group_id(1);
        const bool split_scale = (singleton || shared_q8) && !iq4;
        streams.reserve(2);
        streams.emplace_back(device, group, root / (name + "-up.bin"), rows, width, iq4, grouped, width, split_scale, bfp);
        streams.emplace_back(device, group, root / (name + "-down.bin"), rows, expert_width, iq4, grouped, width, split_scale,
                             bfp);
        if (with_fused)
            fused = std::make_unique<FusedExpertStream>(device, group, root / (name + "-moe.bin"), iq4, split_scale,
                                                        rows / slots);
    }
};

struct SingletonStream {
    shared_dense::Shape shape;
    xrt::bo instruction;
    size_t count;

    SingletonStream(const xrt::device& device, uint32_t group, const std::filesystem::path& path, shared_dense::Shape role)
        : shape(role) {
        const auto words = read_stream(path);
        shape.one_input = shared_dense::one_input_stream(words);
        if (shape.iq4_columns)
            shared_dense::check_mixed_stream(words, shape);
        else
            shape.used = shared_dense::check_stream(words, {shape.weight_bytes(), shape.input_bytes(), shape.output_bytes()},
                                                    shape.last_bands, shape.bands, shape.one_input);
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
        instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

[[noreturn]] inline shared_dense::Shape& fail_shape(const std::string& message) { fail(message); }

struct SingletonDecode {
    xrt::hw_context context;
    xrt::kernel kernel;
    std::vector<SingletonStream> dense;
    std::vector<FusedExpertStream> fused;
    std::array<std::array<xrt::bo, 2>, layers> weights;
    std::vector<float> activation;

    SingletonDecode(xrt::device& device, const std::filesystem::path& root, const nlohmann::json& manifest,
                    const std::vector<size_t>& tiers) {
        nlohmann::json contract = {
            {"format", "inkling2-shared-split-q8"},
            {"image", "singleton-decode.xclbin"},
            {"experts", nlohmann::json::object()},
            {"attention", nlohmann::json::object()},
            {"dense", nlohmann::json::object()},
        };
        const bool moe = manifest.contains("gate_up_order");
        if (moe) contract["gate_up_order"] = "paired-v1";
        for (const std::string name : {"iq4-up", "iq4-down", "q8-up", "q8-down"})
            contract["experts"][name] = "singleton-" + name + ".bin";
        if (moe)
            for (const std::string name : {"iq4-moe", "q8-moe"})
                contract["experts"][name] = "singleton-" + name + ".bin";
        for (const auto tier : tiers)
            contract["attention"][std::to_string(tier)] = "singleton-attention-" + std::to_string(tier) + ".bin";
        for (const std::string name : {"fused", "output"})
            contract["dense"][name] = "singleton-" + name + ".bin";
        // The tier of static chunk records of a quantized K/V cache (manifest kv_cache static_chunks).
        if (manifest.contains("static_attention")) contract["static_attention"] = "singleton-static-attention.bin";
        // Tiers for one decode row with its bias in the query records (attention_layout::Attention::lined).
        if (const auto found = manifest.find("lined_attention"); found != manifest.end()) {
            if (!found->is_object() || found->empty() || !manifest.contains("static_attention"))
                fail("invalid lined attention tiers");
            for (const auto& [name, file] : found->items()) {
                const size_t chunks = std::stoul(name);
                if (std::to_string(chunks) != name || std::find(tiers.begin(), tiers.end(), chunks) == tiers.end())
                    fail("a lined attention tier needs the plain tier of its chunk count");
                contract["lined_attention"][name] = "singleton-lined-attention-" + name + ".bin";
                lined_attention.push_back(chunks);
            }
            std::sort(lined_attention.begin(), lined_attention.end());
        }
        // Lined tiers that go on to the output projection in the same launch (attention_layout::MergedTier).
        if (const auto found = manifest.find("merged_attention"); found != manifest.end()) {
            if (!found->is_object() || found->empty()) fail("invalid merged attention tiers");
            for (const auto& [name, file] : found->items()) {
                const size_t chunks = std::stoul(name);
                if (std::to_string(chunks) != name ||
                    std::find(lined_attention.begin(), lined_attention.end(), chunks) == lined_attention.end())
                    fail("a merged attention tier needs the lined tier of its chunk count");
                contract["merged_attention"][name] = "singleton-merged-attention-" + name + ".bin";
                merged_attention.push_back(chunks);
            }
            std::sort(merged_attention.begin(), merged_attention.end());
        }
        // The screening head in this image (manifest singleton_decode head, singleton_head below).
        if (manifest.contains("head")) contract["head"] = "singleton-head.bin";
        // A dense stream whose last column computes fewer bands (shared_dense::Shape::last_bands).
        auto fused_shape = shared_dense::fused, output_shape = shared_dense::output;
        if (const auto last = manifest.find("dense_last_bands"); last != manifest.end()) {
            for (const auto& [name, bands] : last->items()) {
                auto& shape = name == "fused" ? fused_shape : name == "output" ? output_shape
                                                                                : fail_shape("unknown dense stream " + name);
                const auto count = bands.get<size_t>();
                if (!count || count >= shape.bands) fail("invalid dense last-column band count");
                shape.last_bands = count;
            }
            contract["dense_last_bands"] = *last;
        }
        // The fused input with the attention gate's rows as IQ4_NL on its last columns (Shape::iq4_columns).
        // Test-only: INKLING2_TEST_Q8_GATE=1 keeps the Q8_0 stream and the file's gate.
        size_t gate_columns = 0;
        if (const auto found = manifest.find("fused_iq4_gate"); found != manifest.end()) {
            gate_columns = found->value("columns", size_t{0});
            if (!found->is_object() || found->size() != 2 || !gate_columns || gate_columns >= shared_dense::columns)
                fail("invalid IQ4_NL gate stream");
            contract["fused_iq4_gate"] = {{"stream", "singleton-fused-gate4.bin"}, {"columns", gate_columns}};
        }
        if (contract != manifest) fail("invalid Inkling 2 singleton decode manifest");
        iq4_gate = gate_columns && !std::getenv("INKLING2_TEST_Q8_GATE");

        const xrt::xclbin image((root / "singleton-decode.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        const auto group = kernel.group_id(1);
        dense.reserve(2);
        if (iq4_gate) {
            fused_shape.iq4_columns = gate_columns;
            dense.emplace_back(device, group, root / "singleton-fused-gate4.bin", fused_shape);
        } else {
            dense.emplace_back(device, group, root / "singleton-fused.bin", fused_shape);
        }
        dense.emplace_back(device, group, root / "singleton-output.bin", output_shape);
        if (moe) {
            fused.reserve(2);
            fused.emplace_back(device, group, root / "singleton-iq4-moe.bin", true, false, 1);
            fused.emplace_back(device, group, root / "singleton-q8-moe.bin", false, true, 1);
        }
        if (manifest.contains("head")) {
            const auto words = read_stream(root / "singleton-head.bin");
            head_count = words.size();
            head = xrt::bo(device, head_count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
            std::memcpy(head.map<void*>(), words.data(), head_count * sizeof(uint32_t));
            head.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
    }

    // The screening head's stream (designs/inkling2/shared_decode.py, HEAD_BANDS): each of the eight columns
    // projects 33 bands of 96 outputs on each of its four cores, 12,672 rows a column and half the padded
    // vocabulary a launch, from an IQ4_NL plane of the Q8_0 head; the decode context never changes for the head.
    xrt::bo head;
    size_t head_count = 0;
    // The chunk counts of the lined attention tiers, and of those that go on to the output projection.
    std::vector<size_t> lined_attention, merged_attention;
    // The attention gate runs as IQ4_NL (manifest fused_iq4_gate): dense[0] is the stream with IQ4_NL columns.
    bool iq4_gate = false;
};

namespace singleton_head {
constexpr size_t bands = 33, launches = 2;
constexpr size_t slot_rows = block_layout::worker_rows * bands * block_layout::tile_n;  // 12,672
constexpr size_t launch_rows = slots * slot_rows, rows = launches * launch_rows;      // 202,752
constexpr size_t tiles_k = width / block_layout::tile_k, tile_bytes = block_layout::tile_n * 18;
constexpr size_t slot_bytes = slot_rows / block_layout::tile_n * tiles_k * tile_bytes;
constexpr size_t launch_bytes = slots * slot_bytes, launch_stride = (launch_bytes + 4095) / 4096 * 4096;
constexpr size_t frame_values = block_layout::decode_tile_m * block_layout::tile_n;
constexpr size_t output_values = slots * block_layout::worker_rows * bands * frame_values;
static_assert(rows >= vocab);
} // namespace singleton_head

struct Head {
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo instruction;
    size_t count = 0;

    Head(xrt::device& device, const std::filesystem::path& root, const std::string& name, size_t rows,
         size_t weight_bytes = head_bytes, size_t output_rows = head_rows) {
        const auto words = read_stream(root / (name + ".bin"));
        const std::array<size_t, 3> bytes{weight_bytes, rows * width * sizeof(uint16_t), rows * output_rows * sizeof(float)};
        std::array<size_t, 3> covered{};
        size_t bd_write = 0;
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (words[i] == 1) bd_write = i;
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size() || !bd_write || words[bd_write + 2] + 4 != words[i + 6])
                fail("invalid Q8 head DMA patch");
            const size_t arg = words[i + 8], offset = words[i + 10];
            const size_t length = static_cast<size_t>(words[bd_write + 4]) * 4;
            if (arg >= covered.size() || words[i + 11] || offset != covered[arg] ||
                length == 0 || length > bytes[arg] - covered[arg])
                fail("Q8 head DMA does not match the model dimensions");
            covered[arg] += length;
        }
        if (covered != bytes) fail("incomplete Q8 head DMA coverage");

        const xrt::xclbin image((root / (name + ".xclbin")).string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, kernel.group_id(1));
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
        instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

namespace attention_layout {
constexpr size_t query_rows = 16, key_rows = 32, dim = 128, relative_dim = 16, strip = 64, extent = 1024;
constexpr size_t kv_heads = 8, group = 3, heads = kv_heads * group;
constexpr size_t q_width = heads * dim, kv_width = kv_heads * dim;
constexpr size_t query_words = (dim + relative_dim) * query_rows;
constexpr size_t query_bytes = 128 + 2 * query_words * sizeof(uint16_t);
constexpr size_t matrix_words = key_rows * dim, strip_words = relative_dim * strip;
constexpr size_t key_words = 2 * (matrix_words + strip_words);
constexpr size_t result_values = query_rows * (dim + 2);
// Quantized K/V cache (manifest kv_cache inkling2-kvq-v1): the decode and verify chunk record holds K and V
// codes (int8, or signed nibbles at 4 bits), a BF16 scale per 32 dims of each key for K then V, and the FP32
// row bias, padded to whole 1,280-byte frames. relative_attention.cc documents the layouts.
constexpr size_t q8_scale_blocks = 4, q8_scale_dims = dim / q8_scale_blocks, q8_frame = 1280;
constexpr size_t q8_query_at = 128, q8_query_scale_at = q8_query_at + 2 * 16 * 32 * sizeof(int16_t);
constexpr size_t q8_rows = 8;
// A lined launch (one decode row): the row's bias for the record's head, key_rows FP32 a chunk, from here in the
// query record (relative_attention.cc line_at); a record holds the lines of line_chunks chunks.
constexpr size_t q8_line_at = q8_query_scale_at + 64;
constexpr size_t line_chunks = (query_bytes - q8_line_at) / (key_rows * sizeof(float));
// A gated launch (a lined one that goes on to the output projection; designs/inkling2/gated_output.h): the row's
// gate factors for the record's head are the record's last bytes, 16 BF16 for each eight of the head's dims with
// the eight first, so the record has fewer lines.
constexpr size_t q8_gate_group = 16, q8_gate_at = query_bytes - dim / 8 * q8_gate_group * sizeof(uint16_t);
constexpr size_t gated_chunks = (q8_gate_at - q8_line_at) / (key_rows * sizeof(float));

struct KvRecord {
    int key_bits = 0, value_bits = 0;   // 0: BF16 words
    constexpr bool q8() const { return key_bits != 0; }
    constexpr size_t value_at() const { return key_rows * dim * static_cast<size_t>(key_bits) / 8; }
    constexpr size_t k_scale_at() const { return value_at() + key_rows * dim * static_cast<size_t>(value_bits) / 8; }
    constexpr size_t v_scale_at() const { return k_scale_at() + q8_scale_blocks * key_rows * 2; }
    constexpr size_t bias_at() const {
        return q8() ? v_scale_at() + q8_scale_blocks * key_rows * 2 : 2 * matrix_words * sizeof(uint16_t);
    }
    constexpr size_t bytes() const {
        return q8() ? (bias_at() + q8_rows * 3 * key_rows * sizeof(float) + q8_frame - 1) / q8_frame * q8_frame
                    : key_words * sizeof(uint16_t);
    }
    // A static record ends after the scales: its chunk lies past the relative extent of every row, so its bias
    // is zero and the kernel does not read one (query header word 8).
    constexpr size_t static_bytes() const { return (bias_at() + q8_frame - 1) / q8_frame * q8_frame; }
};
static_assert(KvRecord{8, 8}.bytes() == 12800 && KvRecord{4, 8}.bytes() == 10240 && KvRecord{4, 4}.bytes() == 7680);
static_assert(KvRecord{8, 8}.static_bytes() == 8960 && KvRecord{4, 4}.static_bytes() == 5120);
constexpr size_t shared_rows = 4, shared_frame = 4 * block_layout::tile_n;
constexpr size_t shared_frames = (result_values + shared_frame - 1) / shared_frame;
constexpr size_t shared_output_column = shared_rows * shared_frame * shared_frames;

size_t shared_query_stride(bool iq4) {
    const size_t frame = block_layout::tile_n * (iq4 ? 18 : 34);
    return (query_bytes + frame - 1) / frame * frame;
}

using QueryHeader = std::array<int32_t, 8>;

uint8_t* query_record(uint8_t* dst, size_t head, size_t stride, size_t rows_per_column) {
    return dst + (head / group * rows_per_column + head % group) * stride;
}

void pack_query(const Inkling2AttentionView& view, size_t token, size_t rows, const QueryHeader& header,
                uint8_t* dst, size_t stride, size_t rows_per_column) {
    constexpr float scale = 0.08838834764831844f; // 1/sqrt(128)
    std::memset(dst, 0, kv_heads * rows_per_column * stride);
    for (size_t head = 0; head < heads; ++head) {
        auto* record = query_record(dst, head, stride, rows_per_column);
        std::memcpy(record, header.data(), sizeof(header));
        auto* bias = reinterpret_cast<float*>(record + 64);
        auto* hi = reinterpret_cast<uint16_t*>(record + 128);
        auto* lo = hi + query_words;
        for (size_t row = 0; row < rows; ++row) {
            const size_t at = (token + row) * heads + head;
            bias[row] = view.sinks[at];
            for (size_t d = 0; d < dim + relative_dim; ++d) {
                const float x = d < dim ? view.query[at * dim + d] * scale
                                        : view.relative[at * relative_dim + d - dim];
                const size_t lane = d * query_rows + row;
                hi[lane] = f32_to_bf16(x);
                lo[lane] = f32_to_bf16(x - bf16_to_f32(hi[lane]));
            }
        }
    }
}

// Row queries of a Q8 K/V image: int16 Q with one power-of-two scale per row, and the sinks.
// The header of every head's query record: the tile's key range, the head in its group and whether the
// tile's chunks are static records.
void pack_query_header_q8(const QueryHeader& header, bool fixed, uint8_t* dst, size_t stride, size_t rows_per_column,
                          bool lined = false, bool gated = false) {
    for (size_t head = 0; head < heads; ++head) {
        auto* record = query_record(dst, head, stride, rows_per_column);
        QueryHeader own = header;
        own[5] = static_cast<int32_t>(head % group);
        std::memcpy(record, own.data(), sizeof(own));
        // Words 8 to 10: static chunks, the bias in the record's lines, and a gated launch. The image's head cores
        // read word 10 after every attention launch, so every header writes it.
        const std::array<int32_t, 3> flags{fixed, lined, gated};
        std::memcpy(record + sizeof(own), flags.data(), sizeof(flags));
    }
}

void pack_query_q8(const Inkling2AttentionView& view, size_t token, size_t rows, const QueryHeader& header,
                   bool fixed, uint8_t* dst, size_t stride, size_t rows_per_column, bool lined = false,
                   bool gated = false) {
    constexpr float scale = 0.08838834764831844f; // 1/sqrt(128)
    // A record's header, sinks, codes and row scales. The kernel reads nothing else of it but the lines of a lined
    // launch and the factors of a gated one, which the caller writes, and the buffer's other bytes (the fourth
    // core's stripe) are never read.
    for (size_t head = 0; head < heads; ++head) std::memset(query_record(dst, head, stride, rows_per_column), 0, q8_line_at);
    pack_query_header_q8(header, fixed, dst, stride, rows_per_column, lined, gated);
    for (size_t head = 0; head < heads; ++head) {
        auto* record = query_record(dst, head, stride, rows_per_column);
        auto* sinks = reinterpret_cast<float*>(record + 64);
        auto* codes = reinterpret_cast<int16_t*>(record + q8_query_at);
        auto* scales = reinterpret_cast<float*>(record + q8_query_scale_at);
        for (size_t row = 0; row < rows; ++row) {
            const size_t at = (token + row) * heads + head;
            const float* q = view.query + at * dim;
            sinks[row] = view.sinks[at];
            float peak = 0;
            for (size_t d = 0; d < dim; ++d) peak = std::max(peak, std::fabs(q[d]));
            peak *= scale;
            if (!(peak > 0) || !std::isfinite(peak)) continue;
            int exponent;
            std::frexp(peak, &exponent);
            const float up = std::ldexp(scale, 15 - exponent);
            scales[row] = std::ldexp(1.0f, exponent - 15);
            auto* tile = codes + row / 4 * 16 * 32 + row % 4 * 8;
            for (size_t d = 0; d < dim; ++d)
                tile[d / 8 * 32 + d % 8] =
                    static_cast<int16_t>(std::clamp(std::nearbyint(q[d] * up), -32767.0f, 32767.0f));
        }
    }
}

template <bool Shared>
void merge_attention_tile(const float* partial, size_t token, size_t rows, float* out, float* peaks, float* masses,
                          bool q8 = false) {
    static_assert(shared_frame % dim == 0);
    constexpr size_t state_offset = query_rows * dim;
    static_assert(state_offset % shared_frame + query_rows * 2 <= shared_frame);
    for (size_t head = 0; head < heads; ++head) {
        const auto* head_data = Shared
            ? partial + head / group * shared_output_column + head % group * shared_frame
            : partial + head * result_values;
        // Shared frames interleave the four worker rows in a column.
        const auto result_at = [head_data](size_t offset) {
            if constexpr (Shared)
                offset += (offset / shared_frame) * shared_frame * (shared_rows - 1);
            return head_data + offset;
        };
        const auto* state = result_at(state_offset);
        for (size_t row = 0; row < rows; ++row) {
            const float peak = state[row], mass = state[query_rows + row];
            if (mass <= 0) continue;
            const size_t lane = (token + row) * heads + head;
            const float merged = masses[lane] ? std::max(peaks[lane], peak) : peak;
            const float old_scale = masses[lane] ? std::exp(peaks[lane] - merged) : 0.0f;
            const float new_scale = std::exp(peak - merged);
            auto* dest = out + lane * dim;
            if (q8) {
                // Sums [row tile][d tile][4 rows x 8 d].
                for (size_t d = 0; d < dim; d += 8) {
                    const auto* numerator = result_at((row / 4 * 16 + d / 8) * 32 + row % 4 * 8);
                    for (size_t j = 0; j < 8; ++j)
                        dest[d + j] = old_scale * dest[d + j] + new_scale * numerator[j];
                }
            } else {
                const auto* numerator = result_at(row * dim);
                for (size_t d = 0; d < dim; ++d)
                    dest[d] = old_scale * dest[d] + new_scale * numerator[d];
            }
            peaks[lane] = merged;
            masses[lane] = old_scale * masses[lane] + new_scale * mass;
        }
    }
}

#if defined(__AVX2__) && defined(_OPENMP)
bool stream_old_kv(const Inkling2AttentionView& view, size_t query, size_t first,
                   size_t end, size_t chunks, uint16_t* dst, const inkling_wide_bfp::KeyCache* archive) {
    constexpr size_t min_chunks = 128;
    if (chunks < min_chunks || view.window || view.ring || end <= first || end > view.position ||
        end - first != chunks * key_rows || query < end - 1 || query - (end - 1) < extent ||
        reinterpret_cast<std::uintptr_t>(dst) % 64 != 0)
        return false;

    // Complete, cached old ranges leave the relative-position stripe untouched.
#pragma omp parallel
    {
#pragma omp for schedule(static) nowait
        for (long long chunk = 0; chunk < static_cast<long long>(chunks); ++chunk) {
            const size_t at = first + static_cast<size_t>(chunk) * key_rows;
            for (size_t head = 0; head < kv_heads; ++head) {
                auto* out = dst + (head * chunks + chunk) * key_words;
                const size_t source = at * kv_width + head * dim;
                const bool restored = archive && archive->restore_head_frame(view.visit, head, at, out);
                const auto* keys = view.cached_key + source;
                const auto* values = view.cached_value + source;
                for (size_t row = 0; row < key_rows; ++row) {
                    for (size_t d = 0; d < dim; d += 16) {
                        auto* to = out + row * dim + d;
                        const size_t offset = row * kv_width + d;
                        if (!restored) _mm256_stream_si256(reinterpret_cast<__m256i*>(to),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + offset)));
                        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + matrix_words),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + offset)));
                    }
                }
            }
        }
        // Every writer must finish its stores before the caller syncs the BO.
        _mm_sfence();
    }
    return true;
}
#endif

void pack_kv(const Inkling2AttentionView& view, const std::vector<uint16_t>& table, size_t query, size_t first,
             size_t end, size_t chunks, uint16_t* dst, const inkling_wide_bfp::KeyCache* archive) {
#if defined(__AVX2__) && defined(_OPENMP)
    if (stream_old_kv(view, query, first, end, chunks, dst, archive)) return;
#endif
    for (size_t at = first; at < end; at += key_rows) {
        const size_t chunk = (at - first) / key_rows;
        const size_t real = std::min(end - at, key_rows);
        const int distance = static_cast<int>(query) - static_cast<int>(at + key_rows - 1);
        const bool relative = distance < static_cast<int>(extent);
        std::array<uint16_t, 2 * strip_words> bias{};
        if (relative) {
            constexpr size_t table_words = extent * relative_dim;
            const int lo = std::max(distance, 0);
            const int hi = std::min(static_cast<int>(extent), distance + static_cast<int>(key_rows + query_rows - 1));
            for (int i = lo; i < hi; ++i) {
                for (size_t d = 0; d < relative_dim; ++d) {
                    const size_t to = d * strip + static_cast<size_t>(i - distance);
                    bias[to] = table[i * relative_dim + d];
                    bias[strip_words + to] = table[table_words + i * relative_dim + d];
                }
            }
        }
        for (size_t head = 0; head < kv_heads; ++head) {
            auto* block = dst + (head * chunks + chunk) * key_words;
            const bool restored = archive && archive->restore_head_frame(view.visit, head, at, block);
            for (size_t key = at; key < at + real; ++key) {
                const auto* k = view.pending_key;
                const auto* v = view.pending_value;
                size_t index;
                if (key < view.position) {
                    k = view.cached_key;
                    v = view.cached_value;
                    index = view.ring ? key % view.ring : key;
                } else {
                    index = key - view.position;
                }
                index = index * kv_width + head * dim;
                const size_t local = (key - at) * dim;
                if (!restored) std::copy_n(k + index, dim, block + local);
                std::copy_n(v + index, dim, block + matrix_words + local);
            }
            std::fill(block + real * dim, block + matrix_words, uint16_t{0});
            std::fill(block + matrix_words + real * dim, block + 2 * matrix_words, uint16_t{0});
            if (relative) std::copy(bias.begin(), bias.end(), block + 2 * matrix_words);
        }
    }
}

// The kernel returns before it reads a chunk that starts at or after the key end.
constexpr size_t used_chunks(size_t first, size_t end) { return (end - first + key_rows - 1) / key_rows; }

// A row's bias for head `h` over the chunk at key `at`, from the row's line (view.bias_lines): masked keys at
// -1e30, keys at a distance of the relative extent or more at 0.
inline void line_bias(const Inkling2AttentionView& view, size_t q, size_t row, size_t h, size_t at, size_t end,
                      float* out) {
    constexpr float hidden = -1.0e30f;
    // The row's line for this head, farthest distance first: a chunk's visible keys are one run of it.
    const float* line = view.bias_lines + (row * heads + h) * extent;
    size_t low = at;
    const size_t high = std::min({at + key_rows, end, q + 1});
    if (view.window && q + 1 > view.window) low = std::max(low, q + 1 - view.window);
    std::fill_n(out, key_rows, hidden);
    if (low >= high) return;
    // Keys at a distance of `extent` or more have no bias.
    const size_t near = q + 1 > extent ? std::max(low, q + 1 - extent) : low;
    if (near > low) std::fill_n(out + (low - at), std::min(near, high) - low, 0.0f);
    if (near < high) std::copy_n(line + (extent - 1 - (q - near)), high - near, out + (near - at));
}

// FP32 relative bias [row][head in group][key] of one decode/verify chunk, with masked keys at -1e30.
inline void pack_row_bias(const Inkling2AttentionView& view, size_t query, size_t rows, size_t at, size_t end,
                          size_t head, float* bias) {
    constexpr float hidden = -1.0e30f;
    const size_t row0 = query - view.position;
    for (size_t r = 0; r < rows; ++r) {
        const size_t q = query + r;
        for (size_t g = 0; g < group; ++g) {
            const size_t h = head * group + g;
            const float* rel = view.relative + ((row0 + r) * heads + h) * relative_dim;
            float* out = bias + (r * group + g) * key_rows;
            if (view.bias_lines) {
                line_bias(view, q, row0 + r, h, at, end, out);
                continue;
            }
#ifdef __AVX2__
            static_assert(relative_dim == 16);
            const __m256 low = _mm256_loadu_ps(rel), high = _mm256_loadu_ps(rel + 8);
#endif
            for (size_t j = 0; j < key_rows; ++j) {
                const size_t key = at + j;
                const bool visible = key < end && key <= q && (!view.window || key + view.window > q);
                float value = hidden;
                if (visible) {
                    value = 0.0f;
                    if (q - key < extent) {
                        const float* t = view.table + (q - key) * relative_dim;
#ifdef __AVX2__
                        // One order for every row of every route: decode and verify rows both come through here.
                        const __m256 sum = _mm256_fmadd_ps(high, _mm256_loadu_ps(t + 8),
                                                           _mm256_mul_ps(low, _mm256_loadu_ps(t)));
                        const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
                        const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
                        value = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
#else
                        for (size_t d = 0; d < relative_dim; ++d) value += rel[d] * t[d];
#endif
                    }
                }
                out[j] = value;
            }
        }
    }
}

// Decode and verify records (at most 8 rows): K transposed, V, then FP32 bias [row][head in group][key]
// with masked keys at -1e30. The kernel needs no relative strip in this mode.
void pack_kv_rows(const Inkling2AttentionView& view, size_t query, size_t rows, size_t first, size_t end,
                  size_t chunks, uint16_t* dst) {
    const size_t used = used_chunks(first, end);
#pragma omp parallel for schedule(static)
    for (long long item = 0; item < static_cast<long long>(used * kv_heads); ++item) {
        const size_t chunk = static_cast<size_t>(item) / kv_heads, head = static_cast<size_t>(item) % kv_heads;
        const size_t at = first + chunk * key_rows;
        auto* block = dst + (head * chunks + chunk) * key_words;
        auto* keys_t = block;
        auto* values = block + matrix_words;
        auto* bias = reinterpret_cast<float*>(block + 2 * matrix_words);
        std::array<const uint16_t*, key_rows> key_rows_src{};
        for (size_t j = 0; j < key_rows; ++j) {
            const size_t key = at + j;
            if (key >= end) {
                std::fill_n(values + j * dim, dim, uint16_t{0});
                continue;
            }
            const uint16_t* k = view.pending_key;
            const uint16_t* v = view.pending_value;
            size_t index;
            if (key < view.position) {
                k = view.cached_key;
                v = view.cached_value;
                index = view.ring ? key % view.ring : key;
            } else {
                index = key - view.position;
            }
            index = index * kv_width + head * dim;
            key_rows_src[j] = k + index;
            std::copy_n(v + index, dim, values + j * dim);
        }
        static const std::array<uint16_t, dim> zero_row{};
        for (auto& row : key_rows_src)
            if (!row) row = zero_row.data();
#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
        // 8x8 blocks of 16-bit words through three unpack rounds.
        for (size_t j0 = 0; j0 < key_rows; j0 += 8)
            for (size_t d0 = 0; d0 < dim; d0 += 8) {
                __m128i r[8];
                for (size_t i = 0; i < 8; ++i)
                    r[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key_rows_src[j0 + i] + d0));
                const __m128i a0 = _mm_unpacklo_epi16(r[0], r[1]), a1 = _mm_unpackhi_epi16(r[0], r[1]);
                const __m128i a2 = _mm_unpacklo_epi16(r[2], r[3]), a3 = _mm_unpackhi_epi16(r[2], r[3]);
                const __m128i a4 = _mm_unpacklo_epi16(r[4], r[5]), a5 = _mm_unpackhi_epi16(r[4], r[5]);
                const __m128i a6 = _mm_unpacklo_epi16(r[6], r[7]), a7 = _mm_unpackhi_epi16(r[6], r[7]);
                const __m128i b0 = _mm_unpacklo_epi32(a0, a2), b1 = _mm_unpackhi_epi32(a0, a2);
                const __m128i b2 = _mm_unpacklo_epi32(a1, a3), b3 = _mm_unpackhi_epi32(a1, a3);
                const __m128i b4 = _mm_unpacklo_epi32(a4, a6), b5 = _mm_unpackhi_epi32(a4, a6);
                const __m128i b6 = _mm_unpacklo_epi32(a5, a7), b7 = _mm_unpackhi_epi32(a5, a7);
                const __m128i c[8] = {_mm_unpacklo_epi64(b0, b4), _mm_unpackhi_epi64(b0, b4),
                                      _mm_unpacklo_epi64(b1, b5), _mm_unpackhi_epi64(b1, b5),
                                      _mm_unpacklo_epi64(b2, b6), _mm_unpackhi_epi64(b2, b6),
                                      _mm_unpacklo_epi64(b3, b7), _mm_unpackhi_epi64(b3, b7)};
                for (size_t i = 0; i < 8; ++i)
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(keys_t + (d0 + i) * key_rows + j0), c[i]);
            }
#else
        for (size_t d = 0; d < dim; ++d)
            for (size_t j = 0; j < key_rows; ++j) keys_t[d * key_rows + j] = key_rows_src[j][d];
#endif
        pack_row_bias(view, query, rows, at, end, head, bias);
    }
}

// One decode/verify key slot: K into column j of the transposed block and V into row j. Keys at or past
// end are zero, as pack_kv_rows writes them.
inline void pack_kv_slot(const Inkling2AttentionView& view, size_t key, size_t end, size_t head, size_t j,
                         uint16_t* block) {
    auto* keys_t = block;
    auto* values = block + matrix_words;
    if (key >= end) {
        std::fill_n(values + j * dim, dim, uint16_t{0});
        for (size_t d = 0; d < dim; ++d) keys_t[d * key_rows + j] = 0;
        return;
    }
    const uint16_t* k = view.pending_key;
    const uint16_t* v = view.pending_value;
    size_t index;
    if (key < view.position) {
        k = view.cached_key;
        v = view.cached_value;
        index = view.ring ? key % view.ring : key;
    } else {
        index = key - view.position;
    }
    index = index * kv_width + head * dim;
    std::copy_n(v + index, dim, values + j * dim);
    for (size_t d = 0; d < dim; ++d) keys_t[d * key_rows + j] = k[index + d];
}

// Code `at` of a K or V plane: an int8, or at 4 bits a signed nibble, the even code in the low half of its byte.
inline void put_code(uint8_t* plane, size_t at, int bits, long code) {
    if (bits == 8) {
        plane[at] = static_cast<uint8_t>(static_cast<int8_t>(code));
        return;
    }
    const unsigned shift = (at & 1) * 4;
    plane[at / 2] = static_cast<uint8_t>((plane[at / 2] & ~(15u << shift)) | ((static_cast<unsigned long>(code) & 15u) << shift));
}

// One key slot of a quantized record: the codes of K (keys as lanes) and V, and their four scales each. A
// cached or pending word is the BF16 rounding of code * scale (inkling2_host.cpp encode_kv), so the division
// recovers the code. Keys at or past end are zero.
inline void pack_kv_slot_q8(const Inkling2AttentionView& view, size_t key, size_t end, size_t head, size_t j,
                            uint8_t* block, KvRecord record) {
    auto* k_codes = block;
    auto* v_codes = block + record.value_at();
    auto* k_scales = reinterpret_cast<uint16_t*>(block + record.k_scale_at());
    auto* v_scales = reinterpret_cast<uint16_t*>(block + record.v_scale_at());
    const size_t key_tile = j / 8, lane = j % 8;
    if (key >= end) {
        for (size_t b = 0; b < q8_scale_blocks; ++b) k_scales[b * key_rows + j] = v_scales[b * key_rows + j] = 0;
        for (size_t d = 0; d < dim; ++d) {
            put_code(k_codes, (key_tile * 16 + d / 8) * 64 + d % 8 * 8 + lane, record.key_bits, 0);
            put_code(v_codes, (d / 8 * 4 + key_tile) * 64 + lane * 8 + d % 8, record.value_bits, 0);
        }
        return;
    }
    const uint16_t *k = view.pending_key, *v = view.pending_value;
    const uint16_t *ks = view.pending_key_scale, *vs = view.pending_value_scale;
    size_t index;
    if (key < view.position) {
        k = view.cached_key;
        v = view.cached_value;
        ks = view.cached_key_scale;
        vs = view.cached_value_scale;
        index = view.ring ? key % view.ring : key;
    } else {
        index = key - view.position;
    }
    const size_t scale_at = index * (kv_width / q8_scale_dims) + head * q8_scale_blocks;
    index = index * kv_width + head * dim;
    for (size_t b = 0; b < q8_scale_blocks; ++b) {
        k_scales[b * key_rows + j] = ks[scale_at + b];
        v_scales[b * key_rows + j] = vs[scale_at + b];
        const float k_scale = bf16_to_f32(ks[scale_at + b]), v_scale = bf16_to_f32(vs[scale_at + b]);
        const float k_inv = k_scale > 0 ? 1.0f / k_scale : 0.0f, v_inv = v_scale > 0 ? 1.0f / v_scale : 0.0f;
        for (size_t d = b * q8_scale_dims; d < (b + 1) * q8_scale_dims; ++d) {
            put_code(k_codes, (key_tile * 16 + d / 8) * 64 + d % 8 * 8 + lane, record.key_bits,
                     std::lrint(bf16_to_f32(k[index + d]) * k_inv));
            put_code(v_codes, (d / 8 * 4 + key_tile) * 64 + lane * 8 + d % 8, record.value_bits,
                     std::lrint(bf16_to_f32(v[index + d]) * v_inv));
        }
    }
}

void pack_kv_rows_q8(const Inkling2AttentionView& view, size_t query, size_t rows, size_t first, size_t end,
                     size_t chunks, uint8_t* dst, KvRecord record) {
    const size_t used = used_chunks(first, end);
#pragma omp parallel for schedule(static)
    for (long long item = 0; item < static_cast<long long>(used * kv_heads); ++item) {
        const size_t chunk = static_cast<size_t>(item) / kv_heads, head = static_cast<size_t>(item) % kv_heads;
        const size_t at = first + chunk * key_rows;
        auto* block = dst + (head * chunks + chunk) * record.bytes();
        for (size_t j = 0; j < key_rows; ++j) pack_kv_slot_q8(view, at + j, end, head, j, block, record);
        pack_row_bias(view, query, rows, at, end, head, reinterpret_cast<float*>(block + record.bias_at()));
    }
}

// The static records of committed keys first to first + chunks * key_rows: codes and scales, no bias.
void pack_kv_static(const Inkling2AttentionView& view, size_t first, size_t chunks, uint8_t* dst, KvRecord record) {
    const size_t end = first + chunks * key_rows;
#pragma omp parallel for schedule(static)
    for (long long item = 0; item < static_cast<long long>(chunks * kv_heads); ++item) {
        const size_t chunk = static_cast<size_t>(item) / kv_heads, head = static_cast<size_t>(item) % kv_heads;
        auto* block = dst + (head * chunks + chunk) * record.static_bytes();
        for (size_t j = 0; j < key_rows; ++j) pack_kv_slot_q8(view, first + chunk * key_rows + j, end, head, j, block, record);
    }
}

// Decode and verify kept in a resident K/V buffer: committed keys are packed once, and only keys at or past
// the committed end, the pending rows and the bias of non-static chunks are rewritten. A static chunk lies more
// than the relative extent before every query of a full-attention visit, so its bias is 0 for every row and
// stays 0. Returns the first chunk this call changed (used when nothing changed). Every byte the kernel reads
// equals what pack_kv_rows writes for the same call.
// `zeros` is the tile's run of slots known to hold zeros, [from, to): a decode step then packs its new keys
// and leaves the unused slots of the last chunk alone, where it used to write them again for every token.
// `with_bias` false (a lined launch, whose bias is in the query records): the records' bias is left as it is,
// stale, and the next call with it writes every live chunk's again; the static chunks stay as that call left them.
size_t pack_kv_rows_resident(const Inkling2AttentionView& view, size_t query, size_t rows, size_t first, size_t end,
                             size_t chunks, uint8_t* dst, size_t& packed, size_t& static_chunks, size_t max_rows,
                             KvRecord record, std::array<size_t, 2>& zeros, bool with_bias = true) {
    const auto block_at = [&](size_t head, size_t chunk) { return dst + (head * chunks + chunk) * record.bytes(); };
    const auto bias_at = [&](size_t head, size_t chunk) {
        return reinterpret_cast<float*>(block_at(head, chunk) + record.bias_at());
    };
    const size_t used = used_chunks(first, end);
    const size_t committed = std::min(std::max(view.position, first), end) - first;
    const size_t start = std::min(packed, committed);
    const auto settle = [&](size_t from) {
        size_t fixed = from;
        if (!view.window)
            while (fixed < used && first + (fixed + 1) * key_rows <= std::min(end, view.position) &&
                   first + (fixed + 1) * key_rows - 1 + extent <= query)
                ++fixed;
        return fixed;
    };
    if (!start) {
        // A new tile: the vectorized full pack, then zero every row of the static chunks' bias.
        if (record.q8()) pack_kv_rows_q8(view, query, rows, first, end, chunks, dst, record);
        else pack_kv_rows(view, query, rows, first, end, chunks, reinterpret_cast<uint16_t*>(dst));
        packed = committed;
        static_chunks = settle(0);
        for (size_t chunk = 0; chunk < static_chunks; ++chunk)
            for (size_t head = 0; head < kv_heads; ++head)
                std::fill_n(bias_at(head, chunk), max_rows * group * key_rows, 0.0f);
        zeros = {std::min(end - first, used * key_rows), used * key_rows};
        return 0;
    }
    size_t lowest = std::min(static_chunks, start / key_rows);
    // Keys from the old committed end to the last used slot: committed keys, pending rows, then zeros where the
    // tile does not hold them yet.
    const size_t slots_used = used * key_rows, keys = std::min(end - first, slots_used);
    const auto pack_slots = [&](size_t from, size_t to) {
        if (from >= to) return;
#pragma omp parallel for schedule(static) if ((to - from) * kv_heads >= 4096)
        for (long long item = 0; item < static_cast<long long>((to - from) * kv_heads); ++item) {
            const size_t slot = from + static_cast<size_t>(item) / kv_heads, head = static_cast<size_t>(item) % kv_heads;
            auto* block = block_at(head, slot / key_rows);
            if (record.q8()) pack_kv_slot_q8(view, first + slot, end, head, slot % key_rows, block, record);
            else pack_kv_slot(view, first + slot, end, head, slot % key_rows, reinterpret_cast<uint16_t*>(block));
        }
    };
    pack_slots(start, std::max(start, keys));
    pack_slots(std::max(start, keys), std::min(std::max(zeros[0], keys), slots_used));
    pack_slots(std::max({zeros[1], keys, start}), slots_used);
    zeros = {keys, std::max(slots_used, zeros[1])};
    packed = committed;
    if (!with_bias) return std::min(used, start / key_rows);
    const size_t fixed = settle(static_chunks);
    const size_t live = used - static_chunks;
    // A decode row's bias is about 20 us of work for the whole tile: three threads (a block's rows, more).
    // Test-only: INKLING2_TEST_SERIAL_ATTENTION_HOST=1 keeps one thread for a decode row.
    static const bool serial_bias = std::getenv("INKLING2_TEST_SERIAL_ATTENTION_HOST") != nullptr;
    const int bias_threads = live * kv_heads * rows >= 1024 ? 0 : serial_bias ? 1 : 3;
#pragma omp parallel for schedule(static) num_threads(bias_threads ? bias_threads : omp_get_max_threads())
    for (long long item = 0; item < static_cast<long long>(live * kv_heads); ++item) {
        const size_t chunk = static_chunks + static_cast<size_t>(item) / kv_heads;
        const size_t head = static_cast<size_t>(item) % kv_heads;
        auto* bias = bias_at(head, chunk);
        if (chunk < fixed) std::fill_n(bias, max_rows * group * key_rows, 0.0f);
        else pack_row_bias(view, query, rows, first + chunk * key_rows, end, head, bias);
    }
    if (live) lowest = std::min(lowest, static_chunks);
    static_chunks = fixed;
    return lowest;
}

struct Tier {
    size_t chunks, count;
    xrt::bo insts;

    // `record_read`: the bytes of each chunk record that the stream reads when it leaves the record's end in DDR
    // (a lined tier), 0 for all of it.
    Tier(xrt::device& device, uint32_t dma_group, const std::filesystem::path& path, size_t capacity,
         size_t query_column, size_t output_column, size_t record_bytes, size_t record_read = 0)
        : chunks(capacity) {
        const auto words = read_stream(path);
        const std::array<size_t, 3> per_column{query_column, chunks * record_bytes,
                                               output_column * sizeof(float)};
        const std::array<size_t, 3> transfer{query_column, chunks * (record_read ? record_read : record_bytes),
                                             output_column * sizeof(float)};
        std::array<size_t, 3> covered{};
        size_t bd = 0;
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (words[i] == 1) bd = i;
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size() || !bd || words[bd + 2] + 4 != words[i + 6])
                fail("invalid relative attention DMA patch");
            const size_t arg = words[i + 8];
            if (arg >= covered.size() || words[i + 11] || words[i + 10] != covered[arg] * per_column[arg] ||
                static_cast<size_t>(words[bd + 4]) * 4 != transfer[arg])
                fail("relative attention DMA does not match the tier capacity");
            ++covered[arg];
        }
        if (covered != std::array<size_t, 3>{kv_heads, kv_heads, kv_heads}) fail("incomplete attention stream");
        count = words.size();
        insts = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, dma_group);
        std::memcpy(insts.map<void*>(), words.data(), count * sizeof(uint32_t));
        insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

// A lined tier that goes on to the output projection in the same launch (designs/inkling2/shared_decode.py
// `merged`): its buffers are the query records, the chunk records, the projection's weights, and the projection's
// sums followed by the attention's result frames, which the stream reads back as the projection's input.
struct MergedTier {
    size_t chunks, count;
    xrt::bo insts;

    static size_t sums_bytes(const shared_dense::Shape& shape) { return shape.output_bytes(); }
    static size_t output_bytes(const shared_dense::Shape& shape, size_t output_column) {
        return sums_bytes(shape) + kv_heads * output_column * sizeof(float);
    }

    MergedTier(xrt::device& device, uint32_t dma_group, const std::filesystem::path& path, size_t capacity,
               size_t query_column, size_t output_column, size_t record_bytes, size_t record_read,
               const shared_dense::Shape& shape)
        : chunks(capacity) {
        const auto words = read_stream(path);
        const size_t weight_column = shape.weight_bytes() / shared_dense::columns;
        const size_t sum_column = sums_bytes(shape) / shared_dense::columns;
        const size_t frames_at = sums_bytes(shape), frames_column = output_column * sizeof(float);
        const size_t input_bytes = block_layout::input_bytes(shared_dense::activations, shape.inputs);
        size_t queries = 0, records = 0, weights = 0, frames = 0, sums = 0, inputs = 0, bd = 0;
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (stream_patch::op_len(words[i]) > words.size() - i) fail("truncated merged attention stream");
            if (words[i] == 1) bd = i;
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size() || !bd || words[bd + 2] + 4 != words[i + 6] || words[i + 11])
                fail("invalid merged attention DMA patch");
            const size_t arg = words[i + 8], offset = words[i + 10];
            const size_t length = static_cast<size_t>(words[bd + 4]) * 4;
            bool valid = false;
            if (arg == 0) valid = offset == queries++ * query_column && length == query_column;
            else if (arg == 1) valid = offset == records++ * chunks * record_bytes && length == chunks * record_read;
            else if (arg == 2) valid = offset == weights++ * weight_column && length == weight_column;
            else if (arg == 3 && length == frames_column) valid = offset == frames_at + frames++ * frames_column;
            // Every column of the projection reads the heads' first frames, from the start of the frames.
            else if (arg == 3 && length == input_bytes) valid = offset == frames_at && ++inputs;
            else if (arg == 3) valid = offset == sums++ * sum_column && length == sum_column;
            if (!valid) fail("merged attention DMA does not match the tier and the output projection");
        }
        if (queries != kv_heads || records != kv_heads || frames != kv_heads || weights != shape.used ||
            sums != weights || inputs != weights || shape.last_bands || !shape.one_input ||
            input_bytes != heads * q8_frame || shape.inputs != q_width)
            fail("incomplete merged attention stream");
        count = words.size();
        insts = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, dma_group);
        std::memcpy(insts.map<void*>(), words.data(), count * sizeof(uint32_t));
        insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

struct Attention {
    struct Mode {
        xrt::kernel kernel;
        std::vector<Tier> tiers;
        size_t stride, rows_per_column, output_column;
    };
    using DecodeFormats = std::array<std::unique_ptr<CompactFormat>, 2>;

    bool shared, singleton;
    xrt::hw_context context;
    std::array<Mode, 2> modes;
    xrt::bo query, kv, result;
    std::vector<uint8_t> packed_queries;
    std::array<std::vector<uint16_t>, layers> table;
    // A layer's relative table by dimension with the farthest distance first, [16][1024], and the bias lines of
    // the rows of one call.
    std::array<std::vector<float>, layers> columns;
    std::vector<float> lines;

    // For each of the view's rows and heads, the relative bias at every distance, farthest first (the order of
    // the keys): line = table x relative, added a dimension at a time over all distances (the same order for a
    // row alone and in a block).
    const float* bias_lines(const Inkling2AttentionView& view) {
        auto& by_dim = columns.at(view.layer);
        if (by_dim.empty()) {
            by_dim.resize(relative_dim * extent);
            for (size_t d = 0; d < relative_dim; ++d)
                for (size_t distance = 0; distance < extent; ++distance)
                    by_dim[d * extent + (extent - 1 - distance)] = view.table[distance * relative_dim + d];
        }
        lines.resize(view.rows * heads * extent);
        // Three threads for a decode row's 24 lines (about 25 us of work); each line is computed as alone.
        // Test-only: INKLING2_TEST_SERIAL_ATTENTION_HOST=1 keeps one thread.
        static const bool serial = std::getenv("INKLING2_TEST_SERIAL_ATTENTION_HOST") != nullptr;
#pragma omp parallel for schedule(static) num_threads(3) if (!serial)
        for (long long index = 0; index < static_cast<long long>(view.rows * heads); ++index) {
            const size_t line = static_cast<size_t>(index);
            const float* rel = view.relative + line * relative_dim;
            float* out = lines.data() + line * extent;
#ifdef __AVX2__
            static_assert(extent % 8 == 0);
            for (size_t at = 0; at < extent; at += 8) {
                __m256 sum = _mm256_mul_ps(_mm256_set1_ps(rel[0]), _mm256_loadu_ps(by_dim.data() + at));
                for (size_t d = 1; d < relative_dim; ++d)
                    sum = _mm256_fmadd_ps(_mm256_set1_ps(rel[d]), _mm256_loadu_ps(by_dim.data() + d * extent + at), sum);
                _mm256_storeu_ps(out + at, sum);
            }
#else
            for (size_t slot = 0; slot < extent; ++slot) {
                float sum = 0;
                for (size_t d = 0; d < relative_dim; ++d) sum += rel[d] * by_dim[d * extent + slot];
                out[slot] = sum;
            }
#endif
        }
        return lines.data();
    }

    KvRecord record;
    // Static chunk records of a quantized cache: one launch walks static_tier->chunks of them.
    std::unique_ptr<Tier> static_tier;
    // Tiers for one decode row with its bias in the query records (manifest singleton_decode lined_attention).
    std::vector<Tier> lined;
    // Those that go on to the output projection (manifest singleton_decode merged_attention), and their output.
    std::vector<MergedTier> merged;
    xrt::bo merged_result;

    const Tier* lined_for(size_t tier_chunks) const {
        for (const auto& tier : lined)
            if (tier.chunks == tier_chunks) return &tier;
        return nullptr;
    }

    const MergedTier* merged_for(size_t tier_chunks) const {
        for (const auto& tier : merged)
            if (tier.chunks == tier_chunks) return &tier;
        return nullptr;
    }

    Attention(xrt::device& device, const std::filesystem::path& root, const std::vector<size_t>& chunks,
              const DecodeFormats* decode, bool unified, KvRecord format, size_t static_chunks,
              const std::vector<size_t>& lined_chunks = {}, const std::vector<size_t>& merged_chunks = {},
              const shared_dense::Shape* output = nullptr)
        : shared(decode != nullptr), singleton(unified), record(format) {
        if (!shared) {
            const xrt::xclbin image((root / "relative-attention.xclbin").string());
            context = xrt::hw_context(device, device.register_xclbin(image));
            modes[0].kernel = xrt::kernel(context, "MLIR_AIE");
        }
        size_t q_bytes = 0, out_values = 0;
        for (size_t i = 0; i < (shared && !singleton ? modes.size() : 1); ++i) {
            auto& mode = modes[i];
            std::string prefix;
            if (shared) {
                mode.kernel = (*decode)[i]->kernel;
                prefix = singleton ? "singleton-" : i == 0 ? "shared-iq4-" : "shared-q8-";
            }
            constexpr size_t singleton_frame = shared_dense::tile * 36;
            constexpr size_t singleton_stride = (query_bytes + singleton_frame - 1) / singleton_frame * singleton_frame;
            mode.stride = singleton ? singleton_stride : shared ? shared_query_stride(i == 0) : query_bytes;
            mode.rows_per_column = shared ? shared_rows : group;
            mode.output_column = shared ? shared_output_column : group * result_values;
            const size_t query_column = mode.stride * mode.rows_per_column;
            for (size_t n : chunks) {
                const auto stream = prefix + "attention-" + std::to_string(n) + ".bin";
                mode.tiers.emplace_back(device, mode.kernel.group_id(1), root / stream, n, query_column,
                                        mode.output_column, record.bytes());
            }
            if (static_chunks)
                static_tier = std::make_unique<Tier>(device, mode.kernel.group_id(1),
                                                     root / "singleton-static-attention.bin", static_chunks,
                                                     query_column, mode.output_column, record.static_bytes());
            lined.reserve(lined_chunks.size());
            for (size_t n : lined_chunks) {
                if (n > line_chunks) fail("a lined attention tier has more chunks than a query record has lines for");
                lined.emplace_back(device, mode.kernel.group_id(1),
                                   root / ("singleton-lined-attention-" + std::to_string(n) + ".bin"), n, query_column,
                                   mode.output_column, record.bytes(), record.static_bytes());
            }
            merged.reserve(merged_chunks.size());
            for (size_t n : merged_chunks) {
                if (!output || n > gated_chunks) fail("a merged attention tier needs the output stream and fewer chunks");
                merged.emplace_back(device, mode.kernel.group_id(1),
                                    root / ("singleton-merged-attention-" + std::to_string(n) + ".bin"), n,
                                    query_column, mode.output_column, record.bytes(), record.static_bytes(), *output);
            }
            if (!merged.empty())
                merged_result = xrt::ext::bo(device, padded_bo(MergedTier::output_bytes(*output, mode.output_column)));
            q_bytes = std::max(q_bytes, kv_heads * query_column);
            out_values = std::max(out_values, kv_heads * mode.output_column);
        }
        query = xrt::ext::bo(device, padded_bo(q_bytes));
        kv = xrt::ext::bo(device, padded_bo(kv_heads * chunks.back() * key_words * sizeof(uint16_t)));
        result = xrt::ext::bo(device, padded_bo(out_values * sizeof(float)));
    }

    const std::vector<uint16_t>& relative_table(const Inkling2AttentionView& view) {
        auto& packed = table.at(view.layer);
        if (packed.empty()) {
            constexpr size_t size = extent * relative_dim;
            packed.resize(2 * size);
            for (size_t i = 0; i < size; ++i) {
                packed[i] = f32_to_bf16(view.table[i]);
                packed[size + i] = f32_to_bf16(view.table[i] - bf16_to_f32(packed[i]));
            }
        }
        return packed;
    }
};
struct WideOldAttention {
    static constexpr size_t rows = 256, core_rows = 32, cores = rows / core_rows;
    static constexpr size_t frame_bytes = inkling_wide_bfp::frame_bytes;
    static constexpr size_t record = (1 + 2 * cores) * frame_bytes;
    static constexpr size_t output_tile = (core_rows + 1) * dim;
    static constexpr size_t output_values = heads * cores * output_tile;
    static constexpr size_t short_keys = 4096, long_keys = 16384;
    static_assert(core_rows == inkling_wide_bfp::tile && dim == inkling_wide_bfp::width &&
                  kv_heads == inkling_wide_bfp::heads && short_keys == inkling_wide_bfp::KeyCache::segment);

    struct Stream {
        size_t count = 0;
        xrt::bo insts;
    };

    xrt::hw_context context;
    xrt::kernel kernel;
    std::array<Stream, 2> streams;
    xrt::bo query, key_value, output;
    inkling_wide_bfp::KeyCache packed_keys;

    WideOldAttention(xrt::device& device, const std::filesystem::path& root) {
        const xrt::xclbin image((root / "wide-old-attention.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        const auto index = kernel.group_id(1);
        for (size_t i = 0; i < streams.size(); ++i) {
            const auto words = read_stream(root / (i ? "wide-old-attention-16384.bin" : "wide-old-attention-4096.bin"));
            auto& stream = streams[i];
            stream.count = words.size();
            const size_t bytes = stream.count * sizeof(uint32_t);
            stream.insts = xrt::bo(device, bytes, xrt::bo::flags::cacheable, index);
            std::memcpy(stream.insts.map<void*>(), words.data(), bytes);
            stream.insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        query = xrt::ext::bo(device, padded_bo(heads * record));
        key_value = xrt::ext::bo(device, padded_bo(2 * kv_heads * (long_keys / core_rows) * frame_bytes));
        output = xrt::ext::bo(device, padded_bo(output_values * sizeof(float)));
    }

    void upload_query(const Inkling2AttentionView& view) {
        auto* base = query.map<uint8_t*>();
        constexpr float scale = 0.08838834764831844f, log2e = 1.4426950408889634f;
        const int32_t last = long_keys - 1;
#pragma omp parallel for schedule(static)
        for (int h = 0; h < static_cast<int>(heads); ++h) {
            auto* dest = base + h * record;
            std::memset(dest, 0, record);
            std::memcpy(dest, &last, sizeof(last));
            for (size_t worker = 0; worker < cores; ++worker) {
                auto* hi = dest + (1 + worker) * frame_bytes;
                auto* lo = hi + cores * frame_bytes;
                for (size_t row = 0; row < core_rows; row += 8) {
                    for (size_t col = 0; col < dim; col += 8) {
                        for (size_t lane = 0; lane < 8; ++lane) {
                            const size_t offset = worker * core_rows + row + lane;
                            if (offset >= view.rows) {
                                hi += inkling_wide_bfp::bytes;
                                lo += inkling_wide_bfp::bytes;
                                continue;
                            }
                            const auto* input = view.query + (offset * heads + h) * dim + col;
                            alignas(32) float values[8];
                            for (size_t d = 0; d < 8; ++d) {
                                const float value = (input[d] * scale) * log2e;
                                const float rounded = bf16_to_f32(f32_to_bf16(value));
                                values[d] = rounded + bf16_to_f32(f32_to_bf16(value - rounded));
                            }
                            inkling_wide_bfp::encode_values(values, hi, lo);
                            hi += inkling_wide_bfp::bytes;
                            lo += inkling_wide_bfp::bytes;
                        }
                    }
                }
            }
        }
        query.sync(XCL_BO_SYNC_BO_TO_DEVICE, heads * record, 0);
    }

    void upload_cache(const Inkling2AttentionView& view, size_t first, size_t length) {
        auto* dst = key_value.map<uint8_t*>();
        const size_t chunks = length / core_rows;
        const size_t plane_bytes = chunks * frame_bytes;
#pragma omp parallel for schedule(static)
        for (int plane_head = 0; plane_head < static_cast<int>(2 * kv_heads); ++plane_head) {
            const size_t head = plane_head % kv_heads;
            auto* out = dst + plane_head * plane_bytes;
            if (plane_head < static_cast<int>(kv_heads)) {
                packed_keys.copy_head(view.sequence, view.visit, head, first, length, out);
                continue;
            }
            const auto* src = view.cached_value + first * kv_width + head * dim;
            for (size_t chunk = 0; chunk < chunks; ++chunk) {
                auto* frame = out + chunk * frame_bytes;
                for (size_t row = 0; row < core_rows; ++row) {
                    constexpr size_t row_bytes = dim * sizeof(uint16_t);
                    std::memcpy(frame + row * row_bytes, src + (chunk * core_rows + row) * kv_width, row_bytes);
                }
                constexpr size_t payload = core_rows * dim * sizeof(uint16_t);
                std::memset(frame + payload, 0, frame_bytes - payload);
            }
        }
        key_value.sync(XCL_BO_SYNC_BO_TO_DEVICE, 2 * kv_heads * plane_bytes, 0);
    }

    static void merge(const float* result, float* out, float* peaks, float* masses, size_t active_rows) {
        constexpr float ln2 = 0.6931471805599453f;
#pragma omp parallel for schedule(static)
        for (int h = 0; h < static_cast<int>(heads); ++h) {
            for (size_t worker = 0; worker < cores; ++worker) {
                const auto* tile = result + (h * cores + worker) * output_tile;
                const auto* state = tile + core_rows * dim;
                for (size_t row = 0; row < core_rows && worker * core_rows + row < active_rows; ++row) {
                    const size_t lane = (worker * core_rows + row) * heads + h;
                    const float peak = state[row] * ln2, mass = state[core_rows + row];
                    const float merged = std::max(peaks[lane], peak);
                    const float old_scale = std::exp(peaks[lane] - merged);
                    const float new_scale = std::exp(peak - merged);
                    const auto* value = tile + row * dim;
                    auto* dest = out + lane * dim;
                    for (size_t d = 0; d < dim; ++d)
                        dest[d] = old_scale * dest[d] + new_scale * value[d];
                    peaks[lane] = merged;
                    masses[lane] = old_scale * masses[lane] + new_scale * mass;
                }
            }
        }
    }
};

// One dispatch covers 256 query rows, all heads and 1,280 keys (inkling2/near_attention.py).
struct NearAttention {
    // inkling2-near-v3. QK and PV run on the bfp16 multiply: Q, K and V go out as 8 x 8 bfp16 sub-tiles (72
    // bytes) in two panels, hi and lo = x - hi. Q [row octet][dim octet][panel], rows of a sub-tile are query rows;
    // K [key octet][dim octet][panel], rows are keys; V [dim octet][key octet][panel], rows are dims (V transposed).
    // A core keeps its 48-column relative strip: a key chunk's frame brings the 16 columns that are new for the
    // chunk. Query objects are two frames: the first holds Q, the meta words and the 32 strip columns that prime
    // chunk 0, the second the relative query's hi and lo BF16 planes.
    static constexpr size_t rows = 256, core_rows = 32, cores = rows / core_rows, chunk = 16, strip = 48, fresh = 16;
    static constexpr size_t sub_bytes = 8 * BFP16_BLOCK_BYTES;
    static constexpr size_t key_bytes = (chunk / 8) * (dim / 8) * 2 * sub_bytes;
    static constexpr size_t fresh_words = relative_dim * fresh, part_words = 4 * fresh_words;
    static constexpr size_t frame_bytes = key_bytes + part_words * sizeof(uint16_t);
    static constexpr size_t q_bytes = (core_rows / 8) * (dim / 8) * 2 * sub_bytes, q_frames = 2, meta_bytes = 64;
    static constexpr size_t rel_words = relative_dim * core_rows;
    static constexpr size_t prime_columns = strip - fresh, prime_words = relative_dim * prime_columns;
    static constexpr size_t q_object = q_frames * frame_bytes;
    static constexpr size_t out_words = core_rows * dim + 2 * core_rows;
    static constexpr size_t query_bytes = heads * 2 * cores * q_object;
    static constexpr size_t output_values = heads * cores * out_words;
    static_assert(q_bytes + meta_bytes + prime_words * sizeof(uint16_t) <= q_object);
    static_assert(2 * rel_words * sizeof(uint16_t) <= frame_bytes);

    size_t chunks, span;
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo query, kv, output;
    // The full segment's stream, then the streams of its last chunks (manifest near_attention "short"), shortest
    // first: a segment that would start before the sequence runs as the shortest that holds all of its keys.
    struct Stream {
        size_t chunks = 0, count = 0;
        xrt::bo insts;
    };
    std::vector<Stream> streams;
    // A second set of launch buffers: one launch is packed while the other set's launch is on the device.
    xrt::bo query_other, kv_other, output_other;
    size_t count = 0;
    std::array<xrt::bo, layers> strips;

    void flip(xrt::device& device) {
        if (!query_other) {
            query_other = xrt::ext::bo(device, padded_bo(query_bytes));
            kv_other = xrt::ext::bo(device, padded_bo(2 * kv_heads * chunks * key_bytes));
            output_other = xrt::ext::bo(device, padded_bo(output_values * sizeof(float)));
        }
        std::swap(query, query_other);
        std::swap(kv, kv_other);
        std::swap(output, output_other);
    }
    // Encoded chunks of committed keys, per visit: a chunk is the same bytes for every block that reads it (up to
    // five near launches), and a sequence's committed keys do not change, so it is encoded once. A slot holds the
    // chunk with that index modulo the slot count; reset_attention_cache() empties them.
    static constexpr size_t encoded_slots = 96, encoded_visits = 2 * layers;
    struct Encoded {
        std::vector<long> index;
        std::vector<uint8_t> bytes;
    };
    std::array<Encoded, encoded_visits> encoded;

    void clear_encoded() noexcept {
        for (auto& e : encoded) e.index.clear();
    }

    NearAttention(xrt::device& device, const std::filesystem::path& root, size_t chunk_count,
                  const std::vector<size_t>& short_chunks)
        : chunks(chunk_count), span(chunk_count * chunk) {
        const xrt::xclbin image((root / "near-attention.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        const auto load = [&](size_t count_of_chunks, const std::filesystem::path& path) {
            auto& stream = streams.emplace_back();
            const auto words = read_stream(path);
            stream.chunks = count_of_chunks;
            stream.count = words.size();
            stream.insts = xrt::bo(device, stream.count * sizeof(uint32_t), xrt::bo::flags::cacheable, kernel.group_id(1));
            std::memcpy(stream.insts.map<void*>(), words.data(), stream.count * sizeof(uint32_t));
            stream.insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };
        load(chunks, root / "near-attention.bin");
        // Test-only: INKLING2_TEST_NO_SHORT_NEAR=1 runs every segment as all its chunks.
        if (!std::getenv("INKLING2_TEST_NO_SHORT_NEAR"))
            for (const size_t count_of_chunks : short_chunks)
                load(count_of_chunks, root / ("near-attention-" + std::to_string(count_of_chunks) + ".bin"));
        query = xrt::ext::bo(device, padded_bo(query_bytes));
        kv = xrt::ext::bo(device, padded_bo(2 * kv_heads * chunks * key_bytes));
        output = xrt::ext::bo(device, padded_bo(output_values * sizeof(float)));
    }

    const Stream& full() const { return streams.front(); }

    // The stream for the segment whose first chunk is at `kbase`: the full one, or, when keys before the
    // sequence start would fill its first chunks, the shortest one that holds every key from 0. A short stream of
    // n chunks is the full segment's last n: chunk c of it is chunk c + chunks - n of the full one, and its keys
    // start at kbase + 16 (chunks - n). The chunks it leaves out hold no key, which the kernel skips anyway.
    const Stream& shorter(long kbase) const {
        if (kbase >= 0) return full();
        const size_t empty = static_cast<size_t>(-kbase) / chunk;
        for (size_t at = 1; at < streams.size(); ++at)
            if (streams[at].chunks + empty >= chunks) return streams[at];
        return full();
    }

    // Strip (chunk c, core i) holds table rows for distances 1024 + 32i - 16c - 15 + x, x < 47; the frame of
    // chunk c carries its columns x < 16. That geometry assumes the near segment starts 1,024 keys before the block.
    static long strip_distance(size_t c, size_t i, size_t x) {
        return static_cast<long>(extent + core_rows * i) - static_cast<long>(chunk * c) - static_cast<long>(chunk - 1) +
               static_cast<long>(x);
    }

    const xrt::bo& layer_strips(xrt::device& device, const Inkling2AttentionView& view) {
        auto& bo = strips.at(view.layer);
        if (bo) return bo;
        const size_t words = 2 * chunks * part_words;
        bo = xrt::ext::bo(device, padded_bo(words * sizeof(uint16_t)));
        auto* dst = bo.map<uint16_t*>();
        std::fill_n(dst, words, uint16_t{0});
        for (size_t c = 0; c < chunks; ++c)
            for (size_t i = 0; i < cores; ++i) {
                auto* out = dst + ((i / 4) * chunks + c) * part_words + (i % 4) * fresh_words;
                for (size_t x = 0; x < fresh; ++x) {
                    const long distance = strip_distance(c, i, x);
                    if (distance < 0 || distance >= static_cast<long>(extent)) continue;
                    for (size_t d = 0; d < relative_dim; ++d)
                        out[d * fresh + x] = f32_to_bf16(view.table[distance * relative_dim + d]);
                }
            }
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, words * sizeof(uint16_t), 0);
        return bo;
    }

    // `skipped`: the chunks a short stream leaves out (its chunk 0 is chunk `skipped` of the strip geometry).
    void pack_query(const Inkling2AttentionView& view, size_t skipped = 0) {
        constexpr float scale = 0.08838834764831844f * 1.4426950408889634f, log2e = 1.4426950408889634f;
        auto* base = query.map<uint8_t*>();
#pragma omp parallel for schedule(static)
        for (int h = 0; h < static_cast<int>(heads); ++h) {
            for (size_t w = 0; w < cores; ++w) {
                auto* q = base + ((h * 2 + 0) * cores + w) * q_object;
                auto* rel = reinterpret_cast<uint16_t*>(base + ((h * 2 + 1) * cores + w) * q_object);
                std::memset(q, 0, q_bytes);
                std::fill_n(rel, 2 * rel_words, uint16_t{0});
                // Columns 16..46 of chunk 0's strip, which the core moves up as the chunk's own 16 arrive.
                auto* prime = reinterpret_cast<uint16_t*>(q + q_bytes + meta_bytes);
                std::fill_n(prime, prime_words, uint16_t{0});
                for (size_t y = 0; y + fresh + 1 < strip; ++y) {
                    const long distance = strip_distance(skipped, w, y + fresh);
                    if (distance < 0 || distance >= static_cast<long>(extent)) continue;
                    for (size_t d = 0; d < relative_dim; ++d)
                        prime[d * prime_columns + y] = f32_to_bf16(view.table[distance * relative_dim + d]);
                }
                for (size_t r = 0; r < core_rows && w * core_rows + r < view.rows; ++r) {
                    const size_t at = (w * core_rows + r) * heads + h;
                    alignas(32) float scaled[dim];
                    for (size_t d = 0; d < dim; ++d) scaled[d] = view.query[at * dim + d] * scale;
                    for (size_t block = 0; block < dim / 8; ++block) {
                        auto* hi = q + ((((r / 8) * (dim / 8) + block) * 2) * 8 + r % 8) * BFP16_BLOCK_BYTES;
                        bfp16_encode_hilo(scaled + 8 * block, hi, hi + sub_bytes);
                    }
                    for (size_t d = 0; d < relative_dim; ++d) {
                        const float x = view.relative[at * relative_dim + d] * log2e;
                        const uint16_t high = f32_to_bf16(x);
                        rel[d * core_rows + r] = high;
                        rel[rel_words + d * core_rows + r] = f32_to_bf16(x - bf16_to_f32(high));
                    }
                }
            }
        }
    }

    // Meta: first query position, key position of chunk 0, window, valid rows, lowest visible key.
    void set_meta(const Inkling2AttentionView& view, long kbase, long low) {
        const std::array<int32_t, 16> meta{static_cast<int32_t>(view.position), static_cast<int32_t>(kbase),
                                           static_cast<int32_t>(view.window), static_cast<int32_t>(view.rows),
                                           static_cast<int32_t>(low)};
        auto* base = query.map<uint8_t*>();
        for (size_t h = 0; h < heads; ++h)
            for (size_t w = 0; w < cores; ++w)
                std::memcpy(base + ((h * 2) * cores + w) * q_object + q_bytes, meta.data(), sizeof(meta));
        query.sync(XCL_BO_SYNC_BO_TO_DEVICE, query_bytes, 0);
    }

    // K then V planes of [kv head][chunk] bfp16 chunks (hi and lo panels). Keys outside [low, position + rows)
    // are zero. K sub-tiles are [key octet][dim octet] with keys as rows; V sub-tiles are [dim octet][key octet]
    // with dims as rows, eight keys each.
    void pack_kv(const Inkling2AttentionView& view, long kbase, long low, bool reuse, size_t count = 0) {
        const size_t chunks = count ? count : this->chunks;
        auto* dst = kv.map<uint8_t*>();
        const long end = static_cast<long>(view.position + view.rows);
        const long long jobs = static_cast<long long>(2 * kv_heads * chunks);
        // 1: the chunk is in the visit's store; 2: it goes there after this encode.
        std::vector<uint8_t> stored(chunks, 0);
        Encoded* store = reuse && view.visit < encoded_visits && chunks <= encoded_slots ? &encoded[view.visit] : nullptr;
        if (store) {
            if (store->index.empty()) {
                store->index.assign(encoded_slots, -1);
                store->bytes.resize(encoded_slots * 2 * kv_heads * key_bytes);
            }
            for (size_t c = 0; c < chunks; ++c) {
                const long first = kbase + static_cast<long>(c * chunk);
                if (first < 0 || first < low || first + static_cast<long>(chunk) > static_cast<long>(view.position) ||
                    first % static_cast<long>(chunk))
                    continue;
                const long index = first / static_cast<long>(chunk);
                auto& slot = store->index[static_cast<size_t>(index) % encoded_slots];
                stored[c] = slot == index ? 1 : 2;
                slot = index;
            }
        }
#pragma omp parallel for schedule(static)
        for (long long job = 0; job < jobs; ++job) {
            const size_t plane_head = static_cast<size_t>(job) / chunks, c = static_cast<size_t>(job) % chunks;
            const bool values = plane_head >= kv_heads;
            const size_t head = plane_head % kv_heads;
            auto* out = dst + (plane_head * chunks + c) * key_bytes;
            uint8_t* kept = nullptr;
            if (stored[c]) {
                const size_t slot = static_cast<size_t>((kbase + static_cast<long>(c * chunk)) / static_cast<long>(chunk)) %
                                    encoded_slots;
                kept = store->bytes.data() + (slot * 2 * kv_heads + plane_head) * key_bytes;
                if (stored[c] == 1) {
                    std::memcpy(out, kept, key_bytes);
                    continue;
                }
            }
            const uint16_t* cached = values ? view.cached_value : view.cached_key;
            const uint16_t* pending = values ? view.pending_value : view.pending_key;
            alignas(32) float rows_f[chunk][dim];
            bool any = false;
            for (size_t j = 0; j < chunk; ++j) {
                const long key = kbase + static_cast<long>(c * chunk + j);
                if (key < low || key >= end) {
                    std::fill_n(rows_f[j], dim, 0.0f);
                    continue;
                }
                const size_t p = static_cast<size_t>(key);
                const uint16_t* src = (p < view.position ? cached + (view.ring ? p % view.ring : p) * kv_width
                                                         : pending + (p - view.position) * kv_width) + head * dim;
                for (size_t d = 0; d < dim; ++d) rows_f[j][d] = bf16_to_f32(src[d]);
                any = true;
            }
            if (!any) {
                std::memset(out, 0, key_bytes);
                continue;
            }
            if (!values) {
                for (size_t j = 0; j < chunk; ++j)
                    for (size_t block = 0; block < dim / 8; ++block) {
                        auto* hi = out + ((((j / 8) * (dim / 8) + block) * 2) * 8 + j % 8) * BFP16_BLOCK_BYTES;
                        bfp16_encode_hilo(rows_f[j] + 8 * block, hi, hi + sub_bytes);
                    }
            } else {
                for (size_t d = 0; d < dim; ++d)
                    for (size_t octet = 0; octet < chunk / 8; ++octet) {
                        float across[8];
                        for (size_t j = 0; j < 8; ++j) across[j] = rows_f[octet * 8 + j][d];
                        auto* hi = out + ((((d / 8) * (chunk / 8) + octet) * 2) * 8 + d % 8) * BFP16_BLOCK_BYTES;
                        bfp16_encode_hilo(across, hi, hi + sub_bytes);
                    }
            }
            if (kept) std::memcpy(kept, out, key_bytes);
        }
        kv.sync(XCL_BO_SYNC_BO_TO_DEVICE, 2 * kv_heads * chunks * key_bytes, 0);
    }

    static void merge(const float* result, float* out, float* peaks, float* masses, size_t active_rows) {
        constexpr float ln2 = 0.6931471805599453f;
#pragma omp parallel for schedule(static)
        for (int h = 0; h < static_cast<int>(heads); ++h) {
            for (size_t w = 0; w < cores; ++w) {
                const auto* tile = result + (h * cores + w) * out_words;
                const auto* state = tile + core_rows * dim;
                for (size_t r = 0; r < core_rows && w * core_rows + r < active_rows; ++r) {
                    const float mass = state[core_rows + r];
                    if (!(mass > 0)) continue;
                    const size_t lane = (w * core_rows + r) * heads + h;
                    const float peak = state[r] * ln2;
                    const float merged = std::max(peaks[lane], peak);
                    const float old_scale = std::exp(peaks[lane] - merged);
                    const float new_scale = std::exp(peak - merged);
                    auto* dest = out + lane * dim;
                    for (size_t d = 0; d < dim; ++d)
                        dest[d] = old_scale * dest[d] + new_scale * tile[d * core_rows + r];
                    peaks[lane] = merged;
                    masses[lane] = old_scale * masses[lane] + new_scale * mass;
                }
            }
        }
    }
};

} // namespace attention_layout

namespace dense_layout {
constexpr size_t rows = 64;
struct Shape { const char* name; size_t inputs, outputs; };
constexpr std::array<Shape, 4> shapes{{
    {"dense-fused", width, 9216},
    {"dense-query", width, 6912},
    {"dense-kv", width, 1536},
    {"dense-output", attention_layout::q_width, width},
}};
enum Role { Fused, Query, Key, Value, Output, Count };
constexpr std::array<size_t, Count> stream_index{0, 1, 2, 2, 3};

struct Part {
    const char* tensor;
    size_t outputs;
    float* dst;
};

struct Dense {
    xrt::hw_context context;
    xrt::kernel kernel;
    std::vector<CompactStream> streams;
    std::array<std::array<xrt::bo, Count>, layers> weights;
    // block_layout::scale_shift of each packed tensor, for integer sums.
    std::array<std::array<int, Count>, layers> shifts{};
    std::vector<float> unpacked = std::vector<float>(rows * shapes.front().outputs);

    Dense(xrt::device& device, const std::filesystem::path& root) {
        const xrt::xclbin image((root / "dense-q8.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        streams.reserve(shapes.size());
        for (const auto& shape : shapes) {
            auto& stream = streams.emplace_back(device, kernel.group_id(1),
                root / (std::string(shape.name) + ".bin"), rows, shape.inputs, false, false, shape.outputs, true);
            stream.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
    }
};
} // namespace dense_layout

// The dense prefill projections on designs/gemm_bfp16 (manifest prefill_dense_bfp16): a whole block of up to 256
// rows a launch, weights and activations as bfp16ebs8 operands (bfp16.hpp: an 8-bit mantissa a value, one
// exponent per 8 inputs), fp32 sums out. Each part of a stream starts on a 128-output tile. Decode and verify keep
// the Q8 kernels, so their rows do not depend on this route.
namespace bfp_dense_layout {
constexpr size_t rows = 256, part_step = 128;
constexpr std::array<dense_layout::Shape, 4> shapes{{
    {"dense-bfp16-fused", width, 9216},
    {"dense-bfp16-query", width, 7168},
    {"dense-bfp16-kv", width, 1024},
    {"dense-bfp16-output", attention_layout::q_width, 3072},
}};

struct Stream {
    xrt::bo instruction, input, output;
    // A second pair of launch buffers: a launch is packed while the other pair's launch is on the device.
    xrt::bo input_other, output_other;
    size_t count = 0;
};

struct BfpDense {
    xrt::hw_context context;
    xrt::kernel kernel;
    std::vector<Stream> streams;
    std::array<std::array<xrt::bo, dense_layout::Count>, layers> weights;

    BfpDense(xrt::device& device, const std::filesystem::path& root) {
        const xrt::xclbin image((root / "dense-bfp16.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        streams.reserve(shapes.size());
        for (const auto& shape : shapes) {
            auto& stream = streams.emplace_back();
            const auto words = read_stream(root / (std::string(shape.name) + ".bin"));
            stream.count = words.size();
            stream.instruction = xrt::bo(device, words.size() * sizeof(uint32_t), xrt::bo::flags::cacheable,
                                         kernel.group_id(1));
            std::memcpy(stream.instruction.map<void*>(), words.data(), words.size() * sizeof(uint32_t));
            stream.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            stream.input = xrt::ext::bo(device, padded_bo(rows * shape.inputs / 8 * BFP16_BLOCK_BYTES));
            stream.output = xrt::ext::bo(device, padded_bo(rows * shape.outputs * sizeof(float)));
        }
    }
};
} // namespace bfp_dense_layout

// Operand layouts of designs/inkling2/loop_controller.py; recipes/inkling2_controller.py packs the same.
namespace controller_layout {
constexpr size_t rows = 256, rank = 64, chunk = 32, chunks = width / chunk, object = 4096;
constexpr size_t values = 2 * chunks * object, bytes = values * sizeof(uint16_t);
constexpr size_t activation_floats = rows * 2 * width, output_floats = rows * width;
constexpr size_t first_layer = 6, core_layers = 12;
constexpr std::array<const char*, 4> kinds{"q", "k", "v", "ffn"};

struct Program {
    xrt::bo instruction;
    size_t count = 0;

    Program(const xrt::device& device, uint32_t group, const std::filesystem::path& path, size_t controllers) {
        const auto words = read_stream(path);
        const std::array<size_t, 3> spans{4 * bytes, controllers * activation_floats * sizeof(float),
                                         controllers * output_floats * sizeof(float)};
        std::array<size_t, 3> patches{};
        for (size_t i = 4; i < words.size(); i += stream_patch::op_len(words[i])) {
            if (words[i] != 0x81) continue;
            if (i + 11 >= words.size()) fail("truncated DMA patch in " + path.string());
            const size_t arg = words[i + 8], offset = words[i + 10];
            if (arg >= spans.size() || words[i + 11] || offset >= spans[arg])
                fail("controller DMA outside its buffer in " + path.string());
            ++patches[arg];
        }
        // Four weight shims, and one activation fill and one drain for each column and controller.
        if (patches != std::array<size_t, 3>{4, 8 * controllers, 8 * controllers})
            fail("controller DMA does not match the stream in " + path.string());
        count = words.size();
        instruction = xrt::bo(device, count * sizeof(uint32_t), xrt::bo::flags::cacheable, group);
        std::memcpy(instruction.map<void*>(), words.data(), count * sizeof(uint32_t));
        instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
};

uint16_t exact_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (bits & 0xffffu) fail("loop controller weights are not bf16 values");
    return static_cast<uint16_t>(bits >> 16);
}

// One layer's four controllers in stream order: phase 1 [frame][k tile][z tile][8 k][8 z], then
// phase 2 [chunk][gain, forget][z tile][h tile][8 z][8 h].
void pack(const GgufFile& file, size_t layer, uint16_t* out) {
    const std::string prefix = "blk." + std::to_string(layer) + ".loop_";
    for (size_t c = 0; c < kinds.size(); ++c, out += values) {
        const auto weights = [&](const char* part, size_t k, size_t n) {
            const auto name = prefix + kinds[c] + "_ctrl_" + part + ".weight";
            const auto& tensor = file.tensor(name);
            size_t size = 0;
            const auto* raw = file.raw(name, &size);
            if (tensor.type != GgufFile::Type::F32 || tensor.dims != std::vector<uint64_t>{k, n} ||
                size != k * n * sizeof(float))
                fail("unsupported loop controller tensor " + name);
            return reinterpret_cast<const float*>(raw);
        };
        const float* down = weights("down", 2 * width, rank);
        const std::array<const float*, 2> gates{weights("gain", rank, width), weights("forget", rank, width)};
        size_t at = 0;
        for (size_t j = 0; j < chunks; ++j)
            for (size_t kt = 0; kt < 8; ++kt)
                for (size_t zt = 0; zt < 8; ++zt)
                    for (size_t kl = 0; kl < 8; ++kl)
                        for (size_t zl = 0; zl < 8; ++zl) {
                            const size_t k = (kt < 4 ? 0 : width) + j * chunk + (kt % 4) * 8 + kl;
                            out[at++] = exact_bf16(down[(zt * 8 + zl) * 2 * width + k]);
                        }
        for (size_t j = 0; j < chunks; ++j)
            for (const float* gate : gates)
                for (size_t zt = 0; zt < 8; ++zt)
                    for (size_t ht = 0; ht < 4; ++ht)
                        for (size_t zl = 0; zl < 8; ++zl)
                            for (size_t hl = 0; hl < 8; ++hl)
                                out[at++] = exact_bf16(gate[(j * chunk + ht * 8 + hl) * rank + zt * 8 + zl]);
    }
}

struct Controller {
    xrt::hw_context context;
    xrt::kernel kernel;
    std::vector<Program> programs;  // q, k and v together, then ffn
    std::array<xrt::bo, core_layers> weights;
    xrt::bo activations, outputs;
    uint32_t eps_bits = 0;

    Controller(xrt::device& device, const std::filesystem::path& root, const nlohmann::json& info) {
        if (info.at("format") != "inkling2-controller-v1" || info.at("image") != "controller.xclbin" ||
            info.at("rows").get<size_t>() != rows || info.at("streams").at("qkv") != "controller-qkv.bin" ||
            info.at("streams").at("ffn") != "controller-ffn.bin")
            fail("unsupported loop controller bundle");
        eps_bits = info.at("eps_bits").get<uint32_t>();
        const xrt::xclbin image((root / "controller.xclbin").string());
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        programs.emplace_back(device, kernel.group_id(1), root / "controller-qkv.bin", 3);
        programs.emplace_back(device, kernel.group_id(1), root / "controller-ffn.bin", 1);
        activations = xrt::ext::bo(device, padded_bo(3 * activation_floats * sizeof(float)));
        outputs = xrt::ext::bo(device, padded_bo(3 * output_floats * sizeof(float)));
    }
};
} // namespace controller_layout

// A Q8_0 row (blocks of 32 codes with an FP16 scale) as an IQ4_NL row. For each block: ten starting scales (five of
// each sign around peak / 120; the table is not symmetric), the nearest table value for each code at that scale,
// then the least-squares scale for those values; the candidate with the least squared error is kept, the first one
// on a tie. The scale is stored as the BF16 value the kernels read. Over the late layers' expert planes the result is
// 7.3% from the Q8_0 weights (relative L2; 26 candidates give 7.2%, the nearest value at the block's own scale 8.5%).
struct RequantIq4 {
    static constexpr std::array<int8_t, 16> values{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static constexpr size_t factors = 5, candidates = 2 * factors;
    // code[candidate][peak][q + 128]
    std::vector<uint8_t> code;

    RequantIq4() : code(candidates * 128 * 256) {
        for (size_t c = 0; c < candidates; ++c)
            for (int peak = 1; peak < 128; ++peak) {
                const double scale = (c < factors ? 1.0 : -1.0) * peak / (120.0 * (0.86 + 0.1 * static_cast<double>(c % factors)));
                for (int q = -128; q < 128; ++q) {
                    const double target = q / scale;
                    size_t best = 0;
                    for (size_t v = 1; v < values.size(); ++v)
                        if (std::fabs(values[v] - target) < std::fabs(values[best] - target)) best = v;
                    code[(c * 128 + static_cast<size_t>(peak)) * 256 + static_cast<size_t>(q + 128)] = static_cast<uint8_t>(best);
                }
            }
    }

    // `blocks` Q8_0 blocks of 34 bytes to IQ4_NL blocks of 18.
    void row(const uint8_t* source, size_t blocks, uint8_t* destination) const {
        for (size_t b = 0; b < blocks; ++b) {
            const auto* q = reinterpret_cast<const int8_t*>(source + b * 34 + 2);
            auto* out = destination + b * 18;
            uint16_t raw;
            std::memcpy(&raw, source + b * 34, sizeof(raw));
            int peak = 0;
            for (size_t i = 0; i < 32; ++i) peak = std::max(peak, std::min(std::abs(static_cast<int>(q[i])), 127));
            std::memset(out, 0, 18);
            if (!peak) continue;  // a scale of 0: every weight is 0
            double best_score = -1;
            long best_dot = 0, best_square = 1;
            const uint8_t* best_codes = nullptr;
            for (size_t c = 0; c < candidates; ++c) {
                const auto* codes = code.data() + (c * 128 + static_cast<size_t>(peak)) * 256 + 128;
                long dot = 0, square = 0;
                for (size_t i = 0; i < 32; ++i) {
                    const int v = values[codes[q[i]]];
                    dot += q[i] * v;
                    square += v * v;
                }
                // The squared error is the block's own square less dot^2 / square.
                const double score = static_cast<double>(dot) * static_cast<double>(dot) / static_cast<double>(square);
                if (score > best_score) {
                    best_score = score;
                    best_dot = dot;
                    best_square = square;
                    best_codes = codes;
                }
            }
            const float scale = fp16_to_f32(raw) * static_cast<float>(static_cast<double>(best_dot) / static_cast<double>(best_square));
            const uint16_t stored = f32_to_fp16(bf16_to_f32(f32_to_bf16(scale)));
            std::memcpy(out, &stored, sizeof(stored));
            // The GGUF's IQ4_NL block: value i in the low nibble of byte i, value 16 + i in its high nibble.
            for (size_t i = 0; i < 16; ++i)
                out[2 + i] = static_cast<uint8_t>(best_codes[q[i]] | (best_codes[q[16 + i]] << 4));
        }
    }
};

// One table for the process.
inline const RequantIq4& requant_iq4() {
    static const RequantIq4 table;
    return table;
}

void requant_q8_row(const uint8_t* q8, size_t blocks, uint8_t* iq4) { requant_iq4().row(q8, blocks, iq4); }

// A Q8_0 tensor's rows with the values that its IQ4_NL requantization has, for a route that reads Q8_0 rows of a
// tensor that decode runs as IQ4_NL: a block's 32 codes become the table values of its 4-bit codes and its scale
// the requantized one.
std::vector<uint8_t> requantized_q8_rows(const uint8_t* source, size_t rows, size_t blocks) {
    std::vector<uint8_t> out(rows * blocks * 34);
#pragma omp parallel
    {
        std::vector<uint8_t> coded(blocks * 18);
#pragma omp for schedule(static)
        for (long long r = 0; r < static_cast<long long>(rows); ++r) {
            requant_q8_row(source + static_cast<size_t>(r) * blocks * 34, blocks, coded.data());
            auto* row = out.data() + static_cast<size_t>(r) * blocks * 34;
            for (size_t b = 0; b < blocks; ++b) {
                std::memcpy(row + b * 34, coded.data() + b * 18, 2);
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t pair = coded[b * 18 + 2 + i];
                    row[b * 34 + 2 + i] = static_cast<uint8_t>(RequantIq4::values[pair & 15]);
                    row[b * 34 + 18 + i] = static_cast<uint8_t>(RequantIq4::values[pair >> 4]);
                }
            }
        }
    }
    return out;
}

// Each thread of the host's team but the first on a processor core of its own (both of the core's hardware
// threads) while the rest of the machine is quiet. A team that sleeps between loops (OMP_WAIT_POLICY=PASSIVE) is
// otherwise put back wherever there is room when it wakes, and a thread that moves finds none of its rows or of
// the weights in its core's cache. The first thread, which also launches and makes other threads, stays free.
// Linux; cores from the topology in sysfs, within the process's allowed set. A team larger than the cores shares
// them in turn. On a quiet machine a 1K prefill with every thread bound (GOMP_CPU_AFFINITY) took 2,461 ms against
// 2,585 (one run each), the loop controllers 137 ms against 221.
//
// A bound thread cannot leave a busy core, so the binding follows the machine. Called at the start of a visit,
// this looks at most once a second: the processors' busy time since the last look, less this process's own, is
// the other work's share. Below a quarter of the cores the team is bound; above it the threads go back to the
// scheduler. A look more than ten seconds after the last one only starts a new interval.
// Test-only: INKLING2_TEST_NO_THREAD_SPREAD=1 never binds; INKLING2_TEST_THREAD_SPREAD=1 binds whatever the load;
// INKLING2_TEST_THREAD_REPORT=1 prints each look's share of other work and what it decided.
// Whether the last look found the machine quiet (the team is then bound). The launch waits read it (poll_for).
std::atomic<bool> host_quiet{false};

void place_host_threads() {
#if defined(__linux__) && defined(_OPENMP)
    static const bool never = std::getenv("INKLING2_TEST_NO_THREAD_SPREAD") != nullptr;
    static const bool always = std::getenv("INKLING2_TEST_THREAD_SPREAD") != nullptr;
    if (never || omp_in_parallel()) return;
    struct State {
        cpu_set_t allowed;
        std::vector<cpu_set_t> cores;
        std::chrono::steady_clock::time_point last;
        unsigned long long busy = 0, own = 0;
        bool sampled = false, bound = false;
        int team = 0;
    };
    static State state = [] {
        State made;
        CPU_ZERO(&made.allowed);
        if (sched_getaffinity(0, sizeof(made.allowed), &made.allowed)) return made;
        cpu_set_t seen;
        CPU_ZERO(&seen);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &made.allowed) || CPU_ISSET(cpu, &seen)) continue;
            cpu_set_t core;
            CPU_ZERO(&core);
            CPU_SET(cpu, &core);
            // "0,16" or "0-1": the hardware threads of this core.
            std::ifstream list("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string text;
            if (list && std::getline(list, text)) {
                size_t at = 0;
                while (at < text.size()) {
                    size_t used = 0;
                    int first = 0, last = 0;
                    try {
                        first = last = std::stoi(text.substr(at), &used);
                        at += used;
                        if (at < text.size() && text[at] == '-') {
                            last = std::stoi(text.substr(at + 1), &used);
                            at += used + 1;
                        }
                    } catch (const std::exception&) {
                        break;
                    }
                    for (int sibling = first; sibling <= last && sibling < CPU_SETSIZE; ++sibling)
                        if (sibling >= 0 && CPU_ISSET(sibling, &made.allowed)) CPU_SET(sibling, &core);
                    if (at < text.size() && text[at] == ',') ++at;
                    else break;
                }
            }
            CPU_OR(&seen, &seen, &core);
            made.cores.push_back(core);
        }
        return made;
    }();
    if (state.cores.size() < 2) return;
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - state.last).count();
    const int team = omp_get_max_threads();
    if (state.sampled && seconds < 1.0 && team == state.team) return;
    bool bind = state.bound;
    if (always) {
        bind = true;
    } else {
        // The first line of /proc/stat: the clock ticks of all processors by state.
        std::ifstream stat("/proc/stat");
        std::string label;
        unsigned long long user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (!(stat >> label >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal)) return;
        const unsigned long long busy = user + nice + system + irq + softirq + steal;
        struct tms mine;
        times(&mine);
        const unsigned long long own = static_cast<unsigned long long>(mine.tms_utime + mine.tms_stime);
        const double ticks = static_cast<double>(sysconf(_SC_CLK_TCK));
        if (state.sampled && seconds < 10.0 && seconds >= 1.0 && ticks > 0) {
            const double others = (static_cast<double>(busy - state.busy) - static_cast<double>(own - state.own)) /
                                  (ticks * seconds);
            // A quarter of the cores: `phlegm bench` hashes the model on one core beside this process, and with
            // a GPU job's two or three busy processors binding measured the same as not binding.
            bind = others < static_cast<double>(state.cores.size()) / 4;
            static const bool report = std::getenv("INKLING2_TEST_THREAD_REPORT") != nullptr;
            if (report)
                std::fprintf(stderr, "inkling_threads others=%.2f seconds=%.2f bind=%d bound=%d\n", others, seconds, bind,
                             state.bound);
        }
        if (seconds >= 1.0 || !state.sampled) {
            state.busy = busy;
            state.own = own;
            state.last = now;
        }
        state.sampled = true;
    }
    if (always && !state.sampled) {
        state.sampled = true;
        state.last = now;
    }
    if (bind == state.bound && team == state.team) return;
    state.bound = bind;
    state.team = team;
    host_quiet.store(bind, std::memory_order_relaxed);
    const auto* cores = &state.cores;
    const auto* allowed = &state.allowed;
#pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        // Core 0 is left to the first thread when the team leaves room for it.
        const size_t count = static_cast<size_t>(omp_get_num_threads());
        const size_t core = count <= cores->size() ? static_cast<size_t>(thread) : static_cast<size_t>(thread) % cores->size();
        if (thread) sched_setaffinity(0, sizeof(cpu_set_t), bind ? &(*cores)[core % cores->size()] : allowed);
    }
#endif
}

class NpuExperts final : public Inkling2ExpertProjector {
public:
    NpuExperts(const std::filesystem::path& root, unsigned timeout_ms)
        : device_(0u), root_(root), timeout_(timeout_ms) {
        if (!timeout_ms) fail("dispatch timeout must be positive");
        place_host_threads();
        std::ifstream manifest(root / "manifest.json");
        if (!manifest) fail("could not open the routed bundle manifest");
        const auto info = nlohmann::json::parse(manifest);
        const auto abi = info.at("abi").get<std::string>();
        if (const auto key_storage = info.find("wide_old_key_storage"); key_storage != info.end()) {
            if (*key_storage != "lossless-packed" || !info.contains("wide_old_attention"))
                fail("lossless packed keys require a wide older-key attention bundle");
            retire_wide_keys_ = true;
        }
        if (info.contains("wide_old_attention") && abi != "inkling2-routed-v11")
            fail("wide older-key attention requires a v11 bundle");
        const bool dense = abi == "inkling2-routed-v8" || abi == "inkling2-routed-v9" ||
                           abi == "inkling2-routed-v10" || abi == "inkling2-routed-v11";
        const bool grouped_prefill = abi == "inkling2-routed-v7" || dense;
        const bool shared_attention = abi == "inkling2-routed-v6" || grouped_prefill;
        const bool relative_attention = abi == "inkling2-routed-v5" || shared_attention;
        const auto alignment = info.value("attention_chunk_alignment", 0);
        if (alignment && (!shared_attention || alignment != attention_layout::key_rows))
            fail("unsupported attention chunk alignment");
        aligned_chunks_ = alignment != 0;
        const bool compact = abi == "inkling2-routed-v4" || relative_attention;
        const bool block = abi == "inkling2-routed-v3" || compact;
        bool head = abi == "inkling2-routed-v2";
        if (abi != "inkling2-routed-v1" && !head && !block) fail("unsupported routed bundle ABI");
        const size_t cores = compact ? 0 : info.at("cores").get<size_t>();
        if (!compact && (!cores || width / 64 % cores || cores > 12)) fail("unsupported routed core count");
        if (compact) {
            decode_core_rows_ = info.at("decode_core_rows").get<size_t>();
            if (decode_core_rows_ != 1 && decode_core_rows_ != 2 && decode_core_rows_ != 4)
                fail("unsupported compact decode core rows");
            if (shared_attention && decode_core_rows_ != attention_layout::shared_rows)
                fail("shared attention requires four expert core rows");
        }
        if (grouped_prefill) {
            grouped_rows_ = info.at("grouped_block_rows").get<size_t>();
            if (const auto sums = info.find("prefill_expert_sums"); sums != info.end()) {
                // bfp16-rows-v1: bfp16 activation tiles of 64 rows a slot, fp32 sums in 8 x 8 blocks
                // (designs/inkling2/grouped_expert_bfp.cc).
                if (*sums == "bfp16-rows-v1") prefill_bfp_ = true;
                else if (*sums == "int32-pair-shift-v1") prefill_int_sums_ = true;
                else fail("unsupported grouped expert sums");
            }
            // A bfp16 image has 64 or 96 rows a slot: the rows of its sum tile, 24.6 or 36.9 KB of a core.
            if (prefill_bfp_ ? grouped_rows_ != 64 && grouped_rows_ != 96 : grouped_rows_ != block_layout::tile_m)
                fail("unsupported grouped expert block row count");
        } else if (block) {
            block_rows_ = info.at("block_rows").get<size_t>();
            if (block_rows_ != 16 && block_rows_ != 32 && block_rows_ != 64)
                fail("unsupported expert block row count");
        }
        constexpr std::array<const char*, 4> names{"iq4-up", "iq4-down", "q8-up", "q8-down"};
        std::vector<size_t> attention_tiers;
        if (block || info.contains("gguf")) {
            const auto& direct = info.at("gguf");
            const auto& contexts = direct.at("contexts");
            const auto& kernels = direct.at("kernels");
            if (direct.at("architecture") != "inkling2_loop")
                fail("invalid Inkling 2 GGUF artifact manifest");
            if (!compact) {
                if (contexts.at("experts") != "final.xclbin") fail("invalid Inkling 2 expert image path");
                for (const char* name : names)
                    if (kernels.at(name).at("insts") != std::string(name) + ".bin")
                        fail("invalid Inkling 2 expert stream path");
            }
            const auto check_format = [&](const std::string& name) {
                if (contexts.at(name) != name + ".xclbin") fail("invalid compact expert image path");
                for (const char* stage : {"-up", "-down"})
                    if (kernels.at(name + stage).at("insts") != name + stage + ".bin")
                        fail("invalid compact expert stream path");
            };
            if (block) {
                head = contexts.contains("head");
                check_format(grouped_prefill ? "prefill-iq4" : "block-iq4");
                check_format(grouped_prefill ? "prefill-q8" : "block-q8");
            }
            if (compact) {
                check_format(shared_attention ? "shared-iq4" : "compact-iq4");
                check_format(shared_attention ? "shared-q8" : "compact-q8");
            }
            if (relative_attention) {
                attention_tiers = info.at("attention_chunks").get<std::vector<size_t>>();
                if (attention_tiers.empty() || attention_tiers.front() != 1 || attention_tiers.back() > 128 ||
                    std::adjacent_find(attention_tiers.begin(), attention_tiers.end(), std::greater_equal<size_t>()) != attention_tiers.end() ||
                    (!shared_attention && contexts.at("relative-attention") != "relative-attention.xclbin"))
                    fail("unsupported relative attention tiers or image");
                if (const auto wide = info.find("wide_old_attention"); wide != info.end()) {
                    if (!aligned_chunks_ || attention_tiers.back() != 128 ||
                        *wide != "bfp16-qk-pv-v1" || contexts.at("wide-old-attention") != "wide-old-attention.xclbin" ||
                        kernels.at("wide-old-attention-4096").at("insts") != "wide-old-attention-4096.bin" ||
                        kernels.at("wide-old-attention-16384").at("insts") != "wide-old-attention-16384.bin")
                        fail("unsupported wide older-key attention bundle");
                    wide_old_enabled_ = true;
                }
                if (const auto mode = info.find("attention_decode"); mode != info.end()) {
                    if (*mode != "keys-as-lanes-v1" || !aligned_chunks_) fail("unsupported decode attention mode");
                    decode_attention_ = true;
                }
                if (const auto block = info.find("near_attention"); block != info.end()) {
                    if (abi != "inkling2-routed-v11" || block->at("format") != "inkling2-near-v3" ||
                        contexts.at("near-attention") != "near-attention.xclbin" ||
                        kernels.at("near-attention").at("insts") != "near-attention.bin" ||
                        block->at("chunks").get<size_t>() != 80)
                        fail("unsupported near attention bundle");
                    near_chunks_ = block->at("chunks").get<size_t>();
                    // Streams of the segment's last chunks (16, 32, 48 or 64 of 80), for blocks less than the
                    // relative extent into the sequence; their image is the full stream's.
                    if (const auto short_streams = block->find("short"); short_streams != block->end())
                        for (const auto& [chunks, file] : short_streams->items()) {
                            const size_t count = std::stoul(chunks);
                            if (!count || count >= near_chunks_ || count % 16 ||
                                file.get<std::string>() != "near-attention-" + chunks + ".bin")
                                fail("unsupported short near attention stream");
                            near_short_.push_back(count);
                        }
                    std::sort(near_short_.begin(), near_short_.end());
                }
                const auto check_tier = [&](const std::string& name) {
                    if (kernels.at(name).at("insts") != name + ".bin") fail("invalid relative attention stream path");
                };
                for (size_t chunks : attention_tiers) {
                    const auto name = "attention-" + std::to_string(chunks);
                    if (shared_attention) {
                        check_tier("shared-iq4-" + name);
                        check_tier("shared-q8-" + name);
                    } else {
                        check_tier(name);
                    }
                }
            }
            if (head &&
                (contexts.at("head") != "head.xclbin" || kernels.at("head").at("insts") != "head.bin"))
                fail("invalid Inkling 2 head artifact paths");
            if (const auto screen = kernels.find("head-screen"); screen != kernels.end()) {
                if (!head || contexts.at("head-screen") != "head-screen.xclbin" ||
                    screen->at("insts") != "head-screen.bin" || screen->at("format") != "inkling2-head-screen-v1")
                    fail("invalid Inkling 2 screening head artifacts");
                head_screen_available_ = true;
            }
            head_pair_available_ = contexts.contains("head-pair") || kernels.contains("head-pair");
            if (head_pair_available_ &&
                (!head || abi != "inkling2-routed-v11" || contexts.at("head-pair") != "head-pair.xclbin" ||
                 kernels.at("head-pair").at("insts") != "head-pair.bin"))
                fail("invalid Inkling 2 paired head artifacts");
            if (dense) {
                if (info.at("dense_q8_format") != "split-scale" || contexts.at("dense-q8") != "dense-q8.xclbin")
                    fail("invalid dense projection format or image path");
                if (const auto sums = info.find("prefill_dense_sums"); sums != info.end()) {
                    if (*sums != "int32-pair-shift-v1") fail("unsupported dense projection sums");
                    dense_int_sums_ = true;
                }
                for (const auto& shape : dense_layout::shapes)
                    if (kernels.at(shape.name).at("insts") != std::string(shape.name) + ".bin")
                        fail("invalid dense projection stream path");
                if (const auto bfp = info.find("prefill_dense_bfp16"); bfp != info.end()) {
                    // Blocks of 16 rows or more take gemm_bfp16; shorter ones and decode keep the Q8 image.
                    if (bfp->size() != 3 || bfp->at("format") != "bfp16ebs8-m64-k64-n128" ||
                        bfp->at("rows") != bfp_dense_layout::rows ||
                        contexts.at("dense-bfp16") != "dense-bfp16.xclbin")
                        fail("unsupported bfp16 dense projection format");
                    const auto& streams = bfp->at("streams");
                    if (streams.size() != bfp_dense_layout::shapes.size()) fail("invalid bfp16 dense projection streams");
                    for (const auto& shape : bfp_dense_layout::shapes)
                        if (streams.at(shape.name) != std::vector<size_t>{shape.inputs, shape.outputs})
                            fail("invalid bfp16 dense projection stream shape");
                    dense_bfp16_ = !std::getenv("INKLING2_TEST_NO_DENSE_BFP16");
                }
            }
        }
        shared_prefill_q8_ = info.value("shared_prefill_q8", false);
        if (shared_prefill_q8_ && (!info.contains("singleton_decode") || !grouped_rows_ || block_rows_))
            fail("shared grouped Q8 needs grouped prefill and singleton decode");
        if (info.contains("kv_cache") && !info.contains("singleton_decode"))
            fail("a quantized K/V cache needs singleton decode");
        if (info.contains("singleton_decode")) {
            if (abi != "inkling2-routed-v11" || !aligned_chunks_)
                fail("singleton decode requires an aligned v11 bundle");
            singleton_ = std::make_unique<SingletonDecode>(device_, root_, info.at("singleton_decode"), attention_tiers);
            if (const auto kv = info.find("kv_cache"); kv != info.end()) {
                // The singleton image then has the row kernel only, with int8 K/V codes and BF16 scales.
                const int key_bits = kv->value("key_bits", 0), value_bits = kv->value("value_bits", 0);
                kv_static_chunks_ = kv->value("static_chunks", size_t{0});
                if (kv->value("format", std::string()) != "inkling2-kvq-v1" || kv->size() != (kv_static_chunks_ ? 5 : 4) ||
                    (key_bits != 4 && key_bits != 8) || (value_bits != 4 && value_bits != 8) ||
                    kv->value("scale_block", size_t{0}) != attention_layout::q8_scale_dims ||
                    (kv_static_chunks_ != 0) != info.at("singleton_decode").contains("static_attention") ||
                    kv_static_chunks_ % 128 || kv_static_chunks_ > 1024 || !decode_attention_ || retire_wide_keys_)
                    fail("unsupported K/V cache format");
                kv_record_ = {key_bits, value_bits};
            }
            paired_gate_up_ = !singleton_->fused.empty();
            grouped_fused_ = info.value("prefill_fused_experts", false);
            if (grouped_fused_ && prefill_bfp_) fail("the bfp16 grouped experts have no fused stream");
            if (grouped_fused_ && (!paired_gate_up_ || !grouped_rows_))
                fail("fused grouped experts need the paired singleton pools and grouped prefill");
            for (const char* name : {"prefill-iq4-moe", "prefill-q8-moe"})
                if (grouped_fused_ && info.at("gguf").at("kernels").at(name).at("insts") != std::string(name) + ".bin")
                    fail("invalid fused grouped expert stream path");
            if (paired_gate_up_ && (block_rows_ || decode_core_rows_ != block_layout::worker_rows))
                fail("fused singleton experts need grouped prefill and four expert core rows");
        }
        if (compact) {
            const auto* shared_kernel = singleton_ ? &singleton_->kernel : nullptr;
            const char* prefix = singleton_ ? "singleton" : shared_attention ? "shared" : "compact";
            decode_formats_[0] = std::make_unique<CompactFormat>(device_, root_,
                                                                  prefix, compact_m, true, true, shared_kernel);
            if (shared_attention)
                decode_formats_[1] = std::make_unique<CompactFormat>(device_, root_, prefix, compact_m, false, true, shared_kernel);
        } else {
            const xrt::xclbin image((root / "final.xclbin").string());
            context_ = xrt::hw_context(device_, device_.register_xclbin(image));
            kernel_ = xrt::kernel(context_, "MLIR_AIE");
            const auto group = kernel_.group_id(1);
            streams_.reserve(names.size());
            for (size_t i = 0; i < names.size(); ++i)
                streams_.emplace_back(device_, group, root / (std::string(names[i]) + ".bin"), cores,
                                      i % 2 ? 1280 : width, i < 2);
        }
        if (relative_attention) {
            attention_ = std::make_unique<attention_layout::Attention>(device_, root_, attention_tiers,
                                                                    shared_attention ? &decode_formats_ : nullptr, singleton_ != nullptr,
                                                                    kv_record_, kv_static_chunks_,
                                                                    singleton_ ? singleton_->lined_attention
                                                                               : std::vector<size_t>{},
                                                                    singleton_ ? singleton_->merged_attention
                                                                               : std::vector<size_t>{},
                                                                    singleton_ ? &singleton_->dense.at(1).shape : nullptr);
        }
        if (head) head_ = std::make_unique<Head>(device_, root, "head", 1);
        if (dense) dense_ = std::make_unique<dense_layout::Dense>(device_, root);
        if (dense_bfp16_) bfp_dense_ = std::make_unique<bfp_dense_layout::BfpDense>(device_, root);
        // Test-only: INKLING2_TEST_NO_PREFILL_ELF keeps every prefill stream in its own xclbin context.
        if (const auto elf = info.find("prefill_elf");
            elf != info.end() && !std::getenv("INKLING2_TEST_NO_PREFILL_ELF")) {
            try {
                elf_ = std::make_unique<ElfSets>(device_, root, *elf);
            } catch (const std::exception& error) {
                // A stack without full-ELF contexts still has the bundle's xclbin images.
                std::fprintf(stderr, "inkling2: prefill ELF not used (%s)\n", error.what());
            }
        }
        if (const auto loop = info.find("loop_controller"); loop != info.end())
            controller_ = std::make_unique<controller_layout::Controller>(device_, root, *loop);
        const size_t max_rows = std::max({block_rows_, grouped_rows_ * slots, compact ? compact_m : size_t{0}});
        const size_t dense_input = dense ? block_layout::input_bytes(dense_layout::rows, attention_layout::q_width) : 0;
        const size_t dense_output = dense ? dense_layout::rows * dense_layout::shapes.front().outputs : 0;
        const size_t head_tokens = head_pair_available_ ? 2 : head ? 1 : 0;
        input_ = xrt::ext::bo(device_, padded_bo(std::max({std::max(values, head_tokens * width) * sizeof(uint16_t),
                                                         block_layout::input_bytes(max_rows, width), dense_input})));
        output_ = xrt::ext::bo(device_, padded_bo(std::max({head ? head_rows * head_tokens : values,
                                                          max_rows * width, dense_output,
                                                          FusedExpertStream::output_bytes(block_layout::tile_m) / sizeof(float)})
                                                * sizeof(float)));
    }

    void project(const GgufFile& file, const std::string& tensor, size_t layer, bool down,
                 const ExpertIds& ids, const float* input, float* output) override {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const size_t cols = down ? expert_width : width, padded_k = down ? 1280 : width;
        const auto& info = file.tensor(tensor);
        const bool iq4 = expert_iq4(info);
        if ((!iq4 && info.type != GgufFile::Type::Q8_0) ||
            info.dims != std::vector<uint64_t>{cols, width, experts} || layer >= layers)
            fail("unsupported weight tensor " + tensor);
        if (decode_core_rows_) {
            project_compact(file, tensor, layer, down, iq4, cols, ids, input, output);
            return;
        }
        const size_t plane_bytes = width * (cols / 32) * (iq4 ? 18 : 34);
        size_t raw_bytes = 0;
        const auto* src = file.raw(tensor, &raw_bytes);
        if (raw_bytes != experts * plane_bytes) fail("unexpected weight size for " + tensor);

        auto& stream = streams_[(iq4 ? 0 : 2) + down];
        auto& pool = pools_[layer * 2 + down];
        if (!pool.bo) pool.bo = xrt::ext::bo(device_, padded_bo(experts * stream.expert_bytes));
        auto* dst = pool.bo.map<uint8_t*>();
        for (const size_t id : ids) {
            if (id >= experts) fail("invalid expert ID");
            if (pool.packed[id]) continue;
            const size_t offset = id * stream.expert_bytes;
            pools::pack_inkling2_expert(src + id * plane_bytes, iq4, width, cols, padded_k, dst + offset);
            pool.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, stream.expert_bytes, offset);
            pool.packed.set(id);
        }

        auto* words = stream.instruction.map<uint32_t*>();
        for (const auto& fill : stream.fills)
            words[fill.word] = static_cast<uint32_t>(ids[fill.slot] * stream.expert_bytes + fill.intra);
        stream.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto* activation = input_.map<uint16_t*>();
        for (size_t slot = 0; slot < slots; ++slot) {
            auto* row = activation + slot * width;
            const auto* x = input + slot * cols;
            std::transform(x, x + cols, row, f32_to_bf16);
            std::fill(row + cols, row + width, uint16_t{0});
        }
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, values * sizeof(uint16_t), 0);

        const auto* result = dispatch(kernel_, stream.instruction, stream.count, pool.bo, values, tensor);
        std::copy_n(result, values, output);
    }

    ~NpuExperts() override {
        // Buffers are released only after the launch in flight has retired.
        release_lanes();
        if (elf_) elf_->retire_configures(timeout_);
    }

    bool grouped_overlap() const override { return grouped_rows_ && prefill_overlap_available(); }
    bool grouped_queue() const override { return elf_ && prefill_bfp_ && queue_ahead_; }

    void stage_grouped(const GgufFile& file, const std::string& tensor, size_t layer, bool down, size_t index,
                       const ExpertIds& group, const ExpertRows& counts, const float* input) override {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const size_t cols = down ? expert_width : width;
        const auto& info = file.tensor(tensor);
        const bool iq4 = expert_iq4(info);
        if (!grouped_rows_ || index > 1 || (!iq4 && info.type != GgufFile::Type::Q8_0) ||
            info.dims != std::vector<uint64_t>{cols, width, experts} || layer >= layers || !counts.front())
            fail("unsupported overlapped expert group for " + tensor);
        const bool split = shared_prefill_q8_ && !iq4;
        auto& format = block_formats_[iq4 ? 0 : 1];
        auto& pool = (split ? singleton_pools_ : compact_pools_)[layer * 2 + down];
        bool cold = !format || !pool.bo;
        for (size_t slot = 0; slot < slots && !cold; ++slot)
            cold = counts[slot] && (group[slot] >= experts || !pool.packed[group[slot]]);
        // Create contexts and buffers, and upload weights, with nothing in flight.
        if (cold) settle_all();
        if (!format)
            format = std::make_unique<CompactFormat>(device_, root_, "prefill", slots * grouped_rows_, iq4, true, nullptr, split,
                                                     grouped_fused_, prefill_bfp_);
        auto& stream = format->streams[down];
        auto& lane = lane_at((down ? 2 : 0) + index);
        if (in_flight(lane) || lane.done) fail("an overlapped expert lane is still in use");
        ElfSets::Route* const route =
            elf_ && prefill_bfp_
                ? elf_->find(std::string("prefill-") + (iq4 ? "iq4" : "q8") + (down ? "-down.bin" : "-up.bin"))
                : nullptr;
        // The set's configure kernel runs on the device while the host packs the lane.
        if (route) elf_->enter(route->set, timeout_);
        const size_t tile_m = std::max(grouped_rows_, block_layout::decode_tile_m);
        const size_t a_bytes = prefill_bfp_ ? grouped_rows_ * cols / 8 * BFP16_BLOCK_BYTES
                                            : block_layout::input_bytes(tile_m, cols);
        ExpertIds ids = group;
        auto* activation = lane.input.map<uint8_t*>();
        for (size_t slot = 0; slot < slots; ++slot) {
            if (counts[slot]) pack_compact_expert(pool, stream, file, tensor, iq4, cols, ids[slot], split);
            else ids[slot] = ids.front();
        }
        if (prefill_bfp_) {
            // One bfp16 A tile of grouped_rows_ rows for each 32 inputs, zero rows past a slot's count.
            static_assert(block_layout::tile_k == 32);
            const long long total = static_cast<long long>(slots * grouped_rows_);
            // Direct stages (grouped_sources, grouped_situ): rows straight from the host's token rows, or SiTU of
            // the finished gate/up launch's sum tiles, with no copy in between.
            const float* const* sources = down ? nullptr : grouped_sources_;
            const float* sums = down ? situ_sums_ : nullptr;
            grouped_sources_ = nullptr;
            situ_sums_ = nullptr;
            bool finite = true;
#pragma omp parallel for schedule(static) reduction(&& : finite)
            for (long long at = 0; at < total; ++at) {
                const size_t slot = static_cast<size_t>(at) / grouped_rows_, row = static_cast<size_t>(at) % grouped_rows_;
                const bool live = row < counts[slot];
                const float* source = sources ? sources[at] : input + (slot * grouped_rows_ + row) * cols;
                // A gate/up row the host announced (grouped_rows): its blocks are encoded already.
                const uint8_t* encoded = nullptr;
                if (sources && live && encoded_base_ && source >= encoded_base_ &&
                    source < encoded_base_ + encoded_count_ * width)
                    encoded = encoded_.data() +
                              static_cast<size_t>(source - encoded_base_) / width * (width / 8 * BFP16_BLOCK_BYTES);
                alignas(32) float both[width], inner[expert_width];
                if (sums && live) {
                    gather_bfp_row(sums, slot, row, true, both);
                    finite = finite && all_finite(both, width);
                    situ_(both, situ_gate_cap_, situ_up_cap_, inner);
                    source = inner;
                }
                // bfp16_a_offset() of this tiling in closed form: a K tile is grouped_rows_ rows of four blocks, a
                // sub-tile is (row pair of 16, block, half of the pair), 72 bytes, a row nine of them.
                auto* tile = activation + slot * a_bytes + ((row / 16) * 8 + (row / 8) % 2) * 72 + (row % 8) * BFP16_BLOCK_BYTES;
                const size_t tile_bytes = grouped_rows_ * (block_layout::tile_k / 8) * BFP16_BLOCK_BYTES;
                for (size_t cb = 0; cb < cols / 8; ++cb) {
                    auto* block = tile + (cb / 4) * tile_bytes + (cb % 4) * 144;
                    if (encoded) std::memcpy(block, encoded + cb * BFP16_BLOCK_BYTES, BFP16_BLOCK_BYTES);
                    else if (live) bfp16_encode_block(source + 8 * cb, block);
                    else std::memset(block, 0, BFP16_BLOCK_BYTES);
                }
            }
            if (!finite) {
                failed_ = true;
                fail("non-finite output from a bfp16 expert group");
            }
            // A slot whose rows end before its last 16-row block says so in the last row of each K tile, and the
            // multiply leaves the empty blocks out (grouped_expert_bfp.cc, EXPERT_ROW_MARK); the host reads no row
            // there. A kernel without the mark multiplies the marked row like any other, into a row nobody reads.
            // Test-only: INKLING2_TEST_NO_ROW_MARK=1 leaves the mark out.
            static const bool row_mark = std::getenv("INKLING2_TEST_NO_ROW_MARK") == nullptr;
            if (row_mark) {
                const size_t last = grouped_rows_ - 1;
                const size_t tile_bytes = grouped_rows_ * (block_layout::tile_k / 8) * BFP16_BLOCK_BYTES;
                const size_t at_row = ((last / 16) * 8 + (last / 8) % 2) * 72 + (last % 8) * BFP16_BLOCK_BYTES;
                for (size_t slot = 0; slot < slots; ++slot) {
                    const size_t used = (counts[slot] + 15) / 16;
                    if (used * 16 > last) continue;
                    for (size_t k = 0; k < cols / block_layout::tile_k; ++k) {
                        auto* mark = activation + slot * a_bytes + k * tile_bytes + at_row;
                        mark[0] = 0xFF;
                        mark[1] = 0x5A;
                        mark[2] = static_cast<uint8_t>(used);
                    }
                }
            }
        } else if (prefill_int_sums_) {
            for (size_t slot = 0; slot < slots; ++slot) {
                lane.weight_shifts[slot] = pool.shift[ids[slot]];
                block_layout::pack_input_rows(input + slot * grouped_rows_ * cols, counts[slot], block_layout::tile_m,
                                              cols, lane.weight_shifts[slot], activation + slot * a_bytes,
                                              lane.row_shifts.data() + slot * block_layout::tile_m);
            }
        } else {
            for (size_t slot = 0; slot < slots; ++slot)
                block_layout::pack_input(input + slot * grouped_rows_ * cols, counts[slot], tile_m, cols,
                                         activation + slot * a_bytes);
        }
        lane.int_sums = prefill_int_sums_;
        lane.bfp = prefill_bfp_;
        lane.input.sync(XCL_BO_SYNC_BO_TO_DEVICE, slots * a_bytes, 0);
        // The stream takes these expert addresses in launch(), between launches.
        lane.patch = &stream;
        lane.route = route;
        lane.fused = nullptr;
        lane.down_weights = nullptr;
        lane.ids = ids;
        lane.instruction = stream.instruction;
        lane.kernel = &format->kernel;
        lane.weights = &pool.bo;
        lane.count = stream.count;
        lane.floats = slots * tile_m * width;
        lane.tensor = tensor;
        lane.expert = true;
        lane.staged = true;
    }

    void start_grouped(bool down, size_t index) override {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (index > 1) fail("invalid overlapped expert lane");
        launch(lanes_[(down ? 2 : 0) + index]);
    }

    void wait_grouped() override {
        settle();
    }

    // Sums of a bfp16 grouped launch: per slot the bands in drain order, each a tile of 8 x 8 blocks, block
    // (row / 8, output / 8) at (row / 8 * 12 + output / 8) * 64, row-major.
    // Where output band `group` of `slot` lies in a bfp16 launch's result.
    const float* bfp_band(const float* result, size_t slot, size_t group, bool paired) const {
        const size_t groups = width / block_layout::tile_n, per_column = groups / block_layout::array_cols;
        const size_t per_core = groups / decode_core_rows_;
        const size_t stripe = paired ? block_layout::paired_band(group, groups, decode_core_rows_)
                                     : (group % block_layout::array_cols) * per_column + group / block_layout::array_cols;
        const size_t dma_group = (stripe % per_core) * decode_core_rows_ + stripe / per_core;
        return result + (slot * groups + dma_group) * grouped_rows_ * block_layout::tile_n;
    }

    // One row's 2,304 sums of a bfp16 launch.
    void gather_bfp_row(const float* result, size_t slot, size_t row, bool gate_up, float* out) const {
        const size_t blocks = block_layout::tile_n / 8;
        for (size_t group = 0; group < width / block_layout::tile_n; ++group) {
            const float* from = bfp_band(result, slot, group, gate_up && paired_gate_up_) + (row / 8) * blocks * 64 +
                                (row % 8) * 8;
            for (size_t block = 0; block < blocks; ++block)
                std::memcpy(out + group * block_layout::tile_n + block * 8, from + block * 64, 8 * sizeof(float));
        }
    }

    // A block's token rows as bfp16 blocks, once: each row is the gate/up operand of eight experts, and encoding
    // it is three times the copy of its 288 blocks.
    void grouped_rows(const float* base, size_t count) override {
        encoded_base_ = nullptr;
        if (!prefill_bfp_ || count < 64) return;
        constexpr size_t row_bytes = width / 8 * BFP16_BLOCK_BYTES;
        encoded_.resize(count * row_bytes);
        auto* out = encoded_.data();
#pragma omp parallel for schedule(static)
        for (long long row = 0; row < static_cast<long long>(count); ++row)
            for (size_t cb = 0; cb < width / 8; ++cb)
                bfp16_encode_block(base + static_cast<size_t>(row) * width + 8 * cb,
                                   out + static_cast<size_t>(row) * row_bytes + cb * BFP16_BLOCK_BYTES);
        encoded_base_ = base;
        encoded_count_ = count;
    }

    bool grouped_sources(const float* const* rows) override {
        if (!prefill_bfp_) return false;
        grouped_sources_ = rows;
        return true;
    }

    bool grouped_situ(size_t index, const ExpertRows&, SituRow situ, float gate_cap, float up_cap) override {
        if (!prefill_bfp_) return false;
        if (index > 1) fail("invalid overlapped expert lane");
        situ_sums_ = fetch(lanes_[index]);
        situ_ = situ;
        situ_gate_cap_ = gate_cap;
        situ_up_cap_ = up_cap;
        return true;
    }

    bool reduce_grouped(size_t index, const ExpertRows& counts, const size_t* tokens, const float* weights,
                        float* out) override {
        if (!prefill_bfp_) return false;
        if (index > 1) fail("invalid overlapped expert lane");
        const float* result = fetch(lanes_[2 + index]);
        const size_t groups = width / block_layout::tile_n, blocks = block_layout::tile_n / 8;
        bool finite = true;
        // By band: a token can sit in two slots of a group, and each band adds its rows in slot order.
#pragma omp parallel for schedule(static) reduction(&& : finite)
        for (long long g = 0; g < static_cast<long long>(groups); ++g) {
            const size_t group = static_cast<size_t>(g);
            float check = 0;
            for (size_t slot = 0; slot < slots; ++slot) {
                const float* band = bfp_band(result, slot, group, false);
                for (size_t row = 0; row < counts[slot]; ++row) {
                    const size_t cell = slot * grouped_rows_ + row;
                    const float weight = weights[cell];
                    const float* from = band + (row / 8) * blocks * 64 + (row % 8) * 8;
                    float* to = out + tokens[cell] * width + group * block_layout::tile_n;
#ifdef __AVX2__
                    // Eight sums a block: the same product and sum for each, and a sum of everything for the
                    // finite check.
                    const __m256 scale = _mm256_set1_ps(weight);
                    __m256 seen = _mm256_setzero_ps();
                    for (size_t block = 0; block < blocks; ++block) {
                        const __m256 value = _mm256_loadu_ps(from + block * 64);
                        seen = _mm256_add_ps(seen, value);
                        _mm256_storeu_ps(to + block * 8, _mm256_add_ps(_mm256_loadu_ps(to + block * 8), _mm256_mul_ps(scale, value)));
                    }
                    alignas(32) float lanes[8];
                    _mm256_store_ps(lanes, seen);
                    for (const float lane : lanes) check += lane;
#else
                    for (size_t block = 0; block < blocks; ++block)
                        for (size_t j = 0; j < 8; ++j) {
                            const float value = from[block * 64 + j];
                            check += value;
                            to[block * 8 + j] += weight * value;
                        }
#endif
                }
            }
            finite = finite && std::isfinite(check);
        }
        if (!finite) {
            failed_ = true;
            fail("non-finite output from a bfp16 expert group");
        }
        return true;
    }

    void unpack_grouped_bfp(const float* result, const ExpertRows& counts, bool paired, float* output) {
        const size_t groups = width / block_layout::tile_n, per_column = groups / block_layout::array_cols;
        const size_t per_core = groups / decode_core_rows_, tile = grouped_rows_ * block_layout::tile_n;
        const size_t blocks = block_layout::tile_n / 8;
        const long long total = static_cast<long long>(slots * groups);
        bool finite = true;
#pragma omp parallel for schedule(static) reduction(&& : finite)
        for (long long at = 0; at < total; ++at) {
            const size_t slot = static_cast<size_t>(at) / groups, group = static_cast<size_t>(at) % groups;
            const size_t stripe = paired ? block_layout::paired_band(group, groups, decode_core_rows_)
                                         : (group % block_layout::array_cols) * per_column + group / block_layout::array_cols;
            const size_t dma_group = (stripe % per_core) * decode_core_rows_ + stripe / per_core;
            const float* source = result + (slot * groups + dma_group) * tile;
            for (size_t row = 0; row < counts[slot]; ++row) {
                float* out = output + (slot * grouped_rows_ + row) * width + group * block_layout::tile_n;
                const float* from = source + (row / 8) * blocks * 64 + (row % 8) * 8;
                for (size_t block = 0; block < blocks; ++block) std::memcpy(out + block * 8, from + block * 64, 8 * sizeof(float));
                finite = finite && all_finite(out, block_layout::tile_n);
            }
        }
        if (!finite) {
            failed_ = true;
            fail("non-finite output from a bfp16 expert group");
        }
    }

    void read_grouped(bool down, size_t index, const ExpertRows& counts, float* output) override {
        if (index > 1) fail("invalid overlapped expert lane");
        auto& lane = lanes_[(down ? 2 : 0) + index];
        const float* result = fetch(lane);
        if (lane.bfp)
            unpack_grouped_bfp(result, counts, paired_gate_up_ && !down, output);
        else if (lane.int_sums)
            block_layout::unpack_grouped_sums(result, counts.data(), slots, decode_core_rows_, width,
                                              lane.row_shifts.data(), lane.weight_shifts.data(), output,
                                              paired_gate_up_ && !down);
        else
            block_layout::unpack_grouped_output(result, counts.data(), slots, grouped_rows_, decode_core_rows_, width,
                                                output, paired_gate_up_ && !down);
    }

    bool grouped_routed(const GgufFile& gate_up_file, const std::string& gate_up, const GgufFile& down_file,
                        const std::string& down, float gate_cap, float up_cap, bool verify) const override {
        // Prefill keeps two launches per group: the fused group measured slower over 1,024 tokens.
        if (!grouped_fused_ || separate_groups_ || (!verify && !fused_prefill_) || gate_cap != 4.0f || up_cap != 25.0f ||
            !prefill_overlap_available())
            return false;
        const auto type = gate_up_file.tensor(gate_up).type;
        return type == down_file.tensor(down).type &&
               (type == GgufFile::Type::IQ4_NL || type == GgufFile::Type::Q8_0);
    }

    void stage_grouped_routed(const GgufFile& gate_up_file, const std::string& gate_up, const GgufFile& down_file,
                              const std::string& down, size_t layer, size_t index, const ExpertIds& group,
                              const ExpertRows& counts, const float* input) override {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const auto& up_info = gate_up_file.tensor(gate_up);
        const bool iq4 = expert_iq4(up_info);
        if (index > 1 || layer >= layers || !counts.front() || up_info.dims != std::vector<uint64_t>{width, width, experts} ||
            down_file.tensor(down).dims != std::vector<uint64_t>{expert_width, width, experts})
            fail("unsupported fused expert group for " + gate_up);
        const bool split = shared_prefill_q8_ && !iq4;
        auto& format = block_formats_[iq4 ? 0 : 1];
        auto& pools = split ? singleton_pools_ : compact_pools_;
        auto& up_pool = pools[layer * 2];
        auto& down_pool = pools[layer * 2 + 1];
        bool cold = !format || !up_pool.bo || !down_pool.bo;
        for (size_t slot = 0; slot < slots && !cold; ++slot)
            cold = counts[slot] && (group[slot] >= experts || !up_pool.packed[group[slot]] || !down_pool.packed[group[slot]]);
        // Create contexts and buffers, and upload weights, with nothing in flight.
        if (cold) settle_all();
        if (!format)
            format = std::make_unique<CompactFormat>(device_, root_, "prefill", slots * grouped_rows_, iq4, true, nullptr,
                                                     split, true);
        auto& stream = *format->fused;
        auto& lane = lane_at(index);
        if (in_flight(lane) || lane.done) fail("an overlapped expert lane is still in use");
        const size_t a_bytes = block_layout::input_bytes(grouped_rows_, width);
        ExpertIds ids = group;
        auto* activation = lane.input.map<uint8_t*>();
        for (size_t slot = 0; slot < slots; ++slot) {
            if (counts[slot]) {
                pack_expert(up_pool, stream.up_bytes, stream.up_stride, gate_up_file, gate_up, iq4, width, ids[slot], split);
                pack_expert(down_pool, stream.down_bytes, stream.down_stride, down_file, down, iq4, expert_width, ids[slot],
                            split);
            } else {
                ids[slot] = ids.front();
            }
            block_layout::pack_input(input + slot * grouped_rows_ * width, counts[slot], grouped_rows_, width,
                                     activation + slot * a_bytes);
        }
        lane.input.sync(XCL_BO_SYNC_BO_TO_DEVICE, slots * a_bytes, 0);
        lane.patch = nullptr;
        lane.route = nullptr;
        lane.fused = &stream;
        lane.down_weights = &down_pool.bo;
        lane.ids = ids;
        lane.instruction = stream.instruction;
        lane.kernel = &format->kernel;
        lane.weights = &up_pool.bo;
        lane.count = stream.count;
        lane.floats = slots * grouped_rows_ * width;
        lane.tensor = "fused experts " + down;
        lane.expert = true;
        lane.int_sums = false;
        lane.staged = true;
    }

    void read_grouped_routed(size_t index, const ExpertRows& counts, float* output) override {
        if (index > 1) fail("invalid overlapped expert lane");
        const float* result = fetch(lanes_[index]);
        block_layout::unpack_grouped_output(result, counts.data(), slots, grouped_rows_, decode_core_rows_, width, output);
    }

    void finish_grouped() noexcept override {
        release_lanes();
        encoded_base_ = nullptr;
    }

    bool block_experts_available() const override { return block_rows_ || grouped_rows_; }
    size_t grouped_block_rows() const override { return grouped_rows_; }
    bool dense_attention_available() const override { return dense_ != nullptr; }
    bool singleton_attention_available() const override { return singleton_ != nullptr; }
    std::array<int, 2> kv_cache_bits() const override { return {kv_record_.key_bits, kv_record_.value_bits}; }
    bool aligned_attention_chunks() const override { return aligned_chunks_; }

    void reset_attention_cache(uint64_t sequence) noexcept override {
        if (wide_old_) wide_old_->packed_keys.clear(sequence);
        wide_old_cache_exhausted_ = false;
        if (near_) near_->clear_encoded();
    }

    // The attention gate runs as IQ4_NL: decode and verify rows read it on the fused stream's IQ4_NL columns
    // (manifest singleton_decode fused_iq4_gate), and the prefill routes, which read Q8_0 rows, take the same
    // values (requantized_q8_rows). 3.5 MB less of the 22.9 MB a decode row's input projection moves; llama.cpp
    // with the gate requantized the same way is 0.0017 nats from itself. INKLING2_TEST_Q8_GATE=1 keeps Q8_0.
    bool iq4_gate() const { return singleton_ && singleton_->iq4_gate; }

    // The Q8_0 rows that a prefill route packs for `tensor`: the file's, or `swapped` filled with the gate's
    // requantized values.
    const uint8_t* dense_rows(const char* tensor, const uint8_t* source, size_t rows, size_t inputs,
                              std::vector<uint8_t>& swapped) const {
        if (!iq4_gate() || std::string_view(tensor) != "attn_gate") return source;
        swapped = requantized_q8_rows(source, rows, inputs / 32);
        return swapped.data();
    }

    bool project_attention_inputs(const GgufFile& file, size_t layer, size_t rows,
                                  const std::array<const float*, 3>& inputs,
                                  const Inkling2AttentionProjections& out) override {
        if (!dense_) return false;
        place_host_threads();
        using namespace attention_layout;
        using namespace dense_layout;
        const Part q{"attn_q", q_width, out.query}, k{"attn_k", kv_width, out.key}, v{"attn_v", kv_width, out.value};
        const Part gate{"attn_gate", q_width, out.gate}, rel{"attn_rel", heads * relative_dim, out.relative};
        const Part sink{"attn_sink_proj", heads, out.sinks};
        if (singleton_ && rows == 1) {
            // The gate's rows are on the stream's IQ4_NL columns when the bundle has that stream (iq4_gate()).
            project_singleton(file, layer, 0, inputs, {
                {q.tensor, q.outputs, 0, q.dst}, {k.tensor, k.outputs, 1, k.dst}, {v.tensor, v.outputs, 2, v.dst},
                {gate.tensor, gate.outputs, 0, gate.dst, iq4_gate()}, {rel.tensor, rel.outputs, 0, rel.dst},
                {sink.tensor, sink.outputs, 0, sink.dst},
            });
            return true;
        }
        const bool bfp = bfp_block(rows);
        // The host's row work (after_dense_rows) goes behind the launches of the projection that completes a row.
        const auto work = std::move(dense_rows_work_);
        dense_rows_work_ = nullptr;
        if (inputs[0] == inputs[1] && inputs[0] == inputs[2]) {
            if (bfp) project_bfp_dense(file, layer, Fused, rows, inputs[0], {q, k, v, gate, rel, sink}, work);
            else project_dense(file, layer, Fused, rows, inputs[0], {q, k, v, gate, rel, sink});
        } else if (bfp) {
            project_bfp_dense(file, layer, Query, rows, inputs[0], {q, gate, rel, sink});
            project_bfp_dense(file, layer, Key, rows, inputs[1], {k});
            project_bfp_dense(file, layer, Value, rows, inputs[2], {v}, work);
        } else {
            project_dense(file, layer, Query, rows, inputs[0], {q, gate, rel, sink});
            project_dense(file, layer, Key, rows, inputs[1], {k});
            project_dense(file, layer, Value, rows, inputs[2], {v});
        }
        if (work && !bfp) work(0, rows);
        return true;
    }

    bool project_attention_output(const GgufFile& file, size_t layer, size_t rows, const float* input,
                                  float* output) override {
        if (!dense_) return false;
        if (singleton_ && rows == 1)
            project_singleton(file, layer, 1, {input, input, input}, {{"attn_output", width, 0, output}});
        else if (bfp_block(rows))
            project_bfp_dense(file, layer, dense_layout::Output, rows, input, {{"attn_output", width, output}});
        else project_dense(file, layer, dense_layout::Output, rows, input, {{"attn_output", width, output}});
        return true;
    }

    size_t singleton_rows() const override { return singleton_ && dense_ ? shared_dense::activations : 0; }

    bool project_attention_inputs_rows(const GgufFile& file, size_t layer, size_t rows, const float* input,
                                       const Inkling2AttentionProjections& out) override {
        if (!singleton_rows() || rows > singleton_rows()) return false;
        using namespace attention_layout;
        project_singleton_rows(file, layer, 0, rows, input, {
            {"attn_q", q_width, 0, out.query}, {"attn_k", kv_width, 1, out.key}, {"attn_v", kv_width, 2, out.value},
            {"attn_gate", q_width, 0, out.gate, iq4_gate()}, {"attn_rel", heads * relative_dim, 0, out.relative},
            {"attn_sink_proj", heads, 0, out.sinks},
        });
        return true;
    }

    bool project_attention_output_rows(const GgufFile& file, size_t layer, size_t rows, const float* input,
                                       float* output) override {
        if (!singleton_rows() || rows > singleton_rows()) return false;
        project_singleton_rows(file, layer, 1, rows, input, {{"attn_output", width, 0, output}});
        return true;
    }

    bool apply_loop_controllers(const GgufFile& file, size_t layer, size_t first, size_t count, size_t rows, float eps,
                                const float* const* x, const float* const* message, float* const* out) override {
        using namespace controller_layout;
        uint32_t eps_bits;
        std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
        const bool known = (first == 0 && count == 3) || (first == 3 && count == 1);
        if (!controller_ || eps_bits != controller_->eps_bits || !known) return false;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (layer < first_layer || layer >= first_layer + core_layers) fail("loop controller outside the core layers");
        auto& weights = controller_->weights[layer - first_layer];
        if (!weights) {
            auto packed = xrt::ext::bo(device_, padded_bo(4 * bytes));
            pack(file, layer, packed.map<uint16_t*>());
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, 4 * bytes, 0);
            weights = std::move(packed);
        }
        const auto& program = controller_->programs[first == 3];
        auto* staged = controller_->activations.map<float*>();
        for (size_t at = 0; at < rows; at += controller_layout::rows) {
            const size_t valid = std::min(controller_layout::rows, rows - at);
            for (size_t n = 0; n < count; ++n) {
                float* dst = staged + n * activation_floats;
                for (size_t row = 0; row < valid; ++row) {
                    const float* xs = x[n] + (at + row) * width;
                    const float* ms = message[n] + (at + row) * width;
                    for (size_t j = 0; j < width; j += chunk, dst += 2 * chunk) {
                        std::memcpy(dst, xs + j, chunk * sizeof(float));
                        std::memcpy(dst + chunk, ms + j, chunk * sizeof(float));
                    }
                }
                std::fill_n(dst, (controller_layout::rows - valid) * 2 * width, 0.0f);
            }
            controller_->activations.sync(XCL_BO_SYNC_BO_TO_DEVICE, count * activation_floats * sizeof(float), 0);
            const float* result = dispatch(controller_->kernel, program.instruction, program.count, weights,
                                           controller_->activations, nullptr, controller_->outputs,
                                           count * output_floats, "loop controller");
            for (size_t n = 0; n < count; ++n)
                std::memcpy(out[n] + at * width, result + n * output_floats, valid * width * sizeof(float));
        }
        return true;
    }

    // A decode row whose visit is one lined launch takes the tier's merged stream when the bundle has one: the
    // head cores scale the row's output by `factors` and hand it to the output projection in the same launch
    // (designs/inkling2/gated_output.h), so the token saves a launch and the host's gating and packing a visit.
    // The factors, the row's 1 / mass and the projection's row scales are rounded to BF16 on that route, which
    // the two-launch route does not do: its rows differ from a verify pass's by parts in a thousand.
    bool gated_attention() const override {
        return attention_ && singleton_ && dense_ && !merged_off_ && !attention_->merged.empty();
    }

    bool project_attention_gated(const Inkling2AttentionView& view, const float* factors, const GgufFile& file,
                                 size_t layer, float* output, std::vector<float>& attention) override {
        GatedOutput request{factors, &file, layer, output};
        if (gated_attention() && view.rows == 1) gated_ = &request;
        try {
            attention = project_attention(view);
        } catch (...) {
            gated_ = nullptr;
            throw;
        }
        gated_ = nullptr;
        // Test-only: INKLING2_TEST_MERGED_CHECK=1 runs the two launches as well and prints how far the row is
        // from theirs.
        static const bool check = std::getenv("INKLING2_TEST_MERGED_CHECK") != nullptr;
        if (check && request.done) {
            auto two = project_attention(view);
            for (size_t j = 0; j < two.size(); ++j) two[j] *= factors[j];
            std::vector<float> reference(width);
            project_singleton(file, layer, 1, {two.data(), two.data(), two.data()},
                              {{"attn_output", width, 0, reference.data()}});
            double worst = 0, peak = 0, squares = 0, norm = 0;
            for (size_t j = 0; j < width; ++j) {
                const double miss = static_cast<double>(output[j]) - reference[j];
                worst = std::max(worst, std::fabs(miss));
                peak = std::max(peak, std::fabs(static_cast<double>(reference[j])));
                squares += miss * miss;
                norm += static_cast<double>(reference[j]) * reference[j];
            }
            std::fprintf(stderr, "inkling_merged_check layer=%zu position=%zu max=%.3e peak=%.3e rel_rms=%.3e\n",
                         layer, view.position, worst, peak, std::sqrt(squares / (norm + 1e-30)));
        }
        return request.done;
    }

    std::vector<float> project_attention(const Inkling2AttentionView& view) override {
        if (!attention_) return {};
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        // Drop prefill-only copies on decode. Retired rows still need their archive.
        if (view.rows == 1 && wide_old_ && !wide_old_->packed_keys.has_retired())
            wide_old_->packed_keys.clear(view.sequence);
        using namespace attention_layout;
        if (near_chunks_ && !near_bypass_ && near_eligible(view)) {
            auto result = project_near(view);
            if (std::getenv("INKLING2_TEST_NEAR_CHECK")) check_near(view, result);
            return result;
        }
        std::vector<float> out(view.rows * q_width);
        auto& attn = *attention_;
        const auto& mode = attn.modes[attn.shared && !attn.singleton && !view.iq4_gate_up ? 1 : 0];
        const size_t query_size = kv_heads * mode.rows_per_column * mode.stride;
        const auto& table = attn.relative_table(view);
        std::vector<float> peaks(view.rows * heads), masses(peaks.size());
        const size_t tier_keys = mode.tiers.back().chunks * key_rows;
        const size_t old_keys = view.position >= extent ? view.position - extent + 1 : 0;
        const size_t shared_end = !view.window && view.rows > query_rows ? old_keys / tier_keys * tier_keys : 0;
        const size_t wide_end = project_wide_old(view, shared_end, out.data(), peaks.data(), masses.data());
        auto* query = attn.query.map<uint8_t*>();
        // A Q8 K/V image has row mode only: every block goes through it, at most decode_rows rows a dispatch.
        const bool q8 = attn.record.q8();
        const size_t group_rows = q8 ? decode_rows : query_rows;
        // A query group's BF16 payload is independent of the K/V tier. With interleaved
        // groups, retain each packed payload on the host and write the tier header on use.
        if (shared_end && !q8) {
            attn.packed_queries.resize((view.rows + query_rows - 1) / query_rows * query_size);
            for (size_t token = 0; token < view.rows; token += query_rows)
                pack_query(view, token, std::min(query_rows, view.rows - token), {},
                           attn.packed_queries.data() + token / query_rows * query_size,
                           mode.stride, mode.rows_per_column);
        }
        size_t resident_query = view.rows, resident_rows = 0;
        // Single-tile decode and verify use the keys-as-lanes kernel mode.
        const bool row_mode = q8 || (decode_attention_ && aligned_chunks_ && attn.shared && view.rows <= decode_rows &&
                                     !(wide_old_ && wide_old_->packed_keys.has_retired()));
        if (q8 && wide_old_ && wide_old_->packed_keys.has_retired())
            fail("a Q8 K/V cache cannot read retired attention keys");
        // Row mode (decode, verify, and any block of a quantized cache that comes this way): the bias of a row is
        // one line per head, read by every chunk's packer. Every row count takes the lines, so a row has the same
        // bias in a pass of any width.
        Inkling2AttentionView lined = view;
        if (row_mode) lined.bias_lines = attn.bias_lines(view);
        // `in_query`: the launch's bias goes into the query records (a lined tier), so the tile's records keep
        // the bias they have; cleared when the keys are not in a resident tile, whose records are written whole.
        const auto upload_keys = [&](size_t position, size_t rows, size_t first, size_t last,
                                     const Tier& tier, bool* in_query = nullptr) -> xrt::bo& {
            const size_t used = used_chunks(first, last), bytes = attn.record.bytes();
            if (auto* tile = row_mode ? resident_tile(view, first, tier_keys, tier) : nullptr) {
                const size_t lowest = pack_kv_rows_resident(lined, position, rows, first, last, tier.chunks,
                                                            tile->bo.map<uint8_t*>(), tile->packed, tile->fixed,
                                                            decode_rows, attn.record, tile->zeros,
                                                            !(in_query && *in_query));
                if (lowest < used) {
                    if (!lowest && used == tier.chunks) tile->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_heads * used * bytes, 0);
                    else for (size_t head = 0; head < kv_heads; ++head)
                        tile->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (used - lowest) * bytes,
                                      (head * tier.chunks + lowest) * bytes);
                }
                return tile->bo;
            }
            if (in_query) *in_query = false;
            const auto* archive = wide_old_ && wide_old_->packed_keys.has_retired() ? &wide_old_->packed_keys : nullptr;
            if (q8) pack_kv_rows_q8(lined, position, rows, first, last, tier.chunks, attn.kv.map<uint8_t*>(), attn.record);
            else if (row_mode) pack_kv_rows(lined, position, rows, first, last, tier.chunks, attn.kv.map<uint16_t*>());
            else pack_kv(view, table, position, first, last, tier.chunks, attn.kv.map<uint16_t*>(), archive);
            if (used == tier.chunks) attn.kv.sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_heads * used * bytes, 0);
            else for (size_t head = 0; head < kv_heads; ++head)
                attn.kv.sync(XCL_BO_SYNC_BO_TO_DEVICE, used * bytes, head * tier.chunks * bytes);
            return attn.kv;
        };
        // `in_query`: the tier's lined stream runs, with the row's bias in the query records. `merged`: its merged
        // stream runs instead, and the launch's result is the output projection's (project_attention_gated).
        size_t launches = 0;
        const auto attend_tile = [&](size_t token, size_t rows, size_t first, size_t last, bool sink, const Tier& tier,
                                     const xrt::bo& kv, bool fixed = false, const Tier* in_query = nullptr,
                                     const MergedTier* merged = nullptr) {
            ++launches;
            const QueryHeader header{static_cast<int32_t>(view.position + token), static_cast<int32_t>(first),
                                     static_cast<int32_t>(last), static_cast<int32_t>(view.window), sink,
                                     0, row_mode ? static_cast<int32_t>(rows) : 0, aligned_chunks_};
            if (q8) {
                // The codes of a row group are packed once; later tiles of the group rewrite the headers.
                if (resident_query == token && resident_rows == rows)
                    pack_query_header_q8(header, fixed, query, mode.stride, mode.rows_per_column, in_query != nullptr,
                                         merged != nullptr);
                else
                    pack_query_q8(view, token, rows, header, fixed, query, mode.stride, mode.rows_per_column,
                                  in_query != nullptr, merged != nullptr);
                resident_rows = rows;
                if (in_query) {
                    // The row's bias of each head for the tile's chunks, as pack_row_bias writes it into a record.
                    const size_t used = used_chunks(first, last);
                    for (size_t head = 0; head < heads; ++head) {
                        auto* lines = reinterpret_cast<float*>(
                            query_record(query, head, mode.stride, mode.rows_per_column) + q8_line_at);
                        for (size_t chunk = 0; chunk < used; ++chunk)
                            line_bias(lined, view.position + token, token, head, first + chunk * key_rows, last,
                                      lines + chunk * key_rows);
                    }
                }
                if (merged) {
                    // The row's gate factors of each head: eight BF16 and eight zeros for each eight dims.
                    for (size_t head = 0; head < heads; ++head) {
                        auto* packed = reinterpret_cast<uint16_t*>(
                            query_record(query, head, mode.stride, mode.rows_per_column) + q8_gate_at);
                        const float* factors = gated_->factors + (token * heads + head) * dim;
                        std::memset(packed, 0, dim / 8 * q8_gate_group * sizeof(uint16_t));
                        for (size_t d = 0; d < dim; ++d) packed[d / 8 * q8_gate_group + d % 8] = f32_to_bf16(factors[d]);
                    }
                }
            } else if (resident_query != token && !shared_end) {
                pack_query(view, token, rows, header, query, mode.stride, mode.rows_per_column);
            } else {
                if (resident_query != token)
                    std::memcpy(query, attn.packed_queries.data() + token / query_rows * query_size, query_size);
                for (size_t head = 0; head < heads; ++head)
                    std::memcpy(query_record(query, head, mode.stride, mode.rows_per_column), header.data(), sizeof(header));
            }
            resident_query = token;
            if (row_mode)
                for (size_t head = 0; head < heads; ++head)
                    reinterpret_cast<int32_t*>(query_record(query, head, mode.stride, mode.rows_per_column))[5] =
                        static_cast<int32_t>(head % group);
            attn.query.sync(XCL_BO_SYNC_BO_TO_DEVICE, query_size, 0);
            if (merged) {
                const auto& shape = singleton_->dense.at(1).shape;
                const std::initializer_list<shared_dense::Part> parts{{"attn_output", width, 0, gated_->output}};
                const auto& weights = singleton_weights(*gated_->file, gated_->layer, 1, parts);
                // The launch drains every activation row of the sums; only the row's values are checked. A zero
                // mass or a non-finite sum gives the tiles a NaN scale, and so a non-finite row.
                const auto* sums = dispatch(mode.kernel, merged->insts, merged->count, attn.query, kv, &weights,
                                            attn.merged_result, shape.drained_floats(), "gated attention output",
                                            false);
                shared_dense::unpack_parts(shape, sums, false, parts);
                if (!all_finite(gated_->output, width)) fail("non-finite output from the gated attention launch");
                gated_->done = true;
                return;
            }
            const Tier& stream = in_query ? *in_query : tier;
            const auto* partial = dispatch(mode.kernel, stream.insts, stream.count, attn.query, kv, attn.result,
                                           kv_heads * mode.output_column, "relative attention");
            if (attn.shared)
                merge_attention_tile<true>(partial, token, rows, out.data(), peaks.data(), masses.data(), q8);
            else merge_attention_tile<false>(partial, token, rows, out.data(), peaks.data(), masses.data());
        };

        // Reuse complete full-attention tiers that are outside the relative
        // extent of every query in the block. Each query still merges the same
        // tiers in ascending key order.
        for (size_t first = wide_end; first < shared_end; first += tier_keys) {
            const size_t last = first + tier_keys;
            const auto& tier = mode.tiers.back();
            const xrt::bo* kv = q8 ? nullptr : &upload_keys(view.position, view.rows, first, last, tier);
            for (size_t token = 0; token < view.rows; token += group_rows) {
                const size_t rows = std::min(group_rows, view.rows - token);
                // The row bias of a Q8 record belongs to the group.
                if (q8) kv = &upload_keys(view.position + token, rows, first, last, tier);
                attend_tile(token, rows, first, last, first == 0, tier, *kv);
            }
        }
        // Decode and verify rows of a quantized cache read whole static tiles first: keys that lie past the
        // relative extent of the row (the bias is zero) in records without a bias. A row's static range depends
        // on its own position only, so verify and decode walk the same tiles for a token: a group ends where
        // the range of its rows would differ.
        const Tier* fixed_tier = q8 && !view.window && view.rows <= decode_rows && !static_kv_off_
                                     ? attn.static_tier.get() : nullptr;
        const size_t fixed_keys = fixed_tier ? fixed_tier->chunks * key_rows : 1;
        const auto fixed_range = [&](size_t position) {
            return fixed_tier && position + 1 >= extent ? (position + 1 - extent) / fixed_keys * fixed_keys : 0;
        };
        for (size_t token = 0, rows = 0; token < view.rows; token += rows) {
            rows = std::min(group_rows, view.rows - token);
            const size_t position = view.position + token;
            size_t fixed_end = fixed_range(position);
            while (rows > 1 && fixed_range(position + rows - 1) != fixed_end) --rows;
            const size_t end = position + rows;
            const size_t visible_first = view.window && position + 1 > view.window ? position + 1 - view.window : 0;
            const size_t first_key = aligned_chunks_ ? visible_first / key_rows * key_rows : visible_first;
            for (size_t first = 0; first < fixed_end; first += fixed_keys) {
                const auto* tile = static_tile(view, first);
                if (!tile) {
                    // No room under the resident cap: the ordinary tiles take over from here.
                    fixed_end = first;
                    break;
                }
                attend_tile(token, rows, first, first + fixed_keys, first == 0, *fixed_tier, tile->bo, true);
            }
            for (size_t first = std::max({first_key, shared_end, fixed_end}); first < end;) {
                const size_t last = std::min(end, first + tier_keys);
                const size_t chunks = (last - first + key_rows - 1) / key_rows;
                const auto& tier = *std::lower_bound(mode.tiers.begin(), mode.tiers.end(), chunks,
                    [](const Tier& t, size_t n) { return t.chunks < n; });
                // One decode row of a quantized cache takes the tier's lined stream when the bundle has one.
                const Tier* lined_tier = q8 && rows == 1 && !lined_off_ ? attn.lined_for(tier.chunks) : nullptr;
                bool in_query = lined_tier != nullptr;
                const auto& kv = upload_keys(position, rows, first, last, tier, &in_query);
                // The visit's only launch can go on to the output projection.
                const MergedTier* merged_tier = gated_ && in_query && !launches && !wide_end && last == end
                                                    ? attn.merged_for(tier.chunks) : nullptr;
                attend_tile(token, rows, first, last, first == first_key, tier, kv, false, in_query ? lined_tier : nullptr,
                            merged_tier);
                if (merged_tier) return {};
                first = last;
            }
        }
        for (size_t lane = 0; lane < masses.size(); ++lane) {
            if (!(masses[lane] > 0) || !std::isfinite(masses[lane])) fail("invalid relative attention denominator");
            const float recip = 1.0f / masses[lane];
            auto* dest = out.data() + lane * dim;
            for (size_t d = 0; d < dim; ++d) dest[d] *= recip;
        }
        if (row_mode && std::getenv("INKLING2_TEST_NEAR_CHECK")) {
            const auto err = reference_errors(view, out);
            std::fprintf(stderr, "row-check visit %zu position %zu rows %zu window %zu median %e max %e\n",
                         view.visit, view.position, view.rows, view.window, err[err.size() / 2], err.back());
        }
        return out;
    }

    std::vector<float> project_block(const GgufFile& file, const std::string& tensor, size_t layer, bool down,
                                     size_t expert, const float* input, size_t rows) override {
        if (!block_rows_) return {};
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const size_t cols = down ? expert_width : width;
        const auto& info = file.tensor(tensor);
        const bool iq4 = expert_iq4(info);
        if ((!iq4 && info.type != GgufFile::Type::Q8_0) || info.dims != std::vector<uint64_t>{cols, width, experts} ||
            layer >= layers || expert >= experts)
            fail("unsupported block weight tensor or expert ID for " + tensor);

        auto& format = block_formats_[iq4 ? 0 : 1];
        if (!format) format = std::make_unique<CompactFormat>(device_, root_, "block", block_rows_, iq4, false);
        auto& stream = format->streams[down];
        auto& pool = compact_pools_[layer * 2 + down];
        const size_t offset = expert * stream.stride;
        pack_compact_expert(pool, stream, file, tensor, iq4, cols, expert);
        auto* words = stream.instruction.map<uint32_t*>();
        for (const auto& [word, within] : stream.fills) words[word] = static_cast<uint32_t>(offset + within);
        stream.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        std::vector<float> output(rows * width);
        for (size_t at = 0; at < rows; at += block_rows_) {
            const size_t real = std::min(block_rows_, rows - at);
            block_layout::pack_input(input + at * cols, real, block_rows_, cols, input_.map<uint8_t*>());
            input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, block_layout::input_bytes(block_rows_, cols), 0);
            const auto* result = dispatch(format->kernel, stream.instruction, stream.count, pool.bo,
                                          block_rows_ * width, tensor);
            block_layout::unpack_output(result, real, block_rows_, width, output.data() + at * width);
        }
        return output;
    }

    bool project_grouped_blocks(const GgufFile& file, const std::string& tensor, size_t layer, bool down,
                                const ExpertIds& ids, const ExpertRows& counts, const float* input,
                                float* output) override {
        if (!grouped_rows_) return false;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (prefill_bfp_) fail("the bfp16 grouped experts run on the overlapped route only");
        const size_t cols = down ? expert_width : width;
        const auto& info = file.tensor(tensor);
        const bool iq4 = expert_iq4(info);
        if ((!iq4 && info.type != GgufFile::Type::Q8_0) || info.dims != std::vector<uint64_t>{cols, width, experts} ||
            layer >= layers || !counts.front())
            fail("unsupported grouped block tensor or empty batch for " + tensor);
        const bool split = shared_prefill_q8_ && !iq4;
        auto& format = block_formats_[iq4 ? 0 : 1];
        if (!format)
            format = std::make_unique<CompactFormat>(device_, root_, "prefill", slots * grouped_rows_, iq4, true, nullptr, split,
                                                     grouped_fused_, prefill_bfp_);
        project_packed_group(*format, file, tensor, layer, down, iq4, cols, grouped_rows_, ids, counts, input, output, split);
        return true;
    }

    std::vector<float> project_logits(const GgufFile& file, const float* input) override {
        if (!head_) return {};
        if (head_screen_available_ && !head_screen_off_) {
            auto logits = screened_logits(file, input);
            if (head_screen_check_) check_screen(file, input, logits);
            return logits;
        }
        const auto* result = run_head(*head_, file, input, 1);
        return {result, result + vocab};
    }

    std::vector<float> project_logits_pair(const GgufFile& file, const float* input) override {
        // With the screening head every row takes it, so that a verify row's logits are a decode row's bit for
        // bit: two screens cost what one pair launch does.
        if (!head_pair_available_ || (head_screen_available_ && !head_screen_off_)) return {};
        if (!head_pair_) head_pair_ = std::make_unique<Head>(device_, root_, "head-pair", 2);
        const auto* result = run_head(*head_pair_, file, input, 2);
        std::vector<float> logits(2 * vocab);
        for (size_t start = 0; start < vocab; start += head_band) {
            const size_t count = std::min(head_band, vocab - start);
            std::copy_n(result + 2 * start, count, logits.data() + start);
            std::copy_n(result + 2 * start + head_band, count, logits.data() + vocab + start);
        }
        return logits;
    }

private:
    static const uint8_t* head_rows_q8(const GgufFile& file) {
        const std::string tensor = "output.weight";
        const auto& info = file.tensor(tensor);
        if (info.type != GgufFile::Type::Q8_0 || info.dims != std::vector<uint64_t>{width, file_vocab})
            fail("unsupported Q8 head weight tensor " + tensor);
        size_t bytes = 0;
        const auto* src = file.raw(tensor, &bytes);
        if (bytes != file_vocab * (width / 32) * 34) fail("unexpected Q8 head weight size");
        return src;
    }

    // One GGUF Q8_0 row against the hidden row, in FP32.
    static float head_row(const uint8_t* row, const float* x) {
#ifdef __AVX2__
        __m256 total = _mm256_setzero_ps();
        for (size_t block = 0; block < width / 32; ++block, row += 34, x += 32) {
            uint16_t scale;
            std::memcpy(&scale, row, sizeof(scale));
            __m256 sum = _mm256_setzero_ps();
            for (size_t j = 0; j < 32; j += 8) {
                const __m128i codes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 2 + j));
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)), _mm256_loadu_ps(x + j), sum);
            }
            total = _mm256_fmadd_ps(sum, _mm256_set1_ps(fp16_to_f32(scale)), total);
        }
        const __m128 half = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
        const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
        return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
#else
        float total = 0;
        for (size_t block = 0; block < width / 32; ++block, row += 34, x += 32) {
            uint16_t scale;
            std::memcpy(&scale, row, sizeof(scale));
            float sum = 0;
            for (size_t j = 0; j < 32; ++j) sum += static_cast<float>(static_cast<int8_t>(row[2 + j])) * x[j];
            total += sum * fp16_to_f32(scale);
        }
        return total;
#endif
    }

    // The plane of the Q8_0 head in the 4-bit head kernel's pool order: chunk c of a 64-row band holds rows
    // 32 (c % 2) of the band and inputs 256 (c / 2); in a chunk, 256 BF16 scales [input block][row], then the
    // codes as nibbles [row half][input][row in half], the even one low.
    static void pack_head_screen(const uint8_t* src, uint8_t* dst) {
        constexpr size_t row_bytes = width / 32 * 34, per_band = 2 * width / 256;
        const long long chunks = static_cast<long long>(screen_bytes / screen_chunk);
#pragma omp parallel for schedule(static)
        for (long long index = 0; index < chunks; ++index) {
            const size_t chunk = static_cast<size_t>(index), at = chunk % per_band;
            const size_t row0 = screen_band * (chunk / per_band) + 32 * (at % 2), block0 = 8 * (at / 2);
            auto* out = dst + chunk * screen_chunk;
            auto* scales = reinterpret_cast<uint16_t*>(out);
            auto* nibbles = out + 512;
            std::memset(out, 0, screen_chunk);
            for (size_t r = 0; r < 32 && row0 + r < file_vocab; ++r) {
                const uint8_t* row = src + (row0 + r) * row_bytes;
                for (size_t kb = 0; kb < 8; ++kb) {
                    const uint8_t* block = row + (block0 + kb) * 34;
                    uint16_t scale;
                    std::memcpy(&scale, block, sizeof(scale));
                    scales[kb * 32 + r] = f32_to_bf16(fp16_to_f32(scale) * screen_step);
                    for (size_t i = 0; i < 32; ++i) {
                        const float code = static_cast<float>(static_cast<int8_t>(block[2 + i]));
                        const long plane = std::clamp(std::lrint(code / screen_step), -8L, 7L) + 8;
                        const size_t nibble = (r / 16) * 4096 + (kb * 32 + i) * 16 + r % 16;
                        nibbles[nibble / 2] |= static_cast<uint8_t>(plane << (4 * (nibble & 1)));
                    }
                }
            }
        }
    }

    // The head's logits from the screening stream: the plane's logits for the whole vocabulary, and the GGUF rows
    // in FP32 for the largest.
    // The screening plane through the decode image (SingletonDecode::head): each Q8_0 code goes to the nearest
    // IQ4_NL value with the block's own scale (as BF16), so a code moves by at most half a gap of the table (6 to
    // 12 of 127, the small gaps near zero where most codes are). Tiles are in output order: core row r of a column
    // holds its bands 33r..33r+32, two K tiles a record (the IQ4_NL layout of pools.cpp).
    void pack_singleton_head(const uint8_t* src, uint8_t* dst) {
        using namespace singleton_head;
        static const std::array<int8_t, 16> values{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::array<uint8_t, 256> nearest{};
        for (int q = -128; q < 128; ++q) {
            int best = 0;
            for (int c = 1; c < 16; ++c)
                if (std::abs(values[c] - q) < std::abs(values[best] - q)) best = c;
            nearest[static_cast<uint8_t>(q)] = static_cast<uint8_t>(best);
        }
        constexpr size_t row_bytes = width / 32 * 34, groups = rows / block_layout::tile_n;
#pragma omp parallel for schedule(static)
        for (long long g = 0; g < static_cast<long long>(groups); ++g) {
            const size_t group = static_cast<size_t>(g), launch = group / (launch_rows / block_layout::tile_n);
            auto* base = dst + launch * launch_stride + (group % (launch_rows / block_layout::tile_n)) * tiles_k * tile_bytes;
            for (size_t kb = 0; kb < tiles_k; ++kb) {
                auto* tile = base + kb * tile_bytes;
                auto* codes = tile + block_layout::tile_n * sizeof(uint16_t);
                std::memset(codes, 0, block_layout::tile_n * block_layout::tile_k / 2);
                for (size_t j = 0; j < block_layout::tile_n; ++j) {
                    const size_t row = group * block_layout::tile_n + j;
                    uint16_t scale = 0;
                    const uint8_t* block = row < vocab ? src + row * row_bytes + kb * 34 : nullptr;
                    if (block) {
                        uint16_t raw;
                        std::memcpy(&raw, block, sizeof(raw));
                        scale = f32_to_bf16(fp16_to_f32(raw));
                    }
                    std::memcpy(tile + j * sizeof(scale), &scale, sizeof(scale));
                    for (size_t lane = 0; lane < block_layout::tile_k; ++lane) {
                        const uint8_t code = block ? nearest[block[2 + lane]] : 8;
                        const size_t at = ((j / 8) * block_layout::tile_k + lane) * 8 + j % 8;
                        codes[at / 2] |= static_cast<uint8_t>(code << (4 * (at % 2)));
                    }
                }
            }
        }
    }

    // The plane's logits for the padded vocabulary from the decode image, two launches.
    std::vector<float> singleton_head_logits(const GgufFile& file, const float* input) {
        using namespace singleton_head;
        if (!head_iq4_) {
            auto packed = xrt::ext::bo(device_, padded_bo(launches * launch_stride));
            pack_singleton_head(head_rows_q8(file), packed.map<uint8_t*>());
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, launches * launch_stride, 0);
            head_iq4_ = std::move(packed);
            for (size_t launch = 0; launch < launches; ++launch)
                head_iq4_launch_[launch] = xrt::bo(head_iq4_, launch_bytes, launch * launch_stride);
            head_iq4_output_ = xrt::ext::bo(device_, padded_bo(output_values * sizeof(float)));
        }
        // Every column reads the same packed token.
        const size_t a_bytes = block_layout::input_bytes(block_layout::decode_tile_m, width);
        auto* activation = input_.map<uint8_t*>();
        block_layout::pack_input(input, 1, block_layout::decode_tile_m, width, activation);
        for (size_t slot = 1; slot < slots; ++slot) std::memcpy(activation + slot * a_bytes, activation, a_bytes);
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes * slots, 0);
        std::vector<float> logits(vocab);
        for (size_t launch = 0; launch < launches; ++launch) {
            const auto* result = dispatch(singleton_->kernel, singleton_->head, singleton_->head_count,
                                          head_iq4_launch_[launch], input_, nullptr, head_iq4_output_, output_values,
                                          "output.weight screen", false);
            // Output tile (band b, core row r) of a column is its object b's frame r; row 0 of the frame holds the
            // token's 96 outputs, eight at a time.
#pragma omp parallel for schedule(static)
            for (long long g = 0; g < static_cast<long long>(launch_rows / block_layout::tile_n); ++g) {
                const size_t group = static_cast<size_t>(g), slot = group / (slot_rows / block_layout::tile_n);
                const size_t within = group % (slot_rows / block_layout::tile_n);
                const size_t row = within / bands, band = within % bands;
                const float* tile = result + ((slot * bands + band) * block_layout::worker_rows + row) * frame_values;
                const size_t first = launch * launch_rows + group * block_layout::tile_n;
                for (size_t lane = 0; lane < block_layout::tile_n; lane += 8)
                    for (size_t i = 0; i < 8; ++i)
                        if (first + lane + i < vocab) logits[first + lane + i] = tile[lane * block_layout::decode_tile_m + i];
            }
        }
        if (!all_finite(logits.data(), vocab)) fail("non-finite output from the singleton screening head");
        return logits;
    }

    std::vector<float> screened_logits(const GgufFile& file, const float* input) {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const auto* src = head_rows_q8(file);
        // Test-only: INKLING2_TEST_HEAD_IMAGE=1 keeps the screening head in its own image.
        static const bool head_image = std::getenv("INKLING2_TEST_HEAD_IMAGE") != nullptr;
        std::vector<float> logits;
        if (singleton_ && singleton_->head_count && !head_image) {
            logits = singleton_head_logits(file, input);
        } else {
            if (!head_screen_) head_screen_ = std::make_unique<Head>(device_, root_, "head-screen", 1, screen_bytes, screen_rows);
            if (!screen_weights_) {
                auto packed = xrt::ext::bo(device_, padded_bo(screen_bytes));
                pack_head_screen(src, packed.map<uint8_t*>());
                packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, screen_bytes, 0);
                screen_weights_ = std::move(packed);
            }
            std::transform(input, input + width, input_.map<uint16_t*>(), f32_to_bf16);
            input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, width * sizeof(uint16_t), 0);
            const auto* result = dispatch(head_screen_->kernel, head_screen_->instruction, head_screen_->count,
                                          screen_weights_, screen_rows, "output.weight screen");
            logits.assign(result, result + vocab);
        }
        // A histogram below the largest logit gives the floor that keeps at least screen_exact rows.
        const float top = *std::max_element(logits.begin(), logits.end());
        std::array<uint32_t, screen_bins> bins{};
        for (size_t token = 0; token < vocab; ++token) {
            const float below = (top - logits[token]) * (1.0f / screen_bin);
            if (below < static_cast<float>(screen_bins)) ++bins[static_cast<size_t>(below)];
        }
        size_t kept = 0, last = 0;
        for (; last < screen_bins && kept < screen_exact; ++last) kept += bins[last];
        const float floor = top - static_cast<float>(last) * screen_bin;
        screen_rows_.clear();
        for (size_t token = 0; token < vocab; ++token)
            if (logits[token] > floor) screen_rows_.push_back(static_cast<uint32_t>(token));
        constexpr size_t row_bytes = width / 32 * 34;
        const long long count = static_cast<long long>(screen_rows_.size());
#pragma omp parallel for schedule(static) if (count >= 1024)
        for (long long i = 0; i < count; ++i)
            logits[screen_rows_[static_cast<size_t>(i)]] = head_row(src + screen_rows_[static_cast<size_t>(i)] * row_bytes, input);
        return logits;
    }

    // Test-only (INKLING2_TEST_HEAD_SCREEN_CHECK): the screened logits against the Q8 head kernel's.
    void check_screen(const GgufFile& file, const float* input, const std::vector<float>& screened) {
        const auto* exact = run_head(*head_, file, input, 1);
        const size_t top = static_cast<size_t>(std::max_element(exact, exact + vocab) - exact);
        const size_t picked = static_cast<size_t>(std::max_element(screened.begin(), screened.end()) - screened.begin());
        double recomputed = 0, plane = 0, squares = 0;
        std::vector<uint8_t> chosen(vocab, 0);
        for (const uint32_t row : screen_rows_) chosen[row] = 1;
        for (size_t token = 0; token < vocab; ++token) {
            const double miss = std::fabs(static_cast<double>(screened[token]) - exact[token]);
            if (chosen[token]) recomputed = std::max(recomputed, miss);
            else {
                plane = std::max(plane, miss);
                squares += miss * miss;
            }
        }
        std::fprintf(stderr, "inkling_head_screen top=%zu picked=%zu same=%d recomputed=%zu recomputed_max=%.6f "
                             "plane_max=%.4f plane_rms=%.4f\n",
                     top, picked, top == picked, screen_rows_.size(), recomputed, plane,
                     std::sqrt(squares / static_cast<double>(vocab - screen_rows_.size() + 1)));
    }

    const float* run_head(const Head& head, const GgufFile& file, const float* input, size_t rows) {
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const std::string tensor = "output.weight";
        if (!head_weights_) {
            const auto& info = file.tensor(tensor);
            if (info.type != GgufFile::Type::Q8_0 || info.dims != std::vector<uint64_t>{width, file_vocab})
                fail("unsupported Q8 head weight tensor " + tensor);
            size_t bytes = 0;
            const auto* src = file.raw(tensor, &bytes);
            if (bytes != file_vocab * (width / 32) * 34) fail("unexpected Q8 head weight size");
            auto packed = xrt::ext::bo(device_, padded_bo(head_bytes));
            pools::pack_q8_head_tiles(src, vocab, width, head_rows, packed.map<uint8_t*>());
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, head_bytes, 0);
            head_weights_ = std::move(packed);
        }
        std::transform(input, input + rows * width, input_.map<uint16_t*>(), f32_to_bf16);
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * width * sizeof(uint16_t), 0);
        return dispatch(head.kernel, head.instruction, head.count, head_weights_, rows * head_rows, tensor);
    }

    // A layer's weights for a singleton dense stream, packed on first use.
    xrt::bo& singleton_weights(const GgufFile& file, size_t layer, size_t role,
                               std::initializer_list<shared_dense::Part> parts) {
        auto& weights = singleton_->weights.at(layer).at(role);
        if (!weights) {
            const auto shape = singleton_->dense.at(role).shape;
            auto packed = xrt::ext::bo(device_, padded_bo(shape.weight_bytes()));
            shared_dense::pack_dense(file, layer, shape, parts, packed.map<uint8_t*>(), requant_q8_row);
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, shape.weight_bytes(), 0);
            weights = std::move(packed);
        }
        return weights;
    }

    void project_singleton(const GgufFile& file, size_t layer, size_t role, const std::array<const float*, 3>& input,
                           std::initializer_list<shared_dense::Part> parts) {
        const auto& stream = singleton_->dense.at(role);
        const auto shape = stream.shape;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        auto& weights = singleton_weights(file, layer, role, parts);
        shared_dense::pack_inputs(shape, input, singleton_->activation, input_.map<uint8_t*>());
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, shape.input_bytes(), 0);
        // The launch drains every activation row; only the parts' values are checked, after the unpack.
        const auto* result = dispatch(singleton_->kernel, stream.instruction, stream.count, weights,
                                      shape.drained_floats(), "singleton dense", false);
        const bool separate = input[0] != input[1] || input[0] != input[2];
        shared_dense::unpack_parts(shape, result, separate, parts);
        for (const auto& part : parts)
            if (!all_finite(part.destination, part.outputs)) fail("non-finite output from singleton dense");
    }

    // `rows` tokens of one shared input in the activation rows of one singleton launch. The kernel's rows are
    // independent (per-row activation scales and integer dots), so each token matches its one-row launch.
    void project_singleton_rows(const GgufFile& file, size_t layer, size_t role, size_t rows, const float* input,
                                std::initializer_list<shared_dense::Part> parts) {
        const auto& stream = singleton_->dense.at(role);
        const auto shape = stream.shape;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        auto& weights = singleton_weights(file, layer, role, parts);
        shared_dense::pack_token_rows(shape, input, rows, input_.map<uint8_t*>());
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, shape.input_bytes(), 0);
        const auto* result = dispatch(singleton_->kernel, stream.instruction, stream.count, weights,
                                      shape.drained_floats(), "singleton dense", false);
        for (size_t token = 0; token < rows; ++token) shared_dense::unpack_token_row(shape, result, token, parts);
        for (const auto& part : parts)
            if (!all_finite(part.destination, rows * part.outputs)) fail("non-finite output from singleton dense");
    }

    // Prefill blocks only: a verify pass (a few rows) has to stay bit-equal to decode.
    bool bfp_block(size_t rows) const { return bfp_dense_ && rows >= 16; }

    void project_bfp_dense(const GgufFile& file, size_t layer, dense_layout::Role role, size_t count,
                           const float* input, std::initializer_list<dense_layout::Part> parts,
                           const std::function<void(size_t, size_t)>& after = {}) {
        using namespace bfp_dense_layout;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (layer >= layers || !count) fail("invalid bfp16 dense projection layer or row count");
        const size_t index = dense_layout::stream_index[role];
        const auto& shape = shapes[index];
        auto& stream = bfp_dense_->streams[index];
        auto& weights = bfp_dense_->weights[layer][role];
        const Bfp16Tiling tiling;
        const size_t blocks = shape.inputs / 8;
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const auto step = [](size_t outputs) { return (outputs + part_step - 1) / part_step * part_step; };
        if (!weights) {
            // GGUF Q8_0 rows (a half scale and 32 codes a block) as bfp16 rows, in the order the output is read.
            const size_t bytes = shape.outputs * blocks * BFP16_BLOCK_BYTES;
            const size_t row_bytes = block_layout::weight_bytes(false, 1, shape.inputs);
            auto packed = xrt::ext::bo(device_, padded_bo(bytes));
            auto* dst = packed.map<uint8_t*>();
            std::memset(dst, 0, bytes);
            size_t first = 0;
            for (const auto& part : parts) {
                const auto name = prefix + part.tensor + ".weight";
                const auto& tensor = file.tensor(name);
                size_t raw_bytes = 0;
                const auto* source = file.raw(name, &raw_bytes);
                if (tensor.type != GgufFile::Type::Q8_0 ||
                    tensor.dims != std::vector<uint64_t>{shape.inputs, part.outputs} ||
                    raw_bytes != part.outputs * row_bytes || part.outputs > shape.outputs - first)
                    fail("unsupported dense weight tensor " + name);
                std::vector<uint8_t> swapped;
                source = dense_rows(part.tensor, source, part.outputs, shape.inputs, swapped);
#pragma omp parallel for schedule(static)
                for (long long r = 0; r < static_cast<long long>(part.outputs); ++r) {
                    std::array<float, attention_layout::q_width> values;
                    const auto* row = source + static_cast<size_t>(r) * row_bytes;
                    for (size_t b = 0; b < shape.inputs / 32; ++b) {
                        uint16_t half;
                        std::memcpy(&half, row + b * 34, sizeof(half));
                        const float scale = fp16_to_f32(half);
                        for (size_t j = 0; j < 32; ++j)
                            values[b * 32 + j] = scale * static_cast<float>(static_cast<int8_t>(row[b * 34 + 2 + j]));
                    }
                    for (size_t cb = 0; cb < blocks; ++cb)
                        bfp16_encode_block(values.data() + 8 * cb,
                                           dst + bfp16_b_offset(first + static_cast<size_t>(r), cb, shape.outputs,
                                                                shape.inputs, tiling));
                }
                first += step(part.outputs);
            }
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
            weights = std::move(packed);
        }
        // A chunk longer than the image's 256 rows goes out in launches of 256, and the host's share is overlapped
        // with them: a launch's activations are encoded into the other pair of buffers while the one before it is
        // on the device, and its sums are copied out (and `after` runs on its rows) once the next has started.
        if (count > rows && !stream.input_other) {
            stream.input_other = xrt::ext::bo(device_, padded_bo(rows * shape.inputs / 8 * BFP16_BLOCK_BYTES));
            stream.output_other = xrt::ext::bo(device_, padded_bo(rows * shape.outputs * sizeof(float)));
        }
        const auto encode = [&](size_t base, xrt::bo& into) {
            const size_t valid = std::min(rows, count - base);
            const float* source = input + base * shape.inputs;
            auto* a = into.map<uint8_t*>();
#pragma omp parallel for schedule(static)
            for (long long r = 0; r < static_cast<long long>(rows); ++r)
                for (size_t cb = 0; cb < blocks; ++cb) {
                    auto* block = a + bfp16_a_offset(static_cast<size_t>(r), cb, shape.inputs, tiling);
                    if (static_cast<size_t>(r) < valid)
                        bfp16_encode_block(source + static_cast<size_t>(r) * shape.inputs + 8 * cb, block);
                    else std::memset(block, 0, BFP16_BLOCK_BYTES);
                }
            into.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * blocks * BFP16_BLOCK_BYTES, 0);
        };
        ElfSets::Route* route = elf_ ? elf_->find(std::string(shape.name) + ".bin") : nullptr;
        // The set's configure kernel runs on the device while the host encodes the first launch's rows.
        if (route) elf_->enter(route->set, timeout_);
        const auto begin = [&](xrt::bo& from, xrt::bo& into) {
            failed_ = true;
            if (route) {
                elf_->enter(route->set, timeout_);
                xrt::run launch = ElfSets::take(*route);
                launch.set_arg(0, weights);
                launch.set_arg(1, from);
                launch.set_arg(2, into);
                launch.start();
                return launch;
            }
            leave_elf();
            xrt::run launch(bfp_dense_->kernel);
            launch.set_arg(0, 3);
            launch.set_arg(1, stream.instruction);
            launch.set_arg(2, static_cast<int>(stream.count));
            launch.set_arg(3, weights);
            launch.set_arg(4, from);
            launch.set_arg(5, into);
            launch.start();
            return launch;
        };
        // The sums of the launch at `base` into the host's arrays.
        const auto collect = [&](size_t base, xrt::bo& from) {
            const size_t valid = std::min(rows, count - base);
            from.sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * shape.outputs * sizeof(float), 0);
            NpuExperts::read_fence();
            const auto* c = from.map<const float*>();
            size_t first = 0;
            bool finite = true;
            for (const auto& part : parts) {
#pragma omp parallel for schedule(static) reduction(&& : finite)
                for (long long r = 0; r < static_cast<long long>(valid); ++r) {
                    float* to = part.dst + (base + static_cast<size_t>(r)) * part.outputs;
                    for (size_t at = 0; at < part.outputs; at += tiling.n)
                        std::memcpy(to + at, c + bfp16_c_offset(static_cast<size_t>(r), first + at, rows, shape.outputs, tiling),
                                    std::min(tiling.n, part.outputs - at) * sizeof(float));
                    finite = finite && all_finite(to, part.outputs);
                }
                first += step(part.outputs);
            }
            if (!finite) fail("non-finite output from " + prefix + shape.name);
            if (after) after(base, valid);
        };
        std::array<xrt::bo*, 2> inputs{&stream.input, &stream.input_other}, outputs{&stream.output, &stream.output_other};
        size_t pair = 0;
        encode(0, *inputs[0]);
        xrt::run flight = begin(*inputs[0], *outputs[0]);
        auto flight_started = std::chrono::steady_clock::now();
        // As a kernel of the prefill ELF the next block's launch is started before this one has landed and waits
        // its turn on the device (overlap_flights_); the two use the two pairs of buffers.
        const bool ahead = route && queue_ahead_;
        for (size_t base = 0; base < count; base += rows) {
            const bool more = base + rows < count;
            if (more) encode(base + rows, *inputs[pair ^ 1]);
            xrt::run next;
            if (more && ahead) next = begin(*inputs[pair ^ 1], *outputs[pair ^ 1]);
            if (poll_us_) poll_for(flight, &stream, flight_started, true);
            const auto status = flight.wait(timeout_);
            if (status != ERT_CMD_STATE_COMPLETED) {
                if (status == ERT_CMD_STATE_TIMEOUT) flight.abort();
                if (next) {
                    try { next.abort(); } catch (...) {}
                }
                fail("dispatch failed for " + prefix + shape.name + " (state " + std::to_string(status) + ")");
            }
            failed_ = false;
            if (route) ElfSets::give(*route, flight);
            if (more) {
                flight = ahead ? std::move(next) : begin(*inputs[pair ^ 1], *outputs[pair ^ 1]);
                flight_started = std::chrono::steady_clock::now();
            }
            collect(base, *outputs[pair]);
            pair ^= 1;
        }
    }

    void project_dense(const GgufFile& file, size_t layer, dense_layout::Role role, size_t count, const float* input,
                       std::initializer_list<dense_layout::Part> parts) {
        using namespace dense_layout;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (layer >= layers || !count) fail("invalid dense projection layer or row count");
        const size_t index = stream_index[role];
        const auto& shape = shapes[index];
        const auto& stream = dense_->streams[index];
        auto& weights = dense_->weights[layer][role];
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        if (!weights) {
            // Assemble the GGUF rows in the same order used to scatter the output.
            const size_t row_bytes = block_layout::weight_bytes(false, 1, shape.inputs);
            std::vector<uint8_t> raw(shape.outputs * row_bytes);
            size_t row = 0;
            for (const auto& part : parts) {
                const auto name = prefix + part.tensor + ".weight";
                const auto& tensor = file.tensor(name);
                size_t bytes = 0;
                const auto* source = file.raw(name, &bytes);
                if (tensor.type != GgufFile::Type::Q8_0 ||
                    tensor.dims != std::vector<uint64_t>{shape.inputs, part.outputs} ||
                    bytes != part.outputs * row_bytes || part.outputs > shape.outputs - row)
                    fail("unsupported dense weight tensor " + name);
                std::vector<uint8_t> swapped;
                source = dense_rows(part.tensor, source, part.outputs, shape.inputs, swapped);
                std::memcpy(raw.data() + row * row_bytes, source, bytes);
                row += part.outputs;
            }
            auto packed = xrt::ext::bo(device_, padded_bo(stream.bytes));
            block_layout::pack_weights(raw.data(), false, shape.outputs, shape.inputs, packed.map<uint8_t*>(), true);
            packed.sync(XCL_BO_SYNC_BO_TO_DEVICE, stream.bytes, 0);
            dense_->shifts[layer][role] = block_layout::scale_shift(raw.data(), false, shape.outputs, shape.inputs);
            weights = std::move(packed);
        }
        const auto name = prefix + shape.name;
        const size_t input_bytes = block_layout::input_bytes(rows, shape.inputs);
        const bool sums = dense_int_sums_;
        const int weight_shift = dense_->shifts[layer][role];
        static_assert(rows <= slots * block_layout::tile_m);
        // Pack `valid` rows, and unpack a launch's result, in the format of the image.
        const auto pack = [&](size_t at, size_t valid, uint8_t* to, int* row_shifts) {
            if (sums) block_layout::pack_input_rows(input + at * shape.inputs, valid, rows, shape.inputs, weight_shift,
                                                    to, row_shifts);
            else block_layout::pack_input(input + at * shape.inputs, valid, rows, shape.inputs, to, true);
        };
        const auto unpack = [&](const float* result, size_t valid, const int* row_shifts, float* to) {
            if (sums) block_layout::unpack_output_sums(result, valid, rows, shape.outputs, row_shifts, weight_shift, to);
            else block_layout::unpack_output(result, valid, rows, shape.outputs, to);
        };
        if (prefill_overlap_available() && count > rows) {
            // The host packs wave w + 1 and scatters wave w - 1 while wave w runs.
            const size_t waves = (count + rows - 1) / rows;
            const auto stage_wave = [&](size_t wave) {
                auto& lane = lane_at(wave & 1);
                if (in_flight(lane) || lane.done) fail("an overlapped dense lane is still in use");
                const size_t at = wave * rows;
                pack(at, std::min(rows, count - at), lane.input.map<uint8_t*>(), lane.row_shifts.data());
                lane.input.sync(XCL_BO_SYNC_BO_TO_DEVICE, input_bytes, 0);
                lane.patch = nullptr;
                lane.route = nullptr;
                lane.fused = nullptr;
                lane.down_weights = nullptr;
                lane.instruction = stream.instruction;
                lane.kernel = &dense_->kernel;
                lane.weights = &weights;
                lane.count = stream.count;
                lane.floats = rows * shape.outputs;
                lane.tensor = name;
                lane.expert = false;
                lane.int_sums = sums;
                lane.staged = true;
            };
            try {
                stage_wave(0);
                launch(lanes_[0]);
                for (size_t wave = 0; wave < waves; ++wave) {
                    if (wave + 1 < waves) stage_wave(wave + 1);
                    settle();
                    if (wave + 1 < waves) launch(lanes_[(wave + 1) & 1]);
                    const size_t at = wave * rows, valid = std::min(rows, count - at);
                    auto& done = lanes_[wave & 1];
                    const float* result = fetch(done);
                    if (parts.size() == 1 && parts.begin()->outputs == shape.outputs) {
                        unpack(result, valid, done.row_shifts.data(), parts.begin()->dst + at * shape.outputs);
                        continue;
                    }
                    auto* unpacked = dense_->unpacked.data();
                    unpack(result, valid, done.row_shifts.data(), unpacked);
                    size_t col = 0;
                    for (const auto& part : parts) {
                        for (size_t row = 0; row < valid; ++row)
                            std::copy_n(unpacked + row * shape.outputs + col, part.outputs,
                                        part.dst + (at + row) * part.outputs);
                        col += part.outputs;
                    }
                }
            } catch (...) {
                release_lanes();
                throw;
            }
            return;
        }
        for (size_t at = 0; at < count; at += rows) {
            const size_t valid = std::min(rows, count - at);
            std::array<int, rows> row_shifts{};
            pack(at, valid, input_.map<uint8_t*>(), row_shifts.data());
            input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, input_bytes, 0);
            const auto* result = dispatch(dense_->kernel, stream.instruction, stream.count, weights,
                                          rows * shape.outputs, name, !sums);
            if (parts.size() == 1 && parts.begin()->outputs == shape.outputs) {
                unpack(result, valid, row_shifts.data(), parts.begin()->dst + at * shape.outputs);
                continue;
            }
            auto* unpacked = dense_->unpacked.data();
            unpack(result, valid, row_shifts.data(), unpacked);
            size_t col = 0;
            for (const auto& part : parts) {
                for (size_t row = 0; row < valid; ++row)
                    std::copy_n(unpacked + row * shape.outputs + col, part.outputs, part.dst + (at + row) * part.outputs);
                col += part.outputs;
            }
        }
    }

    void pack_compact_expert(Pool& pool, const CompactStream& stream, const GgufFile& file,
                             const std::string& tensor, bool iq4, size_t cols, size_t expert, bool split_scale = false) {
        pack_expert(pool, stream.bytes, stream.stride, file, tensor, iq4, cols, expert, split_scale);
    }

    // The format an expert tensor runs in: IQ4_NL as stored, and Q8_0 (the late layers of the ggml-org file) as
    // IQ4_NL too, requantized when an expert's plane is first packed (RequantIq4). A decode token then reads half
    // the bytes for those visits, and their prefill launches are bound by the cores and not by twice the stream.
    // llama.cpp with those tensors requantized the same way is 0.0004 nats (mean KL over 65 rows after a 1,024-token
    // prefix; the same top token on all) from itself with the file's weights.
    // Test-only: INKLING2_TEST_Q8_EXPERTS=1 keeps the Q8_0 planes.
    bool expert_iq4(const GgufFile::TensorInfo& info) const {
        return info.type == GgufFile::Type::IQ4_NL || (requant_q8_experts_ && info.type == GgufFile::Type::Q8_0);
    }
    const bool requant_q8_experts_ = std::getenv("INKLING2_TEST_Q8_EXPERTS") == nullptr;

    // Every stream that reads a pool uses the same stride, so the first one to pack an expert sizes the pool.
    void pack_expert(Pool& pool, size_t packed_bytes, size_t stride, const GgufFile& file, const std::string& tensor,
                     bool iq4, size_t cols, size_t expert, bool split_scale) {
        if (expert >= experts) fail("invalid expert ID");
        if (pool.packed[expert]) return;
        size_t bytes = 0;
        const auto* src = file.raw(tensor, &bytes);
        const bool stored_iq4 = file.tensor(tensor).type == GgufFile::Type::IQ4_NL;
        const size_t stored_bytes = block_layout::weight_bytes(stored_iq4, width, cols);
        if (bytes != experts * stored_bytes || (stored_iq4 && !iq4))
            fail("unexpected compact expert weight size for " + tensor);
        const uint8_t* plane = src + expert * stored_bytes;
        std::vector<uint8_t> requantized;
        if (iq4 && !stored_iq4) {
            const auto& requant = requant_iq4();
            const size_t blocks = cols / block_layout::tile_k;
            requantized.resize(block_layout::weight_bytes(true, width, cols));
#pragma omp parallel for schedule(static)
            for (long long r = 0; r < static_cast<long long>(width); ++r)
                requant.row(plane + static_cast<size_t>(r) * blocks * 34, blocks,
                            requantized.data() + static_cast<size_t>(r) * blocks * 18);
            plane = requantized.data();
        }
        if (!pool.bo) pool.bo = xrt::ext::bo(device_, padded_bo(experts * stride));
        const size_t offset = expert * stride;
        block_layout::pack_weights(plane, iq4, width, cols, pool.bo.map<uint8_t*>() + offset,
                                   split_scale, paired_gate_up_ && cols == width);
        pool.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, packed_bytes, offset);
        if (prefill_int_sums_)
            pool.shift[expert] = static_cast<int16_t>(block_layout::scale_shift(plane, iq4, width, cols));
        pool.packed.set(expert);
    }

    void while_waiting(std::function<void()> work) override { waiting_work_ = std::move(work); }

    bool after_dense_rows(std::function<void(size_t, size_t)> work) override {
        if (!dense_) return false;
        dense_rows_work_ = std::move(work);
        return true;
    }

    bool project_routed(const GgufFile& gate_up_file, const std::string& gate_up, const GgufFile& down_file,
                        const std::string& down, size_t layer, const ExpertIds& ids, float gate_cap, float up_cap,
                        const float* input, float* output) override {
        // The kernel has the published SiTU caps built in.
        if (!paired_gate_up_ || separate_experts_ || gate_cap != 4.0f || up_cap != 25.0f) return false;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        const auto& up_info = gate_up_file.tensor(gate_up);
        const auto& down_info = down_file.tensor(down);
        const bool iq4 = expert_iq4(up_info);
        if (down_info.type != up_info.type) return false;
        if ((!iq4 && up_info.type != GgufFile::Type::Q8_0) || layer >= layers ||
            up_info.dims != std::vector<uint64_t>{width, width, experts} ||
            down_info.dims != std::vector<uint64_t>{expert_width, width, experts})
            fail("unsupported fused expert tensors " + gate_up + " and " + down);
        auto& stream = singleton_->fused[iq4 ? 0 : 1];
        auto& pools = iq4 ? compact_pools_ : singleton_pools_;
        auto& up_pool = pools[layer * 2];
        auto& down_pool = pools[layer * 2 + 1];
        for (const size_t id : ids) {
            pack_expert(up_pool, stream.up_bytes, stream.up_stride, gate_up_file, gate_up, iq4, width, id, !iq4);
            pack_expert(down_pool, stream.down_bytes, stream.down_stride, down_file, down, iq4, expert_width, id, !iq4);
        }
        // Every column reads the same packed token.
        block_layout::pack_input(input, 1, block_layout::decode_tile_m, width, input_.map<uint8_t*>());
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, block_layout::input_bytes(block_layout::decode_tile_m, width), 0);
        stream.patch(ids);
        // Checked after the unpack: the launch drains four activation rows a slot, and the token is one of them.
        const auto* result = dispatch(singleton_->kernel, stream.instruction, stream.count, up_pool.bo, input_,
                                      &down_pool.bo, output_, slots * block_layout::decode_tile_m * width,
                                      "fused experts " + down, false);
        constexpr ExpertRows counts{1, 1, 1, 1, 1, 1, 1, 1};
        block_layout::unpack_grouped_output(result, counts.data(), slots, 1, decode_core_rows_, width, output);
        if (!all_finite(output, slots * width)) fail("non-finite output from fused experts " + down);
        return true;
    }

    void project_compact(const GgufFile& file, const std::string& tensor, size_t layer, bool down, bool iq4,
                         size_t cols, const ExpertIds& ids, const float* input, float* output) {
        auto& format = decode_formats_[iq4 ? 0 : 1];
        if (!format) format = std::make_unique<CompactFormat>(device_, root_, "compact", compact_m, iq4, true);
        constexpr ExpertRows counts{1, 1, 1, 1, 1, 1, 1, 1};
        project_packed_group(*format, file, tensor, layer, down, iq4, cols, 1, ids, counts, input, output, singleton_ && !iq4);
    }

    void project_packed_group(CompactFormat& format, const GgufFile& file, const std::string& tensor,
                              size_t layer, bool down, bool iq4, size_t cols, size_t slot_rows,
                              ExpertIds ids, const ExpertRows& counts, const float* input, float* output, bool split_scale = false) {
        auto& stream = format.streams[down];
        auto& pool = (split_scale ? singleton_pools_ : compact_pools_)[layer * 2 + down];
        const size_t tile_m = std::max(slot_rows, block_layout::decode_tile_m);
        const size_t a_bytes = block_layout::input_bytes(tile_m, cols);
        auto* activation = input_.map<uint8_t*>();
        const bool sums = prefill_int_sums_ && slot_rows == block_layout::tile_m;
        std::array<int, slots * block_layout::tile_m> row_shifts{};
        std::array<int, slots> weight_shifts{};
        for (size_t slot = 0; slot < slots; ++slot) {
            if (counts[slot]) pack_compact_expert(pool, stream, file, tensor, iq4, cols, ids[slot], split_scale);
            else ids[slot] = ids.front();
            if (sums) {
                weight_shifts[slot] = pool.shift[ids[slot]];
                block_layout::pack_input_rows(input + slot * slot_rows * cols, counts[slot], slot_rows, cols,
                                              weight_shifts[slot], activation + slot * a_bytes,
                                              row_shifts.data() + slot * slot_rows);
            } else {
                block_layout::pack_input(input + slot * slot_rows * cols, counts[slot], tile_m, cols,
                                         activation + slot * a_bytes);
            }
        }
        input_.sync(XCL_BO_SYNC_BO_TO_DEVICE, slots * a_bytes, 0);
        auto* words = stream.instruction.map<uint32_t*>();
        for (const auto& [word, within] : stream.fills)
            words[word] = static_cast<uint32_t>(ids[within / stream.bytes] * stream.stride);
        stream.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        const auto* result = dispatch(format.kernel, stream.instruction, stream.count, pool.bo,
                                      slots * tile_m * width, tensor, !sums);
        if (sums)
            block_layout::unpack_grouped_sums(result, counts.data(), slots, decode_core_rows_, width, row_shifts.data(),
                                              weight_shifts.data(), output, paired_gate_up_ && !down);
        else
            block_layout::unpack_grouped_output(result, counts.data(), slots, slot_rows, decode_core_rows_, width,
                                                output, paired_gate_up_ && !down);
    }

    // Test-only: per-head relative L2 of attention rows against an FP64 reference (every seventh row).
    static std::vector<double> reference_errors(const Inkling2AttentionView& view, const std::vector<float>& result) {
        using namespace attention_layout;
        std::vector<double> errors;
        for (size_t t = 0; t < view.rows; t += 7) {
            const size_t q = view.position + t;
            const size_t first = view.window && q + 1 > view.window ? q + 1 - view.window : 0;
            for (size_t h = 0; h < heads; ++h) {
                const size_t lane = t * heads + h, head = h / group;
                const auto row_of = [&](const uint16_t* cached, const uint16_t* pending, size_t k) {
                    return k < view.position ? cached + (view.ring ? k % view.ring : k) * kv_width
                                             : pending + (k - view.position) * kv_width;
                };
                std::vector<double> scores;
                double peak = view.sinks[lane];
                for (size_t k = first; k <= q; ++k) {
                    const uint16_t* key = row_of(view.cached_key, view.pending_key, k);
                    double s = 0;
                    for (size_t d = 0; d < dim; ++d)
                        s += double(view.query[lane * dim + d]) * bf16_to_f32(key[head * dim + d]);
                    s *= 0.08838834764831845;
                    if (q - k < extent)
                        for (size_t d = 0; d < relative_dim; ++d)
                            s += double(view.relative[lane * relative_dim + d]) * view.table[(q - k) * relative_dim + d];
                    scores.push_back(s);
                    peak = std::max(peak, s);
                }
                std::vector<double> want(dim, 0.0);
                double mass = std::exp(double(view.sinks[lane]) - peak);
                for (size_t k = first; k <= q; ++k) {
                    const double p = std::exp(scores[k - first] - peak);
                    mass += p;
                    const uint16_t* value = row_of(view.cached_value, view.pending_value, k);
                    for (size_t d = 0; d < dim; ++d) want[d] += p * bf16_to_f32(value[head * dim + d]);
                }
                double norm = 0, err = 0;
                for (size_t d = 0; d < dim; ++d) {
                    want[d] /= mass;
                    norm += want[d] * want[d];
                    err += std::pow(result[lane * dim + d] - want[d], 2);
                }
                errors.push_back(std::sqrt(err / norm));
            }
        }
        std::sort(errors.begin(), errors.end());
        return errors;
    }

    // Test-only: compare the near route and the relative-attention route with an FP64 reference.
    void check_near(const Inkling2AttentionView& view, const std::vector<float>& result) {
        near_bypass_ = true;
        const auto old = project_attention(view);
        near_bypass_ = false;
        const auto near_err = reference_errors(view, result), old_err = reference_errors(view, old);
        std::fprintf(stderr, "near-check layer %zu visit %zu position %zu window %zu near %f %f old %f %f\n",
                     view.layer, view.visit, view.position, view.window, near_err[near_err.size() / 2],
                     near_err.back(), old_err[old_err.size() / 2], old_err.back());
    }

    bool near_eligible(const Inkling2AttentionView& view) const {
        using Near = attention_layout::NearAttention;
        // Verify and decode keep their own arithmetic.
        return view.rows > attention_layout::query_rows && view.rows <= Near::rows && view.position % Near::chunk == 0;
    }

    // Older full-attention keys run first, oldest segment first, then the relative segment that ends at the block.
    std::vector<float> project_near(const Inkling2AttentionView& view) {
        using namespace attention_layout;
        using Near = NearAttention;
        if (!near_) near_ = std::make_unique<Near>(device_, root_, near_chunks_, near_short_);
        auto& attention = *near_;
        std::vector<float> out(view.rows * q_width, 0.0f), peaks(view.rows * heads), masses(view.rows * heads);
        std::copy_n(view.sinks, peaks.size(), peaks.begin());
        std::fill(masses.begin(), masses.end(), 1.0f);
        const long kbase = static_cast<long>(view.position) - static_cast<long>(extent);
        long covered = 0;
        if (!view.window && kbase > 0)
            covered = static_cast<long>(project_wide_old(view, static_cast<size_t>(kbase), out.data(), peaks.data(),
                                                         masses.data()));
        // Retired raw keys are readable only through the wide route or the archive in the 16-row route.
        if (wide_old_ && !view.window && covered < static_cast<long>(wide_old_->packed_keys.retired_end(view.visit))) {
            if (covered) fail("near attention cannot follow a partial wide older-key range");
            near_bypass_ = true;
            auto fallback = project_attention(view);
            near_bypass_ = false;
            return fallback;
        }
        const auto& strips = attention.layer_strips(device_, view);
        // A segment that would start before the sequence does runs as its last chunks only (Near::shorter).
        const auto& last = attention.shorter(kbase);
        attention.pack_query(view, attention.chunks - last.chunks);
        const long span = static_cast<long>(attention.span);
        long first = view.window ? kbase : kbase - (kbase > covered ? (kbase - covered + span - 1) / span * span : 0);
        for (; first <= kbase; first += span) {
            const auto& stream = first == kbase ? last : attention.full();
            const long start = first + static_cast<long>((attention.chunks - stream.chunks) * Near::chunk);
            const long low = std::max(start, std::max(covered, 0L));
            attention.set_meta(view, start, low);
            attention.pack_kv(view, start, low, first == kbase, stream.chunks);
            const auto* state = dispatch(attention.kernel, stream.insts, stream.count, attention.query,
                                         attention.kv, &strips, attention.output, Near::output_values,
                                         "near attention", true, near_route(stream.chunks));
            Near::merge(state, out.data(), peaks.data(), masses.data(), view.rows);
        }
        for (size_t lane = 0; lane < masses.size(); ++lane) {
            if (!(masses[lane] > 0) || !std::isfinite(masses[lane])) fail("invalid near attention denominator");
            const float recip = 1.0f / masses[lane];
            auto* dest = out.data() + lane * dim;
            for (size_t d = 0; d < dim; ++d) dest[d] *= recip;
        }
        return out;
    }

    // The near attention of a chunk's blocks with the host's packing overlapped: while a launch is on the device
    // the next one (the same block's next key segment, or the next block's first) is packed into the other set of
    // buffers, and a launch's rows are merged after the next has started. The launches and their arithmetic are
    // project_near()'s.
    bool project_attention_blocks(size_t blocks, const std::function<Inkling2AttentionView(size_t)>& view_of,
                                  const std::function<void(size_t, std::vector<float>&&)>& done) override {
        using namespace attention_layout;
        using Near = NearAttention;
        static const bool serial = std::getenv("INKLING2_TEST_NEAR_SERIAL") != nullptr;
        if (!attention_ || !near_chunks_ || near_bypass_ || blocks < 2 || serial ||
            std::getenv("INKLING2_TEST_NEAR_CHECK"))
            return false;
        if (failed_) fail("the previous dispatch failed; recreate the projector");
        if (!near_) near_ = std::make_unique<Near>(device_, root_, near_chunks_, near_short_);
        auto& attention = *near_;
        struct Block {
            size_t index = 0, rows = 0;
            std::vector<float> out, peaks, masses;
        };
        // The launch on the device, with its block and its output buffer.
        std::unique_ptr<Block> flying;
        xrt::run run;
        xrt::bo flying_output;
        // The route of the launch in flight (its run goes back to it when it lands) and of the next.
        ElfSets::Route* flying_route = nullptr;
        const void* flying_key = nullptr;
        std::chrono::steady_clock::time_point flying_started;
        ElfSets::Route* route = near_route();
        // The set's configure kernel runs on the device while the host packs the first block.
        if (route) elf_->enter(route->set, timeout_);
        // Waits for the launch in flight and returns its tile; the caller merges it after starting the next one.
        const auto land = [&]() -> const float* {
            if (poll_us_) poll_for(run, flying_key, flying_started, true);
            const auto landed_state = run.wait(timeout_);
            if (landed_state != ERT_CMD_STATE_COMPLETED) {
                if (landed_state == ERT_CMD_STATE_TIMEOUT) run.abort();
                fail("dispatch failed for near attention (state " + std::to_string(landed_state) + ")");
            }
            if (flying_route) ElfSets::give(*flying_route, run);
            flying_output.sync(XCL_BO_SYNC_BO_FROM_DEVICE, Near::output_values * sizeof(float), 0);
            NpuExperts::read_fence();
            const auto* tile = flying_output.map<const float*>();
            if (!all_finite(tile, Near::output_values)) fail("non-finite output from near attention");
            failed_ = false;
            return tile;
        };
        const auto finish = [&](const float* tile, std::unique_ptr<Block> block) {
            Near::merge(tile, block->out.data(), block->peaks.data(), block->masses.data(), block->rows);
            for (size_t lane = 0; lane < block->masses.size(); ++lane) {
                if (!(block->masses[lane] > 0) || !std::isfinite(block->masses[lane]))
                    fail("invalid near attention denominator");
                const float recip = 1.0f / block->masses[lane];
                auto* dest = block->out.data() + lane * dim;
                for (size_t d = 0; d < dim; ++d) dest[d] *= recip;
            }
            done(block->index, std::move(block->out));
        };
        for (size_t b = 0; b < blocks; ++b) {
            const Inkling2AttentionView view = view_of(b);
            const long kbase = static_cast<long>(view.position) - static_cast<long>(extent);
            if (!near_eligible(view) || !view.window) {
                // A full-attention block (older keys take several launches, the wide kernel first), or one the
                // near kernel does not take, runs alone.
                if (flying) finish(land(), std::move(flying));
                done(b, project_attention(view));
                continue;
            }
            auto block = std::make_unique<Block>();
            block->index = b;
            block->rows = view.rows;
            block->out.assign(view.rows * q_width, 0.0f);
            block->peaks.assign(view.sinks, view.sinks + view.rows * heads);
            block->masses.assign(view.rows * heads, 1.0f);
            const xrt::bo& table = attention.layer_strips(device_, view);
            // Pack this block's one launch (the segment that ends at the block, its last chunks only when it
            // would start before the sequence) into the set that is not on the device.
            if (flying) attention.flip(device_);
            const auto& stream = attention.shorter(kbase);
            const long start = kbase + static_cast<long>((attention.chunks - stream.chunks) * Near::chunk);
            attention.pack_query(view, attention.chunks - stream.chunks);
            attention.set_meta(view, start, std::max(start, 0L));
            attention.pack_kv(view, start, std::max(start, 0L), true, stream.chunks);
            route = near_route(stream.chunks);
            // As kernels of the prefill ELF this launch is started before the one in flight has landed and waits
            // its turn on the device (overlap_flights_); the two use the two sets of buffers.
            const bool ahead = flying && route && flying_route && queue_ahead_;
            const float* landed = flying && !ahead ? land() : nullptr;
            if (route) elf_->enter(route->set, timeout_);
            else leave_elf();
            xrt::run next = route ? ElfSets::take(*route) : xrt::run(attention.kernel);
            const int base = route ? 0 : 3;
            if (!route) {
                next.set_arg(0, 3);
                next.set_arg(1, stream.insts);
                next.set_arg(2, static_cast<int>(stream.count));
            }
            next.set_arg(base, attention.query);
            next.set_arg(base + 1, attention.kv);
            next.set_arg(base + 2, table);
            next.set_arg(base + 3, attention.output);
            const xrt::bo output = attention.output;
            failed_ = true;
            next.start();
            if (ahead) {
                try {
                    landed = land();
                } catch (...) {
                    try { next.abort(); } catch (...) {}
                    throw;
                }
                failed_ = true;
            }
            flying_started = std::chrono::steady_clock::now();
            flying_key = stream.insts.map<const void*>();
            // The launch that landed is merged while this one runs.
            if (landed) finish(landed, std::move(flying));
            run = next;
            flying_route = route;
            flying_output = output;
            flying = std::move(block);
        }
        if (flying) finish(land(), std::move(flying));
        return true;
    }

    // Resident decode/verify K/V: one buffer per visit and key tile, kept across tokens of a sequence.
    struct ResidentTile {
        size_t first = SIZE_MAX, chunks = 0, packed = 0, fixed = 0, bytes = 0;
        // Slots that hold zeros (pack_kv_rows_resident).
        std::array<size_t, 2> zeros{};
        xrt::bo bo;
    };
    struct ResidentVisit {
        uint64_t sequence = UINT64_MAX;
        std::vector<ResidentTile> tiles;
        // Static tiles of a quantized cache: `packed` is set once the tile holds its keys.
        std::vector<ResidentTile> fixed;
    };

    // The resident K/V buffer for this visit's key tile, or null to pack into the shared buffer. Sliding visits
    // keep one tile whose first key moves every 32 tokens (a full repack then); full visits keep one tile per
    // tier_keys keys, so tiles older than the relative extent are packed and synced once.
    ResidentTile* resident_tile(const Inkling2AttentionView& view, size_t first, size_t tier_keys, const attention_layout::Tier& tier) {
        using namespace attention_layout;
        if (resident_kv_off_) return nullptr;
        if (resident_kv_.size() <= view.visit) resident_kv_.resize(view.visit + 1);
        auto& visit = resident_kv_[view.visit];
        if (visit.sequence != view.sequence) {
            visit.sequence = view.sequence;
            for (auto& tile : visit.tiles) tile.first = SIZE_MAX;
            for (auto& tile : visit.fixed) tile.first = SIZE_MAX;
        }
        const size_t index = view.window ? 0 : first / tier_keys;
        if (!view.window && first % tier_keys) return nullptr;
        if (visit.tiles.size() <= index) visit.tiles.resize(index + 1);
        auto& tile = visit.tiles[index];
        const size_t bytes = padded_bo(kv_heads * tier.chunks * attention_->record.bytes());
        if (tile.bytes < bytes) {
            if (resident_kv_bytes_ - tile.bytes + bytes > resident_kv_budget_) return nullptr;
            tile.bo = xrt::ext::bo(device_, bytes);
            resident_kv_bytes_ += bytes - tile.bytes;
            tile.bytes = bytes;
            tile.first = SIZE_MAX;
        }
        if (tile.first != first || tile.chunks != tier.chunks) {
            tile.first = first;
            tile.chunks = tier.chunks;
            tile.packed = tile.fixed = 0;
            tile.zeros = {};
        }
        return &tile;
    }

    // The resident static tile of committed keys first to first + static tier keys of a full-attention visit,
    // packed and synced on first use, or null when the memory cap has no room for it. The ordinary tiles of the
    // same keys are released.
    ResidentTile* static_tile(const Inkling2AttentionView& view, size_t first) {
        using namespace attention_layout;
        const auto& tier = *attention_->static_tier;
        const size_t keys = tier.chunks * key_rows, tier_keys = attention_->modes[0].tiers.back().chunks * key_rows;
        if (resident_kv_off_ || view.window || first % keys) return nullptr;
        if (resident_kv_.size() <= view.visit) resident_kv_.resize(view.visit + 1);
        auto& visit = resident_kv_[view.visit];
        if (visit.sequence != view.sequence) {
            visit.sequence = view.sequence;
            for (auto& tile : visit.tiles) tile.first = SIZE_MAX;
            for (auto& tile : visit.fixed) tile.first = SIZE_MAX;
        }
        if (visit.fixed.size() <= first / keys) visit.fixed.resize(first / keys + 1);
        auto& tile = visit.fixed[first / keys];
        if (tile.first == first && tile.packed) return &tile;
        const size_t bytes = padded_bo(kv_heads * tier.chunks * attention_->record.static_bytes());
        if (!tile.bytes) {
            size_t freed = 0;
            for (size_t at = first / tier_keys; at < (first + keys) / tier_keys && at < visit.tiles.size(); ++at)
                freed += visit.tiles[at].bytes;
            if (resident_kv_bytes_ - freed + bytes > resident_kv_budget_) return nullptr;
            for (size_t at = first / tier_keys; at < (first + keys) / tier_keys && at < visit.tiles.size(); ++at)
                visit.tiles[at] = {};
            tile.bo = xrt::ext::bo(device_, bytes);
            tile.bytes = bytes;
            resident_kv_bytes_ += bytes - freed;
        }
        pack_kv_static(view, first, tier.chunks, tile.bo.map<uint8_t*>(), attention_->record);
        tile.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_heads * tier.chunks * attention_->record.static_bytes(), 0);
        tile.first = first;
        tile.chunks = tier.chunks;
        tile.packed = keys;
        return &tile;
    }

    size_t project_wide_old(const Inkling2AttentionView& view, size_t end, float* out, float* peaks, float* masses) {
        using namespace attention_layout;
        using Wide = WideOldAttention;
        if (!wide_old_enabled_ || wide_old_cache_exhausted_ || view.window || view.ring ||
            view.rows < Wide::rows / 2 || view.rows > Wide::rows)
            return 0;
        end = end / Wide::short_keys * Wide::short_keys;
        if (!end) return 0;
        if (!wide_old_) wide_old_ = std::make_unique<Wide>(device_, root_);
        auto& wide = *wide_old_;
#ifdef _OPENMP
        const int threads = std::min(omp_get_max_threads(), static_cast<int>(kv_heads));
#else
        const int threads = 1;
#endif
        try {
            wide.packed_keys.prepare(view.sequence, view.visit, view.cached_key, view.position, end, threads,
                                     view.key_storage, retire_wide_keys_ ? view.retire_key_rows : nullptr);
        } catch (const std::bad_alloc&) {
            if (!wide.packed_keys.has_retired()) wide.packed_keys.clear(view.sequence);
            wide_old_cache_exhausted_ = true;
            return 0;
        }
        const size_t lanes = view.rows * heads;
        std::copy_n(view.sinks, lanes, peaks);
        std::fill_n(masses, lanes, 1.0f);
        wide.upload_query(view);
        for (size_t first = 0; first < end;) {
            const bool large = end - first >= Wide::long_keys;
            const size_t count = large ? Wide::long_keys : Wide::short_keys;
            const auto& stream = wide.streams[large];
            wide.upload_cache(view, first, count);
            ElfSets::Route* route =
                elf_ ? elf_->find(large ? "wide-old-attention-16384.bin" : "wide-old-attention-4096.bin") : nullptr;
            const auto* state = dispatch(wide.kernel, stream.insts, stream.count, wide.query, wide.key_value,
                                         wide.output, Wide::output_values, "wide older-key attention", route);
            Wide::merge(state, out, peaks, masses, view.rows);
            first += count;
        }
        return end;
    }

    const float* dispatch(const xrt::kernel& kernel, const xrt::bo& instruction, size_t count,
                          const xrt::bo& weights, size_t rows, const std::string& tensor, bool floats = true) {
        return dispatch(kernel, instruction, count, weights, input_, nullptr, output_, rows, tensor, floats);
    }

    const float* dispatch(const xrt::kernel& kernel, const xrt::bo& instruction, size_t count,
                          const xrt::bo& first, const xrt::bo& second, xrt::bo& output,
                          size_t rows, const std::string& tensor, ElfSets::Route* route = nullptr) {
        return dispatch(kernel, instruction, count, first, second, nullptr, output, rows, tensor, true, route);
    }

    // `route`: the stream's kernel in the prefill ELF, when it has one; its buffers are then arguments 0...
    const float* dispatch(const xrt::kernel& kernel, const xrt::bo& instruction, size_t count,
                          const xrt::bo& first, const xrt::bo& second, const xrt::bo* third, xrt::bo& output,
                          size_t rows, const std::string& tensor, bool floats = true,
                          ElfSets::Route* route = nullptr) {
        if (route) elf_->enter(route->set, timeout_);
        else leave_elf();
        xrt::run run = route ? ElfSets::take(*route) : classic_run(kernel, instruction);
        const int base = route ? 0 : 3;
        if (!route) {
            run.set_arg(0, 3);
            run.set_arg(1, instruction);
            run.set_arg(2, static_cast<int>(count));
        }
        run.set_arg(base, first);
        run.set_arg(base + 1, second);
        if (third) run.set_arg(base + 2, *third);
        run.set_arg(base + (third ? 3 : 2), output);
        failed_ = true;
        run.start();
        const auto started = std::chrono::steady_clock::now();
        if (waiting_work_) {
            const auto work = std::move(waiting_work_);
            waiting_work_ = nullptr;
            work();
        }
        // A decode row's controllers and bias lines run on three threads between launches (decode_host_threads).
        if (poll_us_) poll_for(run, instruction.map<const void*>(), started, true, true, decode_host_threads);
        const auto state = run.wait(timeout_);
        if (state != ERT_CMD_STATE_COMPLETED) {
            if (state == ERT_CMD_STATE_TIMEOUT) run.abort();
            fail("dispatch failed for " + tensor + " (state " + std::to_string(state) + ")");
        }
        if (route) ElfSets::give(*route, run);
        else keep_classic_run(instruction, run);
        output.sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * sizeof(float), 0);
        NpuExperts::read_fence();
        const auto* result = output.map<const float*>();
        // Integer sums have no non-finite pattern.
        if (floats && !all_finite(result, rows))
            fail("non-finite output from " + tensor);
        failed_ = false;
        return result;
    }

    // A stream's run in an xclbin context is made once and started again with its arguments bound again: a decode
    // token makes about 190 launches, and a new run allocates its command buffer each time.
    // Test-only: INKLING2_TEST_NEW_RUNS=1 makes a run for every launch.
    xrt::run classic_run(const xrt::kernel& kernel, const xrt::bo& instruction) {
        static const bool fresh = std::getenv("INKLING2_TEST_NEW_RUNS") != nullptr;
        if (!fresh) {
            const void* key = instruction.map<const void*>();
            for (auto& [at, run] : classic_runs_)
                if (at == key && run) return std::move(run);
        }
        return xrt::run(kernel);
    }

    // After the run's wait has returned.
    void keep_classic_run(const xrt::bo& instruction, xrt::run& run) {
        static const bool fresh = std::getenv("INKLING2_TEST_NEW_RUNS") != nullptr;
        if (fresh) return;
        const void* key = instruction.map<const void*>();
        for (auto& [at, kept] : classic_runs_)
            if (at == key) {
                kept = std::move(run);
                return;
            }
        classic_runs_.emplace_back(key, std::move(run));
    }

    std::vector<std::pair<const void*, xrt::run>> classic_runs_;

    // Host work for the next launch's time on the device (while_waiting).
    std::function<void()> waiting_work_;
    // Host work for the rows of the next input projection's launches (after_dense_rows).
    std::function<void(size_t, size_t)> dense_rows_work_;

    // INKLING2_POLL_US=<microseconds> (100 on Linux, 0 elsewhere; 0 is the blocking wait): meet a launch's
    // completion awake. A blocking wait costs the sleep and the wake-up on top of the launch, 190 times a token.
    // The thread sleeps until the stream's usual duration less this margin and then polls the command's state, so
    // it spends about the margin a launch on a busy processor. On a quiet Strix Halo a decode token went from
    // 111.1 to 109.7 ms with 100, 200 or 400 (the same bits); with other work on the machine it measured the same
    // as the blocking wait.
    const long poll_us_ = [] {
#ifdef __linux__
        constexpr long usual = 100;
#else
        constexpr long usual = 0;
#endif
        const char* text = std::getenv("INKLING2_POLL_US");
        const long value = text ? std::max(0L, std::atol(text)) : usual;
#ifdef __linux__
        // The nap before the poll has to end on time: a thread's default timer slack is 50 us.
        if (value) prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL);
#endif
        return value;
    }();
    // A stream's usual launch time in microseconds, by its instruction buffer.
    std::vector<std::pair<const void*, float>> usual_us_;

    // `key` identifies the stream for the usual launch duration. `team` allows waking host workers early on a
    // quiet machine. A positive `team_threads` selects the small decode team. With `steady` false the stream's
    // launches differ in length (expert legs), so polling starts without a nap.
    void poll_for(const xrt::run& run, const void* key, std::chrono::steady_clock::time_point started,
                  bool team = false, bool steady = true, int team_threads = 0) {
        auto entry = std::find_if(usual_us_.begin(), usual_us_.end(), [key](const auto& e) { return e.first == key; });
        if (entry == usual_us_.end()) {
            usual_us_.emplace_back(key, 0.0f);
            entry = usual_us_.end() - 1;
        }
        const auto elapsed = [&] {
            return std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - started).count();
        };
        const float margin = static_cast<float>(poll_us_);
        float lead = margin;
#ifdef _OPENMP
        // By default only the small team wakes early, two margins before a decode launch is due.
        // An explicit zero also disables the small team for comparisons.
        const float team_lead = team_threads > 0 && team_lead_us != 0.0f ? 2 * margin : team_lead_us.value_or(0.0f);
        const int threads = team_threads > 0 ? std::min(team_threads, omp_get_max_threads()) : omp_get_max_threads();
        team = team && team_lead > 0 && host_quiet.load(std::memory_order_relaxed) && !omp_in_parallel() &&
               threads > 1;
        if (team) lead = std::max(margin, team_lead);
#else
        team = false;
#endif
        if (steady) {
            const float nap = entry->second - lead - elapsed();
            if (nap > 50.0f) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long>(nap)));
        }
        // Poll up to the usual time and four margins more; a launch that takes longer falls back to the wait,
        // whose wake-up comes after the launch.
        const float until = steady ? std::max(entry->second, margin) + 4 * margin : unsteady_poll_us;
        const auto poll = [&] {
            // A launch seen in flight gives its length. One that had landed before the first look says only that
            // the nap was too long, or the host busy past its end: the next nap ends a margin sooner, and the
            // thread polls for longer instead. (Averaging the time of the first look in, as before, took the nap
            // back by an eighth of the margin a launch: after a visit's first launch of a prefill dense stream,
            // which is longer and lengthens the estimate, the visit's other launches were each met late, 26 ms of
            // a quiet 1K prefill's output projections.)
            bool seen_flying = false;
            for (;;) {
                const auto state = run.state();
                if (state != ERT_CMD_STATE_NEW && state != ERT_CMD_STATE_QUEUED && state != ERT_CMD_STATE_RUNNING &&
                    state != ERT_CMD_STATE_SUBMITTED) {
                    const float took = elapsed();
                    if (!entry->second) entry->second = took;
                    else if (seen_flying) entry->second = 0.875f * entry->second + 0.125f * took;
                    else entry->second = std::max(0.0f, std::min(entry->second, took) - margin);
                    return;
                }
                seen_flying = true;
                if (elapsed() > until) break;
                for (int i = 0; i < 8; ++i) _mm_pause();
            }
            // Late: the next launches of this stream start polling a margin later.
            entry->second += margin;
        };
        if (!team) {
            poll();
            return;
        }
#ifdef _OPENMP
        std::atomic<bool> over{false};
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_thread_num() == 0) {
                poll();
                over.store(true, std::memory_order_release);
            } else {
                while (!over.load(std::memory_order_acquire)) _mm_pause();
            }
        }
#endif
    }

    // Waking the full team through the OpenMP region lengthened both quiet dev-21 prefill comparisons.
    // INKLING2_TEST_TEAM_LEAD_US=<microseconds> restores the experiment. Zero disables all team wake-ups.
    static inline const std::optional<float> team_lead_us = []() -> std::optional<float> {
        const char* text = std::getenv("INKLING2_TEST_TEAM_LEAD_US");
        if (!text) return std::nullopt;
        return std::max(0.0f, static_cast<float>(std::atof(text)));
    }();
    // How long a launch of no steady length is polled before the blocking wait.
    static constexpr float unsteady_poll_us = 3000.0f;
    // The threads that a decode row's host stages use between launches (three looped controllers, the bias lines).
    static constexpr int decode_host_threads = 3;
    xrt::device device_;
    xrt::hw_context context_;
    xrt::kernel kernel_;
    std::vector<Stream> streams_;
    std::array<Pool, 2 * layers> pools_;
    std::unique_ptr<Head> head_, head_pair_, head_screen_;
    xrt::bo input_, output_, head_weights_, screen_weights_;
    // The screening head through the decode image: the IQ4_NL plane, its two launches' parts, and their sums.
    xrt::bo head_iq4_, head_iq4_output_;
    std::array<xrt::bo, singleton_head::launches> head_iq4_launch_;
    bool head_pair_available_ = false;
    bool head_screen_available_ = false;
    // Rows the last screened head recomputed.
    std::vector<uint32_t> screen_rows_;
    // Test-only: INKLING2_TEST_NO_HEAD_SCREEN keeps the whole Q8 head on a bundle with the screening stream;
    // INKLING2_TEST_HEAD_SCREEN_CHECK runs both and prints how they differ.
    const bool head_screen_off_ = std::getenv("INKLING2_TEST_NO_HEAD_SCREEN") != nullptr;
    const bool head_screen_check_ = std::getenv("INKLING2_TEST_HEAD_SCREEN_CHECK") != nullptr;
    std::filesystem::path root_;
    bool shared_prefill_q8_ = false;
    // Gate/up pools use the paired order of the fused singleton stream, and so does every reader of them.
    bool paired_gate_up_ = false;
    // Grouped prefill and verify have a fused gate/up, SiTU and down stream (manifest prefill_fused_experts).
    bool grouped_fused_ = false;
    // Test-only: keep the two-launch grouped experts on a bundle that has the fused stream.
    const bool separate_groups_ = std::getenv("INKLING2_TEST_SEPARATE_GROUPS") != nullptr;
    // Test-only: prefill blocks also use the fused groups.
    const bool fused_prefill_ = std::getenv("INKLING2_TEST_FUSED_PREFILL_GROUPS") != nullptr;
    // Test-only: keep the two-launch decode experts on a bundle that has the fused stream.
    const bool separate_experts_ = std::getenv("INKLING2_TEST_SEPARATE_EXPERTS") != nullptr;
    size_t block_rows_ = 0, grouped_rows_ = 0, decode_core_rows_ = 0;
    std::array<std::unique_ptr<CompactFormat>, 2> block_formats_, decode_formats_;
    std::unique_ptr<attention_layout::Attention> attention_;
    std::unique_ptr<attention_layout::WideOldAttention> wide_old_;
    std::unique_ptr<attention_layout::NearAttention> near_;
    size_t near_chunks_ = 0;
    std::vector<size_t> near_short_;
    bool decode_attention_ = false;
    // Decode and verify rows read K/V codes of these widths with BF16 scales (0: BF16 rows).
    attention_layout::KvRecord kv_record_;
    size_t kv_static_chunks_ = 0;
    // The separate grouped prefill legs return int32 sums, and this side applies the exponents.
    bool prefill_int_sums_ = false;
    // The grouped prefill legs run the bfp16 multiply (manifest prefill_expert_sums bfp16-rows-v1).
    bool prefill_bfp_ = false;
    // Set by grouped_sources and grouped_situ for the next stage_grouped.
    const float* const* grouped_sources_ = nullptr;
    // The token rows of grouped_rows() as bfp16 blocks, valid until finish_grouped().
    std::vector<uint8_t> encoded_;
    const float* encoded_base_ = nullptr;
    size_t encoded_count_ = 0;
    const float* situ_sums_ = nullptr;
    SituRow situ_ = nullptr;
    float situ_gate_cap_ = 0, situ_up_cap_ = 0;
    // The same for the block dense projections (manifest prefill_dense_sums).
    bool dense_int_sums_ = false;
    static constexpr size_t decode_rows = 8;
    bool near_bypass_ = false;
    std::unique_ptr<dense_layout::Dense> dense_;
    // Dense projections of prefill blocks on gemm_bfp16 (manifest prefill_dense_bfp16).
    bool dense_bfp16_ = false;
    std::unique_ptr<bfp_dense_layout::BfpDense> bfp_dense_;
    std::unique_ptr<controller_layout::Controller> controller_;
    std::unique_ptr<SingletonDecode> singleton_;
    std::array<Pool, 2 * layers> compact_pools_, singleton_pools_;
    std::chrono::milliseconds timeout_;
    // The prefill streams in one hardware context, when the bundle has the ELF (manifest prefill_elf).
    std::unique_ptr<ElfSets> elf_;
    std::map<std::pair<const void*, size_t>, xrt::bo> planes_;
    bool failed_ = false;
    bool aligned_chunks_ = false;
    bool wide_old_enabled_ = false;
    bool wide_old_cache_exhausted_ = false;
    std::vector<ResidentVisit> resident_kv_;
    size_t resident_kv_bytes_ = 0;
    // Test-only: INKLING2_TEST_NO_RESIDENT_KV repacks every call. INKLING2_RESIDENT_KV_MIB caps the memory.
    const bool resident_kv_off_ = std::getenv("INKLING2_TEST_NO_RESIDENT_KV") != nullptr;
    // Test-only: INKLING2_TEST_NO_STATIC_KV keeps every chunk in the ordinary tiles.
    const bool static_kv_off_ = std::getenv("INKLING2_TEST_NO_STATIC_KV") != nullptr;
    // Test-only: INKLING2_TEST_NO_LINED_ATTENTION=1 keeps a decode row's bias in the chunk records.
    const bool lined_off_ = std::getenv("INKLING2_TEST_NO_LINED_ATTENTION") != nullptr;
    // A decode row's request for its gated output from the attention launch (project_attention_gated).
    struct GatedOutput {
        const float* factors;
        const GgufFile* file;
        size_t layer;
        float* output;
        bool done = false;
    };
    GatedOutput* gated_ = nullptr;
    // Test-only: INKLING2_TEST_NO_MERGED_ATTENTION=1 keeps the attention and the output projection in two launches.
    const bool merged_off_ = std::getenv("INKLING2_TEST_NO_MERGED_ATTENTION") != nullptr;
    const size_t resident_kv_budget_ = [] {
        const char* value = std::getenv("INKLING2_RESIDENT_KV_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 8192ull) << 20;
    }();
    bool retire_wide_keys_ = false;

    struct OverlapLane {
        xrt::bo input, output, instruction;
        const xrt::kernel* kernel = nullptr;
        const xrt::bo* weights = nullptr;
        // An expert stream whose weight fills take `ids` at launch. Dense streams need no patch.
        const CompactStream* patch = nullptr;
        // The stream's kernel in the prefill ELF: a slot's weights are then an argument, a sub-buffer of the pool.
        ElfSets::Route* route = nullptr;
        // A fused group also takes the down pool and patches both pools at launch.
        FusedExpertStream* fused = nullptr;
        const xrt::bo* down_weights = nullptr;
        ExpertIds ids{};
        size_t count = 0, floats = 0;
        std::string tensor;
        bool expert = false, staged = false, done = false, fresh = false;
        // The launch returns int32 sums (prefill_expert_sums); these are the exponents to apply.
        bool int_sums = false;
        // The launch took bfp16 activations and returns fp32 sums in the multiply's 8 x 8 blocks.
        bool bfp = false;
        std::array<int, slots * block_layout::tile_m> row_shifts{};
        std::array<int, slots> weight_shifts{};
    };

    // The late-readback overlap route and the fused verify groups run on every platform (Windows 2026-11-23,
    // Linux 2026-11-26). Test-only: INKLING2_TEST_NO_OVERLAP selects the synchronous route for A/B runs.
    static bool prefill_overlap_available() {
        static const bool available = std::getenv("INKLING2_TEST_NO_OVERLAP") == nullptr;
        return available;
    }

    static bool all_finite(const float* data, size_t count) {
        size_t i = 0;
#if defined(__AVX2__)
        {
            // A float is non-finite exactly when all eight exponent bits are set.
            const __m256i exponent = _mm256_set1_epi32(0x7f800000);
            __m256i invalid = _mm256_setzero_si256();
            for (; count - i >= 8; i += 8) {
                const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(data + i));
                invalid = _mm256_or_si256(invalid, _mm256_cmpeq_epi32(_mm256_and_si256(bits, exponent), exponent));
            }
            if (!_mm256_testz_si256(invalid, invalid)) return false;
        }
#endif
        return std::all_of(data + i, data + count, [](float value) { return std::isfinite(value); });
    }

    // The Windows driver's small device-to-host sync is an unfenced CLFLUSH loop (OPEN-REQUEST-ISOLATION).
    static void read_fence() {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_mfence();
#endif
    }

    OverlapLane& lane_at(size_t index) {
        auto& lane = lanes_[index];
        if (!lane.input) {
            settle();
            lane.input = xrt::ext::bo(device_, input_.size());
            lane.output = xrt::ext::bo(device_, output_.size());
        }
        return lane;
    }

    // A classic launch of this process takes the device from the prefill ELF's context: its next launch
    // configures its set again.
    void leave_elf() {
        if (elf_) elf_->current.clear();
    }

    ElfSets::Route* near_route(size_t chunks = 0) {
        if (!elf_) return nullptr;
        return elf_->find(!chunks || chunks == near_chunks_ ? std::string("near-attention.bin")
                                                           : "near-attention-" + std::to_string(chunks) + ".bin");
    }

    // Expert `id`'s plane of a pool as a buffer of its own, for the ELF kernels of the expert legs.
    const xrt::bo& plane(const xrt::bo& pool, size_t id, size_t stride) {
        const auto key = std::make_pair(pool.map<const void*>(), id);
        auto found = planes_.find(key);
        if (found == planes_.end()) found = planes_.emplace(key, xrt::bo(pool, stride, id * stride)).first;
        return found->second;
    }

    void launch(OverlapLane& lane) {
        const bool kernel = lane.route && lane.patch && !lane.fused;
        // A second launch waits its turn on the device only as an ELF kernel behind an ELF kernel (see
        // overlap_flights_).
        if (!overlap_flights_.empty() &&
            !(queue_ahead_ && kernel && overlap_flights_.size() == 1 && overlap_flights_.back().route))
            fail("an overlapped launch is already in flight");
        if (!lane.staged || lane.done || in_flight(lane)) fail("an overlapped lane is not ready to launch");
        xrt::run next;
        if (lane.route && lane.patch && !lane.fused) {
            // The ELF kernel of an expert leg: each slot's plane of the pool as an argument, then the operand
            // and the sums.
            elf_->enter(lane.route->set, timeout_);
            next = ElfSets::take(*lane.route);
            for (size_t slot = 0; slot < slots; ++slot)
                next.set_arg(static_cast<int>(slot), plane(*lane.weights, lane.ids[slot], lane.patch->stride));
            next.set_arg(static_cast<int>(slots), lane.input);
            next.set_arg(static_cast<int>(slots) + 1, lane.output);
        } else {
            leave_elf();
            if (lane.patch) {
                // A stream is patched only while no launch uses it (OPEN-DECODE-PIPELINE).
                auto* words = lane.instruction.map<uint32_t*>();
                for (const auto& [word, within] : lane.patch->fills)
                    words[word] = static_cast<uint32_t>(lane.ids[within / lane.patch->bytes] * lane.patch->stride);
                lane.instruction.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }
            if (lane.fused) lane.fused->patch(lane.ids);
            next = xrt::run(*lane.kernel);
            next.set_arg(0, 3);
            next.set_arg(1, lane.instruction);
            next.set_arg(2, static_cast<int>(lane.count));
            next.set_arg(3, *lane.weights);
            next.set_arg(4, lane.input);
            if (lane.down_weights) next.set_arg(5, *lane.down_weights);
            next.set_arg(lane.down_weights ? 6 : 5, lane.output);
        }
        lane.staged = false;
        overlap_flights_.push_back({&lane, std::move(next), kernel ? lane.route : nullptr});
        failed_ = true;
        overlap_flights_.back().run.start();
        failed_ = false;
    }

    // Wait for the oldest launch in flight.
    void settle() {
        if (overlap_flights_.empty()) return;
        Flight flight = std::move(overlap_flights_.front());
        overlap_flights_.pop_front();
        auto& lane = *flight.lane;
        failed_ = true;
        // An expert leg's launches shorten through a visit, so the thread polls from here, and the team with it
        // while the machine is quiet: the leg's rows are finished on every thread when it lands.
        if (poll_us_) poll_for(flight.run, &lane, std::chrono::steady_clock::now(), true, false);
        const auto state = flight.run.wait(timeout_);
        if (state != ERT_CMD_STATE_COMPLETED) {
            if (state == ERT_CMD_STATE_TIMEOUT) flight.run.abort();
            abort_flights();
            fail("dispatch failed for " + lane.tensor + " (state " + std::to_string(state) + ")");
        }
        if (flight.route) ElfSets::give(*flight.route, flight.run);
        failed_ = false;
        lane.done = lane.fresh = true;
    }

    void settle_all() {
        while (!overlap_flights_.empty()) settle();
    }

    // The launches still queued are given up after a failure.
    void abort_flights() noexcept {
        for (auto& flight : overlap_flights_) {
            try { flight.run.abort(); } catch (...) {}
        }
        overlap_flights_.clear();
    }

    bool in_flight(const OverlapLane& lane) const {
        for (const auto& flight : overlap_flights_)
            if (flight.lane == &lane) return true;
        return false;
    }

    void read_back(OverlapLane& lane) {
        if (!lane.fresh) return;
        lane.output.sync(XCL_BO_SYNC_BO_FROM_DEVICE, lane.floats * sizeof(float), 0);
        read_fence();
        lane.fresh = false;
    }

    const float* fetch(OverlapLane& lane) {
        if (in_flight(lane) || !lane.done) fail("an overlapped result is not ready");
        read_back(lane);
        const auto* result = lane.output.map<const float*>();
        // Integer sums have no non-finite pattern. A bfp16 launch is checked row by row as it is unpacked.
        const bool finite = lane.int_sums || lane.bfp || all_finite(result, lane.floats);
        lane.done = false;
        if (!finite) {
            failed_ = true;
            fail("non-finite output from " + lane.tensor);
        }
        return result;
    }

    void release_lanes() noexcept {
        if (!overlap_flights_.empty()) {
            const bool previously_failed = failed_;
            try {
                settle_all();
                failed_ = previously_failed;
            } catch (...) {
                failed_ = true;
                abort_flights();
            }
        }
        for (auto& lane : lanes_) lane.staged = lane.done = lane.fresh = false;
    }

    // Lanes 0 and 1 serve gate/up and dense waves. Lanes 2 and 3 serve down.
    std::array<OverlapLane, 4> lanes_;
    // The overlapped launches on the device, oldest first: one, or two when both are kernels of the prefill ELF.
    // Its context runs its commands in order, and a kernel's control code and buffers are its own, so the second
    // starts when the first ends and not a round trip to the host later (about 60 us of an idle device a launch,
    // and a 1K prompt has some 2,300). A stream of an xclbin context is patched between launches, and a second
    // queued launch gave different bits from run to run in the block GEMM route (OPEN-PREFILL-BATCH), so those
    // stay one at a time.
    // Test-only: INKLING2_TEST_NO_QUEUE_AHEAD=1 keeps one launch at a time everywhere.
    struct Flight {
        OverlapLane* lane;
        xrt::run run;
        ElfSets::Route* route;
    };
    std::deque<Flight> overlap_flights_;
    const bool queue_ahead_ = std::getenv("INKLING2_TEST_NO_QUEUE_AHEAD") == nullptr;
};

}  // namespace

std::unique_ptr<Inkling2ExpertProjector> make_inkling2_npu_experts(const std::string& bundle, unsigned timeout_ms) {
    return std::make_unique<NpuExperts>(bundle, timeout_ms);
}

}  // namespace open_qwen36
