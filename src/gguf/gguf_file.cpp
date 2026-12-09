/// \file gguf_file.cpp
/// \brief GGUF parsing and the per-token embedding dequant (see gguf_file.hpp).
#include "gguf/gguf_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace open_qwen36 {

namespace {

constexpr size_t nvfp4_values = 64, nvfp4_bytes = 36, nvfp4_group = 16;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("gguf: " + what); }

uint64_t rd_u64(const uint8_t*& p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    p += 8;
    return v;
}
uint32_t rd_u32(const uint8_t*& p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
}
uint8_t rd_u8(const uint8_t*& p) { return *p++; }

std::string rd_str(const uint8_t*& p, const uint8_t* end) {
    const uint64_t n = rd_u64(p);
    if (n > static_cast<uint64_t>(end - p)) fail("string runs past EOF");
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
}

// One metadata value, recorded as its string form (the config derivation's
// view); arrays and other composite values are skipped wholesale.
void rd_value(uint32_t t, const uint8_t*& p, const uint8_t* end, std::string& out, double* num = nullptr) {
    if (num && (t == 6 || t == 12)) {
        // std::to_string keeps six decimals, so a float's exact value is kept beside its string
        if (end - p < (t == 6 ? 4 : 8)) fail("truncated float metadata");
        if (t == 6) { float v; std::memcpy(&v, p, 4); *num = v; }
        else std::memcpy(num, p, 8);
    }
    switch (t) {
        case 0: out = std::to_string(rd_u8(p)); break;
        case 1: out = std::to_string(static_cast<int8_t>(rd_u8(p))); break;
        case 2: { uint16_t v; std::memcpy(&v, p, 2); p += 2; out = std::to_string(v); break; }
        case 3: { int16_t v; std::memcpy(&v, p, 2); p += 2; out = std::to_string(v); break; }
        case 4: out = std::to_string(rd_u32(p)); break;
        case 5: { int32_t v; std::memcpy(&v, p, 4); p += 4; out = std::to_string(v); break; }
        case 6: { float v; std::memcpy(&v, p, 4); p += 4; out = std::to_string(v); break; }
        case 7: out = std::to_string(rd_u8(p) != 0); break;
        case 8: out = rd_str(p, end); break;
        case 9: {  // array: element type + count
            const uint32_t et = rd_u32(p);
            const uint64_t n = rd_u64(p);
            // A SMALL array is KEPT, comma-joined: llama.cpp writes per-layer counts as an
            // array (`lfm2.attention.head_count_kv` is one value per block, 0 for the
            // short-conv layers), and the engine needs the attention layers' value. A big
            // one (the tokenizer's vocab) is skipped wholesale, as it always was: keeping it
            // would put megabytes into `meta_` for nothing.
            const bool keep = n <= 64;
            std::string joined;
            for (uint64_t i = 0; i < n; ++i) {
                std::string one;
                rd_value(et, p, end, one);
                if (keep) {
                    if (i) joined += ',';
                    joined += one;
                }
            }
            if (keep) out = joined;
            break;
        }
        case 10: out = std::to_string(rd_u64(p)); break;
        case 11: { int64_t v; std::memcpy(&v, p, 8); p += 8; out = std::to_string(v); break; }
        case 12: { double v; std::memcpy(&v, p, 8); p += 8; out = std::to_string(v); break; }
        default: fail("unknown metadata type " + std::to_string(t));
    }
}

/// Exact tensor byte count for a value count (0 when the type's size is
/// unknown to this reader; the pack ops refuse those with a proper message).
uint64_t gguf_type_bytes(uint32_t t, uint64_t values) {
    // block quants: 18 B / 32 q4_0 | 20 B / 32 q4_1 | 34 B / 32 q8_0 |
    // 144 B / 256 q4_k | 210 B / 256 q6_k
    switch (t) {
        case 0: return values * 4;                        // f32
        case 1: case 30: return values * 2;               // f16 / bf16
        case 2: case 20: return values / 32 * 18;         // q4_0 / iq4_nl
        case 3: return values / 32 * 20;                  // q4_1
        case 8: return values / 32 * 34;                  // q8_0
        case 12: return values / 256 * 144;               // q4_k
        case 14: return values / 256 * 210;               // q6_k
        case 23: return values / 256 * 136;               // iq4_xs
        case 39: return values / 32 * 17;                 // mxfp4 (e8m0 exponent + 16 nibble bytes; GPT-OSS's experts)
        case 13: return values / 256 * 176;               // q5_k
        case 40: return values / nvfp4_values * nvfp4_bytes;
        case 142: return values / 128 * 34;              // PrismML pq2_0: fp16 s + 128 2-bit codes
        default: return 0;                                // unsupported
    }
}

// llama.cpp's iq4_nl codebook: the sixteen values a 4-bit code indexes. iq4_xs
// uses the same table (it is a finer-grained scale on top of it).
static const int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float bf16_to_f32(uint16_t u) {
    uint32_t w = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);  // round to nearest even
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

}  // namespace

const char* GgufFile::type_name(Type t) {
    switch (t) {
        case Type::F32: return "F32"; case Type::F16: return "F16"; case Type::Q4_0: return "Q4_0";
        case Type::Q4_1: return "Q4_1"; case Type::Q5_0: return "Q5_0"; case Type::Q5_1: return "Q5_1";
        case Type::Q8_0: return "Q8_0"; case Type::Q8_1: return "Q8_1"; case Type::Q2_K: return "Q2_K";
        case Type::Q3_K: return "Q3_K"; case Type::Q4_K: return "Q4_K"; case Type::Q5_K: return "Q5_K";
        case Type::Q6_K: return "Q6_K"; case Type::Q8_K: return "Q8_K"; case Type::IQ2_XXS: return "IQ2_XXS";
        case Type::IQ2_XS: return "IQ2_XS"; case Type::IQ3_XXS: return "IQ3_XXS"; case Type::IQ1_S: return "IQ1_S";
        case Type::IQ4_NL: return "IQ4_NL"; case Type::IQ3_S: return "IQ3_S"; case Type::IQ2_S: return "IQ2_S";
        case Type::IQ4_XS: return "IQ4_XS"; case Type::I8: return "I8"; case Type::I16: return "I16";
        case Type::I32: return "I32"; case Type::I64: return "I64"; case Type::F64: return "F64";
        case Type::IQ1_M: return "IQ1_M"; case Type::BF16: return "BF16"; case Type::MXFP4: return "MXFP4"; case Type::PQ2_0: return "PQ2_0";
        case Type::NVFP4: return "NVFP4";
    }
    return "type?";
}

GgufFile::GgufFile(const std::string& path) : path_(path) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { CloseHandle(f); throw std::runtime_error("gguf: size of " + path); }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); throw std::runtime_error("gguf: cannot map " + path); }
    const void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); throw std::runtime_error("gguf: cannot map view of " + path); }
    file_ = f;
    mapping_ = m;
    map_ = static_cast<const uint8_t*>(p);
    map_size_ = static_cast<size_t>(sz.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (fstat(fd_, &st) != 0) { ::close(fd_); throw std::runtime_error("gguf: size of " + path); }
    void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { ::close(fd_); throw std::runtime_error("gguf: cannot map " + path); }
    map_ = static_cast<const uint8_t*>(p);
    map_size_ = static_cast<size_t>(st.st_size);
#endif
    try {
        const uint8_t* end = map_ + map_size_;
        if (map_size_ < 24 || map_[0] != 'G' || map_[1] != 'G' || map_[2] != 'U' || map_[3] != 'F') fail(path + " is not a GGUF file");
        const uint8_t* q = map_ + 4;
        const uint32_t version = rd_u32(q);
        if (version < 2) fail(path + ": GGUF v" + std::to_string(version) + " unsupported (need v2+)");
        const uint64_t ntensors = rd_u64(q);
        const uint64_t nkv = rd_u64(q);
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = rd_str(q, end);
            const uint32_t t = rd_u32(q);
            std::string v;
            double num = 0.0;
            if (t == 9) arrays_[key] = static_cast<size_t>(q - map_);
            rd_value(t, q, end, v, &num);
            meta_[key] = v;
            if (t == 6 || t == 12) num_[key] = num;
        }
        for (uint64_t i = 0; i < ntensors; ++i) {
            const std::string name = rd_str(q, end);
            const uint32_t nd = rd_u32(q);
            TensorInfo t;
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = rd_u64(q);
            const uint32_t ty = rd_u32(q);
            t.type = static_cast<Type>(ty);
            t.offset = rd_u64(q);
            tensors_.emplace(name, std::move(t));
        }
        sandwich_ = tensors_.count("blk.0.post_ffw_norm.weight") != 0;
        // The pre-FFN norm: llama.cpp calls it ffn_norm (llama, qwen3) or
        // post_attention_norm (gemma, qwen35) -- the file says which.
        post_norm_ = tensors_.count("blk.0.post_attention_norm.weight") != 0;
        // Alignment is not stored in the header for either version: GGUF v2 and
        // v3 both take it from the optional `general.alignment` metadata key and
        // default to 32. (Only v1 carried a trailing alignment word.) Validate
        // it before dividing, and fail loudly on a nonsensical value.
        uint64_t align = 32;
        {
            auto it = meta_.find("general.alignment");
            if (it != meta_.end()) {
                uint64_t v = 0;
                try {
                    v = std::stoull(it->second);
                } catch (const std::logic_error&) {
                    fail(path + ": general.alignment is not a number (" + it->second + ")");
                }
                align = v;
            }
        }
        if (align == 0 || (align & (align - 1)) != 0)
            fail(path + ": general.alignment must be a non-zero power of two (got " +
                 std::to_string(align) + ")");
        data_base_ = static_cast<size_t>(q - map_);
        data_base_ += static_cast<size_t>((align - data_base_ % align) % align);
        for (const auto& [name, tensor] : tensors_) {
            if (tensor.type == Type::NVFP4 &&
                (tensor.dims.empty() || !tensor.dims.front() || tensor.dims.front() % nvfp4_values))
                fail(name + " has an incomplete NVFP4 row");
            const uint64_t bytes = gguf_type_bytes(static_cast<uint32_t>(tensor.type), tensor.nvalues());
            if (data_base_ > map_size_ || tensor.offset > map_size_ - data_base_ ||
                bytes > map_size_ - data_base_ - tensor.offset)
                fail("tensor " + name + " runs past EOF in " + path);
        }
    } catch (...) {
#ifdef _WIN32
        if (map_) UnmapViewOfFile(map_);
        if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
        if (file_) CloseHandle(static_cast<HANDLE>(file_));
#else
        if (map_) munmap(const_cast<uint8_t*>(map_), map_size_);
        if (fd_ >= 0) ::close(fd_);
#endif
        throw;
    }
}

GgufFile::~GgufFile() {
#ifdef _WIN32
    if (map_) UnmapViewOfFile(map_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
#else
    if (map_) munmap(const_cast<uint8_t*>(map_), map_size_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

void GgufFile::drop_pages() {
#ifdef _WIN32
    UnmapViewOfFile(map_);
    const void* p = MapViewOfFile(static_cast<HANDLE>(mapping_), FILE_MAP_READ, 0, 0, 0);
    if (!p) throw std::runtime_error("gguf: cannot remap " + path_);
    map_ = static_cast<const uint8_t*>(p);
#else
    madvise(const_cast<uint8_t*>(map_), map_size_, MADV_DONTNEED);
#endif
}

std::string GgufFile::gguf_name(const std::string& name, bool sandwich, bool post_norm) {
    // The manifest's packing plan names tensors the q4nx/HF way; a GGUF uses
    // llama.cpp's conventions (utilities/q4nx-build/configs/*.json hold the
    // same map on the conversion side).
    if (name == "model.embed_tokens.weight") return "token_embd.weight";
    // LFM2's container spells the table `model.token_embd.weight` (utilities/q4nx-build/
    // configs/lfm2.json maps it to the same `token_embd.weight`), so both container
    // spellings resolve to the one GGUF tensor.
    if (name == "model.token_embd.weight") return "token_embd.weight";
    if (name == "model.norm.weight") return "output_norm.weight";
    if (name == "lm_head.weight") return "output.weight";
    std::string n = name;
    // Both container spellings: the dense families use `model.layers.{l}.`, the MoE
    // container (utilities/q4nx-build/q4nx/models/qwen35moe.py) uses `model.layer.{l}.`.
    // They name the same GGUF tensors, so both resolve to `blk.{l}.` -- exactly as the
    // two token-table spellings above do.
    const std::string layers = "model.layers.";
    const std::string layer = "model.layer.";
    if (n.rfind(layers, 0) == 0 || n.rfind(layer, 0) == 0) {
        n = "blk." + n.substr(n.rfind(layers, 0) == 0 ? layers.size() : layer.size());
        const auto dot = [&](const std::string& from, const std::string& to) {
            const std::string a = "." + from;
            const auto pos = n.find(a);
            if (pos != std::string::npos) n.replace(pos, a.size(), to);
        };
        dot("self_attn.q_proj", ".attn_q");
        dot("self_attn.k_proj", ".attn_k");
        dot("self_attn.v_proj", ".attn_v");
        dot("self_attn.o_proj", ".attn_output");
        dot("self_attn.q_norm", ".attn_q_norm");
        dot("self_attn.k_norm", ".attn_k_norm");
        dot("input_layernorm", ".attn_norm");
        // The qwen35 family's linear attention (Gated DeltaNet), which llama.cpp
        // names ssm_*/attn_qkv (the map the conversion side holds in
        // utilities/q4nx-build/configs/qwen3.5_*.json). The .bf16 spelling is
        // the container's own (the tensor is bf16 there), so it is mapped first.
        dot("linear_attn.qkv_proj", ".attn_qkv");
        dot("self_attn.gate_proj", ".attn_gate");
        dot("linear_attn.ssm_alpha_proj.bf16", ".ssm_alpha");
        dot("linear_attn.ssm_alpha_proj", ".ssm_alpha");
        dot("linear_attn.ssm_beta_proj.bf16", ".ssm_beta");
        dot("linear_attn.ssm_beta_proj", ".ssm_beta");
        dot("linear_attn.ssm_a", ".ssm_a");
        dot("linear_attn.ssm_dt.bias", ".ssm_dt.bias");
        dot("linear_attn.ssm_conv1d.weight", ".ssm_conv1d.weight");
        dot("linear_attn.ssm_norm.weight", ".ssm_norm.weight");
        dot("linear_attn.ssm_out_proj.weight", ".ssm_out.weight");
        // HF's post_attention_layernorm is the pre-FFN norm in Llama, but the
        // real post-attention norm in Gemma and in qwen35 -- the file says
        // which (it has one name or the other, never both).
        dot("post_attention_layernorm", (post_norm || sandwich) ? ".post_attention_norm" : ".ffn_norm");
        dot("pre_feedforward_layernorm", ".ffn_norm");
        dot("post_feedforward_layernorm", ".post_ffw_norm");
        dot("mlp.gate_proj", ".ffn_gate");
        dot("mlp.up_proj", ".ffn_up");
        dot("mlp.down_proj", ".ffn_down");
        // The MoE block (qwen3.6-moe / qwen3.5-moe): the container flattens the routed
        // experts into one [E*n, k] tensor per projection, the GGUF keeps them 3-D
        // [k, n, E] under llama.cpp's *_exps names. The shared expert is *_shexp, and
        // its scalar gate plus the router are f32 vectors/matrices, not chunks.
        dot("mlp.gate_exps_proj", ".ffn_gate_exps");
        dot("mlp.up_exps_proj", ".ffn_up_exps");
        dot("mlp.down_exps_proj", ".ffn_down_exps");
        dot("mlp.share_gate_exps_proj", ".ffn_gate_shexp");
        dot("mlp.share_up_exps_proj", ".ffn_up_shexp");
        dot("mlp.share_down_exps_proj", ".ffn_down_shexp");
        dot("moe_router", ".ffn_gate_inp");
        dot("shared_expert_gate", ".ffn_gate_inp_shexp");
    }
    return n;
}

const GgufFile::TensorInfo& GgufFile::tensor(const std::string& name) const {
    std::string n = gguf_name(name, sandwich_, post_norm_);
    auto it = tensors_.find(n);
    if (it == tensors_.end() && n == "output.weight") {
        // tied embeddings: the GGUF has no output.weight; the (untied) rows
        // of token_embd serve as the lm head (same vocab x hidden shape)
        n = "token_embd.weight";
        it = tensors_.find(n);
    }
    if (it == tensors_.end() && n == "output_norm.weight") {
        // The final norm, by SHAPE rather than by architecture name: llama.cpp's arches do
        // not agree on it (Qwen/Llama/Gemma: output_norm.weight; LFM2: token_embd_norm.weight),
        // but the structure is identical in every one -- a top-level 1-D tensor of `hidden`
        // values that is not the embedding table. A name table here would need an entry per
        // architecture; this needs none.
        n = final_norm_name();
        it = n.empty() ? tensors_.end() : tensors_.find(n);
    }
    if (it == tensors_.end() && n.rfind("blk.", 0) == 0) {
        // Fused QKV (Phi-3: blk.<l>.attn_qkv.weight holds [q | k | v]) and fused
        // gate|up (Phi-3: blk.<l>.ffn_up.weight holds [gate | up]).
        for (const char* sfx : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight"}) {
            const std::string s(sfx);
            if (n.size() > s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0) {
                it = tensors_.find(n.substr(0, n.size() - s.size()) + ".attn_qkv.weight");
                break;
            }
        }
        const std::string gate_sfx = ".ffn_gate.weight";
        if (it == tensors_.end() && n.size() > gate_sfx.size() &&
            n.compare(n.size() - gate_sfx.size(), gate_sfx.size(), gate_sfx) == 0) {
            it = tensors_.find(n.substr(0, n.size() - gate_sfx.size()) + ".ffn_up.weight");
        }
    }
    if (it == tensors_.end()) fail("no tensor " + name + " in " + path_);
    return it->second;
}

bool GgufFile::has(const std::string& name) const {
    std::string n = gguf_name(name, sandwich_, post_norm_);
    if (tensors_.count(n)) return true;
    if (n.rfind("blk.", 0) == 0) {
        for (const char* sfx : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight"}) {
            const std::string s(sfx);
            if (n.size() > s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0)
                return tensors_.count(n.substr(0, n.size() - s.size()) + ".attn_qkv.weight") != 0;
        }
        const std::string gate_sfx = ".ffn_gate.weight";
        if (n.size() > gate_sfx.size() && n.compare(n.size() - gate_sfx.size(), gate_sfx.size(), gate_sfx) == 0)
            return tensors_.count(n.substr(0, n.size() - gate_sfx.size()) + ".ffn_up.weight") != 0;
    }
    return false;
}

std::string GgufFile::final_norm_name() const {
    auto emb = tensors_.find("token_embd.weight");
    if (emb == tensors_.end() || emb->second.dims.empty()) return {};
    const uint64_t hidden = emb->second.dims[0];          // fastest dim of [hidden, vocab]
    std::vector<std::string> found;
    for (const auto& [n, t] : tensors_) {
        if (n.rfind("blk.", 0) == 0) continue;             // per-layer tensors
        if (n == "token_embd.weight") continue;            // the embedding table itself
        if (t.dims.size() != 1 || t.dims[0] != hidden) continue;
        found.push_back(n);
    }
    if (found.size() == 1) return found[0];
    // Several candidates: a norm is the one whose name says so. Still shape-first -- the
    // candidates all have the right shape, and the name only breaks the tie.
    std::string norm;
    for (const auto& n : found)
        if (n.find("norm") != std::string::npos) {
            if (!norm.empty()) return {};                  // ambiguous: refuse, do not guess
            norm = n;
        }
    return norm;
}


const uint8_t* GgufFile::raw(const std::string& name, size_t* nbytes) const {
    const TensorInfo& t = tensor(name);
    const uint64_t nb = gguf_type_bytes(static_cast<uint32_t>(t.type), t.nvalues());
    if (nbytes) *nbytes = static_cast<size_t>(nb);
    return map_ + data_base_ + t.offset;
}

std::vector<std::string> GgufFile::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [name, info] : tensors_) out.push_back(name);
    return out;
}

const TensorMeta& GgufFile::meta(const std::string& name) const {
    auto cached = meta_cache_.find(name);
    if (cached != meta_cache_.end()) return cached->second;
    const TensorInfo& t = tensor(name);
    TensorMeta m;
    m.dtype = type_name(t.type);
    // GGUF dims are fastest-first; the host stages speak row-major [rows, cols].
    for (auto d = t.dims.rbegin(); d != t.dims.rend(); ++d) m.shape.push_back(static_cast<size_t>(*d));
    return meta_cache_.emplace(name, std::move(m)).first->second;
}

namespace {
// A whole tensor decoded to f32, row by row (the GGUF's fastest dim is the row).
std::vector<float> gguf_dequant_all(const GgufFile& g, const std::string& name) {
    const GgufFile::TensorInfo& t = g.tensor(name);
    const size_t cols = static_cast<size_t>(t.dims[0]);
    const size_t nrows = static_cast<size_t>(t.nrows());
    std::vector<float> out(cols * nrows);
    for (size_t r = 0; r < nrows; ++r) g.embed_row(name, r, cols, out.data() + r * cols);
    return out;
}
}  // namespace

std::vector<float> GgufFile::bf16(const std::string& name) const { return gguf_dequant_all(*this, name); }
std::vector<float> GgufFile::f32(const std::string& name) const { return gguf_dequant_all(*this, name); }

std::string GgufFile::kv_str(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) fail("no metadata key " + key + " in " + path_);
    return it->second;
}

uint64_t GgufFile::kv_u64(const std::string& key) const {
    const std::string s = kv_str(key);
    try {
        return std::stoull(s);
    } catch (const std::logic_error&) {
        // A PER-LAYER array (llama.cpp writes some keys one value per block). The spec
        // carries ONE count for the whole model, so the values must agree; zero entries are
        // the layers that do not use the key at all -- LFM2's short-conv blocks have no kv
        // heads, so `lfm2.attention.head_count_kv` is [0, 0, 8, 0, ...] and the answer is 8.
        uint64_t seen = 0;
        bool any = false;
        size_t i = 0;
        while (i <= s.size()) {
            const size_t j = s.find(',', i);
            const std::string part = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
            if (!part.empty()) {
                uint64_t v = 0;
                try {
                    v = std::stoull(part);
                } catch (const std::logic_error&) {
                    fail("metadata " + key + " is not a number (" + s + ")");
                }
                if (v) {
                    if (any && v != seen)
                        fail("metadata " + key + " differs per layer (" + s + "); the kernels "
                             "run one value for the whole model");
                    seen = v;
                    any = true;
                }
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
        if (any) return seen;
        fail("metadata " + key + " is not a number (" + s + ")");
    }
}

std::vector<uint32_t> GgufFile::kv_u32_array(const std::string& key) const {
    const auto it = arrays_.find(key);
    if (it == arrays_.end()) fail("no array metadata key " + key + " in " + path_);
    const uint8_t* p = map_ + it->second;
    const uint32_t type = rd_u32(p);
    const uint64_t length = rd_u64(p);
    if (type != 4 && type != 5 && type != 7) fail("expected a 32-bit integer or bool array for " + key);
    const size_t width = type == 7 ? 1 : 4;
    if (length > static_cast<uint64_t>(map_ + map_size_ - p) / width) fail("truncated array " + key);
    std::vector<uint32_t> result(static_cast<size_t>(length));
    for (auto& value : result) {
        value = type == 7 ? (rd_u8(p) != 0) : rd_u32(p);
        if (type == 5 && value > INT32_MAX) fail("negative value in array " + key);
    }
    return result;
}

double GgufFile::kv_f64(const std::string& key) const {
    try {
        return std::stod(kv_str(key));
    } catch (const std::logic_error&) {
        fail("metadata " + key + " is not a number (" + kv_str(key) + ")");
    }
}

std::vector<std::string> GgufFile::kv_str_array(const std::string& key) const {
    // `meta_` deliberately drops big arrays (the tokenizer's vocab is megabytes of
    // text nothing else reads), so walk the header again to the key. Called once
    // per GGUF->checkpoint conversion, never on a hot path.
    const uint8_t* end = map_ + map_size_;
    if (map_size_ < 24) return {};
    const uint8_t* q = map_ + 4;
    (void)rd_u32(q);                 // version
    (void)rd_u64(q);                 // tensor count
    const uint64_t nkv = rd_u64(q);
    for (uint64_t i = 0; i < nkv; ++i) {
        const std::string k = rd_str(q, end);
        const uint32_t t = rd_u32(q);
        if (k != key) {
            std::string v;
            rd_value(t, q, end, v);
            continue;
        }
        if (t != 9) fail("metadata " + key + " is not an array");
        const uint32_t et = rd_u32(q);
        const uint64_t n = rd_u64(q);
        if (et != 8) fail("metadata " + key + " is not a string array");
        std::vector<std::string> out;
        out.reserve(static_cast<size_t>(n));
        for (uint64_t j = 0; j < n; ++j) out.push_back(rd_str(q, end));
        return out;
    }
    return {};
}

/// One row of a tensor, `dim` values wide, from a tensor whose fastest dim is `dim`.
/// The caller has already checked that the row exists: embed_row for the model's
/// [rows, cols] tensors, f32_all for any rank (the vision projector's patch embed is
/// [P, P, C, hidden], and llama.cpp stores the conv kernel with the patch width
/// fastest -- a row of it is a patch column, not a hidden row).
void GgufFile::dequant_row(const TensorInfo& t, size_t row, size_t dim, float* out) const {
    const uint8_t* base = map_ + data_base_ + t.offset;
    switch (t.type) {
        case Type::F32: {
            std::memcpy(out, base + row * dim * 4, dim * 4);
            break;
        }
        case Type::PQ2_0: {
            const uint8_t* p = base + row * (dim / 128) * 34;
            for (size_t b = 0; b < dim / 128; ++b, p += 34) {
                uint16_t h;
                std::memcpy(&h, p, 2);
                const float sc = fp16_to_f32(h);
                for (size_t i = 0; i < 128; ++i) {
                    uint32_t w;
                    std::memcpy(&w, p + 2 + 4 * (i / 16), 4);
                    out[b * 128 + i] = sc * static_cast<float>((w >> (2 * (i % 16))) & 3u) - sc;
                }
            }
            break;
        }
        case Type::BF16: {
            const uint8_t* p = base + row * dim * 2;
            for (size_t i = 0; i < dim; ++i) {
                uint16_t u;
                std::memcpy(&u, p + 2 * i, 2);
                out[i] = bf16_to_f32(u);
            }
            break;
        }
        case Type::F16: {
            const uint8_t* p = base + row * dim * 2;
            for (size_t i = 0; i < dim; ++i) {
                uint16_t u;
                std::memcpy(&u, p + 2 * i, 2);
                out[i] = fp16_to_f32(u);
            }
            break;
        }
        case Type::Q8_0: {
            // fp16 scale + 32 int8 values per block
            const uint8_t* p = base + row * (dim / 32) * 34;
            for (size_t b = 0; b < dim / 32; ++b, p += 34) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                const float d = fp16_to_f32(u);
                for (size_t j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<int8_t>(p[2 + j]);
            }
            break;
        }
        case Type::Q4_0: {
            // fp16 scale + 16 nibble bytes; GGML's values are d * (q - 8)
            const uint8_t* p = base + row * (dim / 32) * 18;
            for (size_t b = 0; b < dim / 32; ++b, p += 18) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                const float d = fp16_to_f32(u);
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j] = d * (static_cast<int>(p[2 + j] & 0xF) - 8);
                    out[b * 32 + 16 + j] = d * (static_cast<int>(p[2 + j] >> 4) - 8);
                }
            }
            break;
        }
        case Type::NVFP4: {
            // Four UE4M3 scales, followed by four groups of E2M1 nibbles.
            // Decode the block scales here. Expert projection scales belong to the model graph.
            static constexpr float codes[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6,
                                           0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
            static const auto scales = [] {
                std::array<float, 256> result{};
                for (unsigned code = 0; code < result.size(); ++code) {
                    if (code == 0x7f) continue; // Match GGML's reserved-code handling.
                    const int exp = (code >> 3) & 15, mantissa = code & 7;
                    result[code] = exp ? std::ldexp(1.0f + mantissa / 8.0f, exp - 7)
                                       : std::ldexp(static_cast<float>(mantissa), -9);
                }
                return result;
            }();
            const uint8_t* p = base + row * (dim / nvfp4_values) * nvfp4_bytes;
            constexpr size_t groups = nvfp4_values / nvfp4_group, half = nvfp4_group / 2;
            for (size_t i = 0; i < dim; i += nvfp4_values, p += nvfp4_bytes) {
                for (size_t group = 0; group < groups; ++group) {
                    const float scale = scales[p[group]];
                    const uint8_t* qs = p + groups + group * half;
                    float* dst = out + i + group * nvfp4_group;
                    for (size_t j = 0; j < half; ++j) {
                        dst[j] = scale * codes[qs[j] & 15];
                        dst[j + half] = scale * codes[qs[j] >> 4];
                    }
                }
            }
            break;
        }
        case Type::Q4_1: {
            // fp16 scale + fp16 min + 16 nibble bytes per block
            const uint8_t* p = base + row * (dim / 32) * 20;
            for (size_t b = 0; b < dim / 32; ++b, p += 20) {
                uint16_t ud, um;
                std::memcpy(&ud, p, 2);
                std::memcpy(&um, p + 2, 2);
                const float d = fp16_to_f32(ud), m = fp16_to_f32(um);
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j] = d * (p[4 + j] & 0xF) + m;
                    out[b * 32 + 16 + j] = d * (p[4 + j] >> 4) + m;
                }
            }
            break;
        }
        case Type::Q4_K: {
            // super-block of 256: fp16 d, fp16 dmin, 12 bytes of 6-bit scales
            // (8 scale/min pairs over 8 blocks of 32), then 128 bytes of nibbles
            const uint8_t* p = base + row * (dim / 256) * 144;
            for (size_t sb = 0; sb < dim / 256; ++sb, p += 144) {
                uint16_t ud, um;
                std::memcpy(&ud, p, 2);
                std::memcpy(&um, p + 2, 2);
                const float d = fp16_to_f32(ud), min = fp16_to_f32(um);
                const uint8_t* scales = p + 4;
                const uint8_t* qs = p + 16;
                int is = 0;
                uint8_t sc, m;
                float* y = out + sb * 256;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) y[j + l] = d1 * (qs[j / 2 + l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (qs[j / 2 + l] >> 4) - m2;
                    is += 2;
                }
            }
            break;
        }
        case Type::Q5_K: {
            // super-block of 256: fp16 d, fp16 dmin, 12 B of 6-bit scales (eight
            // scale/min pairs over eight blocks of 32), 32 B of the FIFTH bit (one
            // per value), then 128 B of 4-bit codes. The value is
            // d*scale*(nibble | fifth<<4) - dmin*min.
            const uint8_t* p = base + row * (dim / 256) * 176;
            for (size_t sb = 0; sb < dim / 256; ++sb, p += 176) {
                uint16_t ud, um;
                std::memcpy(&ud, p, 2);
                std::memcpy(&um, p + 2, 2);
                const float d = fp16_to_f32(ud), min = fp16_to_f32(um);
                const uint8_t* scales = p + 4;
                const uint8_t* qh = p + 16;                 // the fifth bit, one per value
                const uint8_t* qs = p + 48;                 // the 4-bit codes
                float* y = out + sb * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) {
                        const int v0 = j + l, v1 = j + 32 + l;
                        const uint8_t byte = qs[j / 2 + l];
                        const uint8_t n0 = byte & 0xF, n1 = byte >> 4;
                        // the fifth bit: byte (v % 32) holds the bits of the values
                        // v, v+32, v+64, ... -- bit (v / 32) of it
                        const uint8_t h0 = (qh[v0 % 32] >> (v0 / 32)) & 1;
                        const uint8_t h1 = (qh[v1 % 32] >> (v1 / 32)) & 1;
                        y[v0] = d1 * static_cast<float>(n0 | (h0 << 4)) - m1;
                        y[v1] = d2 * static_cast<float>(n1 | (h1 << 4)) - m2;
                    }
                    is += 2;
                }
            }
            break;
        }
        case Type::Q6_K: {
            // super-block of 256: 128 B lower nibbles, 64 B upper 2 bits,
            // 16 int8 scales (per 16 values), fp16 super-block scale
            const uint8_t* p = base + row * (dim / 256) * 210;
            for (size_t sb = 0; sb < dim / 256; ++sb, p += 210) {
                uint16_t u;
                std::memcpy(&u, p + 208, 2);
                const float d = fp16_to_f32(u);
                const uint8_t* ql = p;
                const uint8_t* qh = p + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
                float* y = out + sb * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[n + l + 0] = d * sc[is + 0] * q1;
                        y[n + l + 32] = d * sc[is + 2] * q2;
                        y[n + l + 64] = d * sc[is + 4] * q3;
                        y[n + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;   // 32 qh bytes per 128 values (4 values' high bits per byte)
                    sc += 8;
                }
            }
            break;
        }
        case Type::IQ4_NL: {
            // 4-bit "nibble lookup" (llama.cpp's iq4_nl): each code indexes the
            // sixteen-entry codebook, scaled by the block's fp16 d. 18 B per 32 values.
            const uint8_t* p = base + row * (dim / 32) * 18;
            for (size_t b = 0; b < dim / 32; ++b, p += 18) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                const float d = fp16_to_f32(u);
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j] = d * kIQ4NLValues[p[2 + j] & 0xF];
                    out[b * 32 + 16 + j] = d * kIQ4NLValues[p[2 + j] >> 4];
                }
            }
            break;
        }
        case Type::IQ4_XS: {
            // llama.cpp's iq4_xs: a super-block of 256 values in 136 B --
            //   fp16 d | 2 B of 2-bit scale highs | 4 B of 4-bit scale lows | 128 B of codes
            // Eight groups of 32 values, each with a signed 6-bit scale (the low nibble
            // | the high two bits << 4, minus 32) times d; the codes index the same
            // sixteen-entry codebook as iq4_nl.
            const uint8_t* p = base + row * (dim / 256) * 136;
            for (size_t sb = 0; sb < dim / 256; ++sb, p += 136) {
                uint16_t ud, sh;
                std::memcpy(&ud, p, 2);
                std::memcpy(&sh, p + 2, 2);
                const float d = fp16_to_f32(ud);
                const uint8_t* sl = p + 4;               // four bytes: eight scale lows
                const uint8_t* qs = p + 8;               // 128 bytes: 256 codes
                float* y = out + sb * 256;
                for (int g = 0; g < 8; ++g) {
                    const uint8_t lo = (g & 1) ? static_cast<uint8_t>(sl[g / 2] >> 4)
                                               : static_cast<uint8_t>(sl[g / 2] & 0xF);
                    const uint8_t hi = static_cast<uint8_t>((sh >> (2 * g)) & 0x3);
                    const float dl = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
                    const uint8_t* q = qs + g * 16;
                    float* yg = y + g * 32;
                    for (int j = 0; j < 16; ++j) {
                        yg[j] = dl * kIQ4NLValues[q[j] & 0xF];
                        yg[j + 16] = dl * kIQ4NLValues[q[j] >> 4];
                    }
                }
            }
            break;
        }
        default:
            fail(std::string("the embedding is ") + type_name(t.type) +
                 "; this reader dequantizes F32/F16/BF16/Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K/"
                 "IQ4_NL/IQ4_XS/NVFP4 rows "
                 "(convert the model with q4nx-build, or quantize the embedding to a supported type)");
    }

}

double GgufFile::kv_float(const std::string& key) const {
    auto it = num_.find(key);
    if (it == num_.end()) fail("no float metadata key " + key + " in " + path_);
    return it->second;
}

void GgufFile::set_fold(const std::string& tensor, float factor) {
    int e = 0;
    if (!(factor > 0.0f) || std::frexp(factor, &e) != 0.5f)
        fail("a fold of " + std::to_string(factor) + " into " + tensor + " is not a power of two, so it would not be exact");
    if (factor == 1.0f) folds_.erase(tensor);
    else folds_[tensor] = factor;
}

std::string GgufFile::stem(const std::string& name) const {
    std::string n = gguf_name(name, sandwich_);
    if (n.rfind("blk.", 0) == 0) {
        const auto dot = n.find('.', 4);
        if (dot != std::string::npos) n = n.substr(dot + 1);
    }
    return n;
}

float GgufFile::fold(const std::string& name) const {
    if (folds_.empty()) return 1.0f;
    auto it = folds_.find(stem(name));
    return it == folds_.end() ? 1.0f : it->second;
}

const std::vector<float>* GgufFile::col_signs(const std::string& name) const {
    if (col_signs_.empty()) return nullptr;
    auto it = col_signs_.find(stem(name));
    return it == col_signs_.end() ? nullptr : &it->second;
}

const std::vector<float>* GgufFile::row_signs(const std::string& name) const {
    if (row_signs_.empty()) return nullptr;
    auto it = row_signs_.find(stem(name));
    return it == row_signs_.end() ? nullptr : &it->second;
}

std::vector<int32_t> GgufFile::kv_i32_array(const std::string& key) const {
    const auto it = arrays_.find(key);
    if (it == arrays_.end()) fail("no array metadata key " + key + " in " + path_);
    const uint8_t* p = map_ + it->second;
    const uint32_t type = rd_u32(p);
    const uint64_t length = rd_u64(p);
    if (type != 1 && type != 4 && type != 5) fail("expected an int8 / int32 array for " + key);
    const size_t width = type == 1 ? 1 : 4;
    if (length > static_cast<uint64_t>(map_ + map_size_ - p) / width) fail("truncated array " + key);
    std::vector<int32_t> result(static_cast<size_t>(length));
    for (auto& value : result) value = type == 1 ? static_cast<int8_t>(rd_u8(p)) : static_cast<int32_t>(rd_u32(p));
    return result;
}

// The NPU kernels apply a plain H / sqrt(B) to every projection input and the 6144-wide signs
// themselves; the hidden-wide signs go into the norms' gains and alpha / beta's columns, the
// ffn-wide ones into ffn_up's rows, and the embedding is un-rotated (q4nx-build's prism.py rules).
bool GgufFile::prism_setup() {
    if (!kv_has("prism.hadamard.block_size")) return false;
    const size_t block = static_cast<size_t>(kv_u64("prism.hadamard.block_size"));
    if (block != 1024) fail("prism.hadamard.block_size " + std::to_string(block) + ": only 1024 is implemented");
    if (kv_has("prism.hadamard.sign_mode") && kv_str("prism.hadamard.sign_mode") != "explicit")
        fail("prism.hadamard.sign_mode must be explicit");
    const auto widths = kv_u32_array("prism.hadamard.sign_widths");
    const auto values = kv_i32_array("prism.hadamard.sign_values");
    const std::string a = kv_str("general.architecture");
    const size_t hidden = kv_u64(a + ".embedding_length"), ffn = kv_u64(a + ".feed_forward_length");
    std::map<size_t, std::vector<float>> signs;
    size_t off = 0;
    for (uint32_t w : widths) {
        if (off + w > values.size() || w % block) fail("prism.hadamard: bad sign vector of width " + std::to_string(w));
        std::vector<float> v(w);
        for (size_t i = 0; i < w; ++i) {
            const int32_t x = values[off + i];
            if (x != 1 && x != -1) fail("prism.hadamard: a sign is not +-1");
            v[i] = static_cast<float>(x);
        }
        signs[w] = std::move(v);
        off += w;
    }
    if (off != values.size() || !signs.count(hidden) || !signs.count(ffn) || signs.size() != 3)
        fail("prism.hadamard: expected sign vectors for the hidden, ffn and attention-output widths");
    for (const auto& [w, v] : signs)
        if (w != hidden && w != ffn) prism_og_ = v;
    for (const char* n : {"attn_norm.weight", "post_attention_norm.weight", "output_norm.weight",
                          "ssm_alpha.weight", "ssm_beta.weight"})
        col_signs_[n] = signs[hidden];
    row_signs_["ffn_up.weight"] = signs[ffn];
    prism_inverse_ = signs[hidden];
    prism_block_ = block;
    return true;
}

std::map<std::string, float> granite_folds(const GgufFile& g) {
    const std::string a = g.kv_str("general.architecture");
    const std::string scale = a + ".attention.scale";
    if (!g.kv_has(scale))
        fail("granite: the GGUF does not state the attention multiplier (" + scale + "), and it is not optional");
    const double hd = g.kv_has(a + ".attention.key_length")
                          ? static_cast<double>(g.kv_u64(a + ".attention.key_length"))
                          : static_cast<double>(g.kv_u64(a + ".embedding_length") / g.kv_u64(a + ".attention.head_count"));
    auto opt = [&](const std::string& k) { return g.kv_has(a + "." + k) ? g.kv_float(a + "." + k) : 1.0; };
    // attn.h scales by 1/sqrt(hd); the GGUF's multiplier replaces it, so q_proj carries the ratio.
    const double q = g.kv_float(scale) * std::sqrt(hd), res = opt("residual_scale");
    const std::map<std::string, double> want = {
        {"attn_q.weight", q},
        {"attn_output.weight", res},
        {"ffn_down.weight", res},
        {"token_embd.weight", opt("embedding_scale")},
        {"output.weight", 1.0 / opt("logit_scale")},
    };
    std::map<std::string, float> out;
    for (const auto& [t, f] : want) {
        int e = 0;
        if (!(f > 0.0) || std::frexp(f, &e) != 0.5)
            fail("granite: folding the GGUF's multipliers needs a power-of-two factor, and " + t + " would take " +
                 std::to_string(f) + "; convert the model with q4nx-build");
        if (f != 1.0) out[t] = static_cast<float>(f);
    }
    return out;
}

void GgufFile::embed_row(const std::string& name, size_t row, size_t dim, float* out) const {
    const TensorInfo& t = tensor(name);
    const uint64_t cols = t.dims[0];               // fastest dim: the hidden size
    if (cols < dim) {
        embed_row(name, row, static_cast<size_t>(cols), out);
        std::fill(out + cols, out + dim, 0.0f);
        return;
    }
    if (cols != dim) fail(name + " has " + std::to_string(cols) + " cols, the row wants " + std::to_string(dim));
    // A row index is a FLAT row of the tensor: for a 2-D [rows, cols] it is dims[1], but a
    // MoE expert tensor is 3-D ([in, n, experts]) and its rows are n * experts. Counting
    // only dims[1] refused every expert but the first (the packer reads them by flat row).
    const uint64_t nrows = cols ? t.nvalues() / cols : 0;
    if (row >= nrows) fail("row " + std::to_string(row) + " past " + name);
    dequant_row(t, row, dim, out);
    const float f = fold(name);
    if (f != 1.0f)
        for (size_t i = 0; i < dim; ++i) out[i] *= f;
    if (prism_block_) {
        if (t.type == Type::PQ2_0 && name == "token_embd.weight") {
            // e = s * H(row) / sqrt(B), blockwise
            const size_t B = prism_block_;
            const float norm = 1.0f / std::sqrt(static_cast<float>(B));
            for (size_t b0 = 0; b0 < dim; b0 += B) {
                float* y = out + b0;
                for (size_t h = 1; h < B; h *= 2)
                    for (size_t i = 0; i < B; i += 2 * h)
                        for (size_t j = i; j < i + h; ++j) {
                            const float u = y[j], v = y[j + h];
                            y[j] = u + v;
                            y[j + h] = u - v;
                        }
            }
            for (size_t i = 0; i < dim; ++i) out[i] *= norm * prism_inverse_[i];
        } else if (const auto* cs = col_signs(name); cs && cs->size() == dim) {
            for (size_t i = 0; i < dim; ++i) out[i] *= (*cs)[i];
        }
    }
}

std::vector<float> GgufFile::f32_all(const std::string& name) const {
    const TensorInfo& t = tensor(name);
    const size_t n = static_cast<size_t>(t.nvalues());
    std::vector<float> out(n);
    if (!n) return out;
    // The fastest dim is the row width; the rows are the product of the rest, whatever
    // the rank. A 4-D conv kernel therefore decodes as rows of P values -- which is what
    // its layout means -- not as the dims[1] rows a [rows, cols] accessor assumes.
    const size_t cols = static_cast<size_t>(t.dims.empty() ? n : t.dims[0]);
    if (!cols || n % cols)
        fail(name + ": " + std::to_string(n) + " values is not whole rows of " + std::to_string(cols));
    for (size_t r = 0; r < n / cols; ++r) dequant_row(t, r, cols, out.data() + r * cols);
    return out;
}

}  // namespace open_qwen36
