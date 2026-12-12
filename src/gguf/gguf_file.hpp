/// \file gguf_file.hpp
/// \brief Open reader for GGUF weight files (the GGUF-direct path).
///
/// A GGUF (v2/v3) is a header of typed key-value metadata, then one tensor
/// info per tensor (name, dims, type, offset), then the data, block-quantized
/// in llama.cpp's own layouts. Unlike the `.q4nx` container's pool chunks, the
/// blocks are NOT what the NPU kernels stream: the packers (pools.cpp
/// `std_perm_gguf`) permute the codes into the chunk's interleaved order and
/// widen the fp16 block scales EXACTLY to f32 (fp16 -> f32 is lossless; see
/// open_kernels/gguf_pool.py), so the pool never requantizes or narrows.
///
/// Matmul tensors the pack ops accept: Q4_0 / Q4_1 exact, plus a host
/// requant for Q5_0 / Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_NL / IQ4_XS
/// (std_perm_gguf; Q8_0 also serves the q8 lm_head, MoE families). Anything
/// else is refused at pack time with a pointer to q4nx-build. The embedding
/// row is dequantized per token on the host, mirroring llama.cpp's loops.
///
/// A split GGUF set is one logical file: the installed first shard is
/// `model.gguf`, with siblings `model.gguf-00002-of-00004` etc. All shards are
/// mapped and their tensor tables merged; each tensor remembers which shard
/// holds its bytes. The original `Name-00002-of-00004.gguf` spelling is also
/// accepted when a shard path is opened directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "open_qwen36/weight_file.hpp"

namespace open_qwen36 {

class GgufFile final : public WeightFile {
public:
    enum class Type : uint32_t {
        F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
        Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
        IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20,
        IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26,
        I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
        // llama.cpp b11556+ adds the integer/ternary block quants. Bonsai's
        // Q2_0 files use GGML_TYPE_Q2_0 (42): 64 values per block, one fp16
        // scale, 2-bit codes {-1,0,+1,+2} * d. Prism's fork-only PQ2_0/PTQ1_0
        // (types 142/143) are NOT here -- they need the fork's decode law.
        Q1_0 = 41, Q2_0 = 42,
        // MXFP4 (39): GPT-OSS's experts first, but not only there -- one e8m0
        // exponent byte + 16 nibble bytes per 32 values. The gx pack ops read it
        // as raw nibbles (pools.cpp); dequant_row decodes it exactly like every
        // other block quant, so any family's MXFP4 tensors requantize through
        // the generic pool path (an MXFP4_MOE file of a dense model may not
        // even contain any -- packing follows the file's actual types).
        MXFP4 = 39,
    };

    struct TensorInfo {
        Type type = Type::F32;
        std::vector<uint64_t> dims;      // fastest first, as GGUF stores them
        uint64_t offset = 0;             // relative to the shard's aligned data section
        uint32_t shard = 0;              // which mapped shard holds the bytes
        uint64_t nvalues() const { uint64_t n = 1; for (uint64_t d : dims) n *= d; return n; }
    };

    explicit GgufFile(const std::string& path);
    ~GgufFile() override;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool has(const std::string& name) const override;
    /// Raw bytes of a tensor (the GGUF's own block layout; a view into the mapping).
    const uint8_t* raw(const std::string& name, size_t* nbytes = nullptr) const override;
    /// One embedding row as f32, dequantized from whatever type stores it.
    void embed_row(const std::string& name, size_t row, size_t dim, float* out) const override;
    /// The whole tensor decoded to f32, ANY RANK (f32/f16/bf16 exact, quantized via row
    /// dequant). The width of a row is the fastest dim; f32()'s [rows, cols] assumption
    /// (rows = dims[1]) is wrong for a 4-D tensor -- the vision projector's patch embed
    /// is [P, P, C, hidden] and decodes as rows of P values.
    std::vector<float> f32_all(const std::string& name) const;
    /// The whole tensor decoded to f32 (f32/f16/bf16 exact, quantized via row dequant).
    std::vector<float> bf16(const std::string& name) const override;
    std::vector<float> f32(const std::string& name) const override;
    /// The tensor's row-major [rows, cols] shape (GGUF stores it fastest-first).
    const TensorMeta& meta(const std::string& name) const override;
    /// The file's tensor names (llama.cpp's conventions).
    std::vector<std::string> tensor_names() const;
    /// One row of a [rows, dim] tensor as f32 (alias of embed_row).
    void bf16_row(const std::string& name, size_t row, size_t dim, float* out) const override {
        embed_row(name, row, dim, out);
    }
    /// Release the mapping's resident pages (madvise DONTNEED) after the pools are packed.
    void drop_pages() override;

    const TensorInfo& tensor(const std::string& name) const;
    /// The final norm's tensor name, resolved by SHAPE: a top-level 1-D tensor of `hidden`
    /// values that is not the embedding table (llama.cpp names it output_norm.weight for
    /// Qwen/Llama/Gemma and token_embd_norm.weight for LFM2). Empty when ambiguous.
    std::string final_norm_name() const;
    /// HF-style name -> GGUF name (the manifest speaks the q4nx/HF convention;
    /// a GGUF speaks llama.cpp's blk.N.attn_q one). Unknown names pass through.
    /// `sandwich`: the GGUF has Gemma's post_ffw_norm, which changes one norm's meaning.
    static std::string gguf_name(const std::string& name, bool sandwich = false,
                                  bool post_norm = false);
    /// GGUF metadata: string / u64 accessors (the config derivation's source).
    bool kv_has(const std::string& key) const { return meta_.count(key) != 0; }
    std::string kv_str(const std::string& key) const;
    uint64_t kv_u64(const std::string& key) const;
    double kv_f64(const std::string& key) const;
    /// A metadata STRING array in file order. `meta_` keeps only small arrays,
    /// so a big one (the tokenizer's vocab) is re-read from the mapping here.
    /// Empty when the key is absent; throws when it is not a string array.
    std::vector<std::string> kv_str_array(const std::string& key) const;

    static const char* type_name(Type t);

private:
    /// One mapped shard of a (possibly split) GGUF. Shard 0 carries the metadata
    /// view; a single-file model has exactly one shard.
    struct Shard {
        std::string path;
        const uint8_t* map = nullptr;
        size_t size = 0;
        size_t data_base = 0;
#ifdef _WIN32
        void* file = nullptr;
        void* mapping = nullptr;
#else
        int fd = -1;
#endif
    };
    std::string path_;
    std::vector<Shard> shards_;
    std::map<std::string, TensorInfo> tensors_;
    bool sandwich_ = false;
    bool post_norm_ = false;
    mutable std::map<std::string, TensorMeta> meta_cache_;  // row-major shapes, built on demand
    std::map<std::string, std::string> meta_;       // everything as strings (the derivation's view)
    /// One row of `dim` values starting at `row`, in the tensor's own block layout.
    /// No bounds check: callers (embed_row, f32_all) decide what a row is.
    void dequant_row(const TensorInfo& t, size_t row, size_t dim, float* out) const;
    static void map_shard(const std::string& path, Shard& s);
    static void unmap_shard(Shard& s);
    static void drop_shard_pages(Shard& s);
};

}  // namespace open_qwen36
