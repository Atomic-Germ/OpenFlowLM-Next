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
/// requant for Q8_0 / Q4_K / Q6_K (std_perm_gguf; Q8_0 also serves the q8
/// lm_head, MoE families). Anything else (other K-quants, IQ quants) is
/// refused at pack time with a pointer to q4nx-build. The embedding row is
/// dequantized per token on the host; Q4_K and Q6_K are supported there
/// (they are what most quants use for token_embd), mirroring llama.cpp's
/// dequant loops.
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
        I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30, MXFP4 = 39, NVFP4 = 40, PQ2_0 = 142,
    };

    struct TensorInfo {
        Type type = Type::F32;
        std::vector<uint64_t> dims;      // fastest first, as GGUF stores them
        uint64_t offset = 0;             // relative to the (aligned) data section
        uint64_t nvalues() const { uint64_t n = 1; for (uint64_t d : dims) n *= d; return n; }
        uint64_t nrows() const {
            uint64_t n = 1;
            for (size_t i = 1; i < dims.size(); ++i) n *= dims[i];
            return n;
        }
    };

    explicit GgufFile(const std::string& path);
    ~GgufFile() override;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool has(const std::string& name) const override;
    /// Raw bytes of a tensor (the GGUF's own block layout; a view into the mapping).
    const uint8_t* raw(const std::string& name, size_t* nbytes = nullptr) const override;
    /// One row as f32. The fastest dimension is the row width. Outer
    /// dimensions, including the expert dimension, form a flat row index.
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
    /// A GGUF array of nonnegative 32-bit integers or booleans, decoded on demand.
    std::vector<uint32_t> kv_u32_array(const std::string& key) const;
    double kv_f64(const std::string& key) const;
    /// A float metadata value exactly as stored (kv_f64 parses a six-decimal string).
    double kv_float(const std::string& key) const;

    /// OPEN-GGUF-GRANITE-FOLD: scale a tensor's values by `factor` wherever they are read (embed_row,
    /// std_perm_gguf's scales). `tensor` is a GGUF name, without "blk.N." for a per-layer one.
    /// Only a power of two is accepted, so the fold is exact.
    void set_fold(const std::string& tensor, float factor);
    // PrismML's rotated ternary GGUF (OPEN-CONVERT-PRISM-TERNARY): folds its explicit signs at read time.
    bool prism_setup();
    bool prism() const { return prism_block_ != 0; }
    const std::vector<float>* col_signs(const std::string& name) const;
    const std::vector<float>* row_signs(const std::string& name) const;
    const std::vector<float>& prism_og_signs() const { return prism_og_; }
    size_t prism_block() const { return prism_block_; }
    std::vector<int32_t> kv_i32_array(const std::string& key) const;
    float fold(const std::string& name) const;
    bool rope_interleaved = false;
    /// A metadata STRING array in file order. `meta_` keeps only small arrays,
    /// so a big one (the tokenizer's vocab) is re-read from the mapping here.
    /// Empty when the key is absent; throws when it is not a string array.
    std::vector<std::string> kv_str_array(const std::string& key) const;

    static const char* type_name(Type t);

private:
    std::string path_;
    const uint8_t* map_ = nullptr;
    size_t map_size_ = 0;
    size_t data_base_ = 0;
    std::map<std::string, TensorInfo> tensors_;
    bool sandwich_ = false;
    bool post_norm_ = false;
    mutable std::map<std::string, TensorMeta> meta_cache_;  // row-major shapes, built on demand
    std::map<std::string, std::string> meta_;       // everything as strings (the derivation's view)
    std::map<std::string, double> num_;             // float keys, exact
    std::map<std::string, size_t> arrays_;           // file offsets of typed array values
    std::map<std::string, float> folds_;
    std::map<std::string, std::vector<float>> col_signs_, row_signs_;   // by stem, as folds_
    std::vector<float> prism_inverse_;                                  // the embedding's un-rotation signs
    std::vector<float> prism_og_;
    size_t prism_block_ = 0;
    std::string stem(const std::string& name) const;
    /// One row of `dim` values starting at `row`, in the tensor's own block layout.
    /// No bounds check: callers (embed_row, f32_all) decide what a row is.
    void dequant_row(const TensorInfo& t, size_t row, size_t dim, float* out) const;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

/// OPEN-GGUF-GRANITE-FOLD: Granite's four multipliers from an unfolded GGUF as set_fold's
/// per-tensor factors (only those unequal to 1). Throws when the attention multiplier is absent
/// or a factor is not a power of two. recipes/spec.py `granite_gguf_folds` is the same rule.
std::map<std::string, float> granite_folds(const GgufFile& g);

}  // namespace open_qwen36
