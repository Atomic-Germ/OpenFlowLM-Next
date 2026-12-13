/// \file vit.hpp
/// \brief The host-CPU vision towers (issue #16 item 3, phase A).
///
/// Two families share this file, because two thirds of it is family-independent (the
/// un-tiling, the linear, the patch order, the rotary tables, the merger's shape):
///
///   Qwen3VL  -- `vision_weight.q4nx`: patch embed + interpolated positions, LayerNorm
///               blocks, 2-D RoPE attention over the whole image, GELU-tanh MLP, 2x2
///               merger. Reference: open_kernels/model/replica_vit.py.
///   Qwen25VL -- `vision_weights.q4nx`: no position table, RMSNorm, SwiGLU, split q/k/v/o,
///               and attention inside square windows in all but the blocks named by
///               `fullatt_block_indexes`. The tower permutes its merge units so windows
///               are contiguous, runs the whole stack in that order and restores the row
///               order after the merger; the rotary table is permuted with the tokens.
///               Reference: open_kernels/model/replica_vit_qwen25.py.
///
/// Either way the container is bf16 with every linear pre-tiled for the closed engine's
/// vision_mm kernel as [n/64][k/256][64][256], zero-padded, which `untile` undoes. The
/// output rows replace the image tokens in the LM's prompt. vit_test.cpp checks each port
/// against its reference's fixture; the NPU version (phase B) reuses the prefill GEMM.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace open_qwen36::vision {

enum class VitFamily { Qwen3VL, Qwen25VL, Gemma4UV };

struct VitConfig {
    VitFamily family = VitFamily::Qwen3VL;
    int depth = 27, hidden = 1152, heads = 16, head_dim = 72, inter = 4304, out = 2048;
    int patch = 16, temporal = 2, merge = 2, npos = 2304, channels = 3;
    float eps = 1e-6f;
    float audio_eps = 1e-6f;          // Gemma4UV audio tower's RMSNorm eps (clip.audio.*)
    int window = 0;             // window edge in pixels, Qwen2.5-VL only
    std::vector<int> fullatt;   // blocks that attend over the whole image, Qwen2.5-VL only
    /// Qwen3-VL only: the blocks whose hidden state feeds an extra merger, whose output is
    /// added onto the decoder's residual after the matching decoder layer. Empty means the
    /// plain tower. The container ships no vision_config at all, so these come from the
    /// model's published config -- see VitConfig::qwen3vl_from_tensors.
    std::vector<int> deepstack;
    /// From the model's config.json `vision_config`: OFLM's per-family prefixes
    /// (QWEN3_6_MOE_*, QWEN3_5_*) or the plain transformers keys.
    static VitConfig from_model_dir(const std::string& model_dir);
    /// The same reading, from config.json's text - the half that needs no container.
    static VitConfig from_config_text(const std::string& config_json);
    /// Qwen2.5-VL's windowed tower. Kept separate from from_config_text, which refuses a
    /// windowed vision_config because the tower it configures cannot run one.
    static VitConfig qwen25_from_model_dir(const std::string& model_dir);
    /// The same tower, read from a llama.cpp `mmproj` GGUF instead of a container.
    ///
    /// A `mmproj-*.gguf` is what a GGUF model ships INSTEAD of `vision_weight.q4nx`, and
    /// it is the better description of the tower: `clip.vision.*` names every number the
    /// container made oflm-add write into a side `vision.json` (block count, embedding
    /// width, heads, FFN, patch/merge size, the deepstack indexes, the norm epsilon), and
    /// the tensors are plain rather than pre-tiled for the closed engine's vision_mm.
    /// Everything is cross-checked against the tensor shapes, so a file that does not
    /// describe the tower this reader runs is refused rather than believed.
    ///
    /// Both towers this reader runs have one: `qwen3vl_merger` and `qwen2.5vl_merger`.
    /// The second keeps its window's edge out of the projector entirely, so it is read
    /// from config.json beside it (see `qwen25_from_gguf` in vit.cpp).
    static VitConfig from_gguf(const std::string& mmproj_path);
    static VitConfig qwen25_from_config_text(const std::string& config_json);
    /// Whichever of the two the container asks for, by config.json's model_type. The
    /// engine calls this; the two readers above stay narrow so each keeps refusing the
    /// tower it cannot run (OPEN-VISION-VIT-CONFIG).
    static VitConfig for_model_dir(const std::string& model_dir);
    /// Qwen3-VL-4B-Instruct-NPU2 carries NO vision_config. Everything but two numbers is
    /// determined by the weight file's own tensor shapes; `heads` and `deepstack` are not,
    /// at any tiling, so they are arguments rather than guesses. Every derived number is
    /// checked against the shapes, so a wrong argument is refused rather than believed.
    static VitConfig qwen3vl_from_tensors(const std::string& vision_q4nx_path, int heads,
                                          const std::vector<int>& deepstack);
    int patch_dim() const { return channels * temporal * patch * patch; }
    /// A window's edge in merge units: 112 px / 2 patches per unit / 14 px per patch = 4.
    int window_side() const { return window / merge / patch; }
};

/// Which merge unit goes where so that each window is contiguous, and where the attention
/// segments start (in patches - a merge unit is merge^2 patches and they share a window).
/// The padding is `side - n % side`, which is a whole empty window when n already divides;
/// those windows produce no tokens and no segment. Mirrors replica_vit_qwen25.window_index.
void window_index(const VitConfig& cfg, int grid_h, int grid_w, std::vector<int>& index, std::vector<int>& cu);

/// y = x . W^T + b, W kept as bf16 [out, in] (un-tiled), b as f32.
struct Linear {
    std::vector<uint16_t> w;
    std::vector<float> b;
    int out = 0, in = 0;
};

struct VitBlock {
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;   // the *_b stay empty under RMSNorm
    Linear qkv, proj, fc1, fc2;                      // Qwen3-VL
    Linear q, k, v, gate, up, down;                  // Qwen2.5-VL; proj is its o_proj
};

/// The tower's own merger, and the deepstack ones. The only structural difference is
/// where the norm sits: the tower's normalises each patch across `hidden` and then
/// reshapes into merge groups; a deepstack merger reshapes first and normalises across
/// the whole `hidden * merge^2` row. The two norms are therefore different WIDTHS, which
/// is what stops the wrong one being used silently.
struct Merger {
    std::vector<float> ln_w, ln_b;
    Linear fc1, fc2;
};

struct VitWeights {
    Linear patch;                       // [hidden, C*T*P*P]
    std::vector<float> pos;             // [npos, hidden]; empty on Qwen2.5-VL
    std::vector<VitBlock> blocks;
    std::vector<float> merger_ln_w, merger_ln_b;
    Linear merger_fc1, merger_fc2;      // [4 hidden, 4 hidden], [out, 4 hidden]
    std::vector<Merger> deepstack;      // one per cfg.deepstack index, Qwen3-VL only
    // Gemma4UV only (no blocks, no merger): the unified embedder's three LayerNorms,
    // its two learned position tables (x and y, [npos, hidden] each) and the input
    // projection to the LM width. audio_proj is the audio twin's projection ([out,
    // 640] mel features), loaded when the mmproj carries one.
    std::vector<float> pn1_w, pn1_b, pn2_w, pn2_b, pn3_w, pn3_b;
    std::vector<float> pos_x, pos_y;
    Linear mm_proj;
    Linear audio_proj;
};

/// The tower's weight file in a model directory, as a NAME relative to it.
///
/// The container names its projector in `config.json` (`vision_model_weight`, default
/// `vision_weight.q4nx`). A GGUF install has no container -- the projector arrives as
/// llama.cpp's `mmproj*.gguf` beside the language model -- so when the named file is
/// absent, the projector is the mmproj. Both readers take one path, so the engine asks
/// here instead of guessing.
std::string vision_weights_path(const std::string& model_dir);

/// Read and un-tile the container, per cfg.family. ~0.85 GB resident as bf16 for the 35B,
/// ~1.3 GB for Qwen2.5-VL-3B. A `.gguf` path is the same tower from a mmproj.
VitWeights load_vit(const std::string& vision_q4nx_path, const VitConfig& cfg);

/// pixels: [grid_h * grid_w, patch_dim] f32 in the processor's patch order (merge-block
/// major, as modeling_*_image.cpp's reorder_patches emits). Returns
/// [grid_h * grid_w / merge^2, out] row-major, in that same order - the windowed tower's
/// permutation is undone before it returns.
std::vector<float> vit_forward(const VitConfig& cfg, const VitWeights& w, const float* pixels, int grid_h, int grid_w);

/// Gemma4UV: the unified vision embedder (llama.cpp's gemma4uv graph) -- there is no
/// transformer tower. Per 48x48 patch: LayerNorm over the flattened patch, the patch
/// embed linear, LayerNorm, + the learned (x, y) position rows, LayerNorm, a weightless
/// RMSNorm, then the input projection to the LM hidden width. `pixels` is f32
/// [count, patch_dim] in the app's merged-patch layout (modeling_gemma4_12b_image),
/// `positions` the [count][2] (x, y) patch-grid coordinates from the same payload.
/// Returns [count, out].
std::vector<float> gemma4uv_forward(const VitConfig& cfg, const VitWeights& w, const float* pixels,
                                    const int* positions, int count);

/// Gemma4UA: the audio twin -- per 640-wide frame row, a weightless RMSNorm then the
/// input projection to the LM width (llama.cpp's gemma4ua graph). `frames` is f32
/// [count, audio_proj.in]. Returns [count, out].
std::vector<float> gemma4ua_forward(const VitConfig& cfg, const VitWeights& w, const float* frames, int count);

/// The same forward, also returning the deepstack features when cfg.deepstack is set.
/// `deepstack_out` receives one [grid_h * grid_w / merge^2, out] block per index, in the
/// order cfg.deepstack lists them. With no indexes this is exactly vit_forward.
std::vector<float> vit_forward_deepstack(const VitConfig& cfg, const VitWeights& w, const float* pixels,
                                         int grid_h, int grid_w,
                                         std::vector<std::vector<float>>* deepstack_out);

}  // namespace open_qwen36::vision
