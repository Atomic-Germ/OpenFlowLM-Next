/// \file manifest.hpp
/// \brief manifest.json: everything the open engine knows about a kernel set.
///
/// Written by open_kernels/export_qwen36_kernels.py from the family recipe
/// (open_kernels/recipes/manifest.py) beside the xclbins. The engine derives
/// every layout constant, context, kernel, per-layer program and packing law
/// from it -- there is no HID, no POOL_*, no "lx0" in the C++ -- and refuses
/// a model whose config.json disagrees with the manifest's `hf_config_check`.
///
/// Traces: OPEN-MANIFEST (specs/open-engine/spec.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "stream_patch.hpp"

namespace open_qwen36 {

/// One packing-plan op: which tensor lands at which byte offset in which
/// chunk order (open_kernels/recipes/pack.py is the same interpreter in NumPy).
struct PackOp {
    std::string op;                          ///< std_perm | std_perm_gguf | std_fuse | q8_perm | expert_stripes | expert_down | put | conv_transpose | lmhead_q8 | transpose | transpose_banked | gx_q8 | gx_ug | gx_down | gx_ug_mx4 | gx_down_mx4 | gx_lmhead | gp_bfp16 | gp_mx4
    std::string tensor, up, gate;            ///< tensor names; "{l}" stands for the layer index
    /// gx_q8 / gx_ug (GPT-OSS, OPEN-FAMILY-GPTOSS): the per-row f32 bias that rides in each
    /// k-tile-0 half-tile's pad (gemv_q8.h GEMV_Q8_PAD_BIAS); "" = none
    std::string bias, up_bias, gate_bias;
    uint64_t dst = 0;
    uint64_t cap = 0;                        ///< put: the slot's capacity
    uint64_t nch = 0, in_dim = 0, chunk0 = 0;                          ///< std_perm / q8_perm; in_dim also:
                                                                       ///< lmhead_q8, the hidden width
                                                                       ///< (q8_perm: nch counts POOL half-tiles,
                                                                       ///<  chunk0 counts SOURCE file chunks)
    uint64_t src_dim = 0, rg = 0;            ///< std_fuse: the CONTAINER's own K (the pool's is
                                             ///< in_dim, and may be padded above it), and the
                                             ///< supertile height of the file raster
    uint64_t experts = 0, stripes = 0, stripe_bytes = 0, expert_bytes = 0;   ///< expert_stripes / expert_down
    uint64_t taps = 0, groups = 0, width = 0;                           ///< conv_transpose
    uint64_t chunk_bytes = 0;                                           ///< lmhead_q8 (the SOURCE chunk)
    uint64_t rows = 0, cols = 0, elem = 0;                              ///< transpose
    uint64_t qgate_rows = 0;                                            ///< std_perm_gguf: rows per
                                                                        ///< head-half of a FUSED q|gate
                                                                        ///< tensor (0 = not fused). The
                                                                        ///< GGUF orders it per head
                                                                        ///< [q_h|gate_h|...], the pool
                                                                        ///< [all q|all gate]
    bool qgate_gate = false;                                            ///< ... and which half this op takes
    std::string split;                                                  ///< std_perm of a q8 source: "hi" |
                                                                        ///< "lo", one half of its exact q4_1
                                                                        ///< split ("" = the whole tensor)
    std::string via;                                                    ///< bf16_gemm: "q4_1" reads a q8 source as the q4 ops do
    double fold = 1.0;                                                  ///< std_perm_gguf: multiply the
                                                                        ///< dequantized values before
                                                                        ///< requantizing (Granite's
                                                                        ///< attention_multiplier, which a
                                                                        ///< container bakes in and a raw
                                                                        ///< GGUF has not folded)
    uint64_t row0 = 0, n_total = 0;                                     ///< bfp16_gemm: this tensor's first row in the stacked
                                                                        ///< weight, and the weight's padded row count
    std::string glu;                                                    ///< bfp16_gemm: "gate" | "up" half of OPEN-PREFILL-BFP16-FFN's gate|up
    uint64_t ksplit = 1;                                                ///< bfp16_gemm: 3 packs K three times as [hi | hi | lo]
                                                                        ///< (OPEN-PREFILL-BFP16-QKV)
    std::string div_running;                                            ///< put: divide the values by the product,
                                                                        ///< over the layers BEFORE this one, of this
                                                                        ///< one-value tensor ("{j}" = that layer) --
                                                                        ///< Gemma 4's layer_output_scale, folded:
                                                                        ///< the residual is carried divided by the
                                                                        ///< running product (see recipes/gemma4.py);
                                                                        ///< direction-exact under RMSNorm, not what
                                                                        ///< llama.cpp computes (it multiplies instead)
    uint64_t period = 0, take = 0, offset = 0, kheads = 0, vperk = 0, vdim = 0, v0 = 0, vaxis = 0;
    uint64_t planes = 0;                                                ///< q35_t2ab: ternary planes a lane
    uint64_t dst_rows = 0;                                              ///< transpose: pad the
                                                                        ///< destination row to this
                                                                        ///< many values, tail zeroed
                                                                        ///< (0 = rows, no padding)
};

/// One verb of a layer type's (or the tail's) program.
struct Step {
    std::string op;                          ///< run | moeroute2 | gptoss_route | shared_q8
    std::string kernel;
    /// gptoss_route (GPT-OSS): the router on the host between the attention and MoE dispatches.
    /// It reads xm (bf16 [hidden_real] at act a_xm), takes the top experts of `router` (F32
    /// [experts][hidden_real]) + `router_bias`, softmaxes the chosen logits, writes the weights
    /// (f32[8] at a_w) and their weighted `down_bias` rows (f32 at a_bsum), and points `kernel`'s
    /// routed fills (moeroute2's table) at the chosen experts.
    uint64_t a_xm = 0, a_w = 0, a_bsum = 0, hidden_real = 0;
    std::string router, router_bias, down_bias;
    /// shared_q8 (OPEN-SHARED-HOST-Q8): xm bf16 at a_xm, res f32 at a_res; tensor names carry {l}
    uint64_t a_res = 0;
    std::string up, gate, down, gate_inp;
    std::vector<std::string> args;           ///< run: buffer names (per-layer: pool consts act state; else globals)
    uint64_t act_off = 0;                    ///< moeroute2: the router record's offset in `act`
    std::vector<uint64_t> act_offs;          ///< moeroute2 of a verify pass: each row's router record, row order
    std::string fmt;                         ///< run, dense block route: "" = the q4_1 GEMMs, "bfp16" = gemm_bfp16
                                             ///< (x packed bfp16, y c-tiled with `n_pad` rows; OPEN-PREFILL-BFP16)
    uint64_t n_pad = 0;                      ///< fmt bfp16: the weight's rows padded to a whole number of tile groups
    std::string epi;                         ///< fmt bfp16: "glu" = y is the H operand, silu(gate) * up as the next step's A
    std::string a_from;                      ///< fmt bfp16: "h" = x is the previous glu step's y, already on the device;
                                             ///< "split3" = x packs as [hi | lo | hi] against a ksplit 3 weight
    bool split = false;                      ///< run, block route: the weight is a q8 projection's exact q4_1
                                             ///< split, [hi | lo]; the GEMM runs twice the rows and the halves add
};

/// The block prefill route (OPEN-PREFILL-BATCH): T tokens through a layer's
/// projections as whole-array bf16 GEMM dispatches (q4_1 dequantised on-core,
/// open_kernels/designs/gemm_q4_prefill), with the stages between them on the
/// host. Special-purpose per layer-type KIND, not a generalized interpreter:
///
///   dense  (0167/#32, Granite): 5 steps in FIXED order -- qkv3, o_proj,
///          gate_proj, up_proj, down_proj -- with T single-token attention
///          dispatches ("dxB", attnpos-patched, through a GLOBAL T-wide "gact")
///          between the first two, and RMSNorm / residual / SwiGLU on the host.
///   linear (the 35B's DeltaNet layers): 2 steps -- qkv|z fused, out_proj --
///          with the conv + gated delta rule + gated norm on the host between
///          them, then the norm and router on the host and the MoE block one
///          token at a time on the sequential kernel (lx1).
///   full   (the 35B's attention layers): 2 steps -- q|k|v|gate fused, o_proj --
///          with the q/k norms, RoPE, attention over the KV rows and the gate
///          on the host, then the same MoE tail on ax1.
///
/// Each step is a plain "run" of a GEMM kernel against three buffers: a
/// per-layer weight buffer (named in `weights`, built once at load_weights()
/// out of a contiguous run of the layer type's pack ops -- see core.cpp),
/// a global x (bf16, tiled) and a global y (f32), both sized by the
/// manifest's `globals` like every other global.
struct GemmWeight {
    std::string from;             ///< "pool" | "consts": which packed plan the ops index; "pack": its own
    std::vector<size_t> ops;      ///< indices into LayerType::pool / consts, in order, byte-contiguous
    std::vector<PackOp> pack;     ///< from "pack": std_perm ops that pack this buffer alone -- the hi and
                                  ///< lo halves of a projection the sequential kernel streams at q8
};

/// The token-batched expert kernel (OPEN-MOE-BATCH, open_kernels/designs/moe_batch):
/// one dispatch streams every slot's expert once for up to `nt` of its tokens.
/// `kernels` maps a slot count to its instruction stream (one xclbin for all); the
/// driver takes the shortest stream that holds the experts still owed tokens,
/// patches the slots' expert offsets (moebatch) and runs it against pool, x, h, y.
struct MoeBatch {
    std::map<size_t, std::string> kernels;   ///< slots -> kernel name
    std::vector<std::string> args;           ///< pool, then the x / h / y globals
    size_t nt = 0;                           ///< token slots per expert visit
    bool present() const { return !kernels.empty(); }
};

/// Block attention as two bf16 GEMMs per kv head (OPEN-PREFILL-ATTN, open_kernels/designs/attn_block):
/// scores Q K^T then P V, the row softmax on the host between them. One stream per 256 rows of
/// window up to l_max on one xclbin; the host chunks a longer window and merges the softmax.
struct AttnBlock {
    std::map<size_t, std::string> kernels_s, kernels_pv;   ///< window rows -> the stream for that width
    /// qsplit's scores of Q's hi and lo halves stacked as one product of 2 m rows (optional): one
    /// dispatch where kernels_s takes two, each row the same dot product
    std::map<size_t, std::string> kernels_shl;
    std::vector<std::string> args;                         ///< the a / b / c globals
    size_t m = 0, hd = 0, l_max = 0;                       ///< rows per product (heads per kv head x T), head dim
    /// A dense layer's host half before the products: "qknorm_rope" (q/k RMSNorm, then the
    /// half-split rotation; no bias, no gate), "rope" (the rotation alone) or "qkvnorm_rope"
    /// (Gemma 4: q/k RMSNorm with the consts' weights, a weightless V norm, then the fields
    /// below). Empty on a full-attention layer, whose is fixed.
    std::string prep;
    // qkvnorm_rope's own geometry, per layer type (each has its own rotation and window)
    double scale = 0;                 ///< the score scale; 0 = 1 / sqrt(hd)
    size_t window = 0;                ///< a sliding window's rows; 0 = every cached row
    size_t rot = 0, rope_pair = 0;    ///< rotated dims and the pair distance (0 = rot / 2)
    std::vector<double> inv_freq;     ///< rot / 2 frequencies (empty = the layout's)
    bool qsplit = false;              ///< Q as a bf16 hi / lo pair, as the decode kernel takes it
    int64_t cd_qnorm = -1, cd_knorm = -1;   ///< the q / k norms' bf16 [hd] in the consts
    bool present() const { return !kernels_s.empty(); }
};

/// A dense layer's block attention as one causal flash-attention dispatch a 256-token block (OPEN-PREFILL-ATTN-FA,
/// open_kernels/designs/attn_fa): scores, mask, softmax and both products on the array. One stream per window tier up
/// to l_max on one xclbin; tiers are multiples of 256 and need not be every one. Its buffers are the engine's: the
/// block's Q (per head the record with p0, Q hi, Q lo, q_head bf16 a head), the layer's KV cache (`state`) and the
/// block's fp32 [t, qw] output.
struct AttnFa {
    std::map<size_t, std::string> kernels;   ///< window rows -> the stream for that width
    size_t hd = 0, l_max = 0, q_head = 0;
    bool qsplit = true;                      ///< Q as a bf16 hi / lo pair
    /// OPEN-PREFILL-GLUE-PREP: one more stream of the same context that rotates the bfp16 qkv GEMM's c-tiled output,
    /// packs Q and writes the cache rows. With it every stream takes a fourth buffer, the block's cos / sin table.
    std::string prep_kernel;
    size_t prep_npad = 0;                    ///< the qkv GEMM's padded width the prep stream was built for
    bool present() const { return !kernels.empty(); }
    bool has_prep() const { return !prep_kernel.empty(); }
    /// The narrowest stream that covers `rows` window rows, or null when none does.
    const std::string* tier(size_t rows) const {
        auto it = kernels.lower_bound(rows);
        return it == kernels.end() ? nullptr : &it->second;
    }
};

/// A block's attention as ONE dispatch of open_kernels/designs/fa_wide (OPEN-PREFILL-ATTN-WIDE): head dim 256 or 512, the
/// block's Q bf16 token-major in `q`, K / V in place from the layer's (or its source layer's) cache rows, bf16 [T, qw] out
/// in `o`; the stream (patch `fawpos`) takes the block's cache position and the layer's sliding window per dispatch.
struct AttnWide {
    std::string kernel, q, o;
    size_t hd = 0, window = 0;
    bool present() const { return !kernel.empty(); }
};

struct GemmBlockProgram {
    uint64_t t = 0;               ///< 0 = no route for this layer type
    std::string gemm = "q4";
    std::string kind;             ///< dense | linear | full
    std::vector<Step> program;
    std::map<std::string, GemmWeight> weights;
    double eps = 0;               ///< RMSNorm eps for the host norms
    // dense: the q/k/v widths, the FFN width, the T=1 "act" byte offsets the attention
    // dispatch reads, which kernel and buffer args run it (a layer type with its own sliding
    // window names its own kernel and position table, e.g. Gemma 3's dxB_local / ptab_local;
    // everyone else defaults to dxB / ptab), the residual/norm chain ("plain" or Gemma's
    // sandwich, OPEN-PREFILL-BATCH) and the FFN activation ("silu" | "gelu_tanh")
    uint64_t qw = 0, kvw = 0, ff = 0, ad_q = 0, ad_kvn = 0, ad_og = 0;
    std::string attn_kernel = "dxB";
    std::vector<std::string> attn_args = {"pool", "xres", "consts", "state", "act", "ptab"};
    bool sandwich = false;
    // sandwich: where the consts hold the FFN-side norms (pre_feedforward / post_feedforward
    // layernorm), or -1 to read them from the file by name (Gemma 3). Gemma 4 needs the consts
    // copy: its packer folds layer_output_scale into the post norms (div_running), and the
    // file's post_feedforward weight is not folded.
    int64_t cd_preffn = -1, cd_postffn = -1;
    std::string act = "silu";
    // >1: the route's HOST norms split each row into `norm_groups` equal groups and
    // RMS each group separately (K2's GroupRMSNorm(2)), the same split the `ln`
    // design's LN_GROUPS bakes into the NPU kernel -- 1 is the plain whole-row
    // RMSNorm every pre-2.2 manifest computed (also the default when the field
    // is absent, so old kernel sets keep their behaviour byte for byte).
    uint64_t norm_groups = 1;
    // linear: the fused qkv width, the value width, the DeltaNet geometry, the state layout
    uint64_t qkv_dim = 0, vw = 0, key_heads = 0, value_heads = 0, head_dim = 0, conv_kernel = 0;
    bool conv_f32 = false;
    bool key_head_tiled = false;  ///< absent mapping preserves pre-GGUF grouped kernel exports
    // linear: the out projection's GEMM returns 2 x hidden rows, the hi and lo halves of a q8
    // weight's exact q4_1 split, and the host adds them (OPEN-PREFILL-BATCH)
    bool out_split = false;
    /// OPEN-GEMM-T2-AB: program[0] also writes alpha | beta as ab_planes ternary planes of 2 x ab_lanes rows
    /// after its qkv | z rows; the host sums the planes in place of its own alpha / beta products
    uint64_t ab_planes = 0, ab_lanes = 0;
    bool y_tn = false;            ///< OPEN-GEMM-T2: every GEMM's y is [T, N], token-major
    uint64_t x_tile_k = 64;       ///< k per activation tile (128 for OPEN-GEMM-T2)
    bool x_bfp = false;           ///< x streams as bfp16ebs8 tiles, 9 B per 8 values (GQP_XBFP)
    uint64_t state_s_off = 0, s_head_bytes = 0, s_rows = 0;
    // full: heads, kv heads, head dim, rotary dim (qw / kvw as above)
    uint64_t nh = 0, kvh = 0, hd = 0, rot = 0;
    // gemma4 (OPEN-PREFILL-G4): seven steps -- input projection (q|k|v, or q alone when kvw is 0: a layer that reads
    // an earlier layer's cache), o, gate, up, down, the per-layer input's gate and projection; the sliding window in
    // rows (0 = every row), that input's width, and the per-row global whose inv_freq the layer rotates by
    uint64_t window = 0, ple_dim = 0;
    std::string ptab;
    AttnWide attn_wide;          ///< gemma4: the block attention on the NPU (absent: the host's)
    // linear and full: the per-token MoE dispatch (moeroute2-patched, its own xclbin), its
    // buffer args, and where in act it reads xm, the router record and the residual
    std::string moe_kernel;
    std::vector<std::string> moe_args;
    uint64_t a_xm = 0, a_rout = 0, a_res = 0;
    // linear and full: the shared expert, lifted out of the per-token dispatch and run once
    // over the block -- up|gate (contiguous in the pool) then down, with silu and the sigmoid
    // gate on the host, folded into the residual mx is handed. mx closes on xres + acc.
    std::vector<Step> shared_program;
    std::map<std::string, GemmWeight> shared_weights;
    uint64_t shared_ff = 0;
    // linear and full: the routed experts batched over the block (absent: mx per token)
    MoeBatch moe_batch;
    // linear and full, in place of all of the MoE fields above: a dense FFN (Qwen3.5) --
    // up|gate then down over the block, silu on the host, ungated, added to the residual.
    // `ff` is its width. Present => the layer type has no MoE block (has_dense_ffn()).
    std::vector<Step> ffn_program;
    std::map<std::string, GemmWeight> ffn_weights;
    // High-kernel -> BF16 dequantization-residual companion.
    std::map<std::string, std::string> low_kernels;
    bool has_dense_ffn() const { return !ffn_program.empty(); }
    // full: the attention products on the NPU (absent: attention on the host)
    AttnBlock attn_block;
    // dense: the whole block attention on the NPU (absent: host attention or dxB)
    AttnFa attn_fa;
    // Qwen3 fresh-prefix flash attention: padded prompt rows -> causal dit_fa stream.
    std::map<size_t, std::string> qwen_prompt_fa;
};

struct LayerType {
    std::string name;
    uint64_t consts_bytes = 0, act_bytes = 0;
    std::string state_kind;                  ///< "linear" | "kv" (max_ctx x state_row) | "kv_shared" (Manifest::kv_source's)
    uint64_t state_bytes = 0, state_row = 0;
    bool state_bfp = false;                  ///< kv rows are kvbfp records in 8-row blocks (state "format": "bfp8")
    int64_t ple_in = -1;                     ///< act offset the host writes this layer's per-layer input to; -1 = host applies it
    bool scalar_in_program = false;          ///< the program applies the layer's output scale (a model without per-layer inputs)
    std::vector<Step> program;
    GemmBlockProgram gemm_block;
    std::map<std::string, GemmBlockProgram> gemm_block_variants;   ///< OPEN-PREFILL-MODE: routes loadable in its place
    std::vector<PackOp> pool, consts;
    /// OPEN-VERIFY-ROWS-QWEN36MOE: `rows` tokens per weight pass over `vact`, the global `vxres` and a
    /// `state_slots`-slot linear state (row r reads slot r, writes r + 1); rows == 0 means none
    struct Verify {
        uint64_t rows = 0, act_bytes = 0, state_slots = 0;
        uint64_t slot_bytes = 0;             ///< OPEN-DECODE-SPECULATIVE-VERIFY: the state slots' stride; 0 = state_bytes
        bool shared_act = false;             ///< the pass runs on the layer's own `act`, widened to act_bytes
        std::vector<Step> program;
    } verify;
    /// narrower passes than `verify` over its buffers and state slots, so a short draft costs less (ascending rows)
    std::vector<Verify> verify_narrow;
};

struct KernelDesc {
    std::string weight_component;            ///< empty or bf16_residual
    std::string context;                     ///< name in Manifest::contexts
    std::string insts;                       ///< relative path of insts.bin
    std::string patch;                       ///< "" | moeroute2 | attnpos | attnrows | fawpos
    uint64_t fw_hd = 0, fw_kv_ld = 0, fw_passes = 0;   ///< fawpos: head dim, cache row in bf16 elements, passes
    uint64_t window = 0;                     ///< attnpos: the sliding window (rows; 0 = every cached row)
    /// attnpos: cached rows this kernel takes per call when it walks them in whole blocks
    /// (attn.h ATTN_RB with ATTN_BLOCK_ONLY). The kernel derives its own block count from
    /// the position record, so the two must agree or the fifo deadlocks; 1 = unblocked.
    uint64_t rb = 1;
    uint64_t rb_win = 1;                     ///< attnpos: the window walked in blocks of rb_win (ATTN_BLOCK_WIN)
    /// attnpos / attnrows: this kernel's KV row and position record, in bytes. A model whose
    /// layer types have different attention geometry (Gemma 4: head dim 256 and 512) builds a
    /// kernel per type, each patched with its own; absent in the manifest = the layout's.
    uint64_t kv_row = 0, ptab_row = 0;
    /// attnpos / attnrows: rows of one per-core window element (OPEN-ATTN-KVSLICE: each attention core reads its own
    /// kv heads of the window on a fill of its own); 0 = the one window fill of every other kernel.
    uint64_t kvslice = 0;
    /// attnpos: the cache rows are kvbfp records in 8-row blocks (manifest kv_format "bfp8", Gemma 4 E2B's global
    /// layers): the row drain lands in its block, the window runs through the block holding pos.
    uint64_t kvbfp = 0;
    uint64_t rows = 1;                       ///< moeroute2: token rows the stream routes (topk placeholders each)
    uint64_t nq = 0;                         ///< attnposv: positions the stream attends; 0 = the verify width
};

// OPEN-DECODE-ROWS: `kernel` reuses each layer's pool / consts / state / ptab; l == 0 means no rows pass.
struct RowsDesc {
    uint64_t l = 0;
    std::string kernel, head;
    uint64_t act_bytes = 0;          ///< the L-row scratch
    uint64_t head_act_bytes = 0;     ///< the head's normed rows (bf16 [L][hidden])
    uint64_t head_cores = 0;         ///< cores whose [value L | row L] argmax elements end the head's output
    uint64_t head_out_floats = 0;    ///< logits [L][vocab] then head_cores elements of L * 64
    /// OPEN-DXL-HEAD: `head` is a stream over `kernel`'s image (no argmax elements); the host takes each row's argmax.
    bool head_fold = false;
    uint64_t mode_off = 0, mode_elem = 0;   ///< act: three x elements holding 0, 1, 2 (the mode a dispatch opens with)
    // OPEN-UNO-LORA: `lora_kernel` is another stream for the same core programs; empty means no draft pass.
    std::string lora_kernel, lora_file;
    uint64_t lora_pool_bytes = 0;
    std::vector<PackOp> lora_pack;
};

/// A global sized max_ctx x row: the position record table(s).
struct RowGlobal {
    uint64_t per_row = 0;
    std::vector<double> inv_freq;            ///< its RoPE frequencies (rotary_dim / 2)
    /// the pairs its record carries x 2; 0 = the layout's rotary_dim. Gemma 4's global table
    /// rotates 128 dims of a 512-dim head while the sliding one rotates all 256.
    uint64_t rotary_dim = 0;
    double scale = 1.0;                      ///< on cos and sin (longrope's attention factor)
    uint64_t window = 0;                     ///< the row counts follow this window
    /// Phi-3's longrope: row r takes `long_inv_freq` once r >= switch_row, `inv_freq` before
    /// it -- HF's own per-call `seq_len = pos + 1 > original_max_position_embeddings` rule,
    /// applied per row since this engine computes one row per token as the context grows.
    /// Empty / kSwitchNever for every other family (row always takes `inv_freq`).
    std::vector<double> long_inv_freq;
    static constexpr uint64_t kSwitchNever = ~uint64_t{0};
    uint64_t switch_row = kSwitchNever;
    uint64_t cs_off = 512;                   ///< where [cos | sin] start in the record (attn.h ATTN_PTAB_CS_OFF)
};

/// Gemma 4's per-layer inputs (recipes/gemma4.py host_stages, OPEN-FAMILY-GEMMA4): the host computes each
/// layer's input once per token; the gate / projection / norm run on the host or in the layer program.
struct PleSpec {
    size_t dim = 0;                            ///< 0 = no per-layer inputs
    std::string embed, model_proj, model_norm, gate, proj, norm, scalar, act;
    double embed_scale = 1.0, model_proj_scale = 1.0, input_scale = 1.0, eps = 1e-6;
    bool present() const { return dim != 0; }
    bool on_npu = false;                       ///< every layer type's program applies it (LayerType::ple_in)
};

/// GPT-OSS's block prefill (OPEN-PREFILL-GPTOSS, recipes/gptoss.py prefill_route): the whole prompt
/// through each layer before the next, its four projections as whole-array GEMMs of `t` tokens a
/// dispatch -- q|k|v and o on gemm_bfp16 (the GGUF's Q8_0 rows as bfp16), each routed expert's
/// gate|up and down on its MXFP4 variant (GB_B=mx4: the GGUF's own nibbles, converted on the core),
/// one dispatch per (expert, t of its tokens) re-pointed at the expert by the gxexpert patch -- and
/// the norms, rotation, attention (with the learned sinks), router and SwiGLU on the host.
struct GptossGemm {
    std::string kernel;          ///< its instruction stream; args (w, x, y)
    std::string w;               ///< the per-layer weight buffer (GptossPrefill::weights)
    uint64_t n = 0, k = 0;       ///< the B operand's rows (padded to the GEMM's tiling) and K
    uint64_t expert_bytes = 0;   ///< glu / down: one expert's B, the gxexpert patch's stride
    /// q|k|v / o: the weight is stacked [bfp16(W) ; bfp16(W - bfp16(W))] (gp_bfp16 split hi / lo), n rows in
    /// all, and the host sums column c with column c + n / 2 -- Q8_0's codes to ~2^-16 instead of bfp16's 2^-8
    bool split = false;
};
/// GPT-OSS's prefill attention on the NPU (open_kernels/designs/attn_fa_gx, OPEN-PREFILL-ATTN-FA-GPTOSS): one
/// 256-token block of one layer a dispatch, against a window of cached rows; one instruction stream per 256 rows
/// of window up to l_max, all on one context. The window of a sliding layer rides the record (a word), so every
/// layer type uses the same streams.
struct GptossAttnFa {
    uint64_t hd = 0, l_max = 0, q_head = 0;              ///< head dim, widest window, bf16 per head in the Q buffer
    std::map<uint64_t, std::string> kernels;             ///< window rows -> instruction stream, args (q, kv, o)
    bool present() const { return !kernels.empty(); }
};
struct GptossPrefill {
    uint64_t t = 0;                                       ///< tokens a dispatch takes (its M); 0 = no route
    uint64_t min_prompt = 0;                              ///< the shortest prompt the route beats one token a step on
    GptossGemm qkv, o, glu, down;
    /// the experts again at t_small rows a dispatch (smaller tiles: their own core program and context), for the
    /// chunk of an expert's tokens that fills half of t_small or less; t_small 0 = none
    uint64_t t_small = 0;
    GptossGemm glu_small, down_small;
    std::string x, y;                                     ///< the A / C globals every step shares
    std::map<std::string, std::vector<PackOp>> weights;   ///< per-layer buffers: gp_bfp16 / gp_mx4 ops
    std::map<std::string, std::string> tensors;           ///< role -> GGUF tensor name with {l}
    std::map<std::string, uint64_t> window;               ///< layer type -> sliding window rows (0 = all)
    uint64_t hidden_real = 0, ff_real = 0, nh = 0, kvh = 0, hd = 0, experts = 0, topk = 0;
    double eps = 1e-5, rope_scale = 1.0;                  ///< RMSNorm eps; YaRN's attention factor on cos / sin
    double alpha = 1.702, limit = 7.0;                    ///< the clamped SwiGLU's
    std::vector<double> inv_freq;                         ///< per rotary pair (YaRN's, both layer types)
    GptossAttnFa fa;                                      ///< the NPU attention, when the set carries it
    bool present() const { return t != 0; }
};

struct Manifest {
    int version = 0;
    std::string family, spec_hash, build_key;
    size_t max_ctx_default = 0;
    // layout
    size_t hidden = 0, vocab = 0, real_vocab = 0;
    size_t chunk_bytes = 0, pool_bytes = 0, lmhead_pool_bytes = 0, lmhead_chunk_bytes = 0;
    size_t lmhead_pack_chunk_bytes = 0;   // the head pool's chunk law when it differs from the layers' (0: chunk_bytes)
    size_t kv_row = 0, ptab_row = 0, rotary_dim = 0, rout_idx_off = 1024;
    double rope_theta = 0;
    std::vector<double> rope_inv_freq;       ///< per rotary pair (rotary_dim / 2 values; Llama 3's scaling is in here)
    bool linear_conv_f32 = false;
    bool block_loop_preferred = false;  ///< validated block-loop schedule preference
    bool attn_kv_pair = false;
    bool rope_interleaved = false;           ///< layout.rope_pairing: the RoPE pairs ADJACENT dims
                                             ///< (2i, 2i + 1), llama.cpp's NORM layout for the llama
                                             ///< archs -- vs the default half-split (i, i + rot/2)
    double final_logit_softcapping = 0;      ///< logits = c * tanh(logits / c) on the host (Gemma 4: 30); 0 = none
    bool has_moe = false;                    ///< layout.moe present (a family with routed experts)
    stream_patch::MoeGeometry moe;
    stream_patch::AttnGeometry attn;
    // the model and its programs
    std::vector<std::string> layers;         ///< per layer: a key of layer_types
    std::map<std::string, std::string> contexts;      ///< name -> relative path of final.xclbin
    std::map<std::string, KernelDesc> kernels;
    std::map<std::string, LayerType> layer_types;
    std::vector<Step> tail;
    std::vector<Step> verify_tail;           ///< OPEN-VERIFY-ROWS-QWEN36MOE: the rows' norms and one head pass (`name@r`: row r)
    std::map<uint64_t, std::vector<Step>> verify_narrow_tails;   ///< the tail of each narrower pass, by its rows
    RowsDesc rows;
    GptossPrefill gptoss;                             ///< OPEN-PREFILL-GPTOSS, when the set carries it
    std::map<std::string, uint64_t> globals;          ///< fixed-size global buffers (bytes)
    std::map<std::string, RowGlobal> per_row_globals; ///< globals sized max_ctx x row (the ptab(s))
    std::string embed_tensor, norm_tensor;
    double embed_scale = 1.0;                 ///< applied to token lookup only; never the tied lm_head
    std::vector<PackOp> lmhead_ops;          ///< pack.lm_head.ops into the lmpool global
    /// OPEN-LMHEAD-Q6: pack.lm_head_q6, the head on a GGUF's Q6_K codes for the `lm_q6` / `lmv_q6` kernels; the
    /// engine takes it in place of lm_head when the GGUF's head tensor is Q6_K (empty = the kernel set has none)
    std::vector<PackOp> lmhead_q6_ops;
    size_t lmhead_q6_pool_bytes = 0, lmhead_q6_chunk_bytes = 0;
    size_t norm_bytes = 0;
    std::vector<int> kv_source;              ///< per layer: -1, or the earlier layer whose KV cache it reads; empty = all own
    PleSpec ple;
    nlohmann::json hf_config_check;
    /// What a key ABSENT from config.json means, for the keys of hf_config_check a config
    /// may omit (Phi-3's head_dim, partial_rotary_factor, rope_scaling, ...): check_model
    /// compares the expected value against this instead of refusing for the missing key.
    nlohmann::json hf_config_defaults = nlohmann::json::object();
    /// The same kernel set for GGUF-direct weight files (f32-scale pool chunks,
    /// open_kernels/gguf_pool.py): a complete manifest of its own, parsed with
    /// this same code; the engine swaps it in when the model ships a .gguf.
    std::shared_ptr<Manifest> gguf;          ///< shared, so a Manifest stays copyable (manifest_test copies one)

    static Manifest load(const std::string& path);
    static Manifest parse(const nlohmann::json& j, const std::string& where);

    /// Throws naming the first key of config.json that disagrees with the manifest. A key
    /// config.json lacks takes its hf_config_defaults value when there is one, and is
    /// refused as lacking otherwise.
    void check_model(const nlohmann::json& config, const std::string& where,
                   bool model_type = true) const;
    const LayerType& layer_type(size_t layer) const;
    /// Why the host attention (OPEN-HOST-ATTN-GUARD) cannot compute this model, or "" when it can.
    /// It implements K2's and Granite's attention only; any other family is refused by name.
    std::string host_attention_refusal() const;
    /// OPEN-PREFILL-MODE: gemm_block becomes variant `name` ("" keeps it), and the other routes and the
    /// globals only they name are dropped. False when no layer type has a variant `name`.
    bool select_prefill_route(const std::string& name);
    /// Every file (relative to the kernel dir) the manifest names.
    std::vector<std::string> files() const;
    /// This view packs GGUF-direct (std_perm_gguf), which no .q4nx can feed (Gemma 4's only view).
    bool reads_gguf_only() const;
};

}  // namespace open_qwen36
