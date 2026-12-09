/// \file core.hpp
/// \brief The resident open-kernel decode engine: device, kernels, weights and
///        per-layer state held for the process lifetime; one `step()` per token.
///
/// The core is an interpreter of the kernel set's manifest.json
/// (manifest.hpp, written by open_kernels/export_qwen36_kernels.py from the
/// family recipe): the contexts and kernels to load, the per-layer buffers to
/// allocate and pack, and per layer TYPE the verb sequence to run --
/// `run <kernel> <buffers...>` and `moeroute2 <kernel>` (read the router's
/// top-k out of `act`, re-point the expert fills) -- then the tail (final
/// norm, lm_head). Kernels marked `attnpos` have their KV window length and
/// row / RoPE-record offsets patched once per token. No model constant lives
/// in this file; a new model in the family is a new manifest.
///
/// This is the host half of the open path that phlegm ran as a batch `.cfg`
/// program and planned as `OpenBackend`. It has no dependency on the OFLM app
/// headers so it can be built and tested on its own (cli.cpp); engine.hpp
/// adapts it to the app's `causal_lm` seam.
///
/// Prefill is decode-as-prefill -- the prompt through `step()` one token at a
/// time, exact for this architecture -- unless the kernel set carries the
/// block route (manifest.hpp's GemmBlockProgram): then `step_gemm_block()`
/// takes 256 tokens at a time through the projections as GEMMs, with the
/// stages between them on the host (block_host.hpp) and, on the MoE
/// families, the expert block still one token at a time.
#pragma once

#include <chrono>
#include <cstdio>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

#include "open_qwen36/block_host.hpp"
#include "gguf/gguf_file.hpp"
#include "open_qwen36/layer_major_policy.hpp"
#include "open_qwen36/manifest.hpp"
#include "open_qwen36/pools.hpp"
#include "open_qwen36/q4nx_file.hpp"
#include "open_qwen36/tap_ring.hpp"
#include "open_qwen36/weight_file.hpp"
#include "stream_patch.hpp"
#include "open_qwen36/prefill_precision.hpp"
#include "open_qwen36/fold_profile.hpp"
#include "open_qwen36/prefill_precision_switch.hpp"

namespace open_qwen36 {

struct CoreConfig {
    std::string model_dir;   ///< holds config.json + model.q4nx (+ tokenizer files)
    std::string kernel_dir;  ///< holds manifest.json and the xclbin / insts.bin files it names
    int num_layers = -1;     ///< -1 = all of them; a prefix otherwise (testing)
    size_t max_ctx = 4096;   ///< KV rows per attention layer and RoPE records: the context capacity
    unsigned timeout_ms = 60000;  ///< per dispatch; 0 blocks
    bool verbose = true;
    std::string prefill_mode = "fast";  ///< OPEN-PREFILL-MODE: fast | lean (accurate is lean) | bfp16
    prefill_precision_switch::Mode prefill_precision =
        prefill_precision_switch::kDefault;  ///< OPEN-PREFILL-PRECISION: products per projection
    /// PHASE 23 attribution: when non-empty, ONLY these projection roles run
    /// `prefill_role_mode`; every other role keeps the accepted `paired` arithmetic.
    /// Empty (the default) means the global `prefill_precision` applies everywhere,
    /// so the production path is untouched.
    std::vector<prefill_precision_switch::Role> prefill_role_precision;
    prefill_precision_switch::Mode prefill_role_mode =
        prefill_precision_switch::Mode::three_term;  ///< what the named roles run
    bool draft = false;      ///< pack the model's draft adapter (uno.q4nx) if it has one; off unless asked (OPEN-UNO-DECODE)
    bool verify = false;     ///< load the verify pass when every layer has one (OPEN-VERIFY-ROWS-QWEN36MOE); also OFLM_OPEN_VERIFY=1
    bool mtp = false;        ///< load the MTP layer when the GGUF has one and verify is on (OPEN-SPEC-MTP-QWEN36MOE); also OFLM_OPEN_MTP=1
};

/// Everything a request needs to be resumed later (the app's checkpoint/restore).
struct Snapshot {
    int pos = 0;
    int64_t mrope_pos = 0;                     ///< the (t, h, w) counter (M-RoPE, once a request has an image)
    bool mrope_on = false;
    std::vector<std::vector<uint8_t>> states;  ///< per linear layer: the state BO
    std::vector<std::vector<uint8_t>> kv;      ///< per attention layer: rows [0, pos)
};

/// One kernel's dispatches over a block: what it cost where it actually runs.
struct DispatchStat {
    int calls = 0;
    double ms = 0, min_ms = 1e18;
    void add(double t) {
        ++calls;
        ms += t;
        min_ms = t < min_ms ? t : min_ms;
    }
};

struct StepTiming {
    double part0_ms = 0, part1_ms = 0, route_ms = 0, lmhead_ms = 0, total_ms = 0;
    // The decode step's own host stages, so "the step costs more than its dispatches" can be
    // answered without guessing. part0_ms / part1_ms are what the host BLOCKED for, not the
    // dispatches' device durations: once the route submits ahead (OFLM_OPEN_SUBMIT_AHEAD) a
    // dispatch runs while the host is elsewhere, so the two stop being the same number and
    // only the blocked half still adds up to total_ms.
    double embed_ms = 0;      ///< the token's embedding row into xres and its sync
    double patch_ms = 0;      ///< the per-step attnpos patch + instruction sync, over every patched kernel
    double dispatch_ms = 0;   ///< sum of the dispatches' own start-to-done times (> total_ms when pipelined)
    // The block route's stages, split finely enough to say which one to work on.
    // part1_ms is mid + tail; route_ms is the four moe_* below.
    double mid_ms = 0;        ///< the DeltaNet recurrence, or the attention itself
    double dn_conv_ms = 0;    ///< of mid: DeltaNet's per-token half (conv, q/k norms, alpha/beta)
    double dn_rule_ms = 0;    ///< of mid: DeltaNet's delta rule on S, per head over the block
    double attn_ms = 0;       ///< of mid: the attention layers' host half
    double prenorm_ms = 0;    ///< the layer's input RMSNorm, ahead of its first GEMM
    double gemm_tile_ms = 0;  ///< x into the GEMM's tiled bf16 activation layout
    double gemm_tr_ms = 0;    ///< the GEMM's [N, T] output back to [T, N], allocation included
    double tail_ms = 0;       ///< residual, post-norm, router
    double state_ms = 0;      ///< the state BO syncs (the KV read grows with position)
    double sync_ms = 0;       ///< the GEMM globals' host<->device syncs around each dispatch
    double setup_ms = 0;      ///< the prompt's embedding rows and the MoE staging buffers, once a request
    double moe_prep_ms = 0;   ///< xm / the router record / the residual into act
    double moe_patch_ms = 0;  ///< moe2_apply and the instruction sync
    double moe_run_ms = 0;    ///< the mx dispatch itself
    double moe_read_ms = 0;   ///< xres back
    double shared_ms = 0;     ///< the shared expert over the block (its GEMMs are in part0)
    double qkv_scatter_ms = 0;  ///< Stage 2.5 Gate A: y_qkv3 columns into gact Q/K/V rows + the device sync (used to sit inside gemm_tr_ms)
    double prep_ms = 0;       ///< OPEN-PREFILL-GLUE-PREP: the prep dispatches (rope, Q pack, cache write), host-blocked time
    double rope_ms = 0, qpack_ms = 0, qsync_ms = 0;   ///< the host path's rope + cache write, Q pack, and the Q / cache syncs (of mid)
    /// per layer-major dense GEMM step (the attn_fa route): the host stage before it, its pack, syncs, NPU wait, untile
    /// and the stage after
    struct GemmStageMs { double prep = 0, pack = 0, sync = 0, wait = 0, untile = 0, post = 0; };
    GemmStageMs gemm_stage[6];
};

/// What one layer added to the engine's own accounting: the difference of two
/// StepTiming snapshots, so a per-layer row costs no extra clock reads.
struct LayerTiming {
    const char* kind = "";
    int layer = 0;
    /// Steady-clock duration of the layer's own call, taken at the two boundaries. This is
    /// the only column that cannot be derived from StepTiming -- `StepTiming::total_ms` is
    /// written once per block, not per layer -- and it is what "the widest layer" ranks on.
    double wall_ms = 0;
    double total_ms = 0, gemm_ms = 0, host_ms = 0, per_token_ms = 0, lmhead_ms = 0;
    double mid_ms = 0, dn_conv_ms = 0, dn_rule_ms = 0, attn_ms = 0, prenorm_ms = 0;
    double gemm_tile_ms = 0, gemm_tr_ms = 0, tail_ms = 0, state_ms = 0, sync_ms = 0;
    double shared_ms = 0, setup_ms = 0, qkv_scatter_ms = 0;
    double moe_prep_ms = 0, moe_patch_ms = 0, moe_run_ms = 0, moe_read_ms = 0;
    double dispatch_ms = 0;       ///< overlapping host submit-to-completion intervals, including queueing
};

/// The config.json fields a manifest checks, derived from a GGUF's metadata
/// (the llama-family `<arch>.embedding_length` keys). A key the model does not
/// carry is refused by name; families whose config carries GGUF-invisible
/// fields (Granite's folded multipliers) need their config.json.
nlohmann::json derive_config(const GgufFile& g);

class Core {
public:
    /// Reads the manifest, checks it against the model's config.json, opens the
    /// device (or borrows `dev`), registers the xclbins and loads the
    /// instruction streams. Weights come with load_weights().
    Core(const CoreConfig& cfg, xrt::device* dev = nullptr);
    ~Core();
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    /// Pack every layer's pools and consts straight into resident device
    /// buffers. Minutes on first touch of a 22 GB file, ~1 min warm.
    void load_weights(const std::function<void(int done, int total)>& progress = {});
    /// The weight file a Core reads from `model_dir`: model.gguf only when no model.q4nx is there.
    static bool reads_gguf(const std::string& model_dir);

    /// Start a new context: zero the linear states, position 0.
    void reset();
    /// One decode step for `token` at the current position. Logits (f32,
    /// vocab) are computed only when asked for; read them with logits().
    void step(int token, bool want_logits);
    /// Stage 2.7 Gate A: the runtime decode route selector -- "npu" / "host" /
    /// "auto" (throws on anything else). Overrides the constructor env default
    /// at any moment, including between steps of one process (the mid-stream
    /// switch). Since the stage 2.10 promotion Auto is NPU-first (the fast
    /// attention path wins at every measured window; OFLM_DECODE_AUTO_THRESHOLD
    /// forces the old position split) and is what the step lines log.
    void set_decode_route(const std::string& route);
    std::string decode_route_at(size_t pos) const;
    /// One step whose input is a hidden vector instead of a token -- an image token's
    /// embedding from the vision tower -- at the M-RoPE position `mpos` = (t, h, w). The
    /// (t, h, w) counter is not advanced; the caller does that per image (mrope_advance).
    /// One pre-computed row (an image patch) instead of a token id.
    ///
    /// `deepstack` is Qwen3-VL's: `n_deepstack` rows of `hidden` floats, feature j being
    /// added onto the residual AFTER decoder layer j has run - which is where transformers
    /// puts it, and is not the same as folding feature 0 into the input embedding. nullptr
    /// for every other VLM.
    void step_embed(const float* x, bool want_logits, const int64_t mpos[3],
                    const float* deepstack = nullptr, int n_deepstack = 0);
    const std::vector<float>& logits() const { return logits_host_; }

    /// M-RoPE (Qwen3-VL, config.json rope_parameters.mrope_section): once a request has
    /// an image, every later token's rotary record is written from a (t, h, w) counter
    /// rather than its KV row -- a text token takes (c, c, c) and advances c by one, an
    /// image's tokens take (c, c + row, c + col) and the image advances c by
    /// max(rows, cols). Until mrope_begin() the prebuilt records (row p at position p)
    /// serve, which is the text-only path unchanged.
    bool has_mrope() const { return mrope_section_.size() == 3; }
    void mrope_begin();
    void mrope_advance(int64_t n) { mrope_pos_ += n; }
    int64_t mrope_pos() const { return mrope_pos_; }
    /// True once mrope_begin() has fired for this request -- the gemm-block route
    /// writes no position records, so it can't serve a prompt that has had an image.
    bool mrope_active() const { return mrope_on_; }
    /// config.json's image_token_id (-1 when the model has none).
    int image_token_id() const { return image_token_id_; }
    int video_token_id() const { return video_token_id_; }
    /// Time every kernel the layer's block route names under conditions the route puts them
    /// in, to say where a dispatch's time goes. Writes its table to stderr; needs
    /// load_weights(), and the buffers' contents do not affect the timing.
    ///
    /// What the probes found on the 35B (2026-09-12), each against the same kernel run back
    /// to back with nothing else happening:
    ///   cycling every layer's weights   free
    ///   a 30 ms idle gap                +0.1 to +0.7 ms
    ///   the expert patch + its sync     free (the sync of an 800 KB stream is 0.03 ms)
    ///   the host reading the output     free
    ///   a change of hardware context    +2.8 ms, flat, whatever the kernel's size
    ///   ~48 MB of host memory churn     +3.7 ms on the smallest, +14.7 on the widest
    /// The last two together reproduce what the same dispatches cost in a real block
    /// (OFLM_OPEN_DISPATCH_LOG prints that). Churn scales with what the kernel streams,
    /// which is what dirty cache lines being written back during the stream would do.
    void bench_dispatch(int layer, int reps);
    /// The same for decode's dispatches -- the per-token program, which the block route never
    /// runs. Three probes: each kernel repeated on one layer, the same cycling every layer of
    /// its type, and the real 40-layer walk in order. The walk's total is the floor a decode
    /// step cannot go below. Call it after a step so the attnpos and route patches hold real
    /// values; it leaves the state and the KV window meaningless, so exit afterwards.
    void bench_decode(int reps);
    /// Determinism probe (OPEN-REQUEST-ISOLATION): the same request -- reset(), seek to the
    /// entry position, step each of `ids` (forced, not sampled) -- `reps` times, each step's
    /// output compared bit for bit against a reference run. `full` reads back every buffer a
    /// step writes (each layer's act, the KV row, a hash of the recurrent state, xres / xresf /
    /// hn); otherwise only the logits, which leaves the timing exactly a decode loop's. Prints,
    /// per differing rep, the first step and the first layer (in walk order) and buffer that
    /// moved. Returns the number of reps that differed. Leaves the engine reset.
    int det_step(int reps, const std::vector<int>& ids, bool full);
    /// How many router reads found the record not landed yet and waited for it (since load).
    uint64_t late_route_reads() const { return route_late_; }
    /// The REAL step, min of `reps`, at the position the engine is already at: what the
    /// dispatches bench_decode() sums actually cost when the route issues them, host stages
    /// and submit-ahead included. bench_decode() measures the dispatches serially by design
    /// (every other track compares against that); this is the number a token costs. It
    /// re-seeks to the entry position before each rep so every rep reads the same window,
    /// and leaves the state and the KV rows meaningless, like bench_decode().
    void bench_step(int reps, int token);
    /// OFLM_OPEN_STEP_TRACE=1: per kernel, over every dispatch recorded since the last call --
    /// min / mean / p90 of the dispatch itself, the mean host gap in front of it, and the same
    /// means split by whether the dispatch before it was on another hardware context. Printed
    /// to stderr and cleared. Silent when the trace is off.
    void dump_step_trace(const char* what);
    /// One kernel, on one layer, over and over, with the arguments its own program gives it.
    /// For a half-program kernel (lx0, ax0) this HANGS unless the build is self-contained --
    /// the second half is what drains its fifos -- so it is for timing a truncated build
    /// (LX_STOP), not for the shipped kernels; bench_decode replays whole layers instead.
    void bench_kernel(const std::string& name, int reps, int layer, int warm_token);
    /// Per-kernel dispatch counts and times since the last call, then cleared. Empty unless
    /// dispatch accounting is on (OFLM_OPEN_DISPATCH_LOG).
    std::map<std::string, DispatchStat> take_dispatch_stats();
    /// The block route's token block (manifest.hpp's GemmBlockProgram), or 0
    /// when the loaded kernel set has none / its layer types disagree.
    size_t gemm_block_t() const { return gemm_block_t_; }
    /// Whether a block writes KV rows for its padding too (the dxB dispatches, the host
    /// attention, the MoE kinds) rather than only for its real tokens (the attention products).
    bool gemm_block_pads_cache() const;

    /// `n` bytes of a layer's `act` scratch at `off`, straight off the device. Bring-up
    /// only: it is how you tell a stage that computes the wrong thing from a stage that
    /// never ran, without inferring either from the logits.
    void read_act(int layer, size_t off, size_t n, uint8_t* dst);
    /// T = gemm_block_t() tokens through every layer on the block route: the
    /// projections as whole-array GEMM dispatches, the stages between them
    /// per layer-type kind (dense: T single-token attention dispatches and
    /// host norms / SwiGLU; linear: the DeltaNet recurrence on the host; full:
    /// attention on the host; the MoE block one token at a time). The caller
    /// pads a short tail with any in-range id and passes the REAL count as
    /// `t_real`: only those tokens touch the state, and only they advance the
    /// position. Logits, like step(), only for the last real token, only when
    /// asked. The fused GLU route processes the block with the layer-major schedule.
    void step_gemm_block(const std::vector<int>& ids, size_t t_real, bool want_logits);
    /// The WHOLE prompt on the block route, layer-major: every T-wide block through
    /// layer l's projections and host stages before layer l + 1, with the layer's MoE
    /// run ONCE over every token of the prompt instead of once per block. Same
    /// operations in the same order per layer, so bit-exact against the block-major
    /// loop above; what changes is how many times each expert's 1.97 MB is streamed
    /// (at 2582 tokens: ~81 of its tokens a layer instead of ~8, so the visits an
    /// expert costs fall by the same factor). The caller passes the prompt unpadded;
    /// the tail block is padded here with the last id, exactly as the caller did.
    /// The MoE kinds (linear / full) here; the dense kind goes to step_gemm_prompt_dense --
    /// layer_major_ok() says whether either can run.
    void step_gemm_prompt(const std::vector<int>& ids, bool want_logits);
    /// step_gemm_prompt with input rows and M-RoPE positions of the caller's (OPEN-VISION-BLOCK): row t is
    /// embeds[t] (hidden floats: an image patch from the vision tower) when that is not null, else token
    /// ids[t]'s embedding, and turns by the (t, h, w) position at mpos[3 t]. Starts the M-RoPE counter
    /// (mrope_begin) and leaves it at `next_mpos`, the position the next text token takes. The MoE layer-major
    /// route only (moe_layer_major_ok()); a text prompt after an image goes through step_gemm_prompt, which
    /// takes the counter's positions by itself.
    void step_gemm_prompt_mrope(const std::vector<int>& ids, const std::vector<const float*>& embeds,
                                const std::vector<int64_t>& mpos, int64_t next_mpos, bool want_logits);
    /// Whether step_gemm_prompt() can run this kernel set: a block route whose every
    /// layer is a MoE kind, or the dense kind where dense_layer_major_ok() says so, and
    /// OFLM_OPEN_LAYER_MAJOR not set to 0 -- or GPT-OSS's own route (gptoss_prefill_ok()).
    bool layer_major_ok() const;
    bool layer_major_preferred() const;
    /// OPEN-PREFILL-GPTOSS: the set carries GPT-OSS's block prefill (manifest gptoss_prefill) and
    /// OFLM_OPEN_GPTOSS_PREFILL is not 0. step_gemm_prompt() then runs step_gptoss_prompt().
    bool gptoss_prefill_ok() const { return gp_on_; }
    /// The shortest prompt the block route takes by default: the kernel set's own crossover where it measured
    /// one (gptoss_prefill.min_prompt), else the 64 the Qwen3.6 MoE route measured.
    size_t block_prefill_min() const { return gp_on_ && w_->gptoss.min_prompt ? w_->gptoss.min_prompt : 64; }
    /// The whole prompt through each layer before the next on GPT-OSS's route: q|k|v and o as
    /// gemm_bfp16 dispatches of T tokens, attention with the sinks on the host, the router on the
    /// host, each routed expert's gate|up and down as MXFP4 GEMM dispatches over its own tokens
    /// (T at a time), the clamped SwiGLU and the weighted sum on the host. The KV rows land in the
    /// cache as the decode kernels keep them (bf16), so decode continues from pos + ids.size().
    void step_gptoss_prompt(const std::vector<int>& ids, bool want_logits);
    /// Whether the dense attn_fa route runs the prompt (OPEN-PREFILL-ATTN-FA / OPEN-PREFILL-HOST-ATTN): every layer the
    /// plain dense shape (no attn_block, q/k norm, window, sandwich or gate; silu), layer-major and stage-major.
    bool dense_fa_ok() const { return fa_route_; }
    /// The shape dense_fa_ok() needs, before the operator's switches.
    bool dense_fa_fits() const;
    /// Validation: logits for EVERY real token of the next blocks (one lm_head pass each),
    /// read back with block_logits() -- what a position-for-position diff against the
    /// sequential path needs. Off by default; costs a tail per token.
    void set_block_logits_all(bool on) { block_logits_all_ = on; }
    const std::vector<std::vector<float>>& block_logits() const { return block_logits_; }

    // OPEN-DECODE-ROWS: step_rows writes the L rows' KV but does not move the position; the caller seeks.
    // the loaded view's own rows: a GGUF view carries one only where its pools are what the rows kernels read
    size_t rows_l() const { return w_ ? w_->rows.l : 0; }
    // draft: the OPEN-UNO-LORA pass, the LoRA on every row but row 0.
    void step_rows(const int* ids, int* argmax, bool want_logits = false, bool draft = false);
    // OPEN-VERIFY-ROWS-QWEN36MOE: verify_rows() tokens through every layer in one weight pass, each row bit-identical
    // to a decode step; writes the rows' KV and state slots but does not move the position (verify_commit does)
    size_t verify_rows() const { return verify_on_ ? verify_rows_ : 0; }
    /// every loaded pass's rows, ascending; the last is verify_rows() (a set may carry narrower passes too)
    std::vector<size_t> verify_widths() const;
    /// rows: the pass to run (0 = the widest); ids holds that many tokens
    void step_verify(const int* ids, int* argmax, bool want_logits = false, size_t rows = 0);
    const float* verify_logits(size_t r) const { return verify_logits_.at(r).data(); }
    /// keep rows 0 .. n - 1 of the last step_verify: their state becomes the committed one, the position moves n
    void verify_commit(size_t n);
    double verify_ms() const { return verify_ms_; }
    // OPEN-SPEC-MTP-QWEN36MOE: the GGUF's MTP layer (blk.<layers>), packed as one more full-attention layer when
    // OFLM_OPEN_MTP=1. mtp_step writes MTP cache row `pos` from (token, h) -- h the main model's pre-norm output at
    // position pos, token the one after it -- and returns its guess for the token after that (-1 unless want).
    bool mtp_ready() const { return mtp_on_; }
    int mtp_step(int token, const float* h, int pos, bool want);
    /// the main model's pre-norm output after the last step (row 0) or verify pass (row r)
    std::vector<float> hidden_row(bool verify, size_t r);
    bool has_draft() const { return !lora_.empty(); }
    /// The draft rows' noise ids are [1, uno_noise_bound()): the adapter's uno_noise_high, else the vocab.
    size_t uno_noise_bound() const { return noise_high_ ? noise_high_ : man_.vocab; }
    /// Row j's logits from the last step_rows(want_logits = true).
    const float* rows_logits(size_t j);
    double rows_ms() const { return rows_ms_; }
    struct RowsPhase { double embed_ms = 0, patch_ms = 0, submit_ms = 0, blocked_ms = 0, layers_ms = 0, head_ms = 0, total_ms = 0; };
    const RowsPhase& rows_phase() const { return rows_phase_; }

    int position() const { return pos_; }
    /// Test hook: place the next token at `pos` without decoding up to it.
    void seek(int pos);
    size_t max_ctx() const { return cfg_.max_ctx; }
    int num_layers() const { return nl_; }
    bool is_attention_layer(int l) const { return types_[l]->state_kind == "kv"; }
    /// Bring-up: the size of a layer's `act` scratch, for whole-buffer dumps.
    size_t act_bytes(int l) const { return types_[l]->act_bytes; }
    const StepTiming& last_timing() const { return timing_; }

    // ---- OFLM_OPEN_PROFILE: per-layer accounting, for the performance plan's PR #1 ----
    //
    // The engine already maintains every column of StepTiming, but only as a running sum over
    // a whole prompt/block, so "which layer costs what" cannot be read off it. These four calls
    // take differences of that same accounting at the layer boundaries: no extra clock reads
    // inside a layer, and nothing at all when the env is unset (every hook returns at once).
    //
    //   OFLM_OPEN_PROFILE=<path>   one JSON object per layer per block, one per request, JSONL
    //
    // Measurement only: no hook touches a computed value, and an unset profile is a branch.
    void profile_begin(const char* what, size_t tokens, size_t blocks);
    /// Close the current layer: the columns that moved since the last call become its row,
    /// and `wall_ms` is the steady-clock duration since the previous close.
    void profile_layer(const char* kind, int layer);
    /// Close the previous layer's row and take up layer `l`'s. One line at the TOP of a
    /// schedule's layer loop, so the layer call itself keeps the shape it always had.
    void profile_switch(int layer);
    /// Close whatever row is still open (the last layer of a loop, or of a request).
    void profile_close();
    /// Write the request line and every buffered layer row, then flush.
    void profile_end();
    bool profiling() const { return profile_ != nullptr; }
    /// OFLM_OPEN_PROFILE_STEPS=decode:N: only the generation loop is profiled, so a
    /// sequential prompt cannot consume the budget. No-op for other budgets.
    void arm_profile_decode() {
        if (profile_ && profile_decode_only_ && profile_steps_left_ == 0)
            profile_steps_left_ = profile_steps_requested_;
    }
    const Manifest& manifest() const { return man_; }
    /// The selected weights view: the manifest itself (q4nx) or its GGUF-direct twin.
    const Manifest& weights() const { return w_ ? *w_ : man_; }
    bool is_gguf() const { return gguf_; }
    size_t vocab() const { return weights().vocab; }
    size_t real_vocab() const { return weights().real_vocab; }

    Snapshot checkpoint() const;
    /// Save recurrent state and positions when the same device retains the KV prefix.
    Snapshot checkpoint_recurrent() const;
    void restore(const Snapshot& s);

    /// One cached row of an attention layer's K or V (bf16, kv_row_bytes(layer) / 4 elements).
    void kv_row(int layer, int row, bool value, uint16_t* out);
    /// A layer's own KV cache row in bytes; Gemma 4's global layers are wider than layout.kv_row.
    size_t kv_row_bytes(int layer) const { return types_.at(static_cast<size_t>(layer))->state_row; }

    const WeightFile& file() const { return *file_; }

    // ---- DFlash 2 drafter hook (OPEN-DECODE-TAPS): the drafter borrows the device, the head pool and the taps.
    xrt::device& device() { return *dev_; }
    xrt::bo& global_bo(const std::string& name) { return globals_.at(name); }
    /// Keep the residual after each of `layers` (0-based) for the last `window` positions; empty = off.
    void set_taps(const std::vector<int>& layers, size_t window = 2048);
    size_t tap_width() const { return tap_ring_.width(); }
    /// Position `pos`'s taps (f32, valid until the next pass), or nullptr.
    const float* tap_row(long pos) const { return tap_ring_.row(pos); }
    void clear_taps() { tap_ring_.clear(); }

private:
    struct Kern {
        std::string name;
        std::string patch;
        std::string ctx;                             ///< the hardware context it runs in (manifest `contexts`)
        std::unique_ptr<xrt::kernel> k;
        std::unique_ptr<xrt::bo> instr;
        std::vector<uint32_t> words;
        std::vector<stream_patch::MoePatch> moe2;    ///< moeroute2 / moebatch: the routed-expert fills
        size_t slots = 0;                            ///< moebatch: expert slots the stream carries
        std::vector<stream_patch::AttnPatch> attn;
        std::vector<stream_patch::AttnRowPatch> attn_rows;   ///< attnrows: the L-row pass's sites
        std::vector<stream_patch::AttnPatchV> attnv;         ///< attnposv: one window per verify position
        std::vector<stream_patch::FwPatch> fw;      ///< fawpos: the K / V fills and the cores' position RTPs
        size_t fw_hd = 0, fw_kv_ld = 0;
        size_t fw_pos0 = ~size_t{0}, fw_win = ~size_t{0};   ///< fawpos: what the instruction BO holds now
        stream_patch::AttnGeometry geom;     ///< attnpos: the manifest's rows plus this kernel's window
        /// gxexpert (OPEN-PREFILL-GPTOSS): every buffer-0 address word of the stream, compiled for
        /// expert 0, and its compiled offset -- set to offset + e * stride to run expert e
        std::vector<std::pair<size_t, uint32_t>> gx_sites;
        /// gxexpert: a second copy of the stream, so the expert of the next run can be patched in while this one
        /// executes (consecutive runs of one kernel alternate between the two)
        std::unique_ptr<xrt::bo> instr_alt;
        bool use_alt = false;
        bool verify = false;                 ///< a verify pass's stream: step() leaves its patches alone
        uint32_t* iw() { return instr->map<uint32_t*>(); }
    };

    CoreConfig cfg_;
    Manifest man_;
    const Manifest* w_ = nullptr;              ///< the weights view (man_ or man_.gguf.get())
    bool gguf_ = false;                        ///< the weights are a GGUF (model.gguf)
    size_t had_block_ = 0;                     ///< OPEN-HADAMARD: PrismML's rotation block; 0 = none
    std::vector<float> had_og_;                ///< the attention-output-wide signs the GEMM input takes first
    std::unique_ptr<WeightFile> file_;
    int nl_ = 0;
    std::vector<const LayerType*> types_;      ///< per layer

    std::unique_ptr<xrt::device> owned_dev_;
    xrt::device* dev_ = nullptr;
    std::map<std::string, std::unique_ptr<xrt::hw_context>> ctxs_;
    std::map<std::string, Kern> kerns_;

    /// Host memory registered as a userptr BO (Core::device_bo). Declared before the
    /// BO vectors so it is destroyed AFTER them: the BO handle has to go before the
    /// pages it pinned are unmapped.
    struct HostArena {
        void* p = nullptr;
        size_t n = 0;
        HostArena() = default;
        HostArena(void* p_, size_t n_) : p(p_), n(n_) {}
        ~HostArena();
        HostArena(const HostArena&) = delete;
        HostArena& operator=(const HostArena&) = delete;
        HostArena(HostArena&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
        HostArena& operator=(HostArena&& o) noexcept;
    };
    std::vector<HostArena> host_arenas_;

    std::vector<xrt::bo> pools_, consts_, act_, state_;   ///< per layer
    std::vector<xrt::bo> lora_;                 ///< per layer: the draft pass's LoRA pool (rows.lora_file), if any
    xrt::bo lora_none_;                         ///< what the verify stream's unused LoRA argument binds to
    size_t noise_high_ = 0;                     ///< the LoRA's uno_noise_high; 0 = the whole vocab
    std::map<std::string, xrt::bo> globals_;              ///< the manifest's globals (xres, ptab, lmpool, gact, ...)
    // ---- taps (OPEN-DECODE-TAPS); the routes call tap_layer() after each layer's residual is on the host
    std::vector<int> tap_layers_, tap_index_;
    TapRing tap_ring_;
    bool tap_on(int l) const { return !tap_index_.empty() && tap_index_[l] >= 0; }
    void tap_rows(int l, const double* x, size_t n, long pos0);
    void tap_rows(int l, const float* x, size_t n, long pos0);
    bool weights_loaded_ = false;
    int pos_ = 0;
    /// Dispatch bookkeeping, for the intermittent dx timeout. A failure needs to say
    /// which layer, how far into the run, and how long the host sat between dispatches -
    /// "kernel dx at position N" alone does not separate a hung command from a late one.
    uint64_t dispatches_ = 0;
    std::chrono::steady_clock::time_point last_done_{};
    const Kern* last_dispatched_ = nullptr;    ///< whose context the next dispatch is measured against

    // ---- the decode route's pipeline (OPEN-DECODE-PIPELINE) and the trace that justified it
    /// 0 = serial `start(); wait();` per dispatch, as it always was.
    /// 1 = queue the next layer's first dispatch behind this layer's last one when both run in
    ///     the SAME hardware context (one command queue, so submission order is execution order).
    /// 2 = do it across contexts too, and start the tail's norm behind the last layer. This
    ///     HANGS the array -- a command queued from a second hardware context while the first
    ///     still has one in flight took `ax1` into ERT state 8 twice in two runs -- and is kept
    ///     only as the probe that established that. Never a default.
    /// OFLM_OPEN_SUBMIT_AHEAD sets it.
    int submit_ahead_ = 0;
    int step_trace_ = 0;                       ///< OFLM_OPEN_STEP_TRACE (2 also prints one step dispatch by dispatch)
    bool merged_q41_ = false;
    bool layer_nan_ = false;                   ///< OFLM_OPEN_LAYER_NAN: per-layer xres census
public:
    /// --verify-check's bisection: each layer's output rows, decode (serial path) and verify alike, when set
    std::vector<std::vector<float>>* layer_dump_ = nullptr;
private:
    size_t dump_seq_ = 0;
    void layer_nan_check(xrt::bo& xres, int layer);                  ///< OFLM_GGUF_POOL_Q41 rewrote the gguf section onto the q4_1 twin
    /// OFLM_OPEN_SPIN_US: poll a command's state for this long before blocking on it. A PROBE,
    /// off by default -- it trades a scheduler wake-up for a busy core, and a busy core pulls
    /// this box's NPU clock down through the shared package budget.
    int spin_us_ = 0;
    struct TraceRec {
        const Kern* k = nullptr;
        int layer = 0;
        double submit_ms = 0, elapsed_ms = 0, blocked_ms = 0, gap_ms = 0;
        bool ctx_change = false;
    };
    std::vector<TraceRec> trace_;
    int trace_steps_ = 0;
    double trace_wall_ms_ = 0, trace_route_ms_ = 0, trace_patch_ms_ = 0, trace_embed_ms_ = 0, trace_lm_ms_ = 0;
    std::vector<int> mrope_section_;          ///< empty: no M-RoPE (every model but the VLMs)
    bool mrope_interleaved_ = false;
    int image_token_id_ = -1;
    int video_token_id_ = -1;
    bool mrope_on_ = false;
    int64_t mrope_pos_ = 0;
    // step_gemm_prompt's M-RoPE inputs (step_gemm_prompt_mrope, or the counter after an image): row t of the
    // prompt starting at position mpos_base_ takes mpos_block_[3 t..]; embeds_ replaces some rows' embeddings
    const int64_t* mpos_block_ = nullptr;
    size_t mpos_base_ = 0;
    const std::vector<const float*>* embeds_ = nullptr;
    /// the AttnGeom's M-RoPE fields for a block starting at position pos0 (nothing without a prompt's mpos)
    void block_mrope(size_t pos0, host::AttnGeom& g) const;
    size_t ptab_dirty_ = 0;                    ///< rows [0, dirty) hold per-request records; reset() restores them

    // ---- the block route (manifest.hpp's GemmBlockProgram)
    size_t gemm_block_t_ = 0;    ///< common gemm_block.t across every loaded layer type, or 0
    std::string prefill_route_;  ///< "fast" | "lean" on a set that carries both, "" on a set with one route
    bool moe_batch_on_ = true;   ///< the token-batched expert kernel where the set carries it (OFLM_OPEN_MOE_BATCH=0 off)
    bool attn_block_on_ = true;  ///< the attention products on the NPU where the set carries them (OFLM_OPEN_ATTN_BLOCK=0 off)
    bool fa256_on_ = true;       ///< a full layer's block attention as one attn_fa256 dispatch where the set carries it (OFLM_OPEN_ATTN_FA=0 off)
    bool layer_major_on_ = true; ///< the whole prompt through each layer before the next (OFLM_OPEN_LAYER_MAJOR=0 off)
    /// Gemma 4 E-series block attention: 2 auto (the default, and OFLM_OPEN_ATTN_WIDE=auto): the host's while a block ends
    /// at or before attn_wide_after_ tokens (OFLM_OPEN_ATTN_WIDE_AFTER, default 4096), fa_wide past it; never fa_wide on a
    /// model without per-layer inputs. 1 fa_wide always (=1); 0 the host's always (OFLM_OPEN_ATTN_WIDE set to anything else).
    int attn_wide_mode_ = 2;
    size_t attn_wide_after_ = 4096;
    bool attn_wide_loaded() const { return attn_wide_mode_ == 1 || (attn_wide_mode_ == 2 && w_ && w_->ple.present()); }
    bool stage_major_on_ = true; ///< each GEMM step over every block, overlapping the host (OFLM_OPEN_STAGE_MAJOR=0 off)
    bool attn_shl_on_ = true;    ///< the staged attention's hi / lo scores as one stacked product where the set has it (OFLM_OPEN_ATTN_SHL=0 off)
    bool gelu32_on_ = true;      ///< the bfp16 route's GELU-tanh FFN act in fp32 (gelu_bfp16_a; OFLM_OPEN_GELU32=0 keeps act_fp64)
    int dense_layer_major_ = -1; ///< OFLM_OPEN_DENSE_LAYER_MAJOR: -1 auto (Gemma 4's set), 0 off, 1 on
    bool dispatch_log_ = false;  ///< OFLM_OPEN_DISPATCH_LOG: keep per-kernel dispatch times
    int omp_threads_ = 0;        ///< OFLM_OPEN_OMP_THREADS, or 0 for the runtime's own count
    /// Put omp_threads_ in force for the CALLING thread: omp_set_num_threads sets a
    /// per-thread ICV, and the server can reach a prefill from a thread the constructor
    /// never ran on.
    void apply_thread_budget() const;
    bool moe_redispatch_ = false;  ///< OFLM_OPEN_MOE_REDISPATCH: run each MoE pass twice and print both
    std::vector<float> gout_, sg_ug_, sg_y_;   ///< the block route's GEMM outputs, kept across layers
    std::map<std::string, std::vector<float>> split_y_;   ///< a split step's hi + lo, per y global (gemm_run)
    std::map<std::string, DispatchStat> dispatch_stats_;
    // Per weight name, per layer: a dedicated buffer holding a contiguous run of
    // the packed pool / consts bytes (the GEMM kernels read their weight from
    // byte 0 of their own buffer; an XRT sub-buffer view is untested here).
    // Built once in load_weights() from the same host bytes the pool upload uses.
    std::map<std::string, std::vector<xrt::bo>> gemm_w_;
    // ---- OPEN-PREFILL-GPTOSS (the route's weights live in gemm_w_ by their manifest names)
    bool gp_on_ = false;
    int gp_fa_mode_ = 0;                  ///< OFLM_OPEN_GPTOSS_ATTN=full | window: the NPU attention on one layer type only (a bisect)
    bool gp_fa_on_ = false;               ///< OFLM_OPEN_GPTOSS_ATTN=host turns the NPU attention off
    bool gp_hilo_ = true;                 ///< OFLM_OPEN_GPTOSS_HILO: activations as [hi ; lo] rows, T / 2 tokens a dispatch
    bool gp_hilo_x_ = true;               ///< OFLM_OPEN_GPTOSS_HILO_EXPERTS: the same for the experts' GEMMs alone
    struct GpHost {                       ///< one layer's small tensors, f32 from the GGUF
        std::vector<float> ln, post, bqkv, bo, sinks, router, router_b, bg, bu, bd;
    };
    std::vector<GpHost> gp_host_;
    struct GpScratch {                    ///< reused across layers and prompts
        std::vector<float> a, gate, up, h, y;
    } gp_scr_;
    void gp_load_layer(int l);
    void gp_layer(int l, std::vector<float>& x, size_t N, size_t pos0);
    void gp_expert(Kern& k, uint64_t e, uint64_t stride);
    // dense: the two norm weights (bf16) the host RMSNorm reads, captured from consts
    std::vector<std::vector<uint16_t>> ln_w_bf16_, post_ln_w_bf16_;
    // dense, sandwich only (gemm_block.sandwich): the two extra norms Gemma 3's chain reads,
    // f32 (dequantised from the file by tensor name, not sliced from packed consts bytes)
    std::vector<std::vector<float>> pre_ffn_w_, post_ffn_w_;
    // linear / full: the small per-layer tensors the host stages read, straight from the file
    struct HostConsts {
        std::vector<float> ln, postln, router;          ///< [hid], [hid], [hid, E]
        std::vector<float> convw, Wa, Wb, A, dtb, nw;   ///< linear: [taps, nch], [hid, lanes] x2, [heads] x2, [head_dim]
        size_t lanes = 0;
        std::vector<float> qn, kn;                      ///< full: [hd] x2
        std::vector<float> sgw;                         ///< the shared expert's sigmoid gate, [hid]
    };
    std::vector<HostConsts> hc_;                       ///< per layer, filled for a linear / full route
    /// What a MoE layer's attention half leaves for its expert block: the residual, its
    /// post-attention norm and the router's top-k. Rows are a block on the block-major
    /// route and the whole padded prompt on the layer-major one; held here rather than
    /// on the stack so the 20-70 MB is allocated once per request, not once per layer.
    struct MoeStage {
        std::vector<float> res, xm, probs, w;
        std::vector<int32_t> idx;
    };
    MoeStage moe_;
    /// Size moe_ for `rows` tokens. Never shrinks: a request's blocks are all the same width.
    void moe_stage_resize(size_t rows);
    /// The host scratch a single (layer, block) needs, kept across calls. A fresh
    /// std::vector per call is tens of MB a layer -- the pre-norm rows, the GEMM output's
    /// transposed parts, the mid stage's output -- and `std::vector<float> v(n)` both
    /// zero-fills it and hands back pages the allocator has decommitted, so every touch is
    /// a fault. That traffic is not free even where it is not the critical path: the
    /// dispatch bench's churn probe reads ~48 MB of host memory traffic as +1.5 ms on the
    /// next wide GEMM. Every buffer here is fully written before it is read.
    struct BlockScratch {
        std::vector<float> xn;          ///< [T, hid] pre-norm rows
        std::vector<float> part[4];     ///< the GEMM output's transposed parts: qkv/z, or q/k/v/gate
        std::vector<float> og;          ///< [T, vw] or [T, qw] mid-stage output
        std::vector<uint16_t> kvb;      ///< the 8-bit cache's rows as bf16 for the host's attention
        std::vector<float> qrope;       ///< full: attention_prep's normed, roped queries
        std::vector<float> sh;          ///< the shared expert's silu(gate) * up
        std::vector<uint16_t> qb;       ///< attention_npu: one KV group's queries as bf16
        std::vector<float> m, lsum, acc;///< attention_npu: the merged softmax's running state
        std::vector<uint16_t> p_all;    ///< attention_npu, one chunk: every kv group's P between the two passes
        std::vector<uint16_t> qlo;      ///< attention_npu at prep rope: Q's bf16 remainder
        std::vector<float> s_hi;        ///< attention_npu at prep rope: the scores summed over both halves
        /// the dense route's token rows: o / gate / up / down outputs, silu(gate) * up, the residual
        std::vector<float> d_o, d_gate, d_up, d_down, d_h;
        std::vector<double> d_res, d_row;
        std::vector<float> d_xn, d_xm, d_w;   ///< the entry and FFN norms' rows; a sandwich norm's f32 weight
        std::vector<double> d_act;      ///< a whole block's act(gate) [ff, T] (c-tiled on bfp16), between gate and up
        std::vector<float> d_un;        ///< a short block's bfp16 output untiled to [N, t] (OPEN-PREFILL-BFP16)
        std::vector<size_t> pos;        ///< attention_npu: each product row's absolute position
        /// `v` grown to at least `n` (never shrunk) and its data pointer.
        template <class T>
        static T* fit(std::vector<T>& v, size_t n) {
            if (v.size() < n) v.resize(n);
            return v.data();
        }
    };
    BlockScratch bs_;
    /// A stage-major layer's rows that outlive one step, for every block of the prompt.
    struct StageScratch {
        std::vector<float> xn;  ///< the two normalization blocks in flight on the linear path
        std::vector<float> og, h, q, gate;
    };
    StageScratch ss_;
    /// dense_layer_staged's rows: every block's queries and attention output, and a pair of
    /// blocks' FFN input, residual, up output and down projection input.
    struct DenseStaged {
        std::vector<std::vector<float>> q, og;
        std::vector<float> xm[2], up[2], s_hi, w_post;
        std::vector<double> res[2];
        std::vector<uint8_t> a[2];
    };
    DenseStaged ds_;
    /// The attn_fa route's layer-major rows: residual after attention, normed rows, gate, host K / V windows, and the
    /// next layer's input norm when the down pass fused it.
    struct FaScratch {
        std::vector<float> og, xm, gate, K, V, q, xn_next;
        std::vector<double> res1;
    };
    FaScratch fs_;
    int xn_ready_ = -1;     ///< the layer whose input norm fs_.xn_next already holds, or -1
    bool y_rows_ = false;   ///< gemm_phase hands `post` y as [T, N] token rows (a bfp16 step), not [N, T]
    bool block_logits_all_ = false;
    std::vector<std::vector<float>> block_logits_;     ///< per real token of the last block, when asked

    std::vector<float> logits_host_;
    double rows_ms_ = 0;
    RowsPhase rows_phase_;
    // Gemma 4's per-layer inputs (manifest `ple`), host-resident f32 because they run between dispatches
    struct PleWeights {
        std::vector<float> model_proj, model_norm, scalar;
        std::vector<std::vector<float>> gate, proj, norm;
    };
    PleWeights ple_w_;
    std::vector<float> ple_in_;                ///< [L * dim]: this token's per-layer inputs
    void ple_load();
    /// This token's per-layer inputs from its id and its scaled embedding `emb` (hidden).
    void ple_prepare(size_t token, const float* emb);
    /// After layer l's dispatch: xres += rms(proj(gelu(gate(xres)) * ple_l)) * norm, then *= scalar.
    void ple_layer(int l);
    StepTiming timing_;
    /// Stage 2.5 Gate A: per-dxB-dispatch phase log (OFLM_OPEN_DXB_LOG=path.csv).
    /// Records layer,pos,patch/prep/submit/wait/read per token dispatch so the
    /// window-dependence of each phase regresses from a single run. Null = off,
    /// zero cost. Measurement only -- never touches a computed value.
    FILE* dxb_log_ = nullptr;
    /// OFLM_OPEN_PROFILE: the JSONL sink, the request's accumulated layer rows, and the
    /// StepTiming snapshot the last layer closed at. Null (the default) makes every hook a
    /// single predictable branch. Measurement only -- never touches a computed value.
    FILE* profile_ = nullptr;
    bool profile_first_ = true;               ///< one "header" line per file, for the reader
    std::string profile_what_;                ///< "gemm-block" / "gemm-prompt" / phase-neutral "step"
    size_t profile_tokens_ = 0, profile_blocks_ = 0;
    int profile_position_ = 0;                ///< first token position for this request row
    std::vector<LayerTiming> profile_rows_;
    StepTiming profile_base_;
    std::chrono::steady_clock::time_point profile_t0_{};
    /// The layer whose row is still open: the pipelined walk cannot close a layer's row until
    /// the next iteration has waited for its last dispatch.
    int profile_pending_ = -1;
    bool profile_active_ = false;     ///< between profile_begin() and profile_end()
    /// step() is profiled only when OFLM_OPEN_PROFILE_STEPS asks, and only for that many
    /// steps: a decode loop would otherwise write one 64-row record per generated token.
    int profile_steps_left_ = 0;
    /// OFLM_OPEN_PROFILE_STEPS=prefill:N or decode:N selects the phase explicitly:
    /// prompt steps are skipped until the generation loop arms the budget. Plain
    /// N keeps the historical behaviour for existing drivers.
    int profile_steps_requested_ = 0;   ///< decode budget, released by arm_profile_decode()
    bool profile_decode_only_ = false;
    /// OFLM_OPEN_FOLD_PROFILE: exclusive host-fold accounting, opt-in and off by default.
    /// Split/copy/accumulate are disjoint windows around the precision fold; the dispatch
    /// time is NOT included. Written as one JSONL row per measured step/block.
    FILE* fold_profile_ = nullptr;
    prefill_precision_switch::Role gemm_role(const Step& s, int layer) const;
    /// The arithmetic a role runs under the current configuration.
    prefill_precision_switch::Mode gemm_mode_for(prefill_precision_switch::Role role) const;
    const float* gemm_dispatch(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer);
    std::map<std::string, prefill_precision::Workspace> precision_workspaces_;
    FoldProfile fold_profiler_;
    bool fold_dedup_input_split_ = false;
    /// det_step: every router record route() read this step (probs, idx, weights), per layer
    /// in walk order. Off (and empty) outside det_step.
    bool route_log_on_ = false;
    /// Stage 2.5 Gate B (OFLM_OPEN_HOST_ATTN=1): the dense route's attention
    /// computed on the host instead of T per-token dxB dispatches. Same
    /// semantics as the dxB kernel (attn.h:22) for the K2 dense shape only:
    /// no qk-norm, no gate, half-split RoPE over the full head, GQA
    /// h -> kv head h/(nh/kvh), scale 1/sqrt(hd) on the scores, causal window
    /// [0, pos] inclusive, fp32 dots + fp64 softmax denominator, cache rows
    /// bf16 [K|V]. Checks its geometry against the manifest's own
    /// hf_config_check and refuses anything else (fail-closed).
    bool host_attn_on_ = false;
    /// Stage 2.6 Gate B (OFLM_OPEN_HOST_ATTN_DECODE=1): the decode step through
    /// the Stage 2.5 gemm-block chain at T=1 -- host attention (the same
    /// host_attn_layer, forced via in_host_decode_) plus the NPU gemm-block
    /// GEMMs padded to the kernel set's compiled T -- instead of the fused
    /// per-layer dx dispatch. Decode-only: the gemm-block prefill route keeps
    /// its own selector (host_attn_on_ / OFLM_OPEN_HOST_ATTN), so the two
    /// routings stay independently switchable in one binary.
    bool host_attn_decode_on_ = false;
    /// Manifest::host_attention_refusal(): empty when the host attention computes this model (OPEN-HOST-ATTN-GUARD).
    std::string host_attn_refusal_;
    bool fa_route_ = false;      ///< dense_fa_ok(): the plain dense shape's layer-major route (OFLM_OPEN_HOST_ATTN=0 off)
    bool attn_fa_on_ = true;     ///< attn_fa in that route where the set carries it (OFLM_OPEN_ATTN_FA=0: host attention)
    bool qwen_prompt_fa_on_ = true;
    size_t fa_min_rows_ = 512;   ///< a window of this many rows or fewer takes the host attention (OFLM_OPEN_ATTN_FA_MIN)
    size_t af_blocks_ = 0;       ///< af_q#b / af_o#b (and af_tbl#b / af_y#b) buffers allocated: one set a 256-token block
    bool attn_prep_on_ = true;   ///< attn_fa's prep stream on a bfp16 qkv step (OFLM_OPEN_PREFILL_PREP=0 off)
    bool prep_run_ = false;      ///< this prompt runs it (prep_setup)
    size_t prep_pos0_ = 0;       ///< its first position
    std::map<std::tuple<int, size_t, size_t>, xrt::bo> kv_sub_;   ///< (layer, block, pos0) -> the cache rows the block writes
    struct KvShadow { xrt::bo bo; size_t rows = 0, cap = 0; };
    std::map<uint64_t, KvShadow> kv_shadow_;   ///< 8-bit cache's bf16 copy fa_wide reads in a prefill, by cache address
    xrt::bo* kv_shadow_cur_ = nullptr;          ///< the copy the current fa_wide dispatch reads ("kvshadow")
    size_t kv_shadow_end_ = 0;                  ///< pos_ after the last block that kept the copies
    /// Stage 2.7 Gate A: the RUNTIME decode route selector. The 2.6 env stays
    /// as the constructor-time default (compat/debug: env on -> initial route
    /// Host); set_decode_route() overrides it any time -- including between
    /// steps of one process, which is the mid-stream switch Stage 2.7 tests.
    /// Auto resolves per step against the measured 2.6 crossover brackets:
    /// threshold 896 (mid-bracket of the measured (768,1024) host-win bracket
    /// at default threading; 640 for <=4 OMP threads, mid-bracket of the
    /// measured (512,768)). A measured constant, not a fit; overridable via
    /// OFLM_DECODE_AUTO_THRESHOLD for experimentation.
    enum class DecodeRoute { Npu, Host, Auto };
    DecodeRoute decode_route_ = DecodeRoute::Npu;
    size_t decode_auto_threshold_ = 0;
    /// Set only while step_host_decode drives its per-layer chain, so
    /// step_gemm_block_layer takes the host-attention branch for the decode
    /// route without the prefill env having to be on.
    bool in_host_decode_ = false;
    bool route_check_ = false;                 ///< OFLM_ROUTE_CHECK: re-read every router record, count changes
    uint64_t route_checks_ = 0, route_stale_ = 0;
    std::vector<std::pair<int, std::vector<uint8_t>>> route_log_;
    /// OPEN-REQUEST-ISOLATION: the router idx slot is armed with a sentinel before each step
    /// and route() re-syncs until the dispatch's record replaces it (OFLM_OPEN_ROUTE_SENTINEL=0
    /// turns this off, for the A/B only).
    static constexpr uint32_t kRouteSentinel = 0xFFFFFFFFu;
    bool route_sentinel_ = true;
    uint64_t route_reads_ = 0, route_late_ = 0;
    void arm_route_records();

    xrt::hw_context& context(const std::string& name);
    void load_kernel(const std::string& name, const KernelDesc& d);
    xrt::bo alloc(size_t bytes, const uint8_t* init = nullptr, size_t init_bytes = 0);
    /// A large buffer the NPU reads or writes: ordinary host memory wrapped as a
    /// userptr BO on Linux (see the definition), the driver's own BO elsewhere.
    xrt::bo device_bo(size_t bytes);
    xrt::bo& buffer(const std::string& name, int layer);
void step_impl(int token, const float* x, bool want_logits, const int64_t* mpos,
                   const float* deepstack = nullptr, int n_deepstack = 0);
    void embedding_row(size_t token, float* out) const;
    /// Write KV row `row`'s position record from (t, h, w) into every position table.
    void write_record(size_t row, const double pos[3]);
    double run(Kern& k, const std::vector<std::string>& args, int layer);
    /// run()'s two halves for the bench: building the xrt::run and setting its arguments,
    /// then start() to wait(). The sum is what run() returns.
    std::pair<double, double> run_split(Kern& k, const std::vector<std::string>& args, int layer);
    /// One dispatch the host has started and not yet waited on. The decode route keeps at
    /// most two of these alive at a time (OFLM_OPEN_SUBMIT_AHEAD): the layer's second
    /// dispatch and the next layer's first, queued behind it.
    struct Inflight {
        Kern* k = nullptr;
        int layer = -1;
        double submit_ms = 0;    ///< set_arg + start
        double gap_ms = -1;      ///< host gap since the previous dispatch RETURNED (the timeout diagnostic's)
        bool ctx_change = false; ///< the dispatch before it ran in another hardware context
        uint64_t id = 0;         ///< dispatches_ after its start: equal at the wait means nothing queued behind it
        std::chrono::steady_clock::time_point t0, t1;   ///< entry, and the moment start() returned
        xrt::run r;
        bool active() const { return k != nullptr; }
    };
    /// Build the command, set its arguments and start() it. Nothing waits.
    Inflight start_run(Kern& k, const std::vector<std::string>& args, int layer);
    /// Wait for `f`, with run_split's timeout / "late or hung" handling, and record it in the
    /// trace. Returns {elapsed, blocked}: elapsed is start() to done (the dispatch's own cost),
    /// blocked is how long THIS call sat in wait() -- the same number serially, and the only
    /// honest one to add up once a dispatch has been running while the host did something else.
    std::pair<double, double> wait_run(Inflight& f);
    void route(Kern& k, int layer, uint64_t act_off);
    /// A program step that is not a dispatch: moeroute2 (route) or gptoss_route.
    void host_step(const Step& s, int layer);
    /// GPT-OSS's router on the host between gx_att and gx_moe (manifest.hpp Step::gptoss_route).
    void gptoss_route(const Step& s, int layer);
    /// gptoss_route's per-layer F32 weights, read from the file on first use.
    struct GxRouter {
        std::vector<float> w, bias, down_bias;   ///< [experts][hidden_real], [experts], [experts][hidden_real]
    };
    std::map<int, GxRouter> gx_router_;
    struct SharedQ8 {
        host::Q8Rows ug, down;   ///< [up | gate] rows, down
        std::vector<float> gw;   ///< the sigmoid gate's weights
    };
    std::map<int, SharedQ8> shared_q8_;
    /// add == nullptr: res += shared(xm) in act. Otherwise add = shared(xm), act untouched (the overlapped decode path).
    void shared_q8(const Step& s, int layer, float* add = nullptr, xrt::bo* actp = nullptr);
    void route_rows(Kern& k, int layer, const std::vector<uint64_t>& offs, xrt::bo& act);
    bool verify_on_ = false;
    bool mtp_on_ = false;
    const LayerType* mtp_type_ = nullptr;
    host::Q8Rows mtp_eh_;
    std::vector<float> mtp_enorm_, mtp_hnorm_, out_norm_;
    double mtp_eps_ = 1e-6;
    size_t verify_rows_ = 0;
    std::vector<size_t> verify_narrow_rows_;   ///< the loaded narrower passes' rows, ascending
    size_t verify_last_rows_ = 0;              ///< rows of the last step_verify, what verify_commit may keep
    // a linear layer's state_ is a view of its ring at state_base_: a commit moves the view, not the state
    static constexpr size_t kStateRing = 16;
    static uint64_t slot_stride(const LayerType& lt) { return lt.verify.slot_bytes ? lt.verify.slot_bytes : lt.state_bytes; }
    std::vector<xrt::bo> state_ring_;          ///< per layer: the kStateRing-slot parent, empty when not a ring
    size_t state_base_ = 0;
    std::vector<xrt::bo> vact_;                ///< per layer: the verify pass's [row][act] scratch
    std::map<std::string, xrt::bo> vrow_sub_;  ///< `name@r` row views of the verify globals
    std::vector<std::vector<float>> verify_logits_;
    double verify_ms_ = 0;
    std::vector<float> shared_add_;
    bool recover_lost_ = true;
    uint64_t recovered_ = 0;
    uint64_t force_recover_at_ = 0;
    bool in_step_ = false;
    int lost_layer_ = -1;                        ///< a decode layer whose routed dispatch was lost, to run again
    std::vector<xrt::run> lost_runs_;
    std::vector<std::unique_ptr<xrt::kernel>> dead_kerns_;
    std::vector<std::unique_ptr<xrt::hw_context>> dead_ctxs_;
    /// xres and the recurrent state before a layer's first dispatch, in slot l & 1
    struct Snap { int state_layer = -1, xres_layer = -1; std::vector<uint8_t> state, xres; };
    Snap snap_[2];
    void snapshot_state(int l);
    void snapshot_xres(int l);
    Snapshot checkpoint_impl(bool include_kv) const;
    bool recoverable(const Inflight& f) const;
    void redo_layer(int l, bool with_shared);
    /// A lost command leaves its hardware context dead: make a new one and new kernel objects on it.
    void rebuild_context(const std::string& ctx);
    bool shared_overlap_ = true;
    void log(const std::string& s) const;

    // ---- the block route's helpers (core.cpp)
    /// The byte {offset, length} of pack op `idx` of `lt.pool` (from "pool") or `lt.consts`
    /// ("consts"): a band-law (std_perm) projection, length = nch * chunk_bytes.
    std::pair<size_t, size_t> op_region(const LayerType& lt, const std::string& from, size_t idx) const;
    /// The consts tensor whose name ends in `suffix`, with the layer index filled in.
    std::string const_tensor(const LayerType& lt, const std::string& suffix, int layer) const;
    /// One GEMM step over x [T, K] (f32 row-major): tile, upload, run, download y as [T, N].
    /// `out` is grown if it is short and then fully overwritten; pass a buffer that lives
    /// across layers, so the 12 MB the widest GEMM returns is allocated once, not 40 times
    /// a block.
    void gemm(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer,
              std::vector<float>& out);
    /// The same dispatch without the transpose: y stays [N, T] in the output buffer and the
    /// mapping is returned, so a caller that is going to slice the output can transpose
    /// straight into its own arrays. Valid until the next GEMM on the same buffer.
    const float* gemm_run(const Step& s, const float* x, size_t T, size_t K, size_t N, int layer);
    /// The tail (final norm, lm_head) for one residual row into logits_host_.
    void tail_logits(const float* row);
    void softcap_logits();                  ///< the manifest's final_logit_softcapping, in place
    /// Host-side shuttle of one token's `act_bytes` slice between a GLOBAL
    /// T-wide scratch buffer (`wide`, e.g. "gact") and an ordinary T=1
    /// per-layer scratch buffer (`scratch1`, e.g. "act").
    /// Move one token's slice between the T-wide scratch and a layer's own `act`.
    /// `region_bytes` limits it to [region_off, +region_bytes) of the slice; 0 moves all of it.
    void shuttle_buf(xrt::bo& wide, xrt::bo& scratch1, size_t token, size_t act_bytes, bool wide_to_scratch,
                     size_t region_off = 0, size_t region_bytes = 0);
    /// Stage 2.5 Gate B: the dense route's attention on the host (see
    /// host_attn_on_). y_qkv3 is the fused projection's [n_qkv3, T] output;
    /// fills og [T, qw] and the layer's KV cache rows [pos_, pos_+T).
    void host_attn_layer(int l, const std::vector<float>& y_qkv3, size_t T, std::vector<float>& og);
    /// out[t,:] = x[t,:] / sqrt(mean(x[t,:]^2) + eps) * w[:], reduction and
    /// the final multiply both in fp64. w is bf16 (hidden elements).
    /// groups > 1 splits each row into equal groups and RMSes each separately
    /// (K2's GroupRMSNorm, the LN_GROUPS=2 `ln` kernel's semantics); groups = 1
    /// is bit-identical to the classic whole-row form.
    static void rmsnorm_host(const std::vector<double>& x, size_t T, size_t hid,
                             const std::vector<uint16_t>& w_bf16, double eps, std::vector<float>& out,
                             size_t groups = 1);
    /// The same norm, for a weight already dequantised to f32 (the sandwich route's two extra
    /// norms, read straight from the file by tensor name rather than from packed consts bytes).
    static void rmsnorm_host(const std::vector<double>& x, size_t T, size_t hid,
                             const std::vector<float>& w_f32, double eps, std::vector<float>& out,
                             size_t groups = 1);
    /// [T,K] fp32 -> bf16, pre-tiled into [K,T] "k,n" order (K_TILE=64, MAC 8x8, tile_n 32)
    /// -- the layout gemm_q4_prefill.py streams its activation in.
    static void tile_gemm_x(const std::vector<float>& x_tk, size_t T, size_t K, std::vector<uint16_t>& out);
    /// The scalar original of tile_gemm_x, kept only as the reference host::tile_x is checked against.
    static void tile_gemm_x_reference(const std::vector<float>& x_tk, size_t T, size_t K, std::vector<uint16_t>& out);
    /// One dense layer of the route (0167/#32): entry RMSNorm -> GEMM qkv3 -> the attention
    /// (T dxB dispatches, or the products when the set declares attn_block.prep) -> GEMM o ->
    /// residual + post-attn RMSNorm -> GEMM gate, up -> host SwiGLU -> GEMM down -> residual.
    /// `xres` is T*hidden fp64, updated in place; t_real (0 = T) is how many of the T are real.
    /// `stages` picks which of the three parts run -- the qkv3 GEMM (into *y_io), the attention
    /// (*y_io -> *og_io, at position pos_) and the rest (*og_io -> xres) -- so a layer-major
    /// prompt can run each over every block in turn; all three (the default) keep both local.
    static constexpr int kStageQkv = 1, kStageAttn = 2, kStageRest = 4, kStageAll = 7;
    void step_gemm_block_layer(int l, std::vector<double>& xres, size_t T, size_t t_real = 0, int stages = kStageAll,
                               std::vector<float>* y_io = nullptr, std::vector<float>* og_io = nullptr);
    /// step_gemm_prompt for the dense kind: the whole prompt through each layer, stage by stage
    /// (every block's qkv3 GEMM, then every block's attention in order, then the rest), so a
    /// layer pays its two context switches -- GEMM to attention and back -- once, not per block.
    void step_gemm_prompt_dense(const std::vector<int>& ids, bool want_logits);
    /// Whether the dense layer-major schedule runs: every layer the dense kind, and
    /// OFLM_OPEN_DENSE_LAYER_MAJOR (default: on where every layer's attention is the NPU
    /// products with Gemma 4's qkvnorm_rope host half, the only family gated on it; 1 forces it
    /// for the other dense families, 0 turns it off) and OFLM_OPEN_LAYER_MAJOR not 0.
    bool dense_layer_major_ok() const;
    /// The MoE kinds' half of layer_major_ok().
    bool moe_layer_major_ok() const;
    /// The dense route's attention as the two NPU products (OPEN-PREFILL-ATTN), for a layer
    /// whose attn_block.prep is "qknorm_rope": y_qkv3 [n_qkv3, T] in, og [T, qw] out, the
    /// layer's KV rows [pos_, pos_ + t_real) written on the host and synced to the device.
    void dense_attention_block(int l, const std::vector<float>& y_qkv3, size_t T, size_t t_real, std::vector<float>& og);
    /// One NPU job of a pipeline(): the kernel, its arguments, the output synced back before
    /// the job's post, and the job whose post its inputs come from (-1: none).
    struct PipeJob {
        Kern* k = nullptr;
        std::vector<std::string> args;
        std::string out;
        size_t out_bytes = 0;
        long dep = -1;
        const char* tag = "";    ///< the step it is, for OFLM_OPEN_PIPE_LOG's table
    };
    /// OFLM_OPEN_PIPE_LOG: per step, the host's stage / post time and how long it waited on the NPU
    /// (elapsed is start() to the wait's return, so it includes any host work done meanwhile)
    struct PipeStat {
        size_t n = 0;
        double stage_ms = 0, post_ms = 0, blocked_ms = 0, elapsed_ms = 0;
    };
    std::map<std::string, PipeStat> pipe_stats_;
    bool pipe_log_ = false;
    /// The jobs in order, one run outstanding: job j + 1's inputs are staged while j runs and
    /// j's outputs read while j + 1 runs, unless j + 1 reads what post(j) writes (dep == j),
    /// when the two take turns. Neighbours alternate "#1" twins of their buffers. The host's
    /// time blocked on the NPU, submits included, adds to wait_ms.
    void pipeline(int l, const std::vector<PipeJob>& jobs, const std::function<void(size_t)>& stage,
                  const std::function<void(size_t)>& post, double& wait_ms);
    /// Whether step_gemm_prompt_dense runs dense_layer_staged: the dense layer-major schedule
    /// with every layer's attention the NPU products, and OFLM_OPEN_STAGE_MAJOR not 0.
    bool dense_staged_ok() const;
    /// The dense layer-major prompt's layer l, step-major (OFLM_OPEN_STAGE_MAJOR): the qkv3
    /// GEMM over every block with each block's attention host half after it, the attention
    /// products over every (block, kv head), then o, up, gate and down over the blocks in pairs,
    /// each through pipeline(). Every block sees step_gemm_block_layer's operations on the
    /// same data, so the bits are the same; x[b] is block b's residual, updated in place.
    void dense_layer_staged(int l, std::vector<std::vector<double>>& x, size_t B, size_t T, size_t N, size_t pos0);
    /// Stage 2.6 Gate B: one decode step on the host route (see
    /// host_attn_decode_on_). The layer = step_gemm_block_layer at T=1 with
    /// host attention forced; the residual rides the xres global between
    /// steps exactly as the NPU route's does, and the KV rows are the same
    /// bf16 cache rows, so the routes can switch mid-stream either direction.
    void step_host_decode(int token, const float* x, bool want_logits);
    /// The route a step at the current position takes (internal convenience).
    inline bool decode_step_is_host() const { return decode_route_at(static_cast<size_t>(pos_ < 0 ? 0 : pos_)) == "host"; }
    /// Gemma 4's block (kind gemma4, OPEN-PREFILL-G4): every layer's GEMMs on the NPU, attention and the per-layer
    /// inputs' elementwise stages on the host. ple is [T, layers * dim], the block's per-layer inputs.
    void step_block_gemma4(const std::vector<int>& ids, size_t t_real, bool want_logits);
    void gemma4_layer(int l, std::vector<double>& xres, size_t T, size_t t_real, const std::vector<float>& ple);
    void ple_block(const std::vector<int>& ids, const std::vector<double>& xres, size_t T, std::vector<float>& out);
    /// The MoE families' block (kinds linear / full): xres as f32 [T, hidden].
    void step_block_moe(const std::vector<int>& ids, size_t t_real, bool want_logits);
    /// The shared expert over a whole block: up|gate then down as GEMMs, silu and the
    /// sigmoid gate on the host, added into res [T, hid] in place.
    /// The FFN over a block as two GEMMs -- up|gate, then down -- with silu(g) * u on the host
    /// between them, added into `res`. With `gate_w` it is the 35B's shared expert (each real
    /// token's output scaled by sigmoid(xm . gate_w)); without, Qwen3.5's dense FFN.
    void ffn_block(int l, const std::vector<Step>& prog, size_t ff, const float* xm, float* res, size_t T,
                   size_t t_real, const std::vector<float>* gate_w);
    /// A linear-attention layer of the block route, everything up to the MoE: GEMM qkv|z
    /// -> host DeltaNet (state in place through t_real tokens) -> GEMM out -> residual,
    /// norm, router -> the shared expert. `xres` is THIS block's T rows; the router's
    /// output lands in moe_ at row `row0`. The DeltaNet state is read off the device only
    /// on the layer's `first` block and written back only on its `last`: in between the
    /// host map is the only thing that touches it. The MoE itself is block_layer_moe().
    void block_layer_linear(int l, float* xres, size_t T, size_t t_real, size_t row0, bool first, bool last);
    /// A full-attention layer: GEMM q|k|v|gate -> host attention over the KV rows (rows
    /// [pos0, pos0 + t_real) written) -> GEMM o -> the same tail. `pos0` is the block's
    /// first position, which is pos_ on the block-major route and pos_ + row0 on the
    /// layer-major one; the cached rows below it are pulled off the device on `first` only.
    void block_layer_full(int l, float* xres, size_t T, size_t t_real, size_t pos0, size_t row0, bool first);
    /// One GEMM step over B blocks: block b + 1 runs on the NPU while post(b, [N, T] y) runs on the host.
    /// `slot` names the StepTiming::gemm_stage it adds to. `raw`: a bfp16 step hands post the c-tiled y itself
    /// (bfp16_c_row reads it), not token rows. `before_last_post` runs once the last GEMM is done. `y_dev`: block b's
    /// y stays on the device in the global y_dev[b] and nothing reads it back (post is not called).
    void gemm_phase(int l, const Step& s, size_t B, size_t T, size_t K, size_t N,
                    const std::function<const float*(size_t)>& prep,
                    const std::function<void(size_t, const float*)>& post, int slot = -1, bool raw = false,
                    const std::function<void()>& before_last_post = nullptr,
                    const std::vector<std::string>* y_dev = nullptr);
    /// OPEN-PREFILL-BFP16-FFN: gate|up then down from H per block; one H buffer, as down(b) ends before gate|up(b + 1)
    void glu_phase(int l, const Step& gu, const Step& dn, size_t B, size_t T, size_t hid,
                   const std::function<const float*(size_t)>& prep,
                   const std::function<void(size_t, const float*)>& post);
    /// The attn_fa route over the whole prompt: host or attn_fa attention, each GEMM step over every block.
    void step_gemm_prompt_fa(const std::vector<int>& ids, bool want_logits);
    void layer_fa_staged(int l, std::vector<double>& xres, size_t B, size_t T, size_t N, size_t pos0);
    /// attn_fa's per-block Q / O (and with a prep stream its table / qkv y) for at least B blocks.
    void ensure_af_blocks(size_t B);
    /// Decide whether the prompt's blocks go through attn_fa's prep stream and, if so, write each block's table and records.
    void prep_setup(size_t B, size_t T, size_t N, size_t pos0);
    /// block_layer_linear / block_layer_full over all B blocks, same arithmetic per block, steps reordered.
    void layer_linear_staged(int l, float* xres, size_t B, size_t T, size_t N);
    void layer_full_staged(int l, float* xres, size_t B, size_t T, size_t N, size_t pos0);
    /// Block b's residual, post-norm and router after the out / o GEMM, into moe_ at row b * T.
    void staged_tail(int l, size_t b, size_t T, size_t N, const float* y, float* xres);
    /// ffn_block's two GEMMs as two phases over the layer's rows; a dense FFN writes the output into xres.
    void ffn_staged(int l, const std::vector<Step>& prog, size_t ff, float* xres, size_t B, size_t T, size_t N,
                    const std::vector<float>* gate_w);
    /// The routed experts for whatever the layer's attention half staged in moe_: the
    /// token-batched kernel over rows [0, t_real) of `rows`, or mx one token at a time.
    /// `xres` (rows * hidden) is overwritten with the layer's output.
    void block_layer_moe(int l, size_t rows, size_t t_real, float* xres);
    /// The MoE block for one token on the sequential kernel (lx1 / ax1): xm, the router
    /// record and the residual into `act`, route + run, the new residual out of `xres`.
    void moe_token(int l, const float* xm, const float* res, const float* probs, const int32_t* idx, const float* w,
                   float* out);
    /// The routed experts over the whole block on the token-batched kernel (OPEN-MOE-BATCH):
    /// xm / res [T, hid], the router's idx / w [T, topk] for the first t_real tokens; out [T, hid]
    /// = res + the weighted expert outputs (padding rows carried as res).
    void moe_block(int l, const float* xm, const float* res, const int32_t* idx, const float* w, size_t T, size_t t_real,
                   float* out);
    /// The full-attention layer's attention over the block as GEMM dispatches (OPEN-PREFILL-ATTN):
    /// per kv head, the group's queries against the window's K rows for the scores, the row
    /// softmax on the host, then against the V rows. Q [T, nh*hd] as attention_prep leaves it,
    /// kv the layer's cache with the block's rows already written; og [T, nh*hd] out, gated by
    /// sigmoid(gate) -- or ungated when gate is null (a dense layer).
    void attention_npu(int l, const host::AttnGeom& g, const float* Q, const float* gate, const uint16_t* kv,
                       size_t kv_row_elems, float* og);
    /// The attn_fa256 stream for a window that ends at `rows`, or null when the set has none or the cache is shorter.
    const std::string* fa256_tier(int l, size_t rows);
    /// The block's attention as one attn_fa256 dispatch; the block's cache rows must already be on the device.
    void attention_fa256(int l, const host::AttnGeom& g, const float* Q, const float* gate, float* og);
};

}  // namespace open_qwen36
