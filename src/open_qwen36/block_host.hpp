/// \file block_host.hpp
/// \brief The block prefill's host stages: what runs on the CPU between the
///        GEMM dispatches of a 256-token block (OPEN-PREFILL-BATCH).
///
/// The 35B's DeltaNet recurrence, its attention over the KV rows and its
/// router are all on the host in the block route; the kernels do the
/// projections (whole-array GEMMs) and, one token at a time, the MoE block.
/// Every function here is the numpy reference open_kernels/model/replica_block.py
/// written out in C++ over T tokens with the state carried through the first
/// t_real of them: the kernels keep the conv state and the KV rows in bf16, so
/// those are rounded exactly as the device would; everything else accumulates
/// in double. block_host_test.cpp holds these to that reference's fixture.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "open_qwen36/bfp16.hpp"

namespace open_qwen36 {
namespace host {

/// out[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w, rows of d.
void rmsnorm_rows(const float* x, size_t T, size_t d, const float* w, double eps, float* out);
/// y [N, T] row-major (the GEMM's own output order) -> out [T, N].
void transpose(const float* y, size_t N, size_t T, float* out);

/// One column range of a GEMM's output and where it goes: columns [off, off + width) of
/// y [N, T] land in dst as [T, width].
struct TransposePart {
    float* dst = nullptr;
    size_t off = 0, width = 0;
};
/// y [N, T] transposed straight into the ranges the caller is going to read it as, so a
/// fused projection needs no [T, N] copy in between. The ranges may not overlap.
void transpose_parts(const float* y, size_t T, const TransposePart* parts, size_t n_parts);
/// x [T, K] fp32 -> the GEMM's tiled bf16 activation layout ([K, T] "k,n" order, 64 x 32
/// tiles of 8 x 8 MAC sub-tiles, gemm_q4_prefill.py); out holds K * T bf16 bits.
void tile_x(const float* x, size_t T, size_t K, uint16_t* out, size_t tk = 64);
/// The same ranges out of a token-major y [T, N] (a GQP_YT GEMM, OPEN-GEMM-T2): row copies.
void split_rows(const float* y, size_t T, size_t N, const TransposePart* parts, size_t n_parts);
/// OPEN-HADAMARD: each `block`-wide run of each row of x [T, K] becomes H(signs * run) / sqrt(block) in place.
void hadamard_rows(float* x, size_t T, size_t K, size_t block, const float* signs);
/// hadamard_rows on a copy of x then tile_x, bit-identical, without the copy.
void hadamard_tile_x(const float* x, size_t T, size_t K, size_t block, const float* signs, uint16_t* out,
                     size_t tk = 64);
/// hadamard_tile_x of h = silu(g) * u, u = ug[t * ld + j], g = ug[t * ld + ff + j].
void hadamard_tile_swiglu(const float* ug, size_t T, size_t ff, size_t ld, size_t block, uint16_t* out, size_t tk);
/// The two above as the GQP_XBFP GEMM's bfp16ebs8 activation tiles (128-k x 32-token, 4608 B each).
void hadamard_tile_x_bfp(const float* x, size_t T, size_t K, size_t block, const float* signs, uint8_t* out);
void hadamard_tile_swiglu_bfp(const float* ug, size_t T, size_t ff, size_t ld, size_t block, uint8_t* out);
/// The gated FFN in two halves, so the first can run while the up projection does:
/// act[i] = silu(gate[i]) or gelu_tanh(gate[i]) in fp64, over n elements in any layout ...
void act_fp64(const float* gate, size_t n, bool gelu_tanh, double* act);
/// ... and h = act * up rounded to fp32, from both as the GEMM wrote them ([K, T]), straight
/// into tile_x's layout for the down projection: tile_x over the [T, K] h, bit for bit,
/// without the two transposes or h itself.
void act_tile(const double* act, const float* up, size_t T, size_t K, uint16_t* out);
/// A sandwich join a token row at a time (Gemma): res = x + rms(y) * w_post, rounded to fp32
/// before it joins, and, where w_next is given, next = rms(res) * w_next -- the reductions and
/// products the separate rmsnorm and residual passes make, in their order, so the same bits.
/// Each row of `hid` splits into `groups` norm groups.
void sandwich_rows(const float* y, const double* x, size_t T, size_t hid, size_t groups, const float* w_post,
                   const float* w_next, double eps, double* res, float* next);

/// OPEN-PREFILL-BFP16, gemm_bfp16's operands (bfp16.hpp). x [T, K] fp32 -> the A operand, T * K / 8 * 9
/// bytes. T a multiple of m * rows, K of k.
void bfp16_pack_a(const float* x, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out);
/// OPEN-PREFILL-BFP16-QKV: the 3 K-wide A operand [hi | lo | hi] of x, lo = x - the hi encoding's value; against a
/// [hi | hi | lo] weight the product is hi.hi + lo.hi + hi.lo
void bfp16_pack_a_split3(const float* x, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out);
/// The kernel's c-tiled fp32 output of an M x N product -> y [n_real, M] (the q4 GEMM's own [N, T] order).
void bfp16_untile_c(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t n_real, float* y);
/// ... -> y [rows, n_real], token rows: the first `rows` of the M, the first n_real of the N (padding dropped).
void bfp16_rows_c(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t rows, size_t n_real, float* y);
/// bfp16_rows_c into the ranges the caller reads them as: columns [off, off + width) of each of the first `rows`
/// rows land in dst as [rows, width], as transpose_parts does from [N, T]. Every off and width a multiple of t.n.
void bfp16_rows_parts(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t rows, const TransposePart* parts,
                      size_t n_parts);
/// ... into token rows: out [M, n_real], every one of the M rows.
inline void bfp16_untile_rows(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t n_real, float* out) {
    bfp16_rows_c(c, M, N, t, M, n_real, out);
}
/// Token row r's columns [ct n, ct n + n) of a c-tiled M x N output: a stage reading y once needs no untiled copy
inline const float* bfp16_c_row(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t r, size_t ct) {
    return c + bfp16_c_offset(r, ct * t.n, M, N, t);
}
/// act_tile for the bfp16 route: act (act_fp64 of the gate) and up, both c-tiled T x K outputs, give
/// h = act * up rounded to fp32, encoded as the down projection's A operand -- bfp16_pack_a of the [T, K] h,
/// byte for byte, without untiling either input or holding h.
void act_bfp16_a(const double* act, const float* up, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out);
/// act_fp64 and act_bfp16_a in one pass with the act in fp32 on the vector unit, for the bfp16 route only,
/// whose A operand keeps eight bits of each value: h = gelu_tanh(gate) * up from the c-tiled gate and up,
/// gelu_tanh(g) = g / (1 + exp(-2z)) with z = sqrt(2/pi) (g + 0.044715 g^3) -- 0.5 g (1 + tanh z) without
/// its cancellation at large negative g -- and exp good to about an ulp. An encoded mantissa differs from
/// act_bfp16_a's by at most one, and only where h sits on a rounding boundary.
void gelu_bfp16_a(const float* gate, const float* up, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out);

struct DeltaGeom {
    bool conv_f32 = false; ///< FP32 history; legacy BF16 is the default
    bool key_head_tiled = false; ///< modulo mapping; manifests select grouped for legacy exports
    size_t T = 0, t_real = 0, hid = 0;
    size_t key_heads = 0, value_heads = 0, head_dim = 0, taps = 0;
    size_t lanes = 0;       ///< columns of the packed alpha / beta projection (the value heads, padded)
    size_t s_rows = 0;      ///< rows of one head's S in the state buffer (head_dim real, the rest zero)
    double eps = 1e-6;      ///< the gated norm's eps
    /// OPEN-GEMM-T2-AB: alpha / beta logits from the GEMM, token t's at ab + t * ab_ld as ab_planes
    /// planes of [ab_lanes alpha | ab_lanes beta] that sum to them; null = the host's own Wa / Wb products
    const float* ab = nullptr;
    size_t ab_ld = 0, ab_planes = 0, ab_lanes = 0;
};

/// What one verify block's DeltaNet produced per token, enough to put the layer's state back
/// to any prefix of it (OPEN-SPEC-VERIFY). The block-start state is in here too: a rollback
/// replays forwards from it, so it is the tape's business to keep it rather than the caller's.
struct DeltaTape {
    bool conv_f32 = false;             ///< the history format of the recorded block
    bool key_head_tiled = false;        ///< must match the mapping used to record the block
    std::vector<float> conv_state0_f32;
    std::vector<uint16_t> conv_state0;  ///< [taps-1, nch] bf16: the conv state the block started from
    std::vector<float> S0;              ///< [value_heads, s_rows, head_dim]: the S it started from
    std::vector<float> key;             ///< [t_real, key_heads * head_dim], normed (phase 1's k)
    std::vector<float> val;             ///< [t_real, value_heads * head_dim]
    std::vector<float> decay, beta;     ///< [t_real, value_heads] each
    size_t t_real = 0;                  ///< tokens the block ran: the largest k a rollback takes
};

/// The linear-attention layer's middle over a block. qkv [T, 2*key_w + vw] and z [T, vw]
/// are the fused projection's outputs (pre-activation), xn [T, hid] the normed layer
/// input; convw [taps, nch], Wa / Wb [hid, lanes], A / dtb [value_heads], nw [head_dim].
/// conv_state [taps-1, nch] (bf16) and S [value_heads, s_rows, head_dim] (f32) are the
/// layer's state, updated in place through the first t_real tokens. og [T, vw] out
/// (zero past t_real). phase_ms, if given, gets the two halves' wall time: the
/// per-token one then the delta rule. tape, if given, records what deltanet_rollback needs.
void deltanet_block(const DeltaGeom& g, const float* qkv, const float* z, const float* xn, const float* convw,
                    const float* Wa, const float* Wb, const float* A, const float* dtb, const float* nw,
                    void* history, float* S, float* og, double* phase_ms = nullptr,
                    DeltaTape* tape = nullptr);

/// The layer's DeltaNet state after the first `k` tokens of the block `tape` came from: what
/// a decode that had stopped at the accepted prefix would have left (OPEN-SPEC-VERIFY). The
/// recurrence cannot be run backwards, so this restores the state the block STARTED from -- in
/// the tape, which is why it holds it -- and replays k of the tape's tokens, k rank-1 updates
/// per head and no projection. `qkv` is the same pointer the block was given (the conv window
/// is k of its rows). conv_state and S are overwritten.
///
/// The other two pieces of state need no function. A full-attention layer's KV rows are written
/// per token from that token's own k / v, so rows [pos0, pos0 + k) are already what k sequential
/// tokens would have written and rolling back is moving the position; and the rows past them are
/// read by nothing until a later block overwrites them.
void deltanet_rollback(const DeltaGeom& g, const DeltaTape& tape, size_t k, const float* qkv,
                       void* history, float* S);

struct AttnGeom {
    size_t T = 0, t_real = 0, nh = 0, kvh = 0, hd = 0, rot = 0;
    size_t pos0 = 0;        ///< the block's first position (and KV row)
    double eps = 1e-6;      ///< the q / k norms' eps
    // Gemma 4's attention (attention_prep / softmax_chunk); the defaults are every other family's
    double scale = 0;       ///< the score scale folded into Q; 0 = 1 / sqrt(hd)
    size_t pair = 0;        ///< the rotation's pair distance (dim i turns with i + pair); 0 = rot / 2
    size_t window = 0;      ///< a sliding window's rows: position p reads rows (p - window, p]; 0 = all
    bool vnorm = false;     ///< a weightless RMSNorm on V before it is cached
    bool rope_il = false;   ///< interleaved rope pairs (2i, 2i + 1) -- llama.cpp's NORM layout;
                            ///< false = half-split (i, i + rot/2), everything before this shipped
    bool kv_pair = false;   ///< cache planes [K hi, K lo, V hi, V lo]
    /// M-RoPE (Qwen3-VL / Qwen3.5 / Qwen3.6 with an image in the prompt): row t of the block
    /// turns by the (t, h, w) position at mpos[3 t..3 t + 2] instead of pos0 + t; pair i takes
    /// its axis from msec (config.json mrope_section) as pools::build_ptab_record does.
    /// nullptr = the plain position on every axis.
    const int64_t* mpos = nullptr;
    const int* msec = nullptr;
    bool mrope_il = false;  ///< mrope_interleaved: pairs i % 3 = 1 / 2 below 3 * section take h / w
};

/// The axis (0 t, 1 h, 2 w) rotary pair i takes under M-RoPE; pools::build_ptab_record's rule.
inline int mrope_axis(size_t i, const int* section, bool interleaved) {
    if (!section) return 0;
    if (interleaved) {
        const int a = static_cast<int>(i % 3);
        return (a != 0 && i < 3 * static_cast<size_t>(section[a])) ? a : 0;
    }
    const size_t s0 = static_cast<size_t>(section[0]), s1 = s0 + static_cast<size_t>(section[1]);
    return i < s0 ? 0 : (i < s1 ? 1 : 2);
}

/// The first cached row any query of the block reads: 0, or pos0 + 1 - window under a window.
inline size_t attn_first_row(const AttnGeom& g) {
    return g.window && g.pos0 + 1 > g.window ? g.pos0 + 1 - g.window : 0;
}

struct G4AttnGeom {
    size_t T = 0, t_real = 0, nh = 0, kvh = 0, hd = 0, rot = 0;
    size_t pos0 = 0;        ///< the block's first position (and KV row)
    size_t window = 0;      ///< sliding window in rows, 0 = every earlier row
    double eps = 1e-6;
    bool kv_bfp = false;    ///< round the written K / V rows to the 8-bit cache's values (kvbfp_host.hpp)
};

/// Which attention a Gemma 4 block takes: mode 0 the host's, 1 fa_wide, 2 automatic -- the host's while the block ends at
/// or before `after` tokens, fa_wide past that, and never fa_wide on a model without per-layer inputs (the 12B).
inline bool gemma4_use_wide(int mode, bool has_ple, size_t block_end, size_t after) {
    return mode == 1 || (mode == 2 && has_ple && block_end > after);
}

/// Gemma 4's attention over a block (OPEN-PREFILL-G4): q [T, nh*hd], k / v [T, kvh*hd] are the projections' outputs,
/// qn / kn [hd]. q and k are RMS-normed with their weights, v without one; the first rot/2 pairs (i, i + hd/2) turn at
/// pos * inv_freq[i]; scores are unscaled, causal, and cut to `window` rows when it is non-zero. k and v are cached
/// as bf16 rows [K_t | V_t] of kv_row_elems at rows [pos0, pos0 + t_real). k == nullptr is a KV-shared layer: kv
/// already holds every row it reads, the block's included. og [T, nh*hd] out, zero past t_real.
void gemma4_attention(const G4AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                      const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, float* og);

/// OPEN-PREFILL-ATTN-WIDE: gemma4_attention's host half when fa_wide computes the scores and values: the block's K / V
/// cache rows as gemma4_attention writes them (k == nullptr: a shared layer, nothing written), and its q rows normed and
/// rotated the same way, as bf16 [T, nh*hd] in dq (rows past t_real zero).
void gemma4_attention_prep(const G4AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                           const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, uint16_t* dq);

/// The full-attention layer's middle over a block. q / gate [T, nh*hd], k / v [T, kvh*hd]
/// are the fused projection's outputs; qn / kn [hd]; inv_freq [rot/2]. kv is the layer's
/// cache: rows of kv_row_elems bf16, [K_t | V_t] each kvh*hd wide, rows [0, pos0) valid on
/// entry and [pos0, pos0 + t_real) written. og [T, nh*hd] out: the gated attention
/// output (zero past t_real).
/// AVX2/FMA host attention helpers (OPEN-PREFILL-HOST-ATTN), kept here so core.cpp keeps its compile flags.
/// scores_f32 writes (q . K[r]) * scale for r < n and returns the maximum; exp_sum_f32 overwrites the scores with
/// exp(s - mx) and returns their fp64 sum; axpy_f32 is out += a v over n (a multiple of 8).
float scores_f32(const float* K, size_t stride, const float* q, size_t hd, size_t n, float scale, float* s);
double exp_sum_f32(float* s, size_t n, float mx);
void axpy_f32(float* out, float a, const float* v, size_t n);
/// The app's greedy (Sampler::sample_greedy) over one row: logits rounded to bf16 (nearest even, subnormals to zero),
/// the lowest id on a tie.
int argmax_bf16_row(const float* p, size_t n);

void attention_block(const AttnGeom& g, const float* q, const float* k, const float* v, const float* gate,
                     const float* qn, const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems,
                     float* og);

/// Y [T, N] = X [T, K] W^T for W [N, K] (rows of dot products), all f32; K a multiple of 8.
void matmul_nt(const float* W, size_t N, size_t K, const float* X, size_t T, float* Y);

/// The host half of the block attention when its products run on the NPU (OPEN-PREFILL-ATTN):
/// what attention_block does before its products and nothing after. Q [T, nh*hd] fp32 out,
/// normed and roped with 1/sqrt(hd) folded in (a power of two at every head dim here, so the
/// bf16 the kernel sees rounds exactly as the unscaled value would); the block's k / v normed,
/// roped and written to the cache rows [pos0, pos0 + t_real) in bf16. Rows of Q past t_real are zero.
/// A null qn / kn skips that norm (a family with no q/k norm, prep "rope"). g.scale, g.pair and
/// g.vnorm give Gemma 4's unit score scale, its proportional rotation (rot / 2 pairs at distance
/// hd / 2 on the global layers) and its weightless V norm.
void attention_prep(const AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                    const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, float* Q);

/// rows [n, k] bf16, `stride` elements apart (the cache's K or V half), as the GEMM's tiled B for
/// B = rows^T [k, n] -- tile_x's layout from a bf16 source. Rows at or past n_real read as zero;
/// n a multiple of 32, k of 64.
void tile_rows_as_bt(const uint16_t* rows, size_t stride, size_t n_real, size_t n, size_t k, uint16_t* out);
/// rows [k, n] bf16, `stride` apart, as the tiled B for B = rows itself. Rows past k_real read as zero.
void tile_rows_as_b(const uint16_t* rows, size_t stride, size_t k_real, size_t k, size_t n, uint16_t* out);

/// One window chunk of the causal row softmax, with the running (max, sum) carried across chunks:
/// s [M, L] fp32 scores whose column 0 is window row c0; row r's query sits at pos[r], so columns
/// c0 + j > pos[r] are masked, and under a sliding window (window > 0) so are c0 + j <= pos[r] - window. Writes p [M, L] bf16 = exp(s - m_new) (zero where masked), scales
/// acc [M, hd] and l [M] by exp(m_old - m_new), and folds the bf16-rounded p into l -- what the
/// kernel will multiply is what the denominator counts. Start with m = -inf, l = 0, acc = 0.
void softmax_chunk(size_t M, size_t L, size_t hd, size_t c0, const float* s, const size_t* pos, float* m, float* l,
                   float* acc, uint16_t* p, size_t window = 0);
/// softmax_chunk of s = hi + lo (each [M, L]), the f32 sum taken as each score is read, never stored
void softmax_chunk_sum(size_t M, size_t L, size_t hd, size_t c0, const float* hi, const float* lo, const size_t* pos,
                       float* m, float* l, float* acc, uint16_t* p, size_t window = 0);

/// The MoE router over a block: softmax of xm [T, hid] @ Wr [hid, E] into probs [T, E], the
/// top-k by probability (lowest index on a tie, as the kernel's router_fin picks) into
/// idx [T, topk], renormalised into w [T, topk].
void router_block(size_t T, size_t hid, size_t E, size_t topk, const float* xm, const float* Wr, float* probs,
                  int32_t* idx, float* w);

/// How many of the n prompt tokens at `pos` run as gt-wide blocks; the rest prefill one token
/// at a time. A block whose padding writes KV rows (`pads_cache`) must fit whole in max_ctx, so
/// a padded tail that would pass it is left to the sequential path; otherwise all n run as blocks.
size_t block_prefill_tokens(size_t pos, size_t n, size_t gt, size_t max_ctx, bool pads_cache);

/// A row-major matrix of int8 codes with one f32 scale per 32 codes of a row (Q8_0's law).
struct Q8Rows {
    size_t rows = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<float> d;
};
/// Q8Rows from f32 values, scale amax / 127 per 32, codes rounded to nearest.
Q8Rows q8_rows(const float* w, size_t rows, size_t cols);
/// The shared expert (OPEN-SHARED-HOST-Q8): res += sigmoid(xm . gw) * down(silu(g) * u), [u | g] = ug xm.
void shared_expert_q8(const Q8Rows& ug, const Q8Rows& down, const float* gw, const float* xm, float* res);
/// y = m x over the codes as they are
void q8_gemv(const Q8Rows& m, const float* x, float* y);

}  // namespace host
}  // namespace open_qwen36
