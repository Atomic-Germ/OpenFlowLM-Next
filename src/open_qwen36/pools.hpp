/// \file pools.hpp
/// \brief Pack a layer's weights out of the `.q4nx` container into the byte
///        layouts the open kernels stream, following the manifest's packing
///        plan (open_kernels/recipes/qwen36moe.py `pack_plan`).
///
/// A q4_1 source is not dequantized or requantized: the 5120-byte chunks are
/// copied verbatim, only their ORDER changes, because the AIE array streams a
/// matrix band by band rather than in the file's raster order. The laws are the
/// ones phlegm verified byte-for-byte against pools captured from OFLM's own
/// engine; open_kernels/recipes/pack.py is the same interpreter in NumPy, and
/// specs/open-engine/tests/test_pack_plan.py holds it to the frozen originals.
///
/// Ops: std_perm / std_perm_gguf (a standard [out, in] matmul tensor into 64-row band
/// order; the _gguf forms read GGUF blocks and widen the fp16 scales EXACTLY to f32),
/// A q8 source (8704-byte chunks) is accepted transparently by every q4 op and
/// re-quantized to q4_1 chunk by chunk on the way into the pool
/// (`requant_q4_1_chunks`). The two formats hold the SAME 32-row x 256-column
/// tile, so no chunk index law changes and no plan, manifest or kernel knows the
/// difference -- which is what lets the Qwen3.6-35B fine-tunes (q8 attention,
/// linear-attention and shared experts; q4_1 routed experts) and Qwen3.5's q8
/// `ssm_out_proj` run on kernels that only have a q4_1 GEMV (OPEN-PACK-PLAN).
///
/// A Q4_K source (4736-byte chunks, what OFLM 1.0.3+ writes) is accepted the same way and
/// transcoded to q4_1 (`q4k_to_q4_1_chunks`). That one is nearly free: Q4_K's scale and
/// min already have the pool's granularity and index, so only the two bf16 products
/// round (OPEN-QUANT-Q4K). Any other chunk size is refused, naming the tensor.
///
/// A projection the kernel set streams AT q8 (the manifest carries `q8_perm` instead of
/// `std_perm` for it) is not re-quantized at all: each 8704-byte container chunk is split
/// into two 16-row half-tiles of 5120 bytes -- a byte permutation, no arithmetic -- and
/// those are placed by the q8 band law (four 16-row parts per k-tile instead of two 32-row
/// halves). A container whose tensor is not q8 where the manifest says q8 is refused by
/// name: that is the check that the container agrees with the kernel set (OPEN-QUANT-Q8).
///
/// A GPT-OSS source (2560-byte chunks, 32 rows x 128 columns) is not accepted by the q4 ops
/// at all -- its file raster is a supertile rather than the plain one, so the chunk index law
/// differs as well as the geometry. It has its own op, `std_fuse`, which locates the k-tile's
/// two 128-column halves in that raster and fuses them into one pool chunk by eight byte-slice
/// copies, synthesising an all-zero chunk for a column block past the container's own width --
/// so the fuse and the pad from the container's K to the pool's are one pass (OPEN-PACK-CHUNK-FUSE).
///
/// Ops: std_perm (a standard [out, in] matmul tensor into 64-row band order),
/// std_fuse (the same band order out of half-width chunks in the supertile raster),
/// expert_stripes (routed up/gate as interleaved transposed stripes),
/// expert_down (the routed down slices), put (small weights verbatim),
/// q8_perm (the same tensor kept at q8: 16-row half-tiles in the q8 band order),
/// conv_transpose (conv1d [taps, NCH] -> [groups][taps][width]),
/// lmhead_q8 (the q8 head's 128-row supertiles) and transpose (a small
/// [rows, cols] tensor -> [cols, rows]).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "open_qwen36/manifest.hpp"
#include "open_qwen36/weight_file.hpp"

namespace open_qwen36 {
namespace pools {

/// One op of a plan into `dst` (a buffer of `dst_bytes`).
void apply(const PackOp& op, const WeightFile& m, int layer, uint8_t* dst, size_t dst_bytes, size_t chunk_bytes);
/// The byte ranges of a `bytes`-long buffer that none of `ops` writes, which the caller zeroes: the
/// row groups no op covers when every op is a whole-group bfp16_gemm; otherwise all of it.
std::vector<std::pair<size_t, size_t>> unwritten(const std::vector<PackOp>& ops, size_t bytes);

/// `nch` q8 chunks (8704 B each) -> `nch` q4_1 chunks (5120 B each), block for block, in
/// the SAME chunk order (both formats are 32 rows x 256 K, so no permutation happens here).
/// This is the one arithmetic that changes values, and every q4 pack op runs it when the
/// source tensor is q8.
/// Per 32-value block: m = the minimum rounded toward -inf in bf16, d = (max - m)/15
/// rounded toward +inf, nibble = (int)((v - m)/d + 0.5) clipped to [0, 15]. The directed
/// rounding is what makes [m, m + 15d] cover [min, max] and every value land within d/2 of
/// its reading. `recipes/pack.py requant_q4_1` is the same arithmetic in NumPy; pools_test
/// and tests/test_qwen35.py check the two on the same vectors.
void requant_q4_1_chunks(const uint8_t* src, size_t nch, uint8_t* dst);
/// `nch` q8 chunks -> `nch` q4_1 chunks holding one HALF of an exact split: with each code
/// v = 16 * hi + lo (hi = v >> 4 in [-8, 7], lo = v & 15), the "hi" chunk reads
/// d = 16 * scale, m = -128 * scale, nibble hi + 8 and the "lo" chunk d = scale, m = 0,
/// nibble lo, so hi + lo = scale * v exactly -- a q8 projection as two q4_1 ones, for a
/// kernel that reads q4_1 only (the block prefill GEMM, OPEN-PREFILL-BATCH). Both scales
/// are the q8 scale times a power of two, so bf16 holds them exactly. `recipes/pack.py
/// split_q8_q4_1` is the same in NumPy.
void split_q4_1_chunks(const uint8_t* src, size_t nch, bool hi, uint8_t* dst);
/// q8 (code * scale) or q4_1 (m + n * d) chunks, 32-row blocks major -> the bf16 GEMM pool (twin: recipes/pack.py)
void bf16_gemm_pack(const uint8_t* src, bool q8, size_t rows, size_t cols, uint16_t* dst);
/// q4_1 chunks ([rows, cols], 32-row blocks major) -> rows [row0, row0 + rows) of the B operand of gemm_bfp16, an
/// `n_total`-row weight in bfp16ebs8 (bfp16.hpp; twin: open_kernels/designs/gemm_bfp16/pack.py). Rows it does not
/// write stay as `dst` holds them: zero blocks are a zero weight.
/// glu "gate" | "up": the rows go where bfp16_glu_row puts that half (n_total = 2 ff, row0 0; OPEN-PREFILL-BFP16-FFN)
/// ksplit 3: a 3 cols-wide B operand, each row [hi | hi | lo] (OPEN-PREFILL-BFP16-QKV)
void bfp16_gemm_pack(const uint8_t* src, size_t rows, size_t cols, size_t row0, size_t n_total, uint8_t* dst,
                     const std::string& glu = "", size_t ksplit = 1);
/// Bytes `op` writes at its dst: `nch` chunks of the pool's format, or of the GEMM pool it builds.
void bfp16_dit_pack(const uint8_t* src, size_t rows, size_t cols, uint8_t* dst);

uint64_t op_bytes(const PackOp& op, size_t chunk_bytes);
/// A put / q35 const's values in the container's layout, the q35 row maps applied.
std::vector<float> const_values(const PackOp& op, const WeightFile& m, int layer);
/// `nch` Q4_K chunks (4736 B each) -> `nch` q4_1 chunks (5120 B each), in the SAME chunk
/// order. Both formats hold a 32-row x 256-column tile with one (scale, min) pair per
/// (row, 32-column group) at the SAME meta index `g*32 + r`, so nothing is re-quantized:
///   scales[8][32] uint8 @ [0, 256)     mins[8][32] uint8 @ [256, 512)
///   qs[256][16]         @ [512, 4608)  byte k*16 + r/2, even row in the low nibble
///   S[32] bf16          @ [4608, 4672) M[32] bf16 @ [4672, 4736), M already negated
///   value = S[r]*scales[g][r]*nib + M[r]*mins[g][r], which is the pool's nib*d + m
/// The transcode is the two products rounded to bf16 -- the one place values move, by at
/// most a half-ulp, 2^-8 relative -- plus a byte de-interleave of the nibbles, since the
/// pool splits rows 0-15 and 16-31 into two 2048-byte planes. `recipes/pack.py
/// q4k_to_q4_1` is the same in NumPy; pools_test and tests/test_quant_q4k.py hash the
/// same vectors (OPEN-QUANT-Q4K).
void q4k_to_q4_1_chunks(const uint8_t* src, size_t nch, uint8_t* dst);

/// Signed-nibble chunks -> q4_1, in place of the same 5120 bytes: flip bit 3 of every
/// nibble (two's complement becomes offset binary) and write min = -8 * d. Exact both
/// ways. recipes/pack.py q4_0_to_q4_1 must agree byte for byte (OPEN-PACK-Q4-0).
void q4_0_to_q4_1_chunks(const uint8_t* src, size_t nch, uint8_t* dst);
/// One container q8 chunk (8704 B: scales[256] bf16 then codes[8192] int8, 32 rows x 256 K)
/// -> its 16-row half-tile `half` (5120 B: scales[128] bf16 at [0, 256), codes[4096] int8 at
/// [256, 4352), zero pad). Rows 16*half .. 16*half+15. The container's row-block stride is
/// exactly 4096 codes, so the codes are a verbatim slice and only the scales are gathered;
/// `recipes/pack.py q8_half_tiles` is the same permutation in NumPy.
void q8_half_tile(const uint8_t* chunk, unsigned half, uint8_t* dst);
/// One Inkling 2 expert plane in band order. Shapes pad only along K.
/// IQ4_NL uses the compact 2,560-byte tile with its original lookup indices;
/// Q8_0 uses the 5,120-byte tile. Both round GGUF's block scales to BF16.
void pack_inkling2_expert(const uint8_t* src, bool iq4_nl, size_t rows, size_t cols, size_t cols_pad, uint8_t* dst);
namespace inkling2_block {
inline constexpr size_t tile_m = 16, tile_n = 96, tile_k = 32, array_cols = 8;
inline constexpr size_t decode_tile_m = 4, worker_rows = 4;
inline size_t weight_bytes(bool iq4, size_t n, size_t k, bool split_scale = false) {
    return n * (k / tile_k) * ((iq4 ? 18 : 34) + (split_scale ? 2 : 0));
}
inline size_t input_bytes(size_t m, size_t k) { return m * (k / tile_k) * (tile_k + 8) * sizeof(int16_t); }
/// Expert gate/up planes [gate | up] with paired = true put matching gate and up tiles on one core:
/// core r's bands are gate 3r, up 3r, gate 3r+1, ... (recipes/inkling2_routed.py `paired-v1`).
size_t paired_band(size_t group, size_t groups, size_t core_rows);
void pack_weights(const uint8_t* src, bool iq4, size_t n, size_t k, uint8_t* dst, bool split_scale = false,
                  bool paired = false);
void pack_input(const float* src, size_t rows, size_t m, size_t k, uint8_t* dst, bool from_fp32 = false);
void unpack_output(const float* src, size_t rows, size_t m, size_t n, float* dst);
void unpack_grouped_output(const float* src, const size_t* counts, size_t slots, size_t slot_rows,
                           size_t core_rows, size_t n, float* dst, bool paired = false);
/// Integer sums of grouped prefill (manifest prefill_expert_sums, block_expert.cc apply_int): the core keeps
/// sum[row][output] += (dot * M) >> down with M = round(scale * 2^weight shift). A row's codes are
/// round(x * 2^(shift + boost)): one shift a row, and one boost for each K tile of a pair of rows, so a tile
/// far below the row's peak keeps its bits. down = sum_shift + boost - gain, where the pair's gain is the
/// headroom of its largest possible sum below 2^31. A value is sum * 2^(sum_shift - row shift - weight shift)
/// with the gain counted in the row shift.
inline constexpr int sum_shift = 18;
/// The shift that puts the largest block scale of one GGUF expert matrix just below 2^15.
int scale_shift(const uint8_t* src, bool iq4, size_t n, size_t k);
/// m rows (tile_m a tile) as int16 codes; writes the m row shifts (0 for a zero or unused row). The header of
/// every K tile takes the weight shift in word 0 and `down` of each pair of rows in words 8 to 8 + tile_m / 2.
void pack_input_rows(const float* src, size_t rows, size_t m, size_t k, int weight_shift, uint8_t* dst,
                     int* row_shifts);
void unpack_grouped_sums(const float* src, const size_t* counts, size_t slots, size_t core_rows, size_t n,
                         const int* row_shifts, const int* weight_shifts, float* dst, bool paired = false);
void unpack_output_sums(const float* src, size_t rows, size_t m, size_t n, const int* row_shifts, int weight_shift,
                        float* dst);
}  // namespace inkling2_block
/// Q8_0 rows to 9,216-byte f32-scale logits tiles, with zero padding up to rows_pad.
void pack_q8_head_tiles(const uint8_t* src, size_t rows, size_t cols, size_t rows_pad, uint8_t* dst);
/// [rows, cols] of `elem`-byte values -> [cols, dst_rows], the columns past `rows` zeroed.
/// dst_rows == rows is the plain transpose; a wider one pads a 16-head DeltaNet's alpha /
/// beta out to dn_glue's 32-lane accumulator.
void transpose_bytes(const uint8_t* src, uint64_t rows, uint64_t cols, uint64_t elem, uint64_t dst_rows,
                     uint8_t* dst);
/// The layer's weight pool (m.pool_bytes, fully written).
void pack_pool(const Manifest& m, const LayerType& lt, const WeightFile& f, int layer, uint8_t* dst);
/// The layer's small-weight blob (lt.consts_bytes, fully written).
void pack_consts(const Manifest& m, const LayerType& lt, const WeightFile& f, int layer, uint8_t* dst);
/// The lm_head pool (m.lmhead_pool_bytes): the manifest's pack.lm_head ops.
void pack_lmhead(const Manifest& m, const WeightFile& f, uint8_t* dst);
/// A small weight (a layernorm) as bf16: the q4nx container stores it bf16, a
/// GGUF may store f32/f16 — converted exactly as the container does.
/// `div`: every value is divided by it before the one rounding to bf16 (Gemma 4's folded
/// layer_output_scale, PackOp::div_running); 1.0 is the plain conversion, byte for byte.
void pack_norm(const WeightFile& f, const std::string& name, size_t bytes, uint8_t* dst, double div = 1.0);
/// The one value of a single-element tensor (f32 / f16 / bf16), as a double.
double scalar_value(const WeightFile& f, const std::string& name);
/// A position record table: row p = [valid | nf | cos | sin] for the window's row counts
/// (stream_patch::attn_window) and these RoPE frequencies, `rows` rows of m.ptab_row.
void build_ptab(const Manifest& m, const RowGlobal& g, size_t rows, uint8_t* dst);
/// One position record at KV row `row`: [i32 valid | i32 nf | cos f32[rot/2] @512 | sin ...],
/// the rotary angle of pair i taken at pos[axis(i)]. A text token passes the same position
/// three times. `section` is Qwen3-VL's mrope_section (three counts summing to rot/2) with
/// `interleaved` (pair i takes axis i % 3 within its section); empty: every pair takes pos[0],
/// which is what build_ptab writes for row p with pos = (p, p, p). `row >= g.switch_row`
/// (Phi-3's longrope only; RowGlobal::kSwitchNever for every other family) reads
/// `g.long_inv_freq` in place of `g.inv_freq` for the whole record.
void build_ptab_record(const Manifest& m, const RowGlobal& g, size_t row, const double pos[3],
                       const std::vector<int>& section, bool interleaved, uint8_t* r);


}  // namespace pools
}  // namespace open_qwen36
