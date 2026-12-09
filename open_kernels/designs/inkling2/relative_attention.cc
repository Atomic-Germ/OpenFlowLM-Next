#include "vecmath.h"

#include <stdint.h>

#ifdef INKLING2_KV_Q8
// Quantized K/V cache (manifest kv_cache inkling2-kvq-v1): decode and verify rows only, integer QK and PV.
//
// Chunk record (32 keys, one KV head): K blocks [key tile 4][d step 16][8 d x 8 keys], V blocks
// [d tile 16][key step 4][8 keys x 8 d], BF16 scales K [block 4][32 keys] then V [block 4][32 keys] (one
// scale per 32 dims of a key), FP32 bias [row 8][head in group 3][32 keys] with -1e30 on hidden keys. A code
// is an int8, or with INKLING2_KV_KEY_BITS / INKLING2_KV_VALUE_BITS of 4 a signed nibble, the first of a
// pair in the low half of its byte.
// A static chunk (header word 8 set) lies past the relative extent of every row: its record ends after the
// scales and its bias is zero.
// A lined launch (header word 9 set; one row, at most line_chunks chunks) has the row's bias for this core's head
// in its query record, 32 FP32 a chunk from line_at: its chunk records are read up to their scales only, so a
// decode step does not write the bias into every chunk of the window again.
// A gated launch (header word 10 set; one row) hands the output projection its input: gated_output.h. This
// kernel does not read the word.
// Query record: header (word 5 head in group, word 6 rows, word 8 static chunks, word 9 lined, word 10 gated),
// FP32 sinks at +64, int16 Q [row tile 2][d step 16][4 rows x 8 d] at +128, then one FP32 power-of-two scale per
// row, then the bias lines of a lined launch, and in the record's last 2,048 bytes the factors of a gated one.
// Result: FP32 sums [row tile 2][d tile 16][4 rows x 8 d], then peak and mass per row at the BF16 layout's offsets.
namespace {
#ifndef INKLING2_KV_KEY_BITS
#define INKLING2_KV_KEY_BITS 8
#endif
#ifndef INKLING2_KV_VALUE_BITS
#define INKLING2_KV_VALUE_BITS 8
#endif
constexpr unsigned tq = 16, tk = 32, hd = 128, group = 3, blocks = 4;
constexpr unsigned key_bits = INKLING2_KV_KEY_BITS, value_bits = INKLING2_KV_VALUE_BITS;
static_assert((key_bits == 4 || key_bits == 8) && (value_bits == 4 || value_bits == 8));
constexpr unsigned k_at = 0, v_at = tk * hd * key_bits / 8, k_scale_at = v_at + tk * hd * value_bits / 8,
                   v_scale_at = k_scale_at + blocks * tk * 2, bias_at = v_scale_at + blocks * tk * 2;
constexpr unsigned q_at = 128, q_scale_at = q_at + 2 * 16 * 32 * 2;
// Eight row scales and the rest of their 64 bytes, then the lines of a lined launch
// (recipes/inkling2_attention.py LINE_AT, LINE_CHUNKS).
constexpr unsigned line_at = q_scale_at + 64;
static_assert(line_at % 64 == 0);
constexpr unsigned peak_at = tq * hd, mass_at = tq * (hd + 1);
constexpr float masked = -1.0e30f;
using Dot = aie::mmul<4, 8, 8, int16_t, int8_t>;

// The 64 codes of step `index` of a K or V plane.
template <unsigned Bits>
inline aie::vector<int8_t, 64> codes_at(const uint8_t* plane, unsigned index) {
    if constexpr (Bits == 8) return aie::load_v<64>(reinterpret_cast<const int8_t*>(plane) + index * 64);
    else return aie::load_v<32>(plane + index * 32).template cast_to<int4>().unpack();
}

// Scratch after the 16 x 32 int16 probability codes: FP32 keep per lane, BF16 scale per block and lane, then
// FP32 1 on the lanes of a row with a visible key.
constexpr unsigned keep_at = 16 * 32 * 2, scale_at = keep_at + 32 * 4, live_at = scale_at + blocks * 32 * 2;

__attribute__((noinline)) void decode_rows(const uint8_t* __restrict query, const uint8_t* __restrict kv,
                                           float* __restrict out, float* __restrict scores,
                                           uint8_t* __restrict scratch, int32_t chunk) {
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const int32_t rows = info[6], head = info[5];
    const bool fixed = info[8] != 0;
    const auto* q = reinterpret_cast<const int16_t*>(query + q_at);
    const auto* q_scale = reinterpret_cast<const float*>(query + q_scale_at);
    const uint8_t* kb = kv + k_at;
    const uint8_t* vb = kv + v_at;
    const auto* k_scale = reinterpret_cast<const bfloat16*>(kv + k_scale_at);
    const auto* v_scale = reinterpret_cast<const bfloat16*>(kv + v_scale_at);
    // A lined launch has one row: `bias + (row * group + head) * tk` is then its chunk's line.
    const auto* bias = info[9] ? reinterpret_cast<const float*>(query + line_at) + chunk * static_cast<int32_t>(tk) -
                                     head * static_cast<int32_t>(tk)
                               : reinterpret_cast<const float*>(kv + bias_at);
    auto* codes = reinterpret_cast<int16_t*>(scratch);
    auto* keeps = reinterpret_cast<float*>(scratch + keep_at);
    auto* scales = reinterpret_cast<bfloat16*>(scratch + scale_at);
    auto* lives = reinterpret_cast<float*>(scratch + live_at);
    const v32f hidden = aie::broadcast<float, 32>(-1.0e29f);
#pragma clang loop unroll(disable)
    for (int32_t rt = 0; rt * 4 < rows; ++rt) {
        // A row with no visible key in this chunk, and the unused rows of the tile, keep every bit of their
        // sums: verify passes such a row through chunks that the same token's decode never reads.
        // The one-row path reads only its own lanes of the codes, which it writes in full.
        if (rows != 1)
#pragma clang loop unroll(disable)
            for (unsigned i = 0; i < 16; ++i) aie::store_v(codes + i * 32, aie::zeros<int16_t, 32>());
        aie::store_v(keeps, aie::broadcast<float, 32>(1.0f));
        aie::store_v(lives, aie::zeros<float, 32>());
        bool any = false;
#pragma clang loop unroll(disable)
        for (unsigned b = 0; b < blocks; ++b) aie::store_v(scales + b * 32, aie::zeros<bfloat16, 32>());
        // Integer QK per scale block and key tile: scores[block][key tile][4 rows x 8 keys].
#pragma clang loop unroll(disable)
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned b = i >> 2, kt = i & 3;
            const auto* a = q + (rt * 16 + b * 4) * 32;
            const unsigned w = kt * 16 + b * 4;
            Dot dot;
            dot.mul(aie::load_v<32>(a), codes_at<key_bits>(kb, w));
#pragma clang loop unroll(full)
            for (unsigned s = 1; s < 4; ++s) dot.mac(aie::load_v<32>(a + s * 32), codes_at<key_bits>(kb, w + s));
            aie::store_v(scores + i * 32, aie::to_float<float>(dot.to_vector<int32_t>(), 0));
        }
#pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            const int32_t row = rt * 4 + r;
            if (row >= rows) break;
            accf32 sum = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
            for (unsigned b = 0; b < blocks; ++b) {
                v32f part;
#pragma clang loop unroll(full)
                for (unsigned kt = 0; kt < 4; ++kt)
                    part.insert(kt, aie::load_v<8>(scores + (b * 4 + kt) * 32 + r * 8));
                v32b hi, lo;
                split32(part, hi, lo);
                const auto scale = aie::load_v<32>(k_scale + b * tk);
                sum = aie::mac(sum, hi, scale);
                sum = aie::mac(sum, lo, scale);
            }
            // A zero bias adds nothing, so a static chunk gives the bits of the same chunk in a full record.
            const v32f offset = fixed ? aie::zeros<float, 32>() : aie::load_v<32>(bias + (row * group + head) * tk);
            const v32f s = faddN<32>(fmulN<32>(sum.to_vector<float>(), aie::broadcast<float, 32>(q_scale[row])),
                                     offset);
            const v32f peak_old = aie::broadcast<float, 32>(out[peak_at + row]);
            const v32f top = aie::broadcast<float, 32>(aie::reduce_max(s));
            if (aie::le(top, hidden).test(0)) continue;
            const v32f peak = aie::max(peak_old, top);
            const v32f p = aie::select(aie::zeros<float, 32>(), vexpN<32>(fsubN<32>(s, peak)), aie::gt(s, hidden));
            const v32f keep = vexpN<32>(fsubN<32>(peak_old, peak));
            v32b ph, pl;
            split32(p, ph, pl);
            const auto ones = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
            accf32 m = aie::mul(ph, ones);
            m = aie::mac(m, pl, ones);
            accf32 total;
            total.from_vector(fmulN<32>(aie::broadcast<float, 32>(out[mass_at + row]), keep));
            total = aie::add(total, aie::broadcast<float, 32>(aie::reduce_add(m.to_vector<float>())));
            out[peak_at + row] = peak[0];
            out[mass_at + row] = total.to_vector<float>()[0];
            aie::store_v(keeps + r * 8, keep.extract<8>(0));
            aie::store_v(lives + r * 8, aie::broadcast<float, 8>(1.0f));
            any = true;
            // Probability times the V scale of each block, as int16 codes with a power-of-two row scale.
#pragma clang loop unroll(disable)
            for (unsigned b = 0; b < blocks; ++b) {
                const auto scale = aie::load_v<32>(v_scale + b * tk);
                accf32 w = aie::mul(ph, scale);
                w = aie::mac(w, pl, scale);
                const v32f weighted = w.to_vector<float>();
                const int32_t largest = (aie::reduce_max(weighted.cast_to<int32_t>()) >> 23) & 255;
                // Codes below 2^14: the float to int16 conversion wraps at 2^15.
                const int32_t shift = 140 - largest < 126 ? 140 - largest : 126;
                const auto fixed = aie::to_fixed<int16_t>(weighted, shift);
#pragma clang loop unroll(full)
                for (unsigned s = 0; s < 4; ++s) aie::store_v(codes + (b * 4 + s) * 32 + r * 8, fixed.extract<8>(s));
                aie::store_v(reinterpret_cast<int16_t*>(scales) + b * 32 + r * 8,
                             aie::broadcast<int16_t, 8>(static_cast<int16_t>((127 - shift) << 7)));
            }
        }
        if (!any) continue;
        if (rows == 1) {
            // One row (decode): its 8 lanes of the four d tiles of a scale block share one FP step. Every lane
            // sees the operations of the loop below, so the sums have the same bits.
            v32b kh, kl;
            split32(aie::broadcast<float, 32>(keeps[0]), kh, kl);
#pragma clang loop unroll(disable)
            for (unsigned b = 0; b < blocks; ++b) {
                const auto* a = codes + b * 4 * 32;
                aie::vector<int32_t, 32> sums;
                v32f old;
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < 4; ++j) {
                    Dot dot;
                    dot.mul(aie::load_v<32>(a), codes_at<value_bits>(vb, (b * 4 + j) * 4));
#pragma clang loop unroll(full)
                    for (unsigned s = 1; s < 4; ++s)
                        dot.mac(aie::load_v<32>(a + s * 32), codes_at<value_bits>(vb, (b * 4 + j) * 4 + s));
                    sums.insert(j, dot.to_vector<int32_t>().extract<8>(0));
                    old.insert(j, aie::load_v<8>(out + (b * 4 + j) * 32));
                }
                v32b ah, al, oh, ol;
                split32(aie::to_float<float>(sums, 0), ah, al);
                split32(old, oh, ol);
                const auto scale = aie::broadcast<int16_t, 32>(reinterpret_cast<const int16_t*>(scales)[b * 32])
                                       .cast_to<bfloat16>();
                accf32 o = aie::mul(oh, kh);
                o = aie::mac(o, oh, kl);
                o = aie::mac(o, ol, kh);
                o = aie::mac(o, ah, scale);
                o = aie::mac(o, al, scale);
                const v32f next = o.to_vector<float>();
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < 4; ++j) aie::store_v(out + (b * 4 + j) * 32, next.extract<8>(j));
            }
            continue;
        }
        const auto live = aie::gt(aie::load_v<32>(lives), aie::zeros<float, 32>());
        v32b kh, kl;
        split32(aie::load_v<32>(keeps), kh, kl);
        // Integer PV per d tile; block b covers d tiles 4b to 4b + 3.
#pragma clang loop unroll(disable)
        for (unsigned dt = 0; dt < 16; ++dt) {
            const unsigned b = dt >> 2;
            const auto* a = codes + b * 4 * 32;
            Dot dot;
            dot.mul(aie::load_v<32>(a), codes_at<value_bits>(vb, dt * 4));
#pragma clang loop unroll(full)
            for (unsigned s = 1; s < 4; ++s) dot.mac(aie::load_v<32>(a + s * 32), codes_at<value_bits>(vb, dt * 4 + s));
            v32b ah, al, oh, ol;
            split32(aie::to_float<float>(dot.to_vector<int32_t>(), 0), ah, al);
            float* dest = out + (rt * 16 + dt) * 32;
            const v32f old = aie::load_v<32>(dest);
            split32(old, oh, ol);
            const auto scale = aie::load_v<32>(scales + b * 32);
            accf32 o = aie::mul(oh, kh);
            o = aie::mac(o, oh, kl);
            o = aie::mac(o, ol, kh);
            o = aie::mac(o, ah, scale);
            o = aie::mac(o, al, scale);
            aie::store_v(dest, aie::select(old, o.to_vector<float>(), live));
        }
    }
}
}  // namespace

extern "C" void inkling_attn_init(const uint8_t* __restrict query, float* __restrict out) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const bool sink = info[4] != 0;
    const auto* bias = reinterpret_cast<const float*>(query + 64);
    const auto zeros = aie::zeros<float, 32>();
    for (unsigned i = 0; i < tq * hd; i += 32) aie::store_v(out + i, zeros);
    aie::store_v(out + peak_at, sink ? aie::load_v<tq>(bias) : aie::broadcast<float, tq>(masked));
    aie::store_v(out + mass_at, aie::broadcast<float, tq>(sink ? 1.0f : 0.0f));
}

extern "C" void inkling_attn_chunk_aligned(const uint8_t* __restrict query, const uint8_t* __restrict kv,
                                           float* __restrict out, float* __restrict scores,
                                           bfloat16* __restrict probs, int32_t chunk) {
#ifdef INKLING2_ATTENTION_NULL
    return;
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const int32_t query_start = info[0], key_start = info[1] + chunk * tk;
    const int32_t key_end = info[2], window = info[3];
    if (key_start >= key_end || key_start > query_start + static_cast<int32_t>(tq) - 1 ||
        (window && key_start + static_cast<int32_t>(tk) - 1 <= query_start - window)) return;
    decode_rows(query, kv, out, scores, reinterpret_cast<uint8_t*>(probs), chunk);
}
#else

namespace {
constexpr unsigned tq = 16, tk = 32, hd = 128, rd = 16, strip = 64, group = 3;
constexpr unsigned query_words = (hd + rd) * tq;
constexpr int extent = 1024;
constexpr float masked = -1.0e30f;

using vi16 = aie::vector<int32_t, tq>;

alignas(64) const int32_t lanes[tq] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

// The singleton image runs the 16-lane exponentials on the 32-lane copy: same lanewise bits, one fewer function.
#ifdef INKLING2_EXP32
v16f exp16(const v16f& x) { return vexpN<32>(aie::concat(x, x)).extract<tq>(0); }
#else
v16f exp16(const v16f& x) { return vexpN<tq>(x); }
#endif

// 32-bit BF16 broadcast replicates pairs. Zip a vector with itself first.
v32b duplicate(const v16b& a) {
    const auto v = a.grow_replicate<32>();
    return aie::interleave_zip(v, v, 1).first;
}

v32b broadcast_lane(const v32b& doubled, unsigned lane) {
    return v32b(::broadcast_elem((v32bfloat16)doubled, lane));
}

v16f score(const bfloat16* __restrict qh, const bfloat16* __restrict ql,
           const bfloat16* __restrict k, const bfloat16* __restrict bh,
           const bfloat16* __restrict bl, unsigned key, bool relative) {
    accf16 a = aie::zeros<accfloat, tq>();
    for (unsigned base = 0; base < hd; base += tq) {
        const auto values = duplicate(aie::load_v<tq>(k + base));
#pragma clang loop unroll_count(4)
        for (unsigned lane = 0; lane < tq; ++lane) {
            const auto x = broadcast_lane(values, lane).extract<tq>(0);
            a = aie::mac(a, x, aie::load_v<tq>(qh + (base + lane) * tq));
            a = aie::mac(a, x, aie::load_v<tq>(ql + (base + lane) * tq));
        }
    }
    if (relative) {
        const unsigned off = tk - 1 - key;
        for (unsigned d = 0; d < rd; ++d) {
            const auto high = aie::shuffle_down(aie::load_v<strip>(bh + d * strip), off).extract<tq>(0);
            const auto low = aie::shuffle_down(aie::load_v<strip>(bl + d * strip), off).extract<tq>(0);
            const auto rh = aie::load_v<tq>(qh + (hd + d) * tq);
            const auto rl = aie::load_v<tq>(ql + (hd + d) * tq);
            a = aie::mac(a, rh, high);
            a = aie::mac(a, rl, high);
            a = aie::mac(a, rh, low);
        }
    }
    return a.to_vector<float>();
}
} // namespace

extern "C" void inkling_attn_init(const uint8_t* __restrict query, float* __restrict out) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const bool sink = info[4] != 0;
    const auto* bias = reinterpret_cast<const float*>(query + 64);
    const auto zeros = aie::zeros<float, 32>();
    for (unsigned i = 0; i < tq * hd; i += 32) aie::store_v(out + i, zeros);
    aie::store_v(out + tq * hd, sink ? aie::load_v<tq>(bias) : aie::broadcast<float, tq>(masked));
    aie::store_v(out + tq * (hd + 1), aie::broadcast<float, tq>(sink ? 1.0f : 0.0f));
}

#ifdef INKLING2_ALIGNED_CHUNKS
namespace {
using v32f = aie::vector<float, 32>;
using acc32 = aie::accum<accfloat, 32>;

// Decode and verify rows (header word 6, at most 8; word 5 is the head within its group).
// K arrives transposed per chunk and the strip area holds FP32 relative bias per row and
// head with -1e30 on hidden keys, so keys are the vector lanes and no tile row is wasted.
__attribute__((noinline)) void decode_rows(const uint8_t* __restrict query, const uint8_t* __restrict kv,
                                           float* __restrict out, float* __restrict scratch,
                                           bfloat16* __restrict probs) {
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const int32_t rows = info[6], head = info[5];
    const auto* qh = reinterpret_cast<const bfloat16*>(query + 128);
    const auto* ql = qh + query_words;
    const auto* kt = reinterpret_cast<const bfloat16*>(kv);
    const auto* v = kt + tk * hd;
    const auto* bias = reinterpret_cast<const float*>(v + tk * hd);
    const v32f hidden = aie::broadcast<float, 32>(-1.0e29f);
    for (int32_t r = 0; r < rows; ++r) {
        acc32 a = aie::zeros<accfloat, 32>(), c = aie::zeros<accfloat, 32>();
#pragma clang loop unroll_count(4)
        for (unsigned d = 0; d < hd; ++d) {
            const auto key = aie::load_v<32>(kt + d * tk);
            a = aie::mac(a, key, aie::broadcast<bfloat16, 32>(qh[d * tq + r]));
            c = aie::mac(c, key, aie::broadcast<bfloat16, 32>(ql[d * tq + r]));
        }
        acc32 sum = aie::add(a, c);
        acc32 b;
        b.from_vector(aie::load_v<32>(bias + (r * group + head) * tk));
        const v32f s = aie::add(sum, b).to_vector<float>();
        const v32f peak_old = aie::broadcast<float, 32>(out[tq * hd + r]);
        const v32f top = aie::broadcast<float, 32>(aie::reduce_max(s));
        // A chunk with no visible key leaves the row's state bit for bit.
        if (aie::le(top, hidden).test(0)) continue;
        const v32f peak = aie::max(peak_old, top);
        const v32f p = aie::select(aie::zeros<float, 32>(), vexpN<32>(fsubN<32>(s, peak)), aie::gt(s, hidden));
        const v32f keep = vexpN<32>(fsubN<32>(peak_old, peak));
        v16b ph0, pl0, ph1, pl1;
        split16(p.extract<16>(0), ph0, pl0);
        split16(p.extract<16>(1), ph1, pl1);
        aie::store_v(probs, ph0);
        aie::store_v(probs + 16, ph1);
        aie::store_v(probs + 32, pl0);
        aie::store_v(probs + 48, pl1);
        const auto ones = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
        acc32 m = aie::zeros<accfloat, 32>();
        m = aie::mac(m, aie::concat(ph0, ph1), ones);
        m = aie::mac(m, aie::concat(pl0, pl1), ones);
        acc32 total;
        total.from_vector(fmulN<32>(aie::broadcast<float, 32>(out[tq * (hd + 1) + r]), keep));
        total = aie::add(total, aie::broadcast<float, 32>(aie::reduce_add(m.to_vector<float>())));
        out[tq * hd + r] = peak[0];
        out[tq * (hd + 1) + r] = total.to_vector<float>()[0];
        v16b kh, kl;
        split16(keep.extract<16>(0), kh, kl);
        const auto keep_h = aie::concat(kh, kh), keep_l = aie::concat(kl, kl);
        for (unsigned d = 0; d < hd; d += 32) {
            float* dest = out + r * hd + d;
            v32b oh, ol;
            split32(aie::load_v<32>(dest), oh, ol);
            acc32 o = aie::mul(oh, keep_h);
            o = aie::mac(o, oh, keep_l);
            o = aie::mac(o, ol, keep_h);
#pragma clang loop unroll_count(4)
            for (unsigned j = 0; j < tk; ++j) {
                const auto value = aie::load_v<32>(v + j * hd + d);
                o = aie::mac(o, value, aie::broadcast<bfloat16, 32>(probs[j]));
                o = aie::mac(o, value, aie::broadcast<bfloat16, 32>(probs[32 + j]));
            }
            aie::store_v(dest, o.to_vector<float>());
        }
        (void)scratch;
    }
}
}  // namespace
#define INKLING2_ATTENTION_STEP inkling_attn_chunk_aligned
#else
#define INKLING2_ATTENTION_STEP inkling_attn_chunk
#endif
extern "C" void INKLING2_ATTENTION_STEP(const uint8_t* __restrict query, const uint8_t* __restrict kv,
                                    float* __restrict out, float* __restrict scores,
                                    bfloat16* __restrict probs, int32_t chunk) {
#ifdef INKLING2_ATTENTION_NULL
    return;
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto* info = reinterpret_cast<const int32_t*>(query);
    const int32_t query_start = info[0], key_start = info[1] + chunk * tk;
    const int32_t key_end = info[2], window = info[3];
    if (key_start >= key_end || key_start > query_start + static_cast<int32_t>(tq) - 1 ||
        (window && key_start + static_cast<int32_t>(tk) - 1 <= query_start - window)) return;

#ifdef INKLING2_ALIGNED_CHUNKS
    if (info[6] > 0) {
        decode_rows(query, kv, out, scores, probs);
        return;
    }
#endif
    const auto* qh = reinterpret_cast<const bfloat16*>(query + 128);
    const auto* ql = qh + query_words;
    const auto* k = reinterpret_cast<const bfloat16*>(kv);
    const auto* v = k + tk * hd;
    const auto* bh = v + tk * hd;
    const auto* bl = bh + rd * strip;
    const auto query_pos = aie::add(aie::load_v<tq>(lanes), aie::broadcast<int32_t, tq>(query_start));
    const auto min_pos = aie::sub(query_pos, aie::broadcast<int32_t, tq>(window));
#ifdef INKLING2_ALIGNED_CHUNKS
    // The host sets this flag only when its chunk boundaries are absolute.
    const bool aligned = info[7] == 1;
    const int32_t chunk_end = key_start + static_cast<int32_t>(tk);
    const int32_t last = (key_end < chunk_end ? key_end : chunk_end) - 1;
    const auto visible_chunk = aie::le(aie::broadcast<int32_t, tq>(key_start), query_pos) &
        (window ? aie::gt(aie::broadcast<int32_t, tq>(last), min_pos) : aie::mask<tq>(true));
#endif
    const bool relative = query_start - key_start - static_cast<int32_t>(tk) + 1 < extent;
    auto* peak_ptr = out + tq * hd;
    auto* mass_ptr = peak_ptr + tq;
    const v16f old_peak = aie::load_v<tq>(peak_ptr);
    v16f peak = old_peak;
    const auto invalid = aie::broadcast<float, tq>(masked);
    for (unsigned key = 0; key < tk; ++key) {
        const int32_t position = key_start + key;
        const auto p = aie::broadcast<int32_t, tq>(position);
        const auto visible = aie::le(p, query_pos) & (window ? aie::gt(p, min_pos) : aie::mask<tq>(true));
        const v16f s = position < key_end ? aie::select(invalid, score(qh, ql, k + key * hd, bh, bl, key, relative), visible)
                                          : invalid;
        peak = aie::max(peak, s);
        aie::store_v(scores + key * tq, s);
    }

    const auto keep = exp16(fsubN<tq>(old_peak, peak));
    const auto old_mass = aie::load_v<tq>(mass_ptr);
    auto mass = fmulN<tq>(old_mass, keep);
    const auto zero = aie::zeros<float, tq>();
    for (unsigned key = 0; key < tk; ++key) {
        const auto s = aie::load_v<tq>(scores + key * tq);
        const auto p = aie::select(zero, exp16(fsubN<tq>(s, peak)), aie::gt(s, invalid));
        v16b hi, lo;
        split16(p, hi, lo);
        aie::store_v(probs + key * 64, duplicate(hi));
        aie::store_v(probs + key * 64 + 32, duplicate(lo));
        accf16 a;
        a.from_vector(mass);
        const auto ones = aie::broadcast<bfloat16, tq>((bfloat16)1.0f);
        a = aie::mac(a, hi, ones);
        a = aie::mac(a, lo, ones);
        mass = a.to_vector<float>();
    }
#ifdef INKLING2_ALIGNED_CHUNKS
    if (aligned) {
        peak = aie::select(old_peak, peak, visible_chunk);
        mass = aie::select(old_mass, mass, visible_chunk);
    }
#endif
    aie::store_v(peak_ptr, peak);
    aie::store_v(mass_ptr, mass);

    v16b keep_hi, keep_lo;
    split16(keep, keep_hi, keep_lo);
    const auto dh = duplicate(keep_hi), dl = duplicate(keep_lo);
    for (unsigned row = 0; row < tq; ++row) {
#ifdef INKLING2_ALIGNED_CHUNKS
        // An empty chunk must preserve the numerator bit for bit.
        const int32_t pos = query_start + static_cast<int32_t>(row);
        if (aligned && (pos < key_start || (window && last <= pos - window))) continue;
#endif
        const auto rh = broadcast_lane(dh, row), rl = broadcast_lane(dl, row);
        for (unsigned d = 0; d < hd; d += 32) {
            auto* dest = out + row * hd + d;
            accf32 a = aie::zeros<accfloat, 32>();
            v32b hi, lo;
            split32(aie::load_v<32>(dest), hi, lo);
            a = aie::mac(a, hi, rh);
            a = aie::mac(a, hi, rl);
            a = aie::mac(a, lo, rh);
            for (unsigned key = 0; key < tk; ++key) {
                const auto val = aie::load_v<32>(v + key * hd + d);
                const auto p = probs + key * 64;
                a = aie::mac(a, val, broadcast_lane(aie::load_v<32>(p), row));
                a = aie::mac(a, val, broadcast_lane(aie::load_v<32>(p + 32), row));
            }
            aie::store_v(dest, a.to_vector<float>());
        }
    }
}
#endif  // INKLING2_KV_Q8
