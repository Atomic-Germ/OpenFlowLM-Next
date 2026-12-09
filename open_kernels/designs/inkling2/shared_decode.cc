#ifdef INKLING2_SINGLETON
#include "gated_output.h"
#include "iq4_lut.h"
#include "situ.h"

// Both expert formats and the dense projections share one worker image.
#define INKLING2_EXPERT_IMPL_ONLY
#define IQ4_WEIGHTS 1
namespace iq4 {
#include "block_expert.cc"
}
#undef IQ4_WEIGHTS
#undef SPLIT_SCALE
#define IQ4_WEIGHTS 0
#define SPLIT_SCALE 1
namespace q8 {
#include "block_expert.cc"
}
#else
#include "block_expert.cc"
#endif

namespace {
constexpr unsigned activation_bytes = 320;
constexpr unsigned activation_group = 4;
#ifdef INKLING2_SINGLETON
constexpr unsigned weight_bytes = 96 * 36;
#else
constexpr unsigned weight_bytes = 96 * (IQ4_WEIGHTS ? 18 : 34);
#endif
#ifndef INKLING2_QUERY_BYTES
#define INKLING2_QUERY_BYTES 9344
#endif
constexpr unsigned query_bytes = INKLING2_QUERY_BYTES;
#ifndef HOLD_UNROLL_W
#define HOLD_UNROLL_W 9
#endif
#ifndef HOLD_UNROLL_A
#define HOLD_UNROLL_A 20
#endif
constexpr unsigned result_values = 2080;
constexpr unsigned frame_values = 384;

void copy_bytes(const uint8_t* src, uint8_t* dst, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += 64) {
        const auto x = aie::load_v<32>(reinterpret_cast<const uint16_t*>(src + i));
        aie::store_v(reinterpret_cast<uint16_t*>(dst + i), x);
    }
}
} // namespace

#ifdef INKLING2_SINGLETON
// flags bit 0: first record of a band; bit 1: IQ4_NL, whose record holds two K tiles; bit 2: write to `scratch`.
extern "C" void inkling_shared_project(const uint8_t* __restrict a, const uint8_t* __restrict w,
                                       const int16_t* lut0, const int16_t* lut1, float* y, float* scratch,
                                       int32_t record, int32_t flags) {
    const bool first = flags & 1;
    if (flags & 4) y = scratch;
    if (flags & 2) {
        a += 2 * record * activation_bytes;
        iq4::apply(a, w, lut0, lut1, y, first);
        iq4::apply(a + activation_bytes, w + weight_bytes / 2, lut0, lut1, y, false);
    } else {
        q8::apply(a + record * activation_bytes, w, lut0, lut1, y, first);
    }
}

// Row 0 of K32 tile `t` of a gate band and its up band (4 x 8 values at a 32-float stride) to one
// 320-byte down-input tile written over `frame`. The tile's up values are loaded before its wire is
// stored, and the wire never reaches a later tile's up values.
extern "C" void inkling_shared_situ(const float* gate, float* frame, int32_t t) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    int16_t scale;
    const auto codes = inkling_situ::row(gate + 128 * t, frame + 128 * t, scale);
    auto* tile = reinterpret_cast<int16_t*>(frame) + 160 * t;
    auto scales = aie::broadcast<int16_t, 32>(128);
    scales.insert(0, aie::broadcast<int16_t, 8>(scale));
    aie::store_v(tile, scales);
#pragma clang loop unroll(full)
    for (unsigned c = 0; c < 4; ++c) {
        auto lane = aie::zeros<int16_t, 32>();
        lane.insert(0, codes.extract<8>(c));
        aie::store_v(tile + 32 + 32 * c, lane);
    }
}

// A weight record and an activation frame to the worker's own copies (shared_decode.py, fetch). Several lines a
// step, their loads ahead of their stores: a line a step took 9 bundles, the store waiting for its load.
extern "C" void inkling_shared_hold_w(const uint8_t* __restrict src, uint8_t* __restrict dst) {
    static_assert(weight_bytes % (64 * HOLD_UNROLL_W) == 0);
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < weight_bytes; i += 64 * HOLD_UNROLL_W) {
        aie::vector<uint16_t, 32> x[HOLD_UNROLL_W];
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < HOLD_UNROLL_W; ++j)
            x[j] = aie::load_v<32>(reinterpret_cast<const uint16_t*>(src + i + 64 * j));
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < HOLD_UNROLL_W; ++j)
            aie::store_v(reinterpret_cast<uint16_t*>(dst + i + 64 * j), x[j]);
    }
}

extern "C" void inkling_shared_hold_a(const uint8_t* __restrict src, uint8_t* __restrict dst) {
    constexpr unsigned bytes = activation_group * activation_bytes;
    static_assert(bytes % (64 * HOLD_UNROLL_A) == 0);
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < bytes; i += 64 * HOLD_UNROLL_A) {
        aie::vector<uint16_t, 32> x[HOLD_UNROLL_A];
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < HOLD_UNROLL_A; ++j)
            x[j] = aie::load_v<32>(reinterpret_cast<const uint16_t*>(src + i + 64 * j));
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < HOLD_UNROLL_A; ++j)
            aie::store_v(reinterpret_cast<uint16_t*>(dst + i + 64 * j), x[j]);
    }
}
#else
extern "C" void inkling_shared_expert(const uint8_t* __restrict a, const uint8_t* __restrict w,
                                      const int16_t* lut0, const int16_t* lut1, float* __restrict y,
                                      int32_t within, int32_t first) {
    inkling_block_expert(a + within * activation_bytes, w, lut0, lut1, y, first);
}
#endif

extern "C" void inkling_shared_query(const uint8_t* __restrict src, uint8_t* __restrict query, int32_t frame) {
    const unsigned at = frame * weight_bytes;
    const unsigned remaining = query_bytes - at;
    copy_bytes(src, query + at, remaining < weight_bytes ? remaining : weight_bytes);
}

extern "C" void inkling_shared_kv(const uint8_t* __restrict src, uint8_t* __restrict kv, int32_t frame) {
    constexpr unsigned bytes = activation_group * activation_bytes;
    copy_bytes(src, kv + frame * bytes, bytes);
}

#ifdef INKLING2_SINGLETON
// A gated launch's result (gated_output.h; `query`: the launch's query record, whose word 10 says that it is
// gated) before its frames go out: the start of the result becomes the head's four activation tiles, which the
// first frame then carries. Any other launch's result is left as it is. The query record's codes, which the
// launch has finished with, are the scratch.
// Optimized for size: the image has under 100 bytes of program memory left.
extern "C" __attribute__((minsize)) void inkling_shared_gate(float* __restrict result, uint8_t* __restrict query) {
    if (!reinterpret_cast<const int32_t*>(query)[10]) return;
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto* factors = reinterpret_cast<const bfloat16*>(query + inkling_gated::factors_at);
    auto* slots = reinterpret_cast<float*>(query + inkling_gated::scratch_at);
    // 1 / mass as a BF16: a bit-pattern seed (5% off at most) and two Newton steps r (2 - mass r), each with the
    // step's r rounded to BF16.
    const v16f mass = aie::broadcast<float, 16>(result[inkling_gated::mass_at]);
    v16b mh, ml, rb;
    split16(mass, mh, ml);
    accf16 r;
    r.from_vector(aie::sub(aie::broadcast<int32_t, 16>(0x7ef311c7), mass.cast_to<int32_t>()).cast_to<float>());
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < 2; ++i) {
        rb = r.to_vector<bfloat16>();
        accf16 t = aie::mul(mh, rb);
        t = aie::mac(t, ml, rb);
        accf16 two;
        two.from_vector(aie::broadcast<float, 16>(2.0f));
        t = aie::sub(two, t);
        const v16b th = t.to_vector<bfloat16>();
        r = aie::mul(th, rb);
        r = aie::mac(r, aie::sub(t, th).to_vector<bfloat16>(), rb);
    }
    rb = r.to_vector<bfloat16>();
    // sums * factor, laid out as the group's codes will be: a slot of 64 bytes, a tile's header slot before its
    // four groups. A group's first eight lanes are the row's; the others are zero in the sums.
    auto bits = aie::zeros<int32_t, 16>();
#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < 16; ++g) {
        accf16 s;
        s.from_vector(aie::load_v<16>(result + 32 * g));
        const auto f = aie::load_v<16>(factors + 16 * g);
        const v16b sh = s.to_vector<bfloat16>();
        accf16 p = aie::mul(sh, f);
        p = aie::mac(p, aie::sub(s, sh).to_vector<bfloat16>(), f);
        const v16f x = p.to_vector<float>();
        aie::store_v(slots + 16 * (g + g / 4 + 1), x);
        bits = aie::max(bits, aie::bit_and(x.cast_to<int32_t>(), aie::broadcast<int32_t, 16>(0x7f800000)));
    }
    // One power of two for the head's tiles. Codes below 2^14: the float to int16 conversion wraps at 2^15.
    // At most 2^100, so that the header's exponent stays above zero.
    const int32_t top = aie::reduce_max(bits) >> 23;
    const int32_t shift = 140 - top < 100 ? 140 - top : 100;
    // Every slot to codes over the start of the result; the header slots hold nothing yet.
    auto* tile = reinterpret_cast<int16_t*>(result);
#pragma clang loop unroll(disable)
    for (unsigned slot = 0; slot < 20; ++slot) {
        auto lane = aie::zeros<int16_t, 32>();
        lane.insert(0, aie::to_fixed<int16_t>(aie::load_v<16>(slots + 16 * slot), shift));
        aie::store_v(tile + 32 * slot, lane);
    }
    // The header's scale is 2^-shift / mass. For a non-finite sum, or a mass that is zero or not finite (its
    // reciprocal then is not), a NaN scale makes the projection's output non-finite, which the host rejects.
    const int32_t rbits = rb.cast_to<int16_t>().get(0);
    const bool bad = top == 255 || (rbits & 0x7f80) == 0x7f80;
    auto header = aie::broadcast<int16_t, 32>(128);
    header.insert(0, aie::broadcast<int16_t, 8>(bad ? 0x7fc0 : static_cast<int16_t>(rbits - (shift << 7))));
#pragma clang loop unroll(full)
    for (unsigned t = 0; t < 4; ++t) aie::store_v(tile + 160 * t, header);
}
#endif

extern "C" void inkling_shared_output(const float* __restrict result, float* __restrict out, int32_t frame) {
    const unsigned at = frame * frame_values;
    const unsigned remaining = result_values - at;
    const unsigned copy = remaining < frame_values ? remaining : frame_values;
    for (unsigned i = 0; i < copy; i += 32) aie::store_v(out + i, aie::load_v<32>(result + at + i));
    for (unsigned i = copy; i < frame_values; i += 32) aie::store_v(out + i, aie::zeros<float, 32>());
}

extern "C" void inkling_shared_zero(float* out) {
    for (unsigned i = 0; i < frame_values; i += 32) aie::store_v(out + i, aie::zeros<float, 32>());
}
