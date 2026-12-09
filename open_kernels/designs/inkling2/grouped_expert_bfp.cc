// Grouped expert projections on the bfp16 matrix multiply (compact_decode.py, bfp=True): one weight frame of the
// shared pool (96 outputs x 32 inputs, IQ4_NL codes or Q8_0 codes, one BF16 scale an output) against BLOCK_ROWS
// token rows held as a bfp16 A tile, fp32 sums.
//
// The pool's 8 x 8 code blocks are input-major (the int8 multiply's B operand); the bfp16 multiply wants each
// output's eight inputs together with one exponent. So a frame is converted in L1 first: the codes' values times
// the scale's 8-bit mantissa, rounded to 8 bits, transposed, with the scale's exponent as the block exponent.
// A scale s = (128 + f) / 128 * 2^(e - 127) and a value v give q = round(v * (128 + f) / 256) and the bfp16
// exponent byte e + 7 (a block decodes q * 2^(x - 133)). The product is A x B^T of mm_bfp_acc.cc.
//
// EXPERT_PASS_FRAMES frames a pass (compact_decode.py, INKLING2_COMPACT_BFP_PASS): a pass loads and stores the
// core's sums once, and those 32 vector moves a 16 x 16 block of sums are as many as the multiply-adds of one
// frame. With two frames a pass each frame is converted on arrival (inkling_expert_bfp_convert) while the pass's
// A object, two tiles, comes in; inkling_expert_bfp_mm then multiplies both. The accumulators keep the order
// frame by frame, so the sums are the same bits.
//
// EXPERT_ROW_MARK: a slot whose rows end before its last 16-row block says so in its A tiles. The last row's first
// bfp16 block is then 0xFF 0x5A n (an exponent no finite row has), n the 16-row blocks that hold rows, and the
// multiply leaves the blocks past them out: their sums are not written, and the host reads no row there. A slot
// with every row in use, or with rows in its last block, has no mark. The rows multiplied are multiplied as before.
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef BLOCK_ROWS
#define BLOCK_ROWS 64
#endif
#ifndef IQ4_WEIGHTS
#define IQ4_WEIGHTS 1
#endif
#ifndef SPLIT_SCALE
#define SPLIT_SCALE 0
#endif
#ifndef EXPERT_BFP_SKIP
#define EXPERT_BFP_SKIP 0
#endif
#ifndef EXPERT_PASS_FRAMES
#define EXPERT_PASS_FRAMES 1
#endif
#ifndef EXPERT_ROW_MARK
#define EXPERT_ROW_MARK 0
#endif
#define DIM_M BLOCK_ROWS
#define DIM_K 32
#define DIM_N 96
#include "../gemm_bfp16/mm_bfp_acc.cc"
#include "iq4_lut.h"

namespace {
constexpr unsigned rows = DIM_M, outputs = DIM_N, inputs = DIM_K;
constexpr unsigned tile_bytes = outputs * (inputs / 8) * 9;

// 64 bytes as 8 x 8, transposed: a perfect shuffle rotates the six index bits by one, three of them by three.
__attribute__((always_inline)) inline aie::vector<int8_t, 64> transpose8(aie::vector<int8_t, 64> v) {
#pragma clang loop unroll(full)
    for (unsigned pass = 0; pass < 3; ++pass) {
        const auto z = aie::interleave_zip(v.extract<32>(0), v.extract<32>(1), 1);
        v = aie::concat(z.first, z.second);
    }
    return v;
}

alignas(64) uint8_t converted[EXPERT_PASS_FRAMES][tile_bytes + 64];
// Per output octet: the scale mantissa's low seven bits and 64 (the implicit one, in two halves), both with the
// scale's sign and zero for a zero scale, replicated over the octet's eight inputs as the factors of its 8 x 8
// code blocks; and the bfp16 exponent bytes.
alignas(64) int8_t mantissa[outputs / 8][64], half[outputs / 8][64];
alignas(64) int8_t exponent[outputs];

// Timing builds only (the tiles are then wrong): EXPERT_CONV_ABL bit 0 leaves the transpose out, bit 1 the
// lookup, bit 2 the scale multiply.
#ifndef EXPERT_CONV_ABL
#define EXPERT_CONV_ABL 0
#endif
// The IQ4_NL stream fetches a step's codes one step ahead, two sub-tiles a step (compact_decode.py): with the
// pipeliner's limits raised there, a sub-tile takes 20 bundles where four a step took 23.75 (a frame's conversion
// 1,200 bundles for 1,315). The Q8_0 stream, whose codes are plain loads, is faster as it was (737 against 898).
#ifndef EXPERT_CONV_AHEAD
#define EXPERT_CONV_AHEAD 0
#endif

__attribute__((noinline)) void convert(const uint8_t* __restrict weights, const int16_t* lut0, const int16_t* lut1,
                                       uint8_t* __restrict into) {
    const auto* bits = reinterpret_cast<const int16_t*>(weights);
    const auto* codes = weights + outputs * (1 + SPLIT_SCALE) * sizeof(int16_t);
#pragma clang loop unroll(full)
    for (unsigned at = 0; at < outputs; at += 32) {
        const auto scale = aie::load_v<32>(bits + at);
        const auto negative = aie::lt(scale, aie::zeros<int16_t, 32>());
        const auto magnitude = aie::bit_and(scale, aie::broadcast<int16_t, 32>(0x7fff));
        const auto zero = aie::eq(magnitude, aie::zeros<int16_t, 32>());
        const auto fraction = aie::bit_and(scale, aie::broadcast<int16_t, 32>(0x7f));
        const auto biased = aie::downshift(magnitude, 7);
        const auto plus = aie::add(biased, aie::broadcast<int16_t, 32>(7));
        auto f = fraction;
        auto h = aie::broadcast<int16_t, 32>(64);
        f = aie::select(f, aie::sub(aie::zeros<int16_t, 32>(), f), negative);
        h = aie::select(h, aie::broadcast<int16_t, 32>(-64), negative);
        f = aie::select(f, aie::zeros<int16_t, 32>(), zero);
        h = aie::select(h, aie::zeros<int16_t, 32>(), zero);
        aie::store_v(exponent + at, plus.pack());
        // A block is [input][output]: an octet's eight factors, eight times. Once a frame, not once a block.
        // An octet's eight factors are two 32-bit lanes: broadcast each and interleave them, which lays the
        // octet over the eight inputs of a code block (165 bundles a frame; extracting and replicating the
        // eight lanes took 435).
        const auto f32 = f.pack().template cast_to<int32_t>(), h32 = h.pack().template cast_to<int32_t>();
#pragma clang loop unroll(full)
        for (unsigned octet = 0; octet < 4; ++octet) {
            const auto fz = aie::interleave_zip(aie::broadcast<int32_t, 16>(f32.get(2 * octet)),
                                                aie::broadcast<int32_t, 16>(f32.get(2 * octet + 1)), 1);
            const auto hz = aie::interleave_zip(aie::broadcast<int32_t, 16>(h32.get(2 * octet)),
                                                aie::broadcast<int32_t, 16>(h32.get(2 * octet + 1)), 1);
            aie::store_v(mantissa[at / 8 + octet], fz.first.template cast_to<int8_t>());
            aie::store_v(half[at / 8 + octet], hz.first.template cast_to<int8_t>());
        }
    }
#if IQ4_WEIGHTS
    const Iq4Decode lookup(lut0, lut1);
#else
    (void)lut0;
    (void)lut1;
#endif
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(reinterpret_cast<bfp16ebs8*>(into));
#ifndef EXPERT_CONV_GROUP
#define EXPERT_CONV_GROUP 4
#endif
    // EXPERT_CONV_GROUP sub-tiles a step, in the order of the stream (output pair, input octet, side), and each
    // stage for all of them before the next: the lookup, the scale multiply and the transpose use different
    // rounding and unpack modes, and a step changes mode once a stage instead of once a sub-tile.
    static_assert(EXPERT_CONV_GROUP == 1 || EXPERT_CONV_GROUP == 2 || EXPERT_CONV_GROUP == 4 || EXPERT_CONV_GROUP == 8);
    constexpr unsigned steps = outputs / 8 * (inputs / 8) / EXPERT_CONV_GROUP;
    // Sub-tile n of the frame: pair n / 8, input octet (n / 2) % 4, side n % 2.
    const auto column = [](unsigned n) { return 2 * (n / 8) + n % 2; };
    const auto fetch = [&](unsigned n) {
        const unsigned index = column(n) * (inputs / 8) + (n / 2) % 4;
#if IQ4_WEIGHTS && !(EXPERT_CONV_ABL & 2)
        return lookup(codes + index * 32);
#elif IQ4_WEIGHTS
        return aie::load_v<64>(reinterpret_cast<const int8_t*>(codes) + index * 32);
#else
        return aie::load_v<64>(reinterpret_cast<const int8_t*>(codes) + index * 64);
#endif
    };
#if EXPERT_CONV_AHEAD
    // The codes of step s + 1 are fetched in step s, beside the multiply, transpose and store of step s: the
    // table reads of a step keep both load ports for most of it, and nothing of the step's own waits on them.
    // The last step fetches its own codes again.
    aie::vector<int8_t, 64> ahead[EXPERT_CONV_GROUP];
#pragma clang loop unroll(full)
    for (unsigned g = 0; g < EXPERT_CONV_GROUP; ++g) ahead[g] = fetch(g);
#endif
    AIE_LOOP_MIN_ITERATION_COUNT(6)
    for (unsigned step = 0; step < steps; ++step) {
        aie::vector<int8_t, 64> v[EXPERT_CONV_GROUP];
        unsigned cols[EXPERT_CONV_GROUP];
#pragma clang loop unroll(full)
        for (unsigned g = 0; g < EXPERT_CONV_GROUP; ++g) {
            const unsigned n = step * EXPERT_CONV_GROUP + g;
            cols[g] = column(n);
#if EXPERT_CONV_AHEAD
            v[g] = ahead[g];
#else
            v[g] = fetch(n);
#endif
        }
#if EXPERT_CONV_AHEAD
        {
            const unsigned next = step + 1 < steps ? step + 1 : step;
#pragma clang loop unroll(full)
            for (unsigned g = 0; g < EXPERT_CONV_GROUP; ++g) ahead[g] = fetch(next * EXPERT_CONV_GROUP + g);
        }
#endif
#if !(EXPERT_CONV_ABL & 4)
#pragma clang loop unroll(full)
        for (unsigned g = 0; g < EXPERT_CONV_GROUP; ++g) {
            const aie::vector<int8_t, 64> f = aie::load_v<64>(mantissa[cols[g]]);
            const aie::vector<int8_t, 64> h = aie::load_v<64>(half[cols[g]]);
            auto product = aie::mul(v[g], f);
            product = aie::mac(product, v[g], h);
            product = aie::mac(product, v[g], h);
            v[g] = product.to_vector<int8_t>(8);
        }
#endif
#pragma clang loop unroll(full)
        for (unsigned g = 0; g < EXPERT_CONV_GROUP; ++g) {
            v64bfp16ebs8 tile;
#if EXPERT_CONV_ABL & 1
            tile.mantissa = v[g];
#else
            tile.mantissa = transpose8(v[g]);
#endif
            tile.exponent = *reinterpret_cast<const v8int8*>(exponent + cols[g] * 8);
            out << aie::block_vector<bfp16ebs8, 64>(tile);
        }
    }
}

#if EXPERT_PASS_FRAMES > 1
// mm_paired of mm_bfp_acc.cc over the pass's frames: a 16 x 16 block of sums is loaded once, takes each frame's
// K blocks in turn (frame t's A tile follows frame t - 1's in the A object) and is stored once.
template <bool FIRST>
__attribute__((always_inline)) inline void mm_pass(const bfp16ebs8* __restrict pA, float* pC, unsigned active) {
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (unsigned z = 0; z < active; z += 2) {
        float* c1 = pC + (z * colB) * 64;
        float* c2 = pC + ((z + 1) * colB) * 64;
        for (unsigned j = 0; j < colB; j += 2) {
            acc_t c00, c01, c10, c11;
            if constexpr (FIRST) {
                c00 = aie::zeros<accfloat, 64>();
                c01 = aie::zeros<accfloat, 64>();
                c10 = aie::zeros<accfloat, 64>();
                c11 = aie::zeros<accfloat, 64>();
            } else {
                c00 = acc_t(aie::load_v<64>(c1));
                c01 = acc_t(aie::load_v<64>(c1 + 64));
                c10 = acc_t(aie::load_v<64>(c2));
                c11 = acc_t(aie::load_v<64>(c2 + 64));
            }
#pragma clang loop unroll(full)
            for (unsigned t = 0; t < EXPERT_PASS_FRAMES; ++t) {
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA(pA);
                sA.seek(t * rowA * colA + z * colA);
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sB(reinterpret_cast<const bfp16ebs8*>(converted[t]));
                sB.seek(j * colA);
                aie::block_vector<bfp16ebs8, 64> A0, A1, B0, B1;
                AIE_LOOP_MIN_ITERATION_COUNT(2)
                AIE_LOOP_UNROLL(2)
                for (unsigned i = 0; i < colA; ++i) {
                    A0 = sA.pop();
                    A1 = sA.pop();
                    B0 = sB.pop();
                    B1 = sB.pop();
                    c00 = mac_8x8_8x8T(A0, B0, c00);
                    c01 = mac_8x8_8x8T(A0, B1, c01);
                    c10 = mac_8x8_8x8T(A1, B0, c10);
                    c11 = mac_8x8_8x8T(A1, B1, c11);
                }
            }
            aie::store_v(c1, c00.template to_vector<float>());
            aie::store_v(c1 + 64, c01.template to_vector<float>());
            aie::store_v(c2, c10.template to_vector<float>());
            aie::store_v(c2 + 64, c11.template to_vector<float>());
            c1 += 128;
            c2 += 128;
        }
    }
}
#endif
}  // namespace

#if EXPERT_PASS_FRAMES > 1
// Frame `index` of a pass: converted and kept.
extern "C" void inkling_expert_bfp_convert(const uint8_t* __restrict weights, const int16_t* lut0, const int16_t* lut1,
                                           int32_t index) {
    aie::set_rounding(aie::rounding_mode::conv_even);
#if !(EXPERT_BFP_SKIP & 1)
    convert(weights, lut0, lut1, converted[index]);
#endif
}

// The product of the pass's converted frames with the A object's tiles.
extern "C" void inkling_expert_bfp_mm(const uint8_t* __restrict activations, float* __restrict y, int32_t first) {
    aie::set_rounding(aie::rounding_mode::conv_even);
#if !(EXPERT_BFP_SKIP & 2)
    const auto* a = reinterpret_cast<const bfp16ebs8*>(activations);
    unsigned active = rowA;  // in 8-row units, an even count
#if EXPERT_ROW_MARK
    // The last row's first block in the first tile: sub-tile (row / 16, block 0, half (row / 8) % 2), row row % 8.
    constexpr unsigned last = rows - 1, mark = ((last / 16) * 8 + (last / 8) % 2) * 72 + (last % 8) * 9;
    if (activations[mark] == 0xFF && activations[mark + 1] == 0x5A && 2u * activations[mark + 2] < rowA)
        active = 2u * activations[mark + 2];
    if (!active)
        return;
#endif
    if (first) mm_pass<true>(a, y, active);
    else mm_pass<false>(a, y, active);
#endif
}
#else
extern "C" void inkling_block_expert_bfp(const uint8_t* __restrict activations, const uint8_t* __restrict weights,
                                         const int16_t* lut0, const int16_t* lut1, float* __restrict y,
                                         int32_t first) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    // Timing builds only: EXPERT_BFP_SKIP bit 0 leaves the conversion out, bit 1 the multiply (the sums are then
    // wrong).
#if !(EXPERT_BFP_SKIP & 1)
    convert(weights, lut0, lut1, converted[0]);
#endif
#if !(EXPERT_BFP_SKIP & 2)
    const auto* a = reinterpret_cast<const bfp16ebs8*>(activations);
    const auto* b = reinterpret_cast<const bfp16ebs8*>(converted[0]);
    if (first) mm_paired<true>(a, b, y);
    else mm_paired<false>(a, b, y);
#endif
}
#endif
