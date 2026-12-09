/// \file kvbfp_host.hpp
/// \brief The host's side of the 8-bit global KV cache (open_kernels/designs/attn/kvbfp.py, attn_kvbfp.h): a row
/// quantized to int8 over one exponent, and a token's record placed in (or read out of) its 8-row block.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace open_qwen36::kvbfp {

inline size_t record_bytes(size_t hd) { return 2 * hd + 16; }

/// bf16 bits [n] -> int8 mantissas over the row's exponent E (value = m * 2^(E - 133)), kvbfp.quant_bits
inline uint8_t quant_row(const uint16_t* b, size_t n, int8_t* m) {
    int E = 0;
    for (size_t j = 0; j < n; ++j) E = std::max(E, (b[j] >> 7) & 0xFF);
    for (int pass = 0; pass < 2; ++pass, ++E) {
        bool over = false;
        for (size_t j = 0; j < n; ++j) {
            const int e = (b[j] >> 7) & 0xFF;
            const int sig = e > 0 ? ((b[j] & 0x7F) | 0x80) : 0;
            const int shift = std::min(E - e + 1, 9);
            int q = sig >> shift;
            const int rem = sig & ((1 << shift) - 1), half = 1 << (shift - 1);
            q += (rem > half || (rem == half && (q & 1))) ? 1 : 0;
            if (b[j] & 0x8000) q = -q;
            if (q > 127 || q < -128) over = true;
            m[j] = static_cast<int8_t>(std::max(-128, std::min(127, q)));
        }
        if (!over) break;
    }
    return static_cast<uint8_t>(E);
}

/// A bf16 row rounded in place to what the cache keeps of it (each int8 times a power of two is exact in bf16).
inline void round_row(uint16_t* b, size_t n, int8_t* scratch) {
    const int E = quant_row(b, n, scratch);
    for (size_t j = 0; j < n; ++j) {
        const float f = std::ldexp(static_cast<float>(scratch[j]), E - 133);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        b[j] = static_cast<uint16_t>(u >> 16);
    }
}

/// Byte offset of token p's kv head h, record byte j, in a cache of row_bytes (= kvh * record_bytes) rows.
inline size_t offset(size_t row_bytes, size_t hd, size_t p, size_t h, size_t j) {
    const size_t r = j / (hd + 8), w = j % (hd + 8);
    return p / 8 * 8 * row_bytes + h * 8 * record_bytes(hd) + r * 8 * (hd + 8) + w / 8 * 64 + p % 8 * 8 + w % 8;
}

/// Token p's k and v rows of kv head h (bf16 bits [hd] each) into the cache.
inline void put(uint8_t* cache, size_t row_bytes, size_t hd, size_t p, size_t h, const uint16_t* k, const uint16_t* v,
                int8_t* scratch) {
    const uint8_t ek = quant_row(k, hd, scratch);
    for (size_t c = 0; c < hd; c += 8) std::memcpy(cache + offset(row_bytes, hd, p, h, c), scratch + c, 8);
    const uint8_t ev = quant_row(v, hd, scratch);
    for (size_t c = 0; c < hd; c += 8) std::memcpy(cache + offset(row_bytes, hd, p, h, hd + 8 + c), scratch + c, 8);
    const uint8_t e[8] = {ek, ev, 0, 0, 0, 0, 0, 0};
    std::memcpy(cache + offset(row_bytes, hd, p, h, hd), e, 8);
    std::memset(cache + offset(row_bytes, hd, p, h, 2 * hd + 8), 0, 8);
}

/// Token p's k and v rows of kv head h as the scorer sees them.
inline void get(const uint8_t* cache, size_t row_bytes, size_t hd, size_t p, size_t h, float* k, float* v) {
    const uint8_t* e = cache + offset(row_bytes, hd, p, h, hd);
    const float sk = std::ldexp(1.f, static_cast<int>(e[0]) - 133), sv = std::ldexp(1.f, static_cast<int>(e[1]) - 133);
    for (size_t c = 0; c < hd; c += 8) {
        const int8_t* km = reinterpret_cast<const int8_t*>(cache + offset(row_bytes, hd, p, h, c));
        const int8_t* vm = reinterpret_cast<const int8_t*>(cache + offset(row_bytes, hd, p, h, hd + 8 + c));
        for (size_t i = 0; i < 8; ++i) {
            k[c + i] = km[i] * sk;
            v[c + i] = vm[i] * sv;
        }
    }
}

/// Bytes [first, end) of a cache whose rows [p0, p1) change: their whole blocks.
inline void block_span(size_t row_bytes, size_t p0, size_t p1, size_t* first, size_t* end) {
    *first = p0 / 8 * 8 * row_bytes;
    *end = (p1 + 7) / 8 * 8 * row_bytes;
}

}  // namespace open_qwen36::kvbfp
