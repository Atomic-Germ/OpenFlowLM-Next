// Traces: OPEN-CONVERT-DFLASH2 (canonical spec: open-kernels/specs/open-engine/spec.md)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "gguf/gguf_file.hpp"
#include "open_qwen36/dflash2_pack.hpp"

using namespace open_qwen36;

namespace {

float bf16f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float f16f(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp(static_cast<float>(m), -24);
    uint32_t u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Reads element (row, col) back out of the packed pool, inverting std_perm and the t2 chunk law.
float unpack(const uint8_t* pool, size_t stride, size_t in_dim, size_t row, size_t col) {
    const size_t per_band = in_dim / 128, rb = row / 32, kt = col / 256;
    const size_t c = (rb / 2) * per_band + 2 * kt + (rb % 2);
    const uint8_t* o = pool + c * stride;
    const size_t r = row % 32, k = col % 256, g = k / 128, q = r / 8, p = r % 8;
    uint16_t s;
    std::memcpy(&s, o + 2 * (g * 32 + r), 2);
    const unsigned code = (o[128 + (k >> 3) * 64 + (k & 7) * 8 + p] >> (2 * q)) & 3u;
    return (static_cast<int>(code) - 1) * bf16f(s);
}

int check(const uint8_t* pq2, size_t rows, size_t cols, const char* what) {
    const size_t nch = rows * cols / 8192;
    std::vector<uint8_t> pool(nch * dflash2::kT2Body);
    dflash2::pack_t2_from_pq2(pq2, rows, cols, nch, cols, dflash2::kT2Body, pool.data());
    const size_t nb = cols / 128;
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < cols; ++col) {
            const uint8_t* blk = pq2 + (row * nb + col / 128) * dflash2::kPq2Block;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            const unsigned code = (blk[2 + (col % 128) / 4] >> ((col % 4) * 2)) & 3u;
            const float want = (static_cast<int>(code) - 1) * bf16f(dflash2::f16_to_bf16(h));
            const float got = unpack(pool.data(), dflash2::kT2Body, cols, row, col);
            if (got != want) {
                std::printf("FAIL %s at [%zu,%zu]: %g != %g\n", what, row, col, got, want);
                return 1;
            }
            const float exact = (static_cast<int>(code) - 1) * f16f(h);
            if (std::fabs(got - exact) > std::fabs(exact) * 0.004f) {
                std::printf("FAIL %s bf16 scale at [%zu,%zu]: %g vs %g\n", what, row, col, got, exact);
                return 1;
            }
        }
    std::printf("ok    %s %zu x %zu\n", what, rows, cols);
    return 0;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    {
        const size_t rows = 128, cols = 1024;
        std::vector<uint8_t> pq2(rows * cols / 128 * dflash2::kPq2Block);
        for (size_t b = 0; b < pq2.size(); b += dflash2::kPq2Block) {
            const uint16_t h = static_cast<uint16_t>(0x2000 + rng() % 0x1800);
            std::memcpy(&pq2[b], &h, 2);
            for (size_t j = 2; j < dflash2::kPq2Block; ++j) {
                uint8_t v = 0;
                for (int q = 0; q < 4; ++q) v |= static_cast<uint8_t>((rng() % 3) << (2 * q));
                pq2[b + j] = v;
            }
        }
        if (check(pq2.data(), rows, cols, "synthetic")) return 1;
    }
    if (const char* path = std::getenv("DFLASH2_GGUF")) {
        GgufFile g(path);
        for (const char* name : {"blk.0.attn_k.weight", "blk.0.attn_conv_proj.weight"}) {
            const auto& t = g.tensor(name);
            if (static_cast<uint32_t>(t.type) != dflash2::kTypePq2) { std::printf("FAIL %s not PQ2_0\n", name); return 1; }
            if (check(g.raw(name), t.dims[1], t.dims[0], name)) return 1;
        }
        const auto s = dflash2::prism_signs(path, 5120);
        size_t neg = 0;
        for (float v : s) neg += v < 0;
        std::printf("ok    drafter signs 5120: %zu negative\n", neg);
    }
    std::printf("dflash2_pack_test: all passed\n");
    return 0;
}
