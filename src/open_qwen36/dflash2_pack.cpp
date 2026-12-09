#include "open_qwen36/dflash2_pack.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace open_qwen36 {
namespace dflash2 {

uint16_t f16_to_bf16(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float f = static_cast<float>(m) * (1.0f / 16777216.0f);
            std::memcpy(&bits, &f, 4);
            bits |= s;
        }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    const uint32_t round = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round) >> 16);
}

void pack_t2_from_pq2(const uint8_t* pq2, size_t rows, size_t cols, size_t nch, size_t in_dim, size_t stride,
                      uint8_t* dst) {
    if (cols % 256 || rows % 32 || in_dim != cols) throw std::runtime_error("dflash2: t2 pack shape");
    if (nch != rows * cols / 8192) throw std::runtime_error("dflash2: t2 pack chunk count");
    const size_t per_band = in_dim / 128, nb = cols / 128;
    bool bad = false;
#pragma omp parallel for
    for (long long cc = 0; cc < static_cast<long long>(nch); ++cc) {
        const size_t c = static_cast<size_t>(cc);
        const size_t rb = (64 * (c / per_band) + 32 * (c % 2)) / 32, kt = (c % per_band) / 2;
        uint8_t* o = dst + c * stride;
        std::memset(o, 0, stride);
        uint16_t sc[64];
        for (size_t g = 0; g < 2; ++g)
            for (size_t r = 0; r < 32; ++r) {
                uint16_t h;
                std::memcpy(&h, pq2 + ((32 * rb + r) * nb + 2 * kt + g) * kPq2Block, 2);
                sc[g * 32 + r] = f16_to_bf16(h);
            }
        std::memcpy(o, sc, 128);
        for (size_t k = 0; k < 256; ++k) {
            const size_t col = 256 * kt + k, b = col / 128, j = col % 128;
            for (size_t p = 0; p < 8; ++p) {
                unsigned v = 0;
                for (size_t q = 0; q < 4; ++q) {
                    const size_t row = 32 * rb + 8 * q + p;
                    const uint8_t* blk = pq2 + (row * nb + b) * kPq2Block;
                    const unsigned code = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3u;
                    if (code == 3) bad = true;
                    v |= code << (2 * q);
                }
                o[128 + (k >> 3) * 64 + (k & 7) * 8 + p] = static_cast<uint8_t>(v);
            }
        }
    }
    if (bad) throw std::runtime_error("dflash2: a PQ2_0 code of 3 is not ternary");
}

namespace {

struct Reader {
    std::ifstream f;
    explicit Reader(const std::string& p) : f(p, std::ios::binary) {
        if (!f) throw std::runtime_error("dflash2: cannot open " + p);
    }
    template <class T> T get() {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof v);
        if (!f) throw std::runtime_error("dflash2: truncated GGUF header");
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        std::string s(n, '\0');
        f.read(s.data(), static_cast<std::streamsize>(n));
        return s;
    }
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

float scalar_float(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.get<uint8_t>();
        case 1: return r.get<int8_t>();
        case 2: return r.get<uint16_t>();
        case 3: return r.get<int16_t>();
        case 4: return static_cast<float>(r.get<uint32_t>());
        case 5: return static_cast<float>(r.get<int32_t>());
        case 6: return r.get<float>();
        case 7: return r.get<uint8_t>();
        case 10: return static_cast<float>(r.get<uint64_t>());
        case 11: return static_cast<float>(r.get<int64_t>());
        case 12: return static_cast<float>(r.get<double>());
        default: throw std::runtime_error("dflash2: GGUF value type");
    }
}

void skip(Reader& r, uint32_t t) {
    if (t == 8) { r.str(); return; }
    if (t == 9) {
        const uint32_t at = r.get<uint32_t>();
        const uint64_t n = r.get<uint64_t>();
        if (at == 8 || at == 9)
            for (uint64_t i = 0; i < n; ++i) skip(r, at);
        else r.f.seekg(static_cast<std::streamoff>(n * scalar_size(at)), std::ios::cur);
        return;
    }
    r.f.seekg(static_cast<std::streamoff>(scalar_size(t)), std::ios::cur);
}

}  // namespace

std::vector<float> gguf_num_array(const std::string& path, const std::string& key) {
    Reader r(path);
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("dflash2: " + path + " is not a GGUF");
    r.get<uint32_t>();
    r.get<uint64_t>();
    const uint64_t nkv = r.get<uint64_t>();
    for (uint64_t i = 0; i < nkv; ++i) {
        const std::string k = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (k != key) { skip(r, t); continue; }
        if (t != 9) return {scalar_float(r, t)};
        const uint32_t at = r.get<uint32_t>();
        const uint64_t n = r.get<uint64_t>();
        std::vector<float> out(n);
        for (uint64_t j = 0; j < n; ++j) out[j] = scalar_float(r, at);
        return out;
    }
    return {};
}

std::vector<float> prism_signs(const std::string& path, size_t width) {
    const std::vector<float> widths = gguf_num_array(path, "prism.hadamard.sign_widths");
    const std::vector<float> values = gguf_num_array(path, "prism.hadamard.sign_values");
    size_t at = 0;
    for (float w : widths) {
        const size_t n = static_cast<size_t>(w);
        if (n == width) {
            if (at + n > values.size()) throw std::runtime_error("dflash2: prism.hadamard.sign_values too short");
            return {values.begin() + static_cast<long>(at), values.begin() + static_cast<long>(at + n)};
        }
        at += n;
    }
    return std::vector<float>(width, 1.0f);
}

}  // namespace dflash2
}  // namespace open_qwen36
