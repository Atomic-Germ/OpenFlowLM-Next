/// \file pools_test.cpp
/// \brief OPEN-PACK-PLAN: the two value-changing / reshaping pack ops Qwen3.5 needs
///        (`requant_q4_1`, `transpose`) produce the same bytes here as in
///        open_kernels/recipes/pack.py. No XRT, no hardware, no model file:
///        both sides build the SAME synthetic q8 chunks from the LCG below and
///        both assert the same FNV-1a hash of the result, so a divergence in
///        either implementation fails one of the two tests.
// Traces: OPEN-PACK-PLAN, OPEN-FAMILY-QWEN35, OPEN-PACK-CHUNK-FUSE, OPEN-WIDTH-PAD, OPEN-EMBED-STRIDE
//         (canonical spec: specs/open-engine/spec.md)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "open_qwen36/bfp16.hpp"
#include "open_qwen36/manifest.hpp"
#include "open_qwen36/pools.hpp"
#include "open_qwen36/q4nx_file.hpp"
#include "open_qwen36/weight_file.hpp"

using open_qwen36::pools::q8_half_tile;
using open_qwen36::pools::q4k_to_q4_1_chunks;
using open_qwen36::pools::requant_q4_1_chunks;
using open_qwen36::pools::transpose_bytes;

namespace {

// What open_kernels/recipes/pack.py produces on the vectors below (FNV-1a 64 of the
// output bytes). specs/open-engine/tests/test_qwen35.py asserts the same two numbers,
// so if either implementation changes, one of the two tests fails.
constexpr uint64_t REQUANT_FNV1A = 0x4ac3babad266dd49ull;
constexpr uint64_t TRANSPOSE_FNV1A = 0xb27d0b6f7149fd83ull;
// The pool a container mixing one q8 and one q4_1 tensor packs to, through pools::apply.
// specs/open-engine/tests/test_pack_plan.py asserts the same number on the same bytes.
constexpr uint64_t MIXED_FNV1A = 0x548390807a90d2ebull;
// The pool the SAME q8 tensor packs to when the kernel set streams it at q8 (`q8_perm`,
// OPEN-QUANT-Q8). specs/open-engine/tests/test_quant_q8.py asserts this number.
constexpr uint64_t Q8_POOL_FNV1A = 0x8d4a3cf75e4cbffaull;
// The Q4_K chunks of q4k_vector(NCH) transcoded to q4_1, and the pool std_perm puts them
// in beside a q4_1 tensor (OPEN-QUANT-Q4K). tests/test_quant_q4k.py asserts both.
constexpr uint64_t Q4K_TRANSCODE_FNV1A = 0x685dc049ec1ca2d7ull;
constexpr uint64_t Q4K_POOL_FNV1A = 0xb02083912551d9d3ull;
// The pool `std_fuse` writes over lcg_bytes(0x5EEDFACE, 8 * 23 * 2560) at a 2944-wide
// container into a 3072-wide pool (OPEN-PACK-CHUNK-FUSE).
// specs/open-engine/tests/test_chunk_fuse.py asserts this number on the same bytes.
constexpr uint64_t FUSE_POOL_FNV1A = 0x21f7e3b732137cb2ull;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

/// The shared test vector. Chunk c: 256 bf16 scales in [2^-9, 2^-8) (finite, positive,
/// so the requantizer sees real ranges) then 8192 int8 codes, all from one LCG per chunk.
/// specs/open-engine/tests/test_qwen35.py builds these exact bytes.
std::vector<uint8_t> q8_vector(size_t nch) {
    std::vector<uint8_t> out(nch * 8704);
    for (size_t c = 0; c < nch; ++c) {
        uint32_t s = 0x9E3779B9u * static_cast<uint32_t>(c + 1);
        uint8_t* p = out.data() + c * 8704;
        for (size_t i = 0; i < 256; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = static_cast<uint16_t>(0x3B00u | (s >> 24));   // bf16, exponent 0x76
            std::memcpy(p + 2 * i, &h, 2);
        }
        for (size_t i = 512; i < 8704; ++i) {
            s = s * 1664525u + 1013904223u;
            p[i] = static_cast<uint8_t>(s >> 24);
        }
    }
    return out;
}

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

/// Read a q4_1 chunk's value at (row, block, lane) the way gemv_q4.h does: nibble * d + m.
float q4_read(const uint8_t* chunk, unsigned r, unsigned b, unsigned i) {
    const unsigned meta = b * 32 + r;
    uint16_t du, mu;
    std::memcpy(&du, chunk + 2 * meta, 2);
    std::memcpy(&mu, chunk + 512 + 2 * meta, 2);
    auto f32 = [](uint16_t h) {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    const unsigned p = (r / 16) * 4096 + b * 512 + i * 16 + (r % 16);
    const uint8_t byte = chunk[1024 + (p >> 1)];
    const unsigned nib = (p & 1) ? (byte >> 4) : (byte & 0xF);
    return static_cast<float>(nib) * f32(du) + f32(mu);
}

float q8_read(const uint8_t* chunk, unsigned r, unsigned b, unsigned i) {
    uint16_t sh;
    std::memcpy(&sh, chunk + 2 * (b * 32 + r), 2);
    uint32_t u = static_cast<uint32_t>(sh) << 16;
    float sc;
    std::memcpy(&sc, &u, 4);
    const unsigned p = (r / 16) * 4096 + b * 512 + i * 16 + (r % 16);
    return static_cast<float>(reinterpret_cast<const int8_t*>(chunk + 512)[p]) * sc;
}

// ---- the mixed q8 / q4_1 container (OPEN-PACK-PLAN's q8-source rule)
constexpr size_t Q8_CH = 8704, Q4_CH = 5120, BAD_CH = 1280;
constexpr size_t NCH = 8;                    // (128 rows / 32) x (512 K / 256)
constexpr uint64_t IN_DIM = 512;
const char* Q8_NAME = "model.layers.0.linear_attn.ssm_out_proj.weight";
const char* Q4_NAME = "model.layers.0.mlp.down_proj.weight";
const char* BAD_NAME = "model.layers.0.mlp.up_proj.weight";

/// The plain byte stream test_pack_plan.py's `_lcg_bytes` builds.
std::vector<uint8_t> lcg_bytes(uint32_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        out[i] = static_cast<uint8_t>(s >> 24);
    }
    return out;
}

/// pool chunk index -> file chunk index, recomputed here rather than reached into pools.cpp:
/// the test asserts the law independently (gemv_q4.h's band law).
std::vector<size_t> band_perm(size_t nch, size_t in_dim) {
    const size_t ncol = in_dim / 256, per_band = in_dim / 128;
    std::vector<size_t> p(nch);
    for (size_t c = 0; c < nch; ++c)
        p[c] = (64 * (c / per_band) + 32 * (c % 2)) / 32 * ncol + 256 * ((c % per_band) / 2) / 256;
    return p;
}

/// Write a synthetic `.q4nx` (safetensors: 8-byte header length, JSON header, data) from
/// {tensor name, chunk width, bytes} triples -- the mixed q8 / q4_1 container and the Q4_K
/// one differ only in what they hold.
struct Tensor {
    const char* name;
    size_t ch;                    ///< BYTES per row (for an I8 quantized tensor, the chunk width)
    const std::vector<uint8_t>* data;
    const char* dtype = "I8";     ///< "BF16" for the embedding / norm tensors
    size_t cols = 0;              ///< the shape's trailing dim; defaults to `ch`, which is
                                  ///< right for I8 and half the byte count for BF16
};

std::string write_container(const std::string& stem, const std::vector<Tensor>& ts, const std::string& meta = "") {
    std::string hdr = meta.empty() ? "{" : "{\"__metadata__\":" + meta;
    size_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const size_t n = ts[i].data->size();
        const size_t cols = ts[i].cols ? ts[i].cols : ts[i].ch;
        hdr += (i || !meta.empty() ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
               "\",\"shape\":[" + std::to_string(n / ts[i].ch) + "," + std::to_string(cols) +
               "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}";
        off += n;
    }
    hdr += "}";
    const std::string path = (std::filesystem::temp_directory_path() / (stem + ".q4nx")).string();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const Tensor& t : ts)
        f.write(reinterpret_cast<const char*>(t.data->data()), static_cast<std::streamsize>(t.data->size()));
    f.close();
    return path;
}

open_qwen36::PackOp q8_perm_op(const char* tensor, uint64_t dst) {
    open_qwen36::PackOp op;
    op.op = "q8_perm";
    op.tensor = tensor;
    op.dst = dst;
    op.nch = 2 * NCH;            // POOL half-tiles: twice the source chunks
    op.in_dim = IN_DIM;
    return op;
}

open_qwen36::PackOp std_perm_op(const char* tensor, uint64_t dst) {
    open_qwen36::PackOp op;
    op.op = "std_perm";
    op.tensor = tensor;
    op.dst = dst;
    op.nch = NCH;
    op.in_dim = IN_DIM;
    return op;
}

// Traces: OPEN-UNO-LORA (uno.q4nx records its adapter's noise range in __metadata__)
void metadata_tests() {
    const std::vector<uint8_t> q4 = lcg_bytes(0x5EEDu, NCH * Q4_CH);
    const std::string path = write_container("open_qwen36_meta_test", {{Q4_NAME, Q4_CH, &q4}},
                                             "{\"uno_noise_high\":\"100256\",\"uno_scale\":\"64.0\"}");
    {
        open_qwen36::Q4nxFile f(path);
        check(f.metadata("uno_noise_high") == "100256" && f.metadata("uno_scale") == "64.0",
              "__metadata__: the header's strings are kept (uno_noise_high)");
        check(f.metadata("absent").empty() && f.tensor_count() == 1 && f.has(Q4_NAME),
              "__metadata__: a missing key reads empty, and the metadata is not a tensor");
    }
    std::filesystem::remove(path);
}

void mixed_container_tests() {
    const std::vector<uint8_t> q8 = q8_vector(NCH);
    const std::vector<uint8_t> q4 = lcg_bytes(0x1234567u, NCH * Q4_CH);
    const std::vector<uint8_t> bad = lcg_bytes(0x89ABCDEu, NCH * BAD_CH);
    const std::string path = write_container("open_qwen36_pools_test",
                                             {{Q8_NAME, Q8_CH, &q8}, {Q4_NAME, Q4_CH, &q4}, {BAD_NAME, BAD_CH, &bad}});
    open_qwen36::Q4nxFile f(path);

    check(f.chunk_bytes(Q8_NAME) == Q8_CH && f.chunk_bytes(Q4_NAME) == Q4_CH &&
              f.chunk_bytes(BAD_NAME) == BAD_CH,
          "the chunk format is read per tensor, not guessed for the whole file");

    std::vector<uint8_t> pool(2 * NCH * Q4_CH, 0);
    open_qwen36::pools::apply(std_perm_op(Q8_NAME, 0), f, 0, pool.data(), pool.size(), Q4_CH);
    open_qwen36::pools::apply(std_perm_op(Q4_NAME, NCH * Q4_CH), f, 0, pool.data(), pool.size(), Q4_CH);

    // (b) the q8 half is requant_q4_1 of the q8 chunks in the SAME band order
    std::vector<uint8_t> want8(NCH * Q4_CH);
    requant_q4_1_chunks(q8.data(), NCH, want8.data());
    const auto perm = band_perm(NCH, IN_DIM);
    bool ok8 = true, ok4 = true;
    for (size_t c = 0; c < NCH && ok8; ++c)
        ok8 = std::memcmp(pool.data() + c * Q4_CH, want8.data() + perm[c] * Q4_CH, Q4_CH) == 0;
    check(ok8, "std_perm: a q8 source packs as the re-quantized q4_1, same chunk order");

    // (c) the q4_1 half is the verbatim chunk copy it always was
    for (size_t c = 0; c < NCH && ok4; ++c)
        ok4 = std::memcmp(pool.data() + (NCH + c) * Q4_CH, q4.data() + perm[c] * Q4_CH, Q4_CH) == 0;
    check(ok4, "std_perm: a q4_1 source beside it is still copied chunk for chunk");

    // (a) both packers on the same bytes
    const uint64_t got = fnv1a(pool.data(), pool.size());
    std::printf("      mixed pool fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == MIXED_FNV1A, "mixed q8 / q4_1 pool: byte-identical to the NumPy packer");

    // the refusal names the tensor and the byte count
    std::string msg;
    try {
        open_qwen36::pools::apply(std_perm_op(BAD_NAME, 0), f, 0, pool.data(), pool.size(), Q4_CH);
    } catch (const std::exception& e) {
        msg = e.what();
    }
    check(msg.find("mlp.up_proj.weight") != std::string::npos &&
              msg.find("1280 is a smaller chunk geometry") != std::string::npos,
          "a 1280-byte chunk tensor is refused, naming it and 1280 (\"" + msg + "\")");

    // ---- OPEN-QUANT-Q8: the same q8 tensor streamed AT q8, through q8_perm
    std::vector<uint8_t> q8pool(2 * NCH * Q4_CH, 0);
    open_qwen36::pools::apply(q8_perm_op(Q8_NAME, 0), f, 0, q8pool.data(), q8pool.size(), Q4_CH);

    // the split is a byte permutation: codes verbatim, scales gathered, tail zero
    bool split_ok = true;
    for (size_t c = 0; c < NCH && split_ok; ++c)
        for (unsigned h = 0; h < 2 && split_ok; ++h) {
            std::vector<uint8_t> want(Q4_CH);
            q8_half_tile(q8.data() + c * Q8_CH, h, want.data());
            split_ok = std::memcmp(want.data() + 256, q8.data() + c * Q8_CH + 512 + h * 4096, 4096) == 0;
            for (unsigned kb = 0; kb < 8 && split_ok; ++kb)
                for (unsigned r = 0; r < 16 && split_ok; ++r)
                    split_ok = std::memcmp(want.data() + 2 * (kb * 16 + r),
                                           q8.data() + c * Q8_CH + 2 * (kb * 32 + 16 * h + r), 2) == 0;
            for (size_t i = 4352; i < Q4_CH && split_ok; ++i) split_ok = want[i] == 0;
        }
    check(split_ok, "q8_perm: the 16-row half-tile is a byte permutation of the container chunk");

    // the band law, against a placement recomputed here
    bool law_ok = true;
    const size_t per_band = IN_DIM / 64, ncol = IN_DIM / 256;
    for (size_t c = 0; c < 2 * NCH && law_ok; ++c) {
        const size_t band = c / per_band, cc = c % per_band, part = cc % 4, kt = cc / 4;
        std::vector<uint8_t> want(Q4_CH);
        q8_half_tile(q8.data() + ((2 * band + part / 2) * ncol + kt) * Q8_CH,
                     static_cast<unsigned>(part % 2), want.data());
        law_ok = std::memcmp(q8pool.data() + c * Q4_CH, want.data(), Q4_CH) == 0;
    }
    check(law_ok, "q8_perm: half-tile c of a band holds rows 16*(c%4), k-tile c/4");

    const uint64_t gotq8 = fnv1a(q8pool.data(), q8pool.size());
    std::printf("      q8 pool fnv1a = 0x%016llx\n", static_cast<unsigned long long>(gotq8));
    check(gotq8 == Q8_POOL_FNV1A, "q8_perm pool: byte-identical to the NumPy packer");
    check(q8pool.size() == 2 * NCH * Q4_CH, "a q8 projection occupies twice the q4_1 bytes");

    // a container that disagrees with the manifest's role is refused, naming the tensor
    msg.clear();
    try {
        open_qwen36::pools::apply(q8_perm_op(Q4_NAME, 0), f, 0, q8pool.data(), q8pool.size(), Q4_CH);
    } catch (const std::exception& e) {
        msg = e.what();
    }
    check(msg.find("mlp.down_proj.weight") != std::string::npos && msg.find("5120") != std::string::npos &&
              msg.find("8704") != std::string::npos,
          "q8_perm over a q4_1 tensor is refused, naming it (\"" + msg + "\")");

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---- OPEN-QUANT-Q4K: a Q4_K source (4736-byte chunks, what OFLM 1.0.3+ writes)
constexpr size_t Q4K_CH = 4736;
const char* Q4K_NAME = "model.layers.0.mlp.gate_proj.weight";

/// The Q4_K test vector specs/open-engine/tests/test_quant_q4k.py builds byte for byte:
/// per chunk one LCG seeded from the chunk index; 4608 plain bytes (uint8 scales, uint8
/// mins, nibbles), then 32 bf16 `S` with exponent 0x76 and 32 bf16 `M` with the same
/// exponent and the sign bit set -- a Q4_K min is stored already negated.
std::vector<uint8_t> q4k_vector(size_t nch) {
    std::vector<uint8_t> out(nch * Q4K_CH);
    for (size_t c = 0; c < nch; ++c) {
        uint32_t s = 0x9E3779B9u * static_cast<uint32_t>(c + 1);
        uint8_t* p = out.data() + c * Q4K_CH;
        for (size_t i = 0; i < 4608; ++i) {
            s = s * 1664525u + 1013904223u;
            p[i] = static_cast<uint8_t>(s >> 24);
        }
        for (size_t i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = static_cast<uint16_t>(0x3B00u | (s >> 24));
            std::memcpy(p + 4608 + 2 * i, &h, 2);
        }
        for (size_t i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = static_cast<uint16_t>(0xBB00u | (s >> 24));
            std::memcpy(p + 4672 + 2 * i, &h, 2);
        }
    }
    return out;
}

/// A Q4_K chunk's value at (row, block, lane), read straight off the layout rather than
/// through the transcode: value = S[r]*scales[b*32+r]*nib + M[r]*mins[b*32+r]. The two
/// terms come back separately because each is rounded once by the transcode, so the error
/// bound is 2^-8 * (|scale term| + |min term|) -- and where the two cancel, that is much
/// larger than 2^-8 * |value|.
std::pair<double, double> q4k_terms(const uint8_t* chunk, unsigned r, unsigned b, unsigned i) {
    auto f32 = [](uint16_t h) {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return static_cast<double>(f);
    };
    uint16_t sh, mh;
    std::memcpy(&sh, chunk + 4608 + 2 * r, 2);
    std::memcpy(&mh, chunk + 4672 + 2 * r, 2);
    const unsigned k = b * 32 + i;
    const uint8_t byte = chunk[512 + k * 16 + r / 2];
    const unsigned nib = (r % 2) ? (byte >> 4) : (byte & 0xF);
    return {nib * f32(sh) * chunk[b * 32 + r], f32(mh) * chunk[256 + b * 32 + r]};
}

void q4k_container_tests() {
    const std::vector<uint8_t> q4k = q4k_vector(NCH);
    const std::vector<uint8_t> q4 = lcg_bytes(0x1234567u, NCH * Q4_CH);
    const std::vector<uint8_t> bad = lcg_bytes(0x89ABCDEu, NCH * BAD_CH);
    const std::string path = write_container("open_qwen36_pools_test_q4k",
                                             {{Q4K_NAME, Q4K_CH, &q4k}, {Q4_NAME, Q4_CH, &q4}, {BAD_NAME, BAD_CH, &bad}});
    open_qwen36::Q4nxFile f(path);
    check(f.chunk_bytes(Q4K_NAME) == Q4K_CH, "a Q4_K tensor's chunk width is read per tensor");

    // the transcode itself: the reading is the container's value up to the bf16 rounding of
    // the two products -- a half-ulp each, 2^-8 relative
    std::vector<uint8_t> tr(NCH * Q4_CH);
    q4k_to_q4_1_chunks(q4k.data(), NCH, tr.data());
    double worst = 0.0;
    bool moved = false;
    for (size_t c = 0; c < NCH; ++c)
        for (unsigned r = 0; r < 32; ++r)
            for (unsigned b = 0; b < 8; ++b)
                for (unsigned i = 0; i < 32; ++i) {
                    const auto t = q4k_terms(q4k.data() + c * Q4K_CH, r, b, i);
                    const double want = t.first + t.second;
                    const double got = q4_read(tr.data() + c * Q4_CH, r, b, i);
                    const double tol = (0x1p-8 + 0x1p-20) * (std::abs(t.first) + std::abs(t.second));
                    worst = std::max(worst, std::abs(got - want) / (tol + 1e-300));
                    moved = moved || got != want;
                }
    check(worst <= 1.0, "q4k_to_q4_1: within a bf16 half-ulp of the container's value (worst " +
                            std::to_string(worst) + " x the bound)");
    check(moved, "q4k_to_q4_1: the rounding is really exercised");

    const uint64_t gott = fnv1a(tr.data(), tr.size());
    std::printf("      q4k transcode fnv1a = 0x%016llx\n", static_cast<unsigned long long>(gott));
    check(gott == Q4K_TRANSCODE_FNV1A, "q4k_to_q4_1: byte-identical to the NumPy transcode");

    // as a pack source: the permutation is applied to transcoded chunks, exactly as to
    // file chunks, and a q4_1 tensor beside it is still a verbatim copy
    std::vector<uint8_t> pool(2 * NCH * Q4_CH, 0);
    open_qwen36::pools::apply(std_perm_op(Q4K_NAME, 0), f, 0, pool.data(), pool.size(), Q4_CH);
    open_qwen36::pools::apply(std_perm_op(Q4_NAME, NCH * Q4_CH), f, 0, pool.data(), pool.size(), Q4_CH);
    const auto perm = band_perm(NCH, IN_DIM);
    bool okk = true, ok4 = true;
    for (size_t c = 0; c < NCH && okk; ++c)
        okk = std::memcmp(pool.data() + c * Q4_CH, tr.data() + perm[c] * Q4_CH, Q4_CH) == 0;
    check(okk, "std_perm: a Q4_K source packs as the transcoded q4_1, same chunk order");
    for (size_t c = 0; c < NCH && ok4; ++c)
        ok4 = std::memcmp(pool.data() + (NCH + c) * Q4_CH, q4.data() + perm[c] * Q4_CH, Q4_CH) == 0;
    check(ok4, "std_perm: a q4_1 source beside a Q4_K one is still copied chunk for chunk");

    const uint64_t got = fnv1a(pool.data(), pool.size());
    std::printf("      q4k pool fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == Q4K_POOL_FNV1A, "Q4_K / q4_1 pool: byte-identical to the NumPy packer");

    // a kernel set that streams this projection at q8 is not satisfied by Q4_K
    std::string msg;
    try {
        open_qwen36::pools::apply(q8_perm_op(Q4K_NAME, 0), f, 0, pool.data(), pool.size(), Q4_CH);
    } catch (const std::exception& e) {
        msg = e.what();
    }
    check(msg.find("mlp.gate_proj.weight") != std::string::npos && msg.find("4736") != std::string::npos &&
              msg.find("8704") != std::string::npos,
          "q8_perm over a Q4_K tensor is refused, naming it (\"" + msg + "\")");

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

/// A non-unit `RowGlobal::scale` (longrope's attention factor, OPEN-FAMILY-PHI3): the
/// whole-table builder `pools::build_ptab` matches `recipes/pack.py`'s `ptab(..., scale=)`
/// byte for byte. This is the C++ side of a Python-only gap: `test_phi3.py`'s
/// `test_ptab_applies_the_scale_to_cos_and_sin` checked only `pack.ptab`, so a Python/C++
/// mismatch on the scaled path could have reached hardware unnoticed.
constexpr uint64_t PTAB_SCALE_FNV1A = 0x091cd4029a9681a8ull;

/// OPEN-EMBED-STRIDE: one row of a BF16 embedding whose container width is NARROWER than
/// the buffer the caller wants it in. `Core::step_impl` passes the manifest's `hidden` as
/// both the destination width and the source stride, so on a family whose buffer width is
/// padded above the model's own (OPEN-WIDTH-PAD puts GPT-OSS's 2880 at 3072) every row but
/// the first was read from the wrong offset -- and the bounds check, computed at the padded
/// stride, only fires near the top of the vocabulary, so most of it was silently wrong.
/// The stride now comes from the container's own trailing shape dimension.
void embed_stride_tests() {
    std::printf("  -- OPEN-EMBED-STRIDE\n");
    const size_t ROWS = 7, SRC = 2880, DST = 3072;

    // The fixture is written as bf16 BIT PATTERNS and the expected float derived from them,
    // so no value has to survive a round trip: 0x3C00..0x3FFF is finite and normal, and the
    // pattern varies with both row and column.
    auto bits = [](size_t r, size_t c) {
        return static_cast<uint16_t>(0x3C00u + ((r * 9176u + c * 37u + (c >> 3)) & 0x03FFu));
    };
    auto as_float = [](uint16_t b) {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto want = [&](size_t r, size_t c) { return as_float(bits(r, c)); };
    std::vector<uint8_t> emb(ROWS * SRC * 2);
    for (size_t r = 0; r < ROWS; ++r)
        for (size_t c = 0; c < SRC; ++c) {
            const uint16_t b = bits(r, c);
            std::memcpy(emb.data() + (r * SRC + c) * 2, &b, 2);
        }
    const char* NAME = "model.embed_tokens.weight";
    const std::string path = write_container("open_qwen36_embed_stride",
                                             {{NAME, SRC * 2, &emb, "BF16", SRC}});
    open_qwen36::Q4nxFile f(path);

    // The discriminating row: at the padded stride, row 5 would start at 5*3072*2 = 30720
    // instead of 5*2880*2 = 28800, and the tensor is 40320 bytes, so the old bounds check
    // (6*3072*2 = 36864) passes and hands back the wrong values with nothing raised.
    std::vector<float> out(DST, -1.0f);
    f.bf16_row(NAME, 5, DST, out.data());
    bool ok = true;
    for (size_t c = 0; c < SRC && ok; ++c) ok = out[c] == want(5, c);
    check(ok, "bf16_row: a narrow row is read at the CONTAINER's stride, not the caller's width");
    bool zeroed = true;
    for (size_t c = SRC; c < DST && zeroed; ++c) zeroed = out[c] == 0.0f;
    check(zeroed, "bf16_row: the padded tail is zeroed, not left as whatever was in the buffer");

    // It is a real discrimination: the padded stride lands on other bytes entirely.
    check(want(5, 0) != want(6, 0), "the fixture distinguishes rows");
    size_t ndiff = 0;
    for (size_t c = 0; c < SRC; ++c) {
        uint16_t b;
        std::memcpy(&b, emb.data() + (5 * DST + c) * 2, 2);       // what the old code read
        if (as_float(b) != out[c]) ++ndiff;
    }
    const bool differs = ndiff > SRC / 2;
    check(differs, "bf16_row: reading at the padded stride really would return other values");

    // Row 0 was always right, which is why this hid: only the stride multiplies.
    std::vector<float> row0(DST, -1.0f);
    f.bf16_row(NAME, 0, DST, row0.data());
    ok = true;
    for (size_t c = 0; c < SRC && ok; ++c) ok = row0[c] == want(0, c);
    check(ok, "bf16_row: row 0 is unchanged (the offset is row * stride, so only row > 0 moved)");

    // An exact-width read is the shipped path and must not move.
    std::vector<float> exact(SRC, -1.0f);
    f.bf16_row(NAME, 3, SRC, exact.data());
    ok = true;
    for (size_t c = 0; c < SRC && ok; ++c) ok = exact[c] == want(3, c);
    check(ok, "bf16_row: a caller whose width equals the container's reads exactly as before");

    // A width NARROWER than the container's row is a dropped channel, not a pad.
    bool threw = false;
    std::string msg;
    try {
        std::vector<float> narrow(SRC - 64);
        f.bf16_row(NAME, 0, SRC - 64, narrow.data());
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    check(threw && msg.find("2880") != std::string::npos,
          "bf16_row: a destination narrower than the container's row is refused, naming both widths"
          + std::string(threw ? " (\"" + msg + "\")" : ""));

    // The bounds check is at the container's stride: row 6 is the last one. Computed at
    // the PADDED stride it fires here instead -- the loud half of the same bug, and the
    // reason only the top of a real vocabulary ever threw.
    threw = false;
    try {
        f.bf16_row(NAME, ROWS - 1, DST, out.data());
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    check(!threw, "bf16_row: the LAST real row is readable into a padded buffer" +
                      std::string(threw ? " (got \"" + msg + "\")" : ""));

    threw = false;
    try {
        f.bf16_row(NAME, ROWS, DST, out.data());
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "bf16_row: a row past the end is refused, counted at the container's stride");
    // The container stays mapped for the life of `f`, so the temp file is left where the
    // other container tests in this file leave theirs.
}

// ---- OPEN-PACK-CHUNK-FUSE: GPT-OSS's 2560-byte chunks, in the supertile raster, fused
// into the pool's 5120-byte ones. `src_dim` 2944 is 23 column blocks against the 24 a
// 3072-wide pool wants, so the 24th is synthesised as zeros and the fuse and the pad are
// one pass. specs/open-engine/tests/test_chunk_fuse.py builds the same bytes and asserts
// the same hash.
constexpr size_t F_IN_DIM = 3072, F_SRC_DIM = 2944;
constexpr size_t F_NCOL128 = F_SRC_DIM / 128;      // 23
constexpr size_t F_NRB = 8;                        // row blocks = 4 bands
constexpr size_t F_NCH = F_NRB / 2 * (F_IN_DIM / 128);   // 4 bands of 24 pool chunks
constexpr size_t Q4_HALF_CH = 2560;
const char* F_NAME = "model.layers.0.self_attn.q_proj.weight";

open_qwen36::PackOp fuse_op(uint64_t nch, uint64_t in_dim, uint64_t src_dim, uint64_t rg) {
    open_qwen36::PackOp op;
    op.op = "std_fuse";
    op.tensor = F_NAME;
    op.dst = 0;
    op.nch = nch;
    op.in_dim = in_dim;
    op.src_dim = src_dim;
    op.rg = rg;
    return op;
}

void chunk_fuse_tests() {
    std::printf("  -- OPEN-PACK-CHUNK-FUSE\n");
    const std::vector<uint8_t> src = lcg_bytes(0x5EEDFACEu, F_NRB * F_NCOL128 * Q4_HALF_CH);
    const std::string path = write_container("open_qwen36_fuse_test",
                                             {{F_NAME, Q4_HALF_CH, &src}});
    open_qwen36::Q4nxFile f(path);
    check(f.chunk_bytes(F_NAME) == Q4_HALF_CH, "the container's chunk width is read as 2560");

    std::vector<uint8_t> pool(F_NCH * 5120);
    open_qwen36::pools::apply(fuse_op(F_NCH, F_IN_DIM, F_SRC_DIM, 4), f, 0, pool.data(), pool.size(), 5120);

    // Every pool chunk holds the k-tile's two halves, located by the supertile law, with an
    // all-zero high half at the last k-tile. Recomputed here rather than reached into
    // pools.cpp, so the test asserts the law independently.
    const size_t per_band = F_IN_DIM / 128;
    bool placed = true, zeroed = true;
    size_t nsynth = 0;
    for (size_t c = 0; c < F_NCH && placed && zeroed; ++c) {
        const size_t rb = 2 * (c / per_band) + c % 2, kt = (c % per_band) / 2;
        const uint8_t* out = pool.data() + c * 5120;
        for (unsigned half = 0; half < 2; ++half) {
            const size_t q = 2 * kt + half;
            const size_t meta = half ? 256 : 0, m_off = half ? 768 : 512;
            const size_t n0 = half ? 2048 : 1024, n1 = half ? 4096 : 3072;
            if (q >= F_NCOL128) {                       // the synthesised column block
                ++nsynth;
                for (size_t i = 0; i < 256 && zeroed; ++i) zeroed = out[meta + i] == 0 && out[m_off + i] == 0;
                for (size_t i = 0; i < 1024 && zeroed; ++i) zeroed = out[n0 + i] == 0 && out[n1 + i] == 0;
                continue;
            }
            const uint8_t* a = src.data() + (((rb / 4) * F_NCOL128 + q) * 4 + rb % 4) * Q4_HALF_CH;
            placed = placed && std::memcmp(out + meta, a + 0, 256) == 0
                            && std::memcmp(out + m_off, a + 256, 256) == 0
                            && std::memcmp(out + n0, a + 512, 1024) == 0
                            && std::memcmp(out + n1, a + 1536, 1024) == 0;
        }
    }
    check(placed, "std_fuse: every pool chunk is its k-tile's two halves, in the supertile raster");
    check(zeroed && nsynth == 2 * (F_NRB / 2),
          "std_fuse: the column block past the container's width is synthesised as zeros");

    const uint64_t got = fnv1a(pool.data(), pool.size());
    std::printf("      fuse pool fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == FUSE_POOL_FNV1A, "std_fuse pool: byte-identical to the NumPy packer");

    // A container at the ordinary 5120 is not a std_fuse source: the geometry AND the
    // raster differ, so falling through to the q4_1 path would place real bytes wrongly.
    const std::vector<uint8_t> wide = lcg_bytes(0x11111111u, 8 * 5120);
    const std::string wpath = write_container("open_qwen36_fuse_test_wide", {{F_NAME, 5120, &wide}});
    open_qwen36::Q4nxFile wf(wpath);
    std::string msg;
    try {
        std::vector<uint8_t> p2(2 * 5120);
        open_qwen36::pools::apply(fuse_op(2, 512, 512, 4), wf, 0, p2.data(), p2.size(), 5120);
    } catch (const std::exception& e) {
        msg = e.what();
    }
    check(msg.find("2560-byte chunks") != std::string::npos,
          "std_fuse over a 5120-byte container is refused, naming both widths (\"" + msg + "\")");

    // And the guards the width rule puts on std_perm hold here too.
    msg.clear();
    try {
        std::vector<uint8_t> p3(F_NCH * 5120);
        open_qwen36::pools::apply(fuse_op(F_NCH, F_SRC_DIM, F_SRC_DIM, 4), f, 0, p3.data(), p3.size(), 5120);
    } catch (const std::exception& e) {
        msg = e.what();
    }
    check(msg.find("256-column k-tiles") != std::string::npos,
          "std_fuse: a pool width that does not tile the chunk is refused (\"" + msg + "\")");
}

/// OPEN-WIDTH-PAD, the C++ half: both band laws floor `in_dim / 256`, so a manifest
/// carrying a width that does not tile the chunk would pack a pool whose chunks alias onto
/// each other -- full, plausible and wrong. recipes/pack.py raises on the same widths; the
/// two interpreters must refuse the same things, not only produce the same bytes.
void ktile_guard_tests() {
    std::printf("  -- OPEN-WIDTH-PAD (the packer's half)\n");
    const std::vector<uint8_t> q4 = lcg_bytes(0x2468ACEu, 64 * Q4_CH);
    const std::vector<uint8_t> q8 = q8_vector(64);
    const std::string path = write_container("open_qwen36_ktile_test",
                                             {{Q4_NAME, Q4_CH, &q4}, {Q8_NAME, Q8_CH, &q8}});
    open_qwen36::Q4nxFile f(path);
    std::vector<uint8_t> pool(64 * Q4_CH);

    // The q8 arm needs a q8 tensor: `apply` checks the container's format before it reaches
    // the band law, so a q4_1 source would be refused for the other reason first.
    for (const auto& arm : {std::make_pair("std_perm", Q4_NAME), std::make_pair("q8_perm", Q8_NAME)}) {
        std::string msg;
        try {
            open_qwen36::PackOp p;
            p.op = arm.first;
            p.tensor = arm.second;
            p.dst = 0;
            p.nch = 46;
            p.in_dim = 2944;                      // the width GPT-OSS's container ships
            open_qwen36::pools::apply(p, f, 0, pool.data(), pool.size(), Q4_CH);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        check(msg.find("256-column k-tiles") != std::string::npos && msg.find(arm.first) != std::string::npos,
              std::string(arm.first) + ": a width that does not tile the chunk is refused, naming it (\"" + msg + "\")");
    }

    // and a width that does tile still packs, so the guard is not refusing everything
    open_qwen36::PackOp ok = std_perm_op(Q4_NAME, 0);
    bool threw = false;
    try {
        open_qwen36::pools::apply(ok, f, 0, pool.data(), pool.size(), Q4_CH);
    } catch (const std::exception&) {
        threw = true;
    }
    check(!threw, "std_perm at a width that does tile the chunk is untouched");
}

void ptab_scale_tests() {
    open_qwen36::Manifest m;
    m.rotary_dim = 8;
    m.ptab_row = 1024;
    open_qwen36::RowGlobal g;
    g.inv_freq = {0.5, 0.25, 0.125, 0.0625};
    g.scale = 1.19;
    g.window = 0;
    const size_t rows = 6;
    std::vector<uint8_t> t(rows * m.ptab_row);
    open_qwen36::pools::build_ptab(m, g, rows, t.data());

    // cos/sin at row p, pair i: scale * cos(p * inv_freq[i]) / sin(...), at +512 / +512+2*half
    const size_t half = g.inv_freq.size();
    bool ok = true;
    for (size_t p = 0; p < rows && ok; ++p) {
        for (size_t i = 0; i < half && ok; ++i) {
            float c, s;
            std::memcpy(&c, t.data() + p * m.ptab_row + 512 + 4 * i, 4);
            std::memcpy(&s, t.data() + p * m.ptab_row + 512 + 4 * half + 4 * i, 4);
            const double ang = static_cast<double>(p) * g.inv_freq[i];
            ok = std::abs(c - static_cast<float>(g.scale * std::cos(ang))) < 1e-6f &&
                 std::abs(s - static_cast<float>(g.scale * std::sin(ang))) < 1e-6f;
        }
    }
    check(ok, "build_ptab: a non-unit scale multiplies both cos and sin");
    const uint64_t got = fnv1a(t.data(), t.size());
    std::printf("      ptab scale fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == PTAB_SCALE_FNV1A, "build_ptab: byte-identical to recipes/pack.py's ptab(..., scale=)");

    // unit scale (every other family) is the unscaled table -- the key does not move it
    open_qwen36::RowGlobal g1 = g;
    g1.scale = 1.0;
    std::vector<uint8_t> t1(rows * m.ptab_row);
    open_qwen36::pools::build_ptab(m, g1, rows, t1.data());
    bool differs = std::memcmp(t.data(), t1.data(), t.size()) != 0;
    check(differs, "build_ptab: a non-unit scale actually changes the bytes (not silently ignored)");
}

/// Phi-3's longrope, the full mechanism: row r reads `long_inv_freq` once r >= switch_row,
/// `inv_freq` before it, together with the attention scale (OPEN-FAMILY-PHI3). The C++ side
/// of `test_phi3.py`'s `test_ptab_switches_table_per_row_at_the_threshold` /
/// `test_numpy_and_cpp_agree_on_a_switched_and_scaled_ptab`: a C++-only regression in the
/// switch itself (as opposed to a plain scale) could otherwise pass every Python test.
constexpr uint64_t PTAB_SWITCH_FNV1A = 0x7000741bf5ffa40bull;

void ptab_switch_tests() {
    open_qwen36::Manifest m;
    m.rotary_dim = 8;
    m.ptab_row = 1024;
    open_qwen36::RowGlobal g;
    g.inv_freq = {0.5, 0.25, 0.125, 0.0625};
    g.long_inv_freq = {3.0, 1.5, 0.75, 0.375};
    g.switch_row = 4;
    g.scale = 1.19;
    const size_t rows = 10, half = g.inv_freq.size();
    std::vector<uint8_t> t(rows * m.ptab_row);
    open_qwen36::pools::build_ptab(m, g, rows, t.data());

    bool ok = true;
    for (size_t p = 0; p < rows && ok; ++p) {
        const std::vector<double>& freq = (p >= g.switch_row) ? g.long_inv_freq : g.inv_freq;
        for (size_t i = 0; i < half && ok; ++i) {
            float c, s;
            std::memcpy(&c, t.data() + p * m.ptab_row + 512 + 4 * i, 4);
            std::memcpy(&s, t.data() + p * m.ptab_row + 512 + 4 * half + 4 * i, 4);
            const double ang = static_cast<double>(p) * freq[i];
            ok = std::abs(c - static_cast<float>(g.scale * std::cos(ang))) < 1e-6f &&
                 std::abs(s - static_cast<float>(g.scale * std::sin(ang))) < 1e-6f;
        }
    }
    check(ok, "build_ptab: row r reads long_inv_freq once r >= switch_row, inv_freq before it");
    const uint64_t got = fnv1a(t.data(), t.size());
    std::printf("      ptab switch fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == PTAB_SWITCH_FNV1A, "build_ptab: byte-identical to recipes/pack.py's switched ptab");

    // kSwitchNever (every other family): switch_row so large that row >= switch_row never
    // holds, so long_inv_freq (here left empty, as an unused RowGlobal always has it) is
    // never read even though the field exists on the struct.
    open_qwen36::RowGlobal g2;
    g2.inv_freq = g.inv_freq;
    check(g2.switch_row == open_qwen36::RowGlobal::kSwitchNever, "RowGlobal: switch_row defaults to kSwitchNever");
    std::vector<uint8_t> t2(rows * m.ptab_row);
    open_qwen36::pools::build_ptab(m, g2, rows, t2.data());   // must not read g2.long_inv_freq (empty)
    for (size_t p = 0; p < rows && ok; ++p)
        for (size_t i = 0; i < half && ok; ++i) {
            float c;
            std::memcpy(&c, t2.data() + p * m.ptab_row + 512 + 4 * i, 4);
            ok = std::abs(c - static_cast<float>(std::cos(static_cast<double>(p) * g.inv_freq[i]))) < 1e-6f;
        }
    check(ok, "build_ptab: kSwitchNever reads inv_freq for every row, long_inv_freq never touched");
}

}  // namespace

// Integer sums of Inkling grouped prefill: the packed activation and weight records, run through the
// arithmetic of block_expert.cc apply_int and unpacked, against the FP64 product of the values the records hold.
void inkling_int_sums_tests() {
    using namespace open_qwen36;
    using namespace open_qwen36::pools::inkling2_block;
    const size_t n = tile_n * array_cols, k = 4 * tile_k, chunks_k = k / tile_k, groups = n / tile_n, rows = 13;
    uint32_t state = 0x1234ABCDu;
    const auto next = [&] { return state = state * 1664525u + 1013904223u; };
    const auto unit = [&] { return static_cast<float>(next() >> 8) / 8388608.0f - 1.0f; };   // [-1, 1)
    // Q8_0 rows: [fp16 scale][32 int8] per 32 weights, scales over 2^6 and of both signs.
    std::vector<uint8_t> src(n * chunks_k * 34);
    std::vector<double> weights(n * k);
    for (size_t o = 0; o < n; ++o)
        for (size_t b = 0; b < chunks_k; ++b) {
            auto* block = src.data() + (o * chunks_k + b) * 34;
            const float value = std::ldexp(0.75f + 0.25f * unit(), -9 - static_cast<int>(next() % 6));
            const uint16_t half = f32_to_fp16(next() % 5 ? value : -value);
            std::memcpy(block, &half, sizeof(half));
            const double scale = bf16_to_f32(f32_to_bf16(fp16_to_f32(half)));   // what the core reads
            for (size_t i = 0; i < tile_k; ++i) {
                const auto code = static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
                block[2 + i] = static_cast<uint8_t>(code);
                weights[o * k + b * tile_k + i] = scale * code;
            }
        }
    std::vector<uint8_t> packed(weight_bytes(false, n, k));
    pack_weights(src.data(), false, n, k, packed.data());
    const int weight_shift = scale_shift(src.data(), false, n, k);
    std::vector<int> row_shifts(tile_m);
    for (int scenario = 0; scenario < 2; ++scenario) {
        const char* tag = scenario ? " [one large K tile]" : " [large inputs in every K tile]";
        // Rows over 2^36 in size; the rows past `rows` are padding. Scenario 0 has a 30x input every 17
        // columns (every K tile has one, so int16 codes bound the error). Scenario 1 has one K tile 1000x the
        // others: the boost of the other tiles and the gain of the pair keep the error at the same level.
        std::vector<float> x(tile_m * k);
        for (size_t r = 0; r < rows; ++r)
            for (size_t i = 0; i < k; ++i)
                x[r * k + i] = std::ldexp(unit(), static_cast<int>(r) * 3 - 12) *
                           (scenario ? (i / tile_k == 1 ? 1000.0f : 1.0f) : (i % 17 ? 1.0f : 30.0f));
        std::vector<uint8_t> a(input_bytes(tile_m, k));
        std::vector<int> weight_shifts(array_cols, weight_shift);
        pack_input_rows(x.data(), rows, tile_m, k, weight_shift, a.data(), row_shifts.data());

        constexpr size_t core_rows = 4;
        const size_t per_column = groups / array_cols, per_core = groups / core_rows;
        std::vector<int32_t> sums(array_cols * groups * tile_m * tile_n, 0);
        const auto* words = reinterpret_cast<const int16_t*>(a.data());
        bool fits = true;
        for (size_t group = 0; group < groups; ++group) {
            const size_t stripe = (group % array_cols) * per_column + group / array_cols;
            int32_t* y = sums.data() + ((stripe % per_core) * core_rows + stripe / per_core) * tile_m * tile_n;
            for (size_t kb = 0; kb < chunks_k; ++kb) {
                const auto* tile = packed.data() + (stripe * chunks_k + kb) * tile_n * 34;
                const auto* codes = words + kb * tile_m * (tile_k + 8);
                for (size_t j = 0; j < tile_n; ++j) {
                    uint16_t scale;
                    std::memcpy(&scale, tile + 2 * j, sizeof(scale));
                    const long m = std::lrint(std::ldexp(static_cast<double>(bf16_to_f32(scale)), codes[0]));
                    fits = fits && m >= -32768 && m <= 32767;
                    for (size_t r = 0; r < tile_m; ++r) {
                        long long dot = 0;
                        for (size_t i = 0; i < tile_k; ++i)
                            dot += static_cast<long long>(
                                       codes[tile_m * 8 + (r / 4) * 4 * tile_k + (i / 8) * 32 + (r % 4) * 8 + i % 8]) *
                                   static_cast<int8_t>(tile[2 * tile_n + ((j / 8) * tile_k + i) * 8 + j % 8]);
                        const int down = codes[8 + r / 2];
                        const long long part = (dot * m + (1ll << (down - 1))) >> down;
                        auto& sum = y[(r / 4) * 4 * tile_n + (j / 8) * 32 + (r % 4) * 8 + j % 8];
                        fits = fits && down >= 6 && std::llabs(sum + part) < (1ll << 31);
                        sum += static_cast<int32_t>(part);
                    }
                }
            }
        }
        check(fits, std::string("inkling int sums: every scale fits int16 and every sum int32") + tag);
        std::vector<float> got(array_cols * tile_m * n);
        const size_t counts[array_cols] = {rows};
        unpack_grouped_sums(reinterpret_cast<const float*>(sums.data()), counts, array_cols, core_rows, n,
                            row_shifts.data(), weight_shifts.data(), got.data());
        double worst = 0;
        for (size_t r = 0; r < rows; ++r) {
            std::vector<double> want(n);
            double norm = 0;
            for (size_t o = 0; o < n; ++o) {
                for (size_t i = 0; i < k; ++i) want[o] += static_cast<double>(x[r * k + i]) * weights[o * k + i];
                norm += want[o] * want[o];
            }
            norm = std::sqrt(norm / n);
            for (size_t o = 0; o < n; ++o) worst = std::max(worst, std::fabs(got[r * n + o] - want[o]) / norm);
        }
        check(worst < 1e-3, "inkling int sums: within 1e-3 of a row's RMS of the FP64 product (worst " +
                                std::to_string(worst) + ")" + tag);
    }
    bool padded = true;
    for (size_t r = rows; r < tile_m; ++r) padded = padded && row_shifts[r] == 0;
    check(padded, "inkling int sums: unused rows have zero codes and no shift");
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not swallow the results so far
    inkling_int_sums_tests();
    // ---- requant_q4_1 on 12 shared chunks
    const size_t NCH = 12;
    std::vector<uint8_t> src = q8_vector(NCH);
    std::vector<uint8_t> out(NCH * 5120);
    requant_q4_1_chunks(src.data(), NCH, out.data());

    // The bound OPEN-FAMILY-QWEN35 states: every value within d/2 of its q4_1 reading.
    double worst = 0.0;
    bool any_nonzero = false;
    for (size_t c = 0; c < NCH; ++c) {
        const uint8_t* q4 = out.data() + c * 5120;
        const uint8_t* q8 = src.data() + c * 8704;
        for (unsigned r = 0; r < 32; ++r)
            for (unsigned b = 0; b < 8; ++b) {
                uint16_t du;
                std::memcpy(&du, q4 + 2 * (b * 32 + r), 2);
                uint32_t u = static_cast<uint32_t>(du) << 16;
                float d;
                std::memcpy(&d, &u, 4);
                for (unsigned i = 0; i < 32; ++i) {
                    const double e = std::abs(static_cast<double>(q8_read(q8, r, b, i)) -
                                              static_cast<double>(q4_read(q4, r, b, i)));
                    if (e > 0.0) any_nonzero = true;
                    if (d > 0.0f) worst = std::max(worst, e / (0.5 * d));
                }
            }
    }
    check(worst <= 1.0 + 1e-9, "requant_q4_1: every value within d/2 of its reading (worst " +
                                   std::to_string(worst) + " x d/2)");
    check(any_nonzero, "requant_q4_1: it really quantizes (the readings are not the q8 values)");

    // The byte-equality gate. This constant is what open_kernels/recipes/pack.py's
    // requant_q4_1 produces on the same vector; tests/test_qwen35.py asserts it too.
    const uint64_t got = fnv1a(out.data(), out.size());
    const uint64_t want = REQUANT_FNV1A;
    std::printf("      requant_q4_1 fnv1a = 0x%016llx\n", static_cast<unsigned long long>(got));
    check(got == want, "requant_q4_1: byte-identical to the NumPy packer");

    // ---- split_q4_1_chunks: a q8 projection as the exact sum of two q4_1 ones (OPEN-PREFILL-BATCH)
    {
        std::vector<uint8_t> hi(NCH * 5120), lo(NCH * 5120);
        open_qwen36::pools::split_q4_1_chunks(src.data(), NCH, true, hi.data());
        open_qwen36::pools::split_q4_1_chunks(src.data(), NCH, false, lo.data());
        bool exact = true;
        for (size_t c = 0; c < NCH && exact; ++c)
            for (unsigned r = 0; r < 32 && exact; ++r)
                for (unsigned b = 0; b < 8 && exact; ++b)
                    for (unsigned i = 0; i < 32 && exact; ++i)
                        exact = q4_read(hi.data() + c * 5120, r, b, i) + q4_read(lo.data() + c * 5120, r, b, i) ==
                                q8_read(src.data() + c * 8704, r, b, i);
        check(exact, "split_q4_1: hi + lo reads back every q8 value exactly");
        const uint64_t gh = fnv1a(hi.data(), hi.size()), gl = fnv1a(lo.data(), lo.size());
        std::printf("      split hi fnv1a = 0x%016llx, lo = 0x%016llx\n", static_cast<unsigned long long>(gh),
                    static_cast<unsigned long long>(gl));
        check(gh == 0x011857df63d905ceull && gl == 0x1a95b8ae739769d2ull, "split_q4_1: byte-identical to the NumPy packer");
    }

    // ---- bf16_gemm: the 12 shared chunks as a [64, 1536] tensor, from q8 and from their q4_1 (OPEN-PACK-PLAN)
    {
        const size_t R = 64, K = 1536, NCOL = K / 256;
        std::vector<uint16_t> b8(R * K), b4(R * K);
        open_qwen36::pools::bf16_gemm_pack(src.data(), true, R, K, b8.data());
        open_qwen36::pools::bf16_gemm_pack(out.data(), false, R, K, b4.data());
        bool ok8 = true, ok4 = true;
        for (size_t row = 0; row < R; ++row)
            for (size_t k = 0; k < K; ++k) {
                const size_t c = (row / 32) * NCOL + k / 256;
                const unsigned rl = static_cast<unsigned>(row % 32), b = static_cast<unsigned>((k % 256) / 32),
                               i = static_cast<unsigned>(k % 32);
                const size_t at = ((row / 64) * (K / 64) + k / 64) * 4096 + (((row % 64) / 4) * 8 + (k % 64) / 8) * 32 +
                                  (row % 4) * 8 + k % 8;
                ok8 = ok8 && b8[at] == open_qwen36::f32_to_bf16(q8_read(src.data() + c * 8704, rl, b, i));
                ok4 = ok4 && b4[at] == open_qwen36::f32_to_bf16(q4_read(out.data() + c * 5120, rl, b, i));
            }
        check(ok8, "bf16_gemm: a q8 source lands as code * scale rounded to bf16 once, in A-block order");
        check(ok4, "bf16_gemm: a q4_1 source lands as m + n * d rounded to bf16 once, in A-block order");
        const uint64_t g8 = fnv1a(reinterpret_cast<const uint8_t*>(b8.data()), b8.size() * 2),
                       g4 = fnv1a(reinterpret_cast<const uint8_t*>(b4.data()), b4.size() * 2);
        std::printf("      bf16_gemm fnv1a q8 = 0x%016llx, q4_1 = 0x%016llx\n", static_cast<unsigned long long>(g8),
                    static_cast<unsigned long long>(g4));
        check(g8 == 0xa1e333116f424dafull && g4 == 0x7018cee99915f0b9ull, "bf16_gemm: byte-identical to the NumPy packer");
    }

    // ---- bfp16_gemm (OPEN-PREFILL-BFP16): the q4_1 chunks twice, a [128, 1536] tensor at row 256 of a 1024-row weight
    {
        const size_t R = 128, K = 1536, N_TOTAL = 1024;
        std::vector<uint8_t> two(out.begin(), out.begin() + 12 * 5120);
        two.insert(two.end(), out.begin(), out.begin() + 12 * 5120);
        std::vector<uint8_t> dst(N_TOTAL * K / 8 * open_qwen36::BFP16_BLOCK_BYTES, 0);
        open_qwen36::pools::bfp16_gemm_pack(two.data(), R, K, 256, N_TOTAL, dst.data());
        const uint64_t gb = fnv1a(dst.data(), dst.size());
        std::printf("      bfp16_gemm fnv1a = 0x%016llx\n", static_cast<unsigned long long>(gb));
        check(gb == 0xb7aece12e88c13afull, "bfp16_gemm: byte-identical to the NumPy packer");
        // OPEN-PREFILL-BFP16-QKV: ksplit 3 is the ksplit 1 row twice, then the encoding of the row minus its value
        std::vector<uint8_t> d3(N_TOTAL * 3 * K / 8 * open_qwen36::BFP16_BLOCK_BYTES, 0);
        open_qwen36::pools::bfp16_gemm_pack(two.data(), R, K, 256, N_TOTAL, d3.data(), "", 3);
        const open_qwen36::Bfp16Tiling t;
        bool ks = true;
        double lo_err = 0;
        for (size_t r = 0; r < R && ks; ++r) {
            const uint8_t* r1 = dst.data() + open_qwen36::bfp16_b_offset(256 + r, 0, N_TOTAL, K, t);
            const uint8_t* r3 = d3.data() + open_qwen36::bfp16_b_offset(256 + r, 0, N_TOTAL, 3 * K, t);
            for (size_t cb = 0; cb < K / 8 && ks; ++cb) {
                const uint8_t* hi = r1 + open_qwen36::bfp16_b_row_block(0, cb, t);
                ks = std::memcmp(r3 + open_qwen36::bfp16_b_row_block(0, cb, t), hi, 9) == 0 &&
                     std::memcmp(r3 + open_qwen36::bfp16_b_row_block(0, cb + K / 8, t), hi, 9) == 0;
                float h[8], l[8];
                open_qwen36::bfp16_decode_block(hi, h);
                open_qwen36::bfp16_decode_block(r3 + open_qwen36::bfp16_b_row_block(0, cb + 2 * K / 8, t), l);
                double hm = 0, lm = 0;
                for (int i = 0; i < 8; ++i) hm = std::max(hm, static_cast<double>(std::fabs(h[i]))), lm = std::max(lm, static_cast<double>(std::fabs(l[i])));
                if (hm > 0) lo_err = std::max(lo_err, lm / hm);
            }
        }
        check(ks && lo_err < 1.0 / 64, "bfp16_gemm ksplit 3: [hi | hi | lo], hi the ksplit 1 blocks, lo under 2^-6 of hi");
        // OPEN-PREFILL-BFP16-FFN: the same chunks four times as a [512, 1536] gate and up, halves of a 1024-row glu weight
        std::vector<uint8_t> four;
        for (int i = 0; i < 4; ++i) four.insert(four.end(), two.begin(), two.end());
        std::vector<uint8_t> glu(N_TOTAL * K / 8 * open_qwen36::BFP16_BLOCK_BYTES, 0);
        open_qwen36::pools::bfp16_gemm_pack(four.data(), 512, K, 0, N_TOTAL, glu.data(), "gate");
        open_qwen36::pools::bfp16_gemm_pack(four.data(), 512, K, 0, N_TOTAL, glu.data(), "up");
        const uint64_t gg = fnv1a(glu.data(), glu.size());
        std::printf("      bfp16_gemm glu fnv1a = 0x%016llx\n", static_cast<unsigned long long>(gg));
        // test_prefill_bfp16.py asserts the same hash of the glu halves
        check(gg == 0xe608fa0b59e37843ull, "bfp16_gemm glu: byte-identical to the NumPy packer");
    }

    // ---- transpose: [32, 64] of 2-byte values
    std::vector<uint8_t> t_src(32 * 64 * 2), t_dst(32 * 64 * 2);
    for (size_t i = 0; i < t_src.size(); ++i) t_src[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    transpose_bytes(t_src.data(), 32, 64, 2, 32, t_dst.data());
    bool ok = true;
    for (uint64_t r = 0; r < 32 && ok; ++r)
        for (uint64_t c = 0; c < 64 && ok; ++c)
            ok = std::memcmp(t_dst.data() + (c * 32 + r) * 2, t_src.data() + (r * 64 + c) * 2, 2) == 0;
    check(ok, "transpose: [32, 64] bf16 -> [64, 32]");
    std::printf("      transpose fnv1a = 0x%016llx\n",
                static_cast<unsigned long long>(fnv1a(t_dst.data(), t_dst.size())));
    check(fnv1a(t_dst.data(), t_dst.size()) == TRANSPOSE_FNV1A, "transpose: byte-identical to the NumPy packer");

    // ---- the padded transpose the 16-head DeltaNet packs: [16, 64] -> [64, 32], columns
    // 16..31 zero. The same law the NumPy packer's dst_rows takes (specs/.../test_qwen35.py).
    std::vector<uint8_t> p_src(16 * 64 * 2), p_dst(64 * 32 * 2, 0xAB);
    for (size_t i = 0; i < p_src.size(); ++i) p_src[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    transpose_bytes(p_src.data(), 16, 64, 2, 32, p_dst.data());
    bool pok = true;
    for (uint64_t c = 0; c < 64 && pok; ++c) {
        for (uint64_t r = 0; r < 16 && pok; ++r)
            pok = std::memcmp(p_dst.data() + (c * 32 + r) * 2, p_src.data() + (r * 64 + c) * 2, 2) == 0;
        for (uint64_t r = 16; r < 32 && pok; ++r)
            pok = p_dst[(c * 32 + r) * 2] == 0 && p_dst[(c * 32 + r) * 2 + 1] == 0;
    }
    check(pok, "transpose: [16, 64] bf16 -> [64, 32] with columns 16..31 zero");

    // Bank-major AB packing through the runtime interpreter, including the 48-head tail.
    std::vector<std::pair<size_t, size_t>> ab_shapes = {{48, 7}, {48, 64}, {48, 2560}, {48, 5120}};
    for (size_t tail = 1; tail <= 32; ++tail) ab_shapes.emplace_back(32 + tail, 13);
    for (auto [heads, hidden] : ab_shapes) {
        std::vector<uint8_t> src(heads * hidden * 2);
        for (size_t i = 0; i < heads * hidden; ++i) {
            uint16_t value = static_cast<uint16_t>(i * 37 + 11);
            src[2 * i] = value & 0xff;
            src[2 * i + 1] = value >> 8;
        }
        auto path = write_container("oflm_banked_ab", {{"ab", hidden * 2, &src, "BF16", hidden}});
        open_qwen36::Q4nxFile file(path);
        open_qwen36::PackOp op;
        op.op = "transpose_banked";
        op.tensor = "ab";
        op.rows = heads; op.cols = hidden; op.elem = 2; op.dst = 8;
        std::vector<uint8_t> dst(2 * hidden * 32 * 2 + 16, 0xAB);
        try {
            open_qwen36::pools::apply(op, file, 0, dst.data(), dst.size(), 5120);
            bool equal = true;
            for (size_t bank = 0; bank < 2; ++bank)
                for (size_t c = 0; c < hidden; ++c)
                    for (size_t lane = 0; lane < 32; ++lane) {
                        size_t h = bank * 32 + lane;
                        size_t off = 8 + ((bank * hidden + c) * 32 + lane) * 2;
                        equal &= h < heads ? std::memcmp(dst.data() + off, src.data() + (h * hidden + c) * 2, 2) == 0
                                        : dst[off] == 0 && dst[off + 1] == 0;
                    }
            for (size_t i = 0; i < 8; ++i)
                equal &= dst[i] == 0xAB && dst[dst.size() - 1 - i] == 0xAB;
            check(equal, "transpose_banked: exact bank/lane bytes and zero tail K=" + std::to_string(hidden)
                         + " heads=" + std::to_string(heads));
            for (int invalid = 0; invalid < 5; ++invalid) {
                auto bad = op;
                if (invalid == 0) bad.rows = 0;
                if (invalid == 1) bad.cols = 0;
                if (invalid == 2) bad.elem = 0;
                if (invalid == 3) bad.rows = heads + 1;
                if (invalid == 4) bad.dst = dst.size();
                auto before = dst;
                bool refused = false;
                try { open_qwen36::pools::apply(bad, file, 0, dst.data(), dst.size(), 5120); }
                catch (const std::exception&) { refused = true; }
                check(refused && dst == before, "transpose_banked: invalid geometry refused before writing");
            }
        } catch (const std::exception& e) {
            check(false, std::string("transpose_banked: ") + e.what());
        }
        std::error_code ec;   // the mapping is still open, and Windows will not delete a mapped file
        std::filesystem::remove(path, ec);
    }

    // ---- a container mixing q8 and q4_1 tensors, packed through pools::apply
    mixed_container_tests();
    metadata_tests();
    q4k_container_tests();
    ptab_scale_tests();
    ptab_switch_tests();
    ktile_guard_tests();
    chunk_fuse_tests();
    embed_stride_tests();

    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
