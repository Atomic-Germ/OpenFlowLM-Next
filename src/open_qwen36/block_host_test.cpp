// Traces: OPEN-PREFILL-BATCH, OPEN-SPEC-VERIFY (canonical spec: specs/open-engine/spec.md)
// The block prefill's host stages against open_kernels/model/replica_block.py's fixture:
//   python open_kernels/model/replica_block.py --fixture <dir>
//   block_host_test.exe <dir>
// Every stage runs on the fixture's inputs and is compared with the numpy result written
// beside them (f32 arrays; inv_freq f64; idx i32). No XRT, no model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "open_qwen36/block_host.hpp"
#include "open_qwen36/q4nx_file.hpp"

using namespace open_qwen36;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

template <class T>
std::vector<T> read(const std::string& dir, const std::string& name) {
    std::ifstream f(dir + "/" + name, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("no " + name);
    const std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<T> v(static_cast<size_t>(n) / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

std::map<std::string, size_t> shapes(const std::string& dir) {
    std::ifstream f(dir + "/shapes.txt");
    std::map<std::string, size_t> m;
    std::string k;
    size_t v;
    while (f >> k >> v) m[k] = v;
    return m;
}

// max |a - b| against the reference's own scale
double maxrel(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double m = 0, scale = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
        scale = std::max(scale, std::fabs(static_cast<double>(b[i])));
    }
    return m / scale;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_bf16(v[i]);
    return o;
}

std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]);
    return o;
}

float bf16r(float x) { return bf16_to_f32(f32_to_bf16(x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

void rms_vec(const float* x, size_t d, const float* w, double eps, float* out) {
    double ss = 0;
    for (size_t j = 0; j < d; ++j) ss += static_cast<double>(x[j]) * x[j];
    const float r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
    for (size_t j = 0; j < d; ++j) out[j] = x[j] * r * w[j];
}

// block_host.cpp's deltanet_block with no intrinsics anywhere: the oracle its AVX2 conv and
// alpha / beta loops have to match bit for bit.
void deltanet_scalar(const host::DeltaGeom& g, const float* qkv, const float* z, const float* xn,
                     const float* convw, const float* Wa, const float* Wb, const float* A, const float* dtb,
                     const float* nw, uint16_t* conv_state, float* S, float* og) {
    const size_t dim = g.head_dim, key_w = g.key_heads * dim, vw = g.value_heads * dim, nch = 2 * key_w + vw;
    const size_t R = g.t_real, pre = g.taps - 1;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    std::fill(og, og + g.T * vw, 0.f);

    std::vector<float> carry(pre * nch);
    for (size_t i = 0; i < carry.size(); ++i) carry[i] = bf16_to_f32(conv_state[i]);
    std::vector<float> Q(R * key_w), Kk(R * key_w), V(R * vw), decay(R * g.value_heads), beta(R * g.value_heads);
    std::vector<float> c(nch), al(g.lanes), be(g.lanes);
    for (size_t t = 0; t < R; ++t) {
        std::fill(c.begin(), c.end(), 0.f);
        for (size_t r = 0; r < g.taps; ++r) {
            const long long s = static_cast<long long>(t) - static_cast<long long>(pre) + static_cast<long long>(r);
            const float* cw = convw + r * nch;
            if (s < 0) {
                const float* v = carry.data() + (static_cast<size_t>(s) + pre) * nch;
                for (size_t j = 0; j < nch; ++j) c[j] += cw[j] * v[j];
            } else {
                const float* v = qkv + static_cast<size_t>(s) * nch;
                for (size_t j = 0; j < nch; ++j) c[j] += cw[j] * bf16r(v[j]);
            }
        }
        for (size_t j = 0; j < nch; ++j) c[j] = silu(c[j]);
        for (size_t hh = 0; hh < g.key_heads; ++hh)
            for (int which = 0; which < 2; ++which) {
                const float* src = c.data() + which * key_w + hh * dim;
                float* dst = (which ? Kk : Q).data() + t * key_w + hh * dim;
                double ss = 0;
                for (size_t j = 0; j < dim; ++j) ss += static_cast<double>(src[j]) * src[j];
                const float r = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));
                for (size_t j = 0; j < dim; ++j) dst[j] = src[j] * r;
            }
        std::copy(c.begin() + 2 * key_w, c.end(), V.begin() + t * vw);
        const float* x = xn + t * g.hid;
        for (size_t h = 0; h < g.lanes; ++h) {
            float a = 0.f, b = 0.f;
            for (size_t i = 0; i < g.hid; ++i) {
                a += x[i] * Wa[i * g.lanes + h];
                b += x[i] * Wb[i * g.lanes + h];
            }
            al[h] = a;
            be[h] = b;
        }
        for (size_t h = 0; h < g.value_heads; ++h) {
            decay[t * g.value_heads + h] = std::exp(A[h] * softplus(al[h] + dtb[h]));
            beta[t * g.value_heads + h] = sigmoid(be[h]);
        }
    }
    for (size_t r = 0; r < pre; ++r) {
        const long long s = static_cast<long long>(R) - static_cast<long long>(pre) + static_cast<long long>(r);
        if (s < 0) {
            std::copy(conv_state + (R + r) * nch, conv_state + (R + r + 1) * nch, conv_state + r * nch);
        } else {
            const float* row = qkv + static_cast<size_t>(s) * nch;
            for (size_t j = 0; j < nch; ++j) conv_state[r * nch + j] = f32_to_bf16(row[j]);
        }
    }
    std::vector<float> tv(dim), delta(dim), o(dim), on(dim);
    for (size_t h = 0; h < g.value_heads; ++h) {
        float* Sh = S + h * g.s_rows * dim;
        for (size_t t = 0; t < R; ++t) {
            const size_t kh = g.key_head_tiled ? h % g.key_heads : h / (g.value_heads / g.key_heads);
            const float* kk = Kk.data() + t * key_w + kh * dim;
            const float* qq = Q.data() + t * key_w + kh * dim;
            const float* v = V.data() + t * vw + h * dim;
            const float dc = decay[t * g.value_heads + h], bt = beta[t * g.value_heads + h];
            std::fill(tv.begin(), tv.end(), 0.f);
            for (size_t i = 0; i < dim; ++i) {
                const float* Si = Sh + i * dim;
                const float ki = kk[i];
                for (size_t j = 0; j < dim; ++j) tv[j] += ki * (Si[j] * dc);
            }
            for (size_t j = 0; j < dim; ++j) delta[j] = bt * (v[j] - tv[j]);
            std::fill(o.begin(), o.end(), 0.f);
            for (size_t i = 0; i < dim; ++i) {
                float* Si = Sh + i * dim;
                const float ki = kk[i], qi = qq[i];
                for (size_t j = 0; j < dim; ++j) {
                    const float s = Si[j] * dc + ki * delta[j];
                    Si[j] = s;
                    o[j] += s * qi;
                }
            }
            for (size_t j = 0; j < dim; ++j) o[j] *= inv_sqrt;
            rms_vec(o.data(), dim, nw, g.eps, on.data());
            float* out = og + t * vw + h * dim;
            const float* zz = z + t * vw + h * dim;
            for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu(zz[j]);
        }
    }
}

// A float built bit by bit so the dropped half decides the bf16 round: lo 0x8000 is an exact
// tie, settled by bit 16 alone -- odd at i % 8 == 1 (up), even at i % 8 == 2 (down).
float round_probe(size_t i) {
    static const uint16_t lo[] = {0x0000, 0x8000, 0x8000, 0x7FFF, 0x8001, 0xFFFF, 0x4000, 0xC000};
    const uint32_t u = (i % 3 == 0 ? 0x80000000u : 0u) | (static_cast<uint32_t>(124 + i % 9) << 23) |
                       (static_cast<uint32_t>((i * 37) % 128) << 16) | lo[i % 8];
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float spread(size_t i, float amp, float off) {
    return amp * (static_cast<float>((i * 7919) % 2003) / 1001.f - 1.f) + off;
}

// Traces: OPEN-PREFILL-G4. Gemma 4's block attention against a naive double-precision walk of the same definition
// (replica_gemma4.py's attention): rows already cached, the block's own, a window, a shared layer, a partial rotation.
void gemma4_attention_cases() {
    // Traces: OPEN-PREFILL-ATTN-WIDE. The automatic choice: the host's up to 4096 tokens, fa_wide past them, forced either way
    // by the mode, and never fa_wide on a model without per-layer inputs unless forced.
    check(!host::gemma4_use_wide(2, true, 256, 4096) && !host::gemma4_use_wide(2, true, 4096, 4096),
          "attention choice: auto keeps the host's attention while the block ends at or before 4096");
    check(host::gemma4_use_wide(2, true, 4097, 4096) && host::gemma4_use_wide(2, true, 31000, 4096),
          "attention choice: auto takes fa_wide for a block that ends past 4096");
    check(!host::gemma4_use_wide(2, false, 31000, 4096), "attention choice: auto leaves the 12B on the host's attention");
    check(host::gemma4_use_wide(1, false, 256, 4096) && !host::gemma4_use_wide(0, true, 31000, 4096),
          "attention choice: 1 forces fa_wide, 0 forces the host's, whatever the length");
    struct Case { const char* name; size_t nh, kvh, hd, rot, pos0, T, t_real, window; bool shared; };
    const Case cases[] = {
        {"sliding, whole-head rotation, window cuts into old rows", 4, 1, 32, 32, 50, 16, 11, 24, false},
        {"global, first quarter of the pairs, two kv heads, no window", 4, 2, 64, 16, 20, 16, 16, 0, false},
        {"shared: the rows are already in the cache", 4, 2, 32, 32, 40, 16, 9, 20, true},
        {"first block, nothing cached", 2, 1, 32, 16, 0, 16, 16, 0, false},
    };
    for (const Case& c : cases) {
        const size_t qw = c.nh * c.hd, kvw = c.kvh * c.hd, row = 2 * kvw, rows = c.pos0 + c.T, grp = c.nh / c.kvh;
        auto fill = [&](size_t n, unsigned seed, float amp) {
            std::vector<float> v(n);
            unsigned s = seed;
            for (auto& x : v) { s = s * 1664525u + 1013904223u; x = amp * (static_cast<float>(s >> 8) / 8388608.f - 1.f); }
            return v;
        };
        const auto q = fill(c.T * qw, 1, 2.f), k = fill(c.T * kvw, 2, 2.f), v = fill(c.T * kvw, 3, 2.f);
        std::vector<float> qn = fill(c.hd, 4, 1.f), kn = fill(c.hd, 5, 1.f);
        for (auto& x : qn) x += 1.5f;
        for (auto& x : kn) x += 1.5f;
        std::vector<double> inv(c.rot / 2);
        for (size_t i = 0; i < inv.size(); ++i) inv[i] = std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(c.hd));
        auto rms = [&](const float* x, const float* w, std::vector<double>& out) {
            double ss = 0;
            for (size_t j = 0; j < c.hd; ++j) ss += static_cast<double>(x[j]) * x[j];
            const double r = 1.0 / std::sqrt(ss / static_cast<double>(c.hd) + 1e-6);
            out.resize(c.hd);
            for (size_t j = 0; j < c.hd; ++j) out[j] = x[j] * r * (w ? w[j] : 1.0);
        };
        auto rot = [&](std::vector<double>& x, size_t pos) {
            for (size_t i = 0; i < c.rot / 2; ++i) {
                const double a = static_cast<double>(pos) * inv[i], cs = std::cos(a), sn = std::sin(a);
                const double x1 = x[i], x2 = x[c.hd / 2 + i];
                x[i] = x1 * cs - x2 * sn;
                x[c.hd / 2 + i] = x2 * cs + x1 * sn;
            }
        };
        std::vector<uint16_t> cache(rows * row, 0);
        const auto old = fill(c.pos0 * row, 6, 1.5f);
        for (size_t i = 0; i < c.pos0 * row; ++i) cache[i] = f32_to_bf16(old[i]);
        std::vector<std::vector<double>> K(rows, std::vector<double>(kvw)), V(rows, std::vector<double>(kvw));
        for (size_t r = 0; r < c.pos0; ++r)
            for (size_t j = 0; j < kvw; ++j) { K[r][j] = bf16_to_f32(cache[r * row + j]); V[r][j] = bf16_to_f32(cache[r * row + kvw + j]); }
        for (size_t t = 0; t < c.t_real; ++t)
            for (size_t h = 0; h < c.kvh; ++h) {
                std::vector<double> kh, vh;
                rms(k.data() + t * kvw + h * c.hd, kn.data(), kh);
                rot(kh, c.pos0 + t);
                rms(v.data() + t * kvw + h * c.hd, nullptr, vh);
                for (size_t j = 0; j < c.hd; ++j) {
                    const uint16_t kb = f32_to_bf16(static_cast<float>(kh[j])), vb = f32_to_bf16(static_cast<float>(vh[j]));
                    K[c.pos0 + t][h * c.hd + j] = bf16_to_f32(kb);
                    V[c.pos0 + t][h * c.hd + j] = bf16_to_f32(vb);
                    if (c.shared) { cache[(c.pos0 + t) * row + h * c.hd + j] = kb; cache[(c.pos0 + t) * row + kvw + h * c.hd + j] = vb; }
                }
            }
        std::vector<float> og_ref(c.T * qw, 0.f);
        for (size_t t = 0; t < c.t_real; ++t) {
            const size_t p = c.pos0 + t, first = c.window && p + 1 > c.window ? p + 1 - c.window : 0;
            for (size_t h = 0; h < c.nh; ++h) {
                std::vector<double> qh;
                rms(q.data() + t * qw + h * c.hd, qn.data(), qh);
                rot(qh, p);
                std::vector<double> s(p + 1 - first), o(c.hd, 0.0);
                double mx = -1e300;
                for (size_t r = first; r <= p; ++r) {
                    double d = 0;
                    for (size_t j = 0; j < c.hd; ++j) d += qh[j] * K[r][(h / grp) * c.hd + j];
                    s[r - first] = d;
                    mx = std::max(mx, d);
                }
                double den = 0;
                for (auto& x : s) { x = std::exp(x - mx); den += x; }
                for (size_t r = first; r <= p; ++r)
                    for (size_t j = 0; j < c.hd; ++j) o[j] += s[r - first] / den * V[r][(h / grp) * c.hd + j];
                for (size_t j = 0; j < c.hd; ++j) og_ref[t * qw + h * c.hd + j] = static_cast<float>(o[j]);
            }
        }
        host::G4AttnGeom g;
        g.T = c.T; g.t_real = c.t_real; g.nh = c.nh; g.kvh = c.kvh; g.hd = c.hd; g.rot = c.rot; g.pos0 = c.pos0;
        g.window = c.window; g.eps = 1e-6;
        std::vector<float> og(c.T * qw);
        std::vector<uint16_t> kv_out = cache;
        host::gemma4_attention(g, q.data(), c.shared ? nullptr : k.data(), c.shared ? nullptr : v.data(), qn.data(), kn.data(),
                               inv.data(), kv_out.data(), row, og.data());
        double worst = 0;
        for (size_t i = 0; i < og.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(og[i]) - og_ref[i]));
        check(worst < 2e-4, std::string("gemma4_attention, ") + c.name + " (max |diff| " + std::to_string(worst) + ")");
        bool rows_ok = true;
        for (size_t t = 0; t < c.t_real && !c.shared; ++t)
            for (size_t j = 0; j < kvw; ++j)
                rows_ok = rows_ok && bf16_to_f32(kv_out[(c.pos0 + t) * row + j]) == static_cast<float>(K[c.pos0 + t][j]) &&
                          bf16_to_f32(kv_out[(c.pos0 + t) * row + kvw + j]) == static_cast<float>(V[c.pos0 + t][j]);
        check(rows_ok, std::string("gemma4_attention caches the block's K and V rows, ") + c.name);
        bool zero_tail = true;
        for (size_t i = c.t_real * qw; i < og.size(); ++i) zero_tail = zero_tail && og[i] == 0.f;
        check(zero_tail, std::string("gemma4_attention: og past t_real is zero, ") + c.name);
    }
    {
        const size_t N = 37, K = 72, T = 5;
        std::vector<float> W(N * K), X(T * K), Y(T * N);
        for (size_t i = 0; i < W.size(); ++i) W[i] = static_cast<float>((i * 31) % 17) / 8.f - 1.f;
        for (size_t i = 0; i < X.size(); ++i) X[i] = static_cast<float>((i * 13) % 11) / 5.f - 1.f;
        host::matmul_nt(W.data(), N, K, X.data(), T, Y.data());
        double worst = 0;
        for (size_t t = 0; t < T; ++t)
            for (size_t n = 0; n < N; ++n) {
                double s = 0;
                for (size_t k = 0; k < K; ++k) s += static_cast<double>(W[n * K + k]) * X[t * K + k];
                worst = std::max(worst, std::fabs(s - Y[t * N + n]));
            }
        check(worst < 1e-4, "matmul_nt: Y = X W^T (max |diff| " + std::to_string(worst) + ")");
    }
}

}  // namespace

int main(int argc, char** argv) {
    gemma4_attention_cases();
    if (argc < 2) {
        std::printf("%s\n", failures ? "FAIL" : "PASS (no fixture dir: the fixture stages were skipped)");
        return failures ? 1 : 0;
    }
    const std::string dir = argv[1];
    const auto S = shapes(dir);
    const size_t T = S.at("T"), t_real = S.at("t_real"), hid = S.at("hid");
    const double tol = 1e-4;

    // ---- which prompt tokens run as blocks near the context capacity (OPEN-PREFILL-BATCH)
    {
        // padding caches rows: max_ctx 4096, pos 512, 3584 tokens -> the 512-token tail would pad past 4096
        check(host::block_prefill_tokens(512, 3584, 1024, 4096, true) == 3072, "block_prefill_tokens: a padded tail past max_ctx steps");
        check(host::block_prefill_tokens(512, 3584, 256, 4096, true) == 3584, "block_prefill_tokens: an aligned prompt runs whole");
        check(host::block_prefill_tokens(0, 1100, 1024, 2048, true) == 1100, "block_prefill_tokens: a padded tail inside max_ctx runs");
        check(host::block_prefill_tokens(3900, 100, 1024, 4096, true) == 0, "block_prefill_tokens: no whole block fits");
        // only real rows cached: the same prompt runs whole
        check(host::block_prefill_tokens(512, 3584, 1024, 4096, false) == 3584, "block_prefill_tokens: real rows only, all blocks");
    }

    // ---- rmsnorm: a row of ones with a unit weight is 1 / sqrt(1 + eps)
    {
        std::vector<float> x(2 * hid, 1.f), w(hid, 2.f), out(2 * hid);
        host::rmsnorm_rows(x.data(), 2, hid, w.data(), 1e-6, out.data());
        check(std::fabs(out[0] - 2.f / std::sqrt(1.f + 1e-6f)) < 1e-6 && out[hid + 3] == out[0], "rmsnorm_rows");
    }

    // ---- the DeltaNet stage
    {
        host::DeltaGeom g;
        g.T = T; g.t_real = t_real; g.hid = hid;
        g.key_heads = S.at("key_heads"); g.value_heads = S.at("value_heads"); g.head_dim = S.at("head_dim");
        g.taps = S.at("taps"); g.lanes = S.at("lanes"); g.s_rows = S.at("s_rows");
        auto qkv = read<float>(dir, "qkv.f32"), z = read<float>(dir, "z.f32"), xn = read<float>(dir, "xn.f32");
        auto convw = read<float>(dir, "convw.f32"), Wa = read<float>(dir, "Wa.f32"), Wb = read<float>(dir, "Wb.f32");
        auto A = read<float>(dir, "A.f32"), dtb = read<float>(dir, "dtb.f32"), nw = read<float>(dir, "nw.f32");
        auto conv_state = to_bf16(read<float>(dir, "conv_state.f32"));
        auto Sst = read<float>(dir, "S.f32");
        std::vector<float> og(T * g.value_heads * g.head_dim);
        host::deltanet_block(g, qkv.data(), z.data(), xn.data(), convw.data(), Wa.data(), Wb.data(), A.data(), dtb.data(),
                             nw.data(), conv_state.data(), Sst.data(), og.data());
        const double e1 = maxrel(og, read<float>(dir, "out_og_lin.f32"));
        const double e2 = maxrel(Sst, read<float>(dir, "out_S.f32"));
        const auto cs_ref = to_bf16(read<float>(dir, "out_conv_state.f32"));
        check(e1 < 1e-3, "deltanet_block: og vs replica_block (maxrel " + std::to_string(e1) + ")");
        check(e2 < 1e-3, "deltanet_block: S vs replica_block (maxrel " + std::to_string(e2) + ")");
        check(conv_state == cs_ref, "deltanet_block: the conv state rows are the reference's, bit for bit (bf16)");
        bool zero_tail = true;
        for (size_t i = t_real * g.value_heads * g.head_dim; i < og.size(); ++i) zero_tail = zero_tail && og[i] == 0.f;
        check(zero_tail, "deltanet_block: og past t_real is zero");

        // OPEN-GEMM-T2-AB: alpha / beta given as planes that sum to xn . Wa / Wb (here two planes, halves)
        const size_t L = g.lanes, P = 2, ld = 2 * L * P + 3;
        std::vector<float> ab(T * ld, 0.f);
        for (size_t t = 0; t < T; ++t)
            for (size_t h = 0; h < L; ++h) {
                double a = 0, b = 0;
                for (size_t i = 0; i < hid; ++i) {
                    a += double(xn[t * hid + i]) * Wa[i * L + h];
                    b += double(xn[t * hid + i]) * Wb[i * L + h];
                }
                for (size_t p = 0; p < P; ++p) {
                    ab[t * ld + p * 2 * L + h] = float(a / P);
                    ab[t * ld + p * 2 * L + L + h] = float(b / P);
                }
            }
        host::DeltaGeom ga = g;
        ga.ab = ab.data(); ga.ab_ld = ld; ga.ab_planes = P; ga.ab_lanes = L;
        auto conv2 = to_bf16(read<float>(dir, "conv_state.f32"));
        auto S2 = read<float>(dir, "S.f32");
        std::vector<float> og2(og.size());
        std::vector<float> no(Wa.size(), std::nanf(""));
        host::deltanet_block(ga, qkv.data(), z.data(), xn.data(), convw.data(), no.data(), no.data(), A.data(), dtb.data(),
                             nw.data(), conv2.data(), S2.data(), og2.data());
        const double e3 = maxrel(og2, read<float>(dir, "out_og_lin.f32"));
        check(e3 < 1e-3, "deltanet_block: og from GEMM alpha / beta planes, Wa / Wb unread (maxrel " + std::to_string(e3) + ")");
    }

    // ---- the verify route's rollback (OPEN-SPEC-VERIFY)
    // A verify runs B tokens through the layer and keeps only the accepted prefix, so the
    // DeltaNet state has to come back to token k. The gate is that it lands exactly where k
    // single-token blocks carrying the state would have left it -- bit for bit, not within a
    // tolerance, because a speculative step that is only nearly lossless is not lossless.
    {
        host::DeltaGeom g;
        g.T = T; g.t_real = t_real; g.hid = hid;
        g.key_heads = S.at("key_heads"); g.value_heads = S.at("value_heads"); g.head_dim = S.at("head_dim");
        g.taps = S.at("taps"); g.lanes = S.at("lanes"); g.s_rows = S.at("s_rows");
        const size_t dim = g.head_dim, key_w = g.key_heads * dim, vw = g.value_heads * dim;
        const size_t nch = 2 * key_w + vw, s_elems = g.value_heads * g.s_rows * dim;
        auto qkv = read<float>(dir, "qkv.f32"), z = read<float>(dir, "z.f32"), xn = read<float>(dir, "xn.f32");
        auto convw = read<float>(dir, "convw.f32"), Wa = read<float>(dir, "Wa.f32"), Wb = read<float>(dir, "Wb.f32");
        auto A = read<float>(dir, "A.f32"), dtb = read<float>(dir, "dtb.f32"), nw = read<float>(dir, "nw.f32");
        const auto cs0 = to_bf16(read<float>(dir, "conv_state.f32"));
        const auto S0 = read<float>(dir, "S.f32");

        auto run_block = [&](const host::DeltaGeom& gg, const float* qkv_p, const float* z_p, const float* xn_p,
                             std::vector<uint16_t>& cs, std::vector<float>& St, host::DeltaTape* tape) {
            std::vector<float> og(gg.T * vw);
            host::deltanet_block(gg, qkv_p, z_p, xn_p, convw.data(), Wa.data(), Wb.data(), A.data(), dtb.data(),
                                 nw.data(), cs.data(), St.data(), og.data(), nullptr, tape);
        };

        // the whole block, taped
        auto cs_b = cs0;
        auto S_b = S0;
        host::DeltaTape tape;
        run_block(g, qkv.data(), z.data(), xn.data(), cs_b, S_b, &tape);
        check(tape.t_real == t_real && tape.key.size() >= t_real * key_w && tape.S0 == S0 &&
                  tape.conv_state0 == cs0,
              "DeltaTape: the block-start state and the per-token rows the replay reads");

        for (size_t k : {size_t{1}, t_real / 2, t_real - 1, t_real}) {
            auto cs_k = cs0;
            auto S_k = S0;
            host::deltanet_rollback(g, tape, k, qkv.data(), cs_k.data(), S_k.data());

            // the same k tokens one block at a time, the state carried between them
            host::DeltaGeom g1 = g;
            g1.T = 1; g1.t_real = 1;
            auto cs_s = cs0;
            auto S_s = S0;
            for (size_t t = 0; t < k; ++t)
                run_block(g1, qkv.data() + t * nch, z.data() + t * vw, xn.data() + t * hid, cs_s, S_s, nullptr);

            const std::string at = " (k = " + std::to_string(k) + ")";
            check(cs_k == cs_s, "deltanet_rollback: the conv state is the sequential one, bit for bit" + at);
            check(std::memcmp(S_k.data(), S_s.data(), s_elems * sizeof(float)) == 0,
                  "deltanet_rollback: S is the sequential one, bit for bit" + at);
            if (k == t_real) {
                check(cs_k == cs_b && std::memcmp(S_k.data(), S_b.data(), s_elems * sizeof(float)) == 0,
                      "deltanet_rollback: accepting the whole block is the block's own final state, bit for bit");
            }
        }

        // the old checks let both through: they only required each array to be at least big enough
        auto throws = [&](const host::DeltaGeom& gg, const host::DeltaTape& tt) {
            auto cs = cs0;
            auto St = S0;
            try { host::deltanet_rollback(gg, tt, 1, qkv.data(), cs.data(), St.data()); } catch (const std::runtime_error&) { return true; }
            return false;
        };
        host::DeltaGeom g_short = g;
        g_short.t_real = t_real - 1;
        check(throws(g_short, tape), "deltanet_rollback: a tape from a block of a different t_real throws");
        host::DeltaTape tape_long = tape;
        tape_long.decay.push_back(0.f);
        check(throws(g, tape_long), "deltanet_rollback: a tape with an oversized per-token array throws");
        check(!throws(g, tape), "deltanet_rollback: the matching tape does not throw");
    }

    // ---- the DeltaNet stage against the obvious scalar loops, bit for bit
    // Its conv (over the bf16 round trip) and its alpha / beta projection run as AVX2 where
    // the width fits, and the claim is that they are the scalar form's bits exactly. The
    // fixture above cannot hold them to that: it compares against a tolerance, and the
    // model's own widths are multiples of 8 and 16, so no vector remainder ever runs. These
    // widths leave one, drop below one 16-lane group, and feed the conv exact bf16 ties.
    // value_heads runs past lane 16 on purpose: lanes past it are padding nothing reads, so a
    // lane count alone would leave the projection's scalar tail with no way to reach og.
    {
        struct Case { size_t key_heads, value_heads, head_dim, taps, hid, lanes, s_rows, T, t_real; };
        static const Case cases[] = {
            {1, 19, 5, 4, 7, 19, 6, 6, 5},   // nch 105: one channel past the last 8-wide step; three lanes past the group
            {2, 4, 3, 4, 9, 4, 3, 4, 2},     // nch 24: no remainder; lanes 4: the projection all scalar; t_real < taps - 1
            {2, 6, 5, 4, 7, 8, 6, 4, 3},     // 3 value heads per key: grouped and tiled are distinct
            {1, 19, 3, 4, 11, 32, 4, 5, 5},  // nch 63: seven past the step; lanes 32: two whole groups, no remainder
        };
        for (bool tiled : {false, true}) for (const auto& cse : cases) {
            host::DeltaGeom g;
            g.key_head_tiled = tiled;
            g.T = cse.T; g.t_real = cse.t_real; g.hid = cse.hid;
            g.key_heads = cse.key_heads; g.value_heads = cse.value_heads; g.head_dim = cse.head_dim;
            g.taps = cse.taps; g.lanes = cse.lanes; g.s_rows = cse.s_rows;
            const size_t dim = g.head_dim, vw = g.value_heads * dim, nch = 2 * g.key_heads * dim + vw;
            std::vector<float> qkv(g.T * nch), z(g.T * vw), xn(g.T * g.hid), convw(g.taps * nch);
            std::vector<float> Wa(g.hid * g.lanes), Wb(g.hid * g.lanes), A(g.value_heads), dtb(g.value_heads), nw(dim);
            for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = round_probe(i);
            for (size_t i = 0; i < z.size(); ++i) z[i] = spread(i + 1, 1.5f, 0.f);
            for (size_t i = 0; i < xn.size(); ++i) xn[i] = spread(i + 2, 1.0f, 0.f);
            for (size_t i = 0; i < convw.size(); ++i) convw[i] = spread(i + 3, 0.4f, 0.f);
            for (size_t i = 0; i < Wa.size(); ++i) Wa[i] = spread(i + 4, 0.3f, 0.f);
            for (size_t i = 0; i < Wb.size(); ++i) Wb[i] = spread(i + 5, 0.3f, 0.f);
            for (size_t i = 0; i < A.size(); ++i) A[i] = spread(i + 6, 0.4f, -0.5f);
            for (size_t i = 0; i < dtb.size(); ++i) dtb[i] = spread(i + 7, 0.5f, 0.f);
            for (size_t i = 0; i < nw.size(); ++i) nw[i] = spread(i + 8, 0.2f, 1.f);
            std::vector<uint16_t> st0((g.taps - 1) * nch);
            for (size_t i = 0; i < st0.size(); ++i) st0[i] = f32_to_bf16(spread(i + 9, 0.6f, 0.f));
            std::vector<float> S0(g.value_heads * g.s_rows * dim);
            for (size_t i = 0; i < S0.size(); ++i) S0[i] = spread(i + 10, 0.2f, 0.f);

            auto st_v = st0, st_r = st0;
            auto S_v = S0, S_r = S0;
            std::vector<float> og_v(g.T * vw, 3.f), og_r(g.T * vw, 7.f);
            host::DeltaTape tape;
            host::deltanet_block(g, qkv.data(), z.data(), xn.data(), convw.data(), Wa.data(), Wb.data(), A.data(),
                                 dtb.data(), nw.data(), st_v.data(), S_v.data(), og_v.data(), nullptr, &tape);
            deltanet_scalar(g, qkv.data(), z.data(), xn.data(), convw.data(), Wa.data(), Wb.data(), A.data(),
                            dtb.data(), nw.data(), st_r.data(), S_r.data(), og_r.data());
            const bool same = std::memcmp(og_v.data(), og_r.data(), og_v.size() * sizeof(float)) == 0 &&
                              std::memcmp(S_v.data(), S_r.data(), S_v.size() * sizeof(float)) == 0 && st_v == st_r;
            check(same, "deltanet_block: the scalar loops' bits exactly, at nch " + std::to_string(nch) +
                            " and lanes " + std::to_string(g.lanes) + (tiled ? " tiled" : " grouped"));
            for (size_t k = 0; k <= g.t_real; ++k) {
                auto rolled_conv = st0, prefix_conv = st0;
                auto rolled_state = S0, prefix_state = S0;
                host::deltanet_rollback(g, tape, k, qkv.data(), rolled_conv.data(), rolled_state.data());
                auto prefix = g; prefix.t_real = k;
                deltanet_scalar(prefix, qkv.data(), z.data(), xn.data(), convw.data(), Wa.data(), Wb.data(),
                                A.data(), dtb.data(), nw.data(), prefix_conv.data(), prefix_state.data(), og_r.data());
                check(rolled_conv == prefix_conv && rolled_state == prefix_state,
                      "DeltaNet rollback matches scalar prefix " + std::to_string(k) +
                      (tiled ? " tiled" : " grouped"));
            }
            auto mismatched = g; mismatched.key_head_tiled = !tiled;
            bool rejected = false;
            try { host::deltanet_rollback(mismatched, tape, 0, qkv.data(), st_v.data(), S_v.data()); }
            catch (const std::runtime_error&) { rejected = true; }
            check(rejected, "DeltaNet rollback refuses a different head mapping");
        }
    }

    // ---- the attention stage
    {
        host::AttnGeom g;
        g.T = T; g.t_real = t_real; g.nh = S.at("nh"); g.kvh = S.at("kvh"); g.hd = S.at("hd"); g.rot = S.at("rot");
        g.pos0 = S.at("pos0");
        auto q = read<float>(dir, "q.f32"), k = read<float>(dir, "k.f32"), v = read<float>(dir, "v.f32");
        auto gate = read<float>(dir, "gate.f32"), qn = read<float>(dir, "qn.f32"), kn = read<float>(dir, "kn.f32");
        auto inv_freq = read<double>(dir, "inv_freq.f64");
        auto kv = to_bf16(read<float>(dir, "kv.f32"));
        const size_t kv_row = 2 * g.kvh * g.hd;
        std::vector<float> og(T * g.nh * g.hd);
        host::attention_block(g, q.data(), k.data(), v.data(), gate.data(), qn.data(), kn.data(), inv_freq.data(),
                              kv.data(), kv_row, og.data());
        const double e1 = maxrel(og, read<float>(dir, "out_og_att.f32"));
        const auto kv_ref = read<float>(dir, "out_kv.f32");
        const double e2 = maxrel(from_bf16(kv), kv_ref);
        check(e1 < 1e-3, "attention_block: og vs replica_block (maxrel " + std::to_string(e1) + ")");
        check(e2 < 4e-3, "attention_block: the KV rows vs replica_block, within a bf16 ulp (maxrel " + std::to_string(e2) + ")");
        bool untouched = true;
        const auto kv_in = read<float>(dir, "kv.f32");
        for (size_t i = 0; i < g.pos0 * kv_row; ++i) untouched = untouched && bf16_to_f32(kv[i]) == kv_in[i];
        for (size_t i = (g.pos0 + t_real) * kv_row; i < kv.size(); ++i) untouched = untouched && bf16_to_f32(kv[i]) == kv_in[i];
        check(untouched, "attention_block: rows before the block and past t_real are untouched");
    }

    // ---- the router
    {
        const size_t E = S.at("E"), topk = S.at("topk");
        auto xm = read<float>(dir, "xm.f32"), Wr = read<float>(dir, "Wr.f32");
        std::vector<float> probs(T * E), w(T * topk);
        std::vector<int32_t> idx(T * topk);
        host::router_block(T, hid, E, topk, xm.data(), Wr.data(), probs.data(), idx.data(), w.data());
        const double e1 = maxrel(probs, read<float>(dir, "out_probs.f32"));
        const double e2 = maxrel(w, read<float>(dir, "out_w.f32"));
        check(e1 < 1e-3 && e2 < 1e-3, "router_block: probabilities and top-k weights vs replica_block");
        check(idx == read<int32_t>(dir, "out_idx.i32"), "router_block: the top-k ids");
    }

    // ---- the GEMM operand helpers against the obvious loops
    {
        const size_t T2 = 64, K2 = 128, N2 = 96;
        std::vector<float> x(T2 * K2), y(N2 * T2), yt(T2 * N2);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i * 7919) % 1000) / 37.f - 13.f;
        for (size_t i = 0; i < y.size(); ++i) y[i] = static_cast<float>(i % 251) - 100.f;
        std::vector<uint16_t> tiled(K2 * T2), ref(K2 * T2);
        host::tile_x(x.data(), T2, K2, tiled.data());
        size_t w = 0;
        for (size_t kb = 0; kb < K2 / 64; ++kb)
            for (size_t nb = 0; nb < T2 / 32; ++nb)
                for (size_t si = 0; si < 8; ++si)
                    for (size_t ti = 0; ti < 4; ++ti)
                        for (size_t s = 0; s < 8; ++s)
                            for (size_t t = 0; t < 8; ++t)
                                ref[w++] = f32_to_bf16(x[(nb * 32 + ti * 8 + t) * K2 + kb * 64 + si * 8 + s]);
        check(tiled == ref, "tile_x: the GEMM's k,n tiled bf16 layout");
        // the fused rotated-basis path against hadamard_rows on a copy + tile_x, bit for bit,
        // with and without the sign vector (Traces: OPEN-HADAMARD)
        for (int with_signs = 0; with_signs < 2; ++with_signs)
            for (size_t tk : {size_t{64}, size_t{128}}) {
                const size_t T3 = 64, K3 = 256, blk = 128;
                std::vector<float> x3(T3 * K3), sg(K3), cp;
                for (size_t i = 0; i < x3.size(); ++i) x3[i] = static_cast<float>((i * 104729) % 2001) / 91.f - 11.f;
                for (size_t j = 0; j < K3; ++j) sg[j] = ((j * 37) % 5) < 2 ? -1.f : 1.f;
                cp = x3;
                host::hadamard_rows(cp.data(), T3, K3, blk, with_signs ? sg.data() : nullptr);
                std::vector<uint16_t> want(K3 * T3), got(K3 * T3), ref3(K3 * T3);
                host::tile_x(cp.data(), T3, K3, want.data(), tk);
                const std::vector<float> before = x3;
                host::hadamard_tile_x(x3.data(), T3, K3, blk, with_signs ? sg.data() : nullptr, got.data(), tk);
                check(got == want && x3 == before,
                      std::string("hadamard_tile_x: bit-identical to hadamard_rows + tile_x, tk ") + std::to_string(tk) +
                          (with_signs ? ", signed" : ""));
                // tile_x at this tile width against the obvious loops (OPEN-GEMM-T2's 128-k tiles)
                size_t w3 = 0;
                for (size_t kb = 0; kb < K3 / tk; ++kb)
                    for (size_t nb = 0; nb < T3 / 32; ++nb)
                        for (size_t si = 0; si < tk / 8; ++si)
                            for (size_t ti = 0; ti < 4; ++ti)
                                for (size_t s8 = 0; s8 < 8; ++s8)
                                    for (size_t t8 = 0; t8 < 8; ++t8)
                                        ref3[w3++] = f32_to_bf16(cp[(nb * 32 + ti * 8 + t8) * K3 + kb * tk + si * 8 + s8]);
                if (!with_signs) check(want == ref3, "tile_x: the k,n tiled layout at tk " + std::to_string(tk));
            }
        // the transform at the production block (1024, 128-k tiles), signed, against the two-step form
        {
            const size_t T3 = 64, K3 = 2048, blk = 1024;
            std::vector<float> x3(T3 * K3), sg(K3), cp;
            for (size_t i = 0; i < x3.size(); ++i) x3[i] = static_cast<float>((i * 7919) % 3001) / 77.f - 19.f;
            for (size_t j = 0; j < K3; ++j) sg[j] = ((j * 13) % 7) < 3 ? -1.f : 1.f;
            cp = x3;
            host::hadamard_rows(cp.data(), T3, K3, blk, sg.data());
            std::vector<uint16_t> want(K3 * T3), got(K3 * T3);
            host::tile_x(cp.data(), T3, K3, want.data(), 128);
            host::hadamard_tile_x(x3.data(), T3, K3, blk, sg.data(), got.data(), 128);
            check(got == want, "hadamard_tile_x: bit-identical to hadamard_rows + tile_x at block 1024, tk 128");
            // the FFN's down projection input made on the fly from the up|gate output [T, 2 ff],
            // against Core::ffn_block's loop (scalar, as MSVC compiles it there) + hadamard_tile_x
            const size_t ff = K3;
            std::vector<float> ug(T3 * 2 * ff), h(T3 * ff);
            for (size_t i = 0; i < ug.size(); ++i) ug[i] = static_cast<float>((i * 104729) % 4001) / 500.f - 4.f;
            for (size_t t = 0; t < T3; ++t) {
                const float* u = ug.data() + t * 2 * ff;
                const float* gg = u + ff;
#pragma loop(no_vector)
                for (size_t j = 0; j < ff; ++j) h[t * ff + j] = gg[j] / (1.f + std::exp(-gg[j])) * u[j];
            }
            std::vector<uint16_t> want2(K3 * T3), got2(K3 * T3);
            host::hadamard_tile_x(h.data(), T3, ff, blk, nullptr, want2.data(), 128);
            host::hadamard_tile_swiglu(ug.data(), T3, ff, 2 * ff, blk, got2.data(), 128);
            check(got2 == want2, "hadamard_tile_swiglu: bit-identical to the silu(g) * u loop + hadamard_tile_x");
            // the bfp16 activation tiles (OPEN-GEMM-T2, GQP_XBFP): every block is the conversion of
            // the very bf16 values the bf16 tiles hold -- E the block's largest exponent, each int8
            // mantissa the 8-bit significand shifted right by E - e + 1, nearest even, and E + 1 for
            // the block when a value would round out of int8 (the NPU's own conversion, matched byte
            // for byte by open_kernels/designs/bfp_cvt) -- laid out [token block pair][k block]
            // [token block % 2] x [exponent | 8 mantissas] x 8 tokens
            auto ref_tiles = [&](const std::vector<uint16_t>& bf, size_t Tn, size_t Kn) {
                const size_t NBn = Tn / 32;
                std::vector<uint8_t> o(Kn * Tn * 9 / 8);
                for (size_t kb = 0; kb < Kn / 128; ++kb)
                    for (size_t nb = 0; nb < NBn; ++nb)
                        for (size_t ti = 0; ti < 4; ++ti)
                            for (size_t si = 0; si < 16; ++si) {
                                uint8_t* v = o.data() + (kb * NBn + nb) * 4608 + ((ti / 2) * 32 + si * 2 + ti % 2) * 72;
                                for (size_t tt = 0; tt < 8; ++tt) {
                                    uint16_t b8[8];
                                    int e[8], E = 0;
                                    for (size_t s8 = 0; s8 < 8; ++s8) {
                                        b8[s8] = bf[(kb * NBn + nb) * 4096 + (si * 4 + ti) * 64 + s8 * 8 + tt];
                                        e[s8] = (b8[s8] >> 7) & 0xFF;
                                        E = std::max(E, e[s8]);
                                    }
                                    auto mant = [&](int Eb, size_t s8) {
                                        const int sig = e[s8] ? ((b8[s8] & 0x7F) | 0x80) : 0;
                                        const int sh = std::min(Eb - e[s8] + 1, 9);
                                        int q = sig >> sh;
                                        const int rem = sig & ((1 << sh) - 1), half = 1 << (sh - 1);
                                        if (rem > half || (rem == half && (q & 1))) ++q;
                                        return (b8[s8] & 0x8000) ? -q : q;
                                    };
                                    bool over = false;          // a value rounding out of int8 bumps the block
                                    for (size_t s8 = 0; s8 < 8; ++s8) {
                                        const int q = mant(E, s8);
                                        over = over || q > 127 || q < -128;
                                    }
                                    if (over) ++E;
                                    v[tt * 9] = static_cast<uint8_t>(E);
                                    for (size_t s8 = 0; s8 < 8; ++s8)
                                        v[tt * 9 + 1 + s8] = static_cast<uint8_t>(static_cast<int8_t>(mant(E, s8)));
                                }
                            }
                return o;
            };
            std::vector<uint8_t> bfp(K3 * T3 * 9 / 8), bfp2(K3 * T3 * 9 / 8);
            host::hadamard_tile_x_bfp(x3.data(), T3, K3, blk, sg.data(), bfp.data());
            host::hadamard_tile_swiglu_bfp(ug.data(), T3, ff, 2 * ff, blk, bfp2.data());
            check(bfp == ref_tiles(want, T3, K3), "hadamard_tile_x_bfp: the bf16 tiles' values as bfp16 blocks");
            check(bfp2 == ref_tiles(want2, T3, ff), "hadamard_tile_swiglu_bfp: the bf16 tiles' values as bfp16 blocks");
        }
        host::transpose(y.data(), N2, T2, yt.data());
        bool ok = true;
        for (size_t n = 0; n < N2; ++n)
            for (size_t t = 0; t < T2; ++t) ok = ok && yt[t * N2 + n] == y[n * T2 + t];
        check(ok, "transpose: [N, T] -> [T, N]");
        // split_rows on the token-major y gives what transpose_parts gives on y [N, T]
        // (Traces: OPEN-GEMM-T2)
        {
            std::vector<float> a(T2 * 40), b(T2 * 56), a2(T2 * 40), b2(T2 * 56);
            const host::TransposePart pt[2] = {{a.data(), 0, 40}, {b.data(), 40, 56}};
            const host::TransposePart pr[2] = {{a2.data(), 0, 40}, {b2.data(), 40, 56}};
            host::transpose_parts(y.data(), T2, pt, 2);
            host::split_rows(yt.data(), T2, N2, pr, 2);
            check(a == a2 && b == b2, "split_rows: a token-major y's column ranges");
        }
    }

    // ---- OPEN-PREFILL-BFP16: the activation packer matches the NumPy one, the output untiles invert the kernel's
    // order, and the fused act * up encode is the packer over the untiled product
    {
        const size_t T2 = 256, K2 = 128;
        std::vector<float> x(T2 * K2);
        for (size_t r = 0; r < T2; ++r)
            for (size_t c = 0; c < K2; ++c) x[r * K2 + c] = static_cast<float>(static_cast<int>((r * 37 + c * 11) % 251) - 125) / 16.f * (1 + (c / 8) % 5);
        std::vector<uint8_t> a(T2 * K2 / 8 * BFP16_BLOCK_BYTES);
        host::bfp16_pack_a(x.data(), T2, K2, Bfp16Tiling{}, a.data());
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : a) h = (h ^ b) * 1099511628211ull;
        std::printf("      bfp16_pack_a fnv1a = 0x%016llx\n", static_cast<unsigned long long>(h));
        check(h == 0x8b24e0b36ad1f427ull, "bfp16_pack_a: byte-identical to the NumPy packer");
        // OPEN-PREFILL-BFP16-QKV: [hi | lo | hi] is bfp16_pack_a of the 3 K-wide [x | x - value(x) | x]
        std::vector<float> x3(T2 * 3 * K2);
        for (size_t r = 0; r < T2; ++r)
            for (size_t c0 = 0; c0 < K2; c0 += 8) {
                const float* s = x.data() + r * K2 + c0;
                uint8_t blk[BFP16_BLOCK_BYTES];
                float d[8];
                bfp16_encode_block(s, blk);
                bfp16_decode_block(blk, d);
                for (size_t j = 0; j < 8; ++j) {
                    x3[r * 3 * K2 + c0 + j] = s[j];
                    x3[r * 3 * K2 + K2 + c0 + j] = s[j] - d[j];
                    x3[r * 3 * K2 + 2 * K2 + c0 + j] = s[j];
                }
            }
        std::vector<uint8_t> a3(T2 * 3 * K2 / 8 * BFP16_BLOCK_BYTES), r3(a3.size());
        host::bfp16_pack_a_split3(x.data(), T2, K2, Bfp16Tiling{}, a3.data());
        host::bfp16_pack_a(x3.data(), T2, 3 * K2, Bfp16Tiling{}, r3.data());
        check(a3 == r3, "bfp16_pack_a_split3: the packer over [x | x - value(x) | x], byte for byte");

        const size_t M = 512, N = 2048, rb = 256, J = N / 1024;
        std::vector<float> c(M * N), un(N * M), rows(M * N);
        for (size_t col = 0; col < 8; ++col)
            for (size_t rbi = 0; rbi < M / rb; ++rbi)
                for (size_t t = 0; t < J; ++t)
                    for (size_t rr = 0; rr < rb; ++rr)
                        for (size_t j = 0; j < 128; ++j)
                            c[((col * (M / rb) + rbi) * J + t) * rb * 128 + rr * 128 + j] =
                                static_cast<float>((rbi * rb + rr) * N + (col + 8 * t) * 128 + j);
        host::bfp16_untile_c(c.data(), M, N, Bfp16Tiling{}, 1920, un.data());
        bool ok = true;
        for (size_t n = 0; n < 1920; ++n)
            for (size_t r = 0; r < M; ++r) ok = ok && un[n * M + r] == static_cast<float>(r * N + n);
        check(ok, "bfp16_untile_c: the c-tiled output back to [N, T], padding rows dropped");
        host::bfp16_rows_c(c.data(), M, N, Bfp16Tiling{}, 300, 1920, rows.data());
        ok = true;
        for (size_t r = 0; r < 300; ++r)
            for (size_t n = 0; n < 1920; ++n) ok = ok && rows[r * 1920 + n] == static_cast<float>(r * N + n);
        check(ok, "bfp16_rows_c: the c-tiled output back to token rows, padding rows and columns dropped");
        std::vector<float> p0(300 * 1024), p1(300 * 768);
        const host::TransposePart parts[2] = {{p0.data(), 0, 1024}, {p1.data(), 1152, 768}};
        host::bfp16_rows_parts(c.data(), M, N, Bfp16Tiling{}, 300, parts, 2);
        ok = true;
        for (size_t r = 0; r < 300; ++r) {
            for (size_t n = 0; n < 1024; ++n) ok = ok && p0[r * 1024 + n] == static_cast<float>(r * N + n);
            for (size_t n = 0; n < 768; ++n) ok = ok && p1[r * 768 + n] == static_cast<float>(r * N + 1152 + n);
        }
        check(ok, "bfp16_rows_parts: column ranges of the token rows, each into its own [rows, width]");

        // act and up c-tiled as gate | up come off the kernel: [T, ff] = [256, 2048]
        const size_t TT = 256, FF = 2048;
        std::vector<double> act(TT * FF);
        std::vector<float> up(TT * FF), hrow(TT * FF);
        for (size_t r = 0; r < TT; ++r)
            for (size_t f = 0; f < FF; ++f) {
                const size_t o = bfp16_c_offset(r, f, TT, FF, Bfp16Tiling{});
                act[o] = std::sin(0.37 * static_cast<double>(r * FF + f)) * (1 + (f / 8) % 7);
                up[o] = static_cast<float>(std::cos(0.11 * static_cast<double>(r + 3 * f)) * 3.0);
                hrow[r * FF + f] = static_cast<float>(act[o] * static_cast<double>(up[o]));
            }
        std::vector<uint8_t> fused(TT * FF / 8 * BFP16_BLOCK_BYTES), ref(fused.size());
        host::act_bfp16_a(act.data(), up.data(), TT, FF, Bfp16Tiling{}, fused.data());
        host::bfp16_pack_a(hrow.data(), TT, FF, Bfp16Tiling{}, ref.data());
        check(fused == ref, "act_bfp16_a: bfp16_pack_a of the untiled act * up, byte for byte");

        // gelu_bfp16_a against the fp64 pair it replaces on the bfp16 route: gate over [-24, 24] with the
        // extremes and both zeros, decoded values at most one quantum of the coarser block apart, and few
        std::vector<float> gate(TT * FF);
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = static_cast<float>(std::sin(0.731 * static_cast<double>(i)) * (i % 3 ? 3.0 : 24.0));
        const float special[] = {0.f, -0.f, -24.f, 24.f, -12.6f, -9.f, 1e-30f, -1e-30f};
        for (size_t i = 0; i < 8; ++i) gate[i * 997] = special[i];
        std::vector<double> act64(TT * FF);
        host::act_fp64(gate.data(), gate.size(), true, act64.data());
        host::act_bfp16_a(act64.data(), up.data(), TT, FF, Bfp16Tiling{}, ref.data());
        host::gelu_bfp16_a(gate.data(), up.data(), TT, FF, Bfp16Tiling{}, fused.data());
        size_t blocks_diff = 0, vals_diff = 0;
        double worst = 0;
        for (size_t b = 0; b < fused.size() / BFP16_BLOCK_BYTES; ++b) {
            const uint8_t* p = fused.data() + b * BFP16_BLOCK_BYTES;
            const uint8_t* q = ref.data() + b * BFP16_BLOCK_BYTES;
            if (!std::memcmp(p, q, BFP16_BLOCK_BYTES)) continue;
            ++blocks_diff;
            const double quantum = std::ldexp(1.0, std::max(p[0], q[0]) - 133);
            for (size_t i = 1; i < BFP16_BLOCK_BYTES; ++i) {
                const double d = std::fabs(std::ldexp(static_cast<int8_t>(p[i]), p[0] - 133) -
                                           std::ldexp(static_cast<int8_t>(q[i]), q[0] - 133));
                vals_diff += d != 0;
                worst = std::max(worst, d / quantum);
            }
        }
        std::printf("      gelu_bfp16_a: %zu of %zu blocks, %zu of %zu values differ from act_fp64 + act_bfp16_a, "
                    "worst %.2f quanta\n", blocks_diff, fused.size() / BFP16_BLOCK_BYTES, vals_diff, TT * FF, worst);
        check(worst <= 1.0 && vals_diff * 1000 < TT * FF,
              "gelu_bfp16_a: within one quantum of the fp64 act's encode, on under 0.1% of the values");
    }

    // ---- the stacked scores' softmax: hi + lo as it reads them, the bits of the softmax over the stored sum
    {
        const size_t M = 64, L = 512, hd = 32, c0 = 256, window = 300;
        std::vector<float> hi(M * L), lo(M * L), sum(M * L);
        for (size_t i = 0; i < M * L; ++i) {
            hi[i] = static_cast<float>(std::sin(0.37 * static_cast<double>(i)) * 9.0);
            lo[i] = static_cast<float>(std::cos(0.11 * static_cast<double>(i)) * 3e-3);
            sum[i] = hi[i] + lo[i];
        }
        std::vector<size_t> pos(M);
        for (size_t r = 0; r < M; ++r) pos[r] = 400 + r * 5;
        std::vector<float> m1(M, -INFINITY), l1(M, 0.f), m2(M, -INFINITY), l2(M, 0.f), acc(M * hd, 0.f);
        std::vector<uint16_t> pa(M * L), pb(M * L);
        host::softmax_chunk(M, L, hd, c0, sum.data(), pos.data(), m1.data(), l1.data(), acc.data(), pa.data(), window);
        host::softmax_chunk_sum(M, L, hd, c0, hi.data(), lo.data(), pos.data(), m2.data(), l2.data(), acc.data(), pb.data(), window);
        check(pa == pb && std::memcmp(m1.data(), m2.data(), M * 4) == 0 && std::memcmp(l1.data(), l2.data(), M * 4) == 0,
              "softmax_chunk_sum: softmax_chunk of the stored hi + lo, bit for bit (window and causal mask)");
    }

    // ---- OPEN-DXL-HEAD: the rows head's argmax is the app's greedy (bf16 rounding, subnormals to zero, lowest id on a tie)
    {
        bool ok = true;
        for (size_t n : {size_t{1}, size_t{7}, size_t{8}, size_t{37}, size_t{1001}}) {
            std::vector<float> p(n);
            for (size_t i = 0; i < n; ++i) p[i] = static_cast<float>(static_cast<int>((i * 7919) % 97) - 48) * 0.37f;
            if (n > 20) { p[3] = 1e-40f; p[11] = 100.0f; p[19] = 100.0001f; }   // 19 rounds to 11's bf16: the lower id wins
            int ref = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < n; ++i) {
                const float x = std::fpclassify(p[i]) == FP_SUBNORMAL ? 0.0f : bf16_to_f32(f32_to_bf16(p[i]));
                if (x > bv) { bv = x; ref = static_cast<int>(i); }
            }
            ok = ok && host::argmax_bf16_row(p.data(), n) == ref;
        }
        check(ok, "argmax_bf16_row: the scalar bf16 greedy's answer, ties to the lowest id");
    }

    // ---- OPEN-SHARED-HOST-Q8: the host shared expert against an fp64 forward of the same Q8 codes
    {
        const size_t hid = 256, ff = 64;
        std::vector<float> wu(ff * hid), wg(ff * hid), wd(hid * ff), gw(hid), xm(hid), res(hid);
        for (size_t i = 0; i < ff * hid; ++i) {
            wu[i] = static_cast<float>(std::sin(0.013 * static_cast<double>(i)) * 0.05);
            wg[i] = static_cast<float>(std::cos(0.007 * static_cast<double>(i)) * 0.05);
            wd[i] = static_cast<float>(std::sin(0.019 * static_cast<double>(i) + 1.0) * 0.05);
        }
        for (size_t i = 0; i < hid; ++i) {
            gw[i] = static_cast<float>(std::cos(0.05 * static_cast<double>(i)) * 0.02);
            xm[i] = static_cast<float>(std::sin(0.3 * static_cast<double>(i)) * 2.0);
            res[i] = static_cast<float>(i % 7) - 3.f;
        }
        std::vector<float> ugw(wu);
        ugw.insert(ugw.end(), wg.begin(), wg.end());
        const host::Q8Rows ug = host::q8_rows(ugw.data(), 2 * ff, hid), dn = host::q8_rows(wd.data(), hid, ff);
        auto deq = [](const host::Q8Rows& m, size_t r, size_t c) {
            return static_cast<double>(m.q[r * m.cols + c]) * m.d[(r * m.cols + c) / 32];
        };
        std::vector<double> h(ff), want(hid);
        for (size_t j = 0; j < ff; ++j) {
            double u = 0, g = 0;
            for (size_t i = 0; i < hid; ++i) {
                u += deq(ug, j, i) * xm[i];
                g += deq(ug, ff + j, i) * xm[i];
            }
            h[j] = g / (1 + std::exp(-g)) * u;
        }
        double dot = 0;
        for (size_t i = 0; i < hid; ++i) dot += static_cast<double>(xm[i]) * gw[i];
        const double gate = 1 / (1 + std::exp(-dot));
        for (size_t i = 0; i < hid; ++i) {
            double y = 0;
            for (size_t j = 0; j < ff; ++j) y += deq(dn, i, j) * h[j];
            want[i] = res[i] + gate * y;
        }
        double err = 0, mag = 0;
        host::shared_expert_q8(ug, dn, gw.data(), xm.data(), res.data());
        for (size_t i = 0; i < hid; ++i) {
            err = std::max(err, std::fabs(res[i] - want[i]));
            mag = std::max(mag, std::fabs(want[i]));
        }
        check(err < 1e-5 * mag, "shared_expert_q8: the fp64 forward of the same codes (max err " + std::to_string(err) + ")");
        float rq = 0;
        for (size_t i = 0; i < ff * hid; ++i) rq = std::max(rq, std::fabs(static_cast<float>(deq(ug, i / hid, i % hid)) - wu[i]));
        check(rq < 0.05f / 127.f, "q8_rows: codes within half a step of amax / 127");
    }

    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
