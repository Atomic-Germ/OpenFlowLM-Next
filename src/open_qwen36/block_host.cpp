/// \file block_host.cpp
/// \brief The block prefill's host stages (see block_host.hpp).
///
/// Written for the compiler's vectoriser: float, contiguous inner loops over a
/// head's dims, the per-head work of a block spread over OpenMP threads
/// (heads are independent across every token of the block, so each thread
/// owns its heads and walks the tokens). Reductions that decide a norm or a
/// softmax accumulate in double.
#include "open_qwen36/block_host.hpp"
#include "open_qwen36/kvbfp_host.hpp"

#include <algorithm>
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "open_qwen36/q4nx_file.hpp"   // bf16_to_f32 / f32_to_bf16

namespace open_qwen36 {
namespace host {

namespace {

float bf16r(float x) { return bf16_to_f32(f32_to_bf16(x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

// silu over n floats in place (OPEN-DN-FUSED). AVX-512: exp(-x) by a Cephes-style range reduction and a degree-6
// polynomial (about 1 ulp from expf), so the results move by rounding, not by model-visible amounts; elsewhere
// the scalar silu. OFLM_OPEN_DN_UNFUSED=1 keeps the scalar one everywhere.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
void silu_rows_avx512(float* x, size_t n) {
    const __m512 one = _mm512_set1_ps(1.f), log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c1 = _mm512_set1_ps(0.693359375f), c2 = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 lo = _mm512_set1_ps(-87.3f), hi = _mm512_set1_ps(88.3f);
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 v = _mm512_loadu_ps(x + j);
        __m512 a = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), v), lo), hi);   // -x, clamped
        const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(a, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        a = _mm512_sub_ps(_mm512_sub_ps(a, _mm512_mul_ps(fx, c1)), _mm512_mul_ps(fx, c2));
        __m512 y = _mm512_set1_ps(1.9875691500e-4f);
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(1.3981999507e-3f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(8.3334519073e-3f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(4.1665795894e-2f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(1.6666665459e-1f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(5.0000001201e-1f));
        y = _mm512_fmadd_ps(y, _mm512_mul_ps(a, a), _mm512_add_ps(a, one));
        const __m512 e = _mm512_scalef_ps(y, fx);                                // exp(-x)
        _mm512_storeu_ps(x + j, _mm512_div_ps(v, _mm512_add_ps(one, e)));
    }
    for (; j < n; ++j) x[j] = silu(x[j]);
}

void silu_rows(float* x, size_t n) {
#if defined(__GNUC__) || defined(__clang__)
    static const bool fast = __builtin_cpu_supports("avx512f") && !std::getenv("OFLM_OPEN_DN_UNFUSED");
    if (fast) { silu_rows_avx512(x, n); return; }
#endif
    for (size_t j = 0; j < n; ++j) x[j] = silu(x[j]);
}

// bf16r over eight floats: f32_to_bf16's integer rounding, so the same bits
inline __m256 bf16r8(const float* p) {
    const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(u, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7FFF)));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

// x[d] / sqrt(mean(x^2) + eps) * w[d]
void rms_vec(const float* x, size_t d, const float* w, double eps, float* out) {
    double ss = 0;
    for (size_t j = 0; j < d; ++j) ss += static_cast<double>(x[j]) * x[j];
    const float r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
    for (size_t j = 0; j < d; ++j) out[j] = x[j] * r * w[j];
}

// one position's rotation: pair i (dim i with dim i + dist, Gemma 4's proportional rotation turning
// rot / 2 pairs at distance hd / 2) by pos * inv_freq[i], its cos and sin rounded to f32. Every head
// at the position turns by the same angles, so they are taken once a position
void rope_angles(size_t pairs, const double* inv_freq, double pos, float* c, float* s) {
    for (size_t i = 0; i < pairs; ++i) {
        const double a = pos * inv_freq[i];
        c[i] = static_cast<float>(std::cos(a));
        s[i] = static_cast<float>(std::sin(a));
    }
}

// M-RoPE: pair i turns by the position on its own axis (t, h, w); with every axis equal this is rope_angles
void mrope_angles(size_t pairs, const double* inv_freq, const int64_t pos3[3], const int* section, bool il,
                  float* c, float* s) {
    for (size_t i = 0; i < pairs; ++i) {
        const double a = static_cast<double>(pos3[mrope_axis(i, section, il)]) * inv_freq[i];
        c[i] = static_cast<float>(std::cos(a));
        s[i] = static_cast<float>(std::sin(a));
    }
}

// the `pairs` rotations from rope_angles' tables; rope() below is the half-split case, dist == pairs
void rope_pairs_cs(float* x, size_t pairs, size_t dist, const float* c, const float* s) {
    for (size_t i = 0; i < pairs; ++i) {
        const float x1 = x[i], x2 = x[dist + i];
        x[i] = x1 * c[i] - x2 * s[i];
        x[dist + i] = x2 * c[i] + x1 * s[i];
    }
}

// the partial rotation over the first 2 * half dims, half-split (Qwen's layout)
void rope(float* x, size_t half, const double* inv_freq, double pos, bool il) {
    if (!il) {
        for (size_t i = 0; i < half; ++i) {
            const double a = pos * inv_freq[i];
            const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
            const float x1 = x[i], x2 = x[half + i];
            x[i] = x1 * c - x2 * s;
            x[half + i] = x2 * c + x1 * s;
        }
        return;
    }
    for (size_t i = 0; i < half; ++i) {
        const double a = pos * inv_freq[i];
        const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
        const float x1 = x[2 * i], x2 = x[2 * i + 1];
        x[2 * i] = x1 * c - x2 * s;
        x[2 * i + 1] = x2 * c + x1 * s;
    }
}

// The conv window a run of R tokens leaves behind: the last `pre` of the first R qkv rows,
// with the carried state standing in where that runs before the block (a run shorter than the
// window keeps what the shift would have left in front of it). In place over the state rows,
// and every s < 0 read is at an index above the one being written, so the order is safe.
void conv_state_tail(size_t pre, size_t nch, const float* qkv, size_t R, void* history, bool conv_f32) {
    if (R == 0) return;  // accepting no tokens preserves the restored window
    auto* conv_state = static_cast<uint16_t*>(history);
    auto* conv_fp32 = static_cast<float*>(history);
    for (size_t r = 0; r < pre; ++r) {
        const long long s = static_cast<long long>(R) - static_cast<long long>(pre) + static_cast<long long>(r);
        if (s < 0) {
            if (conv_f32)
                std::copy(conv_fp32 + (R + r) * nch, conv_fp32 + (R + r + 1) * nch, conv_fp32 + r * nch);
            else
                std::copy(conv_state + (R + r) * nch, conv_state + (R + r + 1) * nch, conv_state + r * nch);
        } else {
            const float* row = qkv + static_cast<size_t>(s) * nch;
            for (size_t j = 0; j < nch; ++j) {
                if (conv_f32) conv_fp32[r * nch + j] = row[j];
                else conv_state[r * nch + j] = f32_to_bf16(row[j]);
            }
        }
    }
}

// PROBE ONLY (OPEN_DN_CHUNK_PROBE=<chunk>, 2026-12-07): one head's delta rule in the chunked form an NPU
// port would run (open_kernels/model/chunked_delta.py), every product's operands rounded to bf16, to gate
// that arithmetic on the real model. Slower than the per-token form; not a route.
size_t dn_chunk_probe() {
    static const size_t c = [] {
        const char* e = std::getenv("OPEN_DN_CHUNK_PROBE");
        return e ? static_cast<size_t>(std::strtoul(e, nullptr, 10)) : size_t{0};
    }();
    return c;
}

template <class Out>
void delta_head_chunked(size_t dim, size_t R, size_t C, float* Sh, const float* K, size_t ks, const float* Q, size_t qs,
                        const float* V, size_t vs, const float* dec, const float* bet, size_t ds, Out out) {
    static const bool exact = std::getenv("OPEN_DN_CHUNK_PROBE_FP64") != nullptr;   // the form alone, no rounding
    auto r = [](double x) { return exact ? x : static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x)))); };
    std::vector<double> S(dim * dim), G(C), D(C * C), Tm(C * C), W(C * dim), U(C * dim), kd(C * dim), qe(C * dim),
        ke(C * dim), Sr(dim * dim), QK(C * C), Ur(C * dim);
    std::vector<float> o(dim);
    for (size_t i = 0; i < dim * dim; ++i) S[i] = Sh[i];
    for (size_t c0 = 0; c0 < R; c0 += C) {
        const size_t n = std::min(C, R - c0);
        double acc = 0;
        for (size_t i = 0; i < n; ++i) G[i] = acc += std::log(static_cast<double>(dec[(c0 + i) * ds]));
        auto k = [&](size_t i, size_t m) { return static_cast<double>(K[(c0 + i) * ks + m]); };
        auto q = [&](size_t i, size_t m) { return static_cast<double>(Q[(c0 + i) * qs + m]); };
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j) {
                double kk = 0, qk = 0;
                for (size_t m = 0; m < dim; ++m) {
                    kk += r(k(i, m)) * r(k(j, m));
                    qk += r(q(i, m)) * r(k(j, m));
                }
                D[i * C + j] = std::exp(G[i] - G[j]);
                Tm[i * C + j] = i == j ? 1.0 : -static_cast<double>(bet[(c0 + i) * ds]) * kk * D[i * C + j];
                QK[i * C + j] = r(qk * D[i * C + j]);
            }
        for (size_t i = 1; i < n; ++i) {                      // (I - A)^-1, A the strict lower part held in Tm
            std::vector<double> row(i, 0.0);
            for (size_t j = 0; j < i; ++j) {
                double s = 0;
                for (size_t m = j; m < i; ++m) s += Tm[i * C + m] * (m == j ? 1.0 : Tm[m * C + j]);
                row[j] = s;
            }
            for (size_t j = 0; j < i; ++j) Tm[i * C + j] = row[j];
        }
        for (size_t i = 0; i < dim * dim; ++i) Sr[i] = r(S[i]);
        for (size_t i = 0; i < n; ++i)
            for (size_t m = 0; m < dim; ++m) {
                ke[i * dim + m] = r(k(i, m) * std::exp(G[i]));
                qe[i * dim + m] = r(q(i, m) * std::exp(G[i]));
                kd[i * dim + m] = r(k(i, m) * std::exp(G[n - 1] - G[i]));
            }
        for (size_t i = 0; i < n; ++i) {
            std::fill(W.begin() + i * dim, W.begin() + (i + 1) * dim, 0.0);
            std::fill(U.begin() + i * dim, U.begin() + (i + 1) * dim, 0.0);
            for (size_t j = 0; j <= i; ++j) {
                const double tb = r(Tm[i * C + j] * bet[(c0 + j) * ds]);
                for (size_t m = 0; m < dim; ++m) {
                    W[i * dim + m] += tb * ke[j * dim + m];
                    U[i * dim + m] += tb * r(V[(c0 + j) * vs + m]);
                }
            }
            for (size_t m = 0; m < dim; ++m) {
                const double w = r(W[i * dim + m]);
                for (size_t jj = 0; jj < dim; ++jj) U[i * dim + jj] -= w * Sr[m * dim + jj];
            }
            for (size_t m = 0; m < dim; ++m) Ur[i * dim + m] = r(U[i * dim + m]);
        }
        for (size_t i = 0; i < n; ++i) {
            for (size_t jj = 0; jj < dim; ++jj) {
                double s = 0;
                for (size_t m = 0; m < dim; ++m) s += qe[i * dim + m] * Sr[m * dim + jj];
                for (size_t j = 0; j <= i; ++j) s += QK[i * C + j] * Ur[j * dim + jj];
                o[jj] = static_cast<float>(s);
            }
            out(c0 + i, o.data());
        }
        const double gn = std::exp(G[n - 1]);
        for (size_t m = 0; m < dim; ++m)
            for (size_t jj = 0; jj < dim; ++jj) {
                double s = gn * S[m * dim + jj];
                for (size_t i = 0; i < n; ++i) s += kd[i * dim + m] * Ur[i * dim + jj];
                S[m * dim + jj] = s;
            }
    }
    for (size_t i = 0; i < dim * dim; ++i) Sh[i] = static_cast<float>(S[i]);
}

// One token's gated delta-rule update of one head's S, in place. `o`, when given, also gets
// S^T q for the same token (the decayed-and-updated S, as the layer's output reads it); a
// rollback replays the state and passes nullptr for it and for `qq`. The two inner loops
// compute `s` with the same statement so the replayed state is bit-identical to the forward
// pass's -- block_host_test holds them to that.
//
// The decay is applied twice and stored once instead of stored twice: the first pass only needs
// the decayed value to accumulate tv, and recomputing Si[j] * dc in the second pass is one
// multiply against a whole 64 KB write of S per token per head. Same operands, same operation,
// so the same float -- and the second pass then adds the same k delta to the same number the
// first pass would have left there.
void delta_token(size_t dim, float* Sh, const float* kk, const float* qq, const float* v, float dc, float bt,
                 float* tv, float* delta, float* o) {
    std::fill(tv, tv + dim, 0.f);
    for (size_t i = 0; i < dim; ++i) {
        const float* Si = Sh + i * dim;
        const float ki = kk[i];
        for (size_t j = 0; j < dim; ++j) tv[j] += ki * (Si[j] * dc);
    }
    for (size_t j = 0; j < dim; ++j) delta[j] = bt * (v[j] - tv[j]);
    if (o) std::fill(o, o + dim, 0.f);
    for (size_t i = 0; i < dim; ++i) {
        float* Si = Sh + i * dim;
        const float ki = kk[i];
        if (o) {
            const float qi = qq[i];
            for (size_t j = 0; j < dim; ++j) {
                const float s = Si[j] * dc + ki * delta[j];
                Si[j] = s;
                o[j] += s * qi;
            }
        } else {
            for (size_t j = 0; j < dim; ++j) {
                const float s = Si[j] * dc + ki * delta[j];
                Si[j] = s;
            }
        }
    }
}

// The delta rule over one head's R tokens with S read and written once a token (OPEN-DN-FUSED): token t + 1's
// S^T k pass is folded into token t's update pass. Every element takes the same operations in the same order as
// R calls of delta_token (tv[j] += k_i * (S_ij * dc), S_ij = S_ij * dc + k_i * delta_j, o_j += S_ij * q_i, i
// ascending), and none of them is contracted into an FMA, so the results are bit-identical. AVX-512, 16 lanes;
// dim a multiple of 16. post(t, o) takes token t's output row before the next token runs.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
__attribute__((target("avx512f")))
#endif
void delta_head_avx512(size_t dim, size_t R, float* Sh, const float* K, size_t kstride, const float* Q, size_t qstride,
                       const float* V, size_t vstride, const float* dcs, const float* bts, size_t gstride, float* tv,
                       float* tvn, float* delta, float* o, const std::function<void(size_t, float*)>& post) {
    std::fill(tv, tv + dim, 0.f);
    {
        const __m512 dc = _mm512_set1_ps(dcs[0]);
        for (size_t i = 0; i < dim; ++i) {
            const float* Si = Sh + i * dim;
            const __m512 ki = _mm512_set1_ps(K[i]);
            for (size_t j = 0; j < dim; j += 16)
                _mm512_storeu_ps(tv + j, _mm512_add_ps(_mm512_loadu_ps(tv + j),
                                                       _mm512_mul_ps(ki, _mm512_mul_ps(_mm512_loadu_ps(Si + j), dc))));
        }
    }
    for (size_t t = 0; t < R; ++t) {
        const float* k = K + t * kstride;
        const float* q = Q + t * qstride;
        const float* v = V + t * vstride;
        const float bt = bts[t * gstride];
        for (size_t j = 0; j < dim; ++j) delta[j] = bt * (v[j] - tv[j]);
        std::fill(o, o + dim, 0.f);
        const bool next = t + 1 < R;
        const float* kn = next ? K + (t + 1) * kstride : nullptr;
        if (next) std::fill(tvn, tvn + dim, 0.f);
        const __m512 dc = _mm512_set1_ps(dcs[t * gstride]);
        const __m512 dcn = _mm512_set1_ps(next ? dcs[(t + 1) * gstride] : 0.f);
        for (size_t i = 0; i < dim; ++i) {
            float* Si = Sh + i * dim;
            const __m512 ki = _mm512_set1_ps(k[i]), qi = _mm512_set1_ps(q[i]);
            const __m512 kni = _mm512_set1_ps(next ? kn[i] : 0.f);
            for (size_t j = 0; j < dim; j += 16) {
                const __m512 sv = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(Si + j), dc),
                                                _mm512_mul_ps(ki, _mm512_loadu_ps(delta + j)));
                _mm512_storeu_ps(Si + j, sv);
                _mm512_storeu_ps(o + j, _mm512_add_ps(_mm512_loadu_ps(o + j), _mm512_mul_ps(sv, qi)));
                if (next)
                    _mm512_storeu_ps(tvn + j, _mm512_add_ps(_mm512_loadu_ps(tvn + j), _mm512_mul_ps(kni, _mm512_mul_ps(sv, dcn))));
            }
        }
        post(t, o);
        if (next) std::copy(tvn, tvn + dim, tv);
    }
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif

bool have_avx512f() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool ok = __builtin_cpu_supports("avx512f") && !std::getenv("OFLM_OPEN_DN_UNFUSED");
    return ok;
#else
    return false;
#endif
}

}  // namespace

void rmsnorm_rows(const float* x, size_t T, size_t d, const float* w, double eps, float* out) {
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) rms_vec(x + t * d, d, w, eps, out + t * d);
}

namespace {

/// One 8x8 float tile, src rows `sstride` apart, dst rows `dstride` apart.
///
/// The scalar loop this replaces walks one side of every 32x32 block four bytes at a time --
/// 32 separate cache lines touched per source row -- and reached about 10 GB/s over sixteen
/// threads on a 2582-token prefill's 16 GB of transposes. The AVX2 network reads eight whole
/// 32-byte rows, shuffles them in registers and writes eight whole 32-byte rows, so both
/// sides move in vector-width runs and the only scattered access left is one cache line per
/// row of a tile. It is pure data movement, so the result is identical to the last bit.
inline void t8x8(const float* src, size_t sstride, float* dst, size_t dstride) {
    __m256 r0 = _mm256_loadu_ps(src + 0 * sstride), r1 = _mm256_loadu_ps(src + 1 * sstride);
    __m256 r2 = _mm256_loadu_ps(src + 2 * sstride), r3 = _mm256_loadu_ps(src + 3 * sstride);
    __m256 r4 = _mm256_loadu_ps(src + 4 * sstride), r5 = _mm256_loadu_ps(src + 5 * sstride);
    __m256 r6 = _mm256_loadu_ps(src + 6 * sstride), r7 = _mm256_loadu_ps(src + 7 * sstride);
    const __m256 u0 = _mm256_unpacklo_ps(r0, r1), u1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 u2 = _mm256_unpacklo_ps(r2, r3), u3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 u4 = _mm256_unpacklo_ps(r4, r5), u5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 u6 = _mm256_unpacklo_ps(r6, r7), u7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(u4, u6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(u4, u6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(u5, u7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(u5, u7, _MM_SHUFFLE(3, 2, 3, 2));
    _mm256_storeu_ps(dst + 0 * dstride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dstride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dstride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dstride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dstride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dstride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dstride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dstride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

/// dst[t * width + n] = src[n * T + t] for n in [0, width), t in [0, T): one thread's slice of
/// the N axis, 8x8 tiles where both sides are whole tiles and scalar at the edges.
void transpose_range(const float* src, size_t T, size_t width, size_t n0, size_t n1, float* dst) {
    constexpr size_t B = 64;                       // cache block, a whole number of 8x8 tiles
    for (size_t nb = n0; nb < n1; nb += B)
        for (size_t tb = 0; tb < T; tb += B) {
            const size_t ne = std::min(nb + B, n1), te = std::min(tb + B, T);
            size_t n = nb;
            for (; n + 8 <= ne; n += 8) {
                size_t t = tb;
                for (; t + 8 <= te; t += 8) t8x8(src + n * T + t, T, dst + t * width + n, width);
                for (; t < te; ++t)
                    for (size_t i = 0; i < 8; ++i) dst[t * width + n + i] = src[(n + i) * T + t];
            }
            for (; n < ne; ++n)
                for (size_t t = tb; t < te; ++t) dst[t * width + n] = src[n * T + t];
        }
}

}  // namespace

void transpose(const float* y, size_t N, size_t T, float* out) {
    const long long nthr = omp_get_max_threads();
    const size_t chunk = (N / 8 + nthr - 1) / nthr * 8;   // whole tiles per thread
#pragma omp parallel for
    for (long long i = 0; i < nthr; ++i) {
        const size_t a = std::min(static_cast<size_t>(i) * chunk, N);
        transpose_range(y, T, N, a, std::min(a + chunk, N), out);
    }
}

void transpose_parts(const float* y, size_t T, const TransposePart* parts, size_t n_parts) {
    // One parallel region for every part, not one each: a full-attention layer asks for four
    // ranges and four regions is four thread wake-ups, which under OMP_WAIT_POLICY=PASSIVE is
    // four times the wake-up and four chances for the NPU to see the cores come up.
    // (MSVC's OpenMP ignores `collapse`, so the two axes are flattened by hand.)
    const long long nthr = omp_get_max_threads();
#pragma omp parallel for
    for (long long j = 0; j < static_cast<long long>(n_parts) * nthr; ++j) {
        const TransposePart& q = parts[j / nthr];
        const long long i = j % nthr;
        const size_t chunk = (q.width / 8 + nthr - 1) / nthr * 8;
        const size_t a = std::min(static_cast<size_t>(i) * chunk, q.width);
        transpose_range(y + q.off * T, T, q.width, a, std::min(a + chunk, q.width), q.dst);
    }
}

void split_rows(const float* y, size_t T, size_t N, const TransposePart* parts, size_t n_parts) {
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t)
        for (size_t i = 0; i < n_parts; ++i) {
            const TransposePart& q = parts[i];
            std::memcpy(q.dst + static_cast<size_t>(t) * q.width, y + static_cast<size_t>(t) * N + q.off, q.width * 4);
        }
}

void hadamard_rows(float* x, size_t T, size_t K, size_t block, const float* signs) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));   // 1/32 for 1024: exact
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        float* row = x + static_cast<size_t>(t) * K;
        if (signs)
            for (size_t j = 0; j < K; ++j) row[j] *= signs[j];
        for (size_t b0 = 0; b0 + block <= K; b0 += block) {
            float* v = row + b0;
            for (size_t h = 1; h < block; h <<= 1)
                for (size_t i = 0; i < block; i += 2 * h)
                    for (size_t j = i; j < i + h; ++j) {
                        const float a = v[j], c = v[j + h];
                        v[j] = a + c;
                        v[j + h] = a - c;
                    }
            for (size_t j = 0; j < block; ++j) v[j] *= scale;
        }
    }
}

namespace {

/// f32_to_bf16 on eight lanes, the same integer arithmetic (round to nearest even, no NaN
/// special case), packed to eight uint16 in order.
inline __m128i bf16x8(__m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), lsb), 16);
    // every lane is now in [0, 0xFFFF], so the unsigned-saturating pack is exact
    return _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
}

/// The 8x8 transpose of t8x8, register to register.
inline void tr8(__m256& r0, __m256& r1, __m256& r2, __m256& r3, __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
    const __m256 u0 = _mm256_unpacklo_ps(r0, r1), u1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 u2 = _mm256_unpacklo_ps(r2, r3), u3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 u4 = _mm256_unpacklo_ps(r4, r5), u5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 u6 = _mm256_unpacklo_ps(r6, r7), u7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(u4, u6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(u4, u6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(u5, u7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(u5, u7, _MM_SHUFFLE(3, 2, 3, 2));
    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

/// hadamard_rows' butterflies on one run of n floats (n a power of two, at least 8), the same
/// stages in the same order with the same operands: stage h maps (v[j], v[j + h]) to
/// (a + c, a - c). Stages 1, 2 and 4 stay inside one 8-lane vector (a lane swap, then the sum
/// on the low lane of each pair and the difference, taken as swapped - original so it is
/// a - c and not -(c - a), on the high one: the two differ in the sign of an exact zero);
/// stages 8 and up pair whole vectors, two stages per pass over the run.
inline void fwht_run(float* v, size_t n) {
    for (size_t j = 0; j < n; j += 8) {
        __m256 x = _mm256_loadu_ps(v + j);
        __m256 s = _mm256_permute_ps(x, 0xB1);                                  // h = 1
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xAA);
        s = _mm256_permute_ps(x, 0x4E);                                         // h = 2
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xCC);
        s = _mm256_permute2f128_ps(x, x, 0x01);                                 // h = 4
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xF0);
        _mm256_storeu_ps(v + j, x);
    }
    size_t h = 8;
    for (; 2 * h < n; h *= 4)                       // stages h and 2h in one pass
        for (size_t i = 0; i < n; i += 4 * h)
            for (size_t j = i; j < i + h; j += 8) {
                const __m256 a0 = _mm256_loadu_ps(v + j), a1 = _mm256_loadu_ps(v + j + h);
                const __m256 a2 = _mm256_loadu_ps(v + j + 2 * h), a3 = _mm256_loadu_ps(v + j + 3 * h);
                const __m256 b0 = _mm256_add_ps(a0, a1), b1 = _mm256_sub_ps(a0, a1);
                const __m256 b2 = _mm256_add_ps(a2, a3), b3 = _mm256_sub_ps(a2, a3);
                _mm256_storeu_ps(v + j, _mm256_add_ps(b0, b2));
                _mm256_storeu_ps(v + j + 2 * h, _mm256_sub_ps(b0, b2));
                _mm256_storeu_ps(v + j + h, _mm256_add_ps(b1, b3));
                _mm256_storeu_ps(v + j + 3 * h, _mm256_sub_ps(b1, b3));
            }
    if (h < n)                                      // an odd stage count leaves the last one
        for (size_t j = 0; j < h; j += 8) {
            const __m256 a = _mm256_loadu_ps(v + j), c = _mm256_loadu_ps(v + j + h);
            _mm256_storeu_ps(v + j, _mm256_add_ps(a, c));
            _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, c));
        }
}

}  // namespace

namespace {

/// hadamard_tile_x's body over any source: load(row, b0, v) writes the `block` floats of token
/// row `row` starting at column b0 into v, before the transform.
///
/// hadamard_rows into a copy and then tile_x walked x five times (copy read and write, the
/// transform's read and write, the tile's read) and the out buffer once. Here one task owns one
/// 8-token sub-group of a tile_x token group and one transform block: it loads its eight runs
/// into a private buffer, transforms them (fwht_run: hadamard_rows' butterflies, same stages,
/// same operands, so the same floats), scales them by the same exact power of two, and writes
/// each 8 x 8 MAC sub-tile as one register transpose and one 128-byte store. The source is
/// read once and out written once. The first form converted one scalar at a time out of a
/// 32-row buffer read at a 4 KB stride, ran the transform's first three stages as scalar loops
/// of one, two and four, and split K 5120 into only 40 tasks for 24 threads.
/// The GEMM's bfp16ebs8 activation block vector (OPEN-GEMM-T2, GQP_XBFP) from eight token rows of
/// eight k each: every row is one block. Each value first takes the bf16 rounding the bf16 tiles
/// give it (f32_to_bf16), then the conversion the bfp16 GEMM's core applies to its bf16 operand
/// (to_v64bfp16ebs8 under conv_even), as read byte for byte off the hardware by
/// open_kernels/designs/bfp_cvt: E is the block's largest biased exponent; a value's int8 mantissa
/// is its 8-bit significand shifted right by E - e + 1, rounded to nearest even and signed; and
/// if any mantissa of the block falls outside [-128, 127] the block takes E + 1 and every value is
/// rounded again. Out: per block, the exponent byte then the eight mantissas (72 bytes).
inline __m256i bfp16_mant(__m256i u, __m256i e, __m256i E) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i normal = _mm256_cmpgt_epi32(e, _mm256_setzero_si256());
    const __m256i sig =
        _mm256_and_si256(normal, _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi32(0x7F)), _mm256_set1_epi32(0x80)));
    const __m256i sh = _mm256_min_epi32(_mm256_add_epi32(_mm256_sub_epi32(E, e), one), _mm256_set1_epi32(9));
    __m256i q = _mm256_srlv_epi32(sig, sh);
    const __m256i rem = _mm256_and_si256(sig, _mm256_sub_epi32(_mm256_sllv_epi32(one, sh), one));
    const __m256i half = _mm256_sllv_epi32(one, _mm256_sub_epi32(sh, one));
    const __m256i up = _mm256_or_si256(_mm256_cmpgt_epi32(rem, half),
                                       _mm256_and_si256(_mm256_cmpeq_epi32(rem, half),
                                                        _mm256_cmpeq_epi32(_mm256_and_si256(q, one), one)));
    q = _mm256_sub_epi32(q, up);
    const __m256i neg = _mm256_cmpgt_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x8000)), _mm256_setzero_si256());
    return _mm256_sub_epi32(_mm256_xor_si256(q, neg), neg);             // -q where the sign bit is set
}

inline void bfp16_v64(const __m256 (&r)[8], uint8_t* o) {
    const __m256i one = _mm256_set1_epi32(1), ff = _mm256_set1_epi32(0xFF);
    for (int t = 0; t < 8; ++t) {
        __m256i u = _mm256_castps_si256(r[t]);
        u = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), _mm256_and_si256(_mm256_srli_epi32(u, 16), one)),
            16);                                                           // bf16 bits, as f32_to_bf16
        const __m256i e = _mm256_and_si256(_mm256_srli_epi32(u, 7), ff);
        __m256i E = _mm256_max_epi32(e, _mm256_permute2x128_si256(e, e, 1));
        E = _mm256_max_epi32(E, _mm256_shuffle_epi32(E, 0x4E));
        E = _mm256_max_epi32(E, _mm256_shuffle_epi32(E, 0xB1));          // the block max, every lane
        __m256i q = bfp16_mant(u, e, E);
        const __m256i out = _mm256_or_si256(_mm256_cmpgt_epi32(q, _mm256_set1_epi32(127)),
                                            _mm256_cmpgt_epi32(_mm256_set1_epi32(-128), q));
        if (!_mm256_testz_si256(out, out)) {                               // rare: a value rounded out of int8
            E = _mm256_add_epi32(E, one);
            q = bfp16_mant(u, e, E);
        }
        const __m256i p16 = _mm256_packs_epi32(q, q);
        const __m256i p8 = _mm256_packs_epi16(p16, p16);
        const uint64_t mant = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(p8))) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(p8, 1)))) << 32);
        o[9 * t] = static_cast<uint8_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(E)));
        std::memcpy(o + 9 * t + 1, &mant, 8);
    }
}

template <bool BFP, class Load>
void hadamard_tile(size_t T, size_t K, size_t block, void* out_v, size_t tk, const char* who, const Load& load) {
    constexpr size_t MAC = 8, TN = 32;
    const size_t TK = tk;
    if ((TK != 64 && TK != 128) || K % TK || T % TN || block % TK || K % block || (block & (block - 1)))
        throw std::runtime_error(std::string("open_qwen36: ") + who + ": K, T or the block does not tile by (" +
                                 std::to_string(TK) + ", 32)");
    if (BFP && TK != 128)
        throw std::runtime_error(std::string("open_qwen36: ") + who + ": bfp16 activation tiles are 128-k tiles");
    const size_t NB = T / TN, KBLK = K / block, SUB = TN / MAC;
    const size_t LD = block + 16;                   // rows a 4 KB multiple apart would share L1 sets
    uint16_t* out = static_cast<uint16_t*>(out_v);
    uint8_t* outb = static_cast<uint8_t*>(out_v);
    const size_t TB = TK * TN * 9 / 8;              // one bfp16 tile's bytes
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(block)));
#pragma omp parallel
    {
        std::vector<float> buf(MAC * LD);
#pragma omp for schedule(dynamic, 2)   // the cores are not all equally fast (4 Zen 5 + 8 Zen 5c here)
        for (long long task = 0; task < static_cast<long long>(NB * SUB * KBLK); ++task) {
            const size_t nb = static_cast<size_t>(task) / (SUB * KBLK), rem = static_cast<size_t>(task) % (SUB * KBLK);
            const size_t ti = rem / KBLK, b0 = (rem % KBLK) * block;
            for (size_t r = 0; r < MAC; ++r) {
                float* v = buf.data() + r * LD;
                load(nb * TN + ti * MAC + r, b0, v);
                fwht_run(v, block);
            }
            const float* b = buf.data();
            if constexpr (BFP) {
                // gemm_bfp_mm.cc's B tile: [token block pair ti / 2][k block si][ti % 2] block vectors,
                // each eight token rows of eight k -- the loaded rows themselves, no transpose
                for (size_t kl = 0; kl < block / TK; ++kl) {
                    uint8_t* w = outb + ((b0 / TK + kl) * NB + nb) * TB;
                    for (size_t si = 0; si < TK / MAC; ++si) {
                        const size_t c = kl * TK + si * MAC;
                        const __m256 rr[8] = {_mm256_mul_ps(_mm256_loadu_ps(b + 0 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 1 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 2 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 3 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 4 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 5 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 6 * LD + c), scale),
                                              _mm256_mul_ps(_mm256_loadu_ps(b + 7 * LD + c), scale)};
                        bfp16_v64(rr, w + ((ti / 2) * 2 * (TK / MAC) + 2 * si + (ti % 2)) * 72);
                    }
                }
                continue;
            }
            for (size_t kl = 0; kl < block / TK; ++kl) {
                uint16_t* w = out + ((b0 / TK + kl) * NB + nb) * TK * TN + ti * MAC * MAC;
                for (size_t si = 0; si < TK / MAC; ++si) {
                    const size_t c = kl * TK + si * MAC;
                    __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(b + 0 * LD + c), scale);
                    __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(b + 1 * LD + c), scale);
                    __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(b + 2 * LD + c), scale);
                    __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(b + 3 * LD + c), scale);
                    __m256 r4 = _mm256_mul_ps(_mm256_loadu_ps(b + 4 * LD + c), scale);
                    __m256 r5 = _mm256_mul_ps(_mm256_loadu_ps(b + 5 * LD + c), scale);
                    __m256 r6 = _mm256_mul_ps(_mm256_loadu_ps(b + 6 * LD + c), scale);
                    __m256 r7 = _mm256_mul_ps(_mm256_loadu_ps(b + 7 * LD + c), scale);
                    tr8(r0, r1, r2, r3, r4, r5, r6, r7);     // row s now holds tokens t = 0..7 of k c + s
                    __m128i* o = reinterpret_cast<__m128i*>(w + si * SUB * MAC * MAC);
                    _mm_storeu_si128(o + 0, bf16x8(r0));
                    _mm_storeu_si128(o + 1, bf16x8(r1));
                    _mm_storeu_si128(o + 2, bf16x8(r2));
                    _mm_storeu_si128(o + 3, bf16x8(r3));
                    _mm_storeu_si128(o + 4, bf16x8(r4));
                    _mm_storeu_si128(o + 5, bf16x8(r5));
                    _mm_storeu_si128(o + 6, bf16x8(r6));
                    _mm_storeu_si128(o + 7, bf16x8(r7));
                }
            }
        }
    }
}

}  // namespace

namespace {

struct LoadX {
    const float* x;
    size_t K, block;
    const float* signs;
    void operator()(size_t row, size_t b0, float* v) const {
        const float* src = x + row * K + b0;
        if (signs) {
            const float* sg = signs + b0;
            for (size_t j = 0; j < block; j += 8)
                _mm256_storeu_ps(v + j, _mm256_mul_ps(_mm256_loadu_ps(src + j), _mm256_loadu_ps(sg + j)));
        } else {
            std::memcpy(v, src, block * 4);
        }
    }
};

struct LoadSwiglu {
    const float* ug;
    size_t ff, ld, block;
    void operator()(size_t row, size_t b0, float* v) const {
        const float* u = ug + row * ld + b0;
        const float* g = u + ff;
        // the exact expression the FFN's own loop evaluates, one element at a time: that loop
        // is not vectorised (MSVC sees possible aliasing), so it calls the scalar expf, and a
        // vectorised form here would call the vector library's exp and round differently
        for (size_t j = 0; j < block; ++j) v[j] = g[j] / (1.f + std::exp(-g[j])) * u[j];
    }
};

}  // namespace

void hadamard_tile_x(const float* x, size_t T, size_t K, size_t block, const float* signs, uint16_t* out,
                     size_t tk) {
    hadamard_tile<false>(T, K, block, out, tk, "hadamard_tile_x", LoadX{x, K, block, signs});
}

void hadamard_tile_swiglu(const float* ug, size_t T, size_t ff, size_t ld, size_t block, uint16_t* out, size_t tk) {
    hadamard_tile<false>(T, ff, block, out, tk, "hadamard_tile_swiglu", LoadSwiglu{ug, ff, ld, block});
}

void hadamard_tile_x_bfp(const float* x, size_t T, size_t K, size_t block, const float* signs, uint8_t* out) {
    hadamard_tile<true>(T, K, block, out, 128, "hadamard_tile_x_bfp", LoadX{x, K, block, signs});
}

void hadamard_tile_swiglu_bfp(const float* ug, size_t T, size_t ff, size_t ld, size_t block, uint8_t* out) {
    hadamard_tile<true>(T, ff, block, out, 128, "hadamard_tile_swiglu_bfp", LoadSwiglu{ug, ff, ld, block});
}

void tile_x(const float* x, size_t T, size_t K, uint16_t* out, size_t tk) {
    // [T,K] fp32 -> bf16, pre-tiled [K,T] in "k,n" order: K_TILE tk (64, or 128 for a GQP_KT=128
    // GEMM) x tile_n 32 tiles, each tile in (8 x 8) MAC sub-tiles -- the layout
    // gemm_q4_prefill.py streams its activation in
    constexpr size_t MAC = 8, TN = 32;
    const size_t TK = tk;
    if ((TK != 64 && TK != 128) || K % TK || T % TN)
        throw std::runtime_error("open_qwen36: tile_x: K or T does not tile by (" + std::to_string(TK) + ", 32)");
    const size_t NB = T / TN;
#pragma omp parallel for
    for (long long kb = 0; kb < static_cast<long long>(K / TK); ++kb)
        for (size_t nb = 0; nb < NB; ++nb) {
            uint16_t* w = out + (kb * NB + nb) * TK * TN;
            for (size_t si = 0; si < TK / MAC; ++si)
                for (size_t ti = 0; ti < TN / MAC; ++ti)
                    for (size_t s = 0; s < MAC; ++s)
                        for (size_t t = 0; t < MAC; ++t)
                            *w++ = f32_to_bf16(x[(nb * TN + ti * MAC + t) * K + kb * TK + si * MAC + s]);
        }
}

void act_fp64(const float* gate, size_t n, bool gelu_tanh, double* act) {
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        const double g = static_cast<double>(gate[i]);
        // tanh-approximate GELU (HF's "gelu_pytorch_tanh"): sqrt(2/pi) = 0.7978845608028654
        act[i] = gelu_tanh ? 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
                           : (g / (1.0 + std::exp(-g)));
    }
}

void act_tile(const double* act, const float* up, size_t T, size_t K, uint16_t* out) {
    // tile_x's walk, reading [K, T] where tile_x reads [T, K]: a sub-tile's eight tokens are
    // contiguous here, one row of the GEMM output each
    constexpr size_t TK = 64, MAC = 8, TN = 32;
    if (K % TK || T % TN) throw std::runtime_error("open_qwen36: act_tile: K or T does not tile by (64, 32)");
    const size_t NB = T / TN;
#pragma omp parallel for
    for (long long kb = 0; kb < static_cast<long long>(K / TK); ++kb)
        for (size_t nb = 0; nb < NB; ++nb) {
            uint16_t* w = out + (kb * NB + nb) * TK * TN;
            for (size_t si = 0; si < TK / MAC; ++si)
                for (size_t ti = 0; ti < TN / MAC; ++ti)
                    for (size_t s = 0; s < MAC; ++s) {
                        const size_t i = (kb * TK + si * MAC + s) * T + nb * TN + ti * MAC;
                        for (size_t t = 0; t < MAC; ++t)
                            *w++ = f32_to_bf16(static_cast<float>(act[i + t] * static_cast<double>(up[i + t])));
                    }
        }
}

namespace {
// An A operand's blocks in the order they sit in memory -- tile by tile, a tile's 16-row groups by
// block column, then the group's rows -- so the writes run sequentially and no offset is divided out
// per block. fill(r0, col, h) puts columns [col, col + 8) of rows r0 .. r0 + 15 into h[16][8].
template <class Fill>
void encode_a_tiles(size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out, const Fill& fill) {
    const size_t nk = K / t.k, tkb = t.k / 8;
#pragma omp parallel for
    for (long long ti = 0; ti < static_cast<long long>(T / t.m * nk); ++ti) {
        const size_t rt = static_cast<size_t>(ti) / nk, kt = static_cast<size_t>(ti) % nk;
        uint8_t* w = out + static_cast<size_t>(ti) * t.m * tkb * BFP16_BLOCK_BYTES;
        alignas(32) float h[16 * 8];
        for (size_t g = 0; g < t.m / 16; ++g)
            for (size_t cb = 0; cb < tkb; ++cb) {
                fill(rt * t.m + g * 16, kt * t.k + cb * 8, h);
                for (size_t i = 0; i < 16; ++i, w += BFP16_BLOCK_BYTES) bfp16_encode_block(h + 8 * i, w);
            }
    }
}
}  // namespace

void bfp16_pack_a(const float* x, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out) {
    if (T % (t.m * t.rows) || K % t.k || t.m % 16) throw std::runtime_error("open_qwen36: bfp16_pack_a: T or K does not tile");
    encode_a_tiles(T, K, t, out, [&](size_t r0, size_t col, float* h) {
        for (size_t i = 0; i < 16; ++i) std::memcpy(h + 8 * i, x + (r0 + i) * K + col, 32);
    });
}

void bfp16_pack_a_split3(const float* x, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out) {
    if (T % (t.m * t.rows) || K % t.k || t.m % 16)
        throw std::runtime_error("open_qwen36: bfp16_pack_a_split3: T or K does not tile");
    encode_a_tiles(T, 3 * K, t, out, [&](size_t r0, size_t col, float* h) {
        const size_t part = col / K, c = col % K;
        for (size_t i = 0; i < 16; ++i) {
            const float* src = x + (r0 + i) * K + c;
            if (part != 1) {
                std::memcpy(h + 8 * i, src, 32);
                continue;
            }
            uint8_t b[BFP16_BLOCK_BYTES];
            float d[8];
            bfp16_encode_block(src, b);
            bfp16_decode_block(b, d);
            for (size_t j = 0; j < 8; ++j) h[8 * i + j] = src[j] - d[j];
        }
    });
}

void bfp16_untile_c(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t n_real, float* y) {
    const size_t rb = t.m * t.rows, blk = rb * t.n, J = N / (t.n * t.cols);
#pragma omp parallel for
    for (long long nn = 0; nn < static_cast<long long>(n_real); ++nn) {
        const size_t n = static_cast<size_t>(nn), ct = n / t.n, j = n % t.n;
        const float* base = c + (ct % t.cols) * (M * N / t.cols) + (ct / t.cols) * blk + j;
        float* o = y + n * M;
        for (size_t r = 0; r < M; ++r) o[r] = base[(r / rb) * J * blk + (r % rb) * t.n];
    }
}

void bfp16_rows_c(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t rows, size_t n_real, float* y) {
    if (rows > M || n_real > N) throw std::runtime_error("open_qwen36: bfp16_rows_c: more rows or columns than C has");
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(rows); ++rr) {
        const size_t r = static_cast<size_t>(rr);
        for (size_t n0 = 0; n0 < n_real; n0 += t.n)
            std::memcpy(y + r * n_real + n0, c + bfp16_c_offset(r, n0, M, N, t), std::min(t.n, n_real - n0) * 4);
    }
}

void bfp16_rows_parts(const float* c, size_t M, size_t N, const Bfp16Tiling& t, size_t rows, const TransposePart* parts,
                      size_t n_parts) {
    if (rows > M) throw std::runtime_error("open_qwen36: bfp16_rows_parts: more rows than C has");
    for (size_t i = 0; i < n_parts; ++i)
        if (parts[i].off % t.n || parts[i].width % t.n || parts[i].off + parts[i].width > N)
            throw std::runtime_error("open_qwen36: bfp16_rows_parts: a part is not whole c-tiles of C");
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(rows); ++rr) {
        const size_t r = static_cast<size_t>(rr);
        for (size_t i = 0; i < n_parts; ++i) {
            const TransposePart& pt = parts[i];
            for (size_t n0 = 0; n0 < pt.width; n0 += t.n)
                std::memcpy(pt.dst + r * pt.width + n0, c + bfp16_c_offset(r, pt.off + n0, M, N, t), t.n * 4);
        }
    }
}

void act_bfp16_a(const double* act, const float* up, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out) {
    if (T % (t.m * t.rows) || K % (t.n * t.cols) || t.n % 8 || t.m % 16)
        throw std::runtime_error("open_qwen36: act_bfp16_a: T or K does not tile");
    encode_a_tiles(T, K, t, out, [&](size_t r0, size_t col, float* h) {
        // 16 rows of one c-tile (r0 is a multiple of 16, inside one m * rows block): t.n floats apart
        const size_t o0 = bfp16_c_offset(r0, col, T, K, t);
        for (size_t i = 0; i < 16; ++i)
            for (size_t j = 0; j < 8; ++j) {
                const size_t o = o0 + i * t.n + j;
                h[8 * i + j] = static_cast<float>(act[o] * static_cast<double>(up[o]));
            }
    });
}

namespace {
// exp of eight floats, Cephes' expf: n = round(x / ln 2), r = x - n ln 2 in two parts, a degree-5
// polynomial, times 2^n. About an ulp over [-87, 88]; +inf above it, 0 below (no subnormals).
inline __m256 exp8(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.0f), lo = _mm256_set1_ps(-87.0f);
    const __m256 over = _mm256_cmp_ps(x, hi, _CMP_GT_OQ), under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    p = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    p = _mm256_blendv_ps(p, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return _mm256_andnot_ps(under, p);
}
}  // namespace

void gelu_bfp16_a(const float* gate, const float* up, size_t T, size_t K, const Bfp16Tiling& t, uint8_t* out) {
    if (T % (t.m * t.rows) || K % (t.n * t.cols) || t.n % 8 || t.m % 16)
        throw std::runtime_error("open_qwen36: gelu_bfp16_a: T or K does not tile");
    const __m256 c = _mm256_set1_ps(-2.0f * 0.7978845608028654f), c3 = _mm256_set1_ps(0.044715f);
    const __m256 one = _mm256_set1_ps(1.0f);
    encode_a_tiles(T, K, t, out, [&](size_t r0, size_t col, float* h) {
        const size_t o0 = bfp16_c_offset(r0, col, T, K, t);
        for (size_t i = 0; i < 16; ++i) {
            const size_t o = o0 + i * t.n;
            const __m256 g = _mm256_loadu_ps(gate + o);
            // -2z = -2 sqrt(2/pi) g (1 + 0.044715 g^2)
            const __m256 m2z = _mm256_mul_ps(_mm256_mul_ps(c, g), _mm256_fmadd_ps(c3, _mm256_mul_ps(g, g), one));
            const __m256 act = _mm256_div_ps(g, _mm256_add_ps(one, exp8(m2z)));
            _mm256_store_ps(h + 8 * i, _mm256_mul_ps(act, _mm256_loadu_ps(up + o)));
        }
    });
}

void sandwich_rows(const float* y, const double* x, size_t T, size_t hid, size_t groups, const float* w_post,
                   const float* w_next, double eps, double* res, float* next) {
    if (!groups || hid % groups) throw std::runtime_error("open_qwen36: sandwich_rows: groups does not divide the row");
    const size_t gw = hid / groups;
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(T); ++tt) {
        const size_t t = static_cast<size_t>(tt);
        const float* yr = y + t * hid;
        const double* xr = x + t * hid;
        double* rr = res + t * hid;
        for (size_t gi = 0; gi < groups; ++gi) {
            const size_t o = gi * gw;
            double ss = 0;
            for (size_t k = 0; k < gw; ++k) {
                const double v = static_cast<double>(yr[o + k]);
                ss += v * v;
            }
            const double rms = std::sqrt(ss / static_cast<double>(gw) + eps);
            for (size_t k = 0; k < gw; ++k) {
                const float n = static_cast<float>((static_cast<double>(yr[o + k]) / rms) * static_cast<double>(w_post[o + k]));
                rr[o + k] = xr[o + k] + static_cast<double>(n);
            }
        }
        if (!next) continue;
        float* nr = next + t * hid;
        for (size_t gi = 0; gi < groups; ++gi) {
            const size_t o = gi * gw;
            double ss = 0;
            for (size_t k = 0; k < gw; ++k) ss += rr[o + k] * rr[o + k];
            const double rms = std::sqrt(ss / static_cast<double>(gw) + eps);
            for (size_t k = 0; k < gw; ++k) nr[o + k] = static_cast<float>((rr[o + k] / rms) * static_cast<double>(w_next[o + k]));
        }
    }
}

void deltanet_block(const DeltaGeom& g, const float* qkv, const float* z, const float* xn, const float* convw,
                    const float* Wa, const float* Wb, const float* A, const float* dtb, const float* nw,
                    void* history, float* S, float* og, double* phase_ms, DeltaTape* tape) {
    auto* conv_state = static_cast<uint16_t*>(history);
    auto* conv_fp32 = static_cast<float*>(history);
    const auto tp0 = std::chrono::steady_clock::now();
    const size_t dim = g.head_dim, key_w = g.key_heads * dim, vw = g.value_heads * dim, nch = 2 * key_w + vw;
    if (!g.key_heads || !g.value_heads || g.value_heads % g.key_heads || g.t_real > g.T || g.s_rows < dim || g.lanes < g.value_heads ||
        (g.ab && (g.ab_lanes < g.value_heads || !g.ab_planes || g.ab_ld < 2 * g.ab_lanes * g.ab_planes)))
        throw std::runtime_error("open_qwen36: deltanet_block: inconsistent geometry");
    const size_t R = g.t_real;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    std::fill(og, og + g.T * vw, 0.f);

    // ---- phase 1, per token: the conv (state rows carried), q / k normalised, alpha / beta
    // The conv is a fixed taps-wide window (FP32 or BF16 according to conv_f32), not a recurrence, so
    // every token's work is independent: row r of token t's window is qkv row t - pre + r,
    // and the carried state stands in where that runs before the block.
    const size_t pre = g.taps - 1;
    if (tape) {
        tape->t_real = R;
        tape->conv_f32 = g.conv_f32;
        tape->conv_state0.clear();
        tape->conv_state0_f32.clear();
        if (g.conv_f32) tape->conv_state0_f32.assign(conv_fp32, conv_fp32 + pre * nch);
        else tape->conv_state0.assign(conv_state, conv_state + pre * nch);
        tape->S0.assign(S, S + g.value_heads * g.s_rows * dim);
        tape->key_head_tiled = g.key_head_tiled;
    }
    std::vector<float> carry(pre * nch);
    for (size_t r = 0; r < pre; ++r)
        for (size_t j = 0; j < nch; ++j) carry[r * nch + j] = g.conv_f32 ? conv_fp32[r * nch + j] : bf16_to_f32(conv_state[r * nch + j]);
    std::vector<float> Q(R * key_w), Kk(R * key_w), V(R * vw), decay(R * g.value_heads), beta(R * g.value_heads);
#pragma omp parallel
    {
        std::vector<float> c(nch), al(g.lanes), be(g.lanes);
#pragma omp for
        for (long long tt = 0; tt < static_cast<long long>(R); ++tt) {
            const size_t t = static_cast<size_t>(tt);
            // The taps as `taps` contiguous passes over the channels rather than a strided
            // inner loop of depth `taps` inside the channel loop. Each pass reads one whole
            // row of qkv and one of convw in order, and the "is this row carried state or
            // qkv" test sits outside the channel loop instead of inside it -- which is what
            // lets the vectoriser take the bf16 round trip and the multiply-add at all. The
            // accumulation order over r is unchanged and c starts at zero exactly as `acc`
            // did, so every bit of the result is the same.
            std::fill(c.begin(), c.end(), 0.f);
            for (size_t r = 0; r < g.taps; ++r) {
                const long long s = tt - static_cast<long long>(pre) + static_cast<long long>(r);
                const float* __restrict cw = convw + r * nch;
                if (s < 0) {
                    const float* __restrict v = carry.data() + (static_cast<size_t>(s) + pre) * nch;
                    for (size_t j = 0; j < nch; ++j) c[j] += cw[j] * v[j];
                } else {
                    // MSVC leaves the scalar bf16r loop unvectorized; mul then add keeps today's rounding
                    const float* __restrict v = qkv + static_cast<size_t>(s) * nch;
                    size_t j = 0;
                    for (; j + 8 <= nch; j += 8)
                        _mm256_storeu_ps(c.data() + j, _mm256_add_ps(_mm256_loadu_ps(c.data() + j),
                                                                     _mm256_mul_ps(_mm256_loadu_ps(cw + j), (g.conv_f32 ? _mm256_loadu_ps(v + j) : bf16r8(v + j)))));
                    for (; j < nch; ++j) c[j] += cw[j] * (g.conv_f32 ? v[j] : bf16r(v[j]));
                }
            }
            silu_rows(c.data(), nch);
            for (size_t hh = 0; hh < g.key_heads; ++hh)
                for (int which = 0; which < 2; ++which) {
                    const float* src = c.data() + which * key_w + hh * dim;
                    float* dst = (which ? Kk : Q).data() + t * key_w + hh * dim;
                    double ss = 0;
                    for (size_t j = 0; j < dim; ++j) ss += static_cast<double>(src[j]) * src[j];
                    const float r = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));   // dn_glue's L2 norm
                    for (size_t j = 0; j < dim; ++j) dst[j] = src[j] * r;
                }
            std::copy(c.begin() + 2 * key_w, c.end(), V.begin() + t * vw);
            // sixteen lanes held in registers across all of hid, each summed over i in the same order as before
            const float* x = xn + t * g.hid;
            const size_t lanes = g.ab ? 0 : g.lanes, hid = g.hid;
            if (g.ab) {
                const float* y = g.ab + t * g.ab_ld;
                for (size_t h = 0; h < g.value_heads; ++h) {
                    float a = 0.f, b = 0.f;
                    for (size_t p = 0; p < g.ab_planes; ++p) {
                        a += y[p * 2 * g.ab_lanes + h];
                        b += y[p * 2 * g.ab_lanes + g.ab_lanes + h];
                    }
                    al[h] = a;
                    be[h] = b;
                }
            }
            size_t h0 = 0;
            for (; h0 + 16 <= lanes; h0 += 16) {
                __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
                for (size_t i = 0; i < hid; ++i) {
                    const __m256 xb = _mm256_set1_ps(x[i]);
                    const float* wa = Wa + i * lanes + h0;
                    const float* wb = Wb + i * lanes + h0;
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(xb, _mm256_loadu_ps(wa)));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(xb, _mm256_loadu_ps(wa + 8)));
                    b0 = _mm256_add_ps(b0, _mm256_mul_ps(xb, _mm256_loadu_ps(wb)));
                    b1 = _mm256_add_ps(b1, _mm256_mul_ps(xb, _mm256_loadu_ps(wb + 8)));
                }
                _mm256_storeu_ps(al.data() + h0, a0);
                _mm256_storeu_ps(al.data() + h0 + 8, a1);
                _mm256_storeu_ps(be.data() + h0, b0);
                _mm256_storeu_ps(be.data() + h0 + 8, b1);
            }
            for (; h0 < lanes; ++h0) {
                float a = 0.f, b = 0.f;
                for (size_t i = 0; i < hid; ++i) {
                    a += x[i] * Wa[i * lanes + h0];
                    b += x[i] * Wb[i * lanes + h0];
                }
                al[h0] = a;
                be[h0] = b;
            }
            for (size_t h = 0; h < g.value_heads; ++h) {
                decay[t * g.value_heads + h] = std::exp(A[h] * softplus(al[h] + dtb[h]));
                beta[t * g.value_heads + h] = sigmoid(be[h]);
            }
        }
    }
    if (tape) {   // phase 1's per-token outputs are all a rollback needs to replay phase 2
        tape->key = Kk;
        tape->val = V;
        tape->decay = decay;
        tape->beta = beta;
    }
    conv_state_tail(pre, nch, qkv, R, history, g.conv_f32);

    // ---- phase 2, per head over every token: the gated delta rule on S (in place), the gated norm
    const auto tp1 = std::chrono::steady_clock::now();
#pragma omp parallel for
    for (long long h = 0; h < static_cast<long long>(g.value_heads); ++h) {
        std::vector<float> tv(dim), delta(dim), o(dim), on(dim);
        float* Sh = S + h * g.s_rows * dim;
        const size_t kh = g.key_head_tiled ? h % g.key_heads : h / (g.value_heads / g.key_heads);
        if (dn_chunk_probe() && !tape && R > 0) {
            delta_head_chunked(dim, R, dn_chunk_probe(), Sh, Kk.data() + kh * dim, key_w, Q.data() + kh * dim, key_w,
                               V.data() + h * dim, vw, decay.data() + h, beta.data() + h, g.value_heads,
                               [&](size_t t, float* ot) {
                                   for (size_t j = 0; j < dim; ++j) ot[j] *= inv_sqrt;
                                   rms_vec(ot, dim, nw, g.eps, on.data());
                                   float* out = og + t * vw + h * dim;
                                   const float* zz = z + t * vw + h * dim;
                                   for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu(zz[j]);
                               });
            continue;
        }
        if (have_avx512f() && dim % 16 == 0 && R > 0) {
            std::vector<float> tvn(dim);
            delta_head_avx512(dim, R, Sh, Kk.data() + kh * dim, key_w, Q.data() + kh * dim, key_w, V.data() + h * dim, vw,
                              decay.data() + h, beta.data() + h, g.value_heads, tv.data(), tvn.data(), delta.data(),
                              o.data(), [&](size_t t, float* ot) {
                                  for (size_t j = 0; j < dim; ++j) ot[j] *= inv_sqrt;
                                  rms_vec(ot, dim, nw, g.eps, on.data());
                                  float* out = og + t * vw + h * dim;
                                  const float* zz = z + t * vw + h * dim;
                                  for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu(zz[j]);
                              });
            continue;
        }
        for (size_t t = 0; t < R; ++t) {
            delta_token(dim, Sh, Kk.data() + t * key_w + kh * dim, Q.data() + t * key_w + kh * dim,
                        V.data() + t * vw + h * dim, decay[t * g.value_heads + h], beta[t * g.value_heads + h],
                        tv.data(), delta.data(), o.data());
            for (size_t j = 0; j < dim; ++j) o[j] *= inv_sqrt;
            rms_vec(o.data(), dim, nw, g.eps, on.data());
            float* out = og + t * vw + h * dim;
            const float* zz = z + t * vw + h * dim;
            for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu(zz[j]);
        }
    }
    if (phase_ms) {
        using ms = std::chrono::duration<double, std::milli>;
        const auto tp2 = std::chrono::steady_clock::now();
        phase_ms[0] += ms(tp1 - tp0).count();
        phase_ms[1] += ms(tp2 - tp1).count();
    }
}

void deltanet_rollback(const DeltaGeom& g, const DeltaTape& tape, size_t k, const float* qkv,
                       void* history, float* S) {
    const size_t dim = g.head_dim, key_w = g.key_heads * dim, vw = g.value_heads * dim, nch = 2 * key_w + vw;
    const size_t pre = g.taps - 1;
    if (!g.key_heads || !g.value_heads || g.value_heads % g.key_heads || g.s_rows < dim || g.t_real != tape.t_real ||
        g.key_head_tiled != tape.key_head_tiled ||
        k > tape.t_real || g.conv_f32 != tape.conv_f32 ||
        (g.conv_f32 ? (tape.conv_state0_f32.size() != pre * nch || !tape.conv_state0.empty())
                    : (tape.conv_state0.size() != pre * nch || !tape.conv_state0_f32.empty())) ||
        tape.S0.size() != g.value_heads * g.s_rows * dim || tape.key.size() != tape.t_real * key_w ||
        tape.val.size() != tape.t_real * vw || tape.decay.size() != tape.t_real * g.value_heads ||
        tape.beta.size() != tape.t_real * g.value_heads)
        throw std::runtime_error("open_qwen36: deltanet_rollback: the tape does not match the geometry");

    if (g.conv_f32)
        std::copy(tape.conv_state0_f32.begin(), tape.conv_state0_f32.end(), static_cast<float*>(history));
    else
        std::copy(tape.conv_state0.begin(), tape.conv_state0.end(), static_cast<uint16_t*>(history));
    conv_state_tail(pre, nch, qkv, k, history, g.conv_f32);
    std::copy(tape.S0.begin(), tape.S0.end(), S);
#pragma omp parallel for
    for (long long hh = 0; hh < static_cast<long long>(g.value_heads); ++hh) {
        const size_t h = static_cast<size_t>(hh);
        const size_t kh = g.key_head_tiled ? h % g.key_heads : h / (g.value_heads / g.key_heads);
        std::vector<float> tv(dim), delta(dim);
        float* Sh = S + h * g.s_rows * dim;
        for (size_t t = 0; t < k; ++t)
            delta_token(dim, Sh, tape.key.data() + t * key_w + kh * dim, nullptr,
                        tape.val.data() + t * vw + h * dim, tape.decay[t * g.value_heads + h],
                        tape.beta[t * g.value_heads + h], tv.data(), delta.data(), nullptr);
    }
}

static float dot_f32(const float* a, const float* b, size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), a1);
    }
    for (; j + 8 <= n; j += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), a0);
    a0 = _mm256_add_ps(a0, a1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// s[r] = (q . K[r]) * scale for r in [0, n), four keys to a pass so the horizontal sums amortise; returns the max
float scores_f32(const float* K, size_t stride, const float* q, size_t hd, size_t n, float scale, float* s) {
    float mx = -1e30f;
    size_t r = 0;
    for (; r + 4 <= n; r += 4) {
        const float* k0 = K + r * stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t j = 0; j < hd; j += 8) {
            const __m256 qj = _mm256_loadu_ps(q + j);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + j), qj, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + stride + j), qj, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + 2 * stride + j), qj, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + 3 * stride + j), qj, a3);
        }
        const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        const __m128 d = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        const __m128 v = _mm_mul_ps(d, _mm_set1_ps(scale));
        _mm_storeu_ps(s + r, v);
        for (size_t i = 0; i < 4; ++i) mx = std::max(mx, s[r + i]);
    }
    for (; r < n; ++r) {
        s[r] = dot_f32(K + r * stride, q, hd) * scale;
        mx = std::max(mx, s[r]);
    }
    return mx;
}

// s[i] = exp(s[i] - mx) in place, Cephes' single-precision polynomial (rel. error ~1e-7); returns the sum in fp64
double exp_sum_f32(float* s, size_t n, float mx) {
    const __m256 vmx = _mm256_set1_ps(mx), log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f), c2 = _mm256_set1_ps(-2.12194440e-4f), lo = _mm256_set1_ps(-87.3f);
    const __m256 p0 = _mm256_set1_ps(1.9875691500E-4f), p1 = _mm256_set1_ps(1.3981999507E-3f),
                 p2 = _mm256_set1_ps(8.3334519073E-3f), p3 = _mm256_set1_ps(4.1665795894E-2f),
                 p4 = _mm256_set1_ps(1.6666665459E-1f), p5 = _mm256_set1_ps(5.0000001201E-1f), one = _mm256_set1_ps(1.f);
    double total = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(s + i), vmx), lo);
        const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        x = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(fx, c1)), _mm256_mul_ps(fx, c2));
        __m256 y = _mm256_fmadd_ps(p0, x, p1);
        y = _mm256_fmadd_ps(y, x, p2);
        y = _mm256_fmadd_ps(y, x, p3);
        y = _mm256_fmadd_ps(y, x, p4);
        y = _mm256_fmadd_ps(y, x, p5);
        y = _mm256_fmadd_ps(_mm256_mul_ps(y, x), x, _mm256_add_ps(x, one));
        const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
        y = _mm256_mul_ps(y, _mm256_castsi256_ps(e));
        _mm256_storeu_ps(s + i, y);
        alignas(32) float t[8];
        _mm256_store_ps(t, y);
        for (int k = 0; k < 8; ++k) total += t[k];
    }
    for (; i < n; ++i) {
        s[i] = std::exp(s[i] - mx);
        total += s[i];
    }
    return total;
}

void axpy_f32(float* out, float a, const float* v, size_t n) {
    const __m256 va = _mm256_set1_ps(a);
    for (size_t j = 0; j < n; j += 8)
        _mm256_storeu_ps(out + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(v + j), _mm256_loadu_ps(out + j)));
}

int argmax_bf16_row(const float* p, size_t n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000), one = _mm256_set1_epi32(1), bias = _mm256_set1_epi32(0x7fff);
    const __m256i hi_mask = _mm256_set1_epi32(static_cast<int>(0xffff0000u));
    __m256 lv = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256i li = _mm256_set1_epi32(-1), idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i eight = _mm256_set1_epi32(8);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        const __m256i r = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(u, bias), _mm256_and_si256(_mm256_srli_epi32(u, 16), one)), hi_mask);
        const __m256i sub = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), _mm256_setzero_si256());
        const __m256 x = _mm256_castsi256_ps(_mm256_andnot_si256(sub, r));
        const __m256 gt = _mm256_cmp_ps(x, lv, _CMP_GT_OQ);
        lv = _mm256_blendv_ps(lv, x, gt);
        li = _mm256_blendv_epi8(li, idx, _mm256_castps_si256(gt));
        idx = _mm256_add_epi32(idx, eight);
    }
    alignas(32) float fv[8];
    alignas(32) int fi[8];
    _mm256_store_ps(fv, lv);
    _mm256_store_si256(reinterpret_cast<__m256i*>(fi), li);
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < 8; ++j)
        if (fi[j] >= 0 && (fv[j] > bv || (fv[j] == bv && fi[j] < best))) { bv = fv[j]; best = fi[j]; }
    for (; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, 4);
        float x = 0.0f;
        if (u & 0x7f800000u) { u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; std::memcpy(&x, &u, 4); }
        if (x > bv) { bv = x; best = static_cast<int>(i); }
    }
    return best;
}

void attention_block(const AttnGeom& g, const float* q, const float* k, const float* v, const float* gate,
                     const float* qn, const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems,
                     float* og) {
    const size_t qw = g.nh * g.hd, kvw = g.kvh * g.hd, half = g.rot / 2, rows = g.pos0 + g.t_real;
    if (g.nh % g.kvh || g.t_real > g.T || g.rot > g.hd || kv_row_elems < (g.kv_pair ? 4 : 2) * kvw)
        throw std::runtime_error("open_qwen36: attention_block: inconsistent geometry");
    if (g.mpos) throw std::runtime_error("open_qwen36: attention_block (host route) has no M-RoPE positions");
    const size_t v_off = (g.kv_pair ? 2 : 1) * kvw;
    const size_t grp = g.nh / g.kvh, R = g.t_real;
    const float scale = 1.0f / std::sqrt(static_cast<float>(g.hd));
    std::fill(og, og + g.T * qw, 0.f);

    // ---- phase 1: the cache window as floats (old rows from the cache, the block's rows
    // normed, roped, written to the cache in bf16), the block's queries normed and roped
    std::vector<float> K(rows * kvw), V(rows * kvw), Q(R * qw);
    for (size_t r = 0; r < g.pos0; ++r)
        for (size_t j = 0; j < kvw; ++j) {
            K[r * kvw + j] = bf16_to_f32(kv[r * kv_row_elems + j]);
            V[r * kvw + j] = bf16_to_f32(kv[r * kv_row_elems + v_off + j]);
            if (g.kv_pair) {
                K[r * kvw + j] += bf16_to_f32(kv[r * kv_row_elems + kvw + j]);
                V[r * kvw + j] += bf16_to_f32(kv[r * kv_row_elems + v_off + kvw + j]);
            }
        }
    for (size_t t = 0; t < R; ++t) {
        const size_t p = g.pos0 + t;
        for (size_t h = 0; h < g.nh; ++h) {
            float* dst = Q.data() + t * qw + h * g.hd;
            rms_vec(q + t * qw + h * g.hd, g.hd, qn, g.eps, dst);
            rope(dst, half, inv_freq, static_cast<double>(p), g.rope_il);
        }
        std::vector<float> kh(kvw);
        for (size_t h = 0; h < g.kvh; ++h) {
            rms_vec(k + t * kvw + h * g.hd, g.hd, kn, g.eps, kh.data() + h * g.hd);
            rope(kh.data() + h * g.hd, half, inv_freq, static_cast<double>(p), g.rope_il);
        }
        for (size_t j = 0; j < kvw; ++j) {
            const uint16_t kb = f32_to_bf16(kh[j]), vb = f32_to_bf16(v[t * kvw + j]);
            kv[p * kv_row_elems + j] = kb;
            kv[p * kv_row_elems + v_off + j] = vb;
            K[p * kvw + j] = bf16_to_f32(kb);
            V[p * kvw + j] = bf16_to_f32(vb);
            if (g.kv_pair) {
                const uint16_t kl = f32_to_bf16(kh[j] - K[p * kvw + j]);
                const uint16_t vl = f32_to_bf16(v[t * kvw + j] - V[p * kvw + j]);
                kv[p * kv_row_elems + kvw + j] = kl;
                kv[p * kv_row_elems + v_off + kvw + j] = vl;
                K[p * kvw + j] += bf16_to_f32(kl);
                V[p * kvw + j] += bf16_to_f32(vl);
            }
        }
    }

    // ---- phase 2: every (head, token) pair attends over the causal window
    const long long pairs = static_cast<long long>(g.nh * R);
#pragma omp parallel for schedule(dynamic, 8)
    for (long long pr = 0; pr < pairs; ++pr) {
        const size_t h = static_cast<size_t>(pr) / R, t = static_cast<size_t>(pr) % R, p = g.pos0 + t;
        const float* qv = Q.data() + t * qw + h * g.hd;
        const size_t kh_off = (h / grp) * g.hd;
        std::vector<float> s(p + 1);
        float mx = -1e30f;
        for (size_t r = 0; r <= p; ++r) {
            const float* kr = K.data() + r * kvw + kh_off;
            float acc = 0;
            for (size_t j = 0; j < g.hd; ++j) acc += kr[j] * qv[j];
            s[r] = acc * scale;
            mx = std::max(mx, s[r]);
        }
        double denom = 0;
        for (size_t r = 0; r <= p; ++r) {
            s[r] = std::exp(s[r] - mx);
            denom += s[r];
        }
        const float inv = static_cast<float>(1.0 / denom);
        std::vector<float> o(g.hd, 0.f);
        for (size_t r = 0; r <= p; ++r) {
            const float* vr = V.data() + r * kvw + kh_off;
            const float a = s[r] * inv;
            for (size_t j = 0; j < g.hd; ++j) o[j] += a * vr[j];
        }
        float* out = og + t * qw + h * g.hd;
        const float* gt = gate + t * qw + h * g.hd;
        for (size_t j = 0; j < g.hd; ++j) out[j] = o[j] * sigmoid(gt[j]);
    }
}

namespace {

// pairs (i, i + hd/2) for i < rot/2: Gemma 4's rotation, whole-head on sliding layers and the first quarter on global ones
void rope_pairs(float* x, size_t hd, size_t rot, const double* inv_freq, double pos) {
    const size_t half = hd / 2;
    for (size_t i = 0; i < rot / 2; ++i) {
        const double a = pos * inv_freq[i];
        const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
        const float x1 = x[i], x2 = x[half + i];
        x[i] = x1 * c - x2 * s;
        x[half + i] = x2 * c + x1 * s;
    }
}

void rms_plain(const float* x, size_t d, double eps, float* out) {
    double ss = 0;
    for (size_t j = 0; j < d; ++j) ss += static_cast<double>(x[j]) * x[j];
    const float r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
    for (size_t j = 0; j < d; ++j) out[j] = x[j] * r;
}

inline float dot_avx(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    float out = _mm_cvtss_f32(r);
    for (; j < n; ++j) out += a[j] * b[j];
    return out;
}

inline void axpy_avx(float* acc, float w, const float* x, size_t n) {
    const __m256 vw = _mm256_set1_ps(w);
    size_t j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(acc + j, _mm256_fmadd_ps(vw, _mm256_loadu_ps(x + j), _mm256_loadu_ps(acc + j)));
    for (; j < n; ++j) acc[j] += w * x[j];
}

}  // namespace

void gemma4_attention_prep(const G4AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                           const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, uint16_t* dq) {
    const size_t qw = g.nh * g.hd, kvw = g.kvh * g.hd, R = g.t_real;
    if (g.kvh == 0 || g.nh % g.kvh || g.t_real > g.T || g.rot > g.hd || g.hd % 8 || kv_row_elems < 2 * kvw)
        throw std::runtime_error("open_qwen36: gemma4_attention_prep: inconsistent geometry");
    std::fill(dq, dq + g.T * qw, uint16_t(0));
#pragma omp parallel
    {
        std::vector<float> kh(kvw), vh(kvw), qh(g.hd);
#pragma omp for
        for (long long tt = 0; tt < static_cast<long long>(R); ++tt) {
            const size_t t = static_cast<size_t>(tt), p = g.pos0 + t;
            if (k) {
                for (size_t h = 0; h < g.kvh; ++h) {
                    rms_vec(k + t * kvw + h * g.hd, g.hd, kn, g.eps, kh.data() + h * g.hd);
                    rope_pairs(kh.data() + h * g.hd, g.hd, g.rot, inv_freq, static_cast<double>(p));
                    rms_plain(v + t * kvw + h * g.hd, g.hd, g.eps, vh.data() + h * g.hd);
                }
                for (size_t j = 0; j < kvw; ++j) {
                    kv[p * kv_row_elems + j] = f32_to_bf16(kh[j]);
                    kv[p * kv_row_elems + kvw + j] = f32_to_bf16(vh[j]);
                }
            }
            for (size_t h = 0; h < g.nh; ++h) {
                rms_vec(q + t * qw + h * g.hd, g.hd, qn, g.eps, qh.data());
                rope_pairs(qh.data(), g.hd, g.rot, inv_freq, static_cast<double>(p));
                for (size_t j = 0; j < g.hd; ++j) dq[t * qw + h * g.hd + j] = f32_to_bf16(qh[j]);
            }
        }
    }
}

void gemma4_attention(const G4AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                      const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, float* og) {
    const size_t qw = g.nh * g.hd, kvw = g.kvh * g.hd, R = g.t_real;
    if (g.kvh == 0 || g.nh % g.kvh || g.t_real > g.T || g.rot > g.hd || g.hd % 8 || kv_row_elems < 2 * kvw)
        throw std::runtime_error("open_qwen36: gemma4_attention: inconsistent geometry");
    const size_t grp = g.nh / g.kvh;
    std::fill(og, og + g.T * qw, 0.f);
    if (R == 0) return;

    if (k) {
#pragma omp parallel
        {
            std::vector<float> kh(kvw), vh(kvw);
#pragma omp for
            for (long long tt = 0; tt < static_cast<long long>(R); ++tt) {
                const size_t t = static_cast<size_t>(tt), p = g.pos0 + t;
                for (size_t h = 0; h < g.kvh; ++h) {
                    rms_vec(k + t * kvw + h * g.hd, g.hd, kn, g.eps, kh.data() + h * g.hd);
                    rope_pairs(kh.data() + h * g.hd, g.hd, g.rot, inv_freq, static_cast<double>(p));
                    rms_plain(v + t * kvw + h * g.hd, g.hd, g.eps, vh.data() + h * g.hd);
                }
                for (size_t j = 0; j < kvw; ++j) {
                    kv[p * kv_row_elems + j] = f32_to_bf16(kh[j]);
                    kv[p * kv_row_elems + kvw + j] = f32_to_bf16(vh[j]);
                }
                if (g.kv_bfp) {
                    int8_t m[1024];
                    for (size_t h = 0; h < 2 * g.kvh; ++h) kvbfp::round_row(kv + p * kv_row_elems + h * g.hd, g.hd, m);
                }
            }
        }
    }

    std::vector<float> Q(R * qw);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(R * g.nh); ++i) {
        const size_t t = static_cast<size_t>(i) / g.nh, h = static_cast<size_t>(i) % g.nh;
        float* dst = Q.data() + t * qw + h * g.hd;
        rms_vec(q + t * qw + h * g.hd, g.hd, qn, g.eps, dst);
        rope_pairs(dst, g.hd, g.rot, inv_freq, static_cast<double>(g.pos0 + t));
    }

    const size_t end = g.pos0 + R;
    const size_t lo = g.window && g.pos0 + 1 > g.window ? g.pos0 + 1 - g.window : 0;   // the oldest row any query needs
    const size_t nrows = end - lo;
    std::vector<float> Kf(g.kvh * nrows * g.hd), Vf(g.kvh * nrows * g.hd);
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(nrows); ++rr) {
        const size_t r = lo + static_cast<size_t>(rr);
        for (size_t h = 0; h < g.kvh; ++h) {
            float* kd = Kf.data() + (h * nrows + static_cast<size_t>(rr)) * g.hd;
            float* vd = Vf.data() + (h * nrows + static_cast<size_t>(rr)) * g.hd;
            const uint16_t* ks = kv + r * kv_row_elems + h * g.hd;
            const uint16_t* vs = ks + kvw;
            for (size_t j = 0; j < g.hd; ++j) {
                kd[j] = bf16_to_f32(ks[j]);
                vd[j] = bf16_to_f32(vs[j]);
            }
        }
    }

#pragma omp parallel
    {
        std::vector<float> s, acc(grp * g.hd);
#pragma omp for schedule(dynamic, 2)
        for (long long task = 0; task < static_cast<long long>(g.kvh * R); ++task) {
            const size_t h0 = static_cast<size_t>(task) / R, t = static_cast<size_t>(task) % R, p = g.pos0 + t;
            const size_t first = g.window && p + 1 > g.window ? p + 1 - g.window : 0, n = p + 1 - first;
            s.resize(grp * n);
            const float* Kh = Kf.data() + (h0 * nrows + (first - lo)) * g.hd;
            const float* Vh = Vf.data() + (h0 * nrows + (first - lo)) * g.hd;
            const float* qh = Q.data() + t * qw + h0 * grp * g.hd;
            for (size_t r = 0; r < n; ++r)
                for (size_t a = 0; a < grp; ++a) s[a * n + r] = dot_avx(qh + a * g.hd, Kh + r * g.hd, g.hd);
            std::fill(acc.begin(), acc.end(), 0.f);
            for (size_t a = 0; a < grp; ++a) {
                float* sa = s.data() + a * n;
                float mx = sa[0];
                for (size_t r = 1; r < n; ++r) mx = std::max(mx, sa[r]);
                double denom = 0;
                for (size_t r = 0; r < n; ++r) {
                    sa[r] = std::exp(sa[r] - mx);
                    denom += sa[r];
                }
                const float inv = static_cast<float>(1.0 / denom);
                for (size_t r = 0; r < n; ++r) axpy_avx(acc.data() + a * g.hd, sa[r] * inv, Vh + r * g.hd, g.hd);
            }
            std::copy(acc.begin(), acc.end(), og + t * qw + h0 * grp * g.hd);
        }
    }
}

void matmul_nt(const float* W, size_t N, size_t K, const float* X, size_t T, float* Y) {
    if (K % 8) throw std::runtime_error("open_qwen36: matmul_nt: K is not a multiple of 8");
#pragma omp parallel for schedule(static)
    for (long long n = 0; n < static_cast<long long>(N); ++n)
        for (size_t t = 0; t < T; ++t) Y[t * N + static_cast<size_t>(n)] = dot_avx(W + static_cast<size_t>(n) * K, X + t * K, K);
}

void attention_prep(const AttnGeom& g, const float* q, const float* k, const float* v, const float* qn,
                    const float* kn, const double* inv_freq, uint16_t* kv, size_t kv_row_elems, float* Q) {
    if (g.kv_pair)
        throw std::runtime_error("open_qwen36: paired-KV block attention requires the host route");
    const size_t qw = g.nh * g.hd, kvw = g.kvh * g.hd, half = g.rot / 2, R = g.t_real;
    const size_t dist = g.pair ? g.pair : half;
    if (g.nh % g.kvh || g.t_real > g.T || g.rot > g.hd || kv_row_elems < 2 * kvw || dist < half || dist + half > g.hd)
        throw std::runtime_error("open_qwen36: attention_prep: inconsistent geometry");
    if (g.mpos && g.rope_il)
        throw std::runtime_error("open_qwen36: attention_prep: M-RoPE positions with interleaved rope pairs");
    const float scale = g.scale > 0 ? static_cast<float>(g.scale) : 1.0f / std::sqrt(static_cast<float>(g.hd));
    std::fill(Q, Q + g.T * qw, 0.f);
#pragma omp parallel
    {
    std::vector<float> kh(kvw), cs(2 * half);  // once a thread, not once a token
#pragma omp for
    for (long long tt = 0; tt < static_cast<long long>(R); ++tt) {
        const size_t t = static_cast<size_t>(tt), p = g.pos0 + t;
        if (g.mpos) mrope_angles(half, inv_freq, g.mpos + 3 * t, g.msec, g.mrope_il, cs.data(), cs.data() + half);
        else rope_angles(half, inv_freq, static_cast<double>(p), cs.data(), cs.data() + half);
        for (size_t h = 0; h < g.nh; ++h) {
            float* dst = Q + t * qw + h * g.hd;
            const float* src = q + t * qw + h * g.hd;
            if (qn) rms_vec(src, g.hd, qn, g.eps, dst);
            else std::copy(src, src + g.hd, dst);
            if (g.rope_il) rope(dst, half, inv_freq, static_cast<double>(p), true);
            else rope_pairs_cs(dst, half, dist, cs.data(), cs.data() + half);
            if (scale != 1.0f)
                for (size_t j = 0; j < g.hd; ++j) dst[j] *= scale;
        }
        for (size_t h = 0; h < g.kvh; ++h) {
            const float* src = k + t * kvw + h * g.hd;
            if (kn) rms_vec(src, g.hd, kn, g.eps, kh.data() + h * g.hd);
            else std::copy(src, src + g.hd, kh.data() + h * g.hd);
            float* dst = kh.data() + h * g.hd;
            if (g.rope_il) rope(dst, half, inv_freq, static_cast<double>(p), true);
            else rope_pairs_cs(dst, half, dist, cs.data(), cs.data() + half);
        }
        for (size_t j = 0; j < kvw; ++j) kv[p * kv_row_elems + j] = f32_to_bf16(kh[j]);
        for (size_t h = 0; h < g.kvh; ++h) {
            const float* src = v + t * kvw + h * g.hd;
            uint16_t* dst = kv + p * kv_row_elems + kvw + h * g.hd;
            float r = 1.f;
            if (g.vnorm) {                       // x / sqrt(mean(x^2) + eps), no weight
                double ss = 0;
                for (size_t j = 0; j < g.hd; ++j) ss += static_cast<double>(src[j]) * src[j];
                r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(g.hd) + g.eps));
            }
            for (size_t j = 0; j < g.hd; ++j) dst[j] = f32_to_bf16(g.vnorm ? src[j] * r : src[j]);
        }
    }
    }
}

void tile_rows_as_bt(const uint16_t* rows, size_t stride, size_t n_real, size_t n, size_t k, uint16_t* out) {
    constexpr size_t TK = 64, MAC = 8, TN = 32;
    if (k % TK || n % TN) throw std::runtime_error("open_qwen36: tile_rows_as_bt: k or n does not tile by (64, 32)");
    const size_t NB = n / TN;
    // over every tile, not every k block: a head of 256 is four k blocks, four threads' work
#pragma omp parallel for
    for (long long ib = 0; ib < static_cast<long long>(k / TK * NB); ++ib) {
        const size_t kb = static_cast<size_t>(ib) / NB, nb = static_cast<size_t>(ib) % NB;
        uint16_t* w = out + (kb * NB + nb) * TK * TN;
        for (size_t si = 0; si < TK / MAC; ++si)
            for (size_t ti = 0; ti < TN / MAC; ++ti)
                for (size_t s = 0; s < MAC; ++s)
                    for (size_t t = 0; t < MAC; ++t) {
                        const size_t r = nb * TN + ti * MAC + t;
                        *w++ = r < n_real ? rows[r * stride + kb * TK + si * MAC + s] : 0;
                    }
    }
}

void tile_rows_as_b(const uint16_t* rows, size_t stride, size_t k_real, size_t k, size_t n, uint16_t* out) {
    constexpr size_t TK = 64, MAC = 8, TN = 32;
    if (k % TK || n % TN) throw std::runtime_error("open_qwen36: tile_rows_as_b: k or n does not tile by (64, 32)");
    const size_t NB = n / TN;
#pragma omp parallel for
    for (long long ib = 0; ib < static_cast<long long>(k / TK * NB); ++ib) {
        const size_t kb = static_cast<size_t>(ib) / NB, nb = static_cast<size_t>(ib) % NB;
        uint16_t* w = out + (kb * NB + nb) * TK * TN;
        for (size_t si = 0; si < TK / MAC; ++si)
            for (size_t ti = 0; ti < TN / MAC; ++ti)
                for (size_t s = 0; s < MAC; ++s) {
                    const size_t r = kb * TK + si * MAC + s;
                    for (size_t t = 0; t < MAC; ++t)
                        *w++ = r < k_real ? rows[r * stride + nb * TN + ti * MAC + t] : 0;
                }
    }
}

namespace {
// softmax_chunk's rows with the score of (row r, column j) read through `score`
template <class Score>
void softmax_rows(size_t M, size_t L, size_t hd, size_t c0, const Score& score, const size_t* pos, float* m, float* l,
                  float* acc, uint16_t* p, size_t window) {
#pragma omp parallel for
    for (long long rr = 0; rr < static_cast<long long>(M); ++rr) {
        const size_t r = static_cast<size_t>(rr);
        uint16_t* pr = p + r * L;
        const size_t valid = pos[r] >= c0 ? std::min(L, pos[r] - c0 + 1) : 0;
        // under a sliding window the row reads (pos - window, pos]: columns before j0 are masked too
        const size_t lo = window && pos[r] + 1 > window ? pos[r] + 1 - window : 0;
        const size_t j0 = lo > c0 ? std::min(lo - c0, valid) : 0;
        if (valid == j0) {                      // the whole chunk is outside this row's window
            std::fill(pr, pr + L, uint16_t{0});
            continue;
        }
        float mc = -std::numeric_limits<float>::infinity();
        for (size_t j = j0; j < valid; ++j) mc = std::max(mc, score(r, j));
        const float m_new = std::max(m[r], mc);
        if (m[r] != m_new && l[r] != 0.f) {    // an earlier chunk's max is beaten: rescale what it accumulated
            const float a = std::exp(m[r] - m_new);
            l[r] *= a;
            float* ar = acc + r * hd;
            for (size_t j = 0; j < hd; ++j) ar[j] *= a;
        }
        double sum = 0;
        std::fill(pr, pr + j0, uint16_t{0});
        for (size_t j = j0; j < valid; ++j) {
            const uint16_t b = f32_to_bf16(std::exp(score(r, j) - m_new));
            pr[j] = b;
            sum += bf16_to_f32(b);
        }
        std::fill(pr + valid, pr + L, uint16_t{0});
        l[r] += static_cast<float>(sum);
        m[r] = m_new;
    }
}
}  // namespace

void softmax_chunk(size_t M, size_t L, size_t hd, size_t c0, const float* s, const size_t* pos, float* m, float* l,
                   float* acc, uint16_t* p, size_t window) {
    softmax_rows(M, L, hd, c0, [s, L](size_t r, size_t j) { return s[r * L + j]; }, pos, m, l, acc, p, window);
}

void softmax_chunk_sum(size_t M, size_t L, size_t hd, size_t c0, const float* hi, const float* lo, const size_t* pos,
                       float* m, float* l, float* acc, uint16_t* p, size_t window) {
    softmax_rows(M, L, hd, c0, [hi, lo, L](size_t r, size_t j) { return hi[r * L + j] + lo[r * L + j]; }, pos, m, l, acc, p,
                 window);
}

void router_block(size_t T, size_t hid, size_t E, size_t topk, const float* xm, const float* Wr, float* probs,
                  int32_t* idx, float* w) {
    if (topk > E) throw std::runtime_error("open_qwen36: router_block: topk past the expert count");
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        std::vector<float> lg(E, 0.f);
        std::vector<char> taken(E, 0);
        const float* x = xm + t * hid;
        for (size_t i = 0; i < hid; ++i) {
            const float xi = x[i];
            const float* wr = Wr + i * E;
            for (size_t e = 0; e < E; ++e) lg[e] += xi * wr[e];
        }
        float mx = -1e30f;
        for (size_t e = 0; e < E; ++e) mx = std::max(mx, lg[e]);
        double denom = 0;
        for (size_t e = 0; e < E; ++e) {
            lg[e] = std::exp(lg[e] - mx);
            denom += lg[e];
        }
        const float inv = static_cast<float>(1.0 / denom);
        for (size_t e = 0; e < E; ++e) {
            lg[e] *= inv;
            probs[t * E + e] = lg[e];
        }
        double wsum = 0;
        for (size_t s = 0; s < topk; ++s) {
            size_t best = E;
            for (size_t e = 0; e < E; ++e)
                if (!taken[e] && (best == E || lg[e] > lg[best])) best = e;
            taken[best] = 1;
            idx[t * topk + s] = static_cast<int32_t>(best);
            w[t * topk + s] = lg[best];
            wsum += lg[best];
        }
        for (size_t s = 0; s < topk; ++s) w[t * topk + s] = static_cast<float>(w[t * topk + s] / wsum);
    }
}

size_t block_prefill_tokens(size_t pos, size_t n, size_t gt, size_t max_ctx, bool pads_cache) {
    const size_t tail = n % gt;
    if (pads_cache && tail && pos + (n - tail) + gt > max_ctx) return n - tail;
    return n;
}

Q8Rows q8_rows(const float* w, size_t rows, size_t cols) {
    if (cols % 32) throw std::runtime_error("q8_rows: cols must be a multiple of 32");
    Q8Rows m{rows, cols, std::vector<int8_t>(rows * cols), std::vector<float>(rows * cols / 32)};
    for (size_t b = 0; b < rows * cols / 32; ++b) {
        float amax = 0.f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[b * 32 + i]));
        const float d = amax / 127.f, inv = d > 0.f ? 1.f / d : 0.f;
        m.d[b] = d;
        for (size_t i = 0; i < 32; ++i) m.q[b * 32 + i] = static_cast<int8_t>(std::lround(w[b * 32 + i] * inv));
    }
    return m;
}

void q8_gemv(const Q8Rows& m, const float* x, float* y) {
    const long long R = static_cast<long long>(m.rows);
    const size_t nb = m.cols / 32;
#pragma omp parallel for schedule(static)
    for (long long r = 0; r < R; ++r) {
        const int8_t* q = m.q.data() + static_cast<size_t>(r) * m.cols;
        const float* d = m.d.data() + static_cast<size_t>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; ++b) {
            __m256 s = _mm256_setzero_ps();
            for (size_t k = 0; k < 32; k += 8) {
                const __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + b * 32 + k))));
                s = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + b * 32 + k), s);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d[b]), s, acc);
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_hadd_ps(h, h);
        h = _mm_hadd_ps(h, h);
        y[r] = _mm_cvtss_f32(h);
    }
}

void shared_expert_q8(const Q8Rows& ug, const Q8Rows& down, const float* gw, const float* xm, float* res) {
    const size_t hid = ug.cols, ff = ug.rows / 2;
    if (ug.rows % 2 || down.rows != hid || down.cols != ff)
        throw std::runtime_error("shared_expert_q8: [u | g] is [2ff, hid] and down [hid, ff]");
    std::vector<float> u(2 * ff), h(ff), y(hid);
    q8_gemv(ug, xm, u.data());
    for (size_t j = 0; j < ff; ++j) h[j] = u[ff + j] / (1.f + std::exp(-u[ff + j])) * u[j];
    q8_gemv(down, h.data(), y.data());
    double dot = 0;
    for (size_t i = 0; i < hid; ++i) dot += static_cast<double>(xm[i]) * gw[i];
    const float gate = 1.f / (1.f + std::exp(-static_cast<float>(dot)));
    for (size_t i = 0; i < hid; ++i) res[i] += gate * y[i];
}

}  // namespace host
}  // namespace open_qwen36
