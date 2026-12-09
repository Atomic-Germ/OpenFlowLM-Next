#include "open_qwen36/inkling2_host.hpp"

#include "open_qwen36/inkling2_cpu.hpp"
#include "open_qwen36/q4nx_file.hpp"  // bf16 conversions

#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <new>

#ifdef _WIN64
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <stdexcept>
#include <utility>

namespace open_qwen36 {
namespace {

// The fixed-loop Mini geometry. The constructor checks the matching GGUF metadata
// and tensor shapes before it creates the per-visit state.
constexpr size_t hidden = Inkling2Host::embedding_width, ff = 1152, layers = Inkling2Host::layer_count;
constexpr size_t experts = 128, top = 8;
constexpr size_t heads = 24, kv_heads = 8, dim = 128, rel_dim = 16;
constexpr size_t q_width = heads * dim, kv_width = kv_heads * dim;
constexpr size_t taps = 4, rank = 64, window = 1024, extent = 1024;
// Query rows of one block-attention launch: a longer prefill chunk attends this many rows at a time.
constexpr size_t attention_block = 256;
constexpr size_t core_start = 6, core_end = 18, passes = 3, block_size = 6;
// Every pass keeps the host loop controller. For a block it measured faster than the device controller, whose
// four-fold weight broadcast is bound by transfer: about 106 ms per 256 tokens on six threads and 72 on twelve
// against about 215 (2026-11-28). The device one (INKLING2_TEST_DEVICE_CONTROLLER) takes blocks of this many rows.
constexpr size_t device_controller_rows = 64;
constexpr size_t visits = layers + (passes - 1) * (core_end - core_start);
constexpr size_t padded_vocab = 201024, vocab = Inkling2Host::vocabulary_size;
using inkling2_cpu::Type;
using inkling2_cpu::Rows;
using inkling2_cpu::Projection;
using inkling2_cpu::checked_tensor;
using inkling2_cpu::dot;
#ifdef __AVX2__
using inkling2_cpu::dot_wide;
#endif
using inkling2_cpu::fail;
using inkling2_cpu::load_small;
using inkling2_cpu::norm;
using inkling2_cpu::rms;
using inkling2_cpu::sigmoid;
using inkling2_cpu::softcap;

#ifdef __AVX2__
// e^x for |x| <= 87 (the Cephes expf: ln 2 in two parts and a degree-5 polynomial), within about 1 ulp.
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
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
    const __m256 y = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(power));
}

// tanh (the Cephes tanhf): an odd polynomial below 0.625 and 1 - 2 / (e^2|t| + 1) above.
inline __m256 tanh8(__m256 t) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 size = _mm256_andnot_ps(sign, t);
    const __m256 z = _mm256_mul_ps(t, t);
    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), t, t);
    const __m256 e = exp8(_mm256_add_ps(size, size));
    __m256 large = _mm256_sub_ps(_mm256_set1_ps(1.0f),
                                 _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
    large = _mm256_or_ps(large, _mm256_and_ps(t, sign));
    return _mm256_blendv_ps(large, small, _mm256_cmp_ps(size, _mm256_set1_ps(0.625f), _CMP_LT_OQ));
}
#endif

// The host SiTU of every route. The AVX2 lanes do not depend on a value's place in the row, so a row of a
// block and the same row alone give the same bits. It measured 2.6 ns a value against 17.5 with libm, and
// both within 3.6e-7 of the FP64 result.
void situ_row(const float* both, float gate_cap, float up_cap, float* inner) {
#ifdef __AVX2__
    static_assert(ff % 8 == 0);
    const __m256 gate_caps = _mm256_set1_ps(gate_cap), up_caps = _mm256_set1_ps(up_cap), one = _mm256_set1_ps(1.0f);
    for (size_t j = 0; j < ff; j += 8) {
        const __m256 gate = _mm256_loadu_ps(both + j), up = _mm256_loadu_ps(both + ff + j);
        const __m256 capped = _mm256_mul_ps(gate_caps, tanh8(_mm256_div_ps(gate, gate_caps)));
        const __m256 open = _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_xor_ps(gate, _mm256_set1_ps(-0.0f)))));
        const __m256 linear = _mm256_mul_ps(up_caps, tanh8(_mm256_div_ps(up, up_caps)));
        _mm256_storeu_ps(inner + j, _mm256_mul_ps(_mm256_mul_ps(capped, open), linear));
    }
#else
    for (size_t j = 0; j < ff; ++j) {
        const float gate = both[j], up = both[ff + j];
        inner[j] = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap);
    }
#endif
}

// Test-only: INKLING2_TEST_BFP_ACT=<mask> rounds the activation rows of a prefill block (16 rows or more) as a
// bfp16ebs8 operand would hold them: an 8-bit mantissa a value, one power-of-two step per 8 values. Bits: 1 expert
// gate and up inputs, 2 expert down inputs, 4 attention projection inputs, 8 attention output inputs. It sizes
// what a bfp16 GEMM would cost in quality before one is built; the kernels are unchanged.
int bfp_act_mask() {
    static const int mask = [] {
        const char* text = std::getenv("INKLING2_TEST_BFP_ACT");
        return text ? std::atoi(text) : 0;
    }();
    return mask;
}

void bfp_round(float* data, size_t count) {
    for (size_t at = 0; at + 8 <= count; at += 8) {
        float peak = 0;
        for (size_t j = 0; j < 8; ++j) peak = std::max(peak, std::fabs(data[at + j]));
        if (!(peak > 0) || !std::isfinite(peak)) continue;
        int exponent;
        std::frexp(peak / 127.0f, &exponent);
        const float step = std::ldexp(1.0f, exponent);
        for (size_t j = 0; j < 8; ++j) data[at + j] = std::nearbyint(data[at + j] / step) * step;
    }
}

Rows situ(const Rows& both, float gate_cap, float up_cap) {
    Rows inner(both.count(), ff);
    for (size_t i = 0; i < both.count(); ++i)
        situ_row(both[i], gate_cap, up_cap, inner[i]);
    return inner;
}

void clip(float* x, size_t n, float limit, const float* weight = nullptr) {
    if (weight)
        for (size_t j = 0; j < n; ++j) x[j] *= weight[j];
#ifdef __AVX2__
    const float scale = std::min(1.0f, limit / (std::sqrt(dot_wide(x, x, n)) + 1e-6f));
#else
    const float scale = std::min(1.0f, limit / (std::sqrt(dot(x, x, n)) + 1e-6f));
#endif
    for (size_t j = 0; j < n; ++j) x[j] *= scale;
}

// a += b, elementwise; a block's 9 million values are split over the threads (the same bits).
void add_rows(Rows& a, const Rows& b) {
    const long long count = static_cast<long long>(a.data.size());
    float* into = a.data.data();
    const float* from = b.data.data();
#pragma omp parallel for schedule(static) if (count >= 262144)
    for (long long j = 0; j < count; ++j) into[j] += from[j];
}

std::vector<Rows> mix(const std::vector<Rows>& bank, const Rows& current,
                      const std::vector<float>& query, float eps) {
    const size_t n = bank.size() + 1, nq = query.size() / hidden;
    // One allocation an output: copying a zeroed block-sized array costs more than the mix itself. A row is
    // cleared by the thread that fills it.
    std::vector<Rows> out;
    out.reserve(nq);
    for (size_t q = 0; q < nq; ++q) out.emplace_back(current.count(), hidden, Rows::Raw{});
    const float scale = 1.0f / std::sqrt(static_cast<float>(hidden));
    const long long mix_rows = static_cast<long long>(current.count());
    // Token rows are independent, so splitting them keeps every output bit.
#pragma omp parallel if (mix_rows >= 64)
    {
        Rows normalized(n, hidden);
        std::vector<float> scores(n);
#pragma omp for schedule(static)
        for (long long mix_row = 0; mix_row < mix_rows; ++mix_row) {
            const size_t t = static_cast<size_t>(mix_row);
            for (size_t b = 0; b < n; ++b) {
                const float* row = b < bank.size() ? bank[b][t] : current[t];
                std::copy_n(row, hidden, normalized[b]);
                rms(normalized[b], hidden, eps);
            }
            for (size_t q = 0; q < nq; ++q) {
                std::fill_n(out[q][t], hidden, 0.0f);
                for (size_t b = 0; b < n; ++b)
#ifdef __AVX2__
                    scores[b] = dot_wide(query.data() + q * hidden, normalized[b], hidden) * scale;
#else
                    scores[b] = dot(query.data() + q * hidden, normalized[b], hidden) * scale;
#endif
                const float peak = *std::max_element(scores.begin(), scores.end());
                float mass = 0;
                for (float& score : scores) {
                    score = std::exp(score - peak);
                    mass += score;
                }
                for (size_t b = 0; b < n; ++b) {
                    const float p = scores[b] / mass;
                    for (size_t j = 0; j < hidden; ++j) out[q][t][j] += p * normalized[b][j];
                }
            }
        }
    }
    return out;
}

struct Conv {
    std::vector<float> weights;
    Projection dynamic;

    void set_weights(const std::vector<float>& tensor, size_t width) {
        // GGUF groups the oldest-first taps by channel. Read one contiguous lag at a time.
        weights.resize(width * taps);
        for (size_t lag = 0; lag < taps; ++lag)
            for (size_t j = 0; j < width; ++j)
                weights[lag * width + j] = tensor[j * taps + taps - lag - 1];
    }

    // The dynamic taps of a full-attention convolution: a row of [head][tap] offsets for each input row.
    Rows dynamic_taps(const Rows* input) const { return input ? dynamic.apply(*input) : Rows{}; }

    Rows run(Rows x, const Rows* input, std::vector<float>& history, std::vector<float>* tape) const {
        if (tape) *tape = x.data;
        const Rows projected = dynamic_taps(input);
        run_rows(x.data.data(), x.count(), x.width, input ? projected.data.data() : nullptr, history);
        return x;
    }

    // `count` rows in place, with `history` as the three input rows before them and, after the call, the last
    // three input rows of this run: a block convolved in several runs gives the rows of one run over all of it.
    // Rows are replaced from the last one back, so a row's three predecessors are still inputs when it is
    // computed. A thread keeps a copy of the three rows before its range, taken before any row is written.
    // `projected` is the rows' dynamic taps (dynamic_taps() of the same rows), or null.
    void run_rows(float* rows, size_t count, size_t width, const float* projected, std::vector<float>& history) const {
        const bool input = projected != nullptr;
        const size_t tap_width = width / dim * taps;
        if (history.empty()) history.resize((taps - 1) * width);
        // The original (pre-convolution) inputs are the state for future tokens.
        auto history_row = [&](long long t) {
            return t < 0 ? history.data() + static_cast<size_t>(t + static_cast<long long>(taps - 1)) * width
                         : rows + static_cast<size_t>(t) * width;
        };
        std::vector<float> state((taps - 1) * width);
        for (size_t r = 0; r < taps - 1; ++r) {
            const auto t = static_cast<long long>(count + r) - static_cast<long long>(taps - 1);
            std::copy_n(history_row(t), width, state.data() + r * width);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(1 + taps * (input ? 2 : 1)));
#pragma omp parallel if (count >= 64)
        {
#ifdef _OPENMP
            const size_t threads = static_cast<size_t>(omp_get_num_threads());
            const size_t thread = static_cast<size_t>(omp_get_thread_num());
#else
            const size_t threads = 1, thread = 0;
#endif
            const size_t begin = count * thread / threads, end = count * (thread + 1) / threads;
            // before[lag - 1] is input row begin - lag.
            std::vector<float> before((taps - 1) * width);
            for (size_t lag = 1; lag < taps; ++lag)
                std::copy_n(history_row(static_cast<long long>(begin) - static_cast<long long>(lag)), width,
                            before.data() + (lag - 1) * width);
#pragma omp barrier
            for (size_t t = end; t-- > begin;) {
                float* dst = rows + t * width;
                const float* row_taps = input ? projected + t * tap_width : nullptr;
                // Lag 0 reads the row itself, before any other lag has been added to it.
                if (input) {
                    for (size_t head = 0; head < width / dim; ++head) {
                        const float delta = row_taps[head * taps];
                        const size_t first = head * dim;
                        for (size_t j = first; j < first + dim; ++j) dst[j] += dst[j] * (weights[j] + delta);
                    }
                } else {
                    for (size_t j = 0; j < width; ++j) dst[j] += dst[j] * weights[j];
                }
                for (size_t lag = 1; lag < taps; ++lag) {
                    const float* src = t >= begin + lag ? rows + (t - lag) * width
                                                        : before.data() + (begin + lag - t - 1) * width;
                    const float* weight = weights.data() + lag * width;
                    if (input) {
                        for (size_t head = 0; head < width / dim; ++head) {
                            const float delta = row_taps[head * taps + lag];
                            const size_t first = head * dim;
                            for (size_t j = first; j < first + dim; ++j)
                                dst[j] += src[j] * (weight[j] + delta);
                        }
                    } else {
                        for (size_t j = 0; j < width; ++j) dst[j] += src[j] * weight[j];
                    }
                }
                for (size_t j = 0; j < width; ++j) dst[j] *= scale;
            }
        }
        history = std::move(state);
    }
};

// Reads an F32 matrix, a value a cache line: a host stage that uses it next finds it in the cache. A decode
// token reads about 280 MB of controller and router weights once each, from memory, between launches.
void touch(const Projection& matrix) {
    if (!matrix.f32) return;
    const size_t count = matrix.inputs * matrix.outputs;
    float sum = 0;
    for (size_t j = 0; j < count; j += 16) sum += matrix.f32[j];
    [[maybe_unused]] static volatile float sink;
    sink = sum;
}

#ifdef __AVX2__
#ifdef INKLING2_AVX512_DOTS
// dot_wide_bf16 on 16-lane registers, as dot_wide_avx512.
#define INKLING2_BF16X16(at) _mm512_castsi512_ps(_mm512_slli_epi32( \
    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(at))), 16))
#define INKLING2_BF16X8(at) _mm256_castsi256_ps( \
    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at))), 16))
__attribute__((target("avx512f,avx2,fma"))) inline float dot_wide_bf16_avx512(const float* a, const uint16_t* b, size_t n) {
    __m512 s01 = _mm512_setzero_ps(), s23 = s01;
    size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        s01 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), INKLING2_BF16X16(b + j), s01);
        s23 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 16), INKLING2_BF16X16(b + j + 16), s23);
    }
    __m256 s0 = _mm512_castps512_ps256(s01);
    const __m256 s1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s01), 1));
    const __m256 s2 = _mm512_castps512_ps256(s23);
    const __m256 s3 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s23), 1));
    for (; j + 8 <= n; j += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), INKLING2_BF16X8(b + j), s0);
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    float lanes[4];
    _mm_storeu_ps(lanes, half);
    float total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; j < n; ++j) {
        const uint32_t bits = static_cast<uint32_t>(b[j]) << 16;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        total += a[j] * value;
    }
    return total;
}
#endif

#ifdef INKLING2_AVX512_DOTS
// Eight dot_wide_bf16 at once, each with its own accumulators in its own order: the same bits as eight calls, with
// eight times the independent multiply-add chains (one dot is bound by their latency). SharedA: one row a against
// eight weight rows b[k] (a decode row); otherwise eight rows a[k] against one weight row b, widened once a step.
#define INKLING2_DOT8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
template <bool SharedA>
__attribute__((target("avx512f,avx2,fma"))) inline void dot_wide_bf16_8_avx512(const float* const* a, const uint16_t* const* b,
                                                                             size_t n, float* out) {
#define INKLING2_DECL(k) __m512 p##k = _mm512_setzero_ps(), q##k = p##k;
    INKLING2_DOT8(INKLING2_DECL)
#undef INKLING2_DECL
    size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        if constexpr (SharedA) {
            const __m512 x0 = _mm512_loadu_ps(a[0] + j), x1 = _mm512_loadu_ps(a[0] + j + 16);
#define INKLING2_STEP(k) \
            p##k = _mm512_fmadd_ps(x0, INKLING2_BF16X16(b[k] + j), p##k); \
            q##k = _mm512_fmadd_ps(x1, INKLING2_BF16X16(b[k] + j + 16), q##k);
            INKLING2_DOT8(INKLING2_STEP)
#undef INKLING2_STEP
        } else {
            const __m512 w0 = INKLING2_BF16X16(b[0] + j), w1 = INKLING2_BF16X16(b[0] + j + 16);
#define INKLING2_STEP(k) \
            p##k = _mm512_fmadd_ps(_mm512_loadu_ps(a[k] + j), w0, p##k); \
            q##k = _mm512_fmadd_ps(_mm512_loadu_ps(a[k] + j + 16), w1, q##k);
            INKLING2_DOT8(INKLING2_STEP)
#undef INKLING2_STEP
        }
    }
    const auto finish = [&](size_t k, __m512 s01, __m512 s23) __attribute__((target("avx512f,avx2,fma"))) {
        const float* ak = a[SharedA ? 0 : k];
        const uint16_t* bk = b[SharedA ? k : 0];
        __m256 s0 = _mm512_castps512_ps256(s01);
        const __m256 s1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s01), 1));
        const __m256 s2 = _mm512_castps512_ps256(s23);
        const __m256 s3 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s23), 1));
        size_t i = j;
        for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ak + i), INKLING2_BF16X8(bk + i), s0);
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        float lanes[4];
        _mm_storeu_ps(lanes, half);
        float total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for (; i < n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(bk[i]) << 16;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            total += ak[i] * value;
        }
        out[k] = total;
    };
#define INKLING2_FINISH(k) finish(k, p##k, q##k);
    INKLING2_DOT8(INKLING2_FINISH)
#undef INKLING2_FINISH
}
#endif

// dot_wide with b given as BF16 bits: the same four accumulators, in the same order, over the same products when b's
// values are BF16 values (widening one is exact).
inline float dot_wide_bf16(const float* a, const uint16_t* b, size_t n) {
#ifdef INKLING2_AVX512_DOTS
    if (inkling2_cpu::avx512_dots()) return dot_wide_bf16_avx512(a, b, n);
#endif
    const auto load = [](const uint16_t* at) {
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at))), 16));
    };
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), load(b + j), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), load(b + j + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 16), load(b + j + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 24), load(b + j + 24), s3);
    }
    for (; j + 8 <= n; j += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), load(b + j), s0);
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    float lanes[4];
    _mm_storeu_ps(lanes, half);
    float total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; j < n; ++j) {
        const uint32_t bits = static_cast<uint32_t>(b[j]) << 16;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        total += a[j] * value;
    }
    return total;
}
#endif

// Dots of the pairs (a[k], b[k]), k < count, into out[k]: dot_wide_bf16's bits, eight at a time where the
// processor has 16-lane registers and eight consecutive pairs share their row or their weights.
inline void dot_wide_bf16_pairs(const float* const* a, const uint16_t* const* b, size_t count, size_t n, float* out) {
    size_t k = 0;
#ifdef INKLING2_AVX512_DOTS
    if (inkling2_cpu::avx512_dots())
        for (; k + 8 <= count; k += 8) {
            bool same_a = true, same_b = true;
            for (size_t i = 1; i < 8; ++i) {
                same_a = same_a && a[k + i] == a[k];
                same_b = same_b && b[k + i] == b[k];
            }
            if (same_a) dot_wide_bf16_8_avx512<true>(a + k, b + k, n, out + k);
            else if (same_b) dot_wide_bf16_8_avx512<false>(a + k, b + k, n, out + k);
            else for (size_t i = 0; i < 8; ++i) out[k + i] = dot_wide_bf16(a[k + i], b[k + i], n);
        }
#endif
    for (; k < count; ++k) out[k] = dot_wide_bf16(a[k], b[k], n);
}

// The matrix's values as BF16 bits, when every one of them is a BF16 value (else empty).
std::vector<uint16_t> bf16_copy(const Projection& matrix) {
    if (!matrix.f32) return {};
    const size_t count = matrix.inputs * matrix.outputs;
    std::vector<uint16_t> bits(count);
    for (size_t j = 0; j < count; ++j) {
        uint32_t word;
        std::memcpy(&word, matrix.f32 + j, sizeof(word));
        if (word & 0xFFFFu) return {};
        bits[j] = static_cast<uint16_t>(word >> 16);
    }
    return bits;
}

void touch(const std::vector<uint16_t>& bits) {
    uint32_t sum = 0;
    for (size_t j = 0; j < bits.size(); j += 32) sum += bits[j];
    [[maybe_unused]] static volatile uint32_t sink;
    sink = sum;
}

struct Controller {
    Projection down, gain, forget;
    // The three matrices as BF16 bits (all of Inkling 2 Mini's controller weights are BF16 values stored as F32):
    // half the bytes a token reads, the same products. Empty when a matrix has a value BF16 cannot hold.
    std::vector<uint16_t> down16, gain16, forget16;

    void make_bf16_copies() {
        // Test-only: INKLING2_TEST_F32_CONTROLLER=1 reads the F32 weights.
        if (std::getenv("INKLING2_TEST_F32_CONTROLLER")) return;
        down16 = bf16_copy(down);
        gain16 = bf16_copy(gain);
        forget16 = bf16_copy(forget);
        if (down16.empty() || gain16.empty() || forget16.empty()) down16.clear(), gain16.clear(), forget16.clear();
    }

    bool half() const { return !down16.empty(); }

    void touch_weights() const {
        if (half()) {
            touch(down16);
            touch(gain16);
            touch(forget16);
            return;
        }
        touch(down);
        touch(gain);
        touch(forget);
    }

#ifdef __AVX2__
    // F32 controllers, a row at a time with wide dots and a vector tanh: decode, verify and blocks below the
    // device controller's size all take this path, so they agree with each other.
    void apply_wide(Rows& x, const Rows& message, float eps) const {
        // Eight rows against a weight row at a time: a block reads the 2.4 MB of weights once for every eight
        // rows, not for every row. Each (row, weight row) dot is the one a single row computes. (Groups of 32
        // measured the same, and slower once the dots went eight at a time: 288 against 247 ms a 1K prompt.)
        constexpr size_t group = 8;
        const size_t begin = 0, end = x.count(), count = end;
        const long long groups = static_cast<long long>((count + group - 1) / group);
#pragma omp parallel if (count >= 64)
        {
            std::vector<float> joined(group * 2 * hidden), z(group * rank);
#pragma omp for schedule(static)
            for (long long index = 0; index < groups; ++index) {
                const size_t first = begin + static_cast<size_t>(index) * group, rows = std::min(group, end - first);
                for (size_t t = 0; t < rows; ++t) {
                    const float* parts[2] = {x[first + t], message[first + t]};
                    for (size_t part = 0; part < 2; ++part) {
                        const float* source = parts[part];
                        const __m256 scale = _mm256_set1_ps(
                            1.0f / std::sqrt(dot_wide(source, source, hidden) / static_cast<float>(hidden) + eps));
                        float* into = joined.data() + (t * 2 + part) * hidden;
                        for (size_t j = 0; j < hidden; j += 8)
                            _mm256_storeu_ps(into + j, _mm256_mul_ps(_mm256_loadu_ps(source + j), scale));
                    }
                }
                const bool bf16 = half();
                // BF16 weights: the dots go eight at a time (dot_wide_bf16_pairs), the same bits as one by one.
                constexpr size_t batch = 8 * group;
                std::array<const float*, batch> left;
                std::array<const uint16_t*, batch> right;
                std::array<float, batch> dots;
                if (bf16) {
                    for (size_t r0 = 0; r0 < rank; r0 += 8) {
                        size_t pairs = 0;
                        for (size_t r = r0; r < std::min(rank, r0 + 8); ++r)
                            for (size_t t = 0; t < rows; ++t, ++pairs) {
                                left[pairs] = joined.data() + t * 2 * hidden;
                                right[pairs] = down16.data() + r * 2 * hidden;
                            }
                        dot_wide_bf16_pairs(left.data(), right.data(), pairs, 2 * hidden, dots.data());
                        pairs = 0;
                        for (size_t r = r0; r < std::min(rank, r0 + 8); ++r)
                            for (size_t t = 0; t < rows; ++t) z[t * rank + r] = dots[pairs++];
                    }
                } else {
                    for (size_t r = 0; r < rank; ++r)
                        for (size_t t = 0; t < rows; ++t)
                            z[t * rank + r] = dot_wide(joined.data() + t * 2 * hidden, down.f32 + r * 2 * hidden, 2 * hidden);
                }
                for (size_t j = 0; j < hidden; j += 8) {
                    alignas(32) float g[group][8], f[group][8];
                    if (bf16) {
                        for (const auto* plane : {gain16.data(), forget16.data()}) {
                            size_t pairs = 0;
                            for (size_t lane = 0; lane < 8; ++lane)
                                for (size_t t = 0; t < rows; ++t, ++pairs) {
                                    left[pairs] = z.data() + t * rank;
                                    right[pairs] = plane + (j + lane) * rank;
                                }
                            dot_wide_bf16_pairs(left.data(), right.data(), pairs, rank, dots.data());
                            auto& into = plane == gain16.data() ? g : f;
                            pairs = 0;
                            for (size_t lane = 0; lane < 8; ++lane)
                                for (size_t t = 0; t < rows; ++t) into[t][lane] = dots[pairs++];
                        }
                    } else {
                        for (size_t lane = 0; lane < 8; ++lane) {
                            const size_t at = (j + lane) * rank;
                            for (size_t t = 0; t < rows; ++t) {
                                const float* zt = z.data() + t * rank;
                                g[t][lane] = dot_wide(zt, gain.f32 + at, rank);
                                f[t][lane] = dot_wide(zt, forget.f32 + at, rank);
                            }
                        }
                    }
                    for (size_t t = 0; t < rows; ++t) {
                        float* row = x[first + t] + j;
                        const __m256 state = _mm256_loadu_ps(row);
                        const __m256 add = _mm256_mul_ps(tanh8(_mm256_load_ps(g[t])), _mm256_loadu_ps(message[first + t] + j));
                        _mm256_storeu_ps(row, _mm256_add_ps(state, _mm256_fnmadd_ps(tanh8(_mm256_load_ps(f[t])), state, add)));
                    }
                }
            }
        }
    }
#endif

    // The wide route takes these weights.
    bool wide() const {
#ifdef __AVX2__
        // Test-only: INKLING2_TEST_SCALAR_CONTROLLER=1 keeps the scalar-order controller.
        static const bool scalar = std::getenv("INKLING2_TEST_SCALAR_CONTROLLER") != nullptr;
        return !scalar && down.f32 && gain.f32 && forget.f32 && down.inputs == 2 * hidden && down.outputs == rank &&
               gain.inputs == rank && forget.inputs == rank && gain.outputs == hidden && forget.outputs == hidden;
#else
        return false;
#endif
    }

    void apply(Rows& x, const Rows& message, float eps) const {
#ifdef __AVX2__
        if (wide()) {
            apply_wide(x, message, eps);
            return;
        }
#endif
        Rows joined(x.count(), 2 * hidden);
        for (size_t t = 0; t < x.count(); ++t) {
            std::copy_n(x[t], hidden, joined[t]);
            std::copy_n(message[t], hidden, joined[t] + hidden);
            rms(joined[t], hidden, eps);
            rms(joined[t] + hidden, hidden, eps);
        }
        const Rows z = down.apply(joined);
        const Rows g = gain.apply(z), f = forget.apply(z);
        const long long update_rows = static_cast<long long>(x.count());
#pragma omp parallel for schedule(static) if (update_rows >= 64)
        for (long long update_row = 0; update_row < update_rows; ++update_row) {
            const size_t t = static_cast<size_t>(update_row);
            for (size_t j = 0; j < hidden; ++j)
                x[t][j] += std::tanh(g[t][j]) * message[t][j] - std::tanh(f[t][j]) * x[t][j];
        }
    }
};

#ifdef _WIN64
class LongKvAllocation {
    struct Release {
        void operator()(uint16_t* storage) const noexcept { VirtualFree(storage, 0, MEM_RELEASE); }
    };
    std::unique_ptr<uint16_t, Release> memory_;
    size_t committed_ = 0;

    static size_t rounded_bytes(size_t entries) {
        static const size_t granularity = [] {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            return static_cast<size_t>(info.dwAllocationGranularity);
        }();
        const size_t bytes = entries * sizeof(uint16_t);
        return (bytes + granularity - 1) / granularity * granularity;
    }

public:
    void prepare(size_t required, size_t limit) {
        if (!memory_) {
            auto* storage = static_cast<uint16_t*>(VirtualAlloc(nullptr, rounded_bytes(limit), MEM_RESERVE, PAGE_READWRITE));
            if (!storage) throw std::bad_alloc();
            memory_.reset(storage);
        }
        const size_t wanted = rounded_bytes(required);
        if (committed_ < wanted) {
            auto* begin = memory_.get() + committed_ / sizeof(uint16_t);
            const size_t additional = wanted - committed_;
            if (!VirtualAlloc(begin, additional, MEM_COMMIT, PAGE_READWRITE)) throw std::bad_alloc();
            std::uninitialized_default_construct_n(begin, additional / sizeof(uint16_t));
            committed_ = wanted;
        }
    }
    bool retire(size_t first, size_t count) const noexcept {
        const size_t offset = first * sizeof(uint16_t), bytes = count * sizeof(uint16_t);
        return memory_ && bytes && rounded_bytes(first) == offset && rounded_bytes(count) == bytes &&
            offset <= committed_ && bytes <= committed_ - offset &&
            VirtualFree(memory_.get() + first, bytes, MEM_DECOMMIT) != 0;
    }
    uint16_t* data() noexcept { return memory_.get(); }
    const uint16_t* data() const noexcept { return memory_.get(); }
};
#endif

class CachedKvRows {
    std::vector<uint16_t> values_;
    mutable bool keys_retired_ = false;
#ifdef _WIN64
    LongKvAllocation long_;
#endif

public:
    bool keys_retired() const noexcept { return keys_retired_; }
    bool can_retire_keys() const noexcept {
#ifdef _WIN64
        return long_.data() != nullptr;
#else
        return false;
#endif
    }
    static bool retire_key_rows(const void* storage, size_t first, size_t count) noexcept {
#ifdef _WIN64
        const auto& cache = *static_cast<const CachedKvRows*>(storage);
        if (cache.long_.retire(first * kv_width, count * kv_width)) {
            cache.keys_retired_ = true;
            return true;
        }
#else
        (void)storage;
        (void)first;
        (void)count;
#endif
        return false;
    }

    void prepare(size_t required, size_t limit) {
#ifdef _WIN64
        constexpr size_t long_context = 65536;
        if (limit >= long_context * kv_width) {
            long_.prepare(required, limit);
            return;
        }
#endif
        if (values_.capacity() < required)
            values_.reserve(std::min(limit, std::max(required, 2 * values_.capacity())));
    }
    void resize(size_t size) {
#ifdef _WIN64
        if (long_.data()) return;
#endif
        values_.resize(size);
    }
    uint16_t* data() noexcept {
#ifdef _WIN64
        if (auto* storage = long_.data()) return storage;
#endif
        return values_.data();
    }
    const uint16_t* data() const noexcept {
#ifdef _WIN64
        if (const auto* storage = long_.data()) return storage;
#endif
        return values_.data();
    }
};

using Histories = std::array<std::vector<float>, 4>;
// Scales of a quantized cache: one per 32 dims of a KV head.
constexpr size_t kv_scale_block = 32, kv_scale_width = kv_width / kv_scale_block;

struct VisitCache {
    size_t ring = 0;
    CachedKvRows key, value;
    std::vector<uint16_t> key_scale, value_scale;
    Histories conv;

    size_t offset(size_t p) const { return (ring ? p % ring : p) * kv_width; }
};

struct Pending {
    std::vector<uint16_t> key, value, key_scale, value_scale;
    Histories conv, conv_inputs;
};

struct PendingBlock {
    std::array<Pending, visits> states;
    std::array<size_t, visits> rings;
    size_t rows;
};

struct Layer {
    bool sliding;
    std::array<Projection, 3> qkv;
    Projection relative, sink, gate, output, router, gate_up, down;
    std::array<Conv, 4> conv;
    std::array<Controller, 4> controller;
    std::array<std::vector<float>, 3> attn_norm;
    std::vector<float> q_clip, rel_clip, rel_bias, attn_query, ffn_query, msg_query, ffn_norm, router_bias;

    Layer(const GgufFile& file, size_t l) : sliding(l % block_size != block_size - 1) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        auto mat = [&](const std::string& name, size_t k, size_t n, size_t planes = 0) {
            return Projection(file, prefix + name + ".weight", k, n, planes);
        };
        auto vals = [&](const std::string& name, const std::vector<uint64_t>& shape) {
            return load_small(file, prefix + name + ".weight", shape);
        };
        const std::array<std::string, 3> kinds{"q", "k", "v"};
        for (size_t i = 0; i < kinds.size(); ++i) {
            const std::string base = "attn_" + kinds[i];
            qkv[i] = mat(base, hidden, i == 0 ? q_width : kv_width);
            attn_norm[i] = vals(sliding ? "attn_norm" : base + "_inp_norm", {hidden});
            if (i) {
                conv[i - 1].set_weights(vals(base + "_conv", {taps, kv_width}), kv_width);
                if (!sliding) conv[i - 1].dynamic = mat(base + "_conv_proj", hidden, kv_heads * taps);
            }
        }
        relative = mat("attn_rel", hidden, heads * rel_dim);
        sink = mat("attn_sink_proj", hidden, heads);
        gate = mat("attn_gate", hidden, q_width);
        output = mat("attn_output", q_width, hidden);
        conv[2].set_weights(vals("attn_post_conv", {taps, hidden}), hidden);
        conv[3].set_weights(vals("ffn_post_conv", {taps, hidden}), hidden);
        q_clip = vals("attn_q_clip", {dim, heads});
        rel_clip = vals("attn_rel_clip", {rel_dim, heads});
        rel_bias = vals("attn_rel_bias", {rel_dim, extent});
        if (l) attn_query = vals("attn_res_query", sliding ? std::vector<uint64_t>{hidden}
                                                         : std::vector<uint64_t>{hidden, 3});
        ffn_query = vals("ffn_res_query", {hidden});
        ffn_norm = vals("ffn_norm", {hidden});
        router_bias = load_small(file, prefix + "exp_probs_b.bias", {experts});
        router = mat("ffn_gate_inp", hidden, experts);
        gate_up = mat("ffn_gate_up_exps", hidden, 2 * ff, experts);
        down = mat("ffn_down_exps", ff, hidden, experts);
        if (l >= core_start && l < core_end) {
            msg_query = vals("loop_msg_query", {hidden, controller.size()});
            for (size_t i = 0; i < controller.size(); ++i) {
                const std::string name = "loop_" + (i < kinds.size() ? kinds[i] : "ffn") + "_ctrl_";
                controller[i] = {mat(name + "down", 2 * hidden, rank),
                                 mat(name + "gain", rank, hidden), mat(name + "forget", rank, hidden)};
                controller[i].make_bf16_copies();
            }
        }
    }

    bool project_host_attention_inputs(const std::array<const float*, 3>& input, size_t count,
                                       const std::array<Rows*, 6>& output) const {
#ifdef __AVX2__
        const std::array<const Projection*, 6> legs{&qkv[0], &qkv[1], &qkv[2], &relative, &sink, &gate};
        for (const auto* projection : legs)
            if (!projection->q8 || projection->file->fold(projection->name) != 1.0f) return false;

        // Balance the large and small projections across one set of workers.
        constexpr size_t rows_per_chunk = 32;
        constexpr size_t stride = hidden / inkling2_cpu::q8_block_values * inkling2_cpu::q8_block_bytes;
        struct Chunk { const float* input; const uint8_t* weights; float* output; size_t rows; };
        std::vector<Chunk> chunks;
        chunks.reserve(count * ((2 * q_width + 2 * kv_width + heads * (rel_dim + 1)) / rows_per_chunk + legs.size()));
        for (size_t leg = 0; leg < legs.size(); ++leg) {
            const auto& projection = *legs[leg];
            *output[leg] = Rows(count, projection.outputs);
            for (size_t token = 0; token < count; ++token)
                for (size_t row = 0; row < projection.outputs; row += rows_per_chunk)
                    chunks.push_back({input[leg < input.size() ? leg : 0] + token * hidden,
                                      projection.q8 + row * stride, (*output[leg])[token] + row,
                                      std::min(rows_per_chunk, projection.outputs - row)});
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(chunks.size()); ++i) {
            const auto& chunk = chunks[i];
            for (size_t row = 0; row < chunk.rows; ++row)
                chunk.output[row] = inkling2_cpu::dot_q8_rows<1>(chunk.input, chunk.weights + row * stride, hidden)[0];
        }
        return true;
#else
        return false;
#endif
    }

    Rows moe(const Rows& x, float route_scale, float gate_cap, float up_cap,
             size_t layer, Inkling2ExpertProjector* projector, bool verify = false) const {
        struct Routed { size_t token; float weight; };
        std::array<std::vector<Routed>, experts> by_expert;
#ifdef __AVX2__
        // Below the batched F32 path's 64 rows (decode, verify, short blocks) the router is 128 wide dots a row.
        Rows scores = router.f32 && router.expert_scales.empty() && x.count() < 64 ? router.apply_wide(x) : router.apply(x);
#else
        Rows scores = router.apply(x);
#endif
        Rows rounded;
        const Rows* gathered = &x;
        if ((bfp_act_mask() & 1) && x.count() >= 16) {
            rounded = x;
            bfp_round(rounded.data.data(), rounded.data.size());
            gathered = &rounded;
        }
        // A token's eight experts and weights, then the lists in token order.
        std::vector<std::array<size_t, top>> chosen(x.count());
        std::vector<std::array<float, top>> weights(x.count());
        const long long route_rows = static_cast<long long>(x.count());
#pragma omp parallel for schedule(static) if (route_rows >= 64)
        for (long long route_row = 0; route_row < route_rows; ++route_row) {
            const size_t t = static_cast<size_t>(route_row);
            std::array<size_t, experts> ids;
            std::iota(ids.begin(), ids.end(), 0);
            for (size_t e = 0; e < experts; ++e) scores[t][e] = sigmoid(scores[t][e]);
            std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [&](size_t a, size_t b) {
                const float sa = scores[t][a] + router_bias[a], sb = scores[t][b] + router_bias[b];
                return sa != sb ? sa > sb : a < b;
            });
            float total = 0;
            for (size_t i = 0; i < top; ++i) total += scores[t][ids[i]];
            const float scale = route_scale / std::max(total, 1e-20f);
            for (size_t i = 0; i < top; ++i) {
                chosen[t][i] = ids[i];
                weights[t][i] = scale * scores[t][ids[i]];
            }
        }
        for (size_t t = 0; t < x.count(); ++t)
            for (size_t i = 0; i < top; ++i) by_expert[chosen[t][i]].push_back({t, weights[t][i]});
        Rows out(x.count(), hidden);
        if (projector && x.count() == 1) {
            Inkling2ExpertProjector::ExpertIds ids{};
            Rows values(top, hidden);
            size_t slot = 0;
            for (size_t e = 0; e < experts; ++e)
                if (!by_expert[e].empty()) ids[slot++] = e;
            if (!projector->project_routed(*gate_up.file, gate_up.name, *down.file, down.name, layer, ids, gate_cap,
                                           up_cap, x[0], values.data.data())) {
                Rows input(top, hidden), both(top, 2 * ff);
                for (size_t i = 0; i < top; ++i) std::copy_n(x[0], hidden, input[i]);
                projector->project(*gate_up.file, gate_up.name, layer, false, ids, input.data.data(), both.data.data());
                const Rows inner = situ(both, gate_cap, up_cap);
                projector->project(*down.file, down.name, layer, true, ids, inner.data.data(), values.data.data());
            }
            for (size_t i = 0; i < top; ++i)
                for (size_t j = 0; j < hidden; ++j)
                    out[0][j] += by_expert[ids[i]].front().weight * values[i][j];
            return out;
        }
        const size_t block_rows = projector ? projector->grouped_block_rows() : 0;
        if (block_rows && projector->grouped_overlap()) {
            struct Group {
                Inkling2ExpertProjector::ExpertIds ids{};
                Inkling2ExpertProjector::ExpertRows counts{};
                std::array<const Routed*, top> routes{};
                size_t slots = 0;
            };
            // The slices of the synchronous loop below (each expert's rows in runs of block_rows). A launch takes as
            // long as its fullest slot, and the expert kernel leaves out a slot's empty 16-row blocks, so the slices
            // go into launches by size, largest first (ties in expert order): launches of small slices are then
            // short. A token's expert outputs are then added in that order, not in expert order.
            // Test-only: INKLING2_TEST_EXPERT_ORDER=1 keeps the expert order of the synchronous loop.
            struct Slice {
                size_t expert, count;
                const Routed* routes;
            };
            std::vector<Slice> slices;
            for (size_t expert = 0; expert < experts; ++expert)
                for (size_t at = 0; at < by_expert[expert].size(); at += block_rows)
                    slices.push_back({expert, std::min(block_rows, by_expert[expert].size() - at),
                                      by_expert[expert].data() + at});
            static const bool expert_order = std::getenv("INKLING2_TEST_EXPERT_ORDER") != nullptr;
            if (!expert_order)
                std::stable_sort(slices.begin(), slices.end(),
                                 [](const Slice& a, const Slice& b) { return a.count > b.count; });
            std::vector<Group> groups;
            for (size_t first = 0; first < slices.size(); first += top) {
                Group group;
                for (; group.slots < top && first + group.slots < slices.size(); ++group.slots) {
                    const auto& slice = slices[first + group.slots];
                    group.ids[group.slots] = slice.expert;
                    group.counts[group.slots] = slice.count;
                    group.routes[group.slots] = slice.routes;
                }
                groups.push_back(group);
            }
            const size_t group_count = groups.size();
            if (!group_count) return out;
            Rows input(top * block_rows, hidden), both(top * block_rows, 2 * ff), inner(top * block_rows, ff);
            Rows values(top * block_rows, hidden);
            std::vector<size_t> live(top * block_rows);
            // For the projector's direct stages: where each slot row comes from and goes to.
            std::vector<const float*> sources(top * block_rows);
            std::vector<size_t> tokens(top * block_rows);
            std::vector<float> scales(top * block_rows);
            struct Release {
                Inkling2ExpertProjector* projector;
                ~Release() { projector->finish_grouped(); }
            } release{projector};
            projector->grouped_rows((*gathered)[0], gathered->count());
            const auto stage_up = [&](size_t g) {
                const Group& group = groups[g];
                for (size_t slot = 0; slot < group.slots; ++slot)
                    for (size_t row = 0; row < block_rows; ++row)
                        sources[slot * block_rows + row] =
                            row < group.counts[slot] ? (*gathered)[group.routes[slot][row].token] : nullptr;
                if (!projector->grouped_sources(sources.data())) {
                    // Rows are independent; a slot of 32 rows or more is worth the threads.
                    for (size_t part = 0; part < group.slots; ++part) {
                        const long long count = static_cast<long long>(group.counts[part]);
#pragma omp parallel for schedule(static) if (count >= 32)
                        for (long long row = 0; row < count; ++row)
                            std::copy_n(sources[part * block_rows + static_cast<size_t>(row)], hidden,
                                        input[part * block_rows + static_cast<size_t>(row)]);
                    }
                }
                projector->stage_grouped(*gate_up.file, gate_up.name, layer, false, g & 1, group.ids, group.counts,
                                         input.data.data());
            };
            const auto finish_up = [&](size_t g) {
                const Group& group = groups[g];
                // A direct image applies SiTU from its own sum tiles while it packs the down operand.
                const bool direct = !(bfp_act_mask() & 2) &&
                                    projector->grouped_situ(g & 1, group.counts, &situ_row, gate_cap, up_cap);
                if (!direct) projector->read_grouped(false, g & 1, group.counts, both.data.data());
                size_t active = 0;
                for (size_t slot = 0; slot < group.slots; ++slot)
                    for (size_t row = 0; row < group.counts[slot]; ++row) live[active++] = slot * block_rows + row;
                const long long host_rows = direct ? 0 : static_cast<long long>(active);
#pragma omp parallel for schedule(static)
                for (long long i = 0; i < host_rows; ++i) {
                    situ_row(both[live[i]], gate_cap, up_cap, inner[live[i]]);
                    if ((bfp_act_mask() & 2) && x.count() >= 16) bfp_round(inner[live[i]], ff);
                }
                projector->stage_grouped(*down.file, down.name, layer, true, g & 1, group.ids, group.counts,
                                         inner.data.data());
            };
            // Reduce in group order to keep each token's FP32 sum in expert order.
            const auto finish_down = [&](size_t g, bool routed = false) {
                const Group& group = groups[g];
                size_t active = 0;
                for (size_t slot = 0; slot < group.slots; ++slot)
                    for (size_t row = 0; row < group.counts[slot]; ++row) {
                        const size_t cell = slot * block_rows + row;
                        live[active++] = cell;
                        tokens[cell] = group.routes[slot][row].token;
                        scales[cell] = group.routes[slot][row].weight;
                    }
                // A direct image adds its sum tiles into the token rows, in the same slot and row order.
                const bool reduced = !routed && projector->reduce_grouped(g & 1, group.counts, tokens.data(),
                                                                          scales.data(), out.data.data());
                if (routed) projector->read_grouped_routed(g & 1, group.counts, values.data.data());
                else if (!reduced) projector->read_grouped(true, g & 1, group.counts, values.data.data());
                // Split by column, not row: one token can appear in two slots of a group.
                constexpr long long span = 128;
                const long long columns = reduced ? 0 : static_cast<long long>(hidden);
#pragma omp parallel for schedule(static)
                for (long long first = 0; first < columns; first += span) {
                    const size_t last = std::min(hidden, static_cast<size_t>(first + span));
                    for (size_t i = 0; i < active; ++i) {
                        const auto& route = group.routes[live[i] / block_rows][live[i] % block_rows];
                        const float* value = values[live[i]];
                        float* sum = out[route.token];
                        for (size_t j = static_cast<size_t>(first); j < last; ++j) sum[j] += route.weight * value[j];
                    }
                }
            };
            if (projector->grouped_routed(*gate_up.file, gate_up.name, *down.file, down.name, gate_cap, up_cap, verify)) {
                // One launch per group: stage g + 1 and reduce g while g runs.
                const auto stage = [&](size_t g) {
                    const Group& group = groups[g];
                    for (size_t slot = 0; slot < group.slots; ++slot)
                        for (size_t row = 0; row < group.counts[slot]; ++row)
                            std::copy_n((*gathered)[group.routes[slot][row].token], hidden, input[slot * block_rows + row]);
                    projector->stage_grouped_routed(*gate_up.file, gate_up.name, *down.file, down.name, layer, g & 1,
                                                    group.ids, group.counts, input.data.data());
                };
                stage(0);
                projector->start_grouped(false, 0);
                for (size_t g = 0; g < group_count; ++g) {
                    if (g + 1 < group_count) stage(g + 1);
                    projector->wait_grouped();
                    if (g + 1 < group_count) projector->start_grouped(false, (g + 1) & 1);
                    finish_down(g, true);
                }
                return out;
            }
            if (projector->grouped_queue()) {
                // The same launches in the same order (gate/up 0, gate/up 1, down 0, gate/up 2, down 1, ...), each
                // started as soon as it is staged: it waits its turn on the device behind the one in flight, so the
                // device goes from one launch to the next without the host (two in flight at most).
                stage_up(0);
                projector->start_grouped(false, 0);
                if (group_count > 1) {
                    stage_up(1);
                    projector->start_grouped(false, 1);
                }
                projector->wait_grouped();  // gate/up(0)
                for (size_t g = 0; g < group_count; ++g) {
                    // Here gate/up(g) has landed and gate/up(g + 1), when there is one, is on the device.
                    finish_up(g);
                    projector->start_grouped(true, g & 1);
                    if (g) finish_down(g - 1);
                    if (g + 1 < group_count) projector->wait_grouped();  // gate/up(g + 1): down(g) runs
                    if (g + 2 < group_count) {
                        stage_up(g + 2);
                        projector->start_grouped(false, g & 1);
                    }
                    projector->wait_grouped();  // down(g)
                }
                finish_down(group_count - 1);
                return out;
            }
            stage_up(0);
            projector->start_grouped(false, 0);
            if (group_count > 1) stage_up(1);
            projector->wait_grouped();
            if (group_count > 1) projector->start_grouped(false, 1);
            // While gate/up(g + 1) is on the device the host packs down(g) and adds down(g - 1) into the token rows;
            // while down(g) is, it packs gate/up(g + 2). The gate/up launch is the longer one and takes the two
            // longer jobs; the gate/up pack is a copy of rows encoded once (grouped_rows) and fits the down launch.
            for (size_t g = 0; g < group_count; ++g) {
                finish_up(g);
                if (g) finish_down(g - 1);
                projector->wait_grouped();  // gate/up(g + 1), when there is one
                projector->start_grouped(true, g & 1);
                if (g + 2 < group_count) stage_up(g + 2);
                projector->wait_grouped();
                if (g + 2 < group_count) projector->start_grouped(false, g & 1);
            }
            finish_down(group_count - 1);
            return out;
        }
        if (block_rows) {
            Rows input(top * block_rows, hidden), both(top * block_rows, 2 * ff), inner(top * block_rows, ff);
            size_t expert = 0, at = 0;
            while (expert < experts) {
                Inkling2ExpertProjector::ExpertIds ids{};
                Inkling2ExpertProjector::ExpertRows counts{};
                std::array<const Routed*, top> routes{};
                size_t slots = 0;
                // Visit slices in expert order to keep each token's FP32 sum in the same order.
                while (slots < top && expert < experts) {
                    const auto& routed = by_expert[expert];
                    if (at == routed.size()) {
                        ++expert;
                        at = 0;
                        continue;
                    }
                    ids[slots] = expert;
                    const size_t count = std::min(block_rows, routed.size() - at);
                    counts[slots] = count;
                    routes[slots] = routed.data() + at;
                    for (size_t row = 0; row < count; ++row)
                        std::copy_n((*gathered)[routed[at + row].token], hidden, input[slots * block_rows + row]);
                    at += count;
                    ++slots;
                }
                if (!slots) break;
                if (!projector->project_grouped_blocks(*gate_up.file, gate_up.name, layer, false, ids, counts,
                                                       input.data.data(), both.data.data()))
                    fail("grouped expert gate/up projection is unavailable");
                for (size_t slot = 0; slot < slots; ++slot)
                    for (size_t row = 0; row < counts[slot]; ++row) {
                        const size_t index = slot * block_rows + row;
                        situ_row(both[index], gate_cap, up_cap, inner[index]);
                        if ((bfp_act_mask() & 2) && x.count() >= 16) bfp_round(inner[index], ff);
                    }
                if (!projector->project_grouped_blocks(*down.file, down.name, layer, true, ids, counts,
                                                       inner.data.data(), input.data.data()))
                    fail("grouped expert down projection is unavailable");
                for (size_t slot = 0; slot < slots; ++slot)
                    for (size_t row = 0; row < counts[slot]; ++row) {
                        const auto& route = routes[slot][row];
                        const float* value = input[slot * block_rows + row];
                        for (size_t j = 0; j < hidden; ++j) out[route.token][j] += route.weight * value[j];
                    }
            }
            return out;
        }
        for (size_t e = 0; e < experts; ++e) {
            const auto& routed = by_expert[e];
            if (routed.empty()) continue;
            Rows input(routed.size(), hidden);
            for (size_t i = 0; i < routed.size(); ++i)
                std::copy_n(x[routed[i].token], hidden, input[i]);
            const auto apply = [&](const Projection& p, const Rows& a, bool is_down) {
                Rows y;
                if (projector) y.data = projector->project_block(*p.file, p.name, layer, is_down, e,
                                                                a.data.data(), a.count());
                if (y.data.empty()) return p.apply(a, e);
                y.width = p.outputs;
                if (y.data.size() != y.width * a.count()) fail("unexpected expert block output shape");
                return y;
            };
            const Rows values = apply(down, situ(apply(gate_up, input, false), gate_cap, up_cap), true);
            for (size_t i = 0; i < routed.size(); ++i)
                for (size_t j = 0; j < hidden; ++j)
                    out[routed[i].token][j] += routed[i].weight * values[i][j];
        }
        return out;
    }
};

Rows attend(const Layer& l, const Rows& q, const Rows& r, const Rows& sinks, size_t pos,
            const VisitCache& cache, const Pending& next) {
    Rows out(q.count(), q_width);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
#pragma omp parallel for
    for (long long h = 0; h < static_cast<long long>(heads); ++h) {
        const size_t kh = static_cast<size_t>(h) / (heads / kv_heads);
        for (size_t t = 0; t < q.count(); ++t) {
            const size_t row = pos + t;
            const size_t start = l.sliding && row >= window ? row + 1 - window : 0;
            float* result = out[t] + h * dim;
            float peak = sinks[t][h], mass = 1.0f;
            const float* query = q[t] + h * dim;
            for (size_t j = start; j <= row; ++j) {
                const uint16_t* key = j < pos ? cache.key.data() + cache.offset(j)
                                             : next.key.data() + (j - pos) * kv_width;
                const uint16_t* val = j < pos ? cache.value.data() + cache.offset(j)
                                             : next.value.data() + (j - pos) * kv_width;
                key += kh * dim;
                val += kh * dim;
                float score = 0;
                for (size_t k = 0; k < dim; ++k) score += query[k] * bf16_to_f32(key[k]);
                score *= scale;
                const size_t distance = row - j;
                if (distance < extent)
                    score += dot(r[t] + h * rel_dim, l.rel_bias.data() + distance * rel_dim, rel_dim);
                const float new_peak = std::max(peak, score);
                const float keep = std::exp(peak - new_peak), add = std::exp(score - new_peak);
                mass = keep * mass + add;
                for (size_t k = 0; k < dim; ++k)
                    result[k] = keep * result[k] + add * bf16_to_f32(val[k]);
                peak = new_peak;
            }
            for (size_t k = 0; k < dim; ++k) result[k] /= mass;
        }
    }
    return out;
}

// K and V cache codes: signed, +-(2^(bits - 1) - 1), one BF16 scale per <block> values (peak / top code). The
// cache keeps the BF16 rounding of code * scale, so every route reads the values the codes give, and the scales
// when the block is the cache's 32. 0 bits keeps BF16 rows. A kernel set with a quantized cache names its
// bits; the test-only INKLING2_TEST_KV_QUANT=k<bits>v<bits>[:<block>] overrides them.
struct KvQuant {
    int key_bits = 0, value_bits = 0;
    size_t block = kv_scale_block;
    bool forced = false;
};

const KvQuant& kv_quant_override() {
    static const KvQuant parsed = [] {
        KvQuant q;
        const char* text = std::getenv("INKLING2_TEST_KV_QUANT");
        if (!text) return q;
        unsigned k = 0, v = 0, block = kv_scale_block;
        const int fields = std::sscanf(text, "k%uv%u:%u", &k, &v, &block);
        if (fields < 2 || k == 1 || v == 1 || k > 15 || v > 15 || !block || 128 % block)
            fail("INKLING2_TEST_KV_QUANT must be k<bits>v<bits>[:<block>]");
        q.key_bits = static_cast<int>(k);
        q.value_bits = static_cast<int>(v);
        q.block = block;
        q.forced = true;
        return q;
    }();
    return parsed;
}

// Rounds rows to codes of `bits` bits with one BF16 step per `block` values and keeps BF16 of code * step. The
// step is the block's peak over the largest code. Value rows at 4 bits or fewer take the step with the least
// squared error instead (down to 0.4 of that one): at 16K it halved their cost (mean KL 0.0177 to 0.0083 with K
// at 8 bits). The same fit on key rows doubled theirs (0.0051 to 0.0111), so keys keep the peak step.
// `count` values at `data` into `out`, and their block scales into `scales` when the cache is quantized.
void encode_kv_values(const float* data, size_t count, uint16_t* out, uint16_t* scales, int bits, size_t block,
                      bool values) {
    if (!bits) {
        std::transform(data, data + count, out, f32_to_bf16);
        return;
    }
    const float top = static_cast<float>((1 << (bits - 1)) - 1);
    // Test-only: INKLING2_TEST_KV_FIT=0 keeps the peak step everywhere, 1 fits key rows too.
    static const int fit_mode = [] {
        const char* text = std::getenv("INKLING2_TEST_KV_FIT");
        return text ? std::atoi(text) : -1;
    }();
    const bool fit = bits <= 4 && fit_mode != 0 && (values || fit_mode == 1);
    const long long blocks = static_cast<long long>(count / block);
    // Blocks are independent; a prefill block has thousands of them.
#pragma omp parallel for schedule(static) if (blocks >= 2048)
    for (long long index = 0; index < blocks; ++index) {
        const size_t at = static_cast<size_t>(index) * block;
        const float* x = data + at;
        float peak = 0;
        for (size_t j = 0; j < block; ++j) peak = std::max(peak, std::fabs(x[j]));
        uint16_t packed = f32_to_bf16(peak / top);
        if (fit && peak > 0) {
            // A block's peak is a few times its typical value, so at few bits a smaller step that clips the
            // peak costs less than it saves on the rest.
            float best = std::numeric_limits<float>::infinity();
            for (int step = 0; step <= 12; ++step) {
                const uint16_t candidate = f32_to_bf16(peak / top * (1.0f - 0.05f * static_cast<float>(step)));
                const float scale = bf16_to_f32(candidate);
                float error = 0;
                for (size_t j = 0; j < block; ++j) {
                    const float miss = x[j] - std::clamp(std::nearbyint(x[j] / scale), -top, top) * scale;
                    error += miss * miss;
                }
                if (error < best) {
                    best = error;
                    packed = candidate;
                }
            }
        }
        const float scale = bf16_to_f32(packed);
        scales[at / block] = packed;
        for (size_t j = 0; j < block; ++j)
            out[at + j] = f32_to_bf16(
                scale > 0 ? std::clamp(std::nearbyint(x[j] / scale), -top, top) * scale : 0.0f);
    }
}

void encode_kv(const Rows& rows, std::vector<uint16_t>& out, std::vector<uint16_t>& scales, int bits, size_t block,
               bool values) {
    out.resize(rows.data.size());
    scales.clear();
    if (bits) scales.resize(rows.data.size() / block);
    encode_kv_values(rows.data.data(), rows.data.size(), out.data(), scales.data(), bits, block, values);
}

}  // namespace

struct Inkling2Host::Impl {
    GgufFile file;
    std::unique_ptr<Inkling2ExpertProjector> expert_projector;
    size_t capacity, pos = 0;
    uint64_t sequence = 0;
    float eps, qk_clip, rel_clip, log_floor, alpha, route_scale, gate_cap, up_cap, logit_cap;
    std::vector<Layer> weights;
    std::array<VisitCache, visits> cache;
    KvQuant kv;
    bool kv_scales = false;  // the cache keeps the scales beside its rows
    std::unique_ptr<PendingBlock> tentative;
    Projection lm_head;
    std::vector<float> embedding_norm, out_norm, out_query;

    explicit Impl(const std::string& path, size_t context, std::unique_ptr<Inkling2ExpertProjector> projector)
        : file(path), expert_projector(std::move(projector)), capacity(context) {
        kv = kv_quant_override();
        if (!kv.forced && expert_projector) {
            const auto bits = expert_projector->kv_cache_bits();
            kv.key_bits = bits[0];
            kv.value_bits = bits[1];
        }
        kv_scales = kv.key_bits && kv.value_bits && kv.block == kv_scale_block;
        if (const auto bits = expert_projector ? expert_projector->kv_cache_bits() : std::array<int, 2>{0, 0};
            bits[0] && (!kv_scales || kv.key_bits > bits[0] || kv.value_bits > bits[1]))
            fail("this kernel set reads a quantized K/V cache with 32-value scale blocks and its own code widths");
        const std::string arch = "inkling2_loop";
        if (file.kv_str("general.architecture") != arch) fail("expected a fixed-loop Inkling 2 Mini GGUF");
        const auto key = [&](const char* name) { return arch + "." + name; };
        const std::pair<const char*, uint64_t> fixed[] = {
            {"block_count", layers}, {"embedding_length", hidden}, {"expert_feed_forward_length", ff},
            {"expert_count", experts}, {"expert_used_count", top}, {"attention.key_length", dim},
            {"attention.value_length", dim}, {"attention.relative_length", rel_dim},
            {"attention.relative_extent", extent}, {"attention.sliding_window", window},
            {"shortconv.l_cache", taps}, {"attn_res.block_size", block_size}, {"loop.start", core_start},
            {"loop.end", core_end}, {"loop.count", passes}, {"loop.gate_rank", rank},
            {"loop.varying", 0}, {"vocab_size", padded_vocab}, {"vocab_size_unpadded", vocab},
            {"context_length", max_context}, {"rope.dimension_count", 0},
        };
        for (const auto& [name, expected] : fixed)
            if (file.kv_u64(key(name)) != expected) fail("unsupported " + key(name));
        const auto head_counts = [&](const char* name, uint32_t count) {
            if (file.kv_u32_array(key(name)) != std::vector<uint32_t>(layers, count))
                fail("unsupported " + key(name));
        };
        head_counts("attention.head_count", heads);
        head_counts("attention.head_count_kv", kv_heads);
        const auto pattern = file.kv_u32_array(key("attention.sliding_window_pattern"));
        if (pattern.size() != layers) fail("invalid sliding-window pattern length");
        for (size_t l = 0; l < layers; ++l)
            if (pattern[l] != static_cast<uint32_t>(l % block_size != block_size - 1))
                fail("unsupported sliding-window pattern");
        if (!capacity || capacity > max_context) fail("invalid context capacity");
        const auto coefficient = [&](const char* name) {
            const float value = static_cast<float>(file.kv_float(key(name)));
            if (!std::isfinite(value) || value <= 0) fail("invalid " + key(name));
            return value;
        };
        eps = coefficient("attention.layer_norm_rms_epsilon");
        qk_clip = coefficient("attention.qk_clip");
        rel_clip = coefficient("attention.relative_clip");
        log_floor = static_cast<float>(file.kv_u64(key("attention.log_scale_floor")));
        if (log_floor <= 0) fail("invalid log scale floor");
        alpha = coefficient("attention.log_scale_alpha");
        route_scale = coefficient("expert_weights_scale");
        gate_cap = coefficient("activation.situ_beta");
        up_cap = coefficient("activation.situ_linear_beta");
        logit_cap = coefficient("final_logit_softcapping");
        checked_tensor(file, "token_embd.weight", {hidden, padded_vocab});
        embedding_norm = load_small(file, "token_embd_norm.weight", {hidden});
        out_norm = load_small(file, "output_norm.weight", {hidden});
        out_query = load_small(file, "output_res_query.weight", {hidden});
        lm_head = Projection(file, "output.weight", hidden, padded_vocab);
        weights.reserve(layers);
        for (size_t l = 0; l < layers; ++l) {
            const auto& layer = weights.emplace_back(file, l);
            if (expert_projector && (!layer.gate_up.expert_scales.empty() || !layer.down.expert_scales.empty()))
                fail("NVFP4 experts currently require the host route");
        }
    }

    Rows layer(size_t i, size_t visit, const Rows& x, std::vector<Rows>& blocks,
               const std::vector<Rows>& previous, const Rows& previous_end,
               const VisitCache& state, Pending& next, bool verify) {
        const Layer& l = weights[i];
        // Test-only: INKLING2_TEST_NO_WARM=1 leaves the next host stages' weights to be read when they are used.
        static const bool warm_weights = std::getenv("INKLING2_TEST_NO_WARM") == nullptr;
        auto inputs = i ? mix(blocks, x, l.attn_query, eps) : std::vector<Rows>{x};
        std::vector<Rows> messages;
        if (previous_end.width) messages = mix(previous, previous_end, l.msg_query, eps);
        // Match singleton target projections during batched verification on the aligned image.
        // Wider passes use the block arithmetic of prefill.
        const bool verify_dense = verify && x.count() > 1 && x.count() <= Inkling2Host::verify_limit &&
                                  expert_projector && expert_projector->aligned_attention_chunks();
        const bool singleton = expert_projector && expert_projector->singleton_attention_available();
        const bool match_singleton = singleton && verify_dense;
        const bool dense = (x.count() > 1 || singleton) && (!verify_dense || match_singleton) &&
                           expert_projector && expert_projector->dense_attention_available();
        const auto host_projection = [verify_dense](const Projection& projection, const Rows& rows) {
            if (!verify_dense) return projection.apply(rows);
            Rows result(rows.count(), projection.outputs);
            Rows singleton(1, rows.width);
            for (size_t token = 0; token < rows.count(); ++token) {
                std::copy_n(rows[token], rows.width, singleton[0]);
                const auto projected = projection.apply(singleton);
                std::copy_n(projected[0], result.width, result[token]);
            }
            return result;
        };
        const bool shared_input = l.sliding && messages.empty();
        // Test-only: INKLING2_TEST_DEVICE_CONTROLLER=1 runs a block's loop controllers on the device.
        static const bool on_device_controllers = std::getenv("INKLING2_TEST_DEVICE_CONTROLLER") != nullptr;
        const bool device_controllers = on_device_controllers && !messages.empty() &&
                                        x.count() >= device_controller_rows && expert_projector;
        std::array<Rows, 3> controlled;
        bool controlled_on_device = false;
        if (device_controllers) {
            std::array<const float*, 3> sources{}, notes{};
            std::array<float*, 3> outputs{};
            for (size_t n = 0; n < controlled.size(); ++n) {
                controlled[n] = Rows(x.count(), hidden);
                sources[n] = inputs[l.sliding ? 0 : n].data.data();
                notes[n] = messages[n].data.data();
                outputs[n] = controlled[n].data.data();
            }
            controlled_on_device = expert_projector->apply_loop_controllers(
                file, i, 0, controlled.size(), x.count(), eps, sources.data(), notes.data(), outputs.data());
        }
        const auto normalized_input = [&](size_t n) {
            Rows u;
            if (controlled_on_device) {
                u = std::move(controlled[n]);
            } else {
                // A block's rows are copied on the threads; the controller and the norm work on the copy.
                const Rows& source = inputs[l.sliding ? 0 : n];
                u = Rows(source.count(), source.width, Rows::Raw{});
                const long long rows = static_cast<long long>(source.count());
#pragma omp parallel for schedule(static) if (rows >= 64)
                for (long long row = 0; row < rows; ++row)
                    std::copy_n(source[static_cast<size_t>(row)], source.width, u[static_cast<size_t>(row)]);
                if (!messages.empty()) l.controller[n].apply(u, messages[n], eps);
            }
            norm(u, eps, l.attn_norm[n]);
            return u;
        };
        next.conv = state.conv;
        const auto tape = [&](size_t leg) { return verify ? &next.conv_inputs[leg] : nullptr; };
        // A decode row's three looped inputs on three threads: each controller reads its own megabyte of weights
        // and is bound by that read, and the three are independent. The same rows as one after the other.
        // Test-only: INKLING2_TEST_SERIAL_CONTROLLERS=1 keeps them in turn.
        static const bool serial_controllers = std::getenv("INKLING2_TEST_SERIAL_CONTROLLERS") != nullptr;
        std::array<Rows, 3> early;
        const bool early_inputs = dense && x.count() == 1 && !shared_input && !messages.empty() && !controlled_on_device &&
                                  !serial_controllers;
        if (early_inputs) {
#pragma omp parallel for schedule(static, 1) num_threads(3)
            for (int n = 0; n < 3; ++n) early[static_cast<size_t>(n)] = normalized_input(static_cast<size_t>(n));
        }
        const Rows q_input = early_inputs ? std::move(early[0]) : normalized_input(0);
        Rows q, k, v, r, sinks, gate;
        bool projected_inputs = dense;
        // The clip, the temperature and the value norm of rows [first, first + rows).
        const auto finish_rows = [&](size_t first, size_t rows) {
            const long long post_rows = static_cast<long long>(rows);
#pragma omp parallel for schedule(static) if (post_rows >= 64)
            for (long long post_row = 0; post_row < post_rows; ++post_row) {
                const size_t t = first + static_cast<size_t>(post_row);
                const float tau = l.sliding ? 1.0f :
                    1.0f + alpha * std::log(std::max(1.0f, static_cast<float>(pos + t + 1) / log_floor));
                for (size_t h = 0; h < heads; ++h) {
                    clip(q[t] + h * dim, dim, qk_clip, l.q_clip.data() + h * dim);
                    clip(r[t] + h * rel_dim, rel_dim, rel_clip, l.rel_clip.data() + h * rel_dim);
                    for (size_t j = 0; j < dim; ++j) q[t][h * dim + j] *= tau;
                    for (size_t j = 0; j < rel_dim; ++j) r[t][h * rel_dim + j] *= tau;
                }
                for (size_t h = 0; h < kv_heads; ++h) {
                    clip(k[t] + h * dim, dim, qk_clip);
                    rms(v[t] + h * dim, dim, eps);
                }
            }
        };
        // Set when the projector ran the per-row work above behind its launches.
        bool rows_finished = false;
        if (dense) {
            const size_t count = x.count();
            Rows k_input, v_input;
            if (early_inputs) {
                k_input = std::move(early[1]);
                v_input = std::move(early[2]);
            } else if (!shared_input) {
                k_input = normalized_input(1);
                v_input = normalized_input(2);
            }
            // The projections write every value.
            q = Rows(count, q_width, Rows::Raw{});
            k = Rows(count, kv_width, Rows::Raw{});
            v = Rows(count, kv_width, Rows::Raw{});
            r = Rows(count, heads * rel_dim, Rows::Raw{});
            sinks = Rows(count, heads, Rows::Raw{});
            gate = Rows(count, q_width, Rows::Raw{});
            const float* q_data = q_input.data.data();
            const std::array<const float*, 3> normalized{q_data,
                shared_input ? q_data : k_input.data.data(), shared_input ? q_data : v_input.data.data()};
            const size_t batch = shared_input ? expert_projector->singleton_rows() : 0;
            if (match_singleton && batch > 1) {
                for (size_t t = 0; t < count; t += batch) {
                    const size_t n = std::min(batch, count - t);
                    if (!expert_projector->project_attention_inputs_rows(file, i, n, normalized[0] + t * hidden,
                            {q[t], k[t], v[t], r[t], sinks[t], gate[t]}))
                        fail("singleton verification input projection is unavailable");
                }
            } else if (match_singleton) {
                for (size_t t = 0; t < count; ++t) {
                    const std::array<const float*, 3> row{normalized[0] + t * hidden,
                        normalized[1] + t * hidden, normalized[2] + t * hidden};
                    if (!expert_projector->project_attention_inputs(file, i, 1, row,
                            {q[t], k[t], v[t], r[t], sinks[t], gate[t]}))
                        fail("singleton verification input projection is unavailable");
                }
            } else {
                std::array<Rows, 3> coarse;
                auto sources = normalized;
                if ((bfp_act_mask() & 4) && count >= 16) {
                    coarse[0] = q_input;
                    if (!shared_input) {
                        coarse[1] = k_input;
                        coarse[2] = v_input;
                    }
                    for (size_t leg = 0; leg < 3; ++leg) {
                        bfp_round(coarse[leg].data.data(), coarse[leg].data.size());
                        sources[leg] = coarse[shared_input ? 0 : leg].data.data();
                    }
                }
                // A prefill chunk: the projector hands back the rows of each of its launches while the next one is
                // on the device, and the host convolves, clips and quantizes them then. The convolution carries its
                // history from one run of rows to the next, so the rows are those of one pass over the chunk.
                Rows k_taps, v_taps;  // read by the row work during the projection below
                if (!verify && count > attention_block) {
                    k_taps = l.conv[0].dynamic_taps(l.sliding ? nullptr : &k_input);
                    v_taps = l.conv[1].dynamic_taps(l.sliding ? nullptr : &v_input);
                    next.key.resize(count * kv_width);
                    next.value.resize(count * kv_width);
                    next.key_scale.assign(kv.key_bits ? count * kv_width / kv.block : 0, 0);
                    next.value_scale.assign(kv.value_bits ? count * kv_width / kv.block : 0, 0);
                    rows_finished = expert_projector->after_dense_rows([&](size_t first, size_t rows) {
                        l.conv[0].run_rows(k[first], rows, kv_width, l.sliding ? nullptr : k_taps[first], next.conv[0]);
                        l.conv[1].run_rows(v[first], rows, kv_width, l.sliding ? nullptr : v_taps[first], next.conv[1]);
                        finish_rows(first, rows);
                        const size_t scale_at = first * kv_width / kv.block;
                        encode_kv_values(k[first], rows * kv_width, next.key.data() + first * kv_width,
                                         kv.key_bits ? next.key_scale.data() + scale_at : nullptr, kv.key_bits, kv.block,
                                         false);
                        encode_kv_values(v[first], rows * kv_width, next.value.data() + first * kv_width,
                                         kv.value_bits ? next.value_scale.data() + scale_at : nullptr, kv.value_bits,
                                         kv.block, true);
                    });
                }
                if (!expert_projector->project_attention_inputs(file, i, count, sources,
                        {q.data.data(), k.data.data(), v.data.data(), r.data.data(), sinks.data.data(), gate.data.data()}))
                    fail("dense attention input projection is unavailable");
            }
            if (!rows_finished) {
                k = l.conv[0].run(std::move(k), l.sliding ? nullptr : &k_input, next.conv[0], tape(0));
                v = l.conv[1].run(std::move(v), l.sliding ? nullptr : &v_input, next.conv[1], tape(1));
            }
        } else {
            const Rows k_input = shared_input ? Rows{} : normalized_input(1);
            const Rows v_input = shared_input ? Rows{} : normalized_input(2);
            const Rows& k_source = shared_input ? q_input : k_input;
            const Rows& v_source = shared_input ? q_input : v_input;
            projected_inputs = (x.count() == 1 || verify_dense) && l.project_host_attention_inputs(
                {q_input[0], k_source[0], v_source[0]}, x.count(), {&q, &k, &v, &r, &sinks, &gate});
            if (!projected_inputs) {
                q = host_projection(l.qkv[0], q_input);
                k = host_projection(l.qkv[1], k_source);
                v = host_projection(l.qkv[2], v_source);
                r = host_projection(l.relative, q_input);
            }
            k = l.conv[0].run(std::move(k), l.sliding ? nullptr : &k_source, next.conv[0], tape(0));
            v = l.conv[1].run(std::move(v), l.sliding ? nullptr : &v_source, next.conv[1], tape(1));
        }
        if (!rows_finished) {
            finish_rows(0, x.count());
            encode_kv(k, next.key, next.key_scale, kv.key_bits, kv.block, false);
            encode_kv(v, next.value, next.value_scale, kv.value_bits, kv.block, true);
        }
        if (!projected_inputs) sinks = host_projection(l.sink, q_input);
        Rows a;
        // A decode row whose projections are on the device: the projector may run the attention and the gated
        // output projection in one launch (project_attention_gated), from the gate factors.
        const bool gated_row = expert_projector && dense && projected_inputs && x.count() == 1 && !match_singleton &&
                               expert_projector->gated_attention();
        bool gated_done = false;
        Rows attention_output;
        std::vector<float> factors;
        if (gated_row) {
            // Eight at a time: the route rounds the factors to BF16, and a scalar exp for each was 15-30 us a visit.
            factors.resize(gate.data.size());
            size_t j = 0;
#ifdef __AVX2__
            const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
            for (; j + 8 <= factors.size(); j += 8) {
                const __m256 e = exp8(_mm256_xor_ps(_mm256_loadu_ps(gate.data.data() + j), sign));
                _mm256_storeu_ps(factors.data() + j, _mm256_div_ps(one, _mm256_add_ps(one, e)));
            }
#endif
            for (; j < factors.size(); ++j) factors[j] = sigmoid(gate.data[j]);
            attention_output = Rows(1, hidden, Rows::Raw{});
        }
        if (expert_projector) {
            // A prefill chunk longer than an attention block attends a block at a time. The K and V rows of the
            // chunk's earlier blocks go into this visit's cache first, so each block is the view a separate
            // prefill call would have built; the chunk commits the same rows again at its end.
            const size_t step = !verify && x.count() > attention_block ? attention_block : x.count();
            const bool iq4 = l.gate_up.file->tensor(l.gate_up.name).type == GgufFile::Type::IQ4_NL;
            // Block t's view; the keys of the block before it go into the visit's cache first.
            const auto view_at = [&](size_t t) {
                const size_t rows = std::min(step, x.count() - t);
                if (t) publish_keys(visit, next, l.sliding ? std::min(window, capacity) : 0, t - step, step);
                return Inkling2AttentionView{i, pos + t, rows, state.ring, l.sliding ? window : 0,
                    q[t], r[t], sinks[t], l.rel_bias.data(),
                    state.key.data(), state.value.data(), next.key.data() + t * kv_width,
                    next.value.data() + t * kv_width, iq4, visit, sequence,
                    &state.key, state.key.can_retire_keys() ? CachedKvRows::retire_key_rows : nullptr,
                    kv_scales ? state.key_scale.data() : nullptr, kv_scales ? state.value_scale.data() : nullptr,
                    kv_scales ? next.key_scale.data() + t * kv_scale_width : nullptr,
                    kv_scales ? next.value_scale.data() + t * kv_scale_width : nullptr};
            };
            // A chunk's blocks in one call where the projector overlaps their packing with the launches.
            bool blocks_done = false;
            if (step != x.count()) {
                Rows all(x.count(), q_width, Rows::Raw{});
                blocks_done = expert_projector->project_attention_blocks(
                    (x.count() + step - 1) / step, [&](size_t b) { return view_at(b * step); },
                    [&](size_t b, std::vector<float>&& part) {
                        const size_t rows = std::min(step, x.count() - b * step);
                        if (part.size() != rows * q_width) fail("chunked prefill needs attention on the NPU for every block");
                        std::copy(part.begin(), part.end(), all[b * step]);
                    });
                if (blocks_done) a = std::move(all);
            }
            for (size_t t = 0; t < x.count() && !blocks_done; t += step) {
                const size_t rows = std::min(step, x.count() - t);
                std::vector<float> part;
                if (gated_row) {
                    // A decode row: the router and this visit's last controller are next on the host.
                    if (warm_weights)
                        expert_projector->while_waiting([&l, looped = !messages.empty()] {
                            if (looped) l.controller[3].touch_weights();
                            touch(l.router);
                        });
                    gated_done = expert_projector->project_attention_gated(view_at(t), factors.data(), file, i,
                                                                           attention_output.data.data(), part);
                    if (gated_done) break;
                } else {
                    part = expert_projector->project_attention(view_at(t));
                }
                if (step == x.count()) {
                    a.data = std::move(part);
                    break;
                }
                if (part.size() != rows * q_width) fail("chunked prefill needs attention on the NPU for every block");
                a.data.insert(a.data.end(), part.begin(), part.end());
            }
        }
        if (gated_done) {
            // attention_output holds the projection.
        } else if (a.data.empty()) {
            if (state.key.keys_retired()) fail("the NPU owns archived attention keys");
            a = attend(l, q, r, sinks, pos, state, next);
        } else {
            a.width = q_width;
            if (a.data.size() != x.count() * q_width) fail("unexpected attention output shape");
        }
        if (!projected_inputs) gate = host_projection(l.gate, q_input);
        const long long gated = static_cast<long long>(a.data.size());
        if (gated_row) {
            for (long long j = 0; j < gated; ++j) a.data[j] *= factors[static_cast<size_t>(j)];
        } else {
#pragma omp parallel for schedule(static) if (gated >= 65536)
            for (long long j = 0; j < gated; ++j) a.data[j] *= sigmoid(gate.data[j]);
        }
        if (gated_done) {
            // One launch did both.
        } else if (dense) {
            attention_output = Rows(x.count(), hidden, Rows::Raw{});
            const size_t batch = match_singleton ? expert_projector->singleton_rows() : 0;
            if (batch > 1) {
                for (size_t t = 0; t < x.count(); t += batch)
                    if (!expert_projector->project_attention_output_rows(file, i, std::min(batch, x.count() - t), a[t],
                                                                         attention_output[t]))
                        fail("singleton verification output projection is unavailable");
            } else if (match_singleton) {
                for (size_t t = 0; t < x.count(); ++t)
                    if (!expert_projector->project_attention_output(file, i, 1, a[t], attention_output[t]))
                        fail("singleton verification output projection is unavailable");
            } else {
                if ((bfp_act_mask() & 8) && x.count() >= 16) bfp_round(a.data.data(), a.data.size());
                // A decode row: the router and this visit's last controller are next on the host (a gated row
                // has touched them behind its attention launch).
                if (x.count() == 1 && warm_weights && !gated_row)
                    expert_projector->while_waiting([&l, looped = !messages.empty()] {
                        if (looped) l.controller[3].touch_weights();
                        touch(l.router);
                    });
                if (!expert_projector->project_attention_output(file, i, x.count(), a.data.data(),
                                                                attention_output.data.data()))
                    fail("dense attention output projection is unavailable");
            }
        } else {
            attention_output = host_projection(l.output, a);
        }
        a = l.conv[2].run(std::move(attention_output), nullptr, next.conv[2], tape(2));
        if (i % block_size == 0) blocks.push_back(x);
        else add_rows(a, x);
        Rows f = std::move(mix(blocks, a, l.ffn_query, eps).front());
        if (!messages.empty()) {
            const float* source = f.data.data();
            const float* note = messages[3].data.data();
            float* output = f.data.data();
            bool on_device = false;
            if (device_controllers)
                on_device = expert_projector->apply_loop_controllers(file, i, 3, 1, f.count(), eps, &source, &note, &output);
            if (!on_device) l.controller[3].apply(f, messages[3], eps);
        }
        norm(f, eps, l.ffn_norm);
        // Verify rows take the one-row fused expert launch of decode, row by row: the same bits as decode, and
        // no switch to the grouped image (two context entries a visit). INKLING2_TEST_GROUPED_VERIFY keeps the
        // grouped fused launch for IQ4_NL layers.
        static const bool grouped_verify = std::getenv("INKLING2_TEST_GROUPED_VERIFY") != nullptr;
        if (match_singleton && (!grouped_verify || l.gate_up.file->tensor(l.gate_up.name).type == GgufFile::Type::Q8_0)) {
            Rows projected(f.count(), hidden), row(1, hidden);
            for (size_t t = 0; t < f.count(); ++t) {
                std::copy_n(f[t], hidden, row[0]);
                const auto result = l.moe(row, route_scale, gate_cap, up_cap, i, expert_projector.get());
                std::copy_n(result[0], hidden, projected[t]);
            }
            f = std::move(projected);
        } else {
            // A decode row: the controllers of the next visit's inputs follow the expert launch.
            if (x.count() == 1 && expert_projector && warm_weights && visit + 1 < visits) {
                const size_t span = core_end - core_start, at = visit + 1;
                const bool looped = at >= core_start + span && at < core_start + passes * span;
                if (looped) {
                    const Layer& after = weights[core_start + (at - core_start) % span];
                    expert_projector->while_waiting([&after] {
                        for (size_t n = 0; n < 3; ++n) after.controller[n].touch_weights();
                    });
                }
            }
            f = l.moe(f, route_scale, gate_cap, up_cap, i, expert_projector.get(), verify_dense);
        }
        f = l.conv[3].run(std::move(f), nullptr, next.conv[3], tape(3));
        add_rows(a, f);
        return a;
    }

    Rows embed(const std::vector<int>& ids) const {
        if (ids.empty() || ids.size() > capacity - pos) fail("token block exceeds context capacity");
        for (int id : ids)
            if (id < 0 || static_cast<size_t>(id) >= vocab) fail("token ID outside the model vocabulary");
        Rows x(ids.size(), hidden);
        for (size_t t = 0; t < ids.size(); ++t)
            file.embed_row("token_embd.weight", static_cast<size_t>(ids[t]), hidden, x[t]);
        norm(x, eps, embedding_norm);
        return x;
    }

    void require_idle() const {
        if (tentative) fail("a verify pass is pending");
    }

    std::vector<float> append(const std::vector<int>& ids, bool want_logits, const VisitObserver& observe,
                              std::vector<float>* draft_features) {
        require_idle();
        return append_rows(embed(ids), want_logits, observe, false, draft_features);
    }

    std::vector<float> append_embeddings(std::vector<float> embeddings, bool want_logits,
                                         const VisitObserver& observe, std::vector<float>* draft_features) {
        require_idle();
        if (embeddings.empty() || embeddings.size() % hidden) fail("invalid image embedding shape");
        if (embeddings.size() / hidden > capacity - pos) fail("image embeddings exceed context capacity");
        for (float value : embeddings)
            if (!std::isfinite(value)) fail("nonfinite image embedding");
        Rows x;
        x.width = hidden;
        x.data = std::move(embeddings);
        return append_rows(std::move(x), want_logits, observe, false, draft_features);
    }

    std::vector<float> verify(const std::vector<int>& ids, std::vector<float>* draft_features) {
        require_idle();
        if (ids.empty() || ids.size() > wide_verify_limit) fail("invalid verify block width");
        return append_rows(embed(ids), true, {}, true, draft_features);
    }

    std::vector<float> logits_for(const Rows& normalized) const {
        std::vector<float> logits;
        if (expert_projector) {
            for (size_t row = 0; row < normalized.count();) {
                std::vector<float> part;
                if (row + 1 < normalized.count())
                    part = expert_projector->project_logits_pair(file, normalized[row]);
                size_t count = 2;
                if (part.empty()) {
                    part = expert_projector->project_logits(file, normalized[row]);
                    count = 1;
                }
                if (part.empty() && row == 0) break;  // this projector leaves the head on the host
                if (part.size() != count * vocab) fail("unexpected output vocabulary size");
                if (normalized.count() == 1) logits = std::move(part);
                else logits.insert(logits.end(), part.begin(), part.end());
                row += count;
            }
        }
        if (logits.empty()) logits = lm_head.apply(normalized, 0, vocab).data;
#ifdef __AVX2__
        // The vocabulary's soft cap: 0.7 ms a token with libm's tanh. Every logit goes through the vector tanh,
        // the last few of the array in a padded group, so a row's bits do not depend on how many rows follow it.
        const __m256 cap = _mm256_set1_ps(logit_cap);
        size_t done = 0;
        for (; done + 8 <= logits.size(); done += 8)
            _mm256_storeu_ps(logits.data() + done,
                             _mm256_mul_ps(cap, tanh8(_mm256_div_ps(_mm256_loadu_ps(logits.data() + done), cap))));
        if (done < logits.size()) {
            alignas(32) float last[8] = {};
            std::copy(logits.begin() + static_cast<std::ptrdiff_t>(done), logits.end(), last);
            _mm256_store_ps(last, _mm256_mul_ps(cap, tanh8(_mm256_div_ps(_mm256_load_ps(last), cap))));
            std::copy_n(last, logits.size() - done, logits.begin() + static_cast<std::ptrdiff_t>(done));
        }
#else
        for (float& score : logits) score = softcap(score, logit_cap);
#endif
        return logits;
    }

    // Test-only: INKLING2_TEST_PAD_CONTEXT=<positions> repeats the committed K/V rows up to that position
    // before the first single-row or verify pass, so decode and verify at a long context can be timed and
    // compared after a short prefill. The logits after it are not the model's.
    void pad_context() {
        static const size_t target = [] {
            const char* text = std::getenv("INKLING2_TEST_PAD_CONTEXT");
            return text ? static_cast<size_t>(std::strtoull(text, nullptr, 10)) : size_t{0};
        }();
        if (pos >= target || !pos) return;
        if (target >= capacity) fail("INKLING2_TEST_PAD_CONTEXT must leave room in the context");
        for (auto& c : cache) {
            if (c.ring) {
                if (pos < c.ring) fail("INKLING2_TEST_PAD_CONTEXT needs a prefix of at least the window");
                continue;
            }
            const auto repeat = [&](uint16_t* rows, size_t width) {
                for (size_t p = pos; p < target; ++p)
                    std::copy_n(rows + ((p - pos) % pos) * width, width, rows + p * width);
            };
            for (auto* lanes : {&c.key, &c.value}) {
                lanes->prepare(target * kv_width, capacity * kv_width);
                lanes->resize(target * kv_width);
                repeat(lanes->data(), kv_width);
            }
            if (kv_scales)
                for (auto* scales : {&c.key_scale, &c.value_scale}) {
                    scales->resize(target * kv_scale_width);
                    repeat(scales->data(), kv_scale_width);
                }
        }
        pos = target;
    }

    std::vector<float> append_rows(Rows x, bool want_logits, const VisitObserver& observe, bool verify,
                                   std::vector<float>* draft_features) {
        const inkling2_cpu::row_pool::Release release_arrays;
        const size_t count = x.count();
        if (count == 1 || verify) pad_context();
        constexpr std::array<size_t, 3> tap_visits{5, 23, 41};
        static_assert(visits == 48);
        static_assert(draft_feature_width == (tap_visits.size() + 1) * hidden);
        std::vector<float> features;
        if (draft_features) features.resize(count * draft_feature_width);
        const auto capture = [&](size_t tap, const Rows& rows) {
            for (size_t row = 0; row < count; ++row)
                std::copy_n(rows[row], hidden, features.data() + row * draft_feature_width + tap * hidden);
        };
        std::vector<Rows> blocks, previous;
        Rows previous_end;
        PendingBlock pending;
        pending.rows = count;
        size_t visit = 0, tap = 0;
        const auto advance = [&](size_t i) {
            if (draft_features && tap < tap_visits.size() && visit == tap_visits[tap]) capture(tap++, x);
            pending.rings[visit] = weights[i].sliding ? std::min(window, capacity) : 0;
            x = layer(i, visit, x, blocks, previous, previous_end, cache[visit], pending.states[visit], verify);
            if (observe) observe(visit, i, x.data);
            ++visit;
        };
        for (size_t i = 0; i < core_start; ++i) advance(i);
        const Rows prelude = x;
        const auto prelude_blocks = blocks;
        for (size_t pass = 0; pass < passes; ++pass) {
            x = prelude;
            blocks = prelude_blocks;
            for (size_t i = core_start; i < core_end; ++i) advance(i);
            previous.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            previous_end = x;
        }
        previous.clear();
        previous_end = {};
        for (size_t i = core_end; i < layers; ++i) advance(i);

        std::vector<float> logits;
        if (verify || draft_features) {
            Rows all = std::move(mix(blocks, x, out_query, eps).front());
            norm(all, eps, out_norm);
            if (draft_features) capture(tap_visits.size(), all);
            if (verify || (want_logits && count == 1)) logits = logits_for(all);
            else if (want_logits) {
                Rows last(1, hidden);
                std::copy_n(all[count - 1], hidden, last[0]);
                logits = logits_for(last);
            }
        } else if (want_logits) {
            Rows last(1, hidden);
            std::copy_n(x[x.count() - 1], hidden, last[0]);
            std::vector<Rows> bank;
            for (const auto& b : blocks) {
                bank.emplace_back(1, hidden);
                std::copy_n(b[b.count() - 1], hidden, bank.back()[0]);
            }
            last = std::move(mix(bank, last, out_query, eps).front());
            norm(last, eps, out_norm);
            logits = logits_for(last);
        }
        if (verify) tentative = std::make_unique<PendingBlock>(std::move(pending));
        else commit(pending, count);
        if (draft_features) *draft_features = std::move(features);
        return logits;
    }

    // The K and V rows [first, first + count) of an uncommitted chunk, written where commit() will put them.
    void publish_keys(size_t visit, const Pending& next, size_t ring, size_t first, size_t count) {
        auto& c = cache[visit];
        c.ring = ring;
        const size_t limit = ring ? ring : capacity, end = pos + first + count;
        const size_t rows = ring ? std::min(ring, end) : end;
        for (auto* lanes : {&c.key, &c.value}) {
            lanes->prepare(rows * kv_width, limit * kv_width);
            lanes->resize(rows * kv_width);
        }
        if (kv_scales) {
            c.key_scale.resize(rows * kv_scale_width);
            c.value_scale.resize(rows * kv_scale_width);
        }
        for (size_t t = first; t < first + count; ++t) {
            const size_t offset = c.offset(pos + t);
            std::copy_n(next.key.data() + t * kv_width, kv_width, c.key.data() + offset);
            std::copy_n(next.value.data() + t * kv_width, kv_width, c.value.data() + offset);
            if (kv_scales) {
                const size_t at = offset / kv_scale_block;
                std::copy_n(next.key_scale.data() + t * kv_scale_width, kv_scale_width, c.key_scale.data() + at);
                std::copy_n(next.value_scale.data() + t * kv_scale_width, kv_scale_width, c.value_scale.data() + at);
            }
        }
    }

    void commit(PendingBlock& pending, size_t count) {
        // Reserve every visit before changing any sequence data. A failed block
        // leaves the previously committed position, KV and convolution state usable.
        for (size_t i = 0; i < visits; ++i) {
            auto& c = cache[i];
            const size_t limit = pending.rings[i] ? pending.rings[i] : capacity;
            const size_t required = std::min(limit, pos + count) * kv_width;
            for (auto* lanes : {&c.key, &c.value})
                lanes->prepare(required, limit * kv_width);
        }
        for (size_t i = 0; i < visits; ++i) {
            auto& c = cache[i];
            auto& next = pending.states[i];
            c.ring = pending.rings[i];
            const size_t rows = c.ring ? std::min(c.ring, pos + count) : pos + count;
            c.key.resize(rows * kv_width);
            c.value.resize(rows * kv_width);
            if (kv_scales) {
                c.key_scale.resize(rows * kv_scale_width);
                c.value_scale.resize(rows * kv_scale_width);
            }
            const size_t first = c.ring && count > c.ring ? count - c.ring : 0;
            for (size_t t = first; t < count; ++t) {
                const size_t offset = c.offset(pos + t);
                std::copy_n(next.key.data() + t * kv_width, kv_width, c.key.data() + offset);
                std::copy_n(next.value.data() + t * kv_width, kv_width, c.value.data() + offset);
                if (kv_scales) {
                    const size_t at = offset / kv_scale_block;
                    std::copy_n(next.key_scale.data() + t * kv_scale_width, kv_scale_width, c.key_scale.data() + at);
                    std::copy_n(next.value_scale.data() + t * kv_scale_width, kv_scale_width,
                                c.value_scale.data() + at);
                }
            }
            if (count < pending.rows) {
                const size_t take = std::min(count, taps - 1), keep = taps - 1 - take;
                for (size_t leg = 0; leg < next.conv.size(); ++leg) {
                    auto& dst = next.conv[leg];
                    const auto& old = c.conv[leg];
                    const size_t width = dst.size() / (taps - 1);
                    if (keep && !old.empty()) std::copy_n(old.end() - keep * width, keep * width, dst.begin());
                    else std::fill_n(dst.begin(), keep * width, 0.0f);
                    std::copy_n(next.conv_inputs[leg].begin() + (count - take) * width, take * width,
                                dst.begin() + keep * width);
                }
            }
            c.conv.swap(next.conv);
        }
        pos += count;
    }

    void accept(size_t count) {
        if (!tentative || count > tentative->rows) fail("invalid accepted verify prefix");
        if (count) commit(*tentative, count);
        tentative.reset();
    }
};

Inkling2Host::Inkling2Host(const std::string& gguf, size_t context,
                           std::unique_ptr<Inkling2ExpertProjector> expert_projector)
    : impl_(std::make_unique<Impl>(gguf, context, std::move(expert_projector))) {}
Inkling2Host::~Inkling2Host() = default;

std::vector<float> Inkling2Host::append(const std::vector<int>& ids, bool logits, const VisitObserver& observe,
                                      std::vector<float>* draft_features) {
    return impl_->append(ids, logits, observe, draft_features);
}

std::vector<float> Inkling2Host::append_embeddings(std::vector<float> embeddings, bool logits,
                                                   const VisitObserver& observe, std::vector<float>* draft_features) {
    return impl_->append_embeddings(std::move(embeddings), logits, observe, draft_features);
}

std::vector<float> Inkling2Host::verify(const std::vector<int>& ids, std::vector<float>* draft_features) {
    return impl_->verify(ids, draft_features);
}
void Inkling2Host::accept(size_t count) { impl_->accept(count); }

void Inkling2Host::reset() {
    impl_->tentative.reset();
    impl_->pos = 0;
    impl_->cache = {};
    ++impl_->sequence;
    if (impl_->expert_projector) impl_->expert_projector->reset_attention_cache(impl_->sequence);
}

size_t Inkling2Host::position() const { return impl_->pos; }
const GgufFile& Inkling2Host::weights() const { return impl_->file; }
bool Inkling2Host::block_experts_available() const {
    return impl_->expert_projector && impl_->expert_projector->block_experts_available();
}

}  // namespace open_qwen36
