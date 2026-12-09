// The 8-bit global KV cache of Gemma 4 E-series (G4E_KVBFP): its writer and its bfp16 block scorer.
// Format and reference: kvbfp.py. A core owns kNHL heads of ONE kv head; its window element is one
// 8-token block of that kv head; q is kept as bfp16 8x8 tiles (rows = local heads, unused rows zero).
#pragma once
#include "attn.h"

#if !ATTN_KVS || !(ATTN_KVS == 1 || (ATTN_KVB_ALIGN && ATTN_KVS == ATTN_KVH)) || ATTN_RB != 8
#error "attn_kvbfp.h: a window element is one 8-row block of one kv head, or of every kv head (ATTN_KVB_ALIGN), ATTN_RB 8"
#endif
#ifndef ATTN_KVB_SPLIT
#define ATTN_KVB_SPLIT 0
#endif
// ATTN_KVB_SPLIT n: each of n cores scores every head (the 8x8 multiply's rows) on every n-th block; the partial
// states are merged core to core and core 0 writes every head. Without it a core scores only its own heads.
#if ATTN_KVB_SPLIT
static_assert(kKVH == 1 && kNH <= 8, "attn_kvbfp.h ATTN_KVB_SPLIT: one kv head, at most 8 heads");
static constexpr unsigned kBH = kNH;
#else
static constexpr unsigned kBH = kNHL;
#endif
static_assert(kBH <= 8 && kNH % kKVH == 0 && (kNH / kKVH) % kBH == 0, "attn_kvbfp.h: a core's heads share one kv head");

static constexpr unsigned kBC = kHD / 8;            // 8-dim chunks of a row
static constexpr unsigned kRec = 2 * kHD + 16;      // record bytes, one kv head
static constexpr unsigned kRegion = 8 * (kHD + 8);  // block bytes of K (or V): kBC + 1 chunks of 64
static constexpr unsigned kOL = 8 * kBH;            // oacc floats a chunk: [local head][8 dims]
static constexpr unsigned kQT = kBC * 72;           // q tiles: kBC x 64 mantissas, then kBC x 8 exponents
static constexpr float kLog2e = 1.4426950408889634f;
static constexpr int32_t kMInit = -16384;           // the running max before the first block (log2 domain)

using acc64f = aie::accum<accfloat, 64>;
using bf64 = aie::vector<bfloat16, 64>;

static inline v64bfp16ebs8 kvb_bfp(const acc64f &a) { return ::to_v64bfp16ebs8((v64accfloat)a); }
static inline v8int8 kvb_exp(uint32_t lo, uint32_t hi) {
  const v2int32 x = {(int)lo, (int)hi};
  return (v8int8)x;
}
static inline v64bfp16ebs8 kvb_tile(const int8_t *m, v8int8 e) {
  v64bfp16ebs8 b;
  b.mantissa = aie::load_v<64>(m);
  b.exponent = e;
  return b;
}

// ---- the writer: one bf16 head row -> int8 mantissas over one row exponent (kvbfp.quant)
static inline uint8_t kvb_quant_row(const bfloat16 *__restrict x, int8_t *__restrict m) {
  aie::vector<int16, 32> emax = aie::zeros<int16, 32>();
  for (unsigned j = 0; j < kHD; j += 32) {
    const aie::vector<int16, 32> b = aie::load_v<32>(x + j).cast_to<int16>();
    emax = aie::max(emax, aie::bit_and(b, aie::broadcast<int16, 32>((int16)0x7FFF)));
  }
  int32_t E = aie::reduce_max(emax) >> 7;
  if (E < 7) {                                       // nothing above 2^-120: the row is zero
    for (unsigned j = 0; j < kHD; j += 64) aie::store_v(m + j, aie::zeros<int8, 64>());
    return (uint8_t)E;
  }
  for (int pass = 0; pass < 2; ++pass, ++E) {
    // 2^(133 - E) is exact in bf16, so the product is the value over the step, unrounded
    const int16_t fbits = (int16_t)((260 - E) << 7);
    const bfloat16 f = *(const bfloat16 *)&fbits;
    int32_t top = 0;
    for (unsigned j = 0; j < kHD; j += 32) {
      const aie::accum<accfloat, 32> p = aie::mul(aie::load_v<32>(x + j), f);
      const aie::vector<int32, 32> q = aie::to_fixed<int32>(p.to_vector<float>(), 0);
      top = aie::reduce_max(aie::max(q, top));
      aie::accum<acc32, 32> qa;
      qa.from_vector(q, 0);
      aie::store_v(m + j, qa.to_vector<int8>(0));
    }
    if (top <= 127) break;                           // a value rounded up to 128: one step coarser
  }
  return (uint8_t)E;
}

// k element e: attn_k's norm and rope, then the record's K half (kvh = e * kHPE + i)
static inline void kvb_k_impl(const float *__restrict ke, const bfloat16 *__restrict kn, const float *__restrict cs,
                              float *__restrict tmp, uint8_t *__restrict rec, int e) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  alignas(64) bfloat16 row[kHD];
  for (unsigned i = 0; i < kHPE; ++i) {
    uint8_t *r = rec + (e * kHPE + i) * kRec;
    norm_rope(ke + i * kHD, kn, cs, tmp);
    to_bf16_hd(tmp, row);
    const uint8_t E = kvb_quant_row(row, (int8_t *)r);
    ((uint32_t *)(r + kHD))[0] = E;                  // Ev (byte kHD + 1) is attn_v's, which runs after
    ((uint32_t *)(r + kHD))[1] = 0;
  }
}

static inline void kvb_v_impl(const float *__restrict ve, uint8_t *__restrict rec, int e) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  alignas(64) bfloat16 row[kHD];
  alignas(64) int8_t vm[kHD];
  for (unsigned i = 0; i < kHPE; ++i) {
    uint8_t *r = rec + (e * kHPE + i) * kRec;
#if ATTN_VNORM
    rms_to_bf16_hd(ve + i * kHD, row);
#else
    to_bf16_hd(ve + i * kHD, row);
#endif
    const uint8_t E = kvb_quant_row(row, vm);
    for (unsigned j = 0; j < kHD; j += 4) *(uint32_t *)(r + kHD + 8 + j) = *(const uint32_t *)(vm + j);   // 8-byte aligned
    r[kHD + 1] = E;
    ((uint32_t *)(r + 2 * kHD + 8))[0] = 0;
    ((uint32_t *)(r + 2 * kHD + 8))[1] = 0;
  }
}

// ---- q (t: HD floats of scratch, the core's oacc before init): this core's heads of q element e as int8 rows of the tiles over one exponent a head (byte r of the 8 after
// the mantissas; the same for every chunk, so the scorer loads it once), scaled into the log2 domain
static inline void kvb_q_impl(const float *__restrict qe, const bfloat16 *__restrict qn, const float *__restrict cs,
                              uint8_t *__restrict qa, float *__restrict t, int e, int h0) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  int8_t *qm = (int8_t *)qa;
  uint8_t *qx = qa + kBC * 64;
  if (e == 0) {
    for (unsigned j = 0; j < kBC * 64; j += 64) aie::store_v(qm + j, aie::zeros<int8, 64>());
    ((uint32_t *)qx)[0] = 0;
    ((uint32_t *)qx)[1] = 0;
  }
  alignas(64) bfloat16 row[kHD];
  alignas(64) int8_t mt[kHD];
  const bfloat16 sh = (bfloat16)(kScale * kLog2e), sl = (bfloat16)(kScale * kLog2e - (float)sh);
  for (unsigned i = 0; i < kHPE; ++i) {
    const int r = (int)(e * kHPE + i) - (ATTN_KVB_SPLIT ? 0 : h0);   // this head's row in the tiles
    if (r < 0 || r >= (int)kBH) continue;
    norm_rope(qe + i * kHD, qn, cs, t);
    for (unsigned j = 0; j < kHD; j += 32)
      aie::store_v(row + j, mac_vs<32>(aie::zeros<accfloat, 32>(), aie::load_v<32>(t + j), sh, sl).template to_vector<bfloat16>());
    qx[r] = kvb_quant_row(row, mt);
    for (unsigned c = 0; c < kBC; ++c) {
      ((uint32_t *)(qm + c * 64 + r * 8))[0] = ((const uint32_t *)(mt + c * 8))[0];
      ((uint32_t *)(qm + c * 64 + r * 8))[1] = ((const uint32_t *)(mt + c * 8))[1];
    }
  }
}

// ---- the scorer state: oacc [kBC][kBH][8] f32; ml = [row max int32 x 16 | l f32 x 16]
static inline void kvb_init_impl(float *__restrict oacc, float *__restrict ml) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned j = 0; j < kBC * kOL; j += 16) aie::store_v(oacc + j, aie::zeros<float, 16>());
  aie::store_v((int32_t *)ml, aie::broadcast<int32_t, 16>(kMInit));
  aie::store_v(ml + 16, aie::zeros<float, 16>());
}

// 2^(x - m) per lane, m an integer (bert_fused.h exp2_64): round by 1.5 * 2^23, a cubic for the fraction
static inline acc64f kvb_exp2(const acc64f &x, const aie::vector<int16, 64> &m) {
  const bf64 one = aie::broadcast<bfloat16, 64>(1.f);
  const acc64f t = aie::mac(x, one, aie::broadcast<bfloat16, 64>(12582912.f));
  const acc64f r = aie::mac(t, one, aie::broadcast<bfloat16, 64>(-12582912.f));
  const acc64f f = aie::sub(x, r);
  const aie::vector<int16, 64> n = aie::filter_even(t.to_vector<float>().cast_to<int16>(), 1);
  aie::accum<acc32, 64> n23;
  n23.from_vector(aie::max(aie::sub(n, m), (int16)-126), 23);
  const bf64 fh = f.to_vector<bfloat16>();
  const bfloat16 c1h = (bfloat16)0.69328289f, c1l = (bfloat16)(0.69328289f - (float)c1h);
  acc64f lo = aie::mul(fh, aie::broadcast<bfloat16, 64>(c1h));
  lo = aie::mac(lo, fh, aie::broadcast<bfloat16, 64>(c1l));
  lo = aie::mac(lo, one, one);
  acc64f hi = aie::mul(fh, aie::broadcast<bfloat16, 64>((bfloat16)0.05500855f));
  hi = aie::mac(hi, one, aie::broadcast<bfloat16, 64>((bfloat16)0.24221029f));
  const acc64f pf = aie::mac(lo, aie::mul(fh, fh).to_vector<bfloat16>(), hi.to_vector<bfloat16>());
  return aie::accum<acc32, 64>(::add((v64acc32)pf.cast_to<acc32>(), (v64acc32)n23)).cast_to<accfloat>();
}

// x * 2^d exactly (d <= 0 an integer per lane, as f32 bits): three bf16 parts carry all 24 bits
template <unsigned N>
static inline aie::vector<float, N> kvb_scale(const aie::vector<float, N> &x, const aie::vector<bfloat16, N> &f) {
  aie::accum<accfloat, N> w;
  w.from_vector(x);
  const aie::vector<bfloat16, N> wh = w.template to_vector<bfloat16>();
  const aie::accum<accfloat, N> rest = aie::sub(w, wh);
  const aie::vector<bfloat16, N> wm = rest.template to_vector<bfloat16>(), wl = aie::sub(rest, wm).template to_vector<bfloat16>();
  return aie::mac(aie::mac(aie::mul(wh, f), wm, f), wl, f).template to_vector<float>();
}

// per-row values (lanes 0..7) -> [row][8] over 64 lanes
template <typename T>
static inline aie::vector<T, 64> kvb_rows(const aie::vector<T, 16> &v) {
  aie::vector<T, 64> o;
  for (unsigned r = 0; r < 8; ++r) o.insert(r, aie::broadcast<T, 8>(v[r]));
  return o;
}

// One block of up to 8 keys: kt(c) / vt(c) the K / V 8x8 tiles of chunk c ([key][8 dims]), ekv[i * es] key
// i's [Ek | Ev << 8] word, n the leading keys that are real.
template <typename KT, typename VT>
static inline void kvb_attend(KT kt, VT vt, const uint32_t *__restrict ekv, unsigned es, unsigned n, const uint8_t *__restrict qa,
                              float *__restrict oacc, float *__restrict ml) {
  const int8_t *qm = (const int8_t *)qa;
  const uint32_t *qx = (const uint32_t *)(qa + kBC * 64);
  uint32_t k0 = 0, k1 = 0;
  alignas(64) float sc[16];
  for (unsigned i = 0; i < 8; ++i) {
    const uint32_t w = ekv[i * es];
    if (i < 4) k0 |= (w & 0xFF) << (8 * i); else k1 |= (w & 0xFF) << (8 * (i - 4));
    const int32_t ev = (int32_t)((w >> 8) & 0xFF) - 6;   // 2^(Ev - 133) as f32 bits
    ((int32_t *)sc)[i] = (ev < 1 ? 1 : ev) << 23;
  }
  const v8int8 kx = kvb_exp(k0, k1);
  // scores [head][key], log2 domain
  acc64f s0 = aie::zeros<accfloat, 64>(), s1 = s0, s2 = s0, s3 = s0;
  const v8int8 qe8 = kvb_exp(qx[0], qx[1]);
#ifndef KVB_QK_CHAINS
#define KVB_QK_CHAINS 2
#endif
#if KVB_QK_CHAINS == 2
  for (unsigned c = 0; c < kBC; c += 2) {
    s0 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64, qe8), kvb_tile(kt(c), kx), (v64accfloat)s0));
    s1 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64 + 64, qe8), kvb_tile(kt(c + 1), kx), (v64accfloat)s1));
  }
#else
  for (unsigned c = 0; c < kBC; c += 4) {
    s0 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64, qe8), kvb_tile(kt(c), kx), (v64accfloat)s0));
    s1 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64 + 64, qe8), kvb_tile(kt(c + 1), kx), (v64accfloat)s1));
    s2 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64 + 128, qe8), kvb_tile(kt(c + 2), kx), (v64accfloat)s2));
    s3 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64 + 192, qe8), kvb_tile(kt(c + 3), kx), (v64accfloat)s3));
  }
#endif
  acc64f sa = aie::add(aie::add(s0, s1), aie::add(s2, s3));
  alignas(64) static const int16_t kKey[64] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                               0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                               0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  const auto real = aie::lt(aie::load_v<64>(kKey), (int16)n);
  const aie::vector<float, 64> sv = aie::select(aie::broadcast<float, 64>(-16384.f), sa.to_vector<float>(), real);
  // row maxima as integers (bf16 maxima: they order negatives), and the exact rescale when they grow
  acc64f sx;
  sx.from_vector(sv);
  const bf64 sb = sx.to_vector<bfloat16>();
  const aie::vector<bfloat16, 32> t4 = aie::max(aie::filter_even(sb, 1), aie::filter_odd(sb, 1));
  const aie::vector<bfloat16, 16> t2 = aie::max(aie::filter_even(t4, 1), aie::filter_odd(t4, 1));
  const aie::vector<bfloat16, 16> t1 = aie::max(aie::concat(aie::filter_even(t2, 1), aie::filter_even(t2, 1)),
                                                aie::concat(aie::filter_odd(t2, 1), aie::filter_odd(t2, 1)));
  aie::vector<int32, 16> next(::bfloat16_to_int((v16bfloat16)t1, 0));
  int32_t *rowmax = (int32_t *)ml;
  const aie::vector<int32, 16> prev = aie::load_v<16>(rowmax);
  next = aie::max(next, prev);
  aie::vector<float, 16> l = aie::load_v<16>(ml + 16);
  if (aie::reduce_max(aie::sub(next, prev)) > 0) {
    const aie::vector<float, 16> rf =
        aie::upshift(aie::max(aie::add(aie::sub(prev, next), (int32)127), (int32)1), 23).cast_to<float>();
    acc64f fa;
    fa.from_vector(kvb_rows<float>(rf));
    aie::accum<accfloat, 16> r16;
    r16.from_vector(rf);
    l = kvb_scale<16>(l, r16.to_vector<bfloat16>());
    // the factor of row h for every 8 dims of its oacc chunk: [h][8] over kOL lanes
    const aie::vector<bfloat16, kOL> fo = fa.to_vector<bfloat16>().template extract<kOL>(0);
    for (unsigned c = 0; c < kBC; ++c)
      aie::store_v(oacc + c * kOL, kvb_scale<kOL>(aie::load_v<kOL>(oacc + c * kOL), fo));
  }
  aie::store_v(rowmax, next);
  aie::vector<int16, 64> rowm;
  for (unsigned r = 0; r < 8; ++r) rowm.insert(r, aie::broadcast<int16, 8>((int16)next[r]));
  const bf64 p = aie::select(aie::zeros<bfloat16, 64>(), kvb_exp2(sx, rowm).to_vector<bfloat16>(), real);
  // l += row sums of p
  {
    acc64f pa;
    pa.from_vector(p);
    const aie::vector<float, 64> pf = pa.to_vector<float>();
    const aie::vector<float, 32> a = faddN<32>(aie::filter_even(pf, 1), aie::filter_odd(pf, 1));
    const aie::vector<float, 16> b = faddN<16>(aie::filter_even(a, 1), aie::filter_odd(a, 1));
    const aie::vector<float, 16> rs = faddN<16>(aie::concat(aie::filter_even(b, 1), aie::filter_even(b, 1)),
                                                aie::concat(aie::filter_odd(b, 1), aie::filter_odd(b, 1)));
    l = faddN<16>(l, rs);
  }
  aie::store_v(ml + 16, l);
  // P' = p * 2^(Ev - 133) (exact), bfp16 along keys; V's mantissas go in as integers (block exponent 133)
  const aie::vector<float, 8> s8 = aie::load_v<8>(sc);
  const bf64 scb = aie::accum<accfloat, 64>(aie::concat(aie::concat(s8, s8, s8, s8), aie::concat(s8, s8, s8, s8)))
                       .to_vector<bfloat16>();
  const v64bfp16ebs8 pp = kvb_bfp(aie::mul(p, scb));
  const v8int8 vx = kvb_exp(0x85858585u, 0x85858585u);
  // four chunks an iteration: independent chains keep the multiplier busy (one chunk at a time stalled on latency)
  const auto pv = [&](unsigned c) {
    v64bfp16ebs8 b;
    b.mantissa = aie::transpose(aie::vector<int8, 64>(aie::load_v<64>(vt(c))), 8, 8);
    b.exponent = vx;
    aie::vector<float, 64> o0 = aie::zeros<float, 64>();
    o0.insert(0, aie::load_v<kOL>(oacc + c * kOL));
    acc64f o;
    o.from_vector(o0);
    return acc64f(::mac_8x8_8x8T(pp, b, (v64accfloat)o));
  };
  for (unsigned c = 0; c < kBC; c += 4) {
    const acc64f o0 = pv(c), o1 = pv(c + 1), o2 = pv(c + 2), o3 = pv(c + 3);
    aie::store_v(oacc + c * kOL, o0.to_vector<float>().template extract<kOL>(0));
    aie::store_v(oacc + (c + 1) * kOL, o1.to_vector<float>().template extract<kOL>(0));
    aie::store_v(oacc + (c + 2) * kOL, o2.to_vector<float>().template extract<kOL>(0));
    aie::store_v(oacc + (c + 3) * kOL, o3.to_vector<float>().template extract<kOL>(0));
  }
}

// out = oacc / l for kOGH local heads from hp * kOGH, as bf16 [head][HD]
static inline void kvb_fin_impl(const float *__restrict oacc, const float *__restrict ml, bfloat16 *__restrict og, int hp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<float, 16> l = aie::max(aie::load_v<16>(ml + 16), aie::broadcast<float, 16>(1e-30f));
  const aie::vector<float, 16> inv = vrecipN<16>(l);
  for (unsigned i = 0; i < kOGH; ++i) {
    const unsigned h = hp * kOGH + i;
    const aie::vector<float, 16> f = aie::broadcast<float, 16>(inv[h]);
    for (unsigned c = 0; c < kBC; c += 2) {
      const aie::vector<float, 16> x = aie::concat(aie::load_v<8>(oacc + c * kOL + 8 * h),
                                                   aie::load_v<8>(oacc + (c + 1) * kOL + 8 * h));
      aie::accum<accfloat, 16> y;
      y.from_vector(fmulN<16>(x, f));
      aie::store_v(og + i * kHD + c * 8, y.to_vector<bfloat16>());
    }
  }
}

// this core's kv head's block inside a window element that carries ATTN_KVS of them
static inline unsigned kvb_eoff(int h0) { return (attn_kvh((unsigned)h0) - attn_kvb(h0)) * 8 * kRec; }

// one block from a window element; noinline so the whole-block and tail kernels share one copy
__attribute__((noinline)) inline void kvb_block(const uint8_t *__restrict e, unsigned n, const uint8_t *__restrict qa,
                                                float *__restrict oacc, float *__restrict ml) {
  const int8_t *b = (const int8_t *)e;
  kvb_attend([b](unsigned c) { return b + c * 64; }, [b](unsigned c) { return b + kRegion + c * 64; },
             (const uint32_t *)(e + kBC * 64), 2, n, qa, oacc, ml);
}

// a record into slot i of a block (kvbfp.py's tiling): the decode writer's DMA pattern, done in L1
static inline void kvb_put(uint8_t *__restrict e, const uint8_t *__restrict rec, unsigned i) {
  for (unsigned r = 0; r < 2; ++r)
    for (unsigned c = 0; c <= kBC; ++c) {
      uint32_t *d = (uint32_t *)(e + r * kRegion + c * 64 + i * 8);
      const uint32_t *s = (const uint32_t *)(rec + r * (kHD + 8) + c * 8);
      d[0] = s[0];
      d[1] = s[1];
    }
}

#if ATTN_KVB_SPLIT
// does this core score the walk's next block? (pb[7] counts the blocks, attn_bfpm resets it)
static inline bool kvb_mine(int32_t *pb, int core) { return (unsigned)(pb[7]++) % ATTN_KVB_SPLIT == (unsigned)core; }

// the merge element: [ml x 32 | oacc floats kMG]; a core's state goes over in kBC * kOL / kMG pieces
static constexpr unsigned kMG = 512;
static constexpr unsigned kMGN = kBC * kOL / kMG;
static_assert(kBC * kOL % kMG == 0, "attn_kvbfp.h: whole merge pieces");

static inline void kvb_send_impl(float *__restrict e, const float *__restrict oacc, const float *__restrict ml, int k) {
  aie::store_v(e, aie::load_v<16>(ml));
  aie::store_v(e + 16, aie::load_v<16>(ml + 16));
  for (unsigned j = 0; j < kMG; j += 16) aie::store_v(e + 32 + j, aie::load_v<16>(oacc + k * kMG + j));
}

// 2^d for integer d <= 0 per lane, as f32 (0 below 2^-126)
static inline aie::vector<float, 16> kvb_pow2(const aie::vector<int32, 16> &d) {
  return aie::upshift(aie::max(aie::add(d, (int32)127), (int32)0), 23).cast_to<float>();
}

// oacc, ml <- the merge of this core's state and the sender's (piece k of it); ml changes with the last piece
static inline void kvb_merge_impl(const float *__restrict e, float *__restrict oacc, float *__restrict ml, int k) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<int32, 16> ma = aie::load_v<16>((const int32_t *)ml), mb = aie::load_v<16>((const int32_t *)e);
  const aie::vector<int32, 16> m = aie::max(ma, mb);
  const aie::vector<float, 16> fa = kvb_pow2(aie::sub(ma, m)), fb = kvb_pow2(aie::sub(mb, m));
  // factors per oacc lane: [head][8 dims] over kOL lanes
  alignas(64) float fal[kOL], fbl[kOL];
  for (unsigned h = 0; h < kBH; ++h) {
    aie::store_v(fal + 8 * h, aie::broadcast<float, 8>(fa[h]));
    aie::store_v(fbl + 8 * h, aie::broadcast<float, 8>(fb[h]));
  }
  for (unsigned j = 0; j < kMG; j += kOL)
    for (unsigned i = 0; i < kOL; i += 16) {
      float *o = oacc + k * kMG + j + i;
      aie::store_v(o, faddN<16>(fmulN<16>(aie::load_v<16>(o), aie::load_v<16>(fal + i)),
                                fmulN<16>(aie::load_v<16>(e + 32 + j + i), aie::load_v<16>(fbl + i))));
    }
  if (k == (int)kMGN - 1) {
    const aie::vector<float, 16> l = faddN<16>(fmulN<16>(aie::load_v<16>(ml + 16), fa), fmulN<16>(aie::load_v<16>(e + 16), fb));
    aie::store_v((int32_t *)ml, m);
    aie::store_v(ml + 16, l);
  }
}

// out = oacc / l for every head, bf16 [head][HD]
static inline void kvb_fin_all_impl(const float *__restrict oacc, const float *__restrict ml, bfloat16 *__restrict og) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<float, 16> l = aie::max(aie::load_v<16>(ml + 16), aie::broadcast<float, 16>(1e-30f));
  const aie::vector<float, 16> inv = vrecipN<16>(l);
  for (unsigned h = 0; h < kBH; ++h) {
    const aie::vector<float, 16> f = aie::broadcast<float, 16>(inv[h]);
    for (unsigned c = 0; c < kBC; c += 2) {
      const aie::vector<float, 16> x = aie::concat(aie::load_v<8>(oacc + c * kOL + 8 * h),
                                                   aie::load_v<8>(oacc + (c + 1) * kOL + 8 * h));
      aie::accum<accfloat, 16> y;
      y.from_vector(fmulN<16>(x, f));
      aie::store_v(og + h * kHD + c * 8, y.to_vector<bfloat16>());
    }
  }
}
#endif
