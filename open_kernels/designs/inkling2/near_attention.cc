// Inkling 2 near-range block attention: 32 query rows per core, 16-key chunks, relative bias from per-core strips.
// A core keeps its 48-column strip in local memory: a key chunk brings the 16 columns that are new for it (the
// strip of chunk c + 1 is the strip of chunk c moved up by 16), and the head's query object primes the other 32.
//
// QK and PV run on the bfp16 matrix multiply (mac_8x8_8x8T: C[m][n] += sum_k A[m][k] B[n][k], operands of 8 x 8
// with one exponent a row). The host sends Q, K and V as bfp16 sub-tiles in two panels, hi and lo = x - hi:
//   Q  [row octet (4)][dim octet (16)][panel]   rows of a sub-tile are query rows, eight dims each
//   K  [key octet (2)][dim octet (16)][panel]   rows are keys
//   V  [dim octet (16)][key octet (2)][panel]   rows are dims, eight keys each (V transposed)
// Scores come out as [key][row] blocks and are laid out as S^T rows of 32 for the bias and the softmax; the
// probabilities of a chunk become [row][key] bfp16 sub-tiles, and O is kept as [dim octet][row octet] blocks of
// [dim][row] until na_store lays it out as O^T.
// The output tile is O^T [128 dims][32 rows], then the row maxima and masses.
// Scores are in log2 units (the host folds log2(e) into Q and the relative query), as in attn_fa.

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int TQ = 32, LKP = 16, HD = 128, RD = 16, STRIP = 48, FRESH = 16, EXTENT = 1024;
constexpr int SUB = 72;  // bytes of an 8 x 8 bfp16 sub-tile
constexpr int KEY_BYTES = (LKP / 8) * (HD / 8) * 2 * SUB, FRESH_BYTES = RD * FRESH * 2;
// The first query object (two frames): Q as bfp16 sub-tiles, 16 meta words, then the strip's columns 16..47 for
// chunk 0 as [dim][32]. The second: the relative query's hi and lo BF16 planes, [dim][32 rows] each.
constexpr int QWORDS = (TQ / 8) * (HD / 8) * 2 * SUB / 2, RWORDS = RD * TQ;
constexpr int FRAME_WORDS = (KEY_BYTES + 4 * FRESH_BYTES) / 2, META_WORDS = 32, PRIME = STRIP - FRESH;
constexpr int ST_M = 0, ST_L = 32, ST_I = 64;
constexpr int TAU = 16;
constexpr float NEG = -1.0e30f;
#ifndef NA_EXP_PRECISE
#define NA_EXP_PRECISE 1
#endif
#ifndef NA_ABL
#define NA_ABL 0  // timing ablation only: 1 QK, 2 bias, 4 softmax, 8 PV
#endif

using vf = aie::vector<float, 32>;
using vb = aie::vector<bfloat16, 32>;
using vi = aie::vector<int32_t, 32>;
using af32 = aie::accum<accfloat, 32>;
using af64 = aie::accum<accfloat, 64>;
using tile = aie::block_vector<bfp16ebs8, 64>;
using tiles = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;

namespace {

inline vf fsub(vf a, vf b) {
  af32 x, y;
  x.from_vector(a);
  y.from_vector(b);
  return aie::sub(x, y).template to_vector<float>();
}

inline void split(vf v, vb &h, vb &l) {
  af32 x;
  x.from_vector(v);
  h = x.template to_vector<bfloat16>();
  l = aie::sub(x, h).template to_vector<bfloat16>();
}

inline vb to_bf(vf v) {
  af32 a;
  a.from_vector(v);
  return a.template to_vector<bfloat16>();
}

inline vf fmul_hl(vf a, vb bh, vb bl) {
  vb ah, al;
  split(a, ah, al);
  af32 r = aie::mul(ah, bh);
  r = aie::mac(r, ah, bl);
  r = aie::mac(r, al, bh);
  return r.template to_vector<float>();
}

// 2^x for x <= ~TAU, as attn_fa's exp2v.
inline vf exp2v(vf x) {
  x = aie::max(x, aie::broadcast<float, 32>(-127.0f));
  x = aie::min(x, aie::broadcast<float, 32>(64.0f));
  const vi n = aie::to_fixed<int32_t>(x, 0);
  const vf f = fsub(x, aie::to_float<float>(n, 0));
  vb fh, fl;
  split(f, fh, fl);
  af32 t;
  t.from_vector(aie::broadcast<float, 32>(0.0555041087f));
  t = aie::mac(t, fh, aie::broadcast<bfloat16, 32>((bfloat16)0.0096181291f));
  const vb t3 = t.template to_vector<bfloat16>();
  t.from_vector(aie::broadcast<float, 32>(0.2402265070f));
  t = aie::mac(t, t3, fh);
#if NA_EXP_PRECISE
  // Keep the quadratic term in two BF16 limbs; a single limb costs ~1e-4 relative error.
  t = aie::mac(t, t3, fl);
  const vb t2 = t.template to_vector<bfloat16>();
  const vb t2l = aie::sub(t, t2).template to_vector<bfloat16>();
  t.from_vector(aie::broadcast<float, 32>(0.6931471806f));
  t = aie::mac(t, t2, fh);
  t = aie::mac(t, t2, fl);
  t = aie::mac(t, t2l, fh);
#else
  const vb t2 = t.template to_vector<bfloat16>();
  t.from_vector(aie::broadcast<float, 32>(0.6931471806f));
  t = aie::mac(t, t2, fh);
#endif
  const vb t1h = t.template to_vector<bfloat16>();
  const vb t1l = aie::sub(t, t1h).template to_vector<bfloat16>();
  af32 p;
  p.from_vector(aie::broadcast<float, 32>(1.0f));
  p = aie::mac(p, t1h, fh);
  p = aie::mac(p, t1h, fl);
  p = aie::mac(p, t1l, fh);
  vi bits = p.template to_vector<float>().template cast_to<int32_t>();
  bits = aie::add(bits, aie::upshift(n, 23));
  bits = aie::select(bits, aie::zeros<int32_t, 32>(), aie::lt(n, aie::broadcast<int32_t, 32>(-125)));
  return bits.template cast_to<float>();
}

alignas(64) const int32_t iota[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

// Meta words: first query position, key position of chunk 0, window (0 = full), valid rows, lowest visible key.
struct Meta {
  int32_t pos, kbase, window, rows, low;
};

#ifndef NA_QK_KEYS
#define NA_QK_KEYS 2
#endif
#ifndef NA_PV_DIMS
#define NA_PV_DIMS 4
#endif

// S^T[key][row] = K . Q^T with both operands as hi + lo panels (the lo x lo term is below the sums' rounding).
void qk_t(const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k, float *__restrict s) {
  alignas(64) float block[TQ / 8][64];
  for (int ko = 0; ko < LKP / 8; ko++) {
    for (int ro = 0; ro < TQ / 8; ro += 2) {
      tiles ks(k), q0(q), q1(q);
      ks.seek(ko * (HD / 8) * 2);
      q0.seek(ro * (HD / 8) * 2);
      q1.seek((ro + 1) * (HD / 8) * 2);
      af64 c0 = aie::zeros<accfloat, 64>(), c1 = aie::zeros<accfloat, 64>();
      for (int d = 0; d < HD / 8; d++) {
        const tile kh = ks.pop(), kl = ks.pop();
        const tile ah = q0.pop(), al = q0.pop();
        const tile bh = q1.pop(), bl = q1.pop();
        c0 = mac_8x8_8x8T(kh, ah, c0);
        c0 = mac_8x8_8x8T(kh, al, c0);
        c0 = mac_8x8_8x8T(kl, ah, c0);
        c1 = mac_8x8_8x8T(kh, bh, c1);
        c1 = mac_8x8_8x8T(kh, bl, c1);
        c1 = mac_8x8_8x8T(kl, bh, c1);
      }
      aie::store_v(block[ro], c0.template to_vector<float>());
      aie::store_v(block[ro + 1], c1.template to_vector<float>());
    }
    // block[ro] is [key][row octet's 8 rows]; a key's 32 rows are its rows of the four blocks.
    for (int kl = 0; kl < 8; kl++)
#pragma clang loop unroll(full)
      for (int ro = 0; ro < TQ / 8; ro++)
        aie::store_v(s + (ko * 8 + kl) * TQ + ro * 8, aie::load_v<8>(block[ro] + kl * 8));
  }
}

// Lane r of key j uses strip column 15 - j + r, which is distance (q0 + r) - (k0 + j).
void bias_t(const bfloat16 *__restrict qh, const bfloat16 *__restrict ql, const bfloat16 *__restrict strip,
            float *__restrict s) {
  for (int j = 0; j < LKP; j += 2) {
    af32 a0, a1, c0 = aie::zeros<accfloat, 32>(), c1 = aie::zeros<accfloat, 32>();
    a0.from_vector(aie::load_v<32>(s + j * TQ));
    a1.from_vector(aie::load_v<32>(s + (j + 1) * TQ));
#pragma clang loop unroll_count(2)
    for (int d = 0; d < RD; d++) {
      const bfloat16 *row = strip + d * STRIP;
      const vb lo = aie::concat(aie::load_v<16>(row), aie::load_v<16>(row + 16));
      const auto tail = aie::load_v<16>(row + 32);
      const vb hi = aie::concat(tail, tail);
      const vb t0 = vb(::shift_bytes((v32bfloat16)lo, (v32bfloat16)hi, (LKP - 1 - j) * 2));
      const vb t1 = vb(::shift_bytes((v32bfloat16)lo, (v32bfloat16)hi, (LKP - 2 - j) * 2));
      const vb rh = aie::load_v<32>(qh + d * TQ), rl = aie::load_v<32>(ql + d * TQ);
      a0 = aie::mac(a0, t0, rh);
      c0 = aie::mac(c0, t0, rl);
      a1 = aie::mac(a1, t1, rh);
      c1 = aie::mac(c1, t1, rl);
    }
    aie::store_v(s + j * TQ, aie::add(a0, c0).template to_vector<float>());
    aie::store_v(s + (j + 1) * TQ, aie::add(a1, c1).template to_vector<float>());
  }
}

// Eight vectors of 32 lanes into [lane][vector] order by three rounds of zips: out[i] holds lanes 4i..4i+3.
inline void interleave8(const vf *__restrict in, vf *__restrict out) {
  vf a[4][2], e[2][4];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
    const auto z = aie::interleave_zip(in[i], in[i + 4], 1);
    a[i][0] = z.first;
    a[i][1] = z.second;
  }
#pragma clang loop unroll(full)
  for (int parity = 0; parity < 2; parity++)
#pragma clang loop unroll(full)
    for (int half = 0; half < 2; half++) {
      const auto z = aie::interleave_zip(a[parity][half], a[parity + 2][half], 1);
      e[parity][2 * half] = z.first;
      e[parity][2 * half + 1] = z.second;
    }
#pragma clang loop unroll(full)
  for (int x = 0; x < 4; x++) {
    const auto z = aie::interleave_zip(e[0][x], e[1][x], 1);
    out[2 * x] = z.first;
    out[2 * x + 1] = z.second;
  }
}

// O[dim octet][row octet] += V^T . P^T over the chunk's keys: P [16 keys][32 rows] fp32 becomes [row][key] sub-tiles
// (one panel), V^T arrives as hi and lo panels.
void pv_t(const float *__restrict p, const bfp16ebs8 *__restrict v, float *__restrict o) {
  tile pt[LKP / 8][TQ / 8];
#pragma clang loop unroll(full)
  for (int ko = 0; ko < LKP / 8; ko++) {
    vf rows[8], mixed[8];
#pragma clang loop unroll(full)
    for (int kl = 0; kl < 8; kl++)
      rows[kl] = aie::load_v<32>(p + (ko * 8 + kl) * TQ);
    interleave8(rows, mixed);
#pragma clang loop unroll(full)
    for (int ro = 0; ro < TQ / 8; ro++) {
      af64 a;
      a.from_vector(aie::concat(mixed[2 * ro], mixed[2 * ro + 1]));
      pt[ko][ro] = tile(::to_v64bfp16ebs8(a));
    }
  }
  tiles vs(v);
  for (int d = 0; d < HD / 8; d++) {
    const tile v0h = vs.pop(), v0l = vs.pop(), v1h = vs.pop(), v1l = vs.pop();
    float *row = o + d * (TQ / 8) * 64;
#pragma clang loop unroll(full)
    for (int ro = 0; ro < TQ / 8; ro += 2) {
      af64 c0(aie::load_v<64>(row + ro * 64)), c1(aie::load_v<64>(row + (ro + 1) * 64));
      c0 = mac_8x8_8x8T(v0h, pt[0][ro], c0);
      c0 = mac_8x8_8x8T(v0l, pt[0][ro], c0);
      c0 = mac_8x8_8x8T(v1h, pt[1][ro], c0);
      c0 = mac_8x8_8x8T(v1l, pt[1][ro], c0);
      c1 = mac_8x8_8x8T(v0h, pt[0][ro + 1], c1);
      c1 = mac_8x8_8x8T(v0l, pt[0][ro + 1], c1);
      c1 = mac_8x8_8x8T(v1h, pt[1][ro + 1], c1);
      c1 = mac_8x8_8x8T(v1l, pt[1][ro + 1], c1);
      aie::store_v(row + ro * 64, c0.template to_vector<float>());
      aie::store_v(row + (ro + 1) * 64, c1.template to_vector<float>());
    }
  }
}

}  // namespace

extern "C" {

// Frame `part` (0 or 1) of the first query object into dst: Q, the meta words and the strip's priming columns.
// Its second frame sets the state's meta words and the strip buffer (columns 0..31, which the first chunk moves up).
void na_capture(const uint8_t *__restrict obj, bfloat16 *__restrict dst, float *__restrict st,
                bfloat16 *__restrict strip, int32_t part) {
  const bfloat16 *src = reinterpret_cast<const bfloat16 *>(obj);
  bfloat16 *to = dst + part * FRAME_WORDS;
  const int words = part ? QWORDS + META_WORDS + RD * PRIME - FRAME_WORDS : FRAME_WORDS;
  for (int i = 0; i < words; i += 32)
    aie::store_v(to + i, aie::load_v<32>(src + i));
  if (part) {
    const int32_t *m = reinterpret_cast<const int32_t *>(dst + QWORDS);
    int32_t *si = reinterpret_cast<int32_t *>(st + ST_I);
    aie::store_v(si, aie::load_v<16>(m));
    const bfloat16 *prime = dst + QWORDS + META_WORDS;
    for (int d = 0; d < RD; d++) {
      aie::store_v(strip + d * STRIP, aie::load_v<16>(prime + d * PRIME));
      aie::store_v(strip + d * STRIP + 16, aie::load_v<16>(prime + d * PRIME + 16));
    }
  }
}

// The second query object: the relative query's hi and lo planes, in its first frame.
void na_capture_rel(const uint8_t *__restrict obj, bfloat16 *__restrict dst, int32_t part) {
  if (part)
    return;
  const bfloat16 *src = reinterpret_cast<const bfloat16 *>(obj);
  for (int i = 0; i < 2 * RWORDS; i += 32)
    aie::store_v(dst + i, aie::load_v<32>(src + i));
}

void na_init(float *__restrict o, float *__restrict st) {
  const vf z = aie::zeros<float, 32>();
  for (int i = 0; i < TQ * HD; i += 32)
    aie::store_v(o + i, z);
  aie::store_v(st + ST_M, aie::broadcast<float, 32>(NEG));
  aie::store_v(st + ST_L, z);
}

// Status in si[8]: 0 skip, 1 every key visible to every row, 2 per-element mask.
void na_qk(bfloat16 *__restrict q, bfloat16 *__restrict rel, uint8_t *__restrict a, uint8_t *__restrict b,
           float *__restrict s, float *__restrict st, bfloat16 *__restrict strip, int32_t core, int32_t chunk) {
  ::aie::set_rounding(::aie::rounding_mode::conv_even);
  {
    // Every chunk moves the strip, also the ones this core skips.
    const uint8_t *frame = core < 4 ? a : b;
    const bfloat16 *fresh = reinterpret_cast<const bfloat16 *>(frame + KEY_BYTES + (core & 3) * FRESH_BYTES);
    for (int d = 0; d < RD; d++) {
      // 16-lane moves: a strip row is 96 bytes, so only they are aligned.
      bfloat16 *row = strip + d * STRIP;
      const auto low = aie::load_v<16>(row), middle = aie::load_v<16>(row + 16);
      aie::store_v(row + 32, middle);
      aie::store_v(row + 16, low);
      aie::store_v(row, aie::load_v<16>(fresh + d * FRESH));
    }
  }
  int32_t *si = reinterpret_cast<int32_t *>(st + ST_I);
  const Meta m{si[0], si[1], si[2], si[3], si[4]};
  const int32_t q0 = m.pos + core * TQ, ql_ = q0 + TQ - 1;
  const int32_t k0 = m.kbase + chunk * LKP, kl = k0 + LKP - 1;
  int32_t status;
  if (core * TQ >= m.rows || k0 > ql_ || kl < m.low || (m.window && kl <= q0 - m.window))
    status = 0;
  else if (k0 >= m.low && kl <= q0 && (!m.window || k0 > ql_ - m.window))
    status = 1;
  else
    status = 2;
  si[8] = status;
  if (!status)
    return;
  if (!(NA_ABL & 1))
    qk_t(reinterpret_cast<const bfp16ebs8 *>(q), reinterpret_cast<const bfp16ebs8 *>(a), s);
  if (!(NA_ABL & 2) && q0 - kl < EXTENT)
    bias_t(rel, rel + RWORDS, strip, s);
}

void na_sm(float *s, float *__restrict st, float *__restrict o, int32_t core, int32_t chunk) {
  ::aie::set_rounding(::aie::rounding_mode::conv_even);
  int32_t *si = reinterpret_cast<int32_t *>(st + ST_I);
  const int32_t status = si[8];
  if (!status || (NA_ABL & 4))
    return;
  const vf neg = aie::broadcast<float, 32>(NEG);
  if (status == 2) {
    const int32_t window = si[2];
    const vi q = aie::add(aie::load_v<32>(iota), aie::broadcast<int32_t, 32>(si[0] + core * TQ));
    const int32_t k0 = si[1] + chunk * LKP;
    for (int j = 0; j < LKP; j++) {
      const int32_t key = k0 + j;
      float *ps = s + j * TQ;
      auto hidden = aie::lt(q, aie::broadcast<int32_t, 32>(key));
      if (window)
        hidden = hidden | aie::ge(q, aie::broadcast<int32_t, 32>(key + window));
      vf row = aie::select(aie::load_v<32>(ps), neg, hidden);
      if (key < si[4])
        row = neg;
      aie::store_v(ps, row);
    }
  }
  vf m0 = aie::load_v<32>(s), m1 = aie::load_v<32>(s + TQ), m2 = aie::load_v<32>(s + 2 * TQ),
     m3 = aie::load_v<32>(s + 3 * TQ);
  for (int j = 4; j < LKP; j += 4) {
    m0 = aie::max(m0, aie::load_v<32>(s + j * TQ));
    m1 = aie::max(m1, aie::load_v<32>(s + (j + 1) * TQ));
    m2 = aie::max(m2, aie::load_v<32>(s + (j + 2) * TQ));
    m3 = aie::max(m3, aie::load_v<32>(s + (j + 3) * TQ));
  }
  const vf mx = aie::max(aie::max(m0, m1), aie::max(m2, m3));
  const vf m = aie::load_v<32>(st + ST_M);
  af32 mt;
  mt.from_vector(m);
  const auto up = aie::gt(mx, aie::add(mt, aie::broadcast<float, 32>(float(TAU))).template to_vector<float>());
  if (!up.empty()) {
    const vf mn = aie::select(m, aie::to_float<float>(aie::to_fixed<int32_t>(mx, 0), 0), up);
    const vb fac = to_bf(exp2v(fsub(m, mn)));
    const vb zero = aie::zeros<bfloat16, 32>();
    // O is [dim octet][row octet] blocks of [dim][row]: a row octet's eight factors repeat down its block.
    vb by_octet[TQ / 8];
#pragma clang loop unroll(full)
    for (int ro = 0; ro < TQ / 8; ro++)
      by_octet[ro] = fac.template extract<8>(ro).template grow_replicate<32>();
    for (int at = 0; at < TQ * HD; at += 32)
      aie::store_v(o + at, fmul_hl(aie::load_v<32>(o + at), by_octet[(at / 64) % (TQ / 8)], zero));
    aie::store_v(st + ST_L, fmul_hl(aie::load_v<32>(st + ST_L), fac, zero));
    aie::store_v(st + ST_M, mn);
  }
  const vf mm = aie::load_v<32>(st + ST_M);
  const vf live = aie::broadcast<float, 32>(NEG * 0.5f);
  af32 l, l2 = aie::zeros<accfloat, 32>(), l3 = aie::zeros<accfloat, 32>(), l4 = aie::zeros<accfloat, 32>();
  l.from_vector(aie::load_v<32>(st + ST_L));
  const vb one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  const vf zero = aie::zeros<float, 32>();
  // The probabilities replace the scores in place, as fp32. Two keys per iteration so their exponential chains overlap.
  for (int j = 0; j < LKP; j += 2) {
    const vf x0 = aie::load_v<32>(s + j * TQ), x1 = aie::load_v<32>(s + (j + 1) * TQ);
    const vf p0 = aie::select(zero, exp2v(fsub(x0, mm)), aie::gt(x0, live));
    const vf p1 = aie::select(zero, exp2v(fsub(x1, mm)), aie::gt(x1, live));
    vb h0, o0, h1, o1;
    split(p0, h0, o0);
    split(p1, h1, o1);
    aie::store_v(s + j * TQ, p0);
    aie::store_v(s + (j + 1) * TQ, p1);
    l = aie::mac(l, h0, one);
    l2 = aie::mac(l2, o0, one);
    l3 = aie::mac(l3, h1, one);
    l4 = aie::mac(l4, o1, one);
  }
  aie::store_v(st + ST_L, aie::add(aie::add(l, l2), aie::add(l3, l4)).template to_vector<float>());
}

void na_pv(float *__restrict s, uint8_t *__restrict b, float *__restrict o, float *__restrict st) {
  ::aie::set_rounding(::aie::rounding_mode::conv_even);
  const int32_t *si = reinterpret_cast<const int32_t *>(st + ST_I);
  if (!si[8] || (NA_ABL & 8))
    return;
  pv_t(s, reinterpret_cast<const bfp16ebs8 *>(b), o);
}

// O goes out as O^T [128 dims][32 rows]: within a dim octet's four blocks, dim d's 32 rows are the blocks' rows d.
// The tile ends with the row maxima (log2 units) and the masses.
void na_store(float *__restrict o, float *__restrict st) {
  alignas(64) float blocks[(TQ / 8) * 64];
  for (int d8 = 0; d8 < HD / 8; d8++) {
    float *group = o + d8 * (TQ / 8) * 64;
#pragma clang loop unroll(full)
    for (int i = 0; i < (TQ / 8) * 64; i += 32)
      aie::store_v(blocks + i, aie::load_v<32>(group + i));
    for (int dl = 0; dl < 8; dl++)
#pragma clang loop unroll(full)
      for (int ro = 0; ro < TQ / 8; ro++)
        aie::store_v(group + dl * TQ + ro * 8, aie::load_v<8>(blocks + ro * 64 + dl * 8));
  }
  aie::store_v(o + TQ * HD, aie::load_v<32>(st + ST_M));
  aie::store_v(o + TQ * HD + TQ, aie::load_v<32>(st + ST_L));
}

}  // extern "C"
