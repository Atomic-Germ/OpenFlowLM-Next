# Traces: OPEN-GEMMA4E-KVBFP (canonical spec: specs/open-engine/spec.md)
"""The 8-bit global KV cache of Gemma 4 E2B / E4B (designs/attn/kvbfp.py): record, block tiling, arithmetic."""
from __future__ import annotations

import numpy as np

from designs.attn import kvbfp as KB
from designs.bfp_cvt import bfp16_host as BH

HD = 512


def rows(seed, t, hd=HD, spread=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t, hd)) * np.exp(rng.standard_normal(hd) * spread)
    return (x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(np.float32)


def test_block_8_quantization_is_the_npu_conversion():
    x = rows(1, 16, 64)
    bits = KB._bf16_bits(x).astype(np.uint16)
    hw = BH.bf16_to_bfp16_v64(bits).reshape(16, 8, 9)
    m, e = KB.quant_bits(bits.astype(np.int64), 8)
    assert np.array_equal(hw[:, :, 0], e)
    assert np.array_equal(hw[:, :, 1:].reshape(16, 64).view(np.int8), m)


def test_record_holds_row_exponents_and_round_trips_within_half_a_step():
    k, v = rows(2, 9), rows(3, 9, spread=0.3)
    rec = KB.record(k, v)
    assert rec.shape == (9, 2 * HD + 16) and not rec[:, HD + 2:HD + 8].any() and not rec[:, -8:].any()
    K, V = KB.kv(rec)
    for x, X, E in ((k, K, rec[:, HD]), (v, V, rec[:, HD + 1])):
        step = np.exp2(E.astype(np.float64) - KB.E0)[:, None]
        assert (np.abs(X - x) <= step * 0.5 + np.abs(x) * 2.0 ** -8).all()
        assert (np.abs(X).max(axis=1) >= 64 * step[:, 0]).all()      # the exponent is the row's own, not larger


def test_record_takes_bf16_bits_as_given():
    k, v = rows(4, 3), rows(5, 3)
    kb, vb = (KB._bf16_bits(a).astype(np.uint16) for a in (k, v))
    assert np.array_equal(KB.record(kb, vb), KB.record(k, v))


def test_the_block_puts_each_8x8_operand_in_one_64_byte_chunk():
    recs = KB.record(rows(6, 8), rows(7, 8))
    blk = KB.block(recs)
    assert blk.size == KB.block_bytes(HD) == 8 * recs.shape[1]
    r = HD + 8
    for c in (0, 17, HD // 8):
        k_tile = blk[64 * c:64 * c + 64].reshape(8, 8)
        v_tile = blk[8 * r + 64 * c:8 * r + 64 * c + 64].reshape(8, 8)
        assert np.array_equal(k_tile, recs[:, 8 * c:8 * c + 8])
        assert np.array_equal(v_tile, recs[:, r + 8 * c:r + 8 * c + 8])
    assert np.array_equal(blk[64 * (HD // 8):64 * (HD // 8) + 64].reshape(8, 8)[:, :2], recs[:, HD:HD + 2])
    assert np.array_equal(KB.unblock(blk, HD), recs)


def test_a_cache_pads_its_last_block_with_zero_records():
    recs = KB.record(rows(8, 11), rows(9, 11))
    c = KB.cache(recs)
    assert c.size == 2 * KB.block_bytes(HD)
    tail = KB.unblock(c[KB.block_bytes(HD):], HD)
    assert np.array_equal(tail[:3], recs[8:]) and not tail[3:].any()


def test_the_scorer_arithmetic_stays_close_to_exact_attention():
    rng = np.random.default_rng(10)
    k, v = rows(11, 2048), rows(12, 2048, spread=0.5)
    basis = rng.standard_normal((16, HD))
    k = (k + rng.standard_normal((2048, 16)) @ basis * 0.05).astype(np.float32)
    q = (rng.standard_normal((2, 16)) @ basis * 0.4).astype(np.float32)
    out = KB.attend(q, KB.record(k, v))
    ex = KB.attend_exact(q, k, v)
    cos = (out * ex).sum(1) / np.linalg.norm(out, axis=1) / np.linalg.norm(ex, axis=1)
    assert cos.min() > 0.9995


_HOST_MAIN = r"""
#include "open_qwen36/kvbfp_host.hpp"
#include <cstdio>
#include <vector>
int main(int argc, char** argv) {
    const size_t hd = 512, kvh = 2, rows = 11, row = kvh * open_qwen36::kvbfp::record_bytes(hd);
    std::vector<uint16_t> kv(rows * kvh * 2 * hd);
    std::fread(kv.data(), 2, kv.size(), stdin);
    std::vector<uint8_t> cache((rows + 7) / 8 * 8 * row, 0);
    std::vector<int8_t> m(hd);
    for (size_t p = 0; p < rows; ++p)
        for (size_t h = 0; h < kvh; ++h) {
            const uint16_t* k = kv.data() + (p * kvh + h) * 2 * hd;
            open_qwen36::kvbfp::put(cache.data(), row, hd, p, h, k, k + hd, m.data());
        }
    std::fwrite(cache.data(), 1, cache.size(), stdout);
    std::vector<float> k(hd), v(hd);
    for (size_t p = 0; p < rows; ++p)
        for (size_t h = 0; h < kvh; ++h) {
            open_qwen36::kvbfp::get(cache.data(), row, hd, p, h, k.data(), v.data());
            std::fwrite(k.data(), 4, hd, stdout);
            std::fwrite(v.data(), 4, hd, stdout);
        }
}
"""


def test_the_engine_writes_and_reads_the_cache_as_the_reference_does(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        import pytest
        pytest.skip("no C++ compiler")
    src = Path(__file__).resolve().parents[3] / "src"
    (tmp_path / "m.cpp").write_text(_HOST_MAIN)
    subprocess.run([cxx, "-O1", "-std=c++17", "-I", str(src), str(tmp_path / "m.cpp"), "-o", str(tmp_path / "m")],
                   check=True)
    kvh, t = 2, 11
    k = rows(10, t * kvh).reshape(t, kvh, HD) * 3.0
    v = rows(11, t * kvh, spread=0.4).reshape(t, kvh, HD)
    kb, vb = KB._bf16_bits(k).astype(np.uint16), KB._bf16_bits(v).astype(np.uint16)
    inp = np.concatenate([kb, vb], axis=2)
    out = subprocess.run([str(tmp_path / "m")], input=inp.tobytes(), capture_output=True, check=True).stdout
    rec_b = KB.record_bytes(HD)
    nb = (t + 7) // 8 * 8 * kvh * rec_b
    cache = np.frombuffer(out[:nb], np.uint8).reshape(-1, kvh, 8 * rec_b)
    got = np.frombuffer(out[nb:], np.float32).reshape(t, kvh, 2, HD)
    for h in range(kvh):
        recs = KB.record(kb[:, h], vb[:, h])
        want = KB.cache(recs).reshape(-1, 8 * rec_b)
        assert np.array_equal(cache[:, h], want)
        K, V = KB.kv(recs)
        assert np.array_equal(got[:, h, 0], K.astype(np.float32)) and np.array_equal(got[:, h, 1], V.astype(np.float32))
