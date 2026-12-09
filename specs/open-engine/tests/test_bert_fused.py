"""The fused BERT encoder's packer and CPU model keep the invariants the kernels rely on."""
# Traces: OPEN-BERT-FUSED
import sys
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('ml_dtypes')
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'open_kernels' / 'designs' / 'bert_fused'))
import bert_ref as R  # noqa: E402


def bf16_exact(v):
    return np.all(np.asarray(v, np.float32).view(np.uint32) & 0xFFFF == 0)


def test_gated_projection_manifest_binds_activation_and_output_width(monkeypatch):
    pytest.importorskip("gguf")
    pytest.importorskip("safetensors")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "utilities" / "bert-embeddings"))
    from pack_gguf import verify_projection

    reader = SimpleNamespace(fields={
        "new.embedding_length": SimpleNamespace(contents=lambda: 768),
        "new.feed_forward_length": SimpleNamespace(contents=lambda: 3072),
    })
    qkv = {"op": "qkv", "K": 768, "N": 2304}
    output = {"op": "attn_out", "K": 768, "N": 768}
    up = {"op": "ffn_up", "K": 768, "N": 6144}
    down = {"op": "ffn_down", "K": 3072, "N": 768}
    verify_projection({"streams": [qkv, output, up, down]}, reader, "new")
    streams = [qkv, output, {**up, "output_n": 3072}, down]
    verify_projection({"bert_gate": "gelu", "streams": streams}, reader, "new", paired_gate=True)
    with pytest.raises(ValueError, match="gate design disagrees"):
        verify_projection({"bert_gate": "silu", "streams": streams}, reader, "new", paired_gate=True)
    with pytest.raises(ValueError, match="output width"):
        verify_projection({"bert_gate": "gelu", "streams": [qkv, output, up, down]}, reader, "new", paired_gate=True)
    with pytest.raises(ValueError, match="gemm_rtp_gated"):
        verify_projection({"bert_gate": "gelu", "streams": streams}, reader, "new")


def test_long_layernorm_requires_matching_projection_batch_geometries(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "npu_offload" / "gemm_rtp"))
    from compose_bert_elf import norm_metadata

    design = tmp_path / "gemm"
    design.mkdir()
    (design / "design.json").write_text(json.dumps({
        "bert_gate": "silu",
        "streams": [{"op": "qkv", "batch": batch, "M": 2048 * batch} for batch in (1, 4)],
    }))
    norm = {}
    for batch in (1, 4):
        directory = tmp_path / str(batch)
        directory.mkdir()
        (directory / "layernorm.json").write_text(json.dumps({
            "rows": batch * 2048, "width": 768, "cores_per_column": 2,
        }))
        norm[batch] = directory
    assert norm_metadata(design, norm) == {"cores_per_column": 2, "tiers": [1, 4]}
    with pytest.raises(SystemExit, match="per batch tier"):
        norm_metadata(design, {1: norm[1]})
    with pytest.raises(SystemExit, match="wrong geometry"):
        norm_metadata(design, {1: norm[4], 4: norm[1]})


def test_long_qkv_requires_matching_sequence_and_projection_layout(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "npu_offload" / "gemm_rtp"))
    from compose_bert_elf import qkv_metadata

    manifest = {
        "bert_attention_head_major": True, "seq": 2048,
        "streams": [{"op": "qkv", "batch": 4, "M": 8192}],
    }
    (tmp_path / "design.json").write_text(json.dumps(manifest))
    graph = {"rows": 8192, "sequence": 2048, "heads": 12, "head_dim": 64,
             "layout": "batch,QKV,head,row,channel"}
    graph_file = tmp_path / "qkv.json"
    graph_file.write_text(json.dumps(graph))
    tiers = {4: tmp_path}
    assert qkv_metadata(tmp_path, tiers, tiers) == {"layout": graph["layout"], "tiers": [4]}
    with pytest.raises(SystemExit, match="requires QKV"):
        qkv_metadata(tmp_path, {}, tiers)
    graph_file.write_text(json.dumps({**graph, "sequence": 8192}))
    with pytest.raises(SystemExit, match="wrong geometry"):
        qkv_metadata(tmp_path, tiers, tiers)


def test_row_scales_are_bf16_and_codes_fit_the_float_conversion():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 384)).astype(np.float32) * np.logspace(-3, 1, 16, dtype=np.float32)[:, None]
    w[3] = 0.25            # a flat row: 127 * 384 would overflow the sum bound
    w[5] = 0
    codes, scale = R.quantize_rows(w)
    assert codes.dtype == np.int8 and np.abs(codes.astype(int)).max() <= 127
    assert bf16_exact(scale)
    assert np.abs(codes.astype(np.int64)).sum(1).max() < 1 << 15
    assert np.all(np.abs(codes * scale[:, None] - w).max(1) <= scale / 2 * 1.0001)
    assert not codes[5].any()
    assert np.abs(codes[0]).max() == 127 or np.abs(codes[0]).max() == 126


def test_activation_codes_are_two_int8_digits_of_a_rounded_16_bit_code():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((64, 384)) * np.logspace(-4, 3, 64)[:, None]).astype(np.float32)
    x[7] = 0
    hi, lo, e = R.quant16(x)
    assert np.abs(hi).max() <= 127 and lo.min() >= -128 and lo.max() <= 127
    code = 256 * hi + lo
    exact = x.astype(np.float64) / np.exp2(e.astype(np.float64))[:, None]
    assert np.abs(code - exact).max() <= 1.5          # half a step, plus one for a saturated tie
    assert (np.abs(code - exact) <= 0.5).mean() > 0.99
    top = np.abs(code).max(1)
    assert top[np.arange(64) != 7].min() >= 16384 and top.max() <= 32512


def test_projection_matches_the_quantized_operands_in_float64():
    rng = np.random.default_rng(2)
    lin = R.Linear.quantize(rng.standard_normal((384, 384)).astype(np.float32) * 0.05,
                            rng.standard_normal(384).astype(np.float32))
    x = rng.standard_normal((8, 384)).astype(np.float32)
    hi, lo, e = R.quant16(x)
    want = ((256 * hi + lo) * np.exp2(e.astype(np.float64))[:, None]) @ (lin.codes * lin.scale[:, None].astype(np.float64)).T + lin.bias
    got = lin(hi, lo, e)
    assert np.abs(got - want).max() <= 2e-4 * np.abs(want).max()


def test_weight_packet_layout():
    rng = np.random.default_rng(3)
    codes = rng.integers(-127, 128, (384, 384)).astype(np.int8)
    scale = R.bf16(rng.uniform(0.001, 0.01, 384).astype(np.float32))
    bias = rng.standard_normal(384).astype(np.float32)
    packets = R.Model.weight_packets(codes, scale, bias)
    assert packets.shape == (48, 1, 4096)
    packets = packets[:, 0]
    for p, kb, k, n in ((0, 0, 0, 0), (5, 47, 7, 7), (47, 13, 2, 6)):
        assert packets[p, kb * 64 + k * 8 + n].view(np.int8) == codes[8 * p + n, 8 * kb + k]
    assert np.array_equal(packets[9, 3072:3328].view(np.float32).reshape(8, 8), np.tile(bias[72:80], (8, 1)))
    assert np.array_equal(packets[9, 3328:3456].view(np.uint16).reshape(8, 8), np.tile(R.bf16_bits(scale[72:80]), (8, 1)))
    assert not packets[:, 3456:].any()


def test_bfp16_blocks_share_an_exponent_and_keep_int8_mantissas():
    v = np.array([[1.0, -0.5, 0.003, 100.0, 0, 7.5, -99.9, 12.0]], np.float32)
    out = R.bfp(v)
    step = 2.0 ** (6 - 6)                       # the block maximum 100 has exponent 6
    assert np.allclose(out / step, np.rint(out / step))
    assert np.abs(out / step).max() <= 128 and out[0, 2] == 0
    assert np.abs(out - v).max() <= step / 2 + 1e-6


class Tables:
    """Stands in for a model in layout(): the embedding sum of a token is its ID in every channel."""

    @staticmethod
    def embed(ids, positions):
        return np.repeat(ids.astype(np.float32)[:, None], R.D, 1)


def test_layout_puts_each_text_on_whole_cores_with_its_spare_rows_in_their_own_segment():
    x, seg, spans = R.layout(Tables, [list(range(1, 14)), list(range(1, 9)), list(range(1, 4))])
    assert spans == [(0, 13), (16, 24), (24, 27)]
    assert seg[:13].tolist() == [1] * 13 and seg[13:16].tolist() == [2] * 3
    assert seg[16:24].tolist() == [3] * 8 and seg[24:27].tolist() == [5] * 3 and seg[27:32].tolist() == [6] * 5
    assert not seg[32:].any() and not x[13:16].any() and x[16, 0] == 1
    with pytest.raises(ValueError):
        R.layout(Tables, [list(range(200)), list(range(60))])


def test_states_layout_round_trip():
    x = np.arange(R.TOKENS * R.D, dtype=np.float32).reshape(R.TOKENS, R.D)
    packed = R.pack_states(x)
    assert packed.shape == (32, 48, 8, 8) and packed[3, 5, 2, 7] == x[26, 47]
    out = np.zeros((2, 32, R.OUT // 4), np.float32)
    out[:, :, :1536] = x.reshape(32, 2, 4, R.D).transpose(1, 0, 2, 3).reshape(2, 32, 1536)
    assert np.array_equal(R.unpack_out(out.tobytes()), x)


def test_wide_weight_packet_is_an_element_pair():
    rng = np.random.default_rng(4)
    codes = rng.integers(-127, 128, (768, 768)).astype(np.int8)
    scale = R.bf16(rng.uniform(0.001, 0.01, 768).astype(np.float32))
    bias = rng.standard_normal(768).astype(np.float32)
    packets = R.Model.weight_packets(codes, scale, bias)
    assert packets.shape == (96, 2, 4096)
    for p, kb, k, n in ((0, 0, 0, 0), (7, 63, 7, 7), (95, 64, 0, 3), (40, 95, 5, 6)):
        element, at = (0, kb * 64) if kb < 64 else (1, (kb - 64) * 64)
        assert packets[p, element, at + k * 8 + n].view(np.int8) == codes[8 * p + n, 8 * kb + k]
    assert np.array_equal(packets[9, 1, 3072:3328].view(np.float32).reshape(8, 8), np.tile(bias[72:80], (8, 1)))
    assert np.array_equal(packets[9, 1, 3328:3456].view(np.uint16).reshape(8, 8), np.tile(R.bf16_bits(scale[72:80]), (8, 1)))
    assert not packets[:, 1, 2048:3072].any() and not packets[:, 1, 3456:].any()


def test_wide_states_layout_round_trip():
    g = R.WIDE
    x = np.arange(g.tokens * g.d, dtype=np.float32).reshape(g.tokens, g.d)
    cores = R.pack_states(x).reshape(g.cores, -1).view(np.uint8)
    out = np.zeros((2, g.cores, g.out), np.uint8)
    out[0] = cores[:, :g.out]
    out[1, :, :cores.shape[1] - g.out] = cores[:, g.out:]
    assert np.array_equal(R.unpack_wide_out(out.tobytes()), x)


def test_rotary_table_holds_each_position_as_bf16_parts_by_chunk():
    seg = np.zeros(128, np.int32)
    seg[:13], seg[13:16] = 1, 2          # one text of 13 tokens; its spare rows have position 0
    seg[16:40] = 3                       # the next text starts again at position 0
    frequencies = R.rope_frequencies(160000.0, 8 ** (2 / 64))
    table = R.rope_table(seg, frequencies).view(np.uint16).reshape(16, 2048)[:, :1536].reshape(16, 4, 6, 8, 8)
    part = (table.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    position = np.zeros(128)
    position[:13], position[16:40] = np.arange(13), np.arange(24)
    angle = (position[:, None] * frequencies[None, :].astype(np.float64)).reshape(16, 8, 4, 8).transpose(0, 2, 1, 3)
    for k, want in enumerate((np.cos(angle), np.sin(angle), -np.sin(angle))):
        assert np.abs(part[:, :, 2 * k] + part[:, :, 2 * k + 1] - want).max() < 2.0 ** -15
        assert np.abs(part[:, :, 2 * k] - want).max() <= 2.0 ** -8
    assert abs(frequencies[1] - 160000.0 ** (-1 / 32) / 8 ** (1 / 32)) < 1e-7


def test_gated_ffn_group_is_gate_then_up_then_down_in_the_weight_stream():
    rng = np.random.default_rng(5)
    d = 768
    t = {'word': np.zeros((4, d), np.float32), 'type': np.zeros((1, d), np.float32), 'gate': np.str_('silu'),
         'rope_frequencies': R.rope_frequencies(1000.0), 'norm.weight': np.ones(d, np.float32), 'norm.bias': np.zeros(d, np.float32)}
    for n in ('q', 'k', 'v', 'o'):
        t[f'0.{n}.weight'], t[f'0.{n}.bias'] = np.zeros((d, d), np.float32), np.zeros(d, np.float32)
    marks = {'gate': 1.0, 'up': 2.0, 'down': 3.0}
    t['0.gate.weight'], t['0.up.weight'] = np.full((4 * d, d), marks['gate'], np.float32), np.full((4 * d, d), marks['up'], np.float32)
    t['0.down.weight'] = np.full((d, 4 * d), marks['down'], np.float32)
    for n, size in (('gate', 4 * d), ('up', 4 * d), ('down', d), ('norm1', d), ('norm2', d)):
        t[f'0.{n}.bias'] = np.zeros(size, np.float32)
    t['0.norm1.weight'] = t['0.norm2.weight'] = np.ones(d, np.float32)
    model = R.Model(t)
    pairs = model.weight_stream().reshape(-1, R.ELEMENT)
    assert len(pairs) == 1 + 16 * 96 + 2
    scales = pairs[:, 4096 + 3328:4096 + 3330].copy().view(np.uint16)[:, 0]     # a packet's first row scale (bf16 bits)
    ffn = 1 + 4 * 96 + 1
    order = [float((np.uint32(scales[ffn + g * 96]) << 16).view(np.float32)) * 127 for g in range(12)]
    # A flat row's codes stop at the sum bound, so compare the scales by ratio.
    assert np.allclose(np.array(order) / order[0], [marks[n] for _ in range(4) for n in ('gate', 'up', 'down')], rtol=0.01)


def test_wide_slot_control_holds_the_slot_ids_and_the_kv_places_hold_their_keys():
    seg = np.zeros(4 * 128, np.int32)
    seg[:300], seg[300:304], seg[384:400] = 1, 2, 3
    control = R.wide_slot_control(seg, R.WIDE)
    assert control.shape == (2, 4, 1024)
    for first in range(2):
        for slot in range(4):
            assert tuple(control[first, slot, :2]) == (slot, first)
            assert np.array_equal(control[first, slot, 16:144], seg[slot * 128:(slot + 1) * 128])
            assert not control[first, slot, 144:].any()
    places = R.key_segments(seg, R.WIDE).reshape(12, 4, 16, 512)      # [head][slot][core][2048 bytes as int32]
    assert np.array_equal(places[:, :, :, 288:296], np.broadcast_to(seg.reshape(1, 4, 16, 8), (12, 4, 16, 8)))
    places[:, :, :, 288:296] = 0
    assert not places.any()
