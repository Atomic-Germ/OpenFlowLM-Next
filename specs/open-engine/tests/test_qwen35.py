# Traces: OPEN-SPEC-DERIVE, OPEN-FAMILY-QWEN35, OPEN-PACK-PLAN (canonical spec: specs/open-engine/spec.md)
"""Qwen3.5 dense: the derivation from the four published shapes, the composed
layout (the MoE recipe's attention half + the dense recipe's FFN half), the
programs, and the two new pack ops.

The config fixtures are the models' own `config.json`, unedited:
`config_qwen35_9b.json` is OFLM's flat container config for
`Atomic-Germ/Qwen3.8-Distilled-9B-NPU2`; the 4B / 2B are the matching
`Atomic-Germ` containers; the 0.8B is `Qwen/Qwen3.5-0.8B`, whose shape lives in
a nested `text_config` with `model_type: qwen3_5_text`.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from recipes import pack, qwen35 as Q35, qwen36moe as Q36
from recipes.catalogue import LIMITS, OpRangeError
from recipes.families import family_module
from recipes.load import load_spec
from recipes.manifest import manifest
from recipes.spec import FULL, LINEAR, ModelSpec, SpecError, hf_model_types

FIX = Path(__file__).resolve().parent / "fixtures"
SPEC_9B = Path(__file__).resolve().parents[3] / "open_kernels" / "recipes" / "specs" / "qwen35-9b.json"


@pytest.mark.parametrize(("size", "kv_heads"), [("2b", 2), ("4b", 4), ("9b", 4)])
def test_dense_gguf_flash_selects_the_models_kv_geometry(size, kv_heads, monkeypatch):
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH", "1")
    monkeypatch.delenv("QWEN35_GGUF_FLASH_MAX_CTX", raising=False)
    spec = ModelSpec.from_hf_config(cfg(size))
    m = manifest(spec, max_ctx=262144)
    full = m["gguf"]["layer_types"]["full_attention"]["gemm_block"]
    assert "attn_fa" not in m["layer_types"]["full_attention"]["gemm_block"]
    assert full["attn_block"]["l_max"] == 4096
    assert full["attn_fa"]["l_max"] == 8192
    assert full["attn_fa"]["kernels"]["8192"] == "fa8192"
    env = m["builds"]["fa8192"]["env"]
    assert env["AF_KV_HEADS"] == str(kv_heads)
    assert int(env["AF_KV_LD"]) * 2 == m["gguf"]["layer_types"]["full_attention"]["buffers"]["state"]["row"]


def test_dense_gguf_flash_can_export_sparse_tiers_to_native_context(monkeypatch):
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH_MAX_CTX", "262144")
    m = manifest(ModelSpec.from_hf_config(cfg("2b")), max_ctx=262144)
    fa = m["gguf"]["layer_types"]["full_attention"]["gemm_block"]["attn_fa"]
    assert fa["l_max"] == 262144
    assert list(map(int, fa["kernels"]))[-7:] == [32768, 49152, 65536, 98304, 131072, 196608, 262144]
    assert m["builds"]["fa262144"]["env"]["AF_MAX_ROWS"] == "262144"


def test_all_q8_dense_gguf_can_use_single_pass_bf16_gemms(monkeypatch):
    monkeypatch.setenv("QWEN35_GGUF_BF16", "1")
    spec = replace(ModelSpec.from_hf_config(cfg("2b")), quant=dict.fromkeys(Q35.Q8_ROLES, "q8"))
    m = manifest(spec)
    assert m["manifest_version"] == 2
    assert m["gguf"]["manifest_version"] == 3
    for kind, layer in m["gguf"]["layer_types"].items():
        base = m["layer_types"][kind]["gemm_block"]
        assert base.get("out_split") or any(step.get("split") for step in base["program"])
        assert all(step["kernel"] in m["builds"] for step in base["program"] + base["ffn_program"])
        route = layer["gemm_block"]
        assert not route.get("out_split")
        for step in route["program"] + route["ffn_program"]:
            assert not step.get("split")
            assert m["kernels"].get(step["kernel"]) is None
            assert m["gguf"]["kernels"][step["kernel"]]["context"] == "gemmb"
        for weight in {**route["weights"], **route["ffn_weights"]}.values():
            assert all(op["op"] == "q35_bf16" for op in weight["pack"])


@pytest.mark.parametrize("size", ["4b", "9b"])
def test_compact_dense_gguf_bf16_keeps_decode_weight_law(monkeypatch, size):
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH", "1")
    monkeypatch.delenv("QWEN35_GGUF_BF16", raising=False)
    spec = ModelSpec.from_hf_config(cfg(size))
    before = manifest(spec)["gguf"]
    monkeypatch.setenv("QWEN35_GGUF_BF16", "1")
    result = manifest(spec)
    after = result["gguf"]
    assert after["manifest_version"] == 3
    for kind, layer in after["layer_types"].items():
        old = before["layer_types"][kind]
        assert layer["pack"] == old["pack"]
        assert layer["program"] == old["program"]
        gemm = layer["gemm_block"]
        assert all(step["kernel"].startswith("gemmb_") for step in gemm["program"] + gemm["ffn_program"])
        for weight in {**gemm["weights"], **gemm["ffn_weights"]}.values():
            assert weight["from"] == "pack"
            assert all(op["op"] == "q35_bf16" and op["via"] == "q4_1" for op in weight["pack"])
    assert after["layer_types"]["full_attention"]["gemm_block"]["attn_fa"] == (
        before["layer_types"]["full_attention"]["gemm_block"]["attn_fa"])
    assert not any(name.startswith("gemmb_") for name in result["kernels"])


@pytest.mark.parametrize("size", ["2b", "4b", "9b"])
def test_dense_qwen_gguf_verify_reuses_decode_pack_and_has_rollback_slots(monkeypatch, size):
    spec = ModelSpec.from_hf_config(cfg(size))
    if size == "2b":
        spec = replace(spec, quant=dict.fromkeys(Q35.Q8_ROLES, "q8"))
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH_MAX_CTX", "262144")
    monkeypatch.setenv("QWEN35_GGUF_BF16", "1")
    monkeypatch.delenv("QWEN35_GGUF_VERIFY", raising=False)
    before = manifest(spec, max_ctx=262144)
    monkeypatch.setenv("QWEN35_GGUF_VERIFY", "1")
    result = manifest(spec, max_ctx=262144)
    gguf = result["gguf"]
    assert result["layer_types"] == before["layer_types"]
    assert result["tail"] == before["tail"]
    assert gguf["pack"] == before["gguf"]["pack"]
    assert "verify_tail" not in result
    assert gguf["globals"]["vxres"] == 2 * spec.hidden * 4
    assert gguf["globals"]["vlogits"] == 2 * spec.vocab * 4
    for kind, layer in gguf["layer_types"].items():
        assert layer["pack"] == before["gguf"]["layer_types"][kind]["pack"]
        assert layer["gemm_block"] == before["gguf"]["layer_types"][kind]["gemm_block"]
        verify = layer["verify"]
        assert verify["rows"] == 2
        assert verify["state_slots"] == (3 if kind == "linear_attention" else 0)
        assert verify["act"] == 2 * layer["buffers"]["act"]
    assert gguf["kernels"]["dv_ax"]["patch"] == "attnpos"
    assert gguf["layer_types"]["full_attention"]["gemm_block"]["attn_fa"]["kernels"]["262144"] == "fa262144"
    assert result["builds"]["dv_lm"]["env"]["LMHEAD_ROWS"] == "2"


@pytest.mark.parametrize("size,rows", [("4b", 3), ("4b", 4), ("9b", 3), ("9b", 4)])
def test_dense_qwen_gguf_wide_verify_rows_slots_and_paired_head(monkeypatch, size, rows):
    spec = ModelSpec.from_hf_config(cfg(size))
    for name, value in (("QWEN35_GGUF_BLOCK", "1"), ("QWEN35_GGUF_VERIFY", "1"), ("QWEN35_GGUF_VERIFY_ROWS", str(rows))):
        monkeypatch.setenv(name, value)
    result = manifest(spec)
    gguf = result["gguf"]
    assert gguf["globals"]["vxres"] == rows * spec.hidden * 4
    assert gguf["globals"]["vlogits"] == rows * spec.vocab * 4
    for kind, layer in gguf["layer_types"].items():
        assert layer["verify"]["rows"] == rows
        assert layer["verify"]["state_slots"] == (rows + 1 if kind == "linear_attention" else 0)
        assert layer["verify"]["act"] == rows * layer["buffers"]["act"]
    heads = [s["args"][1:] for s in gguf["verify_tail"] if s["kernel"] == "dv_lm"]
    head_rows = 4 if rows == 4 and size == "4b" else 2
    if head_rows == rows:
        assert heads == [["vhn", "vlogits"]]
    else:
        assert heads == [["vhn@0:2", "vlogits@0:2"], ["vhn@" + str(rows - 2) + ":2", "vlogits@" + str(rows - 2) + ":2"]]
    for name in ("dv_lx", "dv_ax"):
        assert result["builds"][name]["env"]["VERIFY_ROWS"] == str(rows)
        assert result["builds"][name]["build_dir"].endswith(f"_r{rows}")
    assert result["builds"]["dv_lm"]["env"]["LMHEAD_ROWS"] == str(head_rows)
    assert Q35.probe_env()["QWEN35_GGUF_VERIFY_ROWS"] == str(rows)


@pytest.mark.parametrize("size", ["4b", "9b"])
def test_dense_qwen_gguf_verify_set_of_2_and_4_rows(monkeypatch, size):
    spec = ModelSpec.from_hf_config(cfg(size))
    for name, value in (("QWEN35_GGUF_BLOCK", "1"), ("QWEN35_GGUF_VERIFY", "1"), ("QWEN35_GGUF_VERIFY_ROWS", "4,2")):
        monkeypatch.setenv(name, value)
    result = manifest(spec)
    gguf = result["gguf"]
    assert gguf["globals"]["vxres"] == 4 * spec.hidden * 4
    for kind, layer in gguf["layer_types"].items():
        assert layer["verify"]["rows"] == 4
        (narrow,) = layer["verify_narrow"]
        assert narrow["rows"] == 2 and narrow["act"] == 2 * layer["buffers"]["act"]
        assert narrow["state_slots"] == (3 if kind == "linear_attention" else 0)
        assert narrow["program"][0]["kernel"] == ("dv2_lx" if kind == "linear_attention" else "dv2_ax")
    tail2 = gguf["verify_narrow_tails"]["2"]
    head2 = "dv2_lm" if size == "4b" else "dv_lm"
    assert tail2[-1] == {"op": "run", "kernel": head2, "args": ["lmpool", "vhn@0:2", "vlogits@0:2"]}
    assert [s["args"][-1] for s in tail2[:-1]] == ["vhn@0", "vhn@1"]
    assert gguf["kernels"]["dv2_ax"]["patch"] == "attnpos"
    assert result["builds"]["dv2_lx"]["env"] == {"VLX_PART": "0"}
    assert result["builds"]["dv_lx"]["env"]["VERIFY_ROWS"] == "4"
    assert result["builds"][head2]["env"]["LMHEAD_ROWS"] == "2"
    assert ("dv2_lm" in result["builds"]) == (size == "4b")


def test_dense_qwen_gguf_wide_verify_refuses_the_q8_2b(monkeypatch):
    spec = replace(ModelSpec.from_hf_config(cfg("2b")), quant=dict.fromkeys(Q35.Q8_ROLES, "q8"))
    for name, value in (("QWEN35_GGUF_BLOCK", "1"), ("QWEN35_GGUF_VERIFY", "1"), ("QWEN35_GGUF_VERIFY_ROWS", "4")):
        monkeypatch.setenv(name, value)
    with pytest.raises(Exception, match="past two rows"):
        manifest(spec)


@pytest.mark.parametrize("size", ["2b", "4b", "9b"])
def test_dense_qwen_gguf_block_ax_and_verifier_share_padding(monkeypatch, size):
    spec = ModelSpec.from_hf_config(cfg(size))
    if size == "2b":
        spec = replace(spec, quant=dict.fromkeys(Q35.Q8_ROLES, "q8"))
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    monkeypatch.setenv("QWEN35_GGUF_VERIFY", "1")
    for name in ("QWEN35_GGUF_AX_BLOCK4", "ATTN_RB", "OPEN_LAYER_ONE_CTX", "QWEN35_AX_KVSLICE"):
        monkeypatch.delenv(name, raising=False)
    control = manifest(spec)["gguf"]
    monkeypatch.setenv("QWEN35_GGUF_AX_BLOCK4", "1")
    probe = manifest(spec)["gguf"]
    assert Q35.probe_env()["QWEN35_GGUF_AX_BLOCK4"] == "1"
    # the 4B / 9B decode layer reads per-core windows (QWEN35_AX_KVSLICE_MEASURED); the verifier keeps the padded walk
    sliced = size in ("4b", "9b")
    for name in ("ax", "dv_ax"):
        assert control["kernels"][name].get("rb") is None
        assert control["kernels"][name].get("kvslice") is None
        if name == "ax" and sliced:
            assert probe["kernels"][name].get("rb") is None
            assert probe["kernels"][name]["kvslice"] == 4
        else:
            assert probe["kernels"][name]["rb"] == 4
        assert probe["kernels"][name]["patch"] == "attnpos"
    assert probe["layer_types"] == control["layer_types"]
    monkeypatch.setenv("QWEN35_AX_KVSLICE", "0")
    assert manifest(spec)["gguf"]["kernels"]["ax"]["rb"] == 4


def cfg(name: str) -> dict:
    return json.loads((FIX / f"config_qwen35_{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec9():
    return load_spec(SPEC_9B)


@pytest.fixture(scope="module")
def unvalidated(monkeypatch_module=None):
    return None


# ---------------------------------------------------------------- derivation
def test_the_four_published_shapes_derive():
    """The plan's size table, read off the models' own config.json."""
    want = {
        # name: (hidden, layers, intermediate, heads, kv, lin_value_heads)
        "9b":   (4096, 32, 12288, 16, 4, 32),
        "4b":   (2560, 32,  9216, 16, 4, 32),
        "2b":   (2048, 24,  6144,  8, 2, 16),
        "0p8b": (1024, 24,  3584,  8, 2, 16),
    }
    for name, (hid, nl, ff, nh, kvh, lvh) in want.items():
        s = ModelSpec.from_hf_config(cfg(name))
        assert s.family == "qwen35", name
        assert (s.hidden, s.num_layers, s.intermediate) == (hid, nl, ff), name
        assert (s.num_heads, s.num_kv_heads, s.lin_value_heads) == (nh, kvh, lvh), name
        assert s.num_experts == 0 and s.moe_intermediate == 0 and s.shared_expert_intermediate == 0, name
        # the MoE's layer pattern, head dim, partial RoPE, gate, conv, key heads and vocab
        assert s.layer_types == tuple(FULL if (l + 1) % 4 == 0 else LINEAR for l in range(nl)), name
        assert (s.head_dim, s.rotary_dim, s.rope_theta) == (256, 64, 1e7), name
        assert s.attn_gate is True and s.qk_norm is True, name
        assert (s.lin_key_heads, s.lin_key_dim, s.lin_value_dim, s.conv_kernel) == (16, 128, 128, 4), name
        assert s.vocab == 248320 and s.activation == "silu" and s.norm_eps == 1e-6, name


def test_the_nested_text_config_is_read():
    """Qwen's own repos wrap the text tower in `text_config` (model_type qwen3_5_text);
    OFLM's containers flatten it (model_type qwen3_5). Both derive the same tower."""
    stock = cfg("0p8b")
    assert stock["model_type"] == "qwen3_5" and stock["text_config"]["model_type"] == "qwen3_5_text"
    a = ModelSpec.from_hf_config(stock)
    b = ModelSpec.from_hf_config(stock["text_config"])
    da, db = a.to_dict(), b.to_dict()
    da.pop("extra"), db.pop("extra")
    assert da == db
    assert sorted(hf_model_types("qwen35")) == ["qwen3_5", "qwen3_5_text"]


def test_gguf_stack_comes_from_the_target_tensor_inventory():
    # This abbreviated inventory changes the first attention position and includes an MTP tail.
    metadata = {"general.architecture": "qwen35"}
    metadata.update({f"qwen35.{key}": value for key, value in {
        "block_count": 25, "embedding_length": 2048, "feed_forward_length": 6144,
        "attention.head_count": 8, "attention.head_count_kv": 2, "attention.key_length": 256,
        "vocab_size": 248320, "full_attention_interval": 4,
        "rope.dimension_count": 64, "rope.freq_base": 1e7,
        "ssm.conv_kernel": 4, "ssm.group_count": 16, "ssm.time_step_rank": 16,
        "ssm.state_size": 128, "ssm.inner_size": 2048,
    }.items()})
    tensors = {"blk.0.attn_q.weight", "blk.3.attn_qkv.weight", "blk.23.attn_q.weight",
               "blk.24.attn_q.weight", "blk.24.nextn.eh_proj.weight"}
    spec = ModelSpec.from_gguf_metadata(metadata, tensors)
    assert spec.family == "qwen35"
    assert spec.num_layers == 24
    assert spec.layer_types[:4] == (FULL, LINEAR, LINEAR, LINEAR)
    assert spec.layer_types[-1] == FULL


def test_the_moe_model_type_still_derives_to_qwen36moe():
    moe = {"model_type": "qwen3_5_moe", "hidden_size": 2048, "num_hidden_layers": 40,
           "full_attention_interval": 4, "vocab_size": 248320, "head_dim": 256,
           "num_attention_heads": 16, "num_key_value_heads": 2, "rope_theta": 1e7,
           "partial_rotary_factor": 0.25, "attn_output_gate": True,
           "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
           "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256,
           "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512}
    assert ModelSpec.from_hf_config(moe).family == "qwen36moe"
    assert family_module("qwen35") is Q35 and family_module("qwen3_5" if False else "qwen36moe") is Q36


def test_a_qwen35_config_without_a_dense_ffn_is_refused():
    bad = dict(cfg("9b"))
    bad.pop("intermediate_size")
    with pytest.raises(SpecError, match="intermediate_size"):
        ModelSpec.from_hf_config(bad)
    moe_ish = dict(cfg("9b"), num_experts=64)
    with pytest.raises(SpecError, match="num_experts"):
        ModelSpec.from_hf_config(moe_ish)


def test_the_checked_in_spec_is_the_9b_config(spec9):
    d = ModelSpec.from_hf_config(cfg("9b"), real_vocab=spec9.real_vocab).to_dict()
    got = spec9.to_dict()
    d.pop("extra"), got.pop("extra")
    assert d == got


# ---------------------------------------------------------- composed layout
SHARED_CONSTANTS = [
    "C_LNW", "C_SIDE", "C_NW", "GLUE_SIDE_BYTES", "SIDE_ALPHA", "SIDE_BETA", "SIDE_SMALL", "SIDE_CONV",
    "A_XN", "A_QKV", "A_Z", "A_VEC", "A_O", "A_OG", "A_OUT",
    "CA_LNW", "CA_POSTLN", "CA_META", "AA_XN", "AA_QG", "AA_KVN", "AA_OG", "AA_OUT",
    "S_ROWS", "S_HEAD_BYTES", "STATE_S_OFF", "STATE_BYTES", "KV_ROW", "PTAB_ROW",
    "LMHEAD_BAND_BYTES", "LMHEAD_BANDS", "LMHEAD_POOL_BYTES", "ELN", "E_A",
]


def _dense_twin(spec, intermediate: int):
    """The same spec with the MoE block swapped for a dense FFN of the given width."""
    d = spec.to_dict()
    d.update(family="qwen35", intermediate=intermediate, num_experts=0, experts_per_tok=0,
             moe_intermediate=0, shared_expert_intermediate=0)
    return ModelSpec.from_dict(d)


def test_the_attention_half_is_the_moe_recipes():
    """Swapping ONLY the FFN moves nothing in the DeltaNet / attention half: the 27B spec
    and a dense twin of it (an FFN narrow enough to keep 10 KB weight elements, so the
    element size is the same variable) give identical shared constants -- and they do
    because `qwen35.layout` IS `qwen36moe.layout(..., ffn='dense')`, not a re-derivation."""
    from recipes.load import default_spec

    moe = default_spec()
    twin = _dense_twin(moe, 4096)
    a, b = Q36.layout(moe), Q35.layout(twin)
    assert Q35.common(twin).CALL_BYTES == Q36.common(moe).CALL_BYTES     # like for like
    diff = {k: (getattr(a, k), getattr(b, k)) for k in SHARED_CONSTANTS
            if getattr(a, k) != getattr(b, k)}
    assert diff == {}


def test_the_composition_calls_the_moe_recipe_not_a_copy(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    assert Q35.layout(spec9) == Q36.layout(spec9, 4096, "dense")
    assert Q35.common(spec9) == Q36.common(spec9, "dense")
    R = Q35.recipe(spec9)
    assert R.linear == Q36.linear(spec9) and R.attn == Q36.attn(spec9)   # unbranched by the FFN
    assert R.kind == "dense" and R.ffn == Q36.ffn_geometry(spec9)


def test_the_9b_deltanet_and_attention_constants(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    R = Q35.recipe(spec9)
    C, L, D, A = R.common, R.layout, R.linear, R.attn
    # 5 KB weight elements: the 12288-wide down table leaves no room for two 10 KB ones
    assert C.PER_CALL == 1 and C.CALL_BYTES == 5120
    assert C.TAB_BYTES == 2 * 12288 + 12288 // 4 and C.KWIDE == 12288 and C.H_TAB_OFF == 0
    # DeltaNet on 5 KB elements: 10 rows per element, 13 slices, 130 padded rows
    assert (C.DN_ROWS, C.DN_SLICES, C.DN_PAD, C.DN_HEADS_PC, C.DN_DIM) == (10, 13, 130, 4, 128)
    assert L.S_ROWS == 130 and L.S_HEAD_BYTES == 130 * 128 * 4
    assert L.STATE_S_OFF == 3 * 8192 * 2 and L.STATE_BYTES == L.STATE_S_OFF + 32 * L.S_HEAD_BYTES
    # 8 KB norm elements at HID 4096 (R5: ln_fn's five-in / three-out form does not fit)
    assert L.ELN == 8192 and C.HID == 4096
    # the linear layer's GEMV band counts
    assert (D.QKV_PC, D.Z_PC, D.OUT_PC) == (16, 8, 8) and (D.QKV_DIM, D.VW, D.OUT_K) == (8192, 4096, 4096)
    assert (D.NCH, D.NHEAD, D.NT, D.AB_ELEMS, D.NG, D.KEY_WIDTH) == (8192, 32, 8, 64, 4, 2048)
    # the attention layer: 16 q heads over 4 kv heads, HD 256, 2 f32 heads per element, 4 og heads
    assert (A.NH, A.KVH, A.HD, A.ROT) == (16, 4, 256, 64)
    assert (A.QW, A.KVW, A.E_A, A.HPE, A.HPO) == (4096, 1024, 2048, 2, 4)
    assert (A.Q_AIN_ELEMS, A.K_AIN_ELEMS, A.OG_AOUT_ELEMS) == (8, 2, 4)
    assert L.KV_ROW == 4096 and L.PTAB_ROW == 2048


def test_the_ffn_half_is_the_dense_recipes_arithmetic(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    R = Q35.recipe(spec9)
    F, L = R.ffn, R.layout
    hid, ff, n = 4096, 12288, 8
    assert F.FF == ff and F.UP_PC == ff // 64 // n and F.DOWN_PC == hid // 64 // n
    assert (F.MS_U, F.MS_G, F.MS_FLOATS) == (0, 64, 128)          # dense.geometry's scratch
    assert (F.XN_ELEMS, F.XM_ELEMS, F.H_ELEMS) == (2, 2, 12)
    assert R.linear.OG_ELEMS == 2 and R.attn.OG_ELEMS == 2   # og: bf16[VW] / bf16[QW]
    # the pool holds q4-sized up | gate | down, and both layer types see them at the same offsets
    up = Q36.q4_bytes(ff, hid)
    assert L.POOL_FFN_UP == 0 and L.POOL_FFN_GATE == up and L.POOL_FFN_DOWN == 2 * up
    assert Q36.q4_bytes(hid, ff) == up
    proj0 = 3 * up
    assert L.POOL_QKV == proj0 and L.POOL_Q == proj0                # the per-type projections follow
    assert L.POOL_BYTES % (1 << 20) == 0 and L.POOL_BYTES >= proj0 + Q36.q4_bytes(hid, 4096) * 2


def test_no_moe_block_and_no_router_anywhere(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    L = Q35.layout(spec9)
    assert (L.C_RW, L.C_SGW, L.CA_RW, L.CA_SGW, L.A_ROUT, L.A_HP, L.AA_ROUT, L.AA_HP) == (0,) * 8
    assert (L.POOL_DOWN, L.POOL_SHARE_UP, L.POOL_SHARE_GATE, L.POOL_SHARE_DOWN) == (0, 0, 0, 0)
    m = manifest(spec9)
    assert "moe" not in m["layout"] and "rout_idx_off" not in m["layout"]
    for lt in m["layer_types"].values():
        names = [o["tensor"] for o in lt["pack"]["consts"] if "tensor" in o]
        assert not any("router" in t or "shared_expert" in t for t in names)
        assert all(o["op"] != "moeroute2" for o in lt["program"])


def test_one_instruction_stream_per_layer_type(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    p = Q35.programs(spec9)
    lin, full = p["layer_types"][LINEAR], p["layer_types"][FULL]
    assert lin["program"] == [{"op": "run", "kernel": "lx",
                               "args": ["pool", "xres", "consts", "state", "act"]}]
    assert full["program"] == [{"op": "run", "kernel": "ax",
                                "args": ["pool", "xres", "consts", "state", "act", "ptab"]}]
    assert p["kernels"]["ax"]["patch"] == "attnpos" and p["kernels"]["lx"].get("patch", "") == ""
    assert [s["kernel"] for s in p["tail"]] == ["ln", "lm"]
    assert p["contexts"]["lm"] == "lm_head_q8/final.xclbin"        # the q8 head, as the MoE family
    b = Q35.builds(spec9)
    assert b["lx"]["build_dir"] == "layer_x/build_qwen35_lx_h4096"
    assert b["ax"]["build_dir"] == "layer_x/build_qwen35_ax_h4096"
    assert b["lm_head_q8"]["env"]["LMHEAD_K"] == "4096" and b["ln"]["env"]["LN_N"] == "4096"


def test_the_pack_plan_names_the_containers_tensors(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    plan = Q35.pack_plan(spec9)
    lin = plan["layer_types"][LINEAR]
    ops = {o["tensor"]: o for o in lin["pool"] + lin["consts"] if "tensor" in o}
    assert all(t.startswith("model.layers.{l}.") for t in ops), sorted(ops)
    # the three tensors the MoE container does not have in this form. ssm_out_proj is q8
    # here and q4_1 in the 35B's container, and the plan is the SAME op either way: the
    # packers re-quantise a q8 source transparently (OPEN-PACK-PLAN).
    out = ops["model.layers.{l}.linear_attn.ssm_out_proj.weight"]
    assert out["op"] == "std_perm" and "chunk_bytes" not in out and out["in_dim"] == 4096
    assert out["nch"] == Q36.q4_chunks(4096, 4096) and out["dst"] == Q35.layout(spec9).C_WOUT
    for kind in ("alpha", "beta"):
        t = ops[f"model.layers.{{l}}.linear_attn.ssm_{kind}_proj.bf16.weight"]
        assert t["op"] == "transpose" and t["rows"] == 32 and t["cols"] == 4096 and t["elem"] == 2
    # the FFN comes through the dense recipe's std_perm
    for kind, in_dim in (("up", 4096), ("gate", 4096), ("down", 12288)):
        t = ops[f"model.layers.{{l}}.mlp.{kind}_proj.weight"]
        assert t["op"] == "std_perm" and t["in_dim"] == in_dim
    full = plan["layer_types"][FULL]
    fops = {(o["tensor"], o.get("chunk0", 0)): o for o in full["pool"]}
    nq = Q36.q4_chunks(4096, 4096)
    assert fops[("model.layers.{l}.self_attn.q_proj.weight", nq)]["nch"] == nq   # the fused q | gate split
    assert plan["lm_head"]["ops"][0]["op"] == "lmhead_q8"


# ------------------------------------------- the remaining sizes: 16 heads, and the 9B's halves
def _linear(name: str, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    spec = ModelSpec.from_hf_config(cfg(name))
    return spec, Q35.recipe(spec)


@pytest.mark.parametrize("name,heads,nch,value_tiles", [("9b", 32, 8192, 4), ("4b", 32, 8192, 4),
                                                        ("2b", 16, 6144, 2), ("0p8b", 16, 6144, 2)])
def test_the_glue_emits_exactly_one_record_per_value_head(name, heads, nch, value_tiles, monkeypatch):
    """The 2B / 0.8B hang: designs/layer_x/lx.py looped the VALUE conv tiles KEY_TILES times,
    so the glue core emitted 4 x 8 = 32 records where the host drains one per value head. The
    two counts are equal only while there are 32 value heads; at 16 there are 2 value tiles
    against 4 key tiles."""
    spec, R = _linear(name, monkeypatch)
    D = R.linear
    assert (D.NHEAD, D.NCH, D.NT) == (heads, nch, nch // 1024)
    assert D.VALUE_TILE0 == 2 * D.KEY_WIDTH // 1024 == 4          # q then k, always 4 tiles
    assert D.NT - D.VALUE_TILE0 == value_tiles                     # what lx.py's VALUE_TILES is
    assert D.HEADS_PER_TILE == 8
    assert (D.NT - D.VALUE_TILE0) * D.HEADS_PER_TILE == D.NHEAD    # the records the host drains
    assert (D.NT - D.VALUE_TILE0 == D.VALUE_TILE0) == (heads == 32)


@pytest.mark.parametrize("name,heads,hid,ab_elems", [("9b", 32, 4096, 64), ("4b", 32, 2560, 40),
                                                     ("2b", 16, 2048, 32), ("0p8b", 16, 1024, 16)])
def test_the_alpha_beta_projection_is_padded_to_the_accumulator_width(name, heads, hid, ab_elems, monkeypatch):
    """dn_glue's accumulator and a W element's row are 32 lanes whatever the head count, so a
    16-head model's projection is packed [hid, 32] with columns 16..31 zero -- a 4 KB element
    stays 64 rows x 32 bf16. AB_ELEMS therefore counts padded elements: hid / 64."""
    spec, R = _linear(name, monkeypatch)
    D, L = R.linear, R.layout
    assert Q36.ab_lanes(spec) == 32 and D.NHEAD == heads
    assert D.AB_ELEMS == ab_elems == hid * 32 * 2 // 4096
    assert L.SIDE_BETA - L.SIDE_ALPHA == hid * 32 * 2 == D.AB_ELEMS * 4096
    # `small` is [A f32[heads] | dt_bias f32[heads]] -- dn_glue.h reads dt_bias at kNHead,
    # not at a fixed 32, and the two `put` caps are the real head count.
    ops = {o["tensor"]: o for o in Q35.pack_plan(spec)["layer_types"][LINEAR]["consts"] if "tensor" in o}
    pre = "model.layers.{l}.linear_attn."
    assert ops[pre + "ssm_a"]["dst"] == L.C_SIDE + L.SIDE_SMALL
    assert ops[pre + "ssm_dt.bias"]["dst"] == L.C_SIDE + L.SIDE_SMALL + heads * 4
    assert ops[pre + "ssm_a"]["cap"] == ops[pre + "ssm_dt.bias"]["cap"] == heads * 4
    for kind in ("alpha", "beta"):
        t = ops[pre + f"ssm_{kind}_proj.bf16.weight"]
        assert (t["rows"], t["cols"]) == (heads, hid)
        # the key appears ONLY when it changes something: a 32-head plan (and its manifest,
        # and its build key) must be the one the 4B and 9B already have.
        assert t.get("dst_rows") == (32 if heads != 32 else None)


@pytest.mark.parametrize("name,halves", [("9b", [32, 32]), ("4b", [32, 8]), ("2b", [32]), ("0p8b", [16])])
def test_the_projection_is_walked_in_4_kb_halves(name, halves, monkeypatch):
    """The 9B's glue core cannot hold bf16[4096]; the xn is re-streamed per 4 KB element and
    each half runs its own weight tiles. The halves are equal only when HID is a multiple of
    2048 -- at HID 2560 the second holds 512 rows, i.e. 8 tiles of 64."""
    spec, R = _linear(name, monkeypatch)
    assert Q35.xn_side_elems(spec) == len(halves) == R.linear.XN_SIDE_ELEMS
    assert Q35.ab_tiles_per_half(spec) == halves
    assert sum(halves) == R.linear.AB_ELEMS


@pytest.mark.parametrize("name,fills", [("9b", 10), ("4b", 10), ("2b", 6), ("0p8b", 6)])
def test_the_glue_side_fills_stay_inside_the_shim_budget(name, fills, monkeypatch):
    """Per accumulator, per half: the xn half then its weight tiles; then `small` and the conv
    taps. The recipe counts them so a too-wide model is refused here, not by a late IRON
    failure. LIMITS['shim_fills'] is 13: three halves walked that way would be 14, so a
    three-half width (the 27B's 5120, or 6144) walks half-outer instead -- each half once,
    then both accumulators' tiles, 3 fills a half -- and the wall moves to four halves."""
    spec, R = _linear(name, monkeypatch)
    assert Q35.glue_side_fills(spec) == fills <= LIMITS["shim_fills"]
    assert R.linear.GLUE_HALF_OUTER is False          # every published size keeps its walk
    for hid, halves, want in ((5120, 3, 11), (6144, 3, 11), (8192, 4, 14)):
        wide = ModelSpec.from_dict(dict(spec.to_dict(), hidden=hid))
        assert Q35.xn_side_elems(wide) == halves
        assert Q35.glue_side_fills(wide) == want
        assert Q36.linear(wide).GLUE_HALF_OUTER is True
    with pytest.raises(OpRangeError, match="side channel needs 14 fills"):
        Q35.recipe(ModelSpec.from_dict(dict(spec.to_dict(), hidden=8192)))


def test_the_catalogue_takes_sixteen_value_heads_and_still_refuses_eight(monkeypatch, capsys):
    """16 value heads entered the validated set with the 2B / 0.8B hardware pass (2026-09-07).
    The knob is validated per point, so 8 -- which nobody has built -- is still refused BY NAME,
    and OPEN_KERNELS_UNVALIDATED is what would let it through, saying so on stderr."""
    from recipes import catalogue

    catalogue.require("deltanet", heads=16, dim=128, key_heads=16, conv_kernel=4)
    for name in ("2b", "0p8b"):
        Q35.recipe(ModelSpec.from_hf_config(cfg(name)))
    assert capsys.readouterr().err == ""

    with pytest.raises(OpRangeError, match=r"deltanet: heads=8 is outside the validated set \{16, 32, 48\}"):
        catalogue.require("deltanet", heads=8, dim=128, key_heads=16, conv_kernel=4)
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    monkeypatch.setattr(catalogue, "_WARNED", set())
    catalogue.require("deltanet", heads=8, dim=128, key_heads=16, conv_kernel=4)
    assert "deltanet: heads=8 is outside the validated set {16, 32, 48}" in capsys.readouterr().err


def test_the_padded_transpose_zeroes_the_unused_lanes():
    """recipes/pack.py's `transpose` with dst_rows: [16, hid] -> [hid, 32], columns 16..31
    zero. src/open_qwen36/pools_test.cpp asserts the same law in C++."""
    rng = np.random.default_rng(13)
    src = rng.integers(1, 65536, (16, 512), dtype=np.uint16)
    dst = np.zeros(512 * 32 * 2, np.uint8)
    pack.apply_op({"op": "transpose", "tensor": "w", "dst": 0, "rows": 16, "cols": 512,
                   "elem": 2, "dst_rows": 32}, _Bytes({"w": src.tobytes()}), 0, dst)
    got = dst.view(np.uint16).reshape(512, 32)
    assert np.array_equal(got[:, :16], src.T)
    assert not got[:, 16:].any()
    # without dst_rows it is the plain transpose it always was
    d2 = np.zeros(512 * 16 * 2, np.uint8)
    pack.apply_op({"op": "transpose", "tensor": "w", "dst": 0, "rows": 16, "cols": 512, "elem": 2},
                  _Bytes({"w": src.tobytes()}), 0, d2)
    assert np.array_equal(d2.view(np.uint16).reshape(512, 16), src.T)
    with pytest.raises(ValueError, match="dst_rows"):
        pack.apply_op({"op": "transpose", "tensor": "w", "dst": 0, "rows": 16, "cols": 512,
                       "elem": 2, "dst_rows": 8}, _Bytes({"w": src.tobytes()}), 0, dst)


def test_every_published_size_composes_and_a_neighbour_nobody_built_does_not(spec9):
    """All four sizes ran on hardware on 2026-09-07, so their points -- lm_head_q8 K 1024 /
    4096, gemv_q4 K 3584, the 8/2 attention tuple, 16 value heads -- are in the catalogue and
    each composes with no override. A width nobody has built is still refused by the first
    template that cannot take it."""
    import dataclasses

    Q35.recipe(spec9)
    for name in ("9b", "4b", "2b", "0p8b"):
        Q35.recipe(ModelSpec.from_hf_config(cfg(name)))
    Q35.recipe(ModelSpec.from_hf_config(cfg("27b")))           # the fifth size, 2026-10-01
    with pytest.raises(OpRangeError, match=r"ln: \('width', 'groups'\) = \(6144, 1\) is outside"):
        Q35.recipe(dataclasses.replace(spec9, hidden=6144))


# ------------------------------------------------- the 27B: hidden 5120, FFN 17408, 48 value heads
PUBLISHED = ("9b", "4b", "2b", "0p8b")


def test_the_27b_config_derives():
    """`Atomic-Germ/Qwen3.8-27B-NPU2`'s own config.json (OFLM's flat container form)."""
    s = ModelSpec.from_hf_config(cfg("27b"))
    assert s.family == "qwen35" and s.num_experts == 0
    assert (s.hidden, s.num_layers, s.intermediate) == (5120, 64, 17408)
    assert (s.num_heads, s.num_kv_heads, s.head_dim, s.rotary_dim) == (24, 4, 256, 64)
    assert (s.lin_key_heads, s.lin_value_heads, s.lin_key_dim, s.lin_value_dim) == (16, 48, 128, 128)
    assert s.layer_types == tuple(FULL if (l + 1) % 4 == 0 else LINEAR for l in range(64))


def test_the_27b_down_gemv_runs_in_two_k_pieces(monkeypatch):
    """FF 17408's activation table is 39 168 B, and a main core is over its L1 with it even at
    5 KB weight elements. The down GEMV runs as two GEMVs over K pieces cut at an f32 element
    of h (1024 values): 8192 + 9216, both K's the GEMV already runs, and the core fits with the
    wider piece's table. Every published size keeps one GEMV and its layout."""
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    s = ModelSpec.from_hf_config(cfg("27b"))
    assert Q36.core_l1(Q36.tab_bytes(17408), Q36.FFN_MS_FLOATS, Q36.DN_SCRATCH_FLOATS, 1) > Q36.L1_BUDGET
    assert Q36.down_split(s) == (8192, 9216)
    R = Q35.recipe(s)
    C, L = R.common, R.layout
    assert R.ffn.DOWN_SPLIT == (8192, 9216) and C.KWIDE == 9216 and C.PER_CALL == 1
    assert Q36.core_l1(C.TAB_BYTES, C.MS_FLOATS, C.DS_FLOATS, C.PER_CALL) == 51456 <= Q36.L1_BUDGET
    # the second piece's output sits right after the first's, in both layer types
    assert L.A_OUT2B == L.A_OUT2 + 5120 * 4 and L.AA_OUT2B == L.AA_OUT2 + 5120 * 4
    assert L.A_BYTES >= L.A_OUT2B + 5120 * 4 and L.AA_BYTES >= L.AA_OUT2B + 5120 * 4
    # a piece of h is whole f32 elements, and each piece's bands are whole half-chunk DMA rows
    for k in R.ffn.DOWN_SPLIT:
        assert k % 1024 == 0 and Q36.band_bytes(k) % (Q36.CHUNK // 2) == 0
    assert sum(Q36.band_bytes(k) for k in R.ffn.DOWN_SPLIT) == Q36.band_bytes(17408)
    for name in PUBLISHED:
        p = ModelSpec.from_hf_config(cfg(name))
        assert Q36.down_split(p) == () and Q35.recipe(p).ffn.DOWN_SPLIT == ()
        assert Q35.layout(p).A_OUT2B == 0 and Q35.layout(p).AA_OUT2B == 0


def test_a_k_piece_is_a_run_of_every_bands_chunks():
    """The split streams each piece as a strided DMA tap over the pool the packer already
    writes -- right only because of the band law: inside a band, pool chunk c covers row half
    c % 2 and k-tile c // 2. So the first 2 K0 / 256 chunks of every FF-wide band are exactly
    a K0-wide band's, in order, and the rest are a (FF - K0)-wide band's with the k-tiles
    shifted by K0 / 256. A different law would leave every number plausible and wrong."""
    from recipes import pack

    hid, ff, k0 = 5120, 17408, 8192
    k1 = ff - k0
    nbands = hid // 64
    rb, kt = (a.reshape(nbands, ff // 128) for a in pack.band_rowblock_ktile(Q36.q4_chunks(hid, ff), ff))
    rb0, kt0 = (a.reshape(nbands, k0 // 128) for a in pack.band_rowblock_ktile(Q36.q4_chunks(hid, k0), k0))
    rb1, kt1 = (a.reshape(nbands, k1 // 128) for a in pack.band_rowblock_ktile(Q36.q4_chunks(hid, k1), k1))
    n0 = k0 // 128
    assert np.array_equal(rb[:, :n0], rb0) and np.array_equal(kt[:, :n0], kt0)
    assert np.array_equal(rb[:, n0:], rb1) and np.array_equal(kt[:, n0:], kt1 + k0 // 256)
    assert n0 * Q36.CHUNK == Q36.band_bytes(k0)          # the tap's offset inside a band


def test_the_27b_glue_is_64_lanes_and_walks_half_outer(monkeypatch):
    """48 value heads do not fit dn_glue's 32-lane accumulator: the projection is packed
    [hid, 64] (columns 48..63 zero), a 4 KB element is 32 rows of it, and glue_ab_w.cc carries
    two 32-lane halves. Three xn halves walked per accumulator would be 14 side fills; walked
    half-outer they are 11. Every published size keeps 32 lanes, 64-row tiles and its walk."""
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    s = ModelSpec.from_hf_config(cfg("27b"))
    D = Q35.recipe(s).linear
    assert (D.AB_LANES, D.AB_ROWS, D.GLUE_HALF_OUTER) == (64, 32, True)
    assert D.AB_ELEMS == 5120 * 64 * 2 // 4096 == 160
    assert Q35.ab_tiles_per_half(s) == [32]*5 and sum(Q35.ab_tiles_per_half(s)) == D.AB_ELEMS
    assert Q35.glue_side_fills(s) == 17
    # one record per value head: 6 value tiles of 8, against 4 key tiles; 3 value heads a key head
    assert (D.NT, D.VALUE_TILE0, D.HEADS_PER_TILE) == (10, 4, 8)
    assert (D.NT - D.VALUE_TILE0) * D.HEADS_PER_TILE == D.NHEAD == 48
    ops = {o["tensor"]: o for o in Q35.pack_plan(s)["layer_types"][LINEAR]["consts"] if "tensor" in o}
    a = ops["model.layers.{l}.linear_attn.ssm_alpha_proj.bf16.weight"]
    assert (a["rows"], a["cols"], a["dst_rows"]) == (48, 5120, 64)
    small = Q35.layout(s).C_SIDE + Q35.layout(s).SIDE_SMALL
    assert ops["model.layers.{l}.linear_attn.ssm_dt.bias"]["dst"] == small + 48 * 4
    for name in PUBLISHED:
        P = Q35.recipe(ModelSpec.from_hf_config(cfg(name))).linear
        assert (P.AB_LANES, P.AB_ROWS, P.GLUE_HALF_OUTER) == (32, 64, False)


def test_the_27b_norm_helper_streams_its_residual(monkeypatch):
    """[x0 x1 w a0 a1] plus an output at 10 KB elements is 67 584 B with the stack, over the
    norm core's 64 KB; split, it never holds more than three inputs and one output (46 KB).
    The published sizes (largest: the 9B's 8 KB, 55 296 B) keep the fused stages."""
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    s = ModelSpec.from_hf_config(cfg("27b"))
    assert Q36.norm_split(s) and Q35.recipe(s).ln_split
    assert 6 * 10240 + Q36.STACK > Q36.NORM_L1 >= 4 * 10240 + Q36.STACK
    for name in PUBLISHED:
        p = ModelSpec.from_hf_config(cfg(name))
        assert not Q36.norm_split(p) and not Q35.recipe(p).ln_split


def test_the_27b_composes_with_no_override(capsys):
    """Its five new points -- ln 5120, lm_head_q8 K 5120, gemv_q4 K 5120, deltanet heads 48
    and the (256, 24, 4) attention tuple -- entered the catalogue with its hardware pass, so
    it composes without OPEN_KERNELS_UNVALIDATED, and asks for no K 17408: the down GEMV runs
    as its two pieces."""
    from recipes import catalogue

    catalogue.require("deltanet", heads=48, dim=128, key_heads=16, conv_kernel=4)
    Q35.recipe(ModelSpec.from_hf_config(cfg("27b")))
    assert capsys.readouterr().err == ""
    with pytest.raises(OpRangeError, match="gemv_q4: K=17408 is outside"):
        catalogue.require("gemv_q4", K=17408, rs=2, rows_per_core=640, per_call=1)


# --------------------------------------------------------------- pack ops
def _q8_chunks(nch: int, rng) -> np.ndarray:
    """Synthetic q8 chunks: 256 bf16 scales then 8192 int8 codes."""
    out = np.zeros((nch, 8704), np.uint8)
    sc = (rng.random((nch, 256), np.float32) * 0.02 + 1e-3).astype(np.float32)
    out[:, :512] = ((sc.view(np.uint32) + 0x7FFF + ((sc.view(np.uint32) >> 16) & 1)) >> 16
                    ).astype(np.uint16).view(np.uint8).reshape(nch, 512)
    out[:, 512:] = rng.integers(-128, 128, (nch, 8192), dtype=np.int8).view(np.uint8)
    return out


def test_requant_q4_1_is_the_optimal_q4_1_of_the_dequantised_q8():
    from q4nx import bf16_to_f32, dq_chunks_q4_1, dq_chunks_q8

    rng = np.random.default_rng(7)
    src = _q8_chunks(12, rng)
    got = pack.requant_q4_1(src)
    assert got.shape == (12, 5120) and got.dtype == np.uint8
    a = dq_chunks_q8(src).astype(np.float64)
    b = dq_chunks_q4_1(got).astype(np.float64)
    # d is the block's stored scale; every value is within d/2 of its q4_1 reading
    d = bf16_to_f32(np.ascontiguousarray(got[:, :512]).view(np.uint16))
    r = np.arange(32)[:, None, None]; bc = np.arange(8)[None, :, None]; i = np.arange(32)[None, None, :]
    dd = d[:, (bc * 32 + r + 0 * i).reshape(-1)].reshape(-1, 32, 8, 32).astype(np.float64)
    assert np.all(np.abs(a - b) <= dd / 2 + 1e-30)
    # and it is a real quantisation, not a copy: 4 bits over a 15-step range
    assert 0.0 < np.abs(a - b).max() and np.abs(a - b).max() < dd.max()
    nib = np.frombuffer(got[:, 1024:].tobytes(), np.uint8)
    assert nib.max() > 0 and (nib >> 4).max() <= 15


def test_transpose_gives_the_bytes_the_moe_packer_copies():
    rng = np.random.default_rng(11)
    src = rng.integers(0, 65536, (32, 4096), dtype=np.uint16)
    dst = np.zeros(4096 * 32 * 2, np.uint8)
    pack.apply_op({"op": "transpose", "tensor": "w", "dst": 0, "rows": 32, "cols": 4096, "elem": 2},
                  _Bytes({"w": src.tobytes()}), 0, dst)
    assert np.array_equal(dst.view(np.uint16).reshape(4096, 32), src.T)


class _Bytes:
    def __init__(self, d):
        self.d = d

    def raw(self, name):
        return self.d[name]


def _shared_q8_vector(nch: int) -> np.ndarray:
    """The vector src/open_qwen36/pools_test.cpp builds, byte for byte: per chunk one LCG
    seeded from the chunk index, 256 bf16 scales with exponent 0x76 (finite and positive,
    so the requantizer sees real ranges) then 8192 int8 codes."""
    M = 0xFFFFFFFF
    out = np.zeros((nch, 8704), np.uint8)
    for c in range(nch):
        s = (0x9E3779B9 * (c + 1)) & M
        sc = np.zeros(256, np.uint16)
        for i in range(256):
            s = (s * 1664525 + 1013904223) & M
            sc[i] = 0x3B00 | (s >> 24)
        out[c, :512] = sc.view(np.uint8)
        for i in range(512, 8704):
            s = (s * 1664525 + 1013904223) & M
            out[c, i] = s >> 24
    return out


def _fnv1a(b) -> int:
    h = 1469598103934665603
    for x in bytes(b):
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def test_the_numpy_and_cpp_packers_agree_byte_for_byte():
    """The gate on the two implementations: both build the same input and both assert the
    same FNV-1a of the output. The C++ half is src/open_qwen36/pools_test.cpp (built and run
    by src/open_qwen36/build.cmd); if either side changes, one of the two fails."""
    out = pack.requant_q4_1(_shared_q8_vector(12))
    assert _fnv1a(out.tobytes()) == 0x4AC3BABAD266DD49, "requant_q4_1 changed; update pools_test.cpp too"
    t = np.frombuffer(bytes(((i * 37 + 11) & 0xFF) for i in range(32 * 64 * 2)), np.uint8)
    td = np.ascontiguousarray(t.reshape(32, 64, 2).transpose(1, 0, 2)).reshape(-1)
    assert _fnv1a(td.tobytes()) == 0xB27D0B6F7149FD83, "transpose changed; update pools_test.cpp too"


def test_the_pack_ops_refuse_a_missing_size():
    dst = np.zeros(64, np.uint8)
    m = _Bytes({"w": b"\0" * 64})
    with pytest.raises(ValueError, match="nch"):
        pack.apply_op({"op": "std_perm", "tensor": "w", "dst": 0, "in_dim": 4096}, m, 0, dst)
    with pytest.raises(ValueError, match="rows"):
        pack.apply_op({"op": "transpose", "tensor": "w", "dst": 0, "cols": 4}, m, 0, dst)


# --------------------------------------------------------------- manifest
def test_the_manifest_fixture_is_current(monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    from make_fixtures import FIXTURE_Q35, fixture_manifest_q35

    assert FIXTURE_Q35.is_file(), "run make_fixtures.py"
    assert json.loads(FIXTURE_Q35.read_text(encoding="utf-8")) == fixture_manifest_q35(), \
        "fixtures/manifest_qwen35_9b.json is stale: run make_fixtures.py"


def test_the_manifest_carries_what_the_engine_needs(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    m = manifest(spec9)
    assert m["family"] == "qwen35" and len(m["layers"]) == 32
    lay = m["layout"]
    assert lay["hidden"] == 4096 and lay["vocab"] == 248320 and lay["chunk_bytes"] == 5120
    assert lay["lmhead_chunk_bytes"] == 8704 and lay["kv_row"] == 4096 and lay["ptab_row"] == 2048
    assert lay["rotary_dim"] == 64 and len(lay["rope_inv_freq"]) == 32
    assert m["hf_config_check"]["model_type"] == ["qwen3_5", "qwen3_5_text"]
    assert m["hf_config_check"]["intermediate_size"] == 12288
    assert "num_experts" not in m["hf_config_check"]
    for lt, d in m["layer_types"].items():
        assert len(d["program"]) == 1 and d["program"][0]["op"] == "run"
        assert d["pack"]["pool"] and d["pack"]["consts"]
    assert m["layer_types"][FULL]["buffers"]["state"] == {"kind": "kv", "row": 4096}
    assert m["layer_types"][LINEAR]["buffers"]["state"]["kind"] == "linear"


# ------------------------------------------------ the block prefill route (OPEN-PREFILL-BATCH)
T = 256


def _run(kernel, w, x, y):
    return {"op": "run", "kernel": kernel, "args": [w, x, y]}


def test_the_9b_carries_the_35b_route_with_a_dense_ffn(spec9, monkeypatch):
    """The linear / full halves are the 35B's; the MoE block is replaced by up|gate then
    down over the block -- the shared expert's two GEMMs without its sigmoid gate."""
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    m = manifest(spec9)
    lin = m["layer_types"][LINEAR]
    full = m["layer_types"][FULL]
    lg, fg = lin["gemm_block"], full["gemm_block"]
    assert (lg["kind"], lg["t"], fg["kind"], fg["t"]) == ("linear", T, "full", T)
    assert lg["program"] == [_run("gemm_n12288_k4096", "gqkvz_w", "gemm_x_k4096", "gemm_y_n12288"),
                             _run("gemm_n4096_k4096", "gout_w", "gemm_x_k4096", "gemm_y_n4096")]
    assert fg["program"] == [_run("gemm_n10240_k4096", "gqkvg_w", "gemm_x_k4096", "gemm_y_n10240"),
                             _run("gemm_n4096_k4096", "go_w", "gemm_x_k4096", "gemm_y_n4096")]
    ffn = [_run("gemm_n24576_k4096", "gffn_ug_w", "gemm_x_k4096", "gemm_y_n24576"),
           _run("gemm_n4096_k12288", "gffn_down_w", "gemm_x_k12288", "gemm_y_n4096")]
    for gb, d in ((lg, lin), (fg, full)):
        assert gb["ffn_program"] == ffn and gb["ff"] == 12288
        w = gb["ffn_weights"]
        assert w == {"gffn_ug_w": {"from": "pool", "ops": [0, 1]}, "gffn_down_w": {"from": "pool", "ops": [2]}}
        pool = d["pack"]["pool"]
        assert [pool[i]["tensor"].split(".")[-2] for i in (0, 1, 2)] == ["up_proj", "gate_proj", "down_proj"]
        assert all(pool[i]["op"] == "std_perm" for i in (0, 1, 2))
        # contiguous, up first: the one GEMM's output is [up | gate], as the shared expert's
        assert pool[1]["dst"] == pool[0]["dst"] + pool[0]["nch"] * m["layout"]["chunk_bytes"]
        # none of the MoE tail
        assert not {"moe_kernel", "moe_args", "shared_program", "shared_weights", "moe_batch", "a_rout"} & set(gb)
    # the q8 out projection is re-quantised into a std_perm the GEMM can read
    consts = lin["pack"]["consts"]
    assert lg["weights"]["gout_w"] == {"from": "consts", "ops": [8]}
    assert consts[8]["op"] == "std_perm" and consts[8]["tensor"].endswith("ssm_out_proj.weight")
    assert lg["weights"]["gqkvz_w"] == {"from": "pool", "ops": [3, 4]}
    assert fg["weights"] == {"gqkvg_w": {"from": "pool", "ops": [3, 4, 5, 6]}, "go_w": {"from": "pool", "ops": [7]}}


@pytest.mark.parametrize("size", ["2b", "4b", "9b"])
def test_direct_q4_gguf_reuses_the_block_route(size, monkeypatch):
    monkeypatch.setenv("QWEN35_GGUF_BLOCK", "1")
    spec = ModelSpec.from_hf_config(cfg(size))
    m = manifest(spec, max_ctx=262144)
    gguf = m["gguf"]
    assert gguf["layout"] == m["layout"]
    assert gguf["contexts"] == m["contexts"]
    assert gguf["kernels"] == m["kernels"]
    assert not any(name.endswith("_f32") for name in m["builds"])

    for kind, layer in gguf["layer_types"].items():
        base = m["layer_types"][kind]
        assert layer["gemm_block"] == base["gemm_block"]
        for region in ("pool", "consts"):
            assert [op["dst"] for op in layer["pack"][region]] == [op["dst"] for op in base["pack"][region]]
    full = gguf["layer_types"]["full_attention"]["pack"]["pool"]
    q, gate = [op for op in full if op["tensor"] == "blk.{l}.attn_q.weight"]
    assert q["period"] == gate["period"] == 2 * spec.head_dim
    assert (q["offset"], gate["offset"]) == (0, spec.head_dim)
    assert all(op["op"] == "q35_mat" for op in full)

    linear = gguf["layer_types"]["linear_attention"]["pack"]["consts"]
    alpha = next(op for op in linear if op["tensor"] == "blk.{l}.ssm_alpha.weight")
    assert alpha["op"] == "q35_t"
    assert alpha["rows"] == spec.lin_value_heads
    if spec.lin_value_heads == 16:
        assert alpha["dst_rows"] == 32
    assert gguf["pack"]["lm_head"]["ops"][0]["op"] == "q35_lmhead"


def test_gguf_target_quant_ignores_draft_layers(spec9, monkeypatch):
    import sys
    from types import SimpleNamespace

    tensors = {
        "blk.0.ffn_up.weight": {"type": "Q4_K"},
        f"blk.{spec9.num_layers}.ffn_up.weight": {"type": "F16"},
    }
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "gguf_pool", SimpleNamespace(read_gguf=lambda _: ({}, tensors, 0)))
    assert Q35.quant_for_gguf(spec9, "model.gguf") is None

    tensors["blk.0.ffn_up.weight"]["type"] = "IQ4_XS"
    assert Q35.quant_for_gguf(spec9, "model.gguf") == dict.fromkeys(Q35.Q8_ROLES, "q8")


def test_the_9b_route_is_one_gemm_context_and_no_expert_kernels(spec9, monkeypatch):
    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    m = manifest(spec9)
    assert sorted(m["contexts"]) == ["ag", "ax", "gemm", "lm", "ln", "lx"]
    gemms = sorted(k for k in m["kernels"] if k.startswith("gemm_"))
    assert gemms == ["gemm_n10240_k4096", "gemm_n12288_k4096", "gemm_n24576_k4096", "gemm_n4096_k12288",
                     "gemm_n4096_k4096"]
    assert all(m["kernels"][k]["context"] == "gemm" for k in gemms)
    assert not [k for k in m["kernels"] if k.startswith(("mx_", "mb_"))]
    assert not [k for k in m["globals"] if k.startswith("mb_")]
    assert m["globals"]["gemm_y_n24576"] == 24576 * T * 4 and m["globals"]["gemm_x_k12288"] == 12288 * T * 2
    # 16 query heads over 4 kv heads: the attention GEMM is built for 4 x 256 rows, in its own
    # directory (the 35B's 8 x 256 builds keep theirs)
    ab = m["layer_types"][FULL]["gemm_block"]["attn_block"]
    assert ab["m"] == 1024 and ab["hd"] == 256
    b = Q35.builds(spec9)
    assert b["ag_s256"]["env"]["AG_M"] == "1024" and b["ag_s256"]["build_dir"] == "attn_block/build_s256_m1024"
    assert b["gemm_n24576_k4096"]["env"] == {"GQP_N": "24576", "GQP_K": "4096", "GQP_T": str(T)}


def test_every_published_size_gets_a_route():
    for name in ("9b", "4b", "2b", "0p8b"):
        s = ModelSpec.from_hf_config(cfg(name))
        r = Q35.gemm_route(s)
        assert r is not None, name
        assert set(r["layer_types"]) == {LINEAR, FULL}, name
        ff = s.intermediate
        assert r["layer_types"][LINEAR]["ffn_program"][0]["kernel"] == f"gemm_n{2 * ff}_k{s.hidden}", name


def test_a_q8_projection_runs_split_and_an_untileable_width_leaves_the_sequential_set(spec9, monkeypatch):
    """A projection the container stores at q8 runs on the route as its exact q4_1 split: hi then
    lo stacked, one GEMM of twice the rows, the step marked `split` so the host adds the halves
    (OPEN-PREFILL-BATCH). Only the q8 roles' steps split. The GEMM still tiles 256 x 256: a width
    outside that keeps exactly the sequential manifest rather than failing the export."""
    import dataclasses

    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    # ffn at q8 alone is a spec the recipe refuses outright (a mixed-format main core), so the
    # ffn case is every role at q8
    every = {r: "q8" for r in ("attn", "linear", "linear_out", "ffn")}

    def split_steps(gb):
        progs = [("program", gb["program"]), ("ffn_program", gb.get("ffn_program", []))]
        return {(name, i) for name, prog in progs for i, st in enumerate(prog) if st.get("split")}

    cases = (({"attn": "q8"}, {LINEAR: set(), FULL: {("program", 0), ("program", 1)}}),
             ({"linear": "q8"}, {LINEAR: {("program", 0)}, FULL: set()}),
             (every, {LINEAR: {("program", 0), ("ffn_program", 0), ("ffn_program", 1)},
                      FULL: {("program", 0), ("program", 1), ("ffn_program", 0), ("ffn_program", 1)}}))
    for quant, want in cases:
        s = dataclasses.replace(spec9, quant=quant)
        assert Q35.gemm_route(s) is not None, quant
        m = manifest(s)
        for lt, steps in want.items():
            gb = m["layer_types"][lt]["gemm_block"]
            assert split_steps(gb) == steps, (quant, lt)
            for name, i in steps:
                st = gb[name][i]
                w = {**gb["weights"], **gb.get("ffn_weights", {})}[st["args"][0]]
                assert w["from"] == "pack" and {o["split"] for o in w["pack"]} == {"hi", "lo"}, (quant, lt, name)
                assert st["kernel"] in m["kernels"], st["kernel"]
        # the out projection keeps its own flag, set exactly when linear_out is q8
        assert m["layer_types"][LINEAR]["gemm_block"].get("out_split", False) == ("linear_out" in quant), quant
    assert Q35.gemm_route(dataclasses.replace(spec9, intermediate=12160)) is None


def test_the_build_key_covers_the_route_sources(spec9):
    from recipes.cache import source_files

    files = [f.as_posix() for f in source_files(spec9)]
    for must in ("designs/gemm_q4_prefill/gemm_q4_prefill.py", "designs/attn_block/attn_gemm.py"):
        assert any(f.endswith(must) for f in files), must


def test_a_q8_out_projection_runs_as_its_exact_q4_1_split(spec9, monkeypatch):
    """The published 9B containers store ssm_out_proj at q8 and the sequential kernel streams
    it at q8 (the spec derived from such a model says linear_out=q8), because re-quantising it
    costs real quality (OPEN-QUANT-Q8). The GEMM reads q4_1 only, so the route packs the q8
    weight as two q4_1 halves whose readings sum to it exactly, stacked in one buffer: one
    GEMM of 2 x hid rows, the halves added on the host."""
    import dataclasses

    monkeypatch.setenv("OPEN_KERNELS_UNVALIDATED", "1")
    s = dataclasses.replace(spec9, quant={"linear_out": "q8"})
    m = manifest(s)
    lin = m["layer_types"][LINEAR]
    gb = lin["gemm_block"]
    op = {"op": "std_perm", "tensor": "model.layers.{l}.linear_attn.ssm_out_proj.weight", "nch": 2048, "in_dim": 4096}
    assert gb["weights"]["gout_w"] == {"from": "pack", "pack": [{**op, "dst": 0, "split": "hi"},
                                                                {**op, "dst": 2048 * 5120, "split": "lo"}]}
    assert gb["out_split"] is True
    assert gb["program"][1] == _run("gemm_n8192_k4096", "gout_w", "gemm_x_k4096", "gemm_y_n8192")
    assert "gemm_n8192_k4096" in m["kernels"]
    # out_split alone stays manifest_version 1: every engine that reads out_split folds that step
    assert m["manifest_version"] == 1
    # the sequential kernel still reads its q8 pack of the same tensor
    seq = [o for o in lin["pack"]["consts"] if o.get("tensor", "").endswith("ssm_out_proj.weight")]
    assert len(seq) == 1 and seq[0]["op"] == "q8_perm"
    # every other weight, and the q4_1 spec's route, are unchanged
    q4 = manifest(spec9)["layer_types"][LINEAR]["gemm_block"]
    assert {k: v for k, v in gb["weights"].items() if k != "gout_w"} ==         {k: v for k, v in q4["weights"].items() if k != "gout_w"}
    assert "out_split" not in q4 and q4["program"][1]["kernel"] == "gemm_n4096_k4096"


def test_the_q8_split_is_exact_and_matches_the_cpp_packer():
    """hi + lo read back every q8 value exactly (the q4_1 re-quantisation of the same chunks
    is off by up to d/2), and both halves are byte-identical to pools.cpp split_q4_1_chunks
    on the shared vector (pools_test.cpp asserts the same two FNV-1a values)."""
    from q4nx import dq_chunks_q4_1, dq_chunks_q8

    src = _shared_q8_vector(12)
    hi, lo = pack.split_q8_q4_1(src, "hi"), pack.split_q8_q4_1(src, "lo")
    want = np.asarray(dq_chunks_q8(np.asarray(src)), np.float64)
    got = np.asarray(dq_chunks_q4_1(hi), np.float64) + np.asarray(dq_chunks_q4_1(lo), np.float64)
    np.testing.assert_array_equal(got, want)
    rq = np.asarray(dq_chunks_q4_1(pack.requant_q4_1(src)), np.float64)
    assert np.abs(rq - want).max() > 0.01, "the re-quantisation this replaces really is lossy"
    assert _fnv1a(hi.tobytes()) == 0x011857DF63D905CE, "split hi changed; update pools_test.cpp too"
    assert _fnv1a(lo.tobytes()) == 0x1A95B8AE739769D2, "split lo changed; update pools_test.cpp too"


def test_a_split_needs_a_q8_source():
    dst = np.zeros(5120, np.uint8)
    m = _Bytes({"w": b"\0" * 5120})
    with pytest.raises(ValueError, match="must be q8"):
        pack.apply_op({"op": "std_perm", "tensor": "w", "dst": 0, "nch": 1, "in_dim": 256, "split": "hi"}, m, 0, dst)
