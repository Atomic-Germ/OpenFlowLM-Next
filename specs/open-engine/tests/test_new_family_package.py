# Traces: OPEN-FAMILY-ADDITION / new-family-package
"""The new-family package schema and the fake GGUF fixture that drives it."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

# ---- family_package module
PKG = ROOT / "utilities" / "family_package.py"
_spec = importlib.util.spec_from_file_location("family_package_under_test", PKG)
assert _spec is not None and _spec.loader is not None
fp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fp
_spec.loader.exec_module(fp)

# ---- the fake GGUF writer
MAKE = ROOT / "utilities" / "make-fake-gguf.py"
_mspec = importlib.util.spec_from_file_location("make_fake_gguf_under_test", MAKE)
assert _mspec is not None and _mspec.loader is not None
mk = importlib.util.module_from_spec(_mspec)
sys.modules[_mspec.name] = mk
_mspec.loader.exec_module(mk)


def test_fake_gguf_round_trips_through_the_real_reader(tmp_path):
    sys.path.insert(0, str(ROOT / "utilities" / "oflm-add"))
    from oflm_add import read_gguf_inventory

    out = tmp_path / "qwen35x-4b.gguf"
    mk.write_gguf(out, "qwen35x", dict(mk.QWEN35_4B), "Qwen3.5x-4B")
    inv = read_gguf_inventory(str(out), limit_mb=96)
    assert inv is not None
    kv, tensors = inv
    assert kv["general.architecture"] == "qwen35x"
    assert kv["qwen35x.block_count"] == 32
    assert kv["qwen35x.embedding_length"] == 2560
    # qk_norm / attn_gate are read from tensor NAMES by the candidate builder.
    assert any(t[0].endswith("attn_q_norm.weight") for t in tensors)
    assert any(t[0].endswith("attn_gate.weight") for t in tensors)


def test_fake_gguf_delta_overrides_one_field(tmp_path):
    out = tmp_path / "qwen35x-4b.gguf"
    mk.write_gguf(out, "qwen35x", dict(mk.QWEN35_4B, **{
        "attention.layer_norm_rms_epsilon": 1e-5}), "Qwen3.5x-4B")
    sys.path.insert(0, str(ROOT / "utilities" / "oflm-add"))
    from oflm_add import read_gguf_inventory
    kv, _ = read_gguf_inventory(str(out), limit_mb=96)
    assert abs(kv["qwen35x.attention.layer_norm_rms_epsilon"] - 1e-5) < 1e-9


def test_parse_delta_maps_field_to_key():
    field, value = mk.parse_delta("norm_eps=1e-5")
    assert field == "norm_eps"
    assert mk._DELTA_KEYS[field] == "attention.layer_norm_rms_epsilon"


def test_package_round_trip_and_rename(tmp_path):
    pkg = fp.from_parts(
        family="qwen35x", architecture="qwen35x", base="qwen35",
        geometry={"family": "qwen35x", "hidden": 2560, "num_layers": 32},
        gguf_keys={"qwen35x.block_count": 32},
        tensors=[["blk.0.attn_qkv.weight", 0, [8192, 2560]]],
        base_reasons=["qwen35: 77 geometry/shape points match"])
    assert pkg.is_rename
    out = fp.save(pkg, tmp_path / "qwen35x.json")
    loaded = fp.load(out)
    assert loaded.family == "qwen35x"
    assert loaded.is_rename
    assert loaded.base == "qwen35"


def test_package_rejects_self_delegation():
    with pytest.raises(fp.PackageError, match="cannot delegate to itself"):
        fp.validate(fp.FamilyPackage(family="x", architecture="x", base="x"))


def test_package_validates_delta_keys():
    pkg = fp.FamilyPackage(family="qwen35x", architecture="qwen35x", base="qwen35",
                           delta={"keys": [{"gguf": "ssm.group_count",
                                            "field": "lin_key_heads"}]})
    fp.validate(pkg)  # valid
    bad = fp.FamilyPackage(family="qwen35x", architecture="qwen35x", base="qwen35",
                           delta={"keys": [{"gguf": "ssm.group_count"}]})
    with pytest.raises(fp.PackageError, match="field"):
        fp.validate(bad)


def test_a_package_with_a_delta_is_not_a_rename():
    pkg = fp.FamilyPackage(family="qwen35x", architecture="qwen35x", base="qwen35",
                           delta={"overrides": [{"field": "norm_eps", "value": 1e-5}]})
    assert not pkg.is_rename
