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

SAMPLE = ROOT / "examples" / "family-packages" / "qwen35x.json"
BONSAI = ROOT / "examples" / "family-packages" / "ternary-bonsai-2.5-27b.json"


def test_sample_package_is_a_consumable_rename():
    """The checked-in sample is a name-only rename, and the base builder derives the
    FULL spec from its gguf_keys (the generic candidate would drop the linear fields)."""
    pkg = fp.load(SAMPLE)
    assert pkg.is_rename
    assert (pkg.family, pkg.architecture, pkg.base) == ("qwen35x", "qwen35x", "qwen35")
    # The base builder reads the package's keys unchanged.
    import importlib.util as _iu
    bf_spec = _iu.spec_from_file_location("bnf_sample", ROOT / "utilities" / "build-new-family.py")
    bnf = _iu.module_from_spec(bf_spec)
    sys.modules[bf_spec.name] = bnf
    bf_spec.loader.exec_module(bnf)
    proper = bnf.name_only_source(pkg.gguf_keys, pkg.base)
    assert proper is not None
    assert (proper["lin_key_heads"], proper["lin_value_heads"], proper["conv_kernel"]) == (16, 32, 4)


def test_sample_package_consumes_in_dry_run(monkeypatch, capsys):
    """`build-new-family --package <sample> --dry-run` registers the alias and names the
    spec it would promote, without touching the tree."""
    import importlib.util as _iu
    bf_spec = _iu.spec_from_file_location("bnf_consume", ROOT / "utilities" / "build-new-family.py")
    bnf = _iu.module_from_spec(bf_spec)
    sys.modules[bf_spec.name] = bnf
    bf_spec.loader.exec_module(bnf)
    monkeypatch.setattr(bnf, "load_register_alias", lambda: _FakeReg())
    import types
    args = types.SimpleNamespace(package=str(SAMPLE), dry_run=True, spec_name="",
                                 force=False, work="")
    class _Add:
        pass
    assert bnf.consume_package(args, _Add()) == 0
    out = capsys.readouterr().out
    assert "name-only alias of 'qwen35'" in out
    assert "would promote spec" in out


class _FakeReg:
    def register(self, family, *, model_types=(), arches=(), prefixes=(), dry=False):
        assert family == "qwen35"
        assert arches == ["qwen35x"]
        return {"family": family, "arches": list(arches)}


def test_bonsai_package_is_a_same_family_arithmetic_delta():
    """Ternary Bonsai is arch qwen35 (not a new family): its delta is the rotated basis,
    a model-level `extra`, not a new-architecture key map. The package declares it in
    `delta.extra`, base == family == architecture."""
    pkg = fp.load(BONSAI)
    assert not pkg.is_rename
    assert (pkg.family, pkg.architecture, pkg.base) == ("qwen35", "qwen35", "qwen35")
    extra = pkg.delta_extra()
    assert extra["rotated_basis"] == "normalized-sylvester-walsh-hadamard"
    h = extra["hadamard"]
    assert h["block_size"] == 1024 and h["sign_widths"] == [5120, 6144, 17408]
    assert len(h["sign_values"]) == sum(h["sign_widths"])
    assert h["inverse_weight_names"] == ["token_embd.weight"]


def test_bonsai_package_consumes_and_merges_the_delta(monkeypatch, capsys):
    """`--package <bonsai> --dry-run` skips registration (base == family), merges
    delta.extra into the derived spec, and names the spec it would promote."""
    import importlib.util as _iu
    bf_spec = _iu.spec_from_file_location("bnf_bonsai", ROOT / "utilities" / "build-new-family.py")
    bnf = _iu.module_from_spec(bf_spec)
    sys.modules[bf_spec.name] = bnf
    bf_spec.loader.exec_module(bnf)
    called = {"register": False}
    monkeypatch.setattr(bnf, "load_register_alias", lambda: _NoRegister(called))
    import types
    args = types.SimpleNamespace(package=str(BONSAI), dry_run=True, spec_name="",
                                 force=False, work="")
    class _Add:
        pass
    assert bnf.consume_package(args, _Add()) == 0
    assert not called["register"], "a same-family delta must not register an alias"
    out = capsys.readouterr().out
    assert "delta.extra" in out and "rotated_basis" in out
    assert "would promote spec" in out


class _NoRegister:
    def __init__(self, called):
        self._called = called

    def register(self, *a, **k):
        self._called["register"] = True
        return {}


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
    with pytest.raises(fp.PackageError, match="same-family package needs a delta"):
        fp.validate(fp.FamilyPackage(family="x", architecture="x", base="x"))


def test_a_same_family_package_needs_a_delta():
    """base == family is only meaningful with a delta (the Bonsai same-family case); a
    bare same-family package with nothing to add is refused."""
    with pytest.raises(fp.PackageError, match="same-family package needs a delta"):
        fp.validate(fp.FamilyPackage(family="qwen35", architecture="qwen35", base="qwen35"))
    ok = fp.FamilyPackage(family="qwen35", architecture="qwen35", base="qwen35",
                          delta={"extra": {"rotated_basis": "hadamard"}})
    fp.validate(ok)  # valid: a same-family arithmetic delta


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
