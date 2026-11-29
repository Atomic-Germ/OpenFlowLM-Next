# Traces: OPEN-FAMILY-ADDITION
"""A dev-supplied design contribution is installed by the single front-door tool."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "utilities" / "build-new-family.py"

_spec = importlib.util.spec_from_file_location("build_new_family_contrib_test", SCRIPT)
assert _spec is not None and _spec.loader is not None
bf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bf
_spec.loader.exec_module(bf)


def test_design_contribution_installs_recipe_and_designs(tmp_path, monkeypatch):
    pkg = tmp_path / "contrib"
    (pkg / "designs" / "newfamily").mkdir(parents=True)
    (pkg / "recipe.py").write_text("FAMILY = 'newfamily'\n")
    (pkg / "designs" / "newfamily" / "k.py").write_text("x = 1\n")
    monkeypatch.setattr(bf, "ROOT", tmp_path / "tree")

    result = bf.install_design_contribution(pkg, "newfamily", dry=False, force=False)
    assert result["family"] == "newfamily"
    assert (tmp_path / "tree" / "open_kernels" / "recipes" / "newfamily.py").is_file()
    assert (tmp_path / "tree" / "open_kernels" / "designs" / "newfamily" / "k.py").is_file()
    assert len(result["designs"]) == 1


def test_design_contribution_never_overwrites_an_implemented_recipe(tmp_path, monkeypatch):
    import pytest
    pkg = tmp_path / "contrib"
    pkg.mkdir()
    (pkg / "recipe.py").write_text("FAMILY = 'newfamily'\n")
    monkeypatch.setattr(bf, "ROOT", tmp_path / "tree")
    dst = tmp_path / "tree" / "open_kernels" / "recipes" / "newfamily.py"
    dst.parent.mkdir(parents=True)
    dst.write_text("REAL = True\n")
    with pytest.raises(bf.StageError, match="already exists"):
        bf.install_design_contribution(pkg, "newfamily", dry=False, force=False)
    assert dst.read_text() == "REAL = True\n"


def test_a_real_recipe_dir_layout_is_accepted(tmp_path, monkeypatch):
    """A contribution is a checkout's recipes/ dir with <family>.py, not a
    contrived recipe.py + designs/ tree."""
    pkg = tmp_path / "recipes"
    pkg.mkdir()
    (pkg / "gemma4e.py").write_text("FAMILY = 'gemma4e'\n")
    monkeypatch.setattr(bf, "ROOT", tmp_path / "tree")
    result = bf.install_design_contribution(pkg, "gemma4e", dry=False, force=False)
    assert result["recipe"].endswith("gemma4e.py")
    assert (tmp_path / "tree" / "open_kernels" / "recipes" / "gemma4e.py").is_file()


def test_a_dry_run_writes_nothing(tmp_path, monkeypatch):
    pkg = tmp_path / "contrib"
    pkg.mkdir()
    (pkg / "recipe.py").write_text("FAMILY = 'newfamily'\n")
    monkeypatch.setattr(bf, "ROOT", tmp_path / "tree")
    bf.install_design_contribution(pkg, "newfamily", dry=True, force=False)
    assert not (tmp_path / "tree" / "open_kernels" / "recipes" / "newfamily.py").exists()
