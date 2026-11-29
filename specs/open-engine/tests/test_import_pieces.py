# Traces: OPEN-FAMILY-ADDITION
"""Geometry/arithmetic pieces can be imported from any fork's ref, inspectably."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "utilities" / "import-pieces.py"

_spec = importlib.util.spec_from_file_location("import_pieces_under_test", SCRIPT)
assert _spec is not None and _spec.loader is not None
ip = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ip
_spec.loader.exec_module(ip)


def test_list_pieces_finds_a_recipe_and_its_designs(monkeypatch):
    tree = [
        "open_kernels/recipes/gemma4e.py",
        "open_kernels/recipes/gemma4.py",
        "open_kernels/designs/dense/gx.py",
        "open_kernels/designs/dense/dxkit.py",
        "open_kernels/designs/fa_wide/fa_wide.py",
        "open_kernels/designs/gemv_q4/gemv_q4.h",
        "specs/open-engine/tests/test_gemma4e.py",
    ]
    proc = type("P", (), {"stdout": "\n".join(tree)})()
    monkeypatch.setattr(ip, "_git", lambda *a, **k: proc)
    got = ip.list_pieces("abc123", "gemma4e")
    assert "open_kernels/recipes/gemma4e.py" in got
    assert "open_kernels/designs/dense/gx.py" in got
    assert "open_kernels/designs/fa_wide/fa_wide.py" in got
    # Unrelated family and shared kernels are NOT part of the contribution.
    assert "open_kernels/recipes/gemma4.py" not in got
    assert "open_kernels/designs/gemv_q4/gemv_q4.h" not in got


def test_import_stages_into_an_inspectable_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(ip, "STAGING", tmp_path)
    monkeypatch.setattr(ip, "resolve_ref", lambda url, ref: ("abc123", None))
    monkeypatch.setattr(ip, "list_pieces", lambda sha, family, cwd=None: [
        "open_kernels/recipes/gemma4e.py"])
    monkeypatch.setattr(ip.subprocess, "run", lambda *a, **k: type(
        "P", (), {"stdout": b"FAMILY='gemma4e'\n"})())
    r = ip.import_pieces("url", "ref", "gemma4e", dry=False)
    assert r["sha"] == "abc123" and not r["dry_run"]
    assert (tmp_path / "gemma4e" / "open_kernels" / "recipes" / "gemma4e.py").is_file()
