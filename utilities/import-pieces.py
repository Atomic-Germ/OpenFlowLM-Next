#!/usr/bin/env python3
"""Import geometry + arithmetic PIECES from another repo/fork into our collection.

    python utilities/import-pieces.py <git-url> <ref> --family <name> [--dry-run]
    oflm dev import-pieces https://github.com/Cyronius/OpenFlowLM-Next.git \
        feat/gemma4-e-resolved --family gemma4e --dry-run

A kernel design contribution is geometry (recipe + layout + pack laws) and
arithmetic (design .py/.cc/.h + fixtures). This command fetches those pieces
from any git ref into a LOCAL, inspectable staging tree, so they can be used by
`oflm dev build-new-family --design-contrib <staging>` — no hand copying and no
knowledge of the contributor's branch layout.

It does NOT register a family or write a spec. It imports pieces only. The
one-entrypoint rule still holds: ONLY `oflm dev build-new-family` adds a family.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build" / "imported-pieces"


def _git(args: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd or ROOT), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check)


def resolve_ref(url: str, ref: str) -> str:
    """Fetch a ref from `url` into a local git object store and return its SHA."""
    # A local ref (FETCH_HEAD, a branch) resolves in our own repo already.
    local = _git(["rev-parse", "--verify", ref], check=False)
    if local.returncode == 0:
        return local.stdout.strip()
    # Otherwise fetch into a scratch clone so our tree is untouched.
    scratch = STAGING / "_refs" / (url.rstrip("/").split("/")[-1].removesuffix(".git"))
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / ".git").is_dir():
        _git(["init", "-q"], cwd=scratch)
    _git(["fetch", "-q", "--depth=1", url, ref], cwd=scratch)
    got = _git(["rev-parse", "--verify", "FETCH_HEAD"], cwd=scratch)
    return got.stdout.strip(), scratch


def _blob(sha: str, path: str, cwd: Path | None = None) -> bytes:
    return subprocess.run(["git", "show", f"{sha}:{path}"], cwd=str(cwd or ROOT),
                          stdout=subprocess.PIPE).stdout


def _str_list(node) -> list[str]:
    """String literals of a list/tuple expression (concatenations included)."""
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[str] = []
        for elt in node.elts:
            out += _str_list(elt)
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _str_list(node.left) + _str_list(node.right)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return []


def recipe_sources(recipe_text: str) -> tuple[list[str], list[str]]:
    """(KERNEL_SOURCES globs, GEN_KERNELS paths) an incoming recipe names."""
    try:
        tree = ast.parse(recipe_text)
    except SyntaxError:
        return [], []
    sources: list[str] = []
    gen: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "KERNEL_SOURCES":
                sources = _str_list(node.value)
            elif isinstance(target, ast.Name) and target.id == "GEN_KERNELS":
                gen = _str_list(node.value)
    return sources, gen


def find_conflicts(sha: str, family: str, tree: list[str],
                   cwd: Path | None = None) -> list[str]:
    """Shared files the incoming recipe DEPENDS on that already exist here and differ.

    `list_pieces` only imports files this tree lacks, which is the safety
    property -- but a recipe can depend on an EXTENSION to a shared file
    (a bias carried in a header's pad, a new env knob in a design driver).
    Skipping that file silently imports a recipe whose arithmetic is missing
    a term, and the build reports success until the numbers are wrong.
    So: every path the recipe's KERNEL_SOURCES / GEN_KERNELS names that
    exists in both trees is byte-compared, and a difference is reported as a
    conflict for a human to extend additively -- never overwritten here,
    never skipped quietly.
    """
    recipe_path = f"open_kernels/recipes/{family}.py"
    if recipe_path not in tree:
        return []
    sources, gen = recipe_sources(_blob(sha, recipe_path, cwd).decode("utf-8", "replace"))
    patterns = list(sources) + list(gen)
    conflicts: list[str] = []
    if (ROOT / recipe_path).is_file() and \
            (ROOT / recipe_path).read_bytes() != _blob(sha, recipe_path, cwd):
        conflicts.append(recipe_path)
    for p in tree:
        if not (ROOT / p).is_file():
            continue
        if not any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p, f"open_kernels/{pat}")
                   for pat in patterns):
            continue
        if (ROOT / p).read_bytes() != _blob(sha, p, cwd):
            conflicts.append(p)
    return conflicts


def list_pieces(sha: str, family: str, cwd: Path | None = None) -> list[str]:
    """The recipe + the design files this tree lacks, by path.

    The general rule is "what the contributor added that this tree does not have" --
    the recipe's KERNEL_SOURCES names the dirs, and a new op is a new file under
    `designs/`. No suffix list to keep in step with every new layer kind (a gx.py,
    dxkit.py, ple_ln.cc list was exactly the thing that rotted when a new op landed).
    """
    tree = _git(["ls-tree", "-r", "--name-only", sha], cwd=cwd).stdout.splitlines()
    pieces: list[str] = []
    for p in tree:
        if p == f"open_kernels/recipes/{family}.py":
            pieces.append(p)
        elif p.startswith("open_kernels/designs/") and not (ROOT / p).exists():
            pieces.append(p)
        elif p.startswith("specs/open-engine/tests/") and family in p:
            pieces.append(p)
    return pieces


def import_pieces(url: str, ref: str, family: str, dry: bool) -> dict[str, Any]:
    resolved = resolve_ref(url, ref)
    sha, cwd = resolved if isinstance(resolved, tuple) else (resolved, None)
    pieces = list_pieces(sha, family, cwd)
    if not pieces:
        raise SystemExit(f"import-pieces: no recipe/designs for family {family!r} at {ref}")
    tree = _git(["ls-tree", "-r", "--name-only", sha], cwd=cwd).stdout.splitlines()
    conflicts = find_conflicts(sha, family, tree, cwd)
    out = STAGING / family
    for p in pieces:
        dest = out / p
        if dry:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_blob(sha, p, cwd))
    return {"ref": f"{url}@{ref}", "sha": sha, "pieces": pieces,
            "conflicts": conflicts, "staging": str(out), "dry_run": dry}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="git URL of the contributor's fork (or a local ref)")
    ap.add_argument("ref", help="branch / commit to import")
    ap.add_argument("--family", required=True, help="the family whose pieces to import")
    ap.add_argument("--dry-run", action="store_true", help="list pieces, write nothing")
    a = ap.parse_args()
    r = import_pieces(a.url, a.ref, a.family, a.dry_run)
    verb = "would import" if a.dry_run else "imported"
    print(f"import-pieces: {verb} {len(r['pieces'])} pieces for {a.family} "
          f"from {r['ref']} ({r['sha'][:12]})")
    for p in r["pieces"]:
        print(f"  {p}")
    if not a.dry_run:
        print(f"staged at {r['staging']}")
        print(f"next: oflm dev build-new-family <repo> --family {a.family} "
              f"--design-contrib {r['staging']}")
    if r["conflicts"]:
        print("\nCONFLICTS: shared files this family's recipe depends on exist here "
              "with different bytes.\nThey were NOT imported and NOT overwritten -- a human "
              "must extend each\nadditively (and prove no existing build's key moves) "
              "before this family can build:")
        for p in r["conflicts"]:
            print(f"  {p}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
