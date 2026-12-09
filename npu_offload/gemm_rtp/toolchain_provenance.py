# NpuEmbeddings -- toolchain provenance sidecar (T39, tasks/0106).
# SPDX-License-Identifier: MIT
#
# tasks/0102's audit found that kernel config hash `333c4d33` names TWO
# different instruction streams -- 0 `crrnd` instructions before the mlir-aie
# 1.3.4 -> 1.4.2 upgrade, 3 after -- and nothing in the build path could tell
# them apart; the audit had to fall back on .xclbin MTIME, in a repo whose
# trap 7c forbids exactly that, because no better source existed
# (research/notes/0009-toolchain-provenance.md).
#
# This writes a small toolchain.json NEXT TO each design.json the export
# tools already emit, capturing three strings that are already resident or a
# cheap call away: the mlir_aie package version, the Peano (llvm-aie) package
# version, and `git rev-parse HEAD` of C:\dev\mlir-aie. Nothing here is
# interpreted by the runtime -- it only reports it.
#
# DELIBERATE DEPARTURE from note 0009's proposal: the note also suggested
# tools/pack_npue.py copy a design's toolchain.json into the .npue container
# header. That is NOT done here. A .npue is packed from HuggingFace weights
# and never invokes mlir-aie at all, so a design's toolchain is not a
# property of the container -- the relationship between designs and
# containers is many-to-many in both directions (tasks/0104 gave MiniLM and
# bge-small different designs at the same geometry). Baking a design's build
# string into a container would assert a 1:1 relationship that does not
# exist, the same mistake the datapath field would have been if it had been
# put in the container instead of design.json. toolchain.json lives ONLY next
# to design.json, in the artifacts directory.
#
# Never fails a build: an export must not die because provenance couldn't be
# established. A field that can't be read is recorded as "unavailable", never
# guessed at and never a raised exception.

from __future__ import annotations

import json
import subprocess
from pathlib import Path

MLIR_AIE_ROOT = Path(r"C:\dev\mlir-aie")


def _pkg_version(name: str) -> str:
    try:
        import importlib.metadata as m
        return m.version(name)
    except Exception:
        return "unavailable"


def _git_head(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return "unavailable"
        head = out.stdout.strip()
        return head if head else "unavailable"
    except Exception:
        return "unavailable"


def write_toolchain_json(out_dir: Path,
                         mlir_aie_root: Path = MLIR_AIE_ROOT) -> dict:
    """Write toolchain.json next to design.json in `out_dir`.

    Three strings, all best-effort: a failure to read any one of them
    degrades that field to "unavailable" rather than raising, because
    provenance is not worth failing an export over.
    """
    info = {
        "mlir_aie_version": _pkg_version("mlir_aie"),
        "peano_version": _pkg_version("llvm-aie"),
        "mlir_aie_git_head": _git_head(mlir_aie_root),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "toolchain.json").write_text(json.dumps(info, indent=2),
                                            encoding="utf-8")
    return info


def xclbin_identical_mod_uuid(a: bytes, b: bytes):
    """Do these two xclbins carry the SAME static configuration?

    0029's version was `size equal and <= 80 differing bytes`, the 80 fitted
    to one observed pair (67 bytes: a 16-byte UUID at 0x1a0, its 32-char hex
    rendering in the build metadata, a second partition UUID, and four
    single-byte fragments).

    THE BOUND WAS FITTED TO ONE SAMPLE AND IT IS TOO TIGHT (tasks/0152). A
    legitimate bge-base export was refused at **81** bytes, and the diff
    showed why: BOTH UUIDs get a 32-character hex rendering, not just the
    first, so the metadata footprint alone runs to ~110 bytes and whether a
    given pair lands under 80 depends on how many hex digits two random UUIDs
    happen to share. Measured across eight legitimate pairs: 70-81 bytes in
    11-13 runs, every run <= 32 bytes.

    So the test is STRUCTURAL now rather than a count. What a real divergence
    looks like is qualitatively different: the AIE_PARTITION section carries
    the core ELFs and the whole DMA/lock topology, so two genuinely different
    static configurations differ in contiguous kilobytes. Metadata differs in
    short, isolated runs. The rule is therefore:

      * identical size, and
      * no differing run longer than 32 bytes (a UUID is 16, its hex
        rendering 32), and
      * at most 32 runs and 192 bytes in total -- generous against the
        measured 13 runs / 81 bytes, and still three orders of magnitude
        below any real configuration change.

    The detail string reports the run structure, not just the total, so the
    two failure modes are distinguishable in a log written months ago.
    """
    if len(a) != len(b):
        return False, f"sizes differ: {len(a)} vs {len(b)}"
    runs = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    total = sum(e - s + 1 for s, e in runs)
    longest = max((e - s + 1 for s, e in runs), default=0)
    detail = (f"{total} differing bytes in {len(runs)} runs, "
              f"longest {longest} B")
    ok = longest <= 32 and len(runs) <= 32 and total <= 192
    return ok, detail
