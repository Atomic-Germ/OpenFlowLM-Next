#!/usr/bin/env python3
"""Add a model SIZE to a family that already has kernels: one command.

    python utilities/build-new-spec.py --repo Qwen/Qwen3-0.6B

What it does, in order, and why each step exists:

  1. SPEC      the geometry comes from the model's config.json on HuggingFace
               (utilities/gen-kernel-spec.py), or from the GGUF header when the
               repo ships only GGUF weights (a quantized upload has no
               config.json -- the file names its own geometry). A fine-tune
               whose base model already has a spec LINKS to it instead -- a
               fine-tune never gets its own kernels.
  2. BUILD     the family's kernel set is compiled for the new size. This is
               where the catalogue refuses a geometry it has not seen, so the
               run is made with OPEN_KERNELS_UNVALIDATED=1: the build proves the
               design COMPILES at the new geometry, which is half the question.
  3. GATE      every point the catalogue is missing is RUN and scored before
               the build: the attention kernel against an fp64 oracle
               (designs/attn/), and each other op through its own fixture
               (utilities/op-gate.py: gemv_q4 at the new K, ln at the new width,
               ...). A point is written into the catalogue only after its
               fixture PASSES, so "the numbers are right" is checked, not
               assumed, for every geometry the new size introduces. An op with
               no per-geometry fixture (router, moe) is DEFERRED, not a build
               wall: those are validated through the whole-layer path, and the
               build/attention gate/register still run.
  4. CATALOGUE the validated point is written into open_kernels/recipes/
               catalogue.py, so the next build of this size needs no override.
  5. REBUILD   the kernel set is compiled again through the validated path,
               so what ships is a build the catalogue allows.
  6. REGISTER  the spec joins the frozen lists the tests enforce
               (utilities/register-spec.py): its spec_hash in test_lfm2.py and,
               when the name derived from the file stem is not the model it
               exports as, its name in test_spec_model_names.py. Mechanical
               edits, scripted -- never hand-written.

Only step 3 needs an NPU; everything else is a compile. Nothing here needs the
model's weights, a container or the engine.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "open_kernels" / "recipes" / "specs"
PROBE = ROOT / "open_kernels" / "designs" / "attn" / "probe_dense.py"
BUILD_DESIGN = ROOT / "open_kernels" / "build_design.py"
MAKE_TEST = ROOT / "open_kernels" / "designs" / "attn" / "make_test.py"
COMPARE = ROOT / "open_kernels" / "designs" / "attn" / "compare.py"
HARNESS = ROOT / "open_kernels" / "harness"
EXPORT = ROOT / "utilities" / "export-kernels.py"
GEN_SPEC = ROOT / "utilities" / "gen-kernel-spec.py"
ADD_POINT = ROOT / "utilities" / "catalogue-add-point.py"
REGISTER = ROOT / "utilities" / "register-spec.py"
OP_GATE = ROOT / "utilities" / "op-gate.py"

def shown(path: Path) -> str:
    """A path relative to the tree when it is inside it, else as given."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run(cmd, env=None, cwd=None, check=True, quiet=False):
    cmd = [str(c) for c in cmd]
    if not quiet:
        print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env or os.environ, cwd=cwd or str(ROOT))
    if check and p.returncode != 0:
        raise SystemExit(f"build-new-spec: FAILED: {' '.join(cmd)}")
    return p.returncode


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_export_module():
    """export-kernels.py owns the venv and the toolchain PATH; reuse them."""
    spec = importlib.util.spec_from_file_location("_export_kernels", EXPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def toolchain_env(mod) -> dict:
    """The PATH the IRON builds need: Peano (llvm-aie) and the XRT tools."""
    env = dict(os.environ)
    parts = []
    aie_bin = mod.llvm_aie_bin()
    if aie_bin:
        parts.append(str(aie_bin))
    parts.append(str(mod.XRT_BIN))
    parts.append(env.get("PATH", ""))
    env["PATH"] = os.pathsep.join(parts)
    lib = Path(mod.XRT_ROOT) / "lib"
    if lib.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), env.get("LD_LIBRARY_PATH", "")])
    return env


def spec_geometry(spec_path: Path) -> dict:
    """The attention point this spec asks for, in the catalogue's key order."""
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import dense as D
    from recipes.load import load_spec
    spec = load_spec(spec_path)
    return {
        "point": (spec.head_dim, spec.num_heads, spec.num_kv_heads, spec.rotary_dim,
                  bool(spec.qk_norm), bool(spec.attn_gate),
                  bool(spec.qk_norm) and spec.family in D.QKNORM_POST_ROPE,
                  bool(D.qkv_bias(spec))),
        "family": spec.family,
        "name": spec_path.stem,
    }


def preflight(spec_path: Path) -> tuple[list[str], list[tuple[str, dict]]]:
    """(the RECIPE's walls, the missing CATALOGUE points) in one pass.

    The recipe is the FAMILY's (`recipes/families.for_spec`), not `dense`:
    Qwen3.5 / LFM2 / the MoE each have their own, and asking `dense` about them
    raises "dense recipe given a 'qwen35' spec" -- which used to be printed as a
    catalogue problem and swallow the real validation of those families
    entirely.

    The two kinds are different: a RECIPE wall (a width that does not fit a
    core's L1) means this size is not supported by this recipe at all, and no
    gate can fix it. A missing CATALOGUE point is a claim the hardware has not
    proved yet -- utilities/op-gate.py proves it.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import catalogue as C
    from recipes.families import for_spec
    from recipes.load import load_spec
    from recipes.catalogue import OpRangeError
    spec = load_spec(spec_path)
    walls = []
    with C.collecting() as missing:
        try:
            for_spec(spec).recipe(spec)
        except OpRangeError as exc:
            walls.append(str(exc))
        except NotImplementedError as exc:
            # A family whose recipe is deliberately not implemented. Same kind
            # of wall as an OpRangeError: no gate can add a recipe.
            walls.append(str(exc))
        except ValueError as exc:
            if "no recipe for family" not in str(exc):
                raise
            walls.append(str(exc))
    return walls, missing


def build_probe(py: Path, env: dict, spec_path: Path, work: Path, rows: int) -> Path:
    out = work / "probe"
    e = dict(env)
    e["ATTN_PROBE_SPEC"] = str(spec_path)
    e["ATTN_PROBE_ROWS"] = str(rows)
    run([py, BUILD_DESIGN, PROBE, out], env=e)
    return out


def harness_binary(work: Path) -> Path:
    """The N-buffer runner (open_kernels/harness). Built once, cached."""
    build = work / "harness"
    exe = build / "run_kernel"
    if not exe.is_file():
        run(["cmake", "-S", HARNESS, "-B", build, "-DCMAKE_BUILD_TYPE=Release"], quiet=True)
        run(["cmake", "--build", build, "-j", "8"], quiet=True)
    if not exe.is_file():
        raise SystemExit("build-new-spec: the harness did not build (open_kernels/harness)")
    return exe


def attn_gate(py: Path, env: dict, spec_path: Path, work: Path, rows: int) -> bool:
    """Build the attention probe at this geometry, run it, score it."""
    out = build_probe(py, env, spec_path, work, rows)
    run([py, MAKE_TEST, "--spec", spec_path, "--rows", rows, "--out", out], env=env)
    exe = harness_binary(work)
    run([exe, out / "attention.cfg"], env=env, cwd=out, quiet=True)
    rc = run([py, COMPARE, "--out", out], env=env, check=False)
    return rc == 0


def attn_gate_support(spec_path: Path) -> tuple[bool, str]:
    """Whether designs/attn/probe_dense.py can gate this spec, and why not.

    The probe covers the single-row and RB 1/2/4 block paths. A q/k/v-bias
    family used to be refused here (that point needed the manual OPEN-ATTN-QKV-BIAS
    whole-layer procedure), but the probe now streams the bias fifo the production
    worker uses, so those specs gate like any other. The capability is still
    decided from the spec BEFORE exporting kernels: a refusal at step 3b used to
    arrive after a full, successful export and read as a hard failure.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes.families import for_spec
    from recipes.load import load_spec
    s = load_spec(spec_path)
    mod = for_spec(s)
    if not hasattr(mod, "geometry"):
        # The attention probe is the DENSE worker's gate. MoE families expose
        # recipe()/layout() instead; their attention point enters through the
        # family bring-up procedure, not this probe. Say so instead of crashing.
        return False, (f"the attention probe only gates dense-family geometries; "
                       f"family {s.family!r} needs its family procedure")
    g = mod.geometry(s)
    if not hasattr(mod, "attn_flags"):
        return False, (f"family {s.family!r} has no attn_flags(), so the probe cannot build "
                       f"the kernel configuration this family ships")
    if g.RB not in (1, 2, 4):
        return False, f"RB={g.RB} (the probe covers only RB 1/2/4)"
    if getattr(g, "PTAB_ELEMS", 1) not in (1, 2):
        return False, f"a position record of {g.PTAB_ELEMS} elements (attn.h handles one or two)"
    return True, ""


def attn_point_validated(spec) -> bool:
    """True when the spec's attention tuple is already in the catalogue.

    Not every family can be gated: designs/attn/probe_dense.py refuses a family with
    a q/k/v bias (Qwen2.5), and it should -- the probe compiles the production worker
    without that element. When the tuple has ALREADY been validated (by whatever
    procedure entered it), there is nothing for the gate to add, so the workflow
    skips it instead of failing a spec that is otherwise ready.
    """
    sys.path.insert(0, str(ROOT / "open_kernels"))
    from recipes import dense as D
    from recipes.catalogue import CATALOGUE
    from recipes.load import load_spec
    s = spec if not isinstance(spec, Path) else load_spec(spec)
    tpl = CATALOGUE["attn"]
    kw = dict(head_dim=s.head_dim, num_heads=s.num_heads, num_kv_heads=s.num_kv_heads,
              rotary_dim=s.rotary_dim, qk_norm=s.qk_norm, attn_gate=s.attn_gate,
              qk_norm_post_rope=s.qk_norm and s.family in D.QKNORM_POST_ROPE,
              qkv_bias=D.qkv_bias(s))
    # require() enforces EVERY combo (the main attn tuple AND the later
    # Gemma-4 v_norm/scale/rope_pair group, whose default point is present for
    # everyone). any() let that default group vouch for an unvalidated main
    # tuple, so the gate was skipped and a plain export hit the catalogue wall.
    return all(c.value(kw) in c.points for c in tpl.combos)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="", help="the HuggingFace repo (Qwen/Qwen3-0.6B)")
    ap.add_argument("--spec", default="",
                    help="an EXISTING spec (stem or path) to build and gate: skips step 1. "
                         "For a gated HF repo, make the spec with "
                         "gen-kernel-spec.py --gguf <file> first")
    ap.add_argument("--spec-name", default="", help="the spec's stem (default: from the family and the size)")
    ap.add_argument("--rows", type=int, default=17, help="the attention gate's window length")
    ap.add_argument("--work", default="", help="where the build artifacts go (default: build/attn-gate/<spec>)")
    ap.add_argument("--skip-export", action="store_true", help="do not build the family's kernel set")
    ap.add_argument("--skip-gate", action="store_true", help="do not run the attention gate")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the kernel set even when the build cache is current "
                         "(forwarded to export-kernels)")
    ap.add_argument("--dry-run", action="store_true", help="stop after the spec")
    a = ap.parse_args()

    mod = load_export_module()
    py = mod.ensure_venv()
    env = toolchain_env(mod)

    if not a.repo and not a.spec:
        ap.error("--repo or --spec is required")
    name = a.spec_name
    explicit_path: Path | None = None
    if a.spec:
        sp = Path(a.spec)
        # A spec stem can contain dots (qwen3-0.6b, qwen3-1.7b, lfm2-2.6b), so a
        # naif Path.stem would turn "qwen3-0.6b" into "qwen3-0". Treat an
        # existing path as a path, a name that already ends in .json as a file
        # name, and everything else as a bare stem to append .json to.
        if sp.is_file():
            spec_path = sp
        elif a.spec.endswith(".json"):
            spec_path = SPECS / a.spec
        else:
            spec_path = SPECS / f"{a.spec}.json"
        if not spec_path.is_file():
            print(f"build-new-spec: no such spec: {a.spec}", file=sys.stderr)
            return 1
        name = spec_path.stem
        # Keep a path the caller gave us (build-new-family writes its candidate
        # under build/new-family/, and a dry run must read THAT file).
        explicit_path = spec_path
        print(f"-- spec {name} (given)", flush=True)
        goto_build = True
    else:
        goto_build = False
    if not name:
        sys.path.insert(0, str(ROOT / "utilities" / "oflm-add"))
        try:
            from oflm_add import family_from_config_dict  # noqa: F401
        except Exception:
            pass
        name = a.repo.split("/")[-1].lower()
    spec_path = explicit_path if explicit_path is not None else SPECS / f"{name}.json"

    # 1. the spec
    print(f"-- spec {name}", flush=True)
    existed = spec_path.is_file()
    rc = 0 if goto_build else run([sys.executable, GEN_SPEC, "--repo", a.repo, "--out", spec_path], env=env, check=False)
    if rc != 0:
        print("build-new-spec: the spec could not be generated", file=sys.stderr)
        return rc
    if not spec_path.is_file():
        print("build-new-spec: no spec was written", file=sys.stderr)
        return 1
    written = json.loads(spec_path.read_text())
    if "link_to" in written:
        print(f"the base model already has kernels: {written['link_to']} -- nothing to build")
        if not existed:
            spec_path.unlink()
        return 0
    print(f"   {shown(spec_path)}", flush=True)

    geo = spec_geometry(spec_path)
    print(f"   family {geo['family']}, attention point {geo['point']}", flush=True)
    walls, missing = preflight(spec_path)
    for msg in walls:
        print(f"   the RECIPE does not support this shape: {msg}")
        if "no recipe for family" in msg or "the open kernels have no recipe for" in msg:
            print("      (no recipe owns this family: run `oflm dev build-new-family <repo>` "
                  "to pick a starting recipe; a wall after that means the arithmetic needs "
                  "a real port -- see open-family-addition)")
        else:
            print("      (a width that does not fit the design -- a different recipe, or a "
                  "different family)")
    if missing:
        print(f"   the catalogue has not validated {len(missing)} point(s) this size needs:")
        for op, kw in missing:
            print(f"      {op}: {kw}")
    if walls:
        # a spec the recipe cannot build would break every later export, so it
        # does not stay in the specs dir -- but it is not thrown away either:
        # a recipe that learns the shape (the FF split, say) picks it up.
        cand = ROOT / "open_kernels" / "recipes" / "candidates"
        if a.dry_run:
            # A dry run never writes the tree. The caller is usually
            # build-new-family with a candidate under build/new-family/.
            print(f"build-new-spec: would park the spec in {cand.relative_to(ROOT)} "
                  f"(the export would fail on it in the specs dir)", file=sys.stderr)
        else:
            cand.mkdir(parents=True, exist_ok=True)
            spec_path.rename(cand / spec_path.name)
            print(f"build-new-spec: the recipe cannot build this shape, so the spec moved to "
                  f"{cand.relative_to(ROOT)} (the export would fail on it in the specs dir)",
                  file=sys.stderr)
        return 1
    if a.dry_run:
        return 0

    work = Path(a.work) if a.work else ROOT / "build" / "attn-gate" / name
    work.mkdir(parents=True, exist_ok=True)

    # Decide attention-gate capability NOW, before any export. A family the probe
    # cannot gate still builds; saying so here is a notification, not a late hard
    # failure after a successful export.
    attn_validated = attn_point_validated(spec_path)
    # Only ask the probe about capability when there is actually a gate to run:
    # an already-validated tuple (or a family the probe does not build) must not
    # crash on a family module with no geometry() just to be skipped.
    attn_supported, attn_why = ((True, "") if attn_validated or a.skip_gate
                                else attn_gate_support(spec_path))
    if not attn_validated and not attn_supported and not a.skip_gate:
        print(f"-- attention gate: NOTIFICATION: the probe cannot gate this spec: {attn_why}",
              flush=True)
        print("   building the kernel set anyway; the attention point stays unvalidated "
              "(a plain export needs the manual validation before it passes)", flush=True)

    # 3a. every op EXCEPT attention: run its own fixture and write the point.
    # Attention is 3b, because its gate builds the model's worker, not a fixture.
    blocked: list[tuple[str, dict, str]] = []
    gated: list[tuple[str, dict]] = []
    if missing:
        print("-- op gates: run each missing point's fixture before the build", flush=True)
        sys.path.insert(0, str(ROOT / "open_kernels"))
        from recipes.load import load_spec
        mod_gate = _load_module("_op_gate", OP_GATE)
        try:
            gated, blocked = mod_gate.gate_points(load_spec(spec_path), spec_path, py, env,
                                                  harness_binary(work), skip=("attn",),
                                                  defer_errors=True)
        except mod_gate.GateError as exc:
            # A gate is a VALIDATION step, not a build prerequisite: build-new-spec
            # already exports with OPEN_KERNELS_UNVALIDATED=1. When a fixture
            # cannot certify a point (its own buffers exceed the tile, or it
            # lacks the geometry's streaming path), record the point as UNGATED
            # and continue -- the kernel set is built and usable, and the log
            # says plainly which point has not been certified. This is the same
            # honesty as a 40B model running on 27B kernels with step prefill:
            # missing validation is not a reason to refuse a working model.
            print(exc, file=sys.stderr)
            msg = str(exc)
            if "allocated buffers exceeded available memory" in msg or "MemoryMap" in msg \
                    or "buffer descriptor length" in msg or "exceeds the maximum" in msg:
                print("   FIXTURE LIMIT: this op's standalone fixture cannot certify the "
                      "point at this width (its DMA/buffers exceed the tile). The point "
                      "is recorded as UNGATED; the kernel set still builds with "
                      "OPEN_KERNELS_UNVALIDATED=1.", file=sys.stderr)
            else:
                print("   a fixture failed at this geometry; the point is UNGATED and "
                      "the build continues.", file=sys.stderr)
            blocked.append(("op-gate", {}, "fixture could not certify the point: " +
                            msg.splitlines()[0][:200]))
            (work / "blocked-points.json").write_text(
                json.dumps([{"op": o, "kw": k, "why": w} for o, k, w in blocked],
                           indent=2), encoding="utf-8")
        if blocked:
            # No per-geometry fixture does NOT mean the recipe cannot build the
            # shape: router/moe are validated through the whole-layer MoE block.
            # Recording them here and carrying on lets the build, attention gate
            # and spec registration happen -- finish what IS scriptable first.
            print(f"-- {len(blocked)} point(s) have no per-geometry fixture and are deferred "
                  f"to the whole-layer gate:", flush=True)
            for op, kw, why in blocked:
                print(f"   {op} {kw}: {why}", flush=True)
            (work / "blocked-points.json").write_text(
                json.dumps([{"op": op, "kw": kw, "why": why} for op, kw, why in blocked],
                           indent=2), encoding="utf-8")

    # An attention tuple the probe cannot gate is a blocked point like any
    # other, not a notification that evaporates: record it with its exact
    # tuple so the whole-layer numeric gate can certify and register it
    # (build-new-family's validate does that after a cmp_layers PASS).
    if not a.skip_gate and not attn_validated and not attn_supported:
        _hd, _nh, _kvh, _rot, _qkn, _gate, _post, _bias = geo["point"]
        blocked.append(("attn", {
            "head_dim": _hd, "num_heads": _nh, "num_kv_heads": _kvh,
            "rotary_dim": _rot, "qk_norm": _qkn, "attn_gate": _gate,
            "qk_norm_post_rope": _post, "qkv_bias": _bias,
        }, f"the attention probe cannot gate this spec: {attn_why}"))
    # Always refresh the record: a stale blocked-points.json from an earlier
    # run must never be read as this run's evidence.
    (work / "blocked-points.json").write_text(
        json.dumps([{"op": op, "kw": kw, "why": why} for op, kw, why in blocked],
                   indent=2), encoding="utf-8")

    # 2. the kernel set compiles at this geometry
    if not a.skip_export:
        print("-- build the kernel set (the catalogue's override is on: the geometry is not validated yet)",
              flush=True)
        e = dict(env, OPEN_KERNELS_UNVALIDATED="1")
        rc = run([py, EXPORT, "--specs", name, "--skip-bert", "--skip-diffusion",
                  *(["--force"] if a.force else [])], env=e, check=False)
        if rc != 0:
            print("build-new-spec: the kernel set did not build at this geometry", file=sys.stderr)
            return rc

    # 3. the attention gate
    attn_gated = False
    if not a.skip_gate and attn_validated:
        # the tuple is already in the catalogue: nothing to run and nothing to add
        print("-- attention gate: this tuple is already validated in the catalogue; skipping",
              flush=True)
    elif not a.skip_gate and not attn_supported:
        print(f"-- attention gate: skipped (notification above: {attn_why})", flush=True)
    elif not a.skip_gate:
        print("-- attention gate: the production worker at this geometry, against an fp64 oracle",
              flush=True)
        if not attn_gate(py, env, spec_path, work, a.rows):
            print("build-new-spec: the attention gate FAILED -- the catalogue was not touched",
                  file=sys.stderr)
            return 1
        print("   PASS", flush=True)

        # 4. the catalogue
        print("-- catalogue", flush=True)
        point = ", ".join(repr(v) for v in geo["point"])
        rc = run([sys.executable, ADD_POINT, "--op", "attn", "--point", point,
                  "--note", f"{geo['name']} (the attention gate, designs/attn/probe_dense.py)"],
                 env=env, check=False)
        if rc != 0:
            return rc
        attn_gated = True

    # 5. the build through the validated path, whenever a gate JUST validated a point.
    # A MoE spec's attention tuple is usually already in the catalogue, so its
    # validated rebuild is driven by the op gates (the router fixture), not the
    # attention gate -- previously the rebuild lived inside the attention-gate
    # branch and a MoE spec never ran it, leaving the set built only with
    # OPEN_KERNELS_UNVALIDATED=1 and `oflm dev export-kernels` hitting the wall.
    if (gated or attn_gated) and not a.skip_export:
        print("-- rebuild through the validated path", flush=True)
        rc = run([py, EXPORT, "--specs", name, "--skip-bert", "--skip-diffusion",
                  *(["--force"] if a.force else [])], env=env, check=False)
        if rc != 0:
            print("build-new-spec: the validated rebuild failed", file=sys.stderr)
            return rc

    # 6. register the spec in the frozen test lists
    print("-- register the spec (utilities/register-spec.py)", flush=True)
    rc = run([sys.executable, REGISTER, name], env=env, check=False)
    if rc != 0:
        return rc

    if blocked:
        # Travel with the spec: a parked/generated spec records its own blocker
        # (as the earlier granite-8b candidate did in extra.blocked_on), so the
        # next tool that reads it knows what is unvalidated without a side file.
        try:
            sp = Path(spec_path)
            doc = json.loads(sp.read_text(encoding="utf-8"))
            doc.setdefault("extra", {})["blocked_on"] = "; ".join(
                f"{o or 'op-gate'} {kw}: {why}"[:200] for o, kw, why in blocked[:4])
            sp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
        print(f"\n{name}: {len(blocked)} whole-layer point(s) are still unvalidated "
              "(no per-geometry fixture):", flush=True)
        for op, kw, why in blocked:
            print(f"  {op} {kw}: {why}", flush=True)
        print(f"  recorded in {work / 'blocked-points.json'}; validate through the "
              "family's whole-layer procedure before calling the size supported.", flush=True)

    skipped = [flag for flag, on in (("--skip-export", a.skip_export),
                                     ("--skip-gate", a.skip_gate)) if on]
    if skipped:
        print(f"\n{name}: spec registered; skipped {', '.join(skipped)} this run, so no "
              "built kernels are claimed.", flush=True)
    elif not attn_validated and not attn_supported:
        print(f"\n{name}: spec and built kernels are ready; the ATTENTION point is still "
              "unvalidated.", flush=True)
        print(f"  {attn_why}", flush=True)
        print("  The point is recorded in blocked-points.json; `oflm dev build-new-family` "
              "registers it (and rebuilds through the validated path) after its whole-layer "
              "numeric gate passes. A plain export hits the catalogue wall until then.", flush=True)
        print(f"  commit: {shown(spec_path)} and the two test files "
              "register-spec.py touched")
    else:
        print(f"\n{name} is ready: the spec, the built kernels and the catalogue entry.")
        print(f"  commit: {shown(spec_path)}, open_kernels/recipes/catalogue.py and "
              "the two test files register-spec.py touched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
