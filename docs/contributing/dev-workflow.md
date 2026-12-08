# Developer Workflow (`oflm dev`)

`oflm dev` is the canonical development entry point for OpenFlowLM. It is the
**only** intended way to run the kernel tooling: running the `utilities/*.py`
scripts directly is not a supported path, because the compiled `oflm dev`
front door resolves the Python, the repo root and the toolchain for you, and the
one-command workflows (below) are load-bearing.

This page is the working manual. The per-family reference is
`.agents/skills/open-kernel-families/SKILL.md`; the one-command pipeline summary
is `.agents/skills/open-kernel-pipeline/SKILL.md`.

## The four principles

Everything in `oflm dev` follows four principles. Read them before any command.

1. **Generalization** — anything a human or model would do more than once
   belongs in the generator, not in a guide or a hand-edited table. A new size
   is a spec, not code; a new *name* for an existing geometry is an alias, not
   code; a new *arithmetic* is the only thing that needs kernel code.
2. **Geometry-first** — a model is the numbers in its weights (hidden, layers,
   heads, head_dim, rotary, vocab, FFN, layer kinds), never its repo name, its
   fine-tune label, its quant suffix, or a `model_list.json` entry. Geometry
   decides; scripts derive.
3. **GGUF-first** — the GGUF header is the geometry authority. `config.json` is
   a hint for what the GGUF does not carry (tokenizer, chat template, vision
   tower), never the source of the numbers. q4nx is deprecated; new models load
   from GGUF.
4. **Re-usability** — a shape-identical model (a rename, a fine-tune, a quant
   variant) reuses the base model's kernel set. "Able to run" is the bar, not
   "perfect": a model with partial support runs, and we work on bugs after
   basic functionality exists.

## The entry point

```
oflm dev <command> [args...]
```

`oflm dev` is a thin C++ dispatcher (`src/pull/dev_command.cpp`). It:

1. resolves the repo root (`OFLM_REPO_ROOT`, else walking up from the cwd/executable
   for `utilities/build-new-spec.py` or `open_kernels/recipes/spec.py`);
2. resolves Python (`OFLM_PYTHON`, else `VIRTUAL_ENV`, else `ironvenv/bin/python3`);
3. runs `<repo>/utilities/<script>.py` with the remaining args;
4. for build/gate/export commands, prints a toolchain hint (XRT / mlir-aie /
   Peano / NPU device) when a component is missing.

`--foo` and `foo` are accepted for every command; several aliases exist
(`new-spec`, `run_kernel`/`harness`, `check-env`/`env`).

## Command reference

| command | wraps | what it does |
|---|---|---|
| `build-new-family <repo>` | `utilities/build-new-family.py` | the front door: derive geometry, classify, build/install/validate, and emit a family package |
| `build-new-spec [args]` | `utilities/build-new-spec.py` | add a **size** to a family that has kernels: SPEC → BUILD → GATE → CATALOGUE → REBUILD → REGISTER |
| `export-kernels [args]` | `utilities/export-kernels.py` | build/export open-kernel xclbin sets |
| `op-gate [args]` | `utilities/op-gate.py` | run per-geometry fixtures to validate missing catalogue points |
| `probe-sizes [args]` | `utilities/probe-family-sizes.py` | probe GGUF repos for served / would-build / unreadable geometries |
| `register-alias [args]` | `utilities/register-family-alias.py` | register new config/GGUF/name keys for an EXISTING recipe (mechanical) |
| `derive-recipe [args]` | `utilities/derive-recipe.py` | derive every spec-computable recipe constant + template |
| `gen-family-recipe [args]` | `utilities/gen-family-recipe.py` | generate a thin delegating recipe module |
| `import-pieces <url> <ref>` | `utilities/import-pieces.py` | import recipe/design pieces from another fork into a staging tree |
| `run-kernel <cfg>` | built-in | run `open_kernels/harness/run_kernel` on a `.cfg` fixture (builds it if missing) |
| `env-check` | built-in | show toolchain/environment status |
| `clean-specs [--dry-run]` | built-in | remove parked specs from `open_kernels/recipes/candidates/` |
| `clean-kernels [--sets]` | `utilities/clean-kernels.py` | remove kernel export scratch (and optionally exported sets) |
| `help` | built-in | this list |

---

### `oflm dev build-new-family <repo>` — the front door

```
oflm dev build-new-family Qwen/Qwen3-0.6B --dry-run
oflm dev build-new-family mradermacher/Qwen2.5-7B-Instruct-i1-GGUF
```

Reads the weights (GGUF header first; the README `base_model` chain supplies
config/tokenizer when a repo has none), then **classifies** the repo:

- **served** — a checked-in spec or installed set already covers the geometry
  and the install probe found a loadable GGUF. No build; `oflm add` links.
- **name-only difference** — the arch's keys are an existing family's under a
  new name (`qwen35x` for `qwen35`, `qwen3-next` for `qwen36moe`). It registers
  the arch as an alias, derives the real spec through that family's builder, and
  proceeds as a known size. `--source <family> --target <name>` declares it
  explicitly when auto-detection cannot.
- **would_build** — a known family at a new size. The spec is promoted and
  `build-new-spec.py` runs, then `oflm add` installs.
- **would_extend** — an architecture no recipe owns. It builds a candidate spec
  from the GGUF's standard keys, scores the recipes by **capability** (expert /
  gate / conv, from the recipe family), and extends the nearest one through the
  normal build/install path. `build/new-family/<repo>/RESEARCH.md` records what
  the nearest recipe does not explain.
- **weights_blocked** — the geometry matches a checked-in spec, but the
  installer refused every GGUF (unsupported quant / unknown tensor type). A
  geometry match does not make a weight file loadable.

`--dry-run` writes only temporary artifacts and prints the plan. Other flags:
`--gguf` (derive from a local file, for gated repos), `--family` (override the
nearest recipe), `--family-name` (the new family's name for the emitted package),
`--design-contrib <dir>` / `--design-ref <ref>` (install a dev-supplied recipe +
designs), `--tensor-repo`, `--spec-name`, `--skip-build` / `--skip-install` /
`--skip-validate`, `--force`, `--verbose`, `--work`, `--json`, and the numeric
validation flags `--cli` / `--ref-model` / `--install-dir` / `--ids` /
`--base-set`.

**The family package.** For a `would_extend` architecture, the command emits a
single `oflm-family/1` manifest (`<family>.json`) — identity + derived geometry +
keys + tensors + a `delta` section that is the only part a human must fill. See
`specs/open-engine/plans/new-family-package.md`.

### `oflm dev build-new-spec` — add a size

```
oflm dev build-new-spec --repo mradermacher/Qwen2.5-7B-Instruct-i1-GGUF
oflm dev build-new-spec --spec qwen2.5-7b-instruct-i1-gguf
oflm dev build-new-spec --dry-run --repo <hf-repo>
```

The scripted form of the size pipeline, and the model for every other command:

| stage | what runs | why |
|---|---|---|
| SPEC | `utilities/gen-kernel-spec.py` | geometry from the GGUF header (or `config.json`); a fine-tune whose base has a spec links to it |
| BUILD | `export-kernels.py` with `OPEN_KERNELS_UNVALIDATED=1` | proves the design compiles at the new geometry |
| GATE | `utilities/op-gate.py` + `designs/attn/` | runs each op's fixture (and the attention worker vs an fp64 oracle); a point is written to the catalogue only after it passes |
| CATALOGUE | `utilities/catalogue-add-point.py` | records the validated point |
| REBUILD | `export-kernels.py` without the override | ships a build the catalogue allows |
| REGISTER | `utilities/register-spec.py` | adds the spec hash/name to the frozen test lists (mechanical) |

The REBUILD runs whenever **any** gate just validated a point — the op gates
(the router fixture, for a MoE whose attention tuple is already known) or the
attention gate (for a dense family). Only GATE needs an NPU. Nothing needs the
model's weights. `--dry-run` stops after SPEC and lists the recipe walls and the
missing catalogue points.

A geometry the recipe cannot build is parked in
`open_kernels/recipes/candidates/` with the reason — never thrown away.

### `oflm dev export-kernels` — build the xclbins

```
oflm dev export-kernels --specs qwen3-8b --skip-bert --skip-diffusion --skip-whisper
oflm dev export-kernels -j 4
```

Builds every open-kernel spec (or `--specs a,b`) into `src/xclbins/<set>/open_kernels/`.
Flags: `--specs`, `--skip-specs`, `--force`, `--skip-bert` / `--bert-only`,
`--skip-diffusion` / `--diffusion-only` / `--diffusion-family`, `--whisper` /
`--whisper-only` / `--skip-whisper` / `--whisper-no-fa`, `-j/--jobs`.

The export is incremental by `build_key` (recipe + every kernel source + spec +
quant). `--force` rebuilds. A set built *without* `OPEN_KERNELS_UNVALIDATED=1`
fails on any point the catalogue has not validated — which is why
`build-new-spec` must run (and gate) before a plain export.

### `oflm dev op-gate` — validate a point

```
oflm dev op-gate --spec qwen3-8b
oflm dev op-gate --spec qwen3-8b --op ln
oflm dev op-gate --spec qwen3-8b --dry-run
```

Runs the per-geometry fixture for each missing catalogue point and, on a PASS,
writes the point into `recipes/catalogue.py`. The ops with a fixture today are
`gemv_q4`, `short_conv`, `ln`, `lm_head_q4`, `lm_head_q8`, and `router`. Ops
without one (`attn` on a family the probe cannot build, `moe`, `gemv_q8`,
`gemv_q4_prep_f32`, `deltanet`) are reported as **BLOCKED** with their exact
point recorded in `build/attn-gate/<spec>/blocked-points.json` — never silently
skipped, and never a wall: `build-new-spec` builds with the override anyway,
and `build-new-family`'s whole-layer numeric gate (`cmp_layers`) registers the
deferred points and rebuilds through the validated path when it passes.
`build-new-spec` calls this automatically; run it standalone when a single
off-grid width fails.

### `oflm dev probe-sizes` — probe geometry gaps

```
oflm dev probe-sizes --builtin --jobs 4 --timeout 120 --json /tmp/oflm-size-probe.json
oflm dev probe-sizes --repo mradermacher/Qwen2.5-7B-Instruct-i1-GGUF
```

Probes GGUF repos and classifies each as `served` / `would_build` / `unreadable`
/ a design wall. Always trust the derived geometry over the model name.

### The family-port commands

These are mechanical helpers that `build-new-family` composes. Only
`build-new-family` adds a family; the pieces below are what it is built from.

- `register-alias --family <existing> --model-type <m> --arch <a> --name-prefix <p>`
  maps new *names* onto an existing recipe's spec builder (the mechanical half of
  a shape-identical port). Reversible with `--remove`.
- `derive-recipe --spec <name>` writes `derivation.json` + `RECIPE.md` — every
  spec-computable constant, the template, and the catalogue points a new family
  would need.
- `gen-family-recipe --spec <name> --family <new> --base <closest> --design <dir>`
  emits a thin delegating recipe module with named walls.
- `import-pieces <url> <ref> --family <name>` fetches a contributor's recipe +
  designs into a staging tree, ready for
  `build-new-family <repo> --design-contrib <staging>`.

### The built-ins

- `run-kernel <run.cfg> [-- args]` runs the NPU harness on a fixture (builds it
  if missing; `OFLM_RUN_KERNEL` overrides the binary).
- `env-check` prints XRT / mlir-aie / Peano / NPU device status.
- `clean-specs [--dry-run]` removes parked candidate specs.
- `clean-kernels [--sets]` removes export scratch (and, with `--sets`, the
  exported sets).

## The artifacts

| artifact | path | owner | changes when |
|---|---|---|---|
| geometry | the weights (GGUF header / config) | the model | never |
| spec | `open_kernels/recipes/specs/*.json` | `gen-kernel-spec.py` / `oflm add` | a new size or corrected geometry |
| recipe | `open_kernels/recipes/*.py` | kernel author | a new family or layout rule |
| design | `open_kernels/designs/<op>/` | kernel author | a new op or datapath |
| catalogue | `open_kernels/recipes/catalogue.py` | `op-gate.py` | a validated hardware run |
| manifest | `src/xclbins/<set>/open_kernels/manifest.json` | the recipe | every export |
| kernel set | `src/xclbins/<set>/open_kernels/` | `export-kernels.py` | every build; never committed |
| family package | `<family>.json` (+ optional `recipe.py`, `designs/`) | `build-new-family` | a would-extend run |

The engine (`src/open_qwen36`) is an interpreter of `manifest.json`; no model
constant lives in C++.

## The catalogue: validated vs parametric

A catalogue `Template` lists the parameters a kernel is **validated** at, and how:

- **`values(...)`** — an enumerated set. A point outside it fails at generation
  time. A `gemv_q4` K, an attention tuple, or a router `experts`/`topk` is
  validated per value by its fixture.
- **`multiple_of(m)` / `any_positive()`** — a parametric rule. Used where the
  arithmetic is the same for any count (the `moe` slot loop and pool layout scale
  with `experts`/`topk`), so a new count is not an artificial wall.

`op-gate` writes only the `values(...)` points it actually ran; a parametric rule
is trusted by construction. The whole-layer numeric acceptance (`cmp_layers` vs
llama.cpp) is still the final correctness check for the ops that have no
per-geometry fixture.

## Failure map

| message | what it means | what to do |
|---|---|---|
| `no open kernel set can run this model` | no installed set serves the geometry | run with a checkout so `oflm add` builds it; or install the set the release ships |
| `this build of the set predates GGUF-direct` | the set has no `gguf` manifest section | re-export |
| `the recipe cannot build this shape` | a design wall (width, k-tile, split FF, head count) | the spec is parked in `recipes/candidates/`; the shape needs a design change |
| `the catalogue has not validated N point(s)` | a gate has not run at this geometry | `build-new-spec` runs them; do not ship with `OPEN_KERNELS_UNVALIDATED=1` |
| `no recipe for family` / `not implemented` | the architecture has no recipe | the family work; do not route it to the nearest recipe |
| `status: would_extend` | the GGUF/config names an architecture no recipe owns | read `build/new-family/<repo>/RESEARCH.md`; a clean build means it was only a new size |
| `status: weights_blocked` | geometry matched, but no GGUF is loadable | convert the weights to a supported quant |
| `no open kernels found` at load | no `open_kernels` link and no set matches | re-run `oflm add`, or check `OFLM_OPEN_KERNELS_DIR` |

## Build environments

- **Linux (canonical):** `source utilities/env.sh` assembles XRT, ROCm/HIP,
  MLIR-AIE + Peano and the tree's paths. `cmake --workflow --preset linux-package`
  configures, builds the engine, exports every kernel spec, runs the tests and
  packages RPM + TGZ (`linux-package-deb` adds the DEB on Debian/Ubuntu).
- **Never run two exports in one checkout at once.** Each regenerates
  `designs/layer_x`'s kernel TUs for its own spec; use a `git worktree` for a
  parallel baseline.
- **Native Windows:** see `docs/BUILD.md` (mlir-aie checkout at v1.4.2).

## Where things live

| area | path |
|---|---|
| dispatcher | `src/pull/dev_command.cpp` |
| specs | `open_kernels/recipes/specs/*.json` |
| candidate/wall specs | `open_kernels/recipes/candidates/` |
| recipes/families | `open_kernels/recipes/` |
| designs | `open_kernels/designs/` |
| catalogue | `open_kernels/recipes/catalogue.py` |
| kernel sets | `src/xclbins/<set>/open_kernels/` (built, not committed) |
| dev utilities | `utilities/` |
| the family package | `specs/open-engine/plans/new-family-package.md` |
