# The new-family package: minimum data + plumbing for `build-new-family`

Status: design + foundation in progress.

`oflm dev build-new-family` is today an orchestrator that *begins* a port: for an
architecture no recipe owns it derives a candidate spec, picks the nearest
recipe by capability, runs `build-new-spec` against that recipe, and writes a
`RESEARCH.md` + `gguf-meta.json` + `tensors.tsv` + `candidate-spec.json` sprawl.
The actual new-family work (recipe module, spec builders, registration, design)
is scattered across `gen-family-recipe.py`, `register-family-alias.py`,
`derive-recipe.py`, `import-pieces.py` and `open-family-addition`. This plan
collapses that into ONE format and ONE command.

## What a family package must carry (the "missing data")

`oflm add` already derives geometry + keys from a GGUF header (`read_gguf_inventory`
-> `ModelSpec.from_gguf_metadata`), picks a kernel set by geometry
(`scan_kernel_sets` / `kernel_hash`), and builds a missing size (`build_geometry`
-> `build-new-spec.py`). Specs and sizes are therefore *covered when geometrically
possible*; `build-new-family` exists only for the case that has no recipe at all.

The pipeline can derive, from the repo alone:

- **identity** — the GGUF `general.architecture`, `general.name`, the repo slug;
- **geometry** — the candidate `ModelSpec` (standard GGUF keys);
- **keys** — the raw `arch.*` / `general.*` metadata and the tensor table;
- **nearest recipe** — by capability + shape scoring;
- **catalogue points** — `build-new-spec --dry-run`'s missing-point list.

What it **cannot** derive, and what the package is for:

1. **the arch's key->field mapping.** The generic candidate builder
   (`ModelSpec.from_gguf_candidate`) reads only the standard *dense* attention
   keys. A qwen35-shaped file carries its linear-attention geometry in
   `ssm.group_count / ssm.time_step_rank / ssm.state_size / ssm.inner_size /
   ssm.conv_kernel / full_attention_interval`, none of which the candidate
   reads — so the candidate comes back with `lin_*_heads/dims/conv_kernel = 0`
   (measured: the fake qwen35x candidate drops all five). That mapping is the
   "geometry and keys" knowledge a contributor supplies, in the declarative
   form the existing `_qwen35_gguf` builder already encodes.
2. **the arithmetic delta** — the spec fields whose values differ from what the
   base builder would produce, and (when a new op appears) the design +
   `gen_kernels.py` that computes it.
3. **a new op's kernel sources** — `recipe.py` + `designs/...`, only when the
   layer is genuinely new.

Everything else (registration edits, the delegating recipe module, the
spec-builder alias, the build/gate/catalogue/register run) is plumbing the
command executes.

## The package format (one directory, one manifest)

```
<family>.json          # manifest: identity + derived facts + the delta
<family>.py            # optional: real recipe code (else generated delegation)
designs/...            # optional: new kernel sources
```

```json
{
  "format": "oflm-family/1",
  "family": "qwen35x",
  "architecture": "qwen35x",
  "model_type": "qwen3_5_x",
  "name_prefixes": ["qwen3.5x"],
  "base": "qwen35",
  "base_reasons": ["qwen35: 77 geometry/shape points match"],

  "geometry": { /* the derived ModelSpec candidate */ },
  "gguf_keys": { /* trimmed arch.* / general.* metadata */ },
  "tensors": [["blk.0.attn_qkv.weight", 0, [8192, 2560]], "..."],

  "delta": {
    "keys": [
      {"gguf": "ssm.group_count", "field": "lin_key_heads"},
      {"gguf": "ssm.time_step_rank", "field": "lin_value_heads"},
      {"gguf": "ssm.state_size", "field": "lin_key_dim"},
      {"gguf": "ssm.inner_size", "field": "lin_value_dim"},
      {"gguf": "ssm.conv_kernel", "field": "conv_kernel"},
      {"gguf": "full_attention_interval", "pattern": "full"}
    ],
    "overrides": [{"field": "norm_eps", "value": 1e-5}],
    "new_tensors": ["blk.N.attn_extra.weight"]
  },
  "recipe": "qwen35x.py",
  "designs": "designs",
  "catalogue": { /* informational */ },
  "validated": false
}
```

The `delta` is the only section a human/model must fill. `keys` is the
key->field mapping (the automatable-but-arch-specific knowledge); `overrides`
and `new_tensors` carry the genuinely-new arithmetic; `recipe`/`designs` are
absent for a delta on an existing design and present only for a new op.

`delta.extra` is the SAME-FAMILY arithmetic flag: a model-level `extra` dict
(the rotated weight basis, a router scale, ...) merged into the derived spec's
`extra`, for a model whose architecture the recipe already owns but whose
arithmetic adds one piece (Bonsai: arch `qwen35`, extra `rotated_basis` +
`hadamard`). In that case `family == architecture == base`, which is allowed
only when the delta is non-empty (`base == family` with no delta is refused).
The flag is outside the kernel hash but inside the spec hash, so the model
shares xclbins with its base yet gets its own manifest. See
specs/open-engine/plans/ternary-bonsai-hadamard.md.

This replaces `RESEARCH.md` + `gguf-meta.json` + `tensors.tsv` +
`candidate-spec.json` + `derivation.json` + `RECIPE.md`. A human-readable
`RESEARCH.md` is *rendered* from the manifest, not kept as a second source of
truth.

## The plumbing

- **emit** — `build-new-family <hf-gguf-repo>` climbs the repo like `oflm add`
  (GGUF header first, base-model chain for config/tokenizer, aux-file
  exclusion), derives geometry + keys + nearest recipe + catalogue points, and
  writes the package with a `delta` that names everything the nearest recipe
  does not explain (the same evidence `write_research` already collects).
- **fill** — a dev (or a model) fills `delta.keys` / `delta.overrides` /
  `delta.new_tensors` and, if the op is new, drops in `recipe.py` + `designs/`.
- **consume** — `build-new-family --repo <repo-with-package>` (or `--package`)
  reads the manifest, installs the recipe/designs, registers the family
  (`families.py`, `spec.py` builders + `_FAMILY_OF`, `oflm_add`
  `GGUF_ARCH_FAMILIES`/`CONFIG_MODEL_FAMILIES`/`FAMILY_ALIASES`,
  `model_families.hpp`), derives the spec from base + delta, and runs
  `build-new-spec` to completion (BUILD -> GATE -> CATALOGUE -> REBUILD ->
  REGISTER) — the full end-to-end, NPU gating included.

The consume side's spec-builder step is "register-alias one level up"
(`derived-family-port.md`): instead of aliasing a *name* onto an existing
builder, it aliases the *geometry* (base builder + the declared key->field map)
onto the new family.

## The fixture

`utilities/make-fake-gguf.py` synthesizes a valid GGUF header (magic/version/KV/
tensor-infos, no weights) naming `general.architecture = "qwen35x"` with
Qwen3.5-4B geometry, `--delta norm_eps=1e-5` for a genuine geometry difference.
It round-trips through `read_gguf_inventory`, drives the candidate +
nearest-recipe path (measured: qwen35, 77 points), and is the harness for
testing the package emit/consume without a real checkpoint.

## Order of work

1. [done] fake GGUF generator + candidate/nearest-recipe verification.
2. package schema: `FamilyPackage` load/save + `delta` semantics.
3. emit: `build-new-family` writes the package instead of the file sprawl.
4. consume: delta -> recipe module + spec builder + registration.
5. full build-new-spec run (gate/catalogue/rebuild/register) on the fake family.
