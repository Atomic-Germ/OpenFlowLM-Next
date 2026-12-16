---
layout: docs
title: Adding Models (oflm add / oflm pack)
nav_order: 8
parent: Instructions
---

# 📦 Adding Models

`oflm add` is **the** canonical way to install a model — for a curated model
and for a random fine-tune nobody has ever heard of, identically. There is no
list of approved models to be on. If the weights name a geometry the kernels
cover, the model installs and runs.

## The shape

```
oflm add <user>/<repo>[:QUANT]
   │
   ├─ read the WEIGHTS FIRST ......... GGUF header is the authority
   │                                   (config.json is a hint, never geometry)
   ├─ derive geometry + family ........ from architecture/widths/rope/vocab,
   │                                   then the base-model chain,
   │                                   then (last resort) the name
   ├─ choose + verify the GGUF ........ quant preference, split shards,
   │                                   tensor types; projectors/drafts excluded
   ├─ find a kernel set BY GEOMETRY ... newest serving manifest wins;
   │                                   names are labels, not routes
   │     └─ none serves? ── source checkout → build the geometry's set now
   │                        installed package → "a size the release ships"
   ├─ link ............................ <model>/open_kernels -> that ONE set
   │                                   + one user-level xclbin symlink
   ├─ register ........................ tag in YOUR settings.json
   │                                   (system model_list.json never touched)
   └─ pack/stream on first load ....... GGUF streams directly; .npue packed
                                        locally; .q4nx is already a container
```

Things that are **not** identity anywhere in this flow: the repo slug, the
fine-tune name, the quant suffix, the directory name. A model is the numbers
in its weights. Everything model-specific (packed weights, vocab padding,
tokenizer reconciliation) is resolved at install time, on your system, beside
the link — it never mints a new kernel set.

## What the installer trusts, in order

**Geometry comes from the weight file.** For a GGUF, `spec_from_gguf_source()`
reads the header's own metadata (architecture, widths, rope law, head layout).
`config.json` — the repo's or its README `base_model` chain — only supplies
what a GGUF does not carry (tokenizer, chat template, vision tower). Reading
config first once made a TranslateGemma GGUF look like a different geometry
from the Gemma 3 set it matches exactly: the config omitted a rope scaling the
GGUF stated plainly. The **family** likewise comes from what the model *is* —
GGUF architecture, then config `model_type`, then the base chain — with the
repo name only a weak last resort (a fine-tune's name usually says nothing:
Ornith-1.5-9B *is* a Qwen3.5-9B).

**Stop tokens are unioned, not chosen.** When `tokenizer_config`,
`generation_config`, `config.json`, the special-token maps and the GGUF header
disagree, the installer unions end-of-turn ids from every reachable source —
an extra end token the model never emits is harmless, a missing one means it
generates past its turn. Ids from other files are translated by token
*string* (an id is local to its vocabulary); mid-stream markers (`<think>`)
and BOS are never added as stop tokens.

**The GGUF itself is selected and verified.** A repo may hold many quants,
split shards, vision projectors (`mmproj-*`) and speculative draft heads
(`dspark-*`, `draft-*`, `mtp-*`). Projectors and drafts are filtered out
*before* selection — a Q8 draft head once outranked the model's own weights
and named the wrong architecture. Candidates are walked in quant-preference
order (Q4_1 first: the pool the kernels stream takes it byte-exactly) and each
file's tensor types are verified against the header, falling through when a
nominally good file hides a type the packers reject. `repo:QUANT` pins one
quant exactly.

## Kernel linking: geometry serves, names don't matter

`scan_kernel_sets()` asks each installed set whether it **serves** the model:
same kernel hash, and a head at least as wide as the model's (a set may carry
a narrower head by zero-filling, but cannot stream past rows it wasn't built
for). This is deliberately one-sided — **a padded vocabulary is not a
different geometry**: a set built for a wider vocab serves a narrower model,
the tail rows simply never read. When several sets serve (a system copy, a
per-model sibling, a fresh in-tree export), the **newest manifest wins**, so a
rebuild can never be shadowed by a stale copy. GGUF installs additionally
require the set's manifest to carry the `gguf` section; a right-geometry set
without one is reported as such, never silently linked.

If no installed set serves the geometry and you are running from a source
checkout, the installer **builds it** (`build_geometry`): it writes the spec it
derived and runs the same pipeline `oflm dev build-new-spec` runs. From an
installed package there is no source to build from, and the message says the
size is one the release ships. A fine-tune never gets its own kernels: if its
base model's set covers the geometry, the fine-tune links it.

The refusal messages are part of the design. `no open kernel set can run this
model` distinguishes three cases — a geometry nothing covers (needs a build),
a geometry a set covers but cannot carry (needs a wider set), and a set that
predates the GGUF-direct build (needs a re-export) — and names
`oflm dev build-new-family` as the door for a genuinely new architecture.

## What lands on your system

- Model files in the models root (`model.gguf` plus shards, sidecars).
- `<model>/open_kernels` — a symlink to the one serving set.
- One user-level xclbin symlink under the user xclbins root.
- Your tag in `settings.json` (`models` section). `oflm list`, `run` and
  `serve` read the merged registry; the shipped `model_list.json` is a
  suggestion list for display, never a gate, and `oflm add` never edits it
  or the system xclbins.

`oflm add` itself is a handoff: the engine binary locates the bundled
installer (`src/pull/add_command.cpp`) and execs it with `OFLM_EXECUTABLE`
set, so links resolve from the same tree the binary came from. The installer
is Python-3 stdlib only.

## Beyond chat models

The same installer routes by what a file *is*, not by catalogue name:

- **Embeddings.** `embed-gemma` GGUFs install like chat models and read
  through the bf16 kernels. `NpuEmbeddings` safetensors repos (`bge`,
  `nomic`, `minilm`, `gte`) are staged and packed to `.npue` on first load,
  kernels under a design-set symlink. Serve with `oflm serve -e 1`.
- **Whisper.** llama.cpp-layout whisper GGUFs install onto the open
  whisper_gemm kernel set.
- **Diffusion bundles.** A FLUX.2 [klein] bundle (from
  `q4nx-build --open-diffusion`) installs as a bundle, and
  `oflm add <base> --lora <lora>` folds a LoRA into the DiT weights at
  install time, baking a new tag. Driven by `oflm image`.

## Flags

| flag | meaning |
|---|---|
| `--tag NAME` / `--name NAME` | local tag (default: derived from repo + the model's own numbers) |
| `--family NAME` | override the family for the rare file that names none; not normally needed |
| `--dry-run` | print the plan, change nothing |
| `--refresh` | rebuild every model file *except* the weights (config, tokenizer, chat template, links) without re-downloading |
| `--force` | overwrite an existing installation, weights included |
| `--text-only` | GGUF installs only: do not fetch the vision projector (the model runs text-only; images are refused) |
| `--mmproj REPO` | take the vision projector from another repo |
| `--open-kernels DIR` | point at a locally exported open-kernel set (a dir holding `manifest.json`) |
| `--xclbin-from REF` | link a named set's xclbins (a label; geometry still decides) |
| `--xclbin-dir DIR` | user xclbins directory (default `~/.config/oflm/xclbins`) |
| `--no-xclbin` | install the weights without linking kernels |
| `--config FILE` | the `settings.json` to update |
| `--models-root DIR` | install into another model store |
| `--modelscope` | pull from ModelScope instead of HuggingFace (implied by a modelscope URL) |
| `--no-verify` | skip sha256 verification of downloads |
| `--quiet` / `--verbose` | less output / show passed-over GGUF candidates and why |
| `--lora REPO` / `--lora-scale N` | fold a diffusers LoRA into a FLUX bundle at install time |

Environment: `OFLM_ADD_SCRIPT` (explicit installer path), `OFLM_PYTHON`
(interpreter for the bundled installer), `OFLM_SETTINGS_PATH`,
`OFLM_MODEL_PATH`.

---

## `oflm pack` — the legacy Q4NX builder (half-deprecated)

`oflm pack` is a **handoff, not a port** (`src/pull/pack_command.cpp`): it
finds the bundled `q4nx-build` launcher — the same binary shipped beside
`oflm`, so the two cannot drift — and execs it with your arguments unchanged.
If no launcher was installed, it falls back to the packaged `q4nx` Python
package (`OFLM_PACK_SCRIPT` overrides the launcher path).

Its job is quantizing GGUF/HF-safetensors weights into a **Q4NX container**
whose bytes must match what the NPU kernels read — a job done with torch,
numpy, gguf and safetensors. Reimplementing that bit layout in C++ was
deliberately never attempted: the failure mode is silently wrong weights,
not a crash, and the launcher already sets up the environment correctly.

Status: **deprecated for new models.** New installs load from GGUF directly
through `oflm add` and never convert through the Q4NX builder. Existing
`.q4nx` models keep working, and repos shipping a `.q4nx` still install that
container in preference to a GGUF beside it — but nothing new should be
*packed*. Reach for `oflm pack` only when you explicitly need a Q4NX
container (for example, producing an `--open-diffusion` bundle); for
everything else, `oflm add <repo>` is the whole story.
