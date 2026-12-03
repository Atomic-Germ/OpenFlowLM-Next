# Help a model out!

You can install or request toolchain components

Each time you build a new kernel set, record what is durable in `open-kernel-families` (or the relevant pipeline skill). Do not create a per-model or per-size skill: a new size is a spec, and the pipeline already runs it.

Skills provide specialized instructions and workflows for specific tasks.
Use the skill tool to load a skill when a task matches its description.

Q4NX models (`Atomic-Germ/*-nB-OpenNPU2` on Hugging Face) are deprecated: the existing ones keep working, but new models load from GGUF and get no q4nx-build builder. Family xclbins will be distributed with the application, and a converted model ships with the rest. Each model links to a family xclbin, regardless of fine-tuning or derivitive models. The purpose of this is to allow quick additions of new but shape-identical models without updates needed, distributed through `oflm-add` to install and link properly.

As you encounter closed-source requirements, note them and replace with "not implemented" messaging before coding a replacement.

When investigating pre-compiled xclbins and libraries, save any useful tools you may create to the `utilities/` directory rather than leaving them in a temp folder.

The `oflm-test` tool at `utilities/oflm-test` is capable of running a full test suite for `--llm`, `--vision`, `--embed`, or `--tools`.

The `q4nx-build` tool at `utilities/q4nx-build` is kept only for the existing q4nx models. Do not add builders or formats to it for new models. Installing a model should leave no manual steps; if one is unavoidable, the user should always receive instruction for it.

For each successfully packed model, update `open-kernel-pipeline` / `open-kernel-families` with anything the next agent would otherwise have to rediscover. The goal is that adding a model needs only two facts: the family has support, and a repo exists with weights.

Note: Peano (llvm-aie) has not been added to PATH to avoid conflict with
      system clang/clang++. It can be found in:
      ./ironvenv/lib/python3.12/site-packages/llvm-aie/bin

The whole toolchain is assembled by one script, found at run time (no path is
hardcoded in it):

```bash
source utilities/env.sh      # XRT, ROCm/HIP, MLIR-AIE + Peano, the tree's config
source utilities/env.fish    # same, for fish
```

It sets XRT (`xrt-smi`, `xclbinutil`, `aiebu-asm`), ROCm/HIP (`hipcc`),
MLIR-AIE + Peano (`aiecc`, `aie-opt`, the `aie` python package) and the
project's own paths (`OFLM_CONFIG_PATH`, `OFLM_XCLBIN_PATH`, `OFLM_MODEL_PATH`,
`OFLM_SETTINGS_PATH`), so `oflm` run from the tree reads the tree. Run
`utilities/env.sh --check` to see what it found. Peano stays out of PATH: its
clang would shadow the system one, and `aiecc` is handed it through
`PEANO_INSTALL_DIR`. `source third_party/mlir-aie/utils/env_setup.sh` is still
there for a from-source mlir-aie build.

`OFLM_MODEL_PATH` holds the directory that CONTAINS the models, not the
models: the registry names the subdirectory (`model_path`: `models`), so the
models are in `$OFLM_MODEL_PATH/models`, and `oflm-add` resolves it the same
way. `oflm config show` prints where each of these paths points right now.

A model in the models directory is only visible when the registry knows it:
the shipped `model_list.json` for the official ones, and the `models` section
of `settings.json` for the ones `oflm add` installed. A directory that is
there but not in either is invisible to `oflm list`. Register it again with
`oflm add` on the local directory — it takes one, and it does not copy the
weights that are already there:

```bash
source utilities/env.sh
oflm add src/models/Ornith-1.0-35B-A3B-NPU2 --family qwen3.6-moe \
             --xclbin-from Ornith-1.0-35B-A3B-NPU2
```

`--family` and `--xclbin-from` are not optional in practice: without them the
tool matches the closest official entry by name, and a 35B-A3B MoE ends up
with the kernels of an 8B model. A model whose directory is a symlink to
another one is the same weights under a second name — registering it would
replace the official entry of that tag in the merged registry, so leave it
alone.

`env.fish` is only a front end: it runs `env.sh` under bash and imports the
variables it exported, so the discovery stays in one place. The two stay in
step through `OFLM_ENV_DUMP=1`, which makes `env.sh` print its variables as
`KEY=VALUE` lines instead of its report.

## The production bar for a supported model

Do not add q4nx support for any model: q4nx is being deprecated. New support
loads the model from GGUF.

Every PR that adds or changes support for a model also updates its entry in
`src/model_list.json`: the entry exists, names the files the engine loads, and
states the real quant, family and context length. A model with no correct
registry entry is not supported, whatever the engine can do.

A top-tier supported model ships finished and production-ready. Before you
export its kernel set as done, or open an issue or PR that calls it supported,
show each of these with measurements:

- Prefill uses the block route (usually). State the reason for any exception.
- Decode and prefill are near optimal. Profile them and name what is left.
- No unusual context-length limits. Test up to the model's real context, not
  only the 4096 default.
- Everything runs on the NPU (usually). Name each host stage and its cost.
- Speculative decoding was explored: MTP, DFlash, DFlash2, prompt lookup or
  another drafter. Ship one, or reject it with the measured reason. We
  generally want one.
- `oflm add` and `oflm serve` run the model, not only a CLI harness.
- The model ships quantized, usually q4. Prefer Unsloth's GGUFs when the
  engine supports their quant types; state the reason for any other source.
- Benchmarks are recorded: `oflm bench` results (prefill and decode against
  context length, with the machine and stack named) on the model's page in
  `docs/docs/benchmarks/`, and a row in the README's "Recommended models"
  table.
- Most of the model's own features are exposed: its vision and audio towers,
  MTP heads (as the drafter), reasoning and tool calling, and for image models
  every supported resolution and image editing. Name each feature left out
  and the reason.

If an item is not done, the PR stays a draft and lists the item.

## Documentation and Evidence Policy

- Keep documentation concise, actionable, and focused on development and
  maintenance.
- Prefer updating existing documentation over creating new files.
- Maintain at most one consolidated research report per optimization area
  unless separate documentation is technically necessary.
- Do not create standalone reports for routine implementation steps,
  intermediate experiments, code reviews, bug fixes, or test executions.
- Preserve essential architectural decisions, significant negative findings,
  validated performance results, limitations, and reproduction commands.
- Prefer executable behavioral tests and reproducible benchmark tools over
  extensive narrative reports.
- Retain machine-readable evidence only when required for automated validation,
  reproducibility, or preservation of unique measurements.
- Avoid duplicating information across formats without a practical reason.
- Keep large raw benchmark captures, temporary diagnostic artifacts, generated
  binaries, and model weights outside Git.
- Use Git history to preserve intermediate development decisions rather than
  maintaining redundant historical documentation.
- Do not create tests that merely enforce report wording, historical benchmark
  values, or predetermined engineering verdicts.
- Use descriptive technical names instead of internal numerical PR identifiers
  in documentation, branch names, commits, and public descriptions.
- Do not reduce correctness, regression testing, or performance validation
  requirements to minimize documentation.

Documentation must support engineering work, not become an independent development objective.

## Git rules for agents

**Never use `git add -A`, `git add .`, or `git add --all`.** Stage the
specific paths you changed, by name:

```bash
git add src/config/config_store.cpp src/test/config_store_test.cpp
```

`src/models/` holds tens of gigabytes of model weights and `build/` holds a
build tree; a blanket add walks both, takes minutes, and can time out
mid-index-write. It also stages files that belong to other work in the tree,
so a commit picks up changes you never made and never looked at.

If you are unsure what is yours, `git status --short` first, then name the
paths explicitly. Never `git add` a path you did not edit.

Before committing, `git diff --cached --stat` must show only your files.

## The settings registry is generated, and CI checks it

`src/config/settings.json` is the source of truth for the user-facing
settings. `utilities/generate-registry.py` turns it into
`src/config/settings_registry_generated.hpp` (committed), and
`utilities/scan-settings.py` reads the source tree for the CLI flags and the
`OFLM_*` variables the code actually uses.

CI regenerates the registry and fails if the result differs from the
committed file. It also fails, before that, when the scan finds a flag or a
variable that `settings.json` does not classify: **every** CLI flag and
**every** `OFLM_*` variable the code reads must be

- a setting in `src/config/settings.json` (with type, scope, delivery,
  category), or
- listed in `NON_SETTING_ENV_VARS` / `NON_SETTING_FLAGS` in
  `utilities/generate-registry.py`, with a reason.

**The check runs against your branch MERGED WITH THE TARGET BRANCH.** Two
things break it, and only the first is yours:

1. your branch adds a CLI flag or an `OFLM_*` variable and does not
   classify it;
2. the target branch adds one while your branch is open — you did nothing,
   and the merge brings it in. This happened with `OFLM_SPECULATIVE`, added
   to `main` by #184, which broke the check on a branch that had never
   touched it.

So before you push, run the check the way CI runs it — it merges the target
branch in a scratch worktree, so your tree is untouched:

```bash
utilities/check-settings-ci.sh            # defaults to origin/main
utilities/check-settings-ci.sh origin/main
```

It tells you what to do when it fails: the flag or variable to add, and
whether the merged tree produces a different registry (in which case copy the
regenerated files over and commit them).

Adding a setting is documented in `src/create_new_model.md`.

<available_skills>
  <skill>
    <name>open-qwen38-post-prefill-reset</name>
    <description>Build and audit repeated resident short requests against the fresh FP32 post-output baseline.</description>
    <location>.agents/skills/open-qwen38-post-prefill-reset/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-post-prefill-validation</name>
    <description>Validate standard FP32 post-output prefill with fresh shared-CLI controls and independent all-layer gates.</description>
    <location>.agents/skills/open-qwen38-post-prefill-validation/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-post-output-integration</name>
    <description>Build standard FP32 DeltaNet post-output kernels and validate scratch compatibility, resources and full-depth decode.</description>
    <location>.agents/skills/open-qwen38-post-output-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-shared-post-output</name>
    <description>Build shared BF16/FP32 post-output specializations and verify full-lx binary identity before production ABI promotion.</description>
    <location>.agents/skills/open-qwen38-shared-post-output/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-production-validation</name>
    <description>Build capture-only shared-runtime CLIs and audit all-layer paired prefill and resident reset against the standard export.</description>
    <location>.agents/skills/open-qwen38-prefill-production-validation/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-paired-prefill-production</name>
    <description>Build and validate the standard paired-prefill kernel export and shared manifest-v4 runtime.</description>
    <location>.agents/skills/open-qwen38-paired-prefill-production/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-runtime</name>
    <description>Build shared paired prefill runtime with manifest-v4 validation and exact four-product sums.</description>
    <location>.agents/skills/open-qwen38-prefill-runtime/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-post-output</name>
    <description>Build private full-lx FP32 post-output/direct output preparation and validate exact causal L0 controls, state identity and independent residuals.</description>
    <location>.agents/skills/open-qwen38-fp32-post-output/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-sequential-l0-replay</name>
    <description>Replay production L0 over 243 causal positions with one pool, exact native controls and independent entry/state/FFN boundary checks.</description>
    <location>.agents/skills/open-qwen38-sequential-l0-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-expanded-cli</name>
    <description>Build combined control and expanded attention/down prefill CLIs with exact roles, pinned replay evidence and repeat capture support.</description>
    <location>.agents/skills/open-qwen38-prefill-expanded-cli/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-attention-replay</name>
    <description>Build paired-weight attention entry replay and compose causal paired KV, output and FFN with exact native controls.</description>
    <location>.agents/skills/open-qwen38-prefill-attention-replay/SKILL.md</location>
  </skill>

  <skill>
    <name>open-qwen38-prefill-down-replay</name>
    <description>Build paired-weight FFN down replay with exact native controls, two slot placements and independent composed residual gates.</description>
    <location>.agents/skills/open-qwen38-prefill-down-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-combined-sublayers</name>
    <description>Capture combined attention/DeltaNet prefixes with exact native identity and independent conditioned sublayer gates.</description>
    <location>.agents/skills/open-qwen38-prefill-combined-sublayers/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-combined-validation</name>
    <description>Validate fresh paired/weighted controls, combined all-layer prefill precision and repeated resident requests after reset.</description>
    <location>.agents/skills/open-qwen38-prefill-combined-validation/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-combined-cli</name>
    <description>Build paired-input, weighted-FFN and combined linear QKV/Z/out CLIs with exact role guards and pinned preparation.</description>
    <location>.agents/skills/open-qwen38-prefill-combined-cli/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-out-replay</name>
    <description>Build paired-weight output replay with historical fixture provenance, fresh controls and independent residual gates.</description>
    <location>.agents/skills/open-qwen38-prefill-out-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-entry-replay</name>
    <description>Build and validate isolated paired-weight QKV/Z entry replay with exact native controls and unchanged per-head gates.</description>
    <location>.agents/skills/open-qwen38-prefill-entry-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-prefix-sublayers</name>
    <description>Capture early causal prefill projections and block state with exact weighted native controls at L34/P17, L37/P7 and L53/P17.</description>
    <location>.agents/skills/open-qwen38-prefill-prefix-sublayers/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-weighted-sublayers</name>
    <description>Capture weighted-candidate sublayers and distinguish propagated drift from conditioned FFN precision.</description>
    <location>.agents/skills/open-qwen38-prefill-weighted-sublayers/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-weighted-cli</name>
    <description>Build private paired-weight FFN CLIs and validate causal propagation with exact controls and residual tracing.</description>
    <location>.agents/skills/open-qwen38-prefill-weighted-cli/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-ffn-replay</name>
    <description>Compose paired-weight up/gate, native host activation and original down with exact controls and independent layer-output gates.</description>
    <location>.agents/skills/open-qwen38-prefill-ffn-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-paired-weights</name>
    <description>Build private paired-weight GEMM kernels and validate causal up/gate precision with byte-exact native controls.</description>
    <location>.agents/skills/open-qwen38-prefill-paired-weights/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-upgate-replay</name>
    <description>Replay captured hybrid up/gate with exact native controls and diagnose weight-rounding error without full-model residency.</description>
    <location>.agents/skills/open-qwen38-prefill-upgate-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-sublayer-trace</name>
    <description>Capture selected causal prefill sublayers and separate incoming residual drift from conditioned FFN arithmetic with exact native controls.</description>
    <location>.agents/skills/open-qwen38-prefill-sublayer-trace/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-residual-trace</name>
    <description>Build a private synchronized native prefill residual tracer and audit per-layer drift after byte-exact baseline logit identity.</description>
    <location>.agents/skills/open-qwen38-prefill-residual-trace/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-prefill-host-boundaries</name>
    <description>Build the CPU prefill bridge and validate FP32 history, paired KV and 255/256/257-token boundaries against an independent reference.</description>
    <location>.agents/skills/open-qwen38-prefill-host-boundaries/SKILL.md</location>
  </skill>
  <skill>
    <name>npu_offload_pipeline</name>
    <description>End-to-end workflow for offloading dense GEMM operations to AMD NPU2 via mlir-aie/iron. Use when: compiling NPU xclbins, integrating NPU backends into embedding/LLM engines, validating NPU vs CPU reference, debugging XRT dispatch issues, or extending to new model architectures.</description>
    <location>.agents/skills/npu_offload_pipeline.md</location>
  </skill>
  <skill>
    <name>open-kernel-pipeline</name>
    <description>The one-command path from weights to a running model (geometry -> family -> spec -> kernel set -> link -> pack). Use when adding a model or size, when `oflm add` refuses a geometry, when deciding whether a change is a spec, recipe, or design change, or when rebuilding and shipping kernel sets.</description>
    <location>.agents/skills/open-kernel-pipeline/SKILL.md</location>
  </skill>
  <skill>
    <name>open-kernel-families</name>
    <description>Reference for the open-kernel family recipes and designs (dense, qwen35, qwen36moe, lfm2), their specs and geometry traps. Use when a build in one family fails, when adding a size whose geometry is unusual, or when touching recipes/*.py or designs/dense|layer_x.</description>
    <location>.agents/skills/open-kernel-families/SKILL.md</location>
  </skill>
  <skill>
    <name>open-wide-deltanet-ab</name>
    <description>Build and validate the separate open banked alpha/beta dispatch at H5120/H2560, including xn streaming and the fused glue DMA constraint.</description>
    <location>.agents/skills/open-wide-deltanet-ab/SKILL.md</location>
  </skill>
  <skill>
    <name>open-wide-deltanet-chain</name>
    <description>Build and validate the synthetic 48-head AB, conv/record and recurrent-state chain for the WideDeltaNet A7 gate, including default32-head regression and known precision limits.</description>
    <location>.agents/skills/open-wide-deltanet-chain/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-production-preflight</name>
    <description>Normalize existing Qwen3.5-family metadata, compare Qwen3.8-27B source tensors, and build all 41 production kernel sets on Linux.</description>
    <location>.agents/skills/open-qwen38-production-preflight/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen35-fp32-down-replay</name>
    <description>Build and validate direct FP32 input preparation for split dense FFN, replay isolated Qwen3.8 layers and run an all-layer precision sweep without full-model residency.</description>
    <location>.agents/skills/open-qwen35-fp32-down-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-production</name>
    <description>Build the complete corrected Qwen3.8 export and verify full-depth decode propagation, runtime identity and split-down partials.</description>
    <location>.agents/skills/open-qwen38-fp32-production/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen35-fp32-front-replay</name>
    <description>Build and validate isolated FP32 norm-to-up/gate/SiLU with separate NPU projection captures and a BF16 control.</description>
    <location>.agents/skills/open-qwen35-fp32-front-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-norm-integration</name>
    <description>Build and validate full lx/ax FP32 norm-to-up/gate integration, widened scratch ABI and full-depth decode regression.</description>
    <location>.agents/skills/open-qwen38-fp32-norm-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-attention-replay</name>
    <description>Replay production gated attention with captured Q/KV/softmax boundaries and compare BF16/FP32 outputs without full-model residency.</description>
    <location>.agents/skills/open-qwen38-attention-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-paired-kv-replay</name>
    <description>Build and validate isolated paired-BF16 K/V attention with FP32 output, an exact BF16 control and local memory checks.</description>
    <location>.agents/skills/open-qwen38-paired-kv-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-paired-attention-integration</name>
    <description>Build full Qwen3.8 layers with paired KV and FP32 attention output-to-projection, then validate the new cache/scratch ABI and full-depth decode.</description>
    <location>.agents/skills/open-qwen38-paired-attention-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-attention-entry</name>
    <description>Build isolated full-ax FP32 entry norm and compare against a byte-exact paired-attention control with forced inputs and causal KV history.</description>
    <location>.agents/skills/open-qwen38-fp32-attention-entry/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-entry-integration</name>
    <description>Build and validate production FP32 attention-entry norm, its scratch/stream ABI and full-depth Qwen3.8 decode with independent projection gates.</description>
    <location>.agents/skills/open-qwen38-fp32-entry-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-linear-entry</name>
    <description>Build isolated full-lx FP32 norm-to-QKV/Z/alpha/beta and compare against a byte-exact production control with causal conv/recurrent state.</description>
    <location>.agents/skills/open-qwen38-fp32-linear-entry/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-conv-history</name>
    <description>Build isolated FP32 conv history with half-tile streams and validate causal state against a byte-exact BF16-history control.</description>
    <location>.agents/skills/open-qwen38-fp32-conv-history/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-fp32-linear-integration</name>
    <description>Build and validate production FP32 DeltaNet entry/history, its state ABI and host carry, and full-depth decode with independent boundary gates.</description>
    <location>.agents/skills/open-qwen38-fp32-linear-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-recurrence-replay</name>
    <description>Build private production-layout DeltaNet control and triple-BF16 recurrence kernels and validate causal head precision without model residency.</description>
    <location>.agents/skills/open-qwen38-recurrence-replay/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-factored-readout</name>
    <description>Build and validate isolated compensated factored DeltaNet readout with causal state and unchanged head precision gates.</description>
    <location>.agents/skills/open-qwen38-factored-readout/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-factored-full-layer</name>
    <description>Build private full-lx factored DeltaNet with shared helpers, audit compiler dependencies and resource budgets, and validate causal full-layer replay.</description>
    <location>.agents/skills/open-qwen38-factored-full-layer/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-factored-integration</name>
    <description>Build the production compensated factored DeltaNet export and validate all 64 layers with causal head gates and streamed weights.</description>
    <location>.agents/skills/open-qwen38-factored-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-qkv-precision</name>
    <description>Build isolated Q4 QKV control and consistent-sum probes, capture activation tables, and validate causal record precision without full-model residency.</description>
    <location>.agents/skills/open-qwen38-qkv-precision/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-consistent-full-layer</name>
    <description>Build private full-lx consistent Q4 sums and validate causal DeltaNet, Z/out projections, FFN and residuals with streamed weights.</description>
    <location>.agents/skills/open-qwen38-consistent-full-layer/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-consistent-integration</name>
    <description>Build production consistent Q4 sums and validate full-depth lx/ax decode, independent boundaries and resident identity/reset.</description>
    <location>.agents/skills/open-qwen38-consistent-integration/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-ffn-projection-sweep</name>
    <description>Build a production-arithmetic FFN probe and validate separate up/gate projections across all layers with exact norm/activation identity.</description>
    <location>.agents/skills/open-qwen38-ffn-projection-sweep/SKILL.md</location>
  </skill>
  <skill>
    <name>open-qwen38-paired-prefill-input</name>
    <description>Build private paired-BF16-input GEMM CLIs and audit full-depth causal prefill against a byte-exact control.</description>
    <location>.agents/skills/open-qwen38-paired-prefill-input/SKILL.md</location>
  </skill>
</available_skills>
