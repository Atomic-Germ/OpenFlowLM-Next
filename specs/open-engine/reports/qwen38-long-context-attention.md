# Qwen3.8-27B: Long-Context Attention Optimization

**Final decision: MERGE CANDIDATE, opt-in and OFF by default.** The complete restarted campaign measured a **2.018% median paired generated-step reduction at 4096 tokens** (11.175 ms; 95% paired bootstrap interval **1.525–2.890%**). All 12 primary pairs improved. The observed median clears the frozen 2% gate narrowly; the interval supports a positive improvement, not a population median proven to exceed 2%. The full-depth numerical and application gates passed. See [restarted fixed acceptance](#restarted-fixed-acceptance).

## Baseline profiling scope

The baseline phase was profiling and feasibility only. The optimization plan calls for measuring attention at supported depths, using multiple independent runs where practical, and separating prompt construction from generated-token decode. Any change must improve attention scaling or end-to-end latency without short-context regression, extra memory growth, reduced precision, a shorter effective context, or a correctness regression. Production defaults, model weights and exported production kernels remain unchanged.

The baseline is upstream main at `cc8003cf1180507fc25ef5b02998079293afcaa8` (tree `0d8e8a7267d147de09cfce4c80254fb7cc44a7e9`). It is tree-identical to the previously measured fork main at `4c7c629155b20587e1d8aa6df286a6280a53e47b`; this campaign uses a fresh executable attested to the upstream SHA. Dependencies:

| Work | Baseline relationship |
|---|---|
| Full-depth production precision and state validation | Integrated (`e6908428`) |
| Padded block tail capacity fix and prefill host policy | Integrated (`4a07b3e8`, `d7c145f5`); inherited defaults unchanged |
| Prefill Q4 DMA batching and host-fold split reuse | Integrated (`5b664ca5`, `cc8003cf`); not enabled, unchanged export, no kernel rebuild |
| Decode attribution and standalone DeltaNet research | Historical evidence only; not branch dependencies |
| Parked GEMM activation reuse, BF16 and dequantization | Excluded; no patches or experimental artifacts inherited |

The historical decode report and JSON remain at `f5a3a2f857bf6f05e861de88458044fd766ca60a`. They reported generated-step medians of 448.125, 452.495 and 470.513 ms at 32, 256 and 1024 prompt tokens, with full-attention-layer accounting of 89.911, 94.673 and 113.802 ms respectively. The 1024 row was a single run. Those reports used sequential prompt construction, so their phase timings are not pooled with the block-prefill measurements here. Historical reports and raw evidence were left in place.

## Model, cache and execution paths

- The manifest-v4 production export uses the `qwen35` dense recipe: 64 layers, of which 16 (zero-based layers 3, 7, …, 63) are full attention and 48 are DeltaNet. Full attention has 24 query heads, four KV heads, groups of six queries per KV head, dimension 256, Q/K RMSNorm, 64 rotary dimensions, RoPE theta 10,000,000, a sigmoid output gate and no sliding window. The selected artifact is the existing Q4NX control; the underlying projection recipe is `q4_1`. Nothing here registers a new model or changes quantization.
- Each full layer has its own token-major cache BO. An 8192-byte row stores four contiguous 2048-byte planes `[K_hi, K_lo, V_hi, V_lo]` (four heads by 256 BF16 elements per plane); the low planes encode residuals, not an optional second cache. A 2048-byte position-record table is shared. See the [recipe and layout](../../../open_kernels/recipes/qwen36moe.py), [allocation](../../../src/open_qwen36/core.cpp#L1273) and [host attention](../../../src/open_qwen36/block_host.cpp#L574).
- BOs are allocated and initialized for the configured capacity, not grown per token. Valid rows grow with position. Capacity 8448 in every measured arm reserves 1056 MiB of KV payload and 16.5 MiB of position records. The 48 DeltaNet state BOs reserve another 151.875 MiB, independent of context. These are logical payload sizes, not RSS or driver-owned memory. Reset rewinds position and clears linear state; it need not clear the now-inaccessible KV suffix. A decode row is appended on-device, not copied from the host each step.
- The [model registry](../../../src/model_list.json#L309) sets a 32,768 default context and a 4096 default prefill chunk size; the [server](../../../src/server/rest_handler.cpp#L583) reads the latter as a chunk size, not a model context cap. Model metadata declares 262,144 positions. The [historical capacity probe](../../../utilities/prefill-block/long-context-v1.json) exercised allocation up to 262,144, selected addresses at and beyond 8192, and full-model generation after a 4095-token prompt. These are different tests. Neither metadata, BO allocation nor a sparse address probe establishes full-depth 8192-token application prefill. The profiling CLI can reserve 8448 without changing application defaults.

### Block prefill

The manifest prefers the 256-row block loop. The campaign explicitly selects it, keeps paired precision for both activation and weight, and counts only real rows for cache updates. Four projections per layer (entry, output, up/gate and down) each run four high/low products in the accepted order: 1024 projection commands per physical block across 64 layers, plus final norm and LM head at the end of prefill. This is a static schedule count. No separate attention kernel is dispatched in this route. Although the export has score and PV GEMM tiers from 256 through 4096, [the runtime excludes paired KV](../../../src/open_qwen36/core.cpp#L4745) from that path. The export's tier maximum does not cap host attention or decode.

[Host attention](../../../src/open_qwen36/block_host.cpp#L574) reconstructs the prefix into FP32 K/V arrays once per layer/block, normalizes and rotates new Q/K, and rounds each new K/V component to its two BF16 planes. Per query/head, it walks only the causal prefix (including self), computes FP32 dots, max-subtracted exponentials with a double denominator, FP32 value aggregation, then applies the gate. The host already shares the reconstructed arrays across GQA heads, but each query traverses them independently. Across all full layers, `16 × 24 × P(P+1)/2` score pairs are evaluated, with a value accumulation for each; the simultaneous reconstructed K/V payload for one layer is `8192 × P` bytes at the last block (32 MiB at 4096), before Q and per-thread scratch. Prompt padding does not add attention rows or writes; it affects the fixed physical GEMM block. All scheduled lengths are multiples of 256.

[Block-major](../../../src/open_qwen36/core.cpp#L3741) passes the first-block flag at every layer entry, so the [KV sync path](../../../src/open_qwen36/core.cpp#L4731) requests a full-prefix FROM_DEVICE sync at nonzero block starts and a new-row TO_DEVICE sync per layer/block. The layer-major route can skip the prior-prefix sync after its first block for a layer; that does not make the routes interchangeable for benchmarking. Fresh block-major prefill with `P = 256b` requests `16 × 8192 × 256 × b(b−1)/2` prefix sync bytes and `16 × 8192 × P` append bytes across all full layers. Host reconstruction still walks the prefix even if a sync is removed. Neither host sync ranges nor host array accesses are physical DRAM byte counters.

### Generated-token decode

One fused [full-layer program](../../../open_kernels/designs/layer_x/ax.py#L130) handles attention, projection and FFN. The runtime patches four instruction words once per step: KV read length, prior-window offset, new-row destination and position-record offset. Its aligned KV read is one contiguous descriptor request over `[0,p)` at position `p > 0`; at `p=0` it feeds one masked dummy row. There is no extra row padding at nonzero positions. The current row is produced separately on the attention core and participates after the history. The kernel uses paired K/V, per-head FP32 online softmax state and weighted accumulators, local exp and a gated FP32 output. One tile commits the row and all attention tiles return their output slices. There are 16 `ax`, 48 `lx`, and two output commands per generated step, constant with depth. Fused-layer accounting includes projections and FFN and cannot isolate score, softmax or aggregation. See [position patching](../../../open_kernels/harness/stream_patch.hpp#L276) and [paired FIFO consumers](../../../open_kernels/designs/layer_x/xlayer.py#L475).

The exact retained shipped `ax` XCLBIN and instruction stream match the retained build underlying the lowered address MLIR. It has six attention cores at `(2..7,3)`, four query heads each, and a single shim DMA input at `(2,0)` channel 0 that fans out to all six. From the lowered addresses, each has five 2048-byte input FIFO buffers (logical requested depth four), four locks, 53,776 bytes of named buffers, and a highest named buffer end of 59,920 bytes in the 64 KiB data address space. The attention-core ELF text is 13,232–13,760 bytes against a 16 KiB program budget. These are placement observations, not proof that the remaining address space is free for an arbitrary new FIFO or that modified streams would make progress. In particular four rows per call cannot be assumed to fit: the paired path acquires four planes for *one* row. Every new mapping must be checked after lowering for PM, stack/static data, physical FIFOs, DMA/BD assignment and progress with all model contexts loaded.

The [descriptor parser](../../../open_kernels/harness/stream_patch.hpp#L222) found one read of `8192 × max(p,1)` and one 8192-byte append per `ax`. Descriptor count and all other recognized requested bytes are static: `233,316,352 + 8192 × max(p,1)` recognized bytes for the whole `ax` command (including the append), a floor if a descriptor cannot be paired. The KV requests were checked independently against the patched word and argument-3 sum. Broadcast repeats the data *on chip*; multiplying the external window by heads or cores would overcount it. Descriptor sums are not physical DRAM bandwidth; no conversion from requested bytes to device stall time is made.

Counting deliveries at the six FIFO destinations gives 49,152 bytes per history row. The cores need respectively 1, 2, 1, 1, 2 and 1 of the four KV groups. An ideal on-chip slice would deliver 16,384 bytes summed over the destinations, 67% less endpoint payload, but would still have to fetch all four groups at least once. This is a layout bound, not a hop-count or latency bound. The four planes place each group's values in separate spans; a slice would need demultiplexing and a new lowered routing, buffering and lock audit. It could increase external transfers if implemented by separate DDR fills rather than by on-chip redistribution.

| Prompt tokens / first generated-step position | Live KV at prompt end, all layers | Decode KV read, all layers, first step | Block prefill prior-prefix FROM_DEVICE range sum | Block prefill KV TO_DEVICE range sum |
|---:|---:|---:|---:|---:|
| 256 | 32 MiB | 32 MiB | 0 MiB | 32 MiB |
| 1024 | 128 MiB | 128 MiB | 192 MiB | 128 MiB |
| 2048 | 256 MiB | 256 MiB | 896 MiB | 256 MiB |
| 4096 | 512 MiB | 512 MiB | 3840 MiB | 512 MiB |
| 8192 (static only) | 1024 MiB | 1024 MiB | 15,872 MiB | 1024 MiB |

### Related upstream work

The Granite decode-at-depth work (`f2957e03`) has a score tree, blocked row walk and per-core KV-sliced variants under family/geometry gates. It is not the paired Qwen layer path: the latter requires one-row stepping and four-plane buffers, and its 4-head workers do not align with 6-head GQA groups. The earlier unpaired multirow Qwen3.6-MoE walk (`8537224e`) also does not activate here. K2 batched score/PV work (`12553f94`) and Granite host/NPU prefill routes use different layouts and arithmetic. Importing any of them would need its own lowered and numerical evidence; the presence of the source or a manifest `ag` context is not evidence that Qwen3.8 executes it.

## Measurement protocol and provenance

The cooperative lock and device-owner/partition checks were applied before hardware use. No unrelated client was reported, all 11 unchanged contexts opened together, and the unchanged profiling-off control completed the full-depth 256-token block plus 16 generated steps. No reboot, driver reload or unrelated process changes were made.

Host: EVO14-AI9-STP, Ryzen AI 9 365, 20 logical cores, 93,354 MiB reported by XRT, Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic, BIOS N.1.22GOS12, Strix XDNA2 `0000:67:00.1`, firmware 1.1.2.64, amdxdna `2.26.0_20260817` (`2b71d02b641561a40ab2db1c26a69620794f4e9f`). ACPI profile was `balanced`; `--pmode none` avoids changing NPU power policy. Per-arm load, thermal and memory observations are in the raw captures. The examining utility reported XRT 2.25.00; that is not the process runtime. Live `/proc` mappings showed `/opt/xilinx/xrt/lib` core, coreutil and XDNA plugin **2.26.0**. Full hashes and the executable/model/manifest identity are in the [machine-readable report](https://github.com/PRIHLOP/OpenFlowLM-Next/blob/40b76d88d991aec88bb7bcc25f1dd336d215b000/specs/open-engine/reports/qwen38-long-context-attention.json).

Each sample uses a fresh process, a deterministic prefix of the same unique-ID fixture, 64 layers, the same allocation, and 17 emitted greedy IDs. The first comes from prompt logits; measurement of generated steps uses precisely positions `P..P+15`, not prompt tokens. Prefill wall is the CLI prompt phase; decode wall/throughput excludes prompt and load. A run median over 16 Core steps is one observation, not 16 independent runs. Layer and state-BO accounting are read from the existing default-off profile, not new timing hooks. Full/linear layer attribution follows host boundaries with queue-ahead; summed command residence includes queueing and overlaps, so it is not exclusive NPU time. Load/residency and RSS measure the whole process, not KV allocation alone. The validators cross-check complete phase/order/route, 64 ordered layer rows per request, positions, generated IDs and timing totals; original logs and unmodified profiles are retained.

### Context scaling

| Prompt tokens | Independent runs | Prefill wall (s) | Host prefill attention (s) | Full-layer KV sync accounting (ms) | Generated Core step median (ms) | CLI decode (tok/s) | Full / DeltaNet layer accounting per generated step (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 5 | 29.202 | 0.300 | 0.429 | 450.950 | 2.21 | 94.344 / 330.909 |
| 1024 | 1 | 118.853 | 3.451 | 4.067 | 470.300 | 2.11 | 114.054 / 330.974 |
| 2048 | 1 | 244.255 | 13.042 | 14.170 | 499.200 | 2.00 | 141.066 / 332.611 |
| 4096 | 1 | 512.497 | 53.070 | 48.651 | 546.950 | 1.82 | 191.190 / 330.451 |
| 8192 | 0 | NOT MEASURED | — | — | — | — | — |

The 256-token row uses medians of five independent observations; the JSON includes their individual timings and ranges. The longer depths are single-run observations, not confidence intervals. Four additional repetitions at each of 1024, 2048 and 4096 would add about 58 minutes of prompt time alone on this host. This campaign prioritized depth coverage and repeated 256-token runs. The secondary 512-token scenario was omitted. An 8192-token measurement would require a substantially longer prompt and an end-to-end control beyond the prior application validation; addressability is not a substitute. No alternate prefill route was used to fill the gap.

At 4096 tokens the host attention block accounts for 10.36% of prefill wall. It includes preparation and K/V reconstruction, not just scoring. The full-layer KV sync accounting includes both the prefix readback and required append; even deleting all of it would save only about 0.01% of prefill wall on this run. During the 16 generated steps after that prompt, the allocated KV size is fixed; the 16 full layers request 512 MiB of history at the first step and 513.875 MiB at the last. The fused full-layer account grows with context while DeltaNet is broadly flat. Per-step patch accounting was 0.011–0.013 ms in the single longer-depth runs; summed host-observed command residence reached 770.891 ms at 4096, exceeding step wall due to overlap. Neither constitutes an isolated device timing. Sampled process RSS and per-arm conditions are in the JSON report.

### Profiling overhead and identity

Two additional independent matched 256-token timing pairs alternated order (OFF/ON, ON/OFF), with no logit or state dumps. ON minus OFF was −160 ms and −28 ms for prefill wall, and −0.15 ms and +0.30 ms for the generated Core median. The 17 emitted IDs matched in both pairs. This shows no material overhead at the investigated decision scale in these short pairs; it does not establish zero overhead, and long-depth ON/OFF overhead was not measured. These pairs do not enter the scaling table.

A separate 256-token OFF/ON pair with dumps matched byte-for-byte: 17 full-width logits vectors plus the separately named last-prompt-position dump, 17 KV rows spanning the prefill/decode boundary on layers 3 and 63, and complete recurrent/convolution state BOs on layers 0 and 62. All 17 emitted IDs matched. This is profiling identity across fresh requests, not a long-depth independent oracle or a same-resident reset test.

## Baseline profiling decision

**NEEDS MORE EVIDENCE.** The scaling is material, but the fused full-layer timing and descriptor requests do not price a removable attention substage. There is no implementation recommendation yet. The smallest next experiment is one isolated paired-attention replay at 256 and 4096 positions: compare the unchanged six-core row walk with the existing [score-only diagnostic](../../../open_kernels/designs/attn/attn_pair.h#L54), keeping the stream, external DMA requests, FIFO/locks and real paired inputs the same. Require production-control output identity and matching lowered dataflow before interpreting the depth difference. A score-only result is diagnostic, not model output; the contrast measures sensitivity to removing softmax/value work and associated local reads, not exclusive NPU time.

Relative to 256, the 4096 run adds 96.0 ms to the generated-step median and 96.85 ms to the sum of the 16 full-layer accounts; the median DeltaNet account changes by less than 1 ms. The full-layer difference of roughly 25 µs per extra context token is a two-depth accounting contrast, not an exclusive attention timer. If a candidate removed 25% of that difference and saved it all on the end-to-end path, that would reduce the observed 4096-token step by about 24 ms (4.4%); no evidence yet establishes that removable fraction.

A 2% win on the observed 4096-token decode would require about 10.94 ms less end-to-end per generated step. A 2% prefill win at 4096 would require removing about 19.3% of the measured host attention region if the entire reduction landed on the critical path. These are decision-scale examples, not predicted gains. Do not select a layout or arithmetic change until the measured diagnostic and lowered resources support it.

| Rank | Investigation area | Evidence, potential and constraints |
|---:|---|---|
| 1 | Decode paired-row processing or on-chip delivery | The observed depth cost follows the full layers, with a constant dispatch count and no second external KV read. A row is already processed with independent FP32 score accumulation bands and vector online softmax, and the common no-max-change branch avoids rescaling the FP32 value accumulator. A row-processing change could reduce the slope only if the corresponding compute or local FIFO delivery is on the critical path. The current head/GQA mapping includes tiles spanning two groups; slicing or remapping involves new routes, BD/FIFO and lock usage. Blocking across rows or changing score/PV operators carries PM, memory-bank and FP32 ordering risk. No removable fraction is established. |
| 2 | Host prefill locality across adjacent queries within a KV group | The host already reconstructs each prefix once per block; dot/PV loops still traverse it separately per query. Better CPU cache locality might reduce measured host attention time without changing device memory or dispatches, but only if locality rather than arithmetic dominates. The per-head FP32 reduction order, max/exp/denominator and gate must remain intact. Size any per-thread scratch explicitly; compare host outputs and KV bytes before full-depth validation. A paired NPU prefill port is a different, higher-risk design, not an available switch. |
| 3 | Suppress fresh block-major prefix readbacks | There are repeated API sync requests, but their measured combined wall accounting with necessary appends is an optimistic envelope for the saving. Removing syncs without proven host-map ownership across decode, restore and reset risks stale KV. No AIE changes would be needed, but no material performance case is established. |
| 4 | Eliminate duplicate external GQA reads or decode row padding | No such duplicate external requests or nonzero-position padding exists in this export. The one contiguous read and fixed-size append are necessary for the current ABI, so there is no supported removable fraction in this category. |

Before any implementation, preserve the paired KV ABI and per-head reduction order, causal/RoPE handling, full-depth inference, DeltaNet conv/recurrent buffers, prefill–decode transition, exact greedy continuation and request reset/isolation. Use the existing independent thresholds (logit correlation > 0.9999 and per-layer residual maxrel < 0.005 where applicable), plus byte identity for the intended exact boundaries. Require reset/repeated requests, transition, boundary prompts, CLI and server tests, and steady-state short-context and memory regression checks. Check lowered artifact resource limits and hardware progress before accepting a kernel change; compile success alone does not establish FIFO progress. These are future implementation gates, not passes claimed by this report.

Not measured here: physical DRAM traffic; exclusive NPU score/softmax/PV timing, bank conflicts, DMA stalls and utilization; per-operation cache allocation and read/write sync latency; driver-owned NPU memory; HTTP TTFT; independent long-context numerical oracles and resident reset on this exact binary. The profile's host state sync accumulator combines read and update syncs and does not include subsequent host attention loads. No speedup is claimed.

## Reproduction

Use the [attested CLI build helper](../../../utilities/prefill-block/fold_dedup_build.py#L13) and the existing [capture](../../../utilities/prefill-block/pipeline_capture.py), [evidence validators](../../../utilities/prefill-block/pipeline_evidence.py) and [disabled-log validator](../../../utilities/prefill-block/pipeline_campaign.py#L15). The standard decode-capture preset does not explicitly request block prefill; it is not a substitute for these runs. Use a new output directory per observation. Retain the exact resolved input and runtime inventories before accepting a result. The driver validates the complete CLI log against the prefill view, and validates generated steps against a decode view that omits only already-validated block log lines. The profile is split into contiguous request-and-64-layer groups for those two checks; unexpected/missing groups fail validation.

```sh
rev=cc8003cf1180507fc25ef5b02998079293afcaa8
raw=Models/qwen38-27b/long-context-attention-zkS38M
ironvenv/bin/python utilities/prefill-block/fold_dedup_build.py --revision "$rev" --out "$raw/rebuild"
# On the measurement checkout, the retained driver reads its attested `baseline` directory.
PYTHONPATH=utilities/prefill-block ironvenv/bin/python "$raw/measure.py" repeat-1024 1024 on
```

For a direct CLI reproduction, set `kernels` to the directory whose manifest SHA matches the JSON report and `run` to an empty evidence directory. Run the ownership and all-context checks under the same cooperative lock before timing (`fuser -v /dev/accel/accel0`, `xrt-smi examine --report aie-partitions --verbose`, and the repository's [context probe](../../../utilities/q4-gemm/context_probe.py#L755) with the matching kernel directory and XRT harness). The direct shell example only reproduces execution; the retained capture driver also validates the logs, monitors live mappings, hashes inputs and carries out the before/after ownership checks.

```sh
n=1024
PYTHONPATH=utilities/prefill-block ironvenv/bin/python -c \
  'import sys; from pipeline_capture import fixture; print(",".join(map(str, fixture(int(sys.argv[1])))))' "$n" > "$run/ids.txt"
flock -n Models/qwen38-27b/.npu.lock \
  env OFLM_OPEN_PREFILL_PRECISION=paired OFLM_OPEN_LAYER_MAJOR=0 \
  OFLM_OPEN_PROFILE="$run/layers.jsonl" OFLM_OPEN_PROFILE_STEPS=decode:16 \
  "$raw/rebuild/build/open_qwen36_cli" \
  --model Models/qwen38-27b/Qwen3.8-27B-NPU2 --kernels "$kernels" \
  --ids-file "$run/ids.txt" --max-ctx 8448 --max-tokens 17 --layers 64 \
  --pmode none --quiet --gemm-block --block-major --decode-route npu > "$run/run.log" 2>&1
```

Use a clean shell without inherited `OFLM_*` or thread-policy overrides for the direct command; the capture driver removes inherited `OFLM_*` keys. For OFF, omit both profile variables. With `state` as the last driver argument, the driver uses the existing full-logit dump and state-slice CLI options. The driver, raw measurements, context probe and descriptor/placement audits are retained locally and excluded from Git. The [structured report](https://github.com/PRIHLOP/OpenFlowLM-Next/blob/40b76d88d991aec88bb7bcc25f1dd336d215b000/specs/open-engine/reports/qwen38-long-context-attention.json) indexes captures and their hashes.

```sh
c++ -std=c++17 -O0 -I. "$raw/ax-dma.cpp" -o "$run/ax-dma"
"$run/ax-dma" "$kernels/ax/insts.bin"
python3 "$raw/summarize.py"
```

## Validation

The focused portable attention, paired-prefill, boundary and capture suites passed **417 tests** with no skips. The settings-registry check passed in its scratch worktree; the fetched fork target had the identical tree to the selected upstream baseline. No broader test suite or new candidate oracle is claimed.

```sh
OPENBLAS_NUM_THREADS=1 ironvenv/bin/python -m pytest -q -rs \
  specs/open-engine/tests/test_attn_geometry.py \
  specs/open-engine/tests/test_prefill_block.py \
  specs/open-engine/tests/test_prefill_boundaries.py \
  specs/open-engine/tests/test_prefill_precision_runtime.py \
  specs/open-engine/tests/test_pipeline_capture.py \
  specs/open-engine/tests/test_pipeline_campaign_summary.py
utilities/check-settings-ci.sh upstream/main
git diff --cached --check
```

## Isolated cost attribution

This phase starts from the [baseline profiling reports](https://github.com/PRIHLOP/OpenFlowLM-Next/blob/40b76d88d991aec88bb7bcc25f1dd336d215b000/specs/open-engine/reports/qwen38-long-context-attention.json) committed at `15a1388894efe2a965ba03b24b5c0a62f886b837`, with production arithmetic from `cc8003cf1180507fc25ef5b02998079293afcaa8`. It reruns neither the model nor the context-scaling campaign. Only two timing arms are used: unchanged paired attention and its existing score-only diagnostic. The same six production workers and FIFOs from the [retained replay](../../../utilities/l3-attention-replay/design.py) execute one query against a preloaded cache. Nothing is integrated into the runtime, export, settings or host prefill.

### Effective ablation and safety gates

- The control leaves the probe variable unset (normal level 3); the diagnostic sets `ATTN_ABL=1` through the [actual probe map](../../../open_kernels/recipes/attnknobs.py#L168) and [kernel flag construction](../../../open_kernels/designs/layer_x/xlayer.py#L391). The probe map participates in an independent JIT specialization key, and each arm is compiled in a new project. A dependency audit checks the copied sources and the attention headers. All eight control attention translation-unit objects match the shipped full-layer build **byte-for-byte**. Only the cached-row and current-row step objects differ in the diagnostic; instruction-stream identity alone would not have detected this change.
- The [row function](../../../open_kernels/designs/attn/attn_pair.h#L8) still computes the paired four-product BF16 QK score into two FP32 accumulators, adds and reduces them in the same order, and stores each active head's score into the scratch maximum slots. The mask and position-counter update are unchanged. Disassembly comparison confirms the ordered MAC/add/extract operands of the score path for both row-step objects; each object contains 12 static vector MAC opcodes instead of 44 (these are not executed-instruction counts). The diagnostic returns before the online max update, exponent, running denominator, scale splits and all PV accumulation, including the rescale branch. Its assembler omits the corresponding value reads/MACs in the row kernel. Q/K norm and RoPE, new K/V generation, initial state and the final reciprocal/gate/store functions are unchanged. Raw intermediate scores are not exported by either timing arm; score evidence is from the preserved operand order and generated-code inspection, not a runtime score dump.
- Every tile still acquires/releases four cache planes per streamed row, including V hi/lo; removing **core-local** value loads does not remove those DMA transfers. The output code still consumes the gate, emits all 6144 output words and drains the same new KV row. Because the running denominator remains zero, the unchanged final function emits invalid values in the diagnostic. Output count and writeback behavior remain comparable, not output numerics or time spent waiting for FIFO credits.
- The complete lowered MLIR is identical after normalizing the build-directory paths. There are six compute tiles `(2..7,3)`, no memory-tile allocations, five physical 2048-byte input slots per core (five available credits, zero readable credits at start), two outgoing slots per core and four local locks. Each core consumes 18 elements of metadata and projections, then `4 × max(p,1)` history elements, then 12 gate elements; each acquire is balanced. The first core produces four KV elements and two output elements on its drain; the other five each produce two output elements. The lowered schedule posts all seven output drains before the three input fills; all ten shim tasks are started, awaited and freed. The actual register writes use non-conflicting BD IDs: 0–2 on input shim 2, 0–1 on output shim 1, and 0 on each other output shim. This lets sinks release credit while the shared input progresses; neither variant changes buffer ownership, lock values, dependencies, wait points or reset path.
- Maximum linked text is **13,760 B** control and **11,600 B** diagnostic against **16,384 B**. The highest placed data-buffer end is **59,920 B** of **65,536 B** for every core in both builds, with **6144 B** unchanged stack reservation. The three logical data BOs total **33,648,640 B** (35 MiB of host-requested BO sizes after the harness's 1 MiB alignment), plus one 1656-byte instruction BO in a timing process. Driver allocation overhead is not measured. The patch changes only word 26 (append offset) and word 304 (history BD length); both remain aligned, within the cache BO, and use the same descriptor as the validated long-window production policy. One external KV fill uses the shim at `(2,0)` and fans out to the six receivers.

### Fixtures and runtime validation

The timed query positions are exactly **256** and **4096**, with that many prior cache rows and 257 or 4097 causal rows after self is included. Neither case streams padded history. The held cache capacity is 4097; the new row is outside the history read. Fixed-seed sampling with replacement extends the same 240 retained paired native KV rows into both depths, with the short fixture prefix shared by the long one. The query and gate projections are retained model data; the position record uses production RoPE at the selected depth. This preserves realistic values and nonzero low planes, but is not a full-model 4K prompt distribution.

The unchanged control completed first under the same cooperative lock before the diagnostic was submitted. It reproduced the retained rounding-sensitive position-239 output and full KV prefix byte-for-byte, and passed the independent FP64 head oracle on **288/288** head comparisons per reference, including repeats across seven distinct position/input cases. With native-prior KV and an independently calculated current K/V, the worst absolute error was **0.000494621**, minimum cosine **0.999999999777**, against unchanged strict limits `<0.02` and `>0.9999`. The query at position zero transfers one masked dummy row; distinct dummy contents and the independent self-only check cover the mask boundary. The A/B/A checks and immediate repeated dispatch at both measured depths reproduce control A exactly. In both arms only the addressed append row changes; all 12 diagnostic appends match control byte-for-byte, output poison is overwritten, and all 6144 diagnostic outputs are non-finite at every tested point, as expected. Input isolation for the diagnostic is checked at its meaningful KV boundary, not by accepting its invalid output.

One hardware context per process was needed. Ownership and partition gates under the lock found no other retained contexts before or after either arm. Host and firmware match the earlier campaign: AMD Ryzen AI 9 365, Strix XDNA2 BDF `0000:67:00.1`, BIOS N.1.22GOS12, Ubuntu 26.04.1 LTS / Linux 7.0.0-44-generic, firmware 1.1.2.64, ACPI `balanced`, no power-mode override; initial 1/5/15-minute load `1.36/0.65/0.52`. Mapped XRT core, coreutil and XDNA plugin were all **2.26.0** in all 26 processes; the system examining tool reported 2.25.00. The [JSON evidence](https://github.com/PRIHLOP/OpenFlowLM-Next/blob/40b76d88d991aec88bb7bcc25f1dd336d215b000/specs/open-engine/reports/qwen38-long-context-attention.json) records live-library, harness, XCLBIN, fixture, instruction and lowering hashes. No other model was loaded or stopped.

### Matched results and attribution

The protocol was recorded before launch: six matched fresh-process pairs per depth, three in each order, alternating depth order across rounds. Each timing process loaded one input fixture into the same allocation layout, excluded two warmups, then ran nine measured dispatches without reloading the prefix. Each dispatch overwrites only the current row. Per-arm statistics are the median of those nine host start-to-wait intervals, excluding allocation, sync, validation dumps and context creation. Summary rows use paired/process-level units, not 54 independent observations; all valid results are retained.

| Prior rows | Control median (ms) | Score-only median (ms) | Paired median diagnostic − control (ms) | Median paired change | Paired median interval (ms) | Wins / losses / ties | Requested history / total B per arm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.5805 | 0.3745 | −0.2065 | −35.54% | [−0.248, −0.193] | 6 / 0 / 0 | 2,097,152 / 2,191,360 |
| 4096 | 6.6525 | 3.5755 | −3.0770 | −46.25% | [−3.088, −3.061] | 6 / 0 / 0 | 33,554,432 / 33,648,640 |

Intervals are the minimum to maximum of the six pair differences (96.875% order-statistic coverage for an independent continuous population median; descriptive under drift or ties). Across matched rounds, the median depth increase is **6.072 ms** for the control and **3.1955 ms** for score-only. The median round-wise difference of the depth increases is **2.8715 ms**, range **2.840–2.878 ms**, or a median **47.22%** of the control increase. The remaining score/KV-delivery path retains slightly more than half of the scaling. Removing online softmax, value aggregation and associated local work is material, but the subtraction is not an exclusive device timer or a strict optimization bound: FIFO progress and DMA overlap may change as consumers run faster. Identical descriptor bytes do not establish equal residence, physical DRAM traffic or saturation. No bank, stall or utilization counters were measured.

### One implementation candidate

**GO — interleave the two independent PV accumulation chains for adjacent 32-lane chunks on the unchanged-maximum path.** In the [paired row function](../../../open_kernels/designs/attn/attn_pair.h#L100), this branch already skips rescaling when the prior maximum wins. In the linked input object, the inner loop has four dependent vector MACs separated by explicit no-op bundles. Schedule two disjoint head-dimension chunks across that dependency gap: for each chunk keep the same initial FP32 load, then the same ordered high/low coefficient products against each value plane, then the same FP32 store. Leave the max-change path, QK reduction, online softmax, gate, row order and cache transport untouched. This is a local scheduling change, not a change to precision, representation or attention architecture. Do not select a second candidate based on the residual score/KV timing.

- **Screening, not a forecast:** a 2% reduction from 546.95 ms is 10.94 ms per model step, or **0.684 ms per full layer** if it carries through all 16 layers without overlap losses. If this one change recovers one quarter of the observed 2.8715 ms combined depth effect, that is about **0.718 ms per layer** or **11.49 ms / 2.10%** end-to-end under that assumption. The experiment does not establish how much of the combined effect belongs to this loop. At 256 the entire paired contrast is only 0.2065 ms per layer; do not assume a material short-depth gain. Register spills or extra setup can cause a regression there.
- **Resources and complexity:** local loop change, no extra dispatches, buffers, FIFO depths, DMA requests, locks or context changes. One more live accumulator and its operands increase register pressure; reject new spills or any need to change the 6144-byte stack, grow local memory or alter FIFO/BD topology. Recheck actual text against 16 KiB, L1 placement against 64 KiB, generated instruction scheduling and dispatch progress. Cross-chunk interleaving must not reorder the four MACs *within* a chunk, introduce a BF16 round trip or change behavior at near ties.
- **Acceptance before promotion:** predeclare balanced paired gates at 256 and 4096, require a credible isolated 4096 reduction of at least **0.72 ms** and a repeatable **≥2%** full-model 4096 decode gain on the same route with no material short-context regression. Compare exact paired causal K/V writes and FP32 attention outputs to unchanged control, including mask boundaries, max ties, no-max and rescale paths; pass the existing independent thresholds without weakening them. Require repeated dispatch, request reset/isolation, prefill/decode transition, full 64-layer state and exact greedy continuation, explicit lowered resource approval, and unchanged memory use and CLI/server behavior. Drop the candidate if timing, exactness or resource/progress gates fail. No candidate artifacts or full-model acceptance were produced in this phase.

The previously measured **10.36% host-attention share of 4096-token prefill** remains a separate opportunity. It is not part of this decode ablation and should not be combined with the proposed candidate.

### Isolated reproduction

The private scripts, frozen fixture hashes, prepared configurations, predeclared schedule, compiler output, disassembly, capture logs and all raw dispatches remain in the local evidence directory indexed by the JSON. From the repository root, build the two isolated artifacts with the following clean-mode selection, then run the static gate followed by the locked campaign. Use fresh output names on a rerun; the measured directories and artifacts are not overwritten.

```bash
source utilities/env.sh
retained=Models/qwen38-27b/isolated-attention-attribution-hqyksQ
raw=$(mktemp -d Models/qwen38-27b/isolated-attention-attribution-XXXXXX)
cp "$retained/depth_replay.py" "$retained/prepare.py" "$retained/run_campaign.py" "$raw/"
export OPEN_KERNELS_SPEC="$PWD/Models/qwen38-27b/production-post-fp32/kernels-v1/spec.json"
export OFLM_KEEP_FAILED=1 OPENBLAS_NUM_THREADS=1
unset ATTN_ABL
ironvenv/bin/python open_kernels/build_design.py "$raw/depth_replay.py" "$raw/control"
ATTN_ABL=1 ironvenv/bin/python open_kernels/build_design.py "$raw/depth_replay.py" "$raw/score-only"
ironvenv/bin/python "$raw/prepare.py"
ironvenv/bin/python "$raw/run_campaign.py" measured
```

Portable focused tests: **391 passed, no skips**. Settings check passed against the tree-identical fetched fork target in a scratch worktree; staged whitespace and structured evidence checks passed. The full suite, production application and model acceptance were intentionally out of scope.

## Interleaved value accumulation

The opt-in implementation is `6d8a1abeeda62c2e4f664c54cacbc3e254f4acfb`, based on attribution commit `d553356f3d247970e4354bbbe2a2c530c8b28e50` and production baseline `cc8003cf1180507fc25ef5b02998079293afcaa8`. This phase covers one candidate and the unchanged **full** paired-attention control. The score-only artifact is not a timing or numerical reference. No full-model integration, production export, default change or host-prefill change was made.

### Mechanism and generated code

- The [paired row function](../../../open_kernels/designs/attn/attn_pair.h#L61) compares each new score against the running maximum. If it does not grow (including an equal score), the old output needs no rescale. The default loop finishes one 32-lane FP32 accumulator before loading the next chunk. The optional [interleaved loop](../../../open_kernels/designs/attn/attn_pair.h#L115) loads adjacent disjoint chunks and makes both accumulators live. In both chunks the previous FP32 value receives, in order, `Vhi*bhi`, `Vhi*blo`, `Vlo*bhi`, `Vlo*blo`, then is stored without intermediate rounding or cross-lane arithmetic. The QK, maximum/denominator, mask, new-KV, current-row ordering, and maximum-changing rescale path are unchanged.
- The [build probe map](../../../open_kernels/recipes/attnknobs.py#L30) includes `ATTN_PAIR_PV_INTERLEAVE`; unset is the control and `1` enables the candidate. The probe partitions build keys. All eight freshly compiled control objects match the retained production attention objects byte-for-byte; only the two row-step objects change in the candidate. The compiler-generated steady loop in both changes from four MACs for one chunk to eight for two chunks. It issues `A1 A2 B1 A3 B2 A4 B3 B4`, not the source's alternating syntax; the peeled iteration follows the same dependency order. The audit traces value operands back to both planes at the two vector offsets and initial accumulators to different output offsets. Each dependent chain retains its four ordered operands and final store. The cached-row mask and seven vector MAC operands in the separate rescale loop are preserved. The control serial chain has consecutive dependency gaps with no-ops; the candidate fills some of those gaps with the other chunk. Instruction counts and order are not measured cycles.
- The candidate needs two live vector accumulator chains rather than one. Neither the hot steady loop, peeled loop nor rescale loop has a stack access. The frame adjustments and 36 vector stack accesses elsewhere in each row-step object are unchanged, with the largest directly referenced stack offset still 1536 B and two fewer total direct stack references per object. Linked text rises by **80 B** per attention tile; the maximum is **13,840 of 16,384 B**, versus 13,760 B. Normalized allocated MLIR and the instruction stream match byte-for-byte across builds and the retained control. The stack reservation remains **6144 B**, the placed L1 end **59,920 of 65,536 B**. Addresses and bank placement, FIFO slots and credits, locks, shim BD IDs, transfer ranges and completion obligations are unchanged. The late-build audit checks both linked roles before loading the candidate.

### Branch coverage and numerics

The FP64 causal score oracle, conditioned on retained native paired K and Q projections for positions 1–239 of a real L3 trajectory, estimates **660,508 / 688,320** head/row updates (**95.96%**) left the maximum unchanged. The timed native-derived fixture estimates **98.40%** unchanged at 256 and **99.87%** at 4096, with mixed rows, multiple grows, and equal maxima at both depths. These are derived branch counts, not hardware counters; the long fixture uses a seeded extension of the shorter history, not a representative population of full-depth prompts. Both contexts use the original attribution fixture A. The separate, untimed position-17 stress case has 99 grows, 309 unchanged updates (104 ties), seven mixed rows and multiple updates for all 24 heads under the same oracle. Its signed values and distinct adjacent chunks exercise cancellation and independent accumulator state.

All **16 validation dispatches per arm** passed, covering zero history, a retained exact native checkpoint, contexts immediately on either side of 256, the stress case, and A/B/A plus immediate no-reload repeats at both timed depths. The first-position dummy is masked; the RB1 path has no padded nonzero tail. The oracle checks that only legal rows affect output, and poisoned suffixes detect out-of-range writes. Every complete output and new paired KV row was byte-exact between arms; all prior and out-of-range KV bytes remained unchanged. Both independent FP64 head references passed **384/384** comparisons per arm per reference. The reference with independently computed current K/V gave worst absolute error **0.000494621**, minimum cosine **0.999999999777**, within the unchanged `<0.02` and `>0.9999` limits. Portable behavioral negative controls reject reversed MAC order, a low-plane contribution drawn from the other chunk, and an omitted term; those are software gate tests, not extra NPU arms.

### Paired results and decision

Under the cooperative lock, the unchanged control loaded and completed before candidate submission. Owner and partition checks surrounded both arms; each process used one context. The same Ryzen AI 9 365, Strix XDNA2, firmware 1.1.2.64 and running XRT core, coreutil and XDNA plugin **2.26.0** were recorded in all 26 processes, with ACPI `balanced` and no power override (initial 1/5/15-minute load `0.63/1.19/1.21`). The runner verifies executable, fixture, source and binary hashes. No invalid or unstable runs were observed.

The predeclared comparison used six matched fresh-process pairs per depth, three in each order, alternating depth order across rounds. Each timing process excludes two warmups and measures nine unchanged-input host start-to-wait intervals; each pair uses per-process medians. No pair was excluded and no repetitions were added. Values below are paired **savings**, not differences of independently aggregated arm medians.

| Prior KV rows | Control median (ms) | Candidate median (ms) | Paired median saving (ms) | Median paired gain | Paired saving interval (ms) | Wins / losses / ties |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.581 | 0.539 | 0.0425 | 7.28% | [0.035, 0.058] | 6 / 0 / 0 |
| 4096 | 6.653 | 5.941 | 0.7215 | 10.85% | [0.688, 0.741] | 6 / 0 / 0 |

The min/max pair interval has 96.875% order-statistic coverage for an independent continuous population median. It excludes zero; four of six long-depth pairs individually clear 0.72 ms, but the interval does not establish that the population median exceeds 0.72 ms. The predeclared gate was the observed median of at least 0.72 ms with a positive interval; it passes by 0.0015 ms, and there is no short-depth regression. Both arms use identical logical descriptor requests at a depth (2,191,360 B at 256 and 33,648,640 B at 4096), not measured DRAM traffic. A resident replay does not account for fused projections, full-model overlap or the entire workload's branch distribution.

**Advance to a separate full-model acceptance campaign.** The unchanged manifest has one `ax` dispatch per full-attention layer, 16 per generated token, and the isolated control uses those same attention objects, including both cached-row and current-row calls. That establishes one comparable attention visit per full layer, not that its saving carries unchanged into fused runtime. If the measured 0.7215 ms transfers to all 16 visits, the conditional effect is **11.544 ms / 2.11%** of the historical 546.95 ms step. The eventual 2% gate needs about **94.8%** of that projected saving to carry through. The narrow headroom is a reason to test the fused path, not to claim the production gate passed. No full-model acceptance was performed. Host prefill's measured 10.36% attention share remains independent.

### Reproduction and checks

The candidate source is [the paired attention header](../../../open_kernels/designs/attn/attn_pair.h), with build-key wiring in [attention probes](../../../open_kernels/recipes/attnknobs.py) and [portable fault controls](../tests/test_l3_attribution.py). The archived scripts, input and binary hashes, emitted disassembly and all raw measurements are indexed in the [JSON](https://github.com/PRIHLOP/OpenFlowLM-Next/blob/40b76d88d991aec88bb7bcc25f1dd336d215b000/specs/open-engine/reports/qwen38-long-context-attention.json). Use fresh output directories to preserve evidence.

```bash
source utilities/env.sh
retained=Models/qwen38-27b/interleaved-attention-value-H6ehlM
raw=$(mktemp -d Models/qwen38-27b/interleaved-attention-value-XXXXXX)
cp "$retained/depth_replay.py" "$retained/static_gate.py" "$retained/run_campaign.py" \
  "$retained/protocol-branch-frequency.json" "$raw/"
export OPEN_KERNELS_SPEC="$PWD/Models/qwen38-27b/production-post-fp32/kernels-v1/spec.json"
export OFLM_KEEP_FAILED=1 OPENBLAS_NUM_THREADS=1
unset ATTN_ABL ATTN_PAIR_PV_INTERLEAVE
ironvenv/bin/python open_kernels/build_design.py "$raw/depth_replay.py" "$raw/control"
ATTN_PAIR_PV_INTERLEAVE=1 ironvenv/bin/python open_kernels/build_design.py "$raw/depth_replay.py" "$raw/candidate"
ironvenv/bin/python "$raw/static_gate.py"
ironvenv/bin/python "$raw/run_campaign.py" measured
```

Focused portable tests: **395 passed, zero skips**. The settings-registry check against the tree-identical fetched target and staged whitespace checks passed. No full specification suite, application regression suite or full-model acceptance was run.

## Full-model acceptance

### Private integration and provenance

The host control is the attested native CLI built from production `cc8003cf1180507fc25ef5b02998079293afcaa8`; both arms use that same binary and the same model. The candidate is the [already validated compile-time loop](../../../open_kernels/designs/attn/attn_pair.h#L115) from `6d8a1abeeda62c2e4f664c54cacbc3e254f4acfb`, not a new tuning variant. Production resolution and compiled defaults remain OFF. The CLI explicitly selects a private kernel directory; the application test uses the existing explicit bundle override, with private store and metadata.

The production image was built from export-source revision `9f06a9ac81fb959934a8f5419a4ac4f3d6e5f967`, using mlir-aie 1.4.2 and Peano `21.0.0.2026080301+c9c5ecb7`. The integration build reproduces that source and generates the same geometry translation units, then uses the existing opt-in and the exact loop patch. A current-tree rebuild did not satisfy object equivalence and is not part of acceptance. With the opt-in OFF, all **22 compiled objects** and **15 linked core ELFs** match the retained production build byte-for-byte. The rebuilt XCLBIN differs only in 87 recognized build-stamp bytes; the actual OFF arm uses the original XCLBIN, not the rebuild.

The private ON bundle differs only in the full-attention image and two metadata receipts. Inside the image, the two changed row-step objects match the isolated candidate exactly; all other objects and all nine non-attention core ELFs remain byte-identical. The six attention-core ELFs grow by 80 B each, to a maximum of 13,840 B. Normalized allocated MLIR and the original instruction stream are identical across the two builds. That preserves the full-layer local-memory addresses, stack, lock and DMA/FIFO plan, and the same 11 contexts. The other 92 regular bundle files are untouched. The manifest's sole full-layer command remains `ax`; generated-route trace evidence is reported with the numerical results below.

### Frozen measurement protocol

The protocol was recorded and hashed before the first full-model execution. It uses 12 matched independent fresh-process pairs at 4096 real tokens, and six pairs each at 256, 1024 and 2048. The order alternates OFF/ON and ON/OFF at each depth. An excluded 256-token warmup per arm precedes timing. The 8192 scenario is not part of acceptance because same-route full-depth correctness had not been validated and the cost would require substantially more device time. The frozen matrix alone requires about 4.72 hours of prompt processing at the historical baseline. The existing CLI cannot replay a verified resident snapshot across bundles, and a synthetic seek is not genuine generation.

The validated paired block-major route constructs contexts; the first emitted token comes from prompt logits. Seventeen real generated steps follow, of which the first is reported separately and the remaining 16 form one per-process steady-state median. Prompts and generation counts are deterministic and identical within each pair. The primary metric is the median of relative per-run paired reductions, with a predeclared independent-pair bootstrap interval (100,000 draws, seed 98273). The 2% gate is unchanged. The capture separates model loading, prefill wall, observed resident-to-first-flushed-token time, first generated step and steady decode. CLI first-token observation uses the nominal polling interval of the live-runtime observer, not an HTTP TTFT measurement. Any counts or timing from prerequisite runs are excluded from acceptance.

### Acceptance results

All 11 native numerical pairs passed, with 18 exact greedy IDs per request (prompt-logit sample plus 17 generated steps). At 256 and 4095 input tokens, each arm captured 85 binary files: all 64 layer states, 18 full-width logits plus the separately named last-prompt-position logits, layer-3 activation storage and the position table. State coverage is every valid paired-KV row on all 16 full layers and the whole convolution/recurrent BO on all 48 DeltaNet layers. The long pair covers 4112 valid rows and generated positions 4095–4111, including the 4096 boundary. The runtime trace on both 256 arms records 16 `ax` commands per generated step and the final-step layer IDs 3, 7, …, 63; the ON bundle routes those commands to the candidate image.

The other cases cover the native position-zero seed, 95/96/97, 255/257 and 511/512/513. They compare complete captured logits, a sampled set of four layer states, layer-3 activations and the full used position table. This is not all-layer boundary-state coverage. The controls compare RoPE and causal position records to their independent definitions and to one another; RB1 has only the position-zero masked dummy, not a padded nonzero attention tail. The separate native resident A/B/A gate matches complete prompt logits and 18 IDs to independently instantiated A and B references in each arm, without state dumps on that route.

The independent three-position, 64-layer harness uses the same pinned CPU reference and unchanged thresholds. All 192 residual comparisons pass in both arms (worst relative error **0.000107249**; limit `<0.005`); all three logit correlations exceed **0.9999** with matching argmax and exact native CLI logits. The 192 activation dumps, 192 residual dumps and three logits are byte-identical across arms. This gate provides complete layer-output coverage for those three positions, not an independent 4095-token oracle.

Actual application `run` and `serve` passed using the same archived application executable in both arms, with all 811 tracked application-source files independently verified against the production tree. The application logs confirm the explicitly selected OFF or ON directory. The private model store, isolated metadata and settings hashes are unchanged across each run; there is no download or installed configuration change. CLI output and consumed IDs match. HTTP returns byte-equivalent choices and matching consumed-token traces for A/B/A with 17 completion tokens per request. Neither HTTP logits/state dumps nor deployment throughput are measured. Native firmware and runtime match the preceding work: Strix XDNA2, firmware 1.1.2.64, OS Ubuntu 26.04.1 / Linux 7.0.0-44-generic, balanced ACPI; the actual mapped XRT core, coreutil and XDNA plugin are 2.26.0. The examining utility's 2.25.00 is not the loaded runtime version. All 11 unchanged contexts opened together and the unchanged 64-layer smoke passed before candidate execution. Driver-owned live NPU memory is **UNKNOWN**, not process RSS.

### Performance campaign stop

Both excluded 256-token warmups completed, each with 17 generated steps and the captured XRT runtime identity. Their sampled RSS/HWM were 33.194/33.231 GiB OFF and 33.225/33.230 GiB ON. These are warmup diagnostics, not passing memory or performance regression measurements. No additional contexts were required.

On 2026-12-03, the first measured 4096-token arm selected the unchanged OFF bundle. It reached residency and completed two real 256-token block requests. Dispatch 2330, the unchanged `gemm_n34816_k5120` prefill kernel at layer 17 and position 512, ended in ERT state 8 after 2055 ms and remained incomplete after the existing additional wait. The process exited 1 before prefill completion, first token or any generated steps. The matching ON arm did not launch. The kernel journal records an amdxdna TDR and firmware timeout state capture during the failure, with another TDR shortly afterward. Ownership and partition snapshots before and after the arm showed no other owner or resident hardware context. The journal's preceding host-memory-pressure notices are concurrent evidence, not proof of cause. The failed process never finalized live-XRT attestation; the same planned invocation and verified artifact hashes are retained, and live mappings are confirmed for the successful prerequisite and warmup processes.

| Acceptance depth | Planned pairs | Accepted pairs | Result |
|---:|---:|---:|---|
| 4096 | 12 | 0 | First unchanged control failed in prefill; no matched candidate launch |
| 256 | 6 | 0 | Not measured; the two excluded warmups are not samples |
| 1024 | 6 | 0 | Not reached |
| 2048 | 6 | 0 | Not reached |

There is no accepted latency or throughput difference, first-token/first-step comparison, paired interval, or full-attention/DeltaNet/LM-head performance comparison. Prefill and process-memory regressions remain unmeasured. The isolated 0.7215 ms saving and corresponding 11.544 ms projection are not full-model results. The fixed protocol stops on a baseline stability failure; that campaign had no retry, driver reload, reboot or unrelated process changes.

**Original campaign decision: KEEP DRAFT — hardware execution blocked on the unchanged control.** The integrated candidate is not implicated by a timeout that occurred with the original bundle in an unaffected GEMM. Nor is the 2% gate waived. A later matched campaign requires an exact unchanged-control qualification first. Do not tune the algorithm or combine host-prefill work with this acceptance. Focused portable tests: **443 passed, zero skips**; the settings-registry check, artifact and report audits and staged whitespace check passed.

### Unchanged-control qualification

On 2026-12-03 at 13:47–13:56 UTC, one separate 4096-token OFF run qualified the unchanged control. Before launch, the cooperative lock, owner checks and combined context probe confirmed all 11 required contexts with no other owner reported. The command, effective environment, token fixture, executable, model and bundle matched the failed arm, excluding output paths and the separate runner entry point. The successful process mapped the same XRT core, coreutil and XDNA plugin identities as the accepted smoke. It completed all 16 real 256-token prefill blocks and 17 genuine generated steps at positions 4096–4112. The first 17 emitted IDs match the earlier same-fixture baseline. No AMD XDNA timeout was recorded in the corresponding kernel journal window.

This single qualification measured 6.4 s to residency, 513.031 s of prefill, 552.9 ms for the first generated step and a 550.15 ms median for the remaining 16 steps. It is not a timed acceptance arm and cannot establish sustained stability or candidate performance. The original timeout remains in the evidence; no ON arm or matched campaign was run during qualification.

### Restarted fixed acceptance

The fresh campaign ran from 14:09:40 to 19:30:01 UTC on 2026-12-03. It reused the hashed numerical, independent-oracle and application gates for the same unchanged executable, model and two bundles. The frozen protocol hash, scoring thresholds and instrumentation match the original attempt. The context probe again opened all 11 required contexts. The first two 256-token warmups were excluded. All 30 predeclared matched pairs completed in alternating order without dropped runs, and no data from the original failure or the separate qualification entered the results. Each accepted leg used the same loaded XRT core, coreutil and XDNA plugin identities; owner and partition checks before and after each leg found no other retained context. The kernel-journal query for AMD XDNA TDR, timeout, resource-unavailable or error markers found no matching entries during the campaign.

The primary statistic is the median of the relative per-pair savings, not the percentage computed from the two independently aggregated arm medians. An independent observation is one matched pair; each leg contributes its median of 16 genuine generated steps after its separately recorded first step. Positive savings mean ON is faster.

| Prompt tokens | Accepted pairs | OFF steady median [range], ms | ON steady median [range], ms | Median paired saving, ms | Median paired reduction [95% interval] | ON wins / losses |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6 | 454.500 [450.750, 457.100] | 455.975 [450.800, 457.550] | −0.275 | −0.060% [−1.050%, +0.416%] | 2 / 4 |
| 1024 | 6 | 473.775 [469.400, 479.000] | 473.300 [470.200, 478.800] | −1.250 | −0.266% [−0.559%, +1.295%] | 2 / 4 |
| 2048 | 6 | 500.725 [497.250, 504.000] | 496.425 [491.400, 499.550] | +4.575 | +0.911% [+0.448%, +1.107%] | 6 / 0 |
| 4096 | 12 | 555.600 [549.950, 558.850] | 543.225 [536.050, 547.350] | **+11.175** | **+2.018% [+1.525%, +2.890%]** | **12 / 0** |

| Prompt tokens | Load OFF/ON, s | Prefill OFF/ON, s | Observed resident-to-first-token OFF/ON, s | First generated step OFF/ON, ms | Steady throughput OFF/ON, tok/s |
|---:|---:|---:|---:|---:|---:|
| 256 | 6.25 / 6.25 | 29.251 / 29.535 | 29.266 / 29.538 | 456.10 / 459.50 | 2.197 / 2.189 |
| 1024 | 6.20 / 6.25 | 119.392 / 119.120 | 119.394 / 119.129 | 475.75 / 477.90 | 2.111 / 2.113 |
| 2048 | 6.20 / 6.30 | 244.356 / 244.442 | 244.374 / 244.451 | 505.60 / 498.30 | 1.999 / 2.012 |
| 4096 | 6.10 / 6.15 | 515.439 / 514.994 | 515.457 / 514.985 | 557.80 / 546.50 | 1.800 / 1.840 |

These are arm medians. Steady throughput uses the time of the 16 steady Core steps. The separate outer CLI decode average for all 17 steps, rounded by the CLI, also improved at 4096 (557 to 544 ms/token; paired median saving 11.5 ms, 2.063%). The resident-to-first-token observation polls the CLI log and is neither HTTP TTFT nor load-inclusive; generation of that token comes from prefill logits.

At 4096 the host-measured full-attention layer account saves a paired median of **11.508 ms** per generated step. The corresponding paired changes are a **0.297 ms increase** for DeltaNet and a **0.025 ms increase** for the LM head. The change is concentrated in the intended 16 full-attention visits, not a new dispatch path. Layer-accounted timings and overlapping command residence do not measure exclusive device time. Per-run and per-token measurements, including all phase and layer-accounting series, are indexed in the JSON report and raw captures.

The worst shorter-context paired median decode regression is **0.266%** at 1024, within the frozen 1% gate. The small 256 and 1024 estimates are uncertain: neither interval excludes zero, and the 256 interval includes a regression just over 1%. The largest paired median prefill regression is **0.965%** at 256, within the frozen 2% gate. The largest paired median process RSS or HWM growth across depths is **0.0031% or less**, also within its frozen 2% gate. At 4096, median sampled RSS/HWM are 33.200/33.231 GiB OFF and 33.211/33.231 GiB ON. These are host observations. Live NPU memory is **UNKNOWN**; the same buffer layout and context inventory do not imply a measured live byte count.

**MERGE CANDIDATE.** The paired primary point estimate exceeds 2%, its interval excludes zero, and all 12 primary pairs win. The numerical, application, artifact, short-depth, prefill, process-memory and execution gates passed under the frozen criteria. The interval still straddles 2%, so the measured margin is narrow and applies to this machine and workload. Keep selection opt-in, production defaults OFF, and host-prefill attention separate. No 8192-token measurement, HTTP performance test or multi-tenant deployment benchmark was performed. The focused portable suite passed **443 tests with no skips**; the settings-registry and whitespace checks passed.

### Reproduction

The private evidence index in the JSON identifies the two bundles, archived export source, exact loop patch, build logs, frozen protocol, commands, executable/model/manifest hashes, and measured-process runtime maps. The retained OFF bundle is never edited. To rerun, use a fresh output directory and the retained build and gate scripts; do not overwrite raw evidence.

```bash
retained=Models/qwen38-27b/full-model-attention-acceptance-n3QwDj
raw=$(mktemp -d Models/qwen38-27b/full-model-attention-acceptance-XXXXXX)
cp "$retained/"*.py "$retained/"protocol.json "$retained/"ttft-method.json "$raw/"
# Reconstruct from the immutable, patched historical source tree or reuse the audited builds.
cp -a "$retained/pinned-ax-off" "$retained/pinned-ax-on" "$retained/pinned-source" "$raw/"
cp "$retained/pinned-ax-off.log" "$retained/pinned-ax-on.log" "$raw/"
# Reuse the accepted unchanged-control capture only on the same host/runtime; rerun the
# owner/context and unchanged-control commands retained in the evidence on a new host.
cp -a "$retained/control-smoke" "$raw/"
export PYTHONPATH=utilities/prefill-block OPENBLAS_NUM_THREADS=1
ironvenv/bin/python "$raw/bundle_audit.py"
ironvenv/bin/python "$raw/full_model.py" numerics
ironvenv/bin/python "$raw/oracle_gate.py"
ironvenv/bin/python "$raw/app_gate.py"
ironvenv/bin/python "$raw/full_model_bench.py" bench
```

## Host-Side Prefill Attention Optimization

**Scope:** unchanged production baseline `cc8003cf1180507fc25ef5b02998079293afcaa8` on `perf/host-prefill-attention`. The initial investigation runs with opt-ins off; neither it nor the score acceptance modifies NPU kernels or repeats decode acceptance. This report is the only file carried over from the decode branch; the plan and raw evidence stay outside Git.

### Execution and accounting

The block-major paired path [waits for the entry projections and reads back their output](../../../src/open_qwen36/core.cpp#L2960), transposes/splits Q, K, V and gate to token-major FP32 scratch, then calls [host attention](../../../src/open_qwen36/core.cpp#L4710). It synchronizes the appended KV rows and submits the output projection only after the call returns. The resulting `attn_ms` is nested wall time for the host function, including allocation, preparation, worker scheduling and the barrier; it is not CPU-thread time, and it excludes projection transpose and KV sync. It is serial with the same request's entry/output projection on this route. Do not sum it with `mid_ms` or treat command residence as exclusive NPU time. The separate [staged route](../../../src/open_qwen36/core.cpp#L4840) can launch the next GEMM before a post callback and requires its own overlap analysis.

[The host function](../../../src/open_qwen36/block_host.cpp#L574) serially allocates Q/K/V, reconstructs the prefix once, normalizes and rotates new Q/K and commits paired BF16 K/V. Q/gate are `[token][24][256]`, K/V scratch `[token][4][256]`; all six query heads in a group use the same reconstructed K/V, but traverse it independently at a 4096-byte stride between rows of a head. The K and V arrays total 32 MiB at 4096, larger than either LLC partition. Scratch includes one normalized K row per real token (allocated inside the loop), and per query/head a score vector of `p+1` FP32 entries and 256 FP32 value accumulators. The OpenMP loop dynamically assigns eight head/token pairs at a time after the serial setup; the input and output buffers belonging to the caller are reused. Causality is a loop bound, not an explicit mask array. Only real rows are normalized, scored and appended, and the padded output tail remains zero.

The ordered FP32 dot is scaled once; max is tracked in row order, then scalar exp and an FP64 denominator run in that same order. Value aggregation is an ordered FP32 row walk, followed by elementwise sigmoid gating. GCC's AVX2 build already vectorizes the value update across output dimensions, and vectorizes dot products' multiplies but retains scalar ordered adds. No FMA contraction. [llama.cpp CPU flash attention](https://github.com/ggml-org/llama.cpp/blob/8c9895f1b54f712dcb8b06c4b0d80415952fa8a2/ggml/src/ggml-cpu/ops.cpp#L9203) uses worker-private tiles and packs K with KV rows in SIMD lanes; its online softmax, multiply kernels and partial reductions are not drop-in substitutes for the production rounding contract. Only the layout idea transfers directly. The existing NPU score/PV route explicitly excludes paired KV.

### Isolated baseline and attribution

Unchanged engine function, compiled with GCC 15.2.0 at `-O3 -mavx2 -mfma -ffp-contract=off`, libgomp, Ryzen AI 9 365, Linux 7.0.0-44, balanced platform profile and powersave CPU governor. The desktop was not quiesced (load average about 2 during the sweep); the bench was pinned to physical CPUs 0–9 with passive waits and dynamic team sizing disabled. A fixed synthetic fixture matches production block size, head geometry, RoPE dimension, causal prefix progression and cache layout, not actual projected activations. Each arm ran one excluded 4096-token sweep and three subsequent timed sweeps within the same process, rebuilding the live prefix each sweep. Times are cumulative wall seconds for **one** full-attention layer, median (min–max), excluding fixture creation and output checksums.

| Prompt tokens | 1 worker | 4 workers | 10 workers |
|---:|---:|---:|---:|
| 256 | 0.111 (0.110–0.112) | 0.038 (0.037–0.041) | 0.024 (0.020–0.026) |
| 1024 | 1.730 (1.726–1.739) | 0.468 (0.464–0.481) | 0.265 (0.253–0.266) |
| 2048 | 6.984 (6.963–7.004) | 1.794 (1.792–1.827) | 1.018 (1.012–1.019) |
| 4096 | 31.872 (30.219–32.091) | 8.007 (7.940–8.154) | 4.582 (4.559–4.645) |

Three additional independent ten-worker processes, each with a separate excluded warmup, measured medians (min–max) of **0.020 (0.020–0.021), 0.253 (0.250–0.255), 1.013 (0.999–1.022), and 4.655 (4.451–4.687) s** at 256/1024/2048/4096. Checkpoint checksums matched the original sweep.

A separate timing-only build, same fixture and three measured sweeps at ten workers, is 3.4% slower at the 4096 median. Its elapsed timestamps **sum across workers**, include preemption and are not additive wall contributions. Score accounts for 79.2–79.8% of sampled worker intervals, value and accumulator setup 18.3–19.0%, softmax about 1.5%, output gate about 0.24%, score scratch allocation/zeroing about 0.06%. Vector destruction and scheduler overhead are not assigned to a stage. Serial preparation including KV reconstruction is 2.4–2.6% of the instrumented call wall. The final block output and live KV checksums agreed across all arms at the four checkpoints; this checks instrumentation and scheduling repeatability, not the numerical acceptance of new code.

### Full-model cross-check

One fresh process per depth used the previously attested baseline CLI, unchanged model and kernels, identical fixed token IDs, paired precision, block-major prefill and the same ten-core affinity/OpenMP policy as the isolated arm. Only the first greedy ID was emitted; no decode acceptance was repeated. All runs completed and matched that ID from the historical control. The profile contains a complete 64-layer sequence per block; runtime maps show XRT 2.26.0. These are **single runs**, not reproducibility claims.

| Prompt tokens | Prefill wall (s) | Host attention (s) | KV sync (ms) | Isolated × 16 layers (s, estimate) |
|---:|---:|---:|---:|---:|
| 256 | 29.449 | 0.396 | 0.386 | 0.377 |
| 1024 | 120.632 | 5.283 | 4.045 | 4.247 |
| 2048 | 251.124 | 20.508 | 13.508 | 16.286 |
| 4096 | 549.676 | 88.662 | 52.579 | 73.305 |

The isolation reproduces the growth and scale, not exact in-model latency: its layer-count projection is 5–21% lower. It omits model activations, NPU activity, and the intervening host work and cache effects. The new 4096 run accounts for **16.13%** host attention, versus the historical **10.36%** under a different thread policy and run conditions. The same-request dependency chain puts this call on the measured block-major path, but no controlled intervention establishes that every saved millisecond reaches prompt wall. The updated conditional screen is **10.994 s**, or **12.40% of host attention** if all savings transfer. The historical screen remains 19.3%; neither one is a substitute for paired full-model testing.

Ranked opportunities: **(1)** remove scalar score dependency bottleneck with SIMD across independent scores; **(2)** investigate PV/KV locality only after score, because the value loop is already vectorized and its measured region is much smaller than the score region and its removable fraction is unproven; **(3)** scratch reuse and serial preparation have small observed envelopes. Existing worker scaling is substantial (6.96× from one to ten at 4096 under this fixture), but no measurements isolate scheduler overhead or show that changing the production thread policy is beneficial. KV sync and mask/padding elimination have no demonstrated material upside in this arm.

### Candidate for review: ordered SIMD across eight causal key rows

Pack reconstructed K directly into `[KV head][8-row tile][dimension][lane]` scratch instead of the current K array; leave V and the BO layout alone. Process full tiles with one independent dot per AVX2 lane, visiting dimensions 0…255 with separate multiply/add and the same FP32 rounding. Store scores in row order, keep the existing max/exp/denominator and value/gate loops, and use an ordered scalar tail for the last causal rows. Keep the current worker count and partitioning, provide the unchanged short-prefix and non-AVX2 fallback, and account for packing cost. This replaces K scratch (16 MiB at 4096) rather than retaining a second K copy; only final-tile padding and vector registers should be added. Cache behavior and packing overhead must be measured, not inferred from vector width.

As a screening scenario, a 30% net reduction in a score stage representing roughly 77% of call time (worker share adjusted for serial setup) would save about 23% of host attention and about 3.7% prefill wall at the fresh 16.13% share (2.4% at the historical 10.36%), if the savings transfer fully. This is not a predicted or measured speedup; the 30% is a trial target. Main risks are accidental contraction/reassociation, switching max reduction behavior, mishandling a partial tile or GQA plane, and offsetting the score savings with packing/cache traffic.

Before any promotion, require byte-exact scores, gated outputs and cache bytes on captured production and synthetic fixtures, including nonzero positions, 255/256/257-token boundaries, padded tails and all GQA groups, plus existing independent numerical oracle gates. Use repeated paired measurements with fixed worker count and affinity; include packing in isolated wall latency at all four depths and require at least the fresh critical-path screening reduction at 4096. Then require at least 2% median full-model prefill savings at 4096 with a paired confidence interval excluding zero, no meaningful short-prefill, decode or memory regression, and unchanged full logits, greedy continuations, KV and DeltaNet state, prefill-to-decode transition and repeated resident request isolation.

### Reproduction

Keep captures local. The retained evidence directory below contains the fixed isolated driver, timing-only translation unit, compiler vectorization log, full-model driver, exact invocations, raw profiles, and summary. Run the CPU and NPU commands sequentially to avoid competing benchmark loads; create a fresh output directory for each rerun.

```bash
retained=Models/qwen38-27b/host-prefill-attention-9gZUed
raw=$(mktemp -d Models/qwen38-27b/host-prefill-attention-XXXXXX)
cp "$retained/bench.cpp" "$retained/model_control.py" "$retained/summarize-control.py" "$raw/"
g++ -O3 -DNDEBUG -std=c++20 -fopenmp -mavx2 -mfma -ffp-contract=off \
    -Isrc -Isrc/open_qwen36 -Isrc/include -Iopen_kernels/harness \
    "$raw/bench.cpp" src/open_qwen36/block_host.cpp -o "$raw/bench"
for n in 1 4 10; do
    OMP_NUM_THREADS=$n OMP_DYNAMIC=FALSE OMP_PROC_BIND=TRUE OMP_PLACES=cores \
        OMP_WAIT_POLICY=PASSIVE taskset -c 0-9 "$raw/bench" 3 > "$raw/bench-$n.csv"
done
for rep in 1 2 3; do
    OMP_NUM_THREADS=10 OMP_DYNAMIC=FALSE OMP_PROC_BIND=TRUE OMP_PLACES=cores \
        OMP_WAIT_POLICY=PASSIVE taskset -c 0-9 "$raw/bench" 1 > "$raw/independent-10-$rep.csv"
done
PYTHONPATH=utilities/prefill-block OPENBLAS_NUM_THREADS=1 \
    python3 "$raw/model_control.py" 256 4096 1024 2048
python3 "$raw/summarize-control.py"
```

### Ordered AVX2 score acceptance

**MERGE CANDIDATE, opt-in and OFF by default.** Production baseline `cc8003cf1180507fc25ef5b02998079293afcaa8`; implementation `bce0fa2f75db8dfaff5c20804a6d92f7ee36d329`. Only exact `OFLM_OPEN_HOST_PREFILL_AVX2_SCORES=1` enables the paired-KV dense block path at head dimension 256 with AVX2 detection on GCC/Clang x86-64. The existing scalar score path remains the fallback for other shapes and builds. The project already requires AVX2 in this host translation unit; the candidate does not widen that ISA requirement. An AVX2-less end-to-end host was not tested.

**Controls and frozen screen.** Four alternating 4096-token runs used the identical attested production executable (GCC 15.2.0, runtime XRT 2.26.0), model, 256-row block schedule, fixture IDs and profile boundaries. On the Ryzen AI 9 365 / Linux 7.0.0-44 host, the runtime-policy arm (20 logical OpenMP workers, OS placement, passive waits) measured **10.396% and 10.446%** attention share and 518.672 / 515.728 s wall. The ten-pinned-physical-core arm measured **15.793% and 16.174%**, 551.363 / 549.104 s. The thread policies reproduce the earlier split; count, affinity and SMT exposure change together. All runs used the powersave governor, balanced platform profile and no NPU power-policy write. Five-second sysfs frequency samples (including idle cores) had similar pooled medians, 2.34–2.36 GHz; sampled thermal-zone ranges overlapped, 45–79 °C and 63–84 °C respectively. This does not isolate a thermal effect or an exclusive critical-path share. Long-depth profiling overhead is unmeasured; the acceptance timing does not enable profiling. The isolated screen used the smaller of the runtime control shares and historical 10.36%, assumed only 90% transfer, and rounded up to **22%** before candidate timing. The shorter-depth median regression limit was 2%.

**Arithmetic and replay.** One AVX2 lane per causal key row, with the original dimension-order FP32 additions. Disassembly shows a YMM broadcast, separate `vmulps`/`vaddps` and no FMA in the score loop. The buffer replaces the existing K scratch (16 MiB at 4096; at most seven padded rows); it is packed during reconstruction, not gathered or kept as a second K copy. The ordered scalar tail does not read masked rows. Scheduling, softmax, value aggregation and gate are unchanged. Twenty captured production boundaries (every block of layer 31, first/last of layers 3 and 63) matched raw scaled scores, complete gated outputs and cache bytes exactly against scalar replay; scalar output and appended bytes also matched the original production captures. The independent FP64 host oracle accepted all 20 (worst scaled errors 5.09e−6 output and 9.46e−6 KV, unchanged 1e−3 limit). Synthetic replay covered cancellation/rounding, padded tails, repeated calls, one/four workers and key-row counts around SIMD boundaries.

**Isolated results.** Six fresh-process matched pairs per depth, alternating order with one excluded whole sweep per arm; cumulative one-layer replay on the captured layer-31 inputs under the runtime thread policy. Complete call time includes K packing, scratch and all host attention stages, but not reading the fixture or preparing replay input buffers. The score columns are from one separate instrumented pair and are summed worker intervals, not wall time. The first valid scalar sample was retained across a CSV parsing correction; no selective repetitions were added.

| Tokens | Complete call sum median OFF / ON (ms) | Paired reduction | Score worker sum OFF / ON (s) |
|---:|---:|---:|---:|
| 256 | 15.127 / 10.071 | 34.29% | 0.155 / 0.032 |
| 1024 | 182.837 / 82.925 | 54.16% | 2.624 / 0.481 |
| 2048 | 704.744 / 305.931 | 56.54% | 10.876 / 2.076 |
| 4096 | 2972.945 / 1261.495 | **57.78%** | 46.760 / 8.163 |

**Fixed full-model campaign.** Same production export, 64 layers, 8448 capacity, paired block-major prefill, NPU decode and 17 greedy IDs per request. The cooperative lock and device-owner/partition checks guarded all hardware runs. Qualified unchanged and candidate-OFF executables and excluded warmups before the balanced fresh-process pairs; same candidate executable for OFF/ON. Process CPU and memory are host observations. No data was collected at 8192, on a second machine, or for multi-tenant HTTP latency.

| Tokens | Pairs | Prefill median OFF / ON (s) | Paired prefill reduction | Median Core decode OFF / ON (ms) |
|---:|---:|---:|---:|---:|
| 256 | 2 | 29.200 / 29.085 | 0.40% | 453.900 / 453.025 |
| 1024 | 2 | 118.856 / 117.433 | 1.19% | 473.550 / 473.350 |
| 4096 | 8 | 516.182 / 483.502 | **6.37%** | 552.725 / 553.975 |

All eight primary pairs improved; paired median saving **32.848 s**, 95% paired bootstrap interval **6.26–6.54%**. The late-depth paired median decode regression was 0.15%, within 1%; the largest paired median RSS growth was 0.94%, within 2%. At 4096 sampled process CPU time per run fell from a median 1290.98 to 644.98 CPU seconds. Host memory, not live NPU memory, is reported. Full-width logits (last prompt and generated steps), all 17 greedy IDs, complete live KV at layers 3/63 and sampled full DeltaNet state at layers 0/62 matched exactly. Resident A/B/A prompt logits and continuations matched across arms, with exact reset isolation. Real CLI and local HTTP server produced matching responses with padded block prefill confirmed in both arms (17-token CLI and 56-token server prompts; diagnostic minimum set below the default, no application throughput claim).

**Reproduction and checks.** The tracked CPU [replay driver](../../../utilities/prefill-block/host_attention_replay.cpp) takes the ordered 16 layer-31 capture paths with `control` or `candidate`; build it against the host translation unit with the flags above and run serially with `OMP_NUM_THREADS=20 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE`. The private evidence root `Models/qwen38-27b/ordered-score-LKVylx` contains `controls.py`, `capture.py`, `make_diagnostics.py`, the frozen protocols, all per-arm/replay results, exact app provenance and raw captures. Reuse disjoint output directories and make fresh captures under the cooperative lock; do not overwrite retained evidence. `ironvenv/bin/python -m pytest -q -rs specs/open-engine/tests` passed **3074 tests**; **47 NOT MEASURED** were skipped for unavailable optional dependencies/model or kernel fixtures, manual hardware-only checks or obsolete catalogue cases. No candidate-specific test skipped. The merged-tree settings registry and whitespace checks passed.
