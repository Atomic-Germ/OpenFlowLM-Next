# Qwen3.8-27B layer profiler: columns, drivers and how to run them

`OFLM_OPEN_PROFILE` writes one JSONL row per layer, so a prefill or decode run can be
attributed stage by stage instead of only as a total. It changes no arithmetic, weights or
routing policy, and it is silent when unset.

Machine-readable evidence: [baseline JSON](../../../utilities/prefill-block/qwen38-performance-baseline.json).
The [production correctness baseline](qwen38-27b.md) remains separate.

## How the profiler works

| variable | effect |
|---|---|
| `OFLM_OPEN_PROFILE=<path>` | write a JSONL profile to `<path>` |
| `OFLM_OPEN_PROFILE_STEPS=<n>` | how many per-token `step()` calls to profile (default 8; `0` = block routes only) |

Rows are differences of the engine's existing `StepTiming` sampled at the layer
boundaries, plus one steady-clock read per boundary (`wall_ms` — `StepTiming::total_ms` is
written once per block, so a per-layer duration is the only column it cannot provide).
Hooks sit at the top of each schedule's layer loop, so the layer calls keep their source
shape.

Records: `header` (version, family, spec_hash, layers), `request` (what, tokens, blocks and
the totals), `layer` (what, kind, layer, `wall_ms` and every `StepTiming` column that layer
moved). `what` is `gemm-block`, `gemm-prompt` or the phase-neutral `step`.

## What each column means

| column | measured window |
|---|---|
| `wall_ms` | steady clock across the layer's own call — the column that ranks layers |
| `gemm_ms` | the layer's GEMM dispatches (`part0`) |
| `host_ms` | the layer's host stages (`part1`) |
| `per_token_ms` | per-token dispatches on the block routes |
| `lmhead_ms` | the tail (final norm + lm_head) |
| `prenorm_ms` | input RMSNorm |
| `gemm_tile_ms` | `tile_x` into the GEMM's tiled bf16 layout |
| `gemm_tr_ms` | `[N, T]` → `[T, N]` transpose of the GEMM output |
| `mid_ms` | the host half of attention or DeltaNet |
| `dn_conv_ms`, `dn_rule_ms` | inside `mid`: the DeltaNet conv/norm and the delta rule on S |
| `attn_ms` | inside `mid`: the attention host half |
| `tail_ms` | residual, post-attention norm, router |
| `shared_ms` | the shared expert (silu·up, gate, add) |
| `state_ms` | the state BO syncs |
| `sync_ms` | the GEMM globals' host↔device syncs |
| `dispatch_ms` | host-observed submit-to-completion intervals, **including queue residence** — these overlap under submit-ahead and are not device execution time |

`mid_ms` is inside `host_ms`; `dn_conv_ms`, `dn_rule_ms` and `attn_ms` are inside
`mid_ms`. Do not add a nested column to its parent.

## Drivers

```bash
source utilities/env.sh
utilities/prefill-block/build-cli.sh <outdir>

ironvenv/bin/python utilities/prefill-block/layer_profile.py \
  --cli <outdir>/open_qwen36_cli --route block layer-major --tokens 256

ironvenv/bin/python utilities/prefill-block/profile_overhead.py \
  --cli <outdir>/open_qwen36_cli --what decode --reps 5 --warmup 1
```

`layer_profile.py` validates the capture (missing/duplicate/out-of-order layers, misplaced
records, mismatched phases, nonfinite timings; every request must cover all declared
layers), forces and verifies the requested route, writes `result.json` + `layers.csv`, and
asserts three accounting consistencies. `profile_overhead.py` compares ON against OFF of the
same binary, alternating, excluding warm-up pairs, and requires every measured decode step
to have a complete 64-layer profile with identical generated tokens.

Both drivers hash the binary, model and kernel artefacts into the result. Files under
`Models/` and benchmark `runs/` are local evidence, not shipping assets.

## Measurements on one machine

The numbers below come from one box and describe that box. Any comparison is only valid
against another run of the same inputs, weights, kernels and runtime options.

Host: Ryzen AI 9 365, 91 GiB RAM, XDNA2 Strix. Runtime: XRT 2.26.0, amdxdna
2.26.0_20260817, firmware 1.1.2.64. NPU performance mode, CPU powersave governor.
Load average 0.42, 62 GiB available. Temperature and repeat-based variability not recorded.

| Observation | Recorded value | Limitation |
|---|---:|---|
| TTFT at 256 / 512 / 1024 prompt tokens | 38.37 / 73.36 / 141.93 s | Single observation per length |
| Decode loop at 40 / 300 prompt tokens | 2.074 / 2.056 tok/s | Per-token steps, prefill excluded |
| 256-token block, total | 35007.2 ms | One complete 64-layer capture |
| GEMM dispatch accounting | 25020.1 ms | Host-observed dispatch intervals |
| Host stage accounting | 6160.0 ms | Named windows, some nested |
| Activation tiling / output transpose | 3047.7 / 956.4 ms | Plausible host optimization targets |
| Not assigned to named top-level stages | approximately 3800.1 ms | Must remain visible in attribution |

The 96.5 ms outside layer walls **includes** the 27.1 ms LM head. It is not the
3.8 s unassigned to stage counters, and must not be added to the LM head again.

## Limits of these numbers

Recorded from one machine in one session: temperature and repeat-based variability were not
recorded, so an absolute figure here is evidence for this box, not a specification. Where a
comparison is quoted it is between two runs of the same binary with the same inputs.

Host tiling and output transpose are candidate targets for the next optimization PR, not
demonstrated speedups.

## Integrated performance reference

**BASELINE ACCEPTED** for performance experiments on this stack, not as a change to production defaults. Tested source: `5638ac817d91197f42d33ef1eaaabc5fd461ab36`. Upstream production `cc8003cf1180507fc25ef5b02998079293afcaa8` already includes Q4 GEMM DMA batching and host-fold split reuse. The local branch adds the reviewed interleaved attention accumulation and ordered AVX2 score implementations only. Evidence revisions `cb36a766`, `db83ac4f` and `b29733f0` describe the standalone attention acceptances; those timings are not part of this comparison.

| Optimization | Production / all-off control | Performance reference |
|---|---|---|
| [Q4 GEMM DMA batching](qwen38-q4-gemm-dma.md) | Batch 1 | Build ten T=256 high/low projection streams with `GQP_DMA_BATCH=4` and `GQP_BREUSE=0` |
| [Host-fold activation split deduplication](qwen38-host-fold-final-acceptance.md) | Unset | `OFLM_OPEN_FOLD_DEDUP_INPUT_SPLIT=1` |
| [Interleaved attention value accumulation](../../../open_kernels/designs/attn/attn_pair.h) | Unset | Build the full `ax` image with `ATTN_PAIR_PV_INTERLEAVE=1` in the audited export |
| [Ordered AVX2 host prefill attention](../../../src/open_qwen36/block_host.cpp) | Unset | `OFLM_OPEN_HOST_PREFILL_AVX2_SCORES=1` on the paired-KV path, head dimension 256, GCC/Clang x86-64 with AVX2 |

Both arms use one CLI executable, the same legacy local Q4NX weights, a manifest-v4 paired path, block-major 256-token prefill, NPU decode and capacity 8448. Of 93 runtime files only ten GEMM XCLBIN/instruction pairs, the `ax` XCLBIN and the manifest's `build_key` receipt differ. The `ax` instructions, manifest ABI, GEMM compute images and the other kernel sets are unchanged. The retained build audits bound GEMM compute buffer end at 61,448 B of 65,536 including the 4,096 B stack reservation, and maximum GEMM program text at 5,568 B. The changed attention program text is at most 13,840 B with unchanged allocation and stream layout. Both bundles require and passed a probe for 11 contexts. Firmware `NOAVAIL` (`0x2000003`) also affected the unchanged bundle during untimed application gating despite no visible owner. Both fresh unchanged-control qualification and all subsequent performance runs passed after context availability returned, without a manual reset.

**Machine and protocol.** 2026-12-05 UTC, Ryzen AI 9 365, 91 GiB RAM, XDNA2 Strix 6×8, Linux 7.0.0-44-generic, XRT 2.26.0 (`core`, `coreutil`, `driver_xdna` loaded from `/opt/xilinx/xrt/lib`), amdxdna 2.26.0_20260817, firmware 1.1.2.64. NPU default mode, ACPI balanced, CPU powersave, observed CPU mask 0–19. OpenMP requests 20-thread teams, passive wait, no dynamic teams or binding; maximum observed whole-process thread count 31 in every timed run. Sampled one-minute load 1.13–6.51 and system thermal sensor 61–73 °C, not NPU die temperature. Fresh-process greedy runs use the same token IDs, one excluded pair per depth, then six measured pairs with three in each order. Of 17 actual decode steps per run, the first is excluded from steady decode. Timing uses no layer-profile or state-capture instrumentation. The shared lock and owner checks guard each run. Intervals are descriptive 95% percentile bootstraps of the six independent pairs (100,000 resamples); no valid run was omitted or added.

| Real prompt tokens | Prefill s, control → optimized | Prefill tok/s | Paired saving s / % (95% interval) | Prefill wins/losses |
|---:|---:|---:|---:|---:|
| 256 | 29.721 → 28.091 | 8.61 → 9.11 | 1.383 / 4.65% (3.68–6.44%) | 6/0 |
| 1024 | 119.191 → 111.794 | 8.59 → 9.16 | 7.439 / 6.25% (5.86–8.62%) | 6/0 |
| 4096 | 515.953 → 461.276 | 7.94 → 8.88 | 54.774 / 10.62% (10.52–10.67%) | 6/0 |

| Real prompt tokens | Steady decode ms/step, control → optimized | Decode tok/s | Paired saving ms / % (95% interval) | Decode wins/losses |
|---:|---:|---:|---:|---:|
| 256 | 467.02 → 461.44 | 2.141 → 2.167 | 1.887 / 0.40% (-1.20% to 3.50%) | 4/2 |
| 1024 | 476.67 → 472.34 | 2.098 → 2.117 | 6.097 / 1.27% (0.20–2.10%) | 5/1 |
| 4096 | 554.19 → 542.70 | 1.804 → 1.843 | 12.113 / 2.18% (1.77–3.27%) | 6/0 |

| Real prompt tokens | Model load s | Launch-to-first-ID s | Resident-to-first-ID s | Peak RSS GiB | Peak HWM GiB |
|---:|---:|---:|---:|---:|---:|
| 256 | 7.05 → 7.25 | 36.798 → 35.320 | 29.726 → 28.097 | 33.012 → 33.075 | 33.230 → 33.230 |
| 1024 | 7.00 → 7.15 | 126.192 → 119.077 | 119.168 → 111.778 | 32.975 → 32.968 | 33.230 → 33.230 |
| 4096 | 6.90 → 6.85 | 522.890 → 468.227 | 515.922 → 461.273 | 32.730 → 33.149 | 33.230 → 33.230 |

Tables show arm medians and, where specified, medians of matched differences or ratios; they need not subtract to the same value. First-ID wall time is observed from flushed CLI output at nominal 100 ms polling and is not HTTP streaming TTFT. The 1024-token timing retains a load outlier. The worst paired median peak RSS increase is 0.60%; steady decode and process HWM pass the 2% regression limits at all depths. Process RSS/HWM exclude driver-owned memory.

**Numerical and application gates.** All-off matches the validated upstream control at 256 tokens across 85 binary captures and 18 IDs. All-on matches the same captures: 19 logits files, all valid KV rows on 16 attention layers, full convolution/recurrent state on 48 DeltaNet layers, one activation buffer and the position table. At 257 and 4095 tokens the 19 logits files and 18 IDs also match; state coverage is full valid KV at layers 3 and 63 and full convolution/recurrent buffers at layers 0 and 62 only. The latter case crosses position 4096 while generating. Resident A/B/A at 257/255/257 tokens matches all prompt logits and continuations across arms and repeats A exactly. The real application matches temperature-zero CLI output and the server's A/B/A responses, with padded block prefill confirmed in both. All 42 timed/warmup runs complete with exact matched greedy IDs. No all-layer long-context state, prompt depths beyond 4096, native Windows, AVX2-less inference or HTTP throughput claim is made.

Open-engine specs: **3078 passed, 47 skipped** (optional dependencies, unavailable model/kernel fixtures, manual-only hardware checks or obsolete catalogue cases; not measured). Settings regeneration and whitespace checks pass.

**Reproduction.** The ignored evidence root `Models/qwen38-27b/integrated-baseline-5638ac81` retains the frozen protocol, executable/model/bundle digests, application and state gates, XRT maps, process measurements, and paired summary. The model SHA-256 is `5f5c282ae81b63df34e5f9ce42c616d73b454691c4b8d253027b2e08a1fe3d84`; the standalone CLI SHA-256 is `5a5eab1aa929e12007debba45d5e1214815aabaa7e97757037a552d0fa043122`. The optimized bundle is staged using the [GEMM staging workflow](../../../utilities/q4-gemm/README.md) with the audited interleaved `ax` bundle as its base. For a fresh campaign use a sibling output root under `Models/qwen38-27b`, the same attested inputs, and fresh correctness and application gate captures. Qualify 11 contexts and unchanged control execution before running this from the repository root:

```bash
source utilities/env.sh
export PYTHONPATH=utilities/prefill-block OPENBLAS_NUM_THREADS=1
ironvenv/bin/python "$run/campaign.py" benchmark
ironvenv/bin/python "$run/summarize.py"
```

### Next-generation Q4 GEMM preparation

One separate instrumented optimized run at 256 tokens on the same host attributes **24.009 s of 28.035 s (85.6%)** to GEMM dispatch windows. That is host accounting, including wait, not exclusive NPU-active time. Start with the up/gate shape N=34,816, K=5,120, T=256 and both high/low streams. Compare the present 4×8 placement and 64×64×32 core tiles against a smaller output slab and a finite producer/consumer wavefront. Co-design packed Q4 sub-band delivery and vector dequantization with the matmul and drain schedule: reserve accumulator lifetime explicitly, leave room for prefetch, and model which activation and weight panels actually stay live. Keep ascending K accumulation, conversion/rounding and the four-product FP32 fold unchanged. Admit only schedules with proven memory banking, stack and register budgets, live BD capacity, and global FIFO credits through prologue, steady state, drain and reset.

Do not retry unbounded memory-tile activation replay: lowering can emit lock value 136 where the limit is 63. Core-local reuse adds pressure to a nearly full tile; prior paired FIFO placement fit 61,448 B only after removing prefetch/drain slack and did not prove global progress. Selective BF16 is 2 B/weight versus 0.625 B for the packed Q4 format before companion storage; it increases traffic and needs a context strategy. Incremental dequantization tuning returned sub-1% isolated gains, and the larger null-dequantization gain used numerically invalid output. These results rule out repeating those experiments unchanged.

The installed MLIR-AIE stack has [packet trace support](../../../third_party/mlir-aie/programming_examples/basic/event_trace/aie_trace.py), and the installed XAIE headers expose AIE2P core memory/stream/lock stall, DMA starvation/backpressure, timer and performance counter interfaces. Qualify trace on a tiny reference design with known work and backpressure before instrumenting GEMM, including trace routing/BD headroom and an untraced control. Direct counters through this XRT/driver configuration are **not measured**; the usual XRT partition report shows allocation, not stalls. Requested DMA bytes are not retired DRAM traffic. Use measured hardware events to choose between compute and delivery changes, and use the fully optimized reference above with the other opt-ins fixed for end-to-end comparisons.
