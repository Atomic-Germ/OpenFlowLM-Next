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

## Packed-Q4 FFN up/gate: architecture decision

**Selected: rotated broadcast with two 32-token slabs.** It halves array-wide weight conversions without increasing shim-requested bytes, row-group count or shim tasks. The figures in this section are the selection evidence; see [isolated acceptance](#rotated-broadcast-isolated-acceptance) for the linked and hardware results.

### Which control, and how much of prefill it represents

Measurements: 2026-12-05 UTC, Ryzen AI 9 365, 91 GiB, Strix AIE2P (8 columns × 4 compute rows plus shim and memory rows), Linux 7.0.0-44-generic, firmware 1.1.2.64, amdxdna 2.26.0_20260817, XRT 2.26.0, MLIR-AIE 1.4.2, Peano 21.0.0.2026080301+c9c5ecb7. NPU default mode, balanced platform, CPU powersave. Isolated pair-start load 4.30–6.01, system thermal sensors 53–71 °C (not NPU temperature). The two attribution runs started at load 5.31 / 1.39 and 70 / 60 °C respectively; they are separate single runs, not a paired timing comparison.

Tested source is `5638ac817d91197f42d33ef1eaaabc5fd461ab36`; the branch base `1055d12f` differs only in this report. Both 93-file bundles, the ten batch-four build receipts, sources, CLI, model, fixture and harness match the retained hashes. The optimized v4 manifest selects paired arithmetic, batch 4 without activation replay, the interleaved attention image and both host opt-ins from the integrated reference. The cooperative lock, empty `fuser` and partition reports, 11-context allocation probe, and actual unchanged high/low output gates precede timing. Eleven is a requirement, not a measured hardware maximum.

| Isolated control identity | SHA-256 |
|---|---|
| Manifest / harness | `93fdfc7008ffa5c0a22102bee22191abe9a1e9046c0bd70b92714266c4f11056` / `ca884513c91a0e07a783f8f2fd190c809bd2d71ac3ad6738b5729345db519ad6` |
| Up/gate high / low XCLBIN | `771b347e7b7860aee3c9f2284aeee8494c698ce6cef537b0ffcb222ea65da5f5` / `8cd040355768c134f78962635094caaa78672c90d2af38b76d34f7afa320569e` |
| Instructions, both roles | `17e4732c3c7cfdfcbb166512363ed509a62926642a367931e12977503dd58468` |

In the full CLI the high stream runs in the **shared** high context (`cb0e915c4ef3a84300fe05111fa7bc5f2662052da10cdc7167da1a133f9c4f74`); all 32 compute ELFs match the isolated high image. Low uses its own context. Live process maps in both harness and CLI match the integrated runtime under `/opt/xilinx/xrt/lib`: core `335c6df3ecd829b3d51040d61a73c1734388447fa5d4145f4a3f315a92081cd1`, coreutil `b533cdac5af5fa1c3d74a90f7c80d74d792f6a0ce2ccea171e8774444d6de478`, XDNA plugin `21991fefbaba9dc7f596af6f0c06b2091a88fd9e5dd60d6a934c1f9f8b179068`.

Both layer types fuse up and gate (2 × 17,408 outputs, K=5,120). Each of the 64 layers runs two input parts against each weight part per 256-token block. The unchanged CLI's **per-kernel** dispatch log confirms those counts; all layer records and the expected first ID are present. Times below are host submit/wait windows, not exclusive device time.

| Real tokens | Calls high / low | High / low, s | All GEMMs / prefill wall, s | Up/gate / all GEMMs | Up/gate / prefill |
|---:|---:|---:|---:|---:|---:|
| 256 | 128 / 128 | 5.225 / 5.579 | 23.785 / 27.791 | 45.42% | **38.87%** |
| 4096 | 2048 / 2048 | 84.671 / 90.142 | 383.240 / 466.184 | 45.61% | **37.50%** |

Up/gate is the largest shape at both depths. The integrated **85.6%** at 256 tokens (24.009 / 28.035 s) is for **all GEMMs**, not up/gate. The isolated benchmark uses the [packed fixture and FP64 references](../../../utilities/q4-gemm/fixtures.py), not model loading, BO synchronization or a context switch. Six balanced OFF/ON process pairs per companion, one excluded warm-up and ten timed dispatches per process; table entries are medians of process medians. Every final 8,912,896-float output matches its retained control byte-for-byte.

| Weight | Profiling OFF ms (range) | Snapshot ON ms | Median matched overhead | Independent rel_fro (limit 0.005) |
|---|---:|---:|---:|---:|
| High | **39.808** (39.499–40.835) | 41.483 | +3.92% | 0.001730 |
| Low | **42.704** (42.358–42.852) | 43.373 | +1.65% | 1.002e-7 |

### What profiling can establish on this stack

* **Packet trace and counters:** the [MLIR-AIE example](../../../third_party/mlir-aie/programming_examples/basic/event_trace/aie_trace.py) configures events, a trace route and a drain; the accepted IR has only tile-control packet sources, no trace port or buffer. Markers in the core code are not a recorder. The XCLBIN has partition and embedded kernel metadata, not `AIE_METADATA`. Separate high-control runs requesting XRT AIE trace and AIE profile each completed 11 dispatches, loaded no XDP plugin and emitted no events. The pinned install has no matching plugin directory; the system's 2.25 plugins were not mixed in. Event IDs in the XAIE headers do not establish observable instruction execution, synchronization timestamps or backpressure cycles. Packet completeness, overflow, clock alignment and **active packet-trace overhead are NOT MEASURED**. There is no exposed NPU perf PMU here; tracefs is inaccessible to this user.
* **Read-only hardware status works.** The installed management CLI reports partitions, not stalls. The [status reader](../../../utilities/q4-gemm/tile_status.cpp) calls the matching XRT library's AIE2 tile-report formatter. Per profiled process: two idle core snapshots after the verified warm-up, then 12 core, four memtile and four shim snapshots during ten dispatches; 9 ms between like busy queries. All requested snapshots cover all eight columns and expected rows. Host monotonic query brackets are ordered and inside the issued work window (0.97–8.25 ms/query across tile types). Tile classes are sampled separately, not synchronously. All observed DMA queue-status fields were `okay`; that is **not** a trace-loss detector. Transitions between samples are unobserved.
* **Bottleneck evidence:** withholding the next dispatch with the context resident produces `Enable + Lock_Stall_E` in **768/768** core observations. Under load, **4,079/4,608** show `Enable` with no reported stall bit, 414 lock stall and 115 memory stall. The no-stall fraction ranges from 83–98% high and 84–91% low across processes. DMA snapshots show running channels, lock acquisition waits and stream starvation, including output paths waiting for producers. One DMA status string can mask concurrent flags; “running” also appears while waiting for the next dispatch. PC/SP/LR read zero throughout. These observations favor **reducing core work**, not a claim that DRAM is saturated or that 88.5% of cycles are MACs. They cannot separate matmul, conversion, synchronization and idle into exclusive cycle shares. Use profiling **OFF** for the latency gate.

### Dataflow comparison, per product dispatch

The [accepted design](../../../open_kernels/designs/gemm_q4_prefill/gemm_q4_prefill.py) broadcasts a 64-row × 256-K packed band to eight token columns. Each core holds an FP32 output across 20 bands; per band it [dequantizes](../../../open_kernels/designs/gemm_q4_prefill/gemm_q4_dequant.h) four ascending K64 slices and calls the native BF16 4×8×8 matmul. Its 2×2 microkernel holds four accumulator blocks, not the whole output in registers: it loads/stores FP32 partials at each K64 boundary (5.70 GB logical core-local C reads+writes per dispatch). All alternatives below do the same 91.268 GFLOP of useful matrix work on 32 cores and eight memory tiles. All divide this shape exactly; short real prompts still use physical T=256.

| Quantity | Accepted | Narrow only | Rotated, two token slabs |
|---|---:|---:|---:|
| Compute tile (output rows × K × tokens) | 64×64×32 | 32×64×32 | 32×64×32, twice per decoded panel |
| Logical weight lanes × token lanes; row groups | 4×8; 136 | 4×8; 272 | 8×4; 136 |
| Shim bytes W / X / Y | 111,411,200 / 356,515,840 / 35,651,584 | 111,411,200 / 713,031,680 / 35,651,584 | same as accepted |
| Fill W / fill X / drain tasks | 544 / 1,088 / 1,088 | 1,088 / 2,176 / 2,176 | 1,088 / 544 / 1,088 |
| Four-visit batches; lowered shim BD writes | 34; 2,720 | 68; 5,440 | 34; 2,720 |
| Dequantized weight values across cores | 1,426,063,360 | 1,426,063,360 | 713,031,680 |
| Matmul calls per core | 10,880 | 21,760 | 21,760 |
| L1 bytes incl. stack; max L2 payload/column | 61,448; 94,208 | 36,872; 51,200 | 53,256; 92,160 |

**Why rotate.** Route W on the old four-consumer paths and X on the eight-consumer paths. One 5,120-byte native chunk covers 32 rows × 256 K; strided reads select the appropriate half of each existing chunk pair. One X packet holds two adjacent, already tiled K64×32 slabs. Dequantize once, run the two slabs serially and store them as one pair of independent 32×32 FP32 outputs. The joined stream is eight token strips of 32 rows × 32 tokens; a strided shim drain restores the original `[N,T]` layout. No persistent BF16 weights, activation replay, host repack or additional host fold. The host address check covers all 21,760 weight chunks, 640 input tiles per group and 278,528 output strips. Per-output K order, FP32 partial boundaries, BF16 round-to-nearest-even of both weight components, and `(WhXh + WhXl) + (WlXh + WlXl)` must remain byte-exact.

The cost moves **inside** the array: W bytes summed at receiving cores fall from 891 to 446 MB, but X rises from 1,426 to 2,852 MB. Fanout, not physical DRAM traffic, accounts for that difference. Each token broadcast must deliver 89.13 MB per dispatch (about 2.4 GB/s for a 37 ms high run). Two half-size matmul calls keep the same vector lane occupancy but add call/loop overhead. The narrow-only option has that overhead, twice the visits and no reduction in conversion work. The earlier batch-one null-dequantization ablation saved about 17% with **invalid output**. As a sensitivity calculation only: if conversion were 17% of time in both current roles, halving it would leave 8.5 percentage points before penalties; a three-point delivery/scheduling penalty would miss the screen. Neither premise is a device-cycle measurement.

K64 keeps the existing FP32 store/reload boundary and the activation packing. K32 would double those boundaries; K128 would have to reproduce the intermediate boundary and carry a larger operand. Neither addresses the replicated weight conversion. Keep the existing odd-nibble scale, FP32 dequant MAC, `Wh = BF16_RNE(W)` and `Wl = BF16_RNE(W − FP32(Wh))`. Permanently storing both BF16 parts costs 4 B/weight versus 0.625 B shared by both packed passes. Earlier loop-specialization gains below 1% do not meet the screen.

**Resource and progress checks:**

* All three descriptor-only sketches lower with batch four and queue checks enabled on the accepted shim/channel placement: at most 12 of 16 BDs per shim and four tasks per channel. The rotated schedule posts drains and independent fills, waits for all 32 drains in a batch, then reclaims descriptors. The core reserves **one paired C slot**, takes one W chunk, consumes/releases four X packets, releases W, and publishes C after 20 chunks. Depth two for **each** stream leaves a separate W/X prefetch slot and C drain slot. Each core consumes 20 W and 80 X packets and produces one C pair per visit; after 136 visits ring phases return to their starting parity. No cross-visit replay, large lock counts or release from a future dispatch is required. This is a credit budget, **not** a global liveness proof.
* Keep the existing six core locks/six endpoint BDs; model the same L2 join and multicast rings (up to 12 locks, 24 BDs/memtile, maxima 16/24 even and 12/24 odd IDs, up to six S2MM and three MM2S channels). Free/ready credits start at 2/0, operations use one credit. Do not retry lock value 136 (limit 63) or consume both slots as live accumulators. The selected resource-only bank sketch places all 328 buffers: L1 bank 0 holds the 4,096 B stack, two W chunks and 2,048 B nibble reservation; banks 1/2 hold two 8,192 B X/C slots respectively; bank 3 holds 4,096 B BF16 scratch and 8 B RTP. End 53,256/65,536 B. L2 separates C slots and ping/pong inputs across banks, end at most 209,920/524,288 B. Fit does not imply conflict-free concurrent DMA and compute.
* Accepted linked text is 4,784/5,568 B (high/low). Hash-matched dequant objects show 27/193 static vector stack accesses, not that many dynamic spills. Compile-only one-chunk helpers use 2,208/2,704 B text and compiler-reported frames of 64/1,088 B; both matmul tile sizes use 944 B vector routine text and a 64 B frame. The two calls run sequentially, not with eight simultaneously live accumulator blocks. No candidate worker was linked. Require all 32 final cores below the 16 KiB text limit, audited call-chain stack usage and actual address/BD/lock placement before any device trial.

### Isolated advancement gate

Hold all non-target work fixed. With `n` calls **per companion**, OFF medians `h,l` and prefill wall `P`, model the prefill saving as `η × n × (h+l) / P × isolated fractional reduction`. This does not credit improvements to context switches, host folds or other GEMMs. The isolated-time fractions are 38.00% / 36.25% at 256 / 4096. With **80% transfer to the critical path** (assumption), a 2% wall saving requires **6.58% / 6.90%** isolated; using the accepted uninstrumented median walls gives 6.65% / 6.82%. At 60% transfer the 4096-token requirement rises to 9.20%.

**Screen at ≥7.0% lower combined high+low latency** (about 76.74 ms versus 82.51 ms here). Use fresh matched controls, not this absolute time as a portable specification. Require eight balanced pairs per role, ≥7/8 combined wins, a paired 95% bootstrap lower bound above the 6.90% model minimum (resample pairs, not dispatches), and no companion regression. Before timing, compare complete outputs of all four products and the FP32 fold byte-for-byte, including the retained causal slots 7 and 135, inactive columns, and repeated buffer reuse; retain the independent numerical gates. Before execution, verify end-to-end credits through multicast, join, drain and next dispatch. Do not assume a twelfth context. **No full-model gain is measured for this candidate.**

**Reproduction.** Local evidence is under `Models/qwen38-27b/q4-arch-5638ac81-20261205` (identities, per-process conditions/maps/outputs, snapshot windows, per-block logs, descriptor and bank sketches, compiler objects). Use only complete captures with return code, maps, first ID and after-owner check; the incomplete long capture is not data. From the repository root, use a fresh sibling directory, with `xrt_src` pointing to the XRT checkout matching `e9db9ab15f10173f8d2fc93ff92ab4c7eb09d2e6`:

```bash
source utilities/env.sh
old=Models/qwen38-27b/q4-arch-5638ac81-20261205
new=$(mktemp -d Models/qwen38-27b/q4-arch-XXXXXX)
cp "$old"/{identity.json,measure.py,shim_sketch.py} "$new/"
mkdir "$new/control-high"; cp "$old/control-high/provenance.json" "$new/control-high/" # expected maps
c++ -std=c++17 -O2 -pthread -I"$xrt_src/build/Release/opt/xilinx/xrt/include" \
  -I"$xrt_src/src/runtime_src" -I"$xrt_src/src/runtime_src/core/include" \
  utilities/q4-gemm/tile_status.cpp -L/opt/xilinx/xrt/lib -Wl,-rpath,/opt/xilinx/xrt/lib \
  -l:libxrt_coreutil.so.2 -o "$new/status_reader"
# First qualify the unchanged 11 contexts under the lock as for the integrated reference.
OPENBLAS_NUM_THREADS=1 ironvenv/bin/python "$new/measure.py" xdp
OPENBLAS_NUM_THREADS=1 ironvenv/bin/python "$new/measure.py" isolated
for n in 256 4096; do ironvenv/bin/python "$new/measure.py" attribution "$n" "profile-$n" || break; done
ironvenv/bin/python "$new/shim_sketch.py"    # compile-only, no device access
```

## Rotated broadcast: isolated acceptance

**ADVANCE TO FULL-MODEL ACCEPTANCE**, after independent review of the isolated result. Both roles pass the linked resource, exact-output, repeated-dispatch and isolated latency gates. Implementation: `87420f0f`. The default design rebuilds to the same instructions and loaded payloads as the batch-four control in both roles. No model integration, default change or full-model timing is part of this trial.

### Dataflow and hardware limits

The [private design](../../../open_kernels/designs/gemm_q4_prefill/rotated_broadcast.py) uses 8 weight lanes × 4 token lanes. Each visit covers 256 output rows. The shim selects one native 5,120-byte chunk per K256 band per weight lane, striding over the other half of the packed pair. Each K64 activation packet carries two adjacent, already-tiled 32-token slabs; a four-way W fanout and eight-way X fanout each use the accepted circuit topology. Every core consumes 20 W chunks and 80 paired X packets per visit. It converts each panel once, executes two sequential native BF16/FP32 matmuls against the same scratch, and keeps independent FP32 C slots for the slabs within one paired buffer. Both outputs retain ascending K and the original store/reload at K64. The memory-tile join drains slab pairs from four producers; the shim writes eight disjoint token strips into the original `[N,T]` buffer. This shape has no partial compute tiles or partial DMA batch; real-prompt padding is still carried as part of physical T=256.

| Per product dispatch, either weight role | Batch-four control | Rotated |
|---|---:|---:|
| Dequantized weight values across 32 cores | 1,426,063,360 | 713,031,680 |
| Shim-requested W / X / Y bytes | 111,411,200 / 356,515,840 / 35,651,584 | same |
| W / X bytes delivered at receiving cores | 891,289,600 / 1,426,063,360 | 445,644,800 / 2,852,126,720 |
| Shim W fills / X fills / Y drains | 544 / 1,088 / 1,088 | 1,088 / 544 / 1,088 |
| Programmed shim BDs / max simultaneously live per shim | 2,720 / 12 of 16 | 2,720 / 12 of 16 |

These are descriptor and endpoint byte counts, not retired DRAM traffic. The final [audit](../../../utilities/q4-gemm/audit_rotated.py) reproduces the serialized shim instructions bytewise and checks the linked artifacts, addresses, circuits, BD rings, locks and worker order in both roles. Actual L1 payload plus the unchanged 4,096-byte stack is 53,256 B; the bank-aware high-water address is 61,440 B of 65,536. Banks 0–3 respectively contain the stack/C0/nibble reservation, C1/W0/RTP, X0/W1, and X1/BF16 scratch. The busiest memory tile has 92,160 B of payload, and the maximum allocated address end is 332,800 B of 524,288 across banks 0–5. The 32 linked cores have at most 4,800 B (high) and 5,296 B (low) of 16 KiB program text. Conservative sums of positive stack adjustments are 448 / 1,472 B; linked stack accesses stay inside their frames. The fused conversion has 0 / 48 static vector stack accesses for high/low (not dynamic spill counts); neither matmul holds both slabs' accumulators live. The linked slab adapter calls the same native routine twice with unchanged W and +4,096-byte X and C offsets. The low conversion retains FP32 subtraction of the rounded high component and BF16 round-to-nearest-even.

**Progress and reset.** Each core has six endpoint BDs and six locks; a memory tile has at most 24 BDs (max 16/24 even and 12/24 odd IDs) and 12 locks. Packets occupy one ping/pong slot at every endpoint; the join has independent credits for each of its four producer segments. Free/ready credits start at 2/0 and all transfer operations consume or return one. For the earliest unfinished panel, earlier input slots are released in FIFO order; either its own packet can reach all destinations or some destination has earlier enabled work. W and X use separate ordered circuits, so waiting for X while holding W does not require the next W. If C blocks a visit, a posted drain can retire the oldest completed C segment without waiting for a later visit to produce output. The runtime posts independent fills and drains for four visits, then awaits all 32 drain tokens before reusing any shim BD; all inputs for those visits have been consumed. The 136 visits leave even W/X/C ring phases and balanced credits; the worker reads the next dispatch's band count after the runtime writes it and the first W slot arrives. This uses neither memtile activation replay nor reduced FIFO depth: there is no replay counter, no credit above two, and one C slot remains available for drain while its peer is computed.

**Shared context.** The rotated stream is not compatible with the original high image's FIFO/RTP layout. The five high geometries instead compile to byte-identical loaded core/configuration payloads and the same kernel ABI, enabling one replacement shared high image with five geometry-specific instruction streams. The target low image uses its existing dedicated slot and other low images can remain unchanged. The accepted bundle and the allocation-only probe replacing those two images each open 11 contexts under the cooperative lock. Non-target rotated high streams are compile-only, not numerical or performance passes. A reviewed full-model experiment must use their matching streams and validate their outputs; substituting only the target's high stream into the original shared image is invalid.

### Numerical and performance gates

The unchanged integrated images with batch four qualified first. The untimed trial completed 36 dispatches across 12 processes with no candidate retry. It compares all 8,912,896 FP32 values per product against unchanged controls, including two captured placements (slots 7 and 135), all four products, inactive columns and the complete original `(WhXh + WhXl) + (WlXh + WlXl)` fold. The latter also matches the retained independent FP32-input/exact-weight gate. Random high/low relative Frobenius errors are 0.001730 / 1.002e-7; independent halfway-rounding/cancellation fixtures are 0.003149 / 0.000691, below the unchanged 0.005 limit. Both roles pass distinct-input A/B/A with one resident weight/input/output allocation, poisoned complete output and a 256-byte untouched guard.

Open-engine specs: 3,086 passed, 47 skipped (not measured).

**Host and protocol.** 2026-12-10 UTC, Ryzen AI 9 365, 91 GiB RAM, XDNA2 Strix 8×4 compute array, Linux 7.0.0-44-generic, firmware 1.1.2.64, amdxdna 2.26.0_20260817, MLIR-AIE 1.4.2 and Peano 21.0.0.2026080301+c9c5ecb7. Every process maps the three matching XRT 2.26.0 libraries under `/opt/xilinx/xrt/lib`, with the same hashes as the integrated reference. NPU default mode, balanced platform, CPU powersave, affinity 0–19. Per-process start load 1.37–1.52, system thermal sensors 49–58 °C (not NPU die temperature). The [trial driver](../../../utilities/q4-gemm/rotated_trial.py) freezes one excluded process pair per role, then eight fresh matched process pairs per role (four of each order). Each process excludes one warm-up dispatch and times ten with profiling off, the same buffers and fixture. All 396 dispatches complete; the last complete output in each process is exact. Times include host submit-to-completion but exclude allocation, sync and context switch. Intervals are descriptive 95% percentile bootstraps of the eight independent matched pair blocks (100,000 resamples).

| Weight role | Control → rotated (ms) | Median paired saving, ms (95% interval) | Median paired saving, % (95% interval) | Wins/losses |
|---|---:|---:|---:|---:|
| High | 39.947 → 36.809 | 3.161 (3.064–3.248) | 7.92% (7.67–8.16%) | 8/0 |
| Low | 42.712 → 37.510 | 5.246 (5.071–5.433) | 12.27% (11.88–12.74%) | 8/0 |
| Combined | 82.624 → 74.261 | 8.456 (8.199–8.607) | **10.22% (9.93–10.40%)** | **8/0** |

Arm medians need not subtract to the median paired difference. Production invokes each companion 128 times per 256-token block, so combine the high and low process medians within each paired block before computing its saving. The 4096-token attribution implies a 36.25% isolated-time share using the historical OFF latencies and equal role counts; at 80% assumed critical-path transfer, `2% / (0.3625 × 0.8) = 6.90%`. That is a model assumption, not a threshold change or a measured wall benefit. The isolated result clears both the frozen 7.0% point gate and the lower-bound gate; full-model prefill remains **NOT MEASURED**.

### Reproduction

Raw evidence is ignored under `Models/qwen38-27b/q4-rotated-20261210/v4` (both build and audit receipts, compile-only high compatibility, 11-slot probe, validation and frozen timing). The target high/low XCLBIN SHA-256 values are `1f6d9e96852678ca203a7631dc48eacf68fb8b9f9c7bf5fae67a12b24c5b3e68` and `e679c4820c37d8e26b2bca9de2958410bbf402cd2fec3b75b94fc5e54af1fc1a`; both instruction buffers hash to `91a9e12d48d772af2dbba03b25d66bf2c999ab2eaedc3de66876b40c881444f4`. Use fresh directories, the pinned retained control and fixture files, and the same runtime. From the tree:

```bash
source utilities/env.sh
export OPENBLAS_NUM_THREADS=1
base=Models/qwen38-27b/integrated-baseline-5638ac81
run=$(mktemp -d Models/qwen38-27b/q4-rotated-XXXXXX)
tool=utilities/q4-gemm
py=ironvenv/bin/python
ref=$base/optimized-kernels/gemm_n34816_k5120/final.prj/input_with_addresses.mlir
for role in high low; do
  extra=(); [[ $role == high ]] || extra=(--low)
  "$py" "$tool/build.py" --rotated "${extra[@]}" --n 34816 --k 5120 --batch 4 --out "$run/$role" || break
  "$py" "$tool/audit_rotated.py" --build "$run/$role" --reference "$ref" --out "$run/audit-$role" || break
done
```

Qualify the unchanged 11 contexts as above. For the allocation-only candidate probe, change only the `gemm` and `gemm_n34816_k5120_low` XCLBIN paths in the retained `optimized-contexts.cfg`, and run the pinned harness under the shared lock; require `DONE runs=0` and 11 allocations. For the compile-only shared-high check, build N/K 5120/6144, 5120/17408, 14336/5120 and 16384/5120 with the same high options; compare the three `final.prj/cdo_main` payloads to the target high. Do not load their instructions for this trial. After the linked audit and unchanged-control probe:

```bash
args=(--build "$run" --audit-high "$run/audit-high/audit.json"
      --audit-low "$run/audit-low/audit.json" --out "$run/trial")
"$py" "$tool/rotated_trial.py" validate "${args[@]}" &&
  "$py" "$tool/rotated_trial.py" time "${args[@]}"
```

## Rotated broadcast: shared high-image acceptance

All four non-target streams clear the frozen gate on the quieter independent
repeat. The higher-load campaign fails the down-stream interval gate. The
campaigns are not pooled; see [full-model acceptance](#rotated-broadcast-full-model-acceptance)
for the subsequent controlled model comparison.

The [compatibility driver](../../../utilities/q4-gemm/rotated_compat.py) audits
the linked instructions and packaged CDO partition, qualifies the unchanged 11
contexts, then dispatches the four actual production geometries through one
shared high image per arm. Each campaign completes 24 untimed dispatches:
all 12 candidate buffers are byte-exact to control, including cross-shape
transitions, distinct-slab A/B/A and guarded output writeback. The independent
FP64 oracle's worst relative Frobenius error is 0.001698 (limit 0.005).
The 93 reference runtime files and unaffected low-weight stream hashes match.

**Protocol and host.** 2026-12-10 UTC, same Ryzen AI 9 365 / Strix, firmware 1.1.2.64,
XRT 2.26.0 library hashes and CPU affinity 0–19 in both campaigns. Per shape:
one excluded process pair, then six balanced matched process pairs, each with
one excluded dispatch and ten profiled-off measurements; the final buffers
match in all processes. Both the paired median and the 95% paired bootstrap
lower bound (100,000 resamples) must be at least −2%. The higher-load campaign
starts processes at one-minute load 8.75–11.29 and system sensors 71–72 °C;
the quieter repeat at 20:21 UTC starts at 1.56–2.55 and 59–65 °C. These are
system sensors, not NPU temperature. No competing NPU owner is observed;
load and temperature differences do not isolate the cause of the variance.

| Campaign / non-target high stream (N × K) | Control → rotated (ms) | Median paired saving, ms / % | 95% interval | Wins/losses |
|---|---:|---:|---:|---:|
| Higher load: 5,120 × 6,144 | 11.129 → 10.236 | 0.869 / 7.82% | 7.45–8.29% | 6/0 |
| Higher load: 5,120 × 17,408 | 28.722 → 27.299 | 1.355 / 4.70% | **−3.46% to 7.09%** | 5/1 |
| Higher load: 14,336 × 5,120 | 25.310 → 23.771 | 1.489 / 5.89% | 5.27–7.24% | 6/0 |
| Higher load: 16,384 × 5,120 | 28.027 → 26.367 | 1.889 / 6.71% | 3.26–10.17% | 6/0 |
| Quieter: 5,120 × 6,144 | 7.025 → 6.496 | 0.542 / 7.71% | 6.62–8.69% | 6/0 |
| Quieter: 5,120 × 17,408 | 19.626 → 18.085 | 1.542 / 7.85% | 7.80–7.93% | 6/0 |
| Quieter: 14,336 × 5,120 | 16.345 → 15.075 | 1.270 / 7.77% | 7.65–8.77% | 6/0 |
| Quieter: 16,384 × 5,120 | 18.656 → 17.218 | 1.429 / 7.66% | 6.79–7.84% | 6/0 |

All pairs are retained, including the higher-load down stream's unfavorable
25.452 → 27.440 ms pair. Neither run stages a full-model bundle or measures the
64-layer CLI/HTTP, state or 256/1024/4096 gates. Production defaults, the
candidate algorithm and the integrated reference are unchanged. Both focused
GEMM suites pass 131 tests and settings regeneration matches the registry.

**Reproduction.** The two frozen protocols, logs and artifact hashes are under
the ignored `Models/qwen38-27b/q4-rotated-full-20261210` (`compat-v2` and
`compat-quiet-repeat`). With an idle NPU and the retained build and fixtures:

```bash
source utilities/env.sh
run=$(mktemp -d Models/qwen38-27b/q4-rotated-compat-XXXXXX)
OPENBLAS_NUM_THREADS=1 ironvenv/bin/python utilities/q4-gemm/rotated_compat.py \
  --build Models/qwen38-27b/q4-rotated-20261210/v4 --out "$run/compat"
```

## Rotated broadcast: full-model acceptance

**MERGE CANDIDATE, opt-in and OFF by default.** Against the fully optimized
`5638ac817d91197f42d33ef1eaaabc5fd461ab36` reference, the tested 4096-token
prefill saves **24.511 s / 5.27%** at the paired median (8/8 wins; 95% interval
4.81–5.49%), above the frozen 2% gate. Both short workloads, decode, process
memory, exact numerical gates, and actual application routes pass.

### Integration and coverage

Select the staged bundle explicitly with the native CLI's `--kernels` or the
application's `OFLM_OPEN_KERNELS_DIR`; neither default changes. In the 93-file
runtime inventory only eight hashes differ: five high GEMM instruction
streams, their shared high XCLBIN, and the target up/gate low instruction
stream and XCLBIN. The manifest, all other low streams, attention and DeltaNet
images, executables and weights are identical. Both arms use batch four,
interleaved attention value accumulation, deduplicated host input split and
ordered AVX2 host prefill scores. The rotated dataflow is unchanged from the
isolated trial. Both bundles open 11 contexts under the cooperative lock.

The 64-layer block-major CLI matches the retained optimized reference exactly:

- **256 real tokens:** 85 binary captures (19 logit vectors, all valid KV rows
  of 16 attention layers, full convolution/recurrent buffers of 48 DeltaNet
  layers, one activation buffer and the position table), and all 18 IDs.
- **257 and 4095 real tokens:** 23 binary captures per length (19 logits and
  state of layers 0, 3, 62 and 63), plus all 18 IDs. State is **sampled**: the
  selected KV buffers cover all valid rows, the selected DeltaNet buffers are
  complete. The 4095-token case crosses position 4096 during decode.
- Resident A/B/A at 257/255/257 tokens matches the retained full prompt logits
  and greedy IDs and reproduces A exactly. The actual CLI's padded block
  request and HTTP server's three distinct-prompt A/B/A responses match across
  arms. This checks application correctness, not HTTP throughput.

### Fixed performance campaign

2026-12-10 21:28 to 2026-12-11 00:39 UTC, Ryzen AI 9 365, 91 GiB RAM, XDNA2
Strix, Linux 7.0.0-44-generic, firmware 1.1.2.64, amdxdna 2.26.0_20260817.
All 46 launches map the same three pinned XRT 2.26.0 libraries under
`/opt/xilinx/xrt/lib`. NPU default mode, balanced platform, CPU powersave,
affinity 0–19; 20-thread OpenMP teams, passive waits, no dynamic teams or
binding. Start load 0.54–3.93, two-second CPU busy 1.91–9.25%, available RAM
63.53–67.01 GiB and system sensors 50–66 °C, not NPU die temperature. Sampled
pre-launch CPU frequencies span 0.623–3.565 GHz; policies are unchanged.

The launch envelope requires an idle NPU under lock, ≥35 GiB available RAM,
load ≤4, CPU busy ≤25%, system sensors ≤80 °C and ≤12 °C between matched
starts when available. Pre-launch waiting is bounded to ten minutes; 11
launches wait. No completed run is dropped when load rises during or after
inference (end samples reach 7.32). One excluded warm-up pair per depth,
then 6/6/8 independent pairs with equal ordering, profiling off. Every run
produces the same 18 greedy IDs as its pinned optimized reference. The first
of 17 genuine generated steps is excluded; the other 16 form each decode
sample. Intervals are descriptive 95% percentile bootstraps of the independent
pairs (100,000 resamples). Arm medians need not subtract to the median paired
difference.

| Prompt tokens | Prefill s, control → rotated | Prefill tok/s | Paired saving s / % (95% percent interval) | Wins/losses |
|---:|---:|---:|---:|---:|
| 256 | 28.181 → 26.711 | 9.08 → 9.58 | 1.493 / 5.29% (4.93–5.62%) | 6/0 |
| 1024 | 112.652 → 106.675 | 9.09 → 9.60 | 6.013 / 5.33% (5.07–5.45%) | 6/0 |
| 4096 | 465.270 → 440.837 | 8.80 → 9.29 | **24.511 / 5.27% (4.81–5.49%)** | **8/0** |

| Prompt tokens | Decode ms/step, control → rotated | Decode tok/s | Paired saving % (95% interval) / wins–losses | Peak RSS GiB | Peak HWM GiB |
|---:|---:|---:|---:|---:|---:|
| 256 | 454.48 → 455.98 | 2.200 → 2.193 | −0.24% (−0.84 to 0.02%) / 1–5 | 33.147 → 33.144 | 33.230 → 33.231 |
| 1024 | 471.78 → 475.40 | 2.120 → 2.104 | −1.03% (−1.33 to 1.07%) / 2–4 | 32.924 → 33.128 | 33.231 → 33.230 |
| 4096 | 543.30 → 543.53 | 1.841 → 1.840 | 0.19% (−1.21 to 1.06%) / 4–4 | 32.925 → 33.065 | 33.230 → 33.230 |

Worst paired median growth is 1.03% for decode, <0.006% for RSS and <0.001%
for HWM, within the 2% limits. Loading is separate from prefill (primary
medians 6.55 → 6.45 s); observed primary launch-to-first-ID is 471.825 →
447.381 s at nominal 100 ms polling, not HTTP TTFT. Driver-owned NPU memory
is **UNKNOWN**; the 11-context allocation and stable completion are measured,
not an estimate of device memory. Results cover this host and stack only.

Open-engine specs: **3,091 passed, 47 skipped** (optional dependencies, model
fixtures, manual-only gates or obsolete catalogue cases; not measured).
Settings regeneration matches the registry and the runtime source is unchanged.

### Conditional workload opportunity

Untimed production dispatch logs for 4095 real tokens confirm 16 physical
blocks in both arms. Multiply measured isolated **absolute** paired savings
by those calls, not by aggregate GEMM percentages:

| Affected stream | Calls in 16 blocks | Isolated paired saving | Weighted saving |
|---|---:|---:|---:|
| 34,816 × 5,120 up/gate, high + low | 2,048 each | 8.456 ms per high/low pair | 17.317 s |
| 5,120 × 6,144 high | 2,048 | 0.542 ms | 1.110 s |
| 5,120 × 17,408 down high | 2,048 | 1.542 ms | 3.158 s |
| 14,336 × 5,120 high | 512 | 1.270 ms | 0.650 s |
| 16,384 × 5,120 high | 1,536 | 1.429 ms | 2.195 s |

The 24.430 s sum (including 7.112 s outside up/gate) corresponds to 5.25%
of the fresh 4096-token control median if all savings transfer to the critical
path, or 4.20% at 80% transfer. These are conditional estimates. The measured
5.27% end-to-end gain comes only from the fixed model campaign.

### Reproduction

The [campaign driver](../../../utilities/q4-gemm/rotated_full.py) uses the
retained integrated reference and quieter compatibility receipts. Raw evidence,
both artifact inventories, actual library maps, and paired captures are under
the ignored `Models/qwen38-27b/q4-rotated-full-20261210/full-v4`, with the
attested short and long state receipts linked from the same directory. With
an idle device, a fresh output directory and the retained build tree:

```bash
source utilities/env.sh
export OPENBLAS_NUM_THREADS=1
base=Models/qwen38-27b/q4-rotated-full-20261210
run=$(mktemp -d Models/qwen38-27b/q4-rotated-acceptance-XXXXXX)/run
py=ironvenv/bin/python
driver=utilities/q4-gemm/rotated_full.py
"$py" "$driver" prepare --out "$run" \
  --build Models/qwen38-27b/q4-rotated-20261210/v4 \
  --compatibility "$base/compat-quiet-repeat" &&
  "$py" "$driver" validate --out "$run" && "$py" "$driver" time --out "$run"
```
