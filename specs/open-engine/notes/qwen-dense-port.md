# Dense Qwen GGUF port notes

- Select projection packing from the actual GGUF inventory. The selected Qwen3.5
  Q4_K_S files contain Q5_K projections. On the compact four-bit path, the
  affine Q4_K codes and scale pairs can be copied into the pool without
  requantization. On Qwen3-0.6B this moved 510-position mean KL against llama.cpp
  CPU from 0.121 to 0.046 nats. The partial improvement warrants a separate check
  for the remaining Q5_K projections and the output head.
- Record both exact-token parity and retrieval. On the Qwen3-0.6B near-capacity
  fixture, NPU and CPU matched all 12 output IDs after 32,756 input tokens and
  both missed the inserted key. Add prompts that the reference can answer when
  using retrieval to qualify an engine route.
- The historical Qwen3 prefill path combined BFP16 projections, causal flash
  attention, and on-device Q/K preparation. Make a same-GGUF quality comparison
  before changing the default. Measure cached-prefix prefill separately because
  the whole-prefix stream operates from position zero.
- For Phlegm development benchmarks, confirm the bridge's selected route in
  `runtime.reference.prefill_route`. `block` requests block-major. `auto` can
  choose layer-major when the engine reports it available.
- For a per-layer diagnostic profile, invoke the native CLI or bridge
  directly. Phlegm's reference launcher removes inherited `OFLM_*` and
  `OMP_*` tuning switches. Setting `OFLM_OPEN_PROFILE` in the server shell
  therefore produced no JSONL for the 4B HTTP run.
- The `attn_fa256` two-group topology need not be tied to two KV heads.
  For four KV heads, assign contiguous query heads to each group and select
  the KV column from the query head's GQA index on each pass. Recheck the KV
  row stride against the GGUF view and validate all stream tiers together.
- The two-pass Q4 representation of Q8 projections dominated 2B's 4K prefill.
  Keep a control with that pack when evaluating the existing single-pass BF16
  GEMM. Qwen3.5 GGUF `q35_bf16` packs need manifest version 3, including when the
  parent manifest uses split Q4 and stays at version 2.
  On the compact 4B and 9B views, keep the affine Q4 values when evaluating
  BF16 so the comparison isolates the GEMM and the added weight traffic.
- At 262K, Phlegm's internal JSON token-ID array can exceed the reference
  bridge request cap even when the public HTTP text body fits. Tie the internal
  cap to the loaded context capacity and rebuild both executables from the same
  bridge source to preserve adapter provenance.
- On Windows, Phlegm's lock can outlive a terminated server. Its
  dead-owner check uses `/proc`, so a stale lock can delay the next
  run even after Arbiter grants the NPU. Read the sentinel's PID,
  take the device reservation and verify the process is gone before
  archiving the sentinel. Then use the normal shared lock for the retry.
- For per-layer Phlegm serving diagnostics, set `PHLEGM_NPU_PROFILE_DIR`
  to an existing directory with the profiling adapter. It supplies an
  individual JSONL file per bridge load and traces up to 128 token steps.
  Both dense layer-major routes now emit prefill rows. Decode's legacy
  `host_ms` includes waits on the NPU, and `dispatch_ms` can sum overlapping
  intervals. Use wall time and do not use those counters as CPU time or NPU
  utilization.
- Qwen3-0.6B's four-row verifier exceeded the 16,384 B program budget at
  attention row blocking 4 (17,072 B). The row-blocking-1 variant compiled.
  Measure greedy parity and acceptance with the GGUF Q8 head before considering
  the verifier for serving.
- For compact Q4 two-row verification, a whole FFN activation table per row
  exceeds the wide models' main-core budget. The segmented down candidate
  keeps both rows' partials resident and traverses the original pool by K
  slice across bands. Keep the first/last flags over the full band so the
  inner GEMV keeps its existing accumulation order and final row permutation.
- Before tuning Qwen3-0.6B decode arithmetic, check whether the GGUF view's
  decode manifest enables per-core KV windows. F-0323 and F-0311 explain the
  existing stream optimization and its measurement controls. Test the depth
  slope and production prompt parity separately, since a seek-only sweep has
  the right KV size and synthetic values.
- Measure capacity and recall separately. The 2B bridge served all 262,144
  tokens with a one-token answer budget, but the answer began `The` rather
  than returning the key. The 4B returned the key on the same fixture at 32K.
  Use the tracked multi-depth probe with a full answer budget and the
  same-GGUF CPU reference when qualifying recall. Reserve generation space
  within the native window and pin token IDs to avoid attributing a template
  difference or a truncated answer to the engine.
- Windows Modern Standby interrupted the initial 9B native-window serve.
  The returned token count and end-key answer establish capacity and recall
  for that fixture. Discard the interrupted elapsed time for performance
  comparison. Subsequent long runs request idle-sleep inhibition for the
  duration of the active request and record kernel power events with the
  response. [Windows execution state](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate).
- Allow a complete reasoning response when qualifying field separation.
  The Qwen3-0.6B greedy probe exhausted 384 tokens while still inside the
  thinking block, then returned the correct final answer with a 1,024-token
  budget.
- Qwen3.5's vision tower uses a 32-pixel patch/merge factor for the pinned
  projectors. A 224×224 fixture therefore yields 49 image tokens. The
  Inkling image-span calculation in Phlegm uses a different patch/merge
  factor. The Qwen path needs its own geometry before templated prompt
  expansion.
- For Qwen3.5 video, pair frames at the projector input and repeat the last
  frame when needed. The reference puts the group timestamp before a separate
  vision-delimited video token run. Feed one group per tower call to match
  its per-group vision attention. Keep the original video token ID for the
  decoder's M-RoPE preparation. [Reference video patching](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)
  and [vision attention spans](https://github.com/huggingface/transformers/blob/main/src/transformers/vision_utils.py).
- The existing fused AVX-512 DeltaNet recurrence matched the scalar path
  on MSVC but gave overlapping timings in a 9B-shaped host diagnostic.
  Keep the established Windows route and use the full application profile
  to decide where to spend further effort.
- The 4B native BF16 bridge reached 47.51 GiB of host resident memory in
  the near-full-window probe. Sample both process working set and the
  process-correlated adapter counter. Their scopes differ. The two dense
  FFN projections share the GEMM context, so gating and consuming a
  bounded activation window does not force a switch to another image.
  Measure full logits and wall time across a partial FFN window before
  making a release claim for this change.
- Resolve program kernel names through the active GGUF manifest view.
  Dense Qwen3.5 block GEMMs exist in that view. A legacy manifest lookup
  failed on all three models at the first FFN call.
- The corrected decode sweep puts the schedule close to its dispatch
  replay at 32K. Qwen3.5 `ax` accounts for 130–280 ms per step at that
  point. Use the existing null-attention probe to isolate DMA before
  changing arithmetic. `xdna2-notes` R-0012 links per-head KV windows in
  F-0203 and F-0311. The gated block-only path already exists for the
  35B. The original Qwen3.5 verification stream used one-row
  attention. Evaluate blocked decode with its matching verifier and
  exact speculative parity before changing the production bundle.
  The [decode probe summarizer](../../../benchmarks/reference/qwen_dense/summarize_decode_null.py)
  checks instruction hashes, transfer sizes and dispatch counts across
  the four arms. It reports attention and end-to-end step savings
  at matching decode positions and rejects standby or power-mode changes.
  The queued null-attention export was checked against the pinned
  GGUF manifests before compilation. With `ATTN_NULL=1`, both recipes
  retain the kernel descriptor and image path. Each target context
  contains one stream, `dx` on 0.6B and `ax` on 9B, so the probe rebuild
  covers the complete image.
  The completed alternating hardware check matched instruction hashes,
  transfer counts and sizes for 0.6B and 9B. At position 32,512,
  skipping attention arithmetic removed 156.75 ms per step on 0.6B
  and 171.4 ms on 9B. About 109 and 216 ms respectively remain with
  the rest of the existing schedule. Both the attention computation
  and the remaining transfers warrant work at depth.
- The pinned 0.6B has 16 query heads, eight KV heads and head width
  128. The grouped-attention experiment gives each of the eight KV
  heads one core for its two query heads. Two neighboring KV heads
  share each of four DMA streams. Both grouped score and value paths
  already index the right half of a pair with `attn_kvh(h0) - attn_kvb(h0)`.
  The prototype uses the existing two-head joint scorer and verified
  all 16 head mappings in software. A compiler build, same-GGUF
  numerical checks and matched long-context timing remain open.
- On the pinned Qwen3.5 GGUF specs, all three `ax` variants use four
  attention cores, 256-wide heads, BF16 KV and one row per step. The
  existing `kv_slices` helper yields one KV head per slice and indices
  `[0, 0, 1, 1]` on 2B and `[0, 1, 2, 3]` on 4B and 9B. Sharing duplicate
  slices would require two or four reader streams, each moving 1,024 bytes
  per cached position. `ax.py` binds the weight producers across shim
  columns 0–7 and the other input producers to columns 0–2. Columns
  3–7 are the static candidates for the extra input streams. Placement and
  buffer budgets still need compiler checks. The existing `ATTN_KVS`
  compile guard requires a block width greater than one. The scalar
  attention loop already indexes a local KV slice, and its new-position
  helper accepts a whole row and offsets into that slice. This makes a
  one-row slice experiment worth testing with the existing two-row MTP
  verifier. The measured benefit remains open.
  The host address patcher accepts synthetic one-row streams with the
  2B and 4B/9B geometries. The native C++ fixture verified exact slice
  offsets, transfer lengths and total KV bytes through position 262,143.
  The source-isolated prototype adds the matching reader and opts only
  the GGUF `ax` stream into the change. It describes two placeholder rows
  so the compiler retains the shim descriptor's outer stride. The host
  patcher reads this length as two rows, then sizes the walk in one-row
  units. The CPU fixture verified both shapes through position 262,143.
  The emitted descriptor must retain a 128-word contiguous slice, two
  planes per row and the original row stride. Check those fields and
  the assigned shim columns before running the image on the NPU.
- Check the latency left after the attention improvement. At 32,512,
  `ax` takes 72–79% of serial replay on Qwen3.5-2B/4B/9B. Other
  dispatches still total 49.87, 70.89 and 109.70 ms. DeltaNet layers
  dominate that remainder. The pinned checkpoints all expose Q6_K head
  weights, even the two with tied embeddings. The opt-in experiment
  uses the existing Q6_K packer and switches the two-row MTP head along
  with the greedy head, since they share the packed head buffer. Q6_K
  retains the checkpoint's weights and cuts packed head bytes by 22%.
  Compiler and device evidence are pending.
- A block DeltaNet kernel can keep the recurrent state on the compute
  tiles by partitioning each value head across its output columns.
  All three pinned specs have 128-wide key and value heads. The 64 KiB
  FP32 head state fits as two 32 KiB column slices that each see all
  128 key rows. Each slice can update its own state and compute its own
  output columns in key-row order. A float32 software fixture retained
  identical output and state bits for the two-way split, including a
  nonzero state carried across a partial block boundary. This establishes
  the data dependency and layout. The existing device kernel uses split
  BF16 products and needs a separate numerical comparison.
  2B has 16 value heads, and 4B and 9B have 32. With up to 32 compute
  tiles, two tiles per head would process the 32-head case in two waves.
  For a 256-token block, reading and writing state once per head moves
  2 MiB on 2B or 4 MiB on 4B and 9B. Calling the current two-read,
  one-write state stream for each token would move 768 or 1,536 MiB of
  state respectively. These are transfer counts from geometry. The gated
  output norm still needs the joined 128-column output. Measure a
  one-head, two-tile harness before choosing a block schedule, and include
  input packing, transfers, the output norm and context switches.
- The Phlegm v0.1.0 benchmark frontend requires the exact reference
  adapter source from the tag. The tagged adapter uses protocol 1. The
  frontend also sends canonical Windows verbatim paths. Normalize the
  native separators after joining a manifest-relative path, since
  `ag_pv1024/insts.bin` and its xclbin exist but mixed separators under
  a verbatim root fail the filesystem check. The Windows C++ fixture
  reproduced the failure and confirmed both files with native separators.
- A llama.cpp build linked with Vulkan can allocate a GPU compute buffer
  even when `n_gpu_layers` is zero. For a CPU oracle, supply an empty
  device list, disable operator and KV offload, and inspect the startup
  log. On the 4B likelihood fixture, the CPU reference then reproduced
  all 128 scored log-probabilities across a 4,032-token prefix split.

- On Qwen3-0.6B, grouping two query heads on each sliced-KV attention
  core kept the fused decode ABI and matched the existing logits through
  a 32,756-token prefix. The joint-tree scorer build cut the 32K
  synthetic step from 266.10 to 136.45 ms with the same reported
  transfers. In the separate grouped DMA diagnostic, the 32K full
  step was 1.25× the transfer time. Shallow decode was slightly
  slower. Run the application on the rebuilt stream at the end of
  the port. The production default reproduced the old answer at
  32,704 uncached HTTP prompt tokens.

- A single 128-wide Qwen3.5 DeltaNet head fit a Float32 state and a
  256-token recurrent scan in 58,624 B of local data including stack.
  The device output and state were bit identical across a 128-token
  split, and the independent Float64 oracle agreed within 4.71e-5.
  Model integration still needs to account for head staging and
  state transfers before comparing with the host implementation.

- Fusing the host FFN transpose with the residual addition preserved
  all measured logits. It removed logical scratch traffic but changed
  4K prefill wall time by about −2.0%, +0.4% and +0.3% in size order.
  The 2B difference was close to its control spread. Keep the existing
  release path and prioritize DeltaNet and attention over this copy.

- The gated 256-wide AX block-only path normally enables a tree scorer
  that assumes four heads per core. Qwen3.5-2B has two. Its two- and
  four-row builds compiled with the generic block scorer using 13,728
  and 14,720 B of program memory. Supply the scalar AX manifest's
  `rb` field to the existing runtime pad patch. Export both scalar
  AX and its matching two-row verifier for application qualification.
  Their attention block widths must agree for exact verifier rollback.
  Pair application comparisons under the same reservation when a
  rebuild crosses driver revisions. The first tagged 4B candidate
  measured faster decode and lower prefill than the previous capture.
  In the matched sequence both candidate decode samples improved.
  The prefill results fell within a wide control spread. An isolated
  prefill-stage repeat reproduced the first-token logits exactly
  with similar total times. Keep stage profiles and application
  intervals distinct when attributing the difference.

- For dense Qwen3.5 GGUF, compare prefill weight bindings with the
  existing decode layout before allocating another model-sized copy.
  The compact Q4 GEMMs use the same contiguous weight bands. Windows
  XRT sub-buffers can bind the page-aligned regions as-is. Keep the
  copy for the 4B linear output projection, which starts 2,048 bytes
  into a page. For Q8, the existing GEMM splits each projection into two
  Q4 passes. A single-pass device prototype used the resident Q8 tiles
  and matched a BF16 GEMM bit for bit on the 2B down-projection shape.
  Its 20 KiB weight element fit with a depth-one compute FIFO. The
  full model also matched the checked logits and used 2.56 GiB less
  RAM at native cache allocation. Prefill took 15% longer on those
  short prompts, with the same host time. The on-device dequantization
  and weight FIFO remain candidates for profiling before a rollout.

Model, bundle, commands, and numerical evidence are recorded in the
[dense Qwen production audit](../plans/qwen-dense-production-bar.md).
