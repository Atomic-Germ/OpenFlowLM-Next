# Qwen3-0.6B and Qwen3.5 dense production bar

The scope is Qwen3-0.6B and Qwen3.5-2B, 4B, and 9B. Use one pinned Unsloth GGUF
per size for the release measurements, with the corresponding mmproj for Qwen3.5.
The model cards give native capacities of 32,768 and 262,144 tokens respectively.
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B),
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B),
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B).

| Model | Initial GGUF candidate | Context |
|---|---|---:|
| Qwen3-0.6B | [Unsloth Q4_K_S](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) | 32,768 |
| Qwen3.5-2B | [Unsloth Q4_K_S with MTP](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF/tree/e05864f8066d874d5f85aaff007ae57a2a7d1efe) | 262,144 |
| Qwen3.5-4B | [Unsloth Q4_K_S with MTP](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF/tree/86835bf9949e4d14d6860f7910b1340ad4f271a9) | 262,144 |
| Qwen3.5-9B | [Unsloth Q4_K_S with MTP](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/tree/9716a636ee4bddc3fed678220b7a33dd2a4160ae) | 262,144 |

## Production bar

| Gate | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|---|---|
| Block prefill with release GGUF | NPU smoke at 300 and 4,097, schedule parity passes | NPU block smoke at 300 passes | Combined set: NPU block prefill at 300 and 2,100 tokens, with bit-identical logits to broadcast across 32 subsequent greedy tokens | Combined set: NPU block prefill at 300 and 2,100 tokens, with bit-identical logits to broadcast across 32 subsequent greedy tokens |
| Profiled prefill and decode | Live 4K profile and grouped NPU curve through 32K. Vulkan decode 2.16× faster at 32K | Live 4K profile and matched release curve through 32K. Four-row candidate cuts the synthetic NPU step by 18.7% at 32K | Live 4K profile. Combined Linux replay goes from 84.2 ms at position 0 to 134.5 ms at 32,512 (213 ms on broadcast, 1.23× its stream floor). The hi/lo attention walk remains compute-bound | Live 4K profile. Combined Linux replay goes from 129.5 ms at position 0 to 179.6 ms at 32,512 (267 ms on broadcast, 1.20× its stream floor). The attention walk remains compute-bound |
| Native context through serving | Rebuilt grouped default serves at 32,768 and reproduces all three codes from 32,704 uncached prompt tokens | Corrected bundle serves 262,144 and recalls all three codes from 262,112 prompt tokens | Exact 130,528-token recall on the combined Linux set (634 s). Earlier Linux set recalled all keys at 261,600 tokens (1,790 s) | Exact 32,736-token recall on the combined Linux set (192 s). Earlier Linux set recalled all keys at 130,528 and 261,600 tokens (969 and 2,430 s) |
| Device coverage and host costs | Prefill host stages and decode overhead measured | Prefill host stages, decode overhead and host vision cost measured | NPU language projections and decode. Host prefill preparation, DeltaNet recurrence and decode overhead profiled. Native Linux CLI host image tower 183–220 ms per 224×224 image | NPU language projections and decode. Host prefill preparation, DeltaNet recurrence and decode overhead profiled. Native Linux CLI host image tower 412–417 ms per 224×224 image
| Speculative decoding | Four-row lookup passes Phlegm parity, 0.93–1.47× on sliced KV; opt-in | Both-order MTP parity passes, 0.96–1.14×; opt-in | **Prompt lookup by default**. Combined set selects 2- or 4-row verify per cycle. All four CLI prompt pairs matched output. Code copy 85 → 59 ms/token, text copy 85 → 42 ms/token. MTP opt-in | **Prompt lookup by default**. Combined set selects 2- or 4-row verify per cycle. All four CLI prompt pairs matched output. Code copy 131 → 91 ms/token, text copy 131 → 68 ms/token. MTP opt-in |
| GGUF pack, numerical and quality gates | Same-GGUF wider check +0.60% fresh and −0.61% cached PPL | −0.13% fresh and −1.42% cached | Unsloth Q4_K_S. Combined verify and block-to-decode exactness pass. Earlier same-GGUF check: −0.81% fresh and +3.39% cached PPL against CPU | Unsloth Q4_K_S. Combined verify and block-to-decode exactness pass. Earlier same-GGUF check: +0.46% fresh and −0.73% cached PPL against CPU |
| Phlegm run, serve and bench | Rebuilt grouped default passes short run, HTTP serve and tagged v0.1.0 benchmark validation at 512–4,096 | Short run and HTTP serve pass, tagged v0.1.0 benchmark validated at 512–4,096 | Combined Linux CLI and streamed HTTP smoke pass. Development bench at 512–4,096: 302.43–335.71 prefill / 10.93–11.63 decode tok/s. 32K bridge trial: 290.63 prefill / 7.32 decode tok/s | Combined Linux CLI and streamed HTTP smoke pass. Development bench at 512–4,096: 170.47–183.34 prefill / 7.32–7.63 decode tok/s. 32K bridge trial: 170.57 prefill / 5.53 decode tok/s
| Model features in Phlegm | Reasoning and tool round trip pass | Reasoning, tool round trip, PNG/JPEG/WebP and timestamped video pass | Reasoning and tools passed on the earlier Linux build. Combined Linux HTTP rejects still images and ignores timestamped frames. Earlier Windows media adapter passed the image and video checks | Reasoning and tools passed on the earlier Linux build. Combined Linux HTTP rejects still images and ignores timestamped frames. Earlier Windows media adapter passed the image and video checks

The 4B and 9B rows use the [combined Linux results](#linux-update-2026-12-07-the-verify-set-and-the-decode-at-depth-set-combined)
where available. Decode replay ran on a shared Strix Halo at the default NPU
power mode. Both attempts at a quiet replay were flagged as noisy for each
model. The earlier Linux HTTP comparison labeled lookup ran plain decode
in both arms.

The Qwen3 and Qwen3.5 family results in [spec.md](../spec.md) establish earlier NPU
execution. The [0.6B export validation](../issue-212-validation.md) also records the
complete native kernel export and a shared-context decode parity check. Those runs
predate the selected weights, full-context serving and the release benchmark matrix.

The candidate decode programs fuse each Qwen3-0.6B layer into `dx` and
each Qwen3.5 layer into `lx` or `ax`, according to its attention type.
The final norm and output head remain separate dispatches. Block prefill
schedules projection and attention kernels with host preparation and
tail work. The Qwen3.5 prefill path also runs the DeltaNet recurrence
on the host.

## Offline results

- The focused dense GGUF recipe regression suite passed 13 tests after
  the active kernel-map fix. It covered flash tiers and model geometry,
  BF16 prefill, the 0.6B lookup route, and the Qwen3.5 verification and
  rollback allocators. `git diff --check` passed.
- The 32,768-token Qwen3-0.6B GGUF manifest declares the dense block route with
  Q/K normalization and 4,096-key score/PV dispatch tiers. The tier describes a
  dispatch window and the manifest declares the full 32,768-token context.
- At context capacity 262,144, all three Qwen3.5 candidate manifests reuse their
  decode contexts, pool offsets and block programs. The manifest tests check
  per-head Q/gate separation and the padded 16-head DeltaNet alpha operator.
  The GGUF quantization test covers the MTP layer boundary.
- The focused Qwen3, Qwen3.5 and Qwen3.6-MoE GGUF and spec-derivation suite passed
  86 tests with one catalogue-related skip. The added dense GGUF derivation check
  uses the actual tensor index to distinguish full attention, DeltaNet and the
  MTP tail, even when the header lacks an explicit MTP depth.

## Pinned weight and build observations

All four initial GGUF downloads completed. The source inventories show Q5_K
projections mixed with Q4_K, including the DeltaNet output projection on every
linear layer of the three Qwen3.5 models. Each Qwen3.5 GGUF contains a Q8_0 MTP
input projection and F32 input and shared-head norms.

| Model | Q5_K target projections | `model.gguf` SHA-256 |
|---|---:|---|
| Qwen3-0.6B | 7 | `3e5495288a45c7891d32afeb4e7a1ed58a9a22fab83f8903b561204a89aae363` |
| Qwen3.5-2B | 25 | `cef9242bf2d89bd9973189ceefcf190a4b2819ba59f0b49632e136ef0c1114bc` |
| Qwen3.5-4B | 32 | `ad89d1b4281574b0ebd110b579370ac23da4d5505f4ce3b5134e4e0d8b1df457` |
| Qwen3.5-9B | 32 | `8870a76668f73457fc109e1564d0ba9ed7b3fc23e552227ee062618831f9c9d2` |

The Qwen3.5 packer now reads Q5_K projections. The Windows native `GGUF-PACK`
suite passed, including comparison of the resulting Q8 half-tiles against the
independent GGUF row decoder. Q5_K triggers the existing all-Q8 policy on the
three Qwen3.5 candidates. The 4B and 9B manifests stop at unvalidated Q8 GEMV
widths of 2,560 and 12,288 respectively. Unsloth Q4_0 is a separate 4B candidate.
The 9B baseline deliberately uses `OPEN_KERNELS_FORCE_Q4_1=1`, which preserves
the Q4_K codes in the four-bit pool and requantizes the Q5_K projections. It still
needs a same-GGUF quality comparison before choosing the 9B release route.

The 0.6B build exported the 32,768-context bundle on the native Windows
toolchain, mlir-aie 1.4.2 and Peano `21.0.0.2026080301+c9c5ecb7`. The base `dx`
and `dx_attn` each use 16,160 bytes of the 16,384-byte program budget at their
fullest core. The archived Granite diagnostic executable refused manifest
version 7. A source build from this worktree completed with the version 7
reader and passed the native manifest, pool, block host and speculative lookup
tests.

## Qwen3-0.6B NPU smoke

The source-built engine loaded all 28 layers from Q4_K_S with a 32,768-token
allocation on the Windows NPU. With the 12-token prompt `The capital of France
is Paris. The capital of Germany is`, the same-GGUF llama.cpp CPU run matched
all eight greedy IDs, beginning `19846, 13, 576, 6722`. The NPU reported 21 ms per
decode step over the seven measured steps. The 32,768 allocation and the short
prefill do not exercise the end of the context.

On a 300-token fixed-ID prompt that ends with a 44-row partial block, sequential,
block-major and opt-in layer-major produced the same eight greedy IDs. The eight
block-major and layer-major logit rows matched bit for bit over the real vocabulary.
Sequential-to-block correlations ranged from 0.99995708 to 0.99998100. The
diagnostic prefill times were 4,127 ms sequential, 2,440 ms block-major and
1,315 ms layer-major. These runs shared the machine with compiler activity and
are not clean benchmark measurements.

Across the first 4,096-key tile boundary, block-major and opt-in layer-major
again matched all eight complete logit payloads after 4,097 input tokens.
The diagnostic times were 20,324 ms block-major and 16,543 ms layer-major.
The previous Strix Point result in `xdna2-notes` F-0323 is much faster at 4K
under a different route and power mode. That source used BFP16 projections and
`dit_fa` with on-device Q/K normalization and RoPE. The relevant historical
commits are available locally as `e700a89c`, `04cb1c3b` and `f400d006`. A fresh
GGUF port needs independent quality gates and a cached-prefix fallback before
those historical numbers can inform a release benchmark.

Evidence under `.plans/qwen-dense-artifacts/`: `qwen3-0.6b-decode-current.log`
(SHA-256 `c530608de30a7d55fd1ecb99c4092c1b2db82fc119690831a11ef0fda95384f9`),
`qwen3-0.6b-300-{seq,block,layer}.log` and their `_t0.bin` through `_t7.bin`
captures. Bundle `kernels/qwen3-0.6b-32768/manifest.json` SHA-256
`a55a431f4b6b6a135a8cd31dadae6a4868f8cfb76985e49967d5409942ffe49`.

On the same Q4_K_S GGUF, two 512-token llama.cpp CPU perplexity blocks gave 510
scored positions for a fixed-trajectory comparison. The baseline NPU layer-major
route scored perplexity 28.034 versus 25.860 on CPU (+8.4%), mean KL divergence
0.12073 nats, and 79.6% top-token agreement. The baseline captures were made
during overlapping activity and are used only for the numerical comparison.
The dense `std_perm_gguf` loader now preserves original Q4_K codes and maps
the affine scales into the existing pool format. The native pack test compares
both pool formats with independent GGUF row decoding. On the same two blocks,
mean KL decreased to 0.04647 nats, top-token agreement rose to 86.7%, and
perplexity fell to 27.345 (+5.7% relative to CPU). The Q5_K projections still
use four-bit requantization. Baseline scores are in `Qwen3-0.6B-c512-score.json`
and corrected scores in `Qwen3-0.6B-c512-exact-q4k-score.json` (SHA-256
`af7d140eec45d7356d4537164e86304f8f6353c16cf3159ebc863a71b86b1e79`).

The 32,756-input-token run produced the same 12 greedy token IDs as llama.cpp
CPU and reached the 32,768-token context limit. Both models missed the midpoint
needle and returned `**Default Alive or Default Dead?**` followed by `**October`.
The NPU diagnostic prefill took 1,149.7 seconds and subsequent decode averaged
506 ms per token. The run overlapped other activity. Use it as a capacity and
fixed-sequence parity result. Evidence is `qwen3-0.6b-32756-needle.log` (SHA-256
`281e302a79ee9c4283f25f986e9f4d8ff654005f3d5c4a1058dfe5ee8cf664ab`) and
`qwen3-0.6b-32756-needle.cpu.json` (SHA-256
`e059003b9c50486ba90669ebb32d7ed1bdbd0146503d41824ba1a2c301130b45`).

With `DENSE_QWEN_FLASH_LONG=1`, the 16,384- and 32,768-row streams compiled at
10,688 of 16,384 B core program memory. The 32,768 stream keeps the large KV
count in the middle DMA dimension. The long-stream bundle's manifest SHA-256
is `8fcc2db2b4dc11c0c45cbf6bbb46e26ea78104302044e34cd49f023f4d490740`.
Phlegm `/v1/completions` with `--prefill-route auto` and this bundle served the
same 32,756 input IDs and 12 output tokens in 43.05 s end to end. The response
text matched the same-GGUF llama.cpp output, including the missed needle. The
HTTP result proves capacity through the application, and successful retrieval
at multiple depths remains open. Evidence is
`Qwen3-0.6B-native-context-serve.response.json` (SHA-256
`0486eb921fea3f423259e400008931f9db2b0f44858d9c1a1f50d0abee63d555`).

The current GGUF decode image uses whole-row KV broadcast and direct shim
weight fills. The XDNA2 notes F-0323 and F-0311 give separate prior evidence
for improving Qwen3-0.6B and reducing KV growth with per-core windows. The
GGUF candidate uses the existing `ATTN_KVSLICE=1`, `DX_WRING=16` and
`DX_WORDER=1` build knobs. It uses four KV streams with four rows per block
and keeps the Q8 output head. The comparison sweeps positions 0, 1K, 4K, 8K,
16K and near 32K in alternating order. The seek sweep uses synthetic KV and
establishes timing by window size. A separate 4,097-token prompt provides live
decode logits for parity. The prior stack's rates do not qualify this build.
The `dx` image compiled at 15,872 B of program memory, leaving 512 B.
The candidate manifest SHA-256 is
`8ed5c249f6fe2b40819485692740e5c86b703a7ad1aee53b36f6852eab9f23ac`.
The GGUF pack, tail and layer programs match the control, and the Q8 head
and native-window prompt flash kernel binaries are byte-identical.
The live-prompt comparison matched all eight logit tensors byte for byte
after 4,097 prompt tokens. Under an exclusive Arbiter hold, the three
alternating rounds after warmup produced the following median step timings.
Each measurement comes from the same-context submit-ahead schedule.

| KV position | Broadcast ms/token | Per-core windows ms/token | Median paired speedup |
|---:|---:|---:|---:|
| 0 | 14.9 | 14.3 | 1.04× |
| 1,024 | 30.3 | 22.2 | 1.37× |
| 4,096 | 76.7 | 46.6 | 1.65× |
| 8,192 | 138.8 | 79.4 | 1.75× |
| 16,384 | 259.9 | 142.5 | 1.82× |
| 32,736 | 503.8 | 268.4 | 1.88× |

The position-zero controls varied by at most 0.1 ms within each arm. The
near-32K timings still use synthetic KV, with live parity measured at 4K.
The timing CSV `qwen3-0.6b-kvslice/decode-samples.csv` has SHA-256
`acf01fc52e3e939bbd071a537935d3a8930ee103745d6f90ce9a34f0806f387c`.
Application benchmarking of the candidate is queued. The combined bundle
`qwen3-0.6b-native-sliced-lookup-32768` adds the four-row verifier to that
decoder and keeps the same native-window prefill. All 68 referenced binary
artifacts match their pinned sliced/lookup donors. Its manifest SHA-256 is
`9385b34cb30a3c7415b50a30793c34c4ae8afe18f5cd7d8e0897a887d1fc751b`.
The next lookup comparison uses this bundle for both arms, so the speedup
is relative to the faster plain decoder.

An opt-in fresh-prefix `dit_fa` route reads Qwen3's existing KV layout and
applies causal attention in one dispatch per layer for tiers through 8,192.
Cached prefixes and larger prompts use the score and value products. The
complete Windows export used at most 10,688 of 16,384 bytes of core program
memory across all five tiers. The opt-in bundle manifest SHA-256 is
`93786451eaab0a15ac20270100bc3bed880ffaf95122fe8f576b6175a12fb1d5`.
The initial implementation prepares Q/K and RoPE on the host as in the
existing staged route. The first flash run with the same Q4 projections
scored mean KL 0.05441 nats, 86.9% top agreement and perplexity 27.277 versus
25.860 on CPU. The identical-bundle flash-off control repeated the corrected
Q4 result. The BFP16-projection variant with flash scored mean KL 0.02006
nats, 93.5% top agreement and perplexity 25.770. Those likelihood comparisons
cover the 512-row tier. At 4,097 input tokens the 8,192-row stream dispatched
once per layer and the BFP16 route prefilled in 4.06 seconds. In the two-turn
test the first turn dispatched flash 28 times and the cached turn used the
existing score and value products. These are diagnostic times. The three
arms and fixed-prefix captures are under `qwen-dense-artifacts/qwen-prompt-flash`.
On the cached turn, the lean flash-on and flash-off arms matched all eight
generated IDs. BFP16 matched the first five and then diverged on this fixture.

The Phlegm 0.1.0 development report confirmed `layer-major` and `fast` on the
AMD Ryzen AI 9 HX PRO 370 Windows 26200 NPU, driver 32.0.20102.3930, NPU
Performance mode. It recorded one warmup and three measured runs per length,
with 32 output tokens. These are development measurements. The 2B export was
active during part of this series.

| Input tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 920.97 | 39.63 |
| 1,024 | 1,040.46 | 30.43 |
| 2,048 | 1,213.68 | 20.90 |
| 4,096 | 1,223.86 | 12.67 |

`Qwen3-0.6B-layer-major-phlegm-bench-v1.json` SHA-256
`ab87c0ea11e748db7b2cb8197a8faefa1c16a3c7a6f4f94954e29945403774e4`.

## Qwen3.5-2B NPU smoke

The native bundle compiled at capacity 262,144. Its linear and full decode cores
used at most 14,720 and 13,536 bytes of the 16,384-byte program budget respectively.
At runtime capacity 8,192, the pinned Q4_K_S GGUF loaded into the Q8 projection
pools. The 12-token short continuation matched the llama.cpp CPU answer and token
sequence `19241, 13, 561, 6511, 314, 14898, 369, 21047`. Decode took 64 ms per step
over the seven measured steps. The 300-token run used stage-major DeltaNet/full
attention block prefill, completed in 1,800 ms, and generated eight more tokens.

Evidence under `.plans/qwen-dense-artifacts/`: `qwen35-2b-decode.log`
(SHA-256 `887a60dfa8d57c5cca09d288aa7f2c3123438ee49f7b5c91f708983aad8f0cc0`),
`qwen35-2b-300-block.log` (SHA-256 `3129e5cec478c17978354abdd782951ef368073b4d1b8f6e82f0e9b0756ced55`),
and bundle manifest SHA-256 `ea552293a006a731964a76ed15b072be9a69157463455289d7652ede47fd24c6`.
The dense MTP probe uses the pre-output-norm target state, as in llama.cpp's
dense `qwen35` graph. On one short fixed prompt and a greedy continuation,
it matched 25 of 31 scored 2B tokens, 27 of 31 for 4B, and 26 of 31 for 9B.
The compact 4-bit and Q8 bundles do not carry the existing merged ternary
verifier. The drafter still needs a quant-compatible verifier, target-logit
and rollback parity, and end-to-end speed measurements. See
`Qwen3.5-{2B,4B,9B}-mtp-accept.log`.
The acceptance probe now separates target-step, draft-with-logits, and
prompt-warm costs. For a draft accepted with probability `p`, a two-row
verifier must fit within `(1 + p) * target_step - draft - p * catch_up`
before counting commit and target-state readback. Prompt-warm timing samples
the no-logit operation used for catch-up. The short-prefix 48-token matrix
produced these verifier budgets, in milliseconds per two-row pass:

| Model | Ordinary text | Code | Copy-heavy |
|---|---:|---:|---:|
| Qwen3.5-2B | 92.8 (29/47) | 101.7 (36/47) | 120.4 (47/47) |
| Qwen3.5-4B | 139.8 (35/47) | 161.6 (44/47) | 164.1 (45/47) |
| Qwen3.5-9B | 228.4 (39/47) | 235.8 (43/47) | 238.4 (46/47) |

Parentheses give hits over scored draft tokens. The measured target, draft and
warm timings are in `qwen-mtp-cost/{2B,4B,9B}-{ordinary,code,copy}.log`.
These are estimates for designing the verifier. End-to-end MTP speed is open.

The opt-in 2B verifier uses the native Q8 decode projections and sends each
weight band once for both tokens, including the dense FFN. It writes
DeltaNet outputs to separate recurrent slots so the verify commit can keep
either prefix. The first build needed 69,376 B of local data memory per main
core, beyond the 65,536 B limit. The paired preparation only acquires one
activation element at a time, so reducing that FIFO to one element saves
4,096 B. The revised linear, full-attention, and Q8 head images compiled
with 14,000, 13,648, and 2,896 B of program memory respectively, against
the 16,384 B limit. First allocation diagnostics are in
`qwen35-2b-verify-first-l1.log`. The bundle manifest SHA-256 is
`10d0f5c6d6db02fde009fec9ecc52c370b70e6231a8ef4657ae8f525440a8b6c`
(`kernels/qwen35-2b-verify-262144/manifest.json`). The NPU runtime passed all
18 rollback cycles across ordinary, code, and copy prompts, including both
one-row and two-row commits. Compared logits were bitwise equal. A separate
48-token greedy comparison emitted identical tokens in all three workloads.

| 2B NPU CLI diagnostic | Plain ms/token | MTP ms/token | Speedup | Verify cycles using both rows |
|---|---:|---:|---:|---:|
| Ordinary | 71.5 | 65.1 | 1.10× | 17/30 |
| Code | 64.3 | 56.2 | 1.14× | 21/27 |
| Copy | 70.8 | 49.5 | 1.43× | 24/24 |

Logs are `Qwen3.5-2B-verify-{ordinary,code,copy}.log` and
`Qwen3.5-2B-mtp-{ordinary,code,copy}.log`. The first Phlegm HTTP A/B
preserved output and token counts across ordinary text, code and copying.
Median elapsed times were 3.868 to 3.680 s, 4.022 to 3.642 s and 3.891
to 3.572 s respectively, or 1.05×, 1.10× and 1.09×. Each median uses
three requests after a warmup. Off ran first. The reverse order and
exclusive timing remain open. The off and MTP response SHA-256 values are
`af0358214403ee44b8db2da44423dbd3e3ab744c79af4a3e9701d71200811cf9`
and `d4cd998121e2a5ef96c28006976d81854c03eaa5565b0cf80dc5e25b588eea88`.

The 4B/9B compact Q4 verifier candidates tile the FFN down input in pieces
of 3,072 values. Each main core holds two 4,096-value activation tables
(9,216 B each) and 2,560 B (4B) or 4,096 B (9B) of partial output. The
original 9,216- and 12,288-value tables would take 20,736 and 27,648 B per
row. The down stream traverses one 122,880 B segment of each band in each
pass. A host offset check covered all eight cores and matched the ordinary
decode chunk order for every band and row half. The first and last tile
flags operate across the complete band, including the final row permutation.
The manifest regression checks preserve the decode pack and verify state slots
for all three sizes. All three 4B streams compiled. Linear attention, full
attention and the head used 15,424, 13,984 and 3,088 B of program memory
respectively. The 4B manifest SHA-256 is
`1a3d58f20c5016ce947f97e802b338083f22322a3045c21fd5e718009cbc5bdb`.
The 9B streams also compiled at 14,928, 13,984 and 2,336 B of program
memory. The 9B manifest SHA-256 is
`96bb226a2662e7f9985ecf4213f82bea0ec90c1538e4d076b968e3ef105aa612`.
For each size, all 18 NPU rollback cycles passed bitwise comparison, and
the three 48-token greedy sequences matched the corresponding plain decode.

| Model | Workload | Plain ms/token | MTP ms/token | Speedup | Verify cycles using both rows |
|---|---|---:|---:|---:|---:|
| 4B | Ordinary | 93.3 | 84.5 | 1.10× | 19/28 |
| 4B | Code | 93.8 | 72.6 | 1.29× | 24/24 |
| 4B | Copy | 94.8 | 70.3 | 1.35× | 23/25 |
| 9B | Ordinary | 146.8 | 106.1 | 1.38× | 22/25 |
| 9B | Code | 145.6 | 107.1 | 1.36× | 22/25 |
| 9B | Copy | 141.1 | 96.7 | 1.46× | 24/24 |

The CLI diagnostics are `Qwen3.5-{4B,9B}-verify-{ordinary,code,copy}.log` and
`Qwen3.5-{4B,9B}-mtp-{ordinary,code,copy}.log`. XRT reported falling back to
host buffer copies on Windows. The first Phlegm HTTP comparisons matched
the generated text, finish reasons and token counts for each paired
repetition. The 9B code fixture had a different cold completion in both
arms, followed by the same completion in all measured repetitions.
The stderr traces recorded 222 and 234 successful two-row passes on 4B
and 9B respectively.

| Model | Workload | Off median s | MTP median s | Speedup |
|---|---|---:|---:|---:|
| 4B | Ordinary | 8.536 | 5.043 | 1.69× |
| 4B | Code | 5.318 | 4.693 | 1.13× |
| 4B | Copy | 5.531 | 5.216 | 1.06× |
| 9B | Ordinary | 8.701 | 7.207 | 1.21× |
| 9B | Code | 8.702 | 6.975 | 1.25× |
| 9B | Copy | 8.806 | 7.239 | 1.22× |

Each median uses three requests after a warmup with off first. Use these
as diagnostics. The exclusive both-order comparison is queued against
the combined native bundles. Response files
`Qwen3.5-4B-phlegm-mtp-control-{off,mtp}.response.json` have SHA-256
`e6f78d0ceca38cf97ee491bb26ff8a9e40c6d7584b83a6ed2451dd19b6991546`
and `4062f99a2a21c792ef784097f993358f7bd465f8022d5251fdf8229917750b72`.
The corresponding 9B hashes are
`5b35c27bea77622cc0acbd94a7f0177a858bb36d28ed1faf1ec311c01c67e8a5`
and `fe1d9316f30158fa65649b3213c92d3db31baae1ba69b2c02ff0e8930e579827`.

On the two same-GGUF likelihood blocks, 2B had mean KL divergence 0.00326 nats,
97.6% top-token agreement and perplexity 12.465 versus llama.cpp CPU's 12.489.
The score file is `Qwen3.5-2B-c512-score.json` (SHA-256
`e93e8c5877eb138084ccc02744d5fa37fc0aca86c749a6d44246fc9e20f123ee`).

The Phlegm 0.1.0 development benchmark on the Windows Strix NPU and the
C++ reference bridge used greedy block prefill, one warmup and three measured
runs per input length, and 32 output tokens. Phlegm validated the saved report.

| Input tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 229.09 | 15.19 |
| 1,024 | 201.63 | 14.80 |
| 2,048 | 216.55 | 10.15 |
| 4,096 | 176.75 | 9.46 |

`Qwen3.5-2B-phlegm-bench-v1.json` SHA-256
`97cba2d02ba890032e7575f76fc9057a3232bb5b8d87b1e09ec2538c8fc5d900`.
The raw report includes the machine and toolchain metadata.

The Phlegm bridge's `--prefill-route block` selects `gemm-block` (block-major).
Use `--prefill-route auto` to benchmark the layer-major route and check
`runtime.reference.prefill_route` in the report. The initial 2B result above
is the block-major baseline. The first 0.6B Phlegm benchmark likewise measured
block-major on the BFP16 bundle and did not dispatch fresh-prefix flash.

`QWEN35_GGUF_FLASH=1` exposes 256-wide-head fused attention in the GGUF view
for windows up to 8,192. On 2B, at 4,096 tokens, it ran all 96 expected attention
dispatches and cut diagnostic prefill from 12.65 to 12.15 seconds. The short
same-GGUF comparison scored KL 0.00329 nats, 97.6% top agreement, and PPL
12.476 versus 12.489 on CPU. This remains a diagnostic, with long context and
independent layer-major timing open. The largest 2B tier uses 11,696 of 16,384 B
of core program memory. The 4K flash arm attributed 7.56 s to GEMM, 1.44 s to
host GEMM transforms, 0.84 s to DeltaNet convolution and 0.69 s to its recurrence.
The attention counter fell from 381 to 77 ms and both arms generated the same
eight greedy IDs. Evidence is `Qwen3.5-2B-c512-flash-score.json` (SHA-256
`117cc9064bfdfd6f0958c7ef37af3bee193d6639eeb4c34a3e71a1ceebdf78ac`) and
`Qwen3.5-2B-c512-flash/flash-{0,1}-4096.log`.

The 4B and 9B have four KV heads. The opt-in stream maps each query head to
its KV head while keeping the same two groups and worker buffers. Both bundles
used the same 17 streams. The largest core program was 11,696 of 16,384 B.
With 4,096 fixed input IDs, 4B went from 17.96 to 16.32 s and 9B from 29.69 to
28.19 s in diagnostic paired runs. Both model pairs emitted the same eight
greedy IDs. Same-GGUF flash perplexity was 13.903 versus 14.102 CPU for 4B,
and 10.661 versus 10.507 for 9B. Mean KL was 0.01904 and 0.01804 nats.
Evidence is `Qwen3.5-{4B,9B}-c512-flash/flash-{0,1}-4096.log` and the
corresponding score files `Qwen3.5-{4B,9B}-c512-flash-score.json`. Score SHA-256
values are `5d44d9062b81b0140d8cc9e0147e03877bbdf31337ea80e1bdd24e2e4c5c1761`
for 4B and `221e2a199c2ff9e9510ebe82804d6b2bc33a1cd7fe3b4736350c33ecf67d3588`
for 9B.

For native-context tests, `QWEN35_GGUF_FLASH_MAX_CTX=262144` emits sparse
tiers up to the full window. The 2B export completed with 11,696 of 16,384 B
of program memory at the largest tier. Phlegm served 32,767 input tokens and
one output token in 104.19 s. The output was `map` for the fixture key
`maple`, and the one-token budget leaves recall unverified.
`Qwen3.5-2B-32768-serve.response.json` records the server token counts. Its
SHA-256 is `7243d2db4b21f4d53a616315d15d45ffda78823303b3538b299098a8aef52039`.
The 262,143-token input reached the reference bridge, where the JSON token-ID
array exceeded the bridge's fixed request cap even with a compact HTTP
text body. The Phlegm bridge change ties that cap to the loaded context.
The full-window test requires Phlegm and its bridge to be built from the
same adapter source for provenance verification.
With matching binaries, Phlegm served 262,143 input tokens plus one output
token in 1,285.39 s. It returned `The` for the end key `blue`, so recall
remains open. The response SHA-256 is
`9b5b9832d42a3621e43dbb3382222c22fa7b6b20ff43806c03ad10498f9be850`
(`Qwen3.5-2B-262144-serve.response.json`). The 4B served 32,767 plus one
in 153.12 s and returned `blue`. Its 32K response SHA-256 is
`377002f7b10cf78d74fbd0059c7003e736dacc64e71aff5b793d8560f447b6b9`.
The 4B also served 262,143 plus one in 2,168.85 s and returned `blue`.
That proves application capacity and retrieval at the end of the window.
The response SHA-256 is
`c25fafdf44899b9bca21faf231d5b18fe2aa4eebf97403d5c011244115e19c55`
(`Qwen3.5-4B-262144-serve.response.json`).
The 9B served 32,767 plus one in 246.54 s and returned `blue`. Its 32K
response SHA-256 is `77bd5dbc276933e3cc136c1be05eedbf0b563ec015f710181aff355524cf2785`.
The same pinned Phlegm pair then served 262,143 input tokens plus one output
token and returned `blue`. Windows recorded Modern Standby during the request,
so the 6,547.40 s elapsed in the response is excluded from timing comparisons.
The response SHA-256 is
`197bcbbe0dd34f0e14017f5ea80ddae66c297186d7b729ff411d3278005c4b20`
(`Qwen3.5-9B-262144-serve.response.json`). This completes native serving capacity
for all four models. Retrieval at multiple depths remains open.

The full-context 4B bridge was observed at about 45.5 GiB resident during
prefill. The linear-stage normalization buffer now keeps only two blocks,
matching the order in which the pipelined GEMM prepares and consumes them.
At 262,144 tokens and a 256-token block this reduces the reserved FP32
scratch by about 2.50 GiB for 4B and 3.99 GiB for 9B. The bridge also takes
recurrent-only snapshots for prefix marks, avoiding up to 8 GiB of copied
KV for the 4B/9B full windows. These reductions are calculated from buffer
geometry. Runtime peak of the memory changes remains open.

Live Phlegm tests passed the recurrent-only mark, rewind and reset on
2B, 4B and 9B. With reuse enabled, the repeated request reused 3,328
tokens and returned `red`. An early prefix change used zero cached
tokens and returned `blue`. Disabling reuse kept all outputs and
used zero cached tokens. The `*-phlegm-reuse-{off,on}.response.json`
hashes are:

| Model | Reuse off | Reuse on |
|---|---|---|
| 2B | `dadb62935da8b461813a9c59ce93c3a90dec94b50e2db1d423f763ec1335c5e8` | `f21de25ba0b74729d71b9e02a24486b0ea4be71a23148807dbdddb08f3785120` |
| 4B | `8f47cc3834411da9613b7c1562084002f6c5ffb88afda660cfe501060d211798` | `b0866f1ae2ffa42350972871aabd8a681fbbdaa1743850fa807036969bfc29eb` |
| 9B | `5e9d22a18a063146e3b4e9f43f7a9eb56ab9914e436631a33d8fead50dfa082a` | `dd1ca0047c53327f9845652c0eceb2f3b4581fc9499a6c15335ef1cdf2c25fee` |

The flash staging path also reuses its host query buffer for the attention
output. Once a block's queries are packed into the device input buffer,
the host copy has no further readers. This avoids a separate allocation
of 2 GiB for 2B and 4 GiB each for 4B and 9B at 262,144 slots. The source
build passed. All three Qwen3.5 sizes matched full-vocabulary logits
bitwise across fresh 4,096-token prefill, cached 129-token suffix prefill
and one forced decode step. These figures describe the avoided allocation.
The respective 2B, 4B and 9B reports under `flash-scratch-bridge/` have
SHA-256 values
`15650b6c2a79ca1e9a85c40ce62baca6ea83500dd2c62251544b524fa7fc7669`,
`d9f74a86d4dd38a424fabf909994adcf4ebf4a0b66517c26e349b08f9709b5eb` and
`34efe679a3a6bf327e31b5c0c89cd212bd87b7fcb87b31f658180eb041bb4214`.

During the native BF16 4B retrieval probe, the bridge's recorded peak
working set had reached 47.51 GiB. In the same sample its adapter
`Shared Usage` was 18.65 GiB and the corresponding adapter-wide counter
was 24.01 GiB. These counters describe different scopes. Available host
memory was 17.14 GiB. See `Qwen3.5-4B-native-prefill-memory-sample.json`,
SHA-256 `6e18a57140a38081be78f7f974f693dfdebf240e50507e595a0375984d881006`.
[Windows memory counter definitions](https://learn.microsoft.com/en-us/windows/win32/memory/memory-performance-information).
The corrected 4B bridge had reached 29.39 GiB peak working set after
36 samples during the 262K recall run. The earlier native 4B run reached
47.51 GiB across 89 samples. Minimum available host memory was 24.49 GiB
at that interim checkpoint and 12.51 GiB in the earlier run. The snapshot
`Qwen3.5-4B-corrected-native-memory-interim.json` records both sample
windows and their row hashes, with SHA-256
`40059c5263cdcd64b0fc66f449fe3ebb6e0177e620b6e64c0ec112eb549bebec`.
Over the completed corrected run, 78 samples confirmed 29.39 GiB peak
bridge working set and 23.32 GiB minimum available host RAM.
`Qwen3.5-4B-corrected-native-memory-final.json` has SHA-256
`e1c47aeab39f4b44239a907e501c2784f6bb0085e52ba7d4491b4f3f6199e2ba`.
During the 9B native BF16 probe, the original profile bridge had already
reached 63.62 GiB peak working set with 3.05 GiB minimum available host
memory in the early samples. The snapshot is
`Qwen3.5-9B-native-prefill-memory-interim.json` with SHA-256
`735b857fa5ade9ca77594ee68badb7da812012ad5ba546479389826f06c69205`.
The process was still running when sampled.
One process-correlated sample reported 27.25 GiB of adapter shared
usage, 96.23% compute-engine utilization and zero page reads per
second. These instantaneous Windows counters document activity and
memory pressure during the request. Sustained throughput and the
XRT allocation ceiling require separate measurements. Sample SHA-256 is
`a86e3db4e502ab8dd5c4aab8c6542fd7f6d228f770225082697729e34d326a95`
(`Qwen3.5-9B-native-prefill-active-sample.json`).

The corrected 9B run with MTP reached 41.66 GiB peak bridge working set
and 12.26 GiB minimum available host RAM in its first seven samples.
The earlier 9B run reached 63.63 GiB peak and 2.00 GiB minimum available
over 120 samples. These windows have different lengths. The candidate
remained in flight at the snapshot. Both sample windows and their row
hashes are in `Qwen3.5-9B-corrected-native-memory-interim.json`, SHA-256
`2261d545a744e2fc1911ddd1ed19a027aaf6c3349c33fa9e586c7e69f2f13998`.
The completed corrected run contains 107 samples with a 41.67 GiB peak
bridge working set and 11.67 GiB minimum available host memory. The
sample window ends shortly before the response. The final summary
`Qwen3.5-9B-corrected-native-memory-final.json` has SHA-256
`1bcf490a97d05c1da29b561897d2743762c168640a38e8f606af9b47052610f0`.

At 262,144 slots, the 9B bridge's major allocations come from the
active GGUF manifest and the stage-major runtime. The following
are allocation sizes. Windows measures the process working set
and shared adapter usage in separate counters.

| Allocation | GiB |
|---|---:|
| BF16 KV for eight full-attention layers and one MTP layer, 4,096 B per row | 9.00 |
| Separate BF16 prefill projection buffers from `gemm_block.weights` and `ffn_weights` | 12.88 |
| FP32 prompt residuals, attention gate, and attention output or prepared queries | 12.00 |
| 32 compact decode layer pools and the MTP pool, 131,072,000 B each | 4.03 |
| Output-head pool | 1.01 |
| Rotary table, 2,048 B per slot | 0.50 |
| DeltaNet state rings and layer constants | 1.03 |
| Bounded FP32 activation for 16 FFN blocks | 0.19 |

The sizes sum to about 40.6 GiB against the observed working set
of 41.67 GiB. Smaller device staging buffers and host allocations
are additional. Allocations and sampled process residency use
different accounting, so the grouped sizes are approximate.
The separate spot check during the integrated four-row replay
reported 41.67 GiB of peak working set and 41.75 GiB of private
bytes on the bridge process. The Phlegm frontend was about
10 MiB in the later working-set sample, SHA-256
`6ce048ca5d7ea44f772c68a887f7f592e4fd2bccf61c01dbe53e495e3e073248`
under `Qwen3.5-9B-262144-recall-1-paired-native.working-set-sample.json`.

The proposed mixed KV layout uses signed Q8 keys, packed Q4 values
and one two-byte scale per group of 32 values. For a 9B layer's
1,024 keys and 1,024 values per token, that is 1,088 B for keys
and 576 B for values, or 1,664 B per row. Across all nine caches
at native capacity, the payload would fall from 9.00 to 3.66 GiB.
This is a layout calculation. Prefill, decode, MTP and long-context
quality checks are pending for the compressed format.

| Qwen3.5 size | Cache layers including MTP | BF16 cache GiB at 262K | Mixed KV payload GiB at 262K | Estimated gate and output staging savings GiB |
|---|---:|---:|---:|---:|
| 2B | 7 | 3.50 | 1.42 | 3.75 |
| 4B | 9 | 9.00 | 3.66 | 7.50 |
| 9B | 9 | 9.00 | 3.66 | 7.50 |

The host reference encoded 512 real BF16 cache rows from each of
the eight main 9B attention layers. The encoded row was 1,664 B
for every layer. Relative L2 reconstruction error ranged from
0.63% to 0.70% on keys and 10.68% to 13.59% on values. These
measurements describe the codec. Model quality and device memory
with compressed KV remain open. The scores CSV SHA-256 is
`fa0964d65a0ed1a9a328bee1b442bba15973183e81b68b52974b85d1853c3229`
under `qwen-dense-kv-mixed/capture-20261201-173000/`.

The device-reader prototype groups the code and scale planes by head.
Each 416 B record holds 256 signed key bytes, 128 packed value bytes,
then eight BF16 key scales and eight BF16 value scales. A host DMA
can address each head separately, and the key and value code planes
begin on 32 B boundaries even for alternating head records. Two
independent host packers agreed byte for byte across 256 captured head
records. The three reader fixtures include those captures plus every
signed Q8 code and every two-nibble value byte, including zero scales.
Independent scalar reconstruction matched all 196,608 fixture outputs.
The C++ packer also matched the reference packed bytes. The standalone
NPU reader matched 131,072 real BF16 reconstruction bits exactly. On
the signed-code fixture it matched all numerical values and canonicalized
192 negative zeros to positive zero. The image used 1,296 B of program
memory, 27,136 B of local data including stack, and four local DMA
descriptors. Now qualify the layout in fused decode and block prefill.
The prototype, fixtures, `parity.json` and `budgets.json` are under
`qwen-dense-kv-mixed/read/`.

The first 9B prefill-only model comparison scored 510 positions.
Q8 keys and Q4 values rounded back into the BF16 buffer scored
10.642 PPL and 0.0222 nats mean KL against the CPU reference (10.507
PPL). Both unmodified BF16 control prompts regressed, yielding 51.385
PPL and 1.5993 nats mean KL, versus 10.661 PPL on the historical
BF16 capture. The paired result is invalid as a quantization gate
until the control regression is explained. Raw logits and per-arm
scores are under `qwen-dense-kv-mixed/model-quality/quality-20261201-184120/`.
The isolation run scored the first prompt's 255 positions. An
independent BF16 binary and the same-build identity cache rewrite
matched the historical capture in all 512 logits vectors (9.342 PPL).
The same-build untouched BF16 and mixed arms matched each other in
all 512 vectors and reproduced the original degraded control (51.133
PPL). The mixed arm's results differed between the two runs, so the
cause and cache visibility remain open. Captures are
under `qwen-dense-kv-mixed/control-quality/quality-20261201-185048/`.

Bounded prefill staging can address a separate 8.00 GiB: the gate
and output buffers only need to span the blocks consumed between
projection phases. With 64 blocks of 256 tokens, each of those
buffers would be 0.25 GiB on 9B. The prompt residual buffer would
remain 4.00 GiB.

The isolated 4B runtime forced four-block staging against the
same binary with full staging. The 4,093-token prompt exercised
four windows, including a partial last block. All four full-
vocabulary logit dumps matched bit for bit in every arm. Prefill
times in control–candidate–candidate–control order were 20.14,
21.36, 21.38 and 20.27 s. The forced short window cost about 5.8%
in this diagnostic and made additional attention-context visits.
The exclusive receipt was `r_89952b84f065` with no standby.
The samples CSV SHA-256 is
`af52eec5d29cb39e3f26de9ca924b652bc85ed5c2b50a994182b78b146645d7d`
under `qwen-dense-prefill-residual/compare-window-20261201-164117/4B/`.

A 262,112-token diagnostic on the first four layers of 9B used the
same pinned weights, prompt IDs, bundle and runtime binary in both
arms, with MTP disabled. Full staging peaked at 17.51 GiB working
set and 17.55 GiB sampled private bytes. The 64-block window peaked
at 10.01 GiB working set and 10.04 GiB sampled private bytes.
Last-prompt logits and both generation logit dumps matched bit for
bit. Native CLI prefill took 534.75 and 549.04 s in two named NPU
reservations with no standby. The 2.7% timing difference describes
this diagnostic. Full-model peak and Phlegm timing remain unmeasured
with bounded staging.

The reporting shell included the Arbiter status messages in its
CSV output array. The corrected report uses the raw profiles,
logit hashes and an independent process sampler. SHA-256
`cfeac16cbb29c4beec48bd3c04959825db2c847a4e15aa5c409620c6f217f2c8`
identifies `qwen-dense-prefill-window/memory-20261201-165315/verified-memory.json`.

The runtime applies the 64-block cap to fresh dense Qwen3.5 GGUF
prompts. A stress test on 2B forced four-block staging with 1,025
initial tokens and a cached 3,068-token suffix. It reproduced the
first prompt's logits and the full greedy continuation. After the
suffix, the maximum absolute logit difference reached 0.07460.
The runtime uses full staging when a cached prefix is present.
The cached experiment is under
`qwen-dense-prefill-residual/compare-window-20261201-171233/2B/`.

The separate expanded projection buffers also have a layer-local
lifetime in this schedule. For 9B, the largest layer's four BF16
weight buffers sum to 0.406 GiB, compared with 12.875 GiB across
all layers. A prototype defers packing until the layer's first
GEMM and releases the previous layer's pack. It uses the existing
packer and keeps the compact decode pools resident. Focused checks
used a 262,144-slot allocation with 512 initial tokens and a
129-token cached suffix. All fresh, cached and decode logits
matched bit for bit in each model. These were diagnostic requests
with named NPU reservations.

| Size | Peak working set, eager / layer-local GiB | Prefill for the two diagnostic requests, eager / layer-local s | Samples CSV SHA-256 |
|---|---:|---:|---|
| 2B | 9.26 / 7.01 | 1.77 / 7.93 | `b85d103c66158bb112ba8ead65b450a69ed2685965c2dd7ef463ec28a9208774` |
| 4B | 19.68 / 14.31 | 3.81 / 13.86 | `192ed66bc73ed535cf2cea01710759288ceb6039d7543b56b7169d8724e2fe56` |
| 9B | 28.57 / 18.73 | 6.19 / 29.80 | `e9e732adc14e913418a860d20ddcce1c5f1881f0314e1dac4d49ce56f1a1abfa` |

The memory-saving prototype stays experimental while the repeated
packing cost is addressed. Captures are under
`qwen-dense-prefill-residual/compare-layer-weights-20261201-174708/2B/`
and `qwen-dense-prefill-residual/compare-layer-weights-20261201-174749/`.

A separate 2B profile attributed 6.67 s to building the compact
intermediate from GGUF and 3.23 s to expanding it to the GEMM's
BF16 format. The 48 layer packs took 10.44 s in total. The
candidate stderr SHA-256 is
`65f71471e43181002eb97b864b5dd2429839f855486fa687d03823015b042b64`
under `qwen-dense-prefill-residual/compare-layer-weights-20261201-175103/2B/`.
All prefill projections in the three pinned manifests have a
matching compact decode projection. A scalar reuse prototype
expanded all 312 requested 2B tensors from the resident pools
and constants. The exact-logit check passed. Peak working set
was 6.70 GiB and layer packing took 4.24 s. The samples CSV SHA-256
is `f28cf345c172d8886484604678cb88d82c74779189c08bb151e8d2f82f454cf6`
under `qwen-dense-prefill-residual/compare-compact-reuse-20261201-175439/2B/`.

Vector expansion reads the resident compact tiles directly and
reuses the existing BF16 rounding and GEMM layout. The focused
native-allocation checks matched all fresh, cached and decode
logits. All 312 2B tensors and all 416 tensors per larger model
used the resident compact source. The diagnostics report:

| Size | Peak working set, eager / vector layer-local GiB | Layer packing for both requests | Samples CSV SHA-256 |
|---|---:|---:|---|
| 2B | 9.26 / 6.70 | 0.95 s | `d0d3159bdd1537e1ab85445c4d7d1d724e781abcefdac898bff308a42afe2131` |
| 4B | 19.68 / 13.04 | 2.26 s | `9554798526a5bccdf6075077f168e4c945ca8d5709d82369c85bcbf51feff07f` |
| 9B | 28.57 / 15.69 | 6.04 s | `0847f8a2a6ec76c4e0d92fe44ddada83ae6664dc4f7b0a01206f36c76b47a2f4` |

Captures are under
`qwen-dense-prefill-residual/compare-vector-expand-20261201-175702/`.
These requests allocate the full native cache and use a short prompt.
Full-model native-length peak and release throughput remain open with
compact weight expansion.

A persistent four-buffer device workspace also passed exact-logit
and memory checks for the Q8 2B and Q4 9B layouts. Peak working set
was still 6.70 and 15.69 GiB, respectively. In those diagnostics,
layer packing took 0.87 s for both 2B requests and 3.40 s for both
9B requests. CPU expansion accounted for 0.77 and 3.23 s. Device
sync accounted for 0.04 and 0.06 s. Reproducing results at production
prompt lengths remains open. The sample CSV SHA-256 values are
`8d1094856b5a4af4933a3fa9b574106a86536b33e5f5e32b6cc260c09e4073dc`
and `29cf3177a6039de46fc3316d4e2df439b58159299489f2b797e45553fefbf954`
under `qwen-dense-prefill-residual/compare-weight-workspace-20261201-180037/`.

Preparing the next layer's compact weights in a second workspace
while the current layer runs also matched all checked logits. The two
short requests took 2.53 s on 2B and 7.85 s on 9B, versus 2.05 and
6.91 s with eager weights in the same diagnostic. Peak working set
was 6.70 and 15.69 GiB. This still adds 23% and 14% to short-prefill
time, respectively, so the double-buffered path remains experimental.
The samples CSV SHA-256 values are
`4bf61299635dc548917ba3605bb67fe26a8f48e31d0cfd6f11d513975e4ec8f9`
and `735341550ad48939def6e59e0d2616ab4f2f47e1fb6723e34b965da5a1849bd8`
under `qwen-dense-prefill-residual/compare-weight-overlap-20261201-180450/`.

The compact Q4 bundle can bind its GEMM weights as sub-buffers of the
resident decode pool and constants. The focused 512-token fresh and
129-token cached requests reached exact logits at full cache allocation.
The prototype saved 2,070,937,600 B of copied weights on 4B and
4,320,133,120 B on 9B. Peak working set fell from 15.20 to 13.20 GiB
on 4B and from 19.71 to 15.69 GiB on 9B. The same short requests took
5.24 / 4.99 s on 4B and 7.63 / 7.31 s on 9B with copies / shared
weights. The Windows runtime now uses page-aligned sub-buffers on
this compact Q4 route. It copies unaligned weight ranges, including
4B's linear output projection. The final build reproduced both peak
working sets and all five logits per size. Its pair was 5.45 / 5.69 s
on 4B and 8.07 / 7.66 s on 9B. The two focused runs do not establish
a throughput change. The prototype samples SHA-256 values are
`4bfd2094eae7a6ce3932c4b11b88b885824590a1bb78f6939e3673af14d1034c`
and `fc231d5a56fde436341bff224d05017339c49077d339bc92f293c0950756ec58`
under `qwen-dense-prefill-q4-alias/compare-layer-weights-20261201-181052/`.
The final runtime samples are
`f78df19ad2748623754e827a2c3dec6c4cb52b81cae47581fa4f9277f705ce60`
and `f01c5a3a041b29fea1e81418af128fc1d9af72bd1873ba4b808e5adff8cbc590`
under `qwen-dense-prefill-q4-product/compare-layer-weights-20261201-182215/`.

A Q8 device GEMM prototype reads four resident 5120 B half-tiles
and expands each 64-wide K slice to BF16 on the compute tile. On the
2B down projection shape (N=2048, K=6144, T=256), all 524,288 device
outputs matched the BF16 device path bit for bit. The independent
Float64 dot-product reference agreed to 7.62e-7 relative L2. The
Q8 image used 2,848 B of program memory and 57,416 B of local data
and stack space, with at most five compute DMA descriptors per tile.
The second dispatch took 5.39 ms versus 4.14 ms for the pre-expanded
BF16 device path. Source, inputs and outputs are under
`qwen-dense-prefill-q8-device/`. Both device output files have SHA-256
`379d5f21163a4016a071dec6663f587046c324f3fdf2fb97fc030ea169dee280`.
All five 2B projection streams compiled with identical image payloads.
The staged prototype used 1,714,421,760 B of resident decode weights
directly and matched all five captured logits in the full-model
512-token fresh and 129-token cached requests. With the 262,144-token
cache allocated, peak working set fell from 9.26 to 6.70 GiB. The pair
took 2.21 / 2.54 s with eager BF16 / direct Q8 and host time stayed
at 1.11 s in both arms. The direct Q8 path remains experimental given
the 15% overhead in this check. The samples SHA-256 is
`616bda3525773648f49b7ee8ae653be8c8b0517d1436edae990268156285a39a`
under `qwen-dense-prefill-q8-device/compare-layer-weights-20261201-182416/2B/`.

The dense Qwen3.5 stage-major FFN now keeps at most 16 blocks of gated
activation scratch when its two projections share one GEMM context.
Both projections retain their existing per-block pipeline. At 262,144
tokens this bounds the buffer to 96, 144 and 192 MiB for 2B, 4B and 9B,
respectively, avoiding 5.91, 8.86 and 11.81 GiB of scratch by geometry.
The MSVC bridge built. A paired native check of working set, prefill
latency and full-vocabulary parity is queued at 16,385 input tokens
followed by a 4,353-token cached append and two forced decode steps.

A second candidate keeps the dense Qwen3.5 residual in the existing
layer buffer and computes the FFN normalization when each GEMM input
is packed. This removes two more full-prompt FP32 workspaces, with one
block of normalization scratch in their place. At 262,144 tokens that
avoids a further calculated 4.00, 5.00 and 8.00 GiB on 2B, 4B and 9B
respectively. The stage-major MoE and block-major routes keep their
existing workspaces. The first paired run completed the control arm on
all three models. The bounded arm failed before producing logits with
`invalid map<K, T> key`. Its GEMM context lookup used the legacy
kernel map, and the relevant block GEMMs exist only in the active GGUF
view. The corrected pair compares the combined bounded and in-place
schedule with the flash-scratch control. The new bridge SHA-256 is
`5f92299e23528ed39c6f76efb754f21244d0243894e482b090cc0e62941c59b5`.

| Model | Full vocabulary logits | Peak working set, control / candidate | Fresh wall time, control / candidate |
|---|---|---:|---:|
| 2B | Bitwise equal at all four stages | 6.84 / 6.29 GiB | 29.12 / 29.59 s |
| 4B | Bitwise equal at all four stages | 12.88 / 12.12 GiB | 68.56 / 69.22 s |
| 9B | Bitwise equal at all four stages | 21.97 / 20.87 GiB | 121.89 / 119.60 s |

The 2B report is `ffn-inplace-fixed/2B-parity.json`, SHA-256
`05ee9c0ff625c1693c3c64d0b314f3f48efa12a68d876bd2647ec1ba2475c9ea`.
The 4B report is in the same directory as `4B-parity.json`, SHA-256
`a5c27adf80fc92cc67a1098baaf6c6e518f68de064ff31b61cd40d64fe20a48a`.
The first `ffn-inplace-fixed/9B-parity.json` SHA-256 is
`f00ad405680c94059d7b2ac7e6678ca2da906bb632b767d78cf4aa70a3c2c144`.
Windows recorded entering and exiting standby during that reservation.
The clean repeat requested both system and display wake during the
comparison and matched all logits again. The table uses the clean 9B
result `ffn-inplace-9b-rerun/9B-parity.json`, SHA-256
`88487a4e5d41aaa18ce2c3e5d7e8e53e431d9d333afdd95fb9e7a0641d839fc9`.
The no-standby power report in the same directory has SHA-256
`98f2a5166f6480223d09719320675c0750838e14963c8b9b8c6b3cbc60290b5e`.
Timings are one uninterrupted diagnostic pair per model.
[Windows sleep criteria](https://learn.microsoft.com/en-us/windows/win32/power/system-sleep-criteria)

The OFLM import audit passed on an LF copy of the source file set.
It matched 64 files unchanged at `d7c145f55028` and 38 recorded
changes. The live Windows checkout uses CRLF and contains ignored
build output under `src/open_qwen36/out`; the raw byte audit there
reported those differences.

The 4B and 9B bundles exported at the same capacity. The 262,144-tier
attention program uses 11,696 of 16,384 B on both. Manifest SHA-256 values
under `kernels/` are:

| Bundle | Manifest SHA-256 |
|---|---|
| `qwen35-2b-native-flash-262144` | `bef3c3f9478701df92792f097be4e927ca3c9936b9001064f5ef1b72167be60a` |
| `qwen35-4b-native-flash-262144` | `f60c4d1ffbc43e546219ec14312db09eea82465dfedb036b3290383e4f951a3b` |
| `qwen35-9b-native-flash-262144` | `261fdbe865539df6ee2b231f9203b1525aee6f2506dcc01c909c6435d0ac23a1` |

The 2B profile also motivated `QWEN35_GGUF_BF16=1`, which uses one
BF16 GEMM per projection from the same Q8 packs. With flash enabled in both
arms, prefill took 12.578 s using split Q4 and 6.685 s using BF16 at 4,096 input
tokens. GEMM time fell from 7.64 to 2.82 s, with the same eight generated IDs.
BF16 scored 0.00323 nats mean KL, 97.3% top agreement, and PPL 12.469 versus
12.489 on CPU. The GGUF view requires manifest version 3. The packed BF16 GEMM
streams use 2,000 of 16,384 B of core program memory. The paired diagnostic and
quality report are `Qwen3.5-2B-c512-bf16/{split,bf16}-4096.log` and
`Qwen3.5-2B-c512-bf16-score.json`. The BF16 manifest SHA-256 is
`9895a80410b00db96f050ad3673d7c89855d60f24d9c66a5f554458df8f9ab51`.
Longer correctness and a Phlegm development benchmark for this route remain open.
The same opt-in now accepts the compact 4B/9B GGUF view. It converts the
existing affine Q4 representation to BF16 for the GEMMs and keeps the
decode pack, kernels, and flash tiers. The 4B's five GEMM streams compiled,
with 2,000 of 16,384 B of core program memory. The pilot bundle's manifest
SHA-256 is `5d8b32d4d62ee501904da038e22dfdd397ee5becbb71515b40e0f779d3247024`.
The Q4 control already runs one GEMM per projection. At 4,096 input tokens,
the paired diagnostic took 16.861 s with Q4 and 14.814 s with BF16 (1.14×).
GEMM time fell from 9.65 s to 7.44 s, and both arms emitted the same eight
greedy tokens. The BF16 run repeated the earlier 510-position score file
byte for byte, with PPL 13.903 versus 14.102 on CPU. Resident load took
approximately 2 s for Q4 and 5 s for BF16 in this pair. Runtime logs and the
same-GGUF score are under `Qwen3.5-4B-c512-bf16/` and
`Qwen3.5-4B-c512-bf16-score.json`. Longer windows, an application benchmark,
and clean timing remain open.
The 9B bundle compiled all five BF16 GEMM streams at the same 2,000 B program
size. Manifest SHA-256 is
`7da30c635e5aaf700a7a33c82130bb5d7203ba242fda79c763b10a57c375395e`.
The paired 4K diagnostic reduced wall time from 28.783 s to 24.407 s (1.18×),
with the same eight greedy tokens. GEMM time fell from 20.099 s to 15.220 s.
The BF16 run reproduced the 510-position flash score byte for byte with
PPL 10.661 versus 10.507 on CPU. Its SHA-256 is
`221e2a199c2ff9e9510ebe82804d6b2bc33a1cd7fe3b4736350c33ecf67d3588`.

The native-window BF16 bundles combine those five projection streams with
the existing 262K attention tiers. Each reused `final.xclbin` and `insts.bin`
was checked byte for byte against its donor. Full-window runtime and peak
memory on the combined route remain open.

| Native BF16 bundle | Manifest SHA-256 |
|---|---|
| `qwen35-2b-native-bf16-262144` | `f83dd2c8027f16b84b665543c4835746991aee9d2b64c56897caa348c2a36d1f` |
| `qwen35-4b-native-bf16-262144` | `5eab5ce0da8e008d721ffbf9f8a4b78e597b225f59b0b7871b7124ca7277747c` |
| `qwen35-9b-native-bf16-262144` | `6ab03036891bffeb5456744315da5e7c2ce6127102db2b85cd722ef2889e5a6d` |

The combined candidates add the same three two-row verifier programs to
each native-window BF16 bundle. Export the pinned spec with
`QWEN35_GGUF_BLOCK=1`, `QWEN35_GGUF_BF16=1`, `QWEN35_GGUF_FLASH=1`,
`QWEN35_GGUF_FLASH_MAX_CTX=262144`, and `QWEN35_GGUF_VERIFY=1`, with
`--max-ctx 262144`. This assembly used the exporter's `--no-build` path
to add the already-built verifier programs. For each size, the recipes
for all 87 live artifact paths matched their donors and the file hashes
matched both the donor files and the assembled `toolchain.json`.
The native C++ reader parsed all three GGUF views, validated their model
configs, and resolved the two-row verifier and all referenced files.

| Native BF16 and MTP candidate | Manifest SHA-256 |
|---|---|
| `qwen35-2b-native-bf16-mtp-262144` | `2a3b43eec78c0bdf57c4b19d043c2b695f964a7300677822f465e50f6df63730` |
| `qwen35-4b-native-bf16-mtp-262144` | `570fe90c8f6ffb8caf5bce48295219eab1a0a7d5d7dc17fa60b0d1e3af3074cf` |
| `qwen35-9b-native-bf16-mtp-262144` | `262594c466fe0dac664a7fcb3d71479fbf3697a9fec9fe924e743d06cc916bf6` |

The combined HTTP comparison uses 510–695 input tokens so it covers block
prefill as well as MTP. It measures both run orders with the full context
configured, disables prefix reuse, and records whether two-row verifies
were accepted. All outputs and prompt counts matched for all three
fixtures at each size. Both MTP arms accepted two-row verifies for
every size, and the power logs reported no standby.

| Model | Ordinary speedup | Code speedup | Copy speedup |
|---|---:|---:|---:|
| 2B | 0.986× / 0.960× | 1.145× / 1.101× | 1.097× / 1.083× |
| 4B | 0.972× / 0.996× | 1.095× / 1.099× | 1.042× / 1.039× |
| 9B | 1.200× / 1.165× | 1.306× / 1.289× | 1.263× / 1.233× |

Each pair is off-first / MTP-first. Enable MTP for the 9B release
configuration, with a speedup in both orders for every workload.
Keep 2B and 4B MTP opt-in because ordinary text gained little while
code and copying improved. These are the release choices supported
by the measurements. The combined result is `native-mtp-http/summary.json`,
SHA-256 `c5eb832b3e802fba4b0ad3f9a892ce93616e674667e6c15edbf0df2a48abf734`.

The first FFN candidate used the existing Phlegm frontend. The frontend
help and bridge protocol-2 startup and shutdown passed a host smoke.
The 0.6B also passed CLI generation and HTTP reasoning and tools. Each
Qwen3.5 model hit the legacy kernel-map exception in both app routes.
The first frontend SHA-256 is
`d691f83236062be707e3d8f9cd31844fa43af02eb9a893d79034b724ddd311d2`
and the first bridge SHA-256 is
`a5514d38be908fa2691a03fca5eea364d31f17d9e2cd76a80b3c31a007b6b0d5`.

All four corrected bundles generated `Berlin` with `phlegm run` and
passed the reasoning and tool round trip through Phlegm HTTP at an
8,192-token capacity with speculation off. Each Qwen3.5 bundle also
passed six still-image cases in PNG, JPEG and WebP and both timestamped
video-frame color orders. The corrected bridge SHA-256 is
`5f92299e23528ed39c6f76efb754f21244d0243894e482b090cc0e62941c59b5`.
`ffn-inplace-fixed/phlegm-app-summary.json` lists the CLI, HTTP and
manifest artifact hashes. Its SHA-256 is
`ad5b874e133c0fb30b0fe79fbbaf19a9bacf6c8d31e4d034f205c1ec15308959`.
The Phlegm companion changes are saved in the local
`.plans/qwen-dense-phlegm-companion.patch`, SHA-256
`9e652d7c570b2b8e0bd8a23a2d0e1662eda32b2659580d3c5122c6485fb51ed3`.
The patch includes the untracked media module. A temporary Git index
verified that it applies at Phlegm commit
`9304a1f447683a37ea15931fd6b13757c9801a83`, and a reverse check matched
the companion checkout.

The 0.6B and 2B both answered `Berlin` to the same chat prompt through
`phlegm run` and `/v1/chat/completions` on the source-built protocol-2 bridge.
The allocated serving capacities were 32,768 and 8,192 respectively. The
responses are in `qwen-dense-artifacts/*-phlegm-serve.response.json`.

The 0.6B missed the midpoint needle at 4,096 input tokens. llama.cpp CPU also
missed on the identical token IDs and produced a different continuation.

The [multi-depth probe](../../../benchmarks/reference/qwen_dense/context_recall.py)
reserves 32 output tokens by default and asks for three seeded access codes at roughly
10%, 50%, and 90% depth in one completion. It records the actual token
positions, hashes the input token IDs, and checks both per-code recall and the
order of the three codes. It tracks exact answer formatting separately.
`--llama-base` sends the same IDs to the CPU reference.
`--base` tests Phlegm's completion API with the same prompt. Fixture generation
and scoring checks passed at 1K, 8K, and native capacity for all four
tokenizers. The largest native HTTP request is under 766,000 bytes. The 0.6B
and 2B llama.cpp controls both recalled all three codes at 1K and 8K. The 0.6B
used a sentence, and the 2B returned only the words. The re-scored reports are
`qwen-dense-cpu-recall-rescored.json` (SHA-256
`81205125cf6fd0600b2808eac89d3af48531de7691d70118bf3810dd079dd1a2`).
At native capacity the 0.6B Phlegm probe returned silver and green, then stopped
at its 32-token cap as it began the third bullet. It accounted for all 32,768
tokens. The response SHA-256 is
`2ed382db86b8f7bdff291d5bf7c8e41161a9581b444bf5234f057693bb4b9460`.
With `--new-tokens 64`, the same-GGUF CPU control read 32,704 prompt tokens
and produced all three codes in order. Its prompt IDs have SHA-256
`e1680e4a6ca070b5f51ead1b25aead6758a6d5bc6945fc42dca510f0044eddb9`.
The response SHA-256 is
`b29f897c8d2a1269c5d5a7c1511c79613e9958f11d89a41678abe0193031125f`.
The sliced-KV Phlegm run used the same prompt ID hash and found all
three codes in order in 35 generated tokens. It returned a list and
ended naturally. It used zero cached tokens. The 39.30 s elapsed time
is a request diagnostic. Response SHA-256 is
`9483f372f7b3a15e511499bade23507a9ccec664be410715f9853c3d20f2d6e3`
and power report SHA-256 is
`8ff565cc863fc5911c94c265b59437a9de3bbb46ab52831390b41eb9ad35d799`.

The corrected bridge and combined 0.6B bundle repeated the full-context
test with zero reuse and no standby. It found all three codes in order
after 32,704 prompt tokens and generated 35 tokens. The artifact is
`Qwen3-0.6B-32768-recall-1-ffn-final.response.json`, SHA-256
`93bdc45f7af8c98ced4f2c175f17c17b09e673f91dbf37606f9d48023accce5e`.

The 2B returned exactly `silver, green, violet` after a 262,112-token
prompt, with five generated tokens and zero cache reuse. It used the native
BF16 bundle and pinned Phlegm profiling pair. The request took 1,012.04 s
with no standby events. This single request ran in parallel with the host
0.6B recall control, so its wall time is a diagnostic. The response
SHA-256 is `a0add80856af154fc3f515683fad1e03d0f3cb4fb815633ca481b2c210787976`
and power report SHA-256 is
`93e319c560701f929bc8f2d768352eeeb6d15362b0bebd53be846250335ecd89`.

The corrected 2B repeated the same exact recall from 262,112 prompt
tokens and generated five tokens. The power log reports no standby.
A brief overlap with the canceled 9B retry limits the timing to a
diagnostic. `Qwen3.5-2B-262144-recall-1-ffn-final.response.json` has
SHA-256 `5c130ac765daced00327687c61895ff6fd40dbdf0aa200dc187112437020dbb9`.

The 4B also returned exactly `silver, green, violet` from a 262,112-token
prompt, with five generated tokens and zero cache reuse. The records
were at tokens 26,229, 131,064 and 235,902. The request took 2,112.49 s
with no standby events. Use this elapsed time as a request diagnostic,
because the exclusive benchmark is a separate run. The response SHA-256
is `036fda85389ce41dc2e78f54fba4eb5249c276fd7761e7b604c475bbb869dde7`
and power report SHA-256 is
`5fa588f677547347162255e6c273839a7516ea0e3ba60c2401b25d32982647fa`.
The corrected 4B repeated the exact recall with the same 262,112 prompt
tokens, five output tokens, zero reuse and no standby events. Its request
took 2,571.41 s. The elapsed times describe separate end-to-end requests.
`Qwen3.5-4B-262144-recall-1-ffn-final.response.json` has SHA-256
`b3d0ab53f410cd8f56f641807ffaf921ac981437c87a57c141a9cda336772046`.
The matching power report has SHA-256
`5ee16fa88c4abdd6adf719335a4c8a829c35d46cf3d235ee36b85cd0a51527a5`.
The 9B returned exactly `silver, green, violet` from the same
262,112-token prompt, with five generated tokens and zero reuse.
Its response was written at 01:54:32 local after 2,663.17 s. The power
report was written at 06:33:19 local after a monitoring gap, so treat
the elapsed time as a request diagnostic. The 120 bridge samples
reached 63.63 GiB peak working set and 2.00 GiB minimum available
host memory. Response SHA-256 is
`5a0ad6939e5192cc00a6b332ccd51ce19dd15dac7066745712f77b1efc1a41f0`
and power report SHA-256 is
`c1a283e3a28e0f2f30614f03c6fb17677ff0b971e0f435f0f8e98ba1f7630e0f`.
The corrected 9B with MTP enabled returned the same exact answer from
262,112 prompt tokens, with five generated tokens and zero cache reuse.
The HTTP request took 2,827.01 s. The power log records no standby.
`Qwen3.5-9B-262144-recall-1-ffn-final.response.json` has SHA-256
`ef649619e29a1089b16a8562b08aff7a5e02693a47d97c3be5831ff760947c1f`
and the matching power report has SHA-256
`cca4e97d381f451cdacb7e4aa507cab41a975712f456d67c41fcb3c96816f801`.

The opt-in `DENSE_QWEN_LOOKUP=1` export adds a four-row verification path to
the compact GGUF view. Attention row blocking 4 used 17,072 B of program
memory against a 16,384 B limit. Row blocking 1 reduced the fullest DXL
core to 13,952 B. The Q8 head reuses the two-row head arithmetic for two
token pairs and its fullest core uses 3,696 B. The experimental
`kernels/qwen3-0.6b-lookup-32768/manifest.json` SHA-256 is
`987c29c6600a21fbbdd5f93c928ba84b98b76202e9679a1f9db0a0e2467a62df`.
Eight row logits at position 22 and eight at 3,635 matched decode's argmax
with minimum correlation 0.999960. The logits differed numerically. Four
32-token greedy fixtures matched plain decode exactly, with diagnostic
speedups of 0.98× for ordinary text, 1.34× for code, 2.65× for copying, and
2.15× for the 3,636-token prefix. Ordinary text accepted zero draft tokens.
The lookup accepted 10 draft tokens on code, 24 on copying and 21 on the
long prefix, including the bounded final cycle. Evidence is under
`qwen3-0.6b-lookup-check/`.
The Phlegm bridge patch selects the four-row pass only for eligible greedy
requests with the experimental bundle and enough context room. Other sampling
uses serial decode. HTTP output and token counts matched across the four
fixtures with prompt reuse disabled. The median of three post-warmup requests
was 0.89× for ordinary text, 1.21× for code, 1.31× for copying, and 1.24× for
the long prefix. The ordinary-text regression motivated a single-RPC path for
cycles that produce no draft. In a second HTTP diagnostic with a concurrent
host build, all four fixtures again matched plain output and counts. The
median ratios were 0.78× ordinary, 0.83× code, 1.47× copying, and 1.33× long
prefix. Initial A/B
response SHA-256 values under `Qwen3-0.6B-phlegm-lookup-{off,lookup}.response.json`
are `438f9bdab4160f57c54afad2f14c73ec395b7035079c6357684908e6020657d5`
and `380efa017ea100954b165d00f04bc3a6ee23833bac59ea74633419280a68e854`.

The exclusive sliced-KV Phlegm comparison preserved greedy text, finish
reasons and completion counts in all four fixtures. Median request ratios
with lookup were 0.93× ordinary, 1.04× code, 1.47× copy and 1.05× long
prefix. The power report recorded no standby. Keep lookup opt-in
because it improves copying and adds about 62 ms to the ordinary
request in this matrix. Off ran first. The
`Qwen3-0.6B-phlegm-lookup-sliced-{off,lookup}.response.json` SHA values are
`962579e8477c9d41795aab7ee37d5d923c6955fdc6cc0fa45c0a7f5ebf5d3f00`
and `041badf2aece5b30f7b0c0a54c64aff2f02e2b4de9307e94790301c078373e3e`.
Power report SHA-256 is
`922d4c66ad8639835b18cd708edc0a162966669d561d24d825290eed486d8dac`.

## Phlegm reasoning and tools

The pinned tokenizer templates render thinking prompts and a tool continuation
through Phlegm's tokenizer. The 0.6B uses tagged JSON calls and the three 3.5
models use the function-and-parameter tags. Offline parsing and round-trip
rendering passed for all four. `qwen-dense-template-check.json` SHA-256 is
`f2144de383fded18b60e34769763f37569b6640457f3850a216e8094be070669`.

All four live Phlegm servers returned the structured `lookup_code` call with
`city: Berlin`, accepted the tool result, and answered `saffron`. The 4B and
9B returned the correct arithmetic answer in a separate content field and
populated `reasoning_content`. The 0.6B and 2B emitted reasoning and reached the
384-token cap before a final answer. The 0.6B replay with a 1,024-token
budget finished correctly in 822 tokens. Its response SHA-256 is
`9c743bc5b6fbeb526a04681c394a6a77692ccfdc598e54493245b1055645f96c`.
The 2B replay finished correctly in 493 tokens. Its response SHA-256 is
`2a9fad293336075c790c8f0e98bf5ad68b06d1b7734172f7322f6d9e82941c8b`.
The [HTTP probe](../../../benchmarks/reference/qwen_dense/serve_features.py)
records every response. Initial response SHA-256 values are:

| Model | Response SHA-256 |
|---|---|
| Qwen3-0.6B | `e942009f214695dadb0fe7076ff69e593ca7f161214031297085ca4f266f6f94` |
| Qwen3.5-2B | `298d2e7eb13ece0ecc7a242fe120647ccbc199b65b811b02b22c0f37650b0d25` |
| Qwen3.5-4B | `b3edea7702250865e5a3883439b7aa58c99a9d7e18ff44db5bc2597aa2afc6ac` |
| Qwen3.5-9B | `841babdcc68de70561d1f602b78dc50d23d82888b8793f6a878004c9527dd8b9` |

## Qwen3.5-4B and 9B NPU smoke

Both compact Q4_K_S baselines passed a 12-token decode and 300-token block
prefill at capacity 8,192. The 12-token runs began with the same eight greedy
IDs as the 2B run. The raw diagnostic times were 2,227 ms and 3,823 ms for
block prefill, and 91 ms and 140 ms per short decode step for 4B and 9B,
respectively. Both also answered `Berlin` through `phlegm run` and HTTP, at
capacity 8,192. The same-GGUF CPU comparisons each scored 510 fixed positions.
The 4B had mean KL divergence 0.01870 nats, 93.5% top agreement, and perplexity
13.920 versus 14.102. The 9B had mean KL divergence 0.01810 nats, 93.3% top
agreement, and perplexity 10.663 versus 10.507. These samples leave the
broader model-quality gate open. Evidence is `qwen35-{4b,9b}-compact-{decode,block}.log`,
`Qwen3.5-{4B,9B}-phlegm-serve.response.json`. Score file SHA-256 values are
`7728277c096cd407174549039c00dd550f1e935578d30bd75b22c0c318789c51` for 4B
and `b7a376a71d0afa5c07b30534e63bb6fdda23e723eaa996a93586fb931b9b2d4d` for 9B.

Phlegm development reports confirmed `layer-major` with the compact Q4 packs
on the Windows Strix NPU. Each cell is a median of three measured runs after
one warmup, with 32 generated tokens.

| Input tokens | 4B prefill tok/s | 4B decode tok/s | 9B prefill tok/s | 9B decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 213.03 | 10.78 | 126.87 | 7.03 |
| 1,024 | 231.00 | 10.43 | 134.88 | 6.82 |
| 2,048 | 238.27 | 9.67 | 139.67 | 6.47 |
| 4,096 | 228.82 | 8.39 | 136.71 | 5.88 |

The report files are `Qwen3.5-{4B,9B}-layer-major-phlegm-bench-v1.json`. SHA-256
values are `7f619c5ade505b8dc463a85877cc34c522ac68f1ca9debf095e34e01a08dd0ca`
for 4B and `d0854ece74beb567d204977ed55df4a59b0140b5096b3577537ab365569ba289`
for 9B.

## Broader same-GGUF likelihood gate

The current quality reports sample two 512-token blocks. The broader
matrix uses eight fresh 512-token blocks (2,040 scored positions) plus 128
positions at `[4032, 4160)` after a warm prefix. Both arms use the original
GGUF and the same WikiText-2 token IDs. The NPU cached pass takes the first
4,032 tokens as its prefix and scores the remaining tokens after the append
using the independent llama.cpp 4,608-token reference file. This also covers
the absolute 4,096-token boundary. The subset mode keeps the full prefix
logits out of the capture.

The updated scorer reproduced the existing 4B score report byte for byte,
scored a requested nine-position subset from that run, and rejected a range
outside the CPU reference window. The 0.6B scored 42.701 versus 42.445 CPU
PPL across 2,040 fresh positions (+0.60%) and 27.473 versus 27.643 CPU PPL
across the 128 cached positions (−0.61%). The score files in
`quality-matrix/Qwen3-0.6B/{fresh-512,cached-4k}/score.json` have SHA-256
values `b00db3b52c4be1e68e73a998f7b717041b7150c97bd1db87d88d993e645e70e1`
and `0b3157b3bc2bccdb9b312f2d35bed3ded3ebae4617fe69e6e49c57b586c8ae3b`.
The 2B scores were 24.169 versus 24.200 CPU PPL across the fresh positions
(−0.13%) and 15.599 versus 15.824 CPU PPL after the warm prefix (−1.42%).
Mean KL was 0.00392 and 0.00317 nats respectively. The corresponding 2B
score file hashes are `64f91ae58004da3218c511f13d6ca8a0a277c1959f0f70fb99be03717f6063a5`
and `91cf72c93af28b1112968081046925cdc5ce1bc9dcca0597dc52248c10133d3d`.
The 4B scored 17.848 versus 17.994 CPU PPL across the fresh positions
(−0.81%) and 11.617 versus 11.236 CPU PPL after the warm prefix (+3.39%).
Mean KL was 0.01632 and 0.02387 nats respectively. The cached increase was
6.80% over positions 4,032–4,095 and 0.10% over 4,096–4,159. The largest
next-token log-probability difference was 2.079 nats at position 4,039.
The fresh and cached score file hashes are
`e626f8d0207c33cfe3cf6d20a9e4741e8b6ee08cba8ae7c68d3c2696f2616b92`
and `6ed282973240a5e6d867e936a406af67142df81b463b8e315094366c4fd39e35`.
A same-position uninterrupted-prefill comparison sampled five locations
around the split. The 9B scored
15.041 versus 14.972 CPU PPL across the fresh positions (+0.46%) and 10.552
versus 10.629 CPU PPL after the warm prefix (−0.73%). Mean KL was 0.01633
and 0.01190 nats respectively. The 9B score file hashes are
`afd5e08fce79d824d8ecddcf7aeb94c7229a31dda4cc6df720a41a05c566259a`
and `f7cde90821491e65491f0d7804d990ae9a55af9e0ac8d7e770283b5d52cb2b85`.

The 4B quality manifest and scheduler select the 8,192-row flash stream
for the whole cached append at positions 4,032–4,159. An uninterrupted
prefill places positions 4,032–4,095 in a 4,096-row flash stream, and
positions 4,096–4,159 in the 8,192-row stream. This is a second difference
alongside the shifted 256-query block. The five-position NPU result
matched argmax in every case. At 4,039, 4,095 and 4,159 the entire
normalized distribution was identical. At 4,039 both NPU paths gave
the target `−7.93819` log-probability, versus `−5.85914` on the
original CPU reference. The maximum fresh-to-cached KL was
0.0000923 nats and the maximum target log-probability difference was
0.00387 nats. The comparison used independent prompt truncations to
read the fresh logits, so retain the complete same-length check.
`fresh-control/compare.json` SHA-256 is
`027d106ebd810a0b60ba1f3119248e3b173202776ab5ab4ca0e496e210569638`.

The independent CPU-only llama.cpp control evaluated the same GGUF,
positions and targets from the 4,608-token likelihood fixture. Splits
at 4,032 and 4,096 left all 128 target log-probabilities and argmax IDs
unchanged relative to uninterrupted CPU prefill. Uninterrupted perplexity was
11.22558 versus 11.23586 in the earlier llama-perplexity reference.
The different CPU build changed target log-probability by up to 0.33218
nats, at position 4,039. The original NPU-versus-CPU discrepancy at that
position was 2.079 nats. The result establishes CPU split parity on
this fixture.
`4b-quality-split-regression/cpu-no-offload/summary.json` SHA-256 is
`75f615db8471bdc30275336090020e1b61602aa210d02177974175eb003d7f24`.

The complete NPU control fixes the prompt length at 4,160. It captures
all 128 corresponding logits from an uninterrupted prefill and compares
them with the original 4,032-token split. An aligned split at 4,096
checks the 64 positions after that boundary. Both new arms use the
cached arm's pinned CLI, manifest and token IDs. The scorer reports
target likelihood, top-token agreement and KL on each side of the
boundary and retains the scored rows. The 4,032 split matched every
argmax and target log-probability, with zero KL at all 128 positions.
The aligned 4,096 split matched the same metrics across all 64 positions
after the boundary. The +3.39% CPU-relative PPL difference remains a
backend quality gap on this fixture. It appears with both uninterrupted
and cached prefill.

In the 128-position comparison, the first 64 positions contribute a
6.80% perplexity increase and the last 64 contribute 0.10%. Position
4,039 alone contributes 2.079 of the 4.273 net excess nats. Omitting
that one position as a sensitivity check gives +1.74% across the other
127 positions. The reported quality result uses all 128 positions.
`cached-4k/same-length-control/summary.json` SHA-256 is
`b1ecced40f60a41a7bb3eeb8ea7f1ba2fb55fd20b97361671e6b43c20b48a3e9`.
The `rows.json` SHA-256 in the same folder is
`ee31ae22fb7069d06128b51fa3e27ffc9ee915740aba869588e82595ce233c0a`.

## Phlegm layer profiling

A Windows MSVC experiment enabled the existing AVX-512 fused DeltaNet
recurrence for the 9B host geometry. In four runs with four OpenMP
threads, alternating baseline, candidate, candidate, baseline, median
recurrence time after the first block was 5.81 ms baseline and 5.70 ms
candidate per 256-token block. The ranges overlapped. Keep the Windows
baseline. Output and state bytes across full and partial blocks matched
exactly in all four runs. The expanded scalar fixture also passed for
128-wide heads with both grouped and tiled key mapping. Artifacts are in
`block-host-msvc/`. The diagnostic state/output SHA-256 is
`93dc2b4bd799fa322fa515809a9ca271108864b9e9916b0c0b633c0da8a30248`.

The earlier per-layer captures for Qwen3-0.6B at 4,096 and 32,756 tokens contain
eight `step` rows each with median wall times of approximately 76.5 and
503.6 ms respectively. Neither capture includes a block prefill record.
The step counters attribute most of that wall time to `host_ms`, which includes
NPU waits on this route. The accumulated dispatch intervals can exceed wall
time when submits overlap. These are development timings.

The engine now emits the existing profiling records from both dense
layer-major prefill schedules. Each request records its first token position
so a trace can be aligned with the prompt and subsequent decode. The
dedicated Phlegm adapter starts an independent trace for each serving bridge
loaded with `PHLEGM_NPU_PROFILE_DIR` set. `phlegm bench` keeps its existing
environment isolation. The [summarizer](../../../benchmarks/reference/qwen_dense/summarize_profile.py)
validated and grouped both historical captures and rejects incomplete layer
sets.

The source-built Phlegm pair produced one live 4,064-token prefill profile
and post-prefill decode rows for all four models. Their
requests recalled all three seeded codes. These are single-request route
diagnostics, with the pinned release GGUF and the native-flash control
bundles, on the Windows Strix NPU.

| Model | Prefill wall | Projection accounting | Median decode step | Decode rows |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 2,846 ms | 278 ms | 76.1 ms | 29 |
| Qwen3.5-2B | 12,696 ms | 7,308 ms | 77.4 ms | 5 |
| Qwen3.5-4B | 17,617 ms | 9,152 ms | 135.0 ms | 5 |
| Qwen3.5-9B | 29,005 ms | 18,766 ms | 181.3 ms | 5 |

| Host prefill stage, sum across layers | 0.6B ms | 2B ms | 4B ms | 9B ms |
|---|---:|---:|---:|---:|
| Input normalization | 64 | 80 | 122 | 183 |
| GEMM input tiling | 147 | 468 | 864 | 1,139 |
| GEMM output transpose and conversion | 591 | 1,752 | 1,810 | 2,380 |
| Attention and FFN tail | 636 | 121 | 217 | 338 |
| DeltaNet convolution | — | 898 | 1,492 | 1,687 |
| DeltaNet recurrence | — | 949 | 1,981 | 2,204 |
| Buffer synchronization | 64 | 256 | 367 | 408 |
| Dense FFN activation and residual accounting | — | 450 | 900 | 1,130 |

Projection and full attention execute on the NPU. Attention accounting
includes host preparation and dispatch, and the prefill subintervals can
overlap. Decode `host_ms` includes time spent waiting for the NPU. Separate
decode-stage timings and utilization remain open. The summaries in
`profile-bridge/<size>/summary.json` have these SHA-256 digests in size order.

- 0.6B `59cf5c3b25246b13b44820abbc125efd05f101f969d1022ea3277f81f92c92af`
- 2B `050207a32d50a99e2a0cb67a96e28073d001e781e3cfddcd31be015f4aaf6ac3`
- 4B `03c54da09227918e5a01abda9bfa720c65c09543eb4b0ffed6bd29f0ebe6e20e`
- 9B `ff84c320562deb4e4dff7e53d9868ead4b933719da05394ada7907d47720b18e`

At this prompt length, DeltaNet convolution and recurrence sum to
1.85, 3.47 and 3.89 s for 2B, 4B and 9B. Those interval sums equal 15%,
20% and 13% of the corresponding wall times. The host work can overlap
projection dispatch, so the percentages describe the measured stages.
An isolated resident DeltaNet recurrence compiled for 128 and 256
tokens with 4,528 of 16,384 B program memory, 58,624 of 65,536 B L1
including stack, and 8 of 16 local DMA descriptors. The one-head
128-wide Float32 fixture produced bit-identical recurrent state and
outputs for one 256-token block and two chained 128-token blocks.
Against an independent Float64 oracle the worst row relative max
errors were 2.51e-5 for state and 4.70e-5 for output. The comparison
SHA-256 is `22bacd37d7d476613c654b8751cb64740a0f080815d6bdf45e9fd809c9cc6484`
under `qwen-dense-dn-block/`. These results cover one isolated head.
The model route still needs integration and end-to-end profiling.

An FFN residual experiment added the down-projection transpose
straight into the activation rows. At 4,096 padded tokens, this
removes 1.50, 2.50 and 4.00 GiB of logical scratch traffic in size
order. The built implementation matched the scalar reference across
99 shapes. The check log SHA-256 is
`9b10bfa82fb41523b9b4ca459a61fd5a91d4d8655ed4cfc56faefd9f0146db54` under
`qwen-dense-prefill-residual/`.

A full ABBA run used the same binary and kernel bundle per model,
4,093 real prompt tokens, staged prefill and four-token generation.
All 16 full-vocabulary logits dumps per size matched byte for byte.
The two-sample wall-time midpoints were 9.033 to 8.854 s for 2B
(−1.98%), 20.013 to 20.094 s for 4B (+0.40%), and 29.479 to 29.553 s
for 9B (+0.25%). All three exclusive windows recorded Performance mode
without standby. The combined transpose and shared FFN timers dropped
by only 0.35–1.28%, and total host time did not decrease. The measured
wall-time improvement on 2B was comparable to the 1.83% spread
between its controls. The experiment remains archived outside the
release engine. The summary SHA-256 is
`b7538ac35d514ddbdfedc69901ad19b01822202fe8c17f2a1d2691b9a6787180`
under `qwen-dense-prefill-residual/compare-20261201-131402/`.

The corrected-build decode probe replayed each layer's program in isolation,
with cold layer weights, and in full model order. The four models finished
without standby in NPU Performance mode. These runs used synthetic KV
at positions 0, 8,192 and 32,512 to isolate the cost of the selected window.

| Model | Serial dispatch ms at 0 / 8,192 / 32,512 | Submit-ahead step ms at 0 / 8,192 / 32,512 | Streamed MiB at 32,512 |
|---|---:|---:|---:|
| Qwen3-0.6B | 21.3 / 81.8 / 277.6 | 14.4 / 77.9 / 266.1 | 3,980 |
| Qwen3.5-2B | 63.2 / 94.0 / 180.0 | 63.1 / 92.3 / 181.4 | 2,607 |
| Qwen3.5-4B | 89.4 / 153.6 / 340.7 | 87.7 / 152.1 / 338.9 | 3,960 |
| Qwen3.5-9B | 139.5 / 203.1 / 389.8 | 139.3 / 201.2 / 387.2 | 6,349 |

The serial column is the mean of four full dispatch replays. The
submit-ahead column is the median of ten decode steps. Embedding and
position patching took at most 0.08 and 0.01 ms, respectively. Unattributed
serial overhead ranged from 0.09 to 4.06 ms. At depth 32,512 the
Qwen3.5 full-attention `ax` stream consumed about 130, 270 and 280 ms
per step for 2B, 4B and 9B. Each call streamed 63.5 MiB of state on 2B
and 127 MiB on 4B and 9B. Those full-attention calls delivered 5.6–7.1
GiB/s, compared with 37.3–42.5 GiB/s on the linear `lx` calls in the
same runs. On the 0.6B, the 28 `dx` calls streamed 127 MiB of state each.
The current step schedule tracks its dispatch costs at depth. Reducing
KV traffic and improving full-attention stream throughput are the
remaining decode work. `decode-floor/summary.json` records the CLI,
manifest, log and power hashes. Its SHA-256 is
`87ffdf77d9a20ff8af0ae661f6068a30a96b74685be62ec89aafb7f78b59ee4d`.

The 0.6B `ATTN_NULL=1` diagnostic measured the cost of attention with
the current sliced-KV transfers in place. At synthetic position 32,512,
the two normal runs were 266.1 and 266.0 ms per step and the two
arithmetic-disabled runs were 108.6 and 110.0 ms. The cost removed in
the alternating comparison was 156.75 ms, or 59%. At position 0, all
four runs were 14.3–14.6 ms. At 32K, all four retained 28 `dx` calls and
136.5 MiB per call. The power mode stayed Performance and the log
reports no standby. The normal and diagnostic xclbins differed while
both retained instruction SHA-256
`9347f92d2c32f4151404cdc2c0e4a1109a5e401df3b628c956d070cc2648e4c3`.
The ~109 ms diagnostic step describes the remaining cost at the current
transfer schedule. Vulkan measured ~67.8 ms with a real 32K history.
The null image is a diagnostic and does not produce valid answers.
The raw logs and image receipts are under `decode-null/`.

For 9B at the same synthetic position, the normal steps were 388.8
and 385.0 ms. With attention arithmetic disabled, they were 214.4 and
216.6 ms. The paired saving was 171.4 ms, or 44%. All four kept eight
`ax` calls at 252.4 MiB per call and identical instruction streams.
The remaining time includes KV and weight transfers, DeltaNet layers
and the output head. The paired report re-hashes the actual control and
probe files and validates dispatch counts, transfer sizes and power.
`decode-null/summary.json` has SHA-256
`69c9b0b84fc041aaf9b80ab7cdc4856f167e223aed941a5f173a2aa8470190c1`.

The raw dispatch means give a decode budget for the scalar KV experiment.
The table holds the measured non-`ax` dispatches at position 32,512 fixed
and models replacing the deep `ax` time with its measured time at
position 0. The calculation uses serial replay throughout.

| Model | Deep `ax` ms | Other deep dispatches ms | Shallow `ax` ms | Modeled total ms |
|---|---:|---:|---:|---:|
| Qwen3.5-2B | 130.12 | 49.87 | 14.12 | 64.00 |
| Qwen3.5-4B | 269.86 | 70.89 | 20.26 | 91.15 |
| Qwen3.5-9B | 280.08 | 109.70 | 30.58 | 140.28 |

The measured Vulkan steps at 32,641 prompt tokens took about 28.4 ms on
2B and 63.6 ms on 4B. Both budgets are below the measured cost of the
remaining NPU dispatches even with `ax` removed. The NPU and Vulkan time
measurements use synthetic KV and real prompts respectively. DeltaNet
layers account for most of the remaining NPU time. The output head alone
takes 11.26, 14.03 and 22.32 ms in size order.

The 0.6B Qwen3 GGUF's 16 query heads and eight KV heads support a
grouped fused decode schedule. With `ATTN_KVSLICE=1` and the
`ATTN_QWEN_GQA2=1`, `ATTN_G5_JT=1`, `ATTN_G5_JT_U=2` probes, one
attention core owns both query heads per KV head. The build uses
14,496 of 16,384 B of program memory, 46,368 of 65,536 B of L1 including
stack, and 8 of 16 local DMA descriptors. Its manifest keeps the same
`dx` call and cache layout. A full-vocabulary comparison matched all
32 logits dumps byte for byte across cold, short history, 4,097-token
block prefill and 32,756-token block prefill fixtures. The parity CSV
SHA-256 is `6aa97347412044a807f94c59cf71d56426940e2e1c26b83c32354511f9a4f0a7`
under `qwen-dense-0p6b-gqa2/parity/`.

A separate exclusive ABBA timing in Performance mode captured 12
synthetic-history samples without standby. At position 8,192, the
step midpoint dropped from 78.00 to 45.40 ms. At 32,512 it dropped
from 266.10 to 136.45 ms, a 1.95× throughput gain. At position 0 it
rose from 14.35 to 14.85 ms. All 28 DX dispatches and the runtime's
reported DX bytes per step stayed equal at each position. The
32,756-token live decode fixture also moved from 3.70 to 7.17 tok/s
in the single parity run. The timing CSV SHA-256 is
`e632ec7a0aab9e9946383bb513d625d00fffd1b22658811019c56223cba6f662`
under `qwen-dense-0p6b-gqa2/timing-20261201-125353/`. The toolchain
record hashes the emitted instruction stream and image.

The opt-in candidate produced byte-identical full-vocabulary logits
for all 1,024 teacher-forced positions across two 512-token text
chunks. The same-GGUF CPU comparison scored 510 positions for both
arms. Mean KL was 0.07303 and PPL was 56.8185 on NPU versus 53.7973
on CPU (+5.62%) on this sequential decode fixture. The original and
grouped NPU runs made identical predictions. The standalone
quality score SHA-256 is
`9f299fcc40c9d38b5ee142f58661322633f50f1f01ba3b7bf1606618d65cbfc2`
under `qwen-dense-0p6b-gqa2/quality/candidate/`.

Phlegm prompt lookup reproduced the greedy continuation exactly
on ordinary, code, copy and cached-prefix requests. With lookup
enabled, the fixture speed ratios were 0.93×, 1.04×, 1.44× and
1.00× respectively. The power log records no standby. The response
SHA-256 values are
`87966a3eb66227ab631c96d54dc6227d0f3b5aded2d2a55f5399dd7315e3d1db`
(off) and
`999d10c938c02e3ee131555336fe94b0ce73795b682319796efee8c4c6686331`
(lookup) under the `Qwen3-0.6B-phlegm-lookup-grouped-gqa2-` prefix.
Keep lookup opt-in.

The grouped candidate also passed the tagged Phlegm v0.1.0 application
benchmark at all four depths. Report SHA-256
`538572be329704a9a53a9c739947eaaf6fb226b42e011a16bdc6cf8bb928d9f1`
under `qwen-dense-0p6b-gqa2/phlegm-tagged/`.

| Prompt tokens | Baseline prefill tok/s | Grouped prefill tok/s | Baseline decode tok/s | Grouped decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 1,131.22 | 793.20 | 51.44 | 57.01 |
| 1,024 | 1,347.21 | 940.18 | 42.61 | 51.34 |
| 2,048 | 1,440.76 | 998.09 | 31.97 | 42.85 |
| 4,096 | 1,355.89 | 1,024.51 | 21.15 | 32.27 |

These runs used the same frontend, adapter, prompts, GGUF, runtime
settings and NPU power mode. They took place in separate windows. The
grouped runner logged no standby. At 4,096 the grouped candidate
decoded 52.6% faster and recorded 24.4% lower prefill throughput.
The same-window ABBA comparison used the same Phlegm build and GGUF
and changed only the kernel bundle. All four reports passed validation
under Performance mode with no standby. At 4,096 the large prefill
difference did not reproduce (1,013.18 versus 1,011.56 tok/s).
Decode still rose from 21.09 to 31.91 tok/s (+51.3%). At 512, 1,024 and
2,048 the grouped prefill differences were +0.9%, −4.6% and −1.5%.
The four raw reports and Arbiter receipt `r_c88da0d58aa2` are linked
by the summary SHA-256
`517a9d479d57462e55dc97f9da820de9b442efe6c98ca54a8f6bce198e5f15c3`
under `qwen-dense-0p6b-gqa2/phlegm-tagged-abba/`.

The grouped 0.6B bundle then completed a matched NPU and llama.cpp
Vulkan context sweep on the same pinned GGUF, prompt prefixes and
127-token forced continuations as the earlier baseline. All eight
arms have distinct nonoverlapping reservations, uninterrupted power
logs and matching runner metadata. Both backends repeated the same
within-backend greedy outputs across their two arms.

| Prompt tokens | NPU prefill tok/s | Grouped NPU decode tok/s | Vulkan prefill tok/s | Vulkan decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 759.62 | 56.68 | 3,114.50 | 130.45 |
| 2,048 | 949.46 | 42.76 | 2,602.95 | 93.48 |
| 8,192 | 943.47 | 21.49 | 1,349.81 | 46.94 |
| 32,641 | 733.71 | 7.16 | 485.32 | 15.46 |

At the deepest point the grouped NPU decodes 1.92× as fast as the
earlier ungrouped bundle. In the grouped sweep, Vulkan decodes 2.16×
as fast as the NPU and the NPU prefills 1.51× as fast as Vulkan. The
kernel manifest and harness hashes changed from the earlier sweep.
The harness change added the explicit kernel path override. Model,
prompt and backend worker hashes match.

The grouped curve summary SHA-256 is
`fe32bfb79bcabf2030c7ff68deaf9f375e8deb58d2395826f3e0015ec2e9c0bc`. Its evidence file has SHA-256
`1c6a2626c13b7d64bb8a094ce77690a2c1fbf2a4b1e34ea9f12a8ce8c47b6e5b`
under `vulkan-survey-0p6b-grouped/0.6B/`. The grouped-layout DMA-only diagnostic used byte-identical instructions
and kept the same 28 DX dispatches and reported transfer sizes. With the cached scoring and
accumulation disabled, the 32,512 step midpoint was 109.85 ms versus
137.55 ms for the full grouped kernel. The complete step took 1.25×
as long as the diagnostic. This reference includes the other layer
and output-head work. The power mode stayed at Performance and no
standby occurred. Receipt `r_18ed4d8c1e9b` and a rehash of the
control/probe artifacts passed. Summary SHA-256
`f65a84272272143c8d4df0440cef4137f84c527558eaef2587e0cd1b1884423b`
under `decode-null-grouped/`.

The four-row sliced Qwen3-0.6B DX geometry now selects
the measured grouping and joint-tree scorer by default. The isolated
default build ran with the three grouped probe variables unset.
Its instruction stream matched the tuned build byte for byte. The
default image matched all 32 full-vocabulary outputs from that build
across cold, short, 4,097-token, and 32,756-token fixtures. The
parity CSV SHA-256 is
`6aa97347412044a807f94c59cf71d56426940e2e1c26b83c32354511f9a4f0a7`
under `qwen-dense-0p6b-gqa2/parity-default/`. The fallback build
remains available with `ATTN_QWEN_GQA2=0`.

The rebuilt default passed Phlegm v0.1.0 validation on 512, 1,024,
2,048 and 4,096 input tokens, with one warmup and three 128-token
trials per depth. Its median 4,096 rates were 1,081.06 prefill and
32.07 decode tok/s. Performance mode, receipt `r_5bed056a3762`
and an uninterrupted power log were verified. The report SHA-256
is `7e6ebe6a62d11463e3f42eb6d7ecaaefdacee4b1a5a5c95a5f2a75c80f4b13b7`
under `phlegm-paired-20261201-140620/`.

The rebuilt grouped bundle also returned `Berlin` through `phlegm run`
and passed HTTP reasoning and the tool round trip. At the 32,768
context setting, a fresh HTTP request read 32,704 uncached tokens
and returned the same generated text as the control, including all
three recall keys in order. The prompt token hash matched and the
power log recorded no standby. Wall time was 40.52 s. Evidence SHA-256 values
are listed below, with application artifacts under `qwen-dense-artifacts/`.

| Artifact | SHA-256 |
|---|---|
| `qwen-dense-0p6b-gqa2/qwen3-0.6b-default-bundle/manifest.json` | `acc04bad8c4d3dccea267f7609537cd9343142a6f1256d953ccd67b1121cb26e` |
| `Qwen3-0.6B-phlegm-run-grouped-default.log` | `4dc9c8ee6f494b8ac2bc37b369b0b66e1ab100b4eeaf57ec715a72634b043ce9` |
| `Qwen3-0.6B-phlegm-features-grouped-default.response.json` | `ed41257017ad184a96842e5e18163b42d4e31eedddb42ff240f948ad7480be33` |
| `Qwen3-0.6B-32768-recall-1-grouped-default.response.json` | `4519a8514490bab156bd46d599e8a48d22b48578be22414d5594d5dbd1c18829` |
| `Qwen3-0.6B-32768-recall-1-grouped-default.power.json` | `4aeaa2056a45dac4cdea51994ab0bcacb6400517146b4fc6066dfde242187150` |

The Qwen3.5-2B block-only scalar AX probe used two and four cached
rows per score block. Its two-head-per-core geometry required the
generic scorer instead of the four-head tree. The two widths used
13,728 B and 14,720 B of program memory. The four-row compiler project
used 54,784 B of L1 including stack and 11 of 16 local DMA descriptors.
Its budget report SHA-256 is
`3c14989ac6b90b46f227bd1d77b3c01d21cb3fba2da6cfeb7794f869aaf9ac79`. The compiler regenerated both image and control stream.
The emitted instruction templates have the same bytes as the
control. The manifest supplies the new row count through `rb` so
the existing runtime patches the padded cache length.

All three arms completed ordinary decode, a nine-token history,
decode after 4,096 real prompt tokens and a synthetic address check
at position 262,143. Each blocked variant first diverged on the
sixth cold-start prediction, where the control's two logits differed
by 0.00054. Before that divergence the compared logits correlated at
least 0.999987. The eight outputs after real block prefill kept the
same greedy tokens in both blocked arms. The synthetic final-position
probe verified the cache bound and finite logits. The smoke summary
SHA-256 is
`47154bb4d9714a3bb0a6fcdfd5cb752df0681daed96fa7312ad681250f239b24`
under `qwen-dense-q35-ax-block/smoke-20261201-133655/`.

| Synthetic position | Control step ms | Two-row step ms | Four-row step ms |
|---:|---:|---:|---:|
| 0 | 65.20 | 65.35 | 65.20 |
| 8,192 | 97.25 | 92.95 | 86.85 |
| 32,512 | 184.30 | 172.65 | 149.85 |

The same-window comparison alternated three variants and then
reversed their order. Each position had two samples per variant.
At 32,512, four-row blocking cut the whole step by 18.7% and the
mean AX dispatch from 22.23 to 16.40 ms. The NPU stayed in Performance
mode and Windows recorded no standby. Arbiter receipt
`r_103408ecbc1c` and all 18 raw log hashes passed. The timing
CSV SHA-256 is
`04af03453bd3dc05c1058bb6f559cfea9a4a8e84f1288e96c21ba5b98ede8075`
under `qwen-dense-q35-ax-block/timing-20261201-133958/`.

On two teacher-forced text chunks, the four-row kernel and control
each scored 510 scalar-decode positions against the same-GGUF
llama.cpp CPU reference. Mean KL was 0.003230 versus 0.003226 for
the control. Perplexity was 12.4774 versus 12.4797, with CPU at
12.4895. Top-token agreement with CPU was 97.45% versus 97.65%.
Score SHA-256 values are
`bcb81600341d09e1cab6d2b47e2c325a5a2fb2dfbdece8be3148cc8121ba1446`
(control) and
`fe3de083f620ccfc82717ff030a92cc0dfa7e8b81c0af181ed3998c852576def`
(four rows). The unchanged release MTP verifier produced the same
48 greedy tokens as plain decode for each arm in the speculative
fixture. Its exact verifier check passed the control and failed
the four-row arm. Replaying a scalar step within the four-row
path was bit-identical. Cross-path verifier and post-commit
comparisons differed by up to 0.0587 logits. The unchanged verifier's verdict CSV SHA-256 is
`2cf57ef77246f7a3acb02fd643a45416567d227c13e45fbbb09755a20b28d200`
under `qwen-dense-q35-ax-block/quality-4-20261201-134405/`.

The matching four-row two-token verifier reused the scalar
attention body and the existing per-row `attnpos` patch, with
`rb=4` on both descriptors. It fit 14,800 of 16,384 B of program
memory, 65,280 of 65,536 B of L1 including stack, and 11 of 16 local
DMA descriptors. The budget SHA-256 is
`a67bd1b3b24e5ae67e02c64bbe41f54c914bd31a97d8752ed9880b671a038ec6`.

The paired images matched all full-vocabulary verifier rows and
post-commit scalar steps bit for bit in two six-cycle fixtures.
One started from a single token and the other used nine prompt
tokens. Both alternated full and partial commits. The paired
bundle also matched all 48 speculative tokens. The measured
short fixture took 66.6 ms/token for plain decode and 56.1 ms/token
with MTP. Its three log hashes are in the checks CSV with SHA-256
`88aaf312e961608a3183d0f1119af3719f9ffa1912c2fbba26d2e7c95ab07e25`
under `qwen-dense-q35-ax-block/verify-paired-20261201-135529/`.

The source option `QWEN35_GGUF_AX_BLOCK4=1` selects both shapes
for the measured 2B, 4B and 9B GGUF geometries. The integrated export rebuilt the scalar
and verifier images together. The instruction streams matched the
isolated pair, both compiler budget checks passed, and both rollback
fixtures and the 48-token speculative fixture passed again. Its
checks CSV SHA-256 is
`d063b2f8039a516deafa7038bafbecd5e1d763da44e157c48843b790b480efa4`
under `qwen-dense-q35-ax-block/verify-bundle-4-integrated-20261201-140528/`.
The integrated pair passed tagged Phlegm v0.1.0 validation with one
warmup and three 128-token trials at 512, 1,024, 2,048 and 4,096
input tokens. Prefill/decode rates were 384.32/14.69, 435.75/14.45,
460.84/13.96 and 474.80/12.93 tok/s. The model files, prompt IDs,
adapter and NPU driver matched the earlier tagged 2B run. The
iGPU driver changed from 32.0.31041.1004 to 32.0.31044.1004
between windows. The two reports provide application evidence
for their respective configurations. The 18.7% 32K result
comes from the separate matched NPU timing.

The integrated benchmark used Performance mode without standby.
Receipt `r_7905ac3b56b3` and all 12 measured samples passed
validation. Its report SHA-256 is
`2601d0078a736eaca97984e7d29ee16f967be4d0d4400c0d56139428956b50c1`
under `phlegm-paired-20261201-140620/`.

The Qwen3.5-4B scalar trial used the existing four-head tree
scorer. Both images compiled and passed the device budget check.

| AX row block | Program B | L1 and stack B | Local DMA descriptors |
|---:|---:|---:|---:|
| 2 | 13,456 | 55,552 | 7 |
| 4 | 14,448 | 55,840 | 11 |

The two compiler budget reports have SHA-256
`9b8ecc303e6c227532d27f19d7db48405423dd1bbd4930fb95fe64998a6b98f1`
and
`d4db7f906366f2842ffd276de5c1788c8a2bef66663c6ea5263545d140f6766e`,
respectively. Both blocked images generated the same greedy tokens
as the release image in the cold, nine-token, and 4,096-token real
fixtures. The minimum full-vocabulary correlation over the
real fixtures was 0.999802 for two rows and 0.999501 for four.
Both completed a synthetic decode at the final native position
262,143. On that synthetic input, both chose token
`6843` where the release image chose `846`.
The release logits for those two tokens differed by
0.01339. The smoke report SHA-256 is
`f3234ab092cda52dfe845ceacde328c998e86475c96f2fb10d75d7c656015776`
under `qwen-dense-q35-ax-block/smoke-4b-20261201-141534/`.
The matched ABCCBA run passed all 18 raw-log hashes, used
Performance mode without standby, and retained eight AX dispatches
per token at every depth. The four-row image was fastest at 32,512.

| Synthetic position | Release step ms | Two-row step ms | Four-row step ms |
|---:|---:|---:|---:|
| 0 | 92.65 | 91.60 | 91.95 |
| 8,192 | 152.75 | 128.80 | 127.70 |
| 32,512 | 343.05 | 235.75 | 223.90 |

At 32,512, four rows reduced the whole step by 34.7% and the mean AX
dispatch from 33.87 to 19.05 ms. Arbiter receipt
`r_d1a1fc105001` and the timing CSV SHA-256
`b889ed9125cb1cfe8230a04c2c3d43f7c49c82cb12ba20bfa6f89d167e9348e6`
are under `qwen-dense-q35-ax-block/timing-4b-20261201-141938/`.
A matching four-row verifier compiled at 14,528 B of program
memory, 55,840 B of local data including stack and 11 of 16
local DMA descriptors. The budget SHA-256 is
`2a4238d72c1c83496e9187843a3176f8b62fa5cf66d70f7fabf662e3e7555c2b`
under `qwen-dense-q35-ax-block/`. The ordinary host patch test
also checks two block-padded verifier rows spanning the last
four-row boundary and ending at position 262,143.

The paired 4B NPU images passed six full and partial commit cycles
from both the cold and the nine-token fixture. All verifier rows and
post-commit scalar logits matched exactly. Speculation reproduced
48 greedy tokens. In that short fixture its plain step was 91.1 ms
and MTP averaged 80.8 ms per token. The checks CSV SHA-256 is
`43023bdcd4be735e58684c5bf0c4c884ab553d7654400f8c50bf26b3d83be2de`
under `qwen-dense-q35-ax-block/verify-bundle-4-4b-paired-20261201-143205/`.
The paired build flag now includes the measured 4B geometry and
passes the focused manifest tests.

The four-row pair and control each scored 510 teacher-forced
positions against the same-GGUF llama.cpp CPU reference. The paired
run measured KL 0.018859 and PPL 13.9196, versus 0.018720 and 13.9212
for the release image, with CPU PPL 14.1024. CPU top-token agreement
was 92.94% versus 93.14%. Both NPU bundles passed exact verifier
rollback and the speculative fixture. The score SHA-256 values are
`068fc83d78bb11a9befe47314b0f8dcd8996ef51c3bc47c89da790d71330ee63`
(control) and
`c37d4e52ba0dd7f508fef5c8c0c24ff1ebb4338c2eb7cd8218c088e1a2afede5`
(paired). The MTP verdict CSV SHA-256 is
`b9d895009a514189f6442c49179fdbd0615b484b0744f9a0aaef073ad4163aac`.
All are under `qwen-dense-q35-ax-block/quality-4-4b-20261201-145356/`.
The integrated export rebuilt both streams from the tracked recipe and
passed exact cold and short-history verifier commits and 48-token greedy
MTP parity. The short fixture measured 92.1 ms per plain step and 82.5 ms
per MTP token (1.12×). Its manifest SHA-256 is
`cf36ab709f5429d2ff7978ecc59f8fce1ab0cdd1dd8b7ed94f26edb43fd77460`
under `qwen-dense-q35-ax-block/bundle-4-4b-integrated/`. The checks
CSV SHA-256 is `5513c4c7c9c82ade8941011bb8dae17c6ad164e35984fc6a2d57eb204ae4e1a6`
under `qwen-dense-q35-ax-block/verify-bundle-4-4b-integrated-20261201-150348/`.
Tagged Phlegm v0.1.0 validated the integrated bundle on all four
standard input depths under a single exclusive reservation. At
4,096 tokens it measured 205.94 prefill and 9.34 decode tok/s.
The earlier control measured 251.37 and 8.23 tok/s. The JSON
records agree on the frontend and bridge binaries, GGUF revision,
benchmark configuration, prompt IDs and NPU driver. The kernel
bundle and Radeon driver changed between captures. The candidate
recorded no standby, and the manifest changed only the scalar
and verifier attention block widths. The earlier 4,096-token prefill
samples ranged from 204.06 to 253.99 tok/s. Compare the two bundles in
one measurement window before attributing the difference to the
attention change.
The report SHA-256 is
`99affe4ef96ae95cf82d364283444bb986f7a1d94a27c9443c19c1781d4bec0c`
under `phlegm-paired-20261201-150442/Qwen3.5-4B.results.json`.

A same-window control–candidate–candidate–control run then validated
all four reports under receipt `r_dd4933130e04`. It used one warmup
and one measured 32-output-token trial at each input depth and had
no standby. All recorded settings and prompt IDs matched. Only the
kernel hash differed between arms. Wake and NPU power readings
stayed consistent. At 4,096 input tokens the results were:

| Arm | Prefill tok/s | Decode tok/s | Report SHA-256 |
|---|---:|---:|---|
| Control | 200.31 | 8.28 | `caef8948ce89d1bc2c8086bc85061617ab46fa455b7e0a48c35f4a132c035daa` |
| Four rows | 205.60 | 9.26 | `2ac9b3257e356b2b3f5dbff0c3f91b55bf64beb7504678ca123f32a065af154c` |
| Four rows | 205.38 | 9.42 | `db8683bd1df4aff732883eade1f78ea865825c05940976fb585023e36ec108a5` |
| Control | 243.77 | 8.37 | `19e4d685cac8b7359842c3fd31f4e3b1d780736562a9996d0a8991f4351ff414` |

Both candidate decode results exceeded both controls. The prefill
results fell within the control's spread. The last control also
ran faster at 1,024 and 2,048, while the other three arms stayed
within 0.5% of one another at each of those depths. Artifacts are
under `qwen-dense-q35-ax-block/phlegm-tagged-abba-4b-20261201-151722/`.

The stage profile repeated the four arms with one fixed 4,093-token
prompt, four host threads and one generated token in the native CLI.
First-token logits matched bit for bit in all four arms. Total
prefill times were 21.43, 21.34, 20.80 and 20.49 s. Summed DeltaNet
convolution and recurrence took 7.75, 7.78, 7.57 and 7.43 s, and
the prefill attention stage took 443, 425, 436 and 433 ms. The
candidate totals again fell within the control's spread. No stage
timing explained the larger last-control jump in the Phlegm run.
This diagnostic had exclusive receipt `r_fd002007afe1`, consistent
NPU Performance mode and no standby. The samples CSV SHA-256 is
`4c05650408de1d09901efa44aa8ac3317abb18c431fa48c51b161cc603790fca`,
with per-layer captures under `qwen-dense-prefill-residual/compare-ax-20261201-153634/4B/`.

Both Qwen3.5-9B scalar AX row blocks compiled and passed compiler
budget checks. The two-row kernel used 13,456 B of program memory,
63,488 B of L1 including stack and 7 of 16 local DMA descriptors.
The four-row kernel used 14,448 B, 63,488 B and 11 descriptors.
The budget report SHA-256 values are
`90b00183df867f88ce5d7a476dee488d6cecb5f0d51cbee4436db6e511ff8f64`
and
`5c218d56fdc7126c8474426a2bcee0c33fc0583257409f347a01f966fe07e39a`,
respectively, under `qwen-dense-q35-ax-block/`. Both images completed the device smoke fixtures and generated the
same greedy tokens as the release kernel after cold, short-history
and 4,096-token real prompts. The minimum full-vocabulary
correlations on those fixtures were 0.999987 for two rows and
0.999984 for four. Both reached the final native slot, 262,143,
with finite logits. On that synthetic zero-history cache fixture
the two blocked kernels agreed with one another and chose token
`12` where the release kernel chose `198`. The control's score gap
between those tokens was 0.27736 and the largest absolute change
was 0.75488. Keep the real long-context quality check open for the
selected configuration. The smoke report SHA-256 is
`ec1aa6f1f0f4f650e8ae3db1c48afbbe42c77afda20fab113f998cf349dc0371`
under `qwen-dense-q35-ax-block/smoke-9b-20261201-143259/`. The
matched ABCCBA timing run completed and all 18 raw-log hashes
passed. Performance mode stayed fixed, and Windows recorded no
standby. Each arm dispatched eight AX layers per step.

| Synthetic position | Release step ms | Two-row step ms | Four-row step ms |
|---:|---:|---:|---:|
| 0 | 138.80 | 137.60 | 139.15 |
| 8,192 | 200.10 | 174.65 | 169.75 |
| 32,512 | 386.90 | 280.65 | 267.05 |

At 32,512 the four-row image reduced full-step time by 31.0%
and mean AX dispatch time from 35.09 to 20.15 ms. Arbiter receipt
`r_62f2e83eb917` and timing CSV SHA-256
`c978443dfaf2a7b347c95d464112eb0d6c525d4fb3f2bcb918366c78ff4c1076`
are under `qwen-dense-q35-ax-block/timing-9b-20261201-144014/`.
The matching 9B verifier compiled with 14,528 B program
memory, 63,488 B local memory including stack and 11 of 16 local DMA
descriptors. Its budget SHA-256 is
`198d559113cdaff1342309b5869bc68dd603fe5b8ec23e78add8af6e1aea528d`.

The paired 9B images passed both six-cycle, bit-exact verifier
fixtures, including scalar logits after each commit. The MTP
fixture reproduced all 48 greedy tokens and took 116.5 ms/token
versus 147.0 for plain decode in that fixture. The three
runtime log hashes were verified. The checks CSV SHA-256 is
`4a659ace79fb4c803f05459bb24853d8098c7acf5700e3049473c90bb9a8bfec`
under `qwen-dense-q35-ax-block/verify-bundle-4-9b-paired-20261201-145202/`.

The tracked block4 build option now includes the measured 9B
geometry, with 142 focused tests passing across the dense recipes.
Both the four-row pair and the release bundle scored 510 teacher-forced
positions against the same GGUF in llama.cpp CPU. The pair measured
mean KL 0.018012 and PPL 10.6576, versus 0.017933 and 10.6603 for
the release bundle. They both agreed with the CPU top token on
93.33% of positions. Both passed exact verifier rollback and
reproduced all 48 greedy MTP tokens. In the four-row run MTP took
116.1 ms/token versus 142.6 ms for plain decode (1.23×).

| Artifact under `qwen-dense-q35-ax-block/quality-4-9b-20261201-151413/` | SHA-256 |
|---|---|
| `control/score.json` | `d2dc409760042898766a3dfa4f4e94401eed5eaf28b6c6331f5a0aa3ec38e55f` |
| `blocked/score.json` | `572c38c18d7dbc57f2b05a1d45d3aaae0f12890430403504d8db9f40b2f3b44c` |
| `mtp.csv` | `b9d895009a514189f6442c49179fdbd0615b484b0744f9a0aaef073ad4163aac` |
| `provenance.csv` | `d1796721a28d6b562eee80b7c39c11dd8ed001635fa898027d27eb84c8e4f339` |

An isolated build from the tracked recipe also regenerated both 9B
streams, using 14,448 B of program memory on the fullest scalar AX
core and 14,528 B on the verifier. The rebuilt bundle passed exact
cold and short-history rollback and 48-token MTP parity. In the
short fixture MTP took 112.6 ms/token versus 140.8 ms for plain
decode (1.25×). Its manifest SHA-256 is
`c7f1c48afeba3409e31b1c68f85b2e6a3f452707d9b42cb11797d8a2e52e2dbf`
under `qwen-dense-q35-ax-block/bundle-4-9b-integrated/`. The checks
CSV SHA-256 is `bd8117042dc37239b9a76bf906a2e5e87b9ffdfeb5ad64dbeb1e4b1cd729482e`
under `qwen-dense-q35-ax-block/verify-bundle-4-9b-integrated-20261201-153448/`.

The rebuilt bundle then repeated the real Phlegm HTTP fixture with
MTP configured, 262,112 uncached prompt tokens and a 262,144-token
capacity. The generated text was exactly `silver, green, violet`
and the prompt ID hash matched the control. The five-token answer
completed in 3,673.43 s, with no standby. This was a correctness
run with a named device reservation. The earlier 2,827.01 s run
and this replay do not establish a throughput comparison.
The rebuilt tagged application benchmark and memory gate remain open.

| Artifact under `qwen-dense-artifacts/` | SHA-256 |
|---|---|
| `Qwen3.5-9B-262144-recall-1-paired-native.response.json` | `940c5247635783bd3c70312be0194db9eb6a69f6a9963dbbb9468a710e0d2b93` |
| `Qwen3.5-9B-262144-recall-1-paired-native.power.json` | `1ceaf9f73b08982dc6223c1e016e04b3008b852d9b59cdb11a8376bd9b0dd35f` |
| `Qwen3.5-9B-262144-recall-1-paired-native.provenance.csv` | `4de4b4cee296a9bc3fcefac5082488497efd3ccf5e001b9149937623a0141b0c` |

GGUF metadata shows Q6_K output weights on all three Qwen3.5 candidates.
2B and 4B tie their head to `token_embd.weight`. 9B reads `output.weight`.
The opt-in head experiment reuses the Q6_K packer and the two-core-per-column
head from [OPEN-LMHEAD-Q6](../spec.md#open-lmhead-q6-a-ggufs-q6_k-head-runs-on-its-own-codes).
Its calculated payloads are 401.64, 502.05 and 803.28 MiB versus 515.31,
644.14 and 1,030.63 MiB for the Q8 tiles before padding. The one-token
and two-row MTP heads use the same pool format. The 2B builds used
4,528 B of program memory for greedy
decode and 4,864 B for the two-row head. On 510 positions against the same
GGUF on llama.cpp CPU, Q6 versus Q8 had mean KL 0.003173 versus 0.003226,
PPL 12.4695 versus 12.4686, and top-token agreement 96.67% versus 97.25%.
Both heads passed six verifier cycles alternating full and partial commit,
and each reproduced its own greedy continuation for 48 tokens with MTP.
The two quality reports under `qwen-dense-q6-head/qualify-two-artifact-export`
have SHA-256 `b39c82c07e5152b0f5a9d118edac0649e3503acde9b3e64683922695123e41d4`
(Q6) and `ed29121de77050f90e2ec5bc0b49b15a09d44fa3d8a7ccb83b416dd500bde927`
(Q8). These device checks cover 2B.

The matched 2B ABBA timing used the single-token NPU path at positions 0
and 32,512 with the same kernel bundle. At 32,512 the mean time in the
head fell from 11.160–11.274 ms to 9.600–9.808 ms (13.5% at the midpoint
of the two runs). Reported head traffic fell from 516.3 to 402.6 MiB
per token. Median full-step time fell from 181.55 to 180.30 ms, a 0.69%
reduction. At position 0 the step ranges overlapped. The measurement
receipt confirms Performance mode and the power log records no standby.
All eight raw-log hashes match the CSV with SHA-256
`0c58066b57362659c37335f44f991cce8f1a3c2a52db9a83e4a6c21ac3a98bce`
in `qwen-dense-q6-head/timing-20261201-124618/`. Keep the head opt-in
pending a live serving comparison and tests on 4B and 9B.

The 2B scalar KV-slice candidate compiled with 13,520 B of program
memory, 54,784 B peak local data including stack and 8 of 16 local DMA
descriptors on each attention tile. The emitted shims used word strides
of 1, 256 and 512 for lanes, K/V planes and rows. On device, the candidate
matched the existing fused route byte for byte in 24 full-vocabulary
logits dumps across a one-token prompt, a nine-token prompt and a 4,096-token
block-prefilled prompt. The `parity/logits-parity.csv` SHA-256 is
`bc02e1af6cd6080659b7df46f9220c2df156217069c80d4b3701f4781d2e3b13`.
The matched ABBA decode comparison kept six `ax` calls per step with
the same transfer volume in each arm. At synthetic position 32,512 the
normal route took 181.0–182.1 ms per step and the slice route took
173.9–175.2 ms. The median step improved from 181.55 to 174.55 ms, a
3.86% reduction. At 8,192 the timing ranges overlapped. At position 0
the median rose from 62.8 to 63.9 ms. The reservation and power logs
passed, and all 12 raw log hashes were checked. The timing `samples.csv`
SHA-256 is `3b16a0b62344caeeb083268535b06ee7bd12461aa6ee9666f0032bd738d54ace`.
The remaining 32K difference and quality on longer live prompts keep
this candidate experimental.

The application reports use an AMD Ryzen AI 9 HX PRO 370 with Radeon
890M on Windows build 26200. The NPU driver is `32.0.20102.3930`, the
NPU is in Performance mode, and the host power plan is Balanced. The
tagged frontend is Phlegm v0.1.0 at `886c0f6cbb86`. Its matching
reference adapter is linked against the Open Kernels candidate tree
at `c8cf6536a112` with local changes. The reports identify the bridge
binary and source tree by hash. The benchmark uses the layer-major
prefill route and four OpenMP threads with passive waiting.
The reference benchmark measures regular greedy decode one token at
a time. The 9B MTP measurements come from the separate serving trials.

The tagged Phlegm v0.1.0 frontend and its matching adapter completed
the application benchmark for 0.6B with one warmup and three trials at
each of 512, 1,024, 2,048 and 4,096 prompt tokens. At 4,096 the medians
were 1,355.89 prefill and 21.15 decode tok/s. Phlegm validated the report
and the power log recorded no standby. Report SHA-256
`e348fa9a2d58266cc4024d2c5ea8242602477fd211d38bff3c333bc1f1fad526`
under `phlegm-tagged-bench-20261201-121029/`.

The tagged frontend also completed and validated the 2B application
benchmark with the pinned Q4_K_S GGUF and the same kernel bundle hash
as the corrected development run. It ran one warmup and three trials
at all four prompt lengths. The power log records no standby. Report
SHA-256 `ba3ea4955e16445a7639b3f675fb12ee9851d2b5698051ec57b738b17116d72f`
in the same tagged directory.

| 2B prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 395.83 | 15.22 |
| 1,024 | 462.59 | 14.77 |
| 2,048 | 540.54 | 13.90 |
| 4,096 | 474.88 | 12.62 |

The tagged 4B report also passed Phlegm validation, with the same GGUF
and kernel bundle hashes as the development run. All four depths have
three 127-step samples. No standby occurred during the benchmark.
Report SHA-256 `709de03ab3b8b5d0288fefe40c4d067fbdaae9d58fd0af4f04ba9cf789072c05`
in the same tagged directory.

| 4B prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 199.27 | 10.81 |
| 1,024 | 229.68 | 10.31 |
| 2,048 | 198.35 | 9.39 |
| 4,096 | 251.37 | 8.23 |

The tagged 9B frontend completed three validated reports with the same
GGUF, kernel bundle, frontend, adapter, prompts and runtime configuration.
Each report ran one warmup and one measured trial per depth in a separate
exclusive window. The windows used Performance mode and recorded no
standby. The aggregate takes the median elapsed time at each depth from
the three 127-step samples. Its SHA-256 is
`3f1c7a9a77fc52a9675a282a88ef029d955dbccf2aaecc99a949741c4b03b9b4`
under `phlegm-tagged-9b-process-handle-fix/`. The source report hashes and
exclusive-window receipts are included in the aggregate.

| 9B prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 115.61 | 7.00 |
| 1,024 | 127.62 | 6.84 |
| 2,048 | 133.90 | 6.52 |
| 4,096 | 136.98 | 5.89 |

The development benchmark matrix uses the sliced-KV 0.6B candidate
and the full-window BF16 projection bundles for 2B/4B/9B. It pairs the
same source-built bridge with `phlegm bench` and records the standard
512 to 4,096 input lengths, 128 output tokens, three trials after warmup,
and Windows power events for each exclusive Arbiter hold. Reports remain
development results until release provenance passes.

The pinned Phlegm frontend validated all five earlier benchmark JSON
reports. They used 24 OpenMP threads and 32 output tokens. The 0.6B
records include both block-major and layer-major, the 2B control used
block-major, and the 4B/9B controls used layer-major. The new matrix
changes the thread limit and generation length. Use the earlier
reports as development baselines and the matched context survey for
paired backend comparisons.

All four layer-major arms in the new matrix passed benchmark validation.
They ran on the Windows Strix Point NPU in Performance mode, with four
OpenMP threads, one warmup, three trials, 128 output tokens and
8,192 configured context. Use the individual rates as development
results from the 0.6B sliced-KV and Qwen3.5 native BF16 bundles.

| Input tokens | 0.6B prefill tok/s | 0.6B decode tok/s | 2B prefill tok/s | 2B decode tok/s | 4B prefill tok/s | 4B decode tok/s | 9B prefill tok/s | 9B decode tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 828.48 | 50.79 | 351.01 | 13.69 | 165.10 | 10.00 | 113.13 | 6.51 |
| 1,024 | 858.82 | 42.46 | 397.69 | 13.49 | 185.16 | 9.55 | 125.86 | 6.34 |
| 2,048 | 927.85 | 31.67 | 434.77 | 12.70 | 198.56 | 8.98 | 132.85 | 6.03 |
| 4,096 | 972.57 | 20.81 | 446.51 | 11.46 | 199.18 | 7.54 | 136.14 | 5.46 |

See `phlegm-candidate-bench-20261201-063321/Qwen3-0.6B.results.json`
(SHA-256 `86707d5213bae5baa69f76bc66caa03724e25f13d755e319e8c4b468fab7ecd0`).
The power report SHA-256 is
`240fb8d43a288fc33aaff7c0ee08b5ce6cacdf3b6a32e9779fbfacd8c2126ba3`.
The 2B result and power report SHA-256 values are
`026eab31b9ad4399d624da33d2185651d216d3f1bb2d962a9833cc8c3bb04cc3`
and `94d68818246f802073a974a88f612e39cfbc226a27c2e65f4e245736d3311e13`.
The 4B result and power report SHA-256 values are
`eaca03e2818eecf0244bb532bf57d61626fca2160e26ae14e0508d3370fa73ca`
and `56fec2efb51107ab22cd33198b136a36917ee2bc826306a49898bc61fce6f62e`.
The 9B result and power report SHA-256 values are
`b86bacf713184d29000a06aa5beae466c9d03ba5bedd70a9a93dd2bee0523bf9`
and `c09bd12ac32f8bbc06bb67af7427d0948324407fd80a0680656eb2c11ae7ec1e`.
All four benchmark power logs reported no standby events.

The corrected bridge and combined release-candidate bundles completed
the same four lengths with `phlegm bench`. These reports use the
development frontend. All four validated on the layer-major route with
no standby in `phlegm-corrected-bench-20261201-075312/`.
Report SHA-256 digests follow the model order in the table.

- 0.6B `ad07fa52fb5e3356e7a2193626b5b12dfdb08bfa0ac34a33aaa91f132d52de3a`
- 2B `6158cccf4f2e9ddf43ca759da3e01bd1b93f8f6ebc4709239904d13487591cd2`
- 4B `f289683c1eb79ac368e07ef8883e55dac3e651f52168b8ba4be0d888184a9961`
- 9B `dc498ab3674725ca916ee19bc08cb1c0389a40798e455cd5830ee2b758aedf84`

| Input tokens | 0.6B prefill tok/s | 0.6B decode tok/s | 2B prefill tok/s | 2B decode tok/s | 4B prefill tok/s | 4B decode tok/s | 9B prefill tok/s | 9B decode tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 752.63 | 50.41 | 479.35 | 14.59 | 174.36 | 10.55 | 138.30 | 6.87 |
| 1,024 | 1,223.50 | 42.63 | 417.74 | 13.82 | 215.67 | 10.41 | 141.26 | 6.85 |
| 2,048 | 1,516.09 | 30.23 | 546.21 | 13.64 | 238.14 | 9.26 | 137.22 | 4.49 |
| 4,096 | 1,492.35 | 21.10 | 543.88 | 12.10 | 207.05 | 7.79 | 139.30 | 5.80 |

The 9B 2,048-token case recorded 19.49, 28.43 and 28.31 s for
127 decode steps across its three trials. The 4,096-token case ranged
from 21.86 to 22.00 s. Use the scheduled paired survey to test that
variation before drawing a depth trend.

The historical Qwen3-0.6B result in `xdna2-notes` F-0323 peaked at
2,635 prefill tok/s at 4,096 input tokens. That path used the device
Q/K normalization, RoPE and KV writes from OFLM commits `04cb1c3b`
and `f400d006`. The current GGUF bundle uses host preparation and
supports the native window. Keep the historical result as an optimization
lead. A matched comparison needs the device prep streams on the same
GGUF route, with cached-prefix and native-length quality coverage.

The longer context survey uses the bridge's `survey_trial` protocol
and llama.cpp Vulkan on the Radeon 890M of the same Windows machine.
Each pair uses the same pinned GGUF and exact prompt and continuation IDs.
It covers 512, 2,048, 8,192 and 32,641 prompt tokens, then forces 127 decode
steps. The final decode fills 32,768 tokens. The NPU and Vulkan workers
load separately to avoid holding both sets of weights in shared DRAM.
The run order is NPU, Vulkan, Vulkan, NPU, with one 512-token warmup per
worker. Each report keeps the individual latencies, range across both
arms, raw token outputs, binary hashes and power evidence. The survey
times the engines' synchronous prefill and decode paths and complements
the standard `phlegm bench` report.

The Windows survey worker linked to the existing llama.cpp Vulkan build.
The 0.6B passed on CPU and Vulkan with the same four greedy output tokens.
The CPU run used an explicit empty device list and disabled operator
and KV offload. Its log reports CPU compute buffers.
The Qwen3.5-2B Vulkan smoke loaded all 26 reported layers on the Radeon,
prefilled 512 tokens, and produced the same output IDs on both trials.
These were bring-up checks while the NPU recall was active. The first
exclusive survey stopped before model startup because the pinned corpus
contained fewer than 32,768 tokens. The rerun repeats the tokenized
corpus to 32,768 IDs and records the original token count and final ID hash.

Qwen3-0.6B completed both arms on each backend with stable greedy IDs
within each backend and no standby. At the longest case, the NPU
prefilled 1.83× as fast as Vulkan, and Vulkan decoded 3.97× as fast
as the NPU. The 32K NPU decode took 269 ms/step, close to the
266 ms synthetic-KV probe on the same bundle.
`vulkan-survey-verified/0.6B/summary.json` SHA-256 is
`7cc86e3d5629a360a0fde6c9d7adcf38ce693006a4e44e605d335059b42c8bb2`.

| Prompt tokens | NPU prefill tok/s | NPU decode tok/s | Vulkan prefill tok/s | Vulkan decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 867.12 | 50.82 | 2,387.49 | 125.48 |
| 2,048 | 1,098.67 | 31.58 | 1,686.07 | 91.53 |
| 8,192 | 1,082.41 | 12.49 | 1,264.69 | 42.20 |
| 32,641 | 827.72 | 3.72 | 452.95 | 14.76 |

Qwen3.5-2B also completed both arms on each backend with stable greedy
IDs within each backend and no standby. Vulkan was faster throughout
this curve. At 32K, its prefill was 1.75× as fast and decode 6.48× as
fast as the NPU. The measured NPU decode step took 184 ms, close to
the 181 ms synthetic-KV dispatch probe.
`vulkan-survey-verified/2B/summary.json` SHA-256 is
`4a7d09c8cce0a52399fea044c28dc417d1481f8c91e8c1af5eac1d4f3ff26bfe`.

| Prompt tokens | NPU prefill tok/s | NPU decode tok/s | Vulkan prefill tok/s | Vulkan decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 400.84 | 14.96 | 1,127.94 | 45.16 |
| 2,048 | 478.36 | 13.82 | 1,113.27 | 42.46 |
| 8,192 | 489.14 | 10.56 | 1,038.58 | 39.23 |
| 32,641 | 468.07 | 5.43 | 818.12 | 35.17 |

Qwen3.5-4B completed both arms on each backend with stable greedy IDs
within each backend and no standby. At 32K, Vulkan prefilled 1.40× as
fast and decoded 5.35× as fast as the NPU. The real NPU step took
about 340 ms at that depth, matching the 339 ms synthetic-KV probe.
`vulkan-survey-verified/4B/summary.json` SHA-256 is
`d9f67d328fff42b52f21163797de73451660e0398569b9f11eb3435c53ed52f2`.

| Prompt tokens | NPU prefill tok/s | NPU decode tok/s | Vulkan prefill tok/s | Vulkan decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 183.27 | 10.72 | 426.11 | 21.15 |
| 2,048 | 212.11 | 9.50 | 422.12 | 20.27 |
| 8,192 | 219.04 | 6.52 | 391.31 | 19.47 |
| 32,641 | 213.68 | 2.94 | 299.51 | 15.72 |

The first 9B survey lost its exclusive Arbiter reservation during the
first Vulkan arm. A competing GPU workload started while the worker
was active. The task-owned survey worker stopped and the partial logs
remain under `vulkan-survey-verified/9B/`. The rerun keeps the four-arm
order and reserves the short cases and the 32K case separately for each
arm. A worker deadline precedes the reservation expiry. The merge checks
lease continuity, power state and common artifact identity.

The rerun completed all four 9B arms, with two reserved groups per arm,
matching runtime and input metadata, Performance mode and no standby.
Each backend's greedy output IDs matched between repeats at each depth.
The rates below use the median elapsed time for prefill and 127 fixed
decode steps. At 32,641 prompt tokens the NPU prefills 1.40× as fast,
and Vulkan decodes 2.40× as fast. The NPU's ~389 ms steps agree with
the 387.2 ms synthetic-KV measurement at position 32,512. Vulkan's two
32K decode times were 13.72 and 27.37 s, compared with 49.33 and 49.39 s
on the NPU. Keep that spread when interpreting the median.
`vulkan-survey-9b-clean/9B/summary.json` has SHA-256
`04394b4ca3d417898a406ef2fce7bd799cac327099dbfd63127e27938b2e592c`.

| Prompt tokens | NPU prefill tok/s | NPU decode tok/s | Vulkan prefill tok/s | Vulkan decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 137.56 | 7.07 | 144.40 | 8.07 |
| 2,048 | 155.49 | 6.49 | 128.99 | 6.61 |
| 8,192 | 138.58 | 4.95 | 111.72 | 5.17 |
| 32,641 | 137.25 | 2.57 | 98.30 | 6.18 |

| Survey bring-up artifact | SHA-256 |
|---|---|
| `vulkan-survey/qwen-vulkan-worker.exe` | `de95a2b7eacaa229138720ba3570c156cc14b5667909576212b23f4a5a17d832` |
| `vulkan-survey/vulkan-smoke.jsonl` | `445b03a883aee1186919dfcced397cb5216657813ea23c89a8c205ea4f07a84f` |
| `vulkan-survey/cpu-only-smoke.jsonl` | `c28dba287c507126af380fa7932569e823151bf1560c8a4d3964e64397cb21f3` |
| `vulkan-survey/2B-smoke.jsonl` | `49bdfdbf6556983481b9744024c85475f4a61bb406aae5d924b6d96b19bd62d7` |
| `ggml-vulkan.dll` | `7b39776145842afce334796be1cde30c171befce653a7ccadda684ff2a366f9c` |

## Qwen3.5 image smoke

The pinned BF16 projectors report `qwen3vl_merger` with 24, 24 and 27 vision
blocks respectively. The native engine and llama.cpp CPU correctly identified
both the red and blue 224×224 fixtures for each model. On the native path each
image contributed 49 tokens. The host vision tower took 1.16–1.89 s and block
prefill took 1.39–3.18 s over these six diagnostics. The source-built CLI ran
the language decoder on the NPU. Evidence is `vision-colors/summary.json` (SHA-256
`216268c902991b3a2eb11d492f63ea80fc0901377850a4773f6247998787180c`).

The dedicated Phlegm checkout now builds the still-image HTTP route. The
bridge reads the GGUF projector geometry on initialization. The server
decodes inline PNG, JPEG, or WebP, aligns the image to that projector's
patch grid, and expands the chat template's placeholders before enforcing
the prompt budget. The bridge uses the engine's existing image prefill and
host vision tower. Each image request starts from a fresh decoder state
because the regular prefix key contains token IDs only. The standard
Windows bridge build succeeded against the dense Qwen engine worktree and
the Rust media parser passed resize, placeholder-order, and context-budget
checks. The direct RGB bridge correctly identified both colors on all
three models. Across these six requests, each image contributed 49 tokens,
the host vision tower took 0.91–1.91 s, and NPU block prefill took 1.00–2.21 s.
Phlegm HTTP returned the correct colors for all six inline PNG requests with
zero cached tokens.

| Artifact | SHA-256 |
|---|---|
| `qwen-dense-vision-rpc.json` | `1ee7b4a85aae703370ff9a834776a663e09fbcc3845392baae37033475a5f7c4` |
| `Qwen3.5-2B-phlegm-images.response.json` | `bf820c79ad6eb0364c30aada7c65061a02b5391e731ca9c262ac3a727c3b1e2c` |
| `Qwen3.5-4B-phlegm-images.response.json` | `21c5a628d6d8a1390eac82822bd1136f23b9a5d18b7df71f5230f6f7f057751f` |
| `Qwen3.5-9B-phlegm-images.response.json` | `466a51ca116604fac59cb160fb0ebff4b441bafc87b350ee8361fb52b925b032` |

The engine's video path groups distinct RGB frames according to the
projector's temporal patch size and pads a short final group with the last
frame. Each group runs through the existing vision tower and uses a separate
video placeholder sequence for language prefill. Qwen3.5's reference gives
each temporal group its own vision attention span and model positions, with
a timestamp in the text between groups.
[Reference processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/processing_qwen3_vl.py)
and [Qwen3.5 position logic](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modular_qwen3_5.py).

The host patch probe matched an independent flat-index calculation, verified
repeat-last padding and still-image parity, and rejected inconsistent geometry.
The dedicated bridge accepts ordered RGB frames through `prefill_media_logits`
and announces the video token and temporal factor for compatible models.
The HTTP path accepts a `video_frames` chat part containing a `frames` list
with an inline image `url` and `timestamp_ms` per entry. It renders the
midpoint of each temporal group into the Qwen chat template and expands
matching placeholder rows. Visual requests bypass token-only prefix reuse.
The host tests passed mixed media order, odd frame counts, context budget,
and timestamp ordering. Template probes confirmed tokenization of both
modalities on all three pinned models. The serial Phlegm host server suite
passed 43 tests with one ignored and the previously reproduced idle-unload
race filtered out. HTTP currently accepts extracted frames and returns an
error for `video_url`.
The 0.6B configuration declares a text-only architecture. The Qwen3.5
configurations declare text and vision towers, so the feature qualification
covers image and video input.

The rebuilt Windows bridge passed both red/blue orders for each model with
four frames and two temporal groups. All six video requests counted 143
prompt tokens with zero cached tokens. The same build identified red and
blue still images in PNG, JPEG and WebP for each model, 18 requests with
75 prompt tokens and zero cached tokens.

| Model | Video response SHA-256 | Still-image response SHA-256 |
|---|---|---|
| 2B | `cb7518a94b706c7a3cd0aa72cef98c1b6c1050157bf05a91362f773bbbf5b342` | `daa7eb38e08c56ae1d0267d3c2d7f970a18fb588168ef46bf8f727c8105d941f` |
| 4B | `b30d1efc18309b3c5d63989411bef993cadaab1213f80ec1f9c0fc6d03dad5d3` | `a544897dfa34168728624a536823180e177955fbd6b0042d12e504010997b595` |
| 9B | `d912dba93e845124640e73c4fa93302a7ce5e87388a2be61b47494058394bc0b` | `df5b35bbecadc87e6e898f018b4cd98bf82589fc82e89da0b55b7707f231e5e0` |

An independent llama.cpp CPU video check used the same pinned GGUF and mmproj
files, with the same prompt and color ordering encoded in lossless FFV1 at
two source frames per second. All six generated answers agreed with Phlegm
on color order. The CPU CLI used its own sampling and temporal positions,
so this is a generation check. The stdout, frame timestamps and clips are
under `video-cpu-reference/`. The llama.cpp build was
`npurun-v0.1.0-1-g676bf85-dirty`, binary SHA-256
`89e01665dca5e0679323269b279107bef33e9275cabd073000421960fc6869d0`.

## Linux Strix Halo, Qwen3.5-4B and 9B (2026-12-06)

Ryzen AI MAX+ 395, Linux 7.2.15-4 (Omarchy), in-tree `amdxdna`, NPU power mode
`default`, toolchain `phlegm/target/npu-dev/env.sh` (mlir-aie 1.4.2, Peano
`21.0.0.2026080301+c9c5ecb7`). The machine was shared with other agent sessions
throughout, so every timing is NOISY. Development build: Phlegm `af88614` with this
branch as its engine tree; bridge built by Phlegm's `build.py`.

Bundles were exported on Linux from the pinned Unsloth Q4_K_S GGUFs with
`QWEN35_GGUF_BLOCK=1 QWEN35_GGUF_FLASH=1 QWEN35_GGUF_FLASH_MAX_CTX=262144
QWEN35_GGUF_BF16=1 QWEN35_GGUF_VERIFY=1 QWEN35_GGUF_AX_BLOCK4=1
OPEN_KERNELS_FORCE_Q4_1=1` (four-row AX and verifier, flash tiers to 262,144). The
merge of main broke a brace in `gguf_pack_test.cpp`; after the fix the native
`GGUF-PACK` test passes on Linux.

| Check | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| `phlegm run` | "Berlin" | coherent code and list answers |
| `phlegm serve` reasoning | reasoning_content streamed | reasoning_content streamed |
| `phlegm serve` tool round trip | `get_weather` call, then a correct answer from the tool result | same |
| Lookup parity, CLI (two prompts, 128 tokens) | identical to plain decode | identical |
| Lookup parity and timing, HTTP (warm server, 256-token cap, one order) | identical content; code 21.7 s to 17.1–22.3 s, chat 16.9 s to 11.8–17.4 s | identical content; code 35.6 s to 33.9 s (1.05×), chat 24.0 s to 22.4–22.6 s (1.07×) |
| `phlegm bench --development` (1 warmup, 1 run, 512 / 1K / 2K / 4K) | prefill 236.9 / 231.3 / 244.9 / 244.6, decode 8.11 / 6.98 / 6.83 / 6.76 tok/s | prefill 151.5 / 156.4 / 163.4 / 130.0, decode 5.66 / 5.56 / 5.39 / 5.06 tok/s |
| 32K needle, `phlegm serve` (32,597 prompt tokens, key at 50% depth) | `ZIRCON-4821` exact; prefill 153 s (212 tok/s) | `ZIRCON-4821` exact; prefill 302 s (108 tok/s) |
| Decode at 32K depth (129 tokens after a cached 32,512-token prefix) | 50.1 s, about 385 ms a token | not measured |

**Near optimal.** At short context 4B reads about 2.86 GB a token (32 layer pools of
68.2 MB and the 677 MB Q8 head) in 148 ms at 4K, 19.3 GB/s; 9B reads about 5.27 GB in
198 ms, about 27 GB/s by pool size (pools include padding, so this overstates the real
bytes). Inkling 2 decode on this machine and power mode streams at 21 GB/s, so
short-context decode sits at the measured DMA rate. At 32K, 4B adds about 1.07 GB of
BF16 K/V a token (8 full-attention layers, 4 KV heads of 256); a 21 GB/s floor would be
about 187 ms and the measured step is about 385 ms, roughly 2.1× the floor. What is
left: decode attention at depth (the same gap the Windows Vulkan comparison found), and
NPU power mode `performance`, which needs the machine's owner.

**Drafter.** Prompt lookup is the default drafter for 4B and 9B (user decision,
2026-12-06; at these sizes it costs no resident memory, unlike MemDraft). Phlegm still
ships speculation off for every registry entry; the Phlegm registry entries for
Qwen3.5-4B/9B, with `speculative: lookup`, are Phlegm-side work.

Skipped today: 262K recall on the Linux bundles (Windows evidence stands), the 9B
decode at 32K, the 9B full-model peak memory, both-order timing pairs, image and video
checks on Linux. Evidence: `~/models/qwen35-npu/` (bench JSON, serve and timing
captures, depth summaries).

## Linux update, 2026-12-07: lookup really drafts, 131K and 262K recall

**Lookup was not running.** Phlegm's bridge advertised `verify_width` 0 for every
model with recurrent layers, so `--speculative lookup` on Qwen3.5 silently ran plain
decode: the 2026-12-06 "lookup identical, 0.97–1.43×" rows above compared plain decode
with itself, and their speed differences were noise. Phlegm branch
`qwen35-lookup-default` (`06340f0`, in `~/code/phlegm-qwen35`, base `af88614`) loads
the kernel set's verify pass for `qwen35`-family kernels, checks drafts in that
fixed-width pass and keeps accepted rows with `verify_commit` (the recurrent state
cannot seek back). It also adds registry entries `qwen3.5:4b` and `qwen3.5:9b`
(`Qwen3.5-{4B,9B}-GGUF`, Unsloth Q4_K_S, `speculative: lookup`), so lookup is the
default.

| Check (greedy, 128 tokens, 2-row verify pass, busy machine) | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| `phlegm run` registry default vs `--speculative off` | identical; 119 cycles, 24 drafted, 8 accepted | identical; same counts |
| Decode, code prompt (wall(128) − wall(1)) | 80 → 80 ms a token | 127 → 123 ms a token |
| Decode, short copy prompt (stops at 34 tokens) | 23 → 19 | 33 → 29 |

With a two-row pass a cycle can gain at most one token, so lookup is about neutral
on ordinary text and helps on copying. A wider Qwen3.5 verify image (the Bonsai
4-row pass is the pattern) is the next lever.

**Long context through `phlegm serve` on Linux.** Phlegm commit `40ffdc8` raises the
bridge's context cap from 131,072 to 262,144 and its request-line limit to 2.5 MB.
Three keys at different depths (`context_recall.py`, seed 1), `--timeout 5400`:

| Prompt tokens | Result | Request time |
|---|---|---|
| 130,528 | "silver, green, violet", exact | 638 s |
| 261,600 | "silver, green, violet", exact | 1,790 s |

The default 600 s bridge reply timeout is too short past about 120K tokens; Phlegm
needs a longer default or progress replies for long prefills. Evidence:
`/tmp/claude-1000/s/632198032703/scratchpad/q35/needle-q4b-{130560,261632}.json`.

## Linux update, 2026-12-07: a 4-row verify pass for lookup

Branch `qwen35-verify4` (`510af3f`, `3093744`) builds the 4B and 9B GGUF verify pass with 3 or 4
rows (`QWEN35_GGUF_VERIFY_ROWS`, default 2): `vrows.py` takes any row count, DeltaNet scratch shares
the last row's table and the main stack is 2 KB past two rows (the deepest call chain of every main
core is 1,280 B, no indirect calls), and the 4B's head takes all 4 rows in one dispatch
(`gemv_q8_tile4`); the 9B's 4,096-wide 4-token table does not fit a head core, so its head runs once a
row pair (`vhn@r:2` sub-buffers). Kernel sets, next to the old ones: `~/models/qwen35-npu/kernels-4b-verify4`
(dv_lx 15,440 B program memory, L1 64,768 B) and `kernels-9b-verify4` (dv_lx 14,928 B; L1 65,024 B).
Phlegm `qwen35-lookup-default` `887c9a3` (worktree `~/code/phlegm-qwen35-v4`) advertises
`long_verify {min_rows 3, max_rows 4}`, so lookup drafts only whole 4-gram matches into the pass.

`--verify-check 4`: every kept row (4, 3, 2, 1) and the step after commit bit-identical to serial
decode on both sets. One 4-row pass: 4B 148 ms (134 layers + 14 head; plain step 81 ms, 1.83×),
9B 241 ms (plain 127 ms, 1.9×).

Phlegm, greedy, 128 tokens, wall(128) − wall(1) per token; the 2-row column is the current
`kernels-4b`/`kernels-9b` with lookup. Output identical to off for every mode and prompt.

| Prompt | 4B off | 4B lookup 4-row | 4B lookup 2-row | 9B off | 9B lookup 4-row | 9B lookup 2-row |
|---|---|---|---|---|---|---|
| code (Fibonacci) | 82 | 84 (7 drafted, 1 kept) | 81 | 127 | 129 | 123 |
| code copy (typed rewrite, ~106 tokens) | 83 | 70 | 63 | 127 | 106 | 93 |
| chat (sky blue) | 81 | 82 | 82 | 127 | 127 | 126 |
| copy text twice (65 tokens) | 81 | **44** | 52 | 128 | **70** | 74 |

Result: the 4-row pass wins on long copies (1.8× on 4B and 9B) and is neutral on chat, but a pass
that costs 1.85–1.9 plain steps needs about 2 accepted tokens a cycle to pay off; on code with short
matches the 2-row pass stays better (63 vs 70 ms on the code-copy prompt). The 2-row sets stay the
default. What would make 4 rows the default: a pass priced by its draft (2- and 4-row programs in
one kernel set, chosen per cycle), or a 4-token Q4 tile so a row costs less than a plain step's
weight stream. Neither is done.

## Linux update, 2026-12-07: verify passes of several widths, chosen per cycle

Branch `qwen35-verify-adaptive` (`094898d`, cut from `qwen35-verify4`): one kernel set carries a 2-row
and a 4-row verify pass (`QWEN35_GGUF_VERIFY_ROWS=2,4`; `2,3,4` also builds). The widest stays each
layer type's `verify`; narrower ones are `verify_narrow` / `verify_narrow_tails` (dv2_*, dv3_* kernels)
over the same globals, act scratch and state slots. `step_verify` takes the rows; `verify_widths()`
lists them. Phlegm `qwen35-verify-adaptive` (worktree `~/code/phlegm-qwen35-v4`): the bridge advertises
`verify_widths` and runs the narrowest pass that holds the rows; Phlegm drafts with unpadded lookup
(only matched tokens) and cuts a draft that fills no pass to the widest pass it fills (2 drafts → the
2-row pass; at full acceptance the two cost the same per token, and less when a draft is rejected;
`PHLEGM_VERIFY_SNAP=up` pads instead).

`--verify-check`, cycling through every width and kept-row count: all rows and the step after each
commit bit-identical to serial decode on all four sets. Pass costs: 4B 2 rows 95.6 ms, 3 rows 135 ms,
4 rows 147.5 ms (plain step 81 ms); 9B 141 / 203 / 240 ms (plain 127 ms).

Phlegm, greedy, 128 tokens, ms a token (wall(128) − wall(1)); output identical to off for every mode
and prompt. "2+4" is `kernels-<n>-verifyA`, "2+3+4" `kernels-<n>-verifyB`.

| Prompt | 4B off | 2-row | 4-row | **2+4** | 2+3+4 | 9B off | 2-row | 4-row | **2+4** | 2+3+4 |
|---|---|---|---|---|---|---|---|---|---|---|
| code (Fibonacci) | 82 | 80 | 81 | 82 | 81 | 128 | 123 | 129 | 124 | 125 |
| code copy (~106 tokens) | 82 | 63 | 69 | **59** | 59 | 125 | 93 | 106 | **90** | 97 |
| chat (sky blue) | 82 | 82 | 82 | 81 | 82 | 129 | 128 | 128 | 125 | 126 |
| copy text twice (65 tokens) | 83 | 49 | 44 | **42** | 42 | 128 | 74 | 70 | **66** | 67 |

The 2+4 set is at least as fast as the better of the 2-row and 4-row sets on every prompt, and never
slower than off: 1.4× (4B) and 1.4× (9B) on the code copy, 2.0× and 1.9× on the text copy, neutral on
code and chat. A 3-row pass adds nothing (135 vs 147.5 ms on the 4B is too close to the 4-row cost), so
2+4 is the default: `~/models/qwen35-npu/kernels-4b-verifyA` and `kernels-9b-verifyA`, which
`~/models/qwen35-npu/run.sh`, `serve_smoke.sh` and `serve_timing.sh` now use (`KDIR` overrides).
Evidence: `/tmp/claude-1000/s/632198032703/scratchpad/va/{vcheck,timing}-*.log`.

Left: lookup finds few matches on fresh prose and code (p1, p3: under 10 drafts in 128 tokens), so
decode there is the plain step; a 4-token Q4 tile would make each extra row cheaper than its share of
a plain step; the Phlegm serve smoke was not rerun on the 2+4 set.

## Linux update, 2026-12-07: decode attention at depth (4B, 9B)

Branch `qwen35-decode-floor`. Same machine and toolchain as above, NPU power mode `default`, shared machine
(NOISY). Every number is the CLI's `--bench-decode 4 --bench-step 10` replay at a synthetic position
(`--at-position`), submit-ahead median step.

**Where the time went.** At position 32,512 the 4B step took 213 ms; the 8 full-attention `ax` calls took 18.6
ms each against 2.3 ms at position 0, while the 24 linear `lx` calls stayed at 1.8 ms (40.8 GB/s) and the head at
12.6 ms (50 GB/s). Giving each attention core its own kv head of the window on its own shim channel
(OPEN-ATTN-KVSLICE on ax) left `ax` at 18.0 ms, so the window stream was not the limit: the attention
arithmetic on four cores of four heads was.

**What changed** (`designs/layer_x/ax.py`, `xlayer.py`, `recipes/attnknobs.py`, `attn.h`):
- Per-core windows: four `kw` fifos, one kv head each, on free shim MM2S channels (columns 3-6); RB rows of
  [K slice | V slice] an element; the tail and the new row as masked blocks (`ATTN_KVS_BLOCK_ONLY`). Manifest
  `kvslice 4` instead of `rb`; the engine's existing attnpos kvslice patch drives it unchanged.
- The attention moves from four cores on row 3 to eight on row 4 (`QWEN35_AX_ACORES8`), two a kv head, two
  heads a core; each core's og goes to one of two memtile joins (cores 0-3, 4-7), drained as two 4 KB transfers.
  Gate element i carries exactly core i's two heads.
- Two heads a core take the G5 joint-tree scorer (`ATTN_G5_JT`, as Qwen3-0.6B); fullest core 13,120 of 16,384 B.
- `attn.h`: the four-head tree scorer (ATTN_TREE) indexed the window by global kv head; under ATTN_KVS it now
  takes the core's slice (the bug gave NaN logits).
- Default for the 4B and 9B shapes (`QWEN35_AX_KVSLICE_MEASURED`); `QWEN35_AX_KVSLICE=0` gives the broadcast
  route back, `QWEN35_AX_ACORES8=0` the four-core sliced one. The 2B (two kv heads) is unchanged.
- `QWEN35_AX_ACORES8` joined the build key's probe variables: without it a four-core export silently reused
  the eight-core build.

**Gate.** Block prefill of 300 and 2,100 tokens, then 32 greedy tokens, against the shipped bundle: 32/32
identical on both prompts and both models. Min cosine of the full-vocabulary logits 0.999891 (4B) and
0.999962 (9B), max |dlogit| 0.32 and 0.29: not bit-identical (the masked tail and new-row blocks and the
32-lane exponential change the softmax rounding). 32K through `phlegm serve` (4B, 32,594 prompt tokens, 32,512
cached, 129 tokens copying records from the start of the prompt): text identical to the shipped bundle's.

| Decode step, ms (submit-ahead median) | pos 0 | 8,192 | 32,512 |
|---|---|---|---|
| 4B shipped (broadcast window, 4 cores) | 81.2 | 113.5 | 213.2 |
| 4B sliced, 4 cores, tree scorer | 81.7 | 97.8 | 145.3 |
| 4B sliced, 8 cores, G5 (new default) | 84.4 | 96.9 | 134.2 |
| 9B shipped | 126.6 | 159.9 | 266.8 |
| 9B sliced, 8 cores | 129.9 | 149.0 | 206.7 |
| 9B sliced, 8 cores, G5 (new default) | 132.2 | 142.5 | 179.5 |

**Against the floor.** Floor = the step's streamed bytes at the short-context aggregate rate (4B 2,944 MB in
80.8 ms, 36.4 GB/s; 9B 5,333 MB in 126.4 ms, 42.2 GB/s). At 32,512 the step streams 3,960 MB (4B) and 6,349 MB
(9B): floors 109 and 150 ms. The 4B went from 1.96x to 1.23x its floor, the 9B from 1.78x to 1.20x. (The
2026-12-06 "385 ms, 2.1x" figure was an HTTP wall time with a 21 GB/s floor; this replay is the comparable one.)
At position 0 the eight-core image costs 3.2 ms (4B) and 5.6 ms (9B), 4%, the attention context's larger
reload; below about 6K the four-core sliced image is the faster one.

**What is left.** `ax` at 32,512 is 8.9 ms (4B) and 10.1 ms (9B) against 2.7 and 3.9 at position 0, so the
window walk still costs about 6 ms a layer: the eight cores are compute-bound on hi / lo q (ATTN_HI_ONLY is
measured on Granite only). The `lx` calls (24 a step) and the head are at their stream rates. The power mode
`performance` needs the machine's owner. Kernel sets: `~/models/qwen35-npu/kernels-{4b,9b}-ax8` (ax/final.xclbin
SHA-256 `8797e28d...` and `a29b90cd...`); logs in `~/models/qwen35-npu/decode-floor-20261207/`.

**Progress replies and the 9B (2026-12-07, later).** Phlegm branch `bridge-long-prompt`
(`f6db549`, base `40ffdc8`) makes `--timeout` bound the bridge's silence: during a long
prefill the bridge sends a progress line at most every 20 s, and a layer-major prompt over
16,384 tokens is prefilled in 16,384-token pieces so it can report between them. With that
build and no `--timeout` (default 600 s), same probe, busy machine:

| Model | Prompt tokens | Result | Request time | Bridge peak RSS |
|---|---|---|---|---|
| Qwen3.5-4B | 130,528 | exact | 718 s (single-pass run above: 638 s) | 19.5 GiB |
| Qwen3.5-9B | 130,528 | exact | 969 s | 28.2 GiB |
| Qwen3.5-9B | 261,600 | exact | 2,430 s | 36.4 GiB |

The 9B now has Linux recall at its full 262,144 context. Its peak (36.4 GiB at 262K, sampled
every 5 s from `/proc/<bridge>/status` VmHWM) fits this 128 GB machine; how much of it is the
prefill's activations rather than weights and KV is not broken down. The 4B's 718 s against
638 s mixes the piece split with a busier machine; a quiet A/B is not run. Evidence:
`/tmp/claude-1000/s/632198032703/scratchpad/q35/needle-{q4b-prog,q9b}-*.json`, `peak-*.kb`.

## Linux update, 2026-12-07: the verify set and the decode-at-depth set combined

Branch `qwen35-combined` (open-kernels: `qwen35-verify-adaptive` + `qwen35-decode-floor` + `qwen35-longctx-9b`;
Phlegm `qwen35-combined`: `qwen35-verify-adaptive` + `bridge-long-prompt`). Kernel sets
`~/models/qwen35-npu/kernels-{4b,9b}-combined`: the 2+4-row verify set with the per-core-window, 8-core ax.
Same machine and stack, shared machine, NPU power mode `default`.

**Two fixes found while combining.**
- The KVSLICE ax was not bit-identical to the broadcast route (max |dlogit| 0.32 after a 2,100-token
  prefill), so its decode no longer matched the verify image: `--verify-check` failed on both models
  (verify rows and the step after a commit differed by up to 0.07). The cause is the block grouping of the
  last rows: the KVSLICE walk ran the tail element and the new row as two blocks, the broadcast walk (and
  the verify image) as one, with the new row in the last slot. `ATTN_KVS_FUSE` (`QWEN35_AX_KVFUSE`, on)
  groups them as the broadcast walk does (`attn_tailw_new`; with no tail the new row's block takes the same
  layout). G5 and 8 cores never changed a bit; the grouping was the whole difference.
- `f04f260` added the G5 scorer's shared-K flags only when `QWEN35_AX_ACORES8=0`, so a default 8-core build
  had no G5: 161 ms at 32,512 instead of 134 ms on the 4B. The flags now default on with 8 cores. The
  `qwen35-decode-floor` branch still has this bug; its committed `kernels-*-ax8` sets were built before it.

**Gates (both models, combined sets).**
- `--verify-check 8` at 2 and 4 rows: PASS, every row and the step after every commit bit-identical to serial decode.
- 32 greedy tokens after 300- and 2,100-token block prefills: identical to the shipped broadcast set, every
  logit bit-identical (min cos 1.000000, max |dlogit| 0).
- Decode replay, ms a step (position 0 / 8,192 / 32,512): 4B 84.2 / 96.8 / 134.5; 9B 129.5 / 142.2 / 179.6,
  the `ax8` numbers.
- `phlegm run`, 128 greedy tokens, ms a token, off vs lookup (registry default), output identical on all
  eight pairs:

| prompt | 4B off | 4B lookup | 9B off | 9B lookup |
|---|---|---|---|---|
| code | 84 | 84 | 130 | 128 |
| code copy | 85 | 59 | 131 | 91 |
| chat | 84 | 84 | 129 | 129 |
| copy text | 85 | 42 | 131 | 68 |

- `phlegm serve` smoke, streamed, `reasoning_effort: none`: both models stream the copy and end with `[DONE]`.
- Recall through `phlegm serve` at the default timeout (progress lines), lookup on: 9B 32,736 tokens exact in
  192 s; 4B 130,528 tokens exact in 634 s.

`~/models/qwen35-npu/{run,serve_smoke,serve_timing}.sh` default to the combined sets and the
`~/code/phlegm-qwen35-v4` build (`KDIR`, `PHLEGM_TREE` override). Evidence:
`/tmp/claude-1000/s/632198032703/scratchpad/qc/` and `.../qf/g/comb3`.

## Linux combined-set development benchmarks

Linux Strix Halo (Ryzen AI MAX+ 395, amdxdna in Linux 7.2.15-4-omarchy).
Phlegm `05193a7`, open-kernels engine `2bdbfa1`, and the combined Unsloth
Q4_K_S sets. Results are from a shared machine.

The optimized `phlegm bench --development` reports label the build
`05193a7-dirty`. Both reports passed `phlegm bench validate`. Each input
length has one warmup and one measured trial, 128 greedy output tokens,
32 OpenMP threads and layer-major prefill. NPU power mode was `performance`.

| Model | Prompt tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| 4B | 512 | 302.43 | 11.63 |
| 4B | 1,024 | 319.89 | 11.53 |
| 4B | 2,048 | 333.08 | 11.32 |
| 4B | 4,096 | 335.71 | 10.93 |
| 9B | 512 | 170.47 | 7.63 |
| 9B | 1,024 | 178.25 | 7.59 |
| 9B | 2,048 | 182.12 | 7.50 |
| 9B | 4,096 | 183.34 | 7.32 |

Raw, validated reports under `.plans/qwen35-combined-evidence/`:

- `4b-bench.json` (SHA-256 `2def575dc17cd3b593ec5bcfa78bd1dc1c387e8709adc912986427717e67bc8c`)
- `9b-bench.json` (SHA-256 `b09e7e496b31ec18115f290dfbd6053a048b20640794e437844d59e919e50dde`)

The depth sweep invokes the same reference bridge trial used by Phlegm Bench,
with the benchmark corpus extended to 32,768 input tokens. Each length has one
warmup and one measured sample. Each sample generates 128 greedy output tokens
and records the first token in the prefill timer. The bridge selected the
layer-major prefill route, with a 36,864-token capacity and 32 OpenMP threads.

| Model | Prompt tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| 4B | 512 | 297.33 | 11.64 |
| 4B | 2,048 | 315.58 | 11.33 |
| 4B | 8,192 | 325.49 | 10.23 |
| 4B | 32,768 | 290.63 | 7.32 |
| 9B | 512 | 171.22 | 7.63 |
| 9B | 2,048 | 182.00 | 7.49 |
| 9B | 8,192 | 181.56 | 7.00 |
| 9B | 32,768 | 170.57 | 5.53 |

Both depth sweeps ran in NPU `performance` mode. Raw samples are under
`.plans/qwen35-combined-evidence/`:

- `.plans/qwen35-combined-evidence/4b-depth.jsonl` (SHA-256 `c762deca2bc8b503be1c30ae94c6f80d268633bcf2dd1c5c56cb7d736401b532`).
- `9b-depth.jsonl` (SHA-256 `bb1da00510ec6af7878d873f56b865fb9e2a462a774094bbbe38f4d416557585`).

## Linux combined-set media checks

`phlegm serve` at `05193a7` returned HTTP 400 and “this model does not accept
images” for both 224×224 color fixtures in PNG, JPEG and WebP on each model.
The timestamped `video_frames` requests returned HTTP 200 with 30 prompt tokens
in both color orders. The server consumed the text and ignored the frames.
The Windows media qualification used a separate adapter. Its companion patch
needs to be rebased against the current Phlegm bridge and server media handling.
[Phlegm issue #10](https://github.com/Cyronius/phlegm/issues/10) tracks the HTTP issue.

The Linux native CLI on the same combined kernel sets loaded the BF16 mmproj
and correctly identified both 224×224 RGB stills on each model. Each image
contributed 49 tokens to the 75-token prompt. The times exclude projector
load. The host vision tower ran with 16 OpenMP threads on shared Strix Halo.

| Model | Host tower, red / blue | NPU block prefill, red / blue |
|---|---:|---:|
| 4B | 183 / 220 ms | 919 / 920 ms |
| 9B | 412 / 417 ms | 1,589 / 1,589 ms |

HTTP responses and per-fixture native timings are under
`.plans/qwen35-combined-evidence/`:

- `4b-media.log` (SHA-256 `a3cccb761bb5ed6c7f58c99dc7fbc78b3f3152256401010736c95e1bfa70f2ae`)
- `9b-media.log` (SHA-256 `ee445a41ad9821ac452ff9192afc3ad59c9911361f62ce797f564a49af2d5285`)

## Linux combined-set quiet replay attempts

Both models ran twice under Arbiter's whole-machine measurement reservation,
with the native replay at positions 0, 8,192 and 32,512. Each position used
four warmup and ten timed decode steps with synthetic KV history.
NPU power mode stayed at `performance`. Arbiter flagged all four windows
`NOISY`. The same `servoshell` process used up to 210% of one CPU core.
The median wall times below are diagnostic. A clean replay is still open.

| Model | Trial | Position 0 | Position 8,192 | Position 32,512 |
|---|---|---:|---:|---:|
| 4B | initial | 84.4 ms | 97.0 ms | 134.6 ms |
| 4B | retry | 84.3 ms | 97.0 ms | 134.6 ms |
| 9B | initial | 129.4 ms | 142.1 ms | 179.7 ms |
| 9B | retry | 129.8 ms | 142.2 ms | 179.9 ms |

Raw audits under `.plans/qwen35-combined-evidence/`:

- `4b-replay.log` (SHA-256 `7fac3b9d8a733ce09be2e8a638ca41d7c95503d31197ad62a8b23f5b8eb66afc`)
- `retry/4b-replay.log` (SHA-256 `5f10086edfc931d8e66b7a71d1d36356fae6f806def7a3b987bbef2d5ce4e780`)
- `9b-replay.log` (SHA-256 `d457fc91f2a86f133c7f714d77008c2175c9a1a3df64269799be86b14767ca05`)
- `retry/9b-replay.log` (SHA-256 `2ec31dcebd181d75734230aedef5476462b844b7db06ccd07b85c14a4155ca8e`)

## Validation order

1. Read each GGUF tensor inventory before exporting. Use the 0.6B as the first dense
   control and the 2B as the first DeltaNet control. For Qwen3.5 use
   `QWEN35_GGUF_BLOCK=1` to test the four-bit device pool with `q35_mat` packing.
   The existing f32-scale route is the comparison for four-bit checkpoints. Record
   which tensors keep their quantization codes and which are requantized, including
   the tied embeddings and the output head. Capture full model and bundle hashes.
2. Compare the packed weights with GGUF readback. Compare logits on fixed
   trajectories with llama.cpp and compare block prefill followed by decode with
   token-by-token decode. Cover partial blocks, the first cache tier boundary,
   and the final valid position. For Qwen3.5 cover the post-prefill convolution and
   recurrent state in the first subsequent decode steps.
3. Run Phlegm CLI and HTTP smoke tests before long runs. Measure at 512, 2K, 8K and
   32K where the model capacity permits, reserving room for output. Attribute
   projection and attention dispatch, context switches, KV traffic, DeltaNet,
   allocations, and host work. Compare to the device stream floor and matched
   llama.cpp Vulkan. Run exact-key recall at several insertion depths near native
   capacity before making a context claim.
4. Compare speculation on ordinary text, coding and copy-heavy prompts in both
   run orders. Check exact greedy outputs, cache rollback, acceptance and speed.
   Exercise Qwen3.5 image and video requests with its mmproj and compare with the
   same GGUF in llama.cpp. Record which stages execute on the host and their cost.

## OFLM side

The local OFLM registry keys `qwen3/0.6b` and `qwen3.5/{2b,4b,9b}`
currently list `model.q4nx`. The Qwen3.5 entries also list
`vision_weight.q4nx`. All four currently declare a default context of
32,768 and a prefill limit of 4,096.

Update the entries to use the pinned Unsloth Q4_K_S GGUFs in this audit.
The tested model directories use `model.gguf`, `config.json`,
`tokenizer.json` and `tokenizer_config.json`. The Qwen3.5 directories
also use `mmproj-BF16.gguf`. Their MTP weights are inside `model.gguf`.
Set the actual family and native context of 32,768 for Qwen3-0.6B and
262,144 for the three Qwen3.5 sizes. Qualify prompt lengths past the
registry's current prefill limit through OFLM serving.

Record `oflm add`, `oflm serve`, and `oflm bench`, reasoning and tool
round trips, a benchmark page, and README recommended-model rows in
the OFLM changes. Select MTP by default on 9B. Expose lookup for 0.6B
and MTP for 2B and 4B as opt-ins.
