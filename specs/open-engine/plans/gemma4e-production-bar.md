# Gemma 4 E2B / E4B to the production bar

Spec: `spec.md` OPEN-FAMILY-GEMMA4 (12B here; #238 extends it to the E-series) and the multimodal
primitives in [gemma4-text-kernels.md](../gemma4-text-kernels.md) and
[gemma4-multimodal-kernels.md](../gemma4-multimodal-kernels.md). Bar: `AGENTS.md` "Production bar for
OFLM kernel sets". Progress: [RECOMMENDED_MODELS.md](../../../RECOMMENDED_MODELS.md). Written 2026-11-18.
Scope includes images, video and audio: the user requires all three.

## Where E2B / E4B stand (2026-11-18)

The text work exists, but not in this repo. OFLM draft PR #238 (`Cyronius:feat/gemma4-e-open`, head
`e23f4d35`; local worktree `C:/code/oflm-gemma4e`, branch at `dc57d3cc`) adds family `gemma4e`:
`recipes/gemma4e.py`, one-context `designs/dense/gx.py` built from `dxkit.py` (a frozen copy of `dx.py`'s
pieces), KV sharing, per-layer inputs (PLE) on the NPU, 256-token block prefill (`OPEN-PREFILL-G4`),
`fa_wide` block attention past 4096, an `oflm-add` installer and a text-only registry entry. Images and
audio are refused with a 400. Nothing in OFLM, open or closed, takes video.

| Bar item | State | Evidence |
|---|---|---|
| Block route | E4B yes (#238). E2B not run on the NPU since the port | #238 body |
| Near optimal | **Gap.** E4B serve: prefill 62-65 tok/s at 850 tokens, decode 10.7 tok/s, busy box, not `dibs run --measure`. No profile. October's branch: 85-86 tok/s; the drop is not explained | #238, #236 |
| Context | **Gap.** Model states 131,072. A 32k prompt ran in October; not repeated. `fa_wide` accuracy gate not repeated | #238 |
| All on the NPU | Text: PLE on the NPU; no host-stage table. **Towers: none on the NPU** (primitives only) | gemma4-multimodal-kernels.md |
| Drafter | **Gap.** Unsloth ships an MTP drafter (`mtp-gemma-4-E{2,4}B-it.gguf`, arch `gemma4-assistant`, Q8_0, shares the target's KV; llama.cpp #24282). Unsloth reports 0.55 acceptance on E2B (B200). Prompt lookup exists for Granite (OPEN-SPEC-LOOKUP), not on the `gemma4e` route | HF repo, checked 2026-11-18 |
| Quantized GGUF | Google's QAT Q4_0 (`google/gemma-4-E{2,4}B-it-qat-q4_0-gguf`). Unsloth also publishes Q4_0, Q4_1, Q4_K_M, BF16. Reason for the non-Unsloth source not yet recorded | #238 |
| `oflm add` / `serve` | E4B text: `serve` passes, `oflm-test --llm` 5/5 with reasoning off. E2B not checked | #238 |
| Benchmarks | None recorded | |
| Features | Vision, video, audio: **not on the open path.** Thinking on: answer lost to reasoning and a raw `<\|channel>thought` block leaks (OFLM). Tool calling: fixed for the closed engine (#59), not checked on the open path | #238 |

Not on OFLM #240's target list yet. Adding it there is an OFLM decision.

### Multimodal facts (Google `config.json`, `processor_config.json`, both mmproj headers, 2026-11-18)

- **Vision** (`gemma4_vision`): 16 layers x 768, 12 heads x 64, MLP 3072 GELU-tanh, patch 16, 2-D RoPE
  theta 100, 3x3 pooling, 10,240-entry position table. Images default to 280 soft tokens (2520 patches).
- **Video**: the same tower per frame. 32 frames sampled, 70 soft tokens each (630 patches), so 2240
  tokens a clip. `video_token_id` is in the config.
- **Audio** (`gemma4_audio`): 12-layer conformer x 1024, 8 heads, chunked local attention (chunk 12,
  left 13), logit cap 50, 5-tap depthwise conv, subsampling convs 128 / 32 channels, clipped linears,
  128 mel bins at 16 kHz, 40 ms a token, 750 tokens (30 s) a clip.
- Both mmproj GGUFs (Google QAT repo and Unsloth BF16) carry vision **and** audio: 1411 tensors, F32 and
  BF16, projectors `gemma4v` / `gemma4a`. Weights can come from GGUF; no q4nx is needed.
- **Hazard:** Unsloth's mmproj says audio `layer_norm_epsilon` 1e-5; Google's says 1e-6, as does the
  config. The reader must not take eps from the Unsloth file without a check.
- Text `use_bidirectional_attention` is null for E2B / E4B, so the decoder mask stays causal over media
  tokens. Confirm in `modeling_gemma4.py`, with the per-layer input that media positions take.

## Production bar (2026-12-06, Linux Strix Halo, development build)

Machine: Ryzen AI MAX+ 395 (Strix Halo), Linux 7.2.15-4-omarchy, in-tree `amdxdna`, mlir-aie 1.4.2, Peano
21.0.0.2026080301. Engine: this branch (`gemma4e-production-bar`, #238 imported onto `origin/main` 22bf861).
Phlegm: `origin/main` 9dee5e6 with this branch as its `open-kernels`, release build, in-tree bridge (no
`bridges/index.json` entry: `gemma4e` is not the 26B's `gemma4`). Weights: Google's QAT Q4_0 GGUFs
(`gemma-4-E{4,2}B_q4_0-it.gguf`). Kernel sets exported here at `--max-ctx 131072`:
`~/models/gemma-4-E{4,2}B-it-NPU2/open_kernels`. The machine was shared (other sessions building and using
the GPU) and runs were single, not `arbiter run --measure`.

| Gate | E4B | E2B | Open |
|---|---|---|---|
| Block prefill | 256-token block route, block-major schedule; attention on the host up to 4,096 tokens, `fa_wide` on the NPU past it | same | NPU block attention below 4,096 tokens |
| Greedy parity | 32 of 32 greedy ids equal llama.cpp CPU (same GGUF, `--device none`) on a 27-token code prompt; "The capital of France is Paris." on the chat prompt | 32 of 32 on the same prompt | -- |
| Near optimal | 2026-12-07 (see [Decode against the floor](#decode-against-the-floor-2026-12-07-branch-gemma4e-decode-floor)): decode 60 ms a token at a short prompt, 1.18x its 50.7 ms floor; 74 ms at 2K (1.40x); 87 ms at 8K (1.56x); 142 ms at 32K (2.05x; per-core KV slices + G5, [here](#per-core-kv-slices-in-gxpy-2026-12-07-branch-gemma4e-decode-kvslice)). Block prefill 169-183 tok/s (`phlegm bench`) | 35 ms short (1.40x its 25.0 ms floor), 44 at 2K (1.70x), 93 at 32K (2.73x) | The KV walk at long context (core-bound at about 0.6 µs a row; gx.py has no channels for more cores per window); about 3 ms a token of context switches (head and norm off the layer image); E2B's per-layer fixed cost |
| Real context | 32K needle at 50% depth through `phlegm serve --max-ctx 40960`: `ZIRCON-4729` exact from 31,711 prompt tokens, 360 s for the request (`fa_wide` past 4,096) | 131,072, 2026-12-07: the same three-key probe (seed 1, Gemma 4 turn template) recalled exactly, "silver, green, violet", from 130,528 prompt tokens through `phlegm serve --max-ctx 131072 --timeout 5400`, 648 s for the request; bridge peak RSS 8.2 GiB (bf16-cache set, branch `gemma4e-e2b-131k`). Rerun on the shipping set `open_kernels_q40bfp2` (8-bit global cache, Q4_0 head): exact from 131,040 prompt tokens, 615 s, bridge peak 9.3 GB (request sha256 bdc6aa8c44e8751d) | 131,072 (the model's context), 2026-12-07: three keys at 10/50/90% depth (`context_recall.py`, Gemma 4 turn template, seed 1) recalled exactly, "silver,green,violet", from 130,528 prompt tokens through `phlegm serve --max-ctx 131072 --timeout 5400`, 924 s for the request |
| All on NPU | Text decode on the NPU except the token and per-layer embedding lookups (3-5 ms a token). Prefill attention up to 4,096 tokens on the host | same | vision, video and audio towers: no NPU tower exists; left out |
| Drafter | Prompt lookup, opt-in (`--speculative lookup`; Phlegm's default is `off`): output identical to `off`, and slower (19.9 s against 17.4 s wall on a copy prompt), because the set has no L-row verify pass: Phlegm verifies a non-recurrent model's drafts as plain decode steps | same route | An L-row pass for `gx.py` (OPEN-DECODE-ROWS). Scoped 2026-12-06, not built: the dense L-row images (`designs/dxl`, `lmhl`) are K2/Granite's q4_1 pool-order layer and head, and the MoE two-row twins (`layer_x/vlx`, `vax`) are q8-only. `gx.py` needs its own rows image (Q4_0 rows, per-layer inputs, KV-shared layers, sliding/global alternation, the 262,144-row head with softcap) and `Core::step_rows` on its four-part context: days of work, not an evening |
| Quantized GGUF | Google QAT Q4_0 (the engine's native Q4_0 law, QAT-trained for it); Unsloth comparison not measured today | same | KL against Unsloth Q4_0 / BF16 |
| Phlegm run / serve | `run` answers; `serve`: plain, reasoning split into `reasoning_content`, a tool call and the tool-result round trip, streaming | same four checks pass | thinking defaults on in the template, so short `max_tokens` replies end inside reasoning |
| Bench (`phlegm bench --development`, 1 warmup + 1 run, 64 output tokens) | prefill 109 / 100 / 106 / 106 tok/s, decode 8.8 / 8.3 / 8.3 / 7.7 tok/s at 512 / 1K / 2K / 4K | prefill 164 / 185 / 173 / 161, decode 15.0 / 16.3 / 13.8 / 11.2 | full 3-run bench on a quiet machine |

Caveats:
- The kernel-set exports and the Phlegm cargo build ran niced outside `arbiter build`, whose queue was
  about 40 minutes deep. Every NPU run went through `arbiter run npu`.
- Benchmarks are single runs on a shared machine (`--development`, not `arbiter run --measure`).

## Decode against the floor (2026-12-07, branch `gemma4e-decode-floor`)

Floor: the bytes a decode step must stream, at 52 GB/s, the read rate the LM heads reach on this NPU (R-0012,
F-0201). Short context: the layer weights as the GGUF's Q4_0 blocks (E4B 2.219 GB, E2B 1.048 GB, the per-layer
gate and projection included) plus the q4_1 head (0.419 / 0.252 GB): **E4B 50.7 ms, E2B 25.0 ms**. At context
n the attention layers also read their cache: E4B's 4 own global layers hold 4,096 B a token and its 3 shared
global layers read them again (7 x 4 KiB x n), the 35 sliding layers 2 KiB x 512 rows each.

Profile: `OFLM_OPEN_PROFILE`, CLI, median of 10 decode steps, busy machine, one run each.

| | q4_1 set (before) | Q4_0-native set | floor | ratio |
|---|---|---|---|---|
| E4B, 27-token prompt | 65.1 ms (layers 54.7, head 9.2, host 1.3) | 60.5 ms (layers 50.5, head 8.6, host 1.4); 59.6 with the weight ring | 50.7 | 1.18x |
| E2B, 27-token prompt | 37.4 ms (layers 29.6, head 6.9, host 0.9) | 35.2 ms (layers 28.6, head 5.7, host 0.8); 35.0 with the weight ring (layers 28.0) | 25.0 | 1.40x |
| E4B, 2,098-token prompt | 85 ms (CLI wall) | 80.8 ms (layers 70.7) | 52.7 | 1.53x |
| E4B, 32,018-token prompt | not run | 242.6 ms (layers 232.5) | 69.1 | 3.5x |

What changed (commits on this branch):
- **Q4_0-native layer pools.** The QAT file's Q4_0 blocks pack into 4608-B chunks (bf16 d, m = -8 d on the
  core) instead of the q4_1 law's 5120: a tenth fewer layer bytes. E4B layers 54.7 -> 50.5 ms, E2B 29.6 -> 28.6.
  The head stays q4_1 (token_embd is Q6_K, which the Q4_0 law refuses); the layout's `lmhead_pack_chunk_bytes`
  tells `pack_lmhead` its chunk. Block prefill reads the same pools through `GQP_FMT=q4_0` GEMMs.
- **Softcap on the host threads.** The 262,144 `tanh` a token took 0.95 ms on one thread, 0.13 ms on 32: head
  stage E4B 9.2 -> 8.6 ms, E2B 6.9 -> 5.7. Same function per element, so the same bits.
- **Memtile weight ring (OPEN-DECODE-STREAM) in gx.py**, 8 deep (`G4_WRING`, in the build env): E4B layers 50.6 ->
  49.6 ms, E2B 28.6 -> 28.0, the same tokens. 16 deep fails aiecc (channel-0 BDs exhausted beside the og joins).

Kernel sets: `~/models/gemma-4-E{4,2}B-it-NPU2/open_kernels_q40` (Q4_0-native + ring, `--max-ctx 131072`), beside
the q4_1 `open_kernels`. Final gate on them: both prompts' 32 greedy tokens unchanged on both models.

Gates: the 27-token prompt's 32 greedy tokens equal the q4_1 set's and llama.cpp's on both models; at 2,098
tokens through the block route (`--gemm-block`) the 32 greedy tokens equal the q4_1 set's on both. Block
prefill at 2,098: E4B 14.2 -> 13.5 s, E2B 8.5 -> 7.8 s (CLI); `phlegm bench` (below) shows block prefill 3% slower
with the Q4_0 GEMMs instead, within this machine's run-to-run spread, not separated today.

`phlegm bench --development` (1 warmup + 1 run, 64 output tokens, `--prefill-route block`), before -> after:

| input | E4B prefill tok/s | E4B decode tok/s | E2B prefill tok/s | E2B decode tok/s |
|---|---|---|---|---|
| 512 | 189 -> 183 | 12.9 -> 13.7 | 336 -> 327 | 22.4 -> 22.8 |
| 1,024 | 187 -> 181 | 12.5 -> 13.2 | 328 -> 318 | 21.3 -> 21.7 |
| 2,048 | 183 -> 176 | 11.7 -> 12.3 | 315 -> 307 | 19.5 -> 19.8 |
| 4,096 | 177 -> 169 | 10.3 -> 10.8 | 297 -> 289 | 16.6 -> 16.9 |

### Per-core KV slices in gx.py (2026-12-07, branch `gemma4e-decode-kvslice`)

OPEN-ATTN-KVSLICE is in dxkit's `Attn` and gx.py: a global kind's window leaves the shared `ain` walk for its own
stream, each element RB rows of `[K slice | V slice]`, read with the `attn_stepw` / `attn_tailw` kernels. The engine
and manifest were unchanged (the `kvslice` field and its attnpos patch were already there for the 12B). gx.py has
two MM2S channels left after the four sets' fills (columns 6 and 7), so only the two global kinds get one:
- **E4B (two kv heads):** one stream per global kind, carrying both kv heads (`kv_share` 2, `ATTN_KVB_ALIGN`).
  Each element is 8 KB, so a core's two window buffers leave no room for a second `aout` row buffer: that FIFO
  is one deep on KVSLICE kinds. RB stays 2, because RB4 overflows L1 (`qs` alone is 16 KB at head size 512).
- **E2B (one kv head):** one stream per global kind, RB4 (`G4E_GRB`).
- **Both:** the G5 block scorer (`ATTN_G5`, rows unrolled by 4) on the KVSLICE kinds.

Knobs, all at export: `G4E_KVSLICE=0`, `G4E_KVPAIR=0`, `G4E_G5=0` and `G4E_GRB=2` give back each earlier step.

Every step below gave the old set's greedy tokens: 64 tokens on the 27-token prompt and 24-32 tokens at 2K, 8K and
32K. Token identity at 32K is the logit gate used; logits were not compared separately. Decode in ms a token (CLI,
`--gemm-block`, busy machine), with the floor and the final ratio:

| E4B | short | 2,098 | 8,018 | 32,018 |
|---|---|---|---|---|
| `open_kernels_q40` (before) | 60 | 80.8 | 112.2 | 242.6 |
| KVSLICE on the own global kind (both channels) | 60 | 78 | 105.7 | 215.4 |
| + G5 | 60 | 76 | 97.7 | 184.4 |
| one stream per global kind + G5 (`open_kernels_q40kv`) | **60** | **74** | **87** | **142** |
| floor | 50.7 | 52.7 | 55.8 | 69.1 |
| ratio | 1.18x | 1.40x | 1.56x | 2.05x |

| E2B | short | 2,098 | 8,018 | 32,018 |
|---|---|---|---|---|
| `open_kernels_q40` (before) | 35 | 49 | 75.0 | 178.7 |
| RB4 on the broadcast walk | 35 | 47 | 68.4 | 152.9 |
| KVSLICE, RB2 | 35 | 48 | — | 168.1 |
| KVSLICE, RB4 + G5 (`open_kernels_q40kv`) | **35** | **44** | **53** | **93** |
| floor | 25.0 | 25.9 | 27.5 | 34.1 |
| ratio | 1.40x | 1.70x | 1.93x | 2.73x |

Per-kind layer time at 32K (summed over the layers of each kind):

| kind | E4B before | E4B after | E2B after |
|---|---|---|---|
| global own | 104.5 | 47.0 | 24.4 |
| global shared | 77.5 | 34.7 | 33.4 |
| sliding own | 30.0 | 30.0 | 11.3 |
| sliding shared | 20.1 | 20.0 | 16.8 |

The window walk is still core-bound: about 0.6 µs per row per core. G5 and RB4 helped because they cut per-call
and per-row work, not bytes.

Eight attention cores, as Qwen uses, do not fit. gx.py has 16 cores: the 8 main cores, plus four sets of 4
attention cores, and S2MM already uses 15 of 16 channels with the og joins in the memtiles.

Kernel sets (`--max-ctx 131072`): `~/models/gemma-4-E{4,2}B-it-NPU2/open_kernels_q40kv`, beside
`open_kernels_q40`.

32K recall on E4B `open_kernels_q40kv` through `phlegm serve --max-ctx 40960 --timeout 5400` passed. The probe was
`context_recall.py` with the Gemma 4 turn template and seed 1: three keys at 10/50/90% depth in 32,736 prompt
tokens, answered "silver,green,violet", exact, in 208 s for the request. The earlier set's 32K needle took 360 s.

What is left, largest first:
1. **The KV walk (long context), now 2.05x / 2.73x the floor at 32K.** The global layers are 82 of E4B's 142 ms at
   32K, and 58 of E2B's 93. Each attention core walks its window at about 0.6 µs a row. More cores per window
   would need more attention slots, which gx.py's shim and memtile budget does not have. A faster scorer per row
   is the next lever. The sliding layers stay on the `ain` walk: about 10 ms a token over E4B's 35 layers past
   512 tokens.
2. **Context switches, about 3 ms a token.** Layer 0 costs 1.9 ms more than the others on both models: entering
   the `dx` image after the head's `lm` context. The tail enters `ln` and `lm`. Fix: the final norm and head as
   a stream of the layer image (R-0008, F-0155; `dx.py`'s ONE_CTX for Granite). The head's chunk law must then
   match the layers' (a Q4_0 head from the Q6_K embedding, a numerics change) or the main cores carry both GEMV
   entries.
3. **E2B's small layers.** E2B's sliding layers run at about 38 GB/s against E4B's 47: about 0.15 ms a layer of
   fixed cost. A GEMV_NULL build (arithmetic compiled out, every DMA kept) runs E2B layers at 28.2 ms against
   28.6 real, and E4B at 50.1 against 50.5: both are stream/dataflow-bound, not arithmetic-bound.
4. **Host stages, 0.8-1.5 ms a token:** the per-layer-input projection (2560 x 10,752 on the host in f32 and
   doubles) and 42 per-layer `act` syncs. The token embedding and the per-layer embedding row gathers are small.

### bf16 q and p on the global walk (2026-12-07, branch `gemma4e-decode-hi`)

Goal: 32K decode at 1.7x the floor or less. Not reached: E4B is at 1.95x and E2B at 2.26x.

The global kinds' G5 scorer now runs on bf16 q and p (`ATTN_HI_ONLY`, `ATTN_EXPA=3`). `G4E_HI=0` at export gives
the f32 split back. Kernel sets: `~/models/gemma-4-E{4,2}B-it-NPU2/open_kernels_q40kv2`, next to `open_kernels_q40kv`.

The gates, against `open_kernels_q40kv` on both models:
- **Tokens:** identical on both models: 64 tokens on the short prompt and 24 at 2,098, 8,018 and 32,018.
- **Logits:** first three steps at 2K and 32K, cosine 0.999994 or better, largest difference 0.107.
- **32K needle:** E4B `q40kv2` through `phlegm serve --max-ctx 40960 --timeout 5400` (`context_recall.py`, Gemma 4
  turn template, seed 1): three keys in 32,736 prompt tokens, "silver,green,violet", exact, 209 s for the request.

Decode in ms a token (CLI, `--gemm-block`):

| model | set | short | 2,098 | 8,018 | 32,018 |
|---|---|---|---|---|---|
| E4B | `q40kv` | 60 | 74 | 87 | 142 |
| E4B | `q40kv2` | **60** | **73** | **85** | **135** |
| E4B | floor | 50.7 | 52.7 | 55.8 | 69.1 |
| E4B | ratio | 1.18x | 1.39x | 1.52x | 1.95x |
| E2B | `q40kv` | 35 | 44 | 53 | 93 |
| E2B | `q40kv2` | **35** | **43** | **49** | **77** |
| E2B | floor | 25.0 | 25.9 | 27.5 | 34.1 |
| E2B | ratio | 1.40x | 1.66x | 1.78x | 2.26x |

The global walk is now bound by its stream, not by the cores. An `ATTN_NULL` build of E2B (bf16 set, the walk's
arithmetic compiled out, every DMA kept) spends 16.1 ms on the dense kind and 22.6 on dense_shared at 32K, against
17.6 and 24.6 with the arithmetic. That is about 11-12 GB/s of K and V rows a stream, the one-shim-stream rate in
R-0012 (F-0199). The rest of the gap to the floor is the window's bytes through one MM2S channel a kind.

Tried and dropped:
- **Joint score tree (`ATTN_G5_JT`, E2B RB4):** 84 ms at 32K against 77, the same tokens.
- **Memtile split per kv head (E4B, RB4 at one kv head a core):** exported (program memory 14.5 of 16 KB), but
  the first decode dispatch timed out (ERT state 8, layer 5). Not debugged: at a stream-bound walk, RB4 on E4B
  cuts calls, not bytes.
- **The window's V halves on `ain`, the K halves on the window stream (two channels a kind):** slower, E2B 84 ms
  at 32K (E4B unchanged at 135), and the tokens diverged from the second step. The per-token `ain` length patch or
  the broadcast `ain` order is the likely fault; not debugged after the timing showed no gain.

What would close the gap, largest first:
1. **Fewer bytes a row:** an 8-bit K and V cache for the global kinds (per-row scale), half the stream's bytes.
   The prefill image writes the same cache, so its writer changes too, and the numerics gate applies.
2. **More channels a window:** the two kinds' channels (columns 6 and 7) are idle while the other kind runs. A
   kind that used both needs a route from one channel to two sets of cores, which IRON's object FIFOs do not
   give (packet-switched flows would).
3. **The final norm and head in the layer image** (about 3 ms a token, item 2 above), not tried here.

### 8-bit K/V cache for the global walk: measured first, not built (2026-12-07, branch `gemma4e-kv8`)

The plan was to halve the global walk's stream bytes with int8 K and V codes (a bf16 scale per 32 dims, as
Inkling 2's `inkling2-kvq-v1`) and dequantize them to bf16 on the attention cores before the existing G5 block
scorer. A compute probe says that cannot pay:

| E2B, `q40kv2` kernels, same session | short | 32,018 |
|---|---|---|
| decode ms a token | 34 | 77 |
| `ATTN_REPEAT=2` (each block scored twice) | 35 | 117 |

Scoring every block twice adds 40 ms at 32K and 1 ms at a short prompt (the sliding kinds' 512-row windows), so
the global walk's arithmetic is about 40 ms a token at 32K. The `ATTN_NULL` build above puts its stream at about
39 ms (16.1 + 22.6). The walk is bound by both at once: the earlier note that it is "bound by its stream, not by the
cores" holds only in that removing the arithmetic saves little. Halving the bytes leaves 40 ms of arithmetic, and
the dequantize step (unpack, convert, scale, round, per value) adds to it, so an int8 cache read through the bf16
scorer would be no faster and probably slower. Nothing was exported or committed for it; the probe set was deleted.

What would close the gap, given both limits:
1. **An 8-bit scorer, not an 8-bit cache alone.** K and V cached as bfp16 (int8 mantissas, one exponent per 8
   values: 9 bits a value, 56 % of bf16), scored with the native bfp16 8x8x8 multiply (`mac_8x8_8x8T`, as
   `bert_fused.h` attend already does for BERT's int8 cache), q and p converted to bfp16 once a block. That cuts the
   bytes and the arithmetic together. It is a new block kernel (scores, online softmax, P x V), a bfp16 row writer in
   `attn_k` / `attn_v`, a reader for the KV-shared kinds' current row, the host prefill writer (`block_host.cpp`)
   and `fa_wide` reading the same rows, and the manifest's KV format with them: multi-day.
2. **A second stream a kind** (the two free MM2S channels, one per global kind today) only helps once the
   arithmetic is also cut; on its own it moves the 39 ms stream bound, not the 40 ms arithmetic one.
3. `ATTN_G5_MMUL` (bf16 8x8x4 mmul scorer) needs 8-row blocks: E2B's window elements would double to 16 KB a
   buffer, the size that already failed to fit E4B at RB4. Not tried.

### bfp16 global cache and scorer: budgets checked, not built (2026-12-07, branch `gemma4e-kvbfp`)

Stopped before writing kernels; three findings make it a multi-day port, not one session:

1. **Both halves must fall.** E2B at 32K: 77 ms a token, about 35 ms of it the non-global layers; the global walk is
   about max(40 ms arithmetic, 39 ms stream) = 42 ms. 1.7x of the 34.1 ms floor is 58 ms, so the global walk must
   reach about 23 ms: the stream needs at most 59 % of today's bytes (bfp16 is 56 %, just inside) and the
   arithmetic must also get about 1.75x faster. Cutting only one half moves nothing.
2. **The PV product cannot read a per-token bfp16 V.** The native multiply (`mac_8x8_8x8T`) shares one exponent
   across 8 values of the reduction axis. For q.K the axis is head dims, so a K row converts on its own. For P.V
   the axis is keys, so V needs one exponent per dim per 8 tokens, which a one-row-a-step writer cannot produce.
   V would have to stay bf16 for the newest partial block and be re-blocked into bfp16 tiles every 8 tokens (by
   the attention core, out through `aout`), with the window walk reading full bfp16 blocks plus a bf16 tail.
   `bert_fused.h` avoids this because BERT's whole sequence is known up front.
3. **No L1 to spare on the global attention cores.** From the built images' `input_with_addresses.mlir`: E4B's
   global cores end at 64,288 B and E2B's at 62,240 B of 65,536 (`qs` 16 KB, two 8 KB window elements, `oacc`
   4 KB, og and ain elements, 0x1800 stack). An 8-row bfp16 block of K and V is 9.2 KB per kv head (E4B's paired
   stream: 18.4 KB, two deep 36.9 KB against today's 16 KB), plus the exponent transpose and V re-block scratch.
   E4B does not fit without a different core split; E2B fits only if `qs` shrinks to a bfp16 q (4.6 KB).

What a working version needs, in order: a bfp16 K row writer and a bf16 V tail with an every-8-tokens block
writer in `attn_k`/`attn_v`; a block kernel (q.K in bfp16, online softmax, P.V in bfp16 over full blocks and bf16
over the tail); gx.py's window stream reading two regions; a cache-format manifest field with the engine reader;
the prefill side either writing the same format (`block_host.cpp`, `fa_wide`) or a one-time conversion of the
prefilled global rows into a bfp16 copy (about 450 MB at 32K on E2B, +56 % cache memory); E4B on a core split with
room for the blocks. Estimate: several days, with an NPU gate after each step.

### bfp16 global cache and scorer: built (2026-12-07, branch `gemma4e-kvbfp-impl`)

The design above changed after a precision study on K / V rows from E2B's own weights (layers 4 and 14):
**one exponent per K row and one per V row** (int8 mantissas) lose nothing measurable against one per 8 values
(attention cosine 0.99980-0.99995 against bf16 either way). That removes finding 2's problem: V's row exponent
is folded into P (P' = p x 2^(Ev-133), quantized per block of 8 keys), and V's mantissas go into the bfp16
multiply as integers. No repack, no bf16 tail, no two-region stream (step 3 of the old list is not needed).

- **Format** (`designs/attn/kvbfp.py`, the reference): a record per token and kv head,
  `[K int8 x HD | Ek Ev 0 x6 | V int8 x HD | 0 x8]`, 1,040 B at HD 512 (51 % of bf16). Records live in 8-token
  blocks laid out so each 8x8 operand is one 64-byte chunk: a block is the scorer's operand as stored.
- **Kernels** (`designs/attn/attn_kvbfp.h`, `attn_bfp{m,q,k,v,i,w,t,f}.cc`): the writer quantizes the k and v
  rows on the core; q is kept as bfp16 tiles in the log2 domain (4.6 KB, against 16 KB for the bf16 `qs`);
  the block scorer does bfp16 q.K, an integer row max (exact power-of-two rescale), exp2, and bfp16 P'.V. The
  window always runs through the block holding `pos`; the tail kernel puts this token's record into its slot.
- **Image** (`G4E_KVBFP=1` at export, `dxkit.py` `Attn.BFP`): global kinds at one kv head (E2B) take 8-row
  window elements of one block (8.3 KB); the record drains into its block (8-byte pieces 64 B apart). L1 of the
  global attention cores: 27.9 KB (was 62.2 KB). Program memory 14.3 of 16 KB. `G4E_KVBFP=0` (default) builds
  today's path.
- **Engine:** manifest `kv_format: bfp8` on the kernel and `format: bfp8` on the layer state; the attnpos table
  patches the drain into the block and the window in whole blocks; the host block attention reads the cache
  into a bf16 scratch, rounds the block's own rows to the cache's values and packs them back (`kvbfp_host.hpp`).
  Checkpoints copy whole blocks.
- **Unit gate on the NPU** (`kvbfp_check.py` on `kvbfp_probe.py`, one core): record bit-exact, q tiles within
  2^-6, attention cosine 0.999999 against the scorer's arithmetic and 0.99974-0.99986 against exact attention.
- Probe lesson: the basic-sequential allocator packs buffers 32-byte aligned and 64-byte vector stores drop the
  low address bits; a 1,040-byte buffer moved the next one off alignment and its stores landed in the record.
  The core's record buffer is padded to 64 B.

#### Results (2026-12-07, `open_kernels_q40bfp`, against `open_kernels_q40kv2`)

Kernel sets: `~/models/gemma-4-E{2,4}B-it-NPU2/open_kernels_q40bfp` (`G4E_KVBFP=1`, `--max-ctx 131072`), next to
`open_kernels_q40kv2`. CLI `--gemm-block`, the same prompts as the earlier tables.

Decode in ms a token:

| model | set | short | 2,098 | 8,018 | 32,018 |
|---|---|---|---|---|---|
| E4B | `q40kv2` | 60 | 73 | 85 | 135 |
| E4B | `q40bfp` | **60** | **71** | **77** | **102** |
| E4B | floor | 50.7 | 52.7 | 55.8 | 69.1 |
| E4B | ratio | 1.18x | 1.35x | 1.38x | **1.48x** |
| E2B | `q40kv2` | 35 | 43 | 49 | 77 |
| E2B | `q40bfp` | **35** | **42** | **45** | **60** |
| E2B | floor | 25.0 | 25.9 | 27.5 | 34.1 |
| E2B | ratio | 1.40x | 1.62x | 1.64x | **1.76x** |

At 32K the global kinds take E4B 42.0 ms (was 74.5) and E2B 25.5 ms (was 39.6); the sliding kinds and the head
are unchanged.

Gates:
- **Unit (NPU, one core):** `kvbfp_check.py` PASS at pos 32, 35, 37, 39: record bit-exact, q tiles within 2^-6,
  attention cosine 0.999998-0.999999 against the scorer's arithmetic, 0.9993-0.99986 against exact attention.
- **Tokens:** E2B identical on the short prompt (64), at 2,098 and 8,018 (24 each); at 32,018 the first 4 agree and
  step 4 is a near tie (top two 0.36 apart, the bf16 set's token second). E4B: short 25 of 32 (tie at step 25,
  0.41 apart), 2,098 7 of 24, 8,018 1 of 24 (step 1: 0.51 apart, the bf16 set's token second), 32,018 4 of 24 (step 4: 0.07 apart, the bf16 set's token second).
- **Logits** (first three steps against `q40kv`): 2K cosine 0.99935-0.99992 (E2B) and 0.99964-0.99989 (E4B), largest
  difference 1.2 / 1.9; 32K 0.9937-0.9990 (E2B) and 0.9978-0.9997 (E4B), largest 2.2 / 3.6. The bf16 sets agreed
  to 0.999994. This is the 8-bit cache's error: per-row int8 K costs about 4e-4 of attention cosine a layer (the
  proxy study), and the global layers compound it.
- **32K needle** (`phlegm serve --max-ctx 40960 --timeout 5400`, `context_recall.py`, Gemma 4 template, seed 1):
  E2B exact ("silver, green, violet", 32,736 prompt tokens, 310.6 s, `needle-32k-E2B.json` sha256 8da20165bf6f3518);
  E4B exact ("silver,green,violet", 407.5 s, sha256 86f37918a412f3ea).

Open:
- **Prefill past 4,096 tokens runs the host attention.** `fa_wide` reads bf16 rows, so the 8-bit layers fall back
  to `host::gemma4_attention` (the cache read into a bf16 scratch a block). 32K prefill: E2B 293 s against 125 s,
  E4B 397 s. A bfp16 `fa_wide` (K / V read as blocks, 32 keys a chunk = 4 blocks) is the next step; until then
  131K prefill is impractical (about 16x the 32K attention), so the 131K needle was not run on this set.
- **E2B at 32K is 1.76x the floor, not 1.7x.** The scorer is now about 1,000 cycles a block on each of a kind's
  four cores, each core walking every block for its two heads (two of the 8x8 multiply's eight rows). Splitting
  the blocks across the cores (each core all eight heads, a quarter of the blocks, a merge of the four partial
  softmax states at the end) would cut the walk about 4x; it needs a memtile distribute of 4-block elements, the
  merge between cores and a new og layout. Not started.
- The record drain's padding pieces land on the next block's first K chunks of a later token, so the cache keeps
  16 rows of slack; a snapshot restore that moves `pos` back leaves no stale record inside the window (only rows
  past `pos`, which the scorer masks).

### 8-bit cache follow-up: prefill, quality, block split, long needles (2026-12-07, branch `gemma4e-kvbfp-impl`)

**Prefill past 4,096 on the NPU again.** The block route keeps a bf16 copy of each 8-bit global cache while a
prompt runs, rounded to the values the cache holds, and runs `fa_wide` over it; the copy is freed when the
prompt's last block is in (`core.cpp`, `kv_shadow_`). E2B 32K prefill 285 -> 128 s (the bf16-cache set: 125 s),
E2B 8K 33.3 -> 29.5 s, E4B 8K 53.1 -> 51.7 s. Prefill logits against the bf16-cache set at 32K: cosine
0.9963-0.9998 (the host path was 0.9937-0.9990). A first version did not flush the rows it copied when the copy
grew: 8K prefill logits changed from run to run (cosine 0.94). Fixed in de5dab6; two runs now match bit for bit.
The copy costs memory during a prompt only: the E4B 131K serve peaked at 23.3 GB RSS.

**Quality** (`--logit-stats`, the second half of 2K / 8K / 32K windows of one essay file, 1,023 / 4,095 /
16,383 scored positions; llama.cpp `llama-perplexity --device none` on the same tokens for reference):

| model | window | llama.cpp PPL | bf16 cache PPL | 8-bit cache PPL | top-1 agree | top-8 KL |
|---|---|---|---|---|---|---|
| E2B | 2K | 29.79 | 29.72 | 29.84 | 98.2 % | 0.0004 |
| E2B | 8K | 32.74 | 32.72 | 32.84 | 97.3 % | 0.0014 |
| E2B | 32K | 28.64 | 28.88 | 28.96 | 97.7 % | 0.0012 |
| E4B | 2K | 20.67 | 20.54 | 20.51 | 99.1 % | 0.0005 |
| E4B | 8K | 21.83 | 21.60 | 21.57 | 97.7 % | 0.0014 |
| E4B | 32K | 16.75 | 16.69 | 16.68 | 98.1 % | 0.0011 |

The 8-bit cache costs E2B about 0.3-0.4 % perplexity and E4B nothing measurable; top-1 agreement with the bf16
cache is 97-99 %.

**Block split of the E2B walk (`G4E_KVB_SPLIT=1`, off by default).** Each of a global kind's four cores scores
all eight heads on every fourth block; the partial states merge core to core and core 0 writes every head.
It built (program memory 15.4 of 16 KB) and gives the same tokens on the short prompt and at 32K, but decode
did not move: 60.0 ms at 32K, the same as the head split, on a measured run (NOISY: a browser). The walk is
bound by its window stream, one MM2S channel at about 12 GB/s (34 MB a layer at 32K in about 2.8 ms), not by the
cores. gx.py has no free MM2S channel: 8 weight streams, `lni`, `x`, four `ain` and the two global window
streams use all 16. A second stream a global kind needs a channel freed: the own and shared global kinds on
one slot (the shared kind's `ain` and cores go free), packet-switched flows, or `x` riding the weight streams.
Each is a gx.py restructure. E2B stays at **1.76x** the floor at 32K; E4B at 1.48x. (Both ratios use the
bf16-cache floor; against the 8-bit cache's own bytes the 32K floor would be lower.)

**Needles** (`phlegm serve --prefill-route auto`, `context_recall.py`, Gemma 4 template, seed 1):
- E2B 32K on `open_kernels_q40bfp`: exact ("silver,green,violet", 32,736 prompt tokens), 136 s (was 310.6 s on
  the host-attention prefill); `needle-E2B-32768.json` sha256 of the request f776e77deec16724.
- E4B 131K on `open_kernels_q40bfp`: exact (131,040 prompt tokens), 959 s, bridge peak RSS 23.3 GB; request
  sha256 341a377ad98d7463.

### Final norm and head on the layer image (2026-12-07, branch `gemma4e-e2b-58`)

Goal: E2B decode at 32K at 1.7x its 34.1 ms floor or less (58 ms). **Reached: 56.4 ms (1.65x).**

The profile showed layer 0 costing 2.0 ms more than the other sliding layers at every context: entering the
16-core layer image after the head's own image (R-0008). The final norm was a third image (0.2 ms). `G4E_HEAD=1`
puts both on `gx.py` as a fifth stream (part `head`), so a decode step stays in one context:
- The norm helper computes the final norm. Every main core then runs 512 of the head's 4,096 bands with the
  q|k|v GEMV call. The rest of a layer's program runs on dummy traffic: RTP group counts of 0 where it takes
  weights, junk to and from scratch past the logits. Every worker ends its body where a layer would. No core
  program changed (program memory as before, 14.3 of 16 KB).
- The head moves to the layer cores' Q4_0 law: `token_embd` (Q6_K) requantized at load with a least-squares
  block scale over 21 code sets (`pools.cpp`). The plain max rule cost E2B 0.8 % perplexity at 8K, the search 0.25 %.
  The head pool shrinks from 252 to 226 MB (E4B 419 to 377 MB).
- The tail's dispatch queues behind the last layer at submit-ahead level 1 (`core.cpp`), as same-context
  layers already do.

Kernel sets (`--max-ctx 131072`, `G4E_KVBFP=1 G4E_HEAD=1`): `~/models/gemma-4-E{2,4}B-it-NPU2/open_kernels_q40bfp2`.
Measured with the CLI, `OFLM_OPEN_PROFILE` median of the decode steps:

| E2B decode, ms a token | 27 | 2,098 | 8,018 | 32,018 |
|---|---|---|---|---|
| `open_kernels_q40bfp` | 34.5 | 41.5 | 45.0 | 60.0 |
| `open_kernels_q40bfp2` | **30.9** | **37.9** | **41.8** | **56.4** |
| floor (q4_1 head) | 25.0 | 25.9 | 27.5 | 34.1 |
| ratio | 1.24x | 1.46x | 1.52x | **1.65x** |

The 32K pair ran back to back under `arbiter run --measure`. It reported NOISY because a browser was using two
cores; the earlier 60 ms figure had the same noise. Per step at 32K the head is 5.7 -> 4.3 ms and the
own-cache sliding layers 11.3 -> 9.1 ms (layer 0's switch); the other kinds are unchanged. The floors still count
the q4_1 head. With the Q4_0 head's bytes they are 0.5 ms lower, and 32K would be 1.68x.

E4B (CLI wall, busy machine): 27 tokens 62 -> 57 ms, 2,098 tokens 72 -> 67 ms, 8,018 tokens 77 -> 74 ms.
E4B at 32,018 under `--measure` (NOISY, the same browser): 98.4 ms (1.42x its 69.1 ms floor), against 102 ms
on `open_kernels_q40bfp`; head 7.0 ms.

Gates:
- Greedy tokens against `open_kernels_q40bfp`: E2B identical at 27 (64 tokens), 2,098 (32) and 32,018 (48);
  E4B identical at 27 and 2,098 (32 each). E2B at 8,018 changes at the first token, where the old set's top
  two logits are 0.108 apart (1109 against 236761, a full stop). The new set picks the other one and continues
  with the same text one token later.
- Logits at the first step, 2K: cosine 0.997-0.9997 against the q4_1 head.
- Perplexity at 8K (`--logit-stats`, 4,095 positions; the essay windows above):

| model | llama.cpp | q4_1 head (`q40bfp`) | Q4_0 head (`q40bfp2`) | top-1 agree |
|---|---|---|---|---|
| E2B | 32.74 | 32.84 | 32.92 | 97.1 % |
| E4B | 21.83 | 21.57 | 21.77 | 98.3 % |

  E4B loses 0.9 % to the Q4_0 head; it stays below llama.cpp's figure on the same tokens.
- E2B 32K needle through `phlegm serve` on `open_kernels_q40bfp2` (Phlegm `phlegm-gemma4e` built on this
  branch): exact ("silver,green,violet", 32,736 prompt tokens), 128 s; request sha256 f776e77deec16724.

**Decision (owner, 2026-12-07): the Q4_0 head ships on E2B only.** E2B runs `open_kernels_q40bfp2`
(+0.25 % perplexity for 3.6 ms at 32K). E4B stays on `open_kernels_q40bfp` (q4_1 head): it meets the goal
there (102 ms, 1.48x), and the Q4_0 head would cost it 0.9 % for 4 ms. The file stores the head as Q6_K; both
sets requantize it at load, to Q4_0 (E2B) or q4_1 (E4B). `~/models/gemma-4-E4B-it-NPU2/open_kernels_q40bfp2`
is kept for A/B only.

The head stage (dispatch, logits read-back and softcap) is 4.3 ms for 226 MB. The old 4-core head image ran
5.3 ms for 252 MB, and an 8-core build of it 5.1 ms. Not done: the per-layer input projection and the 35
per-layer `ple_in` syncs stay on the host (0.75 ms a token, `embed_ms`).

## Spec impact

New requirements (names provisional):
- **OPEN-VISION-GEMMA4:** the Gemma 4 vision tower and projector on the NPU from the mmproj GGUF, every
  soft-token budget the processor allows.
- **OPEN-VIDEO-GEMMA4:** frame decode, sampling and timestamps on the host; frames through the tower;
  the token layout of Google's chat template.
- **OPEN-AUDIO-GEMMA4:** the audio conformer and projector on the NPU; the mel front end on the host.
- **OPEN-SPEC-MTP-GEMMA4:** the MTP drafter on the `gemma4e` route, if it ships (step 5).

Modified requirements:
- **OPEN-FAMILY-GEMMA4:** takes #238's E-series text; states the GGUF source, the 131,072 context and a
  `## Production bar` audit table for E2B and E4B.
- **OPEN-VISION-EMBED:** Gemma's 1-D positions, and media rows through block prefill, not one token a
  step (2240 video tokens one at a time would fail the block-route item).

## Decisions for you

1. **Source GGUF.** Recommendation: keep Google's QAT Q4_0 for the text weights. QAT weights are
   trained for Q4_0, and Q4_0 is the engine's native pool law. Step 1 measures it against Unsloth's
   Q4_0 and Q4_1 by perplexity and KL to the BF16 model, and the bar's exception reason is that number.
   The drafter comes from Unsloth either way: Google publishes none.
2. **Video API.** The OpenAI chat API has no standard video part. Recommendation: accept a `video_url`
   content part (vLLM's shape) with a local path or URL, and a `frames` option. This is OFLM server
   work, a separate effort (`AGENTS.md`); the plan only defines what the engine here takes.
3. **Order.** Recommendation: import and text bar first (steps 0-4), then vision, then video (it reuses
   vision), then audio. The MTP drafter can run in parallel with the towers.

## Steps

0. **Import #238 here.** This repo is the canonical home of `open_kernels/`, `src/open_qwen36/` and
   `specs/open-engine/`. Bring in #238's parts of those trees with `cherry-pick -x` where they apply,
   and a ledger row in `UPSTREAM.md`. This repo's 12B route moved past OFLM main (bfp16 prefill GEMMs,
   Q4_0-native 4608-byte chunk, 8-core KV-slice decode attention); `gx.py` keeps `dxkit.py`'s frozen
   copy for now. Gates: #238's E4B gates reproduce (45/45 argmax, the same 24 and 32 greedy tokens, the
   same instruction streams). Then export and run **E2B** on the NPU with the same gates.
1. **Source and quality.** Fetch both Google QAT and Unsloth Q4_0 / Q4_1 for E2B and E4B (record
   revisions and sha256). Reference: transformers BF16 from `google/gemma-4-E{2,4}B-it`
   (R-0004). Gate: perplexity and KL on a long real document, and greedy decode, for each source.
2. **Context to 131,072.** Own-KV layers only: E4B has 4 global layers x 2 kv heads x 512, about
   16 KiB a token, 2 GiB at 131,072; E2B about 0.75 GiB. Sliding layers hold 512 rows. Read R-0005 and
   R-0011 first. Gates at 8k, 32k and 128k: the `fa_wide` accuracy gate, greedy against the reference,
   no NaN, and the shared-layer windows at their boundaries.
3. **Near optimal.** `dibs run --measure`, performance mode (R-0006). Profile decode per stage at 0 /
   2k / 8k / 32k / 128k and prefill per op family at 512 / 2048 / 8192 / 32768. llama.cpp Vulkan on
   the same machine as the baseline. Find the 85 to 62 tok/s prefill drop first. Then port this repo's
   12B gains into `gx.py` one at a time, each gated for bit identity or KL: Q4_0-native chunk (12B:
   -6-7% decode), KV-slice decode attention, bfp16 prefill GEMMs. Name what is left, largest first.
   Read R-0001, R-0003 / R-0008, R-0012 / R-0013 before kernel changes.
4. **Host stages.** A table of every host stage and its cost: the PLE row gather from the
   262,144-row table, the softcap, sampling, the tokenizer, and (later) image resize, frame decode and
   the mel front end.
5. **Drafter.** Read llama.cpp #24282 for the `gemma4-assistant` graph and dump the MTP GGUF's tensor
   table. Measure prompt lookup on `gemma4e` first (the verify step is the cost). Then MTP: it reuses
   the target's KV, so it needs the shared-cache aliasing #238 already has. Matrix as OPEN-SPEC-LOOKUP:
   SPEC IDENTICAL on every run, acceptance and speed at 0 / 2k / 8k. Ship the best, or reject each with
   the measured reason.
6. **Vision tower on the NPU.** The primitives exist (table in gemma4-multimodal-kernels.md). Open:
   - the bidirectional attention: `whisper_fa` fails at real magnitudes (0.096 against 0.04); the
     online-attention path passes (3.37e-7). Build on the online path or fix the scaled one.
   - weights from the mmproj GGUF (`v.*`, `mm.input_projection`), a scheduler for the 16 layers,
     the position-table gather, the projector into the text width.
   - preprocessing on the host for every soft-token budget the processor accepts (confirm the set;
     70 / 140 / 280 / 560 / 1120 expected).
   - the engine: media rows into block prefill at 1-D positions.
   Gates: tower output against transformers per budget (corr > 0.9999); image QA answers through
   `oflm serve`; the cost of each image budget.
7. **Video.** FFmpeg decode (OPEN-VISION-IMAGE-READ's link), 32-frame sampling, 70 tokens a frame,
   timestamps as Google's chat template writes them. Gates: token layout equal to the HF processor's on
   a test clip; frame embeddings against transformers; a clip QA through `oflm serve`; the time per
   clip, with host and NPU parts named.
8. **Audio tower on the NPU.** Primitives exist for every op family. Open: the conformer wiring, the
   relative-key projection packing, clipped linears from the GGUF's stored ranges, weights from `a.*`,
   the projector, the mel front end on the host (the eps hazard above). Gates: features and tower
   output against transformers; transcription of reference clips against transformers' text; a 30 s
   clip through `oflm serve`.
9. **Record.** The audit table into OPEN-FAMILY-GEMMA4; the new requirements; `RECOMMENDED_MODELS.md`;
   `benchmarks/reference/engine-changes.json`; archive this plan. Do not change #238 or other OFLM
   code from this plan (`AGENTS.md`).

## For the separate OFLM effort (not done here)

- `src/model_list.json`: entries for E2B and E4B naming the text GGUF, the mmproj and the drafter, with
  the real quant, family `gemma4e` and context 131,072. Drop the text-only refusal when the towers land.
- `oflm-add` for the mmproj and the MTP files; `oflm serve` image, video and audio requests; the video
  content part (decision 2).
- Thinking on: the answer goes to reasoning and the raw `<|channel>thought` block leaks (#238). Tool
  calling on the open path.
- `oflm bench` on a benchmark page; the README row (#241); adding the model to #240.
