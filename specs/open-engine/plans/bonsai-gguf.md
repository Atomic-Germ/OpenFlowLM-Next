# Plan: Ternary Bonsai 2 / 2.5 from PrismML's GGUF, engine side brought home

Written 2026-12-06. Part D of `.plans/production-bar-sprint-2026-12-06.md`. Decision (user, 2026-12-06):
q4nx is retired for Bonsai; both models load PQ2_0 GGUF directly.

## Why the support is not here

open-kernels took OFLM's `open_kernels/` (kernels and recipes) on 2026-10-19 / 23, including #161 and
#203's kernel halves (`gemv_t2`, `gemv_t2n`, `lm_head_t2`, `verify`, `fwht_int`, `recipes/dflash2.py`,
the t2 paths in `recipes/qwen35.py`). At that time the C++ engine still lived in OFLM, so the engine half
was kept only as a companion patch: `upstream-patches/bonsai-runtime.patch` (205 lines, #161 era, against
OFLM `f92ac640`). #201's speculative stack and #203's DFlash 2 engine code were not kept even as patches.
When `src/open_qwen36/` became canonical here, it came from OFLM **main**, and #148 / #161 / #201 / #203
were merged only into OFLM `feat/qwen35-27b`, never into main. So the recipes here emit t2 manifests that
the engine here cannot read (`manifest.cpp` and `pools.cpp` have no t2 code). AGENTS.md's one-contract
rule is broken for this family today.

## Approach

Base: the qwen-dense branch (`feat/qwen-dense-production-bar`), which has the Qwen3.5 dense GGUF route,
the four-row verifier with exact rollback, MTP from the GGUF, prompt lookup, and Phlegm's `saluki`
bridge. Bonsai is that architecture at hidden 5120 with t2 weights.

Port from OFLM `feat/qwen35-27b`, adapted to the current engine, by hand (the files have moved too far
for `cherry-pick`; credit the PRs in the commit messages and in UPSTREAM.md):

| Piece | From | Bring | Leave behind |
|---|---|---|---|
| t2 pool, rotated head, Hadamard preps, merged one-context image | #161 (`pools`, `manifest`, `core`, `block_host` + tests) | all | the q4_1 container reading |
| PQ2_0 to t2 at load | OPEN-CONVERT-PRISM-TERNARY (`q4nx-build/prism.py`, Python) | the rules, re-implemented in the C++ GGUF packer: type 142 codes to 2176 B t2 chunks, sign folds into the norms and alpha/beta, `ffn_up` row signs, embedding un-rotated, head kept rotated ternary, value-head order | q4nx-build |
| verify | #201 (`spec.hpp`, `verify_slots`) | nothing if the qwen-dense four-row verifier covers the t2 image; otherwise only the `stateslot` / `attnposv` patches | #201's spec stack (the qwen-dense one replaces it) |
| DFlash 2 drafter | #203 (`dflash2*.{hpp,cpp}`, `tap_ring.hpp`, taps in `core`) | all, as a `Drafter` on the qwen-dense spec interface | its GGUF / manifest refactors already superseded here |

## Steps

0. Commit the qwen-dense worktree's 42 files on its branch (sprint plan B1), then cut `bonsai-gguf`
   from it with `--no-track`.
1. **Contract first.** List every manifest key `recipes/qwen35.py` writes for a t2 spec; add a manifest
   test that reads a t2 fixture. Red now.
2. **Reader.** t2 pool and rotated head in `pools` / `manifest`; PQ2_0 packing in the GGUF path. Tests:
   a PQ2_0 block decodes to `(code - 1) * s` exactly; sign folds match the Python rules on a small
   synthetic tensor; the head reads back exactly by row.
3. **Engine.** The #161 core and block-host pieces on top of the qwen-dense code. Export the Bonsai 2
   kernel set (rebuild every stream). Gate: 32/32 greedy against PrismML llama.cpp
   (`~/code/llama.cpp`, CPU, `--device none`) on `short` and a 512-token prompt; block prefill followed
   by decode equals token-by-token decode at the first boundary.
4. **Phlegm.** `phlegm run` and `serve` through `saluki` with the t2 spec; reasoning and a tool round trip.
5. **Speculation.** Lookup on the four-row verifier (parity both orders); DFlash 2 port with its
   `dflash2_test` / `taps_test`; drafts agree with `utilities/dflash2_ref.py` per OPEN-DRAFT-DFLASH2's
   procedure.
6. **Bonsai 2.5.** Same route, its PQ2_0 GGUF: greedy against PrismML llama.cpp; MTP from its `-mtp`
   GGUF (check the MTP layer's tensor types first; if ternary, it rides the t2 pool).
7. Then the bar runs in the sprint plan (drafter bench, 32K / 131K / 262K, profile, bench).

## Spec impact

**Modified requirements**
- **OPEN-CONVERT-PRISM-TERNARY:** now the engine's GGUF packer, not q4nx-build. Applies to open-kernels
  (`src/open_qwen36/pools.cpp`). Same acceptance criteria for the head and folds, now as C++ tests.
- **OPEN-QUANT-T2:** the pool comes from PQ2_0 directly. Applies to open-kernels.
- **OPEN-DECODE-SPECULATIVE-VERIFY:** for the t2 image either it is the qwen-dense four-row verifier, or
  only its slot patches are kept (decided at step 5).
- **OPEN-DRAFT-DFLASH2, -WALK, -SYNC, OPEN-DECODE-TAPS:** Applies to open-kernels; the drafter is a
  `Drafter` on the current spec interface.
- **OPEN-FAMILY-QWEN35:** Ternary Bonsai 2 and 2.5 27B are GGUF members; production-bar audit table.

**Removed:** q4nx-container loading for Bonsai. The q4nx file reader stays for other families until
they are moved.

**New:** none expected.

## Risks

- The #161 core changes predate six weeks of engine work here (one-context routes, rows / verify keys,
  GGUF twins). Most of the port time goes here.
- The merged-image ABI (version 7 DIT mapping, `rows` and `verify` keys) must stay intact (UPSTREAM.md
  2026-10-19 / 23 notes).
- Strix Point numbers from October don't transfer to this Strix Halo machine; measure again.

## Status 2026-12-06 20:00 (Bonsai fork)

- Done: PQ2_0 reader, sign folds, `q35_t2` packer, `rb_win`, recipe GGUF view for hadamard; native tests
  (`gguf_pack_test`: `q35_t2 PQ2_0 ...`, `PrismML sign folds ...`). Kernels `lx` / `ax` / `lm` (dux, t2,
  `OPEN_LAYER_VERIFY=0`) built at `~/models/Ternary-Bonsai-2-27B-NPU2/kernels`; Bonsai 2.5 shares them (identical
  sign vectors) via `~/models/Ternary-Bonsai-2.5-27B-NPU2/open_kernels`.
- NPU: both models load and decode at 4.7-4.8 tok/s (205 ms a step, part1 ~180 ms, lm head ~10 ms), but the greedy
  tokens are wrong (Bonsai 2 "The capital of France is" -> 147759, ...; llama.cpp CPU -> " Paris.").
- Host check against PrismML llama.cpp (`llama-eval-callback`, token "The"): the un-rotated embedding matches
  exactly (sum 0.609900); the signed norm output matches `attn_norm * signs.5120`; layer 0's qkv computed on the host
  from the packed t2 pool matches llama.cpp's `attn_qkv` output to bf16-scale rounding (-0.1253 / 2.9701 / -1.1917
  against -0.1196 / 2.9684 / -1.1894). So the packing and folds hold for qkv; the mismatch is downstream (kernels
  built from this tree's recipes, which drifted from #161: `xcommon.py` 210 diff lines, `qwen36moe.py` 660;
  the bf16 `xm` was one such break, fixed), or in a tensor not yet host-checked (alpha / beta, ssm_out, the head).
- Next: `--layers 1 --dump-act all:` against llama.cpp's layer-0 tensors (`cmp.py` offsets: xn 0, qkv 12288,
  z 53248, out 212992, res 233472, xm 253952, h 266240) to find the first stage that diverges.

## DFlash 2 drafter status 2026-12-06 20:35 (branch `bonsai-dflash2`)

- Drafter kernels (`~/models/dflash2-kernels`, 8 `gemv_t2n` shapes) pass on the NPU against the fp64 host reference
  (N=6144 K=5120: cos 1.0, maxrel 2.6e-6, 0.55 ms; head N=248320 K=5120: cos 1.0, maxrel 3.3e-6).
- Drafter pass on the NPU: 58.6 ms mean, 54.2 ms min (gemv 38.2, head 14.6, attn 2.7, select 1.5, host 12.5).
- Decode taps keep the pipeline (#203's lazy copy). Target greedy is coherent after 87a1736 (157 ms/token, 6.4 tok/s).
- `--spec-dflash2 64`, drafts checked by serial steps (no verify image yet): SPEC IDENTICAL on code and chat, but
  only 1.24 / 1.26 tokens a cycle. Without the target-sign fold: 1.00. So the fold is needed, and the drafter
  still has a bug. Next: compare the drafter's logits with OFLM's reference for one cycle. Check the tap
  layer offset (5/19/33/47/61 against llama.cpp's 6/20/...), the fc input order, and whether the target's `lm` kernel and
  `gemv_t2n` apply the same rotation to the head input.
- Acceptance A/B, 20:39 (code prompt, 64 tokens; baseline 1.24 tokens a cycle). The three cheap suspects are ruled out:
  - taps at llama.cpp's ids 6/20/34/48/62 with no -1 shift: 1.29, within noise of the baseline. The shift is kept.
  - taps concatenated in reverse order into fc: 1.07.
  - no target-sign fold on the head input (out_norm only): 1.00. The fold stays.
  All runs gave SPEC IDENTICAL. Next suspects: the drafter's own GEMV weights (pack checked only on attn_k /
  conv_proj, not fc / kv / qkv on the NPU with real weights), the conv2 / mask-token path, and the
  selector lattice. Diff one drafter pass against OFLM's or the training repo's reference logits for the same taps.

### 21:40 update: llama.cpp oracle

PrismML llama.cpp (`~/code/llama.cpp`, `150c132fd`), CPU only (`--device none`), the same Bonsai 2 PQ2_0 GGUF and the
same HF drafter GGUF, `--spec-type draft-dflash --spec-draft-n-max 3`, the Fibonacci code prompt, 96 tokens greedy:
draft acceptance 0.633 (62 of 98), mean accepted length 2.88. So the drafter file and its pairing with this target are
fine, and the NPU port's ~1.25 is a port bug. Checked and ruled out by reading: the embedding the drafter borrows
(`embed_row` un-rotates PrismML's PQ2_0 `token_embd`), the Hadamard block size and normalization (1024, 1/32), the
folded-weight list, and `sample_from_anchor` (llama.cpp applies it to DSpark only; plain DFlash reads the mask rows,
as the port does). Next: dump one drafter pass's per-layer hidden states and row logits from llama.cpp
(`GGML_SCHED` eval callback on the draft context) and from the NPU port for the same taps, and find the first layer
that differs.

### 21:55 update: drafter bug found and fixed

Root cause: `Drafter::draft` looked up its input embeddings under `target_.manifest().embed_tensor`, the kernel
manifest's HF name `model.embed_tokens.weight`. `GgufFile::embed_row` un-rotates PrismML's PQ2_0 table only when the
name is `token_embd.weight`, so the drafter got the raw rotated rows (cos 1.0 with the stored row, ~0 with the
un-rotated one). The core uses `weights()` (the GGUF manifest) and was unaffected. Fix: read `weights().embed_tensor`.

Found by dumping one drafter pass (taps, input rows, per-layer rows, row argmax) and replaying it in an fp64 numpy
reference built from llama.cpp's DFlash 2 graph: every layer matched (rel error 1.6e-4 to 2.3e-3) and the head argmax
matched exactly, so the weights, packing, conv, q/k norm, rope, attention and head were all right; only the input
rows were wrong.

`--spec-dflash2 64`, serial-step checking (no verify image yet), SPEC IDENTICAL on both:

| prompt | before | after |
|---|---|---|
| code | 1.24 tokens a cycle | 4.20 |
| chat | 1.26 | 2.52 |

llama.cpp CPU oracle on its own code prompt: 2.88 (n-max 3, so not directly comparable to the port's 7-token drafts).
Speed is still below plain decode only because drafts are checked by serial steps; the next item is the verify image.
### 20:10 update

The mismatch was `pack_norm` copying a GGUF norm's raw bytes, which skipped the hidden-sign fold (the layer-0
dump showed the norm output as the absolute value of llama.cpp's). Fixed in `87a1736`. Now, CLI greedy on the NPU,
`--max-ctx 4096`, against PrismML llama.cpp CPU (`--device none`, same GGUF):
- Bonsai 2, "The capital of France is": 32/32 tokens equal (" Paris.\nThe capital of Germany is Berlin. ...").
- Bonsai 2, "Write a Python function that returns the nth Fibonacci number.": 32/32 equal (`<think>` ...).
- Bonsai 2.5, "The capital of France is": " Paris." then `<|im_end|>`, as llama.cpp (which stops there).
- Decode 4.6-6.8 tok/s (148-216 ms a step) on a busy machine; llama.cpp CPU here: 3.35 tok/s decode.

### Phlegm (open, 20:30)

- chat_template.jinja written beside both models from the GGUF's tokenizer.chat_template.
- Bridge built with Phlegm's own benchmarks/reference/build.py --reference-root ~/code/open-kernels-bonsai (/usr/bin/c++; the conda compiler fails to link libuuid) at ~/models/Ternary-Bonsai-2-27B-NPU2/bridge2.
- phlegm run refuses it ("engine_tree_sha256 differs from this Phlegm build"): Phlegm itself must be rebuilt against this engine tree, from the worktree ~/code/phlegm-bonsai (detached at phlegm HEAD, open-kernels symlinked to this worktree) with its own CARGO_TARGET_DIR and the phlegm-cli/npu feature. Not done: the shared build slot was held past 20:45.

### 20:55 update: Phlegm

Phlegm built from `~/code/phlegm-bonsai` (its `open-kernels` is this tree), sequential prefill, context 4096:
- `phlegm run`: Bonsai 2 and Bonsai 2.5 both answer "The capital of France is Paris."
- `phlegm serve` on Bonsai 2.5: reasoning split into `reasoning_content` (17 x 23 = 391), a `get_weather {"city":"Paris"}`
  tool call and a correct answer from the tool result. Captures: `~/models/Ternary-Bonsai-2-27B-NPU2/serve-2.5/`.
- Open: t2 block prefill, the verify image (needed by lookup, MTP and DFlash 2), the DFlash 2 acceptance bug
  (about 1.25 tokens a cycle, see the bonsai-dflash2 branch), benches, long context.

### 2026-12-06 22:15 update: the verify image (OPEN-DECODE-SPECULATIVE-VERIFY)

- Set: `~/models/Ternary-Bonsai-2-27B-NPU2/kernels-verify` (lx/ax/lm plus the width-4 vlx/vax/vlm image; program
  memory 16320 of 16384 B on the verify cores). The narrow widths (vlx2/3 ...) are in the manifest but not built.
- `vux.py`: attn.h now carries the per-core q rewrite itself (`ATTN_QLOCAL`), so vux sets it instead of patching text.
- Engine: the manifest's top-level `verify` block becomes each layer type's verify pass on the existing
  `step_verify` / `verify_commit` path. Linear state is a ring at `slot_bytes` stride (the stream reads slot 0 and
  writes 1..4, so `stateslot` needs no patching), `attnposv` patches one attention window per position, and the
  layer's own `act` is widened to four positions. `OFLM_OPEN_VERIFY=1` turns it on.
- Gate, chat prompt, 4 cycles keeping 4, 3, 2, 1 rows: every verify row and the step after each commit bit-identical
  to serial decode (`--verify-check 4`, VERIFY CHECK PASS). One pass of 4 positions: 246 ms (plain step ~149 ms).
- 128 greedy tokens, busy machine, NPU slot held, output identical to plain greedy in every run:

| prompt | plain | DFlash 2 + verify | prompt lookup + verify |
|---|---|---|---|
| code | 149.6 ms/token | 86.1 (1.74x), 3.39 tokens a cycle | 161.6 (0.92x), 1.20 a cycle |
| chat | 149.5 | 121.3 (1.23x), 2.39 a cycle | 186.1 (0.80x), 1.01 a cycle |

  DFlash 2 cycle: draft 41 ms + verify 250 ms. Lookup (`--spec-lookup-verify`, n-gram 4..1, a plain step when it drafts
  nothing) loses on these short prompts: its drafts are mostly rejected, and a wrong pass costs 1.6 steps.
- Open: Phlegm. Its `speculative` setting knows off/auto/lookup/mtp only, and the open-kernels bridge does not call
  `step_verify`; DFlash 2 there needs a drafter mode, the drafter GGUF and kernels in the model dir, and the bridge's
  verify/commit calls. The narrow verify widths (for short lookup drafts) and pipelining the verify walk (each
  layer is waited on now) are the next speed items.

### 22:40 update: Bonsai 2.5 with the verify image and the Bonsai 2 drafter

Bonsai 2.5's PQ2_0 GGUF on the Bonsai 2 `kernels-verify` set (same sign vectors), the ternary DFlash 2 drafter
trained on Bonsai 2, 128 greedy tokens, `OFLM_OPEN_VERIFY=1`, busy machine:
- code: plain 150.3 ms/token, DFlash 2 + verify 78.2 (1.92x), 3.74 tokens a cycle, SPEC IDENTICAL.
- chat: plain 150.3, DFlash 2 + verify 124.9 (1.20x), 2.32 tokens a cycle, SPEC IDENTICAL.
The drafter transfers to 2.5 without retraining. Its MTP head is not tried yet.

### 23:00 update: DFlash 2 in Phlegm

Phlegm branch `bonsai-dflash2-phlegm` (8a499ad, open-kernels at 4529010) adds `--speculative dflash2`; `auto` picks
it when the bridge reports a drafter. Model-dir convention: `dflash2/drafter.gguf` and `dflash2/kernels/` (symlinks to
the ternary drafter GGUF and `~/models/dflash2-kernels`), with `--kernels .../kernels-verify`. The bridge keeps the
tokens the engine has run as the drafter's context, pads short drafts to the 4-row pass, commits with
`verify_commit`, and runs a one-row request as a plain step. No engine change.
- Gates, greedy, 128 tokens, busy machine: `phlegm run` output identical off vs dflash2 on a code and a chat prompt,
  Bonsai 2 and 2.5; one streamed `phlegm serve` request (200 tokens) on Bonsai 2 with dflash2.
- Decode, from wall(128 tokens) - wall(1 token): code 147 -> 86 ms/token (1.71x) on Bonsai 2, 149 -> 87 (1.71x) on
  2.5, 3.1-3.3 tokens a cycle; chat 153 -> 132 (1.16x) on 2, 151 -> 130 on 2.5, ~2.0 tokens a cycle (the chat answers
  end at 97 and 84 tokens).
- The drafter's load prints a flood of `[XRT] WARNING: Reverting to host copy of buffers` lines (harmless, noisy).
- Open: Phlegm's model registry entry and default (`speculative: auto` once the drafter ships in the model dir),
  serve-side speculation stats, the block prefill route (taps are recorded on the sequential route only, untested).

### 23:40 update: the t2 block prefill route

Commit 94ad0ca. The export keeps `gemm_route` for the PrismML GGUF (`QWEN35_PRISM_BLOCK=0` drops it): five t2 GEMM
streams (`GQP_WFMT=t2`, `GQP_KT=128`, `GQP_YT=1`, `GQP_XBFP=1`, `GQP_IDQ=1`) and the `ag_*` attention products, kernel
set `~/models/Ternary-Bonsai-2-27B-NPU2/kernels-block` (it carries the verify images too; Bonsai 2.5 uses it as is).
Engine: #161's `hadamard_tile_x(_bfp)` / `split_rows` in `block_host`, `gemm_run` rotates x with `GgufFile`'s block and
attention-output signs, the GEMM weights are `pack` buffers of `q35_t2` ops (a second copy of the projections, about
7 GB), and the route runs block-major (the staged phases do not know the rotated, token-major GEMM).
- Gate, greedy 24 tokens after the prompt, CLI: block == step prefill token for token at 300 and 2,100 tokens.
  2,100 tokens prefill in 16.9 s against 314 s (18.5x). 8,000 tokens: 67.9 s (118 tok/s; past 4,096 the attention
  runs on the host, 22.9 s of it).
- `phlegm run` (auto route, kernels-block): identical text off vs dflash2; DFlash 2 after block prefill accepts 46 of
  47 drafts on the code prompt (taps are recorded on the block route).
- `phlegm bench --development` (Phlegm `bonsai-dflash2-phlegm` 8a499ad + this engine, Strix Halo, Linux, busy
  machine, speculative off, 64 output tokens, one run): Bonsai 2 prefill 133 / 140 / 137 / 129 tok/s and decode
  6.53 / 6.36 / 5.99 / 5.46 tok/s at 512 / 1,024 / 2,048 / 4,096.
  Bonsai 2.5: prefill 118 / 139 / 136 / 131 tok/s, decode 6.39 / 6.36 / 6.02 / 5.39 tok/s. Results:
  `~/models/Ternary-Bonsai-{2,2.5}-27B-NPU2/bench-*.json` (not checked in).
- Long context: Bonsai 2.5, `phlegm serve` on the block route, `context_recall.py` (qwen-dense's probe, seed 1):
  all three keys exact from 32,736 prompt tokens in 413 s (`~/models/Ternary-Bonsai-2.5-27B-NPU2/needle-2.5-32768.json`).
  131k not run: the kernel set's context is 32,768, and past 4,096 the block attention runs on the host.
- Stage-major for the t2 route (next commit): `gemm_phase` tiles x rotated and hands token rows to the staged
  stages. Same 24 greedy tokens at 300 / 2,100 / 8,000; prefill 2,100 tokens 12.1 s (174 tok/s, 1.40x the
  block-major 16.9 s), 8,000 tokens 49.3 s (162 tok/s, against 67.9 s).
- `phlegm bench --development` again after stage-major (Phlegm rebuilt on fea0e06), `--prefill-route auto`
  (layer-major, the route `phlegm run` / `serve` pick), speculative off, 64 output tokens, one run, busy machine:
  Bonsai 2 prefill 179 / 189 / 191 / 182 tok/s, decode 6.54 / 6.34 / 5.98 / 5.45 tok/s at 512 / 1,024 / 2,048 / 4,096;
  Bonsai 2.5 178 / 190 / 188 / 178 and 6.54 / 6.34 / 6.03 / 5.46. (The first bench above used `--prefill-route
  block`, the per-256-token `step_gemm_block` route.) Results: `~/models/Ternary-Bonsai-{2,2.5}-27B-NPU2/bench-*-layer-major.json`.
- DFlash 2 on the block route, `phlegm run`, 128 greedy tokens, decode from wall(128) - wall(1): code 150 -> 90
  ms/token (1.67x) on Bonsai 2 and 150 -> 87 (1.72x) on 2.5, 3.1-3.3 tokens a cycle; chat 114 -> 99 and 109 -> 99
  (the answers end at 93-97 tokens, so these understate the per-token cost of both).
- Left: in-place strided reads (OFLM's #201 numbers say about 14% more), the
  attention products past 4,096, the duplicate weight copy.

### 2026-12-07 update: attention past 4,096 on the NPU, context to 262,144, decode profile

Branch `bonsai-long-ctx`. Kernel set `~/models/Ternary-Bonsai-2-27B-NPU2/kernels-long` (Bonsai 2.5 uses it as is):
the `kernels-block` recipe plus `QWEN35_GGUF_FLASH=1 QWEN35_GGUF_FLASH_MAX_CTX=262144`, `--max-ctx 262144`.
`gguf_flash_view` now accepts a PrismML t2 spec (q, k and v leave the GEMM un-rotated, so `attn_fa256` reads the
cache as for any Qwen3.5), so the full-attention `gemm_block` carries `attn_fa` (27 streams, 256 .. 4,096 every
256, then 8K .. 262,144; AF_HEADS 24, AF_KV_HEADS 4; fullest core 11,696 of 16,384 B). No engine change: the
t2 route's layer-major / stage-major stages already pick `attn_fa256` when a tier fits.

- Before: past 4,096 rows the block attention ran `attention_npu`'s chunked loop (the products on the NPU,
  the softmax, rescale and merge on the host): 5.8 s of host attention in an 8,000-token prefill.
- Gate, CLI, 24 greedy tokens after a block prefill: identical to the `kernels-block` run at 2,100 and 8,000 tokens.
- Host stages now (CLI, busy machine): 8,000 tokens 52.9 s, attention host part 0.86 s (Q packing and the output
  gate); 32,000 tokens 197.5 s (162 tok/s), attention host part 2.3 s. The rest of the host time is the DeltaNet
  recurrence (conv 17.4 s and delta rule 14.1 s at 32K), as on every Qwen3.5 set; it is not attention.
- `phlegm bench --development` (Phlegm `bonsai-dflash2-phlegm` 3e711bb, which carries qwen35's 262,144 bridge cap,
  open-kernels this branch, `--prefill-route auto`, speculative off, 64 output tokens, one run, busy machine):
  Bonsai 2 prefill 185 / 198 / 205 / 204 tok/s, decode 6.55 / 6.35 / 5.99 / 5.46 tok/s at 512 / 1,024 / 2,048 /
  4,096 (was 179 / 189 / 191 / 182: `attn_fa256` also replaces the products below 4,096). Bonsai 2.5: 185 / 156 /
  140 / 199 and 6.55 / 6.21 / 5.78 / 5.46 (the 1K / 2K runs were noisy). Results:
  `~/models/Ternary-Bonsai-{2,2.5}-27B-NPU2/bench-*-fa256.json`. Phlegm bench measures 512 .. 4,096 only; the CLI
  points above are the longer ones.
- Recall, Bonsai 2.5, `phlegm serve --timeout 5400`, `context_recall.py` (three keys at 10 / 50 / 90 %):
  32,736 prompt tokens exact in 205 s (413 s on `kernels-block`); 130,528 exact in 1,387 s; 261,600 (the model's
  262,144 context, `--max-ctx 262144`) exact in 4,322 s. Results: `~/models/Ternary-Bonsai-2.5-27B-NPU2/needle-2.5-*.json`.

**Decode against the floor** (CLI `--bench-decode 4 --bench-step 10`, submit-ahead median, busy machine):

| position | step | dispatches | streamed | floor at 52 GB/s | ratio |
|---|---|---|---|---|---|
| 2 | 148.1 ms | 152.4 ms (48 lx 2.33 ms, 16 ax 1.98 ms, head 6.04 ms) | 6,905 MB | 133 ms | 1.11x |
| 32,000 | 420.2 ms | 426.7 ms (ax 19.0 ms a call) | 8,904 MB | 171 ms | 2.45x |

The `lx` calls stream at 44 GB/s and the head at 52 GB/s, so short-context decode sits at the stream rate.
At depth the 16 `ax` calls are the gap: 220 MB a call (125 MB of window) at 11.3 GB/s. qwen35-decode-floor
(809d854, f04f260) closed the same gap on the 4B / 9B with per-core windows on 8 attention cores and the G5
scorer, but its 8-core image asserts 16 query heads (two a core); Bonsai has 24 (six a kv head), and that
branch found the 4-core sliced window alone compute-bound. Porting it to 24 heads (three a core on 8 cores) is
the open decode item; no cheap win was left on the short-context step.

### 2026-12-07 update: the decode `ax` window in two slices (kernel set `kernels-long2`)

Branch `bonsai-ax-kvslice` (cut from `bonsai-long-ctx` c46c383, with qwen35-decode-floor's three commits
cherry-picked for the shared `attn.h` `ATTN_KVS` code). Kernel set `~/models/Ternary-Bonsai-2-27B-NPU2/kernels-long2`:
`kernels-long`'s recipe; the window split is now on by default for the 27B shape (`DUX_KVSLICE=0` turns it off).

Why it was slow: the merged image (`dux.py`) broadcast the whole window, 4 kv heads a row, to all 6 attention
cores on one shim channel. One stream tops out near 7 GB/s, so the 131 MB window at 32K cost about 19 ms a call.
More cores or another head layout would not help without more channels: the walk was bound by the stream, not
by compute.

The change (OPEN-ATTN-KVSLICE on the merged image):
- Two window streams, kv heads 0-1 to cores 0-2 and kv heads 2-3 to cores 3-5 (`ATTN_KVS=2`,
  `ATTN_KVB_ALIGN=1`, `ATTN_KVS_BLOCK_ONLY=1`). The kernels are qwen35-decode-floor's `attn_stepw` /
  `attn_tailw` / `attn_step_new`; no new attention code. Each element is 4 rows of one slice's K and V (8 KB).
- Channels: column 6's spare MM2S, plus column 4's. Column 4 was freed by sending post's `pin` elements down
  glue's `side` stream: both cores read the one stream and skip the other's elements, in the linear layer only.
- L1: the two 8 KB `kw` buffers fit after the `ain` fifo went to depth 2, `og` / `aout` to depth 1 and the
  attention cores' stack to 0x1400. Fullest core program memory is 15,968 of 16,384 B. The engine needed no
  change: its `attnpos` table already takes several kvslice window fills (Granite / Qwen3.5 4B / 9B).
- The verify image (`vux.py`) keeps the broadcast window (`vax` `rb_win` 4). DFlash 2 output is unchanged (below).
  Its own window split is open.

Gates (CLI `--gemm-block`, 24 greedy tokens after a block prefill): identical to `kernels-long` after 2,100, 8,000
and 32,000-token prompts. CLI decode in those runs: 32K 421 -> 291 ms/token, 8K 253 -> 183.

**Decode against the floor** (CLI `--bench-decode 4 --bench-step 10`, submit-ahead median; both sets in one
session, busy machine; floor = bytes streamed at 52 GB/s):

| position | `kernels-long` | `kernels-long2` | ax a call (long -> long2) | streamed | floor | ratio (long -> long2) |
|---|---|---|---|---|---|---|
| 2 | 148.2 ms | 148.6 ms | 2.01 -> 2.03 ms | 6,905 MB | 133 ms | 1.11x -> 1.12x |
| 8,001 | 214.9 ms | 182.7 ms | 6.18 -> 4.14 ms | 7,404 MB | 142 ms | 1.51x -> 1.29x |
| 32,001 | 420.5 ms | 290.7 ms | 18.96 -> 10.85 ms | 8,904 MB | 171 ms | 2.46x -> 1.70x |

At 32K `ax` now streams 220 MB in 10.85 ms: each window stream carries 66 MB at about 6 GB/s, so it is
still bound by the stream. The next step is four streams, one per kv head. That needs two more shim fills.
`hpi` on column 7 is one (it costs `DUX_HPREP`'s FFN gain), and folding `gact` into `side` is the other
(their fills interleave with the `gout` drains). It also needs a layout whose cores each serve one kv head:
8 cores x 3 heads, or 4 x 6, which qwen35-decode-floor found bound by compute. Estimated gain: about 5.5 ms a
call, so about 205 ms at 32K (1.2x the floor).

**2026-12-07 correction (branch `bonsai-deltanet-npu`): the two-stream walk is bound by compute, not by the
streams.** An `ATTN_NULL=1` export of the same recipe (the attention kernels take the window elements and
skip the arithmetic) gives `ax` 3.14 ms at 8,001 and 6.66 ms at 32,001, against 4.13 / 10.84 ms with the
arithmetic (`--bench-decode 4 --bench-step 10`, same CLI, same session). Per window row (4 kv heads, 4 KB):

| | time a row past position 2 | GB/s over both streams |
|---|---|---|
| null walk (stream only) | 0.145 us | 28 (14 a stream) |
| real walk | 0.276 us | 15 |

So the stream alone could sustain twice what the walk does today. Each attention core does 4 query heads
(24 heads on 6 cores), about 2,048 multiply-adds a row, and that compute sets the pace. Four streams with
the same six cores would not change it. The earlier "6 GB/s a stream" estimate divided the whole call by
the bytes and missed that the compute, not the stream, was the limit. The 205 ms estimate does not hold;
neither channel trade was built.

What would pay: less compute per core. 8 cores x 3 heads cuts it by a quarter (needs cores (0, 3) and
(1, 3) back from the norm helper and post, a 7-way og join, and 2 more window streams). 12 cores x 2 heads,
or splitting the window rows between two cores per head with a softmax merge, halve it. At 32K a halved walk
is about max(6.7, 5.4) = ~7 ms a call: ~60 ms a token (291 -> ~230 ms, 1.35x the floor). Each is a new
layout of `dux.py`'s attention cores at 15,968 of 16,384 B program memory, so multi-day; not started.
Evidence: `/tmp/claude-1000/s/632198032703/scratchpad/lc/bdec-null{8000,32000}.log`,
`bdec-kv{8000,32000}.log`; probe export script `scratchpad/dn/exp_null.sh`.

Phlegm (`~/code/phlegm-bonsai` release build, its bridge unchanged):
- Recall, Bonsai 2.5, `phlegm serve --timeout 5400 --prefill-route auto`, `context_recall.py`, seed 1: 32,736
  prompt tokens, all three keys exact, 202 s (205 s on `kernels-long`; the prefill dominates).
  Result: `~/models/Ternary-Bonsai-2.5-27B-NPU2/needle-2.5-32768-kvslice.json`.
- DFlash 2 + verify, `phlegm run`, 128 greedy tokens, two prompts on Bonsai 2 and 2.5: output byte-identical to
  speculative off on all four. Wall time 30.1 -> 22.3 s (code) and 24.5 -> 22.2 s (chat) on Bonsai 2.
  Speculative-off output matches `kernels-long` (checked on Bonsai 2's chat prompt, same route). It differs from
  the 2026-12-06 `kernels-verify` / sequential-route run from the 17th token. `kernels-block` on the auto route
  differs the same way, so the cause is `attn_fa256`'s products, not the window split.

**DeltaNet prefill on the NPU: design recorded, not built.** Neither Qwen3.5's branches nor OFLM trunk has an
NPU route for the prefill recurrence; every Qwen3.5 set runs `host::deltanet_block` (`block_host.cpp`).
At 32K the "conv" phase (17.4 s) is mostly not the conv: phase 1 also computes alpha and beta per token, two
5,120 x 48 fp32 products. That is 7.5e11 multiply-adds over the 48 linear layers, against 6.3e10 for the
4-tap conv. Plan, in order of payoff per day:
1. alpha / beta as 96 more output rows of the block GEMM that already projects qkv and z. That is 0.6 % more
   GEMM rows, and it removes about 90 % of phase 1's arithmetic from the host. Their GGUF tensors are not
   ternary, so this needs a bf16 side GEMM in `gemm_block` or a t2-packed copy (checked bit-exactness first).
   About 1 day.
2. The 4-tap conv, SiLU and q/k L2 norm as a T-row version of the decode glue's `fconv` (`dn_glue`). About 1-2
   days, mostly the conv-state hand-off between blocks.
3. The delta rule (14.1 s) in chunked form (WY / UT transform, chunk 64): per chunk, a 64x64 triangular solve
   and four 128-wide GEMMs per head. That is new kernels and a multi-day port; the per-token form cannot use
   the NPU's matrix units.
Not started here: the time box went to the decode window, which the bar names first.

### 2026-12-07: alpha / beta in the qkv | z GEMM (OPEN-GEMM-T2-AB, kernel set `kernels-long3`)

Branch `bonsai-deltanet-npu` (cut from `bonsai-divergence-check`). Item 1 above, built as a t2-packed copy.
The GGUF's alpha / beta are bf16, so they are not ternary. They go in as 8 ternary planes each: each plane is
codes in {-1, 0, 1} with a bf16 scale per 128 columns (the t2 chunk's own scale), and the planes sum to the
projection. The packer (`pools.cpp` op `q35_t2ab`) reads the two tensors through `q35_t`'s maps (value-head
order, hidden signs), applies the same H / sqrt(1024) the GEMM applies to x, then peels planes greedily:
codes from scale = max / 1.5, then the least-squares scale for those codes. That gives 768 more rows on the
qkv | z GEMM (16,384 -> 17,152, still one stream on the `gemm` context), laid out [plane][48 alpha | 48 beta].
`deltanet_block` sums the planes (`DeltaGeom::ab`) instead of computing its own Wa / Wb products. The recipe
(`qwen35.py _t2_ab_rows`) does this for every t2 Hadamard spec with linear layers; `QWEN35_T2_AB=0` at export
turns it off. The manifest names it as `gemm_block.ab_planes` / `ab_lanes`.

Accuracy, before building (numpy, layers 0 / 1 / 2 / 30, random x): weight error relative 3.6e-3 at 8 planes
(5.7e-2 at 4, 1.4e-2 at 6). For comparison, the bfp16 rounding of x that the GEMM already applies to qkv
costs 6.6e-3 on these dot products, and the bf16 rounding of the weights themselves costs about 2e-3. Fewer
planes were not tried on the model.

Gates (CLI `--gemm-block`, 24 greedy tokens): identical to `kernels-long2` after 2,100, 8,000 and 32,000-token
prompts. `block_host_test` has a new check: given planes that sum to xn . Wa / Wb, the og matches the fixture
and Wa / Wb are never read. The 39 `grouped` failures in that test are there on the base commit too.

Prefill (same CLI and machine, one run each; host stages from the CLI's breakdown):

| prompt | `kernels-long2` | `kernels-long3` | DeltaNet phase 1 ("dn conv") | delta rule | GEMM |
|---|---|---|---|---|---|
| 8,000 | 42.8 s | 39.7 s | 4.37 -> 1.85 s | 3.43 -> 3.06 s | 25.9 s |
| 32,000 | 201.5 s | 187.9 s | 17.0 -> 7.3 s | 14.2 -> 12.3 s | 133.8 -> 134.5 s |

The extra rows cost nothing measurable on the GEMM (within run-to-run noise). What phase 1 still does on the
host: the 4-tap conv, SiLU and the q / k L2 norm (7.3 s at 32K; item 2). Other host stages at 32K: the
FFN tail and activation ("shared" 9.7 s), x tiling for the GEMM 8.1 s, sync 6.0 s, y split 3.0 s, residual
tail 2.4 s, full-attention host part 2.1 s, norms 1.3 s.

Merge points for the other Qwen3.5 sets (`qwen35-combined` and the q4_1 4B / 9B): the engine side is shared
and off unless the manifest has `ab_planes`, so their behaviour is unchanged. Their block GEMM reads the q4_1
band law, not t2, so their alpha / beta would need a q4_1 plane form (a 16-level code a plane, about 2 planes
for bf16 accuracy). Not built.

Phlegm checks on `kernels-long3` (`~/code/phlegm-bonsai`, its `open-kernels` link pointed at this worktree,
release build):
- DFlash 2 + verify against speculation off, `phlegm run`, 128 greedy tokens, code and chat prompts, Bonsai 2
  and 2.5: identical on all four. The code prompt's output is also identical to `kernels-long2`.
- The chat prompt's text differs from `kernels-long2` on both models, at a near-tie each time. Bonsai 2 now
  writes "the Earth's atmosphere", which is the PrismML llama.cpp reference text (its 0.011-nat tie, above).
  On Bonsai 2.5 the split is after "...gas molecules", where llama.cpp on the CPU (`--device none`, top-5
  logprobs) has "." -1.092 against " and" -1.098, a 0.006-nat gap. Evidence: `scratchpad/dn/k3_*`,
  `scratchpad/dn/div25/chat.json`.
- 32K recall on Bonsai 2.5 via `phlegm serve --timeout 5400 --prefill-route auto`, `context_recall.py` seed 1:
  32,736 prompt tokens, all three keys exact, 196 s (202 s on `kernels-long2`).
  Result: `~/models/Ternary-Bonsai-2.5-27B-NPU2/needle-2.5-32768-long3.json`.
- Decode is unchanged by this step (prefill only). The gate runs' CLI decode: 156 / 183 / 291 ms a token
  after 2,100 / 8,000 / 32,000 tokens, the same as `kernels-long2`; the floor table above still holds.

### B3 design: the delta rule on the NPU in chunked form (not built)

The reference is `open_kernels/model/chunked_delta.py` (numpy, against the per-token recurrence that
`deltanet_block` runs). Per chunk of n tokens, with G the in-chunk cumulative log decay and
D[i, j] = exp(G_i - G_j) for i >= j:

    T = (I + tril(beta k k^T * D, -1))^-1 diag(beta)      64 x 64, forward substitution
    W = T (k e^G);  U = T v - W S                          U is the corrected values
    o = (q e^G) S + tril(q k^T * D) U
    S = e^(G_n) S + (k e^(G_n - G))^T U

Only the three products with S chain from one chunk to the next. Everything else (k k^T, q k^T, the solve,
W, T v) depends only on the chunk, so it can be computed ahead. Measured accuracy at 4,096 tokens, chunk 64:
fp32 matches the recurrence to 3e-7. With bf16 operands and fp32 sums (what the NPU's matrix unit does), the
error is 4.4e-3 on o and 7.0e-3 on S, and it does not grow from 1,024 to 4,096 tokens. Keeping the S
products in fp32 changes little (S 7.4e-3 -> 3.1e-3). So the error comes from the chunk-local products and is
about the size of the bf16 activations the GEMMs already use. It still has to pass the token gates.

Work at 32K, all 48 linear layers: about 1.7e11 multiply-adds (7 small GEMMs per chunk and head). The host's
per-token form takes 12.3 s.

Proposed layout. S per head is 128 x 128 fp32, 64 KB, which is one core's whole L1. So:
- Split S by value columns. Each slice core holds S_j, 128 x 32 fp32 (16 KB). It runs U_j, o_j and the S_j
  update for its columns.
- A prep core per head computes the chunk-local terms and sends them to its four slice cores: W, q e^G and
  k e^(G_n - G) (each n x 128 bf16), tril(q k^T D) and T. At chunk 64 these three inputs are 48 KB, too much
  beside S_j, so use chunk 32: 24 KB of inputs, 16 KB of S_j, 4 KB of U_j and 4 KB of the masked products.
  That leaves no room for double buffering at 4 slices a head. Eight slices a head (S_j 8 KB) leave room.
- 48 heads x (4 or 8) slices is more than 32 cores, so S cannot stay resident. Each dispatch takes one
  T = 256 block of every head: S_j in, eight chunks of 32, S_j out. S traffic is 2 x 3 MB a block, about
  0.8 GB at 32K, which is ~15 ms at the DDR rate.
- The engine's staged linear layer would change order. Today DeltaNet runs per block inside the qkv | z GEMM
  phase. It would become: GEMM for every block of the window, host conv (or item 2's kernel), one
  delta-rule dispatch per block on its own context, then the out GEMM. That is two more context switches a
  window.
Real-model gate (probe, not a route): `OPEN_DN_CHUNK_PROBE=32` makes `deltanet_block` run this chunked form
with every product's operands rounded to bf16 (fp64 sums, slow on purpose; `OPEN_DN_CHUNK_PROBE_FP64=1`
drops the rounding, and then `block_host_test` matches the fixture to 0). On `kernels-long3`, 24 greedy tokens
after 2,100, 8,000 and 32,000-token prompts are identical to the per-token form. So bf16 operands are
accurate enough for the NPU port; that open question is closed. Logs: `scratchpad/dn/g-ch_{2100,8000,32000}.log`.

Open questions before building: the
64 x 64 or 32 x 32 triangular solve on a core (scalar substitution, about 5k multiply-adds a chunk at 32);
and the shim budget for the prep-to-slice traffic. The estimate is several days for kernel, design, engine and
gates.

### 2026-12-07: chat-prompt divergence on the long-context kernels is a near-tie, not a bug

With speculation off, `phlegm run` on Bonsai 2 with "Explain in three sentences why the sky is blue." gives
"...particles in the atmosphere. ..." on `kernels-long` and `kernels-long2`, but "...particles in the Earth's
atmosphere. ..." on `kernels-verify` (sequential prefill) and `kernels-block` (block prefill). So the change came
with the fa256 attention set (c46c383), not with the t2 block route or the two-stream window split.

Reference: PrismML llama.cpp on CPU (`--device none`, `-fa on`, same chat template with thinking off), greedy,
top-5 logprobs. It produces the `kernels-verify` text. At the diverging position (after "particles in the") its
top two are " Earth" -0.693 and " atmosphere" -0.704: a 0.011-nat gap, effectively a tie. A route whose
attention arithmetic differs slightly (fa256 vs the older attention kernel) can flip it. Every other position in
the first 30 tokens has a gap of at least 0.35 nats, and all routes agree there.

Verdict: numerical drift at a near-tie; no fix needed. The parity gates that matter still hold: DFlash 2 equals
speculation off on every kernel set, and block equals sequential prefill at 300/2,100/8,000 tokens.
Evidence: `/tmp/claude-1000/s/632198032703/scratchpad/div/chat.json`, `pd2/k1_2_p2_*.txt`, `pd2/k2_2_p2_off.txt`,
`pd2/out_2_p2_off.txt`.

### 2026-12-07: 12 attention cores of 2 heads in the decode image (kernel set `kernels-dec12`)

Branch `bonsai-decode-12core`, cut `--no-track` from `bonsai-deltanet-npu` at 227a3f5. The change is
decode-image-only (`dux.py`, recipe knobs, `vux.py` pinned to its old split); no engine change, so the
manifest and `engine-changes.json` are untouched. Merge point: rebase onto `bonsai-deltanet-npu` (only
`dux.py` / `vux.py` / `recipes/attnknobs.py` / `recipes/qwen35.py` / `recipes/qwen36moe.py` change here).

What changed in `dux.py` (part 1, the full-attention layer):
- `recipes/attnknobs.dux_acores`: 24 query heads over 12 cores (`NHL` 2) instead of 6 x 4. The new cores sit
  on row 5 (`(2..7, 5)`), which was empty. `DUX_ACORES=6` at export gives the old split back.
- og: with 2 heads a core is half an og element, which would not match `aout`'s 2 KB element. All 12 cores
  now drain through two memtile joins: cores 0-5 in `Tile(3, 1)` to `ogj` on shim column 3, cores 6-11 in
  `Tile(5, 1)` to `ogj1` on column 6 (column 6's spare drain). `aout` carries only the new cache row. Drains
  go from 14 to 15 of 16; fills stay at 16 of 16.
- Each kv-slice window stream (columns 4 and 6) now feeds 6 cores instead of 3. Each core reads 1 gate element.
- Scorer: the joint-tree G5 block scorer (`ATTN_G5`, `ATTN_G5_JT`, `ATTN_KVH_MUL`, `ATTN_EXP32`) with bf16 q and
  p (`ATTN_HI_ONLY=1`, `ATTN_EXPA=3`), as on Gemma 4 E's global layers. `DUX_G5=0` / `DUX_HI=0` drop them.
  `ATTN_TREE` is now set only at 4 heads a core.
- Every stream rebuilt (parts 0, 1 and 2 are one image); each build passes the linker's program-memory and L1
  checks. The verify image `vux.py` keeps 6 x 4 (see below).

Steps, `ax` a call at 32,001 (`--bench-decode 4 --bench-step 10`, same CLI):

| attention | `ax` a call | step (submit-ahead median) |
|---|---|---|
| 6 x 4, tree scorer (`kernels-long3`) | 10.84 ms | 290.7 ms |
| 12 x 2, plain block scorer | 11.87 ms | 307.2 ms |
| 12 x 2, G5 joint tree, f32 q / p | 8.06 ms | 246.5 ms |
| 12 x 2, G5 joint tree, bf16 q / p (`kernels-dec12`) | 6.80 ms | 226.7 ms |
| 12 x 2, `ATTN_NULL=1` (streams only) | 6.67 ms | 224.0 ms |

The plain block scorer gets slower on 12 cores: its exponential covers 8 lanes a row at 2 heads as at 4 (attn.h
`kNL`), so halving the heads does not halve its work. The joint tree does. With bf16 q / p the walk is within
2 % of the null build, so it is bound by its two window streams again (~10 GB/s each) and more cores would not help.

**Decode against the floor** (`kernels-long3` and `kernels-dec12` interleaved in one session, busy machine;
floor = bytes streamed at 52 GB/s):

| position | `kernels-long3` | `kernels-dec12` | `ax` a call | streamed | floor | ratio (long3 -> dec12) |
|---|---|---|---|---|---|---|
| 2 | 148.6 ms | 148.2 ms | 2.03 -> 1.99 ms | 6,905 MB | 133 ms | 1.12x -> 1.11x |
| 8,001 | 182.7 ms | 166.8 ms | 4.13 -> 3.13 ms | 7,404 MB | 142 ms | 1.29x -> 1.17x |
| 32,001 | 290.7 ms | 226.6 ms | 10.81 -> 6.80 ms | 8,904 MB | 171 ms | 1.70x -> 1.33x |

Target was 1.3x at 32K; this is 1.33x. What is left at 32K: 16 `ax` calls of 6.8 ms against ~4.2 ms at 52 GB/s
(~42 ms a token), all in the window walk. Two ways down, neither built:
1. More window bandwidth. The fills are 16 of 16, so a third and fourth stream need two fills traded away
   (`hpi`, which costs `DUX_HPREP`'s FFN gain, and `gact` folded into `side`). The main cores' 8 weight fills
   are idle during the walk, but the main cores have no program memory for attention kernels.
2. Fewer window bytes: an 8-bit or bfp16 KV cache (the Gemma 4 E bfp16 cache port is the model). At bfp16 the
   window is ~56 % of its bf16 bytes, so the walk would be ~3.8 ms a call.

Gates (`kernels-dec12`; CLI `--gemm-block --max-tokens 24`, prompts `lc/p{2100,8000,32000}.ids`):
- 24 greedy tokens after 2,100 / 8,000 / 32,000 prompt tokens: identical to `kernels-long3` at all three.
- Decode logits against `kernels-long3` (24 positions each): cosine >= 0.999993 / 0.999997 / 0.999996, max
  |diff| 0.048 / 0.032 / 0.041, argmax equal at all 72 positions, top-5 sets equal.

The verify image (`vux.py`) needed a change too. It keeps 6 cores of 4 heads and its broadcast window (it walks one
window for all its query rows), but its scorer must do the same arithmetic as decode, or DFlash 2 stops matching
speculation off. With f32 verify against bf16 decode, `--verify-check 4` (chat prompt) found 14 of 18 rows different
(max |d| 0.035), and `phlegm run` with DFlash 2 picked " Earth's" at the documented near-tie (Bonsai 2, chat prompt)
while speculation off picked " atmosphere". So `vux.py` now takes `ATTN_HI_ONLY=1 ATTN_EXPA=3 ATTN_EXP32=1` whenever
decode does (12 cores, `DUX_G5` and `DUX_HI` not 0). Result: VERIFY CHECK PASS, all 18 rows and post-commit steps
bit-identical to `kernels-dec12` decode. The generated attention sources now carry a hash of the flags, so the object
cache cannot reuse an object built with other flags.

Phlegm (the `phlegm-bonsai` release binaries from 14:09 copied to `scratchpad/d12/bin`, sha256 4003f28c... and
c18f2296...; this branch changes no engine code, so no new Phlegm build was needed):
- DFlash 2 + verify, `phlegm run`, 128 greedy tokens, two prompts on Bonsai 2 and 2.5: output byte-identical to
  speculation off on all four. Wall times 30.7 -> 23.1 s (code) and 25.3 -> 23.0 s (chat) on Bonsai 2. The code
  prompt and Bonsai 2.5's chat prompt match `kernels-long3` byte for byte. Bonsai 2's chat prompt flips the near-tie
  above back to " atmosphere", as `kernels-long` and `kernels-long2` do.
- Recall, Bonsai 2.5, `phlegm serve --timeout 5400 --prefill-route auto --speculative off`, `context_recall.py`,
  seed 1: 32,224 prompt tokens, all three keys exact, 197.7 s. Result:
  `/tmp/claude-1000/s/632198032703/scratchpad/d12/needle12-2.5-32256.json`. (This run used the first `kernels-dec12`
  export, whose decode image is the same; only its unused verify image was older.)
- DFlash 2 at 32K is slower than plain decode. `phlegm serve` on Bonsai 2, a 32,119-token prompt (the recall log)
  asking for twelve log lines copied out, 128 greedy tokens, streamed: speculation off 29.1 s from the first token to
  the last (229 ms a token), DFlash 2 37.4 s (0.78x), the same text. The verify image still walks the window on one
  broadcast stream at 6 x 4 (about the old 19 ms a call), so each verify pass costs more than the tokens it accepts
  save. Bringing the two kv-slice streams and the 12 cores to `vux.py` is the follow-up. It needs the engine's
  per-position window patch (`attnposv`) to drive kv-slice fills, so it is an engine change too. Until then
  speculation at long context should be off. (Superseded 2026-12-07: the 12-core verify below needed no engine
patch change, and DFlash 2 stays on.) (The CLI's `--spec-dflash2` prefills one token at a time, ~65 min at
  32K, so the CLI cannot measure this.) Script: `scratchpad/d12/spec_long.{sh,py}`, results `sl-off.json` and
  `sl-dflash2.json`.

Evidence: `/tmp/claude-1000/s/632198032703/scratchpad/d12/` (`p1*.log` to `p5.log`, `bdec-t-*.log`, `bdec-null12-32000.log`,
`lg/` decode logits, `cmp.py`, `vcheck-*.log`, `v12_*.txt`, `export*.sh`).

## 12-core verify 2026-12-07 (branch `bonsai-verify-12c`, kernel set `kernels-dec12v`)

`kernels-dec12v` is the recommended Bonsai 2 / 2.5 kernel set: `kernels-dec12`'s decode image with the 12-core
verify image (`~/models/Ternary-Bonsai-2-27B-NPU2/kernels-dec12v`).

The verify image (`vux.py`) now uses decode's layout: 12 attention cores of 2 heads, with the window in whole
kv-slice blocks. Before this change it used 6 cores of 4 heads on one broadcast stream, which made DFlash 2 0.78x
plain decode at 32K. The verify rows stay bit-identical to decode.

Design notes:
- The verify image has one free shim fill (column 6), so the window cannot come in as decode's two slice streams.
  It comes in as whole rows on one stream, broadcast to all 12 cores (depth `RB + 2` = 6, 24 KB of L1), and each
  core reads only its own kv head. A memtile split cannot cut a row by slice: its parts must be contiguous, it takes
  no input dims, and a forward plus a split puts one fifo in two links, which IRON refuses.
- The per-query walk calls the same row kernel as decode (`attn_rowb_impl`): a whole-block call for the full blocks
  and a masked call for the tail, so each query row does decode's arithmetic in decode's order. Each core keeps
  only its own q heads (`ATTN_QLOCAL`). `attn.h` used to refuse `ATTN_QLOCAL` together with the G5 scorer; the G5
  calls now index q by local head, and only `ATTN_TREE8` (which still indexes q by global head) is refused.
- No engine patch change was needed. The engine fills the verify window once, padded to whole blocks
  (`attnposv`, `rb_win = 4`), and that padding matches decode's kv-slice padding.
- The output is gathered by two memtile joins (cores 0-5 at column 3, cores 6-11 at column 6).
- Attention stack 0x1c00. At 0x1400 the compute path overflowed its stack and hung (ERT state 8 on the first layer
  with work); the null-compute build passed, which pointed at the stack.
- `VUX_ACORES=6` builds the old 6 x 4 layout as a fallback (built, not run). `VUX_ACORES` and `VUX_ASTACK` are in the
  recipe's build key.
- Program memory: the fullest `vax` core has 64 B free. Any change to the attention kernels must check this first.
- `--verify-check` takes `--at-position`, so verify can be checked against decode deep in a window (the rows in
  between are zeros). This is the only engine change (`cli.cpp`, `engine-changes.json` entry
  `verify-check-at-position`).

Verify pass, Bonsai 2, `open_qwen36_cli --verify-check 4 --at-position P` (4 rows a pass; ms per pass):

| position | plain step (`kernels-dec12`) | verify, 6 x 4 (`kernels-dec12`) | verify, 12 x 2 (`kernels-dec12v`) |
|---|---|---|---|
| 2K | 152 | 284 | 273 |
| 8K | 167 | 403 | 355 |
| 32K | 227 | 882 | 677 |

VERIFY CHECK PASS at all three positions, and on the chat prompt all 18 rows are identical to decode. A null-compute
12-core build takes 407 ms at 32K, so verify is now limited by arithmetic: 4 query rows cost about 4x decode's
attention. A kernel that scores several query rows in one pass over each K/V block is the next step.

DFlash 2 against plain decode, `phlegm serve`, Bonsai 2, a copy task (twelve log lines copied out of a long prompt),
128 greedy tokens, `kernels-dec12v`; text identical between the two modes at every depth:

| prompt | off (ms a token) | DFlash 2 (ms a token) | speedup |
|---|---|---|---|
| 2K | 154.2 | 94.4 | 1.63x |
| 8K | 169.7 | 118.3 | 1.43x |
| 32K | 229.4 | 236.6 | 0.97x (was 0.78x) |

DFlash 2 stays on at every depth (user decision, 2026-12-07): at 32K it is about even with plain decode (0.97x),
and it wins clearly at 2K and 8K. A Phlegm cost guard that switched to plain decode where drafting measured slower
was tried and dropped. Per-request timing showed the 32K loss is mostly the drafter's cold start (about 400 ms a
token over the first ~13 tokens, while it takes in the prompt's tail). After that, drafting roughly breaks even. So
any guard that judges from the first cycles pays the cold start and then gives up the break-even part: 0.90-0.92x
at 32K against 0.97x unguarded. Short context kept its gain (1.65x at 2K, 1.39x at 8K) once the guard skipped the
first drafting cycle after plain steps. The uncommitted guard is in the `phlegm-bonsai-guard` worktree (branch
`bonsai-spec-guard`, `CostGuard` in `phlegm-core/src/speculative.rs`).

Gates (`kernels-dec12v`; Phlegm from the guard worktree with this branch's engine, first guard version. The guard
only chooses when to draft, so it changes speed, not output):
- DFlash 2 parity, `phlegm run`, 128 greedy tokens: output byte-identical to speculation off on 2 prompts x 2
  models (Bonsai 2 and 2.5). Wall times off -> DFlash 2: Bonsai 2 33.8 -> 25.9 s (code), 26.5 -> 25.3 s (chat);
  Bonsai 2.5 34.1 -> 25.8 s and 26.2 -> 26.1 s. Files `g_{2,2.5}_p{1,2}_{off,dflash2}.txt`.
- 32K recall, Bonsai 2.5, `phlegm serve --speculative auto`, `context_recall.py` seed 1: 32,224 prompt tokens,
  all three keys exact, 192.6 s (`needlev-2.5-32256.json`).

Next lever: verify is now limited by arithmetic (4 query rows cost about 4x decode's attention). A multi-query row
kernel that scores all verify rows in one pass over each K/V block would cut the 32K verify pass toward the
null-compute 407 ms. That would make DFlash 2 win at 32K too. The drafter's cold start at depth is the other cost.

Evidence: `/tmp/claude-1000/s/632198032703/scratchpad/v12/` (`vc-*.log` verify passes, `sd-*.json` and
`sd-serve-*.log` depth runs, `g_*.txt` parity, `needlev-*` recall, `phase1.log` to `phase3d.log`, `export*.sh`).
