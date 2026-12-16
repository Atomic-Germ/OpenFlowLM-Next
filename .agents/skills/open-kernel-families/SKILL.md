---
name: open-kernel-families
description: Reference for the open-kernel family recipes and designs (dense qwen2/qwen3/llama3/gemma3/hunyuan/granite/phi3/k2, qwen35, qwen36moe, lfm2), their specs and geometry traps. Use when a build in one family fails, when adding a size whose geometry is unusual, or when touching recipes/*.py or designs/dense|layer_x.
---

# Families, recipes, and designs

Read `open-kernel-pipeline` first. That is the path: geometry decides, a spec
names it, a recipe turns it into a manifest, and `oflm add` / `build-new-spec`
run the build and the gates. **This file is the reference for what is
different inside each family** — the durable traps, not a list of commands to
run by hand.

**Adding a family end to end?** Read `open-family-addition` first: recipe vs.
design, the two builders (HF config + GGUF header), the oflm-add / frontend
wiring, verification with `cmp_layers` against llama.cpp, and the
layer-scale fold (what the xres magnitude means). This file is the
per-family reference it builds on.

## The map

| family | recipe | designs | specs | shape |
|---|---|---|---|---|
| qwen2, qwen3, llama3, gemma3, hunyuan, granite, phi3, k2 | `recipes/dense.py` | `designs/dense/dx.py`, `dx_attn.py`, `ln`, `lm_head_q4` | `qwen25-3b`, `qwen3-*`, `llama3*`, `gemma3-*`, `hy-mt2-*`, `granite42-*`, `phi4-mini-4b`, `nanbeige41-3b`, `k2-horizon-*` | one dispatch per layer, GQA + gated FFN |
| qwen35 | `recipes/qwen35.py` | qwen36moe's `layer_x` + dense FFN tail | `qwen35-*` | 3 linear : 1 full, gated DeltaNet, dense FFN |
| qwen36moe | `recipes/qwen36moe.py` | `designs/layer_x/{lx,ax,ux}.py`, `ln`, `lm_head_q8` | `qwen36-35b-a3b` | MoE, two dispatches per layer |
| lfm2 | `recipes/lfm2.py` | `designs/short_conv` + dense's attention block | `lfm2-*` | 10 short-conv : 6 full-attention |
| gptoss | `recipes/gptoss.py` | `designs/gptoss/gx.py`, `gemv_mx4.h` | `gpt-oss-20b-gguf` | dense GQA + routed clamped-SwiGLU MoE, MXFP4 experts, decode only |
| gemma4 | `recipes/gemma4.py` | `designs/dense/dx.py` (`G4_KIND=local\|global`) | `gemma-4-12b-it-qat-q4_0-gguf` | 5 sliding : 1 global dense layers; unified vision/audio embedder, no tower blocks |

`recipes/families.py` is the registry: `FAMILIES` lists what has a recipe, and
`NOT_IMPLEMENTED` names the architectures that deliberately do not (with the
reason). A family not in either has no recipe and cannot be routed to the
nearest one — that is how a model gets kernels that drop a whole stage of its
layer and still "match" a replica making the same mistake.

`oflm dev build-new-family` classifies by the derived spec's kernel hash. For an
architecture no recipe owns it builds a candidate spec from the weight file,
picks the nearest recipe by **recipe capability** (expert / gate / conv come
from the family, never from a possibly mislabelled spec), and runs
`build-new-spec` against it. It **begins a port effort**, not a completed
family: a clean build means it was only a new size or a reader gap (Bonsai
needed a Q2_0 reader, not a family); a wall means real port work starts here.
`RESEARCH.md` names what the recipe does not explain, and the numeric gates
decide whether the extension is correct. `--family` overrides the choice.
When a spec is derived from GGUF,
scan **all** GGUF paths, not only root files:
Unsloth dynamic quants put split sets in `UD-Q4_K_XL/<name>-00001-of-00004.gguf`,
and part 1's header still names the geometry. Auxiliary files (`mmproj-*`,
`dspark-*`, `draft-*`, `mtp-*`) are excluded from model selection: a `dspark-*`
draft head can carry a higher quant than the model and its header names the
speculative architecture (`dflash`), not the model's.

## Dense recipe (`recipes/dense.py`)

Covers `qwen2`, `qwen3`, `llama3`, `gemma3`, `hunyuan`, `granite`, `phi3`
and `k2` (`DENSE_FAMILIES`). The layer is:

```
ln -> gemv q | k | v -> attention ([q/k RMSNorm,] RoPE, no gate) -> gemv o
   -> [post-attention ln] -> +residual -> ln -> gemv up | gate -> act(gate) * up -> gemv down
   -> [post-FFN ln] -> +residual
```

- `designs/dense/dx.py` is the fused full layer. One xclbin, one instruction
  stream per layer, 8 main cores plus the `ln` helper and the attention helper.
- `designs/dense/dx_attn.py` is dx.py's attention phase as its own dispatch,
  the T-token prefill split. It carries `ATTN_QKV_BIAS` (Qwen2) and
  `ATTN_PTAB_SPLIT` (a position record wider than one element). Non-bias,
  single-record families take the byte-identical pre-port path.

Family differences live in the recipe/spec, not in a fork of the design:

| family | difference |
|---|---|
| qwen3 | q/k RMSNorm, eps 1e-6 |
| llama3 | no q/k norms, eps 1e-5, llama3 RoPE frequency scaling |
| gemma3 | GeGLU-tanh, sandwich norms, two layer types (`dense_local` sliding window + global) |
| hunyuan | q/k RMSNorm applied **after** RoPE (`QKNORM_POST_ROPE`) |
| qwen2 | per-channel q/k/v bias (`QKV_BIAS_FAMILIES`, `ATTN_QKV_BIAS`) |
| granite | four scalars folded into the weights by `q4nx-build` (see below) |
| phi3 | 96-of-128 rotation and longrope |
| k2 | GroupRMSNorm and split-half RoPE |

**The re-export contract.** `dx.py` reads `chunk_bytes(quant)` and
`band_bytes(K, quant)` off the *family module*, not through `dense`. A new
dense-family recipe must re-export them:

```python
band_bytes = D.band_bytes
chunk_bytes = D.chunk_bytes
```

Forgetting this is the `AttributeError: module 'recipes.lfm2' has no attribute
'chunk_bytes'` that kills every `[dx]` / `[dx_attn]` panel in the export.

**Prefill routes.** A dense family may carry a block prefill route in its
manifest (`gemm_block` / `attn_block`):

- `BLOCK_ATTN_QKNORM_ROPE = ("qwen3",)` — q/k RMSNorm then half-split rotation.
- `BLOCK_ATTN_ROPE = ("k2",)` — rotation only.
- The 8-bit `dit_gemm` route (`DIT_T = 1024`) is the `fast` variant; the q4_1
  route (`T = 256`) is `lean`. A shape that does not fit (`K % 512`,
  `N % 1024`) or a family with no `attn_block.prep` gets no `dit` route.

## Qwen3.5 dense (`recipes/qwen35.py`)

A Qwen3.5 layer is a Qwen3.6-MoE layer with the MoE block replaced by a dense
silu FFN. The module composes the MoE's `layout` / `common` / `linear` / `attn`
with `ffn="dense"` and adds the FFN pool block and `h` / `out2` act stages.
What is the MoE's stays the MoE's: the 3 linear : 1 full pattern, gated
DeltaNet, the attention output gate, head_dim 256 with a 64-dim partial RoPE,
16 linear key heads of 128, conv kernel 4, the q8 lm_head.

Container facts that matter:

- `ssm_out_proj` is q8 / 8704 in the container but is requantized to q4_1 on
  the host (the main cores have no q8 entry point).
- `ssm_{alpha,beta}_proj` are q8 with a bf16 `[heads, hidden]` copy beside them.
  The MoE stores `[hidden, heads]`; `glue_ab` reads the transposed copy.
- The 27B has 48 value heads over 16 key heads. llama.cpp tiles the value heads
  (`GGUF head r*num_k + kh = HF head kh*grp + r`). A wrong until with `grp = 2`
  is right for 32-over-16 and wrong for 48-over-16. `q4nx/models/qwen35.py`
  (`v_untile`, `untile_qkv`, head counts from `qwen35.ssm.*`) pins it, and
  `tests/test_qwen35_vheads.py` covers it.
- Before any chat test on a new container, check the container against the
  author's safetensors:
  `python open_kernels/model/container_vs_hf.py --model-dir <container> --hf-shard <shard>`
  (`ALL MATCH`, quantized projections >= 0.99). A value-head scramble shows as
  every head-indexed DeltaNet tensor near 0 and everything else ~0.997.
- The 27B walls, all handled by the recipe: down GEMV split (K 8192 + 9216),
  streamed norm (`ln_add2` / `ln_nr` / `ln_add3`), 64-lane glue for 48 value
  heads, half-outer glue walk (11 fills), and one-element-at-a-time
  xn/xm/og prep. `OFLM_KEEP_FAILED=1` keeps `final.prj` so `llvm-size -A`
  can name the core that overflowed.
- The GGUF f32 twin (`spec.quant == "q4_1_f32"`) is the GGUF-direct build.

## Qwen3.6-MoE (`recipes/qwen36moe.py`)

The whole-layer designs are `designs/layer_x`:

- `lx.py` — linear-attention (DeltaNet) layer.
- `ax.py` — full-attention layer.
- `ux.py` — the merged one-context image (`OPEN_LAYER_ONE_CTX=1`, default when
  the spec has both layer types and no q8 projection role). A q8 model keeps
  `lx`/`ax` because the merged main-core program has room for one GEMV entry.

The router's top-k output patches the second dispatch's expert fills; the host
re-points them, then runs `lx1` / `ax1`. The q8 lm_head is `lm_head_q8`. Pool
chunks are q4_1 5120 bytes (`CHUNK`), GGUF-direct 6144 (`CHUNK_F32`).

GGUF-direct for this family is **ready** in this tree:
`GGUF_EXPERT_OPS_READY = True`, and `expert_stripes_gguf` / `expert_down_gguf`
read the expert tensors from the GGUF source. A set built before that carries
no `gguf` section and is refused by `oflm add`.

## LFM2 (`recipes/lfm2.py`)

Ten of sixteen layers replace attention with a short depthwise causal conv.
The attention layers are the dense block unchanged; the new layer is:

```
h  = W_in @ x                 # 3 x hidden rows, [B | C | u]
Bx = B * u
conv[c] = sum_k state[c, k] * w[c, k]
out = W_out @ (C * conv)
```

- The cache holds `Bx`; this token pairs with the last tap.
- The conv weight ships `[hidden, taps]` and goes into consts **tap-major**
  `[taps, hidden]`, because a core loading tap k for 32 channels wants them
  contiguous. A transposed tap weight still produces plausible numbers — that
  is the one error to check against `model/replica_lfm2.py`.
- The fused `shortconv.in_proj.weight` is `[3*hidden, hidden]` with B, C, u
  down the rows. The plan emits three `std_perm` ops at source chunk offsets
  `0, n, 2n`, so no new `gemv_q4` point is needed.

## Family trap catalogue

### Granite: the fold

Granite is Llama plus `attention_multiplier`, `embedding_multiplier`,
`residual_multiplier`, `logits_scaling`. `ModelSpec` does not express them and
`attn.h` hard-codes `1/sqrt(HD)`. **`q4nx-build` folds all four into the
weights**: `q_proj *= attention_multiplier * sqrt(hd)`, `o_proj` / `down_proj`
`*= residual_multiplier`, `embed_tokens *= embedding_multiplier`, `lm_head /=
logits_scaling`. The container keeps the originals under
`q4nx_folded_multipliers`.

An unfolded container is refused twice — by `recipes/spec.py::_granite_scale_check`
at generation, and by `hf_config_check` at load. It does not crash; it returns
plausible garbage. Granite also has no closed engine fallback
(`llama_npu` refuses hidden 2560), so a missing set is a named refusal.

### Phi-3 and Nanbeige

- Phi-3 rotates 96 of 128 dims (48 pairs). `designs/attn/attn.h` has a 16-lane
  RoPE tail for `(ROT/2) % 32`; the rule is "a multiple of 32". Families whose
  rotation is a multiple of 64 compile the identical loop.
- longrope bakes both `inv_freq` and `long_inv_freq` on the ptab global and
  switches per row at `original_max_position_embeddings`. `rope_scale()`
  (1.190 on Phi-4-mini) rides the same global; `pools.cpp`, `pack.ptab` and
  `replica_dense.rope` all multiply cos/sin by it.
- The load check names `rope_theta`, the longrope config and
  `max_position_embeddings`; two same-shaped containers can differ only in
  their factor lists.
- Nanbeige is `model_type: llama` at 20 heads over 4 — no new kernel, just the
  catalogue points. Its prompt opens `<|im_start|>`; it always thinks, so give
  it a real generation budget.
- A Phi export can die in Peano on `unable to rename temporary ... final.prj/...o`
  on a `/mnt/c` mount. That is the mount, not the code; retry the export.
- `oflm serve` segfaults on the first request if an adapter reaches its closed
  engine through `dynamic_cast<xxx_npu*>`. Use the `causal_lm` virtuals
  (`this->lm_engine->checkpoint()`), not the closed class.

### K2-Horizon: the q/k row order

K2 is GQA 32/8 at head_dim 128, no q/k norm, gate or bias, split-half RoPE,
silu FFN, untied 250624-row head, and **GroupRMSNorm**
(`layernorm_num_groups` contiguous groups each normalized on its own: 3.7B is
2 x 1280, 7B is 4 x 1024).

- A `k2-horizon` GGUF already holds HF's split-half q/k rows. `q4nx-build -f k2`
  used to apply Llama's un-interleave anyway; a scrambled pack is still fluent,
  so check a likelihood, not the text (7B NLL 2.44 correct vs 2.96 scrambled).
  Fixed in `q4nx/models/k2.py::_gguf_qk_interleaved`.
- The tokenizer contains `<|start_header_id|>`, which `chat.py` used to take
  for Llama 3. Build ids with transformers' `apply_chat_template` on IFM's
  `chat_template.jinja` and feed `open_qwen36_cli --ids`.
- `ln` at this family is grouped: set `LN_GROUPS`, and do not pool statistics
  across groups.

### Qwen3-8B: `fast` against `lean`

The dense set carries both prefill routes. `fast` (default) makes a 9-bit
copy of the five projections at load (~7.8 GB, ~6 s longer) and swaps it for
the q4 route's per-layer buffers; peak 13.3 GiB against 9.8 GiB for `lean`.
Measured 981-token prefill: 4.7 s (`fast`) against 11.1 s (`lean`). On a box
that cannot spare the memory, `--prefill-mode lean`.

The 8-bit route refuses `OFLM_OPEN_ATTN_BLOCK=0`, `OFLM_OPEN_HOST_ATTN` and
`OFLM_OPEN_HOST_ATTN_DECODE` at load; the message names `--prefill-mode lean`.
Accuracy gate when the route changes: teacher-forced NLL over ~2048 tokens,
`fast` within 0.5 % relative of `lean`; report KL and top-1 agreement, do not
gate on correlation. Time prefill on a quiet box under the shared timing lock.

### Gemma 3 1B: a design wall, not a catalogue point

`hidden 1152` is not a multiple of the 256-wide q4 k-tile. No gate can fix it;
`open_kernels/recipes/candidates/gemma3-1b.json` records the wall. `build-new-spec`
moves such a spec to `candidates/` and names the reason.

### GPT-OSS: recipe landed (decode), prefill still open

`recipes/gptoss.py` + `designs/gptoss/gx.py` (ported from the contributor fork into
this tree's dialect; manifest_version 8). The four walls:

- clamped SwiGLU — `designs/gptoss/gen_kernels.py` generates `gx_act.cc`
  (`w * (clip(u,-7,7)+1) * min(g,7) * sigmoid(1.702*min(g,7))`); alpha/limit are
  family constants.
- bias room — `GEMV_Q8_PAD_BIAS`: f32[16] per-row bias in the k-tile-0 q8 half-tile's
  pad at 4352; mx4 tiles carry it at 2304. Default-off, so other families' builds are
  byte-identical.
- sliding composition — `dense_local` layers use the FULL layers' YaRN table
  (`rope_inv_freq()`, not `local=True` — that is Gemma's law).
- wide FF — hidden and expert width both pad to the common 64-row-band multiple
  (2880 -> 3072), so `up == down` for the `moeroute2` patch; norms keep `LN_DIV=2880`.

GGUF: arch `gpt-oss`; `expert_feed_forward_length`, `attention.sliding_window`,
`rope.scaling.yarn_beta_fast/slow`, no truncate key (llama.cpp's YaRN truncates, so a
GGUF-derived spec differs from the HF one in exactly that flag — different rope law,
different hash, by design). Experts stay MXFP4 on-core (`gemv_mx4.h`, 2560 B tiles);
attention/head are Q8_0. Pack ops `gx_q8/gx_ug[_mx4]/gx_down[_mx4]/gx_lmhead`, host step
`gptoss_route` (softmax over top-k, weighted down-bias sum at `a_bsum`).

Block prefill landed too (OPEN-PREFILL-GPTOSS, manifest_version 9): layer-major,
q|k|v/o on gemm_bfp16 (hi/lo split), experts on its MXFP4 variant re-pointed per
dispatch by the gxexpert patch, norms/rope/router/SwiGLU on the host, attention on
the host or on attn_fa_gx tiers (GX_AF=0 keeps it host-side). Prefill numerics
differ from the decode path's (bf16 GEMMs), so greedy continuations diverge while
staying coherent — measured, not a bug.

Specs are generated artifacts, never shipped defaults: `oflm dev build-new-spec
--repo <repo>` (or `--gguf <file>`) derives, builds, gates, registers and
rebuilds with zero hand work. The dense attention probe cannot gate this family
(gx worker + sinks; the probe compiles the dense worker and models no sink), so
the recipe's WHOLE_LAYER_CHECK (`designs/gptoss/check_layer.py`, one layer vs
the fp32 GGUF reference in `model/gptoss_gguf_reference.py`) is the attn gate:
build-new-spec runs it when a local GGUF is at hand and registers the point on
PASS (measured: res cos 0.999993, out_cond cos 1.0, experts match reference).
Catalogue points are mechanical and happen on spec rebuilds; frozen lists are
pruned/registered by register-spec.py on the same runs. Do not ship a set that
still needed `OPEN_KERNELS_UNVALIDATED=1` as "supported" — but note a plain
export only hits the catalogue wall for families whose recipe requires points;
gptoss's does not.

Load-time requant: a Q4_1/Q4_0 GGUF of this geometry (i1 files) installs and loads
— experts snap to MXFP4 levels, attention requantizes to Q8_0 tiles — but that
snap is lossy enough to mush the experts' output. The native MXFP4 file is the
quality path; the requant tax is paid at load, more for files farther from native.

MXFP4 is general, not GPT-OSS's alone: `GgufFile::dequant_row` decodes type 39
exactly (e8m0 + nibbles, the gx law) and the generic pack ops (`std_perm_gguf`,
`gguf_chunk`, `fl_q4`) requantize MXFP4 — and F32/F16/BF16 tensors — through
the same per-tensor path as Q8_0/K-quants, so an MXFP4_MOE file of any MoE
family (Qwen3.5-MoE experts MXFP4, shared experts BF16) installs and loads.
Watch the label, not the name: llama.cpp's MXFP4_MOE rule only targets routed
experts, so the same quantize on a dense model ships plain Q8_0 — the installer
already logs "packing by the file's actual types" for that case. Native MXFP4
on-core tiles (`gemv_mx4.h`) exist only on the gx route; everywhere else the
values take one requant step into the q4_1 pool, and load time grows with the
distance from native.

### Gemma 4: two layer types, a split-down sandwich trap, unified towers

5 sliding (`dense_local`, HD256, KVH8, theta 1e4, window 1024) : 1 global (`dense`,
HD512, KVH1 duplicated to 2, proportional RoPE: 64 pairs at theta 1e6 over the head
dim, partner at +256, scale 1.0, weightless V norm, V = K). `layer_output_scale` is
folded at pack time (`div_running`): the residual is carried divided by the running
product (~1e-14 by layer 47) — direction-exact under RMSNorm, not llama.cpp's numbers.

The global geometry is the only dense one that trips `DOWN_SPLIT` (the x-fifo depth
from QW=8192 squeezes the FFN table), which selects `ln_body3` — and that combo with
sandwich norms was broken twice over, in the shim AND the worker: the sandwich
`tg_t`/`tg_t2` sequences feed post-norms that `ln_body3` (plain sequence) never
produced (deadlock, ERT state 8 on the first global layer), and tg_t2 fed only down
piece 1 (`AD_OUT2`), dropping piece 2. Fixed as `ln_body3_sandwich` (group 2 =
post_norm + add_norm(True), group 3 = post_norm2 + add_norm(False)) plus
`ln/ln_nr32x.cc` (norm of the two pieces' sum). Bisect tool: `DX_STOP` phases
(1 qkv / 2 o / 3 up-gate) with the harness on zero buffers isolates the phase;
`OFLM_OPEN_LAYER_NAN=1 OFLM_OPEN_LAYER_DUMP=<pfx>` + an fp32 GGUF reference gives
per-layer cosine (local layers were exact; divergence started at layer 5).

Vision is `gemma4uv`: NO transformer blocks — 48x48 patches (16px base pooled 3x3 by
the app) through LN → linear → LN → +(x,y) learned positions → LN → weightless
RMSNorm → `mm.input_projection`. Audio is `gemma4ua`: raw 640-sample frames through
RMSNorm → `mm.a.input_projection`. The app payload's merged patches are interleaved
(y, x, c) while the GGUF patch embed follows ggml im2col order (c, y, x) —
`gemma4uv_forward` permutes. The mmproj names its types nested
(`clip.vision.projector_type`), which the installer and `VitConfig::from_gguf` read.

### Wide FF: the down split is N-way, and the norm close must stream the pieces

`qwen36moe.down_split` cuts the down reduction into the smallest number of pieces
(balanced at whole 1024-value f32 elements, remainder to the tail) whose activation
tables each fit a main core's L1 — two at FF 17408 (8192 + 9216), three at FF 32768
(Devstral-Small: 10240 + 11264 + 11264), more beyond. A piece count is never a
property of the family, only of the geometry and the build's chunk/stack/x-fifo
parameters. Layouts carry one output region per piece (`AD_OUT2S` / `A_OUT2S` /
`AA_OUT2S`, in piece order); every consumer iterates the tuple.

The norm close follows the piece count, in two forms:

- **Streamed** (`ln_split_bodyN`, `open_kernels/ln_split.py` and layer_x's copy):
  accumulate with `ln_add2` one element at a time into the output element. Acquiring
  residual + pieces at once overflows the norm core from three pieces at HID 5120:
  IRON allocates depth+1 consumer buffers, so the core holds
  stack + lno + (depth+1)·ELN against 64 KB, and a 4-element acquire needs depth 4
  (5 buffers × 10 KB + stack + output = 67 584 B > 65 536 B). The streamed close
  acquires at most 2 elements, so its fifo depth stays 3 at any piece count.
- **Fused**: the generated `ln_add{k}.cc` (k = pieces + 1 inputs) and, for sandwich
  norms, `ln_nr32x{n}.cc` (norm of the pieces' sum), both emitted by the designs'
  `gen_kernels.py` at the spec's piece count. Fused fifo depth is
  max(5, pieces+1, sandwich ? 2·pieces+1 : 0).

Summation order differs by form (streamed: ((res+p0)+p1)+…; fused:
res+(p0+p1+…)) — both within the layer gates' tolerance, and `model/ffn_partials.py`
checks every piece separately so errors cannot cancel in the sum.

### Staging law: generated TUs are a function of (spec × build env)

`export_qwen36_kernels.py` stages one design-tree copy **per build** and runs the
family generator inside `_build_one`, under that build's env, into that build's stage.
Generating once per spec in the ambient env breaks any recipe whose `recipe()` reads a
build knob: Gemma 4's `G4_KIND` (local has no down split, global does) — the global
`dxg` builds then fail with `ln_add3.cc not found` in the staged tree, because the
generator ran as local and emitted no `ln_add*`/`ln_nr32x*`. The same law applies to
any future env-variant recipe: if a build's env changes the recipe, its generated set
is its own. (Found Dec 2026: gemma-4-12b-it-gguf `dxg`/`dxg_f32` missing-`ln_add3`
after `ln_add3` went from a checked-in static TU to a generated one; with per-build
generation its `insts.bin` is byte-identical to the pre-change shipped set.)

### Qwen3.5-VL

The text arch is `qwen35`; the vision tower is Qwen3-VL's
(`clip.projector_type: qwen3vl_merger`, wrapper
`Qwen3_5ForConditionalGeneration`). The open engine has no vision path, so an
image request routes to the closed engine; a text-only install works.
