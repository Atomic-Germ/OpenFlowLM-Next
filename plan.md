iFor the qwen3_5_moe; using `oflm dev build-new-family` with a swith for a name-only difference (perhaps --source --target) would be best. We should script that and run it, rather than fixing by hand. It's exactly the families part we're working on, and we're going to run into more and more things that need more and more generalization. qwen4exp and qwen3-next and all kinds of other are also very likely almost identical. The from_gguf_candidates bit hardly makes sense given that many moe models do work with `oflm dev build-new-spec`, even ones of unexpected sizes. Let's note something important here: Able to run and Perfect are different things. So; you're concerned with things that only *appear* important; much like the src/model_list.json or anything else that looks like we have a walled garden. See; this is a model that doesn't have the linear/full layer geometry, of a spec that was added with `oflm dev build-new-spec`, rebuilt oflm, installed, and `oflm add <gguf-repo>` on a plain repo: ```$ oflm run yi-petma:9b
[OFLM]  Loading model: /home/atomic-germ/.config/oflm/models/Yi-9B-Petma-afk-Q4_K_M-GGUF
[OFLM]  Llama 3 on the open kernels (/home/atomic-germ/.config/oflm/models/Yi-9B-Petma-afk-Q4_K_M-GGUF/open_kernels)
open_qwen36: kernels /home/atomic-germ/.config/oflm/models/Yi-9B-Petma-afk-Q4_K_M-GGUF/open_kernels (beside the model)
open_qwen36: host threads: 12 (OMP_WAIT_POLICY=PASSIVE)
open_qwen36: prefill precision: paired (4 products per projection)
open_qwen36: GGUF weights on the q4_1 twin (chunk 5120, pool 104 MB) ; OFLM_GGUF_POOL_F32=1 runs the f32-scale twin instead
open_qwen36: model Yi-9B-Petma-afk-Q4_K_M-GGUF (llama3, sha256:34a5b4de5abb): 48 of 48 layers, 48 attention, context capacity 16384
open_qwen36: block prefill route: T = 256
open_qwen36: decode route selector: runtime (npu|host|auto; initial npu, auto npu-first [fast attention promoted, stage 2.10; OFLM_DECODE_AUTO_THRESHOLD forces a position split])
open_qwen36: decode route: submit-ahead within a hardware context
open_qwen36: block attention on the NPU: not in this kernel set (one dxB dispatch a token)
open_qwen36: prefill schedule: block-major (this kernel set has no layer-major route: every layer needs a linear/full gemm_block program)
open_qwen36: 10/48 layers resident (5 s)
open_qwen36: 20/48 layers resident (10 s)
open_qwen36: 30/48 layers resident (16 s)
open_qwen36: 40/48 layers resident (21 s)
open_qwen36: 48/48 layers resident (27 s)
open_qwen36: weights resident: 48 pools + lm_head, 27 s
[OFLM]  Loading model: yi-petma:9b
[OFLM]  Type /? for help
>>> What is the capital of France?

[OFLM]  Prefill chunk 1/1 with 16 tokens
The capital of France is Paris.
[OFLM]  Model RAW Output: 
The capital of France is Paris.``` -- what you're thinking of as a boundary is a nitpick for a dev to concern themself with when optimising what we know can work. Remember `oflm dev` is meant to become *the* dev tool for oflm. We're going to going even further than that even! I'll be linking in an optional `oflm dev build-new-family --candidate <family> --research <oflm installed model name such as cpm-explore:4b> --paper <url such as https://docs.prismml.com/models/bonsai-2-9b to pull information from>` which will run an oflm model to do the research to finish the new family. It's very much doable; though results will vary. So, this is the direction we push.
