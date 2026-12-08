# Ternary Bonsai on the open kernels — what is missing

Evidence: two `oflm run` sessions on the SAME kernel set,
`sha256:c7f3495ac499` (Qwen3.5-27B geometry, 64 layers, 16 attention):

- `qwen3.8-gguf:27b` → "The capital of France is **Paris**."
- `ternary-bonsai:27b` → gibberish that is "very nearly words".

So the kernels, loader, attention, and layer loop are all correct. The ONLY
missing arithmetic is the activation-side transform that matches Bonsai's
rotated weight basis.

## The arithmetic (from the PrismML whitepaper, Appendix A.2)

Weights are ternary in a FIXED ROTATED BASIS:

```
w_i = s_g * t_i,   t_i ∈ {-1, 0, +1},  one fp16 scale per 128 weights
```

Ternary values carry log2(3) ≈ 1.585 bits; with the scale that is ~1.76 bits
per weight (5.93 GB for a 27B). QAT-trained in this basis — requantizing to
q4_1 keeps the values but NOT the property people want.

Before every folded matrix multiply, the ACTIVATION is transformed:

```
x' = FWHT(signflip(x))            # blockwise fast Walsh-Hadamard, O(n log n)
y  = x' @ w_rotated
```

The rotation is folded into the stored weights. The kernel must apply the
matching forward transform to activations. Without it, the GEMV computes
`FWHT(x) @ w` instead of `x @ w` — close enough in distribution to produce
word-shaped tokens, wrong enough to be meaningless. That is exactly the
observed failure.

### The convention (verified against llama.cpp `load_hparams_hadamard`)

llama.cpp states it precisely (`src/llama-model.cpp`): a folded weight is
`W_f = W*D*H` — the plain weight W with the +/-1 signs D and the normalized
block Hadamard H folded in. `H*H = I` and `D*D = I`, so `W*x = W_f*(H*(D*x))`:
the graph applies D, then H, to the matmul input. So:

```
folded weight (in the GGUF):   W_f = W D H
activation transform:          x'  = H (D x)     # sign flip, then FWHT
inference:                     y   = W_f @ x' = W x
```

To recover W from the stored W_f (what our loader must do), right-multiply by
`H D`: `W = W_f (H D)`. Per weight row this is `w = D (H w_f)` — **Hadamard
first, then sign flip** (the transpose of the activation transform). Verified
numerically against `utilities/hadamard.py`.

`prism.hadamard.weight_names` lists the folded tensors (attn_q/k/v/qkv/gate/
output, ffn gate/up/down, ssm_out, shortconv in/out, output.weight);
`inverse_weight_names` is `token_embd.weight` only (the embedding stores latent
rows; the inverse transform `R^-1 = D H` recovers the natural embedding). The
non-folded tensors (in_proj_a/b, conv1d, norms) are full precision and natural.
Bonsai is `general.architecture = qwen35` (verified against HF's GGUF metadata);
the Q2_0 file is ggml type 42; PQ2_0/PTQ1_0 are Prism-fork types 142/143.

### Why the engine un-folds weights instead of transforming activations

The decode path (`Core::step_impl`, core.cpp) runs each layer as ONE fused NPU
kernel: the hidden-state activation never returns to the host between RMSNorm,
QKV, attention and FFN, so there is no per-projection host stage to transform.
An activation transform could only be applied on the block-prefill host GEMMs,
and decode would then compute a different model. Folding the rotation into the
packed q4_1 weights at load time (the Q2_0 -> q4_1 requantization in
`pools.cpp::gguf_chunk`) makes both routes compute plain `W @ x` with no kernel
change — the same "fold a change into the packed weights" precedent as
`PackOp::fold`.

The whitepaper says the transform is on the critical path at batch 1, so it
must be fused into the transform's load path (their Metal backend does the
sign-flip fusion; CUDA parallelizes the FWHT across a full thread block).
Chunked prefill amortizes it. That is the fused-kernel optimization; our
load-time un-fold trades it for no kernel work (the exact same computation,
done once at load instead of per token).

## What is NOT needed

- No new family: Bonsai's GGUF says `qwen35`; spec derivation already works.
- No new spec: geometry matches Qwen3.5-27B exactly.
- No new kernel set: the Qwen3.5-27B kernels run correctly (control above).
- No Q2_0/TQ2_0 reader work for the Q2_0 file: our reader already ingests
  Q2_0 and requantizes to q4_1; the rotated values survive.

## What IS needed

1. Un-fold the weights at LOAD time (fold the rotation into the packed q4_1
   weights), not a runtime activation transform — see the fused-decode note
   above. The spec carries the convention (`extra["rotated_basis"]` +
   `extra["hadamard"]` from `prism.hadamard.*`); the manifest carries it as a
   top-level `hadamard` section the engine parses.
2. A C++ blockwise FWHT + sign-flip applied to each folded weight row before
   it is requantized (`w = D (H w_f)`), and the same un-fold on the embedding.
3. Numeric gate: compare a few layers against llama.cpp-Prism's output. The
   control (plain qwen35 -> "Paris") proves the rest of the stack is exact.

## Why the current install links anyway (and why that is OK)

`oflm add` links by GEOMETRY (ModelSpec.serves), not by container hash or a
curated family name. It logs the family, the hash, "block prefill
unavailable (full); using step prefill", and the model's own architecture.
It does not claim full support. This is the deliberate design: partial
compatibility is surfaced, not hidden behind a wall. The 40B model running
on 27B kernels with step prefill is the same principle.

## Sources

- PrismML whitepaper: github.com/PrismML-Eng/Bonsai-demo/bonsai-2-27b-whitepaper.pdf
- PrismML llama.cpp fork: github.com/PrismML-Eng/llama.cpp (TQ2_0 kernels, FWHT)
- Bonsai demo: github.com/PrismML-Eng/Bonsai-demo
