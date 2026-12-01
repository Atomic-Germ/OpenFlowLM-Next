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

The whitepaper says the transform is on the critical path at batch 1, so it
must be fused into the transform's load path (their Metal backend does the
sign-flip fusion; CUDA parallelizes the FWHT across a full thread block).
Chunked prefill amortizes it.

## What is NOT needed

- No new family: Bonsai's GGUF says `qwen35`; spec derivation already works.
- No new spec: geometry matches Qwen3.5-27B exactly.
- No new kernel set: the Qwen3.5-27B kernels run correctly (control above).
- No Q2_0/TQ2_0 reader work for the Q2_0 file: our reader already ingests
  Q2_0 and requantizes to q4_1; the rotated values survive.

## What IS needed

1. An FWHT + sign-flip stage applied to activations before every projection
   GEMV/GEMM, at decode and prefill, for this model only (a spec/flag-driven
   engine stage, e.g. `extra["rotated_basis"] = "hadamard"` from GGUF keys
   `prism.hadamard.version`).
2. Host/engine plumbing so the stage runs per projection with the right
   block size and scale grouping, and is amortized in chunked prefill.
3. Numeric gate: compare a few layers against llama.cpp-Prism's output with
   the transform enabled. The control proves the rest of the stack is exact.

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
