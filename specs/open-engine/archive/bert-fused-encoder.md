# Fused int8 BERT encoder (completed 2026-11-29)

## What changed

MiniLM and BGE-small (to 256 tokens) ran their four projections per layer on the NPU and attention,
LayerNorm, GELU and bias on the host. `open_kernels/designs/bert_fused` runs every layer on the cores in
one dispatch per 256 tokens. The embedding worker selects it from the design folder, and
`pack_gguf.py` writes its pack from the Q8_0 GGUF.

## Requirement

New: `OPEN-BERT-FUSED` in `specs/open-engine/spec.md`. No existing requirement changes. The GEMM route
stays for the other encoders and for BGE-small inputs of 257 to 512 tokens.

## Decisions

- int8 weights with a bf16 scale per output row; 16-bit activation codes as two int8 digits. int8
  activations failed the cosine bar (minimum 0.9939).
- One 256-token slot on 32 cores, eight rows a core; each text on whole cores.
- A running score maximum per row, after BGE-small failed with one maximum per core.

## Evidence

`open_kernels/designs/bert_fused/README.md` and the 2026-11-29 section of
`specs/open-engine/bert-embeddings-production-bar.md`.
