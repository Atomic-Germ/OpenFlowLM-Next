# Fused encoder for Nomic and GTE to 512 tokens (completed 2026-11-29)

## What changed

nomic-embed-text-v1.5 and gte-multilingual-base ran their projections on the NPU (GEMM route) and
attention, LayerNorm, the gated activation, bias and the rotary rotation on the host or in more
dispatches. `open_kernels/designs/bert_fused` now runs all 12 layers of both models on the cores for
inputs to 512 tokens: build options `--rope` and `--gate silu|gelu` of the wide graph.

## Requirement

Modified: `OPEN-BERT-FUSED` in `specs/open-engine/spec.md` (models, source GGUF types, two acceptance
criteria, the worker gates). No requirement is removed. The GEMM route keeps the 2,048 and 8,192 token
tiers of both models.

## Decisions

- The host sends cos and sin as bf16 high and low parts with the states. The cores have no program
  memory for cos and sin, and a table per slot does not fit a core for four slots.
- The rotary frequencies are data in the pack. GTE's frequencies do not come from one theta.
- The gate result has its own buffer in the neighbour memory; a group is gate, up, down.
- The pack script accepts F16 and F32 GGUFs for the fused route and for Nomic's GEMM route. int8 rows
  made from a Q8_0 GGUF quantize twice, and Nomic lost 0.0012 of cosine at 512 tokens from that.
- The fused tiers of a model share one pack in Phlegm.

## Evidence

`open_kernels/designs/bert_fused/README.md` (Rotary positions and the gated FFN, Measured) and the
2026-11-29 Nomic and GTE section of `specs/open-engine/bert-embeddings-production-bar.md`.

## Addition: slots for 1,024 and 2,048 tokens (completed 2026-11-29)

`OPEN-BERT-FUSED` modified again: GTE runs on the fused encoder to 2,048 tokens and Nomic to 1,024 from
its F16 GGUF. One acceptance criterion is new (the slot's segment IDs in the control element, the keys'
IDs in the K/V places).

- A core cannot hold the segment IDs of 16 slots. The K/V places have 896 unused bytes each, and the
  drains write only the heads, so the host puts the IDs there once a dispatch.
- Nomic stops at 1,024 tokens (512 from the Q8_0 GGUF): its int8 rows lose cosine with length, and at
  2,048 tokens the GEMM tier is more accurate for about the same time.
- 64 slots for 8,192 tokens are slower than the GEMM tier by the byte counts.

## Owner decisions (2026-11-29)

Nomic ships from its Q8_0 GGUF: its fused tiers stop at 512 tokens. The GEMM tiers that are left take the
one-context ELF route where the measurement supports it: Nomic's 2,048 tier. The 8,192 tier stays on two
contexts until the owner confirms, because the ELF route there costs about 26 s once per server start
for 2% of steady time.
