# bert_fused: a BERT encoder in one NPU dispatch

This design runs every layer of a post-norm BERT embedding model on the cores of the XDNA2 NPU in one
dispatch. It serves all-MiniLM-L6-v2 (width 384, 6 layers, mean pooling, 256 tokens), BGE-small-en-v1.5
(width 384, 12 layers), BGE-base-en-v1.5 (width 768, 12 layers) and BGE-large-en-v1.5 (width 1024, 24
layers; the BGE models use CLS pooling and 512 tokens) from their Q8_0 GGUFs. The models have an FFN of
four times the width and erf GELU; a core holds eight token rows. Width 384 takes 256 tokens a dispatch
on 32 cores, widths 768 and 1024 take 128 tokens on 16 cores (see Wide). Longer inputs run as slots (see
Slots).

Two width-768 models with rotary positions and a gated FFN also run on the wide graph (see Rotary
positions and the gated FFN): gte-multilingual-base (GELU gate, CLS pooling, sparse output) for inputs to
2,048 tokens, and nomic-embed-text-v1.5 (SiLU gate, mean pooling) for inputs to 512 tokens from its Q8_0
GGUF, the shipped source (its F16 GGUF would allow 1,024). Their longer tiers stay on the GEMM route.

The host does tokenization, the embedding gather (word + position + type), pooling and the unit norm.
Everything between runs on the cores: the input LayerNorm, all projections, the rotary rotation,
attention, the activations, residuals and both LayerNorms of each layer.

| File | What |
|---|---|
| `bert_design.py` | IRON design for 256 tokens: streams, buffers, the runtime sequence |
| `bert_slots.py` | IRON design for 512 tokens: two slots take turns on the cores |
| `bert_fused.h`, `bf_*.cc`, `bs_*.cc` | AIE kernels (`bf_` for 256 tokens, `bs_` for slots); they use `open_kernels/include/vecmath.h` |
| `bert_wide.py`, `bert_wide_slots.py` | IRON designs for widths 768 and 1024: 128 tokens, and two or four 128-token slots |
| `bert_wide.h`, `bw_*.cc`, `bws_*.cc` | AIE kernels for widths 768 and 1024 |
| `gelu_lut.py`, `gelu_lut.h`, `silu_lut.h` | The erf GELU table, its generator (`--check` verifies the header) and the SiLU table (`--silu`) |
| `build.py` | Compile to `build/` (6 layers) or `build_<tag>/`; `--export DIR` writes the worker's design folder |
| `bert_ref.py` | CPU model of the arithmetic, the weight packer and the buffer layouts (NumPy) |
| `pack.py` | Q8_0 GGUF to `weights.bin` and `model.npz` for `check.py` |
| `bert_npu.py`, `check.py` | Development host through pyxrt; NPU against the CPU model and publisher vectors |
| `npu_offload/bert_fused/bert_fused_host.hpp` | Production host, used by `utilities/bert-embeddings/npue_worker.cpp` |

## Build and run (Windows, mlir-aie 1.4.2)

```sh
source .plans/bert/iron_env.sh
python open_kernels/designs/bert_fused/build.py --export DESIGN            # MiniLM, 6 layers
python open_kernels/designs/bert_fused/build.py --layers 12 --export DESIGN12   # BGE-small to 256 tokens
python open_kernels/designs/bert_fused/build.py --layers 12 --slots 2 --export DESIGN512   # to 512 tokens
python open_kernels/designs/bert_fused/build.py --wide --layers 12 [--slots 2|4] --export DESIGN   # BGE-base
python open_kernels/designs/bert_fused/build.py --wide --width 1024 --layers 24 [--slots 2|4] --export DESIGN   # BGE-large
python open_kernels/designs/bert_fused/build.py --wide --rope --gate silu --layers 12 [--slots 2|4|8] --export DESIGN   # Nomic
python open_kernels/designs/bert_fused/build.py --wide --rope --gate gelu --layers 12 [--slots 2|4|8|16] --export DESIGN   # GTE
python open_kernels/designs/bert_fused/pack.py model.gguf PACKED            # needs gguf
python open_kernels/designs/bert_fused/check.py --packed PACKED --cases cases.npz
```

The embedding worker selects this route when its design folder has `bert_fused/design.json`.
`utilities/bert-embeddings/pack_gguf.py` then writes one `.npue` with the weight stream, the embedding
tables and the vocabulary. Packs from a little-endian Q8_0 word table store its original 34-byte
blocks in `embeddings.word.q8_0`. The worker widens each requested row before adding position and token
type embeddings. It also reads existing FP32 tables. Phlegm needs no option beyond
`--embed-design DESIGN`. BGE-small uses the 512-token graph as its full design and the 256-token
graph as its short tier (`--embed-short-design`);
both read one pack. Nomic and GTE use the 128-token graph as the short tier and the slot graphs as mid
tiers (`--embed-mid-design A;B;C`): GTE to 16 slots, Nomic to 4 slots and then the one-context
2,048-token GEMM design. At 8,192 tokens both models use the GEMM route with separate projection and
attention contexts. The fused tiers share one pack.
For GTE, `pack_gguf.py` gets the XLM-R tokenizer table from the packer tool (`pack-npue xlmr-table`).

## Dataflow

A dispatch carries one 256-token slot. Core `4 * column + row` holds tokens `8 * core .. + 7`. Two
broadcast streams of 4096-byte elements feed each half of the array (shim columns 0 and 1 for columns
0-3, 4 and 5 for columns 4-7). A core consumes element pairs, one element from each stream.

- Preamble, 26 pairs (`bf_pre`): the mask packet (an int32 segment ID per token), the half's input
  states in 24 pairs (each core keeps its own 12,288 bytes), then the input LayerNorm's parameters.
- A layer, 338 pairs (`bf_step`): K, V and Q (24 pairs each), attention (48), the output projection (24),
  the first LayerNorm (1), four FFN groups of 24 up and 24 down pairs, the second LayerNorm (1).
- K and V leave each core in one 6,912-byte packet after step 49, cross the cores through DDR, and
  come back on all four streams: a head's 256 keys are eight elements of four cores' K and V.
- After the last layer each core sends its final states in two packets.

The weight stream is one element for the input LayerNorm and 290 elements of 8,192 bytes a layer:
14.3 MB for MiniLM, 28.5 MB for BGE-small.

Segments: a token attends only to tokens with its own nonzero segment ID, so several texts share a
dispatch. The host puts each text on whole cores and gives the spare rows of its last core a segment of
their own with zero states. With that, a text's vector is bit-identical at any core offset and with any
neighbours.

## Slots (inputs over 256 tokens)

Sixteen token rows a core do not fit the 64 KB of data memory. `bert_slots.py` keeps eight rows a core
and gives the cores to one 256-token slot at a time, with the slots' states in DDR between phases:

- Phase 0, per layer and slot: load the slot's states (stream A only: a control element, 48 elements of
  states, the input LayerNorm's parameters), compute K and V, drain them.
- Phase 1, per layer and slot: load the states again, compute Q, attend over the K and V of both slots
  (16 elements a head), run the rest of the layer, and drain the new states to the same place.

The control element carries the slot number, a first-layer flag (the input LayerNorm runs in both
phases of layer 0) and the 512 segment IDs. The mask bias is computed per attention element from the
segment IDs (`bias_element`), because a table for 512 keys does not fit. The states buffer is
`[slot][core][13,824]`: a core's 12,288 bytes in its own layout, then padding to two output packets. The
host writes the embedding sums there and reads the final states from the same place. The weight stream
is the same file: a layer's K and V elements go out once per slot, and so do the others.

## Wide (widths 768 and 1024)

A core's states at width 768 take 24,576 bytes, and the states, codes, K/V packet and streams of eight
rows do not fit 64 KB. `bert_wide.py` computes on 16 cores (rows 2 and 4 of each column) and puts each
core's states, codes and attention work in the data memory of its north neighbour, which has no worker
(`Buffer(..., tile=Tile(c, row + 1))`). The kernels (`bert_wide.h`) keep the eight-row layouts with 96
chunks, and differ from the width-384 kernels in these points:

- A weight packet of 8 output channels is an element pair: K blocks 0 to 63 in the first element, K
  blocks 64 to 95 in the second with the bias at byte 3072 and the scale at 3328. A step is one packet.
- A LayerNorm is a pair: gamma hi and lo (bf16) in one element, beta in the other.
- A head is 64 wide (eight chunks, 1,152 bytes of a core's 13,824-byte output packet), and a K/V element
  holds two cores (2,048 bytes each), so attention takes 16 keys an element.
- The layer plan is a list of segments, not a table of steps (1,202 steps a layer).
- The final states leave in the cores' own layout in two packets.

`bert_wide_slots.py` runs 2, 4, 8 or 16 slots of 128 tokens like `bert_slots.py`; both phases start with
the input LayerNorm's pair, which acts in the first layer only. A core keeps only its own eight segment
IDs, from the slot's control element. The keys' IDs come with the keys: a K/V place is 2,048 bytes, a
head fills 1,152, and the host writes the place's eight segment IDs at byte 1,152 of every head's place
once a dispatch. The K/V drains write only the heads, so the IDs stay for all layers. A table of all
segment IDs (8 KB for 16 slots) does not fit beside the states. A K/V transfer is at most 256 element
pairs. The weight stream is 113.5 MB for BGE-base. A slot graph sends each layer's weights once per slot
and the K/V of all slots once per slot: 16 slots of Nomic or GTE move 7.3 GB a dispatch.

Width 1024 (16 heads, 128 chunks) is the same graph with build options. Its weight packet fills the
element pair, so each projection starts with a pair of all its biases (fp32) and scales (bf16). The core
copies them to a 6,144-byte cache and broadcasts a packet's eight values over the token rows. The states
take 32,768 bytes a core and the output packet 18,432. The weight stream is 304.8 MB for BGE-large.

## Rotary positions and the gated FFN (Nomic, GTE)

Build options `--rope` and `--gate silu|gelu` (`BW_ROPE`, `BW_GATE`) add two steps to the wide kernels.

Rotary positions: Q and K rotate after their bias, V does not. A head's 64 dims rotate in pairs
`(i, i + 32)`, and chunk `c` of a head holds dims `8c` to `8c + 7`, so chunk `c` pairs with chunk
`c + 4`. `project` parks chunks 0 to 3 of a head in fp32 (1,024 bytes) and rotates each with its partner
when chunks 4 to 7 arrive: `o1 = x1 cos - x2 sin`, `o2 = x2 cos + x1 sin`, from bf16 high and low parts of
both operands (six products an output). The cores do not compute cos and sin. The host sends each core a
4,096-byte table with the states: per chunk of 8 frequencies, cos hi, cos lo, sin hi, sin lo, -sin hi and
-sin lo as bf16 `[token][8]` (768 bytes a chunk). A row's position is its index in its text; spare rows
use position 0. The single-slot graph takes the tables after the segment IDs' pair (four pairs a half,
one core on each stream); the slot graphs take eight more elements in each state load. The frequencies
are data in the pack (`rope.frequencies`, 32 fp32 values): `1000^(-j/32)` for Nomic and
`160000^(-j/32) / 8^(1/32)` for GTE.

Gated FFN: `hidden = up(x) * act(gate(x))`. A group is three projections: the gate (its activation table
result goes to a second bf16 buffer of 12,288 bytes), the up path (multiplied by that buffer, from bf16
high and low parts), and the down path. A layer is 16 projections and 1,538 weight pairs; the weight
stream is 151.2 MB. Nomic has no biases (zeros in the packets); GTE has none in the gate and up paths.
`silu_lut.h` has the same form as the GELU table, with tails that hold half the edge value (worst error
1.5e-3).

The rotary table, the parked chunks and the gate buffer are one `aux` buffer of 17,408 bytes in the north
neighbour's memory, with the width-1024 cache first when that applies. Program size: 15,376 bytes
(128 tokens) and 15,520 (the slot graphs) of 16,384.

## Layouts and formats

- Activations: `[k/8][t][8]`, 8-channel chunks of the 8 token rows (64 values a chunk). This is the A or
  C layout of an 8 x 8 x 8 matrix product.
- Codes (`quant`): a token's values as 16-bit codes `c = round(x / 2^e)` in two int8 digits,
  `c = 256 hi + lo`. A chunk is 128 bytes, `[hi][t][8]` then `[lo][t][8]`. The scale exponent is
  `e = exponent(max |x|) - 14`, plus 1 when the mantissa would round past 32512. `hi` rounds `c / 256` half
  to even and `lo` saturates at 127. The GELU outputs and the attention outputs are quantized in place.
- Patterns: `quant` also writes, per token, the bits of `1.5 * 2^(23 + e)` and `1.5 * 2^(31 + e)`. Adding
  a pattern to an int32 sum and reading the result as fp32 gives the constant plus the scaled sum, exactly,
  while the sum is under 2^22. The packer keeps a row's sum of |codes| under 2^15 for that.
- Weight packet (4,096 bytes, 8 output channels): the byte at `(kb, k, n)` is the int8 weight of input
  channel `8 kb + k` for output `n` (a B operand a K block). The bias (fp32) is at byte 3072 and the row
  scale (bf16) at 3328, each `[t][8]`. An FFN group's down columns have row scales of their own.
- LayerNorm packet: gamma as bf16 hi and lo halves at bytes 0 and 768, beta (fp32) at 2048.
- K/V head slot (576 bytes of the output packet): K mantissas `[chunk][64]` at 0, V transposed at 256,
  their exponents at 512 and 544. K blocks run along the head dimension, V blocks along the tokens.
- Output packet: half `h` carries the core's tokens `4h .. 4h + 3`, `[4][384]` fp32.

## Arithmetic

- Projections: int8 weights with one bf16 scale per output row, on `mac_8x8_8x8` with a hi and a lo
  accumulator. `y = bias + sum * scale`.
- Attention: Q, K, V and the probabilities are bfp16 (8-bit mantissas, 8 values share an exponent) on
  `mac_8x8_8x8T`. Softmax runs online in base 2 with a running maximum per row.
- GELU: 128 linear pieces over [-8, 8) on the bf16 input, worst error 8.1e-4. SiLU (Nomic's gate): the
  same form, worst error 1.5e-3.
- Rotary rotation and the gate product: accfloat sums of products of bf16 high and low parts.
- LayerNorm and residuals: fp32, products from bf16 hi/lo halves.

## Measured (Strix Point, Ryzen AI 9 HX PRO 370, Windows 26200, NPU driver 32.0.20102.3930, 2026-11-29)

Cosine of NPU vectors to the publisher FP32 model, weights from the Q8_0 GGUF:

| Model | Texts | Minimum | Mean | Dispatch |
|---|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | 46 (13 to 256 tokens) | 0.99899 | 0.99927 | 1.26 ms |
| BGE-small-en-v1.5 | 43 (13 to 256 tokens) | 0.99966 | 0.99976 | 2.6 to 3.1 ms |
| BGE-small-en-v1.5, two slots | 30 (27 to 512 tokens) | 0.99966 | 0.99974 | 7.9 to 8.5 ms |
| BGE-base-en-v1.5 | 24 (27 to 128 tokens) | 0.99964 | 0.99972 | 6.2 to 7.0 ms |
| BGE-base-en-v1.5, four slots | 26 (27 to 512 tokens) | 0.99947 | 0.99967 | 35.2 to 35.9 ms |
| BGE-large-en-v1.5 | 16 (16 to 128 tokens) | 0.99968 | 0.99973 | 18.9 ms |
| BGE-large-en-v1.5, four slots | 22 (16 to 512 tokens) | 0.99955 | 0.99970 | 101.5 ms |
| nomic-embed-text-v1.5 | 40 (17 to 128 tokens) | 0.99615 | 0.99698 | 8.9 to 9.0 ms |
| nomic-embed-text-v1.5, four slots | 30 (19 to 502 tokens) | 0.99531 | 0.99658 | 44.1 to 44.2 ms |
| nomic-embed-text-v1.5, F16 GGUF | 40 (17 to 128 tokens) | 0.99727 | 0.99783 | 8.9 ms |
| nomic-embed-text-v1.5, F16 GGUF, four slots | 30 (19 to 502 tokens) | 0.99658 | 0.99751 | 44.1 ms |
| gte-multilingual-base | 40 (13 to 128 tokens) | 0.99869 | 0.99922 | 8.5 ms |
| gte-multilingual-base, four slots | 30 (13 to 509 tokens) | 0.99869 | 0.99914 | 43.9 ms |
| gte-multilingual-base, eight slots | 12 (64 to 1,012 tokens) | 0.99889 | 0.99919 | 105.9 ms |
| gte-multilingual-base, sixteen slots | 12 (64 to 2,016 tokens) | 0.99892 | 0.99914 | 286.7 ms |
| nomic-embed-text-v1.5, eight slots | 14 (61 to 1,021 tokens) | 0.99497 | 0.99626 | 105.4 ms |
| nomic-embed-text-v1.5, F16 GGUF, eight slots | 14 (61 to 1,021 tokens) | 0.99637 | 0.99725 | 106.1 ms |
| nomic-embed-text-v1.5, sixteen slots | 12 (61 to 1,955 tokens) | 0.99355 | 0.99572 | 287.4 ms |
| nomic-embed-text-v1.5, F16 GGUF, sixteen slots | 12 (61 to 1,955 tokens) | 0.99526 | 0.99688 | 287.0 ms |

The NPU agrees with the CPU model at cosine 0.99996. The numerical model gave these mean cosines for
MiniLM, one step at a time on 60 texts: int8 row weights 0.99946, int8 activations 0.99701, 16-bit
activations 1.00000, bfp16 attention 0.99988, the GELU table 0.999997.

Weight source: the int8 rows are a second quantization of a Q8_0 GGUF, and Nomic is sensitive to it.
On Nomic texts of about 500 tokens the CPU models gave these minimum cosines: Q8_0 weights with exact
arithmetic 0.99828, int8 rows from the publisher weights 0.99646, int8 rows from the Q8_0 GGUF 0.99526.
An fp64 encoder with the same int8 rows gives the cosine of the full CPU model, so the activation
arithmetic costs nothing there. `pack_gguf.py` accepts F16 and F32 GGUFs for that reason.

GTE has token rows that 8-bit weights do not hold: on a 509-token text, 10 of 509 final states are under
cosine 0.99 to the publisher with the Q8_0 GGUF's own weights and exact arithmetic, and 14 with the int8
rows (the NPU: 15). They are tokens with large state norms. The CLS vector and the sparse output keep
their cosine (sparse: 0.9980 minimum to the publisher at 128 tokens, 0.9984 at 512).

Timing of one MiniLM dispatch with fixed inputs (Arbiter `--measure`): 1.26 to 1.31 ms, against 1.01 to
1.04 ms with every kernel stubbed (`build.py --stub all`). The weight stream is the floor.

Budgets (6 layers): program 14,048 of 16,384 bytes; data memory has 2,188 bytes free (stack 2,304,
broadcast buffers 16,384, tables 4,788). The two-slot graph: program 14,304 bytes, instruction stream
299 KB for 12 layers.

## What did not work

- int8 activations (the ternary design's choice): with the other steps, minimum cosine 0.9939 and mean
  0.9962 to the publisher model. The query, key and value inputs lose the most.
- One score maximum per core: BGE-small has rows 136 log2 units under their core's maximum. Their sums
  fell under the reciprocal's 1e-20 floor and their attention output was lost (minimum cosine 0.9975).
- `aie::max` on fp32 vectors for the row maxima: negative scores are not ordered (cosine 0.1). bf16
  vector maxima are correct.
- Leaving the rounding mode to the first projection: the input LayerNorm of the first dispatch after a
  load then used the reset mode, and that dispatch differed from the next ones.
- Column equalization and calibrated bias correction of the int8 weights: no gain in the numerical model.
- A clipped least-squares row scale for Nomic: its rows peak at 3.4 standard deviations and use the full
  code range, so the relative error stayed 0.77% and the cosine did not change.
- Shortening the B stream from 4,096 to 3,456 bytes in GTE's four-slot graph saved 106 MB of DMA
  reads per dispatch and gave identical responses. Median NPU time stayed within 0.3% of the
  baseline across the three batch sizes. See the BERT production audit.

## Open

- The 8,192-token tier of Nomic and GTE stays on the GEMM route: 64 slots would move about 58 GB a
  dispatch (from the byte counts), which is slower than the GEMM tier.
- Nomic's 2,048-token tier stays on the GEMM route: its int8 rows lose more at long inputs (table above),
  and sixteen slots are only 1.2 times faster there.
- An F16 GGUF of GTE: `convert_gte_gguf.py` writes Q8_0 only.
- Weight rounding that uses calibration activations, for the models that are sensitive to int8 rows.
- The stream holds 640 unused bytes a weight packet, and the K/V come back to all cores (2.4 MB a
  dispatch for MiniLM).
- Pooling on the cores.
