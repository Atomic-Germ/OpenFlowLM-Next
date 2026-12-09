# Speech model verification

Verify the model directory and attention mode in the server startup log. An
older log named `whisper-serve-q8.log` shows a pull of the stock tag's
`model.q4nx`. A filename and an echoed HTTP `model` field cannot establish
which weights ran. Use a GGUF-only directory and request the open engine
explicitly when comparing quants. [Whisper audit](../whisper-v3-turbo.md)

Place an independently recognizable sentence after the encoder-window
boundary and score the *whole* transcript. Both Whisper GGUFs recognized
the last sentence while omitting seven repetitions before it. The FP32 stock
checkpoint made the same omissions within the first window. Compare isolated
utterances, the first full window, and the entire recording before assigning
an error to chunking or quantization. Count the decoder's 448 positions per
window independently of the total number of steps over a long recording.
[Whisper quality fixture](../../../benchmarks/reference/whisper/transcribe.py)

On Linux, check the AIE assembler as well as the Python environment before
exporting. The Whisper IRON build found `xclbinutil` in the system XRT package
but needed `aiebu-asm` from the existing XRT build tree on `PATH`. A resident
worker's first stdout line must be its ready message. Send native initialization
and diagnostic text to stderr so a buffered library print cannot break the handshake.

Whisper's GEMM and attention kernels can share one XRT context using a full
ELF with a configure stream per family. The Linux `aiecc` command needed the
installed Peano path explicitly. The default LLVM lacked the AIE2P target.
Rebuild all streams in one export and compare complete encoder and cross-K/V
buffers before using that path for model measurements.
[Shared encoder validation](../whisper-v3-turbo.md#one-encoder-hardware-context)

Measure RSS at worker readiness and after repeated requests. One- and
two-context Whisper workers had different resident RSS on Linux despite
similar process peaks. The ELF uses device-wide extended BOs, while the
xclbin path uses group-backed host-only BOs. Track total device memory
separately when comparing their memory cost.
[Worker memory measurements](../whisper-v3-turbo.md#resident-worker-memory)

Convert and upload encoder matrices one at a time when the worker can
release the host tiles. Releasing individual tiles after converting the
full encoder still reached the high startup peak. Check the startup
high-water mark separately from steady RSS.
[Whisper staging measurements](../whisper-v3-turbo.md#resident-worker-memory)

Repeat an identical long recording in each resident worker when changing
decoder placement. Compare greedy token IDs and segment timings as well as
word error rate. Whisper's candidate FFN offloads passed one-shot corpus
comparisons and sampled projection checks, then produced different outputs
across repeated requests. The host decoder matched across all eight requests.
[Whisper resident-worker comparison](../whisper-v3-turbo.md#linux-route-comparisons-2026-12-05)


When each decoder step returns a token ID, include the step number in
the readback check. Whisper's separate winner buffer sometimes returned a
previous valid ID with XRT 2.21.75. Changing the read length to eight
bytes or to the whole buffer reproduced the failure. The worker now
reads the decoder's committed history, checks the position and generated
count, and retries a synchronized read if that record has not advanced.
[Whisper resident decoder verification](../whisper-v3-turbo.md#resident-decoder-through-phlegm)

The guarded greedy xclbin can write a fixed-size view of the alignment
ELF's device-wide buffer. Rebuild the ordinary, forced-prefix, repair and
capture streams with the same argument list. Only the capture streams
use the new argument. Compare the old and new score bytes through the
full decoder context and keep the output slot available on timestamp and
EOS steps.
[Whisper guarded alignment capture](../whisper-v3-turbo.md#direct-alignment-capture-in-guarded-greedy-decoding)

For blockwise encoder attention, measure the first key/value tile separately
from subsequent updates. Whisper gained time by initializing each cascade
stage directly from the first tile and releasing input FIFOs after their
last read. The transfer instruction stream and all BF16 outputs stayed
identical. The NPU still spent more than half of the dispatch time above
its transfer-only control.
[Whisper first-tile benchmark](../whisper-v3-turbo.md#flashattention-first-tile-initialization)

Before reducing attention tile sizes or rewriting arithmetic, measure
how much DMA can overlap the next block. Whisper kept its existing
buffers and arithmetic and queued the next Q, K, V and output tasks
before waiting on the preceding output. The matched transfer-only
schedule improved as well. A wider broadcast cut repeated K/V reads
but ran slower with arithmetic, and four outstanding blocks timed out.
[Whisper attention queue measurements](../whisper-v3-turbo.md#queue-the-next-flashattention-block-before-waiting)


Measure active attention and its transfer-only control for each replay
schedule. Retaining a whole Whisper cascade stage's K/V on the memory
tile cut the DDR extent by 59%, with no active speedup. The matched
phase controls identified local softmax and QK as the larger remaining
costs. Reusing dead score scratch for the incoming cascade partial
freed 8 KiB per affected core for another input FIFO slot.
[Whisper attention replay and buffering](../whisper-v3-turbo.md#replay-on-chip-kv-and-double-buffer-local-attention-inputs)

When a projection is near its transfer control, use the DMA schedule to
count repeated weights. Increasing Whisper's activation tile from 64 to
96 rows cut two QKV weight-panel reads per window while retaining double
buffering and the same packed B layout. A 128-row tile with narrower K
chunks increased the transfer floor despite fewer weight-panel reads.
[Whisper projection tiling](../whisper-v3-turbo.md#taller-encoder-projection-tiles)


Use an asymmetric memory-tile FIFO to replay one GEMM weight panel
when a whole projection slice exceeds the memory tile. Whisper FC2
fits a single 320 KiB panel and reuses it for four row groups while
keeping the existing per-core tile and output format. One activation
group per shim task was faster than the two-group variants. The active
FC2 dispatch ended within 0.06 ms of its matching transfer-only schedule.
[Whisper FC2 replay](../whisper-v3-turbo.md#replay-fc2-weight-panels-through-the-memory-tiles)

When a bias epilogue occupies a weight tile, count the activation
transfers independently of the weight transfers. The Whisper FC1
core consumed an unused activation tile alongside each bias tile.
Removing it cut 3.93 MB of repeated reads per dispatch with identical
output. The producer reused its packed normalization stream for the
shorter row stride, and the ELF kept the legacy padded instruction stream.
[Whisper compact FC1](../whisper-v3-turbo.md#skip-the-bias-only-fc1-activation-tile)

Check tile SRAM again after linking a standalone kernel into the
configured ELF. The finer Whisper GELU lookup fit its standalone
image but the full-ELF build exceeded the data region by 704 bytes.
The configuration and its instruction stream both need to link and
pass hardware validation for a table-based epilogue.
[Whisper GELU lookup measurements](../whisper-v3-turbo.md#skip-the-bias-only-fc1-activation-tile)

Use noisy multilingual audio when qualifying an approximate
encoder epilogue. The smaller Whisper GELU lookup reproduced
the clean English error count and passed the HTTP alignment check.
It added four word errors across the noisy German and French
sets. Keep the matched transfer controls and per-clip quality
ledger for both routes.
[Whisper paired corpus](../whisper-v3-turbo.md#skip-the-bias-only-fc1-activation-tile)

Compare a compound transaction with an XRT runlist before changing
the resident weight or scratch layout. The seven-stage Whisper
encoder layer matched all nine intermediate and final buffers
through three successive layers. The whole transaction and cached
runlist captured similar dispatch savings. Both still executed the
configuration writes and alternated the firmware's reset IDs.
[Whisper encoder layer dispatch](../whisper-v3-turbo.md#queue-a-complete-encoder-layer)

Bound the number of XRT command buffers to the commands needed
by one in-flight layer. The Whisper worker hit an XRT buffer
allocation error with persistent per-layer runlists on a long request.
Reset and reuse one list after each completed layer, and keep a
reusable run per operation in that list.
[Whisper worker runlists](../whisper-v3-turbo.md#queue-a-complete-encoder-layer)

For prepacked GEMM weights, apply the same per-microtile transpose
that the emulation wrapper performs before converting to BFP16.
Whisper FC2 passed exact checks on generated weights and the two
end layers' checkpoint weights. The weight operand shrank by
44%, while the repeated activation reads kept the active dispatch
gain near 2%.
[Whisper native weight transfer](../whisper-v3-turbo.md#prepack-fc2-weights-in-the-native-block-float-format)

Before combining decoder kernels, count every dispatch and calculate the
DMA extent at typical prefix lengths. Whisper's self- and cross-attention
streams shared a static image and used separate instruction streams for
448 and 1,504 cache rows. The self stream transferred 448 rows even on the
first step. Projection, attention and intermediate-buffer boundaries
together made the combined decoder slower than the host baseline.
[Whisper decoder placement and traffic](../whisper-v3-turbo.md#npu-only-inference)

Measure context switches by replaying the same layer arithmetic with the
same number of dispatches on separate contexts and one shared image.
Then coalesce the shared-image calls. The fixed-position Whisper decoder
probe used four columns each for projection and attention to fit both
families on one static image. It passed intermediate buffers between the
kernels and isolated the context gain from the dispatch gain.
[Whisper static decoder layer](../whisper-v3-turbo.md#static-decoder-layer-experiment)

Use a DMA-only build with byte-identical instruction streams to bound a
resident decoder schedule. Whisper's four-layer body already took
4.58–5.08 ms without model arithmetic on the selected route. The CPU
step including vocabulary took 3.89 ms. Wider weight streaming, native
packed weights and cache traffic determine whether this implementation
can reach that time.
[Whisper persistent decoder and DMA floor](../whisper-v3-turbo.md#persistent-decoder-body-and-dma-floor)

Retain both the expanded-weight control and the matched DMA-only stream
when introducing a packed layout. Native Q4_K reduced Whisper's decoder
projection traffic by 44 MB per step. Its first compute implementation
was still roughly level with the expanded image, and the independent
chained decoder check still exceeded the error gate.
[Whisper native packed decoder projections](../whisper-v3-turbo.md#native-packed-decoder-projections)

Measure the quantized cache representation separately from the attention
arithmetic. In Whisper, expanding INT8 K/V into BF16 scratch cost more time
than the smaller transfer saved. Direct integer matrix tiles with per-frame
scales reduced both step time and cache error. Compare FP64 attention using
the same quantized cache to isolate arithmetic error, then compare the
quantized and original caches with the same queries. Keep the full chained
reference as a separate gate.
[Whisper packed cross-attention cache](../whisper-v3-turbo.md#packed-cross-attention-cache)

Share shim channels across serialized phases when each phase can use the
array's width. Whisper maps its projections and attention to separate
core rows and routes both through the same shim using packet IDs. Automatic
ObjectFifo placement requested separate shim DMA channels for both phases.
Use one logical shim object per physical column with explicit packet flows
and keep the original cache and arithmetic references for comparison.
[Whisper eight-column decoder](../whisper-v3-turbo.md#eight-column-persistent-decoder)

Compare native vocabulary arithmetic with a DMA-only image before
changing the weight format. Whisper's original Q6_K weights removed
20.27 MB per step, and two compute cores behind each memory stream
brought their scoring to within 1% of the matched floor. Preserve FP32
activations if the vocabulary margin is small. Rounding the head input
to BF16 changed a sampled winner even when the matrix arithmetic agreed
with the reference at those same inputs.
[Whisper native vocabulary scoring](../whisper-v3-turbo.md#native-q6_k-vocabulary-scoring)

Compare the complete fused step with DMA-only instructions before
assigning its cost to one operation. Whisper's combined body and native
head approach the CPU's full-step latency in their DMA-only build.
Retain an original-cache numerical oracle when reducing attention
traffic. Direct FP32 projection preparation cleared the FP64 layer gate
against the same packed cache, while the original BF16-cache reference
still exposed two raw vocabulary winner differences.
[Whisper combined decoder step](../whisper-v3-turbo.md#combined-decoder-step)

Treat heavily quantized vocabulary scores as shortlists and measure
native-winner recall on captured decoder states. Whisper's 2-bit affine
read cut vocabulary traffic by more than half, yet its combined dispatch
still took 1.29× its matching DMA-only control. Each approximate head
changed sampled winners. Compare the rank of the native winner with
generation masks applied and measure the native rescore separately.
[Whisper compact vocabulary shortlists](../whisper-v3-turbo.md#compact-vocabulary-shortlists)

Preserve packet headers when feeding device-generated control words
back into a shim's TileControl port. In the integrated Whisper image,
the address words were correct and the descriptor retained its initial
offset with the header stripped. Chain the input transfers and wait for
their dependent result. The earlier per-input completion waits stalled
position 256 in the combined replay.
[Whisper native refinement](../whisper-v3-turbo.md#compact-vocabulary-shortlists)

Measure the global merge and the refinement input schedule separately.
Maintaining an ordered list of distinct blocks in one pass saved about
0.18 ms per Whisper decoder step in warmed paired trials. Moving the
native activation reads before the compact head did not reproduce a gain
over the faster merge on its own. Check all 448 positions against the
native FP64 winners before timing a new selection schedule.
[Whisper compact vocabulary shortlists](../whisper-v3-turbo.md#compact-vocabulary-shortlists)

Check that a memory-tile ring can overlap the existing phase barriers.
A 16-entry projection weight FIFO added about 0.4 ms to Whisper with
identical instructions. Issuing future projection tasks ahead of their
predecessor's output wait stalled the tested schedule. The complete
decoder's matching DMA-only route includes the compact vocabulary pass
and the native fetch and reduction transfers.
[Whisper compact vocabulary shortlists](../whisper-v3-turbo.md#compact-vocabulary-shortlists)

Start every native scoring column before waiting for result tokens.
Grouping the fetches left the decoder workspace bit identical and
saved a paired median of 0.14 ms at position 448. Check a second
encoder recording before narrowing a shortlist. Eight blocks retained
all 448 winners on the first capture and missed two on the second.
[Whisper compact vocabulary shortlists](../whisper-v3-turbo.md#compact-vocabulary-shortlists)

Separate native timestamp quality from raw shortlist recall. The
timestamp rule depends on all eligible timestamp logits even when
none wins raw argmax. Whisper scores the timestamp and control range
in parallel behind the compact text head, then evaluates the greedy
policy on the device. Compare the masked full-vocabulary oracle,
the recurrent history and the actual EOT positions.
[Whisper resident greedy decoding](../whisper-v3-turbo.md#resident-greedy-timestamped-decoding)

Keep a GEMM bias in FP32 when merging the encoder FFN activation into its
producer. Carrying bias as BF16 terms in the matrix reduction missed
Whisper's numerical gate. A separate FP32 bias tile used the existing
weight DMA channel, and the core added bias after accumulation and wrote
BF16 GELU results directly into the buffer for the down projection.
Check the whole encoder after passing isolated FFNs. In Whisper, each
isolated block stayed near the BF16 reference, while the final encoder and
cross-K/V activations differed by roughly 0.12 and 0.09 relative L2. The
polynomial's tested transcripts still matched. Track the additional ELF
configuration calls alongside host transfer savings.
[Whisper encoder FC1 evidence](../whisper-v3-turbo.md#encoder-fc1-with-on-device-gelu)

When a row kernel writes into the next GEMM's input BO, keep the
producer's row width fixed and use DDR output strides for the consumer's
padding. The same Whisper normalization program wrote packed rows for
QKV and strided rows for fused FC1. It was 1.32× its matched DMA floor.
Its encoder schedule added 98 configure calls per window, so the
kernel-only result and the full-encoder timing answer different questions.
[Whisper residual and normalization evidence](../whisper-v3-turbo.md#device-resident-encoder-residuals-and-normalization)

Use a strided shim drain when a tile already emits attention rows in FIFO
order. Whisper's two attention schedules shared a static image while the
row-major schedule wrote straight into the next projection's input. Clear
padded queries in the producing core so the consumer sees the same zero
rows as the host scatter. Compare a full encoder capture as well as the
layout probe when a device bias-and-round pass replaces host arithmetic.
[Whisper attention layout evidence](../whisper-v3-turbo.md#device-resident-encoder-attention-layout)

Keep the DMA schedule fixed while changing FlashAttention's arithmetic.
Whisper initialized its QK accumulators directly and summed the BF16
exponent vectors from registers. Both changes preserved the
output bits. The combined dispatch still took 2.52× its transfer
control, leaving room in the attention path.
[Whisper attention floor](../whisper-v3-turbo.md#device-resident-encoder-attention-layout)

For stride-two convolution, reuse the activated odd frame for the
next output's left tap. Whisper's Conv1 stream rounded the frame
once to BF16, stored it in tile memory and reused it in the next
Conv2 input. Explicitly seed the left tap at each tile boundary and
clear the padded output. Test the independent stem reference, full
encoder capture and corpus together. Small activation differences
can accumulate by the end of the encoder.
[Whisper stem evidence](../whisper-v3-turbo.md#device-resident-convolution-stem)

Keep exact half-integer choices when replacing a cache quantizer's
division with a reciprocal. Whisper compared against the neighboring
half steps by multiplying the BF16 scale and checked the parity of the
candidate code. Test caches made from both real encoder output and
signed ties. Compare the complete output record, including the scale
header, key and value tile order, and padded frames.
[Whisper cross-cache evidence](../whisper-v3-turbo.md#device-resident-cross-attention-cache)

Verify spectral cancellation with low-energy and window-edge signals
before reusing a model's GEMM precision for its audio frontend. Whisper's
BFP16 emulation spoiled log-mel bins that survived a three-term BF16
DFT in one GEMM. Compare the complete frontend with an independent
reference, including padding, the global dynamic-range floor, and
the first convolution's tap ordering.
[Whisper device frontend](../whisper-v3-turbo.md#device-resident-audio-frontend)

Pair changes in the block encoder with byte-identical transfer
controls. Whisper's QKV and FC2 were already close to their current
transfer schedules. Contiguous per-output-slice weights helped both
in standalone tests, while a third outstanding DMA group stalled at
production shape. Pretransposing attention keys preserved the output
bits but did not improve the attention dispatch.
[Whisper projection controls](../whisper-v3-turbo.md#encoder-projection-transfer-controls)

Measure whole softmax phases before altering GEMM arithmetic.
Whisper found more time in softmax and rescaling than in either
attention matmul. Reducing the row maxima as QK emitted the scores
saved a local-memory pass. The last padded block still needed
its maximum computed after masking. A longer key tile reduced
the online update count but increased query DMA and ran slower.
[Whisper attention phase controls](../whisper-v3-turbo.md#flashattention-phase-controls-and-fused-score-maximum)

Verify forced embeddings separately from generated text. For
Whisper's prompt tokens, the shorter vocabulary schedule still
intermittently fetched an empty embedding slab through its
dynamic address chain. Relocating the known tied-weight and
position offsets in the instruction stream retained the same
XCLBIN and matched independent GGUF embeddings across all
prompt cache extents.
[Whisper prompt conditioning](../whisper-v3-turbo.md#resident-greedy-prompt-conditioning)

Check the output of dynamic-address DMA before advancing the
autoregressive decoder. The Whisper worker found that an empty
slab contributed the position vector alone. An embedding-only
tail with direct relocations recovered the exact row on the
same context. The guard uses an invariant verified across
the packed GGUF. Inject the observed error and compare both
the intermediate embedding and the final cache before relying on
successful transcription alone.
[Whisper embedding recovery](../whisper-v3-turbo.md#resident-embedding-integrity-and-recovery)

Use the attention dispatch that predicts the text token when
capturing word alignment rows. Whisper reuses the cache return
channels to capture only the requested QK heads. A per-head
probability calculation overfilled program memory. Raw scores
and a vector output reciprocal fit at the faster compiler level.
Check the 30-second window shift and long aligned audio as well
as standalone score precision.
[Resident word timestamps](../whisper-v3-turbo.md#resident-decoder-attention-for-word-timestamps)

Group DTW cells by anti-diagonal to vectorize the recurrence
without changing predecessor order. Whisper stored path chunks
in DDR and consumed the chunks backwards for device traceback.
For the median filter, use neighboring aligned vectors and
explicit lane shifts. An unaligned left halo produced
three incorrect lanes per vector despite the correct scalar
reference. Verify ties, narrow segments and the full context.
[Device word timestamp postprocessing](../whisper-v3-turbo.md#device-postprocessing-for-word-timestamps)

Check the full vocabulary mass when moving sampling or
adaptive confidence onto the device. Greedy shortlist coverage
cannot prove either probability. Whisper kept the sampled and
untempered masses separately, checked the raw SOT no-speech
probability, and searched from the nearer CDF end. Per-vector
block sums avoided a Peano vector liveness failure.
[Dense Whisper probability evidence](../whisper-v3-turbo.md#dense-probability-and-sampled-decoder-prototype)

Profile ELF reconfiguration separately when the decoder alternates
kernel families on every token. The sampled Whisper worker uses a
shared context, but changed the configuration 1,229 times on the
long aligned request. The selector can use the free core row 5
in the dense decoder. Route its replies over the second shim DMA
channel to keep the routing within the array switch limits. Seed
cross-attention geometry when replaying an encoder cross-K/V capture.
The capture buffer itself initializes those header bytes with a
sentinel. [Fused Phlegm evidence](../whisper-v3-turbo.md#fused-sampling-and-forced-prefixes-through-phlegm)

A one-family ELF still needs two alternating reset IDs. The same
empty PDI supplies both IDs. Restore the fused sampled Whisper
configuration when it resumes after the encoder's separate hardware
context. On the tested XRT stack, reusing the saved family name after
a context switch stalled the next decoder dispatch. Per-window
configuration preserved the benefit of fusing token embedding.
[Single-dispatch evidence](../whisper-v3-turbo.md#embedding-in-the-sampled-decoder-dispatch)

Share the capture BO across decoder and alignment ELF contexts
using 4 KiB-aligned views. Whisper drains a candidate row to the
current slot and advances it only on a text token. Keep the
captured head rows at their native stride and adjust the softmax
DMA instead of copying the matrix. The device DTW transpose uses
eight-token DMA stripes and drains them before traversal, within
one static image. Check ties and the largest 448 × 1,500 layout.
[Device alignment buffers](../whisper-v3-turbo.md#device-to-device-alignment-buffers)

Measure native weight packing and memory-tile panel replay separately
and together. Whisper's fused QKV projection preserved the MAC's
BF16-to-BFP16 rounding and replayed each weight panel across four row
groups. Packing and replay together saved 35.48 MB of scheduled DDR
weight reads per layer and shortened the matched real-weight probe.
Verify the packed bias tile and the head-major output, including the
padded query rows. [Whisper QKV panel replay](../whisper-v3-turbo.md#replay-native-qkv-weight-panels-on-the-memory-tile)

When an attention rescale starts and ends in BF16, capture its whole
input domain to verify an exact lookup. Whisper's full table overflowed
tile data memory. A compile-time table for the common range and the
original vector polynomial for larger differences fit with the existing
stack and DMA schedule. [Whisper attention rescale](../whisper-v3-turbo.md#replace-the-common-attention-rescale-polynomial-with-an-exact-lookup)

When prepacking attention inputs for the matrix unit, lay out both
operand blocks for each MAC step next to each other. Whisper's
strided packed loads lowered the transfer floor and increased active
time. Contiguous pairs improved active QK. A separate NPU repacker
used most of the saving, so the projection writes the packed payload
into its existing DMA layout and the attention shim skips padding.
When both formats share one encoder ELF, give their generated AIE
objects distinct entry-point names. The composer otherwise sees
different bytes under the same object filename and rejects the image.
[Whisper packed Q and K](../whisper-v3-turbo.md#feed-packed-q-and-k-directly-from-the-encoder-projection)

Measure native activation packing together with the matmul it feeds.
Whisper FC1 rereads each activation panel for 20 output panels. A
single NPU conversion per layer lets those reads and the weight reads
use the smaller block-float format. Lay out both operands in the MAC's
consumption order and compare the entire BF16 output against the
previous fused bias and GELU stream. A standalone weight conversion
gave much less speedup than packing both operands.
[Whisper native FC1 operands](../whisper-v3-turbo.md#use-native-block-float-operands-for-encoder-fc1)

When a downstream GEMM already accepts native tiles, have the preceding
epilogue write its operand layout directly. Whisper paired adjacent
shim column outputs inside each 16-row group. This retained the BF16
rounding step before native packing and eliminated a separate packing
dispatch. Version the manifest when the epilogue changes its transport
type so earlier workers can refuse the incompatible layout.
[Whisper native FC2 handoff](../whisper-v3-turbo.md#feed-native-block-float-activations-to-encoder-fc2)

Measure the bias and activation epilogue separately from a projection's
matrix work. In Whisper FC1 the epilogue dominated even after reducing
scheduled transfers. Evaluating the two halves of a packed output
block in the same Horner loop gave the compiler independent accumulators
and preserved the order of operations in each half.
[Whisper paired GELU](../whisper-v3-turbo.md#evaluate-the-two-packed-gelu-halves-together)

Inspect the linked call stack when fewer arithmetic operations add
live vector constants. Whisper's piecewise GELU saved Horner steps,
and the first compiled epilogues overflowed the allocated stack. A
centered three-interval fit met the budget and still ran slower than
paired Horner. Combining quadratic coefficients into one table fetch
also failed to reach the qualified polynomial's latency.
[Whisper paired GELU](../whisper-v3-turbo.md#evaluate-the-two-packed-gelu-halves-together)

For AIE2P integer slope and offset lookups, test bank layout with
distinct markers in each slot before timing real weights. Whisper's
integer API and intrinsic agreed on the wrong addresses with 16-byte
duplicates. The per-lane address probe showed 32-byte duplicates for
the int16 coefficient pair. The corrected Q12 table matched the
independent reference at every coordinate.
[Whisper integer GELU](../whisper-v3-turbo.md#interpolate-gelu-with-an-integer-slope-and-offset)

Profile configuration loading when adding static kernel data. The same
Whisper GELU table that saved 0.22 ms in a standalone dispatch added
0.38 ms to FC1 configuration. Over 160 layer dispatches, its Phlegm
encoder time increased by 0.03 s. The full quality corpus also caught
small transcript regressions that the layer probes missed.
[Whisper GELU package comparison](../whisper-v3-turbo.md#interpolate-gelu-with-an-integer-slope-and-offset)

Probe fixed-point shifts after multiplication with inputs between table
knots. The AIE2P accumulator-to-vector path discarded the requested shift
when an `acc32` product was read back as `int32_t`. Knot-only inputs hid the
failure because their interpolation terms were zero. Widening the products
to `acc64` made the shifts and rounded output agree with the independent
oracle. The `int32` paired lookup also returned identical packed FC1 output
when both base pointers addressed a single table with 32-byte block copies.
[Whisper quadratic GELU](../whisper-v3-turbo.md#evaluate-a-compact-integer-quadratic-for-gelu)

Pin finite task descriptor IDs when they share an array with static
input DMA. Whisper's shared feed-forward worker initially assigned an
active core descriptor to the output task. Its second memory-tile
channel also needed descriptors from the odd-channel bank. The current
toolchain accepts the IDs as compile-time attributes on the descriptor
and uses them for queue starts. To fit both projections' double buffers,
reuse the part of the weight or activation pool that the active phase
has already finished using.
[Whisper shared feed-forward program](../whisper-v3-turbo.md#run-native-fc1-and-fc2-from-one-resident-program)

Keep the BF16 round before block-float conversion when comparing
against the qualified Whisper FC1 handoff. Feeding the same FP32 sums
straight into the BFP converter changed about one million packed bytes
per real-weight fixture. Precomputing the constant first Horner split
preserved the same output bytes and avoided a repeated split.
[Whisper GELU epilogue](../whisper-v3-turbo.md#precompute-the-first-paired-gelu-split)

Count the caller's stack alongside the GELU function frame when widening
the recurrence. Whisper's four-chain schedules kept the same packed
values and ran slower. Changing the stack reservation moved placed
buffers and changed the transfer instructions, so the larger-stack
comparison rebuilt its active and transfer controls with the same
allocation. [Whisper four-chain GELU](../whisper-v3-turbo.md#interleave-four-gelu-recurrence-chains)

Measure activation reuse in the full encoder. Whisper's paired FC2
panels reduced scheduled FFN DDR traffic by 21% and lowered the matched
transfer floor. Separate panel updates still paid core compute and
wait costs, and the Phlegm encoder became 28 ms slower. Chunking the
weight transfers preserved output bytes and left active time unchanged
within the run's spread.
[Whisper paired FC2 measurements](../whisper-v3-turbo.md#reuse-fc2-activation-reads-across-output-panels)

Keep the FC2 panel order when replaying activations through a neighboring
memory tile. Changing the order stalled even the transfer-only image.
Check buffer aliases in both tiles because the primary tile's alternate
result slot overlapped the cache. The four-stream layout saved 8.85 MB
of DDR reads per layer, lowered its matched transfer time, and increased
active time. Use a result-slot control to isolate the buffering cost.
[Whisper ordered FC2 replay](../whisper-v3-turbo.md#preserve-the-fc2-panel-order-during-activation-replay)

Count live accumulators before widening a matrix tile. Whisper's fused
FC2 panel updates kept eight 64-lane FP32 accumulators live and spilled
to the core stack. Interleaving weights at model load saved a core copy
and still took 5.10 ms against 4.06 ms for the original FFN. A one-row
tile preserved output bytes and traded fewer accumulator spills for
more B reads. It took 4.74 ms against the same 1.98 ms paired transfer
floor. The fixture uses native packed row pairs, so a one-row schedule
must account for the other row's record at each K step.
[Whisper fused FC2 measurements](../whisper-v3-turbo.md#share-fc2-core-loads-across-paired-output-panels)

When retaining accumulators across K blocks, budget DMA buffers for
future blocks as well as those the core is consuming. Whisper's
two-slot paired K kernel was 15.3% slower. In-place GELU packing
freed the projection scratch for two additional A/B slots. A single
free and ready count per input ring fit the 16-lock limit. Four slots
cut paired active time by 9.6% versus in-place GELU alone while
transfer timing stayed similar. All four variants used real-weight
byte-parity fixtures.
[Whisper paired K measurements](../whisper-v3-turbo.md#reuse-projection-accumulators-across-consecutive-k-blocks)

For a distributed inverse CDF, derive the same random quantile on each
tile from a shared key and counter. Form the lower and upper tails
before rounding either to FP32. Tests that deliberately put the draw
near both endpoints catch false argmax fallbacks hidden by average
sampling quality. The packaged Whisper selector also confirms that the
marked decoder actually used the device draw.
[Whisper sampling draw](../whisper-v3-turbo.md#generate-sampled-quantiles-on-the-npu)

Compare adaptive compression with the compressor actually linked by
the application. zlib-compatible encoders can return different lengths
for the same text. Whisper's device counter preserves the reference
lazy matching and Huffman rules while accumulating bit lengths. Use the
tokenizer's byte limit to size the core buffers and test malformed UTF-8
across token boundaries before trusting the compression threshold.
[Whisper adaptive retry policy](../whisper-v3-turbo.md#evaluate-the-adaptive-retry-policy-on-the-device)

Bind the sampled selector's output to position slices when another
device phase needs the same metadata. Whisper's adaptive retry stage
uses the same selector output the worker reads for token metadata.
Bounded strided DMA gathers only the token ID, chosen log probability
and no-speech fields. Track the real start-of-transcript position
separately from any language-identification probe and match rounding
and accumulation order at retry boundaries.
[Whisper adaptive scores](../whisper-v3-turbo.md#gather-adaptive-scores-from-the-sampler-output)

Embed immutable per-position controls in the position table when the
worker already binds a position slice for each step. The sampled
Whisper streams read their self-attention geometry from that slice,
removing four host cache-header uploads per token while keeping the
same device payload and packet framing.
[Whisper position geometry](../whisper-v3-turbo.md#stage-sampled-self-attention-geometry-with-the-position-table)

A selector with four incoming DMA phases always returns to the same
ping-pong slot at the start of each token. Using fixed slots freed
enough AIE program memory for Whisper's timestamp and RNG recurrence.
Compare whole attempts inside one hardware context when validating
tile-local state. Switching to a reference xclbin mid-attempt can
replace that state.
[Whisper sampled history](../whisper-v3-turbo.md#keep-sampled-timestamp-history-and-draw-counters-in-the-selector)

Use the selected-token record directly as the input to a device
embedding lookup. The Whisper probe passed the sampler BO across
dispatches before any host token read. It fetched the native slab with
the existing shim control bounce and retained the greedy decoder's
embedding arithmetic. An in-place position and activation buffer uses
one DMA release credit, returned only after the output is drained.
[Whisper device-selected embedding](../whisper-v3-turbo.md#device-selected-sampled-embedding-lookup)

Recompute the odd parity bit in a shim TileControl header whenever the
register address or the payload length changes. The fused sampled
embedding probe moved the queue command from register `0x1d21c` to
`0x1d214`. Copying the original header's high bit caused a timeout even
with a host-addressed slab. Clearing that bit restored the queue write
and the matching device-addressed lookup. A host-enqueued descriptor
with the same slab and DMA channel isolated the control word from
embedding arithmetic.
[Whisper device-selected embedding](../whisper-v3-turbo.md#device-selected-sampled-embedding-lookup)

Sampled decode can share a submission across two adjacent positions
when the second embedding uses the first selection device record. Keep
both raw attention rows and compact only the case where the first
selection is a timestamp and the second is text. A memory-tile DMA copy
keeps the compact alignment layout without a host read. Consume only
results through the first EOT and advance the next attempt's counter by
the number of consumed samples. A single submission after timestamps
avoided extra EOT work on Whisper's long recording.
[Whisper paired continuations](../whisper-v3-turbo.md#run-two-sampled-continuations-in-one-dispatch)

An activation buffer can span two adjacent AIE memory tiles while its
consumers keep one DMA channel. Chain a local and a neighboring buffer
descriptor on the same memory-tile DMA and give each half its own pair of
locks. Whisper FC1 used this to eliminate a second DDR weight read. The
transfer control saved 3% by paired ratio and removed 29% of the DDR
payload. The memory-tile streams still serve the same volume to the
cores. [Whisper adjacent-tile replay](../whisper-v3-turbo.md#replay-native-fc1-activations-from-adjacent-memory-tiles)

Keep quantized row groups that share a packed weight byte in one
loop when program and register budgets permit. The Whisper Q2 head
kept four independent integer accumulators and reused both operand
loads at each step. The ordinary, alignment and repair streams
retained byte-identical DMA schedules and token outputs.
[Whisper Q2 load reuse](../whisper-v3-turbo.md#share-packed-q2-loads-across-vocabulary-row-groups)

Measure a decoder's matched schedule and a continuous DDR stream on
the same boot. Whisper's complete transfer schedule was 13% above
the continuous-stream estimate. Replaying its production phases with
captured inputs identified cross-attention as the largest remaining
compute cost at both short and full context. Sharing activation loads
across pairs of output tiles saved work. Sharing the online softmax
code fitted both attention routines within the core's program budget.
[Whisper decoder traffic](../whisper-v3-turbo.md#measure-projection-cache-and-vocabulary-traffic-separately) · [Whisper attention load reuse](../whisper-v3-turbo.md#share-activation-loads-in-decoder-matrix-attention)

Finish on TLAST lets a core DMA receive short metadata and full weight
records on the same channel. A shim descriptor can repeat the full
record and emit one boundary per repetition. Compare against the same
packet schedule with padded metadata to measure the added framing cost.
Whisper's packet split took about 0.02 ms per token, using much of the
gain from reading 2.31 MB fewer bytes. [Whisper projection headers](../whisper-v3-turbo.md#shorten-decoder-projection-headers-on-the-weight-dma-channel)

Measure the busiest column and the number of DMA records when narrowing
a projection band. Whisper's 64-row bands reduced the largest output
projection transfer per column by 28%. The 32-row bands made the
distribution even and increased active time. Preserve K-group order
when retiling quantized weights and update the header's record count
for each weight type. Keep the projection variant paired with its
activation-table format through export. Whisper's greedy route uses
integer minima, and the sampled route uses BF16 split sums and
floating-point accumulation. Sharing the wrong projection object
across the routes still produced finite logits and valid draws.
[Whisper projection bands](../whisper-v3-turbo.md#balance-decoder-projections-with-narrower-row-bands)

Check the release's graph as well as its tensor types when choosing an
independent reference. Fluid Speech Pro's GGUF follows the Parakeet TDT
layout and omits its additional post-subsampling block. Match the GGUF
against the publisher's C++ runtime and use NeMo separately to quantify
the full model's accuracy on noisy speech. [FluidVoice release notes](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-gguf)
