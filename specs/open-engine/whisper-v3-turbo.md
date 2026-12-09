# Whisper large v3 turbo in Phlegm

**Status: draft.** The native worker loads one Whisper-architecture GGUF, the generation configuration and the exported GEMM and FlashAttention images. Phlegm loads the tokenizer, decodes uploaded media with FFmpeg, and keeps the worker resident across requests.

## Run, serve and benchmark

The model directory contains `model.gguf`, `config.json`,
`generation_config.json` and `tokenizer.json`. With the IRON toolchain
active and XRT installed, build the worker from
the open-kernels checkout. [Kernel toolchain setup](../../open_kernels/harness/README.md)

```sh
cmake -S src/open_whisper/resident -B build/whisper -DCMAKE_BUILD_TYPE=Release
cmake --build build/whisper --target phlegm-whisper-worker
```

Export the resident package to `MODEL_DIR/open_kernels` to select the NPU
frontend, encoder, decoders and alignment by default.
[Resident export command](#resident-package-selects-device-inference-by-default)
In the Phlegm checkout, build the CLI with
`cargo build --release -p phlegm-cli`. Install the worker next to the
CLI or supply `--asr-worker PATH`. The CLI uses FFmpeg. It finds the
export under `MODEL_DIR/open_kernels` or uses `--kernels DIR`.

```sh
phlegm run --asr-model MODEL_DIR --audio clip.wav
phlegm serve --asr-model MODEL_DIR --asr-model-name whisper-v3-turbo --port 52749
curl http://127.0.0.1:52749/v1/audio/transcriptions -F model=whisper-v3-turbo -F file=@clip.wav
phlegm bench transcribe --asr-model MODEL_DIR --audio clip.wav --runs 3
```

The transcription endpoint accepts multipart `file`, `model`, optional `language`, `prompt` and `temperature`, and `response_format=json|text|srt|vtt|verbose_json`. Omitting `temperature` uses greedy decoding. Pass `temperature=0` for adaptive decoding or a positive value up to 1 for fixed-temperature sampling. `phlegm run` accepts the same setting through `--temperature`. Use `--prompt` to pass the same text in the CLI or benchmark. The default JSON response contains `text`. Verbose JSON returns the detected or selected language, audio duration and segments. Pass `-F 'timestamp_granularities[]=word'` for aligned words. To request both, also pass `-F 'timestamp_granularities[]=segment'`. The adapter accepts up to 128 MiB of encoded media and one hour of decoded audio. A failed worker is discarded, and the next request starts a replacement.

The server exposes transcription in the audio's original language. OpenAI
documents that Turbo was trained for transcription and returns the original
language even when translation is requested. Subtitle output uses the model's
segment timestamp tokens.
[OpenAI Whisper usage](https://github.com/openai/whisper#command-line-usage)

## Production bar

| Requirement | Implementation status |
|---|---|
| Quant and geometry | Phlegm on Linux validated the published Handy Computer Q4_K_M and OpenFlowLM Q8_0 GGUFs. Q4_K_M is the release candidate. The resident encoder stages QKV, FC1 and FC2 weights as native BFP16 and the remaining GEMM weights as tiled BF16. The resident package uses the guarded greedy and sampled NPU decoders. Older unmarked exports retain the host INT8 decoder route. |
| Block processing and context | Each 30-second window covers 3,000 mel frames, 1,500 encoder positions and up to 448 decoder positions. Timestamp predictions select the next window. The Linux context check with captured cross-K/V consumed all 448 positions, rejected step 449 and reproduced its first logits after reset. |
| Device coverage and performance | Performance remains open. The resident package runs PCM-to-log-mel, the stem, all 32 encoder layers and cross-K/V cache construction on the NPU without decoder environment overrides. Both decoder routes keep inference, token selection and word-alignment arithmetic on the NPU. The sampled selector generates random draws on the NPU from a host-seeded counter. The adaptive policy gathers token pieces and selected scores from device buffers. Sampled self-attention reads immutable geometry from the position table. The sampler retains timestamp history and advances the draw counter on the NPU. The device selects sampled continuation embedding slabs. The host binds forced and initial inputs, seeds attempts, and schedules dispatches and retries. [Device sampling draws](#generate-sampled-quantiles-on-the-npu) · [Device adaptive scores](#gather-adaptive-scores-from-the-sampler-output) The resident retry-score development package took 4.64–4.69 s versus 15.80–16.05 s with 16-thread whisper.cpp on the same recording and source weights. The earlier 64-row development package took 3.37 s versus 8.06 s in a separate comparison. Full-context greedy decoding took 3.06 ms per step versus 2.37 ms for matched transfers. FC1 took 2.43 ms versus 0.95 ms and native FC2 took 1.59 ms versus 1.24 ms for matched transfers. Packed QKV projection is 1.06× its matched transfer floor and encoder attention is about 1.45×. The four-slot FFN reduced its paired active-to-transfer ratio from 1.550× to 1.466× and passed all 146 clips and a forced retry. The long CLI bracket did not show a consistent win, so the four-slot kernel is an [opt-in export](#reuse-projection-accumulators-across-consecutive-k-blocks). [Balanced decoder projections](#balance-decoder-projections-with-narrower-row-bands) · [Paired GELU](#evaluate-the-two-packed-gelu-halves-together) · [Native FC2 handoff](#feed-native-block-float-activations-to-encoder-fc2) · [Guarded alignment](#direct-alignment-capture-in-guarded-greedy-decoding) |
| Speculation | Prompt lookup was rejected. Offline replay would save at most 3 verifier calls across 2,090 Q8_0 positions and 22 across 4,659 Q4_K_M positions. |
| Phlegm run, serve and bench | Linux development build passed CLI, HTTP JSON and plain text, SRT and WebVTT, health and replacement after killing the worker, and `bench transcribe` trial consistency. The development benchmark compares resident NPU and host decoding in the same worker. Both device-resident alignment routes passed the Phlegm HTTP checks. The resident package selects the device route from its manifest. |
| Feature and quality coverage | Language detection, explicit language selection, first-window text prompts and long audio are implemented. SRT and WebVTT use predicted segment boundaries. Verbose JSON exposes opt-in word timings, verified on English, Hindi and Mandarin. Adaptive and fixed-temperature decoding are available. The Linux audit includes a multilingual noise check. The repeat-omission fixture remains a recorded failure. |

## Linux development validation (2026-12-04)

The Linux Strix Halo system used kernel `7.2.15-1-omarchy`, XRT 2.21.75 and
the AMD XDNA plugin 2.21.75. The seven GEMM streams exported into one xclbin,
and FlashAttention used a second context. The build used mlir-aie 1.4.2,
Peano `21.0.0.2026080301+c9c5ecb7`, and the installed XRT `aiebu-asm`.
SHA-256 was `8977447f37684a4b6f87cf89f7d1c7dbeb97ee470a3a40d8e979b5e0ac8d5514`
for GEMM and `6539c43b04e4220e6f49f041efb533702e4aceaea916fb1c9c56167e57a442b6`
for FlashAttention.

The published [OpenFlowLM Q8_0 GGUF](https://huggingface.co/OpenFlowLM/whisper-large-v3-turbo-OpenFLM-GGUF/tree/cb2cd948263b884593570027719bcf5b744b2126)
has SHA-256 `b2e30cc286bc9f3aba4db9099fc7403543497c05ce7100d0d83091ddfd25a183`.
That differs from both earlier Windows fixtures. The Linux worker staged all 131
weight buffers and produced the same 23 text tokens across four requests on the
13-second `Narsil/asr_dummy` clip. With the default host team and explicit NPU
FlashAttention, one warm sample charged 1.313 s to the encoder and 0.172 s to host
decode. The encoder included 0.659 s in GEMM submit/wait, 0.113 s for GEMM input
preparation and synchronization, 0.041 s for GEMM output synchronization, and
0.362 s for attention, of which 0.295 s was submit/wait. Host decode's 28 steps
included 0.131 s in projections and the head, including 0.057 s in the head.
These were correctness runs with a named NPU reservation on a shared machine.
By construction each window issues 131 GEMM and 32 FlashAttention dispatches,
with 64 changes between their contexts. The GEMM input streams submit 898,891,776
bytes per window. The mapped-input trial targets the 880,803,840 bytes prepared
for layer projections. The three stem and final projection inputs use the copy path.

The default GEMM input route and the opt-in `OW_MAPPED_GEMM_INPUT=1` route matched
every FP32 value in the encoder output and cross-attention K/V for the same 13-second
clip. The mapped route writes the layer input directly into the buffer read by the
NPU, retaining the same rounding and device synchronization. The captures have
SHA-256 `09bc2ecddf4bf786c081be82693ec3b056d7a11945c9b7a6edc32732c4bd47d1`
and `f2562108fee40746d83143a78587f1af6886f7b7f3e6c8a3a0f66294a25afe80`.
The decoder used the captured cross-K/V for its 448-position check. The four logit
vectors have SHA-256 `2a1a68a81e29acbcc015d8d712f923ab1df431d8831133002a9fbfe85596ec40`.

The 131 padded GEMM dispatches account for 1.991 trillion floating-point
operations per encoder window, counting a multiply and an add separately.
The logical operands total 899 MB of activations, 1,295 MB of weights and
2,351 MB of outputs per window. The benchmark records each stream's
effective rate using its host-observed dispatch time. Physical DRAM traffic
depends on the tiling and DMA schedule. FlashAttention has its own counters.

The Phlegm companion is based on `8a683ae`. FFmpeg decoded the same public clip
through the CLI and multipart HTTP endpoint. The JSON and plain-text transcripts
matched the CLI, and both subtitle formats reported the predicted 1–13 s segment.
After a forced worker exit `/health` returned HTTP 503. The next transcription
reloaded the model and reproduced the original transcript. Three benchmark trials
matched greedy token IDs. The initial handshake failure on Linux came from native
diagnostics appearing on stdout. The worker and libraries now write diagnostics
to stderr and reserve stdout for protocol messages.

The worker now releases its tiled encoder weights after the device buffers are
staged and allocates scratch only for the chosen host and attention routes. On
the same Q8_0 clip, after one request the Linux process RSS fell from 2,146,684 KiB
to 682,844 KiB, with identical output token IDs. This measures process RSS. Total
device allocation was outside the measurement. Phlegm now passes `--threads`
to the worker's `OW_OMP_THREADS` setting, and the worker reports the effective team
size in its profile. The RSS comparison used eight threads for both workers.
The updated Phlegm benchmark reported eight effective threads in every trial.
The RSS report SHA-256 is `0d7032ac92d6fbda0e17028e18c8233319b31bd4252f57ed347ef66da1a64293`.

The published Q8_0 route scored 48 word errors in 1,150 reference words (4.17% WER)
over the 73 clean English clips through the Phlegm API. A 123.350 s concatenation
of distinct clips scored 16 errors in 269 words (5.95% WER). The repeat-stress
clip retained the correct tail and made 30 errors, against eight for its constituent
utterances transcribed individually at the same multiplicity. The retained fixture
is a known failure. [LibriSpeech fixture source](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean)

The long recording, short corpus and repeat fixture produced 2,090 greedy positions
with timestamps and end tokens included. A two-token suffix search proposed 36
tokens and accepted three. Even a verifier costing one plain decode step would
avoid at most three calls (0.14% of decode), before verification and lookup overhead.

Reports and traces are under `.plans/whisper-production-bar/build/` in the experiment
checkout. SHA-256 is `3f9deeddeee4c2e3b80ba4d9025aab89a51bea0d5f19353aff6d8233f705603c`
for `phlegm-corpus.json` and `945821d2bdc25acbbed30b1cdd6b30674e668293475f2c8641f275d4eaded090`
for `phlegm-long-quality.json`. The HTTP measurement on the shared machine is quality
and smoke evidence.

After the memory and thread-setting changes, each of the 73 transcripts, the
repeat-stress transcript, and the 123.350 s transcript matched the earlier
Phlegm results exactly. On the public Hindi fixture, automatic language detection
and explicit `hi` produced identical Devanagari output. The updated corpus report
SHA-256 is `1e0edec3e4a39fd7870d2d31137d1fb86dcbed0933401be9a8c92b220642c2c7`.
[Hindi fixture](https://huggingface.co/datasets/Narsil/asr_dummy/blob/8d141c8/hindi.ogg)

The text prompt applies to the first window with nonzero PCM and accepts up to
223 ordinary tokens. Automatic language detection scores an unconditioned start token before
the worker resets and consumes the prompt. The CLI and HTTP paths produced
identical text for the English prompt fixture, including with automatic and
explicit English. That fixture also matched the unprompted transcript. The
decoder profile recorded all 12 prompt tokens, and the 223-token boundary passed
on a 123.350 s clip spanning five windows. The HTTP adapter rejected 224 tokens
and special token strings. Blank prompts reproduced the unprompted output. The
report SHA-256 is `859b040d5d38c2dadc32c9c3d07f9a67244c4074ccffda275b6630c26fe8174b`.
[OpenAI Whisper transcription reference](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)

In two Q4_K_M requests through the one-context Phlegm server, prompts containing
the names Kaliko and Irolg changed the transcripts to the reference spellings.
The prompt-effects report SHA-256 is
`24603343d6a40963d15fb29a862000c66e694bb4366846704e486f73774994d3`.

The greedy Q4_K_M worker previously returned “Thank you.” for 1 s and 30 s
of digital silence. The worker now skips complete PCM windows whose samples
are all zero. The native path consumed 65 s of silence with zero decoder
steps and the HTTP endpoint returned empty text for both silence fixtures.
Prepending 30 s of silence to speech preserved the prompted tokens, and
each segment moved by exactly 480,000 samples. The report SHA-256 is
`1f349e9425b92af800380400ad20c6f668ee089caefe4aaf8583ebf1d8a152e7`.

The published Q4_K_M checkpoint is 536,069,696 bytes and has SHA-256
`c6e172d0074f0fa9440b88247854b50643cd4bb58b8515c797bbed16d858c7df`.
Unsloth's Whisper repository ships an F16 whisper.cpp GGML file. The worker loads
Whisper GGUF. [Published Handy Computer Q4_K_M](https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf/blob/18ada752005f5fddef499256f9a458d0b37a203a/whisper-large-v3-turbo-Q4_K_M.gguf)
[Unsloth publication](https://huggingface.co/unslothai/whisper-large-v3-turbo-GGUF)

The Q4_K_M and Q8_0 model directories use identical architecture,
generation and tokenizer files. The bytes match OpenAI's published
Whisper Large V3 Turbo revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`.
[Pinned OpenAI files](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9)

| Model directory file | SHA-256 |
|---|---|
| `config.json` | `c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a` |
| `generation_config.json` | `cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c` |
| `tokenizer.json` | `297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd` |

The multilingual check used 12 fixed MINDS-14 telephone clips per language,
tested in the original form and with seeded additive white noise at 15 dB SNR.
The locale was explicit. The two WAVs per clip used a common gain to avoid
clipping. The report records the dataset, selected rows and waveform hashes.
[Pinned MINDS-14 dataset](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33)

| Language | Q8_0 original | Q8_0 with noise | Q4_K_M original | Q4_K_M with noise |
| --- | ---: | ---: | ---: | ---: |
| German | 35/256 (13.67%) | 39/256 (15.23%) | 32/256 (12.50%) | 37/256 (14.45%) |
| Spanish | 46/222 (20.72%) | 46/222 (20.72%) | 45/222 (20.27%) | 49/222 (22.07%) |
| French | 51/195 (26.15%) | 57/195 (29.23%) | 53/195 (27.18%) | 56/195 (28.72%) |

On the same English inputs, Q4_K_M scored 51/1,150 (4.43%) on the short
clips and 17/269 (6.32%) on the 123.350 s recording. It reproduced the known
repeat-stress failure and the Q8_0 Hindi result with both automatic and explicit
language selection. Q4_K_M reduces the download from 886,381,760 to 536,069,696
bytes (39.52%). Q8_0 saved three errors on the English corpus and tied Q4_K_M at
142/673 errors across the three noisy languages. The original multilingual
audio scored 132/673 on Q8_0 and 130/673 on Q4_K_M. This coverage supports
selecting Q4_K_M for the smaller release download. The performance gate
applies to that route.

The Q8_0 rerun after prompt support reproduced all 73 English transcripts,
the long recording and the repeat-stress transcript exactly. The multilingual
report SHA-256 is `7083f7159d54cf1f7389a130cf946b14b498737741107d4ac3c4d952f759358a`
for Q8_0 and `8b4fa2bc95c4a71dad6c2849f154925c152b3d2a933e4195bac71ee549024faa`
for Q4_K_M. The Q4_K_M English reports are
`8cf3a8381494fa684d54bf1d0e0fee9118b684e251892930aef30c482b3398d4` (short)
and `f7148e41b72cd2a695d782394f6369b93fe789f349ebaf4bc74f73c1e8f8240b` (long).
With the multilingual clips included, prompt lookup replay accepted 23 tokens in
4,612 decoder positions for Q8_0 and 22 in 4,659 for Q4_K_M. Both ideal savings
are at most 0.50%.

Peano rejected an encoder tile with 64 rows and 40 columns before generating
the first stream. Its 8×8×8 BF16 microkernel handles two column groups at a
time and requires the tile width to be divisible by 16. The 32-row, 80-column
candidate built all seven streams into one image with identical static
configuration. The largest linked core program was 1,920 B, and the highest
allocated L1 address including the reserved stack was 52,488 B. The default
64×32 tile used 1,904 B and 44,296 B respectively, with a 3,328 B stack in both.
The NPU accepted both schedules. The full encoder and cross-K/V tensors were
bit-identical on the 13 s and 30 s clips. The entire 123.350 s transcript and its
timestamps matched. On that single ordered run, worker time was 6.399 s for 64×32
and 6.489 s for 32×80. The default remains 64×32 pending a quiet comparison.
`tile-probe/report.json` SHA-256 is
`91c0a9f914bf8b149ac8df09499a9fed05f5f373411c4560f02b7189ef1bfd91`.

### One encoder hardware context

`export_whisper_kernels.py --one-context` links the seven GEMMs and
FlashAttention into `whisper.elf`. On Linux the worker selects this export
and mapped encoder input when the same package supplies usable NPU attention.
`OW_ONE_CONTEXT=0` selects the two-context route. `OW_ONE_CONTEXT=1`
requires the ELF, and `OW_MAPPED_GEMM_INPUT` allows explicit input placement.
The worker alternates two reset and register-write variants whenever it
changes between GEMM and attention. In each window it configures GEMM once,
then changes families 64 times without replacing the XRT hardware context.
The final profile smoke counted all 65 configure calls in each trial and
charged them 71.2 ms of host-observed wall time on the shared machine.

GEMM and attention outputs each matched their xclbin controls in three
alternating iterations of the initial two-stream prototype. With all eight
streams linked, the complete Q4_K_M encoder and cross-K/V outputs matched
byte for byte on the 13 s and 30 s inputs. Each quant reproduced its token IDs
and segment boundaries on the 123.350 s recording. A Phlegm Q4_K_M benchmark
smoke ran three matching trials. The full link has SHA-256
`a31800a08edbf1e52e77a047c6d6ebc21e94dffd77cadb38cbb4260dd8f11da1`.
The parity report has SHA-256
`83186f007b9db43b8af808437497d579cddcea47529ca111ed0740f177372832`.
On the final profiled worker, Q4_K_M also reproduced all 73 short English
transcripts, the long and repeat fixtures, and all 72 original and noisy
multilingual transcripts. The complete multilingual JSON report was identical.
In the ordered shared-machine run, Q4_K_M's encoder took 7.223 s in two
contexts and 6.151 s in one. The controlled Phlegm comparisons below record
the evidence for selecting the Linux default.

### Host decoder

The INT8 decoder groups its three self-attention input projections into one
OpenMP region per layer and frees the BF16 projection weights after conversion.
The four sampled full-vocabulary logit vectors at positions 0, 127, 255 and 447
were byte-identical to the preceding worker with captured Q8_0 cross-K/V. The
debug BF16 projection route also matched its own control. Both routes refused
the 449th step and replayed the first vector exactly after reset. In the standalone
context check, the INT8 process peak RSS fell from 936,480 to 769,748 KiB. These
shared-host runs checked numerical parity and memory, with timing still pending.
The resident Q4_K_M worker fell from 682,604 to 503,152 KiB after a short
request and from 717,164 to 541,552 KiB after a 123.350 s request. Both
quants reproduced every token and segment boundary on those recordings.
The comparison report SHA-256 is
`f1a5914ea7be1b419d559cd6ef3259b394d92d5553bd5371866d11358260881b`.

### Decoder tied-head device probe

The existing eight-core Q8 head ran the published GGUF's real `dec.token_embd.weight`
with 1,280 inputs and 51,968 output slots, including 102 padding slots. The Python
pool layout now derives the number of chunks in each 128-row band from the hidden
width. Against an FP64 dot product using the device's BF16 scale rounding, the output
had relative L2 error `6.04e-6`. Against the original FP16 GGUF scales the relative
error was `0.00204`, and all paths selected token 7795 on the test activation.

The timed harness took a median 2.184 ms for the head and 2.389 ms for the no-compute
stream over eleven warm runs each. Those controls ran in order on a shared host.
The reversed floor ordering makes the timings unsuitable for choosing a default,
and the standalone run excludes the decoder's exact top-64 and special-token
refinement. In the separate 123.350 s worker run, the current four-layer host
decoder took 1.607 s over 413 steps with eight host threads. Its complete tied
head took 0.545 s total, or 1.319 ms per step including refinement. Keep the host
head in the default route pending a matched comparison.

The Q4_K_M checkpoint stores its tied embedding in Q6_K. Repacking those
weights to the device's Q8 tile format and running seven activations from the
448-position Linux check gave relative L2 errors of 3.26e-3 to 7.43e-3
against the original BF16 embedding and 3.56e-6 to 9.16e-6 against an FP64
dot product of the device inputs. The approximate head changed the top token
at position 12. The best reference text token stayed in the NPU top 64 at all
seven positions. This is why the device route keeps exact BF16 rescoring for
the shortlist and for every control and timestamp token. The standalone
probe report SHA-256 is
`08eedbb9537abe64c0327fbd015859ed05af4d7e284b1718eb0adcc196ad11ab`.

An integrated Q8_0 experiment staged the head once and measured device
dispatch, transfer and exact rescoring inside the normal decoder. It
reproduced all token IDs and segment boundaries for the short English clip,
the Hindi clip and the 123.350 s English clip. The long clip's head time
was 4.548 s on the host and 1.610 s on the NPU, in one ordered test while
the machine was heavily loaded. The report SHA-256 is
`9a656f3fe4c554e656fde45f7578fb26c02a8a0c0104dcd1212cd51695198953`.

The native worker now loads the tied weights directly from GGUF and stages
the device layout once at startup. Export with `--npu-head` and set
`OW_DEC_HEAD=npu` when launching Phlegm. Native Q4_K_M reproduced every token
ID and segment boundary on the English and Hindi clips and the 123.350 s
recording. Native Q8_0 reproduced the short English clip. The Q4_K_M report
SHA-256 is `d524e42f4151fc14adfc3eb828117a841c673e8ef3df48bc5488f392ecbfe5f7`.
The NPU head xclbin and instruction SHA-256 values are
`d35a5f20e7e064002de59b3805e28b1c23e488b1baedb72ea64f1c02febc7c05`
and `c2424a8b980bdf0e7cfaab5a113a14d1c2bbc448b4e16e963f26b67f9dc45394`.
On the shared machine, the same ordered Q4_K_M comparison charged 4.132 s
to the host head and 1.482 s to the NPU head including exact refinement.
These times describe that run. The default selection awaits quiet trials.
The standalone numeric report SHA-256 is
`b0aee1f0bfc6f570270fd419c98078b7d78d35d77e13ff608725bc2d97c85daf`.

The Linux Phlegm API corpus reproduced the one-context host head's
transcripts and word errors with the native Q4_K_M NPU head. The long English
recording made 17 errors on 269 words, and the 73 short clips made 51 on
1,150. Hindi matched in automatic and explicit language modes. The 72
original and noisy German, Spanish and French requests matched individually.
The repeat-omission fixture also gave the same result on both routes. Report
SHA-256 is `ea75c6e1db718607ad54bd5161155b8789a0b55aca477b7884ced3220df5e8e8`.

The timestamp selector now uses the cancellation of the shared softmax
denominator to compute exponentials only for timestamp scores. The same
Phlegm Q4_K_M corpus matched every generated token across 154 windows
and 4,659 positions, with identical transcripts and errors. This includes
the 73 clean English clips, long and repeated speech, Hindi, and the 72
original and noisy multilingual requests. A two-token prompt lookup on that
trace would save at most 22 verifier calls (0.47%). The exact comparison
report SHA-256 is `5dd7c2fbb89bf5dabd8297b57f00490e0168e9a3e9b9ff8fbe2e45dd1a06a074`.
The prior and revised selectors also produced bit-identical masks in 2,300
synthetic cases. In this host unit test on the shared machine the selector took 0.566 s before
and 0.051 s after. Report SHA-256 is
`a750d7baca73804f42aaf4a98ddcf4faeae252717220c1a2944b79463fabba8c`.

### Decoder feed-forward projections

Standalone XDNA GEMV probes used the first decoder layer's 1280×5120 and
5120×1280 weights from the selected Q4_K_M GGUF. Both tensors are Q4_K in
that checkpoint. The probe repacked them into Q8 device tiles. The five
inputs for the up projection came from captured normalized decoder states
at positions 0, 12, 127, 255 and 447. Its independent FP64 result, bias and
GELU supplied the down projection inputs. Against the FP64 dot product of
the device inputs, relative L2 errors were 3.0e-6 to 8.7e-6 for the up
projection and 2.5e-6 to 1.1e-5 for the down projection. With respect to
the source weights rounded to BF16, the errors were 0.42–0.66% and
0.20–0.30%. This is a numeric check on individual projections. The decoder
still executes its four feed-forward layers on the host. The same report
contains shared-machine diagnostic timings. The cost comparison requires
quiet trials and must account for activation transfers and context changes.
Report SHA-256 is `b191129966e999d39f3d973d91ba1c1f08649e2ef1e32dbede39774cbe580f56`.

The separate xclbins and the one-context ELF produced identical outputs over
100 alternating projection calls each. The composed ELF took a median
0.20 ms to configure per projection in this shared-machine
diagnostic. A second graph eliminated those calls by giving each of the
eight columns its own 1,280-value activation. The up projection broadcasts
the same values to all columns. The down projection gives one quarter of the
input to each pair of columns and sums the four partial results on the host.
This graph matched all up-projection outputs byte for byte and stayed within
1.11e-5 relative L2 of the FP64 down-projection reference in 120 dispatches.
Report SHA-256 is `5beb80bf8045ae523ccb286b4b3118aabff92a2596af0e07275da6ec35386485`.

Export with `--npu-ffn` and set `OW_DEC_FFN=npu` to exercise this graph in
Phlegm. The native loader stages the eight feed-forward weight tensors from
GGUF into one device context. The layer biases, GELU and sums of down
projection partials run on the host. The integrated Q4_K_M context check
completed all 448 positions, rejected 449 and reproduced its initial logits
after reset. Relative L2 versus the host projection route was 0.98–6.00% on
four sampled logit vectors, and their top token IDs agreed. Short and long
English and Hindi produced identical tokens and segment boundaries. The integrated report
SHA-256 is `724dcf1e68c38e251dc1445e9a9f559a9f047ead8c698df4a3de2822f5e6434c`.

With the host tied head, the new feed-forward route returned all 154 Phlegm
corpus windows. It made 50 errors in 1,150 clean English words versus 51 for
the host projections. The long English and Hindi transcripts agreed. German
noise errors went from 37 to 36 and French from 56 to 58. The Spanish scores
and the clean scores for all three languages agreed. Report SHA-256 is
`b1356ac41a54a6866612b37c89c96942736abffa6752c59d9d3e0c21f6031640`.
With both NPU routes enabled, the Phlegm adaptive decoding and word timing
smoke reproduced the earlier smoke report byte for byte. In the first
Phlegm ABBA, the 123.35 s clip took 5.80 s with host FFN and 6.23 s with
device FFN. The host control drift was 0.43%. Arbiter marked the trial
NOISY after detecting background processes, and a clean rerun is queued.
The diagnostic report SHA-256 is
`0d13bac0a4afc95be5362d60977c3d9ef8214594eee364c3b701d34a315d7c18`.

### Shared decoder projection context

The projection graph now accepts its output-band count in a 64-byte header
before each column's BF16 activation. This keeps the array configuration
identical for the 1,280-, 3,840-, 5,120- and 51,968-row streams. The streams
bind different input and output DMA counts on the same hardware context.
The graph uses two input DMA channels and one output channel per column.
A standalone sequence of 60 alternating tied-head and feed-forward
dispatches reproduced the previous head and up-projection results exactly.
The down projection stayed within 1.11e-5 relative L2 of the FP64 reference.
The numerical report SHA-256 is
`58d4bdc66b779530c0d4874b43ca45b6a7f08f40804a9f6963e78c5ad4898969`.

A follow-up alternated all four stream sizes in one XRT context. The
3,840- and 1,280-row streams used leading bands of the reference FFN matrix
and matched those outputs bit for bit. The linked core used 2,704 bytes of
program memory and 47,488 bytes of local data memory including a 4,096-byte
stack. Report SHA-256 is
`d915279fe42236fd3582c95a733ed5fb99bf3809ada92c4dd0e501f780c0958c`.

The real-weight follow-up alternated 100 dispatches on the same context.
For the first decoder layer it used the Q4_K query, key and value weights
repacked into Q8 blocks, and the original Q8_0 output projection. Relative
L2 against FP64 accumulation of the device weights was at most 5.44e-6 for
QKV and 2.00e-5 for the output projection. On the five sampled activations,
repacking and rounding the block scales to BF16 changed the corresponding
references by up to 0.36% and 0.27%. The numerical report SHA-256 is
`4b1719375cfdf26cab88a7f29c814940811a0ef6e7a7a0219b25db8ac1bcae7c`.

The shared all-projection route consumed 448 positions, rejected position
449 and reproduced its first logits after reset. Sampled top token IDs
matched, with 1.75–7.10% relative L2 in their full logit vectors. It also
matched short English and Hindi tokens and segments. The long recording
regressed from 17 to 68 errors in 269 words. Its second window emitted eight
text tokens in a 27.86 s segment and omitted speech. The all-projection
route remains experimental. The initial long-audio report SHA-256 is
`2082235a6550e5139118e84c2dd8ec8d8be1028d065158ad474c639b63fed633`.

`--npu-projections` exports the common xclbin and all four instruction
streams. `OW_DEC_PROJECTIONS=ffn-head` enables the shared FFN and vocabulary
streams while keeping the self and cross-attention projections on the host.
The all-projection diagnostic is selected with `OW_DEC_PROJECTIONS=npu`.
When given only the 30 s crop starting at 28.48 s, all seven tested routes
produced the same trace and four segments covering 71 text tokens. This
included the original host route, BF16 host projections, standalone NPU FFN
and head individually and together, and both shared modes. The crop could
not reproduce the full-recording omission. Its report SHA-256 is
`1a3f095393d178a10f83c6da009917469d6aa00725922e85b58133ecc64303a2`.
The newer worker also reproduced all 352 text tokens, all segment boundaries,
and all five window traces with both shared modes on the complete recording.
The earlier scratch export gave the same trace under that worker, whose
SHA-256 is `a55e7c5cf6d36ba760a3bfc30d3ea0663b918934543904ea72710b29c3bbd0eb`.
The cause of the initial omission remains unconfirmed. The confirming report
SHA-256 is `9032a75113015975f0c33cd60eedebbd5f3688d5da508fc8ab57560de2bb2895`.
The Phlegm HTTP repeat with the current worker confirmed 17 errors in 269
words on the long recording. The clean English corpus scored 50 errors in
1,150 words versus 51 on the host. The repetition fixture stayed at 30
errors, and automatic and explicit Hindi returned the same text as the
host. The English corpus report SHA-256 is
`cf6c1cbad51f90b1242282ec31ee22d8bd97ec4e04c644437ec0de4f27baf360`.
The all-projection worker passed the adaptive decoding protocol. Six
temperature attempts shared the same encoder window, the forced skip
returned no text, and the next greedy request reproduced the control. Word
timing for English, Hindi and Mandarin was byte-identical to the earlier
standalone NPU head result. The word-timing report SHA-256 is
`a5f0d6e4dadf93a09d40a2690522a04f1866db1cd12fd4f8c4b9fd500047f6c6`.
On the noisy German, Spanish and French clips, errors changed from
37/49/56 to 36/49/58 across the same 673 words. Scores on the corresponding
clean clips agreed in each language. Eight of the 154 corpus window traces
changed compared with host projections. The combined comparison SHA-256
is `7899a616383a760df0af23c40f2124dcd4ca4f6eed80d21e2c5be12443545de3`.
The shared FFN and vocabulary head mode had the same clean English and
noisy multilingual error counts as the all-projection mode. On the long
HTTP request it made 18 errors versus 17 for the host, with several
punctuation changes. Hindi text matched the host. Its comparison SHA-256
is `1bf740dfe340e709b42b5178bd89775296661295e286c4d8cbdd6fb3a0213b9b`.
The final native build and kernel export also passed the 448-position, overflow
and reset checks for the host and both shared modes. All four sampled top
token IDs agreed. Relative L2 versus host ranged from 1.82% to 6.13% for
shared FFN and head, and from 1.75% to 7.10% for all shared projections.
The final context report SHA-256 is
`fff6d0af6393be659a2095d038417c3b0e850abef030c2c4738b466121416bdd`.
Phlegm's worker profile reports request-relative dispatch counts and submit
and wait times for the standalone head, standalone FFN and shared paths.
On the 28-step short-clip benchmark smoke it counted 252 calls for shared
FFN and head, 700 for shared all-projection, and 224 FFN plus 28 head calls
when those kernels used separate contexts. The host control made zero
decoder device calls. The timings from this smoke were gathered under
shared load.

The final Phlegm Q4 build also completed three concurrent English and Hindi
requests with the expected text on each response. After the resident worker
was killed, health returned 503 and the next request launched a replacement
and returned the original transcript. The same build passed bearer
authentication and JSON, plain-text, SRT and WebVTT checks. The benchmark
smoke returned 23 text tokens on all three 13 s trials and reported 65
encoder configurations per trial. Its report SHA-256 is
`d30785802930cef79b93c9369ab612f1fc474e342f7f4b34967c89a1a17dae7e`.

### Resident worker memory

Before one-at-a-time weight staging, each Linux worker served the 13 s and 123.35 s
recordings twice in alternation. All four decoder routes on the single
encoder context matched the host token sequences. The two-context host
control returned the same tokens on repeat. Process RSS stayed flat after
the first request.

| Encoder contexts | Decoder projections | Resident RSS (KiB) | Peak RSS (KiB) |
|---|---|---:|---:|
| Two | Host | 541,632 | 2,181,432 |
| One | Host | 1,620,736 | 2,180,724 |
| One | Standalone NPU FFN and head | 1,524,668 | 2,056,240 |
| One | Shared NPU FFN and head | 1,524,828 | 2,056,516 |
| One | Shared NPU projections | 1,483,316 | 2,015,648 |

The ELF uses device-wide XRT extended buffers, while the two-context path
uses host-only buffers bound through the xclbin groups. Linux process RSS
reflects process mappings. These tests did not measure total shared or NPU
memory. The one-context report SHA-256 is
`ef3288a9be0584778a7fa97226aca6c892651968f73aad7d6dcbf97c4a93a5c5`.
The two-context report SHA-256 is
`4a828e0b33237c09dcc7dc99f186db34e7cb0be531028b2757ceb93fb79acb43`.

Releasing individual BF16 tiles after conversion of the entire encoder
left startup peaks effectively unchanged. The worker now converts, tiles,
uploads and releases each encoder matrix before proceeding to the next
one. The diagnostic encoder can retain its host copies. The 131 device
buffers are still staged before the worker reports ready.

| Staging comparison route | Peak RSS before and after (KiB) | Resident RSS before and after (KiB) |
|---|---:|---:|
| Q4, two encoder contexts, host decoder | 2,180,548 → 884,160 | 541,716 → 543,516 |
| Q4, one encoder context, shared NPU projections | 2,014,128 → 718,480 | 1,483,256 → 420,284 |
| Q8, two encoder contexts, host decoder | 2,468,240 → 1,171,780 | 541,624 → 508,736 |

The Q4 worker with one encoder context and host decoding showed 577,284 KiB
RSS during the HTTP corpus and 879,912 KiB peak RSS. The server worker
snapshot SHA-256 is `853254105dfb69cc74035e138e9e64835fe23d62b6bb2b084e3cb46aa91311f2`.

Short and long Q4 outputs matched the earlier worker's text tokens,
timestamp traces and segments. The short Q8 recording matched as well.
The new worker also passed Phlegm CLI, concurrent API, subtitle, worker
replacement, and three benchmark-smoke trials. The staging comparison
SHA-256 is `6c99751893914829708bdadb168e741ccc79e3bb323fc2acad8b20e2277ff90b`.
The earlier release-after-staging trial SHA-256 is
`f6447999b9a8276fe030703cc5613807eff4caa67022c3db34e3eae072591b84`.

In the full Q4 corpus replay with the current two-context encoder and host
decoder, all 154 window traces and 4,659 generated token IDs matched the
pre-staging build. Clean English, long English, Hindi, and the clean and
noisy multilingual reports matched. The comparison SHA-256 is
`f266d4c1f99d4f120b78b7979f0c1828fc2c5424fd2177ee4acabbe3032a634d`.
With host decoding, the streamed single-context encoder reproduced the
same 154 traces and 4,659 tokens as both its pre-staging control and the
streamed two-context encoder. All four quality reports matched in both
comparisons. The streamed encoder-context comparison SHA-256 is
`e1aaa565fa624bfa8212d7522c2219cdbc633d632dc6478b5fbe4628696623cc`.

In the full Q4 corpus replay with shared NPU projections, the long
recording, Hindi and the multilingual noise corpus matched the earlier
build. One of 154 window traces changed. LibriSpeech clip
`1272-135031-0020` ended early, raising clean English errors from 50 to 59
of 1,150 words. On direct reruns the old and new workers returned the
full clip, both with host and shared NPU decoding. The captured encoder
and cross-K/V buffers were byte-identical between builds. The full corpus
comparison SHA-256 is
`434a12eb3c6edcb550ce3e565dda48d59511f2ec38bab8a33dbc8fe24c767a37`.
The focused comparison SHA-256 is
`56104ad011cfd9dab7551d878e3ae1ee3dde827ddeae32b00ed676fac79966d0`.
An ordered replay of the original Phlegm requests through the affected
clip, followed by three repeats of that clip, matched all 42 HTTP
responses and 45 window traces across both worker builds. That replay's
comparison SHA-256 is
`aab8a83aa81c364fc70b735b2191f7c93390c88c3803ad9a226190b92e9b9bdd`.
A second full run with streamed weights and shared NPU projections
matched all 154 window traces and 4,655 token IDs from the original
shared-projection run. The clean English score returned to 50 errors in
1,150 words, and all four quality reports matched. The repeat comparison
SHA-256 is `565d4a399eec0b13324d869265bcbfab108c8e524e2e7b7d9b684b3a5b580019`.

### Word timing

Verbose word timing captures decoder cross-attention at the model's configured
alignment heads. The worker normalizes and median-filters the captured
probabilities and aligns text tokens by monotonic dynamic time warping within
each predicted segment on the 20 ms frame grid. Exact digital silence at the
segment edges is excluded from word spans. Phlegm joins the timed tokens into
words, or Unicode pieces for scripts without spaces. Ordinary requests skip
the capture and alignment work.
[Whisper timing reference](https://github.com/openai/whisper/blob/main/whisper/timing.py)

The Linux Phlegm API test with the Q4_K_M NPU head exercised two English
clips inserted at 0.4 s and 5.0 s. Word timing preserved the plain transcript,
grouped the words around their respective speech intervals and shifted all
10 word spans by exactly 30 s after adding a silent window. Hindi produced
six correctly joined Unicode words with automatic language detection. Four
Mandarin clips from MInDS-14, rows 32–35, preserved the plain transcripts when
joined from the timed Unicode pieces. Digital silence produced no words or
segments. The first English word started at 0.4 s after excluding exact
digital silence. Its coarse segment starts at the model's predicted 0.0 s.
This test checks API behavior and window accounting. Word-boundary accuracy
across speakers and languages has yet to be measured against an annotated
corpus. Report SHA-256 is
`a5f0d6e4dadf93a09d40a2690522a04f1866db1cd12fd4f8c4b9fd500047f6c6`.
[MInDS-14 Mandarin fixtures](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33/zh-CN)

### Adaptive decoding

Phlegm can retry an encoder window at temperatures 0.0, 0.2, 0.4, 0.6, 0.8
and 1.0. It requests a retry when mean token log probability is below −1.0
or the decoded text exceeds a 2.4:1 zlib compression ratio. The no-speech
probability is read before token suppression. A window is skipped if that
probability exceeds 0.6 and mean log probability is at most −1.0. The worker
shares cached encoder cross-K/V across attempts and keeps only the final
attempt's tokens and optional word alignment.
[OpenAI Whisper fallback reference](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)

On Linux, the Q4_K_M NPU head completed a forced six-attempt test with one
encoder window and preserved the greedy transcript on the next request.
Phlegm `run` and `serve` returned transcripts for fixed temperature 0.2 and
adaptive decoding, with word timing in the adaptive API response. On a heavily masked English
fixture whose first attempt averaged −1.226 log probability, the API made
four retries. It returned one word on that run. The repeat-omission fixture
still made 30 errors in both modes, and the pure-noise probe produced a
spurious word. The API keeps greedy decoding as the default. The smoke and
low-confidence report SHA-256 values are
`e6a4dc78429f4e4c96c2025cbb2126c52ae88639839e88885f9d1fa05c632d03`
and `9f6ea84d90c068f7f0bd759826a45baa8246fcc1ec7f3f65d03bcf05b4d482d5`.
The CLI report SHA-256 is `77b4c8ee5991bb349ba765d3e4f0120e899ddf33002fca75eb929f940d7f0d29`.
With the temperature omitted, the rebuilt CLI and worker reproduced the
full Q4_K_M corpus and its 4,659 generated tokens across 154 windows.
Report SHA-256 is `035d943a9473cd55adf514845d0714c52367dfecc72d6d1c037282dd443ae35d`.

## Phlegm measurements

### Linux route comparisons (2026-12-05)

The encoder-only export retains both encoder routes. Its kernel binaries,
instruction streams and design descriptors are byte-identical to the
encoder portion of the qualification export. The standalone export's
`whisper_kernels.json` SHA-256 is
`be2ab3c96866dff8db2641a90aee6b5fc24f8f8ef3d4c46f454e9f86cddcc6b5`.
Phlegm's Q4_K_M CLI and HTTP checks passed with this package on both the
current default and the single-context mapped-input candidate. Both used
NPU FlashAttention and the host decoder. CLI and HTTP text, SRT and WebVTT,
API authentication, three concurrent English and Hindi requests, and
worker recovery passed on each route. The reports under
`whisper-qualified/encoder-only-{default,mapped}/summary.json` have SHA-256
values `169476ee080db35dad967918eef91ad7fcf5709dab3641e3442c33b667731af3`
and `bd199e6424f934f2b4d51eb846553f4664587df5996b9f61b495252dc7c1c22c`.

Paired `phlegm bench transcribe` measurements used the same streamed Q4_K_M
worker and eight host threads for three timed requests per worker. Arbiter
flagged the batches NOISY after the scheduler daemon used about one CPU core
throughout. The timings below are unreliable for route selection. The
runner retained the per-trial JSON, stage profiles, route and artifact hashes.

| Clip | Two encoder contexts | One encoder context | Control drift |
|---|---:|---:|---:|
| 13 s | 1.058 s | 0.948 s | 0.14% |
| 30 s | 1.335 s | 1.209 s | 0.74% |
| 123.35 s | 6.360 s | 5.832 s | 0.16% |

The encoder comparison used the host decoder and matched transcript tokens
between routes. Each single-context window made 65 configuration calls.
The `whisper-elf-abba/summary.json` SHA-256 is
`1abbf5bc16b97009892fbed0c83ded30ce4d964751116d022d6533484832a39d`.
The separate encoder-only retry also flagged the Arbiter daemon. Its
two- and one-context pairs were 1.069 and 0.949 s at 13 s, 1.328 and
1.213 s at 30 s, and 6.328 and 5.805 s at 123.35 s. The retry matched
transcript tokens in every clip and held long control drift to 0.44%.
The `whisper-elf-abba-dec05-retry/summary.json` SHA-256 is
`5ad989248a3d91f45db7b2b76c6485b694e295cfd31f9e523e32fb372eb45897`.
An isolated 13 s repeat measured 1.073 s with two contexts and 0.972 s
with one. Arbiter flagged background CPU from its daemon and the `foot`
terminal. The `whisper-elf-abba-dec05-short-only/summary.json` SHA-256 is
`e1cc77a4a22677762c879d6daee5e8e4a997babfef9e45e30f0c086894fad519`.

On the long clip, mapped encoder input changed wall time from 5.786 s to
5.582 s with 1.71% control drift. On the short clip the control itself
drifted by 7.45%. The 32×80 GEMM tile changed long wall time from 6.329 s
to 6.440 s. The `mapped-abba-q4/summary.json` and `tile-abba-q4/summary.json`
SHA-256 values are
`8c417a19a73c06b2bc7f3b32f4aede8bb4f3adf69b6b394c95168ab915e21a06` and
`0f08ac01474aa9850ea210d99d640d9b78f24fbd2741178c12f6176a033a04fb`.

The retry also received a NOISY verdict for the Arbiter daemon. The short
and long mapped-input pairs were 0.959 to 0.910 s and 5.782 to 5.570 s,
respectively (0.04% and 0.86% control drift). The 32×80 tile changed
the short pair from 1.062 to 1.076 s and the long pair from 6.338 to 6.430 s.
The repeat summary hashes are
`c61be1ef1bc29ae4506fd2e0698716a32907256938482d264a2396c6b4832942` and
`a9c4d610a77e49c9f3ce7173f259b3e1662cb85fac19aca91c625171dd83805a`.
With mapped input and one encoder context, Phlegm matched the copy-route
English, Hindi and noisy multilingual reports and all 4,659 generated tokens
across 154 windows. The `whisper-qualified/q4-stream-elf-host-vs-q4-stream-elf-mapped.json`
SHA-256 is `eb58b357e09667341034806d79e4e49a13aeb6b6d5ca04f8e0cf3a8a28ec1d87`.

The follow-up measured the current worker defaults and the single-context
mapped route on the encoder-only export. Its transcript token counts and
decoder step counts agreed at all three lengths. Arbiter again flagged its
daemon, so the timings remain diagnostic.

| Clip | Current default | Single context and mapped input | Control drift |
|---|---:|---:|---:|
| 13 s | 1.069 s | 0.923 s | 0.17% |
| 30 s | 1.343 s | 1.185 s | 2.44% |
| 123.35 s | 6.344 s | 5.570 s | 0.004% |

On the long recording, encoder time changed from 4.712 to 3.929 s, while
host decoding took 3.74 and 3.77 ms per step. Each route made 413 decoder
steps across five windows. The `whisper-elf-abba-dec05-production-pack/summary.json`
SHA-256 is `a46d72c478d959fcf2132adf799f6f2ca5842b71b69a7678065774b730e87203`.

An isolated Linux candidate selects a single context and mapped input by
default when the export includes a usable encoder ELF and matching NPU
attention. The worker used two contexts with an older export, a missing
ELF, a custom attention directory and an explicit two-context request.
Explicit single-context mode rejected a missing ELF. All seven working
routes returned the same tokens and segment timings on the 13 s clip.
The `whisper-defaults-candidate/checks/summary.json` SHA-256 is
`4a118c4ba2bff181f20fd63a009bcafc7c97bb06a244e7fa324980795b626a82`.
With an unreadable encoder ELF, automatic selection recovered using two NPU
contexts and reproduced the same tokens and segment timings. An explicit request
for that ELF failed during startup. `OW_VERIFY_A=1` kept the single context
and used the independent input copy required for verification. The
`whisper-defaults-candidate/checks-fallbacks/summary.json` SHA-256 is
`c4573dac163937f9659f73f3bb54223b6a1eecbabf854cf39a53bc8bb82049f5`.

Phlegm with the isolated worker and its default routing matched all four
quality reports and all 4,659 tokens across 154 windows from the explicit
single-context mapped route. The clips include long English, Hindi and
clean and noisy multilingual audio. Phlegm also passed CLI and HTTP text,
subtitles, authentication, concurrent requests and recovery with that build.
The `whisper-qualified/q4-stream-elf-mapped-vs-q4-isolated-defaults.json`
SHA-256 is `5fe0325d3dc7e3b746ba91008982d749fcca2e304524f0546e7a807925e41ceb`.
The same worker completed `phlegm bench transcribe` with its default routing
on the three recordings. The runner verified mapped input, 65 encoder
configuration calls per window, NPU attention and host decoding. It measured
0.918 s over 13 s of audio and 1.165 s over 30 s. In an ABBA comparison over
123.35 s of audio, the default candidate took a median 5.537 s and the
two-context control took 6.348 s. The control drifted by 0.38%. Both routes
returned 352 text tokens with 413 decoder steps in all trials. Arbiter
flagged its daemon using up to 101% of one CPU core for about 10 seconds.
The result remains diagnostic. The pinned report
`whisper-defaults-candidate/production-bench/summary.json` has SHA-256
`d4a9dedb8e77c142e1ff93d0a50309213d3f4b8473b0738d3ef1de2ab24b916b`.
A second run with the same worker and kernel package measured 5.531 s for
the candidate and 6.381 s for the control on the long clip. Control drift
was 1.13% and all four trials again returned 352 tokens in 413 steps.
Arbiter flagged its daemon using up to 87% of a CPU core for about 10 seconds.
The diagnostic report `whisper-defaults-candidate/production-bench-0802/summary.json`
has SHA-256 `89503df136e26dd0ba7127f01be86e22442c1143a77054bd5d6bf1c3f7767fc3`.
Separate reservations for the short clips and the long ABBA also received
NOISY verdicts for the same Arbiter daemon. The long candidate median was
5.737 s against a control of 6.493 s, with 0.08% control drift and 413 steps
in each trial. The short and long `production-bench-0955` summary hashes are
`08ccbc2c1bf74f418b5a3b93bc78c350466dc87e6a9f6cea6152f060ae385fa8` and
`78901ced65ce05a414db5c9be1428bb1c8b1865365c7a103e4b853fe7692823c`.
Arbiter granted the next whole-machine reservation after the user requested
queue priority. The warmed long-recording medians were 5.655 s for the
candidate and 6.435 s for the control. Control drift was 0.30%, and each
trial returned 352 tokens in 413 steps. Arbiter again reported NOISY for
its daemon, which used up to 96% of a CPU core for roughly 21 seconds.
The `production-bench-1111/summary.json` SHA-256 is
`6fd31729aba6bb8a01dde7adae24b4ed238683fd3e01b6c627704542745761a2`.
The user accepted the repeated timings as evidence for setting the Linux
encoder default. The run reports retain Arbiter's NOISY verdicts. The
branch worker rebuilt byte-identically to the qualified candidate with
SHA-256 `0a6c83ff8524cb3a88c108f73d93b5f941f963ea2b074b44c36f753f2f8aa842`.

In the earlier copied-input comparison, the single-context long-clip profile
processed five windows and 413 decoder steps. Median encoder time was
4.156 s, including 0.227 s configuring
the device, 0.375 s transferring GEMM activations and results, and 0.227 s
repacking and scattering attention activations around 1.059 s of attention
dispatch time. Host layer norm and GELU accounted for 0.138 and 0.390 s.
Log-mel preparation took 0.064 s. Host decoding took 1.587 s (3.84 ms per
step), including 1.265 s in projections and 0.215 s in attention. The
vocabulary head accounted for 0.564 s of projection time. Remaining encoder
work is concentrated in dispatch, data movement and host elementwise work.

The standalone vocabulary head changed long wall time from 5.750 s on
the host to 5.928 s on the NPU. Median head time was 1.316 and 1.701 ms
per step, respectively. The `current-head-abba/summary.json` SHA-256 is
`72cd9141c8b4590a24e594e12c9fc7f58cad8e106891a5e26d4656f4d73e54bf`.
Phlegm stopped the shared FFN and head comparison when greedy token IDs
changed on repeated requests in one resident worker. The standalone FFN
comparison independently failed that check after processing 413, 413 and
364 decoder steps on the same recording. Those comparisons produced no
complete timing series.

A separate NPU reservation reproduced the shared decoder failure with eight
consecutive requests per resident worker and identical 123.35 s PCM. The host
returned the same tokens and segment timings eight times (352 text tokens,
413 decoder steps). Shared FFN and head matched the host six times. The
other requests returned 355 and 353 text tokens in 418 and 411 steps.
The first divergence occurred in window five on the first request and window
three on the sixth. The host and shared paths processed five windows each.
The `whisper-qualified/decoder-repeatability-dec05/comparison.json` SHA-256 is
`261debcd073b95a0452b8f5cb18f7ea9efa7a3f78cb515389715d156cc654d96`.
The standalone FFN matched the host on seven direct requests. On request
eight, it diverged in the first window and returned 353 tokens in 414 steps.
Its `whisper-qualified/decoder-repeatability-dec05-other/standalone-ffn.log`
SHA-256 is `60ec4b479f92124852739e03d1d01c32fc1e56b73b53dc5a1a9b897ed341fe8d`.
The standalone NPU head and the all-projection route each matched the host
on eight direct requests. The all-projection route has an earlier recorded
transient truncation in the Phlegm corpus. The repeat report
`whisper-qualified/decoder-repeatability-dec05-rest/comparison.json` has
SHA-256 `f1bee7bbf87721e790391c94810cfa671a65b36587ec15a97c539e07d47cf510`.
The host decoder remains the default. Decoder offloads are experimental.

### NPU-only inference

The accepted 123.35 s baseline reports 0.062 s for log-mel calculation,
0.142 s for encoder layer norm and 0.401 s for encoder GELU. Host decoding
took 1.606 s over 413 steps. It included 0.571 s for the vocabulary head,
0.193 s in cross-attention, 0.023 s in self-attention, 0.041 s in decoder
layer norm and 0.043 s in decoder GELU. These are the profiled baseline
costs. FFmpeg media decoding, API transport, and kernel dispatch remain
host application responsibilities.

The first decoder attention kernel covers 20 heads of width 64 and all
1,500 encoder positions. It streams BF16 K/V in 32-row blocks, keeps
FP32 softmax state and returns normalized probabilities for word timing.
Export both streams with `--npu-decoder-attention`. Select cross-attention
with `OW_DEC_CROSS_ATTN=npu` and self-attention with
`OW_DEC_SELF_ATTN=npu`. The worker currently packs encoder K/V on the host
once per window. It also rounds and appends one BF16 self K/V row on the
host at each decoder step. Both attention operations reuse those device
buffers and share one static image. The two instruction streams use
different cache extents (1,504 and 448 physical rows). A legacy
cross-attention-only export remains usable for that route.

On Strix Halo, the compiled attention core used 8,700 B of program memory
and 40,256 B of local allocation including the 4,096 B stack. The graph
uses eight columns, two input channels and one output channel per column.
The exported kernel matched its own results bit for bit on four repeats
of each case. Against an FP64 reference, relative L2 error on captured
encoder K/V and a Q4_K_M projected query was `1.20e-5`; maximum absolute
probability error was `3.89e-6`. The numerical report SHA-256 is
`3a786020a459eee6d3273030e49001d12478f84a8e5b9e7ae68427989fa07eef`.

The integrated Q4_K_M route consumed every one of its 448 positions,
rejected position 449 and reproduced its first logits after reset. It
matched all four Linux Phlegm quality reports and all 4,659 tokens across
154 windows versus host cross-attention. The corpus comparison SHA-256 is
`e3716ee05771b47d672e735e60157b30401d485a9c2a8525b83be1d682518559`.
Phlegm passed English, Hindi and Mandarin word timing, including the
30-second silence shift. One request in the first concurrent API smoke
timed out. A fresh run passed all concurrent requests, subtitles,
authentication and worker replacement. The word timing report SHA-256 is
`a5f0d6e4dadf93a09d40a2690522a04f1866db1cd12fd4f8c4b9fd500047f6c6`.

Decoder tracing compared the encoder's cross K/V and each projection's
packed input and raw output across resident requests. The shared FFN and
head matched 12 mapped-input repeats in each condition, with and without
output initialization and synchronization before dispatch. Copied-input shared
and standalone FFN traces matched 16 repeats each. The earlier divergence
was absent from these instrumented runs. The report SHA-256 is
`391ac7d88ced850b1ec3594cd8fca09a1731fb5534872a8c90e1595466e1da93`.

The shared image ran both instruction streams in the same hardware
context. Four repeats per case matched bit for bit. With 448 rows, the
self-attention stream had relative L2 error `1.04e-5` and maximum absolute
probability error `1.93e-7` against the FP64 reference on BF16 K/V. The
shared-image cross-attention rerun reproduced the captured encoder case
within relative L2 `1.20e-5`. The numerical report SHA-256 values are
`c53e3fee35d3dbe12f9901811286940383134eb4e48552d367f9ca4f71ede018`
(self) and `bd7fc1c392f6bb9998674b305f86f2abbeb23a1418b2a4b355992fe8f9cb2c2a`
(cross). The integrated worker passed 448 decoder steps, overflow
rejection and reset with both attention streams enabled.

With host projections and both NPU attention streams, the Phlegm corpus
matched the host route's English, long-recording and Hindi reports.
The clean English set had 51/1,150 word errors. Two German clips each had
one fewer word error, one original and one noisy, with unchanged Spanish
and French reports. Token traces were identical on 151 of 154 windows
(4,659 baseline tokens and 4,664 with NPU attention). The corpus comparison
SHA-256 is `372155f8d02335db5ec6fc4a621b960100b7a732fbbeaf1809b549fcf2ce6ee2`.
The Phlegm word-timestamp checks also passed, with the same report hash
as the cross-attention-only run.

With NPU projections and both NPU attention streams enabled, the same
resident worker ran the 123.35 s recording four times. All four
reproduced all 352 text tokens and 413 steps from the host decoder.
One segment ended at 16.38 s rather than 16.40 s on all four NPU requests.
The repeatability report SHA-256 is
`bd605c8c7e4e2929afcd4dfa8b0c9c514253033bda86a55ff350e2e09673c696`.
The shared-machine diagnostic measured 9.27–9.47 s in decoding, including
5.33–5.44 s in projections and 3.73–3.82 s in both attention calls. The
host baseline above took 1.606 s in decoding. Each NPU step issued 25
projection and eight attention dispatches and synchronized intermediate
buffers. The two attention streams read 16.5 GB of cache data across 413
steps, calculated from their DMA extents. The self stream transfers the
full 448 rows on every call, even at shorter prefixes.

Keep projections, normalization, residuals and FFN activation in one
decoder schedule so intermediates can stay in device buffers. Have self
Q/K/V write the new K/V row in the layout consumed by self-attention and
have the encoder emit cross K/V in the consumer's layout. Limit self
attention's DMA to occupied blocks and retain alignment output only on
the requests that use it. The vocabulary path still needs device
refinement and token selection with timestamp masking and sampling. The
word-timing path still aligns the probabilities on the host.

The encoder still needs device log-mel calculation and elementwise work.
The frontend uses a 400-sample DFT, sparse mel filters and a per-window
maximum for log-mel normalization. Preserve that window and rounding
contract when moving it.

An eight-column standalone probe applied FP32 FC1 bias and erf GELU and
emitted BF16 for FC2. It ran the layer-zero Q4_K_M GEMMs over 1,536 padded
rows with captured encoder activations. FC1, GELU and FC2 shared two
intermediate device buffers. The harness read those buffers only after
each three-operation chain completed. Three runs were bit-identical.
GELU matched 99.79% of the independent FP64 erf reference after BF16
rounding, with relative L2 error `2.27e-4`. FC2 had relative L2 error
`4.35e-5` versus the same GEMM fed reference activations. The GELU core
compiled to 3,612 B and allocated 14,336 B of buffers and stack per core.
Median standalone GELU dispatch took 13.43 ms per layer in this named-NPU
diagnostic. At 32 layers that would take about 0.43 s per window, before
the convolution activations. The accepted host baseline spent 0.401 s in
all GELU calls across five windows. The standalone probe demonstrates
device placement and buffer reuse. A fused implementation is needed on
the performance route. The probe's report at
`build/whisper-encoder-gelu/chain.json` has SHA-256
`76126900aa89eb76154a71099dbc56c1c61937f1672ad9c9c283a4cbc8b7c58a`.

The first fused FC1 prototype appended BF16 bias terms to the reduction.
It cut FC1 plus GELU dispatch time but missed the `1e-3` GELU gate,
with relative L2 error `1.48e-3`. The follow-up used the last streamed
weight tile to carry FP32 bias. The core adds that tile after the GEMM
reduction, applies GELU and writes BF16 into FC2's input buffer. It
reproduced the standalone GELU and FC2 error metrics, with exact repeats.
FC1 plus GELU took 11.18–11.31 ms fused versus 17.25–21.21 ms in separate
dispatches in this shared-machine ABBA probe. Core text used 4,844 B and
local buffers and stack occupied 44,296 B. The fused report
`build/whisper-encoder-gelu/fused-bias-chain.json` has SHA-256
`eede2d36325e1a1e065d25647e2e1475651083d6568e9216fca4d0776238191d`.
This experiment covers one encoder layer. Integrate the fused FC1 stream
with the encoder's shared context and validate all 32 layers through
Phlegm before selecting it as a default.

Fuse encoder layer norm, GELU, bias and residuals with adjacent kernels
so activations stay on the device between layers.
Verify the complete route with resident-worker repeatability, multilingual
quality, full context, alignment and stage placement before calling it
production-ready.

### Encoder FC1 with on-device GELU

Linux can export the fused FC1 stream with
`export_whisper_kernels.py --one-context --fuse-encoder-fc1`.
It appends one FP32 bias tile to each BF16 FC1 weight matrix and applies
GELU after accumulation. FC1 writes BF16 into the BO that FC2 consumes
directly. The encoder still supplies normalized FC1 input. The fused
stream is a third program in the shared encoder ELF, with two additional
configure calls per layer. `OW_FUSED_ENCODER_FC1=0` selects the host GELU
control in the same package. The package also accepts
`--encoder-gelu-polynomial` for the polynomial implementation.

On the 13-second capture, the complete fused encoder repeated bit for bit.
Relative L2 versus host GELU was 0.116 in the final encoder activation
and 0.0865 in cross-K/V, exceeding the exploratory 0.01 full-chain gate.
On the common fixed-input check across all 32 FFNs, the largest relative
L2 against double-precision erf rounded to BF16 was 0.000246 at GELU
and 0.000450 after FC2 for the erfc route. The polynomial measured
0.000299 and 0.000754. Sequential isolated timing medians were 17.78 ms
and 15.39 ms for FC1 plus FC2, including configuration.

In shared-machine Phlegm trials with the resident decoder enabled for both
routes, erfc fusion reduced host GELU from 0.468 to 0.114 s over five
windows of the 123.35-second recording. FC1 dispatch time including
configuration rose from 0.853 to 1.370 s. Average warm inference medians
were 7.010 s with host GELU and 7.080 s with fused GELU. The English, Hindi
and repeat-omission clips matched token for token. On the long clip the
fused transcript added a comma, while both routes scored 17 word errors
over 269 words. The repeat-omission fixture retained 30 errors over 41
words on both routes.

The polynomial version uses 3,168 B of program text per FC1 core,
down from 4,784 B for erfc. In an ordered CPU, fused, fused, CPU
Phlegm comparison on the same recording, warm inference medians
averaged 8.871 s for host GELU with CPU decoding and 7.060 s for
fused GELU with resident decoding. The two fused trials took 7.463
and 6.658 s. Every token and timestamp matched over all 413 decoder
steps, and all four transcripts scored 17 word errors over 269 words.
The English, Hindi and repeat-omission clips also matched. Host GELU
fell from 0.544 to 0.129 s, which includes the two convolution
activations. The decoder took 2.908 s on the CPU and 1.612 s on the NPU.
The polynomial's full encoder and cross-K/V captures repeated bit for
bit, with relative L2 of 0.117 and 0.0880 against host GELU, respectively.
Broader quality qualification and the remaining host stages are open.

Evidence under `build/whisper-fused-encoder/evidence`

- `first/summary.json` SHA-256 `af14bbb05d2962d088cdc5047a7da8059a00e2b7084a694311056e3c5bffe91e`
- `poly/summary.json` SHA-256 `b9d2d7756e30cf7fb7d121dda3c201c2e0fb6ea76b276551ca7274400b4ddaeb`
- `poly/quality.json` SHA-256 `0e18931d9006f52c8f7d3bd742498ac63c65eb3f409709e3b428a5864ffbd08e`
- `isolated-exact-ffn.json` SHA-256 `a169b36b54efc7a0d721c3b0bc71667e0eb8b7db8bc9ef9da600915734111ba0`
- `captures.json` SHA-256 `794e6b65b2094e19fe43afd620317fc6ef75e0c9a391ff37700c5fe41def45a5`
- `poly-captures/summary.json` SHA-256 `489041f3e55e524138e34f7291d39d16954aa0595b67d74fa0fa91499c7dd289`

### Device-resident encoder residuals and normalization

The experimental export adds `--encoder-npu-norm` to the fused FC1
package. It ping-pongs the FP32 encoder hidden state on the device.
A row kernel reads the next projection and its bias, adds it to the
resident residual, and writes both the updated state and normalized BF16
rows into the next GEMM's input BO. It uses a packed output for QKV/XKV
and a strided output for FC1. The encoder dispatches the kernel after the
stem, both projections in each block, and through the final normalization
in that last block. The final normalized FP32 result downloads only when
a diagnostic caller asks for it. Set `OW_ENCODER_NPU_NORM=0` for the
host-normalization control in the same export.

The two stand-alone layouts preserved the expected padding and had
(1.57e-4) relative L2 against independently computed FP64 LayerNorm
rounded to BF16. The FP32 residual sums had relative L2 (2.65e-8)
and maximum absolute difference (4.77e-7). The final FP32 normalized
output had (6.04e-6) relative L2. The measured row kernel medians were
0.97–1.02 ms for 1,536 rows. Each of its eight cores used 4,768 B of
program text, with 60,416 B of FIFO storage, parameters and stack.

A full 13-second capture repeated bit for bit. Relative L2 against
the same encoder with host normalization was 0.129 for final normalized
activations and 0.101 for cross-K/V. In Phlegm, the English, Hindi and
repeat-omission clips matched every token and timestamp. On the
123-second recording all routes produced 413 decoder steps and scored
17 errors over 269 words. The device-normalization route moved one
timestamp by 20 ms.

The five-window run averaged 7.499 s for device-resident normalization
and decoding. The host-normalization resident-decoder controls took
6.168 and 7.127 s, and the CPU-decoder control with fused FC1 took
8.756 s. Host normalization and block residual handling accounted for
0.239 s on the paired host controls. The device normalization kernel
took 0.345 s, including its configure calls. Configuration across the
whole encoder was 0.557 s, up from 0.380 s, with 227 versus 129 calls per
window.

The matched DMA-only control transferred 27,688,960 bytes per dispatch
with a byte-identical instruction stream. Alternating the two programs
in a shared-machine run gave medians of 0.809 ms for the full kernel
and 0.615 ms for DMA alone, a ratio of 1.32×. After deferring the
diagnostic FP32 readback, the final worker reproduced the encoder
capture bit for bit and the same 413-step trace in Phlegm in 7.526 s.

Evidence under `build/whisper-encoder-norm`

- `standalone-report.json` SHA-256 `716cc03fa998fd4bff137bac52a22ad1126ba5c961e110994309115583a3d8bc`
- `evidence/captures/summary.json` SHA-256 `5e6af404c43f9013b821891458057460a8782a4928a6d92cd34a2c8816661fda`
- `evidence/paired/summary.json` SHA-256 `cbe6ff96292a839afbfc7ba8e23656d63fd588032465ecbe02172d183938c92d`
- `evidence/paired/quality.json` SHA-256 `485627dd71b89977848fd5036e2503fe2f66096b85244a2203888d2756f07d0c`
- `norm-dma-floor.json` SHA-256 `b15199fce53e4eaeafb8b078d94233cbfa60f82499d7a99024e28d941f014ec9`

### Device-resident encoder attention layout

The shared encoder export accepts `--encoder-device-attention`. A
four-column stream reads the QKV GEMM's FP32 output directly, adds staged
FP32 bias and writes the three BF16 head-major attention inputs. Attention
drains into the next projection's row-major input, with all 36 padded rows
cleared before the drain. The two attention schedules use the same static
image. Set `OW_ENCODER_DEVICE_ATTN=0` to measure host packing and scatter
in the same worker and encoder export.

With real first-layer GGUF biases and random projections, 5,898,237 out
of 5,898,240 packed values matched the CPU FP32-add and BF16-round
reference bit for bit. The three differences were one BF16 step each.
The two FlashAttention schedules matched all 1,966,080 output lanes
after reshaping, including exact zero padding. Five representative rows
across all 20 heads had 0.0108 relative L2 against independent FP64
attention. The complete 13-second recording reproduced all 1,920,000
final encoder values and 15,360,000 cross-K/V values byte for byte with
device packing enabled and disabled.

QKV packing took 1.261 ms in the standalone NPU check. The row-major
and head-major attention dispatch medians were 6.204 and 6.272 ms.
Each packing core used 1,888 B of program text and 6,656 B of FIFO
storage plus its stack.

On the shared Strix Halo machine, the Linux Phlegm development build
with the Handy Q4_K_M GGUF matched tokens and timestamps with both
attention layouts on English, Hindi, the repeated-utterance fixture,
and the 123.35-second recording. The long clip kept all 413 decoder
steps and the prior 17 errors in 269 reference words. Device layout
averaged 7.202 s over the three trial medians. The two host-layout
controls averaged 7.487 s. Over the same five windows, host repack
and scatter took 0.411 s, while device packing took 0.230 s. GEMM
readback fell from 0.061 to 0.006 s. The device route made 259
configuration calls per window, up from 227.

The two CPU-decoder controls used the same device encoder, with
median inference of 6.674 and 8.358 s. The encoder itself took
4.379 and 5.355 s on these controls, compared with 5.345 s on the
resident decoder runs. Decoder time averaged 1.708 s on the NPU
and 2.538 s on the CPU. Record the service ranges alongside the
decoder speedup because the encoder timing varied across the controls.

A CPU, NPU, NPU, CPU repeat on the same stack gave trial medians of
8.561, 6.796, 7.205 and 8.267 s. All four produced the same 413-step
trace. The NPU decoder averaged 1.659 s for 413 steps (4.02 ms/step);
the CPU decoder averaged 2.893 s (7.00 ms/step).

The matched QKV packing control retained the same 35,404,800 bytes
and byte-identical instructions. Median dispatch was 1.324 ms with
arithmetic and 1.075 ms for transfer alone (1.23×). The matched
FlashAttention control kept the Q/K/V traffic, V and K replays,
cascade transfers and row-major drain while removing the attention
arithmetic. The two schedules shared byte-identical instructions
and moved 66,846,720 DDR bytes. Medians were 6.513 and 2.501 ms
(2.60×), or about 4.0 ms per block above that transfer control. The
encoder still spends about 0.57 s over five windows on configuration.

The optimized FlashAttention stream initializes QK accumulators
directly and sums each exponent vector as it is emitted for PV.
Independent variants passed three activation scales bit for bit.
The combined stream also matched every output at those scales and
reduced the top core's program text from 15,488 to 14,416 B. Against
the same DMA instructions and inputs in a paired repeat, the original
took 6.482 ms, the combined stream 6.251 ms and the transfer-only
control 2.479 ms. The combined route was 2.52× this floor.
The full English encoder and cross-K/V captures matched byte for byte.
Phlegm matched every token and timestamp on all four recordings. On
the 123.35-second clip, the original math took 7.208 and 7.097 s.
The two optimized runs took 6.759 and 7.157 s. Attention dispatch
across the five windows averaged 1.117 s in the optimized trials,
down from 1.209 s. Encoder GEMMs and decoder timing also varied
across those trials.

Evidence under `build/whisper-device-attention`

- `kernels/whisper.elf` SHA-256 `fccc00f25b6d05686b024689868042509de6edd49664ec9c0f8e5d69a1f063f3`
- `layout-report.json` SHA-256 `b116ccff8f43a12e81b3e76779b8ddf37e18d889f8f7085dd3785b6041bcf683`
- `capture-report.json` SHA-256 `eff92c6eda10cabefedde4f80059aefb0a606f1bbb9ab8736003ca568c22e242`
- `evidence/paired/summary.json` SHA-256 `de85ed6129636a63d75688a91a23b314f3a653ba66d48b8f24b05bf79f75375b`
- `evidence/cpu-abba/summary.json` SHA-256 `895b7dacb21b8707ee69aeea62012745f89a053de8ecd47cb395fcab6da9562a`
- `pack-dma-floor.json` SHA-256 `219c13c676da2e0a1029c51dca0c3b931beb6a1544bf3c1a7ac22fe9d614a539`
- `fa-dma-floor.json` SHA-256 `8181936ff618eca94a4cc4dd384e9620bc74e437c8d0f06c1dcc1aa6abbbee65`
- `fa-variants.json` SHA-256 `44edefbe937c19f314db2ff1ca48a427c27ba03fdca038433cb36927cb9965c1`
- `fa-combined-variants.json` SHA-256 `0f2c866ba19fc5d67dd2223324c42ef3cdffa4dfe32ffd04ffeb238b7eace362`
- `optimized-kernels/whisper.elf` SHA-256 `0d176cf0a1951869dc542321badbaa5f763e7f350858385476aeb53ead6f597a`
- `evidence/optimized/summary.json` SHA-256 `19b2c3a68eb77c7a457a2449671a6bdd59a3864ecc47bf2b841f02bb9d766f5b`

### Device-resident convolution stem

`--encoder-npu-stem` links the convolution activations into the resident
encoder. Conv1's packing stream applies FP32 bias and GELU to pairs of
adjacent frames, rounds once to BF16 and writes directly into Conv2's
three-tap input. It reuses the previous odd frame within a column and
seeds the first row in other columns with the necessary left frame.
Conv2's stream applies bias, GELU and positional embeddings directly
into the initial residual buffer. Both streams write zero to padded
rows. The first convolution input still comes from the host's log-mel
and layout routines. The diagnostic stage hook retains the host stem.
`OW_ENCODER_NPU_STEM=0` selects the host stem in the same export.

The NPU tests used the actual Q4_K_M convolution biases and positional
embeddings, random projections at three scales, and nonzero sentinels
in the padded input rows. The maximum Conv1 BF16 relative L2 across
these checks was 0.000227. Conv2's FP32 maximum absolute difference
against the independent reference was 8.05e-6. The English encoder
capture repeated bit for bit within each route. The two routes'
final encoder output and cross-K/V had relative L2 differences of
0.131 and 0.0972, respectively.

Two degree-eight Chebyshev interpolants reduced the warmed dispatch
medians with byte-identical DMA schedules. The declared FIFO, scratch and stack budget totals
47,616 B per Conv1 core and 39,936 B per Conv2 core. The compiled first core used 3,528 and 2,760 B of
program text. The measurements below are host-observed milliseconds
on Strix Halo Linux with system XRT 2.21.75.

| Stage | Original polynomial | Two-interval polynomial | Transfer-only | Optimized over transfer |
|---|---:|---:|---:|---:|
| Conv1 activation and Conv2 layout | 3.642 | 3.034 | 0.609 | 4.98× |
| Conv2 activation and positions | 1.942 | 1.628 | 0.564 | 2.89× |

The original polynomial's Phlegm trials on the five-window recording
measured 0.030 s of device stem work in place of 0.121 s of host GELU
alone. The total inference medians ranged from 6.819 to 7.008 s with
the device stem and 6.733 to 7.036 s with the host stem. Configuration
calls rose from 259 to 262 per window. English, Hindi and the repeat
boundary fixture matched all tokens and times. The long case changed
capitalization on “Last Judgment” and moved one timestamp by 20 ms.

With the final two-interval stem in both configurations, Phlegm
ran CPU, NPU, NPU, CPU decoding in 8.212, 6.988, 6.971 and 8.245 s.
All four produced the same 413-step trace including timestamps.
Compared with the host stem on that clip, the optimized device
stem kept the same text tokens and moved a single timestamp by
20 ms. The NPU decoder averaged 1.710 s against 2.898 s on the CPU.

Through `phlegm serve`, both stem routes made 50 word errors over
1,150 reference words on 73 LibriSpeech clips and 17 over 269 on the
123.35-second clip. Two short transcripts differed. One changed the
capitalization of the first word. The other changed one substitution
to a different substitution with the same error count. The long
transcript matched after normalization.

An independent BO experiment chained the ELF and XCLBIN variants of
the Conv2 activation in both orders. Six trials in each direction
matched the explicit host round trip bit for bit, even with separate
XRT device handles and no host access to the intermediate buffer.
This verifies the sharing mechanism for the planned cross-K/V cache
offload. The worker still builds that cache on the host.

Evidence under `build/whisper-stem`

- `kernels/whisper.elf` SHA-256 `8771b130b9854e12ff5bed8392d310968ddc601f8559b94c5c4402c521a1df1d`
- `standalone.json` SHA-256 `e74142cc68a25dd7d57f46f766a45c4d5138b21c0773ccc2ce136aa4438bc0dc`
- `evidence/paired/summary.json` SHA-256 `afa6acf684958e621845fda20e8bdc4bedc603019fd5d79d86fa7d2a83437da8`
- `fast-kernels/whisper.elf` SHA-256 `ead1375712e39732bd3032f5c5d9b878d17a6616629c725782244f2846f5d540`
- `fast-capture.json` SHA-256 `f14cd32e44e27aa01798050db395f214d483c213dd7c59122b06d3c5b71feced`
- `piecewise-standalone.json` SHA-256 `20c7a9fd958c081ce0c6b1d9438fdb98acd830cf5fbffd2113a20d505703eb51`
- `dma-report.json` SHA-256 `73b42ff8277a2498c986c45323290c3d5781d00a056d1307ca0e61fd849ae351`
- `evidence/fast-paired/summary.json` SHA-256 `3d3716dd48fbad28770f11bdfcd1a588886d76addc85c1c6ac73ca2afd9a13a1`
- `corpus.json` SHA-256 `5ce496ac11853b769ac424ca1b4b6bb7c33dbdb1058919c97518c7253e742340`
- `shared-bo.json` SHA-256 `19e758d85a0b257edadfd938cafe0dc9774700878e570018efbb3a592e2675c5`

### Device-resident cross-attention cache

`--encoder-npu-cross-cache` links the resident decoder cache packer into
the encoder ELF. Its input aliases the FP32 cross-K/V GEMM output.
Its output is a device-wide BO shared with the decoder XCLBIN.
Each core adds the staged GGUF bias, rounds to BF16, finds a scale
per 64-value row and emits INT8 codes plus the BF16 scale. It writes
the existing decoder record layout, with distinct key and value tile
orders and zero codes plus unit scales in padded frames. The decoder
still initializes window metadata and its self-attention state before
the packer runs. `OW_ENCODER_NPU_CROSS_CACHE=0` selects the host cache
from the same export. Requests that select the standard decoder
still download the encoder projection it needs.

The CPU reference used direct tensor reshapes, independent projection
bias and division followed by round-to-even. A diagnostic capture from
the actual encoder graph matched every scale byte and all 15,728,640
codes, including 28,879 half-integer inputs. The standalone signed-tie
case also matched all codes. A separate test that subtracted and
re-added a random FP32 bias to the captured projection changed 54
codes by one INT8 step. That input exposed a small difference in
bias addition at BF16 rounding boundaries.

The 8-column packer used 5,472 B of program text on the first core.
The configured per-core FIFO and stack size was 27,264 B. The original
packer and its transfer-only control used byte-identical instructions
for 79,175,680 bytes. On Strix Halo Linux and system XRT 2.21.75,
warmed dispatch medians were 5.694 and 2.221 ms in the first pairing
and 6.119 and 2.284 ms in the repeat, or 2.56–2.68× the matched floor.
A residual-based rounding variant and a conditional refinement near
rounding ties both passed the numerical check and ran slower
(6.929 and 7.191 ms in their respective pairings).

In Phlegm, the host and device cache routes matched all tokens and
timestamps on English, Hindi, the repeated-utterance fixture and
the 123.35-second recording. On the long clip, the two device-cache
trial medians were 6.817 and 6.985 s, compared with 7.005 and
6.986 s for the host cache. Host bias, GEMM readback and decoder
gather together averaged 0.122 s across five windows. The device
packer and the remaining decoder initialization averaged 0.036 s.
The cache route added one encoder configuration per window.

Phlegm serving matched the exact text of the host cache on all
73 LibriSpeech clips. Both scored 50 errors over 1,150 words, and
both scored 17 over 269 on the long clip. In a single worker, a
word-alignment request and a prompt request selected the standard
decoder between two greedy requests. The two greedy responses
matched and both used the shared device cache.

Evidence under `build/whisper-xkv`

- `kernels/whisper.elf` SHA-256 `8be0806df478e20778ca889cb9da725b2036aeaf00f810e59c782a727cabbc61`
- `capture.json` SHA-256 `7538733e4f23f76a73acabeffe28be4b4e0490508d5fa1e2dc5fb5e7ac609aa9`
- `standalone.json` SHA-256 `edbc3bd9a5cd0dab73491616ba2757cf5d09dccfca62f2e7680dccf3e9246eac`
- `dma-report.json` SHA-256 `225105218e80e08bd787e7dbb78847543f8ff903f787cbcceb4e9b583604fd28`
- `dma-report-near-tie.json` SHA-256 `0c203909d05735fecf464650824b9df8b97ad1ba0a8fb5c2b672500176f0d7bf`
- `evidence/paired/summary.json` SHA-256 `d8559a4fdce9b021482f796421dadafeda69bbf79deb441aa4246248f4b5963d`
- `corpus.json` SHA-256 `376e5b72e721cb983d8615b236307d133bbb9af62b319036f49c277663f32e28`
- `mixed.json` SHA-256 `7e29e9a7b8adc11aa7f1d7b043ce9be73c32b6ced2eb92d8592bb146f4773b78`

### Device-resident audio frontend

The development export enables this route with
`--one-context --fuse-encoder-fc1 --encoder-gelu-polynomial
--encoder-npu-norm --encoder-device-attention --encoder-npu-stem
--encoder-npu-cross-cache --encoder-npu-frontend`. The worker uses the
frontend when the marker and resident stem are available.
`OW_ENCODER_NPU_FRONTEND=0` selects the host frontend for comparison.

PCM windows enter with their valid sample count. The device applies
reflection and zero padding, computes the 400-point Hann DFT and the
128-band mel projection, then reduces the window maximum. The final
stream applies the logarithm and dynamic-range floor and writes BF16
rows directly to Conv1's input BO. Spectrum, energy, and log-mel
intermediates stay on the device. The worker still handles media
decoding, PCM transfer, silent window skipping, timestamp-based
window advance and output assembly.

The DFT uses three plain BF16 products in one widened GEMM (high × high,
low × high, high × low). Emulated BFP16 gave a maximum pre-rounding
log-mel error of 1.42 on a full speech window. Plain BF16 reduced it to
0.00086 in the paired DFT and filter probe. The complete device chain
matched every packed PCM value across five fixtures (short speech,
30-second speech, a quiet tone, window-edge impulses and silence). It
also matched the energy maxima and convolution tap layout, including
the padded rows. BF16 log-mel relative L2 against the FP64 reference
was 0.00066 on short speech and 0.00359 on full speech.

The paired Phlegm development benchmark used the same device stem,
cross-K/V packer and resident decoder with either frontend. The
13-second English, Hindi, repeated-window boundary and 123.350-second
English traces matched with every token and timestamp. The known
repeat-omission behavior persisted on both routes. The long trial
averaged two medians per route, each with one warmup and two timed
requests. It took 6.796 s with the device frontend and 6.886 s with
the host frontend. The five windows spent 25.5 ms in the device
frontend versus 68.5 ms in host log-mel plus 3.2 ms in host Conv1
layout and BF16 conversion. The device frontend used six extra
encoder configuration calls per window, with two GEMMs sharing one
family. Requests still used about 1.69 s in the resident decoder
across the same 413 steps.

A separate CPU/NPU/NPU/CPU comparison used the NPU encoder blocks
on both routes, with the CPU frontend and CPU decoder on the baseline.
For the same 413 steps, the NPU route took 6.902 s, versus 8.664 s
with CPU decoding. Decoder time was 4.16 ms per step on the NPU and
7.92 ms per step on the CPU. This was a shared Strix Halo with Linux
`7.2.15-1-omarchy`, system XRT and AMD XDNA plugin 2.21.75, and eight
host threads. The comparisons use Phlegm's development build and
retained identical tokens and timestamps across both routes and
all repeats.

Phlegm serving kept the word error counts at 50 of 1,150 words on
73 LibriSpeech clips and 17 of 269 words on the long recording. Two
short transcripts differed in spelling or capitalization, with
unchanged word error counts. A single worker also handled prompt
conditioning and word alignment on the standard decoder between
two identical greedy responses. All four requests used the device
frontend. On the pinned German, Spanish and French MINDS-14 clips,
clean word errors were 129 of 673 with the host frontend and 132 of
673 with the device frontend. The 15 dB noise pair scored 143 and
142 of 673, respectively, on identical audio inputs.

Evidence under `build/whisper-frontend`

- `kernels/whisper.elf` SHA-256 `2a92b1e3a7bf170df93dd234b9e512802e0b607ff221abd558d4bfa713f05258`
- `gemm-report.json` SHA-256 `fecab90e823b89ba0baefbd9017435e1aceff8a1d85db74047fad1064aa477f6`
- `stage-report.json` SHA-256 `23aef0f9ef00de27a8c21c38813465a59f74cfb12062c4dcb8065620a7540167`
- `evidence/paired/summary.json` SHA-256 `a5036e472e27c06ac2ae6cb68417441add873ca1e305cddbcf7dbf6efdcb3e0a`
- `evidence/paired-long/summary.json` SHA-256 `b9eaa9b6431ae6aaa044ac888ebcc72c5e26c721dd519cf089768d8e63a6b138`
- `evidence/cpu-abba/summary.json` SHA-256 `11106bef175804bec9809da36c5590f3bb631e95946ad42016796d0c46e84453`
- `corpus.json` SHA-256 `5f6a6023871ede3f4f99b02e75dbffd4807a21cc5f3b524f4b4a569caf560b5f`
- `mixed.json` SHA-256 `7e29e9a7b8adc11aa7f1d7b043ce9be73c32b6ced2eb92d8592bb146f4773b78`
- `multilingual-0.json` SHA-256 `beb621866bd12507d9525ca161178df9e868a760a0571b9173b3d8a06377815b`
- `multilingual-1.json` SHA-256 `8d5c784dfaf6594be6db478296fac0d394b09068d9f4fc04c53c8155c23bd6dc`

### Encoder projection transfer controls

The projection controls preserved the FIFO acquisitions, completion
barriers and byte-identical DMA instruction streams at production
geometry while leaving out the arithmetic. The active and control
kernels used the same device buffers. These are medians of warmed,
paired dispatches on the shared Linux Strix Halo system.

| Operation | Active | Transfer control | Active / control |
|---|---:|---:|---:|
| QKV | 4.373 ms | 4.349 ms | 1.006× |
| Attention output projection | 1.561 ms | 1.493 ms | 1.046× |
| FC1 bias and GELU | 7.188 ms | 6.054 ms | 1.187× |
| FC2 | 5.631 ms | 5.776 ms | 0.975× |

The FC2 pair was within 2.5% in
this trial. These controls measure the transfer schedule of the
current design. Reducing repeated transfers or improving locality
can lower that schedule's own floor. In the five-window application
run FC1 and FC2 took 2.18 s together, and FlashAttention dispatch
took 1.12 s at 2.52× its matched transfer control. Frontend changes
have a much smaller impact on total latency.

`build/whisper-encoder-dma/floor.json` SHA-256
`35f9971250db830d4f60d7a00123d11321129f0ae68787ae08f4264d289cb61e`

A separate locality probe changed the weight tile order from
`k,n` to `n,k` so consecutive K tiles for a given output slice
were contiguous. The output buffers matched bit for bit. Paired
active times moved from 4.370 to 4.213 ms for QKV, 7.071 to 6.972 ms
for fused FC1, and 5.495 to 5.249 ms for FC2. The runtime still uses
the existing packing order. Raising the pending task group count
from two to three caused a QKV timeout at the production shape.

`build/whisper-encoder-schedule/schedule.json` SHA-256
`192efd1a09f902eb66ab9c97599a7bebf65835b8ec7b1f135a33768b6c9b7184`

Pretransposing the 8×8 key subtiles let QK consume them without the
core transpose. Preserving the K-major order of blocks was necessary
for parity. The corrected variant matched every output at three
input scales. Its warmed median was 5.783 ms versus 5.789 ms for the
existing kernel and 2.404 ms for the transfer control. The difference
did not justify a new packing route.

`build/whisper-fa-k-layout/report.json` SHA-256 `ce76d5cd00893411158709c20011f8f98faf3021d72030cbf4af4199451f1615`

### Taller encoder projection tiles

Plain BFP16 projection streams now use 96 activation rows per core tile at
the 32-column geometry. The K dimension stays at 64 per tile and the packed
weights keep their existing layout. The main QKV projection reads each
weight panel four times per window, down from six. The old and new
streams matched every FP32 output bit on two input pairs for each shape.

| Operation | 64-row active | 96-row active | 96-row transfer control |
|---|---:|---:|---:|
| QKV | 4.411 ms | 4.223 ms | 3.913 ms |
| Attention output projection | 1.522 ms | 1.395 ms | 1.517 ms |
| FC2 | 5.584 ms | 5.281 ms | 5.217 ms |
| Cross-K/V | 11.831 ms | 10.705 ms | 10.785 ms |
| Conv1 | 1.124 ms | 1.067 ms | 0.927 ms |
| Conv2 | 4.139 ms | 4.029 ms | 3.907 ms |
| Plain FC1 | 5.778 ms | 5.331 ms | 5.265 ms |
| Fused FC1 bias and GELU | 7.292 ms | 6.669 ms | 5.356 ms |

Each transfer control used byte-identical DMA instructions to its active
stream. Medians came from warmed, order-rotated trials on the shared Linux
Strix Halo. The QKV floor fell from 4.339 to 3.913 ms. The 128-row QKV
variant with 32-wide K tiles raised its floor to 6.436 ms. The 128-row,
64-wide K variant needed single buffering and its 4.373 ms transfer
control was level with the 64-row schedule. At 96 rows fused FC1 retained
all BF16 output bits on two input pairs. Its control fell from 6.037 to
5.356 ms, leaving a 1.25× active-to-control ratio.

The first integrated run changed the plain projections and kept the
64-row fused FC1 as a control. The warmed 123.35 s Phlegm median fell from
7.228 to 7.137 s. Encoder time moved from 4.912 to 4.811 s. The old
and new routes also kept tokens, adaptive scores, segments and word
timings identical for Hindi and prompted English requests. Both raw
cross-K/V and packed decoder caches were byte-identical for 13 s and 30 s
windows.

The final export also moved fused FC1 to 96 rows. The same 13 s and
30 s cross-K/V and packed-cache comparisons passed. On the 123.35 s
recording, the resident NPU decoder took 2.253 and 2.337 s. Full requests
took 6.974 and 7.230 s. The CPU decoder took 3.298 and 3.215 s, and
full requests took 8.118 and 8.136 s. The decoder comparison used the
same updated NPU encoder, with the CPU route's host cache and word
alignment. All four routes used 413 steps and matched language, tokens
and segment boundaries. The resident revisions also matched adaptive
scores and word timings in long, Hindi and prompted English requests.
The median FC1 dispatch total across the long recording fell from
1.231 s with 64 rows to 1.145 s with 96. Request wall time changed from
7.166 to 7.102 s in the same paired run.

The Phlegm development build also ran `bench transcribe` on the final
export in the resident greedy route with automatic language and segment
timestamps. After one warmup, it reported 6.398 and 6.451 s for the same
five-window, 413-step recording.

Evidence under `build/whisper-encoder-taller`

- `timings.json` SHA-256 `4dafeb038a19a397619b5bba31b48541dadabfeac97cf3c5b5b91198dfccc2f5`
- `projections.json` SHA-256 `a1dfc7e8e607de0b953f3bae45e9c82118a807e602f6f930d1ad001d79e952a5`
- `fused-projection.json` SHA-256 `8ec47bbffafd7c1f374caef5d7a5daf3058e18f7e93b622cce05429d53ec2f27`
- `kernels/whisper.elf` SHA-256 `aa68b7bfcb9d91869ba7541c6916b0ba9ea4b14d357409d97b6bd83cdebc8631`
- `worker-measurements.json` SHA-256 `872f11a8ee92d850bb027ff8a3306684574cb826730ceb012cc93f5642e004fc`
- `fused-kernels/whisper.elf` SHA-256 `3d9c51e75274e14ca6a87cac6bd8c5c59983f555a3e4161cf7440a896653482f`
- `fused-evidence/worker-measurements.json` SHA-256 `6a5c6ea033449390533a281e4b3a566684d0c6ab5d63fa5f3a497c1c70cce2b0`
- `fused-evidence/phlegm-bench.out` SHA-256 `a3bd4cb5a83d5c0514d81ac7604c6601d34d6bffc840cace3a2e3e82d6c00fe6`


### FlashAttention phase controls and fused score maximum

The phase controls left the shim transfers, FIFO schedule and
cascade traffic intact. On the 1,536-position shape, omitting QK
lowered the median paired time by 12%, omitting PV by 8%, omitting
the local softmax update by 21%, and omitting rescaling and final
normalization operations by 24%. These measurements overlap and
do not sum to the full dispatch cost.

The revised QK computes each row's maximum directly from the BF16
score vectors it writes. The padded key block recomputes the maximum
after masking. The online-softmax rescale evaluates the same
polynomial and applies its binary exponent directly. The input
to this rescale is nonpositive, with a lower clamp that keeps the
result in the normal FP32 range. An independent software replay
checked 32,642 zero, finite negative and negative-infinity BF16
differences and matched the FP32 scale bits in every case.

The combined variant matched all 1,966,080 BF16 output elements
at each of three activation scales, including the padded rows.
Its warmed dispatch went from 5.862 to 5.566 ms in paired trials,
with a median paired reduction of 4.7%. The byte-identical
transfer control took 2.475 ms, putting the new route at 2.25×
the measured floor. The exponent change alone saved about 2.2%.

The separate PV rescale fusion matched bits but added 4.1% in
the paired trial. Folding the running sum update stayed within
half a percent of the baseline. A 96-key variant reused local
buffers and reduced online update frequency. The three sampled
heads had FP64-relative L2 errors comparable with the 64-key
route. Its padded query packets moved more bytes and its median
was 5.848 ms, versus 5.762 ms for 64 keys. The matched transfer
controls took 2.726 and 2.499 ms, respectively. The shorter
cubic rescale was faster in isolation and changed BF16 outputs.
The export keeps the original polynomial coefficients.

The full export kept all cross-K/V projection bytes and the
packed decoder cache bytes identical for a 13-second window and
a full 30-second window. Phlegm retained all tokens and timestamps
for short English, Hindi, the repeated-window boundary and
123.350 seconds of distinct speech. With one warmup and two
measured requests in each trial, the 123-second trial medians
were 6.818, 6.660, 6.632 and 6.692 s in baseline, candidate,
candidate, baseline order. The averages were 6.755 and 6.646 s.
Attention dispatch across all five windows fell from 1.104 to
1.049 s. The shorter boundary fixture took 2.125 and 2.187 s
in its single ordered pair. The runs used eight host threads
and system XRT 2.21.75 on the shared Linux Strix Halo.

Evidence under `build/whisper-fa-phases`

- `phases.json` SHA-256 `ef74c2e837fe56c479005136d7d3e07fa30356f8a916d6ae41a5fd81b4edd615`
- `fusions.json` SHA-256 `b65f5051c4426098bb3aea85d2860ef89e98a0d9880a3010f9aaca86dadac10d`
- `rescale.json` SHA-256 `0f3ca9c66c9e420b2b62875df71f591362820c74eceae191a4e58ea146b343a6`
- `math.json` SHA-256 `af53f838cf25d71cc7410b668cde5e27c9953dd06cc852aa02a6bb01b81ccd23`
- `exponent-equivalence.json` SHA-256 `6a91d639ea1ee2fc0f838ccdfb85d6283dbbc6d6276874dfc6b2487261f76882`
- `wide-report.json` SHA-256 `5f138702a0e78b98a9fb72c870952e1695945ece693c06655c74a788acb6990c`
- `kernels/whisper.elf` SHA-256 `8064176eb9ba1bec52c4058df327643d6f55361c0941a5544391772ec202e969`
- `evidence/paired/summary.json` SHA-256 `97f4f388537736bafc5b0c6eacf0ff4ea9fedfe6b298dbb690638291144453b3`
- `mlk-candidate.f32` SHA-256 `781102c1291f16886730703a21d5b5a2d30b8c7dfd0cd6b39728cf758243105d`
- `mlk-candidate.bin` SHA-256 `c406915e8cf71b9d3228c20bc0edd4278247ea883c85367052b40ce896c37a86`
- `full-candidate.f32` SHA-256 `599307365ea5ef891b9fbe45e90357b8c01567d2bf47b40ed402dfa617e45cc9`
- `full-candidate.bin` SHA-256 `b92b6bea13059e0321d913e594ed986499e2b57a68fdaaac9c20fbc02d7f158e`


### FlashAttention first-tile initialization

Each cascade stage now initializes its local maximum, running sum and PV
output from its first key/value tile. The first PV multiply writes a fresh
accumulator. Subsequent tiles still apply the original BF16 rescaling and
FP32 sum update. The core releases each input FIFO after its matrix multiply
so DMA can refill it during the remaining arithmetic.

All variants matched each of the 1,966,080 BF16 output elements at three
input scales, including the padded query rows. The standalone replay used
the same DMA instructions and buffers for the baseline, candidates and
transfer-only control. Measurements used Linux Strix Halo with system
XRT 2.21.75.

| Change | Median paired change vs. baseline |
|---|---:|
| Earlier input FIFO release | −2.9% |
| Earlier release and in-place FP32 sum update | −3.9% |
| Earlier release and direct first-tile initialization | −5.5% |
| Earlier release, first-tile initialization and in-place sum update | −4.2% |

The selected first-tile kernel took 5.478 ms versus 5.745 ms for the
baseline and 2.560 ms for the transfer-only control. It remains 2.14× the
transfer floor. Checking for unity before rescaling PV did not produce a
repeatable speedup. The full export preserved all cross-K/V projection
bytes and packed decoder-cache bytes for both 13 s and 30 s windows.

In three warmed trials per route, the 123.35 s recording took a median
7.483 s with the old attention and 7.406 s with the new kernel. Its five
windows spent 1.086 s and 1.029 s in attention dispatches, respectively.
Both routes used the same Q4_K_M worker with the resident sampled decoder
and device-to-device alignment. The long recording, Hindi speech and a
160-token prompted English request matched all token IDs, segment
boundaries, word timings and adaptive window scores.

The updated encoder also ran with the CPU decoder, in CPU, NPU, NPU,
CPU order. All four requests used the updated NPU encoder and took
413 steps over five windows. CPU decode took 3.260 and 2.785 s, and
the requests took 8.461 and 7.860 s wall clock. Resident NPU decode
took 2.319 and 2.328 s, and requests took 7.382 and 7.390 s.
All four runs matched token IDs, language and segment boundaries.
The CPU decoder used its host cross-cache and alignment paths.

Evidence under `build/whisper-fa-update`

- `results.json` SHA-256 `eef81e754b4db766c56f5a46574a905ad163af8cd025234059d2aec6c654b39d`
- `first-pass.json` SHA-256 `d51eed2025cc78e79d78648b30570f6eef08ebd9c935e28993cde9af4cb9a087`
- `kernels/whisper.elf` SHA-256 `129a9c6396af4e934fe6de4ac1e53c662b98ef4dc5cd69d62e51f609f213299c`
- `worker-measurements.json` SHA-256 `558c85a3e951d834bab098f0a9fc6d7abccf6f62a4300e634805f6c3744e14df`
- `cpu-pair.json` SHA-256 `332d9b5cb4114bf8ba7e87822092ee4c0a35d0dd608d0fc6e964a79b9a5f2671`


### Normalize directly into the FlashAttention output

The top cascade tile now writes its normalized BF16 result directly into
the output FIFO. This saves a local write and read of the whole tile
before the memory tile rearranges the 8×8 blocks into rows. Padded
queries are still cleared before draining. The variant matched
1,966,080 BF16 elements at each of three activation scales and retained
the same DMA instruction bytes as the baseline and transfer-only builds.

Across three paired replays, median paired dispatch time improved by
1.1–2.3%. One replay measured 5.52 ms with direct output, 5.68 ms before
and 2.59 ms for the transfer-only control. Fusing the cascade's two
rescale operations and its addition preserved output bits and lost
time. Vectorizing reciprocals across groups of query rows also
preserved bits and gave a gain within the variance of direct output.
The integrated export retained byte-identical cross-K/V projections and
packed decoder caches on 13 s and 30 s audio windows.

With this encoder and the guarded greedy device alignment bundle, the
123.35 s Phlegm requests took 6.453 and 6.505 s. The CPU decoder with the
same encoder took 8.063 and 7.944 s. Median decode time was 1.674 s on
the NPU and 3.114 s on the CPU. The four requests produced the same
token IDs, segment boundaries and language over 413 decoder steps.
With the guarded NPU decoder on both builds, summed attention
dispatch time moved from 1.024 to 1.006 s and median request time from
6.549 to 6.479 s. NPU word timings also matched on the long recording,
English with leading silence, prompted English, Hindi and Mandarin.

Evidence under `build/whisper-fa-cascade`

- `results.json` SHA-256 `c0dc767d5346acf4ed0b42c65d1d2f81430f718b1bf147f39ce79f0662407fb1`
- `normalize.json` SHA-256 `754377f4d0b0eef829fa0f439653b3e4f8f52acd9f492f71cbba32880d4bcc03`
- `kernels/whisper.elf` SHA-256 `40916e0998d60a9784506272233a9d59790deb6f94424f6bc17408d4c5473b62`
- `worker-report.json` SHA-256 `92c6282a9d6fc726e762f4cf1e93665c64a0fc70eb69f27e6295baa7e35d0954`


### Queue the next FlashAttention block before waiting

The FlashAttention runtime submits the next query block's Q, K, V
and output DMA tasks before waiting for the previous block's output.
This lets the existing memory-tile ping-pong FIFOs stage data while
the array computes. The selected schedule holds two blocks in
flight, keeping the same local tile shapes, arithmetic and DDR
extents. A transfer-only build for each schedule used its exact DMA
instruction bytes. The active builds matched all 1,966,080 BF16
outputs at three activation scales.

| Schedule | Active dispatch | Matched transfer control |
|---|---:|---:|
| One block in flight | 5.30 ms | 2.43 ms |
| Two blocks in flight | 3.00 ms | 1.75 ms |
| Three blocks in flight | 2.99 ms | 1.84 ms |
| Eight query columns per head, two blocks in flight | 3.29 ms | 1.41 ms |

Doubling the query columns per head reduced the K/V reads per head
from six to three and the scheduled DDR traffic from 66.85 to 43.25 MB.
That schedule had the lowest transfer control and ran slower with
attention arithmetic. Without overlapping the tasks, the wider
broadcast took 5.32 ms across both shim placements. Four blocks in
flight timed out on both tested shapes. The three-block schedule
reached the same active speed as the two-block schedule. The selected
route was 1.72× its matched transfer control.

In Phlegm on the 123.35 s recording, the two-block schedule reduced
median encoder attention dispatch time from 1.020 to 0.661 s.
Guarded NPU requests with device word timing took 6.159 s, down from
6.518 s. The CPU decoder took 7.719 s with the same pipelined NPU
encoder. Both decoders produced the same 413-step trace, tokens and
segment boundaries. On the NPU, both builds matched word timing on
the long recording, English with a silent lead-in, prompted English,
Hindi and Mandarin. The short and full encoder windows matched
cross-K/V and packed-cache bytes. The standalone head-major
attention layout also passed bit parity at all three scales.
The Phlegm development CLI reported a median 5.958 s for guarded greedy
transcription with segment timestamps.

Evidence under `build/whisper-fa-bandwidth`

- `results.json` SHA-256 `fe45de4dc2ad93e08908a248a1c21db6cd1c99080cbe6fb80ec393af77878186`
- `pipe3.json` SHA-256 `f8b8572e7f78cca7bb743969e9565d316427b4248df743058c97ae92c4cf54af`
- `split_pipe3.json` SHA-256 `6202225ee99fc657d74b7adf6c4851c9eebf217ef19f8dcae80bbfd36a5de14e`
- `kernels/whisper.elf` SHA-256 `fee79cf93d32934b957812e5acc4b75027f1afd312a15058f12f706fb65692c4`
- `worker-report.json` SHA-256 `633b4a64d4d42c8e7e3d3a38ffd33df55128edf9202ef048360c62231aa03709`
- `phlegm-bench.out` SHA-256 `01c5b26c3cb33a2776cf06521795c1f34bae3fb25175ed6a5843fcbbc789e6b0`


### Write packed QKV directly from the projection

The fused QKV stream adds the FP32 bias on each compute tile and
rounds once to BF16. Its output DMA writes the Q, K and V head
planes directly. FlashAttention binds page-aligned views into
that output buffer. The appended weight tiles carry the bias
without a corresponding activation transfer. Plain projections
continue to read the original weight prefix.

The core uses nested loops for row groups and output panels. In an
earlier variant, dividing a flattened tile index by the panel count
lowered to a 128-bit multiply that Peano could not legalize.

The standalone fused stream matched every BF16 word from the
projection and existing device packer on two input pairs. Median
dispatch was 3.959 ms with fusion and 3.940 ms in the byte-identical
transfer-only control. The separate kernels took 3.938 and 1.271 ms.
The prototype results are in
`build/whisper-qkv-fused/report.json`, SHA-256
`00c3e0a3d88385ba5ec226fd3c55969585ecfbfd5bd81a08b784c9ebd00b85df`.

Pass `--fuse-encoder-qkv` with `--encoder-device-attention` to export
the fused stream. `OW_FUSED_ENCODER_QKV=0` selects the separate
device projection and packer in the same bundle. The integrated path
preserved cross-K/V and packed-cache bytes exactly on the 13 s
and 30 s windows. Over 123.35 s of audio, the guarded Phlegm route
used 1,185 encoder configuration dispatches versus 1,345 with
separate packing. Device packing time fell from 0.224 s to zero,
encoder wall from 4.440 to 4.217 s, and request wall from 6.180 to
5.984 s. With the same fused NPU encoder and CPU decoder, median
request wall was 7.538 s. Median decode time was 1.716 s on the NPU
and 3.200 s on the CPU for the same 413-step trace.

Both pack routes matched exact tokens, segment boundaries and word
timings for the long clip, English with leading silence, prompted
English, Hindi and Mandarin. The CPU decoder matched tokens,
language and segment boundaries on the long clip.
The Phlegm development CLI measured 5.814 s in the guarded greedy
route with segment timestamps. Its two measured trials reported
zero QKV packing dispatch time.

- `build/whisper-qkv-fused/kernels/whisper.elf` SHA-256 `5bd33efc85c15e3f652e258a075c63db40f4b50df66a447d78b50d6a93439f9a`
- `build/whisper-qkv-fused/worker-report.json` SHA-256 `8bc29166328aa35ee2a689e082eff6c3c4a2c8d426b83748db2bf77a47b9cf14`
- `build/whisper-qkv-fused/phlegm-bench.out` SHA-256 `5dc68e845fcc827a5a94479ee0838d5ab12776175449cade82428cfc384bddd6`


### Replay on-chip K/V and double-buffer local attention inputs

The memory tile can retain a complete cascade stage's keys and values
and replay them across all six query blocks. With V alone retained, the
scheduled DDR extent fell from 66.85 to 47.19 MB per encoder layer.
Retaining both operands brought it to 27.53 MB. The combined route sent
row-major K/V over one memory-tile channel and applied the 8×8 layout
on each receiving core. The compiler emitted six memory-tile DMA
descriptors per buffer to replay it. Both routes matched all 1,966,080
outputs at three activation scales, including the padded query rows.

| Schedule | Baseline active | Candidate active | Baseline transfer control | Candidate transfer control |
|---|---:|---:|---:|---:|
| Replay V | 3.108 ms | 3.152 ms | 1.823 ms | 1.404 ms |
| Replay K and V | 3.014 ms | 3.074 ms | 1.785 ms | 1.227 ms |
| Double-buffer local inputs and reduce four softmax rows in parallel | 3.291 ms | 3.160 ms | 1.894 ms | 1.819 ms |

Each candidate was paired with its own byte-identical DMA instruction
stream. The replay routes reduced transfers but had no repeatable
active speedup. A diagnostic using the baseline transfer schedule
reduced median paired active time by 28% with the local softmax
updates omitted, by 20% with QK omitted, by 10% with PV omitted and by
5% with cascade and output arithmetic omitted. Those effects overlap.

The selected route doubles local Q/K buffering and doubles V buffering
on the three stages without an output FIFO. The cascade receives its
neighbor's partial in the score scratch after the final PV multiply.
The four-row FP32 reduction preserves each row's 4, 2, 1 addition tree.
The standalone test matched all BF16 words at three activation scales.
The median paired speedup was 4.2%, and the selected kernel retained the
same DMA instructions as the previous export. An independent FP64
softmax on three heads at each scale gave the same relative L2 errors
for the old and new kernels, from 0.97% to 3.19%.

The rebuilt head-major layout also matched every BF16 word. The
complete Phlegm export preserved all cross-K/V and packed-cache bytes
on the 13 s and 30 s windows. On the 123.35 s recording, the updated
guarded route with NPU word timing took a median 5.863 s, versus 5.899 s
before the attention change. Median attention dispatch across the five
windows fell from 0.654 s to 0.636 s. The request with CPU decoding and
the same updated NPU encoder took 7.534 s. All routes matched 413
decoder steps, tokens, language and segment boundaries. NPU builds
also matched word timings on both English cases, leading silence,
prompted speech, Hindi and Mandarin.

Evidence under `build/whisper-fa-v-replay`

- `replay-results.json` SHA-256 `6aaf136669cf35741631c01252cc4263a85e086ef4b81b3e9c2d7bb56aff9ddc`
- `replay-kv-results.json` SHA-256 `60f9671ad20625adf90ff2aed9edbc63d6b9a9e2c98a95667ced3385514958db`
- `replay-phase-results.json` SHA-256 `25f35ea98846e59e89410879f959f851a01917769974194221b96d8cf9269c49`
- `replay-combined-results.json` SHA-256 `d3d27a2c0238e00cb991f712b0fd1aeee671227bde1183eaf068d2b023c611e0`
- `kernels/whisper.elf` SHA-256 `c43bdb15aa9280bfa5ed938a2cd7b437755990134e8d3815d26c2531c83dbab8`
- `worker-report.json` SHA-256 `b608106b23dc224a5ed6ed7c87f48e6046ec969b8383cfdb8faf32acf39461af`
- `fp64-report.json` SHA-256 `22509c07c1b4fd9f8dc242871568f838dc953f6bbdcf50d05f8a79f2c9a6cb1c`


### Reuse fused FC1 weight panels across encoder row groups

Fused FC1 traverses one weight panel at a time and visits all four
384-row activation groups before loading the next panel. The shim fills
each 84 KiB panel once and its memory tile replays the existing packed
weight tiles. The core keeps the same 96×64×32 matmul and bias/GELU
operation. Each pair of row groups shares one activation fill and one
output drain per applicable shim. The schedule still allows two task
groups in flight.

FC1's scheduled weight reads fell from 55.05 to 13.76 MB per layer.
Activation reads and output writes were unchanged, so total scheduled
DDR traffic fell from 153.35 to 112.07 MB. The warmed dispatch fell
from 6.873 to 6.327 ms. The byte-identical controls fell from 5.613
to 4.887 ms. The replay kernel runs at 1.29× its matched transfer
control. Both inputs in the independent standalone replay matched
all 7,864,320 BF16 output words. The projection arithmetic and packed
weight bytes stayed the same.

The complete export preserved exact cross-K/V and packed-cache bytes
at 13 s and 30 s, and exact Phlegm tokens, segment boundaries and word
timing for all paired cases. Over 123.35 s of audio, median FC1 dispatch
time fell from 1.106 s to 1.067 s. Median guarded request wall time
was 5.765 s with replay and 5.704 s in the preceding export. Baseline
trials ranged from 5.588 to 5.820 s. The same replay encoder with the
CPU decoder took 7.414 s, with the same tokens and 413 decoder steps.
The development CLI measured 5.798 s with segment timestamps.

- `build/whisper-fc1-panel-replay/fused-projection.json` SHA-256 `3db66635386596e15012d5c9e1835cb157896729ce3bafd1a7cdc5e1fa6d6e93`
- `build/whisper-fc1-panel-replay/worker-report.json` SHA-256 `6072bfe5246c9570acd21b64bf79dea79adcfcaa56e91c211c6c6194c87695dd`
- `build/whisper-fc1-panel-replay/kernels/whisper.elf` SHA-256 `a711e4e942182085990ed5bbc2b6ebf4b193133b17ec3bc4e39cf08328571985`
- `build/whisper-fc1-panel-replay/phlegm-bench.out` SHA-256 `1b5722e785fbb2fd0e5cad6330f81117b00ca1f521dcd29b485a3c8e22092a89`


### Replay FC2 weight panels through the memory tiles

FC2's 5,120 input channels give each shim a 320 KiB BF16 weight panel.
One panel fits in the memory tile alongside activation and output FIFOs.
The compiled memory-tile high-water mark was 440 KiB. Every panel
streams from DDR once and feeds the same compute tiles across all four
384-row activation groups. The tile-major weight layout and FP32
output remain unchanged. The runtime holds two row-group task groups
in flight, with one activation row group per shim fill.

| FC2 activation schedule | Active | Matched transfer control |
|---|---:|---:|
| Baseline in the one-group bracket | 5.263 ms | 5.212 ms |
| Replay, two row groups per fill | 4.324 ms | 4.298 ms |
| Replay, separate A fills in a two-group task | 4.214 ms | 4.301 ms |
| Replay, one row group per task | 4.168 ms | 4.111 ms |

The one-group route removed 39.32 MB of repeated weight reads per
layer. The scheduled DDR volume fell from 138.94 to 99.61 MB.
The replay took 79% of the previous dispatch time and ran at 1.014×
its byte-identical transfer-only schedule. The two active input pairs
matched all 1,966,080 FP32 output words. The shared Strix Halo also
ran the attention output projection with panel replay at 1.215 ms
versus 1.317 ms in that bracket. The smaller gain is recorded as a
standalone result.

The single-context export adds `fc2_panel:fc2` alongside the existing
`gemm:fc2`. The worker uses the replay stream for an ELF with
`encoder_fc2_panel_replay` in its kernel manifest. Both streams use
the same activation, weight and output buffers.

The full export preserved exact cross-K/V and packed-cache bytes on
13 s and 30 s audio windows. The previous worker loaded the same
export and reproduced the legacy capture. Paired Phlegm requests
matched tokens, segments and word timing on English, Hindi and
Mandarin, including a prompt and a leading-silence case. Across
123.35 s of speech, FC2 time fell from 0.886 to 0.732 s and the
guarded request fell from 5.727 to 5.630 s. Both guarded routes
used 1,185 encoder configuration calls and 413 decoder steps.
The same replay encoder with CPU decoding took 7.245 s.
The development CLI took 5.526 s with segment timestamps.

- `build/whisper-fc2-panel-replay/projections.json` SHA-256 `8d9f4fbc5a987b46cb0e52e8756de90cba2192e56ea73b321d6ad92d9b7c0ad9`
- `build/whisper-fc2-panel-replay/phlegm-bench.out` SHA-256 `ebd31783ff129e8fd927731558f676dff1d44bfaca9b53bccb30d47da70a7bd5`
- `build/whisper-fc2-panel-replay/worker-report.json` SHA-256 `d3771f95298a4755fb2b0d35376b699308deda4b8f99154e48343f9d8f2c7a42`
- `build/whisper-fc2-panel-replay/kernels/whisper.elf` SHA-256 `083e9db8fb9e1363c3e03a719ec2b2075bd560a1470b0e7da2e9cd0014ace84c`


### Direct tile-major FC1-to-FC2 handoff

The standalone experiment writes FC1 output in time tiles of 96 rows
and channel tiles of 64 BF16 values. Adjacent FC1 shim columns write
the two halves of each channel tile. FC2 consumes the same device
buffer and reads each 96×64 activation tile contiguously. The legacy
row-major route, both tiled stages and the transfer controls ran on
the same buffers or equally sized corresponding buffers.

| Stage and activation layout | Active | Matched transfer control |
|---|---:|---:|
| FC1 row major | 6.360 ms | 4.798 ms |
| FC1 tile major | 5.864 ms | 4.260 ms |
| FC2 row major | 4.158 ms | 4.097 ms |
| FC2 tile major | 3.428 ms | 3.563 ms |

For two input scales, unpacked FC1 output matched every one of the
7,864,320 BF16 values. The full direct chain matched all 1,966,080
FP32 FC2 values per input.

The integrated ELF includes `fc1_gelu:fc1_tile` and
`fc2_panel:fc2_tile` under the same static configurations as the
row-major streams. The exporter checks both configuration pairs,
and the worker binds the tile-major streams together for the fused
FFN. Both layouts use the same encoder buffers. The plain FC2
entry point still consumes row-major activations.

The 13 s and 30 s encoder captures matched every cross-K/V and
packed-cache byte. The previous worker loaded the same ELF and
reproduced the row-major capture. The guarded Phlegm cases matched
tokens, segment boundaries and word timings, including Hindi,
Mandarin, an English prompt and an English recording with silence.

On the 123.35 s recording, median FC1 plus FC2 dispatch fell from
1.799 to 1.634 s. Guarded Phlegm inference took 5.506 s with the
new layout and 5.601 s with the row-major handoff. Both paths
used 1,185 encoder configuration calls and 413 decoder steps.
The same tile-major encoder with CPU decoding took 7.028 s.
The development CLI took 5.410 s with segment timestamps and the
default encoder selection on Linux.

Four bit-exact GELU scheduling variants changed the Horner loop or
the output loop unroll factor. They matched the same BF16 outputs
at three scales and used the same transfer instructions. Paired
active ratios ranged from 1.005× to 1.041× versus the existing
kernel, so the ELF uses the current polynomial schedule.

- `build/whisper-fc2-packed-activations/raw.json` SHA-256 `9a1d3e7c37d13b575512218bca09f39f11b35a1cb3a7bf98660ac82d6adc3e0c`
- `build/whisper-fc1-gelu-pipeline/raw.json` SHA-256 `2d2aa7d1b06731e30e867f78d1138544f4f0a03c634c349ee6c3ba46da86901a`
- `build/whisper-fc2-packed-activations/phlegm-bench.out` SHA-256 `50be6cd8f5d9a903665e3b63f8b12b5e9b199f289f4ea314b2c00d4f0385803a`
- `build/whisper-fc2-packed-activations/kernels/whisper.elf` SHA-256 `6e35b17f58f0c1decfd00c640dd75ef7fdaec19da5af726562efc71c22b8c732`
- `build/whisper-fc2-packed-activations/worker-report.json` SHA-256 `7ce984fa67e2184c8e0d26cc4540a9052910beeff5376cb94df2228228a7fad1`


### Resident package selects device inference by default

On a complete shared encoder export, `--resident-assets DIR` adds the
guarded greedy bundle, sampling ELF and word-alignment ELF to the
kernel directory. The copied greedy bundle remains linked to the
original `model.gguf`. Its existing model size, source identity,
modification time and generation configuration checks still run.
The unmarked export retains its existing explicit device overrides
and host decoder compatibility.

The marked package takes the default device paths from the kernel
directory. It starts without loading the software decoder and
requires the device PCM frontend, encoder attention and fused QKV,
shared cross-K/V, resident vocabulary sampling and device alignment.
The worker supplies random draws and Phlegm supplies adaptive retry
decisions. Word-alignment scores stay in device buffers for both
decoders.

```sh
python open_kernels/export_whisper_kernels.py --out MODEL_DIR/open_kernels \
    --one-context --fuse-encoder-fc1 --encoder-gelu-polynomial --encoder-npu-norm \
    --encoder-device-attention --fuse-encoder-qkv --encoder-npu-stem \
    --encoder-npu-cross-cache --encoder-npu-frontend --resident-assets RESIDENT_ASSET_DIR
```

With the same tile-major kernels, the explicit and packaged routes
agreed on tokens, segment boundaries, word timings and the adaptive
candidate scores for the paired requests. Those include a 123.35 s
English recording, leading silence, a prompt, Hindi and Mandarin.
The packaged worker ran the long request in 5.354 s, versus 5.362 s
with explicit asset paths. The packaged request used 413 decoder
steps and no host decoder. Phlegm's HTTP checks passed for English, Hindi
and Mandarin word timestamps, including exact 30 s offset after
leading silence. A forced adaptive retry and a positive-temperature
request both kept alignment on the device. A host-attention override
was refused before the worker became ready.
The default segment-timestamp CLI run took 5.300 s.

With the same source weights, the final package took 5.412 s in
the bracketed comparison and whisper.cpp took 11.995 s on 16 CPU
threads, or 2.22× the packaged time. The CPU reference used its
default OpenMP wait policy, while the earlier 19.678 s CPU trial
used `OMP_WAIT_POLICY=PASSIVE`. The NPU processed five windows and
made 17 word edits on the 269-word reference. The CPU processed
seven windows and made 18 edits.

- `build/whisper-resident-package/worker-report.json` SHA-256 `e96ce41a8330a7977c13740cfe604734f37625b11a78448c2203d6760be5bf4d`
- `build/whisper-resident-package/strict-host.out` SHA-256 `39d7d54fb4df2940d9f6925030c129663e8b1ca6aefeef9622034c99d4b5541d`
- `build/whisper-resident-package/cpu-summary.json` SHA-256 `5f2d8f03e6db31502473023c6dfbb70e36052721160696329544ce76452cc524`
- `build/whisper-resident-package/phlegm-bench.out` SHA-256 `a6d67a6e83a8bcc9a5efd69db692606f50555b85aa1685f3ab11272da62b4069`
- `build/whisper-resident-package/retry.json` SHA-256 `6ce287f5bcce012c994503c6eae8cd766b05551495356b0ecdd13256317ad3b5`
- `build/whisper-resident-package/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`


### Skip the bias-only FC1 activation tile

Fused FC1 reads 20 activation tiles per weight panel and then reads
the FP32 bias from the last tile of B. The compact stream skips the
matching activation tile for that bias and accepts a 1,280-column
normalization result. Reusing each activation stripe across 20
weight panels previously moved an additional 3.93 MB per dispatch.
The packed weight stride still includes the bias tile. The export
includes the original FC1 streams alongside the compact configuration
so both worker versions can load it.

The standalone FC1 probe matched all 7,864,320 output values at each of
four input scales. A bias-only fixture spanning -6.5 to 6.5 reproduced
the same error against FP64 GELU as the padded kernel. The paired
active ratio was 0.956×. Median active and matched transfer-only
times were 5.77 and 4.25 ms for padded input and 5.41 and 4.00 ms
for compact input.

The packaged stream matched all captured cross-K/V and packed-cache
bytes for 13 s and 30 s fixtures. The preceding worker read the new
ELF and reproduced the short capture using its older FC1 route. The
current worker matched tokens, segments, word timings and adaptive
candidate scores on eight paired requests, covering Hindi, Mandarin,
a prompt, leading silence and 123.35 s of speech. The multipart HTTP
word-time checks, fixed-temperature sampling and a forced adaptive
retry passed on the packaged path.

On the 123.35 s recording the previous package took 3.962 s and the
compact package took 3.856 s in four alternating Phlegm CLI runs.
FC1 time totaled 0.688 and 0.650 s. Both paths used 1,185 encoder
configuration calls, five windows and 413 decoder steps. The
previous package's two runs took 3.864 and 4.061 s. In the separate
same-weight CPU bracket, the compact package took 5.334 s and
16-thread whisper.cpp took 11.583 s, a 2.17× speedup. The NPU made
17 edits on the 269-word reference and the CPU made 18 across its
seven windows.

The CPU bracket isolates warm inference. Phlegm reported 44 to
197 ms for FFmpeg media decoding and 6.70 to 7.02 s for worker
startup and model staging outside that measurement. The worker's
decoder-window setup took 3.57 to 3.98 ms, and reading back the
selected token IDs took 0.30 to 0.40 ms. Host window iteration,
digital-silence detection, request formatting and sampling control
remain worker or Phlegm responsibilities.

Separate degree-eight and degree-nine GELU approximations on two
intervals took 5.43 and 5.44 ms with the padded schedule. Their
maximum relative L2 drift versus the current polynomial on the
four projection probes was 0.048% and 0.044%. The compact stream
retains the current GELU arithmetic.

A lookup with 1/32-wide segments used a BF16 high and low pair for
the FP32 input and FP32 intercepts. The 5.5 cut point exceeded core
L1 by 960 bytes. Clamping the correction at 4.5 fit and took
2.83 ms versus 3.71 ms for the padded polynomial in the same
round. The matching DMA-only schedule took 2.37 ms. Against the
existing polynomial, relative L2 drift reached 0.129% on low-scale
projections and 0.0066% on the largest input scale.
Combined with compact input in a separate replay, the lookup ran in
4.64 ms. The compact polynomial took 5.69 ms and the same compact
DMA-only stream took 4.21 ms in that window.
The standalone lookup exceeded the configured ELF's data region
by 704 bytes during linking. Keeping 1/32 intervals below 3.5 and
widening the tail above 3.5 to 1/8 reduced the lookup to 120
intervals and allowed the full package to link. In a paired compact
replay the linked variant's standalone kernel took 4.61 ms versus
5.72 ms for the compact polynomial and 4.09 ms for the same compact
DMA-only instructions.

On the 123.35 s recording, the lookup package took 5.277 s and the
compact polynomial took 5.395 s in four alternating CLI trials.
Total FC1 time fell from 0.968 to 0.834 s, with the same five
windows and 413 decoder steps. Encoder configurations took 0.53
to 0.56 s across 1,185 calls. The first eight worker pairs matched
tokens and segment boundaries. Alignment moved up to 40 ms on the
long English recording and up to 20 ms on Hindi. The adaptive
route returned slightly different candidate scores. The HTTP word
timestamp checks passed with the lookup.

In the completed 146-clip comparison, clean English stayed at
50 edits in 1,150 words and the long recording stayed at 17 in
269. The lookup added two errors in noisy German (36 to 38 in 256
words) and two in noisy French (57 to 59 in 195 words). Clean German
and French and both Spanish splits kept the same error counts.
Ten clips changed token IDs. The package selects the exact compact
polynomial.

Fusing the running maximum, exponential rescale and stores in
encoder attention matched all BF16 output bits on three full
1,500-row probes and the same independent FP64 references across
three heads per probe. It used the same DMA instructions as the
existing kernel and had a paired ratio of 0.993×. Substituting the
native BF16 exponential gave a larger timing gain and changed
attention output by up to 2.58% relative L2. The export retains the
existing attention kernel.

- `build/whisper-fc1-trimmed/report.json` SHA-256 `70efae2086eca74be927b39d077c78a4b250ca180e97f95d345369e7374e5c76`
- `build/whisper-fc1-trimmed/lut-report.json` SHA-256 `e860148ac3b52ae952eff5bf06501b50ad55c021aaa36762d47c9780bb5dafd8`
- `build/whisper-lut-gelu/raw.json` SHA-256 `5a0b9a2968a8d36a7c71701b7112bb2e2cd0a54ea07ee01384078336d058fc91`
- `build/whisper-lut-gelu/mixed-raw.json` SHA-256 `a254cf36abd856700e181756c0a07ee3b29fb8e45d832e41d16ee920d7de19d4`
- `build/whisper-lut-gelu/package-summary.json` SHA-256 `d0ee3b3c4da9ccfd5e6b8e15a80f0efdb45aeffc02fb13dd6d00afc1dfbbfc30`
- `build/whisper-lut-gelu/worker-summary.json` SHA-256 `4d6237b385c0fef93c9a12eaf99a9972738a70dd7f914c5d752a8edd2b559783`
- `build/whisper-lut-gelu/api-report.json` SHA-256 `a7a1c71957c99f1c4d8b34fef1f3c0ef444839f7f1366df70c2cb765e3cbd76d`
- `build/whisper-lut-gelu/corpus-summary.json` SHA-256 `4063f86ce51b11fdb2dd5ddd634d0b2ee2267ad0f2f5d4896393000f6521a774`
- `build/whisper-compact-fc1/kernels/whisper.elf` SHA-256 `2603237867da225aabfd2857fad255acd043ea24b8a8fc06144dcbb3a098e0fb`
- `build/whisper-compact-fc1/worker-report.json` SHA-256 `0cae111fa504b187537685f2319b028cf8c42cbc71933a2b0c50b48117b93072`
- `build/whisper-compact-fc1/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-compact-fc1/package-summary.json` SHA-256 `aab5f1eb20e0c0197d2cbbbf6f19847bf202953bc2bc7bced45ff1e278dd317b`
- `build/whisper-compact-fc1/cpu-summary.json` SHA-256 `ab082cb4c424a673f3e5dd86f508ec87f55e7df88caef06458940b7f612a58a2`
- `build/whisper-fa-rescale-fusion/exact.json` SHA-256 `5e6b874f944d2613aeeace30b03694022f62552e151faa6b0427994221f5ce0c`
- `build/whisper-fa-rescale-fusion/fp64-report.json` SHA-256 `22509c07c1b4fd9f8dc242871568f838dc953f6bbdcf50d05f8a79f2c9a6cb1c`


### Queue a complete encoder layer

The seven device stages of a resident encoder layer have no host
readback between them. The configuration transactions restore
the array before each stage. The benchmark kept each stage's
existing instructions and alternated the two reset PDI IDs
through every layer, including its boundary with the next layer.

A two-stage probe combined encoder normalization and QKV in one
command. It reused normalized activations in the same device
buffer and matched the residual, normalized and QKV buffers. The
paired ratio was 0.976× versus separate configuration and compute.

The complete layer probe combined QKV, FlashAttention, output
projection, normalization, FC1, FC2 and final normalization. It
relocated DMA patches to aligned views in three buffers. The
full command contained 26,545 ops and occupied 1,650,544 bytes.
All routes matched nine intermediate or output buffers at two
input seeds through three consecutive layers.

| Layer dispatch schedule | Median | Paired ratio |
|---|---:|---:|
| Separate configuration and compute | 21.43 ms | 1.000× |
| Configuration and compute together for each stage | 20.83 ms | 0.971× |
| Two commands covering attention and feed-forward | 20.32 ms | 0.951× |
| One command for the complete layer | 20.29 ms | 0.948× |
| Existing transactions submitted together in an XRT runlist | 20.48 ms | 0.959× |

The synchronous control spent 3.09 ms of the layer in configuration
calls. The runlist retained both the configuration operations and
the existing weight, scratch and activation buffers.

The first worker integration retained a command list for each layer
and reset parity. XRT returned `EAGAIN` while allocating command
buffers on the long-request worker. The revised worker reuses its
runlist after each layer. Each participating stream reuses its run
objects, and the configuration variants remain shared across all
layers. That integration matched every captured cross-K/V and packed
cache byte for 13 s and 30 s inputs. It also matched tokens, segments,
word timing and adaptive scores across eight requests, with direct
checks for sampled alignment and a forced retry.

The Linux development CLI ran six samples per route on the 123.35 s
recording. The median fell from 5.279 to 5.148 s, and encoder time
fell from 3.608 to 3.492 s. The worker submitted 160 layer runlists
containing 1,120 configuration transactions. The remaining 65
configurations ran individually. Both routes used 413 decoder steps.
The profile reports combined submit-and-wait time under
`encoder_layer_runlist_s` and counts its configurations under
`encoder_configure_batched_runs`. Per-stage dispatch profiles include
only stages dispatched separately. Linux resident packages select the
runlists by default. Set `OW_ENCODER_RUNLIST=0` for individual stage
timings.

With no Whisper environment overrides, the final package took
5.186 s versus 11.799 s for 16-thread whisper.cpp on the same
recording and source weights, a 2.28× speedup. The two CPU runs
used the default OpenMP wait policy. The NPU made 17 word edits
in 269 reference words and the CPU made 18. The packaged route
passed the Phlegm HTTP word-timing checks with its new default.

- `build/whisper-encoder-dispatch/summary.json` SHA-256 `b5cd7352ce257baf56ba4525366318c9b6d74c2b1385edb42f29c8b379370e7a`
- `build/whisper-encoder-dispatch/phlegm-summary.json` SHA-256 `d684dac8fb5b9a6efcf593b8ef8b65b3dce29da12a9c9b96c5366497aff7f142`
- `build/whisper-encoder-dispatch/worker-report.json` SHA-256 `1b0606eb0a3f0d395f5e44315d82cef6c78f629cf0b9f3a59b3a510a6363adc4`
- `build/whisper-encoder-dispatch/retry.json` SHA-256 `bf5ab373cb55d8ebcbb5222a05af85e75cd1f78579ca43a5ec8a214763523df9`
- `build/whisper-encoder-dispatch/api-default.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-encoder-dispatch/cpu-summary.json` SHA-256 `9a0efa89606809568cc77ec8f54ac5b6865efb768018692bab4668e84d761e7f`


### Prepack FC2 weights in the native block-float format

The FC2 probe transposes each 8×8 weight tile and applies the same
BFP16 conversion performed by the current BF16 emulation kernel.
The memory-tile replay and FP32 output stay the same. The B operand
shrinks from 13.11 to 7.37 MB per layer, saving 5.73 MB of DDR reads
in the panel-replay schedule. The activation traffic is unchanged.

The native weight stream matched every FP32 output word at three
synthetic input scales. It also matched every output from the first
and last layers' real Q4_K_M weights with two generated input scales.
In the real-weight round, FC2 took 3.37 ms versus 3.46 ms with BF16
weight transport. The matching transfer-only streams took 3.24 ms
and 3.39 ms. The median paired active ratio was 0.978×. These are
standalone measurements. The package still uses BF16 weight transport.

- `build/whisper-fc2-prepacked-b/report.json` SHA-256 `c946dd1543d914f6515e3755538076dc063e2a6371c6b33e3aa7b6d703724dea`
- `build/whisper-fc2-prepacked-b/report-real.json` SHA-256 `216dbeab5ac58b6dda45220a929b817623f9696c6b46652e2c01d81a5b6b80d3`


### Replay native QKV weight panels on the memory tile

The fused QKV stream replays each weight panel across four activation
row groups and transports the BFP16 tile format used by the MAC. It
retains FP32 bias and writes the same head-major BF16 output. Four
comparisons using first- and last-layer weights and biases from the
Q4_K_M checkpoint matched every BF16 output, including padded rows.

| QKV weight schedule | Median active | Matched transfer control |
|---|---:|---:|
| BF16 weights, four reads | 3.869 ms | 3.870 ms |
| Native BFP16 weights, four reads | 3.346 ms | 3.391 ms |
| BF16 weights, panel replay | 3.135 ms | 3.118 ms |
| Native BFP16 weights, panel replay | 3.040 ms | 2.834 ms |

The median paired ratio for the combined stream was 0.778× relative
to the previous QKV stream. It ran about 7% above its matched
transfer control. The schedule reduces DDR weight reads from 41.29
to 5.81 MB per layer. Activation and output traffic still use DDR.
The worker packs the GGUF-derived weights when loading the model,
staging 138 MiB less across the 32 QKV layers. The worker's packed
bytes matched the NumPy format reference for both tested layers.

The resident package preserved every FP32 cross-K/V byte and packed
decoder cache byte for 13 s and 30 s inputs. Using the same worker
with encoder runlists enabled, it preserved token IDs, segments,
word timing and adaptive scores across eight requests. The worker
also passed separate checks for sampled word timing and a forced
adaptive retry. Phlegm's HTTP check returned the same English,
Hindi and Mandarin timings, silence behavior and 30 s offset as
the previous package. The marker `encoder_qkv_native_weights`
selects the new stream and the worker profile reports whether it ran.
All 146 quality clips matched the previous package's saved token
IDs, transcripts, segment boundaries and word error counts. This
included clean English and clean and noisy German, Spanish and French.

In six warm Phlegm development samples per package on Linux Strix
Halo, the native stream reduced the 123.35 s request median from
5.269 to 5.128 s and encoder time from 3.575 to 3.440 s. Both
routes submitted 160 encoder runlists and decoded 413 steps.
In a separate same-weight comparison on the same recording, the
two Phlegm NPU trials took a median 5.145 s. The bracketing
16-thread whisper.cpp trials took 11.980 s, 2.33× as long. The
NPU used five windows and made 17 word edits on the 269-word
reference. The CPU used seven windows and made 18 edits. The
resident package refused to start with host attention selected.

- `build/whisper-qkv-prepacked-b/report.json` SHA-256 `e24f7450c10d996b41a4a54a4fc065176e745198477d18117dd3d80df7394b25`
- `build/whisper-qkv-prepacked-b/pack-check.out` SHA-256 `a57c9d56dbde155d31e176e46bdb668d63733477c00b377bc88b56840982daef`
- `build/whisper-qkv-prepacked-b/worker-report.json` SHA-256 `1419a383ee3cf8e0f773a8460db6ae6da6bd9782738fcdde9f3a7d0bd29ecced`
- `build/whisper-qkv-prepacked-b/retry.json` SHA-256 `96470ea513c605d17a12b4e1f4440f5ababb4e588318b33e4408ada8c16d5e0f`
- `build/whisper-qkv-prepacked-b/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-qkv-prepacked-b/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-qkv-prepacked-b/kernels/whisper.elf` SHA-256 `07e08cc515ce6b80a51590230f6f9bf607b55ce659461fec6ab521f4068dba07`
- `build/whisper-qkv-prepacked-b/phlegm-summary.json` SHA-256 `1ff416a7123389821594bc294f43f5a8b3c04ff70d59cb997d0ff4b815efb80d`
- `build/whisper-qkv-prepacked-b/cpu-summary.json` SHA-256 `d08bce78d3ab868ad82925344cc1468b857bc2cf89b8a95ead1b98f98c8e4d9c`


### Test native weight transport on compact FC1

The compact FC1 stream already replays each B panel. Packing the
weights in the QKV kernel's native format reduced its scheduled
weight reads from 13.76 to 7.74 MB per layer. Real weights and
biases from the first and last layers matched every BF16 output in
four paired comparisons. The active median moved from 5.527 to
5.460 ms, a paired ratio of 0.987×. The transfer controls took
4.134 and 3.951 ms. Compact FC1 keeps its existing transport.

- `build/whisper-fc1-prepacked-b/report.json` SHA-256 `9d4cca581c371bc587f804519f847963e8f77e2ecfe77d9974a5b9d66997cf86`


### Replace the common attention rescale polynomial with an exact lookup

The running maximum and local maximum are BF16, so their nonpositive
difference has a finite set of representable values. For the 64-wide
attention heads, a compile-time table evaluates the deployed polynomial
and BF16 rounding for magnitudes up to 32. Larger differences retain the
vector polynomial. The full direct table exceeded tile memory by 768
bytes. Keeping the common range fits the existing data and 2 KiB stack
allocation. The largest linked core uses 14,272 program bytes.

Device replays matched every finite negative BF16 input and the negative
infinity clamp. Full 1,500-position attention preserved every BF16 output
at three input scales. Independent FP64 softmax on three heads per scale
gave the same relative L2 error before and after, from 0.97% to 3.19%.

With byte-identical DMA instructions, the compile-time lookup ran at
2.673 ms versus 2.909 ms in the previous active image. Its median paired
ratio was 0.925×. The matched transfer controls measured 1.75–1.86 ms.

The exported resident worker preserved every cross-K/V and packed
decoder cache byte on the 13 s and 30 s captures. Eight paired requests
kept tokens, word timings and adaptive scores identical. Sampled word
timing, the forced retry, and Phlegm's English, Hindi and Mandarin
HTTP checks also passed. All 146 clean and noisy quality clips matched
the saved native-QKV package's tokens, transcripts, segment boundaries
and word error counts.

Six warm development samples per package put the 123.35 s Phlegm
request medians at 5.056 s before and 5.039 s after. Encoder medians
were 3.394 and 3.376 s. Both packages submitted 160 encoder runlists
and decoded 413 steps. With runlists disabled for stage timing,
attention dispatch across the five windows fell from 0.631 to 0.617 s.

In a separate same-weight bracket on that recording, the NPU package
took a median 5.126 s versus 11.660 s for 16-thread whisper.cpp, a
2.27× speedup. The NPU used five windows and made 17 word edits. The
CPU used seven windows and made 18 edits against the same 269 words.
The worker rejected a host-attention override.

- `build/whisper-fa-exact-rescale-table/reference-u16.bin` SHA-256 `261312d89222866c2036c1b7e6e443cf967cebbbccb3bc992d2b8c7dbbbec7b9`
- `build/whisper-fa-exact-rescale-table/final-timings.json` SHA-256 `ee136d793becd93a9efe5b1389684ef81d5408fada0eeff7f3d2b12f87a4da30`
- `build/whisper-fa-exact-rescale-table/fp64-report.json` SHA-256 `22509c07c1b4fd9f8dc242871568f838dc953f6bbdcf50d05f8a79f2c9a6cb1c`
- `build/whisper-fa-exact-rescale-table/kernels/whisper.elf` SHA-256 `f5fbf1d9e222ce905eab4860383635a182ac365d914478b3a66a6ab83220ff11`
- `build/whisper-fa-exact-rescale-table/worker-report.json` SHA-256 `310221b3cf4c773147f87a9cbfe7849d2dd2dd5001d2006444bc36587a3cb267`
- `build/whisper-fa-exact-rescale-table/retry.json` SHA-256 `711528d7546102a148b83d4567ff400173f85334ce817a8888efdb340e5e2565`
- `build/whisper-fa-exact-rescale-table/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-fa-exact-rescale-table/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fa-exact-rescale-table/phlegm-summary.json` SHA-256 `a1ab7076446cf03206d1cdb93abdb2b7b2c85b3f4adca72f0beace1a4cb46d93`
- `build/whisper-fa-exact-rescale-table/stage-summary.json` SHA-256 `277b37a2632e6769287242024671ee084f586743afbe251767af063162cb30f7`
- `build/whisper-fa-exact-rescale-table/cpu-summary.json` SHA-256 `201a3e70bdaf29cea396913bf1f7b283e1b757b7807102a9d42a6ea18d9fa6e9`


### Feed packed Q and K directly from the encoder projection

Prepacking individual attention operands preserved every output bit,
but the first matrix kernels used strided block loads and ran slower.
Pairing the two input blocks for each MAC step gives the QK loop two
contiguous streams. On the 1,500-position shape, this reduced active
attention from 2.754 to 2.329 ms in paired trials. It reduced the
matched transfer control from 1.806 to 1.440 ms. Packing V as well
lowered the control further to 1.293 ms and took 2.414 ms active.

The standalone NPU repacker matched the host format for every byte and
took 0.356 ms, using most of the active saving. The fused projection
instead emits the packed Q and K blocks directly. Each 16-row pair
stores nine payload rows for each 32-channel half-head. The attention
shim skips the padding. V keeps the existing BF16 layout. This route
keeps the projection's DMA instructions and model-weight format.

Four real-weight checks matched the independently packed Q/K payloads
and all BF16 attention outputs. Across two warm runs, the direct
projection and attention pair gained 2.5–4.8% by median paired ratio.
The recorded warm run measured 2.946 to 3.143 ms for projection and
2.636 to 2.375 ms for attention. The padded input layout's matched
attention transfer control took 1.705 ms.

An experimental compact projection also packed V. This reduced the
projection output from 11.80 to 6.64 MB per layer and matched all
Q/K/V payloads and attention output bits on the same real weights.
The direct comparison against padded Q/K was within 1% by median
paired latency across projection and attention.
Prepacking the softmax tile once per row pair for the V multiply
and pipelining the padded projection stores preserved all output
bits. In the joint trial their active gains were within 2%.

The resident export records the packed layout in
`encoder_qk_attention_layout` and retains the conventional NPU
streams. Set `OW_ENCODER_PACKED_QK=0` to compare both on the same
export. The exported streams matched all four real-weight checks.
The resident package matched the 13 s and 30 s cross-K/V and packed
decoder caches byte for byte. Eight paired requests preserved
tokens, segments, word timing and adaptive scores. The forced
retry and the Phlegm HTTP timing tests also passed.
All 146 clean and noisy quality clips matched the saved reference
tokens, transcripts, segment boundaries and word error counts.

Six warm Phlegm development samples per route put median inference
for the 123.35 s recording at 5.052 s before and 5.024 s after.
Encoder time fell from 3.385 to 3.353 s. Both routes ran 160 encoder
runlists and the same 413 decoder steps.

With runlists disabled for stage attribution on the same ELF,
attention time fell from 0.622 to 0.574 s and projection time
rose from 0.555 to 0.579 s across all five windows.

In the separate same-weight CPU bracket, the NPU took 5.032 s
versus 11.999 s for 16-thread whisper.cpp, a 2.38× speedup.
The NPU used five windows with 17 word edits. The CPU used
seven windows with 18 edits on the same 269-word reference.
The worker refused to start with host attention forced.

The exported streams measured 3.164 ms of packed projection and
2.375 ms of attention, with byte-matched transfer controls at
2.978 and 1.641 ms respectively. The two stages together were
1.20× the sum of their measured transfer times.

- `build/whisper-fa-native-operands/comparison.json` SHA-256 `1c448eb2282087b607faa61ac5316bb02466ee496daa0c6912b7788ae7d82bb7`
- `build/whisper-fa-native-operands/paired.json` SHA-256 `ceb44d3e546c7fe7adaafea23f7b6147c3959b0dc7fd832ad08c2f1c76bc4c56`
- `build/whisper-fa-native-operands/repack-timing.json` SHA-256 `5d4b0662379b0dc54bc57c2fa44312ba51a391958e9119c54bcb7569b7a1df61`
- `build/whisper-fa-native-operands/projected-layout.json` SHA-256 `89a333bd67e45d1ff4fbf3e08d7bd35255c5b0d792e1419107e5bce798a9308c`
- `build/whisper-fa-native-operands/fused-timing.json` SHA-256 `3528c3002430689a43110277c3eb4524a1ef437c7e693b3e4f1a3323ddf3246f`
- `build/whisper-fa-native-operands/joint-timing.json` SHA-256 `51cfe13d55c3eccc6c9fdf81c008aaa21fb3ac156b0ef6075cde489ede42cc4a`
- `build/whisper-fa-native-operands/cached-and-pipelined-timing.json` SHA-256 `8fd5d9891b9da6f0c4458c53edb3ecb76f3925ad1b87c383a7061bf1d43ae6af`
- `build/whisper-fa-native-operands/exported-stream-timing.json` SHA-256 `e4ec9797c5512e7d685c51d2b3c4c4e4aad02d8fdc9fb978fbb87a2983c9159a`
- `build/whisper-fa-native-operands/exported-stream-floors.json` SHA-256 `16fc8923d0bc475de34276e2f0ddaca83ced0272e63b96c1941138c5a6d72968`
- `build/whisper-fa-native-operands/kernels/whisper.elf` SHA-256 `1835a577f921bcd3297aded9d9a681452a1259ce5248f27afd0a43891834b39a`
- `build/whisper-fa-native-operands/worker-report.json` SHA-256 `59e90eed15e4d7c5a2017900a4db40557de5d4adc8a505101baa2033eabfed6f`
- `build/whisper-fa-native-operands/retry.json` SHA-256 `9e27d79ec66a102c8b24abdb367caf929dc1aa519ae6cf19ab264747904d327e`
- `build/whisper-fa-native-operands/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-fa-native-operands/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fa-native-operands/phlegm-summary.json` SHA-256 `1edfdf481d4ba50bdf7744833e8255b8663a33024a2e214445dfa7e3380858cc`
- `build/whisper-fa-native-operands/stage-summary.json` SHA-256 `de91f2caa9660b793cc21ab15261fb2c7543366bfd5e8557bd31b4493ac13a90`
- `build/whisper-fa-native-operands/cpu-summary.json` SHA-256 `4149eeec52cc82afbc4aefc71d1b89991e2e6f28de735075e507b273f2deddda`


### Use native block-float operands for encoder FC1

FC1 now has a stream that takes native BFP16 block floats for both
operands. The resident worker packs the GGUF-derived weights at model
load and runs activation packing on the NPU after layer normalization.
Each pair of 8-row activation or 8-column weight blocks for a MAC step
is contiguous. This preserves the existing FP32 accumulation order,
FP32 bias and BF16 GELU output. FC2 consumes the same tile-major output
as before. The resident manifest names the operand layout under
`encoder_fc1_operand_layout`. `OW_ENCODER_NATIVE_FC1=0` selects the
previous BF16 NPU path on the same image for comparison.

Four real-weight checks used the first and last encoder layers and
two activation scales per layer. The device packer produced the same
bytes as the independent NumPy conversion and all 7,864,320 BF16
outputs per check matched the previous FC1. In the rotated trial with
the device packer, the previous projection took 5.477 ms, native
weights alone took 5.320 ms, and native activations plus weights took
3.454 ms for the projection and 0.260 ms to pack activations. The
previous projection and the native projection took 4.022 and 1.958 ms
in their byte-identical transfer controls. The raw packed A and B
payloads each occupy 9 bytes per 8 values. On the initial panel schedule,
packing A saves 34.41 MB of DDR reads across 20 output panels and
packing B saves a further 6.02 MB per layer.

Caching half of A on four memory tiles at a time cuts total scheduled
DDR input from 51.98 to 17.69 MB per layer. A is read once and B is
read twice. The row-major traversal still writes FC2's original
tile-major output layout. It matched all four real-weight checks.
In the rotated native comparison, replay reduced projection time
from 3.542 to 3.079 ms and the matched transfer time from 2.025 to
1.415 ms. Packing took 0.247 ms versus 0.237 ms for its matched
transfer control. The replaying pack and projection together took
3.326 ms versus 1.651 ms for their transfer controls. The transfer
improvement leaves FC1 arithmetic and local buffering as measurable
headroom. The linked projection used 2,848 bytes of tile program
memory and up to 46,404 bytes of core data memory including its stack.
The busiest memory tile used 422,400 bytes of its 512 KiB.

The extra packing stage causes the same configuration variant to
appear twice in one encoder layer runlist. The first combined worker
reused one XRT run object for both occurrences and XRT rejected the
batch. The worker now pools separate configuration runs just as it
does for repeated computation streams. The firmware still receives
alternating reset variants.

The initial native package was tested before adding memory-tile
activation replay. Both PCM fixtures produced byte-identical cross-K/V
and packed decoder caches. Eight paired worker requests preserved
tokens, segments, word timings and adaptive scores. The forced retry
and English, Hindi and Mandarin Phlegm HTTP checks passed. In six
warm Phlegm samples per package, inference for the 123.35 s recording
fell from 5.263 to 5.026 s and encoder time from 3.518 to 3.285 s.
Both used 413 decoder steps. With runlists disabled for attribution,
FC1 including the packer took 0.771 versus 0.988 s across five windows.
All 146 clean and noisy qualification clips reproduced the saved tokens,
transcripts, segment boundaries and word errors. In the separate
same-weight bracket with ordinary background load the NPU took 5.028 s
versus 12.398 s for 16-thread whisper.cpp. The NPU and CPU made 17 and
18 edits respectively against the same 269-word reference. The worker
rejected a forced host encoder.

The replay export uses the same projection code and DMA instructions
as the verified standalone kernel. The combined image matched both
packed decoder caches and the eight worker requests. The forced retry
and HTTP word timing gates also passed. These tests and the timings
use the Strix Halo Linux stack above and Phlegm 0.1.0 from the local
development build. In six warm samples per route, the replay package
reduced median Phlegm inference from 5.166 to 4.890 s against the
earlier packed-Q/K package. Encoder time fell from 3.453 to 3.176 s
and decoder time was 1.708 and 1.706 s across the same 413 steps.
With runlists disabled for attribution on the replay ELF, projection
and packing took 0.705 s across five windows. The BF16 FC1 route took
0.969 s. FC2 and attention times stayed within 1%.
The same-weight CPU bracket measured 4.878 s for Phlegm on the NPU
and 11.692 s for 16-thread whisper.cpp. The NPU decoded five windows
and made 17 edits in 269 reference words. The CPU decoded seven
windows and made 18 edits. The resident worker rejected forced host
attention. All 146 qualification clips reproduced the reference
tokens, transcripts, segment boundaries and word errors.

In a separate profiling run, the replay projection took 3.356 ms
with full arithmetic and 1.424 ms with only transfers. Keeping just
matrix arithmetic took 1.697 ms. Keeping just the bias and GELU
epilogue took 2.741 ms. The four images used byte-identical transfer
instructions. The epilogue accounted for the larger measured
arithmetic cost on this schedule.

- `build/whisper-fc1-native-operands/report.json` SHA-256 `2a21f2656046d2d0ed2ed58fbf83644c2e7d5ec1d36c20cd9b1d8664471e0f5d`
- `build/whisper-fc1-native-operands/with-device-pack.json` SHA-256 `78cd70e3cfc13848d62d7789209791fb2fac2b9850b17624a1e4c2dc5fb5dc1d`
- `build/whisper-fc1-native-operands/weight-pack-report.json` SHA-256 `851429834d98ce2f52e048012083a9543d992488d687b9ca7b423be24087824f`
- `build/whisper-fc1-native-operands/replay-report.json` SHA-256 `f795d71104333c700d732fb0588dac58169ee2bc1831ba8d98bebab4b2b3221a`
- `build/whisper-fc1-native-operands/kernels/whisper.elf` SHA-256 `35363fa18b07cf649f5c8d0b2951b7d09e304e20545364439722b71876ae8033`
- `build/whisper-fc1-native-operands/worker-report.json` SHA-256 `9807b90290c33f8e144c8953e972f76b5a2b5d5ac556aeaf0992e2d7c767cbf2`
- `build/whisper-fc1-native-operands/retry.json` SHA-256 `36379d3fff90edb2b5403a5eceafe80d5dcfb4a610309b4a3dd38ca77b78aa48`
- `build/whisper-fc1-native-operands/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-fc1-native-operands/phlegm-summary.json` SHA-256 `47135561610b12c0cf511dc9c521b6eb9d067a9d73b3c8189c7d647af59100b4`
- `build/whisper-fc1-native-operands/stage-summary.json` SHA-256 `6bc7852f0f4c3e3bf1e9ee87b0b6a8d6b348988f81b793887a87a4f1e18f5065`
- `build/whisper-fc1-native-operands/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fc1-native-operands/cpu-summary.json` SHA-256 `585c5fa00cec3d967a5b1ceb1af4c5dd866ce291c2efff30192ad24f21f1ce50`
- `build/whisper-fc1-native-replay/kernels/whisper.elf` SHA-256 `e09c669227608e006ca644542a7ffdaa455a697b6132b82933ad59f18589a061`
- `build/whisper-fc1-native-replay/worker-report.json` SHA-256 `d17106017758fa7f79dfbd2211e125c86ee746130cd2640c388bbbe93bc5679e`
- `build/whisper-fc1-native-replay/retry.json` SHA-256 `742cf87c64b9a20a3081974ecdd35d315c0a04a6b93b889c4620766e9ebc322e`
- `build/whisper-fc1-native-replay/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-fc1-native-replay/phlegm-summary.json` SHA-256 `fb1d2b515d72082e12ae3d58c7bc6ce5f0a6f7345e907d2dd41e2578c677501a`
- `build/whisper-fc1-native-replay/stage-summary.json` SHA-256 `c86b78094cbc54d925069bf4a41bf550f0c60a9bad0c130822dd1e0e2275c8b8`
- `build/whisper-fc1-native-replay/cpu-summary.json` SHA-256 `e5270832eab2e30adf06f4fc3e370e38c6e7c8059a50641844c0e9ecd7aa9eaf`
- `build/whisper-fc1-native-replay/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fc1-native-replay/fc1-stage-ablation.json` SHA-256 `85efedba482bc54bd77b856cb9a8cb4cbbc22939fdb9656233788259071da6bf`

### Feed native block-float activations to encoder FC2

A standalone FC2 experiment used the same paired native format for
both operands. The device packer matched the independent NumPy
conversion of the tile-major GELU output layout. All four real-weight
checks reproduced the BF16 route's FP32 output bytes. With the same
panel schedule, the native projection took 2.269 ms and the
byte-identical transfer control took 2.147 ms. The separately timed
activation pack took 0.546 ms. The previous BF16 projection took
3.465 ms and the weights-only native version took 3.462 ms.

The fused FC1 epilogue keeps the same FP32 bias and GELU and rounds
through the same BF16 values before writing native block floats.
Two adjacent shim columns interleave their 32-channel outputs inside
each 16-row group. FC2 reads the resulting 96×64 activation tiles
directly. The intermediate payload shrinks from 15.73 to 8.85 MB.
All four real-weight checks matched the separately packed activation
bytes and the original FP32 FC2 output. In the rotated steady-state
dispatch comparison, FC1 plus FC2 fell from 6.520 to 5.219 ms. The
fused FC1 and native FC2 controls transferred the same bytes as their
active kernels and took 1.110 and 2.055 ms. The separate-dispatch
probe uses standalone xclbins and includes context switching between
stages, so its elapsed times are recorded separately.

The resident export selects the paired input and direct handoff with
`encoder_fc1_operand_layout` version `bfp16ebs8_pair_v2`. The FC1
output and FC2 input share a device buffer. FC2's FP32 output aliases
the encoder projection buffer used by residual normalization. The
worker's native FC2 weight pack matched the independent conversion
for layers 0 and 31. The standalone FC1 and FC2 builds used 3,920 and
1,616 bytes of program memory, respectively. Their maximum core data
addresses including stack were 41,028 and 46,344 bytes. Memory-tile
allocations peaked at 400,896 and 296,448 bytes.

The combined image preserved both cross-K/V and packed-cache captures,
including an explicit BF16 fallback check on the short fixture. The
preceding native FC1 worker rejected the version-2 marker. Eight paired
requests preserved tokens, segments, word timing and adaptive scores.
The forced retry and Phlegm HTTP word-timing checks passed. The two
packages used the same 160 encoder layer runlists, 1,280 batched
configuration calls and 413 decoder steps on the 123.35 s recording.

In the initial shared-machine trials, median warm inference was 5.297 s
for the previous package and 5.274 s for the direct handoff. The three
paired groups varied by more than the median difference. After reboot,
with Linux `7.2.15-4-omarchy`, XRT `2.21.75-14` and XDNA plugin
`2.21.75-2`, the same binaries and audio took 3.724 and 3.643 s across
six warm samples per package. Encoder time fell from 2.441 to 2.361 s.
In the same-weight bracket the NPU took 3.656 s and 16-thread
whisper.cpp took 7.960 s. The NPU used five windows with 17 word edits
and the CPU used seven windows with 18 edits on the 269-word reference.
With encoder runlists disabled for attribution, FC2 time across the
five windows fell from 0.392 to 0.294 s and FC1 including input
packing took 0.639 and 0.628 s. On the same boot, the matched packed
FC1 controls took 0.973 ms for transfers, 1.457 ms with matrix
arithmetic, and 2.451 ms with only the bias, GELU and output conversion.
The complete projection took 2.981 ms.
The native FC2 completed in 1.587 ms versus its 1.238 ms transfer
control in the post-reboot replay. The BF16 FC2 took 2.020 ms in that
window. The resulting package reproduced the tokens, transcripts,
segment boundaries and word errors for all 146 qualification clips.

- `build/whisper-fc2-native-operands/report.json` SHA-256 `d8d039362bb2ccda1ac01f149884bc6c6ca8bd47b0d5614c61dabfc63b16a8bb`
- `build/whisper-fc1-fc2-handoff/report.json` SHA-256 `f598f91c370d67eb5089a491f49ac708bfd8316e347ed9b0f1cbd951c7d3efd8`
- `build/whisper-fc1-fc2-handoff/steady-stages.json` SHA-256 `bd9f0a71803f7a6a0d233a0834b0bfacd93f200c3d716021b7437ba6167c4638`
- `build/whisper-fc1-fc2-handoff/weight-pack-report.json` SHA-256 `24ce0d81199c76ba27f412cf100057d241b06a7f15ca5a6f62613bb416b36e19`
- `build/whisper-fc1-fc2-handoff/kernels/whisper.elf` SHA-256 `3bca47855048364782a2e33f709722754a2bca6bc890d64778fb885b5df5b1be`
- `build/whisper-fc1-fc2-handoff/kernels/whisper_kernels.json` SHA-256 `6431b13cf113b2b5d31a1283dea25a22abebd47b06301b52483c5406114dadd5`
- `build/whisper-fc1-fc2-handoff/worker-report.json` SHA-256 `16bce0d295aba160ffdf71079b55941135aeaa366d985b4322661ae169464ad3`
- `build/whisper-fc1-fc2-handoff/retry.json` SHA-256 `6ac49357fc9893727e780b96150009a02cd6e3de33a292fe5ef84094c5722f33`
- `build/whisper-fc1-fc2-handoff/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-fc1-fc2-handoff/previous-worker.out` SHA-256 `e581dfc88314218f02def3b78c6e141b4214f8898a03a8e890deed5ff9183a5a`
- `build/whisper-fc1-fc2-handoff/phlegm-summary-busy.json` SHA-256 `2a5fa3fa78ecfdc4ea2bbc465de3a938cf41210c2216a6ffdc4c9d66a2e29d8f`
- `build/whisper-fc1-fc2-handoff/phlegm-summary.json` SHA-256 `8bd8bef270bc819649030ea7f14c438398db9168aba4274eb20dc5a1ae7fea1e`
- `build/whisper-fc1-fc2-handoff/cpu-summary.json` SHA-256 `c1041b26d373cd648ba7dab245cc0fed82b59bc7c3998596234725b7bdd52b74`
- `build/whisper-fc1-fc2-handoff/stage-summary.json` SHA-256 `e46ca07e1101b63e6c9ec4d2c611ef171192b2ac1b2040591e7649338b22c824`
- `build/whisper-fc1-fc2-handoff/fc1-stage-ablation.json` SHA-256 `14d1eb964c30cc7d3a10f507349f63cec31f08cc9fd76f79460734ccc3b879f8`
- `build/whisper-fc1-fc2-handoff/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fc1-fc2-handoff/steady-stages-post-reboot.json` SHA-256 `9276f9a9d98581a950264390f9e34fde9ec65168c4eb7cc7fa879fdc01cf306b`

### Evaluate the two packed GELU halves together

Each packed output block contains two consecutive 32-lane GELU
results. Evaluating their independent accumulators inside one Horner
loop lets the compiler interleave the MAC instructions. Each half
preserves the coefficient order, three-product sequence, FP32 bias
and intermediate BF16 rounding of the original epilogue.

All three scheduling variants reproduced the packed activation bytes
at four real-weight and input-scale combinations. The original FC1
took 2.993 ms. The 64-lane vector took 2.636 ms, the paired 32-lane
accumulators took 2.431 ms, and retaining the accumulator between
steps alone took 2.972 ms. The matched transfer control took 0.978 ms.
The test rotated the four active paths and control within each group.

The paired schedule in the combined image matched both packed decoder
cache captures and all eight worker comparisons. Word timings,
adaptive candidate scores, the forced retry, and the HTTP checks
matched the preceding package. The explicit BF16 fallback produced
the same short-fixture cache. The two resident images used the same
worker binary and the same packed handoff manifest.
Across six warm Phlegm samples per image on Linux `7.2.15-4-omarchy`,
median inference on the 123.35 s recording fell from 3.568 to 3.475 s.
Encoder time fell from 2.308 to 2.212 s. Both images used 413 decoder
steps and spent 1.26 s decoding. All three paired groups favored the
new schedule.
With layer runlists disabled for attribution, FC1 across five windows
fell from 0.629 to 0.540 s. FC2 and attention times stayed within 1%.
In the same-weight bracket the NPU took 3.481 s and 16-thread
whisper.cpp took 11.094 s. The NPU and CPU made 17 and 18 word edits
respectively. The shared machine ran both the earlier 7.960 s CPU
bracket and this 11.094 s CPU bracket on the same kernel version.
The paired GELU image reproduced the saved tokens, transcripts,
segment boundaries and word errors for all 146 qualification clips.

The quadratic lookup used 216 intervals and two coefficient fetches.
Its host numerical envelope reduced the maximum modeled correction
error against the shipped polynomial from 5.68e-5 for the earlier
linear lookup to 7.68e-6. On the device it changed packed activation
bytes in all four real-weight checks. The maximum relative L2 drift
after the native FC2 projection was 0.101%. It took 2.775 ms versus
2.430 ms for paired Horner and 0.953 ms for the same transfers. The
resident image uses the paired Horner schedule.

Packing both BF16 coefficients into one lane of the coefficient table
eliminated the second lookup. Computing the left anchor on the device
preserved the adaptive lookup's packed activations in all four cases.
In the same rotated run, paired Horner took 2.435 ms, the transfer
control 0.968 ms, the original two-fetch lookup 2.779 ms, and the
one-fetch adaptive lookup 3.002 ms. A uniform one-fetch table took
2.727 ms and changed the FC2 output by up to 0.116% relative L2.

Selecting piecewise polynomial coefficients by interval masks removed
the coefficient table gathers. The first compiled variants exceeded
the core's 3,328-byte stack budget, and the three-interval replay
produced nonfinite output. Centering each interval without rescaling
and calling the epilogue separately brought the three-interval call
chain to 3,200 bytes. The centered degree-seven fit had a maximum
host-modeled correction error of 1.03e-6 against FP64 on [0, 5.5].
It ran in 2.530 ms on the device against 2.467 ms for paired Horner
and 0.968 ms for matched transfers. All four packed output probes
changed bytes, with at most 0.097% relative L2 drift after FC2. The
four-interval schedule still exceeded the stack budget after centering.

- `build/whisper-fc1-wide-gelu/report.json` SHA-256 `38f3bc2e3cef7011d61fa53942b6fa1f29d070284a73d77539b966f366225067`
- `build/whisper-paired-gelu/kernels/whisper.elf` SHA-256 `644eb3a17a700c1606457dd77ecfbb4ccf9a8e29aa39e0fc5541d3d2ce20f918`
- `build/whisper-paired-gelu/worker-report.json` SHA-256 `477b6d52cbcd73296cb7edf4cf76a542f91ed171568b4a702c9a938766b5d028`
- `build/whisper-paired-gelu/retry.json` SHA-256 `9b77ae332626b3d84c03a86c76c387128c11e9b0d0db79b195d8e4c139c6a149`
- `build/whisper-paired-gelu/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-paired-gelu/phlegm-summary.json` SHA-256 `645f3c8f79f4001c592c1a0dd0292ebcf8b078ab2664e6db179a6ed79dddbff5`
- `build/whisper-paired-gelu/stage-summary.json` SHA-256 `72cce52303862f86d95f623614e537bebc762ef677c38f84ec541408b62170d0`
- `build/whisper-paired-gelu/cpu-summary.json` SHA-256 `dae982d5063548ad95250a638f613d34b68907320d8a8f5adc16a883ca02d551`
- `build/whisper-paired-gelu/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-gelu-quadratic/numerical-envelope.json` SHA-256 `895e389598c27635405cece50921846acb03d98602fdfc2ed8e30e96b870ca9b`
- `build/whisper-gelu-quadratic/report.json` SHA-256 `11cecb4bf22f725200462c8df1db17a448ec6306ddfcd5794abd630326588dd0`
- `build/whisper-gelu-one-lookup/report.json` SHA-256 `6986f115718c7a60963afdc08b9941a1b25cfa7f4c158ed8951b8c3caf6680c5`
- `build/whisper-gelu-piecewise/envelope.json` SHA-256 `e8229ec1a5aafd24340600f002a883d3d5158bafa3df473f20fcd4f2beb4d332`
- `build/whisper-gelu-piecewise/report.json` SHA-256 `e29fa397e2b6c27a2139c7000c5769f7f45221f0235c23a98aef054e3e4f4067`

### Interpolate GELU with an integer slope and offset

The AIE2P integer coefficient lookup selected different slots from
the 16-byte duplication layout used in the first build. A sweep with
unique addresses showed that the even and odd lanes in each bank
read copies 32 bytes apart. Duplicating each eight-entry block fixed
both the AIE API and direct intrinsic paths. All 22,528 Q12 coordinates
matched an independent integer interpolation after the change. The
first, incorrectly laid-out tables produced up to 29.1% relative
error after FC2. Those timings predate the correction.

On the native FC1 schedule, the direct Q12 interpolation took
2.360 ms versus 2.460 ms for paired Horner. The Q16 variant uses
704 intervals and evaluates each with an integer multiply-accumulate.
It maps the FP32 magnitude to fixed-point with an exponent offset and keeps
the bias addition, BF16 rounding and packed FC2 layout. The denser
table has a maximum modeled absolute correction error of `1.17e-5`
against FP64 and occupies 11,264 bytes of local data memory. The
standalone build used 4,032 program bytes and a 2,496-byte deepest
stack call chain.

In its rotated real-weight comparison, paired Horner took 2.466 ms,
the matching transfer control took 0.972 ms, the Q12 direct lookup
2.342 ms, the inlined Q13 lookup 2.265 ms, and the Q16 lookup 2.232 ms.
The Q16 median paired reduction was 9.1%. All four probes had finite
output. Relative L2 drift after native FC2 peaked at 0.113%.

Fixed-point Horner and grouped floating-point polynomial evaluations
also kept the same schedules. Wide integer Horner took 2.807 ms,
narrow integer Horner 2.480 ms, and their paired reference 2.501 ms.
The largest FC2 relative L2 errors were 0.216% and 0.501%, respectively.
In a separate pair, the grouped floating-point variant took 3.095 ms
against 2.440 ms and changed the FC2 output. The fully unrolled tree
exceeded the tile stack budget.

The full encoder link overflowed a core's data region by 640 bytes
with the 704-interval table. Dropping the intervals above 5.0 shrank
the table to 10,240 bytes and preserved the modeled maximum error.
The local relink kept every FC1 dispatch descriptor and the other
42 configuration streams. Each of the two FC1 configuration variants
grew by 337,024 bytes.

The trimmed kernel took 2.211 ms versus 2.429 ms for paired Horner and
0.972 ms for matched transfers in a standalone run. The signed Q16 sweep
found one BF16 rounding difference among 1,441,798 coordinates. All four
real-weight FC2 probes reproduced the full table's results. Loading the
configuration alone took 0.861 ms versus 0.483 ms for paired Horner. The
unchanged FC2 configuration took 0.375 ms and 0.381 ms in the two images.
Across six warm Phlegm samples per image on the 123.35 s recording, the
candidate increased median inference time from 3.421 s to 3.450 s and
encoder time from 2.205 s to 2.235 s. Separate worker stage profiles
measured 0.561 s versus 0.535 s across 160 FC1 dispatches.

The eight worker requests preserved tokens. English and Hindi word timing
changed by up to 20 ms, and the adaptive request's candidate scores shifted.
Across the 146 quality clips, seven transcripts or token sequences changed.
Noisy German and French each gained two word errors, and clean French lost
one, for three additional errors overall. The release candidate retains
paired Horner.

Placing each FC1 weight panel in contiguous DDR preserved all output
bytes for both epilogues. The schedule read 2.21 MB of activations
and 15.48 MB of weights and wrote 8.85 MB of activations in both
layouts. The paired transfer medians were 0.965 ms with the existing
K-major layout and 0.962 ms with contiguous panels. The active changes
were within variation for Horner and interpolation. The experiment
keeps the runtime's original weight layout.

Replaying each weight panel for all four row groups would remove the
second 7.74 MB read and reduce scheduled payload from 26.54 to 18.80 MB
per layer. This is a byte count. Keeping four activation groups per
compute row requires 552,960 bytes, over one memory tile's 512 KiB
capacity before accounting for the weight and output FIFOs. A split
across a pair of memory tiles would need both halves delivered in order
through the existing activation DMA channel on each core.

- `build/whisper-gelu-fixed-lut/map-report.json` SHA-256 `7732eb8635820dfb8ee25d3e36af1f14f610f5d7a3b62f409bab503e0ee09fd7`
- `build/whisper-gelu-fixed-lut/diagnostic-report.json` SHA-256 `781cc096ec032dc43f0fafe6bcf812e06e5ce2ebc56a988d9aac80ad6f6a364f`
- `build/whisper-gelu-fixed-lut/repaired-report.json` SHA-256 `82ccf86c1ff41d689a49f2be6810f3855396334cc20cbddc27d29ce2d7d31400`
- `build/whisper-gelu-fixed-lut/dense-full-envelope.json` SHA-256 `0820986c56251361174412cb60288e6c2f9968ec7dfb5b496f8824832bf106f2`
- `build/whisper-gelu-fixed-lut/dense-full-report.json` SHA-256 `7f7ad5a0d3c28b1748971c3d9150798f435d5e483bdaa484af9d2818ac173069`
- `build/whisper-gelu-fixed-lut/report.json` SHA-256 `fd3a408596f1f767a15853791e9a894e1432bc600d8d77dd023f83a3de5413a6`
- `build/whisper-gelu-fixed-lut/diagnostic-q16-report.json` SHA-256 `a0e8fc05ea6ae69020ca420677d63c1a204bd069d29c234816e2a7917962febc`
- `build/whisper-gelu-fixed-lut/configuration-report.json` SHA-256 `501fc871e7c4e00a10cdd6ab8abd80e4219f0ead2f08ff207aeb3443fac5d42c`
- `build/whisper-gelu-fixed-lut/phlegm-summary.json` SHA-256 `a686bcce6f66f080e58c17df2b575419d013a3bbc578dc22dfbd5f2adf53af01`
- `build/whisper-gelu-fixed-lut/stage-summary.json` SHA-256 `cb6d3fcc423b5425bb5b60e7940a61d8c0b4ce31933d69027a69bd2abbed7115`
- `build/whisper-gelu-fixed-lut/corpus-summary.json` SHA-256 `ceab572187b9fcdda99b46affd22c3b3949aeedca8d5ff31e0029ea84e80b5cd`
- `build/whisper-gelu-fixed-lut/worker-timing-differences.json` SHA-256 `4912cabe550554fbfac41311366925d00e98efe54604645d84d88cd6b9154090`
- `build/whisper-gelu-fixed-lut/kernels/whisper.elf` SHA-256 `59d7dde6ba57ebad03eb7ad58ccb729c73b0405a4d13c8c95571e2924c01e331`
- `build/whisper-gelu-fixed-poly/report.json` SHA-256 `650d38ad4487ef57c0e605aea04dbf6eb1922bd596cbcaf8f095a61008a1c2d8`
- `build/whisper-gelu-estrin/report.json` SHA-256 `8877a7dceb87bbe9a5f8e0275128871e0d460d8ef898800002532c7098ddd1ef`
- `build/whisper-fc1-contiguous-weights/report.json` SHA-256 `5ed163e5b2913aecc88e1909e5b333a180f9ca5425aa146d2c27ed90cf6660c3`

### Replay native FC1 activations from adjacent memory tiles

The memory-tile DMA can address the neighboring tile's memory directly.
The two-tile probe used one DMA chain, with a descriptor for each half
and locks that held both halves for 20 panel reads. Eight runs copied
all 22,118,400 output words in order across distinct input patterns.
The probe exercised the full 552,960-byte activation footprint for one
compute row. [AMD memory-tile DMA documentation](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Tile-DMA)

For the 32-core FC1, four adjacent pairs hold the complete activation
plane. The DMA serving each pair broadcasts to the same eight core
consumers. The core input channels, matrix accumulation order and
paired Horner epilogue are unchanged. Each FC1 panel now fills its
weights from DDR once and replays them for all four activation groups.
The task drains those four groups into the native FC2 layout. The two
new images used byte-identical instructions for the active and
transfer-only variants. Four first- and last-layer fixtures reproduced
all 8,847,360 packed output bytes per run.

| FC1 schedule | DDR bytes per layer | Active | Matched transfers |
|---|---:|---:|---:|
| Two weight reads | 26,542,080 | 2.438 ms | 0.966 ms |
| One weight read | 18,800,640 | 2.446 ms | 0.944 ms |

The median paired ratios were 1.001 for active latency and 0.970 for
transfers. The device still replays 44.24 MB of activation payload out
of its memory tiles per layer. Both routes present the same volume
of data to the compute tiles.

The resident ELF replaced the FC1 dispatch and its two configuration
streams and reused the other 74 streams. Eight Phlegm worker cases
reproduced tokens, segment and word timings, and adaptive scores. All
146 quality clips matched tokens, transcripts, segment boundaries and
word error counts. Six warm Phlegm runs on the 123.35 s recording took
3.555 s with the qualified package and 3.560 s with the single-read
candidate. The paired groups split on which package finished first.
The separately measured FC1 configuration took 0.481 and 0.485 ms,
respectively. The release candidate keeps the existing FC1 schedule.

Unrolling the existing paired Horner recurrence by two or seven steps
also reproduced all four FC1 and native FC2 fixtures byte for byte.
The unrolled kernels took 2.461 and 2.474 ms versus 2.435 ms for paired
Horner and 0.972 ms for the identical transfer schedule. Fully
unrolling the 14 steps required 4,352 bytes of stack, over the
3,328-byte worker allocation. That variant stayed off the device.

- `build/whisper-fc1-neighbor/copy-report.json` SHA-256 `5161dc1e5ad394e3b2cd2992ee5614f2889b111085846e1726f35f143c0cb372`
- `build/whisper-fc1-neighbor/fc1-report.json` SHA-256 `4cf42e76610b92133cd94a5eb8973f185b603fad5b1c8dac2ee73113af377077`
- `build/whisper-fc1-neighbor/package-report.json` SHA-256 `4b2916b24fff764c6d7554e2d7e4e2f773502454d514d18d13ad2a571`
- `build/whisper-fc1-neighbor/phlegm-summary.json` SHA-256 `018dc29e84f0cfb113b2a8370a95b0e44db235b59ec874290de6c9ab4e83d49b`
- `build/whisper-fc1-neighbor/configuration-report.json` SHA-256 `a4c75de6b171203f3479a782d5b87254cd6285bff7058174c7d5e16298ce9b75`
- `build/whisper-fc1-neighbor/worker-report.json` SHA-256 `66d7f4e9607bde7501efdb1f94704125e73e208ef5a7cebb757a552125bd1bb9`
- `build/whisper-fc1-neighbor/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fc1-neighbor/report.json` SHA-256 `9bdf8634b81aead83e039dabc856fda1542d3e650a675db603c7c683ad1174ad`

### Isolate the paired FC1 epilogue and test fused accumulator operations

The paired Horner epilogue alone took 2.432 ms, matrix arithmetic alone
took 1.442 ms, and the shared transfer control took 0.961 ms. All four
images in the ablation used byte-identical DMA instructions. The original
active artifact varied between 2.40 and 2.75 ms across group medians. A
fresh build of the original source stabilized the arithmetic comparison
at 2.434 ms and reproduced all four real-weight output fixtures.

Keeping both Horner chains in accumulators reproduced the fixtures and
took 2.448 ms. Using native multiply-subtract to split the residual
took 2.479 ms and changed five packed bytes in one input. The fused
addition and multiplication of the first two terms took 2.428 ms and
changed packed results in all four fixtures. The largest downstream
FC2 relative L2 difference was `1.31e-4`. Fusing the last two terms
preserved all four outputs and took 2.528 ms. The release candidate
keeps the paired Horner arithmetic.

- `build/whisper-fc1-accumulator/fc1-stage-ablation.json` SHA-256 `e6d0548d8652075806eccb54d9d6b9092d6ada446653d902752811cd5399f1e5`
- `build/whisper-fc1-accumulator/report.json` SHA-256 `0441385793c503a9fa452f87bb8df53ffecac646046d985283d52db3d118a0d7`

### Evaluate a compact integer quadratic for GELU

The quadratic covers the symmetric GELU correction on 176 intervals of
width 1/32. Each entry stores a fixed-point offset, slope and curvature
in two 32-bit words. AIE2P reads the pair in one lookup instruction per
16 lanes. The diagnostic reproduced the independent integer and float
results at all 256 probe coordinates. Before widening both products to
`acc64`, 72 between-knot points differed because conversion from `acc32`
to `int32_t` dropped the shift.

With aligned fixed-point scales, one accumulator combines both products
and the offset. Converting its rounded Q23 result with a float exponent
offset saves the general integer-to-float conversion. Both lookup banks
can address one 2,880-byte local table including the duplicated blocks
and an aligned zero tail. Sharing that table reproduced every packed
byte from the two-table build across all four real-weight probes. The
largest relative L2 change after FC2 versus paired Horner was 0.097%.
Across 5,767,176 signed coordinates, midpoints and clamp probes, the
final device output differed from the integer interpolation model by at
most one FP32 ULP, with two differences after BF16 rounding. The
maximum absolute error versus FP64 GELU was `1.47e-6` before BF16.

The final standalone comparison took 2.233 ms for the single table,
2.236 ms for the same calculation with two tables, 2.437 ms for paired
Horner and 0.962 ms for matched transfers. All kept the same DMA stream.
The one-table frame used 1,792 of the worker's 3,328 stack bytes. The
development relink preserved 74 other streams. FC1 configuration took
0.601 ms versus 0.480 ms in the previous package. The unchanged FC2
control took 0.380 ms and 0.377 ms.

Six warm Phlegm samples per image on the 123.35 s recording took
3.351 s with the quadratic and 3.371 s with the qualified package.
Encoder time fell from 2.181 s to 2.164 s across the same 160 encoder
layers. Both packages took 413 decoder steps. The eight worker
requests kept their token IDs. The quadratic shifted one long-recording
alignment boundary by 300 ms, moved Hindi token timings by up to 20 ms,
and changed adaptive candidate probabilities.

The 146-clip comparison recorded changes in 20 clips. Aggregate word
errors stayed at 341 of 2,765 words. Noisy German gained two errors,
noisy French gained one, and clean French lost three. The release
candidate keeps paired Horner to preserve the qualified transcripts
and alignment.

- `build/whisper-gelu-int-quadratic/diagnostic-fixed.log` SHA-256 `da18b1469f960bd3a8e8076868191cc5aa8c1608d2945a2befba97ab2d5e5dc4`
- `build/whisper-gelu-int-quadratic/fixed-fused-report.json` SHA-256 `facc4742025052a821fb5744c2dab04d2e3c5c5aab5948d14da415a0e9c53425`
- `build/whisper-gelu-int-quadratic/report.json` SHA-256 `f34ee5076467aac499f480a35f543a146eaf678ba08002b193ae3464f32c4c37`
- `build/whisper-gelu-int-quadratic/sweep-report.json` SHA-256 `6e6ea7577e73056d76319c4bc1a8a5ed74be2d59f17d35342207e51d894b6a02`
- `build/whisper-gelu-int-quadratic/package-report.json` SHA-256 `5c1e665ed220deaae6544140e0e98023b72888923d27c6b28d03649ce6d0be91`
- `build/whisper-gelu-int-quadratic/configuration-report.json` SHA-256 `d8da2ec87ff5360a62ff69eff73c41ce859ef03c88810e7efbe31ccac686d5ee`
- `build/whisper-gelu-int-quadratic/phlegm-summary.json` SHA-256 `816de363787d188908c5df5d6bcee32d1483a56f3a4cd5c71242779313cf0a11`
- `build/whisper-gelu-int-quadratic/worker-changes.json` SHA-256 `4beb56a875d285058d6d8be90c92bc46a7e8d01ad9e1baf33123019331350fbd`
- `build/whisper-gelu-int-quadratic/corpus-summary.json` SHA-256 `ca5bfaad50501692eab413d4e427efbacf13620d1682d6f468ffc346345a323d`

### Run native FC1 and FC2 from one resident program

The shared image keeps the qualified FC1 bias and paired Horner GELU,
the native FC2 matrix multiply, and the packed device handoff. Each core
uses one program with a mode word for the reduction and output format.
Finite DMA tasks switch the memory tiles from activation-panel replay
to activation streaming. The two phases reuse inactive portions of
the activation or weight pool for the second output buffer. The largest
memory-tile allocation is 509,952 of 524,288 bytes. Each core uses
58,632 bytes including stack, and each memory-tile descriptor bank uses
at most 16 of 24 slots.

The runtime DMA compiler initially assigned a descriptor occupied by a
static core reader and put the second memory-tile channel's descriptors in
the first bank. Explicit compile-time descriptor IDs fixed both. The
current runtime pass also accepts only three transfer dimensions for a
finite task. The shared exporter sets the four qualified FC2 transpose
fields explicitly before starting those memory-tile tasks.

The first replay probe matched 3,041,280 words over 20 repeated requests.
The single-core probe matched 503,808 bytes of packed FC1 and FP32 FC2
reference output. At full width, both intermediate and final arrays
matched the qualified kernels across 16 requests using four real-weight
fixtures. The shared xclbin took 4.071 ms warm, versus 2.434 ms for the
separate FC1 kernel and 1.598 ms for FC2. The speed gain comes from
skipping the intervening configuration.
The shared kernel took 4.068 ms versus 2.237 ms for its transfer-only
control with byte-identical instructions. The measured paired ratio
was 1.83×. The original FC1 bias and GELU remains the largest separately
measured arithmetic gap.

The Phlegm worker uses seven configurations per encoder layer with the
shared image. The separate projections use eight. Six warm samples per
route on the 123.35 s recording took 3.470 s and 3.498 s respectively
in the first paired run. All eight worker cases preserved tokens, segments,
word timings and adaptive candidate scores. The 146-clip English and
clean/noisy multilingual corpus matched the qualified output on every clip.
The 13 s and 30 s PCM captures matched every cross-K/V and packed cache
byte. Forced adaptive retry and Phlegm HTTP word timing passed as well.
The exporter exposes the route with `--encoder-shared-ffn`.
Its generated image kept the same DMA bytes and independently matched
both reference projections across the same real-weight checks.

The same-source-weight CPU bracket measured 3.421 s on the NPU and
11.603 s on 16-thread whisper.cpp, a 3.39× speedup in that window. The
CPU samples took 12.172 s and 11.033 s. The preceding qualified route's
CPU bracket took 8.059 s. Both NPU runs used five windows and made
17 edits against the 269-word reference. The CPU used seven windows
and made 18 edits. The resident worker refused host attention.

- `build/whisper-shared-ffn/copy-report.json` SHA-256 `777637ed1f8ad51bea2834e299966cdc7765aa6c31adc12061cafd0864949381`
- `build/whisper-shared-ffn/tile-report.json` SHA-256 `d94dc135506521df85bc541071f5de6febab0400c5e94206c9645006308d799a`
- `build/whisper-shared-ffn/array-report.json` SHA-256 `11e516d2957b0e076ae499d266f644a3ff1b5933fe4860e5fbfc19ac26e630cd`
- `build/whisper-shared-ffn/floor-report.json` SHA-256 `97686d14a514627e2a0a37e06a7e1718e1867c01a6a28be6d5d2c67c05e7e210`
- `build/whisper-shared-ffn/canonical-report.json` SHA-256 `2fffbe815b20ee2dd7afcb4ae7fe444e6cac070706f419861a05919cbfc5f5da`
- `build/whisper-shared-ffn/worker-report.json` SHA-256 `b308b22db26efb74af3b74e7fa875a3f3e65160355798e6a259a6697f0fe16b4`
- `build/whisper-shared-ffn/phlegm-summary.json` SHA-256 `6faad1139e95ecc95efa516a42cd83f5e1a21239f64ef7dda72d71994162f14a`
- `build/whisper-shared-ffn/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-shared-ffn/cpu-summary.json` SHA-256 `ca01f11ae74c6b8d3b5484f05f51904599622ea7277bae85666b5c0cbde35fcf`
- `build/whisper-shared-ffn/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-shared-ffn/retry.json` SHA-256 `03ccea87f3e1a002d2fb2669ae5f6428e2a3de41cd6b4196c5fe13d1b8ba2139`

### Precompute the first paired GELU split

The initial polynomial value is a constant. The paired FC1 epilogue
now rounds its high and low BF16 halves at compile time and performs
the first three MACs before the loop. The order of operations within
each lane is unchanged. With matched DMA instructions and the same
four real-weight probes, the source build reproduced every packed byte
and reduced standalone FC1 from 2.424 to 2.393 ms. Its transfer-only
control took 0.944 ms.

The shared FFN relink preserved 77 other streams and kept the combined
compute instructions byte-identical. Its configuration grew by 1,024
bytes. Six warm Phlegm samples per package on the 123.35 s recording
took 3.375 s instead of 3.383 s. Encoder time fell from 2.187 to
2.182 s. One paired group favored the previous package by 108 ms.
All eight worker cases and the 146-clip corpus matched
the previous package.
In the CPU–NPU–NPU–CPU bracket, the NPU took 3.385 s and 3.434 s.
The same-weight 16-thread CPU took 7.876 s and 18.573 s on the
shared machine. The NPU beat both CPU samples. The spread in CPU
times limits the precision of a speedup estimate.

The qualified shared FFN took 4.049 ms for one encoder layer. Its
matched DMA-only control took 2.240 ms across the same 25 paired warm
groups, leaving 1.809 ms per layer above the scheduled transfer floor.

The compute timing controls retain byte-identical instructions,
locks, and zeroing for all four images. One leaves the projection
arithmetic active and bypasses GELU. The other leaves GELU active
and bypasses the projection arithmetic. Their intermediates and
outputs are invalid for inference.

| Shared FFN control | Warm median on the shared machine |
| --- | ---: |
| Qualified | 5.406 ms |
| Projection arithmetic only | 4.295 ms |
| GELU arithmetic only | 4.518 ms |
| Transfer only | 3.390 ms |

Over 24 alternating warm groups, the median paired gap to the
transfer floor was 2.016 ms. Removing GELU saved 1.107 ms and removing
projection arithmetic saved 0.864 ms. These are marginal wall-time
changes on the same schedule. They include changes to compute and
transfer overlap and should not be summed as isolated core cycles.

- `build/whisper-gelu-tail/ffn-ablation-report.json` SHA-256 `9d27c0dee0884d698ff65ade3b4351bad242819f4fd09e8bbaac7a06cdb679c9`

The qualified shim descriptors schedule 86.016 MB per layer. FC1
reads 2.212 MB of activations and 15.483 MB of weights, then writes
the 8.847 MB handoff. FC2 reads that handoff five times for 44.237 MB,
plus 7.373 MB of weights, and writes 7.864 MB. The scheduled payload
rates are 38.40 GB/s for the transfer control and 21.24 GB/s for the
full kernel. FC2 activation reads account for 51.4% of the payload.

- `build/whisper-gelu-tail/traffic-report.json` SHA-256 `ecbbc8d0e3a21f22c64cf5e31fcc2205a551730050897232ba01d8886bb06e6a`

Passing FP32 directly to the BFP converter changed about 0.90 to
1.09 million packed bytes per fixture and took 2.413 ms against
2.424 ms. Removing the GELU input clamp preserved the fixtures and
took 2.469 ms. Native 16-result dual-product schedules changed the
results and took 4.25 to 4.37 ms against 2.43 ms.

The guarded quadratic packed both signed magnitude bounds and fell
back to Horner when the mantissas or shared exponents differed. A
`2e-4` experimental bound preserved all four fixtures and took
4.975 ms. The `8e-6` bound still changed packed outputs and took
4.303 ms. Both used the same 0.970 ms transfer control. The epilogue
keeps the explicit BF16 round and the paired Horner recurrence.

- `build/whisper-gelu-direct-pack/canonical-report.json` SHA-256 `a7370a46315b6c6f5b3069893b003bb0b64746d7988b6340f23852fc6f0f096d`
- `build/whisper-gelu-direct-pack/phlegm-summary.json` SHA-256 `bed8d09394f8050eb7ab8ae4725376cc0d5f3f4908ab25a4dcc61312281eb8a1`
- `build/whisper-gelu-direct-pack/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-gelu-direct-pack/packing-report.json` SHA-256 `23ef6e7e1e68bb3ff8fdc4d29c1f4c4872c452641a856809c575398c3fe691f9`
- `build/whisper-gelu-direct-pack/peeled-compiler-report.json` SHA-256 `84f50b63c55b303645aea8e08870742ee34fdb16afabbe590faf448c8c360c37`
- `build/whisper-gelu-direct-pack/dot-report.json` SHA-256 `c833106c9207f1acb3edaec014bf646a771963eebd63d1c19bbe4bec8466b735`
- `build/whisper-gelu-direct-pack/guard-report.json` SHA-256 `3357a7b795a3026196d296e1cbf439fb98e8d1aedf64a8de30fab2f063009906`
- `build/whisper-gelu-direct-pack/package-report.json` SHA-256 `c6257ad89cc00e440ff4c9b38e151ab2b41a2c2341782ec97896286cba7cdbfb`
- `build/whisper-gelu-direct-pack/cpu-summary.json` SHA-256 `19ab5745636115878ae05bd535a3bb11686105cb258678abd69ffa5bf238791d`
- `build/whisper-gelu-direct-pack/floor-report.json` SHA-256 `f85fe38ed85b2f99a7ac6d5fdfaeaf81ab2a726d97fafa6121cd02a2b3f08196`

### Interleave four GELU recurrence chains

Four independent 16-lane chains process one packed block. Four
independent 32-lane chains process two packed blocks. Both preserve
the per-lane Horner order and explicit BF16 packing round. The first
uses a 2,944-byte function frame. The second uses 3,328 bytes plus
128 bytes for the caller, so its paired experiment uses a 3,584-byte
stack in the active and transfer-control images.

The current two-chain schedule was faster in both matched comparisons.
Each candidate preserved every packed FC1 byte and every FP32 FC2
output in four real-weight fixtures. Warm medians under shared load
were 4.736 ms versus 3.601 ms for the four 16-lane chains, with a
1.509 ms transfer control. With the larger stack, four 32-lane chains
took 3.802 ms versus 3.497 ms for the active control and 1.475 ms for
matched transfers. The median paired slowdowns were 32% and 8%.

- `build/whisper-gelu-four-chains/report.json` SHA-256 `ce3c3157493e3b0fd50c80084f06e11adf08b1152b8ab1c9569fdc22369773e9`
- `build/whisper-gelu-four-chains/safe-report.json` SHA-256 `351b6d02b171cb20822fc27e223785ed4df1eef2f7383c21aaf79a2a49e0f113`

### Compare final GELU rounding schedules

Three rewrites kept the qualified DMA instruction bytes. The first
applied the saturation mask after BF16 rounding. The second kept the
last Horner accumulator live through the positive-part addition. The
third used a single 64-lane vector. All six real-weight fixtures
reproduced the packed FC1 bytes and FP32 FC2 results, including two
higher-amplitude inputs.

The control took 3.180 ms in the shared-machine comparison, and its
matched transfers took 1.389 ms. The three candidates took 3.230 ms,
3.197 ms and 3.255 ms, respectively. Median paired slowdowns were
3.6%, 1.2% and 2.6%. The qualified epilogue keeps its current schedule.

- `build/whisper-gelu-tail/report.json` SHA-256 `a75018f63df54781b4c0cf198229d8fd98e27282129a2a0dad360725e0b04563`

### Check lookup bounds before block-float packing

The guarded quadratic compared BF16 results at both signed magnitude
bounds and packed only after agreement. The conservative bound
reproduced all six packed FC1 and FP32 FC2 fixtures. The tighter bound
changed four packed bytes across three fixtures. Its largest absolute
FC2 difference was 0.000298.

With byte-identical DMA instructions, the conservative and tighter
variants took 4.230 and 4.240 ms, respectively. The qualified Horner
control took 2.718 ms and matched transfers took 1.192 ms. The tighter
bound still failed exactness, and the conservative bound added 56%
to the paired timing. Both stayed experimental.

- `build/whisper-gelu-tail/bf16-bound-report.json` SHA-256 `8cf27c7d9709d5f75a2ce154cc69ce7d460f2b9522e59f62c866ee337bfd92eb`

### Isolate the Horner loop from its callers

Putting the paired GELU in a separate call reduced its combined local
frames to 1,216 bytes. The candidate reproduced all six FC1 and FC2
fixtures and took 3.249 ms versus 3.101 ms for the inlined control,
with a 1.328 ms matched transfer schedule. The median paired slowdown
was 5.5%.

Splitting just the recurrence into its own call moved the register
pressure into the caller. Its frames used 4,224 bytes before the worker
caller's stack. The active and transfer controls were rebuilt with the
same 4,608-byte reservation and identical instructions. The isolated
loop reproduced all six fixtures and took 5.320 ms versus 2.864 ms
for the larger-stack control. Matched transfers took 1.326 ms. The
qualified epilogue keeps the inlined recurrence.

- `build/whisper-gelu-tail/separate-pair-report.json` SHA-256 `629c76f71878c33d0a693df15b63b41a072230b65681a1effcc9c5d4fc8ed5f7`
- `build/whisper-gelu-tail/isolated-report.json` SHA-256 `849f7e108a4e274c491421c9acb37ff51386881e883fbd9685e89b9e7c6c9532`

### Release the FC1 weight buffer before GELU

The core can copy the 512 bytes of FP32 bias to local memory, release
the weight FIFO lock, and then evaluate the existing GELU. This lets
DMA begin filling the buffer for the next output tile while the
epilogue runs. The control performs the same copy and releases the
lock after the epilogue. Both use byte-identical DMA instructions.

Both versions matched all packed FC1 and FP32 FC2 output bytes in
four real-weight fixtures. Under shared load the full encoder FFN
took 5.593 ms with early release, 5.715 ms with late release, and
5.592 ms on the existing route. The existing route's matched DMA
control took 3.660 ms in that comparison. The median paired early
to late ratio was 0.985, and the early to existing ratio was 1.008.
The bias copy used 512 extra bytes per core. The development package
keeps the existing route.

- `build/whisper-ffn-bias-prefetch/report.json` SHA-256 `4ff3cd7791e49f64036235d84239660fdbca9561cff6c7d300091e3ffc25819d`

### Reuse FC2 activation reads across output panels

An FC2 core can retain an activation tile until it has updated two
output panels. Each panel retains the original order of its K
reduction. The single-core probe matched both native FP32 panels
through 16 requests and halved activation DMA from 1,105,920 to
552,960 bytes for those two panels.

The full array runs four FC2 output panels in pairs and the fifth
as a tail. It consumes the same FC1 handoff and weight layout. The
largest memory tile uses 522,240 of 524,288 bytes by reusing its
memory between FC1 and FC2. FC2 activation reads fall from
44,236,800 to 26,542,080 bytes per encoder layer. Total scheduled
FC1 and FC2 DDR traffic falls from 86,016,000 to 68,321,280 bytes.
Both full-array outputs matched the qualified references on all
four real-weight probes.

Issuing each row group's transfers after the previous group finished
took 4.796 ms versus 4.078 ms for the shared baseline. Coalescing the
paired output drains and queuing the next row group improved time to
4.416 ms versus 4.102 ms in its active comparison. In a second run
with matched transfer-only images, coalesced paired FC2 took 4.138 ms
versus 4.364 ms for the baseline. Their matching transfer controls
took 1.960 ms and 2.507 ms respectively. The measured bandwidth
saving survived coalescing, and active time varied across the two
comparisons. The time above the matched transfer control increased
in the paired run.

In Phlegm, the paired package matched the eight worker cases and all
146 corpus clips. The 123.35 s benchmark took 3.410 s versus 3.380 s
for the qualified package, with encoder time rising from 2.187 to
2.215 s. Issuing FC2 weights in four 92,160-byte chunks preserved
the four probe outputs and took 4.025 ms versus 4.014 ms for the
qualified single-panel schedule in a separate active comparison. The
development package retains the single-panel FC2 schedule.

- `build/whisper-fc2-paired-panels/tile-report.json` SHA-256 `2ec78179cd8086961c75cb8a4a9398037811a6038489f7513ef3baa7d3afd669`
- `build/whisper-fc2-paired-panels/array-report.json` SHA-256 `e99c0fbd922dbbe5c8f36e22d440e90e022d03a696482faaed941d06977f3a8f`
- `build/whisper-fc2-paired-panels/prefetch-report.json` SHA-256 `6bed855151043dd034aa283ab1c361fbf8cf4d089e3ff0d269fb73d96b0519cd`
- `build/whisper-fc2-paired-panels/compare-floors.json` SHA-256 `a0ebf02e1b4ef32c452a5746e0e6316ab26199352acf63ca9d421daa10da6d10`
- `build/whisper-fc2-paired-panels/phlegm-summary.json` SHA-256 `efa5706f5ab90d2b640ee229d4993479750e0e927ab4c6f39be6129be320ad5f`
- `build/whisper-fc2-paired-panels/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-fc2-paired-panels/chunk-report.json` SHA-256 `438dd2437cafce71bfcad6ae2022f88127bc8ef26561184401d1d12c36490e86`

### Test a neighboring-memory FC2 replay

The one-stream prototype split an 80-record activation block across
memory tiles 3 and 4. Freeing the second FC2 output slot on tile 4
made room for the remote half. The active and transfer-only replay
images built with identical instructions. Both timed out after
writing the complete FC1 handoff and the same subset of FC2 tiles.
The single-output-slot control retained the original activation
schedule and wrote every FC2 tile in both images.

The qualified schedule sends all four row groups for each weight
panel. The replay prototype instead sent the first row group to all
five panels before advancing the row group. Comparing the programmed
offsets found the first mismatch at the second stream entry. An
activation cache needs to preserve panel-major order or change the
weight schedules together with the activation schedules.

- `build/whisper-gelu-tail/fc2-a3-order-report.json` SHA-256 `ab692476f9657331d21b2dc1ecc2bd0404d154a73654a1c95b86f5da8c2d7eda`

### Preserve the FC2 panel order during activation replay

The ordered replay retains the first activation row group across all
five output panels on tiles 3 and 4. Both tiles use one FC2 output slot.
The primary tile's second result slot overlapped the cached activation.
Each panel programs a queue of 120 repeats within the DMA descriptor
limit. The neighboring memory tile uses 523,776 of 524,288 bytes,
including its two slots for uncached records.

The packed FC1 handoff and FP32 FC2 outputs matched the qualified
schedule on four real-weight fixtures with four repeats each. The
active replay and its transfer-only control use identical instruction
bytes. Replaying the first row group cuts 2,211,840 DDR read bytes
per encoder layer, leaving 83,804,160 scheduled FFN bytes. Across
24 paired warm groups, median candidate-to-baseline ratios were 0.9813
for active FFN and 0.9745 for transfer only. The corresponding replay
medians were 4.813 ms and 3.246 ms in this shared-machine window.

One Phlegm worker build used identical resident decoder assets for
both encoder packages. Ordinary, adaptive and word-aligned requests
produced identical language, tokens, segments and token timings.
Across six warm alternating comparisons on the 123.35 s recording,
wall medians were 4.501 s original and 4.447 s replay. Encoder medians
were 2.894 s and 2.871 s. The paired median ratios were 0.9928 wall
and 0.9973 encoder. Decoder time also varied on the unchanged
decoder path. The isolated FFN gain did not establish an end-to-end
gain large enough to promote the experiment.

A second matched FFN run included the no-replay control with one
result slot on tile 4. Over 24 warm groups the paired active median
ratios against the original were 0.9776 for replay and 0.9754 for the
slot control. The paired replay-to-slot-control ratio was 1.0008.
Tile 3's result slot differs between these two variants. The
comparison does not attribute the isolated savings to replay alone.

- `build/whisper-gelu-tail/fc2-a3-ordered-report.json` SHA-256 `79aa15673c4bc46425709e6cc9c3d8fda26eb81169d42ab20b9198f20620e3ea`
- `build/whisper-gelu-tail/fc2-a3-ordered-slots-report.json` SHA-256 `5048c2bfb704d139b8a935c96f7a9ffe2281282bde4b51bd58a878d47bb26b39`
- `build/whisper-fc2-ordered/package-report.json` SHA-256 `04e9b32e8d2d66691482f4d20220fa9e0e2803557a8bcefa52041554a030d0ac`
- `build/whisper-fc2-ordered/worker-report.json` SHA-256 `4a2c1d747cdbf01eab147cb0f1ff0a6561b61bc212db13ebe99e1c52819d2ac1`

The even-tile layout puts one activation stream on each tile pair.
It makes the same replay available to all four streams, reducing
scheduled traffic by 8,847,360 bytes per layer to 77,168,640 bytes.
Both the even-placement reference and the four-stream replay matched
the original FC1 and FC2 outputs for all four fixtures and repeats.
Each active image used the same instructions as its own DMA-only
control. Across 24 paired warm groups, the new placement without
replay took 5.082 ms and its transfer control took 3.212 ms. The
four-stream replay took 5.130 ms and its transfer control took
3.193 ms. The original placement took 5.110 ms and 3.264 ms.
Relative to the even placement, the median paired ratio was
1.0172 for active time and 0.9882 for transfer time. The
four-stream package stays experimental.

- `build/whisper-gelu-tail/fc2-even-report.json` SHA-256 `c25727a2a7255670562f443d2e1c676c85e24d44c93d72393b0e04ffb315d2b1`

Two smaller caches kept both result slots on every tile. Caching
64 records per stream saved 7,077,888 DDR bytes per layer. Caching
48 records saved 5,308,416 bytes and let the uncached records move in
eight-record bursts, as in the original schedule. A control used one
result slot per column without replay. All variants matched the
original packed FC1 and FP32 FC2 bytes on 16 hardware checks each.
Active and transfer-only images shared instructions within each pair.

| Four-stream FC2 layout | Active median | DMA-only median | Paired active vs. even reference | Paired DMA vs. even reference |
| --- | ---: | ---: | ---: | ---: |
| Even reference | 5.955 ms | 3.667 ms | 1.0000× | 1.0000× |
| Single result slots, no replay | 6.045 ms | 3.700 ms | 1.0229× | 1.0271× |
| 80 cached records, single result slots | 6.018 ms | 3.438 ms | 0.9952× | 0.9612× |
| 64 cached records, double result slots | 6.055 ms | 3.536 ms | 1.0098× | 0.9612× |
| 48 cached records, double result slots, eight-record bursts | 6.028 ms | 3.580 ms | 0.9976× | 0.9738× |

These 24 paired groups used a busier shared-machine window than the
initial four-stream test. The transfer gains survived result double
buffering. Active ratios stayed within 1% of the even reference on
the replay routes. The original FFN remains the development default.

- `build/whisper-gelu-tail/fc2-even-preserve-results-report.json` SHA-256 `4137d1ede946ba71dfab1e29f4b7a6f7477f45881aadfdc2f6202d550bee37f6`

### Share FC2 core loads across paired output panels

The paired schedule already reads each activation once into the core.
Fusing the two matrix updates reduced repeated loads inside the core,
while preserving each output's accumulation order. The two-row form
keeps eight 64-lane accumulators live, and Peano emits stack stores and
reloads in that loop. Interleaving weights at model load let the core
read both panels with one FIFO. The build verified that both weight
buffers were contiguous on all 32 cores, and the test used the same
device instructions as the paired schedule and DMA-only control.

Two-row fusion with separate streams, a core-local weight copy, and
weights interleaved at model load took 5.578, 5.934, and 5.116 ms
respectively. All three matched the separate packed FC1 and FP32 FC2
outputs of the qualified single-panel image. The core-local copy used
an enlarged stack and a matching DMA-only build with the same buffer
addresses. The other two shared the paired schedule's control.

The first one-row build expected contiguous single-row activations,
but the device handoff packs row pairs. A strided FIFO read still
changed output bytes. Reading
both row records consecutively and selecting the desired row restored
parity. The four-accumulator cross-panel variant still changed FC2
bytes and was excluded from timing. The exact one- and two-row routes
each matched all output bytes across four real-weight fixtures with
four repeats apiece. Median times over 35 paired warm groups were:

| Full encoder FFN, one layer | Active | Matching transfer control |
| --- | ---: | ---: |
| Qualified single-panel | 4.062 ms | 2.270 ms |
| Paired with separate core updates | 4.147 ms | 1.984 ms |
| Paired with one-row fused update | 4.745 ms | 1.984 ms |
| Paired with two-row fused update | 5.104 ms | 1.984 ms |

The one-row form pays for more B reads per MAC. The two-row form
saves operand reads and pays for accumulator spilling, consistent
with accumulator pressure in XDNA2 finding F-0269. The qualified
single-panel schedule remains the development route.

- `build/whisper-fc2-wide/first-report.json` SHA-256 `365d0353743015d37b3329f918dbd9b3de882ce6f4c8b62181cfa60272082c48`
- `build/whisper-fc2-wide/stride-report.json` SHA-256 `59f70e832fcc7fb8879e293a0c4082b54b30fe81f505c124e28633eaf7919f74`
- `build/whisper-fc2-wide/check-report.json` SHA-256 `cb2fef0ca6de77a118ce3a3a555210aace0bcc8efffad3dc833a43382e74069c`

### Reuse projection accumulators across consecutive K blocks

The paired K call keeps four FP32 accumulators live across two
consecutive native operand blocks. It preserves the rounding mode,
MAC order, and FC1 bias rotation. It halves the modeled accumulator
loads and stores to 39.322 MB per core per layer. The 64-byte stack
frame has no vector stack accesses in the compiled object.

With two input slots, each pair occupies both slots until the core
returns. The active image matched every packed FC1 and FP32 FC2 byte
on four fixtures with four repeats each. It took 5.972 ms versus
5.185 ms for the qualified FFN. The median paired slowdown was 15.3%.
The matched transfer controls took 3.445 and 3.441 ms. The two-slot
paired call stays experimental.

The in-place GELU packs 3,456 bytes into the existing 12,288-byte
FP32 output tile. A static check confirmed that each of 48 stores
avoids all future FP32 reads. The compiled GELU uses a 1,984-byte frame.
Packed FC1 and FP32 FC2 matched the qualified image on the same 16
hardware checks. Its paired active ratio was 1.0024. Removing the
separate scratch allocation makes room for four A/B slots while
keeping the stack and result slots.

The bank-placement test pins all 256 core-local buffers. It puts
both activation slots in one 16 KiB bank pair and the FC1 accumulator
and two weight slots in the other bank pairs. Memory-tile placement
and the source runtime sequence are identical to the qualified
schedule. The variant matched all 16 hardware checks. Median paired
ratios were 0.9923 active and 1.0123 transfer-only. This placement did
not establish a substantial speedup.

- `build/whisper-gelu-tail/ffn-paired-k-report.json` SHA-256 `09b5f3f123974b6209d32273f491f8ea02bfa65c98eafa1d71ad41e969888c04`
- `build/whisper-gelu-tail/ffn-inplace-gelu-report.json` SHA-256 `40c4e8664c65201cdfadaa3fb5e1b12241aed7e5716ea034de603b03debc523c`
- `build/whisper-gelu-tail/ffn-banks-report.json` SHA-256 `be59c3cd5954dab6cf8babf09bdbfd8f454657071087da08b308e8ac2eacc2de`

The four-slot paired K schedule uses the reclaimed GELU buffer space
for one additional pair of A and B records. Each input ring shares one
free counter and one ready counter, and the core acquires and releases
two credits per paired projection. The FC1 bias consumes one B credit
and rotates the B ring by one slot per tile. Input descriptors occupy
IDs 0–7 and output descriptors use IDs 8–9. The placement uses 64,776
of 65,536 bytes on all 32 cores, accounting for stack and RTP storage.

Both FC1 and FC2 outputs matched every qualified byte on 16 hardware
checks. The median paired active ratio across 24 warm groups was
0.9061 versus the qualified schedule and 0.9042 versus the in-place
GELU schedule alone. Warm medians for the four-slot image and its own
byte-identical DMA control were 4.579 ms and 3.176 ms. In-place GELU
alone took 5.014 ms and its control took 3.149 ms. The two transfer
schedules had a median paired ratio of 0.9970. The active gain therefore
survives comparison to the similar transfer control.
The median paired active-to-transfer ratio fell from 1.550× on
the qualified schedule to 1.466× on the four-slot schedule. The
four-slot path still spends 1.396 ms above its matched transfer
schedule per layer. In-place GELU alone spent 1.871 ms above its
matched transfers. The median within-group reduction against that
control was 0.440 ms per layer.

The projection and GELU source files expose explicit compile-time
variants for paired K blocks and in-place packing. Their compiled
function sections match the hardware-qualified objects byte for
byte. The corresponding SHA-256 values are
`596130ffb09790f4e05ed60fbef3206c5812e5d5cdd2bc717cd0568d5acb4278`
and `93ebb006e3c0e7307040b72e5ec7635a527962c00748e0e61d6536fbb7834498`.

- `build/whisper-gelu-tail/ffn-overlapped-k-report.json` SHA-256 `13e046e1102de0815ca3d0e5d9e208a75e6855ace450c4a41dfe71be4242ae5e`

The Phlegm development relink preserved 77 other instruction
streams. The combined FFN control bytes matched the standalone
hardware-qualified image. The configuration uses 202,416 bytes
and the ELF SHA-256 is
`6062f8e0795b6a38d66e01427b94931b1e396cb52fc62782184e35d6efe0a607`.

- `build/whisper-ffn-overlapped-k/package-report.json` SHA-256 `0e1440127c8d0c8530181c1a4b33906d1fb6edfa6f2fd74229957d5fa93cc524`

In the Phlegm worker comparison, ordinary, adaptive, and word-aligned
requests matched the original language, tokens, segments, and token
timings. The 123.35-second recording used five windows, 160 layer
runlists and 413 decoder steps throughout. Across six warm alternating
comparisons on the shared Strix Halo, wall-time medians were 4.420 s
original and 4.365 s candidate. Encoder medians were 2.822 s and
2.771 s. The median paired ratios were 0.9885 wall time, 0.9797
encoder and 0.9977 for the unchanged decoder. Four pairs favored the
candidate and two favored the original.

- `build/whisper-ffn-overlapped-k/worker-report.json` SHA-256 `e52f6d903b0dffcd9b0c0aa8199f51f8aec3a55b449fccd76a0d38f19261d5ee`

The full 146-clip English and clean/noisy multilingual check
used identical decoder assets and the same worker for both encoder
ELFs. The complete result ledgers matched byte for byte. Each
request used device cross-cache, adaptive decisions, and device
word alignment. No clip triggered a temperature retry.

- `build/whisper-ffn-overlapped-k/corpus-inputs.json` SHA-256 `12d3ced201ef70895c80b05fb103a5d53acec2f95d9c3dcf15979af9e16224bd`
- `build/whisper-ffn-overlapped-k/corpus-summary.json` SHA-256 `0a213267dee93ce24e066f23c55cf18681c8ce0702deea7641b82258a82a1e1c`
- Both corpus ledgers SHA-256 `239f2d1d7e75a86770c0f8ffd1459c588059ed4e107bcafcd35777d03d6b22bb`

The seeded retry fixture produced one temperature retry, two device
decisions, five device draws and zero host decisions on both bundles.
Its tokens, segments and word timings matched exactly.

The standard `phlegm bench transcribe` ran three resident trials
per package and recording. It used the same weights, worker and decoder
assets throughout. Median latency fell from 0.686 to 0.666 s on the
short recording. On the 123.35-second recording, the candidate ran
first and took 5.093 s versus 4.869 s for the qualified package. The
unchanged decoder also took longer in the candidate leg, with medians
of 1.770 s versus 1.667 s. The alternating worker comparison above
favored the candidate.

The long-audio CLI bracket then ran baseline, candidate, candidate,
baseline. The four three-trial medians were 4.562, 4.840, 4.517 and
4.952 s respectively. The paired-K route was slower in the first pair
and faster in the second. Pooling the six samples per route gave
median times of 4.736 s for the qualified package and 4.757 s for
paired K. The result supports keeping paired K opt-in. The
qualified kernel remains the default for shared FFN exports.

- `build/whisper-ffn-overlapped-k/seeded-retry-summary.json` SHA-256 `717cd20e47198c6e7136c71b8056155beb01ec6666421a284903d514aa627328`
- `build/whisper-ffn-overlapped-k/bench-short-baseline.json` SHA-256 `9372c8fb53039e1bfd4e804cd1a0b5cabe934830ba632630f1dbbbb1813cf4eb`
- `build/whisper-ffn-overlapped-k/bench-short-candidate.json` SHA-256 `f49be0680f21dcce0535e29d112cdbbcb122408dfda21d2d492d6022ef243554`
- `build/whisper-ffn-overlapped-k/bench-long-baseline.json` SHA-256 `a7b2747f5abe1c8712f2f84b42fcaee6f21abdc1abb523dc5d748c6828455c11`
- `build/whisper-ffn-overlapped-k/bench-long-candidate.json` SHA-256 `47082a99ebbad85be10d061252636f6a54599c9a406f6e406ce4033ba91005c1`
- `build/whisper-ffn-overlapped-k/bench-long-bracket-0-baseline.json` SHA-256 `c39b174d98d8ec1791677c6c8293724f9c5e0d3b305426d84c9b5e2df0c8973a`
- `build/whisper-ffn-overlapped-k/bench-long-bracket-1-candidate.json` SHA-256 `ce60c5aba2509db65aadb78739199291e86ea7b947989b1cd34fc3462c449c91`
- `build/whisper-ffn-overlapped-k/bench-long-bracket-2-candidate.json` SHA-256 `364c6949f7bb0216f31aad9c729cb9e77d8224fb93810d0813b7900f1583d48e`
- `build/whisper-ffn-overlapped-k/bench-long-bracket-3-baseline.json` SHA-256 `97ef4d4f459e2625fe4ae7c1222fa52738715231f011135bba426aad8c24abee`

The exporter exposes the new layout through
`--encoder-shared-ffn-paired-k` alongside `--encoder-shared-ffn`.
The original option still emits the same MLIR it did before.
The new option compiled both core objects and reproduced the verified
physical runtime lock and descriptor operations. It pins all 376
buffer addresses from the qualified basic-sequential layout before
ELF composition. The composer's normal allocation pass retained
every address. The Phlegm timing run uses the separately verified
relink above.

### Generate sampled quantiles on the NPU

The worker supplies one randomly initialized key and counter per
request. The sampled selector advances the Philox2x32-10 calculation
from that counter on the NPU and uses the two generated words for a
48-bit quantile. Each column derives the same draw from the same
metadata. Computing both tails before rounding to FP32 preserves
the inverse-CDF path at either endpoint. This uses the published
[Random123 generator](https://github.com/DEShawResearch/random123/blob/main/include/Random123/philox.h).

`probability.json` advertises `sampling_draw: philox2x32-10` once the
exporter checks the selector object. Older files can omit the field and
use the existing host sampler. The worker validates the selected record's
device-draw marker, increments `decoder_device_draws` on that route,
and records `decoder_host_draws` for the legacy route. Request seeding
uses OS entropy. The worker advances the counter across tokens,
windows and adaptive attempts. This package used Phlegm’s host retry
policy. The subsequent [device adaptive policy](#evaluate-the-adaptive-retry-policy-on-the-device) moves the decision onto the NPU.

On the standalone NPU selector, 2,650 draws matched the full result
record for explicit quantiles computed by an independent CPU oracle.
This included 250 checks covering published known answers or draws
near the CDF endpoints. All 50 greedy and language-detection checks
matched the prior selector. With identical transfer instructions, the
two selector modes measured about 0.33 ms each. The selector object's
text grew from 11,532 to 12,300 bytes. The resident package recompiled
all 42 ordinary, prefix and alignment streams and preserved their
instruction bytes.

The assembled Phlegm worker reported nine device draws and zero host
draws for fixed-temperature decoding and for a forced adaptive retry
of the English fixture. Greedy and temperature-zero adaptive tokens
and word timings matched the preceding package, as did the initial
attempt of the forced retry. The same worker
accepted the old bundle and used its host draws. It rejected an old
selector paired with the new manifest. Phlegm HTTP verified ordinary,
adaptive, fixed-temperature, prompted, word-timing and silent input.
Four warm greedy Phlegm samples on the 123.35 s fixture took a median
of 3.377 s with the new package and 3.383 s with the previous one.
All used the same rebuilt worker and took 413 decoder steps. This
comparison measures the greedy path, which uses neither draw mode.
All 146 corpus transcripts and segment records matched. The sampled
replay ran all 448 English decoder positions and 32 Hindi positions,
crossed a 32-bit counter carry, and matched all 476 checked sampled
choices against the CPU quantile and FP64 CDF.

- `build/whisper-device-draw/selector-report.json` SHA-256 `77718c0ee6d52ef0a50123e9f6fd34bf2ccc0629fda7fad7afe13f320e683f70`
- `build/whisper-device-draw/package.json` SHA-256 `725ca29e4715cce9b4962c2bdbf92694db9a8dca70feb5a41c2c9b7bc1145af4`
- `build/whisper-device-draw/worker-report.json` SHA-256 `f7683c1b90882c66618e44103f82bb37bc926981c360ab6b58734cdefc345537`
- `build/whisper-device-draw/api-report.json` SHA-256 `3622a18b48553259cc89e98903eb0ac454204f05734ee0dc6d24e9c4e2343868`
- `build/whisper-device-draw/bench-report.json` SHA-256 `704b59752749ae561330318d638d368469e093e2fd8a2d4bf694192e48316639`
- `build/whisper-device-draw/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-device-draw/full-device-proof.json` SHA-256 `1fbf5dad11e339c7b6dcc81c4c2253cd8379ee3aaef038c8541a9781914b363a`
- `build/whisper-device-draw/recurrence-reference.json` SHA-256 `6ca59a55418d574daed16cc37f9b778d59567ee251eaa157ec483ab4aa25cec0`

### Evaluate the adaptive retry policy on the device

The adaptive kernel sums the sampled FP32 log probabilities in FP64.
It checks the no-speech and mean-score thresholds first. If compression
is still needed, it repairs and trims the UTF-8 from the ByteLevel token
pieces. A bit counter follows the default `miniz_oxide` 0.9.1 zlib
parse and Huffman rules to compute the compressed size. A 15-bit hash
history retains the matching order, and the counter skips storage and
emission of the compressed bytes. The final comparison uses the same
strict 2.4:1 threshold as Phlegm.

The 8 KiB hardware probe matched 4,362 compressed lengths against the
`flate2` library linked by the qualified Phlegm build. It also reproduced
250 cases around the no-speech and mean-log-probability cutoffs, with
and without an implicit EOS in the denominator. The 15 KiB export
places the temporary UTF-8 and sort buffers on a neighboring compute
tile. The model's ByteLevel vocabulary has a maximum of 33 raw or
lossy-decoded bytes per lexical token. At 448 positions that is at most
14,784 bytes. Device lookup of the token pieces remains separate from
the compression policy. The current worker copies the raw pieces into
the input buffer using the model's vocabulary loaded at startup.

The full-window probe checked 986 raw inputs, including the 146 corpus
texts, deliberately malformed UTF-8, repeated maximum-width tokens,
and the full input boundary. It matched every supported decision and
rejected an over-capacity normalized payload. The median device time
for raw corpus inputs was 147 μs. The earlier standalone 8 KiB probe
measured 80 μs on one short text against 70 μs for its byte-identical
transfer-only control.

The first worker experiment timed out when switching from a separate
adaptive context back to the sampled decoder. Linking the adaptive
family into the same ELF made its configuration transitions visible
to the existing runtime. The relink preserved all 42 decoder streams.
The worker then handled the clean, noisy, tone and long requests with
zero calls to the host decision protocol. The 123.35 s request made
five decisions and spent 2.03 ms in adaptive policy calls. The clean
aligned and long adaptive requests matched the host-policy tokens,
segments and requested word timing. The noisy fixture hit the retry
loop on both packages. These stochastic runs used independent seeds,
so their retry counts varied. Phlegm HTTP exercised adaptive decoding,
fixed-temperature sampling, prompting, word timing and silence.
The paired long greedy benchmark took 3.368 s with the linked package
and 3.397 s with the preceding package, over four warm samples each.
Both used the same worker. Timing spread across the two pairs limits
the precision of the comparison.

- `build/whisper-adaptive-deflate/host-report.json` SHA-256 `cba1013a3bccb018b5270d8efb76af8096a89c28e2a7eda6024c1a3533679e9a`
- `build/whisper-adaptive-deflate/device-report.json` SHA-256 `9257dc3d39d4d3de43001797f4e6511b3e1623fb086cf1fc1e1bcb9046a3b99b`
- `build/whisper-adaptive-deflate/raw-report.json` SHA-256 `cdbb184429f6a80623915f0ca50c2459f755d94f389ed8c22a26d73953a7df79`
- `build/whisper-adaptive-deflate/wide-report.json` SHA-256 `f90001f83f884772ecf02378c5d8e32fb3ce896849e5b046420b6e0fc9a3efb6`
- `build/whisper-adaptive-deflate/package-report.json` SHA-256 `2d9ad8a8ee54a3c314b51ff89671349727afd033275e3bb61caeb62c75292e6f`
- `build/whisper-adaptive-deflate/worker-report.json` SHA-256 `7be84bb2fa0e164d62dacad03af24f623ae4ff289c34e55736cd2b41e0776b21`
- `build/whisper-adaptive-deflate/api-report.json` SHA-256 `9645a1f4e031297c6f6829487996b2ad79991293dc7d22bf4e110614970c1bc5`
- `build/whisper-adaptive-deflate/bench-report.json` SHA-256 `cfbe9e55555f6c5c7dd5726717ef603faee946d2395ee192e48316639`

### Gather adaptive token pieces from the embedding stream

The worker packs the static ByteLevel vocabulary into unused space in
the native embedding slabs at startup. The sampled decoder records
each embedded token's piece in its position buffer. A final lexical
token at the context limit uses the embedding-only stream. The
adaptive family reads 40-byte records from that device buffer using
strided DMA. Its input range excludes the prompt and stale positions.
The host still supplies the range and the selected log probabilities.

A full capture matched all 448 embedding vectors and token pieces.
Fifty strided cases matched the Rust compression oracle, including a
14,784-byte window and UTF-8 split across pieces. Phlegm's 123.35 s
adaptive request consumed 398 position records, including empty
timestamp records, and made five device decisions with zero host
decisions. Clean, prompted and long transcripts matched the preceding
package. The noisy fixture exercised five retries. Phlegm HTTP passed.

All sampled choices and logit bits matched across the paired 448-position
English and 32-position Hindi replay. The sampled step medians were
5.02 and 5.23 ms with the records and 5.16 and 5.19 ms before. The
paired greedy benchmark medians were 3.525 and 3.511 s, respectively,
over four warm samples per package.

- `build/whisper-adaptive-pieces/capture-report.json` SHA-256 `18845a5c3bb90b266fce9bd6343c49ce26eafec3b9f4a604023635f294725f32`
- `build/whisper-adaptive-pieces/policy-report.json` SHA-256 `5e970b64c35955b0ef2de66304252678ef283adb471d1272aed3561f45b11414`
- `build/whisper-adaptive-pieces/worker-report.json` SHA-256 `8b55ad2ecece8e9696f9d2cae64e29c719e9a594374493efd4ff77b15e8a60b0`
- `build/whisper-adaptive-pieces/api-report.json` SHA-256 `7ce6971a64d9c2ddadce097d8abad5f167220ee140dd4d169c53faa838d52a48`
- `build/whisper-adaptive-pieces/package-report.json` SHA-256 `04912d9c221f478617a05781982579ba8d1e5ea146324e0238e761b3efaa7a22`
- `build/whisper-adaptive-pieces/timing-report.json` SHA-256 `c9b14ce8939830c7cba4b2cca74508de1def8be4bedfd2af4e9f78775f8e4ef9`

### Gather adaptive scores from the sampler output

The sampled selector writes one result slot per decoder position. The
worker binds that same device buffer to the adaptive policy. Seven
bounded DMA batches gather the three fields used by the policy from
each vocabulary column. The device finds the selected column for each
generated token, sums the chosen log probabilities in FP64 in token
order, and takes the no-speech score from the real start-of-transcript
position. The adjacent compression core consumes the policy header by
FIFO. The host still reads token metadata and schedules dispatches and
retries. Packages without the new manifest field retain their
score upload path.

All 192 threshold cases on hardware matched the score reference,
including batch boundaries, position 447, and the implicit end token.
The device rejected a record with more than one selected column.

The packaged worker matched the previous package's clean, prompted,
greedy, and 123.35 s transcripts, segments and timestamps. The long
recording made five device policy decisions and zero host decisions.
The noisy fixture made six device decisions, including five retries.
Phlegm HTTP passed greedy, adaptive and fixed-temperature requests,
prompts, word timing, and silence. The five policy decisions on the
long recording took 3.09 ms in aggregate versus 3.20 ms in the previous
package in this run.

At the 448-position workload, the resident retry policy took 473 µs
against 226 µs for the byte-identical DMA schedule, with 100 warm
samples per image. This benchmark includes score aggregation and
compression. The shared encoder FFN still accounts for a much
larger measured gap to its transfer schedule.

The same-weight CPU–NPU–NPU–CPU bracket used the development Phlegm
package and a 16-thread whisper.cpp build on the shared Strix Halo.
On the same 123.35 s recording, the NPU took 4.693 and 4.643 s across
413 decoder steps in each run. The CPU took 15.796 and 16.046 s.
The bracket used the greedy route.

The selector's empty column has the fixed FP32 bit pattern for
`-1.0f`. Checking that word as an integer removes a software float
comparison from every column visit. The same 192 cases and duplicate
guard passed. Across 100 warm samples per image, the integer version
took 406 µs, the preceding float version took 489 µs, and the
byte-identical transfer control took 239 µs. The relink preserved
the 43 dense instruction streams and both dense configurations.
The resulting package matched the four deterministic worker cases,
made all decisions on the NPU in the five-retry fixture, and passed
the Phlegm HTTP checks again.

- `build/whisper-adaptive-scores/device-report.json` SHA-256 `495b7e6a97857b77e8a86b5139093a9c2c1c811ff18de76868115169e1b50309`
- `build/whisper-adaptive-scores/floor-report.json` SHA-256 `f25f8dfcee970c06b2a4a74d0ef9c4f2abef9a863f781ea9b3a56fb6298997ca`
- `build/whisper-adaptive-scores/package-report.json` SHA-256 `9c9c36144969526027f5f5decd34c874f81a8a12b4f4d051316c6daf93d4b435`
- `build/whisper-adaptive-scores/worker-report.json` SHA-256 `173c0e4081ba16fb4f05a9a3f0704af2248b44f74f23a8724beaae19d6d4c212`
- `build/whisper-adaptive-scores/api-report.json` SHA-256 `868aadbf799d7a0b5c24b6399581bb39d21299fa830a23fff9bbe65a993fd369`
- `build/whisper-adaptive-scores/cpu-report.json` SHA-256 `75253cf70bfe92c169344ddbf44ef7ddc1e0bbb8fce3a70b181ea4089641322b`
- `build/whisper-adaptive-scores/sentinel-threshold-report.json` SHA-256 `ae92b2eb73c66fb2570b9314d6034222685f5cf1b7a2fbcd25ae5d6301b6ee21`
- `build/whisper-adaptive-scores/sentinel-floor-report.json` SHA-256 `c1a2c2efc7a6f68770c56990c130727023b210ca17b89e4ad2944831f69de3f2`
- `build/whisper-adaptive-scores-integer/package-report.json` SHA-256 `d800a7d663dc0a7f7c4fc0c4e520f5722c80fa72338f1022951fafbd5cda8c61`
- `build/whisper-adaptive-scores-integer/worker-report.json` SHA-256 `fed665d4e114cfb86cd060a36b88f05eb42150fbfe053338a0415caeabe61adf`
- `build/whisper-adaptive-scores-integer/api-report.json` SHA-256 `1d5d840aec741a2045f205f1e491ce27917343511cc7c70aff718e17cba5b0a9`

### Stage sampled self-attention geometry with the position table

The sampled worker stores the context length, extent and cache mode
in the existing page-aligned embedding position table at model load.
All 32 self-attention geometry descriptors in each runtime stream
read that position slice. The previous route uploaded a header at
the start of each layer's cache region on every token. Cross-attention
geometry and alignment masks keep their existing window setup. Older
manifests keep the per-step upload path.

The relink changed 42 ordinary, prefix and capture streams. All four
hardware configurations, the embedding-only stream and the adaptive
decision stream matched the preceding image byte for byte. The
123.35 s adaptive request took 413 decoder steps in both images.
The new route made zero cache header uploads, compared with 1,652.
The worker matched the prior package's deterministic transcripts and
timestamps. The noisy fixture ran four retries with zero host policy
decisions. Phlegm HTTP passed prompts, word timing and adaptive
transcription. Four warm samples per image on the shared machine
gave median end-to-end times of 5.655 s with resident geometry and
5.649 s with per-step uploads. Decoder medians were 2.491 and
2.456 s respectively. The host upload count fell without a measured
end-to-end speedup.

A seeded hardware replay matched all token IDs and every logit bit
across 448 English positions and 32 Hindi positions. Both images
checked 204 captured attention rows against the independent reference.
The standalone replay loads both dense configuration variants to
avoid skipping a repeated empty PDI after a previous context.

- `build/whisper-position-geometry/layout-report.json` SHA-256 `8a248319c97b9f00658c12c31e2c46f94115896e2995157d333cf0eac2d5cdc6`
- `build/whisper-position-geometry/package-report.json` SHA-256 `7e4babbb3a1ba05f0ef50f42201712bb571e93fbdd1d12b4f4ffb545f8f1c4a4`
- `build/whisper-position-geometry/worker-report.json` SHA-256 `465e2594bad7c0095ecacad1d6ea7bc6278a6fec0aed77213f4d65b2b6863b47`
- `build/whisper-position-geometry/api-report.json` SHA-256 `a79629e827bd89ae37111e18355fcbb6a74499cce11c003737663074ac74b06a`
- `build/whisper-position-geometry/timing-report.json` SHA-256 `520e4f6b9ea052040a3ec2dbcfb511967a7423d3db85d695fda70037f8fbb3a6`
- `build/whisper-position-geometry/replay-report.json` SHA-256 `437824f0138c5f0a6aa32167de5340a969505e1b5665c7d00cb0885773bb6f2f`

### Keep sampled timestamp history and draw counters in the selector

The fused selector keeps the token count, last two tokens, latest
timestamp and Philox counter in core-local SRAM for each attempt.
The winning column writes an integer token tag. A fourth DMA phase
shares the result table with all eight sampler cores and advances
their state. Since every call now consumes four policy packets,
the cores use fixed ping-pong slot order. This reduced the fused
sampler program from 16,508 to 16,316 bytes against its 16 KiB limit.

The worker writes the starting policy and suppression mask, then
switches to the continuation mask once. Subsequent token steps
reuse that packet. The host still binds the selected token's
embedding buffer and submits each decoder step. The request counter
advances between attempts by the number of draws consumed on the
device.

The isolated hardware comparison matched all published selection
fields across 630 positions, including the 448-position context,
start-of-transcript language probes, timestamp pairs, resets, and
32-bit carry into the high Philox counter word. It separately
checked every integer token tag. Its two sequential passes measured
595 µs for host-fed selection and 618 µs for resident history.
The fused link preserved the prefix, embedding-only, and adaptive
instruction streams. The new phase transfers 1,024 bytes per shim
column for each selected token.

The 123.35 s adaptive request kept the same 413 decoder steps and
reduced host policy uploads from 408 to 15. The worker matched the
deterministic transcripts and timestamps, and the noisy fixture
ran five retries with no host policy decisions. Phlegm HTTP passed.
The paired seeded replay matched tokens and all logit bits across
448 English positions and 32 Hindi positions. A canonical extent-1
export with `--resident-history` built its active and DMA-only images
with byte-identical transfer instructions. Four warm samples per
image on the shared machine gave 5.414 s with resident history
versus 5.461 s with host-fed policy. Decoder medians were 2.378 s
and 2.402 s respectively.

- `build/whisper-sampled-history/report.json` SHA-256 `03bf12f69a7d036f6485281e91f022ed14bdd483b76761b840ad5e811c8ae7ad`
- `build/whisper-sampled-history/layout-report.json` SHA-256 `02572223aeb94050b38b170e75f6f8ec784870982e234a9a470bc28c48980bcc`
- `build/whisper-sampled-history/package-report.json` SHA-256 `9c8a63b8457de1697e91d527e2b022e399df4848020c33ca8e622d50d59c994e`
- `build/whisper-sampled-history/worker-report.json` SHA-256 `969b6f6e7968d6597628e9ffd9cda88065fa7260bce3bcac51c38887386d453b`
- `build/whisper-sampled-history/api-report.json` SHA-256 `d2b03e751ec75ed3461f57507e973781293d259619f17ff1173f8f4f5374517b`
- `build/whisper-sampled-history/replay-report.json` SHA-256 `437824f0138c5f0a6aa32167de5340a969505e1b5665c7d00cb0885773bb6f2f`
- `build/whisper-sampled-history/canonical-report.json` SHA-256 `2dbe978584546b6a3e6fc10b3058f8e9addf23c51953ac86aa98d4bdd15a3451`
- `build/whisper-sampled-history/timing-report.json` SHA-256 `da883c032ec49121a3768a8275c69d78a98c66572986e18e3555d355616ce54f`

### Device-selected sampled embedding lookup

The standalone lookup reads the winning token tag directly from the
sampler's result buffer. It computes the offset in the resident native
Q6_K slab table and returns the address to the shim through the existing
DDR control-packet bounce. The shim reads 34,880 of the 40,960 bytes in
that slot. The resident greedy embedding arithmetic adds the supplied
position vector in place, and the device emits the token piece and a
nonempty-slab status. An invalid tag table fetches the first slab and
returns invalid status. The host still supplies the position and launches
the lookup probe. The packaged sampled decoder still uses host-directed
slab binding.

The hardware probe reproduced independent GGUF embedding and token-piece
references across 3,727 cases, including both ends of all 1,621
vocabulary slabs and 480 tokens from the saved decoder replay. Ten
further probes consumed live sampler output buffers without a host
read between the producer and lookup. Three malformed tag tables
reported invalid status and used the safe slab.

Across 233 paired samples, lookup took 194 µs with device-selected DMA
and 191 µs with host-bound DMA using the same static image. In a separate
40-group comparison, lookup took 184 µs versus 158 µs for byte-identical
transfers. The transfer control kept address selection, the control
bounce and metadata output. It returned the original position vector
without adding the embedding.

Run `python open_kernels/designs/whisper_sampling/next_embedding_probe.py OUTPUT`
to emit the device-selected and direct-address MLIR streams. Link them
with `next_embedding.cc` from the same directory and `embedding.cc` from
`whisper_decoder_layer`, both compiled with the resident Peano flags.

- `build/whisper-sampled-embedding-dma/report.json` SHA-256 `1d8df183d687854facfb25138615a6f954f431f517920ea6290604583f64bd82`
- `build/whisper-sampled-embedding-dma/floor-report.json` SHA-256 `0193edc70c2201041276f3ae5a14c266cb2a30ec61cea768e36f6b44d15c50f0`

The fused decoder prototype passes the previous selection record to its
row-4 embedding core. That core computes the native Q6_K slab address,
and shim TileControl patches and enqueues the weight DMA in the same
hardware context as the decoder. The host binds the full weight buffer
and supplies the result-buffer slot by position. Token-dependent
address selection and the slab fetch run on the NPU. The first three
decoder positions use the existing direct-address path.

A copied control header had the wrong odd parity bit for the
destination queue register. It timed out even with a host-addressed
slab. A raw host enqueue with the same descriptor and channel worked.
Correcting the control header restored the device enqueue. A separate
test that skipped the second control completion timed out at position
257 after writing the correct embedding. The qualified prototype waits
for both control writes before reusing sampler workspace.

Two full-context trials per route matched sampled token IDs and all
logit bits, with 448 English and 32 Hindi embedding vectors per trial.
Each device-addressed trial used the new route at 474 continuation
positions. All 204 captured attention rows per trial passed independent
reference checks. Warm continuation-step medians across each trace on
the shared Strix Halo were 5.68 and 5.74 ms with device addresses,
versus 5.66 ms in both host-addressed runs. A 71-stream worker image
then reproduced the token IDs and logit bytes with the worker's 4 KiB
selection stride through both ordinary decoding and score capture.
The development Phlegm worker selects these streams from the
`sampled_embedding: selector-slabs-v1` manifest entry. The exporter
includes all direct and continuation streams and the separate adaptive
policy family. The host binds the full slab table once and passes the
previous selection view by position. It uses direct addressing for
forced and initial inputs and still submits each token step.

On the 123.35 s adaptive recording, the NPU supplied 398 embeddings
across 413 decoder steps in five windows. Sampled temperature zero,
fixed-temperature alignment, prompts, and the retry fixture exercised
the device-addressed route. The long, clean, prompted, and greedy
deterministic cases matched the reference worker's language,
tokens, segments and word timings. The retry fixture exercised five
device-decided retries. Phlegm HTTP also passed word timing and silence.

In a device/host comparison with four warmed trials per route on the
shared Strix Halo, median wall time was 4.888 s with device addressing
and 5.100 s with host addressing. Decoder medians were 2.164 s and
2.260 s. Both routes produced identical tokens over 413 steps and
uploaded policy 15 times. The wall-time difference includes encoder and
shared-machine variation.

Run `open_kernels/designs/whisper_sampling/export_continuation.py` with
the staged dense projects, adaptive policy project, existing
`probability.json` and output directory. Pass the Peano compiler via
`--clang`. Feed the resulting probability image and manifest into the
resident assets used by `export_whisper_kernels.py --resident-assets`.

- `build/whisper-fused-embedding/full-context-summary.json` SHA-256 `b91f6df037cfad6d1337123db311fd661c02e3713ef5411c2a2ca3e3b671d845`
- `build/whisper-fused-embedding/export/probability.elf` SHA-256 `d8f99d12f0e15d266b9bff0e843ec0c2e33db75fdbe67bee525dd5923c5eb73e`
- `build/whisper-fused-embedding/worker-report.json` SHA-256 `2194fa037b60ff6761d1c124cb79f8fa0db1d3169ad19e7873a394a07c039eb9`
- `build/whisper-fused-embedding/api-report.json` SHA-256 `afe5af6cbf651891a195437cfcd7132cb6029a4bf255b012024fd0ae7d600b71`
- `build/whisper-fused-embedding/timing-report.json` SHA-256 `e657abe98293a58ec38e747b448feb6b132f47753f7ad79949b15d17147d665a`

### Run two sampled continuations in one dispatch

The two-step prototype runs the same decoder and sampler twice in one
transaction. The second step reads the first step's selection directly
from the 4 KiB-spaced selection table. It uses the next offset in the
position table and retains the device history and draw counter between
steps. There is no host read or launch between the two tokens.

The English and Hindi replays matched all 64 token IDs and the logit
bytes at the paired boundaries. They used 36 dispatches instead of
64 including warmup positions. In a single replay per route, the 28
paired dispatches took a median 10.76 ms, against 11.12 ms for the
corresponding two separate dispatches.

Across the 14 context extents, a 448-position English replay and
32-position Hindi replay matched all 480 token IDs, paired-boundary
logits and the final decoder cache bytes. Launches fell from 480 to 244.
The 236 paired dispatches had a median of 11.16 ms versus 11.40 ms for
the sum of the matching single dispatches. The replays continued past
end-of-transcript to exercise the full context.

The same replay through paired word-alignment streams reproduced every
captured score byte. The two dispatch schedules again matched all
480 tokens, the paired-boundary logits and the final caches. A separate
copy stream reproduced 16 bit-pattern fixtures without modifying the
second score row. The median was 11.18 ms for the paired capture
dispatch and 11.43 ms for the corresponding two single launches.

The Phlegm development worker selects paired continuations when the
probability manifest advertises the two-step ABI. It reads both
selection records with one buffer synchronization and counts only
tokens through the first end-of-transcript. A memory tile copies the
second captured score row into the first slot if only the second token
is text. This keeps the inputs to device word alignment compact and
does not read the scores to the host. After a timestamp the worker
uses a single launch, since the next choice can end the window. This
removed all five discarded steps on the 123.35 s recording, which
used 182 paired launches in its 413 logical steps. The `--paired`
continuation export is opt-in.

In six alternating trials on the same probability and encoder images,
the 123.35 s recording went from 413 to 231 decoder launches. Median
decoder time was 2.230 s single and 2.204 s paired. Median wall time
was 5.060 s and 5.024 s, respectively. Two of the six trials had
slower wall time with pairing, and encoder time varied despite the
identical encoder image. A separately started worker bracket showed a
larger apparent difference with a similar change in encoder time. The
same-image result is the better estimate of batching's effect.

Across 146 clean and noisy English, German, Spanish and French
recordings, the worker reproduced every language, token, segment and
word timing. The corpus used adaptive transcription and exercised
2,022 paired launches without a discarded step. Those recordings
did not trigger a temperature retry. A separate noisy recording with
a fixed test seed made one retry and five device draws on both paths,
with identical tokens, segments and word timings. The Phlegm worker
and HTTP tests also passed prompted, fixed-temperature, adaptive,
word-timing and silence requests.

- `build/whisper-fused-embedding/two-step-report.json` SHA-256 `85899da1f3f602297243dd1ab592c061e1ea6703a9c956fdc627b39732fd81a8`

- `build/whisper-fused-embedding/two-step-full-report.json` SHA-256 `8385b7c6dfe86890757d6ebd7e8568bf4155f52b260124c47e2aa61215505426`

- `build/whisper-fused-embedding/paired-alignment-replay.json` SHA-256 `e53ebf5147e001344026d94db3ba1a780b52da6513835cace33ec1400ce4f103`

- `build/whisper-pair-alignment/corpus-summary.json` SHA-256 `0a213267dee93ce24e066f23c55cf18681c8ce0702deea7641b82258a82a1e1c`

- `build/whisper-pair-alignment/worker-report.json` SHA-256 `566526a8d1ddebf4c25118d4a59ed8f0784561cd5d6273c7e7d33e973064b609`
- `build/whisper-pair-alignment/api-report.json` SHA-256 `18124be00e6c657b183f9b65b9f7a1cea7b101aaaf9e9b9209e7500af3e26f43`
- `build/whisper-pair-alignment/seeded-retry-summary.json` SHA-256 `a529c4c3899fe1997938da09d2181a3a6555ea520eaba8ef096208c08d0246b2`

- `build/whisper-pair-alignment/timing-same-image.json` SHA-256 `ce7af7599c85c469e7a18efd823e7d3e239b064ba74bff0e6ed18c1d95cc4de1`
- `build/whisper-pair-alignment/timing-unconditional-pairs.json` SHA-256 `8d20cf0e8e90c6a58d85b3251a906a3a66656522edb799177f3816183085a306`
- `build/whisper-pair-alignment/timing-report.json` SHA-256 `722db6faee611c5999854e69c79f1087b189c5218edb677a62b6de1982d910ec`

### Share packed Q2 loads across vocabulary row groups

The guarded greedy decoder computes its vocabulary shortlist with four
integer accumulators. Loading the activation and packed weight vector
once per octet lets all four accumulators use those operands. The
accumulation order within each row group and the packed layout are
identical. The linked scoring function's text shrank from 1,312 to
1,104 bytes. All 30 rebuilt normal, alignment, prefix and repair
instruction streams matched their prior bytes and shared one static
image.

| Decoder position | Previous | Shared Q2 loads | Matched transfers |
|---|---:|---:|---:|
| 32 | 3.055 ms | 3.008 ms | 2.337 ms |
| 160 | 3.125 ms | 3.081 ms | 2.351 ms |
| 448 | 3.397 ms | 3.358 ms | 2.526 ms |

These are medians from a rotated comparison using the packaged encoder's
captured cross-K/V and the same instruction bytes on Linux
`7.2.15-4-omarchy`. The comparison reproduced the decoder workspace,
sparse output and cache at all three measured positions. Across a
separate 448-position recurrence using the same capture, language
selection, emitted tokens, embeddings, history and six alignment score
views matched the preceding image. The masked FP64 token comparison
had zero misses.

Eight worker requests matched tokens, segments, word timings and
adaptive scores. Across six warm Phlegm samples per image on the 123.35 s
recording, the decoder took 1.241 s versus 1.260 s and end-to-end
inference took 3.464 s versus 3.485 s. Both ran 413 decoder steps
and 160 encoder layer runlists. All 146 English and clean/noisy
multilingual clips matched the preceding package's tokens, segments
and word error counts.

In a separate same-weight CPU–NPU–NPU–CPU bracket on the shared
machine, the NPU median was 3.455 s, and 16-thread whisper.cpp took
11.062 s. The NPU used five encoder windows and made 17 word edits.
The CPU used seven and made 18. The resident package refused startup
with host attention requested.

- `build/whisper-decoder-q2-shared/stage-report.json` SHA-256 `84027eaed4c0d22de9db5a87e16ce2ccac106c3e06cc70d9adef829c3cd2c143`
- `build/whisper-decoder-q2-shared/stream-report.json` SHA-256 `dd5013078463c29b37d40302a5788108d910cb85f0e4056431afb1cc2b8f0d1d`
- `build/whisper-decoder-q2-shared/context-candidate.json` SHA-256 `69a310e9fc46d8c50e42cdeedf8186afa8770f1fe2d7a78dab45e3b349c028c3`
- `build/whisper-decoder-q2-shared/worker-report.json` SHA-256 `0b04d340cc04eedc2e1b13c6de6843965d7a1f407fcea9ba6dfc18de1b9d6b8f`
- `build/whisper-decoder-q2-shared/phlegm-summary.json` SHA-256 `734e63ccbf2d1eac88b56c87b3f788538ef8bf4d8e9a1c805ae79a9c0c5f54cd`
- `build/whisper-decoder-q2-shared/cpu-summary.json` SHA-256 `38ee88502232ab887a3ff9f0581c419b5d65d25eee67a5ce3114075b23b520f1`
- `build/whisper-decoder-q2-shared/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-decoder-q2-shared/candidate/final.xclbin` SHA-256 `f6ddbd123ad0f33055df9e381a5cefab9fbe9d6b84bc2444d3c4368f617d2d6f`

### Measure projection, cache and vocabulary traffic separately

Separating the decoder runtime schedule produced four transfer controls
that share the full transfer control's static image. The full control's
instructions match production at positions 32, 160 and 448. The four
partial streams also ran against captured intermediate states using
the production arithmetic. The isolated projection, self-attention
and cross-attention outputs matched their values in the full decoder
workspace at each of those positions.

| Stage at position 448 | Scheduled payload | Active median | Transfer median | Median paired compute cost |
|---|---:|---:|---:|---:|
| Decoder projections | 64.97 MB | 1.677 ms | 1.456 ms | 0.220 ms |
| Self-attention | 10.17 MB | 0.452 ms | 0.318 ms | 0.140 ms |
| Cross-attention | 16.73 MB | 0.681 ms | 0.444 ms | 0.247 ms |
| Vocabulary and token selection | 20.40 MB | 0.747 ms | 0.542 ms | 0.206 ms |

The payload counts include explicit data descriptors and the native
refinement and embedding reads. The counts exclude packet headers and
small shim bookkeeping transfers. Isolated timings each include a
separate launch. The full transfer control moved approximately 112.28 MB
and took 2.421 ms, for 46.38 GB/s of scheduled payload. On the same
boot the continuous eight-column read control reached 52.21 GB/s.
At that rate the same payload would take 2.150 ms, putting the full
transfer schedule 13% above the continuous-stream estimate. The full
decoder took 3.246 ms, 34% above the matched schedule. At position
32 the matched control took 2.327 ms and the decoder took 3.008 ms.
The cross-attention cost stayed roughly constant across context lengths.

- `build/whisper-decoder-traffic/traffic.json` SHA-256 `cbce74215f37ad2e54ba1103a2b1172734a9a5474bc6340f5f6cb31f12ccdf47`
- `build/whisper-decoder-traffic/replay.json` SHA-256 `1293dadf889dbddfea6421690b4c1e12a394ea4ee8b1e7cad9c9319e47e076c8`
- `build/whisper-decoder-traffic/active-phases.json` SHA-256 `12371e129068c9a97487e3104bfda2a64ba6068c2251df74487547b58b56f3ba`
- `build/whisper-decoder-traffic/stream-baseline.json` SHA-256 `8c72cbad7be446b6dff20a4c54eca74065a7d2f2e7e6b8c01254fde6d1bf8fb4`

### Share activation loads in decoder matrix attention

Self- and cross-attention now compute two output tiles per activation
load. The two accumulators retain the same multiply-accumulate order.
Cross-attention alone fit with 16 bytes to spare at `-O2`. Applying
the same change to self-attention initially exceeded the core's
16 KiB program budget at both `-O2` and `-Os`. Sharing the online
softmax update recovers the duplicated mask, exponential, and
reduction code. The combined `-Os` variant uses 14,848 bytes of
program text and fits the existing stack and DMA allocations.

| Decoder position | Previous | Cross-attention only | Combined shared loads | Matched transfers |
|---|---:|---:|---:|---:|
| 32 | 3.014 ms | 2.933 ms | 2.957 ms | 2.348 ms |
| 160 | 3.094 ms | 3.019 ms | 2.996 ms | 2.360 ms |
| 448 | 3.294 ms | 3.215 ms | 3.144 ms | 2.456 ms |

The combined path was 4.6% faster by median paired ratio at position
448. It reproduced the whole workspace, sparse scores, shortlist and
cache at the three replay positions. All 30 rebuilt greedy, capture,
prefix and embedding-repair instruction streams retained their bytes
and matched one static image. The 448-position recurrence matched
tokens, embeddings, history and raw word-alignment capture. The
masked FP64 token reference had zero misses.

All 146 English and clean/noisy multilingual clips reproduced the
preceding package's tokens, segments and word errors. The sampled
export recompiled its cross-attention with the same load reuse and
retained the sampled self-cache layout. It rebuilt 42 ordinary,
prefix and score-capture streams. A replay at 448 English and 32
Hindi positions reproduced all dense vocabulary scores and token
choices. The independent FP64 sampler matched all 476 draws. All
204 checked alignment rows passed their independent score reference.
The worker matched all eight requests, including English, Hindi and
Mandarin word timings, prefix processing and adaptive scores. The
long paired request took 1.231 s in the decoder versus 1.256 s with
the preceding package. Phlegm passed forced retry and HTTP word timing.
The same-source-weight CPU–NPU–NPU–CPU bracket took 3.447 s on the
NPU and 11.050 s with 16-thread whisper.cpp. The NPU used five
encoder windows and made 17 word edits. The CPU used seven and made
18 edits. Startup refused an explicit host attention override.

- `build/whisper-decoder-attn-shared/stage-report.json` SHA-256 `29bb631319cb1c005e799d50b4d6222e15aa1e3de492c1a978fb51f085ba48c1`
- `build/whisper-decoder-attn-shared/cross-compiler-report.json` SHA-256 `f206d547fff8c94ecfb643e0d77b3e0d7ced59880e98aeb4e13692fdb7cc243c`
- `build/whisper-decoder-attn-shared/combined-stage-report.json` SHA-256 `cc4a7907673b7414947e48d2cadcd4a705c49d26f83f381e9ba31b2cfa5feccf`
- `build/whisper-decoder-attn-shared/stream-report.json` SHA-256 `02a55ea516d34eaa9da346cd57d76c5dc939ff21d03391b2d52ab6d4ab65e974`
- `build/whisper-decoder-attn-shared/context-candidate.json` SHA-256 `58e903a23a5366cfcbde563e84e1e9be3d6971846a4d2f7bcfbd4be99dc7cca2`
- `build/whisper-decoder-attn-shared/phlegm-finalists.json` SHA-256 `ea910656c879837e0381b79ac8bfdb1cd7cd3c77198278615348c5b8289b6e22`
- `build/whisper-decoder-attn-shared/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-decoder-attn-shared/worker-report.json` SHA-256 `7aaeaf47dbf10096cf115cbc3110ebdfbb72baec0bba0fccc486e1f3d657fc27`
- `build/whisper-decoder-attn-shared/cpu-summary.json` SHA-256 `6f5ea6675d2e91a50b3e7113f974e61f585381560e7a3ae3b90a06fce8fb25d6`
- `build/whisper-decoder-attn-shared/retry.json` SHA-256 `92cfdd71862eb8af7fc8446945dbfe4442467c10aa9498997f13c1fcbabef45e`
- `build/whisper-decoder-attn-shared/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-decoder-attn-shared/sampled/recurrence-reference.json` SHA-256 `6ca59a55418d574daed16cc37f9b778d59567ee251eaa157ec483ab4aa25cec0`
- `build/whisper-decoder-attn-shared/sampled/full-device-proof.json` SHA-256 `6c07acfe73f671655ba7d7a60d9aa9860883cec0e190e6360b91fb3cec63e10e`
- `build/whisper-decoder-attn-shared/sampled/probability.elf` SHA-256 `e5e0085d14ea67666a778fb5e56fce64a178edb54f80e0c80bdeff58168650a5`
- `build/whisper-decoder-attn-shared/compact-os/final.xclbin` SHA-256 `7db2cf71e754a954768b2d14d72aa19abd14985d053abddbf76f008a64d2c82c`

### Shorten decoder projection headers on the weight DMA channel

Finish on TLAST allows the existing core input DMA to accept a short
header and full weight records on the same channel. The shim issues
the header separately and repeats one descriptor for its consecutive
weight records. A device probe compared 148,992 output words across
16 inputs. The short headers and both full records arrived in order
with zero mismatches. [AMD AIE-ML v2 memory module](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Module)

Trimming unused words at the end of 196 headers removed 1,285,888
scheduled DDR bytes per token and retained the qualified static image.
Moving the bias next to the control words for stages without layer
normalization removed another 1,024,000 bytes. That variant requires
a matching packed header layout and header-reading kernel. Packed
weights, accumulation and activation arithmetic kept their original
formats. The padded, trimmed and compact streams matched the workspace,
cache, shortlist and sparse output at positions 32 and 448.

| Full-context route | Median active time |
|---|---:|
| Qualified schedule | 3.159 ms |
| Separately framed records, padded headers | 3.181 ms |
| Trimmed headers | 3.158 ms |
| Compact headers | 3.145 ms |

In a repeat with the byte-identical compact transfer control, compact
headers took 3.139 ms versus 3.164 ms for the qualified route. The
matched transfer medians were 2.425 and 2.465 ms, respectively. The
compact layout removed 2.1% of the full-context scheduled payload.
It improved the median paired active ratio by 0.3–0.8% across the two
runs. The release candidate retains the existing header format.

- `build/whisper-short-projection-header/short-header-report.json` SHA-256 `86c32ce014711c93722d6fb19245e7f6f19355e329a7b6422dafd0b025e7973e`
- `build/whisper-short-projection-header/reframing.json` SHA-256 `0f4f81eabd78bfc045e85bef1cfcf0d86de69a6edd7ecbc1041bae4b73b20475`
- `build/whisper-short-projection-header/stage-report-compact.json` SHA-256 `b3127b1cb7369b5870257dc5ea0073dbf560f9155fbc00fe1e63b7ca4726d5aa`
- `build/whisper-short-projection-header/stage-report.json` SHA-256 `a128d748f0dd8d0248e50868418dbf70e3d6b4bc47c11c219500fd3cbffa62b0`

### Balance decoder projections with narrower row bands

The 1,280-row projections divide into ten 128-row bands. Two columns
serve two bands each, and six serve one each. Splitting the same
32-row dot-product tiles into 64-row bands gives four columns three
bands and the other four two bands. Thirty-two-row bands give all
eight columns five bands. Both builds preserve the five channel
groups per row and use compact headers on the existing weight channel.
They keep the original decoder workspace offsets and vocabulary format.

In an output projection, the busiest column receives 387,072 bytes
with the qualified schedule, 277,312 with 64-row bands, and 231,104
with 32-row bands. The weight bytes are unchanged across columns in
aggregate. Compact headers remove 2,309,888 scheduled bytes per step.
Each variant reproduced the entire workspace, cache, vocabulary
shortlist and sparse result at positions 32 and 448. Each active
variant has a transfer-only image with byte-identical instructions.

| Projection band | At position 32 | Matched transfers | At position 448 | Matched transfers |
|---|---:|---:|---:|---:|
| 128 rows | 2.918 ms | 2.314 ms | 3.112 ms | 2.436 ms |
| 64 rows | 2.873 ms | 2.267 ms | 3.058 ms | 2.372 ms |
| 32 rows | 2.937 ms | 2.267 ms | 3.126 ms | 2.379 ms |

The 64-row variant improved the median paired active ratio by 2.0%
at position 32 and 1.7% at position 448. Reducing the band to 32 rows
raised active time despite the more even transfer distribution. An
initial prototype retained the old ten-packet Q8 control count after
moving to five packets per band and stalled. The corrected packer sets
five for both Q4 and Q8, and zero for reduction.

The development bundle rebuilt 30 greedy and 42 sampled instruction
streams, including forced prompts and alignment. Reversing the tile
ordering independently reproduced all 58,982,400 quantized projection
weight bytes and 307,200 bias bytes across the four decoder layers.
Greedy recurrence reproduced all 448 tokens, embeddings, history records
and raw capture data. The sampled decoder preserves its original
floating-point Q4_K accumulation and BF16 split sums, while greedy uses
integer projection minima. The first sampled bundle accidentally used
greedy's projection object and returned different vocabulary scores.
Rebuilding with the sampled arithmetic reproduced all 480 score rows
and sampled token decisions. All 476 independent FP64 draws matched.
Eight worker requests reproduced tokens, segments, word timings and
adaptive scores. Forced retry and Phlegm's HTTP word timing passed.
All 146 English and clean/noisy multilingual clips matched the previous
package's tokens, transcripts, segments and word errors. The worker
refused to start with host attention selected.

In the exclusive benchmark window, six warm Phlegm samples per image
on the 123.35 s recording took 3.395 s with the preceding package and
3.373 s with the 64-row package. Decoder time fell from 1.208 s to
1.186 s and encoder time stayed at 2.184 s and 2.183 s. The two routes
ran the same 413 decoder steps and 160 encoder runlists. Each of the
three paired groups favored the 64-row package. Earlier samples at
94–99% system CPU use raised encoder latency even though both bundles
reference the same encoder ELF. The exclusive window supplies the
latency comparison.

The same-source-weight CPU–NPU–NPU–CPU bracket measured 3.371 s on
the NPU and 8.059 s with 16-thread whisper.cpp, a 2.39× speedup.
The NPU used five windows and made 17 edits, and the CPU used seven
windows and made 18 edits against the same 269-word reference. The
validated development package is in `build/whisper-projection-bands/kernels`.

- `build/whisper-projection-bands/stage-report.json` SHA-256 `c6e2ce9443374895cecf5932a6b33cb9033d2db06517bd71e9e949656c3c819a`
- `build/whisper-projection-bands/traffic.json` SHA-256 `723dd8e15784ff1f47aed4bf36248a18217ac89200508770cf9075815ea3e1ad`
- `build/whisper-projection-bands/repack-report.json` SHA-256 `4b86abe7b87c1d5652b898cf1af05108b6f1fa0e9ae35f4e4891e3e466df7c36`
- `build/whisper-projection-bands/package-report.json` SHA-256 `f5aa930dc409be2fb9512c67d39a3922a6904c29b831206491d06b60d1f35f4f`
- `build/whisper-projection-bands/phlegm-quiet-summary.json` SHA-256 `61109235c1bdaabba837dd0e136871d5984165b18cd14253af0555a7a6b4df1c`
- `build/whisper-projection-bands/phlegm-summary.json` SHA-256 `ebf58fec11ecace053298856582874ce2221deee13333f8cf5338d407508f0d5`
- `build/whisper-projection-bands/context.json` SHA-256 `544bfd53ea92fa4ebd80cccf2a8597b4d688ea8ae0f1f33c3be13f0a677d8a9b`
- `build/whisper-projection-bands/sampled/full-device-proof.json` SHA-256 `f3a9e40b4dbcbe57b8442fa21b1ae46cb65f8ef256f67310c48f8fe49b79d545`
- `build/whisper-projection-bands/sampled/recurrence-reference.json` SHA-256 `6ca59a55418d574daed16cc37f9b778d59567ee251eaa157ec483ab4aa25cec0`
- `build/whisper-projection-bands/worker-report.json` SHA-256 `83aae55c5a38051a0e581d53a4a8504e7589d91d58fcceea847deb70418be289`
- `build/whisper-projection-bands/retry.json` SHA-256 `7c2eb35828890428fc241ee7654411ecbe0932e3a5e1093bbc10dcf6b8c9f1e4`
- `build/whisper-projection-bands/api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `build/whisper-projection-bands/corpus-summary.json` SHA-256 `456175915bd5ca091e100daeab4b0fa6739c9c1a1699cd67ab0f497fe659fb80`
- `build/whisper-projection-bands/cpu-summary.json` SHA-256 `61dce30d3e09366989a460039c6309b57a051a8b994fbe1e79ca9ebd38a8e8b5`

### Compare complete CPU and NPU inference with the same source weights

Phlegm ran the guarded NPU path with segment timestamps, PCM frontend,
fused encoder QKV and device cross-K/V. The CPU reference was
whisper.cpp 1.9.6-dev at `197887742188b0ca0368e350b6815e57a80e1375`,
compiled in native Release mode with the CPU backend and FlashAttention.
The local loader accepted the original Q4_K, Q8_0, Q6_K and FP32 tensors
from the Handy Computer GGUF. The reference conversion changed tensor
names, container and vocabulary encoding. It copied the underlying
weight and filter bytes. Both timed paths had loaded the model and run
a warmup. Both used greedy transcription with English supplied.

| Recording | Phlegm NPU | CPU, 16 threads | CPU / NPU | Encoder windows, NPU / CPU |
|---|---:|---:|---:|---:|
| Short LibriSpeech utterance | 0.885 s | 2.409 s | 2.72× | 1 / 1 |
| 123.35 s LibriSpeech recording | 5.752 s | 19.678 s | 3.42× | 5 / 7 |

The two long CPU trials took 19.483 and 19.873 s. The bracketing NPU
trials took 5.902 and 5.603 s. Word edits against the 269-word long
reference were 17 on the NPU and 18 on the 16-thread CPU reference.
Different timestamp decisions led to different window counts. The
same-worker comparison above also held the NPU encoder fixed and
compared the decoders using the same 413-step trace.

The two 8-thread CPU trials took 26.806 and 25.136 s. A kernel build
overlapped the first 8-thread leg. The 16-thread and NPU legs used
the shared Strix Halo with Linux `7.2.15-1-omarchy` and XRT 2.21.75.

Evidence under `build/whisper-cpu-reference`

- `summary.json` SHA-256 `1196f85418775c7f562adf6fcdd6dd61ce29c3baa314bf3df2fd98b59f7e95f5`
- `same-weights.ggml` SHA-256 `9e0f12c83e04dc3eac12ce1b0a32c7f9f06c6018c1c39d0b646af2a6f72fbfda`
- `paired/` and `paired-short/` contain the per-leg timing, window counts and CPU transcripts.


### Static decoder layer experiment

Layer zero loaded real Q4_K_M weights, used a fixed token replay and took
cross K/V from a captured encoder window. Four columns ran the Q8
projections and four ran self- and cross-attention. Layer normalization,
bias, residuals, GELU and the split FFN reduction also ran on the NPU.
The single-dispatch route distributed nine stages through one static
image, with a shared device buffer connecting the stages. The current
self K/V row came from the device's Q/K/V projection. Prior rows were
preseeded for each tested position. The probe leaves that preseeded cache
intact between calls and returns the layer output.

These are host-observed diagnostic medians in milliseconds per layer on
Strix Halo, Performance power mode, Linux `7.2.15-1-omarchy`, XRT
`2.21.75`, and firmware `1.1.2.65`. The NPU was reserved and the machine
was shared. Each route ran 16 measured trials per position, alternating
the order and warming each route before its measured trial. The matched
four-plus-four-column controls shared the same weights, data layout and
arithmetic. Their linked core and static configuration binaries matched
within each image. The existing worker's two eight-column kernel images
were also replayed with Python host arithmetic and transfers for context.

| Decoder position | Existing kernels with host boundaries | Separate contexts, nine calls | Shared image, nine calls with readback | Shared image, nine calls | Shared image, one call |
|---|---:|---:|---:|---:|---:|
| 1 | 6.668 | 5.189 | 3.148 | 2.807 | 2.041 |
| 32 | 6.724 | 5.256 | 2.758 | 2.857 | 2.256 |
| 33 | 6.383 | 5.134 | 3.159 | 2.986 | 1.987 |
| 448 | 6.555 | 4.982 | 3.255 | 2.928 | 2.112 |

Removing four context crossings from the nine-call route saved
2.05–2.40 ms in these position medians. Combining the shared-image
calls saved another 0.60–1.00 ms. Adding a readback and upload between
shared-image calls varied from a 0.10 ms reduction to a 0.34 ms increase
across the four medians. This control covers intermediate transfers alone.
The existing-kernel replay also does layer arithmetic, packet assembly
and self K/V staging on the host and emits full attention probabilities.
The 16 matched per-position trials gave a median speedup of 3.07–3.16×
versus that replay.

The four matched routes returned bit-identical intermediate buffers and
layer outputs on every repeat. Against the independent FP64 reference,
maximum relative L2 error was `6.97e-4` at any observed intermediate and
`4.06e-4` at the layer output. Projection cores used up to 9,788 B of
program text and 62,336 B of local storage including stack. Attention
cores used 9,004 B and 29,504 B, respectively. The shared image SHA-256
is `d26cd2af4fc47324ac0a042c2e6d2aa6dcb402d6bb0f77e2e8e73dbd3de323e7`.
The report at `build/whisper-decoder-layer/comparison.json` has SHA-256
`5019c169dfc27775266fd263cf59e1b6d3106fd21edb9944e91bc6e0d22d2`.

Build with the repository's IRON toolchain and replay with an XRT Python
environment that has NumPy, ml_dtypes, SciPy and gguf.

```sh
python open_kernels/designs/whisper_decoder_layer/build_comparison.py build/whisper-decoder-layer
python open_kernels/designs/whisper_decoder_layer/check.py \
    --gguf build/model-q4/model.gguf \
    --cross-kv build/tile-probe/first-window-32-xkv.f32 \
    --kernels build/whisper-decoder-layer \
    --existing build/whisper-decode-attn/shared-export \
    --compare --rounds 16 --report build/whisper-decoder-layer/comparison.json
```

This measures one layer with staged inputs and greedy-attention output.
A worker route still needs persistent cache updates, an all-layer schedule,
the vocabulary head and token selection, and an alignment output stream.
Compare real transcripts, word timings and resident-worker repeatability
before using those schedules in Phlegm.

### Persistent decoder body and DMA floor

The persistent variant runs all four layers in one dispatch, places each
layer's output directly at the next layer's input, and writes the updated
self-attention block back to its device cache. Each of the 14 instruction
streams uses the same static image and reads only the occupied self-cache
blocks. Cross-attention still reads all 1,500 positions. The replay supplies
the input embeddings and position metadata and checks the hidden states
before the final norm and vocabulary head.

Starting from an empty self-cache, one Q4_K_M replay advanced through all
448 positions with captured cross K/V. All 1,792 written rows matched
the device's own projected K/V bit for bit, with the cross cache intact.
Self- and cross-attention had at most `3.77e-5` relative L2 error against
independent FP64 calculations with the device Q and K/V supplied. Using
the independent reference through every layer, maximum final hidden-state
relative L2 reached `2.32e-2` at position 177. The `3e-3` layer-output gate
failed. This identifies growth through the chained computation even though
the attention math and cache writes passed their checks. The replay
report SHA-256 is
`434b0acd111d0be484f3b038bb7faa324ca9b8cf0ad89bc711ca8ffdf1419330`.

The 448-position run had a median dispatch time of 5.57 ms excluding the
first position. A separate paired section warmed each image and timed
16 trials per route on a shared Strix Halo machine in Performance mode.
The DMA-only core consumed the same packets and produced placeholder
outputs. The full and DMA-only instruction streams were byte-identical
at both measured cache sizes.

| Position | Weight and cache traffic | Compute median | DMA-only median | Paired compute / DMA |
|---|---:|---:|---:|---:|
| 32 | 137.44 MB | 6.44 ms | 4.58 ms | 1.52× |
| 448 | 145.96 MB | 7.08 ms | 5.08 ms | 1.41× |

The traffic column is calculated from the weight and cache descriptors.
The timing includes workspace DMA, task boundaries, and the dispatch.
The DMA-only route already exceeds the accepted 3.89 ms CPU decode-step
baseline, which includes the vocabulary head. A sustained 74.83 MB
read-only weight stream measured 26.14 GB/s on four columns and 34.69 GB/s
on eight in a separate named-NPU diagnostic. Report SHA-256 is
`3bce29ba38552b310870f9fabf49cbe69d069c168fb86a6a217903c101840fa5`.
The measurements establish the cost of this DMA schedule and the benefit
of wider weight streaming on this host.

The selected GGUF carries 44.24 MB of Q4_K decoder projection weights and
13.93 MB of Q8_0 projection weights, excluding encoder-produced cross K/V
and normalization. The tied head is 54.46 MB of Q6_K. The current
four-layer Q8 projection stream moves 105.06 MB including headers, and
the existing Q8 head stream moves 74.83 MB. Stream native packed GGUF
weights and use more columns for projections. At the measured 34.69 GB/s,
native weights plus even the position-32 BF16 cache traffic would take
about 4.18 ms to read. Reducing cache traffic, improving sustained rate,
or amortizing weight reads also matters for beating the CPU.

Build all 14 persistent streams and the two matched DMA controls with
the same IRON setup as the single-layer probe. Run the Python replay with
the NPU reservation held.

```sh
python open_kernels/designs/whisper_decoder_layer/build_persistent.py build/whisper-decoder-persistent
python open_kernels/designs/whisper_decoder_layer/check_persistent.py \
    --gguf build/model-q4/model.gguf \
    --cross-kv build/tile-probe/first-window-32-xkv.f32 \
    --kernels build/whisper-decoder-persistent \
    --report build/whisper-decoder-persistent/replay-448-floor.json --floor
```

### Native packed decoder projections

The mixed decoder image retains the selected GGUF's Q4_K nibbles,
six-bit scale and minimum fields, and FP16 superblock factors. It
transposes the bytes into matrix-unit lane order and widens the factors
on device. A 128-row band uses five DMA packets for Q4_K and ten for
Q8_0. Q8_0 output projections reuse the existing Q8 kernel. The 24 Q4_K
and eight Q8_0 decoder tensors use 60.83 MB after including the projection
headers, down from 105.06 MB in the expanded Q8 image. A 92,160-byte
tile round trip recovered every raw byte. A separate Q4 GEMV regression
matched all outputs from its previous build on eight NPU runs after sharing the integer
dot-product code.

The full 448-position replay preserved all 1,792 persistent self-cache
rows. With identical device inputs supplied to FP64 references, the
worst per-projection relative L2 error was `1.33e-3`. Chained decoder
hidden states still failed the `3e-3` gate and reached `3.44e-2`. The
native packed variant therefore provides a working kernel and transport
measurement, with model-level numerical qualification still pending.

These timings exclude the vocabulary head, use 16 paired trials and
warm each route before its measured trial. The NPU was reserved on a
shared Strix Halo machine in Performance power mode. The compute and
DMA-only native streams had byte-identical instructions.

| Decoder position | Expanded Q8 compute | Native mixed compute | Native DMA only | Native weight and cache traffic |
|---|---:|---:|---:|---:|
| 32 | 6.59 ms | 6.48 ms | 3.61 ms | 93.20 MB |
| 448 | 7.17 ms | 7.18 ms | 3.92 ms | 101.72 MB |

The native layout reduced the matched schedule's required traffic by
44.24 MB per token. It left compute time roughly flat. The median
paired compute-to-DMA ratios were 1.80× and 1.84×, so the native
matrix loop and its epilogue remain a substantial cost. The report at
`build/whisper-decoder-native/replay-448-floor.json` has SHA-256
`982cac776505f132f97c6455d8be367bd2e6471a9d04c4c1d84990ec1dae40a0`.

The decoder probe uses the IRON build and hardware harness described
above. Append `--native-q4k` to `build_persistent.py` and
`check_persistent.py`. Pass `--q8-control` with the expanded-image
directory to collect the paired comparison.

An optional integer-accumulating Q4_K image aligns the eight
sub-block dot products to one binary point. It narrows each partial
before applying the six-bit sub-scale and converts the combined
integer dot to FP32 once per 256 weights. At position 32, its median
was 5.82 ms, versus 6.52 ms for floating-point Q4_K and 6.56 ms for
expanded Q8 on the same replay. Its matched DMA control took 3.96 ms.
The integer path preserved all 128 cache rows on this replay. The
conditioned projection error increased to `5.67e-3` and the
chained output error reached `1.54e-2`. It remains an experiment.
Build it with `--native-q4k --integer-q4k --blocks 1 --floor 1`
and compare with `--positions 32 --compact-control` pointing at the
floating-point native image directory. The report at
`build/whisper-decoder-q4k-integer/replay-32-final.json` has SHA-256
`c3e53849bb6ed8e9a1109313a8bd4a0f8075ee584b322108bf7c6945583569b2`.

### Packed cross-attention cache

The decoder reads all 1,500 encoder frames for each head on each step.
The INT8 variants pack two 32-frame K/V blocks in one cache record. The
self-attention cache still uses BF16 and writes the current row on the NPU.

With one BF16 scale per 32-frame K or V block, dequantizing the records
into BF16 scratch before attention took 9.18 ms per decoder step in the
32-position shared-machine replay. The maximum cross-attention relative
L2 change from cache quantization was `5.98e-2` against BF16, with queries
held fixed. The report `build/whisper-decoder-cross-q8/replay-32.json` has
SHA-256 `bae6e1c97ac93d9d73434985b8abf9d1800ee3dc2a2ef691f340c7a1f05a6a32`.

The direct INT8 matrix variant uses one BF16 scale per frame for K and
another for V. It computes integer QK and PV tiles, incorporates the
scales around FP32 online softmax, and skips the BF16 scratch copy. It
streams one scale record and 24 code records per head, down from 47
BF16 K/V records. Across four layers this saves 14.42 MB per step.
The linked attention core uses 14,672 of 16,384 program bytes. The
compiler needed an out-of-line integer dot helper to reload the
quantized inputs. Inlining produced an unsupported 128-bit extract
from a 512-bit vector in LLVM-AIE.
The NPU has to write this packed cache during prefill before the
candidate can become part of an NPU-only route.

The 448-position replay timed both cache layouts with the same native
projection weights. Each layout's compute and DMA controls had
byte-identical instructions. These are 16 paired trials after warm-up
with the NPU reserved on a shared Strix Halo machine in Performance mode.

| Decoder position | INT8 body | INT8 DMA only | BF16 body | BF16 DMA only | INT8 weight and cache traffic |
|---|---:|---:|---:|---:|---:|
| 32 | 5.47 ms | 3.09 ms | 6.48 ms | 3.85 ms | 78.78 MB |
| 448 | 6.16 ms | 3.07 ms | 7.16 ms | 3.53 ms | 87.30 MB |

The median paired compute-to-DMA ratios were 1.81× and 2.02×.
DMA-only samples at position 448 varied from 2.96 to 3.79 ms between
the 10th and 90th percentiles, so the two floor medians cannot establish
the self-cache traffic slope. All times exclude vocabulary scoring.
The CPU decoder took 3.89 ms with vocabulary in the accepted service
baseline. At the separately measured eight-column rate of 34.69 GB/s,
even a bulk read of the INT8 body traffic plus the 54.46 MB Q6_K
head would take about 3.84 ms at position 32 and 4.09 ms at position
448. This estimate treats all streams as contiguous and allows no time
for arithmetic, dispatch, or workspace.

Separate controls replaced the attention or projection arithmetic with
placeholder outputs while keeping every DMA descriptor. In that paired
run, removing projection math saved 1.35 ms at position 32 and 1.72 ms at
position 448 from the difference of medians. Removing attention math
saved 0.74 ms and 1.19 ms. The controls change intermediate values, so
these differences are throughput diagnostics. They cannot be added to
predict the cost of independent kernels. Build the controls in separate
directories with `--only-floor projection` and `--only-floor attention`.
Pass the corresponding directories to the replay with
`--projection-floor` and `--attention-floor`.
The report `build/whisper-decoder-cross-mmac/replay-448-stage-floors.json`
has SHA-256 `af883a324e02348b402b92a33ee83dc15e58770ebfd5142236a77867aca625e7`.

The direct INT8 attention math was within `1.84e-4` relative L2 of FP64
with device queries and the same quantized cache. Quantizing the cache
changed the attention output by up to `1.32e-2` relative L2 with queries
held fixed. The independent chained decoder reference used the same
quantized cache and still exceeded its `3e-3` gate, reaching
`3.11e-2`. All 1,792 self-cache rows matched the device projections.
The route stays experimental. The full replay report
`build/whisper-decoder-cross-mmac/replay-448-floor.json` has SHA-256
`e6ad97f6373cfe2f87d47d699a53c00dd494878ca6daa8b408272471f105ed18`.
The first paired 32-position report
`build/whisper-decoder-cross-mmac/replay-32-floor.json` has SHA-256
`da9192f2c07b4f12da3b205394dccb2270e3a381695b70632e289ff47d3f2fa4`.

An offline 96-position FP64 probe changed only the cache representation.
Adding a per-channel maximum-absolute scale before per-frame quantization
reduced peak cross-attention L2 from `1.32e-2` to `7.46e-3`. Subtracting
the temporal mean before quantization increased the peak to `3.23e-2`
with per-frame scales alone. These measurements hold the query fixed.
The offline output at `build/whisper-decoder-cross-mmac/cache-precision.log`
has SHA-256 `f3197839c3754adf8b53417e2471f064d5e306bd4a8a0cc594f463967519cf5c`.

Append `--native-q4k --q8-cross-cache --q8-cross-mmac` to the
persistent build and replay commands. Use `--floor --compact-control
build/whisper-decoder-native` in the replay to collect the matching
DMA-only and BF16 timings.

### Eight-column persistent decoder

Projection and attention now have eight columns each in the experimental
static image. They occupy separate core rows and share the same two
shim DMA channels per direction, using explicit packet IDs to select the
active phase. The ordinary ObjectFifo placement counted both phases'
shim channels and rejected the shared route. An explicit packet-copy
probe verified both phases with three records per stream and eight
repeated dispatches.

Eight projection cores split the four FFN-down input partitions in two
without changing the reduction order. Eight attention cores divide the
20 heads into groups of three and two. The larger number of headers
adds 2.03 MB to the weight and cache traffic at each decoder position.
The full replay used 16 paired warmed trials on the shared Strix Halo
system. Each placement's compute and DMA-only images had byte-identical
instructions.

| Decoder position | Eight-column body | Eight-column DMA | Four-column body | Four-column DMA |
|---|---:|---:|---:|---:|
| 32 | 3.57 ms | 2.70 ms | 6.10 ms | 3.27 ms |
| 448 | 3.87 ms | 2.84 ms | 6.12 ms | 3.44 ms |

The wide image and the original placement produced byte-identical
workspaces at all 448 positions and wrote all 1,792 self-cache rows
correctly. Both still exceeded the chained FP64 output gate, with the
same maximum relative L2 of `3.11e-2`. The wider placement leaves the
arithmetic unchanged. The wide body ran at 1.33–1.38× its matched DMA
floor and still excludes the vocabulary head. The CPU baseline with
vocabulary scoring takes 3.89 ms per token.

The full report `build/whisper-wide/decoder/proof-448.json` has SHA-256
`add465b092cb97995cabd7e95d813ddcbe56b85097b2082730b3f48a4e0e8d97`.
The first paired report `build/whisper-wide/decoder/proof-32.json`
has SHA-256
`1ae59bfc902f8b679a82cbe6ed8cfd3d41377a6b045e337b186d0d5d7c0d2d29`.
Replacing the per-column waits with one multi-column sync per channel
shortened the instruction stream from 141,504 to 137,472 bytes. It
produced the same workspace at position 32 and no paired latency
improvement. The tested schedule retains the per-column waits.
The comparison at `build/whisper-wide/sync/proof-32.json` has SHA-256
`7cafc2faac01fc94d139075f6fe4d328f4af63b4622eab4b43b6e74b2f561943`.

Append `--wide` to the direct INT8 persistent build and replay commands.
Use `--narrow-control build/whisper-decoder-cross-mmac` with `--floor`
to collect the same-stage arithmetic and DMA controls on the original
placement.

### Native Q6_K vocabulary scoring

The tied vocabulary tensor has 51,866 rows and 1,280 channels. The
native stream pads to 51,968 rows and moves 54.57 MB per token, including
padding. The expanded Q8 image moves 74.83 MB. Packing changes the
layout of the original six-bit codes, sixteen signed scales and binary16
factor per superblock. It keeps the checkpoint's weight values.
The core unpacks each tile into signed integer matrix operands, applies
the per-16-channel scales in an integer accumulator, and applies the
superblock factor after conversion to FP32.

Each row below is a separate set of 16 paired warmed trials on the
shared Linux Strix Halo machine in Performance mode. Each Q6_K image
used the same DMA instructions as its DMA-only control. All times
measure vocabulary scoring from a prepared activation input.

| Q6_K schedule | Native head | DMA only | Expanded Q8 control | Paired native / DMA |
|---|---:|---:|---:|---:|
| One core per stream, BF16 activation | 1.63 ms | 1.07 ms | 1.41 ms | 1.52× |
| Two cores per stream, BF16 activation | 1.45 ms | 1.46 ms | 1.92 ms | 1.02× |
| Two cores per stream, direct FP32 activation | 1.44 ms | 1.44 ms | 1.92 ms | 1.01× |
| Direct FP32, repeated after the 448-position replay | 1.41 ms | 1.43 ms | 1.86 ms | 0.99× |

In the two-core BF16 trial the single-core native control took 1.67 ms.
The memory tile splits each weight packet across two cores and joins
their logits. The direct FP32 build uses the existing FP32-to-INT16
activation preparation. The largest relative L2 against native GGUF
FP64 logits on seven captured inputs dropped from `2.90e-3` with BF16
activation to `4.37e-5` with FP32 on the same sample. At position 12,
BF16 activation changed the top token from 220 to 64. Direct FP32
matched the FP64 checkpoint and host BF16-weight argmax at all seven
sampled positions. These standalone checks use captured inputs to the
head. The combined route below also runs final normalization.

The longer replay checked all 51,866 logits at each of 448 positions.
The FP32 head matched every native GGUF FP64 argmax, with a maximum
relative L2 of `8.15e-5`. The BF16-weight host reference differed
at positions 31 and 379. Direct strided writes from both cores
and the joined-output route produced identical error summaries and
argmaxes. The direct-write route gave less than 1% improvement in
median paired trials and was dropped. The retained two-core image
uses 4,016 program bytes per core. Its 448-position report
`build/whisper-head-q6-fp32/proof-448.json` has SHA-256
`2ffaeef2a1cb805be392e31ba4f8533eb3bd82e438671f326e9e1fcd50b036d8`.
The direct-write comparison report at
`build/whisper-head-q6-direct/proof-448.json` has SHA-256
`897db02d35ac50d8a76ff8db9c8af7f2fca655ebd358718de0d36da9fa238383`.

An offline probe tried an exact greedy shortlist using the high bits of
the native Q6_K codes and a Cauchy–Schwarz error bound. At four high bits,
the certified shortlist kept a median of 31,037 of 51,866 rows. After
rounding refinements up to aligned eight-row reads, the estimated median
traffic was 54.31 MB, close to reading every native weight. Two and three
high bits kept every row at the median. The four-bit coarse winner alone
matched 402 of 448 positions. The probe is recorded without adopting this
shortlist. Report `build/whisper-wide/vocab-bound.json`, SHA-256
`f7d2a9cbd3b6826fb4da5e149ae93e89de409ab9ee9033b194f9fa4229d7ab86`.

Build `open_kernels/designs/lm_head_q8/lm_head_q8.py` with `LMHEAD_Q6_K=1`,
`LMHEAD_K=1280` and `LMHEAD_N=51968`. For the FP32 two-core route,
also use `LMHEAD_CORES_PER_COLUMN=2` and `LMHEAD_Q6_F32=1`.
Build the control with `LMHEAD_NULL=1` in a separate directory.
Replay the raw FP32 head input capture with
`open_kernels/designs/lm_head_q8/check_q6_k.py` using `--dual-core --fp32-input`.
The two-core FP32 report `build/whisper-head-q6-fp32/proof.json` has
SHA-256 `466334d4330e62e65711d6ba0451fcddd91e8302e902b41ebf707230aff9bbc0`.
The one-core and BF16 two-core reports have SHA-256
`d7bef7fe2488cdccd5d3d75e4e9729cf7d7d9390a1ff01b16aaa7ab41ef8df2c`
and `84e079491ab502ae57cf1d25cc76d24592919a9ccb036a00b9358174b7cebba7`
under `build/whisper-head-q6` and `build/whisper-head-q6-dual`.

### Combined decoder step

The wide decoder now has a third phase on core row 4. It reads
the final hidden vector from the same workspace BO that the four
decoder layers write, reads the staged final LayerNorm parameters next
to it, and applies final normalization with FP32 activation preparation.
It scores the vocabulary with the original Q6_K tensor. The host submits
one command and reads the logits after completion. The replay supplies
the next position and embedding input on the host.

At position 32 the combined image took 5.37 ms in 16 paired warmed
trials. Its DMA-only control took 3.87 ms. The body-only controls took
3.61 ms and 3.00 ms respectively, on the same shared Strix Halo system.
Each compute image and its DMA control used identical instructions.
The combined image streams 80.81 MB of body weights and cache records
plus 54.57 MB of vocabulary weights at position 32. The vocabulary
cores use 7,056 linked program bytes each.

The combined decoder workspace matched the body-only wide replay
bit-for-bit across the initial 32 positions. The raw vocabulary argmax
matched the reference at all 32 positions, and the logits conditioned
on the device hidden state had a maximum relative L2 of `4.66e-5`.
The chained decoder body still exceeded its `3e-3` FP64 gate.
Logits from the combined replay receive no generation masks or token
selection on the NPU. The report
`build/whisper-head-integrated/single/proof-32.json` has SHA-256
`3bf2822cc979ffe865e768a3ac8595c02bf4c62b41fc70bc8927a96e4de50979`.

The full replay with BF16 projection preparation matched the wide
body workspace and all 1,792 self-cache rows across 448 positions.
The vocabulary argmax matched the FP64 reference conditioned on the
device hidden state at every position, with maximum logit relative L2
`8.46e-5`. The chained reference differed at positions 166, 271 and 325.
The paired full-step and DMA-only results were 5.27/3.87 ms at position
32 and 5.50/4.08 ms at position 448. The full-step DMA floor alone is
near the 3.89 ms CPU baseline. Report
`build/whisper-head-integrated/decoder/proof-448.json`, SHA-256
`fdf4a50d512be555afb85421ee6b9e8483d81fbb3093b062f806cc33c2db8d5b`.

The initial combined image used two vocabulary cores per column behind
a memtile. It stalled on the first projection at column 6. Giving
adjacent columns disjoint packet IDs reproduced the same stall. The
direct route uses one vocabulary core per column and completed the
replay. The stalled progress capture
`build/whisper-head-integrated/trace-banked.log` has SHA-256
`ee8b7a0178027db6728f4890ff74c9722d4c5bd24bff23604ff1b7f3685ddaab`.

Add `--head` to the wide persistent build and replay commands.
Use `--body-control build/whisper-wide/decoder` with `--floor`
to collect the eight-column body-only controls in the same run.

Direct FP32 projection preparation reuses the integer activation table
and computes the Q4_K affine sum from the same quantized activation as
the dot product. It avoids rounding the input to BF16 before integer
preparation. At 32 positions the worst chained layer-output relative L2
fell from `9.77e-3` to `1.61e-3`, below the `3e-3` gate. The raw
argmax matched the packed-cache FP64 reference at all 32 positions.
The paired combined step took 5.21 ms against its 4.01 ms DMA control.
Report `build/whisper-head-integrated/fp32/proof-32.json`, SHA-256
`7454eeb1b016f6dc90a9074b3e5edb37469bf8493f5c1cd138c48674db92ae1d`.

With original BF16 cross K/V in a separate FP64 reference, the maximum
head-logit error on those same 32 positions was `1.08e-2`. All 32
raw argmaxes still agreed. This places an independent bound on the
cache approximation for the sampled input. Replay with
`--fp32-projection --bf16-cross-reference` after building with
`--fp32-projection`. The report
`build/whisper-head-integrated/fp32/proof-32-bf16.json` has SHA-256
`2473064bfa257dd1fd0f7e2f863683cd2f29a24d0206d868186d83182fc4a9ed`.

Across 448 positions, the FP32 projection route passed the chained
layer-output gate at `1.79e-3` maximum relative L2 and wrote all
1,792 self-cache rows correctly. All raw vocabulary winners matched
both the device-conditioned reference and the chained FP64 reference
with the packed cache. The latter had maximum logit relative L2
`4.15e-3`. The original BF16-cache reference differed at positions
307 and 325, with maximum logit relative L2 `1.53e-2`.
This comparison measures the packed cache on one captured window.
Application and multilingual transcription checks remain open.

In 16 paired warmed trials on shared Strix Halo, the FP32 combined
step took 5.07 ms at position 32 and 5.77 ms at position 448.
Its matched DMA floors took 3.66 ms and 4.10 ms. The median paired
compute-to-DMA ratios were 1.40× and 1.42×. All 14 instruction streams
matched their BF16-projection counterparts byte-for-byte.
Report `build/whisper-head-integrated/fp32/proof-448.json`, SHA-256
`72d900247d8692183cc3d7c835df04f9414d56be4a98424340ef54a982456e55`.

### Compact vocabulary shortlists

These experimental tails keep the four-layer FP32 projection replay
and final normalization in the same dispatch. They replace the native
Q6_K vocabulary read with BF16 affine scale and offset plus Q4 or Q2
codes, grouped over 32 or 256 input channels. For each candidate, 16 paired
warmed runs on shared Strix Halo timed the combined dispatch and its
byte-identical DMA instruction control at position 32. Each run also
timed the native Q6_K image and its matching DMA-only control.

| Vocabulary stream | Bytes | Combined step | Matched DMA | Paired native step | Paired native DMA |
|---|---:|---:|---:|---:|---:|
| Affine Q4 | 41,574,400 | 4.10 ms | 2.76 ms | 4.93 ms | 2.96 ms |
| Affine Q2, 32 channels per scale | 24,944,640 | 4.18 ms | 3.22 ms | 5.13 ms | 3.95 ms |
| Affine Q2, 256 channels per scale | 17,669,120 | 4.37 ms | 3.47 ms | 5.61 ms | 4.68 ms |
| Affine Q2, 256 channels per scale, wider integer Q4_K projections | 17,669,120 | 3.71 ms | 3.14 ms | 5.30 ms | 3.65 ms |

Each row has its own measurement window. The 32-channel Q2 candidate
took 1.29× its matching DMA control. The full host decoder step
including vocabulary scoring took 3.89 ms. Both 32-channel candidates
emitted all 51,866 scores. Each recovered the native raw winner within its top
eight at all 32 positions, and its first choice differed three times.
Against FP64 scores using its own packed weights and the observed device
hidden states, the worst relative L2 was below `5.9e-5` for both builds.
The decoder body still cleared its `3e-3` reference gate.

In a separate offline run using 448 captured head inputs, the Q4,
Q3 and Q2 shortlist needed ranks 4, 6 and 15, respectively, to include
all native raw winners. Static text suppression yielded the same
worst ranks. The 2-bit first choice matched 299/448. A weight-only
rank-512 PCA model with quantized coefficients retrieved only 276 of
448 native winners within its top 128. Refitting a rank-256 INT8
basis on the first 256 hidden states recovered 185/192 native winners
in its top 128 on held-out later positions from the same capture.

With a least-squares fit over 256 channels, the two-bit stream recovered
448/448 native raw winners in the offline top 16. The 256-channel NPU
replay recovered all 32 raw winners in its top eight. Its raw top
token differed twice. Accumulating Q4_K projection dot products with aligned
32-bit partials and a 64-bit accumulator reduced the position-32 combined
step from 4.05 ms to 3.71 ms in the same paired run, 1.14× its matching
DMA control. The native checkpoint projection bytes and instructions
were identical in both projection builds. The decoder body still cleared
its FP64 gate.

The full 448-position replay of that route passed all 1,792 cache-row
checks and peaked at `2.08e-3` relative L2 against the chained FP64
reference. The device head's relative L2 against its own packed-weight
oracle peaked at `1.43e-4`. Its raw top choice differed from native
Q6_K on 62 positions. All native winners ranked within the first nine
for both the packed-cache and original BF16-cache references.

| Position | Q2 step | Matched DMA | Paired native Q6_K step | Paired native DMA |
|---|---:|---:|---:|---:|
| 32 | 3.61 ms | 3.03 ms | 5.13 ms | 3.70 ms |
| 448 | 4.34 ms | 3.13 ms | 5.69 ms | 4.23 ms |

Median paired compute-to-DMA ratios were 1.22× and 1.36×. The timing
ends after dense approximate scoring. The replay still supplies forced token
embeddings from the host.

An optional `--head-topk` build also ranks the approximate scores on the
device. It returns the best 32 score and token pairs from each column.
All eight column lists matched the exact ordering of the emitted scores
in a 32-position run. The combined dispatch with selection took 3.89 ms
against its 3.11 ms DMA control and the 5.26 ms native control in that
run. This probe also returns dense scores so the harness can verify
the lists. It applies no generation masks.

A separate one-column transport probe used a controller program on
the NPU to compute an address for an eight-row Q6_K block, write the
DMA control words to a shared buffer and feed them back into the shim
control port. All 17 requests recovered the expected checksums. The
8,448-byte block includes alignment padding. The median warmed
standalone dispatch took 0.118 ms. Four blocks in one command took
0.185 ms and all 68 checksums agreed. The host supplies the test block
indices at submission and performs no retasking between selection
and transfer.

The native scoring prototype fetched four 32-row weight blocks and
scored them on the same core. Its peak relative L2 against the native
GGUF FP64 scores was `3.27e-5` and all 17 tested winners agreed. Chaining
shim DMA descriptors reduced the warm median from 0.203 to 0.155 ms.
Passing the actual column-zero shortlist and final decoder workspace
directly to native scoring preserved all four requested block IDs at
all 32 positions and peaked at `4.49e-5` score relative L2.
The two-dispatch route took 7.32 ms per step including hardware context
changes. Timestamp probability mass, sampling and transcription quality
still need separate qualification.

Accumulating the projection offset term with two additional fractional
bits passed the 448-position replay. The first integer-offset probe
failed the `3e-3` layer gate at `5.27e-3`. The higher-precision route
peaked at `2.88e-3` and preserved all 1,792 cache rows. With device-side
top-32 selection and dense score readback, the combined candidate took
3.92 and 4.53 ms at positions 32 and 448 in a separate shared-machine
run. Its DMA controls took 3.31 and 3.86 ms. The warmed median paired
ratios were 1.24× and 1.19×. This run ends before native refinement.

Tiling the self-attention cache for BF16 matrix multiplication leaves
its values and DMA byte count intact. The core writes the current
key and value in their packed lanes. It performs QK and PV using split
BF16 FP32 operands and keeps the online softmax in FP32. The full replay
recovered all 1,792 self-cache rows exactly, with a chained FP64 error
at most `2.84e-3`. All native winners remained in the approximate top
16, and the device top-32 records agreed with the raw emitted scores.

| Position | Matrix self-attention and Q2 shortlist | Matched DMA | Paired native Q6_K control | Paired native DMA |
|---|---:|---:|---:|---:|
| 32 | 3.60 ms | 3.11 ms | 5.19 ms | 3.97 ms |
| 448 | 4.13 ms | 3.29 ms | 5.51 ms | 4.14 ms |

The median paired compute-to-DMA ratios were 1.17× and 1.26×.
The position-448 route still trails the 3.89 ms CPU reference.
Use `--self-mmac` on both build and replay to select the tiled cache.
Use `--head-topk-only` on the build to omit dense readback.

Native refinement then ran in the same hardware context as the decoder.
The shim control route must preserve the packet header. With that flag
off, generated addresses arrived in the bounce buffer and the descriptor
retained its initial address. Explicit relocations use the physical
shim column. The input DMA descriptors chain parameters, the final
hidden packet and the shortlist. Earlier per-input completion waits
left the joined replay stalled at position 256 after the decoder had
written its output. The chained version replayed all 448 positions.

The full-vocabulary replay omitted the dense debug score readback and
emitted only 4,096 bytes of shortlist records. It selects four distinct
native blocks in each of eight columns, computes native scores, and
selects the raw token on the NPU in the same dispatch. The short replay
median was 3.47 ms. In 16 paired warmed trials at each position, the
complete candidate took 3.96 ms at position 32 and 4.42 ms at position
448. Its compact shortlist alone took 3.44 and 4.12 ms in the same
static image. The native score error on the fetched rows peaked at
`9.45e-5`. The selector recovered 440/448 raw native winners. All 448
were in the device's full shortlist. A separate 8-row native tile
prototype scored four 8,640-byte blocks in 0.155 ms per warmed
standalone dispatch, with maximum relative L2 `3.31e-5`.

The global shortlist replaces the four-block cap on each column with
the highest-scoring 16 distinct weight blocks across all eight columns.
It distributes two blocks to each native scoring core, moving 537,600 B
of native weights per step. The NPU selects the final raw token. The
full replay matched all 448 raw native winners conditioned on the
device hidden states. Native score relative L2 on the fetched rows
peaked at `6.72e-5`. The verified DMA slice requires controller bounce
lengths to agree on both sides. The first global result emitted the
expected descriptor addresses, while the source sent 16 controller
words and the shim drained eight. Matching both lengths fixed the
native score records.

On the full replay's paired warmed sample, the global route took
4.10 ms at position 32 and 4.48 ms at 448. Its shortlist-only control
took 3.43 and 3.91 ms in the same static image. A separate 32-position
check gave 3.45 ms at position 32. These are forced decoder replays on
the shared Strix Halo. The CPU reference is 3.89 ms. Generation masks
and timestamp probability mass remain application qualification work.

The compact shortlist-only build also passed a separate 16-trial paired
DMA check. At positions 32 and 448, it took 3.57 and 4.25 ms with matched
controls at 2.80 and 3.37 ms. Median paired ratios were 1.24× and 1.25×.
These controls exclude the global merge, native rescore and raw selection.

A single-pass global merge keeps the 16 best distinct blocks while
reading the eight column records. It keeps the original ordering by
descending score and ascending token ID for ties. A second experiment
also started native parameter and activation DMA while the compact head
worked. It kept native weights and the final selection in the same
dispatch. This combined schedule recovered all 448 native FP64 winners
conditioned on the device hidden states. All 1,792 recurrent cache rows
matched, and the maximum native score error was `6.72e-5` relative L2.

| Schedule | Position 32 | Position 448 |
|---|---:|---:|
| Original serial native refinement | 4.34 ms | 4.64 ms |
| Single-pass merge on the original DMA schedule | 3.95 ms | 4.40 ms |
| Single-pass merge with early native input DMA | 3.98 ms | 4.68 ms |
| Compact shortlist only | 3.62 ms | 4.04 ms |

These are medians from 16 paired, warmed trials per route on the shared
Strix Halo. The single-pass merge saved 0.19 and 0.18 ms by median paired
difference at positions 32 and 448. Moving the activation DMA earlier
did not improve on that merge alone in this run. A separate early-input
32-position run measured 3.81 ms against 4.00 ms for the original
schedule. The 3.89 ms CPU reference comes from the 413-step Phlegm
recording. Full-context NPU performance still trails it. The reports are
`build/whisper-vocab-study/proof-overlap-448.json` (SHA-256
`9de4588d7b5082258797517dcaa032fd693082eddeaf3a95ba737304ec4e3db1`)
and `proof-overlap-32.json` (SHA-256
`53c3c82b63dcca306fa6a2d77424f4b129edaf87307b5c4ec1daa35228fb9b51`).

A separate control compiled out decoder, compact head, and native score
arithmetic while retaining the complete instruction stream. It still
fetched 16 distinct native blocks using the normal address-transport and
weight DMA. It moved the same number of bytes, using fixed representative
native block addresses. The warmed complete decoder took 3.89 ms at
position 32 and 4.34 ms at 448. Its matching DMA-only medians were
2.86 and 3.12 ms. The median paired compute-to-DMA ratios were 1.37× and
1.39×. This floor includes the overhead of the current DMA schedule.
The report `build/whisper-vocab-study/proof-overlap-full-floor.json`
has SHA-256
`246b6cb3d24dec6915a9a45dd499f1695748adb093275cf3ab7e0044550834f7`.

Routing projection weight packets through a 16-entry memory-tile FIFO
per column kept the same instruction stream and completed the diagnostic.
In its separate paired run, the ring took 4.15 and 5.16 ms at
positions 32 and 448. Direct DMA in that run took 3.71 and 4.77 ms.
Starting the next projection weight fill ahead of the preceding phase's
output wait stalled the first decoder step. It also stalled when early
fills were limited to projection-to-projection boundaries. Keep direct
DMA for the current schedule. The ring timing report
`build/whisper-vocab-study/proof-ring-paired.json` has SHA-256
`c410fb236644c079ef4a0bb157bfab81e9986a0226a270a85b5b74c8fb9b24d6`.

A stage comparison froze all captured projection and attention inputs
and redirected each result into a shadow workspace. The all-math
control reproduced the captured final hidden vector bit for bit.
All variants used byte-identical instructions and selected the same
raw native token. The median paired savings at positions 32 and 448
were 0.19 and 0.12 ms when projection arithmetic was removed, and
0.30 and 0.65 ms when attention arithmetic was removed. The test
retained the packed K/V transfers, vocabulary work and DMA barriers.
These timings identify attention as the larger compute cost at long
prefixes on this schedule. Report
`build/whisper-vocab-study/proof-frozen-decoder.json` SHA-256
`7f7d687811161ed3dc9299893c599e646491e08bb93b2fc22c663f41683d486e`.

The revised self-attention dot product places the high and low BF16
terms on separate rows of the same matrix instruction and sums the
two FP32 results. Self- and cross-attention skip the scalar exponential
and vector rescale when the running maximum stays the same. On 16
paired, warmed samples per route, this gave 3.59 ms at position 32
and 4.33 ms at position 448, against 3.72 and 4.66 ms with the original
attention and the same one-pass vocabulary merge. The median paired
savings were 0.11 and 0.37 ms. The median across the full sequential
replay was 3.90 ms excluding the first dispatch.

The revised attention matched all 448 earlier raw token decisions and
all 448 native FP64 winners conditioned on the device states. The
1,792 self-cache rows matched their own projections. Maximum relative
L2 was `1.48e-5` for self-attention and `1.77e-4` for cross-attention
against the same cache and query, and `2.58e-3` for the chained layer
outputs. The position-448 dispatch still exceeded the 3.89 ms Phlegm
CPU reference. The replay report is
`build/whisper-vocab-study/proof-attention-pair-448.json` with SHA-256
`f58a14d1b1d786c68c49cd59d52ae1c1627bbc90a9aa36d6edc8f664570487b1`.

A degree-four attention exponential with direct exponent scaling also
matched all 448 raw native winners. It did not improve full-context
latency over the revised attention using the existing exponential.
Their position-448 medians in that paired run were 4.81 and 4.51 ms,
and the paired median difference was 0.15 ms in favor of the existing
exponential. The decoder design retains the existing exponential.
Report `build/whisper-vocab-study/proof-attention-exp-448.json` SHA-256
`d4f81181875998369632f942625d1787bb3b0ec5b3b800007441bbd457001c41`.

The revised native schedule launches the weight DMA in all eight
columns before waiting for their result tokens. The older schedule
launched one column and waited for its result before starting the
next. The new schedule retains the same static image, arithmetic
and 16 globally selected blocks. Its workspace, decisions, and 1,792
recurrent cache rows were unchanged across all 448 positions. Native
score error still peaked at `7.12e-5` relative L2.

| Position | Concurrent native fetches | Serial native fetches | Median paired saving |
|---|---:|---:|---:|
| 32 | 3.80 ms | 3.80 ms | 0.12 ms |
| 448 | 3.66 ms | 3.89 ms | 0.14 ms |

A second paired run timed all arithmetic against a byte-identical
instruction stream with placeholder compute and the same transfers,
including native refinement. It measured 3.33 ms at position 32 and
3.76 ms at 448 against DMA-only medians of 2.85 and 3.13 ms. The
median paired compute-to-DMA ratios were 1.19× and 1.18×. Both warmed
full-context replay medians beat the 3.89 ms CPU reference from the
Phlegm recording. The combined replay still needs device-generated
embeddings and masked token selection before the end-to-end Phlegm
benchmark. These shared Strix Halo measurements are in
`build/whisper-vocab-study/proof-parallel-refinement-448.json`
(SHA-256 `eb3730941246ca32637642df5ba53d016fbaacd01ece767545bbb0455ac2ab41`)
and `proof-parallel-floor.json`
(SHA-256 `2ceaf694d1b5990afb48fc13cfa660dc883b4ff0bcf2a2595016d9226a47decb`).

Eight blocks halved native weight traffic to 268,800 B and recovered
448/448 winners on the first capture. A different encoder recording
exposed two misses, at zero-based decoder positions 28 and 251.
Its paired position-448 medians were 4.12 ms with eight blocks and
4.15 ms with 16. These timings show run-to-run variation on the shared
machine. Retain 16 blocks for further qualification. The capture
reports are `proof-eight-parallel-448.json` (SHA-256
`6d0fd4c1418cc2a4d10ba5e920cdb66b4856bc567d7633b1fb0b2a19b60a6355`)
and `proof-eight-alternate-448.json` (SHA-256
`641b2ac1ea08d3b1a4846e65913bb21eec9e050eb199f9d6fcfb7cdf8c6de7cf`).

A follow-up replay of the second recording with 16 blocks measured
3.64 ms at position 448 versus 3.82 ms for serial fetches in the same
static image. It recovered one of the two omissions and matched
447/448 native winners. The remaining winner at zero-based position 28
was in the device's top-32-per-column records. Its block fell outside
the global refinement budget. This is an open accuracy gate for the
compact route. Report `proof-parallel-alternate-448.json` SHA-256
`10de9ddeb16404857d2dbe40f781d8f6310a55641aec67cc28184debe3eb101f`.

The missed block ranked 20th under the compact head. Parallel scoring
of 24 globally selected native blocks recovered all 448 native
winners on that recording and preserved all 1,792 recurrent rows.
At position 448 it measured 3.80 ms in the direct comparison with the
16-block schedule, which took 3.61 ms in that run. A second paired
sample measured 3.71 ms for the 24-block decoder and 3.16 ms for its
byte-identical DMA-only control. The median paired ratio was 1.18×.
The 24-block route fetched 806,400 B of native weights per step.
Reports `proof-native-rank-29.json` (SHA-256
`dcf9fe1e422fc396b99167f41f65b41f74b4633f24e143af820ddb75f2ce65e0`),
`proof-24-alternate-448.json` (SHA-256
`ce65396853617e197092617a5a420f85fc806382779dafb4dd03c8c7cc901d9d`),
and `proof-24-floor.json` (SHA-256
`745bfe6d16ff9f36cb92e6a4bd15e61f626315dab8e49746e4e31f0f434d2cbf`).

The 24-block route also matched all 448 native winners on the
original capture and preserved its recurrent cache. That shared
run measured 4.20 ms at position 448 with 24 blocks and 4.15 ms
with 16. The median over the sequential 448-position replay was
3.73 ms excluding setup. The larger shortlist is the current
accuracy candidate. The full-context latency advantage varies
across runs. Report `proof-24-original-448.json` SHA-256
`9e4dd4480d5ffb09e998f55e2a4c3e7bdc31d0a7025d7c3efcc78c19d51ff3d6`.

A standalone NPU route extracted a token row from the same native
Q6_K slab layout and added its decoder position vector. It reproduced
all 1,280 activation values bit for bit at 448 tested positions,
including vocabulary boundaries and timestamp tokens. The output
needed 64-byte alignment for its vector stores. The warm median was
0.102 ms per standalone dispatch. This route supplied the packed slab,
row index and position vector as inputs. Connecting it to native
selection and the next decoder step remains open. Report
`build/whisper-vocab-study/proof-embedding.json` SHA-256
`cdc0389ce9ef2177e4386e6b5e5036b162647b5e2f3d3578f98d8b8cfa5cc631`.

The fused decoder now reuses the native head's packed Q6_K weights
to build the next input in the same dispatch. The final winner
packet records the winning token and two DMA addresses for its
weight slab and the next FP32 position row. The device adds that
row to the BF16-rounded token embedding and scatters the new
position and block count to all four self-cache headers. The
tests seeded one input and one position. The host then chose each
block-count instruction stream and read back results for comparison.

Across two full 448-position autoregressive replays, the resident
input, token decisions, non-input workspace, and recurrent cache
matched the path with host-prepared inputs bit for bit. An independent
FP64 full-vocabulary check confirmed every raw token on both captures.
The matched transfer test measured 4.22 vs 3.69 ms at position 448 on
the original capture and 3.90 vs 3.21 ms on the MLK capture. Median
paired ratios were 1.11× and 1.24×. In the recurrence timing samples,
the full-context medians were 4.37 and 3.68 ms. The CPU service
reference remains 3.89 ms. The experiments used shared Strix Halo
reservations. Timestamp masks and application generation remain
separate qualification work.

The reports below are under `build/whisper-vocab-study/`.

- `proof-resident-position-448.json` SHA-256 `ae5c2e10165ccddb86cf1365f4e459735a3f8ab9ae3a2baaeb30d55772f81d0f`
- `proof-resident-position-alternate-448.json` SHA-256 `a7d03f116e985353782acb671d8c00257d348baf6027bc7005f3922b1c02e13c`
- `proof-resident-position-floor.json` SHA-256 `9cd8e23c85eb7a3c468f37e72fc3f6f2dbe8d6a15bde42c8b4054db8b28089b4`
- `proof-resident-position-alternate-floor.json` SHA-256 `a437fec1a4efd8e2ce1f97aa29733adeabd8508465493669bd6d536d98c87a50`

The standalone greedy timestamp reducer took the 1,501 native
timestamp logits, the best eligible ordinary and special token
scores, recent token history and a suppression mask. It applied
BF16 score rounding, timestamp pairing, monotonicity, the initial
timestamp cap and the timestamp mass rule. An independent FP64
CPU comparison found no differing decisions in 1,050 cases,
including 113 sets of native logits and synthetic probability
boundary cases. The maximum relative timestamp mass error was
`1.88e-5`. The standalone warmed median was 0.085 ms. Report
`proof-timestamp-policy.json` SHA-256
`b4a16350a9425251bc087796943718f185176b5b3bd40e932b8e996e322ba81b`.

A combined score-and-policy probe computed the native Q6_K weight
products for all 1,501 timestamp tokens and passed the scores to
the greedy reducer in one dispatch. It matched the FP64 decision
in all 565 cases over 113 activation vectors. Maximum relative L2
error for timestamp scores was `9.93e-5`. The standalone median was
0.186 ms. Report `proof-timestamp-combined.json` SHA-256
`51976f6f4b6b57587cba725346200a68c5277e3829bf79a0508cf06a56352885`.

The resident decoder scored those rows after the compact vocabulary
scan on the same head cores. It reused the activation buffer for the
native weight slabs after the head had prepared its quantized
vectors. Two full 448-position replays matched the earlier raw
generation route and scored every timestamp row. Peak conditioned
timestamp relative L2 was `1.19e-4` and `1.98e-4`. Position-448
medians were 3.84 and 3.74 ms. Median paired overhead was 0.016 and
0.033 ms relative to the resident decoder without timestamp scoring.
Reports `proof-decoder-timestamps-448.json` (SHA-256
`e727dc2bb1c2a7c2183f6d6aaba46853733a6b1e8764490e49279277856229e7`)
and `proof-decoder-timestamps-alternate-448.json` (SHA-256
`fa1a40cb4a84c830cb3b90ca22327e84e18207d51f3449a4d4c0754b630e08a4`).

### Resident greedy timestamped decoding

The greedy image also scores the control-token range natively.
The compact shortlist selects ordinary text candidates after
suppression. The exact timestamp and control scores join the
refined ordinary scores for BF16 rounding, timestamp masking,
probability-mass comparison, and token selection. A static policy
for the tested GGUF uses the same suppression set and initial
timestamp cap as the worker. The device produces the forced English
and transcribe prompt tokens and then advances history, positions
and embeddings. The host seeds SOT and chooses instruction streams
for the active cache extent. Moving the initial shortlist merge
to column 1 brought the combined decision core within program
memory.

The optimized greedy reducer uses vector block maxima for ordinary
and control candidates. It skips the timestamp mass pass when the
timestamp peak or the maximum possible mass already resolves the
choice. It produced the same token IDs as the original greedy
image. Both encoder captures reached EOT in 100 and 28 decoder
steps, including the two forced prompt decisions. All generated
tokens matched an independent FP64 calculation using the full
native vocabulary and the same generation masks. Each subsequent
embedding and all device history and position records were exact.
Median warm decoder times were 3.63 and 3.52 ms. A separate
448-position replay continued past EOT to check static context
bounds and also produced exact token decisions and state. Its
median was 3.80 ms excluding the first dispatch. These are decoder
runs on captured encoder K/V with the language preset to English.
The worker integration and paired Phlegm measurements are described below.

- `proof-decoder-greedy-fast-original.json` SHA-256 `88568e1b2e1eea29df7a8c21352590fa0fcce030b5dbf11cde03b4b3359f8b91`
- `proof-decoder-greedy-fast-alternate.json` SHA-256 `8482bb229d8a8c3e88edf293df8594bf8163ad33be6959b12ff8d902b75c8152`
- `proof-decoder-greedy-fast-context.json` SHA-256 `ebb14de45fb95fd6bdaf66f7e69ddf83cd8636ff9735ada28ebaf8cb01713cf2`

At position 448 in a direct paired run, the optimized greedy image
took 4.20 ms against 4.47 ms for the first greedy implementation.
The median paired saving was 0.33 ms. In two separate byte-identical
transfer controls, the optimized image took 3.86 and 3.88 ms at
position 448. Their DMA-only medians were 3.09 and 3.28 ms, with
paired compute-to-DMA ratios of 1.26× and 1.18×. The external
Phlegm CPU reference is 3.89 ms. Full-context medians on the shared
machine still range above and below that reference. These controls
match the current instruction-stream transfers and include dispatch
and data movement.

- `proof-decoder-greedy-fast-paired.json` SHA-256 `c01309b40f2aa7e1c8aa4f079097870a8666e7b7112dae1876f569dbd46874d4`
- `proof-decoder-greedy-fast-floor.json` SHA-256 `4d0b6928d31d4bdc621fff4dd4504cc145e89dc17d58f895612945d61fcd8fca`
- `proof-decoder-greedy-fast-alternate-floor.json` SHA-256 `bbed358eb2e5c0942804bcd403236891b7003de9ce299412d51437d0bbeabfe0`



#### Resident decoder through Phlegm

The experimental Linux worker loads the eight-buffer decoder image and the
14 cache-extent instruction streams once when `OW_RESIDENT_GREEDY_DIR`
points to the bundle. `open_kernels/designs/whisper_decoder_layer/export_greedy_bundle.py`
repackages the same source GGUF and binds the bundle to that file. The worker
supports greedy transcription with segment timestamps through this route.
Automatic language selection requires the auto-language bundle. Prompted
transcription, word alignment and temperature requests use the standard
worker route.

The worker dispatches one decoder step at a time. Embeddings after SOT,
projections, residual and activation operations, attention, the vocabulary
head, timestamp decisions and history stay on the device. At each window the
host still rounds and transposes the encoder's K/V into the per-frame Q8
cache, uploads the prompt and SOT, and receives token IDs for the output
and the next-window decision. Log-mel extraction and encoder elementwise
operations also remain on the host.

A development `phlegm bench transcribe` run used the same Q4_K_M GGUF,
eight host threads and the mapped single-context encoder for both routes.
It ran CPU, NPU, NPU, CPU, with one warmup and three timed requests per
trial. The results average the two trial medians. Every generated token
and segment timestamp matched across repeat requests and routes.

| Recording | Steps | CPU inference | Resident inference | CPU decoder | Resident decoder |
|---|---:|---:|---:|---:|---:|
| 13 s English | 28 | 1.270 s | 1.189 s | 6.28 ms/step | 3.88 ms/step |
| 30 s English | 97 | 1.703 s | 1.448 s | 6.26 ms/step | 3.66 ms/step |
| 123.35 s English | 413 | 8.386 s | 7.036 s | 6.65 ms/step | 3.79 ms/step |
| Hindi | 47 | 1.387 s | 1.262 s | 6.23 ms/step | 3.88 ms/step |

The machine was a shared Ryzen AI MAX+ 395 (Strix Halo) with Linux
`7.2.15-1-omarchy` and the XRT 2.27.0 userspace library. The host decoder
timed slower in this window than the earlier 3.89 ms reference.
At 123.35 s the resident route spent a median 5.32 s in the encoder,
including 0.47 s of host GELU, 0.15 s of host normalization, and 0.16 s
of residual and bias work. Host log-mel extraction took 73 ms, and
cross-K/V packing and decoder-window setup took 62 ms. Token readback
took 0.35 ms across 413 decoder steps. The two output buffers were
explicitly initialized in the later trials. Report
`build/whisper-resident-evidence/abba/summary.json` SHA-256
`aa44e477db8d081e772984da567ab4fdb945f5ab59dfe5cb3d311f8247bc5838`.


The initial winner-buffer reader intermittently repeated or skipped valid
token IDs with the system XRT 2.21.75 runtime. Eight-byte, cache-line and
whole-buffer reads all reproduced the discrepancy. The worker now reads
the token from the decoder's committed history and checks its position
and generated-token count. It fences the synchronized read and retries
up to three times before reporting a decode error. The first two steps
produce forced prompt tokens and need no host readback. The
position-checked readback reproduced the reference tokens on nine
requests each with the XRT 2.21.75 and 2.27.0 runtimes. Reports
`xrt221-history-fence.json` and `xrt227-history-fence.json` have SHA-256
`72ecc74f5b0581d5cb85fe59b18ecae6d703d55077f7af1974b2ab991e0f4e97`
and `224c95e7e5df2fb2c82523aab65b55e37317f05f22ad45fc9c07a10e1ba8c35b`,
respectively.


With the pinned worker and system XRT 2.21.75, the same 123.35-second
recording took 6.983 s with resident decoding and 8.193 s with host
decoding. The decoder took 3.78 ms and 6.52 ms per step, respectively.
Every token and segment timestamp matched across all 413 steps of each
trial. No timed requests needed a readback retry. The worker also
repeated the 13-second clip unchanged on the two-context encoder and
handled explicit-language greedy, auto language and word alignment
requests in the same process. Auto language and word alignment used the
standard route in that check.

- `final-system-xrt/summary.json` SHA-256 `8f43bdd1095927a6be75667bafbe4f02a05706b28295b5e645f7ef1b84310c21`
- `final-system-xrt-dual.json` SHA-256 `adcafc7f295b54cf8578fda5e6abe6ebe3c56bba0da2a0ef36a5da525444bd36`
- `final-system-xrt-routes.json` SHA-256 `69d9b80ca972140cf49e39174c0b2ae640307f4a31f76bd00ef8218ce2285e59`


The auto-language image reuses the native control-token scores at SOT and
chooses over all 100 language IDs on the device. Reusing the block
reducer and zeroing the winner packet with one vector store brought the
decision core to 16,096 B of program text. Both earlier attempts exceeded
the 16 KiB limit. All 14 instruction streams regenerated byte-identically
to the explicit-language image. The worker reads back the language ID
once and uses it for subsequent windows. The bundle exporter requires
the auto-language image stamp and validates the language-token range.

The English and Hindi encoder captures selected English
(50259) and Hindi (50276), matching independent FP64 vocabulary scores
rounded to BF16. The complete 100- and 47-step runs had exact greedy
decisions, history and next embeddings. An extended English replay
matched those same references at all 448 positions. Median warm steps
were 3.55, 3.59 and 3.85 ms, respectively.

- `proof-decoder-greedy-auto-english.json` SHA-256 `f5343325381d5542a336744b245b4adafc72d55539093b7a8f17792a9971f649`
- `proof-decoder-greedy-auto-hindi.json` SHA-256 `5b16ce788a1b6119714001e706d7f1b8ef05e6323cb6bed69be0409b2b607f1c`
- `proof-decoder-greedy-auto-context.json` SHA-256 `c8e4b0e80cc901761c8ea0e431c166f2172353d8c1990b79911a8e869486de41`


On system XRT, Phlegm returned identical tokens and segment timestamps for
automatic and explicit language on the English and Hindi clips, including
the standard CPU route. The 123.35-second automatic-language request
repeated all 413 earlier decoder steps with no readback retries. Its median
was 7.213 s end to end and 3.89 ms per decoder step. The classic bundle kept
its automatic-language CPU route, and both bundles used the standard route
for aligned words. Report `build/whisper-resident-evidence/auto-worker/summary.json`
SHA-256 `34a39d7171ceeb12b90e2c5d1804b670d5a0523da68a0e5ddf9e525f03e60306`.


The auto-language image paired with the same byte-identical DMA
schedule measured 4.26 ms versus 3.69 ms at position 32, and 4.61 ms
versus 3.96 ms at position 448. The median paired compute-to-DMA
ratios were 1.20× and 1.23×, respectively. Both routes were slower
than in the earlier windows on this shared machine. Report
`proof-decoder-greedy-auto-floor.json` SHA-256
`b06b382498a56631ef976ffa59fcb1818cfa4d1ad70a7dbb61eb29958d490726`.

Build and replay with `--head --head-quant q4` or `--head-quant q2`
and `--fp32-projection --native-q4k --q8-cross-cache --q8-cross-mmac --wide`.
Use `--head-quant q2-256` for the longer affine groups and
`--q4k-acc64` on its build for the wider projection partials. Add
`--q4k-integer-min` to accumulate the offset term in integers as well. Use
`--floor --q6-head-control build/whisper-head-integrated/fp32` in
the replay to collect paired native controls.

Reports under `build/whisper-vocab-study/`:
- `proof-32.json` SHA-256 `a99801bd9d1afc7a386f85302679b0975568c656eb0026dad1d1388167469959`
- `proof-q2-32.json` SHA-256 `e4b73ed4b523c8d824d14838b4e32728c660af0bff14c3116c75cb17e2bd1ed6`
- `low-bits.json` SHA-256 `ded41216ec9b420363b77cdae740a992e03f46be2666749753f649d9f94e67a4`
- `offline.json` SHA-256 `6ba546e3179806ff7fa00bf142ea61da0a6a4237196bd61779054c4a98f4abdd`
- `group-bits.json` SHA-256 `8c24b71fc3a265240630aa38f48053c3a8e78850a5a381d5240023048fcc7919`
- `activation-pca.json` SHA-256 `91e0e250d86d095cc4006b7c9259423c5b386004b154e5ae06583cd9edbda5b4`
- `proof-q2-256-32.json` SHA-256 `7d284bdafe22d4d934253371472b12f54e037d51fdeca981ec8c0206a068e416`
- `proof-acc64-32.json` SHA-256 `5aa25bf6caaa2ea4db121a89df9fd7a599bda7880a9fef9889e33a99bed92b74`
- `proof-acc64-448.json` SHA-256 `7854ab9cb3b458dfc6265e09c137f672cb05318a95a58c884bd1139ac2ffe4d6`
- `proof-topk-32.json` SHA-256 `42e094ab5a3169ec6fbea3f7b986a4d5e13cca7a794f26e89aac88ab5ea930e2`
- `sparse-fetch.json` SHA-256 `da8e4bf116175aab0f3dbf77d144bc850595c5cec2d92174114f235cc6f585dd`
- `sparse-batch.json` SHA-256 `462282a3087b57f0d6e1dc197ad1cb010f047b5c398ce46626baa84b8174e925`
- `sparse-score.json` SHA-256 `b99f5add5a9b284c31db790476f4b43f0ae45521dac1bbb19cc0e1f8fafc332a`
- `sparse-chain.json` SHA-256 `a82be2e4a66e0201c77d3aff1cb16e420e9c562f83f17e927c042c99a2d0011d`
- `proof-joint-head-32.json` SHA-256 `a0e941ffb0ec28a0ce61cb1d2ff8ab395bb7e0218d36d633f6a51f2ad5f9eed8`
- `proof-int-min-32.json` SHA-256 `ee474184df5d1d084de7d41a86ee3d6e1029d42dd077008eaf40d3daec47459c`
- `proof-int-min-p2-32.json` SHA-256 `de559f0b765b1640be504717a164fbd4e8e526d21d2844659e69ca241b29bbf5`
- `proof-int-min-p2-448.json` SHA-256 `31d635cc0f67296758e9a8f3f544891495219b6cfdeb2fc59e452c2430a74490`
- `proof-self-mmac-32.json` SHA-256 `e5e5d91d3f4be7044a7d155553d9786dc3496a767701881ee718fc44b4510c98`
- `proof-self-mmac-448.json` SHA-256 `4f7e6114f0d122059ce9d57986e8a94ef6e870eda8d5c32386141f17cbb505d3`
- `proof-same-debug-32.json` SHA-256 `a2731a726b193b4481057669bfa3a9b5271aacb2e250fc4aa79ceb1ef55b872b`
- `proof-all-columns-32.json` SHA-256 `c888791dbf417c6e6fc24d5bb63c933f8ba09ae41c44e05e8f38f54da2bece58`
- `proof-input-chain-448.json` SHA-256 `d694c57a7c107c5f19e8b2ede4a99ceae3d7cfd0602e5c7e667e33e136548127`
- `proof-compact-greedy-32.json` SHA-256 `1a2a5ab65759375151f94043b6d394cb376a94809c45b48a4c8d852e7b228479`
- `proof-compact-greedy-448.json` SHA-256 `ef7f49ee795f12add2fb72da93834a4d77978ba080d83f300497e0cddc7f1f68`
- `sparse-score8.json` SHA-256 `8fedb397bcd57d77e57fc3b29b69f40c5f7f644965a257252ca8b44948476ca3`
- `proof-global-shortlist-32.json` SHA-256 `0d739877b47e89991eb9c8c937b531d40d253fa5de75c3d9b3b67390f7ba10e2`
- `proof-global-shortlist-448.json` SHA-256 `cb3c69f55a9fd9e58e9990b68153a2e096680d997b4a9d52fb9d8583d10488fb`
- `proof-topk-only-448.json` SHA-256 `712dc2b05b889820c0cce42cd46197953cb88bad679aca442967b14336cf6ab2`

### Resident greedy prompt conditioning

The prompt-enabled resident bundle includes the position-zero
`prev_sot` activation and seven forced instruction streams. Only
the first non-silent window uses the prompt. For an automatic
language request, the decoder scores unconditioned SOT before
starting the prompt at position zero. Prefix tokens advance the
ordinary self-attention cache and absolute decoder position.
Timestamp history starts empty after the separate SOT, language
and task preamble.

The forced stream keeps all four decoder blocks and the tied GGUF
embedding on the NPU. It drops the compact vocabulary scan and
native vocabulary passes across eight columns. The existing
column-zero DMA handshake consumes three dummy slabs whose scores
are unused. The worker patches the two tied-buffer offsets for the
supplied token and its position. The worker uploads control words
only, and the NPU fetches, dequantizes and adds the actual
embedding. The forced and ordinary streams share one XCLBIN and
one decoder context.

To export, run `resident_prefix.py RESIDENT_MLIR PREFIX_MLIR` from
`open_kernels/designs/whisper_decoder_layer`, then compile the
generated MLIR with the resident image's aiecc settings. Pass
`--prefix-image PREFIX_BUILD_DIR` to `export_greedy_bundle.py`.
The exporter verifies the XCLBIN identity and the common DMA tail
at every prompt extent. Existing bundles can still serve prompts
through the standard decoder.

In four paired 224-step hardware replays with varied token IDs,
the direct relocation route matched all 896 embeddings against
independent GGUF dequantization, BF16 rounding and position
addition. The final K/V capture also matched a clean ordinary
replay on every direct run. Warmed median forced-step time fell
from 4.03 to 3.24 ms. The runners verified all seven self-cache
extents. The ordinary dynamic-address control occasionally
produced a position vector alone. Shortening the vocabulary
schedule without changing the embedding address mechanism
also reproduced that dropout. In these tests the direct
relocations removed it from the forced path. The ordinary control
lost the embedding at positions 126, 128 and 213 in one of four
replays.

A separate timed replay used the same instruction words in the
kernel and a transfer-only image, with the same patched offsets.
The transfer image ran the same weights and cache schedule with
arithmetic replaced by stubs. Medians from 64 warmed runs per
route and position on the shared Strix Halo were:

| Decoder position | Forced step | Transfer-only | Ratio |
|---:|---:|---:|---:|
| 17 | 3.341 ms | 3.058 ms | 1.09× |
| 113 | 3.490 ms | 2.947 ms | 1.18× |
| 209 | 3.462 ms | 2.938 ms | 1.18× |

Phlegm's CLI and HTTP API accepted the packed route. An initial
run matched explicit and automatic language modes for ordinary
English and Hindi hints. It also accepted 223 prompt tokens and
rejected 224 and reserved tokens. In a subsequent run, explicit
English repeated two words that the automatic request omitted.
The first prompted benchmark also failed its token-ID repeatability
check when one greedy run stopped early. The worker still uses
device-generated DMA addresses for ordinary generation. The
position-only embeddings were observed directly in the raw replay.
The endpoint trace alone cannot identify the cause of its drift.
Separating shim control packet completions proved insufficient
to qualify a replacement. Its standalone replays matched both
controls, and its HTTP trial produced differing Hindi responses.
The direct bundle matched the full standard worker token trace
for the short English single-token hint, automatic language,
leading silence and the 32-token cache boundary. It used all
224 forced steps in the 223-token case and conditioned only
one of five windows. Its generated trace diverged on that stress
prompt and on Hindi with an English prompt token. Between those
requests, word alignment and legacy prompt fallback continued to
work. Word alignment and sampled or adaptive generation still
use the standard host decoder.

Evidence under `build/whisper-prompt`

- `prefix-raw.json` SHA-256 `6c3b2b9a2b00800d8336acee294dc11562c04d6c26b044299382b864f94ea926`
- `direct-bundle/resident.json` SHA-256 `10fef9ff08750746e6a2be33523a8c531ea4fc7a1056f8de3d81aff0ed07abf7`
- `integrated-test.log` SHA-256 `43370da49dcba3ccfa0362dbba24b75325fc28ede2cd9447143df51976a2c6ee`
- `split-raw.json` SHA-256 `e6109f43385084ce6fcbeac7a19852441df88cef85bbafcbfc17b31938c5e5b4`
- `prefix-floor.json` SHA-256 `e44c8a27e5d23c5b51faa36c531fbb37952bf205a8eaebe836ab8adba6d73d7f`
- `worker-report.json` SHA-256 `0dd1da5109305188f78ef97c0c42ecafcf0e8d9383f516cb8f29c7cbbae065a9`
- `integrated-direct-retry.log` SHA-256 `ede72fc0a40fb4a339144b43aebbca15688b37ac54594fd2550be065af4fce1b`
- `api-direct-retry.log` SHA-256 `6e7f88ce131693cbf21d337b14086f60bded6ab6e8e6c7be09d770d1432ffb33`

### Resident embedding integrity and recovery

The guarded resident image reports whether any of the selected Q6_K
row's five quantization factors was nonzero. The bundle exporter
verifies that property for every real token. All five factors were
nonzero in all 51,866 rows of this GGUF. The guard detects the empty
slab observed in the earlier replay. It cannot verify the identity
or contents of every nonempty slab.

If the guard detects an empty slab, the worker submits an
embedding-only stream in the same decoder context before issuing the
next step. The stream fetches the native tied weights and position
through direct DMA relocations. The NPU dequantizes the selected row
and adds the position. The worker preserves the already committed token,
layer cache and generation history. The same check covers the language
and task tokens and the forced prompt. An unrecoverable empty slab
returns a worker error.

Compile the resident decoder with the guarded `embedding.cc` and
stamp its `final.xclbin` SHA-256 as `embedding-check.sha256`.
Run `resident_prefix.py RESIDENT_MLIR REPAIR_MLIR --embedding-only`
and compile the output with the same aiecc settings. Add
`--repair-image REPAIR_BUILD_DIR` to the bundle export. The exporter
checks the stamp, same static image and both relocations. Legacy bundles
retain their original behavior and require no additional stream.

On Strix Halo, a 224-position replay caught and repaired six naturally
empty embedding fetches across four dynamic-address runs. Ten further
failures were forced with a direct relocation to a zero-padded slab.
Every corrected embedding matched independent Q6_K dequantization
with BF16 rounding, and the full cache matched the clean replay in
all six runs. The injected repair dispatch had a median of 0.255 ms.
In the independent 448-position real-distribution replay, the regular
image and an image that injected three fixed failures agreed at
all 446 generated positions. Both matched FP64 greedy decisions,
embedding inputs and every position and history header. The injected
image additionally recovered three natural faults in that run.

Phlegm's CLI transcription, HTTP prompt tests and development
benchmark passed with the guarded bundle. The English benchmark
used 12 prompt tokens and corrected two natural faults across its
four measured requests. The Hindi benchmark used 22 prompt tokens.
Their medians were 1.157 and 1.270 s. A separate build injected
empty slabs during generated-token steps. All four timed English
requests repaired two embeddings each. The four Hindi requests
repaired one to two embeddings each. Both traces matched the
regular image. Phlegm measured 0.18–0.24 ms per successful repair
across those timed requests. The unprompted 123.35-second
and 33.67-second fixtures repeated all tokens and timestamp IDs
across warmup and timed requests. The known repeated-audio omission
is still present. Sampling and adaptive decoding and word alignment
remain on the standard host route.

A CPU/NPU/NPU/CPU comparison used the same Q4_K_M GGUF, device
frontend and NPU encoder in both modes. All trials used eight host
threads on the shared Linux Strix Halo. Averaging the two trial
medians per mode, the 123.35-second recording took 8.404 s with
CPU decoding and 6.811 s with the guarded NPU decoder. Mean decoder
time on the identical 413-step traces was 7.60 and 4.11 ms per
step. The timed requests matched every token and segment timestamp.
No recovery was needed in these four timed NPU requests.

The guarded image used the same instruction streams as the previous
greedy image. In 16 warmed pairs at each position, the guarded
decoder and byte-matched transfer control had medians of 4.083 and
3.547 ms at position 32, and 4.524 and 3.632 ms at position 448.
The median of the per-pair compute-to-transfer ratios was 1.13×
and 1.16× respectively. The timings include submission and waiting
on the shared machine.

Evidence under `build/whisper-embedding-repair`

- `repair-proof.json` SHA-256 `2e771f932240b1bd0a22d9dfe4a60ddfb0f38a054187568273ad9b031de44d19`
- `final/bundle/final.xclbin` SHA-256 `c3e8b3ebca60a035096945eccad724328d3927f5fc69c0d9b77d95c05350452a`
- `context-final.json` SHA-256 `54b04e54939e5ad9c4882d5baa77d56ba16fbad119e2bbf49bb79fa3588f50b5`
- `context-fault.json` SHA-256 `0f823e871c00b08e45744ffbb29710e600b3b6447a697777ff6002311877cb7d`
- `api-report.json` SHA-256 `02ddb5f7ca01b51b5da4e159525299cac342df6ed8b91fdded5ee91a7f3cc0b4`
- `paired-summary.json` SHA-256 `778f255f03d99bedc25265f593314af5566985dc23085a81e53e5c91a535803a`
- `guarded-floor.json` SHA-256 `8510d537c8bb7a98d8cb2908afd7c07ea3f9cfb65419477ce690601bf8beb002`
- `phlegm-summary.json` SHA-256 `b8f1a3549d6212190f9eb71c251784f0850dc721d9764fb7003a492802f59f03`

### Resident decoder attention for word timestamps

The opt-in alignment bundle captures the six Q4_K_M generation
configuration heads in decoder layers 2 and 3. The signed scores
come from the resident INT8 cross-attention matmul in the same
dispatch that predicts each text token. It enables the capture
after the language and task preamble. Timestamp tokens and EOT
are excluded from the word-alignment matrix. All six heads use
the existing cache return channels, and the capture streams share
the static XCLBIN with ordinary decoding, forced prompt,
and embedding repair.

Normalizing the score rows on the attention core exceeded the
16 KiB program budget. Returning raw FP32 scores fit with
size-optimized compilation but raised decode time even with
capture disabled. A vector Newton reciprocal for the attention
output restores the faster compiler level. It also changes the
intermediate FP32 rounding. On 18 fixed decoder inputs with
1,500, 655 and one active frame, the capture build differed from
the previous workspace by at most `1.98e-4` relative L2. Capture
on and off matched the complete workspace bit for bit. The maximum
captured logit difference against independent FP64 Q8 dot products
was `5.66e-5`. After host normalization, the maximum probability
error was `3.23e-6`. The capture build used 16,272 program bytes
on column zero's attention core. Warm median dispatch for the
same subset was 4.07 ms with the original image, 4.09 ms with
capture disabled and 4.03 ms with capture enabled. These short
replays resolve no difference between the last two timings.

Compile the resident attention objects with
`WHISPER_LAYER_ATTN_CAPTURE`. Use
`resident_alignment.py --objects ATTENTION_OBJECTS` on the
generated resident MLIR for each self-cache extent. Add
`--capture` for corresponding score capture streams and compile
both routes with the resident aiecc settings. Pass
`--alignment-image ALIGNMENT_BUILD_DIR` to the export. The
exporter checks the six configured heads and static image
identity. The 14 capture images were checked against the
normal image. A 448-position replay with capture enabled matched
all independent masked FP64 decisions and all previous guarded
generated token IDs. Each next embedding and state matched at
all 448 positions. It checked all six valid capture rows at
each cache boundary. Median dispatch was 4.240 ms. Prompts and
embedding repair use their existing streams from the same
rebuilt image.

Phlegm's HTTP word-timestamp tests passed for English with
known inserted clip locations, the same clip after 30 seconds
of silence, Hindi, four Mandarin fixtures and silence. The worker
interleaved aligned, prompted, and ordinary requests. Against the
previous host decoder, the English, Hindi, Mandarin and prompted
English pairs matched text tokens and timing spans exactly.
The 123.35-second pair matched all 352 text tokens. Median timing
difference was zero and the maximum was one 20 ms frame.
Decoder wall time for that request fell from 3.135 to 1.780 s
on the shared Strix Halo. Both routes used the same NPU encoder
and eight host threads. The resident worker spent 0.57 ms reading
the scores and 24.6 ms in host softmax, both included in the
decoder wall time. The later host normalization, median filter
and dynamic-time-warping stage took 34.4 ms. Sampled and adaptive
generation still use the standard host decoder.

Evidence under `build/whisper-resident-alignment-fast`

- `capture-proof.json` SHA-256 `23db63b4f4117aac9d3f60af01b3d5006c948ab042a782968eea38a30bfddbaf`
- `bundle/final.xclbin` SHA-256 `c73ecd39c0c2f1dc083b0e3db6ba2a00d4fca9db6330652d632954a05675598e`
- `api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`
- `worker-report.json` SHA-256 `2bd577ef0bd841da4acd58f1828a20037378b0b37e99f142a8eb68a61ee8a7cd`
- `context-align.json` SHA-256 `4d4adc7488e2b2f695d2acc03823cc5c576587649568fb46a7a146fc9261f648`

### Device postprocessing for word timestamps

The experimental `OW_ALIGNMENT_ELF` path leaves softmax, per-head
z-scores, the reflective median-7 filter, the six-head reduction,
and dynamic time warping on the NPU. It takes the raw scores from
the same resident decoder used by the earlier alignment path.
Softmax covers all 1,500 encoder frames before segment slicing.
The worker uploads the segment scores, stages the reduced matrix
in anti-diagonal order, and converts returned frame starts to
sample offsets. The anti-diagonal copy uses host memory.

The postprocessor uses one separate configured ELF context with
four kernel families. Use
`open_kernels/designs/whisper_alignment/export_post.py BUILD_DIR`
with the same aiecc and XRT tools as the encoder export. It
produces `alignment.elf` and verifies its stream dependencies.
Run the Phlegm worker with `OW_ALIGNMENT_ELF` pointing to that
file and `OW_RESIDENT_GREEDY_DIR` pointing to an alignment bundle.
The new path is selected only for resident greedy word timing.
Standard word timing and sampled or adaptive generation keep
their prior routes.

The six-head softmax matched an FP64 reference to
`8.19e-6` maximum absolute error in a 448-token batch
including uniform and steep logits. The z-score and reflected
median stage had at most `4.58e-5` absolute error over the
tested segments, including one and two frames, shifted
subsegments, and a 436-token by 1,500-frame segment. An initial
implementation using unaligned loads for the left halo misread
three lanes per vector. Aligned neighboring vectors and explicit
lane shifts passed all of those cases.

The DTW tile evaluates an anti-diagonal in parallel and reads the
direction chunks in reverse order to recover token starts. Its
strict comparisons preserve the CPU tie order of diagonal, up,
then left. Every decision and start matched the row-major FP32
reference on 11 tests, including uniform, random and integer-tie
448-token by 1,500-frame matrices. The three full-size DTW runs
had warm median dispatches of 1.96–2.17 ms, excluding host
packing. The 448-token six-head softmax took 3.96 ms, and the
436-token z-score and filter took 6.94 ms in the same standalone
harness on the shared Strix Halo. The six-head reduction took
2.50 ms at full extent. It matched all 673,792 integer-case
sums exactly and differed by at most `1.91e-6` on fractional inputs.

The resident-worker comparison used the same decoder and encoder
with host and device postprocessing. Text tokens and every token
span matched on short English, Hindi, Mandarin, prompted English,
and the 123.35-second English recording. The long request aligned
352 text tokens across 21 segments. Including host softmax, its
old postprocessing took 53.6 ms. The new postprocessing took
41.5 ms, including 36.6 ms in the four configured kernel families
and 4.8 ms staging inputs and packing diagonals. These are paired
worker profiles on the shared machine. The new route interleaved
word timing, prompts, a leading silent window and ordinary
greedy requests in one worker. Phlegm HTTP passed the English
clip anchors, leading-silence shift, Hindi, four Mandarin clips
and silence. The complete fixture JSON matched the earlier
resident route with host postprocessing byte for byte.

Evidence under `build/whisper-alignment-device`

- `dtw-proof-all.json` SHA-256 `d9e7fe565bc2e5b6f30f1b3e75b866c1b91ed70663eb151d41d78da9e860a2d9`
- `softmax-proof.json` SHA-256 `c261b37827c5259236747179a853a133728c4fdddf0b1766b63b91255fd1f80b`
- `scores-proof.json` SHA-256 `2e45a1f213467ff163e925c12fa399eec7b96d90829abc09d78a27a91db4a04a`
- `alignment.elf` SHA-256 `bfcebdad5fa3598a3eef2668240205b148906cc77b6f19ab6016a59ee54abea2`
- `worker-report.json` SHA-256 `771d0d8ed08aeae845f041fb7727e88db022c0d2ab8dc9dc232f4c43d2b4920e`
- `reduce-proof.json` SHA-256 `38bf2e300e15e4956419af5b130dcfe41a0fbbd26b4157e0d3c529951250a883`
- `api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`

### Dense probability and sampled decoder prototype

The sampling prototype uses the full native Q6_K vocabulary output.
Its eight columns keep a local logit band while computing the
BF16-rounded peaks, timestamp mass, and tempered and untempered
probability totals. The selector applies the same suppression,
timestamp pairing, timestamp start cap, and monotonic history
rules as the host. It traverses the nearer end of the CDF to
keep precision in the tails. It returns the selected token's
untempered log probability for adaptive decoding. At SOT it can
return a forced or detected language and the unsuppressed
no-speech probability.

The dense decoder, selector, and native Q6_K embedding run in
one configured ELF context. The dense output and the embedding
activation stay in device buffers between stages. The caller
supplies the sampling quantile, binds the selected embedding slab
and position, and reads a compact result. The embedding stage uses
page-aligned views of the tied weights and positions. It writes
the next decoder activation on the NPU.

Run `open_kernels/designs/whisper_sampling/export_prototype.py
DENSE_DECODER_BUILD OUTPUT_DIR` under the project AIE toolchain
to build the selector, embedding stage and configured ELF. The
input is the native Q6_K dense decoder with all 14 extents, such
as `build/whisper-head-integrated/fp32`. This build is a replay
prototype. Phlegm's sampled and adaptive requests still use the
host decoder.

On 1,487 synthetic cases and 5,903 cases drawn from 64 native
English and Hindi vocabulary rows, the selector matched all
timestamp-category decisions. The untempered mass differed
from FP64 by at most `2.85e-5` relative, and the selected token's
log probability differed by at most `2.86e-5`. There were 36
different FP64 sample IDs at temperature 1.0. For each such
case, the selected token's FP64 CDF interval was at most
`7.66e-7` from the supplied quantile. The tests include
near-tail quantiles and ties.

A separate complete replay at temperature 0.4 ran all 448
positions of an English window, including steps past EOT for
the context test, and 32 positions of the Hindi window. All
476 sampled decisions matched FP64 on the actual dense output.
An independent GGUF oracle matched each next embedding sampled
at the checked positions, including every self-cache boundary.
The median full device step was 7.32 ms on the shared Strix Halo.
The dense body and vocabulary head took 5.63 ms, while the three
family configurations together took 1.21 ms. These figures
exclude media intake and Phlegm request handling. The standalone
selector took 0.450 ms against a byte-identical 0.154 ms
transfer control in paired warmed trials.

Early Peano if-conversion failed on this selector with a
physical-register PHI assertion. Size-optimized code with that
conversion disabled fit the image. A live vector accumulator
across transcendental calls lost the bulk of the probability
mass. Storing scalar block sums and reducing them afterward
passed the probability gate. A separate higher-precision
product variant produced invalid mass and was discarded.

Evidence under `build/whisper-device-sampling`

- `synthetic-proof.json` SHA-256 `e28b592f5e827765b42c659f5c916277a75e3fe7d1fc9d230fe2c8b2468edd6f`
- `model-proof.json` SHA-256 `79a377c1370e452c6786fb2e1c267c65c65d35e5351592d648a2e79015d30556`
- `full-device-proof.json` SHA-256 `68786f67e985e1d865328e982d1fdcd458fc8010e8c0315f91545a149d49e04d`
- `selection-floor.json` SHA-256 `e01253c27dc1edd0a562c2794111fda77cdfbc64842103e5304e01190c4f4e91`
- `probability.elf` SHA-256 `4d19334dee8f5868f73439b282b51172e9c04131592d4523879aedfeaec90536`
- `recurrence-reference.json` SHA-256 `6ca59a55418d574daed16cc37f9b778d59567ee251eaa157ec483ab4aa25cec0`

### Windows validation

On Windows with a Ryzen AI 9 HX PRO 370, Phlegm served both GGUFs with 131 staged weight buffers and NPU FlashAttention. Q8_0 made 49 errors on 1,150 reference words across 73 clean English clips (4.26% WER). Both GGUFs made one error on the four-clip smoke test and lost seven repetitions in the 33.67-second stress fixture. The Mandarin sample returned Chinese text through the plain-text endpoint. Killing the Q8 worker produced a 503 health response, and the next transcription restarted the worker and returned the original transcript.

Q4_K_M `phlegm bench transcribe` used one warm-up and three timed runs per recording. Warm inference took a median 2.014 s on the short utterance, 1.987 s on 30 s of audio, and 8.953 s on 110.209 s. Timing begins after media decode and model load. Both quantizations consumed all 448 decoder positions and refused the next position. Q8 matched all four sampled FP32 argmaxes. Q4 differed at position 447.


### Sampled and adaptive decoding through Phlegm

The worker uses the dense NPU probability path when `OW_SAMPLING_ELF`
selects the sampled export and the API requests an explicit temperature.
The resident bundle supplies the checked GGUF weights. Phlegm's adaptive
retry protocol still uses host decisions, with the NPU returning the selected
ID, its untempered log probability and the SOT no-speech probability.
The encoder and decoder share the cross-K/V buffer. Each retry overwrites
self-K/V in position order and keeps the encoder output. With an alignment
export and `OW_ALIGNMENT_ELF`, sampled and adaptive requests can also
return word timings using the NPU for the alignment arithmetic.

Export the sampling ELF with
`open_kernels/designs/whisper_sampling/export_prototype.py DENSE_DIR OUTPUT_DIR`.
Pass `--attention-objects OBJECTS_DIR` for capture streams. These objects
must use the dense image's self-cache geometry. Build BEGIN, BLOCK and
OUTPUT with `WHISPER_LAYER_ATTN_CAPTURE` and supply the matching QUERY,
COPY_SCALES and STORE objects from the dense image. Keep `probability.json`
beside the ELF to enable the manifest's six capture heads. The worker
retains the unaligned sampling path for the earlier ELF.

Phlegm HTTP passed explicit temperature, adaptive temperature, prompt,
automatic language, silence and word-timing requests. Direct worker
tests forced all six temperatures and early skip, checked silence, and
switched between greedy, sampled and aligned requests in one process.
The first adaptive attempt matched the CPU decoder's English text IDs.
The sampled alignment result matched all six greedy text IDs and timing
spans on that English fixture. Sampled alignment also detected Hindi and
returned all 42 timing spans. The alignment stream replay checked 204
cross-attention score rows against independent FP64 dot products across
all 14 self-cache extents. Its maximum absolute logit error was
`8.48e-5`. The corresponding 476 realized draws matched the independent
FP64 sampling policy.

The same 123.35-second recording ran on the shared Strix Halo with
Linux 7.2.15, XRT 2.21.75, the Q4_K_M GGUF and eight host threads. Both
routes used the NPU encoder, and the sampled route also kept the cross
cache on the device. At temperature 0.001 the sampled NPU decoder ran
413 steps in 2.85–2.88 s without word timing. The host decoder ran
411 steps in 3.28–3.37 s. With word timing requested, decoder and
end-to-end wall times were 2.87 s and 7.86 s for the NPU route and
3.29 s and 8.46 s for the host route. The NPU emitted 352 text tokens
and the host emitted 350, with differences in two parts of the
recording. These are end-to-end comparisons on the same audio with
distinct decoder traces.

The measured aligned request made 1,229 decoder reconfigurations,
costing 456 ms inside the decoder time. The 448-position replay's
median step was 7.40 ms, of which 5.65 ms was dense decoder and head
work, 1.27 ms was reconfiguration, 0.38 ms was probability selection
and 0.10 ms was embedding. The dense image's earlier 448-position
matched transfer control ran in 4.10 ms compared with 5.77 ms for its
compute stream. That control covers the dense body and head. The
sampling and alignment operations use additional DMA and launches.
The worker retains RNG input, retry policy, token serialization and
alignment staging on the host. On the long request, captured score
readback took 6.0 ms and the alignment postprocessor's host packing
took 5.1 ms.

Evidence under `build/whisper-device-sampling/`

- `worker-report.json` SHA-256 `b219aeb2b7206b8721e59a22daf35085e7485e39efd8f64cb70d02a30d0668d6`
- `aligned-full/worker-report.json` SHA-256 `c6cba12d06f81fa54993f25ae83de0bd2959e50d1a97851300f658cec53dea24`
- `aligned-full/api-report.json` SHA-256 `6d7b951abd263d581de05d22936da8d0e07c7b63e097f3cce5c1b7c29390709d`
- `aligned-full/full-device-proof.json` SHA-256 `50147396154b99041e06039f06fb54d9dc603767de3a3e8a9130e8342d6304f4`
- `aligned-full/probability.elf` SHA-256 `be793d094a4ea095d1667b07e9765ef45119def874713331e581e16a3e2efe14`


### Fused dense decoder and sampler experiment

A local replay puts the probability cores on row five and runs dense
body, Q6_K head and selection in one dispatch. The first shim receive
channel could not route the fourth packet return. The second receive
channel passed routing and hardware execution. The decoder and control
use byte-identical DMA instruction streams. Each extent passed twelve
independent FP64 checks of token selection or SOT no-speech probability.
The two matched controls used the same real model weights and encoder
cache. The 448-position case uses a forced final-position cache fixture.

| Self-cache extent | Compute | Transfer only | Compute / transfer |
|---|---:|---:|---:|
| 32 positions | 5.46 ms | 4.33 ms | 1.26× |
| 448 positions | 6.23 ms | 4.81 ms | 1.30× |

This measurement covers the fused dispatch. Embedding, word alignment
and the live encoder are outside this replay.

Evidence under `build/whisper-device-sampling/fused`

- `proof.json` SHA-256 `fd1e21e591e407b73fbb1a7b86bbea6645902c6882b5b625d25560fee4a3b1ee`
- `proof14.json` SHA-256 `00227308daee88fe6e98fae7973e26096781a15d54edcca6d68954344880f4e2`


### Fused sampling and forced prefixes through Phlegm

Export the persistent decoder with `--fused-sampling` and compose its
14 cache extents with `export_prototype.py`. The export advertises the
combined dispatch in `probability.json`. The optional alignment streams
use the same resident image. The worker selects body-only prefix streams
for forced tokens and selected-token streams for free generation. Prefix
streams skip the 54.57 MB native vocabulary pass but still consume tokens
one at a time. The worker also accepts the earlier separate sampler ELF.

Phlegm accepted explicit temperature, six-temperature retries, early skip,
prompting, automatic language and sampled word timing. Aligned Hindi
returned all 42 word-timing token spans. The fused replay over 448 English
and 32 Hindi positions produced the same dense score bytes as the separate
sampler, matched all 476 independent sampled draws, and matched the
independent capture reference for 204 rows to `8.48e-5` maximum
absolute error.

Warm paired worker measurements used the same Linux Strix Halo, system
XRT 2.21.75, Q4_K_M GGUF, device frontend, NPU encoder and eight host
threads. The adaptive runs accepted the first attempt at temperature
zero to compare identical decoder traces. The 123.35-second recording
produced the same 352 text tokens and segment boundaries across routes.
The fused and separate NPU paths also matched token timings exactly.
CPU word timings had a median difference of zero and a maximum of 20 ms.

| Decoder | Long decode | Long end to end | 160-token prompt decode | Decoder configurations on long audio |
|---|---:|---:|---:|---:|
| Fused NPU | 2.77 s | 7.87 s | 0.85 s | 826 |
| Separate NPU | 2.85 s | 7.93 s | 1.09 s | 1,234 |
| CPU | 3.23 s | 8.46 s | | |

Each table cell is the median of two trials. In the prompted runs,
the NPU paths matched all text tokens, alignment spans and recorded
adaptive scores. The fused decoder still spends about 0.42 s
reconfiguring its image because embedding and decoding alternate.
The worker still performs alignment staging and policy orchestration on the host.

The matrix self-attention experiment retained the fused sampler and the
same instructions in its transfer-only control. With the matrix and
ordinary kernels measured in alternating order, the matrix kernel took
5.56 ms at extent 32 and 5.86 ms at extent 448. The ordinary kernel took
5.55 ms and 5.97 ms respectively. The controls took 4.28/4.64 ms for
matrix and 4.35/4.63 ms for ordinary. Each kernel passed 12 independent
selection checks per extent. The matrix variant had no resolved gain
at short extent and saved 0.12 ms in the forced full-extent replay.
The Phlegm comparison above used ordinary self-attention.

Evidence under `build/whisper-device-sampling/`

- `fused-phlegm/benchmark.json` SHA-256 `9ad94bc60db7b8d7da0cd5d81134c47dc6baf5cb79f934a0ea60af38aea970af`
- `fused-phlegm/api-report.json` SHA-256 `59e29023714f6fc00f6a30787f22002c58c70bf0d67dc8617d122f29884b2072`
- `fused-phlegm/full-device-proof.json` SHA-256 `dfc0467e9d4429a1e49ddf3bf8061ea86585d3e924f973cb08e32fe0405307d3`
- `fused-phlegm/probability.elf` SHA-256 `5793e9599fc2761c10854ac41e89d1492360b593ff5de377215c9cd5e67fab5f`
- `fused-matrix/comparison1.json` SHA-256 `7cd2f7ef8f01c0e1f20c64136974193a595a747ad9d3c58276fa08148c3ac838`
- `fused-matrix/comparison14.json` SHA-256 `c4f962c1abe2eb9fdb7625ce1527847dffdd1886f94cce786e10757f65839633`


### Embedding in the sampled decoder dispatch

Export with `--resident-embedding --fused-sampling` to put native
embedding lookup, decoder layers, vocabulary scores and token selection
in one dispatch. The optional word-timing variant captures its six
attention rows in that same dispatch. The Phlegm worker identifies
the ten-buffer image through the export's `resident_embedding` manifest
field. Both earlier sampling manifests remain usable.

Column zero reuses the vocabulary core's weight, activation and result
queues. A reserved marker selects the embedding preamble. The kernel
streams five native Q6_K tiles in three padded weight transfers, adds
the position vector, and writes the activation before layer one
starts. The preamble and the vocabulary phase share the native Q6_K
rounding implementation. Its core uses 8,736 bytes of program memory.
The worker binds page-aligned views of the pinned weight slab and
position command and writes the token ID into that command.

The one-family ELF alternates two reset IDs. The first multi-window
Phlegm replay stalled when the next audio window tried to reuse the
configuration after the encoder context had run. The worker now
restores the decoder image once at the start of each audio window.
Adaptive retries and individual tokens reuse that image.

The device replay checked 960 native embeddings against independent
GGUF dequantization, BF16 rounding and position addition, including a
forced sequence of token IDs across vocabulary slabs at all 448
positions. The ordinary replay's dense logits were byte-identical to
the previous NPU route. All 952 draws across both replays matched the
independent FP64 sampling policy. Each replay checked 204 word-capture
rows. The maximum absolute logit error across the two was `8.48e-5`.
The ordinary replay's median device step was 5.92 ms with embedding,
four decoder layers, the full vocabulary and sampling. One initial
configuration served the entire isolated replay.

Phlegm's HTTP and worker checks covered prompts, automatic language,
fixed temperature, adaptive retries and skip, silence, Hindi word
timing, and multiple audio windows. The long adaptive and fixed
temperature tests used the same device frontend and NPU encoder as
the prior path. The host still supplies random draws and retry
decisions and stages the alignment rows and diagonals.


On the Linux Strix Halo with system XRT 2.21.75, the Q4_K_M GGUF and
eight host threads, the three routes accepted adaptive temperature
zero on the same 123.35-second recording. They ran the same 413
decoder steps and emitted identical text tokens and segment
boundaries. The two NPU routes returned identical word timings.
The CPU word timings had zero median difference and a maximum
difference of one 20 ms frame.

| Sampled decoder | Long decode | Long end to end | 160-token prompt decode | Long decoder configurations |
|---|---:|---:|---:|---:|
| Single NPU dispatch with embedding | 2.31 s | 7.40 s | 0.64 s | 5 |
| Fused NPU decoder with separate embedding | 2.75 s | 7.85 s | 0.84 s | 826 |
| CPU | 3.29 s | 8.47 s | | |

Medians are from two paired trials per route. Long decoder
configuration fell from about 0.42 s to 4.5 ms. The single-dispatch
path also completed 123.35 s at temperature 0.001 with word timing.

The native comparison used the same deterministic input, cross-K/V
cache, and warm runs in alternating order. Each transfer-only image's
instruction stream was byte-identical to its compute stream. These
dispatches exclude word capture and the live encoder.

| Cache extent | Single dispatch | Matched DMA | Previous fused dispatch | Previous DMA |
|---|---:|---:|---:|---:|
| 32 positions | 5.60 ms | 4.45 ms | 5.52 ms | 4.35 ms |
| 448 positions | 6.09 ms | 4.70 ms | 6.05 ms | 4.56 ms |

The remaining gap at position 448 was 1.39 ms, about 30% above
the matched transfer floor.

Evidence under `build/whisper-device-sampling/`

- `resident-embedding-phlegm/benchmark.json` SHA-256 `f7f5e7b3c49d89be0d8a30d1697925f63c19500efb5a4165eb1f9f82c744eefd`
- `resident-embedding-phlegm/api-report.json` SHA-256 `a59274aa56f6c09abd4d3388df8abb5957532060a72ca2f0867b95286863118a`
- `resident-embedding-phlegm/full-device-proof.json` SHA-256 `563ae2bd184c8353d85f1fa98b1216954c838b120362d88b713e05f8aa18108c`
- `resident-embedding-phlegm/forced-device-proof.json` SHA-256 `6f107792e5511c7521b3cb92a094f2357ad2098e03f217776e61bd2d58d5fc47`
- `resident-embedding-phlegm/probability.elf` SHA-256 `de26d95725299090345fa01dc616a6733606444d7493fa243647c2ff4f84e86d`
- `resident-embedding-native/comparison1.json` SHA-256 `e2a0a55659e19120c3281a8c4f5e4457071243317bb8afafbf68eb31cda11d59`
- `resident-embedding-native/comparison14.json` SHA-256 `973b8279262e08db097276d6d210c4c0cbe9a1b008a1737ef57253a11df069fc`


### Device-to-device alignment buffers

The sampled decoder's `--device-capture` export drains each
captured frame score row into a separate output argument. The
worker binds a page-aligned view for the next text token. A
timestamp or EOS leaves the slot available for reuse. Each
adaptive retry begins writing at slot zero. The alignment
softmax consumes a view starting at the segment's first text
token. The raw layout keeps the six 2,048-word records per
token. The softmax DMA reads only the 1,504 frame words per
record and writes the previous compact probability layout.
Both hardware contexts use the same device-wide backing BO.

Pass `--device-capture --device-diagonals` to
`open_kernels/designs/whisper_alignment/export_post.py`. The new
DTW stream reads the reduced token-by-frame matrix through a
shared BO. Seven tiles transpose stripes of eight tokens into
blocks of eight anti-diagonals. Their grouped DMA writes finish
before the forward DTW traversal in the same dispatch. The host
supplies segment geometry and consumes the compact frame-start
records. There are no per-request matrix copies on the sampled
route with both exports. The compatibility paths still support
the earlier capture and alignment artifacts.

Direct capture passed the 448-position English and 32-position
Hindi replay with byte-identical vocabulary scores and 476
matching FP64 sampling decisions. Its 204 captured rows had
maximum absolute error `8.48e-5` against the independent
dot products. The device DTW layout and traceback matched
independent CPU results for 2,848,769 cells over 15 inputs at
all six block extents, including 448 tokens by 1,500 frames,
different distributions, and exact ties. Phlegm completed sampled
and adaptive requests, an aligned Hindi clip, six retries,
early skip, silence, prompts, and the multi-window English clip.


Two warm paired trials per route on the Linux Strix Halo used the
same NPU encoder and decoder computation, with the first
temperature-zero adaptive attempt accepted for the 123.35-second
recording. Text tokens, segment boundaries, word timings and
adaptive scores matched exactly across all staging routes. A
160-token prompted request also matched across the three routes.

| Alignment path | Decoder score readback | Host alignment packing | Alignment wall | Request wall |
|---|---:|---:|---:|---:|
| Host matrix staging | 5.47 ms | 4.22 ms | 40.31 ms | 7.33 s |
| Device capture and host diagonals | 0 ms | 1.95 ms | 38.72 ms | 7.41 s |
| Device capture and device diagonals | 0 ms | 0.062 ms | 41.66 ms | 7.43 s |

Decoder score readback is charged to the decoder and the alignment
wall column includes host packing. The device route removed about
9.6 ms of host staging. The in-dispatch transpose added roughly
3 ms to the alignment stage relative to device capture with host
diagonals. The end-to-end median in this bracket was 0.11 s higher
with device buffers. The decoder with the new capture argument
also passed a timed-word request with the earlier alignment ELF.

Evidence

- `build/whisper-device-sampling/device-capture-phlegm/benchmark.json` SHA-256 `d60127961f843f5ca99276e345e6633b007d9d48b33b849f7a01bb30a6a7f642`
- `build/whisper-device-sampling/device-capture-phlegm/api-report.json` SHA-256 `a41f2eb1816058b796b987d1c1bb325116a011c5054c27893f9dc8a48167a8ba`
- `build/whisper-device-sampling/device-capture-phlegm/full-device-proof.json` SHA-256 `af9603b6d31cbca443a2cd98861504614a23acfdd3cceea73cdcda7ce06200b7`
- `build/whisper-device-sampling/device-capture-phlegm/legacy-compatibility-report.json` SHA-256 `da85e75c74e682978401085ea00122b03a4332aba685e8b54d514b78af48edc3`
- `build/whisper-device-sampling/device-capture-phlegm/probability.elf` SHA-256 `6676ea3adb1cb82cefa0bf7f500a771ca43cfdfba78b85efb1ee854071be4a73`
- `build/whisper-alignment-device-diagonals/alignment.elf` SHA-256 `b3063e48ec3834c96b885f24381d181d406631b4ea9d694843ee9e820efc88cd`
- `build/whisper-alignment-device-diagonals/dtw-proof-all.json` SHA-256 `3f84c9b73e9196376d5ce2061dfc8811bbbef956a280f9bcce55a0dc5c0834f2`

### Direct alignment capture in guarded greedy decoding

The guarded greedy bundle accepts the same device-wide alignment buffer
as the sampled ELF. Build each greedy stream with
`resident_alignment.py --greedy-device-capture`, adding `--capture` for
the six-head capture stream at each extent. Stage the resulting image with
`export_greedy_bundle.py --alignment-image … --device-capture`. The
external alignment ELF supplies score softmax, reduction and DTW.
All 14 ordinary instruction streams, forced-prefix instructions and
embedding repair instructions match the preceding bundle byte for byte.
The capture streams direct their six existing DMA transfers to a ninth
buffer argument. The worker advances the shared row only for text tokens.
Each audio window starts again at row zero. The older aligner and the host
word-timing path can still consume a row from the private capture buffer.

The 448-position replay matched all embedding and commit records against
independent references. The guarded choices matched all FP64 decisions.
The six 2,048-word score records per position matched the previous
capture byte for byte, with combined SHA-256
`f79425c2d998467392d2c00bdf00d967545535ea926152ddeb31d8e10ce6c62d`.
Forcing embedding repair at four decoder positions, including the end
of the context, preserved the same capture hash and committed outputs.

Two paired warmed Phlegm runs per route processed the 123.35 s recording
with the same NPU encoder and aligner. Greedy decode took 413 steps in
all requests. The median decoder score readback fell from 0.662 ms to zero.
Host packing fell from 2.723 to 0.062 ms. Median alignment wall time
changed from 48.15 to 41.84 ms, and request wall from 6.664 to 6.574 s.
Tokens, segments and word timings matched for the long recording,
English with leading silence, prompted English, Hindi and Mandarin.
Sampled requests also matched when interleaved with guarded greedy
requests. The older alignment ELF and host alignment matched their
previous timings with the new bundle. Phlegm's HTTP tests passed for timed
English markers, leading silence, Hindi, Mandarin and empty audio.

Evidence under `build/whisper-greedy-device-capture`

- `bundle/final.xclbin` SHA-256 `d373acd01de22f660c57a648527a09dcb0d3f95c27894366ce5c1a6c3aefa2fe`
- `context-baseline.json` SHA-256 `fffecabb60c42662268bdde066cf47b039ef26cdeef63990bb2099443e4e102b`
- `context-candidate.json` SHA-256 `8cd4ada4fdd4191756cd4804d3f03b27a636949e8274562db521b75bb2b239bc`
- `repair-baseline.json` SHA-256 `5f350d4cd107e4611321ecd84ccea43b3dc8b20b2bcae66f7bd670a111454db8`
- `repair-candidate.json` SHA-256 `b03f0fc3933ac1cf202d1c7e5c87842e40ac4ae66443cdfb2ce0b40dc01e9b14`
- `worker-report.json` SHA-256 `52c6cb7945c0643bff5d3cd74b41c1e3e98cae5304b7154a70d276a8bc4799ed`
- `compatibility.json` SHA-256 `332c40b7e8bf8c46b598a179c0fdf7024c690262364447996d663bd7d694b909`
- `api-report.json` SHA-256 `915d8995a953ca91c080ff84761ac6c6962c2a5423b322acff0a902404cc3e17`


## Prior engine comparison

These measurements were collected with the OFLM runtime before the Phlegm port. The machine was a Ryzen AI 9 HX PRO 370 running Windows. Use Phlegm's own benchmark for product performance. The four original clips come from `hf-internal-testing/librispeech_asr_dummy`,
clean validation, rows 26, 34, 64 and 23. Both quants made one substitution on
the first clip. For the composite, that utterance plays eight times, followed
at sample 480,000 by the fourth utterance. Both reproduced the last sentence
and transcribed only one copy of the first. That gives 30 errors in 41 words,
against eight errors when scoring their isolated utterances with the same
multiplicity. The stock OpenAI checkpoint in Transformers 5.24.1, FP32 on CPU
with timestamped greedy generation, produced the identical whole transcript.
It also collapsed the repetitions when given just the first 30 s. Retain this
fixture as a known model-quality failure. A check of only the last words would
pass while losing most of the recording.

Single-request host observations follow. Runs shared the development machine
and used the performance power setting. These numbers identify expensive
stages. They do not establish a speed ranking between quants.

| GGUF | Audio | HTTP wall | Encode wall | Host decode | Decoder steps |
|---|---|---:|---:|---:|---:|
| Q4_K_M | 30 s English | 6.38 s | 5.16 s | 1.07 s | 138 |
| Q8_0 | 30 s English | 5.36 s | 4.17 s | 1.06 s | 138 |
| Q4_K_M | 110.209 s English | 14.10 s | 9.89 s | 2.69 s | 399 |
| Q8_0 | 110.209 s English | 14.75 s | 10.23 s | 3.00 s | 382 |

The long-file step counts span multiple windows. On the 30 s Q4 request, the
other reported host stages were audio decode 5.8 ms, preprocessing 13.7 ms,
logits copy 22.7 ms, logits processing 25.8 ms, argmax 2.3 ms and token text
decoding 0.9 ms. The encode timer includes host and device work.

For a second Q4_K_M run, Arbiter granted a whole-machine measurement hold.
The already-loaded endpoint received one warm-up request, then three sweeps
in short, medium, long order. The Mandarin clip took 2.60, 3.48 and 2.64 s.
The 30 s English clip took 6.40, 7.66 and 6.52 s (median 4.60× real time).
The 110.209 s English clip took 17.84, 19.07 and 18.92 s (median 5.82×).
All times are client wall clock including HTTP. The wide range across runs
matters when comparing future changes. The logs are in
`.plans/whisper-production/timing/`.

**Decoder boundary.** A standalone probe linked the OFLM release decoder
objects, loaded the Q4 GGUF, and supplied cross-attention K/V from the stock
FP32 checkpoint on clip `1272-135031-0011`. It consumed the start token
50258 followed by `100 + ((position * 131) % 20000)` at positions 1 through
447. Every real logit was finite and every padded logit was negative
infinity. Step 449 raised the position guard. After reset the first step
was bit-identical. Against a stock Transformers forward pass on the same
prefix and encoder output, cosine at positions 0, 127, 255 and 447 was
0.99941, 0.94239, 0.94515 and 0.97642. Both paths selected the same first
three argmax IDs. At 447 the Q4 decoder selected EOS (50257) and FP32
selected token 30. This tests cache bounds and exposes precision drift on
a forced nonspeech token path. Corpus WER measures a different property.
In that four-thread probe, host projections accumulated 1.847 s and attention
0.455 s across 448 steps. Layer normalization took 0.027 s, GELU 0.016 s
and embedding lookup 0.001 s. This makes the projection path the first
decoder target for a device comparison.

Local evidence is under `.plans/whisper-production/` in the test checkout.
The OFLM executable SHA-256 is
`61253ea041754c025f4d06c8e67f9a6d13802d6e6645223bdc75abdddf9d2784`.
The rebuilt `export/final.xclbin` and `export/fa/air.xclbin` hashes are
`155b1543374ec12d3e3c8a81e47316017aa1096182efb98d777ff71cc6c47cc9`
and `0f2d4d944552dd1c97acd9944549d1e2ee03cc89b6a3d4fdc7a49fc6ba7c2619`.
The GGUF SHA-256 hashes are
`c6e172d0074f0fa9440b88247854b50643cd4bb58b8515c797bbed16d858c7df` (Q4_K_M)
and `257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220` (Q8_0).

## OFLM side

- Update the `whisper-v3:turbo` registry entry to select the open engine and the
  qualified Q4_K_M GGUF, model config, generation config and tokenizer. Record
  the `whisper-v3` family, 30 s encoder window and 448 decoder positions.
- Verify the published files through `oflm add` and the transcription endpoint
  through `oflm serve`. Record an `oflm bench` run when its transcription
  benchmark is available.
- Publish the benchmark on Whisper's existing model page and add its recommended
  model row once the production audit passes.

## Other NPU candidates

| Model | Task | Why test it |
|---|---|---|
| Moonshine Streaming Tiny | English ASR | The publisher lists 34M parameters in its architecture table. Its sliding-window encoder targets short utterances. OFLM commit `5050f1d2` provides CPU reference tensors and GGUF maps. The saved CPU run made two errors on the same 24 words. Measure latency to first text on-device. [Model card](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny) |
| Whisper Tiny | Multilingual ASR | A small Whisper-family comparison at 39M parameters. Its smaller geometry and frontend need their own export. [Model card](https://huggingface.co/openai/whisper-tiny) |
| Fluid Speech Pro | Multilingual ASR | A 630M-parameter FastConformer/TDT checkpoint for 25 European languages, CC BY 4.0. Its 941 MB Q8_0 GGUF uses the Parakeet layout. Reuse the Parakeet CPU reference procedure in `5050f1d2` and capture Fluid's own golden outputs. The published GGUF omits the extra block after subsampling and clean mode. The publisher reports 3.47 WER for Q8_0 on its version comparison. No XDNA measurement yet. [GGUF release](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-gguf) |
| Kokoro | TTS | 82M parameters. OFLM already has a served CPU implementation on its feature branch, giving an independent output and timing baseline for an NPU port. [Model card](https://huggingface.co/hexgrad/Kokoro-82M) |
