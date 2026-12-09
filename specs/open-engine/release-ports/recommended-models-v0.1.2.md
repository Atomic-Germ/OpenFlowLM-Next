# Recommended-model verification on the Open Kernels v0.1.2 port

This matrix covers the 20 configurations in the Open Kernels recommended-model tracker,
including both Gemma sizes and all six BERT encoders. It supplements the
[v0.1.2 port record](v0.1.2.md) with fresh Linux Strix Halo results on the port at `cbad0a70`.
The OpenFlowLM application tests use private model registrations and a loopback server.
The host was the AMD Ryzen AI Max+ 395 with Linux 7.2.15-4-omarchy. The native arms
used XRT 2.27.0, GCC 16.2, and eight OpenMP threads. The portable `Core` and CLI
sources in the native port build match the app port's source tree. The OFLM app has
its own integration wrapper and generation loop.
The [OFLM production-bar issue](https://github.com/Atomic-Germ/OpenFlowLM-Next/issues/240)
tracks the upstream acceptance requirements.

## Text

The 11 bundles passed the ported manifest reader's inventory check. The native smoke uses
a fixed 300-token prompt, 4,096-token context, the same installed GGUF and bundle on each
arm, and block prefill. Every final-prompt and continuation logit dump matched the
unmodified v0.1.2 engine, as did all nine greedy token IDs per model. This compares the
port with the release on one fixture per model.

The OFLM smoke uses `oflm add`, a short JSON completion, and a longer streamed
completion. A serving pass means both answered the requested word and the server log
identified the open engine. Streamed requests also logged the layer-major prefill route.

| Model | Native parity | OFLM application |
| --- | --- | --- |
| Qwen3-0.6B | Exact | Add, JSON, and stream passed |
| Qwen3.5-2B | Exact | Add, JSON, and stream passed |
| Qwen3.5-4B | Exact | Add, JSON, and stream passed |
| Qwen3.5-9B | Exact | Add, JSON, and stream passed |
| Gemma 4 E2B | Exact | Add passed. Serve selected the existing Gemma adapter, which exited looking for `model.safetensors` |
| Gemma 4 E4B | Exact | Add passed. Serve selected the existing Gemma adapter, which exited looking for `model.safetensors` |
| Granite 4.2 3B | Exact | Add, JSON, and stream passed |
| Qwen3.6 MoE 35B-A3B | Exact | Add, JSON, and stream passed |
| GPT-OSS 20B | Exact | Add rejected MXFP4 tensor type 39. JSON and streaming passed with a private registration and the model tokenizer's published special-token IDs |
| Ternary Bonsai 2 27B | Exact | Add rejected PrismML PQ2_0 tensor type 142. JSON and streaming passed with a private registration and the model tokenizer's special-token IDs |
| Ternary Bonsai 2.5 27B | Exact | Add rejected PrismML PQ2_0 tensor type 142. JSON and streaming passed with a private registration and the model tokenizer's special-token IDs |

Raw test evidence is in `.plans/oflm-port/recommended/`. Each text model has
`result.json`, its native logs, and the OFLM startup or installer log.
`bundle-validation.json` records the manifest and file inventory.

## Embeddings, speech and image

All six encoders passed single and batched OFLM HTTP embeddings and a batch-one
`oflm bench-embed` smoke. The harness checked finite normalized vectors and verified that
a paraphrase ranked ahead of unrelated text.

| Encoder | Dimensions | Paraphrase cosine | Unrelated cosine | Batch-one latency |
| --- | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 | 384 | 0.802 | 0.021 | 6.6 ms |
| BGE small en v1.5 | 384 | 0.873 | 0.388 | 14.2 ms |
| BGE base en v1.5 | 768 | 0.855 | 0.332 | 19.9 ms |
| BGE large en v1.5 | 1,024 | 0.865 | 0.371 | 50.9 ms |
| Nomic Embed Text v1.5 | 768 | 0.915 | 0.573 | 25.8 ms |
| GTE multilingual base | 768 | 0.906 | 0.411 | 41.5 ms |

Nomic used its required `search_query` prefix. The tests used the five 64-token GEMM
designs in the OFLM pre-v.0.1.0 package and local Q8_0 checkpoints. GTE's checkpoint was
staged from the GGUF using the tracked converter. Latency covers one roughly 30–35-token
input from the built-in corpus after a warm-up. The production tracker reports newer
fused encoder tiers. Differences in dispatch layout, effective sequence lengths, and
the OS prevent a throughput comparison with those tiers. Asset hashes and run
logs are under `recommended/bert/`.

The imported Whisper v3 Turbo worker ran through Phlegm v0.1.3 with the Q4 GGUF and the
same 13-second English audio as the release smoke. The transcript matched the release
word for word after normalization. The worker reported one window, 0.539 s in the
encoder, 0.092 s in the decoder, and 28 decoder steps (`recommended/whisper/runtime.log`).
The tagged Phlegm smoke on the same Q4 weights, NPU bundle and clip reported
0.516 s encoder and 0.104 s decoder. Combined encoder and decoder time was
0.619 s before and 0.630 s on the port, a 1.7% increase in this single pair
in the saved Phlegm v0.1.3 CLI smoke.

The tagged Phlegm frontend rejected the Inkling bridge's source hash. The ported
native driver then wrote finite logits and emitted nine tokens from a 256-token input,
and XRT reported an outstanding run during teardown. The original port and v0.1.2
contained the same Inkling NPU source (`fe359e5`). The diagnostic synchronous
configure run produced byte-identical logits and token IDs and exited normally.
The engine now waits for outstanding configure commands during teardown
(Open Kernels `659b89d`, OFLM port `ecf9d274`). Two runs kept the default
asynchronous dispatch, exited cleanly, and matched all 200,058 logits and nine
greedy IDs byte for byte.

The port-backed resident bridge completed its layer-major warm trial using
1,024 input tokens, 32 decode steps, 16 threads and the installed local bundle.
It reached 415.14 prefill and 9.04 decode tok/s, compared with 438.9 and 11.05
in the isolated `dev-22` reference. That reference used `bundle-l1`, a different
prompt, NPU performance mode and 128 outputs. The port's prefill took 28.5 s on
the first request while initializing state and 2.47 s after warm-up.
Bridge replies and timings are in `recommended/historical/inkling.jsonl`.

FLUX.2 Klein 4B ran through Phlegm with the port's native sampler, a Linux Q8_0 GGUF,
the same prompt and ELF bundle as the recorded smoke, seed 41, four steps and
a 512 × 512 image. The PNG and latent array both matched byte for byte. The PNG
SHA-256 is `e825fac84ba24188f59c7cd54f9a94ec30b7e7e934c2117665a3d1506cfb75f2`.
Both runs used 1,050 dispatches. NPU time was 3.364 s then and 3.656 s on this port
run (+8.7%) under shared-host conditions. Clearing the development XRT library
path allowed the system's Python XRT binding to use its matching system runtime.
The outputs and summary are in `recommended/flux/system-xrt-512/`.

## Performance

The first native smoke doubles as a timing screen on this Strix Halo. It used the
same model, GGUF, installed bundle, 300 input tokens, 4,096-token context and eight
decode steps for each release/port pair. Logs came from an NPU reservation. Other
work was allowed on the machine. Rates are tokens per second.

| Model | Prefill, release → port | Decode, release → port |
| --- | ---: | ---: |
| Qwen3-0.6B | 1,010.1 → 1,003.3 | 61.36 → 61.30 |
| Qwen3.5-2B | 420.2 → 417.8 | 16.40 → 16.45 |
| Qwen3.5-4B | 174.7 → 175.1 | 11.69 → 11.71 |
| Qwen3.5-9B | 94.6 → 95.0 | 7.63 → 7.59 |
| Gemma 4 E2B | 176.1 → 160.0 | 28.3 → 27.2 |
| Gemma 4 E4B | 100.1 → 94.5 | 15.1 → 14.5 |
| Granite 4.2 3B | 765.3 → 728.2 | 24.1 → 23.4 |
| Qwen3.6 MoE | 149.3 → 153.2 | 13.2 → 11.5 |
| GPT-OSS 20B | 205.5 → 201.2 | 13.52 → 13.50 |
| Ternary Bonsai 2 | 105.4 → 105.3 | 6.7 → 6.7 |
| Ternary Bonsai 2.5 | 105.7 → 104.7 | 6.7 → 6.7 |

The follow-up used 1,024 identical input IDs, 16 timed decode steps, and a 4,096-token
context. For each model, the release ran first in pair one and the port ran first in
pair two. The table gives the median rate from the two samples per arm. The same
17 greedy IDs were produced on both arms in both orders for all 11 models. Arbiter's
quiet-machine request expired while another GPU workload retained its reservation.

| Model | Prefill, release → port | Change | Decode, release → port | Change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1,892.81 → 1,784.06 | -5.7% | 44.13 → 43.02 | -2.5% |
| Qwen3.5-2B | 678.58 → 704.33 | +3.8% | 13.80 → 13.56 | -1.7% |
| Qwen3.5-4B | 292.39 → 274.64 | -6.1% | 10.69 → 9.56 | -10.6% |
| Qwen3.5-9B | 172.07 → 170.78 | -0.7% | 7.57 → 7.58 | +0.1% |
| Gemma 4 E2B | 266.17 → 271.01 | +1.8% | 26.54 → 26.50 | -0.2% |
| Gemma 4 E4B | 157.01 → 157.89 | +0.6% | 14.12 → 14.11 | -0.1% |
| Granite 4.2 3B | 878.35 → 922.94 | +5.1% | 22.63 → 23.07 | +1.9% |
| Qwen3.6 MoE | 264.67 → 262.84 | -0.7% | 12.52 → 11.69 | -6.6% |
| GPT-OSS 20B | 374.96 → 380.56 | +1.5% | 13.24 → 13.29 | +0.4% |
| Ternary Bonsai 2 | 185.84 → 186.01 | +0.1% | 6.67 → 6.68 | +0.1% |
| Ternary Bonsai 2.5 | 173.61 → 187.09 | +7.8% | 6.22 → 6.69 | +7.6% |

Ten models stayed within 8% of the release on both native metrics. Qwen3.5-4B
decode was 10.6% slower in the median. The pairwise decode gaps were 1.8% and
18.0%, while the release's own decode speed varied from 9.82 to 11.56 tok/s.
During the faster release run, both its measured projection time and NPU
dispatch time fell. The native results establish that the short shared-host
comparison cannot isolate a repeatable 4B regression. Per-step logs and both
arm orders are in `recommended/throughput-native/`.

At 1,024 input tokens the Qwen3.6 MoE decode gap narrowed from 12.8% on the
initial eight-step screen to 6.6% over 16 steps. On the first pair, decode step
1 took 224 ms on the release and 356 ms on the port. Later steps averaged
74.3 and 78.7 ms. In reverse order the first step was 117 and 114 ms, and the
later means were 73.6 and 74.7 ms. The later-step result is consistent across
orders within 6%. Gemma E2B's initial 9.1% prefill dip did not repeat at 1,024
tokens.

`oflm bench` used the repository 1K story configuration and requested 32 output
tokens, with `--ctx-len 4096` and `--pmode default`. The engine token count differs
by tokenizer. The app's timing and the native engine's fixed-token workload have
different generation loops and are tracked separately.

| Model | Engine input tokens | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | 976 | 1,608.46 | 39.79 |
| Qwen3.5-2B | 976 | 560.04 | 11.96 |
| Qwen3.5-4B | 976 | 248.53 | 8.86 |
| Qwen3.5-9B | 976 | 139.94 | 5.97 |
| Granite 4.2 3B | 983 | 798.46 | 22.74 |
| Qwen3.6 MoE | 976 | 229.41 | 12.55 |
| GPT-OSS 20B (private registration) | 1,035 | 285.92 | 11.86 |
| Ternary Bonsai 2 27B (private registration) | 976 | 144.58 | 5.41 |
| Ternary Bonsai 2.5 27B (private registration) | 976 | 138.52 | 5.34 |

The Qwen3.5-4B result is 23.4% below the recorded Phlegm 1K prefill rate of 324.29
tokens/s and 20.3% below the 11.12 decode rate. An earlier OFLM run on the same
1K configuration reached 296.07 and 10.79, a gap of 8.7% and 3.0%. Background GPU
activity reached 98% during this phase. The recorded Phlegm run used a warmed
resident runtime and performance mode. These app runs establish the gap to
investigate. Both Bonsai app benchmarks also came in below the recorded Phlegm
ranges. The same-session native Bonsai 2 release and port rates agreed to 0.1%
on prefill and decode. The app benchmark uses a different prompt and generation
length than the native replay. The app prefill timer wraps the engine insert
call, and its decode timer wraps each forward call including conversion of
the logits to the app's BF16 view. Sampling is timed separately.
The app-side throughput gap needs an identical-input, warmed comparison on
a quiet host. Raw app logs and CSVs are in `recommended/throughput-app/` and
the two Bonsai `*-manual-retry/` directories.


### Phlegm context sweeps

Each cell lists prefill and decode in tok/s on Strix Halo. These are recorded
Phlegm runs on the selected Open Kernels benchmark bundles. Some bundles differ
from the ones used for the OFLM verification. The matching hashes are indicated
in the replay table below.

| Model | 512 | 1,024 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 666 / 54.3 | 639 / 44.8 | 521 / 33.0 | 434 / 21.4 |
| Qwen3.5 2B | 606 / 16.0 | 590 / 15.5 | 584 / 14.7 | 578 / 13.2 |
| Qwen3.5 4B | 303 / 11.4 | 324 / 11.1 | 334 / 10.9 | 337 / 10.6 |
| Qwen3.5 9B | 152 / 5.7 | 156 / 5.6 | 163 / 5.4 | 130 / 5.1 |
| Qwen3.6 MoE 35B-A3B | 223 / 13.5 | 277 / 13.1 | 313 / 12.5 | 332 / 11.4 |
| Gemma 4 E2B | 340 / 26.4 | 333 / 26.0 | 317 / 25.6 | 302 / 24.8 |
| Granite 4.2 3B | 993 / 23.7 | 718 / 22.9 | 581 / 21.6 | 478 / 19.3 |
| GPT-OSS 20B | 309 / 13.4 | 409 / 13.2 | 461 / 12.8 | 462 / 12.0 |
| Ternary Bonsai 2 27B | 193 / 6.7 | 209 / 6.6 | 216 / 6.5 | 217 / 6.3 |
| Ternary Bonsai 2.5 27B | 185 / 6.5 | 156 / 6.2 | 140 / 5.8 | 199 / 5.5 |
| Inkling 2 Mini | 351 / 11.4 | 439 / 11.1 | 481 / 10.8 | 489 / 10.6 |

The Gemma 4 E4B development sweep ranged from 100 to 109 prefill and 7.7 to
8.8 decode tok/s over 512 to 4,096 tokens. [Open Kernels model tracker](https://github.com/Cyronius/open-kernels/blob/main/RECOMMENDED_MODELS.md).

### Earlier benchmark replay

The port-backed Phlegm bridge replayed saved token IDs using the recorded
context capacity, prefill route, and output count, with 16 OpenMP threads,
one warm-up and one measured trial. The hashes identify which recent
Strix Halo measurements used the same GGUF and bundle. These are kernel-path
measurements through the bridge. NPU and GPU contention could vary between
the recorded runs and the replays. Rates are tokens per second.

| Model | Input / output tokens | GGUF and bundle hashes | Prefill, record → port | Decode, record → port |
| --- | ---: | --- | ---: | ---: |
| Qwen3-0.6B | 512 / 64 | GGUF and bundle | 665.63 → 550.65 | 54.33 → 49.83 |
| Qwen3.5-2B | 512 / 64 | GGUF and bundle | 605.70 → 547.50 | 16.01 → 13.80 |
| Qwen3.5-4B | 1,024 / 128 | GGUF and bundle | 324.29 → 305.72 | 11.12 → 9.70 |
| Qwen3.5-9B | 1,024 / 128 | GGUF only | 156.44 → 167.04 | 5.56 → 6.31 |
| Gemma 4 E2B | 1,024 / 128 | GGUF and bundle | 333.10 → 283.28 | 26.04 → 23.90 |
| Granite 4.2 3B | 512 / 64 | GGUF only | 993.41 → 834.18 | 23.67 → 20.21 |
| Qwen3.6 MoE | 1,024 / 128 | GGUF only | 276.87 → 278.28 | 13.09 → 13.40 |
| GPT-OSS 20B | 512 / 32 | GGUF and bundle | 309.34 → 262.01 | 13.38 → 12.05 |
| Ternary Bonsai 2 | 1,024 / 128 | GGUF and bundle | 208.79 → 184.25 | 6.58 → 5.76 |
| Ternary Bonsai 2.5 | 1,024 / 64 | GGUF only | 155.62 → 185.26 | 6.21 → 5.77 |

The source runs include the Phlegm development benchmarks on Open Kernels main
and the tagged Phlegm smoke runs. The replay replies and measurements are under
`recommended/historical/` in the verification workspace.

### Live replay with the original benchmark binary

The original Phlegm bridge was identified by the binary SHA-256 in the saved
reports. It and the port bridge used the same prompt IDs, weights, bundle, XRT,
16 host threads, and one warm-up per process. Each model was measured in both
orders. The GPU remained shared.

On Qwen3.5-4B the original binary measured 312.35 and 304.90 prefill tok/s
and 9.74 and 9.64 decode tok/s. The port measured 303.36 and 306.77 prefill
tok/s and 9.87 and 9.81 decode tok/s. Across the two orders, the port's
prefill was 1.2% slower and its decode was 1.5% faster. The same original
binary had measured 324.29 and 11.12 in the saved run. In the reverse-order
pair the sampled GPU utilization was a median 98% for both arms. The
matched engine rates agree within 2% for Qwen3.5-4B.

| Model | Original binary prefill / decode | Port prefill / decode | Prefill / decode change |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 308.62 / 9.69 | 305.06 / 9.84 | -1.2% / +1.5% |
| Gemma 4 E2B | 274.48 / 23.16 | 281.38 / 23.48 | +2.5% / +1.4% |
| Qwen3-0.6B | 546.48 / 47.73 | 531.17 / 47.59 | -2.8% / -0.3% |
| Qwen3.5-2B | 523.06 / 13.64 | 530.03 / 13.58 | +1.3% / -0.4% |

All four live comparisons were within 3% on each metric. Use these for the
relative engine comparison and retain the single historical runs as markers
for a quiet-host release benchmark. Arm logs and GPU samples are under
`recommended/historical-ab/`.

## OFLM side

The app adapter still needs to dispatch Gemma 4 to the imported text engine. The GGUF
installer needs MXFP4 and PQ2_0 acceptance tied to the engine and model family that can
load them. Model installation also needs to supply the published special-token
IDs in the format the app expects. This functional matrix leaves full-context,
independent model-quality,
production throughput, vision, and tool-calling acceptance for the relevant model
audits.
