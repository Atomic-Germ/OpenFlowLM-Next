#include "alignment.hpp"
#include "npu_adaptive.hpp"
#include "npu_alignment.hpp"
#include "npu_sampled.hpp"
#include "encoder.hpp"
#include "decoder.hpp"
#include "frontend.hpp"
#include "generation_hf.hpp"
#include "host_ops.hpp"
#include "resident_greedy.hpp"
#include "nlohmann/json.hpp"
#include "open_qwen36/gguf_file.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int vocab = 51866, padded_vocab = 51872, window = 480000;
float bf16(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    word = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000u;
    std::memcpy(&value, &word, sizeof(word));
    return value;
}

struct DecodeOptions {
    bool word_timestamps = false;
    double temperature = 0.0;
    int no_speech_token = -1;  // Present for adaptive decoding.
};

ow::NpuAdaptive::Decision window_decision(const std::vector<int>& generated, int eos,
                                         double mean_logprob, double no_speech_probability) {
    std::vector<int> tokens;
    std::copy_if(generated.begin(), generated.end(), std::back_inserter(tokens),
                 [eos](int id) { return id < eos; });
    const nlohmann::json window = {{"tokens", tokens}, {"mean_logprob", mean_logprob},
                                   {"no_speech_probability", no_speech_probability}};
    std::cout << "PHLEGM_WINDOW " << window.dump() << std::endl;
    std::string decision;
    if (!std::getline(std::cin, decision) ||
        (decision != "accept" && decision != "retry" && decision != "skip"))
        throw std::runtime_error("invalid Whisper fallback response");
    if (decision == "retry") return ow::NpuAdaptive::Decision::retry;
    if (decision == "skip") return ow::NpuAdaptive::Decision::skip;
    return ow::NpuAdaptive::Decision::accept;
}

nlohmann::json transcribe(ow::Encoder& encoder, ow::Decoder* decoder,
        ow::ResidentGreedyDecoder* resident, ow::NpuSampledDecoder* sampled,
        ow::NpuWordAlignment* device_alignment,
        const ow::Frontend& frontend, const whisper_hf::GenerationConfig& config, const std::vector<int16_t>& pcm,
        const std::string& language, const std::vector<int>& prompt, const DecodeOptions& options) {
    using Clock = std::chrono::steady_clock;
    auto seconds = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const auto request_start = Clock::now();
    using Geometry = ow::DecoderGeometry;
    const auto& heads = config.alignment_heads;
    const bool word_timestamps = options.word_timestamps;
    const bool adaptive = options.no_speech_token >= 0;
    const bool use_resident = resident &&
        (language != "auto" || resident->supports_auto_language()) &&
        (prompt.empty() || resident->supports_prompt()) &&
        (!word_timestamps || resident->supports_alignment()) && !adaptive && options.temperature == 0.0;
    const bool use_sampled = sampled && (adaptive || options.temperature > 0.0) &&
        (!word_timestamps || (sampled->supports_alignment() && device_alignment));
    auto* device_adaptive = use_sampled ? sampled->adaptive() : nullptr;
    const bool device_cross_cache = use_sampled ? sampled->device_cross_cache()
                                                : use_resident && resident->device_cross_cache();
    const bool device_frontend = encoder.device_frontend();
    const bool use_device_alignment = (use_resident || use_sampled) && word_timestamps && device_alignment;
    const bool direct_alignment_capture = use_device_alignment &&
        (use_sampled ? sampled->device_alignment_capture() : resident->device_alignment_capture());
    if (!decoder && ((!use_resident && !use_sampled) || !device_frontend || !device_cross_cache ||
                     (word_timestamps && !direct_alignment_capture)))
        throw std::runtime_error("resident Whisper package cannot run this request entirely on the device");
    if (use_resident) resident->timings = {};
    if (use_sampled) sampled->begin_request();
    if (use_device_alignment) device_alignment->timings = {};
    if (word_timestamps && (heads.empty() || heads.size() > Geometry::n_layers * Geometry::n_heads ||
        std::any_of(heads.begin(), heads.end(), [](const auto& head) {
            return head.first < 0 || head.first >= Geometry::n_layers ||
                   head.second < 0 || head.second >= Geometry::n_heads;
        }))) {
        throw std::runtime_error("Whisper word timestamps require valid decoder alignment heads");
    }
    encoder.timers = {};
    if (decoder) decoder->timers = {};
    const auto device_begin = decoder ? decoder->device_stats() : ow::DecoderDeviceStats{};
    double mel_seconds = 0, gather_seconds = 0, token_seconds = 0, alignment_seconds = 0;
    int windows = 0;
    int silent_windows = 0;
    int no_speech_windows = 0;
    int retries = 0;
    int device_decisions = 0, host_decisions = 0;
    size_t device_piece_records = 0;
    double adaptive_policy_seconds = 0.0;
    std::optional<std::mt19937> rng;
    int lang = language == "auto" ? -1 : config.lang_to_id.at("<|" + language + "|>");
    const auto lang_ids = config.lang_ids();
    whisper_hf::WhisperTimestampProcessor timestamps(config.no_timestamps_token_id, config.eos_token_id,
        config.has_max_initial_timestamp_index, config.max_initial_timestamp_index);
    std::vector<float> logits(padded_vocab);
    std::vector<int> text;
    std::vector<ow::TokenTiming> token_timings;
    auto segments = nlohmann::json::array();
    auto step = [&](int id, const ow::DecoderAlignment* alignment = nullptr) {
        decoder->step(id, logits.data(), alignment);
        for (int i = 0; i < vocab; ++i) logits[i] = bf16(logits[i]);
    };
    for (size_t offset = 0; offset < pcm.size();) {
        const int count = static_cast<int>(std::min<size_t>(window, pcm.size() - offset));
        const int16_t* samples = pcm.data() + offset;
        if (std::all_of(samples, samples + count, [](int16_t sample) { return sample == 0; })) {
            ++silent_windows;
            offset += count;
            continue;
        }
        ++windows;
        auto start = Clock::now();
        if (device_cross_cache) {
            if (use_sampled) sampled->begin_device_window();
            else resident->begin_device_window(lang);
            gather_seconds += seconds(start);
        }
        if (device_frontend) {
            encoder.encode_pcm(samples, count, device_cross_cache);
        } else {
            start = Clock::now();
            auto mel = frontend.log_mel(samples, count);
            for (auto& value : mel) value = bf16(value);
            mel_seconds += seconds(start);
            encoder.encode(mel.data(), {}, device_cross_cache);
        }
        start = Clock::now();
        if (use_sampled) {
            if (!device_cross_cache) sampled->begin_window(encoder.xkv());
        } else if (use_resident) {
            if (!device_cross_cache) resident->begin_window(encoder.xkv(), lang);
        } else {
            decoder->set_encoder_output(encoder.xkv().data());
            decoder->clear_context();
        }
        gather_seconds += seconds(start);
        start = Clock::now();
        const size_t frames = (static_cast<size_t>(count) + 319) / 320;
        const size_t alignment_stride = use_device_alignment ? ow::NpuWordAlignment::padded_frames : frames;
        const size_t row_size = word_timestamps ? alignment_stride * heads.size() : 0;
        std::vector<float> alignment_row(use_resident || use_sampled ? 0 : row_size), text_attention;
        const ow::DecoderAlignment capture{heads, frames, alignment_row.data()};
        const auto* capture_requested = word_timestamps ? &capture : nullptr;
        std::vector<int> generated;
        if (use_resident) {
            auto* alignment = word_timestamps ? &text_attention : nullptr;
            generated = windows == 1 ? resident->generate(prompt, alignment, frames, use_device_alignment)
                                     : resident->generate({}, alignment, frames, use_device_alignment);
        }
        if (use_resident && lang < 0) lang = resident->language();
        bool skip_window = false;
        const int attempts = use_resident ? 0 : (adaptive ? 6 : 1);
        for (int attempt = 0; attempt < attempts; ++attempt) {
            if (attempt > 0) {
                ++retries;
                if (!use_sampled) decoder->clear_context();
                generated.clear();
                text_attention.clear();
            }
            const double temperature = adaptive ? attempt / 5.0 : options.temperature;
            if (!use_sampled && temperature > 0.0 && !rng) rng.emplace(std::random_device{}());
            double logprob_sum = 0.0, no_speech = 0.0;
            std::vector<float> sampled_logprobs;
            ow::NpuAdaptive::PieceSpan pieces;
            if (use_sampled) {
                const std::vector<int> no_prompt;
                auto sequence = sampled->generate(windows == 1 ? prompt : no_prompt, lang,
                    options.no_speech_token, temperature,
                    word_timestamps ? &text_attention : nullptr);
                generated = std::move(sequence.tokens);
                sampled_logprobs = std::move(sequence.logprobs);
                no_speech = sequence.no_speech;
                pieces = sequence.pieces;
            } else {
                if (windows == 1 && !prompt.empty()) {
                    if (lang < 0) {
                        // Language detection scores SOT before prompt conditioning.
                        step(config.decoder_start_token_id);
                        lang = whisper_hf::detect_language(logits, lang_ids, vocab);
                        decoder->clear_context();
                    }
                    step(config.prev_sot_token_id);
                    for (int token : prompt) step(token);
                }
                step(config.decoder_start_token_id);
                if (lang < 0) lang = whisper_hf::detect_language(logits, lang_ids, vocab);
                no_speech = adaptive ? std::exp(
                    whisper_hf::log_probability(logits, vocab, options.no_speech_token)) : 0.0;
                step(lang);
                step(config.task_to_id.at("transcribe"), capture_requested);
                for (int pos = decoder->position(); pos < config.max_length; ++pos) {
                    whisper_hf::apply_suppress_tokens_at_begin(logits, config.begin_suppress_tokens, generated.empty(), vocab);
                    whisper_hf::apply_suppress_tokens(logits, config.suppress_tokens, vocab);
                    timestamps.apply(logits, generated, vocab);
                    const int token = temperature > 0.0
                        ? whisper_hf::sample_token(logits, vocab, temperature,
                                                  std::generate_canonical<double, 53>(*rng))
                        : whisper_hf::argmax(logits, vocab);
                    if (adaptive) logprob_sum += whisper_hf::log_probability(logits, vocab, token);
                    generated.push_back(token);
                    if (word_timestamps && token < config.eos_token_id)
                        text_attention.insert(text_attention.end(), alignment_row.begin(), alignment_row.end());
                    if (token == config.eos_token_id || pos + 1 == config.max_length) break;
                    step(token, capture_requested);
                }
            }
            if (!adaptive) break;
            const auto policy_start = Clock::now();
            std::optional<ow::NpuAdaptive::Decision> decision;
            if (device_adaptive) {
                decision = device_adaptive->decide(generated, sampled_logprobs, static_cast<float>(no_speech), pieces);
            }
            if (decision) {
                ++device_decisions;
                device_piece_records += pieces.count;
            } else {
                if (use_sampled) logprob_sum = std::accumulate(sampled_logprobs.begin(), sampled_logprobs.end(), 0.0);
                const size_t length = generated.size() + (generated.back() != config.eos_token_id);
                decision = window_decision(generated, config.eos_token_id, logprob_sum / length, no_speech);
                ++host_decisions;
            }
            adaptive_policy_seconds += seconds(policy_start);
            skip_window = *decision == ow::NpuAdaptive::Decision::skip;
            if (*decision != ow::NpuAdaptive::Decision::retry) break;
        }
        token_seconds += seconds(start);
        if (skip_window) {
            ++no_speech_windows;
            offset += count;
            continue;
        }
        // A trace preserves timestamp tokens and window boundaries for offline
        // drafter comparisons. Ordinary requests do not log token sequences.
        if (const char* trace = std::getenv("PHLEGM_WHISPER_TRACE_TOKENS"); trace && std::string(trace) == "1") {
            std::cerr << "whisper_decode_tokens";
            for (int token : generated) std::cerr << ' ' << token;
            std::cerr << '\n';
        }
        int advance = count;
        size_t keep = generated.size();
        if (offset + count < pcm.size()) {
            int seek = whisper_hf::compute_segment_offset_samples(generated, config.timestamp_begin(), config.eos_token_id, count);
            if (seek > 0 && seek < count) {
                advance = seek;
                // Only closed segments precede the overlap with the next window.
                for (size_t i = 1; i < generated.size(); ++i)
                    if (generated[i-1] >= config.timestamp_begin() && generated[i] >= config.timestamp_begin()) keep = i;
            }
        }
        const size_t window_text_begin = text.size();
        size_t begin_sample = offset, begin_token = window_text_begin;
        auto finish_segment = [&](size_t end_sample) {
            if (text.size() > begin_token) {
                segments.push_back({{"begin_sample", begin_sample}, {"end_sample", end_sample},
                                    {"begin_token", begin_token}, {"end_token", text.size()}});
                if (word_timestamps) {
                    const auto alignment_start = Clock::now();
                    const size_t first_row = begin_token - window_text_begin;
                    const auto* attention = direct_alignment_capture ? nullptr :
                        text_attention.data() + first_row * row_size;
                    const auto begin = pcm.begin() + begin_sample;
                    const auto end = pcm.begin() + end_sample;
                    const auto nonzero = [](int16_t sample) { return sample != 0; };
                    const auto first_sound = std::find_if(begin, end, nonzero);
                    const auto last_sound = std::find_if(std::make_reverse_iterator(end),
                        std::make_reverse_iterator(first_sound), nonzero).base();
                    const size_t alignment_begin = first_sound == end ? begin_sample : first_sound - pcm.begin();
                    const size_t alignment_end = first_sound == end ? end_sample : last_sound - pcm.begin();
                    const auto timing = direct_alignment_capture
                        ? device_alignment->align_device(first_row, text.size() - begin_token, frames,
                                                         alignment_begin - offset, alignment_end - offset)
                        : use_device_alignment
                        ? device_alignment->align(attention, text.size() - begin_token, frames,
                                                  alignment_begin - offset, alignment_end - offset)
                        : ow::align_tokens(attention, text.size() - begin_token, heads.size(), frames,
                                           alignment_begin - offset, alignment_end - offset);
                    for (const auto& span : timing)
                        token_timings.push_back({offset + span[0], offset + span[1]});
                    alignment_seconds += seconds(alignment_start);
                }
            }
            begin_token = text.size();
            begin_sample = end_sample;
        };
        for (size_t i = 0; i < keep; ++i) {
            const int id = generated[i];
            if (id < config.eos_token_id) text.push_back(id);
            else if (id >= config.timestamp_begin()) {
                const int sample = std::min(advance, (id - config.timestamp_begin()) * 320);
                finish_segment(offset + sample);
            }
        }
        finish_segment(offset + advance);
        offset += advance;
    }
    const auto& e = encoder.timers;
    const auto d = decoder ? decoder->timers : ow::DecoderTimers{};
    const auto device_end = decoder ? decoder->device_stats() : ow::DecoderDeviceStats{};
    const auto dispatch_stats = [](const ow::DecoderDispatchStats& first, const ow::DecoderDispatchStats& last) {
        return nlohmann::json{{"runs", last.runs - first.runs}, {"submit_s", last.submit_s - first.submit_s},
                              {"wait_s", last.wait_s - first.wait_s}};
    };
    auto gemm_streams = nlohmann::json::object();
    for (size_t i = 0; i < static_cast<size_t>(ow::Op::Count); ++i) {
        const auto op = static_cast<ow::Op>(i);
        const char *name = encoder.shared_native_ffn() && op == ow::Op::Fc1 ? "ffn" : ow::op_name(op);
        gemm_streams[name] = e.npu_disp_op[i];
    }
    nlohmann::json profile = {
        {"audio_samples", pcm.size()}, {"windows", windows}, {"worker_s", seconds(request_start)},
        {"silent_windows", silent_windows}, {"prompt_tokens", windows > 0 ? prompt.size() : 0},
        {"no_speech_windows", no_speech_windows}, {"temperature_retries", retries},
        {"adaptive_device_decisions", device_decisions}, {"adaptive_host_decisions", host_decisions},
        {"adaptive_device_piece_records", device_piece_records},
        {"adaptive_resident_scores", device_adaptive && device_adaptive->resident_scores()},
        {"adaptive_policy_s", adaptive_policy_seconds},
        {"alignment_s", alignment_seconds},
        {"mapped_gemm_input", encoder.mapped_gemm_input()},
        {"encoder_fused_fc1", encoder.fused_fc1()},
        {"encoder_device_attention", encoder.device_attention()}, {"encoder_fused_qkv", encoder.fused_qkv()},
        {"encoder_qkv_native_weights", encoder.qkv_native_weights()},
        {"encoder_packed_qk_attention", encoder.packed_qk_attention()},
        {"encoder_fc1_native_operands", encoder.fc1_native_operands()},
        {"encoder_native_ffn_handoff", encoder.native_ffn_handoff()},
        {"encoder_shared_native_ffn", encoder.shared_native_ffn()},
        {"fa_device_pack_s", e.fa_phases.device_pack},
        {"device_cross_cache", device_cross_cache}, {"device_cross_cache_s", e.cross_cache},
        {"encoder_device_frontend", device_frontend}, {"encoder_frontend_s", e.npu_frontend},
        {"encoder_device_stem", encoder.device_stem()}, {"encoder_stem_s", e.encoder_stem},
        {"encoder_resident_norm", encoder.resident_norm()}, {"encoder_norm_s", e.encoder_norm},
        {"encoder_configure_runs", e.configuration.runs},
        {"encoder_configure_s", e.configuration.seconds},
        {"encoder_configure_batched_runs", e.configuration.batched_runs},
        {"encoder_layer_runlists", e.configuration.layer_batches},
        {"encoder_layer_runlist_s", e.configuration.layer_batch_seconds},
        {"host_threads", ow::omp_threads()},
        {"mel_s", mel_seconds}, {"encoder_s", e.total}, {"im2col_s", e.im2col},
        {"bf16_s", e.bf16}, {"norm_s", e.layer_norm}, {"gelu_s", e.gelu},
        {"bias_s", e.bias}, {"residual_s", e.residual}, {"attention_s", e.attention},
        {"fa_repack_s", e.fa_phases.repack}, {"fa_dispatch_s", e.fa_phases.dispatch},
        {"fa_scatter_s", e.fa_phases.scatter}, {"gemm_in_s", e.npu_in},
        {"gemm_stream_s", std::move(gemm_streams)}, {"gemm_out_s", e.npu_out},
        {"decoder_route", use_resident ? "resident_greedy" : use_sampled ? "resident_sampled" : "standard"},
        {"gather_s", gather_seconds}, {"decoder_s", token_seconds}, {"decoder_steps", d.steps},
        {"decoder_model_s", d.total}, {"decoder_token_processing_s", std::max(0.0, token_seconds - d.total)},
        {"decoder_embed_s", d.embed}, {"decoder_norm_s", d.layer_norm}, {"decoder_gelu_s", d.gelu},
        {"decoder_linear_s", d.linear}, {"decoder_head_s", d.linear_head},
        {"decoder_self_qkv_s", d.linear_self_qkv}, {"decoder_self_out_s", d.linear_self_out},
        {"decoder_cross_q_s", d.linear_cross_q}, {"decoder_cross_out_s", d.linear_cross_out},
        {"decoder_ffn_up_s", d.linear_fc1}, {"decoder_ffn_down_s", d.linear_fc2},
        {"decoder_ffn_backend", decoder && decoder->npu_ffn() ? "npu" : "host"},
        {"decoder_projection_backend", decoder && decoder->npu_attention_projections() ? "npu" : "host"},
        {"decoder_shared_context", decoder && decoder->shared_decoder_context()},
        {"decoder_device_dispatch", {{"head", dispatch_stats(device_begin.head, device_end.head)},
                                     {"ffn", dispatch_stats(device_begin.ffn, device_end.ffn)},
                                     {"projections", dispatch_stats(device_begin.shared_projections,
                                                                    device_end.shared_projections)},
                                     {"attention", dispatch_stats(device_begin.attention, device_end.attention)}}},
        {"decoder_head_backend", decoder ? ow::to_string(decoder->head_precision()) : "npu"},
        {"decoder_attention_s", d.attention}, {"decoder_self_attention_s", d.attention_self},
        {"decoder_cross_attention_s", d.attention_cross},
        {"decoder_cross_attention_backend", decoder && decoder->npu_cross_attention() ? "npu" : "host"},
        {"decoder_self_attention_backend", decoder && decoder->npu_self_attention() ? "npu" : "host"},
    };
    if (use_resident) {
        const auto& t = resident->timings;
        profile["decoder_steps"] = t.steps;
        profile["decoder_prompt_steps"] = t.prompt_steps;
        profile["decoder_prompt_dispatch_s"] = t.prompt_dispatch;
        profile["decoder_model_s"] = t.dispatch;
        profile["decoder_token_processing_s"] = std::max(0.0, token_seconds - t.dispatch);
        profile["decoder_token_readback_s"] = t.readback;
        profile["decoder_token_readback_retries"] = t.readback_retries;
        profile["decoder_embedding_repairs"] = t.embedding_repairs;
        profile["decoder_embedding_repair_s"] = t.embedding_repair;
        profile["decoder_alignment_readback_s"] = t.alignment_readback;
        profile["decoder_alignment_softmax_s"] = t.alignment_softmax;
        profile["decoder_head_backend"] = "npu_resident";
        profile["decoder_ffn_backend"] = "npu";
        profile["decoder_projection_backend"] = "npu";
        profile["decoder_cross_attention_backend"] = "npu";
        profile["decoder_self_attention_backend"] = "npu";
        profile["decoder_shared_context"] = true;
        profile["decoder_device_dispatch"] = {{"resident", {{"runs", t.steps + t.embedding_repairs},
                                                              {"elapsed_s", t.dispatch}}}};
    }
    if (use_sampled) {
        const auto& timing = sampled->timings;
        const double model = timing.embedding + timing.dense + timing.selection;
        const auto configuration = sampled->configuration();
        profile["decoder_configure_runs"] = configuration.runs;
        profile["decoder_configure_s"] = configuration.seconds;
        profile["decoder_steps"] = timing.steps;
        profile["decoder_model_s"] = model;
        profile["decoder_token_processing_s"] = std::max(0.0, token_seconds - model);
        profile["decoder_token_readback_s"] = timing.readback;
        profile["decoder_embed_s"] = timing.embedding;
        profile["decoder_body_and_head_s"] = timing.dense;
        profile["decoder_fused_sampling"] = sampled->fused_sampling();
        profile["decoder_device_draws"] = timing.device_draws;
        profile["decoder_host_draws"] = timing.host_draws;
        profile["decoder_cache_header_uploads"] = timing.cache_header_uploads;
        profile["decoder_policy_uploads"] = timing.policy_uploads;
        profile["decoder_resident_embedding"] = sampled->resident_embedding();
        profile["decoder_device_embedding_steps"] = timing.device_embedding_steps;
        profile["decoder_paired_dispatches"] = timing.paired_dispatches;
        profile["decoder_discarded_steps"] = timing.discarded_steps;
        profile["decoder_capture_copies"] = timing.capture_copies;
        profile["decoder_alignment_readback_s"] = timing.alignment_readback;
        profile["decoder_selection_s"] = timing.selection;
        profile["decoder_head_backend"] = "npu_dense_q6_k";
        profile["decoder_ffn_backend"] = "npu";
        profile["decoder_projection_backend"] = "npu";
        profile["decoder_cross_attention_backend"] = "npu";
        profile["decoder_self_attention_backend"] = "npu";
        profile["decoder_shared_context"] = true;
        profile["decoder_device_dispatch"] = {
            {"embedding", {{"runs", sampled->resident_embedding() ? timing.piece_flushes : timing.steps},
                           {"elapsed_s", timing.embedding}}},
            {"dense", {{"runs", timing.steps}, {"elapsed_s", timing.dense}}},
            {"selection", {{"runs", sampled->fused_sampling() ? 0 : timing.selections},
                           {"elapsed_s", timing.selection}}}
        };
    }
    if (word_timestamps) profile["alignment_backend"] = use_device_alignment ? "npu" : "host";
    if (use_device_alignment) {
        const auto& timing = device_alignment->timings;
        profile["alignment_device_capture"] = direct_alignment_capture;
        profile["alignment_device_diagonals"] = device_alignment->device_diagonals();
        profile["alignment_device_s"] = timing.compute;
        profile["alignment_packing_s"] = timing.packing;
        profile["alignment_device_segments"] = timing.segments;
    }
    std::cerr << "whisper windows=" << windows << " mel_s=" << mel_seconds
        << " encoder_s=" << e.total << " im2col_s=" << e.im2col << " bf16_s=" << e.bf16
        << " norm_s=" << e.layer_norm << " gelu_s=" << e.gelu << " bias_s=" << e.bias
        << " residual_s=" << e.residual << " attention_s=" << e.attention
        << " gemm_in_s=" << e.npu_in << " gemm_dispatch_s=" << std::accumulate(std::begin(e.npu_disp_op), std::end(e.npu_disp_op), 0.0)
        << " encoder_norm_s=" << e.encoder_norm << " gemm_out_s=" << e.npu_out << " gather_s=" << gather_seconds
        << " decoder_s=" << token_seconds << " decoder_steps=" << (use_resident ? resident->timings.steps : use_sampled ? sampled->timings.steps : d.steps)
        << " decoder_linear_s=" << d.linear << " decoder_attention_s=" << d.attention
        << " temperature_retries=" << retries << " no_speech_windows=" << no_speech_windows << '\n';
    nlohmann::json result = {{"tokens", std::move(text)}, {"segments", std::move(segments)},
                             {"profile", std::move(profile)}};
    for (const auto& [name, token] : config.lang_to_id)
        if (token == lang && name.size() > 4 && name.compare(0, 2, "<|") == 0 &&
            name.compare(name.size() - 2, 2, "|>") == 0) {
            result["language"] = name.substr(2, name.size() - 4);
            break;
        }
    if (word_timestamps) result["token_timings"] = std::move(token_timings);
    return result;
}
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: phlegm-whisper-worker MODEL_DIR KERNEL_DIR\n"; return 2; }
    try {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        const std::string dir(argv[1]);
        auto config = whisper_hf::GenerationConfig::load(dir);
        config.validate(vocab);
        if (config.max_length != 448) throw std::runtime_error("Whisper Turbo requires 448 decoder positions");
        open_qwen36::GgufFile gguf(dir + "/model.gguf");
        ow::Frontend frontend(gguf);
        const auto kernels = ow::KernelSet::resolve_dir(argv[2], dir);
        const std::filesystem::path kernel_dir(kernels);
        std::ifstream marker_file(kernel_dir / "whisper_kernels.json");
        const auto marker = nlohmann::json::parse(marker_file);
        const auto package = marker.value("resident_decoder", std::string());
        if (!package.empty() && package != "guarded_v1")
            throw std::runtime_error("unknown Whisper resident decoder package " + package);

        std::optional<ow::Decoder> decoder;
        if (package.empty()) decoder.emplace(ow::Decoder::from_gguf(gguf, kernels));
        gguf.drop_pages();
        ow::Encoder encoder(dir, kernels, ow::Encoder::TiledWeights::ReleaseAfterStaging, !package.empty());
        encoder.stage_frontend(frontend);
        std::optional<ow::ResidentGreedyDecoder> resident;
        std::optional<ow::NpuSampledDecoder> sampled;
        std::optional<ow::NpuWordAlignment> device_alignment;

        const auto asset = [&](const char* variable, const char* name) -> std::filesystem::path {
            if (const char* value = std::getenv(variable); value && *value) return value;
            return package.empty() ? std::filesystem::path{} : kernel_dir / "resident" / name;
        };
        const auto bundle = asset("OW_RESIDENT_GREEDY_DIR", "greedy");
        if (!bundle.empty()) {
            resident.emplace(bundle, std::filesystem::path(dir) / "model.gguf", config);
            resident->share_cross_cache(encoder);
        }
        const auto sampler_elf = asset("OW_SAMPLING_ELF", "probability.elf");
        if (!sampler_elf.empty()) {
            if (!resident)
                throw std::runtime_error("OW_SAMPLING_ELF requires a resident Whisper decoder bundle");
            sampled.emplace(sampler_elf, bundle, std::filesystem::path(dir) / "tokenizer.json", config);
            sampled->share_cross_cache(encoder);
        }
        const auto alignment_elf = asset("OW_ALIGNMENT_ELF", "alignment.elf");
        if (!alignment_elf.empty()) {
            if ((!resident || !resident->supports_alignment()) && (!sampled || !sampled->supports_alignment()))
                throw std::runtime_error("the Whisper aligner requires a decoder image with score capture");
            device_alignment.emplace(alignment_elf);
            if (resident) resident->attach_alignment(*device_alignment);
            if (sampled) sampled->attach_alignment(*device_alignment);
        }
        if (!package.empty() &&
            (!encoder.device_frontend() || !encoder.device_attention() || !encoder.fused_qkv() ||
             !resident->supports_auto_language() || !resident->supports_prompt() || !resident->device_cross_cache() ||
             !resident->device_alignment_capture() || !sampled->device_cross_cache() ||
             !sampled->fused_sampling() || !sampled->resident_embedding() || !sampled->device_alignment_capture() ||
             !device_alignment->device_diagonals()))
            throw std::runtime_error("resident Whisper package requires the device encoder, both decoders and device alignment");
        std::cout << "PHLEGM_READY" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            size_t count;
            std::string language;
            std::istringstream header(line);
            if (!(header >> count >> language) || !count || count > 16000 * 3600)
                throw std::runtime_error("invalid Whisper worker frame");
            std::vector<int> prompt;
            DecodeOptions options;
            bool temperature_set = false;
            for (std::string field; header >> field;) {
                if (field == "align" && !options.word_timestamps) {
                    options.word_timestamps = true;
                    continue;
                }
                if (field.compare(0, 5, "temp=") == 0 && !temperature_set) {
                    const auto end = field.data() + field.size();
                    const auto parsed = std::from_chars(field.data() + 5, end, options.temperature);
                    if (parsed.ec != std::errc{} || parsed.ptr != end ||
                        !(options.temperature >= 0.0 && options.temperature <= 1.0))
                        throw std::runtime_error("invalid Whisper temperature");
                    temperature_set = true;
                    continue;
                }
                if (field.compare(0, 9, "nospeech=") == 0 && options.no_speech_token < 0) {
                    const auto end = field.data() + field.size();
                    const auto parsed = std::from_chars(field.data() + 9, end, options.no_speech_token);
                    if (parsed.ec != std::errc{} || parsed.ptr != end ||
                        options.no_speech_token <= config.eos_token_id || options.no_speech_token >= config.timestamp_begin())
                        throw std::runtime_error("invalid Whisper no-speech token");
                    continue;
                }
                int id = -1;
                const auto end = field.data() + field.size();
                const auto parsed = std::from_chars(field.data(), end, id);
                if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0 || id >= config.eos_token_id ||
                    prompt.size() >= static_cast<size_t>(config.max_length / 2 - 1) || config.prev_sot_token_id < 0)
                    throw std::runtime_error("invalid Whisper prompt token sequence");
                prompt.push_back(id);
            }
            if ((temperature_set && options.temperature == 0.0) != (options.no_speech_token >= 0))
                throw std::runtime_error("Whisper adaptive temperature requires a no-speech token");
            std::vector<int16_t> pcm(count);
            if (!std::cin.read(reinterpret_cast<char*>(pcm.data()), pcm.size() * sizeof(int16_t)))
                throw std::runtime_error("truncated Whisper worker frame");
            auto result = transcribe(encoder, decoder ? &*decoder : nullptr, resident ? &*resident : nullptr,
                                     sampled ? &*sampled : nullptr, device_alignment ? &*device_alignment : nullptr,
                                     frontend, config, pcm, language, prompt, options);
            std::cout << "PHLEGM_RESULT " << result.dump() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        std::cout << "PHLEGM_ERROR " << e.what() << std::endl;
        return 1;
    }
}
