#include "frontend.hpp"
#include "host_ops.hpp"
#include "tensor.hpp"
#include "weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ow {
namespace {
constexpr int fft = 400, bins = fft / 2 + 1, bands = 128, frames = 3000;
constexpr double pi = 3.14159265358979323846;
constexpr int dft_k = 448, spectrum_stride = 256, rows = 3072, pcm_offset = 256;
constexpr int window_samples = 480000, pcm_buffer_samples = 491904, header_words = 16;
constexpr size_t dft_input = rows * 3 * dft_k * sizeof(uint16_t);
constexpr size_t dft_output = rows * 2 * spectrum_stride * sizeof(float);
constexpr size_t mel_input = rows * spectrum_stride * sizeof(uint16_t);
constexpr size_t mel_output = rows * spectrum_stride * sizeof(float);
constexpr size_t maxima = 256 * sizeof(float);
constexpr size_t conv_input = rows * 3 * bands * sizeof(uint16_t);

}
Frontend::Frontend(const open_qwen36::GgufFile& gguf) : real_(bins * fft), imag_(bins * fft) {
    const auto hann = tensor_f32(gguf, "frontend.window", {fft});
    const auto mel = tensor_f32(gguf, "frontend.mel_filterbank", {bins, bands});
    for (int k = 0; k < bins; ++k) {
        for (int n = 0; n < fft; ++n) {
            const double phase = 2 * pi * k * n / fft;
            real_[k * fft + n] = float(hann[n] * std::cos(phase));
            imag_[k * fft + n] = float(hann[n] * std::sin(phase));
        }
        for (int m = 0; m < bands; ++m) {
            const float weight = mel[m * bins + k];
            if (weight != 0) filters_[m].emplace_back(k, weight);
        }
    }
}

std::vector<float> Frontend::log_mel(const int16_t* pcm, size_t length) const {
    if (!length || length > 480000) throw std::invalid_argument("invalid Whisper window length");
    std::vector<float> mel(bands * frames, -10.f);
    const int active = std::min(frames, (int(length) + fft/2 + 159) / 160);
    #pragma omp parallel for num_threads(ow::omp_threads())
    for (int t = 0; t < active; ++t) {
        float frame[fft], power[bins];
        for (int n = 0; n < fft; ++n) {
            int idx = std::abs(t * 160 + n - fft/2);
            if (idx >= 480000) idx = 959998 - idx;
            frame[n] = size_t(idx) < length ? pcm[idx] / 32768.f : 0.f;
        }
        for (int k = 0; k < bins; ++k) {
            float r = 0, i = 0;
            for (int n = 0; n < fft; ++n) {
                r += frame[n] * real_[k * fft + n];
                i += frame[n] * imag_[k * fft + n];
            }
            power[k] = r*r + i*i;
        }
        for (int m = 0; m < bands; ++m) {
            float energy = 0;
            for (const auto& [k, weight] : filters_[m]) energy += weight * power[k];
            mel[m * frames + t] = std::log10(std::max(1e-10f, energy));
        }
    }
    const float floor = *std::max_element(mel.begin(), mel.end()) - 8.f;
    for (float& value : mel) value = (std::max(value, floor) + 4.f) / 4.f;
    return mel;
}

std::vector<uint16_t> Frontend::tiled_dft_weights() const {
    constexpr int n = 2 * spectrum_stride;
    std::vector<float> weights(3 * dft_k * n);
    for (int k = 0; k < bins; ++k) {
        for (int t = 0; t < fft; ++t) {
            const auto set = [&](int column, float coefficient) {
                const float high = from_bf16(to_bf16(coefficient));
                weights[t * n + column] = high;
                weights[(t + dft_k) * n + column] = high;
                weights[(t + 2 * dft_k) * n + column] = coefficient - high;
            };
            set(k, real_[k * fft + t]);
            set(k + spectrum_stride, imag_[k * fft + t]);
        }
    }
    return tile_b(weights.data(), 3 * dft_k, n, 64, 32, 8, 8);
}

std::vector<uint16_t> Frontend::tiled_mel_weights() const {
    std::vector<float> weights(spectrum_stride * spectrum_stride);
    for (int m = 0; m < bands; ++m)
        for (const auto& [k, weight] : filters_[m])
            weights[k * spectrum_stride + m] = weight;
    return tile_b(weights.data(), spectrum_stride, spectrum_stride, 64, 32, 8, 8);
}

NpuFrontend::NpuFrontend(npue::npu::Device& device, npue::npu::Design& encoder_gemm)
    : pcm_(device, {pcm_buffer_samples * sizeof(int16_t), header_words * sizeof(int32_t),
                    dft_input}, "frontend_pcm", "run"),
      gemm_(device, {dft_input, 3 * dft_k * 2 * spectrum_stride * sizeof(uint16_t),
                     dft_output}, "frontend_gemm", "dft"),
      power_(device, {dft_output, mel_input}, "frontend_power", "run"),
      maximum_(device, {mel_output, maxima}, "frontend_maximum", "run"),
      conv_input_(device, {mel_output, maxima, conv_input}, "frontend_conv_input", "run") {
    mel_instr_ = gemm_.load_instr({}, "mel");
    pcm_.bind(2, pcm_.stage_alias(2, gemm_, 0, 0, dft_input));
    power_.bind(0, power_.stage_alias(0, gemm_, 2, 0, dft_output));
    power_.bind(1, power_.stage_alias(1, gemm_, 0, 0, mel_input));
    maximum_.bind(0, maximum_.stage_alias(0, gemm_, 2, 0, mel_output));
    conv_input_.bind(0, conv_input_.stage_alias(0, gemm_, 2, 0, mel_output));
    conv_input_.bind(1, conv_input_.stage_alias(1, maximum_, 1, 0, maxima));
    conv_input_.bind(2, conv_input_.stage_alias(2, encoder_gemm, 0, 0, conv_input));
}

void NpuFrontend::stage_weights(const Frontend& frontend) {
    const auto dft = frontend.tiled_dft_weights();
    const auto mel = frontend.tiled_mel_weights();
    dft_weights_ = gemm_.stage(1, dft.data(), dft.size() * sizeof(uint16_t));
    mel_weights_ = gemm_.stage(1, mel.data(), mel.size() * sizeof(uint16_t));
}

void NpuFrontend::run(const int16_t* pcm, size_t length, double& upload_seconds) {
    using Clock = std::chrono::steady_clock;
    if (!length || length > window_samples || !dft_weights_ || !mel_weights_)
        throw std::invalid_argument("invalid or unstaged Whisper PCM window");
    const auto start = Clock::now();
    auto* samples = static_cast<int16_t*>(pcm_.host_ptr(0)) + pcm_offset;
    std::memcpy(samples, pcm, length * sizeof(int16_t));
    pcm_.sync_to_device(0, length * sizeof(int16_t), pcm_offset * sizeof(int16_t));
    auto* metadata = static_cast<int32_t*>(pcm_.host_ptr(1));
    std::fill_n(metadata, header_words, 0);
    metadata[0] = static_cast<int32_t>(length);
    pcm_.sync_to_device(1);
    upload_seconds += std::chrono::duration<double>(Clock::now() - start).count();

    pcm_.dispatch_only();
    gemm_.bind_instr(0);
    gemm_.bind(1, dft_weights_);
    gemm_.dispatch_only();
    power_.dispatch_only();
    gemm_.bind_instr(mel_instr_);
    gemm_.bind(1, mel_weights_);
    gemm_.dispatch_only();
    maximum_.dispatch_only();
    conv_input_.dispatch_only();
}
}
