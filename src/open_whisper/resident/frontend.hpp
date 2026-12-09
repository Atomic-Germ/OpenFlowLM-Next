#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <array>
#include <utility>
#include "npu_device.hpp"
#include "open_qwen36/gguf_file.hpp"

namespace ow {
// A Whisper Turbo encoder window from mono 16 kHz PCM, [128, 3000].
class Frontend {
public:
    explicit Frontend(const open_qwen36::GgufFile& gguf);
    std::vector<float> log_mel(const int16_t* pcm, size_t length) const;
    std::vector<uint16_t> tiled_dft_weights() const;
    std::vector<uint16_t> tiled_mel_weights() const;
private:
    std::vector<float> real_, imag_;
    std::array<std::vector<std::pair<int, float>>, 128> filters_;
};

// The stages share device buffers with each other and the encoder's Conv1.
class NpuFrontend {
public:
    NpuFrontend(npue::npu::Device& device, npue::npu::Design& encoder_gemm);
    void stage_weights(const Frontend& frontend);
    void run(const int16_t* pcm, size_t length, double& upload_seconds);

private:
    npue::npu::Design pcm_, gemm_, power_, maximum_, conv_input_;
    size_t mel_instr_ = 0, dft_weights_ = 0, mel_weights_ = 0;
};
}
