#include "open_qwen36/gguf_file.hpp"
#include "open_whisper/resident/encoder.hpp"
#include "open_whisper/resident/frontend.hpp"
#include "open_whisper/resident/weights.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 6) {
        std::cerr << "usage: whisper-encoder-capture MODEL_DIR KERNEL_DIR CLIP.pcm ENCODER.f32 CROSS_KV.f32\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (bytes <= 0 || bytes > 2 * 480000 || bytes % 2 != 0)
            throw std::runtime_error("expected at most 30 seconds of mono 16 kHz PCM16");
        std::vector<int16_t> pcm(static_cast<size_t>(bytes) / 2);
        input.seekg(0);
        if (!input.read(reinterpret_cast<char *>(pcm.data()), bytes))
            throw std::runtime_error("reading PCM fixture");

        open_qwen36::GgufFile gguf(std::string(argv[1]) + "/model.gguf");
        ow::Frontend frontend(gguf);
        gguf.drop_pages();
        auto mel = frontend.log_mel(pcm.data(), static_cast<int>(pcm.size()));
        for (float &value : mel) {
            const uint32_t word = uint32_t{ow::bf16_rne(value)} << 16;
            std::memcpy(&value, &word, sizeof value);
        }
        ow::Encoder encoder(argv[1], argv[2]);
        encoder.encode(mel.data());
        auto write = [](const char *filename, const std::vector<float> &values) {
            std::ofstream output(filename, std::ios::binary);
            if (!output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float)))
                throw std::runtime_error(std::string("writing capture: ") + filename);
        };
        write(argv[4], encoder.enc_out());
        write(argv[5], encoder.xkv());
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
