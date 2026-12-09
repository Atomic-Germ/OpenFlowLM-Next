#include "open_qwen36/gguf_file.hpp"
#include "open_whisper/resident/decoder.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr,"usage: whisper-context-check MODEL.gguf CROSS_KV.f32 OUTPUT.f32 [KERNEL_DIR]\n");
        return 2;
    }
    open_qwen36::GgufFile weights(argv[1]);
    auto decoder = ow::Decoder::from_gguf(weights, argc == 5 ? argv[4] : "");
    using G = ow::DecoderGeometry;
    std::vector<float> memory(1500 * 10240);
    std::ifstream features(argv[2], std::ios::binary);
    if (!features.read(reinterpret_cast<char*>(memory.data()), memory.size() * sizeof(float))) return 3;
    decoder.set_encoder_output(memory.data());
    std::vector<float> scores(G::vocab_padded), first;
    std::ofstream output(argv[3], std::ios::binary);
    for (int pos = 0; pos < 448; ++pos) {
        int id = pos == 0 ? 50258 : 100 + ((pos * 131) % 20000);
        decoder.step(id, scores.data());
        if (decoder.position() != pos + 1 ||
            !std::all_of(scores.begin(), scores.begin() + G::vocab, [](float x){return std::isfinite(x);}) ||
            !std::all_of(scores.begin()+G::vocab, scores.end(), [](float x){return std::isinf(x) && x < 0;})) return 4;
        if (pos == 0) first = scores;
        if (pos == 0 || pos == 127 || pos == 255 || pos == 447)
            output.write(reinterpret_cast<char*>(scores.data()), G::vocab * sizeof(float));
    }
    std::printf("448 positions, embed %.3f norm %.3f linear %.3f attention %.3f gelu %.3f seconds\n",
        decoder.timers.embed, decoder.timers.layer_norm, decoder.timers.linear,
        decoder.timers.attention, decoder.timers.gelu);
    try { decoder.step(20, scores.data()); return 5; } catch (const std::runtime_error& e) {
        std::printf("449: %s\n", e.what());
    }
    decoder.clear_context();
    decoder.step(50258, scores.data());
    return scores == first && output.good() ? 0 : 6;
}
