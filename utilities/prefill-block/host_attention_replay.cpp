// CPU-only behavioral replay of the native host attention boundary.
#include "open_qwen36/block_host.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using open_qwen36::host::AttnGeom;
using open_qwen36::host::attention_block;

struct Fixture {
    AttnGeom g;
    std::vector<float> q, gate, k, v, qn, kn, expected;
    std::vector<double> freq;
    std::vector<uint16_t> kv, appended;

    size_t stride() const { return (g.kv_pair ? 4 : 2) * g.kvh * g.hd; }
};

template<class T>
void read(std::istream& f, T* data, size_t count) {
    if (count && !f.read(reinterpret_cast<char*>(data), count * sizeof(T)))
        throw std::runtime_error("incomplete fixture");
}

template<class T>
void read(std::istream& f, std::vector<T>& data, size_t count) {
    data.resize(count);
    read(f, data.data(), count);
}

Fixture load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    Fixture x;
    uint64_t shape[9];
    read(f, shape, 9);
    if (shape[0] != 256 || !shape[1] || shape[1] > 256 || shape[2] != 24 || shape[3] != 4 ||
        shape[4] != 256 || shape[5] != 64 || shape[6] > 4096 || shape[7] > 1 || shape[8] != 1)
        throw std::runtime_error("unexpected production fixture geometry");
    x.g = {shape[0], shape[1], shape[2], shape[3], shape[4], shape[5], shape[6], 0., shape[7] != 0, true};
    read(f, &x.g.eps, 1);
    const size_t q = x.g.T * x.g.nh * x.g.hd, kv = x.g.T * x.g.kvh * x.g.hd;
    read(f, x.q, q); read(f, x.gate, q);
    read(f, x.k, kv); read(f, x.v, kv);
    read(f, x.qn, x.g.hd); read(f, x.kn, x.g.hd); read(f, x.freq, x.g.rot / 2);
    read(f, x.kv, x.g.pos0 * x.stride()); read(f, x.expected, q);
    read(f, x.appended, x.g.t_real * x.stride());
    if (f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing fixture data");
    return x;
}

Fixture boundary(size_t position, size_t real, size_t dim) {
    Fixture x;
    x.g = {32, real, 6, 2, dim, 16, position, 1e-6, false, true};
    std::mt19937 rng(1739);
    auto fill = [&](auto& data, size_t n) {
        data.resize(n);
        for (auto& v : data) v = std::ldexp(float(int(rng() % 8192) - 4096), -int(rng() % 22));
    };
    fill(x.q, x.g.T * x.g.nh * dim); fill(x.gate, x.q.size());
    fill(x.k, x.g.T * x.g.kvh * dim); fill(x.v, x.k.size());
    fill(x.qn, dim); fill(x.kn, dim);
    x.freq.assign(x.g.rot/2, .03);
    // Use real paired cache rows from an earlier call, not arbitrary BF16 bit patterns.
    if (position) {
        Fixture prefix = boundary(0, position, dim);
        x.kv.resize(position * x.stride());
        std::vector<float> out(prefix.q.size());
        attention_block(prefix.g, prefix.q.data(), prefix.k.data(), prefix.v.data(), prefix.gate.data(),
                        prefix.qn.data(), prefix.kn.data(), prefix.freq.data(), x.kv.data(), x.stride(), out.data());
    }
    return x;
}

template<class T>
void exact(const T* a, const T* b, size_t count, const char* message) {
    if (count && std::memcmp(a, b, count * sizeof(T))) throw std::runtime_error(message);
}

struct Result {
    std::vector<float> out;
    std::vector<uint16_t> kv;
    double milliseconds;
};

Result run(const Fixture& x, bool avx2) {
    Result y{std::vector<float>(x.q.size()), x.kv, 0.};
    y.kv.resize((x.g.pos0 + x.g.T) * x.stride(), 0xaa55);
    auto g = x.g;
    g.avx2_scores = avx2;
    const auto start = std::chrono::steady_clock::now();
    attention_block(g, x.q.data(), x.k.data(), x.v.data(), x.gate.data(), x.qn.data(), x.kn.data(),
                    x.freq.data(), y.kv.data(), x.stride(), y.out.data());
    y.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return y;
}

void audit(const Fixture& x) {
    auto control = run(x, false);
    for (int repeat = 0; repeat < 2; ++repeat) {
        auto candidate = run(x, true);
        exact(control.out.data(), candidate.out.data(), control.out.size(), "output mismatch");
        exact(control.kv.data(), candidate.kv.data(), control.kv.size(), "KV mismatch");
    }
    exact(x.kv.data(), control.kv.data(), x.kv.size(), "prefix overwritten");
    exact(x.expected.data(), control.out.data(), x.expected.size(), "captured output mismatch");
    exact(x.appended.data(), control.kv.data() + x.kv.size(), x.appended.size(), "captured KV mismatch");
    const size_t live_out = x.g.t_real * x.g.nh * x.g.hd, live_kv = (x.g.pos0 + x.g.t_real) * x.stride();
    if (!std::all_of(control.out.begin()+live_out, control.out.end(), [](float v){return v == 0.f;}) ||
        !std::all_of(control.kv.begin()+live_kv, control.kv.end(), [](uint16_t v){return v == 0xaa55;}))
        throw std::runtime_error("padding modified");
}
}

int main(int argc, char** argv) try {
    if (argc < 2) return 2;
    const std::string mode(argv[1]);
    if (mode == "boundary") {
        for (size_t pos : {0, 7, 8, 15, 16, 31})
            for (size_t rows : {1, 7, 8, 9, 15, 16, 17, 32}) audit(boundary(pos, rows, 256));
        audit(boundary(15, 17, 64));  // opt-in on an unsupported shape falls back
    } else if (mode == "audit") {
        if (argc < 3) return 2;
        for (int i = 2; i < argc; ++i) audit(load(argv[i]));
    } else if (mode == "control" || mode == "candidate") {
        if (argc != 18) return 2;
        std::vector<Fixture> blocks;
        for (int i = 2; i < argc; ++i) {
            blocks.push_back(load(argv[i]));
            if (blocks.back().g.pos0 != static_cast<size_t>(i - 2) * 256 || blocks.back().g.t_real != 256)
                throw std::runtime_error("expected 16 consecutive full blocks");
        }
        for (bool timed : {false, true}) {
            double total = 0;
            for (const auto& x : blocks) {
                auto r = run(x, mode == "candidate");
                total += r.milliseconds;
                const size_t depth = x.g.pos0 + x.g.t_real;
                if (timed && (depth == 256 || depth == 1024 || depth == 2048 || depth == 4096))
                    std::cout << depth << ',' << total << '\n';
            }
        }
    } else return 2;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
