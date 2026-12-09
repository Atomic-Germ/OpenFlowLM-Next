#pragma once
#include "open_qwen36/gguf_file.hpp"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>

namespace ow {
inline std::vector<float> tensor_f32(const open_qwen36::GgufFile& file, const std::string& name,
                                     std::initializer_list<int64_t> dims) {
    const auto& shape = file.tensor(name).dims;
    if (shape.size() != dims.size() || !std::equal(shape.begin(), shape.end(), dims.begin()))
        throw std::runtime_error("unexpected Whisper GGUF tensor shape: " + name);
    auto values = file.f32_all(name);
    if (values.size() != file.tensor(name).nvalues())
        throw std::runtime_error("incomplete Whisper GGUF tensor: " + name);
    return values;
}
}
