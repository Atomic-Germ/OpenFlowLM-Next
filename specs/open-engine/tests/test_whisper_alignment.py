"""Exercise the native alignment with a known frame-to-token mapping."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_word_alignment_bounds_and_order(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Whisper alignment test requires a C++ compiler")
    engine = Path(__file__).resolve().parents[3] / "src/open_whisper"
    check = tmp_path / "alignment.cpp"
    check.write_text(r'''
#include "alignment.hpp"
#include <array>
#include <vector>

int main() {
    constexpr size_t tokens = 3, heads = 2, frames = 30;
    std::vector<float> attention(tokens * heads * frames, 0.01f);
    for (size_t token = 0; token < tokens; ++token)
        for (size_t head = 0; head < heads; ++head)
            for (size_t frame = 0; frame < 10; ++frame)
                attention[(token * heads + head) * frames + token * 10 + frame] = 1.0f;
    // The median filter should remove an isolated peak over the wrong token.
    attention[(tokens - 1) * heads * frames + 5] = 3.0f;
    const std::vector<ow::TokenTiming> expected = {{80, 3200}, {3200, 6400}, {6400, 9510}};
    if (ow::align_tokens(attention.data(), tokens, heads, frames, 80, 9510) != expected)
        return 1;
    const std::array<float, 3> narrow = {0.7f, 0.5f, 0.7f};
    const auto short_path = ow::align_tokens(narrow.data(), 3, 1, 1, 0, 250);
    if (short_path.front()[0] != 0 || short_path.back()[1] != 250)
        return 2;
    for (size_t i = 1; i < short_path.size(); ++i)
        if (short_path[i-1][1] != short_path[i][0] || short_path[i][0] > short_path[i][1])
            return 3;
    return 0;
}
''')
    binary = tmp_path / "alignment-check"
    subprocess.run([compiler, "-std=c++17", "-I", str(engine), str(check),
                    str(engine / "alignment.cpp"), "-o", str(binary)], check=True, timeout=30)
    subprocess.run([str(binary)], check=True, timeout=10)
