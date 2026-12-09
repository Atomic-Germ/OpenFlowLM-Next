"""Check Whisper timestamp masking and temperature sampling."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_timestamp_mass_and_exact_ties(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Whisper timestamp processor test requires a C++ compiler")
    source = Path(__file__).resolve().parents[3] / "src"
    engine = source / "open_whisper"
    check = tmp_path / "timestamp.cpp"
    check.write_text(r'''
#include "generation_hf.hpp"
#include <cmath>
#include <limits>
#include <vector>

int main() {
    constexpr float masked = -std::numeric_limits<float>::infinity();
    const whisper_hf::WhisperTimestampProcessor processor(4, 2, true, 3);
    const std::vector<int> after_text = {5, 1};
    std::vector<float> tied = {1, 0, 0, 0, 100, masked, 1, masked, masked};
    processor.apply(tied, after_text, tied.size());
    if (tied[0] != 1 || tied[6] != 1 || tied[4] != masked)
        return 1;

    std::vector<float> weaker_together = {1, 0, 0, 0, 100, masked, 0.5f, 0.5f, masked};
    processor.apply(weaker_together, after_text, weaker_together.size());
    if (weaker_together[0] != masked || weaker_together[6] != 0.5f || weaker_together[7] != 0.5f)
        return 2;

    std::vector<float> invalid = {1, std::numeric_limits<float>::quiet_NaN(), 0, 0, 100,
                                  masked, 0.5f, 0.5f, masked};
    processor.apply(invalid, after_text, invalid.size());
    if (invalid[0] != 1 || invalid[4] != masked)
        return 3;

    const std::vector<float> scores = {std::log(2.0f), masked, 0};
    if (whisper_hf::sample_token(scores, scores.size(), 1.0, 0.66) != 0 ||
        whisper_hf::sample_token(scores, scores.size(), 1.0, 0.67) != 2 ||
        whisper_hf::sample_token(scores, scores.size(), 0.001, 0.999) != 0)
        return 4;
    if (std::abs(whisper_hf::log_probability(scores, scores.size(), 0) - std::log(2.0/3.0)) > 1e-7)
        return 5;
    return 0;
}
''')
    binary = tmp_path / "timestamp-check"
    subprocess.run([compiler, "-std=c++17", "-I", str(engine), "-I", str(source / "include"),
                    str(check), str(engine / "generation_hf.cpp"), "-o", str(binary)],
                   check=True, timeout=30)
    subprocess.run([str(binary)], check=True, timeout=10)
