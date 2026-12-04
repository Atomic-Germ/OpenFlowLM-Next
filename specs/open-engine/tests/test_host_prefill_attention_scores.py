"""Exercise the shared host attention function without requiring an NPU or weights."""
import os
import platform
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    compiler = shutil.which("g++")
    cpuinfo = Path("/proc/cpuinfo")
    if not compiler or platform.machine() != "x86_64" or not cpuinfo.is_file():
        pytest.skip("native host replay needs GCC and Linux x86-64")
    if not {"avx2", "fma"}.issubset(cpuinfo.read_text().split()):
        pytest.skip("existing block host build requires AVX2 and FMA")
    work = tmp_path_factory.mktemp("host-attention-replay")
    flags = ["-O3", "-std=c++20", "-fopenmp", "-mavx2", "-mfma", "-ffp-contract=off"]
    probe = subprocess.run([compiler, *flags, "-x", "c++", "-", "-o", str(work / "probe")],
                           input="#include <omp.h>\nint main() { return omp_get_max_threads() < 1; }\n",
                           text=True, capture_output=True)
    if probe.returncode:
        pytest.skip("local GCC lacks the OpenMP toolchain used by host prefill")
    binary = work / "replay"
    subprocess.run([compiler, *flags, "-Isrc", "-Isrc/include",
                    "utilities/prefill-block/host_attention_replay.cpp", "src/open_qwen36/block_host.cpp",
                    "-o", str(binary)], cwd=ROOT, check=True)
    return binary


@pytest.mark.parametrize("workers", [1, 4])
def test_ordered_scores_preserve_attention_output_cache_and_padding(replay, workers):
    env = dict(os.environ, OMP_NUM_THREADS=str(workers), OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    subprocess.run([str(replay), "boundary"], check=True, env=env, timeout=30)
