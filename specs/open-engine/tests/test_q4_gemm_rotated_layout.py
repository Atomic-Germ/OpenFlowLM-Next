"""Exercise the candidate's address generation and slab adapter without an NPU."""

import importlib.util
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

DESIGN = Path(__file__).resolve().parents[3] / "open_kernels/designs/gemm_q4_prefill"
SPEC = importlib.util.spec_from_file_location("q4_rotated_layout", DESIGN / "rotated_layout.py")
L = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = L
SPEC.loader.exec_module(L)


def addresses(offset, sizes, strides):
    return (offset + sum(x * stride for x, stride in zip(index, strides))
            for index in product(*(range(n) for n in sizes)))


def test_each_packed_row_chunk_reaches_all_its_k_bands_in_order():
    layout = L.Layout(34816, 5120)
    seen = set()
    for group, lane in product(range(136), range(8)):
        tap = layout.weight(group, lane)
        assert tap.extent == 111_411_200
        assert list(addresses(0, tap.sizes[1:], tap.strides[1:])) == list(range(5120))
        row0 = group * 256 + lane * 32
        for band, address in enumerate(addresses(tap.offset, tap.sizes[:1], tap.strides[:1])):
            expected_chunk = (row0 // 64) * 40 + 2 * band + (row0 % 64) // 32
            assert address == expected_chunk * 5120 and address not in seen
            seen.add(address)
    assert len(seen) == 21_760


def test_activation_broadcast_delivers_both_host_tiles_at_every_k_boundary():
    layout = L.Layout(34816, 5120)
    for lane in range(4):
        tap = layout.activation(lane)
        assert tap.extent == 5120 * 256 and tap.sizes[0] == 80
        offsets = addresses(tap.offset, tap.sizes, tap.strides)
        for kt, slab in product(range(80), range(2)):
            expected = (kt * 8 + lane * 2 + slab) * 2048
            assert all(next(offsets) == expected + word for word in range(2048))
        assert next(offsets, None) is None


def test_join_and_strided_drain_restore_every_output_strip_once():
    layout = L.Layout(34816, 5120)
    sizes, strides = zip(*L.output_stream_dims())
    # Native C is blocked [row/4, token/8, row%4, token%8], separately per slab.
    expect = [slab * 1024 + ((row // 4) * 4 + tok // 8) * 32 + row % 4 * 8 + tok % 8
              for slab, row, tok in product(range(2), range(32), range(32))]
    assert list(addresses(0, sizes, strides)) == expect
    written = set()
    for group, lane in product(range(136), range(8)):
        tap = layout.output(group, lane)
        assert tap.extent == 34816 * 256
        assert list(addresses(0, tap.sizes[-1:], tap.strides[-1:])) == list(range(32))
        for i, index in enumerate(addresses(tap.offset, tap.sizes[:2], tap.strides[:2])):
            strip, row = divmod(i, 32)
            assert index == (group * 256 + lane * 32 + row) * 256 + strip * 32
            assert index not in written
            written.add(index)
    assert len(written) == 34816 * 8


@pytest.mark.parametrize("n,k", [(34815, 5120), (34816, 5119), (0, 5120), (34816, 0)])
def test_partial_compute_tiles_are_not_silently_truncated(n, k):
    with pytest.raises(ValueError):
        L.Layout(n, k)


def test_slab_adapter_reuses_the_panel_and_keeps_cancellation_order(tmp_path):
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        pytest.skip("host Clang/GCC required to exercise the slab adapter")
    # Substitute a scalar test double for the installed AIE-only microkernel.
    # The actual adapter still supplies W/X/Y and zeroes both complete slabs.
    (tmp_path / "mm.cc").write_text(r"""
using bfloat16 = float;
void matmul_bf16_f32(float *a, float *b, float *out) {
    for (int i = 0; i < DIM_M * DIM_N; ++i)
        out[i] += a[i] * b[i];
}
template <typename T, int M, int N>
void zero_vectorized(T *out) {
    for (int i = 0; i < M * N; ++i) out[i] = 0;
}
""", encoding="utf-8")
    harness = tmp_path / "main.cc"
    harness.write_text(r"""
#include <algorithm>
#include <cassert>
#include <initializer_list>
extern "C" void rotated_matmul(float *, float *, float *);
extern "C" void rotated_zero(float *);
int main() {
    float w[2048], x[4096], y[2050];
    std::fill_n(w + 1024, 1024, 9.0f);
    std::fill_n(x, 2048, 1.0f);
    std::fill_n(x + 2048, 2048, -2.0f);
    std::fill_n(y, 2050, 123.0f);
    for (float small : {1.0f, 4.0f, 1.0f}) {
        rotated_zero(y + 1);
        for (float panel : {0x1p25f, small, -0x1p25f, 2 * small}) {
            std::fill_n(w, 1024, panel);
            rotated_matmul(w, x, y + 1);
        }
        assert(y[0] == 123 && y[2049] == 123);
        const float expect = small == 1.0f ? 2.0f : 12.0f;
        for (int i = 0; i < 1024; ++i) {
            assert(y[1 + i] == expect);
            assert(y[1025 + i] == -2 * expect);
        }
    }
}
""", encoding="utf-8")
    exe = tmp_path / ("adapter.exe" if sys.platform == "win32" else "adapter")
    subprocess.run([cxx, "-std=c++17", "-ffp-contract=off", "-I", str(tmp_path),
                    str(DESIGN / "rotated_matmul.cc"), str(harness), "-o", str(exe)],
                   check=True, capture_output=True)
    subprocess.run([str(exe)], check=True, capture_output=True)
