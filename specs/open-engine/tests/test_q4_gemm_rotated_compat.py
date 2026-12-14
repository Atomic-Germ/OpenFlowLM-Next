"""Exercise the shared-image campaign's oracle and paired decision off-device."""

from pathlib import Path
import sys

import pytest


@pytest.fixture
def compat(monkeypatch):
    pytest.importorskip('numpy')
    pytest.importorskip('ml_dtypes')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'utilities/q4-gemm'))
    monkeypatch.delitem(sys.modules, 'build', raising=False)  # Other lab tools also have a build.py.
    import rotated_compat

    return rotated_compat


def test_distinct_fixture_moves_both_slabs_and_matches_independent_matmul(compat, tmp_path):
    np = pytest.importorskip('numpy')
    from fixtures import tile_b

    n, k = 3, 128
    x = (np.arange(k * 256).reshape(k, 256) % 29 - 14).astype(np.float32)
    w = np.arange(n * k).reshape(n, k).astype(np.float64) / 16
    y = (w @ x).astype('<f4')
    x_file, y_file = tmp_path / 'x.bin', tmp_path / 'y.bin'
    bf = pytest.importorskip('ml_dtypes').bfloat16

    def tile(values):
        return tile_b(np.ascontiguousarray(values).astype(bf).view('<u2'), 64, 32, 8, 8, order='k,n')

    tile(x).tofile(x_file)
    y.tofile(y_file)
    x_b, y_b = compat.different_input(x_file, y_file, n, k)
    tokens = np.concatenate([np.arange(i * 32, (i + 1) * 32) for i in reversed(range(8))])
    signs = np.repeat([1, -1] * 4, 32)
    expected_x = x[:, tokens] * signs
    assert np.array_equal(x_b.reshape(-1), tile(expected_x).reshape(-1))
    assert not np.array_equal(y_b.reshape(n, 256), y)
    assert np.array_equal(y_b.reshape(n, 256), (w @ expected_x).astype('<f4'))


def test_compatibility_is_not_granted_by_a_positive_median_alone(compat):
    def rows(values):
        return [{'control': {'median': 25.0}, 'candidate': {'median': v}} for v in values]

    steady = compat.summarize(rows([24.0] * compat.PAIRS))
    assert steady['passed'] and steady['wins'] == 6
    variable = compat.summarize(rows([28.0] + [24.0] * (compat.PAIRS - 1)))
    assert variable['paired_percent'] == pytest.approx(4.0)
    assert variable['wins'] == 5 and variable['losses'] == 1
    assert variable['ci_percent'][0] < -compat.MAX_REGRESSION
    assert not variable['passed']
