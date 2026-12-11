"""Exercise the full-model gate's dispatch and paired statistics off-device."""

from pathlib import Path
import sys

import pytest


@pytest.fixture
def full(monkeypatch):
    pytest.importorskip('numpy')
    pytest.importorskip('ml_dtypes')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'utilities/q4-gemm'))
    monkeypatch.delitem(sys.modules, 'build', raising=False)  # Keep the private tool's sibling import local.
    import rotated_full

    return rotated_full


def test_counts_keep_both_activation_parts_and_both_weight_roles(full):
    entry, target = 'gemm_n5120_k6144', 'gemm_n34816_k5120'
    def layer(keys):
        return {'gemm_block': {'program': [{'kernel': k} for k in keys[:-1]],
                               'ffn_program': [{'kernel': keys[-1]}],
                               'low_kernels': {k: k + '_low' for k in keys}}}

    manifest = {'layers': ['full', 'linear', 'linear'], 'layer_types': {
        'full': layer([entry, target]), 'linear': layer([target])}}
    assert full.significant_counts(manifest) == {entry: 2, entry + '_low': 2, target: 6, target + '_low': 6}


def test_dispatch_audit_refuses_duplicate_or_incomplete_roles(full):
    h = '    gemm_n34816_k5120       128 calls     5224.6 ms total  40.817 mean'
    l = '    gemm_n34816_k5120_low   128 calls     5600.0 ms total  43.750 mean'
    expected = {'gemm_n34816_k5120': 128, 'gemm_n34816_k5120_low': 128}
    actual = full.observed_dispatches(h + '\n' + l, expected)
    assert actual['gemm_n34816_k5120'] == {'calls': 128, 'submit_wait_ms': 5224.6}
    two = full.observed_dispatches('\n'.join((h, l, l, h)), expected, blocks=2)
    assert two['gemm_n34816_k5120'] == {'calls': 256, 'submit_wait_ms': 10449.2}
    with pytest.raises(ValueError, match='dispatch count'):
        full.observed_dispatches('\n'.join((h, h, l, l)), expected, blocks=2)
    for bad in (h, h + '\n' + h, h + '\n' + l.replace('128', '127')):
        with pytest.raises(ValueError, match='dispatch count'):
            full.observed_dispatches(bad, expected)


def test_effect_keeps_unfavorable_pair_and_uses_matched_differences(full):
    np = pytest.importorskip('numpy')
    draw = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    result = full.effect([10, 4, 9], [8, 18, 4], draw)
    assert result['control'] - result['candidate'] == 1
    assert result['saving'] == 2 and result['percent'] == pytest.approx(20)
    assert result['wins'] == 2 and result['losses'] == 1
    assert result['ci'][0] < -90
