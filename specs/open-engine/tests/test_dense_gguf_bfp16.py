"""DENSE_GGUF_BFP16: the compact dense GGUF view's fast (bfp16) and lean (q4) prefill routes."""
from pathlib import Path

from recipes.cache import build_key
from recipes.load import load_spec
from recipes.manifest import manifest
from recipes import dense

SPEC = Path(__file__).resolve().parents[3] / 'open_kernels/recipes/specs/minicpm5-2b.json'
FLAGS = ('DENSE_GGUF_GEMM', 'DENSE_GGUF_HEAD_Q8', 'DENSE_GGUF_COMPACT')


def test_bfp16_is_fast_and_the_q4_route_stays_as_lean(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setenv(flag, '1')
    monkeypatch.delenv('DENSE_GGUF_BFP16', raising=False)
    spec = load_spec(SPEC)
    before = manifest(spec)
    key = build_key(spec)
    assert not any('bfp16' in k for k in dense.builds(spec))
    monkeypatch.setenv('DENSE_GGUF_BFP16', '1')
    after = manifest(spec)
    assert build_key(spec) != key
    # the q4nx view and its manifest version are untouched
    for field in ('layer_types', 'layout', 'pack', 'tail', 'manifest_version'):
        assert after[field] == before[field]
    old, new = before['gguf']['layer_types'], after['gguf']['layer_types']
    for name, layer in new.items():
        # lean is exactly the route the compact view ran before
        assert layer['gemm_block_variants'] == {'lean': old[name]['gemm_block']}
        fast = layer['gemm_block']
        assert fast['t'] == old[name]['gemm_block']['t'] and fast['kind'] == old[name]['gemm_block']['kind']
        assert all(s['fmt'] == 'bfp16' and s['kernel'].startswith('gemm_bfp16_') for s in fast['program'])
        assert all(s['kernel'] in after['gguf']['kernels'] for s in fast['program'])
        # no GLU epilogue: the in-tree engine reads manifest_version <= 4
        assert not any(s.get('epi') for s in fast['program'])
    assert after['gguf']['manifest_version'] == 4
    assert {k for k in dense.builds(spec) if 'bfp16' in k} == {
        'gemm_bfp16_n3072_k2048', 'gemm_bfp16_n2048_k2048', 'gemm_bfp16_n6144_k2048', 'gemm_bfp16_n2048_k6144'}


def test_qwen_fresh_prompt_flash_is_available_in_both_gguf_routes(monkeypatch):
    for flag in (*FLAGS, 'DENSE_GGUF_BFP16'):
        monkeypatch.setenv(flag, '1')
    monkeypatch.delenv('DENSE_QWEN_FLASH_PREFILL', raising=False)
    monkeypatch.delenv('DENSE_QWEN_FLASH_LONG', raising=False)
    spec = load_spec(SPEC.with_name('qwen3-0.6b.json'))
    before = manifest(spec)
    key = build_key(spec)
    monkeypatch.setenv('DENSE_QWEN_FLASH_PREFILL', '1')
    after = manifest(spec)
    assert build_key(spec) != key
    assert after['layer_types'] == before['layer_types']
    gguf = after['gguf']
    layer = next(iter(gguf['layer_types'].values()))
    tiers = layer['gemm_block']['qwen_prompt_fa']
    assert sorted(map(int, tiers)) == [512, 1024, 2048, 4096, 8192]
    assert layer['gemm_block_variants']['lean']['qwen_prompt_fa'] == tiers
    assert layer['gemm_block']['attn_block']['prep'] == 'qknorm_rope'
    assert gguf['globals']['qwen_prompt_q'] == gguf['globals']['qwen_prompt_o'] == 8192 * 2048 * 2
    assert all(gguf['kernels'][name]['context'] == 'qwen_prompt_fa' for name in tiers.values())
    builds = dense.builds(spec)
    assert all(builds[name]['env']['DF_CAUSAL_SKIP'] == '1' for name in tiers.values())

    monkeypatch.setenv('DENSE_QWEN_FLASH_LONG', '1')
    long_gguf = manifest(spec, max_ctx=32768)['gguf']
    long_layer = next(iter(long_gguf['layer_types'].values()))
    assert list(long_layer['gemm_block']['qwen_prompt_fa'])[-2:] == ['16384', '32768']
    assert long_gguf['globals']['qwen_prompt_q'] == long_gguf['globals']['qwen_prompt_o'] == 32768 * 2048 * 2


def test_qwen_lookup_uses_compact_gguf_head_without_changing_decode(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setenv(flag, '1')
    monkeypatch.delenv('DENSE_QWEN_LOOKUP', raising=False)
    spec = load_spec(SPEC.with_name('qwen3-0.6b.json'))
    before = manifest(spec)
    key = build_key(spec)
    monkeypatch.setenv('DENSE_QWEN_LOOKUP', '1')
    after = manifest(spec)
    assert build_key(spec) != key
    for field in ('contexts', 'kernels', 'layer_types', 'layout', 'pack', 'tail'):
        assert after[field] == before[field]
    old, new = before['gguf'], after['gguf']
    assert new['tail'] == old['tail']
    assert new['pack'] == old['pack']
    assert new['rows']['l'] == 4
    assert new['rows']['head'] == 'lmhl_q8'
    assert new['rows']['head_out_floats'] == 4 * (new['layout']['vocab'] + 8 * 64)
    assert new['kernels']['dxl']['patch'] == 'attnrows'
    assert new['builds']['dxl']['env']['DXL_ATTN_RB'] == '1'
    assert new['builds']['lmhl_q8']['env']['LMHL_Q8'] == '1'
    assert {'dxl', 'lmhl_q8'} <= dense.builds(spec).keys()
