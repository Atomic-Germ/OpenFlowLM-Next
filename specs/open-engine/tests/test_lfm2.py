# Traces: OPEN-SPEC-DERIVE, OPEN-FAMILY-LFM2, OPEN-SHORT-CONV-REF (canonical spec: specs/open-engine/spec.md)
"""LFM2: ten of its sixteen layers replace attention with a three-tap depthwise causal
convolution, so the layer type is a new member of LAYER_TYPES rather than a parameter on
an existing one. The other six are plain GQA attention with q/k RMSNorm, and every layer
carries the same silu-gated FFN, so an attention layer is the dense recipe's block.

The block, per token: in_proj gives 3 x hidden rows; the first third is a gate B, the
second a gate C, the third the value u. B*u goes through the depthwise conv over the last
three tokens, C multiplies the result, out_proj brings it back to hidden. No bias
anywhere, no normalisation inside the block.

The fixture is Q4NX container LFM2-1.2B-NPU2's own config.json, verbatim.
"""
from __future__ import annotations

import numpy as np
import pytest

import replica_lfm2 as RL
from recipes import dense as DR
from recipes import families, qwen35
from recipes.catalogue import OpRangeError
from recipes.spec import (FULL, LAYER_TYPES, SHORT_CONV, ModelSpec, SpecError,
                          quant_map_from_chunk_sizes)

# C:\Users\josha\.flm\models\LFM2-1.2B-NPU2\config.json, verbatim.
HF_LFM2_1_2B = {
    "architectures": ["Lfm2ForCausalLM"],
    "block_auto_adjust_ff_dim": True,
    "block_dim": 2048,
    "block_ff_dim": 12288,
    "block_ffn_dim_multiplier": 1.0,
    "block_mlp_init_scale": 1.0,
    "block_multiple_of": 256,
    "block_norm_eps": 1e-05,
    "block_out_init_scale": 1.0,
    "block_use_swiglu": True,
    "block_use_xavier_init": True,
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "conv_dim": 2048,
    "conv_dim_out": 2048,
    "conv_use_xavier_init": True,
    "eos_token_id": 7,
    "intermediate_size": 8192,
    "full_attn_idxs": [2, 5, 8, 10, 12, 14],
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "max_position_embeddings": 128000,
    "model_type": "lfm2",
    "norm_eps": 1e-05,
    "num_attention_heads": 32,
    "head_dim": 64,
    "num_heads": 32,
    "num_hidden_layers": 16,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "use_pos_enc": True,
    "vocab_size": 65536,
}

CONV_LAYERS = (0, 1, 3, 4, 6, 7, 9, 11, 13, 15)
ATTN_LAYERS = (2, 5, 8, 10, 12, 14)


# ---- the spec derivation
def test_the_layer_schedule_comes_from_full_attn_idxs():
    """Six attention layers at 2, 5, 8, 10, 12, 14; the other ten are short-conv. Read off
    the container, which holds `self_attn.*` for exactly those six and `shortconv.*` for the
    other ten."""
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    assert spec.family == "lfm2"
    assert spec.num_layers == 16 and len(spec.layer_types) == 16
    assert tuple(i for i, t in enumerate(spec.layer_types) if t == FULL) == ATTN_LAYERS
    assert tuple(i for i, t in enumerate(spec.layer_types) if t == SHORT_CONV) == CONV_LAYERS
    assert spec.has_short_conv and spec.has_full
    assert not spec.has_dense and not spec.has_linear


def test_the_geometry_matches_the_container():
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    assert (spec.hidden, spec.vocab, spec.intermediate) == (2048, 65536, 8192)
    assert (spec.num_heads, spec.num_kv_heads, spec.head_dim) == (32, 8, 64)
    assert spec.rotary_dim == spec.head_dim, "LFM2 rotates the whole head"
    assert spec.qk_norm and not spec.attn_gate
    assert spec.conv_kernel == 3
    assert spec.activation == "silu"
    assert spec.rope_theta == 1000000.0
    assert spec.norm_eps == 1e-05
    assert spec.rope_scaling is None and spec.sliding_window == 0
    assert spec.num_experts == 0


def test_the_ffn_width_follows_transformers_own_block_ff_dim_rule():
    """`Lfm2Config` lets `block_ff_dim` override `intermediate_size`, and `Lfm2MLP` then
    takes two thirds of it and rounds up to `block_multiple_of`: 12288 -> 8192, which is
    what the container's gate / up projections actually hold (8192 rows)."""
    assert ModelSpec.from_hf_config(HF_LFM2_1_2B).intermediate == 8192
    # a config carrying only the unadjusted width derives the same 8192
    only_block = {k: v for k, v in HF_LFM2_1_2B.items() if k != "intermediate_size"}
    assert ModelSpec.from_hf_config(only_block).intermediate == 8192
    # the adjustment off means the width is taken as written
    off = {**HF_LFM2_1_2B, "block_auto_adjust_ff_dim": False}
    assert ModelSpec.from_hf_config(off).intermediate == 12288


def test_an_explicit_layer_types_list_is_accepted_and_agrees():
    """`Lfm2Config` writes `layer_types` with "conv" / "full_attention"; a container that
    ships the list instead of the index list must derive the same spec."""
    lt = ["full_attention" if i in ATTN_LAYERS else "conv" for i in range(16)]
    listed = {k: v for k, v in HF_LFM2_1_2B.items() if k != "full_attn_idxs"}
    listed["layer_types"] = lt
    assert (ModelSpec.from_hf_config(listed).spec_hash()
            == ModelSpec.from_hf_config(HF_LFM2_1_2B).spec_hash())


def test_a_layer_type_name_the_family_does_not_have_is_refused():
    bad = {k: v for k, v in HF_LFM2_1_2B.items() if k != "full_attn_idxs"}
    bad["layer_types"] = ["conv"] * 15 + ["linear_attention"]
    with pytest.raises(SpecError, match="linear_attention"):
        ModelSpec.from_hf_config(bad)


def test_a_conv_width_that_is_not_the_hidden_size_is_refused_by_name():
    """`conv_dim` is not a ModelSpec field -- a field would move every shipped model's
    hash -- so the deriver refuses the only case where it would need to be one."""
    with pytest.raises(SpecError, match="conv_dim"):
        ModelSpec.from_hf_config({**HF_LFM2_1_2B, "conv_dim": 1024})
    with pytest.raises(SpecError, match="conv_dim_out"):
        ModelSpec.from_hf_config({**HF_LFM2_1_2B, "conv_dim_out": 1024})


def test_a_conv_bias_is_refused_by_name():
    """The installed container has none (`shortconv.conv` is the only conv tensor), and the
    block the kernel implements has no place to add one."""
    with pytest.raises(SpecError, match="conv_bias"):
        ModelSpec.from_hf_config({**HF_LFM2_1_2B, "conv_bias": True})


def test_a_missing_key_is_named():
    for key in ("hidden_size", "num_hidden_layers", "num_key_value_heads", "rope_theta"):
        broken = {k: v for k, v in HF_LFM2_1_2B.items() if k != key}
        with pytest.raises(SpecError, match=key):
            ModelSpec.from_hf_config(broken)


def test_the_spec_round_trips_through_json():
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    again = ModelSpec.from_json(spec.to_json())
    assert again == spec and again.spec_hash() == spec.spec_hash()
    assert again.layer_types[0] == SHORT_CONV


# ---- the layer type is a VALUE, not a field
def test_short_conv_is_a_layer_type_value():
    assert SHORT_CONV in LAYER_TYPES
    assert set(LAYER_TYPES) >= {"linear_attention", "full_attention", "dense", "dense_local",
                                "short_conv"}


def test_no_shipped_models_hash_moved():
    """`spec_hash()` hashes every dataclass FIELD, so a new field would move all of these.
    Adding a member to the `layer_types` tuple cannot: no shipped spec uses it. These are
    the hashes at the commit before the short-conv layer type existed. qwen25-3b joined
    after, when Qwen2.5 was measured onto the fast attention path; its hash is the one the
    engine logs for the installed container, and lfm2-1.2b joined the same way. The lfm2
    entry is also the one spec here whose own family owns the new layer type, so it is
    what would catch a `short_conv` change that moved the hash. minicpm5-2b arrived from
    main in #85 and is pinned at the value it hashes to here, which is the point: the
    eleven that predate this branch did not move, so `qkv_bias` is a kernel knob and not
    a ModelSpec field."""
    import pathlib

    from recipes.load import load_spec
    frozen = {
        "gemma3-12b.json": "sha256:df7005de2191d524c50ed90b8bb41f92ff222d2699a532652689a5fbdce21c46",
        "gemma3-4b.json": "sha256:3496169f71a4b2d6679065fb35888493ccf695084625797ce8f200e6f0d84681",
        "granite42-3b.json": "sha256:695134de825eb93e39a7b31008bb5791d2e27c8744c0980c2ed8edbe083b5656",
        "hy-mt2-7b.json": "sha256:857e09843a229d259ec52d5174560e429af3597b446142eab140977a571cd1d7",
        "llama31-8b.json": "sha256:e4baa37e429635bc133b50b9bdac750abb02e6ce58c0d10efcb06bc2bd29a4bb",
        "phi4-mini-4b.json": "sha256:76d8c86eaad5a6e5f5853a47a293cf196dc971455df8d9406d8fbcdbda3f4860",
        "qwen25-3b.json": "sha256:de4056c2532530eac75366b3b5c89b1be841dbcf1d9de04fc02d385abbefe1ba",
        "qwen3-4b.json": "sha256:602fa1836b218cfd17b8a11628cde954587cd53ad3345a04ef1d998d23951dfd",
        "qwen3-8b.json": "sha256:04374f23aede126f34237de4e298a9d385dd36eb6041723032de14884648bab5",
        "qwen35-9b.json": "sha256:4105149d2111c0c7e208e1a6c6f8273064394bfb2b5f010fa0fe5c0dfbc6711c",
        "qwen36-35b-a3b.json": "sha256:32e980528551df6ae76741cce159c2e79a7a7daa6b0d01d78f665a1164b9f780",
        "lfm2-1.2b.json": "sha256:fd500fa0be3851a42ecd72a97346ef21f5df2c63866d0f6196a4bf3ed6aeabb8",
        "minicpm5-2b.json": "sha256:3297b81a61cb0beb690fd0c8c34515be2bc08c089de26441ab463cccae994974",
        "k2-horizon-3.7b.json": "sha256:18952d15a05780550c7d469b728fd6c686b6cb4c23635257e82c842aecd8e50a",
        "k2-horizon-7b.json": "sha256:d6ee7f414ae5095551075722947ce8122f01b2d1e8c5be7c721ea5f0ba1b9778",
        "qwen35-27b.json": "sha256:2a510346192e7ae9fbf24417c61fd7f6e90905c807ecd1fe444a4da7333f3458",
        "qwen35-0.8b.json": "sha256:f898e975f56aa24616a8841a31085c52a16d7215e681e1542d80dff57e856155",
        "qwen35-2b.json": "sha256:619eb2dae91329a88a725bedffcbcc32a1050cca5d9836ceedc237d8b36404a7",
        "qwen35-4b.json": "sha256:06e3163fc4e66163c1e2ee7ea97759f1dc7ce23cfa3440c4969418d2f06af7e5",
        "qwen3-0.6b.json": "sha256:940adeebeea9138ec2b179544c42db59c57f029440d7ffe5a863a4fac1d4615e",
        "qwen3-1.7b.json": "sha256:46183f28f630e6904f71c1877be03c01f024f887dd6c62babe29c7132c218dbe",
        "lfm2-2.6b.json": "sha256:90aa8796c49d11448b8841e0d17355b958a83715529d9e09f5cc4befc6ec675d",
        "llama32-1b.json": "sha256:131a7093af07c5af73222e02979def3fcf66e28ef05a77ba7d35a61240fbf96b",
        "llama32-3b.json": "sha256:557fcf71747d606e5bc23aaf26ea287f46d06fe58c70ace11d465ae7b9c5c427",
        "nanbeige41-3b.json": "sha256:a65a02d9c89825b338e369726e0e449a7704394a5ad4cae756d6331930c1e127",
        "qwen3-14b.json": "sha256:2462660b6a12ca1b5133236ff7417e0911a831c9566f4fc8a6a145cee340152d",
        "llama3-8b.json": "sha256:1e654fbae88eee4af17d6f7a8e6c46ab632a5242b8ee200af94492602c2e4d2f",
        "qwen3vl-4b.json": "sha256:981fe2a61e060fe6751aa63d616d321f7e3c96794f7e5ddca0c2138ad985084e",
        "qwen3vl-8b.json": "sha256:f34322ee88f75e951520353931ab64a5f119a5af2a632654aef4ad3e2926e66f",
        "gemma-4-12b-it-npu2.json": "sha256:47f6e4ed7aff6b93dc061750f41a8a5f0ae14d6fc4f31c1f716a5f70bc84a0da",
        "amd-llama-350m-upgraded-gguf.json": "sha256:97898c9943958fdbe25725c1619dcdcc59584d9e97544bf027ac6d061f1aa21d",
        "d1-2b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "d1-3b-gguf.json": "sha256:de5c720120e6ecf67ed9961c6195fdb8da321d035ce5f209b869d6e225ff1636",
        "d1-omni-2b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "gemma-3-12b-it-qat-q4_0-gguf.json": "sha256:d9c022d22aae317b87cd69f27be0bdbf4df6f861107f7daefc07a25cabde9f3f",
        "gemma-3-4b-it-gguf.json": "sha256:9b406f66e69f19f5e250389e8e12cb940eca69cea1f5f9a95ee84092079a23aa",
        "gemma-3-4b-pt-qat-q4_0-gguf.json": "sha256:d274f1172e425879abb91fc73e7bea002ee4be15fa1ae9730fd71049bfed6508",
        "gemma-4-12b-it-gguf.json": "sha256:47f6e4ed7aff6b93dc061750f41a8a5f0ae14d6fc4f31c1f716a5f70bc84a0da",
        "gemma-4-12b-it-qat-gguf.json": "sha256:47f6e4ed7aff6b93dc061750f41a8a5f0ae14d6fc4f31c1f716a5f70bc84a0da",
        "granite-3.3-8b-base-gguf.json": "sha256:7ff95e4ee2e0e5dff8db11beb026a84074bf5d230cb0b5062f8d914e8b289199",
        "granite-4.0-h-small-gguf.json": "sha256:cd1f13ecd819fa57243b8d652fb6824c71e65a508a00125a25f63f39c0fca4d2",
        "granite-4.1-8b-gguf.json": "sha256:fd5be8a5e2b038dc41d161d82ef9e57ea544eaa3764447552940338ca7f1ae9e",
        "granite-4.2-3b-gguf.json": "sha256:28dd9a1144f63309defc45275fab3e2d012f65520f1efa596f4ba97d22b5d93d",
        "granite-4.2-8b-gguf.json": "sha256:fd5be8a5e2b038dc41d161d82ef9e57ea544eaa3764447552940338ca7f1ae9e",
        "granite-8b-code-instruct-4k-gguf.json": "sha256:027fc4de464082c6d0d71025e023aeb005273dffe82fd699e1240ac571b6230b",
        "granite-guardian-4.1-8b-gguf.json": "sha256:fd5be8a5e2b038dc41d161d82ef9e57ea544eaa3764447552940338ca7f1ae9e",
        "hy-mt2-7b-gguf.json": "sha256:bbae51b29776085c710f20c2614d12e33a01693e652772d588ab43e08d84fb49",
        "hy-mt3-7b-gguf.json": "sha256:bbae51b29776085c710f20c2614d12e33a01693e652772d588ab43e08d84fb49",
        "k2-7b.json": "sha256:669d26693caf10407bce75ab72655b680e7e8fbe10aea881f2ac80a4076205fc",
        "lfm2-1.2b-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2-1.2b-rag-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2-24b-a2b-gguf.json": "sha256:8000ec63086e0ea581f2e19d46d89f02270a478a98313850fe945fdedfdcfc59",
        "lfm2-2.6b-transcript-gguf.json": "sha256:70994ef695febb99d8491dc59e5884cf2c22f8ea67f10b9cd266e2eaa65ef769",
        "lfm2-350m-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2.5-1.2b-jp-202606-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2.5-1.2b-thinking-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2.5-230m-gguf.json": "sha256:9a6d9811a1392b421afd8bd9dfc57dfbf88332315b88593fdab5e119713fbbdc",
        "lfm2.5-24b-a2b-gguf.json": "sha256:ef9bab104443ff57e54dfc35c80e31b6ab2b64c6bd8eb42cec5077cbf91b31d7",
        "lfm2.5-2.6b-gguf.json": "sha256:becc98f42e3e8416024721e52413b69698210b7d17f1154a5893d64c1afd9e61",
        "lfm2.5-350m-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2.5-8b-a1b-gguf.json": "sha256:2734c318a994cbd694fe902c5df2edc529e445b8047333df9efcb6b791ac6826",
        "lfm2.5-colbert-350m-gguf.json": "sha256:d3ab5b23ca84c214fcab0a3ab8cbe893280fcf4cb4470ca0cca64f257e5522e6",
        "lfm2.5-embedding-350m-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2.5-encoder-230m-gguf.json": "sha256:9a6d9811a1392b421afd8bd9dfc57dfbf88332315b88593fdab5e119713fbbdc",
        "lfm2.5-encoder-350m-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2.5-vl-1.6b-extract-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2.5-vl-1.6b-gguf.json": "sha256:3b0be3f2642a5a661c33df1bb585c3212ae676ae24705bebbe103b782d97abd9",
        "lfm2.5-vl-3b-gguf.json": "sha256:de5c720120e6ecf67ed9961c6195fdb8da321d035ce5f209b869d6e225ff1636",
        "lfm2.5-vl-450m-extract-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2.5-vl-450m-gguf.json": "sha256:cfe613518647f67e5c9c2a3b1f8dfa1eb18021be7cf5bab35da0850c9d839d4f",
        "lfm2-700m-gguf.json": "sha256:6dbe2ee5a9ca299ea03583ae184347aef669d819108a66a228e5392f13e96266",
        "lfm2-8b-a1b-gguf.json": "sha256:409dcf1806fe55abb2b5fc80650d4edafa723180e1f5b123e292c1f5830aad0d",
        "lfm2-colbert-350m-gguf.json": "sha256:d3ab5b23ca84c214fcab0a3ab8cbe893280fcf4cb4470ca0cca64f257e5522e6",
        "lfm2-vl-3b-gguf.json": "sha256:70994ef695febb99d8491dc59e5884cf2c22f8ea67f10b9cd266e2eaa65ef769",
        "lfm3-1.7b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "lfm3-audio-2b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "lfm3-omni-2b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "lfm3-vl-2b-gguf.json": "sha256:9380f77d7c8e6dfa557e9f599392408bd4386f44ab2e2969fc73af065a197c06",
        "llama3.1-elm-turbo-4b-instruct-i1-gguf.json": "sha256:e7a8b25788166556a68ccf44599ba40a07ec36ce10216112cd76f7740e5cef52",
        "llama-3.1-minitron-4b-width-base-gguf.json": "sha256:6f459218194ac1cc34f284b0a3544fee0fd0352aa329adafa59a6b7d566b941d",
        "llama-3.2-1b-instruct-gguf.json": "sha256:5722d3b5c07ba6967df81eae214b3927fb185f2464c150117ffcc627d0a06fc0",
        "llama-3.2-3b-instruct-gguf.json": "sha256:ad241778ac39247a1ec5a8baeb9fef2a3b1f3b2c153aafed78b95d6de385a06a",
        "llama-3.2-9b-uncensored-brainstorm-alpha-i1-gguf.json": "sha256:436a90de2a98021af8043f5e1c399034d7cc5b6dc34a54bcd5326867800392ee",
        "meta-llama-3-8b-instruct-gguf.json": "sha256:1e654fbae88eee4af17d6f7a8e6c46ab632a5242b8ee200af94492602c2e4d2f",
        "minicpm5-1b-gguf.json": "sha256:4e1407cf273f3c45629df3360950fba99c6b9d34bb8521c4c9408c955ce76c67",
        "minicpm5-2b-gguf.json": "sha256:d12f85a3fbfac41fb35dabec5e407537f54d92887436ad461a4ea17172b817e9",
        "minicpm-v-4-gguf.json": "sha256:08bab01afb409d5229e01d07254ed0cf44b10fcac75bfd0b2359bf11c627655c",
        "mistral-7b-v0.3-i1-gguf.json": "sha256:8b8a7c46298a4ddcfc75ebab3e4991962733a05ac3ec4f674ec5b7b75580f333",
        "mistral-nemo-minitron-8b-base-gguf.json": "sha256:13151126b68d672aa7b426d83668631a1280cca798c9d9a689560d88a3065969",
        "phi-4-mini-instruct-gguf.json": "sha256:76d8c86eaad5a6e5f5853a47a293cf196dc971455df8d9406d8fbcdbda3f4860",
        "qwen2-1.5b-instruct-gguf.json": "sha256:85d4ad411ea47e3ea0070f6d2bd8c5509b7eae4b2ce42f2b0c605a35307c5bc1",
        "qwen2.5-1.5b-instruct-gguf.json": "sha256:85d4ad411ea47e3ea0070f6d2bd8c5509b7eae4b2ce42f2b0c605a35307c5bc1",
        "qwen2.5-coder-1.5b-instruct-gguf.json": "sha256:85d4ad411ea47e3ea0070f6d2bd8c5509b7eae4b2ce42f2b0c605a35307c5bc1",
        "qwen3-0.6b-gguf.json": "sha256:0aaf5b463b9d9e3b5625bfdee5451b9ed5893eb8057459255c5795c7f4921209",
        "qwen3-14b-gguf.json": "sha256:8e53c9355395d42a28c924f93c12b907f14694cd7ec542078d05bc1df5206e52",
        "qwen3-1.7b-gguf.json": "sha256:5f26daf92aa18e8370fd4e8ce1ec8ff18c766502c7877b615e3793e5e8654dd4",
        "qwen3-4b-gguf.json": "sha256:3b9f7e4fa522826b8607a1a413264dc809b2876845d77f4a9da4941bac484b2f",
        "qwen3.5-0.8b-base-gguf.json": "sha256:04bb61d44e89254c8613d55edf2da405718257227a1b6f289112d9821e99826e",
        "qwen3.5-2b-gguf.json": "sha256:435689ad468c919c22d25c7ef27eb33f3f54093fdfa92f69a3e1857557ecd726",
        "qwen3.5-4b-base-gguf.json": "sha256:115ca21737f9485eb32e4b4c923af21bcd717060a76c7739084f2a1b5e71cb57",
        "qwen3.5-9b-base-gguf.json": "sha256:eab021a8aa2960ba21f1cbdfa5f7f786629223d6444d5a01a0012a09ff51ed06",
        "qwen3.6-27b-a3b-coder-mtp-gguf.json": "sha256:caeed45902ed6f4b9b27f10bf8df28426e9f562683d99f8cc0a1333cefdab2e6",
        "qwen3.6-35b-a3b-gguf.json": "sha256:068409dafed96a010f62670653eb87941a89498cf421a755e21797636cd21f7a",
        "qwen3.6-35b-a3b-i1-gguf.json": "sha256:068409dafed96a010f62670653eb87941a89498cf421a755e21797636cd21f7a",
        "qwen3.8-27b-gguf.json": "sha256:17b139f88d29c8f6010e655cb56dd211f94c1aae47cd6fbfe8feddb1b8a5bd42",
        "qwen3-8b-gguf.json": "sha256:66e1a2e9311632eaaf3498f64ef3fe7bc519846915b5468c7cf870a046bd7a32",
        "qwen3-embedding-0.6b-gguf.json": "sha256:cefc8efd14d9959b01b87ff63120509adb348af744ad2c0715aa8120e6ac0f8a",
        "qwen3-embedding-4b-gguf.json": "sha256:1fe8be7954c4eef487a4ddb11ed018a79e9e1038463ae776deb629987c04ff41",
        "qwen3-embedding-8b-gguf.json": "sha256:f593990a96376ae73a647d0aa20c70a8e1a28b8b70a002ab32bd6af9bdaa8507",
        "qwen3-vl-2b-instruct-gguf.json": "sha256:1d385c4672a2adaffdea4dcaeeaab1de1d08f41a32ddab9e21c78f4b12c47095",
        "qwen3-vl-2b-thinking-gguf.json": "sha256:1d385c4672a2adaffdea4dcaeeaab1de1d08f41a32ddab9e21c78f4b12c47095",
        "qwen3-vl-4b-instruct-gguf.json": "sha256:981fe2a61e060fe6751aa63d616d321f7e3c96794f7e5ddca0c2138ad985084e",
        "qwen3-vl-4b-thinking-gguf.json": "sha256:981fe2a61e060fe6751aa63d616d321f7e3c96794f7e5ddca0c2138ad985084e",
        "qwen3-vl-8b-thinking-gguf.json": "sha256:f34322ee88f75e951520353931ab64a5f119a5af2a632654aef4ad3e2926e66f",
        "qwen4-neon-abliterated.json": "sha256:068409dafed96a010f62670653eb87941a89498cf421a755e21797636cd21f7a",
        "tinyllama-2b-gguf.json": "sha256:51828b590fe294dc4193d4567eda5073e15baf5e10142da3e8322d1f739a3307",
        "wepocketmodel1.0-2b-gguf.json": "sha256:435689ad468c919c22d25c7ef27eb33f3f54093fdfa92f69a3e1857557ecd726",
        "wepocketmodel1.0-4b-gguf.json": "sha256:115ca21737f9485eb32e4b4c923af21bcd717060a76c7739084f2a1b5e71cb57",
        "yi-9bx2-moe-i1-gguf.json": "sha256:34a5b4de5abb59675972712303f38ab8f3b543a8def577f61bcc45082f33eeaa",
        "qwen1.5-0.5b-gguf.json": "sha256:995131ab150f82f176dc9b32ef5c457942cc28e4622a4a92a8787a4cb620346a",
        "qwen1.5-0.5b-chat-gguf.json": "sha256:995131ab150f82f176dc9b32ef5c457942cc28e4622a4a92a8787a4cb620346a",
        "qwen2-1.5b-gguf.json": "sha256:85d4ad411ea47e3ea0070f6d2bd8c5509b7eae4b2ce42f2b0c605a35307c5bc1",
        "qwen2.5-3b-instruct-gguf.json": "sha256:ce09aebaf05e96b88dfb1e2f3a31e9b6b374e6b47524454406a687c11afc7797",
        "qwen2.5-coder-3b-instruct-gguf.json": "sha256:ce09aebaf05e96b88dfb1e2f3a31e9b6b374e6b47524454406a687c11afc7797",
        "med-llama3-0.5-i1-gguf.json": "sha256:1e654fbae88eee4af17d6f7a8e6c46ab632a5242b8ee200af94492602c2e4d2f",
        "llama-2-13b-chat-gguf.json": "sha256:97898c9943958fdbe25725c1619dcdcc59584d9e97544bf027ac6d061f1aa21d",
        "llama-2-13b-gguf.json": "sha256:97898c9943958fdbe25725c1619dcdcc59584d9e97544bf027ac6d061f1aa21d",
        "ornith-1.5-9b-gguf.json": "sha256:eab021a8aa2960ba21f1cbdfa5f7f786629223d6444d5a01a0012a09ff51ed06",
        "deepseek-r1-distill-llama-8b-gguf.json": "sha256:1e654fbae88eee4af17d6f7a8e6c46ab632a5242b8ee200af94492602c2e4d2f",
        "deepseek-r1-0528-qwen3-8b-gguf.json": "sha256:66e1a2e9311632eaaf3498f64ef3fe7bc519846915b5468c7cf870a046bd7a32",
        "meta-llama-3.1-8b-i1-gguf.json": "sha256:1e654fbae88eee4af17d6f7a8e6c46ab632a5242b8ee200af94492602c2e4d2f",
        "llama3-12b-instruct-gguf.json": "sha256:32aa42d3ea6770aa3c7d8513ddad1c9115c427d1760bdf726f06b5cea0ddfab9",
        "yi-coder-9b-gguf.json": "sha256:eb2c470817d8c496c3c4c90d41b9d0fbfe61b6b800bce309322933654026a670",
        "userlm-2.0-gguf.json": "sha256:a491a7666199fd1dc58053e2d927ce41d70d6b392246cd98263f953cb2a4dc1b",
        "userlm-8b-i1-gguf.json": "sha256:33785be88a57efcd09b3dc07ad608ab9c084c2eb065383cba3ff1d03a25bc878",
        "qwen3-vl-8b-instruct-gguf.json": "sha256:f34322ee88f75e951520353931ab64a5f119a5af2a632654aef4ad3e2926e66f",
        "pocket-35b-gguf.json": "sha256:068409dafed96a010f62670653eb87941a89498cf421a755e21797636cd21f7a",
        "deepthought-moe-8x3b-r1-llama-3.2-reasoning-18b-i1-gguf.json": "sha256:ad241778ac39247a1ec5a8baeb9fef2a3b1f3b2c153aafed78b95d6de385a06a",
        "tinyllama-1.1b-32k-i1-gguf.json": "sha256:c0d0e176a1976db7a5bb787d1b3a54819148112074e270b6979d9ab5630b423e",
        "qwen3-next-80b-a3b-instruct-gguf.json": "sha256:841aafc5b6908a666a3a6ad08a28d433de894dab40e533d4d2bc47b39eba0a95",
    }
    specs = pathlib.Path(__file__).resolve().parents[3] / "open_kernels" / "recipes" / "specs"
    assert {p.name for p in specs.glob("*.json")} == set(frozen), "a new shipped spec wants a hash here"
    for name, want in frozen.items():
        assert load_spec(specs / name).spec_hash() == want, name


def test_the_conv_geometry_rides_on_fields_that_already_exist():
    """`conv_kernel` is DeltaNet's field; LFM2 reuses it and its conv width is `hidden`.
    Nothing about the short conv is a new field."""
    d = ModelSpec.from_hf_config(HF_LFM2_1_2B).to_dict()
    for key in ("conv_dim", "conv_channels", "short_conv", "full_attn_idxs", "conv_bias"):
        assert key not in d, key


# ---- routing
def test_lfm2_routes_to_its_own_recipe_not_the_dense_one():
    """Routing it to `dense` would build a layer with attention where the conv belongs and
    then report parity against a replica making the same mistake."""
    from recipes import lfm2 as LR
    assert families.family_module("lfm2") is LR


def test_a_family_with_no_recipe_still_says_so_by_name():
    """The NOT_IMPLEMENTED table is the standing rule's mechanism; lfm2 left it when the
    design landed, and gptoss is what it holds now."""
    with pytest.raises(NotImplementedError) as e:
        families.family_module("gptoss")
    assert "gptoss" in str(e.value)


def test_lfm2_is_in_the_implemented_family_list():
    """It joined when designs/short_conv landed; the catalogue points followed with the
    hardware pass on 2026-09-13 (OPEN-SHORT-CONV-KERNEL)."""
    assert "lfm2" in families.FAMILIES


def test_for_spec_routes_an_lfm2_spec_to_its_own_recipe():
    from recipes import lfm2 as LR
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    assert families.for_spec(spec) is LR


def test_the_dense_and_qwen35_recipes_refuse_an_lfm2_spec():
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    with pytest.raises(OpRangeError, match="lfm2"):
        DR.recipe(spec)
    with pytest.raises(OpRangeError, match="lfm2"):
        qwen35.recipe(spec)


def test_the_attention_geometry_entered_the_catalogue_as_a_whole_tuple():
    """qk_norm at head dim 64 over 32 heads and 8 kv heads passed on 2026-09-13. Llama 3.2
    1B's tuple is the same shape WITHOUT the norms, the near-miss OPEN-OP-RANGE exists to
    catch, so the tuple is accepted with the norms and a gate on top is still refused."""
    from recipes.catalogue import require
    require("attn", head_dim=64, num_heads=32, num_kv_heads=8, rotary_dim=64,
            rope_theta=1e6, qk_norm=True, attn_gate=False)
    with pytest.raises(OpRangeError, match=r"\(64, 32, 8, 64, True, True, False, False\)"):
        require("attn", head_dim=64, num_heads=32, num_kv_heads=8, rotary_dim=64,
                rope_theta=1e6, qk_norm=True, attn_gate=True)


# ---- the per-role weight format
def test_the_short_conv_projections_reuse_the_linear_roles():
    """The sequence-mixing block's fused input projection and its output projection are the
    same two roles a DeltaNet layer has, so no new quant role is needed -- and a new role
    would appear in every spec's quant map."""
    pre = "model.layers.3."
    all_q4 = {pre + n: 5120 for n in ("shortconv.in_proj.weight", "shortconv.out_proj.weight",
                                      "mlp.up_proj.weight", "mlp.gate_proj.weight",
                                      "mlp.down_proj.weight")}
    all_q4["model.layers.2.self_attn.q_proj.weight"] = 5120
    assert quant_map_from_chunk_sizes("lfm2", all_q4) == {}, "the installed container is all 4-bit"
    q8_out = {**all_q4, pre + "shortconv.out_proj.weight": 8704}
    assert quant_map_from_chunk_sizes("lfm2", q8_out) == {"linear_out": "q8"}
    q8_in = {**all_q4, pre + "shortconv.in_proj.weight": 8704}
    assert quant_map_from_chunk_sizes("lfm2", q8_in) == {"linear": "q8"}


# ---- the fp64 reference for the short-conv block
#
# Three taps, two channels, hand-computed. in_proj rows are [B | C | u]:
#   B = (x0, x1)      C = (2*x0, 3*x1)      u = (x0 + x1, x0 - x1)
# conv weight w[c, k]; k = 2 is the current token's tap.
HID, L = 2, 3
W_IN = np.array([[1.0, 0.0], [0.0, 1.0],          # B
                 [2.0, 0.0], [0.0, 3.0],          # C
                 [1.0, 1.0], [1.0, -1.0]])        # u
W_CONV = np.array([[0.5, 0.25, 2.0],
                   [1.0, -1.0, 0.5]])
W_OUT = np.array([[1.0, 1.0], [0.0, 2.0]])
TOKENS = [np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([2.0, 0.0])]
# Bx per token: [3, -2], [0, -1], [4, 0]
WANT_OUT = [np.array([6.0, -12.0]), np.array([4.5, 9.0]), np.array([38.0, 0.0])]
WANT_STATE = [np.array([[0.0, 0.0], [3.0, -2.0]]),
              np.array([[3.0, -2.0], [0.0, -1.0]]),
              np.array([[0.0, -1.0], [4.0, 0.0]])]


def test_the_block_reproduces_three_hand_computed_tokens():
    state = np.zeros((L - 1, HID))
    for t, (x, want, want_state) in enumerate(zip(TOKENS, WANT_OUT, WANT_STATE)):
        out, state = RL.short_conv_step(x, W_IN, W_CONV, W_OUT, state)
        assert out.tolist() == want.tolist(), f"token {t}"
        assert state.tolist() == want_state.tolist(), f"token {t} state"


def test_the_cache_holds_the_gated_product_not_the_layer_input():
    """What rides in the conv state is B*u, the product the convolution actually reduces
    over -- transformers caches the same thing. Caching the block input instead would give
    the right answer only at position 0."""
    out, state = RL.short_conv_step(TOKENS[0], W_IN, W_CONV, W_OUT, np.zeros((L - 1, HID)))
    assert state[-1].tolist() == [3.0, -2.0]        # B*u, not x (1, 2) and not B (1, 2)


def test_the_newest_token_pairs_with_the_last_tap():
    """The one orientation error a transposed weight would make. With only the FIRST tap
    non-zero the very first token sees nothing, because its own tap is the LAST one."""
    first_tap = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    out, _ = RL.short_conv_step(TOKENS[0], W_IN, first_tap, W_OUT, np.zeros((L - 1, HID)))
    assert out.tolist() == [0.0, 0.0]
    last_tap = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    out, _ = RL.short_conv_step(TOKENS[0], W_IN, last_tap, W_OUT, np.zeros((L - 1, HID)))
    # conv_out = Bx = [3, -2]; y = C * conv_out = [2*3, 6*-2] = [6, -12]; W_OUT @ y
    assert out.tolist() == [-6.0, -24.0]


def test_decoding_from_a_zero_state_is_exact_prefill():
    """The padded-convolution form transformers uses for a whole prompt, against the
    one-token-at-a-time form the NPU runs. They must agree to the bit."""
    xs = np.array(TOKENS)
    seq = RL.short_conv_sequence(xs, W_IN, W_CONV, W_OUT)
    state = np.zeros((L - 1, HID))
    for t in range(len(TOKENS)):
        out, state = RL.short_conv_step(xs[t], W_IN, W_CONV, W_OUT, state)
        assert seq[t].tolist() == out.tolist(), t


def test_the_convolution_is_causal():
    """Appending a token cannot change an earlier output. The receptive field is three
    tokens back and no further, which is what makes the state two rows wide."""
    xs = np.array(TOKENS)
    a = RL.short_conv_sequence(xs, W_IN, W_CONV, W_OUT)
    b = RL.short_conv_sequence(np.vstack([xs, [[9.0, -9.0]]]), W_IN, W_CONV, W_OUT)
    assert b[:len(xs)].tolist() == a.tolist()
    # and a change four tokens back is out of reach by position 3
    xs2 = xs.copy()
    xs2[0] = [-5.0, 7.0]
    c = RL.short_conv_sequence(np.vstack([xs2, [[9.0, -9.0]]]), W_IN, W_CONV, W_OUT)
    assert c[3].tolist() == b[3].tolist()
    assert c[0].tolist() != a[0].tolist()


def test_a_conv_state_of_the_wrong_depth_is_refused():
    with pytest.raises(ValueError, match="conv state"):
        RL.short_conv_step(TOKENS[0], W_IN, W_CONV, W_OUT, np.zeros((L, HID)))


def test_an_in_projection_that_is_not_three_times_hidden_is_refused():
    with pytest.raises(ValueError, match="3 x"):
        RL.short_conv_step(TOKENS[0], W_IN[:4], W_CONV, W_OUT, np.zeros((L - 1, HID)))


def test_the_reference_computes_in_float64_whatever_it_is_given():
    state = np.zeros((L - 1, HID), np.float32)
    out, new = RL.short_conv_step(TOKENS[0].astype(np.float32), W_IN.astype(np.float32),
                                  W_CONV.astype(np.float32), W_OUT.astype(np.float32), state)
    assert out.dtype == np.float64 and new.dtype == np.float64
    assert out.tolist() == WANT_OUT[0].tolist()


# ---- which half of the replica a layer goes through
def test_the_replica_dispatches_by_layer_type():
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    assert [RL.layer_kind(spec, l) for l in range(16)] == [
        "attn" if l in ATTN_LAYERS else "short_conv" for l in range(16)]


def test_an_attention_layer_is_the_dense_replica_unchanged():
    """LFM2's attention layer is norm -> GQA with q/k RMSNorm -> residual -> norm -> silu
    FFN -> residual, which is exactly what `replica_dense.dense_decode` computes, on tensor
    names the container already uses. Reuse, not a second copy of the same math."""
    from replica_dense import dense_decode
    assert RL.attn_decode is dense_decode


def test_the_conv_state_shape_the_engine_has_to_carry():
    spec = ModelSpec.from_hf_config(HF_LFM2_1_2B)
    assert RL.conv_state_shape(spec) == (2, 2048)
    assert RL.conv_state_bytes(spec) == 2 * 2048 * 4
