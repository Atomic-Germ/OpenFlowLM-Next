# Traces: OPEN-SPEC-DERIVE (canonical spec: specs/open-engine/spec.md)
"""ModelSpec from an HF config.json and from GGUF metadata; unknown / missing keys are named."""
from __future__ import annotations

import pytest

from recipes.load import default_spec
from recipes.spec import FULL, LINEAR, ModelSpec, SpecError, hf_model_types

# the fields of ~/.oflm/models/Qwen3.6-35B-A3B-NPU2/config.json the derivation reads
HF_QWEN36 = {
    "model_type": "qwen3_5_moe", "hidden_size": 2048, "num_hidden_layers": 40, "full_attention_interval": 4,
    "head_dim": 256, "num_attention_heads": 16, "num_key_value_heads": 2, "attn_output_gate": True,
    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128,
    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512, "rms_norm_eps": 1e-06, "vocab_size": 248320,
}

# what llama.cpp's converter writes for the same model (arch qwen35moe / qwen3next keys)
GGUF_QWEN36 = {
    "general.architecture": "qwen35moe",
    "qwen35moe.embedding_length": 2048, "qwen35moe.block_count": 40, "qwen35moe.vocab_size": 248320,
    "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2,
    "qwen35moe.attention.key_length": 256, "qwen35moe.rope.dimension_count": 64,
    "qwen35moe.rope.freq_base": 10000000.0, "qwen35moe.full_attention_interval": 4,
    "qwen35moe.ssm.conv_kernel": 4, "qwen35moe.ssm.inner_size": 4096, "qwen35moe.ssm.state_size": 128,
    "qwen35moe.ssm.group_count": 16, "qwen35moe.ssm.time_step_rank": 32,
    "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8,
    "qwen35moe.expert_feed_forward_length": 512, "qwen35moe.expert_shared_feed_forward_length": 512,
    "qwen35moe.attention.layer_norm_rms_epsilon": 1e-06,
}


def strip(s: ModelSpec) -> dict:
    d = s.to_dict()
    d.pop("extra")
    return d


def test_hf_config_gives_the_checked_in_27b_spec():
    s = ModelSpec.from_hf_config(HF_QWEN36, real_vocab=248070)
    assert strip(s) == strip(default_spec())
    assert s.layer_types[3] == FULL and s.layer_types[0] == LINEAR and s.layer_types.count(FULL) == 10
    assert s.rotary_dim == 64 and s.lin_qkv_dim == 8192 and s.attn_q_width == 4096


def test_the_text_only_moe_model_type_derives_the_same_spec():
    """Ornith-1.0-35B-A3B is `Qwen3_5MoeForCausalLM` / `qwen3_5_moe_text`: the VLM
    wrapper's text tower shipped on its own. Every field the recipe and the config check
    read is the VLM's, so it derives through the same builder and lands on the same
    kernels -- the alias `gemma3_text` and `qwen3_5_text` already have."""
    s = ModelSpec.from_hf_config(dict(HF_QWEN36, model_type="qwen3_5_moe_text"), real_vocab=248070)
    ref = ModelSpec.from_hf_config(HF_QWEN36, real_vocab=248070)
    assert strip(s) == strip(ref) and s.family == "qwen36moe"
    assert hf_model_types("qwen36moe") == ["qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"]


def test_hf_layer_types_list_wins_over_the_interval():
    cfg = dict(HF_QWEN36, layer_types=[LINEAR] * 39 + [FULL])
    s = ModelSpec.from_hf_config(cfg)
    assert s.layer_types.count(FULL) == 1


def test_gguf_metadata_gives_the_same_hyperparameters():
    s = ModelSpec.from_gguf_metadata(GGUF_QWEN36)
    ref = strip(default_spec())
    got = strip(s)
    assert got.pop("real_vocab") == 248320      # GGUF metadata has no tokenizer-side count
    ref.pop("real_vocab")
    assert got == ref


def test_candidate_shared_expert_count_without_length_uses_routed_width():
    """MiniCPM5-MoE names expert_shared_count=1 but no shared length.

    The candidate must not read as a dense model (every MoE recipe refuses
    that shape for the wrong reason): the shared expert runs at the routed
    width, which is also what its config.json says."""
    md = {
        "general.architecture": "minicpm5_moe",
        "minicpm5_moe.block_count": 28, "minicpm5_moe.embedding_length": 2048,
        "minicpm5_moe.attention.head_count": 32, "minicpm5_moe.attention.head_count_kv": 2,
        "minicpm5_moe.attention.key_length": 128, "minicpm5_moe.rope.dimension_count": 128,
        "minicpm5_moe.rope.freq_base": 5000000.0, "minicpm5_moe.vocab_size": 130560,
        "minicpm5_moe.feed_forward_length": 8192, "minicpm5_moe.expert_count": 160,
        "minicpm5_moe.expert_used_count": 16, "minicpm5_moe.expert_feed_forward_length": 512,
        "minicpm5_moe.expert_shared_count": 1, "minicpm5_moe.leading_dense_block_count": 1,
    }
    s = ModelSpec.from_gguf_candidate(md, "qwen36moe")
    assert s.shared_expert_intermediate == 512
    assert s.dense_lead == 1


def test_unknown_family_names_the_key():
    with pytest.raises(SpecError, match="model_type 'mamba'"):
        ModelSpec.from_hf_config(dict(HF_QWEN36, model_type="mamba"))
    with pytest.raises(SpecError, match="general.architecture 'mamba'"):
        ModelSpec.from_gguf_metadata({"general.architecture": "mamba"})


def test_missing_key_is_named():
    cfg = dict(HF_QWEN36)
    del cfg["linear_num_value_heads"]
    with pytest.raises(SpecError, match="'linear_num_value_heads'"):
        ModelSpec.from_hf_config(cfg)
    md = dict(GGUF_QWEN36)
    del md["qwen35moe.expert_count"]
    with pytest.raises(SpecError, match="'qwen35moe.expert_count'"):
        ModelSpec.from_gguf_metadata(md)


def test_json_round_trip_and_hash():
    s = default_spec()
    again = ModelSpec.from_json(s.to_json())
    assert again == s and again.spec_hash() == s.spec_hash()
    with pytest.raises(SpecError, match="unknown ModelSpec field"):
        ModelSpec.from_dict(dict(s.to_dict(), bogus=1))


# a Bonsai-shaped qwen35 GGUF: the same geometry as a dense Qwen3.5 plus the
# prism.hadamard.* rotated-basis metadata llama.cpp writes for the ternary files
GGUF_QWEN35_HADAMARD = {
    "general.architecture": "qwen35",
    "qwen35.embedding_length": 2048, "qwen35.block_count": 40, "qwen35.vocab_size": 248320,
    "qwen35.attention.head_count": 16, "qwen35.attention.head_count_kv": 2,
    "qwen35.attention.key_length": 256, "qwen35.rope.dimension_count": 64,
    "qwen35.rope.freq_base": 10000000.0, "qwen35.full_attention_interval": 4,
    "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.inner_size": 4096, "qwen35.ssm.state_size": 128,
    "qwen35.ssm.group_count": 16, "qwen35.ssm.time_step_rank": 32,
    "qwen35.feed_forward_length": 6144, "qwen35.attention.layer_norm_rms_epsilon": 1e-06,
    "prism.hadamard.version": 2,
    "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
    "prism.hadamard.block_size": 1024,
    "prism.hadamard.sign_mode": "explicit",
    "prism.hadamard.sign_values": [1, -1] * 512,
    "prism.hadamard.sign_widths": [2048, 6144],
    "prism.hadamard.weight_names": ["blk.0.attn_qkv.weight", "blk.0.ffn_down.weight"],
    "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
    "prism.hadamard.gdn_v_grouped": True,
}


def test_gguf_hadamard_metadata_lands_in_extra():
    s = ModelSpec.from_gguf_metadata(GGUF_QWEN35_HADAMARD)
    assert s.family == "qwen35"
    assert s.extra["rotated_basis"] == "normalized-sylvester-walsh-hadamard"
    h = s.extra["hadamard"]
    assert h["version"] == 2 and h["block_size"] == 1024
    assert h["sign_mode"] == "explicit" and h["sign_widths"] == [2048, 6144]
    assert h["weight_names"] and h["inverse_weight_names"] == ["token_embd.weight"]
    # the gated-delta ssm_out value-head permutation, and the head counts it needs
    assert h["gdn_v_grouped"] is True
    assert h["n_v"] == 32 and h["n_k"] == 16   # ssm.time_step_rank / ssm.group_count


def test_gguf_without_hadamard_carries_no_flag():
    md = {k: v for k, v in GGUF_QWEN35_HADAMARD.items() if not k.startswith("prism.")}
    s = ModelSpec.from_gguf_metadata(md)
    assert "rotated_basis" not in s.extra and "hadamard" not in s.extra


def test_hadamard_flag_is_outside_the_kernel_hash():
    """The rotated basis changes engine/loader behaviour, never the compiled kernels:
    a Bonsai file and a plain qwen35 file of the same geometry share a kernel hash."""
    plain = ModelSpec.from_gguf_metadata(
        {k: v for k, v in GGUF_QWEN35_HADAMARD.items() if not k.startswith("prism.")})
    rotated = ModelSpec.from_gguf_metadata(GGUF_QWEN35_HADAMARD)
    assert plain.kernel_hash() == rotated.kernel_hash()
    assert plain.extra.get("rotated_basis") != rotated.extra.get("rotated_basis")


def test_hadamard_flag_changes_the_spec_hash_not_the_kernel_hash():
    """The un-fold needs its OWN manifest (spec_hash), but reuses the same xclbins
    (kernel_hash). Otherwise `oflm add` matches Bonsai to a plain qwen35 manifest with no
    `hadamard` section and the engine never un-folds."""
    plain = ModelSpec.from_gguf_metadata(
        {k: v for k, v in GGUF_QWEN35_HADAMARD.items() if not k.startswith("prism.")})
    rotated = ModelSpec.from_gguf_metadata(GGUF_QWEN35_HADAMARD)
    assert plain.spec_hash() != rotated.spec_hash()
    assert plain.kernel_hash() == rotated.kernel_hash()


def test_engine_family_alias_shares_the_kernel_hash():
    """Phi-4-mini: config says `phi4`, kernels were built under `phi3`.

    Family names the engine/adapter; the recipe decides the kernels. When the
    two names share a recipe they MUST share a kernel hash or `oflm add` refuses
    a set whose geometry exactly fits -- a circular build/refuse loop.
    """
    base = ModelSpec.from_hf_config(dict(HF_QWEN36))
    a = ModelSpec.from_dict(dict(base.to_dict(), family="phi3"))
    b = ModelSpec.from_dict(dict(base.to_dict(), family="phi4"))
    assert a.kernel_hash() == b.kernel_hash()
    # The full spec hash still differs: it names the engine identity.
    assert a.spec_hash() != b.spec_hash()
    # A genuinely different recipe must still have a different kernel hash.
    c = ModelSpec.from_dict(dict(base.to_dict(), family="gemma3"))
    assert c.kernel_hash() != a.kernel_hash()


def test_rope_theta_is_outside_the_kernel_hash():
    """Theta is manifest/host-side (the cos/sin table is built from it on the
    host; no compiled piece consumes it), so two specs differing only in
    rope_theta need the same kernels -- Mistral-FT (10000) runs on Mathstral's
    set (1000000) with only the manifest's rope fields rewritten. The vocab
    asymmetry still applies on top: the narrower set cannot serve the wider
    head, theta notwithstanding."""
    import dataclasses
    base = ModelSpec.from_hf_config(dict(HF_QWEN36))
    other = dataclasses.replace(base, rope_theta=10000.0, rope_local_theta=5000.0)
    assert other.kernel_hash() == base.kernel_hash()
    assert other.spec_hash() != base.spec_hash()
    wide = dataclasses.replace(other, vocab=base.vocab + 64)
    assert wide.serves(base) is None
    assert base.serves(wide) is not None


def test_repo_gguf_url_finds_a_split_quant_subdirectory(monkeypatch):
    """Unsloth's UD quants live in subdirectories; a root-only scan misses them."""
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    path = root / "utilities" / "gen-kernel-spec.py"
    spec = importlib.util.spec_from_file_location("gen_kernel_spec_under_test", path)
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gen
    spec.loader.exec_module(gen)

    sys.path.insert(0, str(root / "utilities" / "oflm-add"))
    import oflm_add  # noqa: PLC0415
    stem = "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL"
    tree = [{"path": "README.md"},
            {"path": f"{stem}-00002-of-00004.gguf"},
            {"path": f"{stem}-00001-of-00004.gguf"}]
    monkeypatch.setattr(oflm_add, "hf_file_tree", lambda _repo: tree)
    url = gen.repo_gguf_url("unsloth/Qwen3.8-Flash-Next-GGUF")
    assert url == ("https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/"
                   f"{stem}-00001-of-00004.gguf")
