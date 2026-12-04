# Traces: OPEN-FAMILY-ADDITION / new-family-package
"""A MoE architecture must not be routed to a dense recipe by a name substring.

`Qwen3MoeForCausalLM` contains `qwen3`, and a prefix probe mapped it to the
dense `qwen3` recipe -- which then built a garbage dense spec (layer_types 28
vs num_layers 48) and reported a spurious wall. The rules under test:

  * an unmapped `model_type` / architecture returns None, never a substring guess;
  * the geometry-based scorer (`build-new-family.nearest_recipe`) picks the MoE
    recipe from the numbers (`num_experts`), not from the name.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GEN = _load("family_routing_gen", ROOT / "utilities" / "gen-kernel-spec.py")
BNF = _load("family_routing_bnf", ROOT / "utilities" / "build-new-family.py")
RFA = _load("family_routing_rfa", ROOT / "utilities" / "register-family-alias.py")

sys.path.insert(0, str(ROOT / "utilities" / "oflm-add"))
import oflm_add  # noqa: E402


MOE_CFG = {
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768,
    "hidden_size": 2048, "num_hidden_layers": 48,
}


def test_gen_kernel_spec_does_not_guess_a_moe_from_a_substring():
    assert GEN.family_from_config(MOE_CFG) is None
    # The dense name still resolves exactly.
    assert GEN.family_from_config({"model_type": "qwen3"}) == "qwen3"


def test_oflm_add_does_not_guess_a_moe_from_a_substring():
    assert oflm_add.family_from_config_dict(MOE_CFG) is None
    assert oflm_add.family_from_config_dict({"model_type": "qwen3"}) == "qwen3"


def test_nearest_recipe_routes_a_moe_to_the_moe_recipe():
    kv = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 48,
        "qwen3moe.embedding_length": 2048,
        "qwen3moe.feed_forward_length": 6144,
        "qwen3moe.vocab_size": 151936,
        "qwen3moe.attention.head_count": 16,
        "qwen3moe.attention.head_count_kv": 2,
        "qwen3moe.attention.key_length": 128,
        "qwen3moe.rope.dimension_count": 128,
        "qwen3moe.rope.freq_base": 5_000_000.0,
        "qwen3moe.expert_count": 128,
        "qwen3moe.expert_used_count": 8,
        "qwen3moe.expert_feed_forward_length": 768,
    }
    tensors = [
        ("token_embd.weight", 0, [151936, 2048]),
        ("blk.0.ffn_up_exps.weight", 0, [128 * 768, 2048]),
    ]
    facts = BNF.GGUFFacts(arch="qwen3moe", family="qwen3moe", kv=kv, tensors=tensors)
    cand = BNF.candidate_spec(facts, "qwen3moe")
    # The candidate is a whole, loadable spec: no layer_types/num_layers mismatch.
    assert cand["num_layers"] == 48 and len(cand["layer_types"]) == 48
    assert (cand["num_experts"], cand["experts_per_tok"], cand["moe_intermediate"]) == (128, 8, 768)
    family, _ = BNF.nearest_recipe(cand, facts)
    assert family == "qwen36moe"


QWEN35X_KV = {
    "general.architecture": "qwen35x",
    "qwen35x.block_count": 32,
    "qwen35x.embedding_length": 2560,
    "qwen35x.feed_forward_length": 9216,
    "qwen35x.vocab_size": 248320,
    "qwen35x.attention.head_count": 16,
    "qwen35x.attention.head_count_kv": 4,
    "qwen35x.attention.key_length": 256,
    "qwen35x.rope.dimension_count": 64,
    "qwen35x.rope.freq_base": 10_000_000.0,
    "qwen35x.full_attention_interval": 4,
    "qwen35x.ssm.conv_kernel": 4,
    "qwen35x.ssm.group_count": 16,
    "qwen35x.ssm.time_step_rank": 32,
    "qwen35x.ssm.state_size": 128,
    "qwen35x.ssm.inner_size": 4096,
    "qwen35x.attention.layer_norm_rms_epsilon": 1e-6,
}


def test_name_only_source_reads_a_renamed_arch():
    """qwen35x is qwen35's keys under a new arch name: the family's builder reads
    them unchanged and returns the FULL spec (the candidate would drop the
    linear/conv geometry)."""
    spec = BNF.name_only_source(dict(QWEN35X_KV), "qwen35")
    assert spec is not None
    assert spec["family"] == "qwen35"
    assert (spec["lin_key_heads"], spec["lin_value_heads"], spec["conv_kernel"]) == (16, 32, 4)


def test_name_only_source_refuses_a_different_architecture():
    """qwen3moe (plain attention MoE) has no ssm.* keys; qwen36moe's builder
    refuses it, so it is a real port, not a rename."""
    kv = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 48,
        "qwen3moe.embedding_length": 2048,
        "qwen3moe.vocab_size": 151936,
        "qwen3moe.attention.head_count": 16,
        "qwen3moe.attention.head_count_kv": 2,
        "qwen3moe.attention.key_length": 128,
        "qwen3moe.rope.dimension_count": 128,
        "qwen3moe.rope.freq_base": 5_000_000.0,
        "qwen3moe.expert_count": 128,
        "qwen3moe.expert_used_count": 8,
        "qwen3moe.expert_feed_forward_length": 768,
    }
    assert BNF.name_only_source(kv, "qwen36moe") is None


def test_runtime_family_maps_the_recipe_name_to_the_registry_name():
    """spec.py and the runtime name families differently; the alias registrar
    must write the runtime name ('qwen3.5'), not the recipe one ('qwen35')."""
    assert RFA.runtime_family("qwen35") == "qwen3.5"
    assert RFA.runtime_family("qwen36moe") == "qwen3.6-moe"
    assert RFA.runtime_family("qwen3") == "qwen3"      # the dense names agree
    assert RFA.runtime_family("llama3") == "llama3"


def test_resolve_source_family_accepts_every_namespace():
    # the recipe family, an arch, a model_type and the runtime name all resolve
    # to the same spec.py family.
    assert BNF.resolve_source_family("qwen36moe") == "qwen36moe"
    assert BNF.resolve_source_family("qwen35moe") == "qwen36moe"
    assert BNF.resolve_source_family("qwen3_5_moe") == "qwen36moe"
    assert BNF.resolve_source_family("qwen3.6-moe") == "qwen36moe"


def test_alias_kind_distinguishes_model_type_from_arch():
    assert BNF.alias_kind("qwen3_5_moe") == "model_type"   # spec.py HF_FAMILIES has it
    assert BNF.alias_kind("qwen35moe") == "arch"           # spec.py GGUF_FAMILIES has it
    assert BNF.alias_kind("brand-new-arch") == "arch"      # a new name defaults to arch


def test_validate_reports_missing_prerequisites(monkeypatch, capsys):
    """The numeric gate auto-derives what it can; when the toolchain is absent it
    names what is missing instead of silently skipping the numbers."""
    import types
    monkeypatch.setattr(BNF, "ensure_cli", lambda env: None)
    monkeypatch.setattr(BNF, "ensure_ref_dump", lambda: None)
    args = types.SimpleNamespace(cli="", ref_model="", install_dir="", ids="1,2,3",
                                 work="", base_set="")
    BNF.validate(args, {}, BNF.Derived(), "")
    err = capsys.readouterr().err
    assert "missing" in err
    assert "open_qwen36_cli" in err
    assert "the installed model" in err




