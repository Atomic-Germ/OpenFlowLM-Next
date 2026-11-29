# Traces: OPEN-SPEC-DERIVE (canonical spec: specs/open-engine/spec.md)
"""Every shipped spec names the model it builds kernels for, and no two claim
the same one.

`extra.model` is the export destination: `export_qwen36_kernels.py` writes
`src/xclbins/<extra.model>/open_kernels`, and `oflm add` links a converted
model's kernels by that same name. Two specs sharing a name means one silently
overwrites the other -- gemma3-12b shipped as "Gemma3-4B-NPU2" and the 4B sets
were overwritten on every full export (#54, fixed here). A name that does not
match the spec's own family and size is the same mistake waiting to happen, so
both are refused.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

SPECS = Path(__file__).resolve().parents[3] / "open_kernels" / "recipes" / "specs"

# The name a spec's file implies: <family>-<size>, e.g. gemma3-12b -> Gemma3-12B-NPU2.
# A few specs are named after something other than their size (a distilled
# fine-tune, a MoE's parameter count); they are listed with what they must say.
EXPECTED = {
    "qwen35-0.8b": "Qwen3.5-0.8B-NPU2",
    "qwen35-2b": "Qwen3.5-2B-NPU2",
    "qwen35-4b": "Qwen3.5-4B-NPU2",
    "qwen35-9b": "Qwen3.5-9B-NPU2",
    "qwen35-27b": "Qwen3.8-27B-NPU2",
    "k2-horizon-3.7b": "K2-Horizon-3.7B-NPU2",
    "k2-horizon-7b": "K2-Horizon-7B-NPU2",
    "qwen36-35b-a3b": "Qwen3.6-35B-A3B-NPU2",
    "hy-mt2-7b": "Hy-MT2-7B-NPU2",
    "lfm2-1.2b": "LFM2-1.2B-NPU2",
    "minicpm5-2b": "MiniCPM5-2B-NPU2",
    "phi4-mini-4b": "Phi4-mini-Instruct-NPU2",
    "llama31-8b": "Llama-3.1-8B-NPU2",
    "granite42-3b": "Granite-4.2-3B-NPU2",
    "qwen25-3b": "Qwen2.5-3B-Instruct-NPU2",
    "qwen3-4b": "Qwen3-4B-NPU2",
    "qwen3-8b": "Qwen3-8B-NPU2",
    "qwen3-0.6b": "Qwen3-0.6B-NPU2",
    "qwen3-1.7b": "Qwen3-1.7B-NPU2",
    "lfm2-2.6b": "LFM2-2.6B-NPU2",
    "llama32-1b": "Llama-3.2-1B-NPU2",
    "llama32-3b": "Llama-3.2-3B-NPU2",
    "nanbeige41-3b": "Nanbeige4.1-3B-NPU2",
    "qwen3-14b": "Qwen3-14B-NPU2",
    "llama3-8b": "Llama-3-8B-NPU2",
    "qwen3vl-4b": "Qwen3-VL-4B-Instruct-NPU2",
    "qwen3vl-8b": "Qwen3-VL-8B-Instruct-NPU2",
    "gemma-4-12b-it-npu2": "gemma-4-12B-it-NPU2",
    "hy-mt1.5-1.8b-i1-gguf": "HY-MT1.5-1.8B-i1-GGUF-NPU2",
    "qwen2.5-1.5b-instruct-i1-gguf": "Qwen2.5-1.5B-Instruct-i1-GGUF-NPU2",
    "qwen3-vl-2b-instruct-i1-gguf": "Qwen3-VL-2B-Instruct-i1-GGUF-NPU2",
    "llama-3.2-1b-instruct-i1-gguf": "Llama-3.2-1B-Instruct-i1-GGUF-NPU2",
    "llama-3.2-3b-instruct-i1-gguf": "Llama-3.2-3B-Instruct-i1-GGUF-NPU2",
    "hy-mt1.5-7b-i1-gguf": "HY-MT1.5-7B-i1-GGUF-NPU2",
    "llama3-2b-base-i1-gguf": "Llama3-2B-Base-i1-GGUF-NPU2",
    "llama-3.1-minitron-4b-width-base-gguf": "Llama-3.1-Minitron-4B-Width-Base-GGUF-NPU2",
    "mistral-nemo-minitron-8b-base-chatml-gguf": "Mistral-NeMo-Minitron-8B-Base-ChatML-GGUF-NPU2",
    "mistral-nemo-minitron-8b-chat-gguf": "Mistral-NeMo-Minitron-8B-Chat-GGUF-NPU2",
    "deepseek-r1-distill-qwen-1.5b-gguf": "DeepSeek-R1-Distill-Qwen-1.5B-GGUF-NPU2",
    "qwen3-8b-gguf": "Qwen3-8B-GGUF-NPU2",
    "lfm2-700m-gguf": "LFM2-700M-GGUF-NPU2",
    "qwen2.5-1.5b-instruct-gguf": "Qwen2.5-1.5B-Instruct-GGUF-NPU2",
    "lfm2-350m-gguf": "LFM2-350M-GGUF-NPU2",
    "qwen3-coder-30b-a3b-instruct-gguf": "Qwen3-Coder-30B-A3B-Instruct-GGUF-NPU2",
    "qwen3-30b-a3b-instruct-2507-gguf": "Qwen3-30B-A3B-Instruct-2507-GGUF-NPU2",
    "qwen3-30b-a3b-gguf": "Qwen3-30B-A3B-GGUF-NPU2",
    "qwen3-4b-thinking-2507-gguf": "Qwen3-4B-Thinking-2507-GGUF-NPU2",
    "phi-4-mini-reasoning-gguf": "Phi-4-mini-reasoning-GGUF-NPU2",
    "hunyuan-a13b-instruct-gguf": "Hunyuan-A13B-Instruct-GGUF-NPU2",
    "nanbeige4.1-3b-i1-gguf": "Nanbeige4.1-3B-i1-GGUF-NPU2",
    "llama-3.2-3b-gguf": "Llama-3.2-3B-GGUF-NPU2",
    "lfm3-1.7b-gguf": "LFM3-1.7B-GGUF-NPU2",
    "lfm2.5-24b-a2b-gguf": "LFM2.5-24B-A2B-GGUF-NPU2",
    "lfm2.5-8b-a1b-gguf": "LFM2.5-8B-A1B-GGUF-NPU2",
    "lfm2-1.2b-gguf": "LFM2-1.2B-GGUF-NPU2",
    "gemma-4-12b-it-qat-gguf": "gemma-4-12B-it-qat-GGUF-NPU2",
    "lfm2.5-230m-gguf": "LFM2.5-230M-GGUF-NPU2",
    "qwen3-0.6b-gguf": "Qwen3-0.6B-GGUF-NPU2",
    "qwen3.5-0.8b-gguf": "Qwen3.5-0.8B-GGUF-NPU2",
    "lfm2.5-1.2b-thinking-gguf": "LFM2.5-1.2B-Thinking-GGUF-NPU2",
    "lfm2.5-vl-1.6b-gguf": "LFM2.5-VL-1.6B-GGUF-NPU2",
    "lfm2.5-1.2b-instruct-gguf": "LFM2.5-1.2B-Instruct-GGUF-NPU2",
    "llama-3.2-1b-instruct-gguf": "Llama-3.2-1B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-1.5b-instruct-128k-gguf": "Qwen2.5-Coder-1.5B-Instruct-128K-GGUF-NPU2",
    "qwen2.5-coder-1.5b-instruct-gguf": "Qwen2.5-Coder-1.5B-Instruct-GGUF-NPU2",
    "qwen2-falcon-h1-1.5b-instruct": "Falcon-H1-1.5B-Instruct-GGUF-NPU2",
    "qwen3-vl-2b-instruct-1m-gguf": "Qwen3-VL-2B-Instruct-1M-GGUF-NPU2",
    "qwen3-vl-2b-thinking-1m-gguf": "Qwen3-VL-2B-Thinking-1M-GGUF-NPU2",
    "qwen3-vl-2b-instruct-gguf": "Qwen3-VL-2B-Instruct-GGUF-NPU2",
    "qwen3-vl-2b-thinking-gguf": "Qwen3-VL-2B-Thinking-GGUF-NPU2",
    "qwen3-1.7b-gguf": "Qwen3-1.7B-GGUF-NPU2",
    "internvl3-2b-instruct-gguf": "InternVL3-2B-Instruct-GGUF-NPU2",
    "internvl3-2b-gguf": "InternVL3-2B-GGUF-NPU2",
    "qwen3.5-2b-gguf": "Qwen3.5-2B-GGUF-NPU2",
    "lfm2-2.6b-exp-gguf": "LFM2-2.6B-Exp-GGUF-NPU2",
    "lfm2.5-vl-3b-gguf": "LFM2.5-VL-3B-GGUF-NPU2",
    "hunyuan-smollm3-3b-128k": "SmolLM3-3B-128K-GGUF-NPU2",
    "hunyuan-smollm3-3b": "SmolLM3-3B-GGUF-NPU2",
    "qwen2-nanonets-ocr-s": "Nanonets-OCR-s-GGUF-NPU2",
    "llama-3.1-nemotron-nano-4b-v1.1-i1-gguf": "Llama-3.1-Nemotron-Nano-4B-v1.1-i1-GGUF-NPU2",
    "qwen2.5-vl-3b-instruct-gguf": "Qwen2.5-VL-3B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-3b-instruct-i1-gguf": "Qwen2.5-Coder-3B-Instruct-i1-GGUF-NPU2",
    "qwen2-falcon-h1-3b-instruct-i1": "Falcon-H1-3B-Instruct-i1-GGUF-NPU2",
    "deepseek-v4-pro-qwen3.5-9b-i1-gguf": "DeepSeek-V4-Pro-Qwen3.5-9B-i1-GGUF-NPU2",
    "qwen3.8-27b-i1-gguf": "Qwen3.8-27B-i1-GGUF-NPU2",
    "qwen3.6-35b-a3b-i1-gguf": "Qwen3.6-35B-A3B-i1-GGUF-NPU2",
    "qwen3-8b-base-i1-gguf": "Qwen3-8B-Base-i1-GGUF-NPU2",
    "qwen3-8b-i1-gguf": "Qwen3-8B-i1-GGUF-NPU2",
    "qwen3-0.6b-base-i1-gguf": "Qwen3-0.6B-Base-i1-GGUF-NPU2",
    "qwen3-4b-instruct-2507-i1-gguf": "Qwen3-4B-Instruct-2507-i1-GGUF-NPU2",
    "qwen3.5-27b-i1-gguf": "Qwen3.5-27B-i1-GGUF-NPU2",
    "qwen3-14b-base-i1-gguf": "Qwen3-14B-Base-i1-GGUF-NPU2",
    "ornith-1.5-35b-a3b-i1-gguf": "Ornith-1.5-35B-A3B-i1-GGUF-NPU2",
    "ornith-1.0-35b-gguf": "Ornith-1.0-35B-GGUF-NPU2",
    "ornith-1.0-9b-gguf": "Ornith-1.0-9B-GGUF-NPU2",
    "gemma3-flint": "Flint-GGUF-NPU2",
    "ternary-bonsai-2-4b-gguf": "Ternary-Bonsai-2-4B-gguf-NPU2",
    "ternary-bonsai-2.5-27b-gguf": "Ternary-Bonsai-2.5-27B-GGUF-NPU2",
    "ternary-bonsai-2-27b-gguf": "Ternary-Bonsai-2-27B-gguf-NPU2",
    "ternary-bonsai-2.5-27b-qsa-gguf": "Ternary-Bonsai-2.5-27B-QSA-GGUF-NPU2",
    "deepseek-r1-distill-llama-8b": "DeepSeek-R1-Distill-Llama-8B-NPU2",
    "deepseek-r1-distill-qwen-1.5b-i1-gguf": "DeepSeek-R1-Distill-Qwen-1.5B-i1-GGUF-NPU2",
    "qwen3-coder-next-gguf": "Qwen3-Coder-Next-GGUF-NPU2",
    "yi-1.5-9b-i1-gguf": "Yi-1.5-9B-i1-GGUF-NPU2",
    "qwen3-omni-30b-a3b-instruct-gguf": "Qwen3-Omni-30B-A3B-Instruct-GGUF-NPU2",
    "meta-llama-3-8b-instruct-gguf": "Meta-Llama-3-8B-Instruct-GGUF-NPU2",
    "llama-3.2-3b-instruct-gguf": "Llama-3.2-3B-Instruct-GGUF-NPU2",
    "mistral-11b-v0.1-gguf": "Mistral-11B-v0.1-GGUF-NPU2",
    "llama-3-12b-instruct-i1-gguf": "llama-3-12b-Instruct-i1-GGUF-NPU2",
    "qwen2.5-3b-i1-gguf": "Qwen2.5-3B-i1-GGUF-NPU2",
    "llama-3.2-nemotron-3b-i1-gguf": "Llama-3.2-Nemotron-3B-i1-GGUF-NPU2",
    "phi3-phi-4-mini-instruct": "Phi-4-mini-instruct-GGUF-NPU2",
    "hy-mt3-7b-gguf": "Hy-MT3-7B-GGUF-NPU2",
    "qwen3.8-27b-gsq-rco-gguf": "Qwen3.8-27B-GSQ-RCO-GGUF-NPU2",
    "granite-4.2-8b-i1": "granite-4.2-8b-i1-GGUF-NPU2",
}


def expected_model(stem: str) -> str:
    if stem in EXPECTED:
        return EXPECTED[stem]
    family, _, size = stem.rpartition("-")
    assert family and size, f"{stem}: expected <family>-<size>"
    # gemma3-4b -> Gemma3-4B-NPU2: the family is a brand, the size is shouted.
    return f"{family}-{size.upper()}-NPU2".replace("gemma3", "Gemma3")


def specs() -> list[Path]:
    return sorted(SPECS.glob("*.json"))


def test_specs_are_present():
    # A glob that matches nothing would make every test below pass vacuously.
    assert len(specs()) >= 12


@pytest.mark.parametrize("path", specs(), ids=lambda p: p.stem)
def test_model_name_matches_the_spec(path: Path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    model = spec.get("extra", {}).get("model")
    assert model, f"{path.name}: extra.model is what the export is named after"
    want = expected_model(path.stem)
    assert model == want, f"{path.name} ({spec['family']}) exports as {model}; it should be {want}"


def test_no_two_specs_claim_one_model():
    seen: dict[str, str] = {}
    for path in specs():
        model = json.loads(path.read_text(encoding="utf-8")).get("extra", {}).get("model")
        if model is None:
            continue
        assert model not in seen, (
            f"{path.name} and {seen[model]} both export as {model}; the second one "
            "overwrites the first in src/xclbins"
        )
        seen[model] = path.name


@pytest.mark.parametrize("path", specs(), ids=lambda p: p.stem)
def test_model_name_is_a_plain_directory_component(path: Path):
    model = json.loads(path.read_text(encoding="utf-8")).get("extra", {}).get("model", "")
    assert model and "/" not in model and not model.startswith(".")
    # It becomes a path under src/xclbins and a store directory name.
    assert re.fullmatch(r"[A-Za-z0-9._-]+", model), f"{path.name}: {model!r} is not a safe directory name"
