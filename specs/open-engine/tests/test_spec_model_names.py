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
    "amd-llama-350m-upgraded-gguf": "AMD-Llama-350M-Upgraded-GGUF-NPU2",
    "d1-2b-gguf": "d1-2B-GGUF-NPU2",
    "d1-3b-gguf": "d1-3B-GGUF-NPU2",
    "d1-omni-2b-gguf": "d1-Omni-2B-GGUF-NPU2",
    "gemma-3-12b-it-qat-q4_0-gguf": "gemma-3-12b-it-qat-q4_0-gguf-NPU2",
    "gemma-3-4b-pt-qat-q4_0-gguf": "gemma-3-4b-pt-qat-q4_0-gguf-NPU2",
    "gemma-4-12b-it-qat-gguf": "gemma-4-12B-it-qat-GGUF-NPU2",
    "hy-mt2-7b-gguf": "Hy-MT2-7B-GGUF-NPU2",
    "hy-mt3-7b-gguf": "Hy-MT3-7B-GGUF-NPU2",
    "k2-7b": "K2-Horizon-7B-Uno-heretic-NPU2",
    "lfm2-1.2b-gguf": "LFM2-1.2B-GGUF-NPU2",
    "lfm2-1.2b-rag-gguf": "LFM2-1.2B-RAG-GGUF-NPU2",
    "lfm2-24b-a2b-gguf": "LFM2-24B-A2B-GGUF-NPU2",
    "lfm2-2.6b-transcript-gguf": "LFM2-2.6B-Transcript-GGUF-NPU2",
    "lfm2-350m-gguf": "LFM2-350M-GGUF-NPU2",
    "lfm2.5-1.2b-jp-202606-gguf": "LFM2.5-1.2B-JP-202606-GGUF-NPU2",
    "lfm2.5-1.2b-thinking-gguf": "LFM2.5-1.2B-Thinking-GGUF-NPU2",
    "lfm2.5-230m-gguf": "LFM2.5-230M-GGUF-NPU2",
    "lfm2.5-24b-a2b-gguf": "LFM2.5-24B-A2B-GGUF-NPU2",
    "lfm2.5-2.6b-gguf": "LFM2.5-2.6B-GGUF-NPU2",
    "lfm2.5-350m-gguf": "LFM2.5-350M-GGUF-NPU2",
    "lfm2.5-8b-a1b-gguf": "LFM2.5-8B-A1B-GGUF-NPU2",
    "lfm2.5-colbert-350m-gguf": "LFM2.5-ColBERT-350M-GGUF-NPU2",
    "lfm2.5-embedding-350m-gguf": "LFM2.5-Embedding-350M-GGUF-NPU2",
    "lfm2.5-encoder-230m-gguf": "LFM2.5-Encoder-230M-GGUF-NPU2",
    "lfm2.5-encoder-350m-gguf": "LFM2.5-Encoder-350M-GGUF-NPU2",
    "lfm2.5-vl-1.6b-extract-gguf": "LFM2.5-VL-1.6B-Extract-GGUF-NPU2",
    "lfm2.5-vl-1.6b-gguf": "LFM2.5-VL-1.6B-GGUF-NPU2",
    "lfm2.5-vl-3b-gguf": "LFM2.5-VL-3B-GGUF-NPU2",
    "lfm2.5-vl-450m-extract-gguf": "LFM2.5-VL-450M-Extract-GGUF-NPU2",
    "lfm2.5-vl-450m-gguf": "LFM2.5-VL-450M-GGUF-NPU2",
    "lfm2-700m-gguf": "LFM2-700M-GGUF-NPU2",
    "lfm2-8b-a1b-gguf": "LFM2-8B-A1B-GGUF-NPU2",
    "lfm2-colbert-350m-gguf": "LFM2-ColBERT-350M-GGUF-NPU2",
    "lfm2-vl-3b-gguf": "LFM2-VL-3B-GGUF-NPU2",
    "lfm3-1.7b-gguf": "LFM3-1.7B-GGUF-NPU2",
    "lfm3-audio-2b-gguf": "LFM3-Audio-2B-GGUF-NPU2",
    "lfm3-omni-2b-gguf": "LFM3-Omni-2B-GGUF-NPU2",
    "lfm3-vl-2b-gguf": "LFM3-VL-2B-GGUF-NPU2",
    "llama3.1-elm-turbo-4b-instruct-i1-gguf": "Llama3.1-elm-turbo-4B-instruct-i1-GGUF-NPU2",
    "llama-3.1-minitron-4b-width-base-gguf": "Llama-3.1-Minitron-4B-Width-Base-GGUF-NPU2",
    "llama-3.2-1b-instruct-gguf": "Llama-3.2-1B-Instruct-GGUF-NPU2",
    "llama-3.2-3b-instruct-gguf": "Llama-3.2-3B-Instruct-GGUF-NPU2",
    "llama-3.2-9b-uncensored-brainstorm-alpha-i1-gguf": "Llama-3.2-9B-Uncensored-Brainstorm-Alpha-i1-GGUF-NPU2",
    "meta-llama-3-8b-instruct-gguf": "Meta-Llama-3-8B-Instruct-GGUF-NPU2",
    "minicpm5-1b-gguf": "MiniCPM5-1B-GGUF-NPU2",
    "minicpm5-2b-gguf": "MiniCPM5-2B-GGUF-NPU2",
    "minicpm-v-4-gguf": "MiniCPM-V-4-gguf-NPU2",
    "mistral-7b-v0.3-i1-gguf": "Mistral-7B-v0.3-i1-GGUF-NPU2",
    "mistral-nemo-minitron-8b-base-gguf": "Mistral-NeMo-Minitron-8B-Base-GGUF-NPU2",
    "phi-4-mini-instruct-gguf": "Phi-4-mini-instruct-GGUF-NPU2",
    "qwen2-1.5b-instruct-gguf": "Qwen2-1.5B-Instruct-GGUF-NPU2",
    "qwen2.5-1.5b-instruct-gguf": "Qwen2.5-1.5B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-1.5b-instruct-gguf": "Qwen2.5-Coder-1.5B-Instruct-GGUF-NPU2",
    "qwen3-0.6b-gguf": "Qwen3-0.6B-GGUF-NPU2",
    "qwen3-14b-gguf": "Qwen3-14B-GGUF-NPU2",
    "qwen3-1.7b-gguf": "Qwen3-1.7B-GGUF-NPU2",
    "qwen3-4b-gguf": "Qwen3-4B-GGUF-NPU2",
    "qwen3.5-0.8b-base-gguf": "Qwen3.5-0.8B-Base-GGUF-NPU2",
    "qwen3.5-2b-gguf": "Qwen3.5-2B-GGUF-NPU2",
    "qwen3.5-4b-base-gguf": "Qwen3.5-4B-Base-GGUF-NPU2",
    "qwen3.5-9b-base-gguf": "Qwen3.5-9B-Base-GGUF-NPU2",
    "qwen3.6-27b-a3b-coder-mtp-gguf": "Qwen3.6-27B-A3B-Coder-MTP-GGUF-NPU2",
    "qwen3.6-35b-a3b-gguf": "Qwen3.6-35B-A3B-GGUF-NPU2",
    "qwen3.6-35b-a3b-i1-gguf": "Qwen3.6-35B-A3B-i1-GGUF-NPU2",
    "qwen3.8-27b-gguf": "Qwen3.8-27B-GGUF-NPU2",
    "qwen3-8b-gguf": "Qwen3-8B-GGUF-NPU2",
    "qwen3-embedding-0.6b-gguf": "Qwen3-Embedding-0.6B-GGUF-NPU2",
    "qwen3-embedding-4b-gguf": "Qwen3-Embedding-4B-GGUF-NPU2",
    "qwen3-embedding-8b-gguf": "Qwen3-Embedding-8B-GGUF-NPU2",
    "qwen3-vl-2b-instruct-gguf": "Qwen3-VL-2B-Instruct-GGUF-NPU2",
    "qwen3-vl-2b-thinking-gguf": "Qwen3-VL-2B-Thinking-GGUF-NPU2",
    "qwen3-vl-4b-instruct-gguf": "Qwen3-VL-4B-Instruct-GGUF-NPU2",
    "qwen3-vl-4b-thinking-gguf": "Qwen3-VL-4B-Thinking-GGUF-NPU2",
    "qwen3-vl-8b-thinking-gguf": "Qwen3-VL-8B-Thinking-GGUF-NPU2",
    "qwen4-neon-abliterated": "qwen4-neon-abliterated-NPU2",
    "tinyllama-2b-gguf": "Tinyllama-2B-GGUF-NPU2",
    "wepocketmodel1.0-2b-gguf": "WePocketModel1.0-2B-GGUF-NPU2",
    "wepocketmodel1.0-4b-gguf": "WePocketModel1.0-4B-GGUF-NPU2",
    "yi-9bx2-moe-i1-gguf": "Yi-9Bx2-MOE-i1-GGUF-NPU2",
    "qwen1.5-0.5b-gguf": "Qwen1.5-0.5B-GGUF-NPU2",
    "qwen1.5-0.5b-chat-gguf": "Qwen1.5-0.5B-Chat-GGUF-NPU2",
    "qwen2-1.5b-gguf": "Qwen2-1.5B-GGUF-NPU2",
    "qwen2.5-3b-instruct-gguf": "Qwen2.5-3B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-3b-instruct-gguf": "Qwen2.5-Coder-3B-Instruct-GGUF-NPU2",
    "med-llama3-0.5-i1-gguf": "Med-Llama3-0.5-i1-GGUF-NPU2",
    "llama-2-13b-chat-gguf": "Llama-2-13B-chat-GGUF-NPU2",
    "llama-2-13b-gguf": "Llama-2-13B-GGUF-NPU2",
    "ornith-1.5-9b-gguf": "Ornith-1.5-9B-GGUF-NPU2",
    "deepseek-r1-distill-llama-8b-gguf": "DeepSeek-R1-Distill-Llama-8B-GGUF-NPU2",
    "deepseek-r1-0528-qwen3-8b-gguf": "DeepSeek-R1-0528-Qwen3-8B-GGUF-NPU2",
    "meta-llama-3.1-8b-i1-gguf": "Meta-Llama-3.1-8B-i1-GGUF-NPU2",
    "yi-coder-9b-gguf": "Yi-Coder-9B-GGUF-NPU2",
    "userlm-2.0-gguf": "UserLM-2.0-GGUF-NPU2",
    "userlm-8b-i1-gguf": "UserLM-8b-i1-GGUF-NPU2",
    "qwen3-vl-8b-instruct-gguf": "Qwen3-VL-8B-Instruct-GGUF-NPU2",
    "pocket-35b-gguf": "POCKET-35B-GGUF-NPU2",
    "deepthought-moe-8x3b-r1-llama-3.2-reasoning-18b-i1-gguf": "DeepThought-MOE-8X3B-R1-Llama-3.2-Reasoning-18B-i1-GGUF-NPU2",
    "tinyllama-1.1b-32k-i1-gguf": "TinyLlama-1.1B-32k-i1-GGUF-NPU2",
    "qwen3-next-80b-a3b-instruct-gguf": "Qwen3-Next-80B-A3B-Instruct-GGUF-NPU2",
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
