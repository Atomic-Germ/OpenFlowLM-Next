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
    "deepseek-r1-0528-qwen3-8b-gguf": "DeepSeek-R1-0528-Qwen3-8B-GGUF-NPU2",
    "gemma-4-12b-it-qat-q4_0-gguf": "gemma-4-12B-it-qat-q4_0-gguf-NPU2",
    "gpt-oss-20b-gguf": "gpt-oss-20b-NPU2",
    "gpt-oss-20b-mxfp4-q4": "gpt-oss-20b-MXFP4-Q4-NPU2",
    "hy-mt1.5-7b-gguf": "HY-MT1.5-7B-GGUF-NPU2",
    "hy-mt2-7b-gguf": "Hy-MT2-7B-GGUF-NPU2",
    "hy-mt3-7b-gguf": "Hy-MT3-7B-GGUF-NPU2",
    "lfm2-1.2b-extract-gguf": "LFM2-1.2B-Extract-GGUF-NPU2",
    "lfm2-1.2b-gguf": "LFM2-1.2B-GGUF-NPU2",
    "lfm2-1.2b-rag-gguf": "LFM2-1.2B-RAG-GGUF-NPU2",
    "lfm2-1.2b-tool-gguf": "LFM2-1.2B-Tool-GGUF-NPU2",
    "lfm2-24b-a2b-gguf": "LFM2-24B-A2B-GGUF-NPU2",
    "lfm2-2.6b-exp-gguf": "LFM2-2.6B-Exp-GGUF-NPU2",
    "lfm2-2.6b-gguf": "LFM2-2.6B-GGUF-NPU2",
    "lfm2-2.6b-transcript-gguf": "LFM2-2.6B-Transcript-GGUF-NPU2",
    "lfm2-350m-enjp-mt-gguf": "LFM2-350M-ENJP-MT-GGUF-NPU2",
    "lfm2-350m-extract-gguf": "LFM2-350M-Extract-GGUF-NPU2",
    "lfm2-350m-gguf": "LFM2-350M-GGUF-NPU2",
    "lfm2-350m-math-gguf": "LFM2-350M-Math-GGUF-NPU2",
    "lfm2-350m-pii-extract-jp-gguf": "LFM2-350M-PII-Extract-JP-GGUF-NPU2",
    "lfm2.5-1.2b-base-gguf": "LFM2.5-1.2B-Base-GGUF-NPU2",
    "lfm2.5-1.2b-instruct-gguf": "LFM2.5-1.2B-Instruct-GGUF-NPU2",
    "lfm2.5-1.2b-jp-202606-gguf": "LFM2.5-1.2B-JP-202606-GGUF-NPU2",
    "lfm2.5-1.2b-thinking-gguf": "LFM2.5-1.2B-Thinking-GGUF-NPU2",
    "lfm2.5-230m-gguf": "LFM2.5-230M-GGUF-NPU2",
    "lfm2.5-24b-a2b-gguf": "LFM2.5-24B-A2B-GGUF-NPU2",
    "lfm2.5-2.6b-gguf": "LFM2.5-2.6B-GGUF-NPU2",
    "lfm2.5-350m-gguf": "LFM2.5-350M-GGUF-NPU2",
    "lfm2.5-8b-a1b-gguf": "LFM2.5-8B-A1B-GGUF-NPU2",
    "lfm2.5-audio-1.5b-gguf": "LFM2.5-Audio-1.5B-GGUF-NPU2",
    "lfm2.5-encoder-350m-gguf": "LFM2.5-Encoder-350M-GGUF-NPU2",
    "lfm2.5-vl-1.6b-gguf": "LFM2.5-VL-1.6B-GGUF-NPU2",
    "lfm2.5-vl-3b-gguf": "LFM2.5-VL-3B-GGUF-NPU2",
    "lfm2.5-vl-450m-gguf": "LFM2.5-VL-450M-GGUF-NPU2",
    "lfm2-700m-gguf": "LFM2-700M-GGUF-NPU2",
    "lfm2-8b-a1b-gguf": "LFM2-8B-A1B-GGUF-NPU2",
    "lfm2-audio-1.5b-gguf": "LFM2-Audio-1.5B-GGUF-NPU2",
    "lfm2-vl-1.6b-gguf": "LFM2-VL-1.6B-GGUF-NPU2",
    "lfm2-vl-3b-gguf": "LFM2-VL-3B-GGUF-NPU2",
    "lfm2-vl-450m-gguf": "LFM2-VL-450M-GGUF-NPU2",
    "lfm3-1.7b-gguf": "LFM3-1.7B-GGUF-NPU2",
    "lfm3-audio-2b-gguf": "LFM3-Audio-2B-GGUF-NPU2",
    "lfm3-omni-2b-gguf": "LFM3-Omni-2B-GGUF-NPU2",
    "lfm3-vl-2b-gguf": "LFM3-VL-2B-GGUF-NPU2",
    "llama-3.1-8b-instruct-gguf": "Llama-3.1-8B-Instruct-GGUF-NPU2",
    "llama-3.1-nemotron-nano-8b-v1-gguf": "Llama-3.1-Nemotron-Nano-8B-v1-GGUF-NPU2",
    "llama-3.2-1b-instruct-gguf": "Llama-3.2-1B-Instruct-GGUF-NPU2",
    "llama-3.2-3b-instruct-gguf": "Llama-3.2-3B-Instruct-GGUF-NPU2",
    "minicpm5-1b-gguf": "MiniCPM5-1B-GGUF-NPU2",
    "minicpm5-2b-gguf": "MiniCPM5-2B-GGUF-NPU2",
    "mistral-7b-instruct-v0.2-gguf": "Mistral-7B-Instruct-v0.2-GGUF-NPU2",
    "mistral-nemo-minitron-8b-base-chatml-gguf": "Mistral-NeMo-Minitron-8B-Base-ChatML-GGUF-NPU2",
    "nanbeige4.1-3b-gguf": "Nanbeige4.1-3B-GGUF-NPU2",
    "nanbeige4-3b-base-gguf": "Nanbeige4-3B-Base-GGUF-NPU2",
    "nanbeige4-3b-thinking-2510-gguf": "Nanbeige4-3B-Thinking-2510-GGUF-NPU2",
    "nanbeige4-3b-thinking-2511-gguf": "Nanbeige4-3B-Thinking-2511-GGUF-NPU2",
    "phi-4-mini-instruct-gguf": "Phi-4-mini-instruct-GGUF-NPU2",
    "phi-4-mini-reasoning-gguf": "Phi-4-mini-reasoning-GGUF-NPU2",
    "qwen1.5-0.5b-chat-gguf": "Qwen1.5-0.5B-Chat-GGUF-NPU2",
    "qwen2-1.5b-instruct-gguf": "Qwen2-1.5B-Instruct-GGUF-NPU2",
    "qwen2.5-1.5b-instruct-gguf": "Qwen2.5-1.5B-Instruct-GGUF-NPU2",
    "qwen2.5-3b-instruct-gguf": "Qwen2.5-3B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-1.5b-instruct-128k-gguf": "Qwen2.5-Coder-1.5B-Instruct-128K-GGUF-NPU2",
    "qwen2.5-coder-1.5b-instruct-gguf": "Qwen2.5-Coder-1.5B-Instruct-GGUF-NPU2",
    "qwen2.5-coder-3b-instruct-128k-gguf": "Qwen2.5-Coder-3B-Instruct-128K-GGUF-NPU2",
    "qwen2.5-coder-3b-instruct-gguf": "Qwen2.5-Coder-3B-Instruct-GGUF-NPU2",
    "qwen2.5-vl-3b-instruct-gguf": "Qwen2.5-VL-3B-Instruct-GGUF-NPU2",
    "qwen3-0.6b-gguf": "Qwen3-0.6B-GGUF-NPU2",
    "qwen3-14b-gguf": "Qwen3-14B-GGUF-NPU2",
    "qwen3-1.7b-gguf": "Qwen3-1.7B-GGUF-NPU2",
    "qwen3-4b-gguf": "Qwen3-4B-GGUF-NPU2",
    "qwen3.5-0.8b-gguf": "Qwen3.5-0.8B-GGUF-NPU2",
    "qwen3.5-27b-gguf": "Qwen3.5-27B-GGUF-NPU2",
    "qwen3.5-2b-gguf": "Qwen3.5-2B-GGUF-NPU2",
    "qwen3.5-35b-a3b-gguf": "Qwen3.5-35B-A3B-GGUF-NPU2",
    "qwen3.5-4b-gguf": "Qwen3.5-4B-GGUF-NPU2",
    "qwen3.5-9b-gguf": "Qwen3.5-9B-GGUF-NPU2",
    "qwen3.6-27b-gguf": "Qwen3.6-27B-GGUF-NPU2",
    "qwen3.6-35b-a3b-gguf": "Qwen3.6-35B-A3B-GGUF-NPU2",
    "qwen3.8-27b-gguf": "Qwen3.8-27B-GGUF-NPU2",
    "qwen3-8b-gguf": "Qwen3-8B-GGUF-NPU2",
    "qwen3-embedding-0.6b-gguf": "Qwen3-Embedding-0.6B-GGUF-NPU2",
    "qwen3-embedding-4b-gguf": "Qwen3-Embedding-4B-GGUF-NPU2",
    "qwen3-embedding-8b-gguf": "Qwen3-Embedding-8B-GGUF-NPU2",
    "qwen3-vl-2b-instruct-gguf": "Qwen3-VL-2B-Instruct-GGUF-NPU2",
    "qwen3-vl-2b-thinking-gguf": "Qwen3-VL-2B-Thinking-GGUF-NPU2",
    "qwen3-vl-4b-instruct-gguf": "Qwen3-VL-4B-Instruct-GGUF-NPU2",
    "qwen3-vl-4b-thinking-gguf": "Qwen3-VL-4B-Thinking-GGUF-NPU2",
    "qwen3-vl-8b-instruct-gguf": "Qwen3-VL-8B-Instruct-GGUF-NPU2",
    "qwen3-vl-8b-thinking-gguf": "Qwen3-VL-8B-Thinking-GGUF-NPU2",
    "ternary-bonsai-2.5-27b-gguf": "Ternary-Bonsai-2.5-27B-GGUF-NPU2",
    "wepocketmodel1.0-4b-gguf": "WePocketModel1.0-4B-GGUF-NPU2",
    "yi-1.5-6b-chat-gguf": "Yi-1.5-6B-Chat-GGUF-NPU2",
    "yi-1.5-6b-gguf": "Yi-1.5-6B-GGUF-NPU2",
    "yi-1.5-9b-32k-gguf": "Yi-1.5-9B-32K-GGUF-NPU2",
    "yi-1.5-9b-chat-16k-gguf": "Yi-1.5-9B-Chat-16K-GGUF-NPU2",
    "yi-1.5-9b-chat-gguf": "Yi-1.5-9B-Chat-GGUF-NPU2",
    "yi-1.5-9b-gguf": "Yi-1.5-9B-GGUF-NPU2",
    "yi-6b-200k-gguf": "Yi-6B-200K-GGUF-NPU2",
    "yi-6b-chat-gguf": "Yi-6B-Chat-GGUF-NPU2",
    "yi-6b-gguf": "Yi-6B-GGUF-NPU2",
    "yi-9b-200k-gguf": "Yi-9B-200K-GGUF-NPU2",
    "yi-coder-9b-chat-gguf": "Yi-Coder-9B-Chat-GGUF-NPU2",
    "yi-coder-9b-gguf": "Yi-Coder-9B-GGUF-NPU2",
    "gpt-oss-gpt5.2-distill-npu2": "GPT-OSS-GPT5.2-Distill-NPU2-NPU2",
    "openai_gpt-oss-20b-gguf-mxfp4-experimental": "openai_gpt-oss-20b-GGUF-MXFP4-Experimental-NPU2",
    "qwen3.5-35b-a3b-mxfp4_moe-gguf": "Qwen3.5-35B-A3B-MXFP4_MOE-GGUF-NPU2",
    "gemma-3-4b-it-qat-q4_0-gguf": "gemma-3-4b-it-qat-q4_0-gguf-NPU2",
    "gemma-3-12b-it-qat-q4_0-gguf": "gemma-3-12b-it-qat-q4_0-gguf-NPU2",
    "gemma-3-4b-pt-qat-q4_0-gguf": "gemma-3-4b-pt-qat-q4_0-gguf-NPU2",
    "gemma-3-12b-pt-qat-q4_0-gguf": "gemma-3-12b-pt-qat-q4_0-gguf-NPU2",
    "wemm-ecom-0.8b-gguf": "WeMM-Ecom-0.8B-GGUF-NPU2",
    "wemm-ecom-2b-gguf": "WeMM-Ecom-2B-GGUF-NPU2",
    "wemm-ecom-4b-gguf": "WeMM-Ecom-4B-GGUF-NPU2",
    "wemm-ecom-9b-gguf": "WeMM-Ecom-9B-GGUF-NPU2",
    "wemm-ecom-35b-a3b-gguf": "WeMM-Ecom-35B-A3B-GGUF-NPU2",
    "wepocketmodel1.0-2b-gguf": "WePocketModel1.0-2B-GGUF-NPU2",
    "lfm3-1.7b-base-gguf": "LFM3-1.7B-Base-GGUF-NPU2",
    "lfm2.5-8b-a1b-base-gguf": "LFM2.5-8B-A1B-Base-GGUF-NPU2",
    "d1-2b-gguf": "d1-2B-GGUF-NPU2",
    "d1-omni-2b-gguf": "d1-Omni-2B-GGUF-NPU2",
    "lfm2.5-audio-1.5b-jp-gguf": "LFM2.5-Audio-1.5B-JP-GGUF-NPU2",
    "lfm2.5-1.2b-jp-gguf": "LFM2.5-1.2B-JP-GGUF-NPU2",
    "meta-llama-3.1-8b-gguf": "Meta-Llama-3.1-8B-GGUF-NPU2",
    "meta-llama.llama-3.2-1b-gguf": "meta-llama.Llama-3.2-1B-GGUF-NPU2",
    "llama-3.2-3b-gguf": "Llama-3.2-3B-GGUF-NPU2",
    "qwen2-1.5b-gguf": "Qwen2-1.5B-GGUF-NPU2",
    "mistral-7b-instruct-v0.3-gguf": "Mistral-7B-Instruct-v0.3-GGUF-NPU2",
    "bonsai-8b-gguf": "Bonsai-8B-gguf-NPU2",
    "ternary-bonsai-2-27b-gguf": "Ternary-Bonsai-2-27B-gguf-NPU2",
    "llama-3.2-3b-q4_k_m-gguf": "Llama-3.2-3B-Q4_K_M-GGUF-NPU2",
    "qwen2.5-omni-3b-gguf": "Qwen2.5-Omni-3B-GGUF-NPU2",
    "mage-vl-gguf": "Mage-VL-GGUF-NPU2",
    "mage-vl-cowork-gguf": "Mage-VL-Cowork-GGUF-NPU2",
    "frognano-4b-2609-gguf": "FrogNano-4B-2609-GGUF-NPU2",
    "llama3-distilgpt2": "distilgpt2-NPU2",
    "meta-llama-3-8b-gguf": "Meta-Llama-3-8B-GGUF-NPU2",
    "naturelm-8x7b-gguf": "NatureLM-8x7B-GGUF-NPU2",
    "naturelm-8x7b-inst-gguf": "NatureLM-8x7B-Inst-GGUF-NPU2",
    "yi-9b-gguf": "Yi-9B-GGUF-NPU2",
    "deepseek-r1-distill-llama-8b-gguf": "DeepSeek-R1-Distill-Llama-8B-GGUF-NPU2",
    "qwen3-coder-next-mxfp4_moe-gguf": "Qwen3-Coder-Next-MXFP4_MOE-GGUF-NPU2",
    "qwen3.6-35b-a3b-mxfp4_moe-gguf": "Qwen3.6-35B-A3B-MXFP4_MOE-GGUF-NPU2",
    "lfm2-24b-a2b-mxfp4_moe-gguf": "LFM2-24B-A2B-MXFP4_MOE-GGUF-NPU2",
    "openai_gpt-oss-120b-gguf-mxfp4-experimental": "openai_gpt-oss-120b-GGUF-MXFP4-Experimental-NPU2",
    "gpt-oss-20b-mxfp4-gguf": "gpt-oss-20b-mxfp4-gguf-NPU2",
    "qwen3-next-80b-a3b-thinking-mxfp4_moe-gguf": "Qwen3-Next-80B-A3B-Thinking-MXFP4_MOE-GGUF-NPU2",
    "confucius4-r2t2-gguf": "Confucius4-R2T2-GGUF-NPU2",
    "qwen3-8b-base-gguf": "Qwen3-8B-Base-GGUF-NPU2",
    "jev-style-2b-decision-v3-gguf": "Jev-Style-2B-Decision-v3-GGUF-NPU2",
    "m7-7b-gguf": "M7-7b-GGUF-NPU2",
    "devstral-small-2507_gguf": "Devstral-Small-2507_gguf-NPU2",
    "qwen3-next-80b-a3b-thinking-gguf": "Qwen3-Next-80B-A3B-Thinking-GGUF-NPU2",
    "hy-mt1.5-1.8b-gguf": "HY-MT1.5-1.8B-GGUF-NPU2",
    "hy-mt3-1.8b-gguf": "Hy-MT3-1.8B-GGUF-NPU2",
    "mathstral-7b-v0.1-gguf": "Mathstral-7B-v0.1-GGUF-NPU2",
    "mistral-small-3.1-24b-instruct-2503-gguf": "Mistral-Small-3.1-24B-Instruct-2503-GGUF-NPU2",
    "ministral-8b-instruct-2410-gguf": "Ministral-8B-Instruct-2410-GGUF-NPU2",
    "mistral-nemo-base-2407-gguf": "Mistral-Nemo-Base-2407-GGUF-NPU2",
    "meta-llama-3.1-8b-instruct-gguf": "Meta-Llama-3.1-8B-Instruct-GGUF-NPU2",
    "muse-12b-gguf": "Muse-12B-GGUF-NPU2",
    "qwen3.5-4b-base-gguf": "Qwen3.5-4B-Base-GGUF-NPU2",
    "qwen3-vl-4b-instruct-1m-gguf": "Qwen3-VL-4B-Instruct-1M-GGUF-NPU2",
    "nuextract3-4b-q4_1-gguf": "NuExtract3-4B-Q4_1-GGUF-NPU2",
    "mistral-nemo-minitron-8b-base-gguf": "Mistral-NeMo-Minitron-8B-Base-GGUF-NPU2",
    "yi-1.5-9b-chat-16k-i1-gguf": "Yi-1.5-9B-Chat-16K-i1-GGUF-NPU2",
    "yi-6b-200k-i1-gguf": "Yi-6B-200K-i1-GGUF-NPU2",
    "hy-mt1.5-7b-i1-gguf": "HY-MT1.5-7B-i1-GGUF-NPU2",
    "hy-mt1.5-1.8b-i1-gguf": "HY-MT1.5-1.8B-i1-GGUF-NPU2",
    "gemma-4-12b-it-gguf": "gemma-4-12B-it-GGUF-NPU2",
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
