r"""lora_merge: fold a diffusers LoRA into the FLUX.2 [klein] DiT at pack time.

A LoRA is additive: W' = W + scale * (B @ A), with A [rank, in] and B [out, rank] as peft
stores them, so delta = scale * (B @ A) is [out, in] and adds straight onto the checkpoint
weight. The bundle exporter reads the DiT through a `get(name) -> float32 [out, in]`
(`SafeTensors` for a checkpoint, `gguf_weights.GgufWeights` for a GGUF). `merge_into` wraps
that get: for every base weight the LoRA targets it returns base + delta. Nothing about the
packing, the schedule or the kernels changes -- the deltas fold in in fp32 before the ONE
quantization to bfp16ebs8.

    deltas = load_lora(path, rs_lora_scale(alpha=128, rank=64))   # {diffusers name: f32 [out,in]}
    get = merge_into(base_get, deltas)

The LoRA keys are diffusers-peft: `transformer.<base>.lora_A.weight` / `.lora_B.weight`,
where `<base>` is the exact name `klein_pipeline.dit_weight_specs()`'s builders read
(`transformer_blocks.0.attn.to_q.weight`, `proj_out.weight`, ...). A LoRA that also targets
the text encoder would use `text_encoder.*` keys, which this reader deliberately does not
map -- the klein text encoder is Qwen3 and its names do not line up one-to-one with a flux
text-encoder LoRA (note it, don't guess).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def rs_lora_scale(alpha: float, rank: int) -> float:
    """RS-LoRA (rank-stabilised) scale: alpha / sqrt(rank); standard LoRA is alpha / rank.

    NOTE this applies only to PEFT-style LoRAs whose config records the rank and alpha and
    whose weights are saved RAW. A diffusers-format LoRA (`pytorch_lora_weights.safetensors`,
    what `pipe.load_lora_weights` reads) is pre-scaled and must be merged at scale 1.0 --
    its config.json alpha/rank/use_rslora describe the training, not the inference scale."""
    return alpha / math.sqrt(rank)


def load_lora(path, scale: float) -> dict[str, np.ndarray]:
    """{diffusers base name -> float32 [out, in] delta} from a LoRA `.safetensors` or a
    directory of them. `scale` is folded into every delta."""
    p = Path(path)
    files = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    A: dict[str, np.ndarray] = {}
    B: dict[str, np.ndarray] = {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            base = name
            if base.startswith("transformer."):
                base = base[len("transformer."):]
            elif base.startswith("text_encoder."):
                continue  # not mapped (see module docstring)
            if base.endswith(".lora_A.weight"):
                side, base = A, base[: -len(".lora_A.weight")]
            elif base.endswith(".lora_B.weight"):
                side, base = B, base[: -len(".lora_B.weight")]
            else:
                continue
            base += ".weight"  # <module>.lora_? -> the <module>.weight the builder reads
            dtype = _DT[meta["dtype"]]
            lo, hi = meta["data_offsets"]
            with open(f, "rb") as fh2:
                fh2.seek(8 + n + lo)
                raw = fh2.read(hi - lo)
            arr = np.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).astype(np.float32)
            if dtype is np.uint16:  # BF16 -> float32
                arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                arr = arr.reshape(meta["shape"]).astype(np.float32)
            side[base] = arr
    deltas: dict[str, np.ndarray] = {}
    for base, a in A.items():
        b = B.get(base)
        if b is None:
            raise ValueError(f"LoRA {base} has lora_A but no lora_B")
        deltas[base] = (scale * (b @ a)).astype(np.float32)
    return deltas


def merge_into(get, deltas: dict[str, np.ndarray]):
    """Wrap a `get(name) -> f32 [out, in]` so it returns base + delta for LoRA'd weights."""

    def g(name: str) -> np.ndarray:
        w = get(name)
        d = deltas.get(name)
        return w + d if d is not None else w

    return g


def report(deltas: dict[str, np.ndarray], get) -> None:
    """Print each delta's shape and magnitude against its base weight (a sanity check that
    the key map and the scale are right before any packing)."""
    for base, d in sorted(deltas.items()):
        try:
            w = get(base)
            shape_ok = w.shape == d.shape
            base_rms = float(np.sqrt((w.astype(np.float64) ** 2).mean())) or 1.0
            d_rms = float(np.sqrt((d.astype(np.float64) ** 2).mean()))
            print(f"  {'ok  ' if shape_ok else 'FAIL'}  {base:56s} {str(d.shape):>16s} "
                  f"|d|/|W| = {d_rms / base_rms:.3f}")
        except KeyError as e:
            print(f"  UNKNOWN {base} ({e})")
