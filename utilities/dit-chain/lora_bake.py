r"""lora_bake: a LoRA-merged `weights.bin` for an existing FLUX.2 [klein] bundle.

The merged file has the SAME layout (offsets, byte counts) as the source bundle's -- only
the DiT GEMM weights change value -- so the source `bundle.json` applies unchanged. The DiT
weights are repacked from a GGUF with the LoRA folded in fp32 BEFORE the single bfp16ebs8
quantization (no dequant->requant round-trip); the text-encoder weights are copied verbatim.

    python utilities/dit-chain/lora_bake.py --bundle <model dir> --gguf <diT.gguf> \
        --lora <lora dir|.safetensors> [--scale S] --out merged-weights.bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# open_kernels/ sits one level up in an INSTALLED tree (share/oflm/dit-chain -> share/oflm)
# and two levels up in a source checkout (utilities/dit-chain -> <repo>), as generate.py does.
ROOT = next(c for c in (HERE.parent, HERE.parents[1]) if (c / "open_kernels").is_dir())
sys.path.insert(0, str(ROOT / "open_kernels"))
sys.path.insert(0, str(HERE))

import klein_pipeline as kp          # noqa: E402
import gguf_weights as gwmod          # noqa: E402
import lora_merge                     # noqa: E402


def detect_bfl(gw: "gwmod.GgufWeights", base_weights: Path, bundle: dict) -> bool:
    """Whether the GGUF's modulation tensor is BFL-ordered, checked against the base
    bundle's already-correct `mod` weight (no network, no checkpoint)."""
    import json
    off = bundle["weights"]["w:mod"]["offset"]
    nb = bundle["weights"]["w:mod"]["bytes"]
    with open(base_weights, "rb") as f:
        f.seek(off)
        base_mod = f.read(nb)
    spec = kp.dit_weight_specs()["mod"]
    got_false = np.frombuffer(kp.pack_b_cols(spec[2](gw.get)), np.uint8)
    if len(got_false) != nb:
        raise SystemExit("mod repack length mismatch")
    if np.array_equal(got_false, np.frombuffer(base_mod, np.uint8)):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", required=True, help="an installed FLUX.2 [klein] bundle dir (bundle.json + weights.bin)")
    ap.add_argument("--gguf", required=True, help="the DiT GGUF the bundle was packed from")
    ap.add_argument("--lora", required=True, help="the diffusers LoRA (.safetensors or dir)")
    ap.add_argument("--scale", type=float, default=None, help="merge scale (default 1.0: diffusers LoRAs are pre-scaled)")
    ap.add_argument("--out", required=True, help="output merged weights.bin")
    a = ap.parse_args()

    import json
    bundle_dir = Path(a.bundle)
    bundle = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    base_weights = bundle_dir / bundle["weights_file"]

    scale = a.scale if a.scale is not None else 1.0
    deltas = lora_merge.load_lora(a.lora, scale)
    print(f"lora: {len(deltas)} deltas at scale {scale:g}", flush=True)

    gw = gwmod.GgufWeights(a.gguf)          # bfl_modulation set after detection
    bfl = detect_bfl(gw, base_weights, bundle)
    gw.bfl_modulation = bfl
    print(f"modulation convention: {'BFL (scale,shift)' if bfl else 'diffusers (shift,scale)'}",
          flush=True)

    get = lora_merge.merge_into(gw.get, deltas)
    dit_specs = kp.dit_weight_specs()

    weights = bundle["weights"]              # ordered dict: name -> {offset, bytes}
    total = max(w["offset"] + w["bytes"] for w in weights.values())
    changed = 0
    with open(base_weights, "rb") as src, open(a.out, "wb") as dst:
        dst.truncate(total)
        for name, meta in weights.items():
            base = name[2:]                  # "w:<name>"
            off, nb = meta["offset"], meta["bytes"]
            if base in dit_specs:
                K, N, build = dit_specs[base]
                merged = np.ascontiguousarray(build(get), np.float32)
                assert merged.shape == (K, N), (name, merged.shape)
                blob = np.frombuffer(kp.pack_b_cols(merged), np.uint8)
                assert len(blob) == nb, (name, len(blob), nb)
                dst.seek(off)
                dst.write(blob.tobytes())
                changed += 1
            else:
                src.seek(off)
                dst.seek(off)
                dst.write(src.read(nb))
    print(f"merged weights.bin: {changed}/{len(weights)} weights repacked, "
          f"{total / 2**30:.2f} GiB -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
