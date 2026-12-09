"""Stage the resident Whisper Turbo experiment for the native worker."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
import numpy as np

from check import load_layer, round_bf16
from geometry import HEAD_ROWS, SELF_BLOCKS, VOCAB, WIDTH
from head_q2_pack import pack_q2_tiles, tile_bytes
from head_replay import compact_vocabulary
from q6_k_pack import CHANNELS, SUPERBLOCK, tile_q6_k
from resident_alignment import ALIGNMENT_HEADS
from resident_prefix import require_same_image, write_prefix_streams, write_repair_stream


def export(model, image, output, auto_language=False, prefix_image=None, repair_image=None,
           alignment_image=None, device_capture=False):
    if device_capture and alignment_image is None:
        raise ValueError("device capture requires the guarded greedy alignment streams")
    config = json.loads((model.parent / "generation_config.json").read_text())
    suppression = re.search(r"kSuppressed\[\]\s*=\s*\{([^}]*)\}", (image / "suppression.h").read_text())
    if suppression is None or [int(i) for i in suppression[1].split(",")] != sorted(config["suppress_tokens"]):
        raise ValueError("the image's compiled suppression table differs from the model")
    if auto_language:
        language_ids = list(range(50259, 50359))
        if sorted(config["lang_to_id"].values()) != language_ids or set(language_ids) & set(config["suppress_tokens"]):
            raise ValueError("the image expects the native Whisper Turbo language range")
    if auto_language or repair_image is not None:
        binary_hash = hashlib.sha256((image / "final.xclbin").read_bytes()).hexdigest()
    if auto_language:
        if (image / "auto-language.sha256").read_text().strip() != binary_hash:
            raise ValueError("the auto-language stamp does not match the image")
    if repair_image is not None and (image / "embedding-check.sha256").read_text().strip() != binary_hash:
        raise ValueError("the embedding integrity stamp does not match the image")
    if alignment_image is not None:
        if config.get("alignment_heads") != [list(pair) for pair in ALIGNMENT_HEADS]:
            raise ValueError("the image expects the six Whisper Turbo alignment heads")
        require_same_image(image, alignment_image)
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    token = tensors["dec.token_embd.weight"]
    if tuple(token.shape) != (WIDTH, VOCAB) or token.tensor_type != GGMLQuantizationType.Q6_K:
        raise ValueError("expected Whisper Turbo's native Q6_K vocabulary tensor")
    positions = dequantize(tensors["dec.pos_emb.weight"].data, tensors["dec.pos_emb.weight"].tensor_type)
    if positions.shape != (448, WIDTH):
        raise ValueError("expected Whisper Turbo's 448-position table")
    def initial_activation(token_id):
        embedding = dequantize(token.data[token_id:token_id + 1], token.tensor_type)
        return (round_bf16(embedding) + positions[0]).astype("<f4")

    prompt_start = config.get("prev_sot_token_id", -1)
    if prefix_image is not None and not 0 <= prompt_start < VOCAB:
        raise ValueError("the forced-prefix streams require a Whisper prompt start token")
    with TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / output.name
        bundle.mkdir()
        with (bundle / "decoder.bin").open("wb") as packed:
            for layer in range(4):
                weights, _, _, _ = load_layer(model, layer, native_q4k=True, columns=8)
                weights.astype("<i4", copy=False).tofile(packed)
        _, shortlist = compact_vocabulary(token, partial(pack_q2_tiles, group_size=256), tile_bytes(256))
        shortlist.tofile(bundle / "shortlist.bin")
        padded = np.zeros((HEAD_ROWS, WIDTH // CHANNELS, SUPERBLOCK), dtype=np.uint8)
        padded[:VOCAB] = token.data.reshape(VOCAB, WIDTH // CHANNELS, SUPERBLOCK)
        if repair_image is not None:
            factors = padded[:VOCAB, :, -2:].copy().view("<u2")
            if not np.all(np.any(factors & 0x7fff, axis=1)):
                raise ValueError("the embedding integrity check requires a nonzero Q6_K factor per token")
        with (bundle / "tied.bin").open("wb") as tied:
            tile_q6_k(padded).transpose(0, 2, 1, 3).tofile(tied)
            np.pad(positions, ((0, 1), (0, 0))).astype("<f4").tofile(tied)
        with (bundle / "initial.bin").open("wb") as initial:
            initial_activation(config["decoder_start_token_id"]).tofile(initial)
            for name in ("dec.final_norm.weight", "dec.final_norm.bias"):
                tensor = tensors[name]
                dequantize(tensor.data, tensor.tensor_type).astype("<f4").tofile(initial)
        if prefix_image is not None:
            initial_activation(prompt_start).tofile(bundle / "prompt-initial.bin")
        shutil.copyfile(image / "final.xclbin", bundle / "final.xclbin")
        for block in range(1, SELF_BLOCKS + 1):
            shutil.copyfile(image / f"layers-{block}/insts.bin", bundle / f"insts-{block}.bin")
        (bundle / "source.gguf").symlink_to(model)
        with model.open("rb") as source:
            model_sha = hashlib.file_digest(source, "sha256").hexdigest()
        manifest = {"abi": 1, "suppress_tokens": sorted(config["suppress_tokens"]),
                    "model_sha256": model_sha, "model_bytes": model.stat().st_size,
                    "auto_language": auto_language}
        if prefix_image is not None:
            manifest["prompt_start_token_id"] = prompt_start
            manifest["prompt_prefix_relocations"] = write_prefix_streams(image, prefix_image, bundle)
        if repair_image is not None:
            manifest["embedding_repair_relocations"] = write_repair_stream(image, repair_image, bundle)
        if alignment_image is not None:
            for block in range(1, SELF_BLOCKS + 1):
                shutil.copyfile(alignment_image / f"layers-{block}/insts.bin", bundle / f"align-insts-{block}.bin")
            manifest["alignment_heads"] = ALIGNMENT_HEADS
            if device_capture:
                manifest["device_capture"] = True
        (bundle / "resident.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("image", type=Path, help="completed resident greedy image with its suppression header")
    parser.add_argument("bundle", type=Path, help="new directory beside its existing parent")
    parser.add_argument("--auto-language", action="store_true", help="verify the image's language-detection stamp")
    parser.add_argument("--prefix-image", type=Path,
                        help="compiled forced-prefix image and its insts.bin")
    parser.add_argument("--repair-image", type=Path,
                        help="compiled embedding-only image for a stamped resident decoder")
    parser.add_argument("--alignment-image", type=Path,
                        help="compiled alignment capture streams with the same static resident image")
    parser.add_argument("--device-capture", action="store_true",
                        help="the compiled image writes alignment scores to a separate output argument")
    args = parser.parse_args()
    export(args.gguf.resolve(), args.image, args.bundle, args.auto_language, args.prefix_image,
           args.repair_image, args.alignment_image, args.device_capture)
