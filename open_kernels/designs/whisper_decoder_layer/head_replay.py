"""Stage a native vocabulary tensor and compare the fused decoder tail to FP64."""
from functools import partial
from pathlib import Path
import sys

from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
import numpy as np

from check import normalized
from geometry import BAND_ROWS, HEAD_ROWS, HEAD_SHORTLIST, VOCAB, WIDE_COLUMNS, WIDTH, split_extent
from head_q2_pack import Q2_GROUP_SIZES, pack_q2_tiles, tile_bytes as q2_tile_bytes, unpack_q2_tiles

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lm_head_q8"))
from q6_k_pack import CHANNELS, SUPERBLOCK, tile_q6_k  # noqa: E402
from recipes.pack import CH, f32_of_q4_1, pack_q4_1_tiles  # noqa: E402


def compact_vocabulary(tensor, pack, tile_bytes):
    width_tiles = WIDTH // CHANNELS
    row_tiles = BAND_ROWS // 32
    raster = np.empty((HEAD_ROWS // 32, width_tiles, tile_bytes), dtype=np.uint8)
    for start in range(0, HEAD_ROWS, 1024):
        stop = min(start + 1024, HEAD_ROWS)
        dense = np.zeros((stop - start, WIDTH), dtype=np.float32)
        real = max(0, min(stop, VOCAB) - start)
        if real:
            dense[:real] = dequantize(tensor.data[start:start + real], tensor.tensor_type)
        chunks = dense.reshape(-1, 32, width_tiles, CHANNELS).transpose(0, 2, 1, 3)
        raster[start // 32:stop // 32] = pack(chunks).reshape(-1, width_tiles, tile_bytes)
    return raster, raster.reshape(-1, row_tiles, width_tiles, tile_bytes).transpose(0, 2, 1, 3).copy()


class HeadReplay:
    def __init__(self, npu, gguf, quant="q6", with_topk=False):
        tensors = {t.name: t for t in GGUFReader(gguf).tensors}
        self.tensor = tensors["dec.token_embd.weight"]
        if tuple(self.tensor.shape) != (WIDTH, VOCAB) or self.tensor.tensor_type != GGMLQuantizationType.Q6_K:
            raise ValueError("expected Whisper Turbo's native Q6_K vocabulary tensor")
        self.norm = np.concatenate([
            dequantize(tensors[name].data, tensors[name].tensor_type).reshape(WIDTH)
            for name in ("dec.final_norm.weight", "dec.final_norm.bias")
        ]).astype(np.float32)
        self.compact_weights = None
        if quant != "q6":
            if quant == "q4":
                tile_bytes, pack, self.unpack = CH, pack_q4_1_tiles, f32_of_q4_1
            else:
                group_size = Q2_GROUP_SIZES[quant]
                tile_bytes = q2_tile_bytes(group_size)
                pack = partial(pack_q2_tiles, group_size=group_size)
                self.unpack = partial(unpack_q2_tiles, group_size=group_size)
            self.compact_weights, weights = compact_vocabulary(self.tensor, pack, tile_bytes)
        else:
            padded = np.zeros((HEAD_ROWS, WIDTH // CHANNELS, SUPERBLOCK), dtype=np.uint8)
            padded[:VOCAB] = self.tensor.data.reshape(VOCAB, WIDTH // CHANNELS, SUPERBLOCK)
            weights = tile_q6_k(padded)
        self.weights = npu.buf(f"{quant}-vocabulary", weights.nbytes)
        self.weights.write(weights)
        self.with_topk = with_topk
        self.logits = npu.buf("vocabulary-logits", (HEAD_ROWS + (BAND_ROWS * WIDE_COLUMNS if with_topk else 0)) * 4)

    def read(self):
        output = self.logits.read(np.float32)
        logits = output[:HEAD_ROWS]
        if self.with_topk:
            count = split_extent(HEAD_ROWS // BAND_ROWS, WIDE_COLUMNS)
            first = 0
            for bands, record in zip(count, output[HEAD_ROWS:].reshape(-1, BAND_ROWS), strict=True):
                stop = min(VOCAB, first + bands * BAND_ROWS)
                ids = np.arange(first, stop)
                best = ids[np.argsort(-logits[first:stop], kind="stable")[:HEAD_SHORTLIST]]
                selected = record[HEAD_SHORTLIST:2 * HEAD_SHORTLIST]
                if not np.array_equal(np.sort(selected), np.sort(best)):
                    raise RuntimeError("the NPU vocabulary shortlist disagrees with its raw scores")
                np.testing.assert_array_equal(record[:HEAD_SHORTLIST], logits[selected.astype(np.int32)])
                first += bands * BAND_ROWS
        return logits

    @property
    def buffers(self):
        return self.weights.bo, self.logits.bo

    def compare(self, logits, device_hidden, chained_hidden, bf16_hidden=None):
        if not np.isfinite(logits).all() or np.any(logits[:, VOCAB:] != 0):
            raise RuntimeError("the vocabulary output is nonfinite or its padded tail is nonzero")
        norm = tuple(self.norm.astype(np.float64).reshape(2, WIDTH))
        states = {"conditioned": device_hidden.astype(np.float64), "chained": chained_hidden}
        if bf16_hidden is not None:
            states["bf16_cross_reference"] = bf16_hidden
        inputs = {key: normalized(value, norm) for key, value in states.items()}
        if self.compact_weights is not None:
            inputs["native_vocab"] = inputs["conditioned"]
        observed = logits[:, :VOCAB]
        expected = {key: np.empty(observed.shape, np.float64) for key in inputs}
        for start in range(0, VOCAB, 1024):
            stop = min(start + 1024, VOCAB)
            raw = self.tensor.data[start:stop]
            weight = dequantize(raw, self.tensor.tensor_type).astype(np.float64)
            for key, value in inputs.items():
                if self.compact_weights is not None and key == "conditioned":
                    tiles = self.compact_weights[start // 32:(stop + 31) // 32]
                    compact_weight = self.unpack(tiles, len(tiles) * 32, WIDTH)[:stop - start]
                    expected[key][:, start:stop] = value @ compact_weight.astype(np.float64).T
                else:
                    expected[key][:, start:stop] = value @ weight.T
        report = {}
        observed_winners = observed.argmax(axis=1)
        for key, ref in expected.items():
            rel = np.linalg.norm(observed - ref, axis=1) / np.linalg.norm(ref, axis=1)
            winners = ref.argmax(axis=1)
            report[key] = {"max_relative_l2": float(rel.max()),
                           "argmax_mismatch_positions": np.flatnonzero(observed_winners != winners).tolist()}
            if self.compact_weights is not None and key != "conditioned":
                ranks = (observed >= observed[np.arange(len(observed)), winners, None]).sum(axis=1)
                report[key]["max_shortlist_rank_of_winner"] = int(ranks.max())
                for size in (8, 16, 32):
                    report[key][f"top{size}_recall"] = int(np.count_nonzero(ranks <= size))
        return report
