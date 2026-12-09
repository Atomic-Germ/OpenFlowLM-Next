"""Reorder the original GGUF Q6_K bit planes for vocabulary GEMV tiles."""
import numpy as np

BAND_ROWS = 128
TILE_ROWS = 32
CHANNELS = 256
SUPERBLOCK = 210
TILE_BYTES = TILE_ROWS * SUPERBLOCK


def tile_q6_k(raw: np.ndarray) -> np.ndarray:
    """Convert [row, K/256, GGUF bytes] to [band, K/256, quarter, 6720]."""
    if raw.ndim != 3 or raw.dtype != np.uint8 or raw.shape[2] != SUPERBLOCK:
        raise ValueError("expected raw Q6_K GGUF superblocks")
    rows, k_tiles, _ = raw.shape
    if not rows or rows % BAND_ROWS or not k_tiles:
        raise ValueError("Q6_K needs complete 128-row bands and nonempty K")
    tiles = raw.reshape(rows // BAND_ROWS, 4, TILE_ROWS, k_tiles, SUPERBLOCK).transpose(0, 3, 1, 2, 4)
    shape = tiles.shape[:3]
    out = np.empty((*shape, TILE_BYTES), dtype=np.uint8)
    out[..., :64] = tiles[..., 208:210].reshape(*shape, 64)
    out[..., 64:576] = tiles[..., 192:208].swapaxes(-1, -2).reshape(*shape, 512)

    channel = np.arange(CHANNELS)
    low_byte = channel // 128 * 64 + channel % 64
    high_byte = 128 + channel // 128 * 32 + channel % 32
    low = (tiles[..., low_byte] >> (channel // 64 % 2 * 4).astype(np.uint8)) & 15
    high = (tiles[..., high_byte] >> (channel // 32 % 4 * 2).astype(np.uint8)) & 3

    def mma_lanes(plane):
        # K block, output row group, K octet, feature, output row.
        return plane.reshape(*shape, 4, 8, 8, 4, 8).transpose(
            0, 1, 2, 5, 3, 6, 7, 4
        ).reshape(*shape, 8, 4, 4, 64)

    low = mma_lanes(low)
    high = mma_lanes(high)
    codes = out[..., 576:].reshape(*shape, 8, 4, 3, 64)
    codes[..., 0, :] = low[..., 0, :] | (low[..., 1, :] << 4)
    codes[..., 1, :] = low[..., 2, :] | (low[..., 3, :] << 4)
    codes[..., 2, :] = high[..., 0, :] | (high[..., 1, :] << 2) | (high[..., 2, :] << 4) | (high[..., 3, :] << 6)
    return out
