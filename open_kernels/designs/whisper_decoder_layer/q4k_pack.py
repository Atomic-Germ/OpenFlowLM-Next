"""Tile Q4_K GGUF bytes in 128-row bands without requantizing the weights."""
import numpy as np

SUPERBLOCK = 144
CHANNELS = 256
TILE_ROWS = 32
BAND_ROWS = 128
TILE_BYTES = TILE_ROWS * SUPERBLOCK

EVEN_ODD = np.r_[0:TILE_ROWS:2, 1:TILE_ROWS:2]


def tile_q4k(raw):
    """Convert [row, K/256, GGUF bytes] to [band, K/256, quarter, 4608]."""
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != SUPERBLOCK:
        raise ValueError("expected raw Q4_K GGUF superblocks")
    rows, groups, _ = raw.shape
    if not rows or rows % BAND_ROWS:
        raise ValueError("Q4_K projection requires complete 128-row bands")
    tiles = raw.reshape(rows // BAND_ROWS, 4, TILE_ROWS, groups, SUPERBLOCK).transpose(0, 3, 1, 2, 4)
    ordered = tiles[..., EVEN_ODD, :16]
    dims = tiles.shape[:3]
    out = np.empty((*dims, TILE_BYTES), dtype=np.uint8)
    out[..., :64] = ordered[..., :2].reshape(*dims, 64)
    out[..., 64:128] = ordered[..., 2:4].reshape(*dims, 64)
    out[..., 128:512] = ordered[..., 4:16].swapaxes(-1, -2).reshape(*dims, 384)

    # In GGUF each 32-byte plane holds 32 low nibbles, then 32 high nibbles.
    # Pair the even and odd output rows at each K position for the GEMV.
    codes = tiles[..., 16:].reshape(*dims, TILE_ROWS, 4, 32)
    unpacked = np.stack((codes & 15, codes >> 4), axis=-2).reshape(*dims, 2, 16, CHANNELS)
    merged = unpacked[..., 0::2, :] | (unpacked[..., 1::2, :] << 4)
    out[..., 512:] = merged.swapaxes(-1, -2).reshape(*dims, 4096)
    return out
