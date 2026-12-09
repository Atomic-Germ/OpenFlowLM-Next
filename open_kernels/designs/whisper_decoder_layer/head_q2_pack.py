"""Two-bit affine vocabulary tiles with BF16 scales and offsets."""
import numpy as np
from ml_dtypes import bfloat16

Q2_GROUP_SIZES = {"q2": 32, "q2-256": 256}
_LANES = np.arange(32).reshape(8, 4).T.reshape(-1)
_SHIFT = np.repeat(np.array([1.0, 0.25, 0.0625, 0.015625], dtype=np.float32), 8)


def tile_bytes(group_size):
    return 2048 + 32 * (256 // group_size) * 4


def _codes(blocks, d, m):
    delta = blocks - m[..., None]
    ratio = np.divide(delta, d[..., None], out=np.zeros_like(delta), where=d[..., None] > 0)
    return np.floor(ratio + np.float32(0.5)).clip(0, 3)


def pack_q2_tiles(values, group_size=32):
    """Pack [tile, row, 256 channels] into the score kernel's lane order."""
    blocks = np.asarray(values, np.float32).reshape(-1, 32, 256 // group_size, group_size)
    m = blocks.min(axis=-1)
    high = blocks.max(axis=-1)
    if group_size > 32:
        d = (high - m) / np.float32(3)
        mean = blocks.mean(axis=-1)
        for _ in range(6):
            q = _codes(blocks, d, m)
            average = q.mean(axis=-1)
            centered = q - average[..., None]
            energy = np.square(centered).sum(axis=-1)
            dot = (blocks * centered).sum(axis=-1)
            np.divide(dot, energy, out=d, where=energy > 0)
            m = mean - d * average
    m = m.astype(bfloat16).astype(np.float32)
    if group_size == 32:
        d = (high - m) / np.float32(3)
    d = d.astype(bfloat16).astype(np.float32)
    q = _codes(blocks, d, m).astype(np.uint8)
    tiles = len(blocks)
    size = tile_bytes(group_size)
    plane = (size - 2048) // 2
    packed = np.empty((tiles, size), np.uint8)
    packed[:, :plane] = (d[:, _LANES].transpose(0, 2, 1) * _SHIFT).astype(bfloat16).copy().view(np.uint8).reshape(tiles, plane)
    packed[:, plane:2 * plane] = m[:, _LANES].transpose(0, 2, 1).astype(bfloat16).copy().view(np.uint8).reshape(tiles, plane)
    lanes = q.reshape(tiles, 8, 4, 256).transpose(0, 3, 1, 2)
    packed[:, 2 * plane:] = (lanes[..., 0] | (lanes[..., 1] << 2) |
                            (lanes[..., 2] << 4) | (lanes[..., 3] << 6)).reshape(tiles, 2048)
    return packed


def unpack_q2_tiles(raster, rows, width, group_size=32):
    """Decode hardware-order bytes into rows for the FP64 score reference."""
    size = tile_bytes(group_size)
    plane = (size - 2048) // 2
    tiles = raster.reshape(rows // 32, width // 256, size)
    inverse = np.argsort(_LANES)
    d = tiles[:, :, :plane].copy().view(bfloat16).astype(np.float32).reshape(rows // 32, width // 256, 256 // group_size, 32)
    m = tiles[:, :, plane:2 * plane].copy().view(bfloat16).astype(np.float32).reshape(d.shape)
    d = (d / _SHIFT)[..., inverse].transpose(0, 3, 1, 2).reshape(rows, width // group_size, 1)
    m = m[..., inverse].transpose(0, 3, 1, 2).reshape(rows, width // group_size, 1)
    codes = tiles[:, :, 2 * plane:].reshape(rows // 32, width // 256, 256, 8, 1)
    q = ((codes >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(rows // 32, width // 256, 256, 32)
    q = q.transpose(0, 3, 1, 2).reshape(rows, width // group_size, group_size)
    return (q * d + m).reshape(rows, width)
