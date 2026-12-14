"""Host transfer geometry for the two-slab packed-Q4 broadcast."""

from __future__ import annotations

from dataclasses import dataclass

WEIGHT_LANES = 8
TOKEN_LANES = 4
ROWS = 32
K_TILE = 64
TOKENS = 32
SLABS = 2
CHUNK_BYTES = 5120
BAND_K = 256
GROUP_ROWS = WEIGHT_LANES * ROWS
T = TOKEN_LANES * SLABS * TOKENS
X_WORDS = SLABS * K_TILE * TOKENS
C_WORDS = SLABS * ROWS * TOKENS


@dataclass(frozen=True)
class Tap:
    extent: int
    offset: int
    sizes: tuple[int, ...]
    strides: tuple[int, ...]


@dataclass(frozen=True)
class Layout:
    n: int
    k: int

    def __post_init__(self) -> None:
        if self.n <= 0 or self.n % GROUP_ROWS or self.k <= 0 or self.k % BAND_K:
            raise ValueError("rotated broadcast requires whole 256-row groups and K256 bands")

    @property
    def groups(self) -> int:
        return self.n // GROUP_ROWS

    @property
    def bands(self) -> int:
        return self.k // BAND_K

    @property
    def weight_bytes(self) -> int:
        return self.n // ROWS * self.bands * CHUNK_BYTES

    def weight(self, group: int, lane: int) -> Tap:
        # The unchanged pool interleaves the two halves of each 64-row band.
        pair, half = divmod(group * WEIGHT_LANES + lane, 2)
        offset = (pair * self.bands * 2 + half) * CHUNK_BYTES
        return Tap(self.weight_bytes, offset, (self.bands, 5, 1024),
                   (2 * CHUNK_BYTES, 1024, 1))

    def activation(self, lane: int) -> Tap:
        # For each K64, adjacent host token tiles form one dense FIFO packet.
        return Tap(self.k * T, lane * X_WORDS, (self.k // K_TILE, X_WORDS // 32, 32),
                   (K_TILE * T, 32, 1))

    def output(self, group: int, lane: int) -> Tap:
        row = group * GROUP_ROWS + lane * ROWS
        return Tap(self.n * T, row * T, (TOKEN_LANES * SLABS, ROWS, TOKENS),
                   (TOKENS, T, 1))


def output_stream_dims() -> list[tuple[int, int]]:
    """Stream each join input as [slab, row, token-in-slab]."""
    r, t = 4, 8  # native 4x8x8 matmul's output block
    return [(SLABS * (ROWS // r), r * TOKENS),
            (r, t), (TOKENS // t, r * t), (t, 1)]
