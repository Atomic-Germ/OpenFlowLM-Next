"""Buffer layout for the single-layer Whisper decoder experiment."""

WIDTH = 1280
FFN = WIDTH * 4
HEADS = 20
HEAD_DIM = 64
BAND_ROWS = 128
WEIGHT_WORDS = 2 * 9216 // 4
GROUPS = 10
PROJECTION_COLUMNS = 4
ATTENTION_COLUMNS = 4
WIDE_COLUMNS = 8
VOCAB = 51_866
HEAD_SHORTLIST = 32
HEAD_ROWS = (VOCAB + 2 * BAND_ROWS - 1) // (2 * BAND_ROWS) * (2 * BAND_ROWS)
HEAD_RESIDENT_NORM_WORDS = 2 * WIDTH
KV_BLOCK = 2 * 32 * HEAD_DIM
SELF_BLOCKS = 14
CROSS_BLOCKS = 47

X = 0
QKV = X + WIDTH
SELF = QKV + 3 * WIDTH
AFTER_SELF = SELF + WIDTH
CROSS_Q = AFTER_SELF + WIDTH
CROSS = CROSS_Q + WIDTH
AFTER_CROSS = CROSS + WIDTH
UP = AFTER_CROSS + WIDTH
DOWN = UP + FFN
RESULT = DOWN + FFN
ARENA = RESULT + WIDTH

SELF_HEADER = 0
SELF_KV = SELF_HEADER + KV_BLOCK
CROSS_HEADER = SELF_KV + HEADS * SELF_BLOCKS * KV_BLOCK
CROSS_KV = CROSS_HEADER + KV_BLOCK
CACHE = CROSS_KV + HEADS * CROSS_BLOCKS * KV_BLOCK

# An INT8 record holds two logical 32-row blocks. Each attention column
# also receives the BF16 scales for its heads in a cache-sized header.
CROSS_Q8_RECORDS = (CROSS_BLOCKS + 1) // 2
CROSS_Q8_KV = CROSS_HEADER + ATTENTION_COLUMNS * KV_BLOCK


def cross_records(q8_cross_cache: bool, q8_cross_mmac: bool = False) -> int:
    return (CROSS_Q8_RECORDS + int(q8_cross_mmac)) if q8_cross_cache else CROSS_BLOCKS


def cache_words(q8_cross_cache: bool, q8_cross_mmac: bool = False) -> int:
    if q8_cross_cache:
        return CROSS_Q8_KV + HEADS * cross_records(q8_cross_cache, q8_cross_mmac) * KV_BLOCK
    return CACHE


# Projection stage -> (first input, residual input, output, output rows).
PROJECTIONS = {
    "qkv": (X, X, QKV, 3 * WIDTH),
    "self_out": (SELF, X, AFTER_SELF, WIDTH),
    "cross_q": (AFTER_SELF, AFTER_SELF, CROSS_Q, WIDTH),
    "cross_out": (CROSS, AFTER_SELF, AFTER_CROSS, WIDTH),
    "up": (AFTER_CROSS, AFTER_CROSS, UP, FFN),
    "down": (UP, AFTER_CROSS, DOWN, FFN),
    "reduce": (DOWN, AFTER_CROSS, RESULT, WIDTH),
}
STAGES = ("qkv", "self", "self_out", "cross_q", "cross", "cross_out", "up", "down", "reduce")


def split_extent(extent: int, columns: int) -> list[int]:
    count, spare = divmod(extent, columns)
    return [count + (c < spare) for c in range(columns)]


def projection_bands(stage: str, columns: int = PROJECTION_COLUMNS) -> list[int]:
    bands = PROJECTIONS[stage][3] // BAND_ROWS
    if stage == "reduce":
        return [bands] + [0] * (columns - 1)
    return split_extent(bands, columns)


Q4K_STAGES = frozenset(("qkv", "cross_q", "up", "down"))


def weight_groups(stage: str, native_q4k: bool) -> int:
    if stage == "reduce":
        return 0
    return GROUPS // 2 if native_q4k and stage in Q4K_STAGES else GROUPS


def weight_layout(native_q4k: bool, columns: int = PROJECTION_COLUMNS):
    offsets = {}
    words = 0
    for stage in PROJECTIONS:
        for col, count in enumerate(projection_bands(stage, columns)):
            if count:
                offsets[stage, col] = words
                words += WEIGHT_WORDS * (1 + count * weight_groups(stage, native_q4k))
    return offsets, words


WEIGHT_OFFSETS, WEIGHTS = weight_layout(False)
