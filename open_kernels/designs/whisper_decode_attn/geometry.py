"""Shared input layout for the Whisper decoder attention probe."""

HEADS = 20
WIDTH = 64
COLUMNS = 8
BLOCK_ROWS = 32
BLOCKS = 47
SELF_BLOCKS = 14
QUERY_FLOATS = 80  # [FP32 Q, valid rows, stream blocks, padding to 64 bytes]
KV_BLOCK_ELEMS = 2 * WIDTH * BLOCK_ROWS  # K block followed by V block
KV_ROWS = BLOCKS * BLOCK_ROWS
OUTPUT_FLOATS = WIDTH + KV_ROWS  # attended value followed by normalized probabilities
