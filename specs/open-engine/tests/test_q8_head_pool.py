import numpy as np
import pytest

from gguf_pool import (CH_Q8, dequant_pool_lmhead, dequant_q8_0, dequant_q8_chunk,
                       pack_q8_pool_lmhead, random_q8_0_blocks)


@pytest.mark.parametrize("hidden", [1280, 2048])
def test_q8_head_pool_uses_the_heads_hidden_width(hidden):
    rows = 384
    blocks = random_q8_0_blocks(rows, hidden, np.random.default_rng(278))
    reference = dequant_q8_0(blocks)
    packed = pack_q8_pool_lmhead(blocks)
    chunks = packed.reshape(-1, CH_Q8)
    index = 0
    for band in range(0, rows, 128):
        for column in range(0, hidden, 256):
            for row in range(band, band + 128, 32):
                np.testing.assert_array_equal(dequant_q8_chunk(chunks[index]),
                                              reference[row:row + 32, column:column + 256])
                index += 1
    np.testing.assert_array_equal(dequant_pool_lmhead(packed, rows, hidden), reference)
