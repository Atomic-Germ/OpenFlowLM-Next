"""Read sampled self-attention geometry from the immutable embedding position."""
import re

LAYERS = 4
HEADERS_PER_LAYER = 8
CACHE_WORDS_PER_LAYER = 3215360
POSITION_GEOMETRY_WORD = 1536

HEADER = re.compile(
    r"aie\.dma_bd\(%arg1 : memref<12861440xbf16> offset = (\d+) len = 4096 "
    r"sizes = \[1, 1, 1, 4096\] strides = \[0, 0, 0, 1\]\)"
    r"(?= \{packet = #aie.packet_info<pkt_type = 0, pkt_id = 3>\})"
)


def use_position_geometry(source: str) -> str:
    """Repoint the self-attention headers and preserve packet sizes in bytes."""
    if "%arg9: memref<4096xf32>" not in source:
        raise ValueError("sampled Whisper is missing the resident embedding position")
    redirects = [0] * LAYERS

    def header(match):
        layer, offset_in_layer = divmod(int(match[1]), CACHE_WORDS_PER_LAYER)
        if offset_in_layer or layer >= LAYERS:
            return match[0]
        redirects[layer] += 1
        return (
            f"aie.dma_bd(%arg9 : memref<4096xf32> offset = {POSITION_GEOMETRY_WORD} len = 2048 "
            "sizes = [1, 1, 1, 2048] strides = [0, 0, 0, 1])"
        )

    source = HEADER.sub(header, source)
    if redirects != [HEADERS_PER_LAYER] * LAYERS:
        raise ValueError(f"unexpected sampled Whisper geometry descriptors: {redirects}")
    return source
