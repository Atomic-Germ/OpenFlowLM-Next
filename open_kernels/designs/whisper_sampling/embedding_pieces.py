"""Collect one ByteLevel token piece in the padding of each embedding position."""
import re

EMBED_CALL = re.compile(
    r'(?m)^([ ]*)func.call @whisper_head_embedding_part\((%\w+), (%\w+), (%\w+), (%\w+)\)'
    r' : \(memref<13440xui8>, memref<3840xf32>, memref<128xf32>, i32\) -> \(\)$'
)
EMBED_DECL = re.compile(
    r'(?m)^([ ]*)func.func private @whisper_head_embedding_part\([^\n]*link_with = "([^"]+)"[^\n]*$'
)
EMBED_DRAIN = re.compile(
    r'(?m)^      (%\w+) = aiex\.dma_configure_task_for @out0_0 \{\n'
    r'        aie\.dma_bd\(%arg2 : memref<103168xf32> offset = 0 len = 1280[^\n]*\)'
)
FREE_TASK = re.compile(r'(?m)^      aiex\.dma_free_task\(%\w+\)$')


def collect_pieces(text: str) -> str:
    """Add a record drain after the ten existing embedding output chunks."""
    declaration = EMBED_DECL.search(text)
    call = EMBED_CALL.search(text)
    if not declaration or not call:
        raise ValueError("the Whisper stream lacks the native resident embedding")
    start = text.rfind("aie.core(", 0, call.start())
    end = text.index("} {stack_size", call.end())
    core = text[start:end]
    core, count = re.subn(
        r'(=\s*arith.constant )10( : index\n\s+%\w+ = arith.cmpi ult,)',
        r'\g<1>11\2', core,
    )
    if count != 1:
        raise ValueError("unexpected embedding part loop")
    def record_call(match):
        indent, weights, position, output, part = match.groups()
        return (
            f"{indent}%piece_index = arith.constant 10 : i32\n"
            f"{indent}%piece_packet = arith.cmpi eq, {part}, %piece_index : i32\n"
            f"{indent}scf.if %piece_packet {{\n"
            f"{indent}  func.call @whisper_head_token_piece({weights}, {position}, {output})"
            " : (memref<13440xui8>, memref<3840xf32>, memref<128xf32>) -> ()\n"
            f"{indent}}} else {{\n  {match[0]}\n{indent}}}"
        )
    core, count = EMBED_CALL.subn(record_call, core)
    if count != 1:
        raise ValueError("unexpected resident embedding call count")
    text = text[:start] + core + text[end:]
    indent, obj = declaration.groups()
    text = text[:declaration.end()] + (
        f'\n{indent}func.func private @whisper_head_token_piece(memref<13440xui8>, '
        f'memref<3840xf32>, memref<128xf32>) attributes {{link_with = "{obj}"}}'
    ) + text[declaration.end():]
    match = EMBED_DRAIN.search(text)
    if not match:
        raise ValueError("missing resident embedding DMA")
    await_task = f"      aiex.dma_await_task({match[1]})\n"
    stop = text.index(await_task, match.end())
    text = text[:stop] + (
        "      %embedding_piece = aiex.dma_configure_task_for @out0_0 {\n"
        "        aie.dma_bd(%arg9 : memref<4096xf32> offset = 3840 len = 128)\n"
        "        aie.end\n"
        "      } {issue_token = true}\n"
        "      aiex.dma_start_task(%embedding_piece)\n"
    ) + text[stop:stop + len(await_task)] + (
        "      aiex.dma_await_task(%embedding_piece)\n"
    ) + text[stop + len(await_task):]
    return text


def embedding_only(text: str) -> str:
    """Keep just the embedding DMA prefix, to collect the final context token."""
    index = text.index("aiex.dma_await_task(%embedding_piece)")
    after = text.index("\n", index)
    # Awaiting the two output descriptors leaves only the two input frees.
    frees = list(FREE_TASK.finditer(text, after))[:2]
    if len(frees) != 2 or text[after:frees[-1].end()].strip().count("\n") != 1:
        raise ValueError("missing embedding resource releases")
    return text[:frees[-1].end()] + "\n    }\n  }\n}\n"
