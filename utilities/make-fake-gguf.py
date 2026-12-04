#!/usr/bin/env python3
"""Synthesize a minimal, valid GGUF that names a FAKE architecture.

    python utilities/make-fake-gguf.py --out /tmp/qwen35x-4b.gguf
    python utilities/make-fake-gguf.py --arch qwen35x --delta norm_eps=1e-5 \
        --out /tmp/qwen35x-4b.gguf

Only the header is real. `oflm_add.read_gguf_inventory` (and the whole
`build-new-family` evidence path) reads the GGUF's magic / version / KV table /
tensor infos, never the tensor payload, so a fake family needs a valid metadata
prefix and a representative tensor table -- no weights. That is the fixture for
driving `oflm dev build-new-family` end to end against a "new" architecture
without a real checkpoint, and it is how the new-family package format is tested.

The default geometry is Qwen3.5-4B (the qwen35 recipe). `--arch` renames the
architecture (which is what makes it a NEW family: `general.architecture` no
longer resolves in GGUF_FAMILIES), and `--delta field=value` overrides one spec
field to make the geometry genuinely distinct (a different kernel_hash) rather
than a pure rename. Supported `--delta` fields map to the GGUF key the family
builder reads.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

# GGUF metadata value types (llama.cpp gguf.h; read by parse_gguf_inventory).
GGUF_U8, GGUF_I8, GGUF_U16, GGUF_I16 = 0, 1, 2, 3
GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STRING, GGUF_ARRAY = 8, 9
GGUF_U64, GGUF_I64, GGUF_F64 = 10, 11, 12

# ggml tensor types (llama.cpp ggml.h). Weights are metadata-only here, so the
# type number is a label, not a promise about payload bytes.
GGML_F32 = 0

# Qwen3.5-4B geometry, as ModelSpec reads it. `_qwen35_gguf` / the generic
# candidate builder read every key below (prefix = general.architecture).
QWEN35_4B = {
    "embedding_length": 2560,
    "block_count": 32,
    "feed_forward_length": 9216,
    "vocab_size": 248320,
    "attention.head_count": 16,
    "attention.head_count_kv": 4,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "attention.layer_norm_rms_epsilon": 1e-6,
    "attention.sliding_window": 0,
    "rope.dimension_count": 64,
    "rope.freq_base": 10_000_000.0,
    "full_attention_interval": 4,
    "ssm.conv_kernel": 4,
    "ssm.group_count": 16,        # linear key heads
    "ssm.time_step_rank": 32,     # linear value heads
    "ssm.state_size": 128,        # linear key dim
    "ssm.inner_size": 4096,       # value heads * value dim
}

# One --delta field maps to a spec field + the GGUF key whose value it overrides.
# The value is re-encoded as the GGUF type the key already uses.
_DELTA_KEYS = {
    "norm_eps": "attention.layer_norm_rms_epsilon",
    "rope_theta": "rope.freq_base",
    "rotary_dim": "rope.dimension_count",
    "conv_kernel": "ssm.conv_kernel",
    "head_dim": "attention.key_length",
    "intermediate": "feed_forward_length",
}

_GEOMETRIES = {"qwen35-4b": QWEN35_4B}


def _u32(v: int) -> bytes:
    return struct.pack("<I", v)


def _u64(v: int) -> bytes:
    return struct.pack("<Q", v)


def _f32(v: float) -> bytes:
    return struct.pack("<f", v)


def _f64(v: float) -> bytes:
    return struct.pack("<d", v)


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _u64(len(b)) + b


def _value(typ: int, value) -> bytes:
    """Encode one metadata value; `typ` is the GGUF type tag."""
    if typ == GGUF_U8:
        return bytes([int(value)])
    if typ == GGUF_I8:
        return struct.pack("<b", int(value))
    if typ == GGUF_U16:
        return _u16(int(value))
    if typ == GGUF_I16:
        return struct.pack("<h", int(value))
    if typ == GGUF_U32:
        return _u32(int(value))
    if typ == GGUF_I32:
        return struct.pack("<i", int(value))
    if typ == GGUF_F32:
        return _f32(float(value))
    if typ == GGUF_BOOL:
        return bytes([1 if value else 0])
    if typ == GGUF_STRING:
        return _str(str(value))
    if typ == GGUF_U64:
        return _u64(int(value))
    if typ == GGUF_I64:
        return struct.pack("<q", int(value))
    if typ == GGUF_F64:
        return _f64(float(value))
    raise ValueError(f"unsupported GGUF value type {typ}")


def _u16(v: int) -> bytes:
    return struct.pack("<H", v)


def _int_type(value: int) -> int:
    """The narrowest GGUF unsigned/integer tag that holds a non-negative int."""
    if value < 0:
        return GGUF_I32
    if value <= 0xFF:
        return GGUF_U8
    if value <= 0xFFFF:
        return GGUF_U16
    if value <= 0xFFFFFFFF:
        return GGUF_U32
    return GGUF_U64


def _scalar_type(value) -> int:
    if isinstance(value, bool):
        return GGUF_BOOL
    if isinstance(value, int):
        return _int_type(value)
    if isinstance(value, float):
        return GGUF_F32
    if isinstance(value, str):
        return GGUF_STRING
    raise ValueError(f"cannot infer a GGUF type for {value!r}")


def _kv(name: str, value) -> tuple[bytes, bytes]:
    typ = _scalar_type(value)
    return _str(name) + _u32(typ), _value(typ, value)


def tensor_shapes(geometry: dict) -> list[tuple[str, int, list[int]]]:
    """The Qwen3.5 tensor table: name -> (ggml_type, dims), for every layer.

    Layer 0 and every full-attention layer (index % 4 == 3) carry the
    attention tensors; the linear layers carry the fused q/k/v and gate. The
    tensor NAMES are what `from_gguf_candidate` reads (`qk_norm` from
    `attn_q_norm.weight` / `attn_k_norm.weight`, `attn_gate` from
    `attn_gate.weight`); the dims are representative, not load-bearing.
    """
    hid = geometry["embedding_length"]
    ff = geometry["feed_forward_length"]
    heads = geometry["attention.head_count"]
    kvh = geometry["attention.head_count_kv"]
    hd = geometry["attention.key_length"]
    vocab = geometry["vocab_size"]
    n = geometry["block_count"]
    interval = geometry["full_attention_interval"]
    lkey = geometry["ssm.group_count"]
    lval = geometry["ssm.time_step_rank"]
    ldim = geometry["ssm.state_size"]

    lin_qkv = 2 * lkey * ldim + lval * ldim       # fused q|k|v rows
    lin_out = lval * ldim                         # value width
    qw = heads * hd                               # fused [q | gate]
    kvw = kvh * hd

    out: list[tuple[str, int, list[int]]] = [
        ("token_embd.weight", GGML_F32, [vocab, hid]),
        ("output_norm.weight", GGML_F32, [hid]),
        ("output.weight", GGML_F32, [vocab, hid]),
    ]
    for i in range(n):
        full = (i + 1) % interval == 0
        blk = f"blk.{i}."
        common = [
            (blk + "attn_norm.weight", [hid]),
            (blk + "attn_post_norm.weight", [hid]),
            (blk + "ffn_up.weight", [ff, hid]),
            (blk + "ffn_gate.weight", [ff, hid]),
            (blk + "ffn_down.weight", [hid, ff]),
        ]
        if full:
            names = [
                (blk + "attn_q.weight", [qw, hid]),
                (blk + "attn_k.weight", [kvw, hid]),
                (blk + "attn_v.weight", [kvw, hid]),
                (blk + "attn_output.weight", [hid, qw]),
                (blk + "attn_q_norm.weight", [hd]),
                (blk + "attn_k_norm.weight", [hd]),
            ]
        else:
            names = [
                (blk + "attn_qkv.weight", [lin_qkv, hid]),
                (blk + "attn_gate.weight", [lin_out, hid]),
                (blk + "attn_ssm_in.weight", [lin_qkv, hid]),
                (blk + "attn_ssm_out.weight", [hid, lin_out]),
                (blk + "attn_ssm_a", [lval]),
                (blk + "attn_ssm_dt", [lval]),
                (blk + "attn_ssm_conv1d.weight", [lin_qkv]),
                (blk + "attn_ssm_norm.weight", [ldim]),
            ]
        for name, dims in common + names:
            out.append((name, GGML_F32, dims))
    return out


def write_gguf(path: Path, arch: str, geometry: dict, name: str) -> None:
    kv = [
        ("general.architecture", arch),
        ("general.name", name),
        ("general.size_label", "4B"),
    ]
    for key, value in geometry.items():
        kv.append((f"{arch}.{key}", value))

    tensors = tensor_shapes(geometry)

    buf = bytearray()
    buf += b"GGUF"
    buf += _u32(3)                          # version
    buf += _u64(len(tensors))               # n_tensors
    buf += _u64(len(kv))                    # n_kv
    for k, v in kv:
        hdr, val = _kv(k, v)
        buf += hdr
        buf += val
    offset = 0                              # payload is never read; offsets are labels
    for tname, ty, dims in tensors:
        buf += _str(tname)
        buf += _u32(len(dims))
        for d in dims:
            buf += _u64(d)
        buf += _u32(ty)
        buf += _u64(offset)
    path.write_bytes(bytes(buf))


def parse_delta(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise SystemExit(f"--delta must be field=value, got {spec!r}")
    field, value = spec.split("=", 1)
    field = field.strip()
    if field not in _DELTA_KEYS:
        raise SystemExit(f"--delta field {field!r} is not supported "
                         f"(have {', '.join(sorted(_DELTA_KEYS))})")
    return field, value.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="qwen35x",
                    help="general.architecture (default: qwen35x, a fake rename of qwen35)")
    ap.add_argument("--base", default="qwen35-4b",
                    help="the base geometry to clone (default: qwen35-4b)")
    ap.add_argument("--delta", action="append", default=[],
                    help="override one spec field: field=value (repeatable), "
                         f"e.g. norm_eps=1e-5 (have {', '.join(sorted(_DELTA_KEYS))})")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--name", default="", help="general.name (default: from --arch)")
    args = ap.parse_args()

    if args.base not in _GEOMETRIES:
        raise SystemExit(f"--base {args.base!r} is not known (have {', '.join(_GEOMETRIES)})")
    geometry = dict(_GEOMETRIES[args.base])
    deltas = [parse_delta(d) for d in args.delta]
    for field, raw in deltas:
        key = _DELTA_KEYS[field]
        # Match the value's GGUF type to the key's existing type so the header
        # stays self-consistent (norm_eps / rope_theta are floats, the rest ints).
        existing = geometry[key]
        if isinstance(existing, float):
            value = float(raw)
        else:
            value = int(float(raw))
        geometry[key] = value
        print(f"delta: {field} = {value} ({arch}.{key})", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(out, args.arch, geometry, args.name or f"{args.arch}-4B")
    print(f"wrote {out}: arch {args.arch!r}, {geometry['block_count']} layers, "
          f"hidden {geometry['embedding_length']}, {len(tensor_shapes(geometry))} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
