# Traces: OPEN-DECODE-SPECULATIVE-VERIFY (canonical spec: specs/open-engine/spec.md)
"""Recipe output only; the bit-identity claim is the spec's manual procedure."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from recipes.cache import build_key
from recipes.manifest import manifest
from recipes.qwen35 import layout
from recipes.spec import FULL, LINEAR, ModelSpec

FIX = Path(__file__).resolve().parent / "fixtures"
ARGS = ["pool", "vxres", "consts", "state", "act", "ptab"]


def _bonsai(quant: str = "t2", lm_head: str | None = "rotated") -> ModelSpec:
    cfg = json.loads((FIX / "config_qwen35_27b.json").read_text(encoding="utf-8"))
    cfg["prism_hadamard"] = {"block_size": 1024, "og_signs": [1, -1] * 3072}
    if lm_head:
        cfg["prism_hadamard"]["lm_head"] = lm_head
    return dataclasses.replace(ModelSpec.from_hf_config(cfg), quant=quant)


def test_bonsai_t2_carries_the_verify_image(monkeypatch):
    monkeypatch.delenv("OPEN_LAYER_VERIFY", raising=False)
    spec = _bonsai()
    m = manifest(spec, key="k")
    v = m["verify"]
    L = layout(spec)
    assert v["width"] == 4
    assert v["slot_bytes"] >= L.STATE_BYTES and v["slot_bytes"] % 4096 == 0
    assert v["act_bytes"] == max(L.A_BYTES, L.AA_BYTES)
    assert m["contexts"]["verify"] == "vlx/final.xclbin"
    for k, patch in (("vlx", "stateslot"), ("vax", "attnposv"), ("vlm", None)):
        for name in (k, k + "2", k + "3"):
            assert m["kernels"][name]["context"] == "verify"
            assert m["kernels"][name].get("patch") == patch
    assert m["kernels"]["vax2"]["nq"] == 2 and m["kernels"]["vax3"]["nq"] == 3 and "nq" not in m["kernels"]["vax"]
    assert m["kernels"]["lx"]["patch"] == "stateslot"
    assert v["programs"][LINEAR] == [{"op": "run", "kernel": "vlx", "args": ARGS}]
    assert v["programs"][FULL] == [{"op": "run", "kernel": "vax", "args": ARGS}]
    assert v["tail"][0]["kernel"] == "vlm" and v["xres"] == "vxres" and v["logits"] == "vlogits"
    assert sorted(v["narrow"]) == ["2", "3"]
    for n in ("2", "3"):
        assert v["narrow"][n]["programs"][LINEAR] == [{"op": "run", "kernel": "vlx" + n, "args": ARGS}]
        assert v["narrow"][n]["programs"][FULL] == [{"op": "run", "kernel": "vax" + n, "args": ARGS}]
        assert v["narrow"][n]["tail"][0]["kernel"] == "vlm" + n
    g = m["globals"]
    assert g["vxres"] == 4 * spec.hidden * 4 and g["vlogits"] == 4 * spec.vocab * 4
    b = m["builds"]
    assert {b[k]["env"]["VUX_PART"] for k in ("vlx", "vax", "vlm")} == {"0", "1", "2"}
    assert all(b[k]["design"] == "verify/vux.py" for k in ("vlx", "vax", "vlm", "vlx2", "vax3"))
    assert "VUX_N" not in b["vlx"]["env"] and b["vlx2"]["env"]["VUX_N"] == "2" and b["vlm3"]["env"]["VUX_N"] == "3"
    assert len({b[k]["build_dir"] for k in b if k[:3] in ("vlx", "vax", "vlm")}) == 9


def test_verify_off_and_unsupported(monkeypatch):
    spec = _bonsai()
    k_on = build_key(spec)
    monkeypatch.setenv("OPEN_LAYER_VERIFY", "0")
    m = manifest(spec, key="k")
    assert "verify" not in m and "verify" not in m["contexts"] and "vlx" not in m["kernels"]
    assert "patch" not in m["kernels"]["lx"]
    assert build_key(spec) != k_on
    monkeypatch.delenv("OPEN_LAYER_VERIFY")
    # no rotated ternary head in the layers' chunk law: no in-layer tail, so no verify image
    assert "verify" not in manifest(_bonsai(lm_head=None), key="k")


# Traces: OPEN-GEMM-T2
def test_bonsai_t2_flash_view_carries_attn_fa256_to_native_context(monkeypatch):
    monkeypatch.delenv("QWEN35_PRISM_BLOCK", raising=False)
    monkeypatch.setenv("QWEN35_GGUF_FLASH", "1")
    monkeypatch.setenv("QWEN35_GGUF_FLASH_MAX_CTX", "262144")
    m = manifest(_bonsai(), key="k", max_ctx=262144)
    gb = m["gguf"]["layer_types"]["full_attention"]["gemm_block"]
    assert gb["attn_block"]["l_max"] == 4096 and gb["attn_fa"]["l_max"] == 262144
    assert gb["x_bfp"] and gb["weights"]
    env = m["builds"]["fa262144"]["env"]
    assert (env["AF_HEADS"], env["AF_KV_HEADS"], env["AF_MAX_ROWS"]) == ("24", "4", "262144")
    monkeypatch.setenv("QWEN35_PRISM_BLOCK", "0")
    m = manifest(_bonsai(), key="k", max_ctx=262144)
    assert "gemm_block" not in m["gguf"]["layer_types"]["full_attention"]


# Traces: OPEN-ATTN-KVSLICE
def test_bonsai_t2_decode_ax_streams_two_window_slices(monkeypatch):
    monkeypatch.delenv("DUX_KVSLICE", raising=False)
    m = manifest(_bonsai(), key="k")
    assert m["kernels"]["ax"]["kvslice"] == 4 and "rb_win" not in m["kernels"]["ax"]
    # the verify image keeps the broadcast window in whole blocks
    assert m["kernels"]["vax"]["rb_win"] == 4 and "kvslice" not in m["kernels"]["vax"]
    monkeypatch.setenv("DUX_KVSLICE", "0")
    off = manifest(_bonsai(), key="k")
    assert off["kernels"]["ax"]["rb_win"] == 4 and "kvslice" not in off["kernels"]["ax"]
