"""The Qwen3.5 dense recipe: two families composed, not a third one written.

A Qwen3.5 dense layer is a Qwen3.6-MoE layer with the MoE block replaced by a
silu-gated dense FFN. Everything else -- the 3 linear : 1 full layer pattern,
the gated DeltaNet, the attention output gate, head_dim 256 with a partial
RoPE of 64, 16 linear key heads of 128, conv kernel 4, the q8 lm_head -- is the
MoE's. So this module is a thin surface:

    layout / common / linear / attn   qwen36moe's, with ffn="dense"
                                      (the MoE block, router and shared expert dropped;
                                      the FFN's pool block and `h` / `out2` act stages added)
    ffn                               qwen36moe.ffn_geometry: recipes/dense.py's arithmetic
                                      for the up | gate | act | down tail at this width
    pack_plan                         the MoE plan's ops for qkv / z / q / k / v / gate / o and
                                      the linear consts, the dense plan's std_perm for
                                      up / gate / down, plus the two ops this container needs:
                                      `requant_q4_1` for the q8 ssm_out_proj and `transpose`
                                      for the bf16 alpha / beta copies
    programs                          ONE run per layer type -- nothing is routed, so there is
                                      no part split (the MoE needs two streams only because
                                      the router's output patches the second one)
    gemm_route                        the MoE's block prefill route with ffn="dense": the same
                                      linear / full halves, and the FFN as the shared expert's
                                      two GEMMs without its gate (OPEN-PREFILL-BATCH)

The container (probed on Qwen3.8-Distilled-9B-NPU2, 2026-09-06) names its
tensors `model.layers.N.` and stores every projection as q4_1 / 5120 EXCEPT
three per linear layer: `ssm_out_proj` is q8 / 8704 (the MoE stores it q4_1),
and `ssm_{alpha,beta}_proj` are q8 with a bf16 `[heads, hidden]` copy beside
them (the MoE stores `[hidden, heads]`, which is what `glue_ab` reads).
The q8 out projection is re-quantised to q4_1 on the host: it is the only q8
GEMV in the model, the main cores have no q8 entry point, and the 35B already
runs this exact projection at q4_1. See OPEN-FAMILY-QWEN35 in
specs/open-engine/spec.md and the plan's risk R3 for the measured cost.

Images are refused as on the other VLM families: the open engine has no vision
path, so a request carrying one routes to the closed engine.
"""
from __future__ import annotations

import os

from . import gguf as GGUF
from .catalogue import LIMITS, OpRangeError, check_buffer_args, require
from . import qwen36moe as M
import os

from .attnknobs import probe_env as _attn_probe_env
from .qwen36moe import (BAND_ROWS, CHUNK, ELEM, Q8_CHUNK, Recipe, ab_lanes, ffn_geometry, mixed_check,
                        per_call, proj_op, q4_chunks, quant_check, require_gemv, roundup, t2_check)
from .spec import FULL, LINEAR, ModelSpec

FAMILY = "qwen35"
FFN = "dense"
# OPEN-QUANT-T2's rotated head: a 2-bit chunk (32 rows x 256 K) at its unpadded size -- the head
# has its own pool and its own design (designs/lm_head_t2), so none of the layer pools' padding.
LM_T2_CHUNK = 2176
LM_T2_BAND_ROWS = 64


def head_t2(spec: ModelSpec) -> bool:
    """The container's head is PrismML's rotated ternary weight itself (prism_hadamard.lm_head
    "rotated", q4nx-build's exact q4_1 copy): it runs as t2 through lm_head_t2, with the FWHT on
    its input, whatever format the layers stream. Every other spec keeps the q8 head."""
    return bool(spec.hadamard) and spec.hadamard.get("lm_head") == "rotated"


def lm_t2_chunks(spec: ModelSpec) -> int:
    """t2 chunks in the rotated head: 32-row blocks x 256-wide k-tiles."""
    return spec.vocab // 32 * (spec.hidden // 256)


def lm_t2_pool_bytes(spec: ModelSpec) -> int:
    """The head pool: exactly the chunks lm_head_t2 streams (pack_lmhead zeroes and fills it)."""
    return lm_t2_chunks(spec) * LM_T2_CHUNK


def _check(spec: ModelSpec) -> None:
    n = LIMITS["n_cols"]
    if spec.family != FAMILY:
        raise OpRangeError(f"qwen35 recipe given a {spec.family!r} spec")
    quant_check(spec, "qwen35")
    mixed_check(spec, "qwen35", ("attn", "linear", "linear_out", "ffn"))
    t2_check(spec, "qwen35", ("attn", "linear", "linear_out", "ffn"))
    if spec.quant_of("experts") == "q8" or spec.quant_of("shared") == "q8":
        raise OpRangeError("qwen35: this family has no experts; the 'experts' / 'shared' roles "
                           "cannot be set")
    if spec.num_experts or spec.moe_intermediate or spec.shared_expert_intermediate:
        raise OpRangeError("qwen35: a MoE spec belongs to the qwen36moe recipe")
    if spec.intermediate == 0:
        raise OpRangeError("qwen35: no dense FFN (intermediate is 0)")
    if spec.activation != "silu":
        raise OpRangeError(f"qwen35: activation {spec.activation!r} (silu only)")
    if spec.sandwich_norms or spec.has_local:
        raise OpRangeError("qwen35: sandwich norms / sliding windows are not this family")
    if not spec.has_linear and not spec.has_full:
        raise OpRangeError("qwen35: every layer must be a linear-attention or full-attention layer")
    for what, v in (("hidden", spec.hidden), ("intermediate", spec.intermediate)):
        if v % (BAND_ROWS * n):
            raise OpRangeError(f"qwen35: {what} {v} is not a multiple of {BAND_ROWS * n} "
                               f"(64-row bands over {n} cores)")
    pc = per_call(spec, FFN)
    require("ln", width=spec.hidden)
    if head_t2(spec):
        require("lm_head_t2", K=spec.hidden, vocab=spec.vocab)
    else:
        require("lm_head_q8", K=spec.hidden, vocab=spec.vocab)
    # the FFN tail (recipes/dense.py's GEMV points, at this family's widths); a split down
    # GEMV asks for each piece's K, which is what the core actually runs
    require_gemv(spec, "ffn", spec.hidden, spec.intermediate // n, pc)
    for k in M.down_split(spec) or (spec.intermediate,):
        require_gemv(spec, "ffn", k, spec.hidden // n, pc)
    if spec.has_linear:
        require("deltanet", heads=spec.lin_value_heads, dim=spec.lin_value_dim,
                key_heads=spec.lin_key_heads, conv_kernel=spec.conv_kernel)
        if spec.lin_key_dim != spec.lin_value_dim:
            raise OpRangeError("qwen35: DeltaNet key and value head dims must match")
        require_gemv(spec, "linear", spec.hidden, spec.lin_qkv_dim // n, pc)
        require_gemv(spec, "linear", spec.hidden, spec.lin_value_width // n, pc)
        require_gemv(spec, "linear_out", spec.lin_value_width, spec.hidden // n, pc)
        fills = glue_side_fills(spec)
        # PR #148 implements the >32-head case (glue_ab_w.cc's 64-lane tile and the
        # half-outer walk in glue_side_fills), so the old "fused wide glue needs 3 input
        # DMA channels" refusal is gone: head count no longer gates this recipe.
        # The FP32 route has 17 sequential fills, bounded by Pipeline(3);
        # its half-tile schedule is hardware-validated independently.
        if fills > LIMITS["shim_fills"] and not M.linear_fp32(spec):
            raise OpRangeError(
                f"qwen35: the glue's side channel needs {fills} fills at hidden {spec.hidden} "
                f"(each xn half, then both accumulators' weight tiles for it, then small and conv), "
                f"over the {LIMITS['shim_fills']} a whole-layer design's shim budget allows. The "
                f"fallback is a second side-class fifo for the xn halves (a design change, not a knob).")
    if spec.has_full:
        require("attn", head_dim=spec.head_dim, num_heads=spec.num_heads, num_kv_heads=spec.num_kv_heads,
                rotary_dim=spec.rotary_dim, rope_theta=spec.rope_theta, qk_norm=spec.qk_norm,
                attn_gate=spec.attn_gate)
        require_gemv(spec, "attn", spec.hidden, spec.attn_q_width // n, pc)
        require_gemv(spec, "attn", spec.hidden, spec.attn_kv_width // n, pc)
        require_gemv(spec, "attn", spec.attn_q_width, spec.hidden // n, pc)
    if M.norm_split(spec) and 4 * spec.hidden * 2 + M.STACK > M.NORM_L1:
        raise OpRangeError(f"qwen35: the norm helper cannot hold three {spec.hidden * 2} B elements and "
                           f"one output at hidden {spec.hidden}, even split")


def xn_side_elems(spec: ModelSpec) -> int:
    """4 KB elements the layer-entry norm output arrives in on the glue's `side` channel."""
    return roundup(spec.hidden * (4 if M.linear_fp32(spec) else 2), ELEM) // ELEM


def ab_tiles_per_half(spec: ModelSpec) -> list[int]:
    """Alpha (or beta) weight tiles that belong to each 4 KB half of the xn: a tile is one
    4 KB element of the projection -- 64 rows at 32 lanes, 32 rows at the 27B's 64 -- and a
    half carries min(2048, HID - h*2048) rows. Equal halves only when HID is a multiple of
    2048 -- at HID 2560 the two halves are 32 and 8 tiles."""
    rows = ELEM // (4 if M.linear_fp32(spec) else 2)
    per_tile = ELEM // (2 * ab_lanes(spec))
    return [min(rows, spec.hidden - h * rows) // per_tile for h in range(xn_side_elems(spec))]


def glue_side_fills(spec: ModelSpec) -> int:
    """DMA fills the glue's `side` channel issues in one linear-attention dispatch: each xn
    half and its weight tiles, then `small` and the conv taps. Walked accumulator-outer (each
    half carried once per accumulator) one half (HID <= 2048) makes 6 and two (the 4B and the
    9B) make 10; three (the 27B) would make 14, so there the walk turns half-outer, carrying
    each half once for both accumulators, and makes 11 (`qwen36moe.glue_fills`).
    designs/layer_x/lx.py's `dense_sequence` issues exactly these, throttled through
    ironutil.Pipeline: a shim channel's start queue is 4 BDs deep, so they cannot go into
    one TaskGroup."""
    x = xn_side_elems(spec)
    return M.glue_fills(x, M.glue_fills(x, False) > LIMITS["shim_fills"])


def layout(spec: ModelSpec, max_ctx: int = 4096):
    """The MoE recipe's, with the dense tail selected -- NOT a re-derivation: every
    DeltaNet and attention constant is the one `qwen36moe.layout` gives for the same
    attention geometry (tests/test_qwen35.py asserts that against a MoE twin spec)."""
    return M.layout(spec, max_ctx, FFN)


def common(spec: ModelSpec):
    return M.common(spec, FFN)


def recipe(spec: ModelSpec, max_ctx: int = 4096) -> Recipe:
    _check(spec)
    return M.recipe(spec, max_ctx, FFN)


# ---- the packing plan: tensor -> offset -> chunk order. `{l}` is the layer index.
def pack_plan(spec: ModelSpec) -> dict:
    L, F = layout(spec), ffn_geometry(spec)
    hid, ff = spec.hidden, spec.intermediate
    pre = "model.layers.{l}."
    ffn_pool = [
        proj_op(spec, "ffn", pre + "mlp.up_proj.weight", L.POOL_FFN_UP, ff, hid, hid),
        proj_op(spec, "ffn", pre + "mlp.gate_proj.weight", L.POOL_FFN_GATE, ff, hid, hid),
        proj_op(spec, "ffn", pre + "mlp.down_proj.weight", L.POOL_FFN_DOWN, hid, ff, ff),
    ]
    plan: dict = {"pool_bytes": L.POOL_BYTES, "chunk_bytes": M.pool_chunk(spec), "layer_types": {},
                  "lm_head": lm_head_plan(spec),
                  "embed": {"tensor": "model.embed_tokens.weight", "dim": hid},
                  "norm": {"tensor": "model.norm.weight", "bytes": hid * 2}}
    if spec.has_linear:
        vw, nch, heads = spec.lin_value_width, spec.lin_qkv_dim, spec.lin_value_heads
        side = L.C_SIDE
        # dn_glue's accumulator is 32 lanes wide whatever the head count, so a 16-head model's
        # projection is written [hid, 32] with columns 16..31 zero. `dst_rows` appears ONLY
        # when it differs from `rows`: an extra key would move every existing family's plan,
        # its manifest and its build key for a value they already have.
        #
        # PR #148: the layer path no longer packs bank-major. Above 32 heads the whole-layer
        # glue is glue_ab_w.cc's single 64-lane tile, so the dense/layer_x reader wants one
        # [hid, lanes] row layout and `dst_rows` pads it (columns lanes.. zero). The
        # `transpose_banked` opcode stays in the engine for the standalone wide_deltanet
        # probes (recipes/wide_deltanet.py), which read 32-lane banks.
        lanes = ab_lanes(spec)
        pad = {"dst_rows": lanes} if lanes != heads else {}
        plan["layer_types"][LINEAR] = {
            "pool": ffn_pool + [
                proj_op(spec, "linear", pre + "linear_attn.qkv_proj.weight", L.POOL_QKV, nch, hid, hid),
                proj_op(spec, "linear", pre + "self_attn.gate_proj.weight", L.POOL_Z, vw, hid, hid),
            ],
            "consts": [
                {"op": "put", "tensor": pre + "input_layernorm.weight", "dst": L.C_LNW, "cap": L.ELN},
                # the container's q8 alpha / beta come with a bf16 [heads, hidden] copy; the glue
                # reads `lanes`-wide rows (32 normally, 64 for glue_ab_w.cc above 32 heads).
                {"op": "transpose", "tensor": pre + "linear_attn.ssm_alpha_proj.bf16.weight",
                 "dst": side + L.SIDE_ALPHA, "rows": heads, "cols": hid, "elem": 2, **pad},
                {"op": "transpose", "tensor": pre + "linear_attn.ssm_beta_proj.bf16.weight",
                 "dst": side + L.SIDE_BETA, "rows": heads, "cols": hid, "elem": 2, **pad},
                {"op": "put", "tensor": pre + "linear_attn.ssm_a", "dst": side + L.SIDE_SMALL,
                 "cap": heads * 4},
                {"op": "put", "tensor": pre + "linear_attn.ssm_dt.bias",
                 "dst": side + L.SIDE_SMALL + heads * 4, "cap": heads * 4},
                {"op": "conv_transpose", "tensor": pre + "linear_attn.ssm_conv1d.weight",
                 "dst": side + L.SIDE_CONV, "taps": spec.conv_kernel, "groups": nch // 1024, "width": 1024},
                {"op": "put", "tensor": pre + "linear_attn.ssm_norm.weight", "dst": L.C_NW,
                 "cap": spec.lin_value_dim * 2},
                {"op": "put", "tensor": pre + "post_attention_layernorm.weight", "dst": L.C_POSTLN,
                 "cap": L.ELN},
                # `ssm_out_proj` is stored q8 here and q4_1 in the 35B's container; the plan is
                # the same either way -- std_perm re-quantises a q8 source on the way into the
                # pool, because both formats hold the same 32 x 256 tile (OPEN-PACK-PLAN, R3).
                proj_op(spec, "linear_out", pre + "linear_attn.ssm_out_proj.weight", L.C_WOUT,
                        hid, vw, vw),
            ],
        }
    if spec.has_full:
        qw, kvw, hd = spec.attn_q_width, spec.attn_kv_width, spec.head_dim
        nq = q4_chunks(qw, hid)
        plan["layer_types"][FULL] = {
            "pool": ffn_pool + [
                # q_proj is the fused [q | gate] rows; the pool splits the halves
                proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_Q, qw, hid, hid, chunk0=0),
                proj_op(spec, "attn", pre + "self_attn.k_proj.weight", L.POOL_K, kvw, hid, hid),
                proj_op(spec, "attn", pre + "self_attn.v_proj.weight", L.POOL_V, kvw, hid, hid),
                proj_op(spec, "attn", pre + "self_attn.q_proj.weight", L.POOL_GATE, qw, hid, hid, chunk0=nq),
                proj_op(spec, "attn", pre + "self_attn.o_proj.weight", L.POOL_O, hid, qw, qw),
            ],
            "consts": [
                {"op": "put", "tensor": pre + "input_layernorm.weight", "dst": L.CA_LNW, "cap": L.ELN},
                {"op": "put", "tensor": pre + "post_attention_layernorm.weight", "dst": L.CA_POSTLN,
                 "cap": L.ELN},
                {"op": "put", "tensor": pre + "self_attn.q_norm.weight", "dst": L.CA_META, "cap": hd * 2},
                {"op": "put", "tensor": pre + "self_attn.k_norm.weight", "dst": L.CA_META + hd * 2,
                 "cap": hd * 2},
            ],
        }
    return plan


def lm_head_plan(spec: ModelSpec) -> dict:
    """The lmpool's pack: the q8 head's supertile order, or -- for a rotated ternary head --
    `t2_perm` (std_perm's 64-row band order, the order lm_head_t2 streams) into unpadded
    LM_T2_CHUNK chunks, re-derived at load from the container's exact q4_1 copy."""
    hid = spec.hidden
    if head_t2(spec):
        return {"pool_bytes": lm_t2_pool_bytes(spec),
                "ops": [{"op": "t2_perm", "tensor": "lm_head.weight", "dst": 0, "nch": lm_t2_chunks(spec),
                         "in_dim": hid, "chunk_bytes": LM_T2_CHUNK}]}
    return {"pool_bytes": layout(spec).LMHEAD_POOL_BYTES,
            "ops": [{"op": "lmhead_q8", "tensor": "lm_head.weight", "chunk_bytes": Q8_CHUNK, "in_dim": hid, "dst": 0}]}


BLOCK_LOOP_VALIDATED = {
    # Qwen3.8-27B: 1.80x at 264 engine tokens, 13/13 boundary cases, 16/16 decode tokens
    # (Phase 28.2/28.5). `Atomic-Germ/Qwen3.8-27B-NPU2`'s own config.json derives this.
    "sha256:2a510346192e7ae9fbf24417c61fd7f6e90905c807ecd1fe444a4da7333f3458": "Qwen3.8-27B",
}


def block_loop_validated(spec: ModelSpec) -> bool:
    """Whether THIS exact configuration's block-loop prefill was measured correct and faster.

    `Core::layer_major_ok()` passes for most dense sets, so the block loop is *available*
    nearly everywhere; taking it on availability alone would move models nobody ran. This
    is the recipe saying "this geometry was measured", and the key is the whole spec rather
    than a subset of it: a near-match that differs only in, say, `num_kv_heads` produces a
    different route and a different cost, and must not inherit the flag.

    Dense sizes other than 27B keep the block loop as an available route; they just do not
    claim it was measured better. `paired_prefill()` below still covers the wide dense
    geometry for the precision route, which is a separate claim.
    """
    return spec.spec_hash() in BLOCK_LOOP_VALIDATED


def paired_prefill(spec: ModelSpec) -> bool:
    """The independently validated dense wide input/weight precision route."""
    return (spec.hidden == 5120 and spec.intermediate == 17408 and
            spec.lin_key_heads == 16 and spec.lin_value_heads == 48 and
            spec.lin_key_dim == spec.lin_value_dim == 128 and spec.conv_kernel == 4 and
            spec.num_heads == 24 and spec.num_kv_heads == 4 and spec.head_dim == 256 and
            spec.rotary_dim == 64 and spec.norm_eps == 1e-6 and
            all(spec.quant_of(role) == "q4_1" for role in ("attn", "linear", "linear_out", "ffn")))


def gemm_route(spec: ModelSpec, flash: bool = False, bf16: bool = False) -> dict | None:
    """The block prefill route (OPEN-PREFILL-BATCH): `qwen36moe.gemm_route` over this family's
    pack plan, with the dense FFN in place of the MoE block. None means the sequential set,
    byte for byte what it was: a projection at q8, or a size whose projections the GEMM cannot
    tile (not a multiple of 256) -- refused here rather than failing the whole export, since
    the sequential path serves that size either way."""
    plan = pack_plan(spec)["layer_types"]
    try:
        if spec.quant == "q4_1_f32":
            # The GGUF-direct twin's pool is the f32-scale one (6144 B a chunk);
            # the block-prefill GEMM reads the bf16 chunk law by a hardcoded
            # constant, so a f32-scale set must not advertise the route -- the
            # engine then prefills through step() (decode-as-prefill), which is
            # exact. The same holds for the MoE recipe.
            return None
        flash_limit = int(os.environ.get("QWEN35_GGUF_FLASH_MAX_CTX", "8192")) if flash else 4096
        if flash and (not 8192 <= flash_limit <= 262144 or flash_limit % 256):
            raise ValueError("QWEN35_GGUF_FLASH_MAX_CTX must be a multiple of 256 between 8192 and 262144")
        route = M.gemm_route(spec, FFN, plan, max_ctx=flash_limit, dense_flash=flash, dense_bf16=bf16)
    except OpRangeError:
        return None
    if route and not (flash or bf16) and paired_prefill(spec):
        for g in route["layer_types"].values():
            g["low_kernels"] = {}
            for step in g["program"] + g["ffn_program"]:
                high = step["kernel"]
                low = high + "_low"
                g["low_kernels"][high] = low
                route["contexts"][low] = f"{low}/final.xclbin"
                route["kernels"][low] = dict(context=low, insts=f"{low}/insts.bin",
                                             build=low, weight_component="bf16_residual")
                b = route["builds"][high]
                route["builds"][low] = dict(design=b["design"], build_dir=b["build_dir"] + "_low",
                                            env=dict(b["env"], GQP_WEIGHT_LOW="1", GQP_BREUSE="0"))
    if M.is_t2(spec):
        _t2_gemm_weights(route, plan)
        if spec.hadamard and spec.has_linear and os.environ.get("QWEN35_T2_AB", "1") != "0":
            _t2_ab_rows(spec, route)
    return route


T2_AB_PLANES = 8      # ~3.6e-3 relative weight error, below the x operand's bfp16 rounding (measured 2026-12-07)


def _t2_ab_rows(spec: ModelSpec, route: dict) -> None:
    """OPEN-GEMM-T2-AB: the linear layer's bf16 alpha / beta projections ride the qkv | z GEMM as
    T2_AB_PLANES ternary planes each (pools.cpp q35_t2ab), so the host only sums planes instead of
    two [hidden x lanes] products a token. QWEN35_T2_AB=0 at export leaves them on the host."""
    lanes = spec.lin_value_heads
    rows = 2 * lanes * T2_AB_PLANES
    gb = route["layer_types"].get(LINEAR)
    if gb is None or rows % 256:
        return
    hid = spec.hidden
    step = gb["program"][0]
    old = step["kernel"]
    n_old = gb["qkv_dim"] + gb["vw"]
    n_new = n_old + rows
    name = old.replace(f"n{n_old}_", f"n{n_new}_")
    assert name != old and step["args"][0] == "gqkvz_w", step
    w = gb["weights"]["gqkvz_w"]["pack"]
    end = sum(op["nch"] * op["chunk_bytes"] for op in w)
    w.append({"op": "q35_t2ab", "tensor": M._G + "ssm_alpha.weight", "up": M._G + "ssm_beta.weight", "dst": end,
              "nch": rows // 32 * (hid // 256), "in_dim": hid, "chunk_bytes": M.T2_CHUNK, "rows": lanes,
              "cols": hid, "planes": T2_AB_PLANES, **M.gguf_vtile(spec, 0, 1)})
    gb["program"][0] = {**step, "kernel": name, "args": ["gqkvz_w", step["args"][1], f"gemm_y_n{n_new}"]}
    gb["ab_planes"], gb["ab_lanes"] = T2_AB_PLANES, lanes
    b = dict(route["builds"][old])
    b["env"] = {**b["env"], "GQP_N": str(n_new)}
    b["build_dir"] = b["build_dir"].replace(f"_n{n_old}_", f"_n{n_new}_")
    route["builds"][name] = b
    route["kernels"][name] = {**route["kernels"][old], "insts": f"{name}/insts.bin", "build": name}
    route["globals"][f"gemm_y_n{n_new}"] = n_new * gb["t"] * 4
    if not any(s["kernel"] == old for g in route["layer_types"].values()
               for s in g["program"] + g.get("ffn_program", [])):
        for k in ("builds", "kernels"):
            route[k].pop(old)
        route["globals"].pop(f"gemm_y_n{n_old}", None)
        for ctx, path in route["contexts"].items():
            if path.startswith(f"{old}/"):
                route["contexts"][ctx] = f"{name}/final.xclbin"


def _t2_gemm_weights(route: dict, plan: dict) -> None:
    """OPEN-GEMM-T2: the block route's GEMM reads the 2-bit chunks the decode pool holds, but the
    t2 pack plan keeps q4_1's 5120 B slot per chunk (each op fills the first half of its run), so
    a fused weight (qkv | z, up | gate, ...) is not one contiguous region of the pool. Every GEMM
    weight that pointed into the pool or the consts therefore becomes its own `pack` buffer of the
    same t2_perm ops (their `chunk_bytes` stride, T2_CHUNK), packed back to back -- the route copies
    each weight into a buffer of its own either way."""
    for lt, g in route["layer_types"].items():
        for key in ("weights", "ffn_weights", "shared_weights"):
            for name, w in list(g.get(key, {}).items()):
                if w.get("from") not in ("pool", "consts"):
                    continue
                ops, dst = [], 0
                for i in w["ops"]:
                    op = dict(plan[lt][w["from"]][i])
                    assert op["op"] == "t2_perm", op
                    op["dst"] = dst
                    ops.append(op)
                    dst += op["nch"] * M.T2_CHUNK
                g[key][name] = {"from": "pack", "pack": ops}


# ---- OPEN-DECODE-ONE-CONTEXT: both layer types on one image (designs/layer_x/dux.py)
def one_context(spec: ModelSpec) -> bool:
    """The decode layer loop as ONE hardware context. OPEN_LAYER_ONE_CTX=1 at export forces it
    on and =0 off. Unset, it is on for an all-t2 spec (Ternary Bonsai 2 27B, the one model it
    was measured and validated on) and off for every other dense model until each is."""
    env = os.environ.get("OPEN_LAYER_ONE_CTX")
    if env is not None:
        return env != "0"
    return bool(spec.quant_map) and all(f == "t2" for f in spec.quant_map.values())


def merged_image(spec: ModelSpec) -> bool:
    """Whether this spec's layer kernels are dux.py's merged image: it needs both layer types,
    no q8 role (the merged main core holds one GEMV entry), the split norm helper, and the two
    og projections at one shape -- dux.py's own asserts, checked here first so a spec that
    cannot merge keeps lx / ax instead of failing its build."""
    if not (one_context(spec) and spec.has_linear and spec.has_full and not spec.q8_roles):
        return False
    R = recipe(spec)
    D, A = R.linear, R.attn
    return (bool(R.ln_split) and (D.OUT_PC, D.OUT_K, D.OG_ELEMS) == (A.O_PC, A.O_K, A.OG_ELEMS)
            and D.XN_SIDE_ELEMS == R.ffn.XN_ELEMS and A.ACORES > 1 and (A.NHL == A.HPO or A.ACORES == 12))


def tail_in_layer(spec: ModelSpec) -> bool:
    """Whether the final norm and the head run as the merged image's third stream (dux.py part 2)
    instead of their own ln / lm_head_t2 images, so a decode step never leaves the layer context
    (OPEN-DECODE-ONE-CONTEXT-QWEN35). It needs the merged image, the rotated ternary head (the
    main cores' t2 GEMV streams it: the layers' own chunk size and band law) and a head that
    splits into whole bands per core. OPEN_LAYER_TAIL=0 at export keeps the ln / lm_head_t2 images
    (an explicit value is in the build key, as OPEN_LAYER_ONE_CTX's)."""
    if os.environ.get("OPEN_LAYER_TAIL") == "0":
        return False
    return (merged_image(spec) and head_t2(spec) and M.T2_CHUNK == LM_T2_CHUNK
            and (spec.vocab // LM_T2_BAND_ROWS) % LIMITS["n_cols"] == 0)


# ---- OPEN-DECODE-SPECULATIVE-VERIFY: the verify image (designs/verify/vux.py)
VERIFY_W = 4                       # positions per verify pass: the mmul's four A rows (designs/verify/gemv_t4.h)


def verify_image(spec: ModelSpec) -> bool:
    """vux.py is the 2 .. VERIFY_W-position twin of the in-layer-head image with two down pieces; OPEN_LAYER_VERIFY=0 opts out."""
    if os.environ.get("OPEN_LAYER_VERIFY") == "0" or not tail_in_layer(spec):
        return False
    R = recipe(spec)
    return R.ffn is not None and len(R.ffn.DOWN_SPLIT) == 2 and R.common.PER_CALL == 1


def verify_geometry(spec: ModelSpec) -> dict:
    L = layout(spec)
    slot = -(-L.STATE_BYTES // 4096) * 4096
    return {"width": VERIFY_W, "slot_bytes": slot, "act_bytes": max(L.A_BYTES, L.AA_BYTES)}


def probe_env() -> dict[str, str]:
    """The build key's probe variables (cache.py). An explicit OPEN_LAYER_ONE_CTX joins them: it
    changes what `builds` compiles, and nothing else in the key sees it. Unset, the flavour is a
    function of the spec, which the key already hashes."""
    e = dict(_attn_probe_env())
    for k in ("OPEN_LAYER_ONE_CTX", "OPEN_LAYER_TAIL", "OPEN_LAYER_VERIFY", "QWEN35_GGUF_BLOCK", "QWEN35_GGUF_FLASH",
              "QWEN35_GGUF_FLASH_MAX_CTX", "QWEN35_GGUF_BF16", "QWEN35_GGUF_VERIFY", "QWEN35_GGUF_AX_BLOCK4",
              "QWEN35_GGUF_VERIFY_ROWS", "QWEN35_AX_KVSLICE", "QWEN35_AX_G5", "QWEN35_AX_ACORES8",
              "QWEN35_AX_KVFUSE", "DUX_KVSLICE", "DUX_ACORES", "DUX_G5", "DUX_HI", "VUX_ACORES", "VUX_ASTACK",
              "QWEN35_T2_AB"):
        if os.environ.get(k) is not None:
            e[k] = os.environ[k]
    return e


# ---- the step program: ONE run per layer type (nothing is routed, so no part split)
def programs(spec: ModelSpec, max_ctx: int = 4096) -> dict:
    L = layout(spec)
    lm = "lm_head_t2" if head_t2(spec) else "lm_head_q8"
    out: dict = {
        "contexts": {"ln": "ln/final.xclbin", "lm": f"{lm}/final.xclbin"},
        "kernels": {"ln": {"context": "ln", "insts": "ln/insts.bin", "build": "ln"},
                    "lm": {"context": "lm", "insts": f"{lm}/insts.bin", "build": lm}},
        "layer_types": {},
        "tail": [{"op": "run", "kernel": "ln", "args": ["xres", "zero", "normw", "xresf", "hn"]},
                 {"op": "run", "kernel": "lm", "args": ["lmpool", "hn", "logits"]}],
        "globals": {"xres": spec.hidden * 4, "zero": spec.hidden * 4, "normw": spec.hidden * 2,
                    "xresf": spec.hidden * 4, "hn": spec.hidden * 2, "logits": spec.vocab * 4,
                    "lmpool": lm_head_plan(spec)["pool_bytes"],
                    "ptab": {"per_row": L.PTAB_ROW, "inv_freq": spec.rope_inv_freq()}},
    }
    # The merged image (dux.py) carries both layer types, so both run in the context named here
    # and the linear stream takes the attention layer's six buffer arguments -- one image, one
    # kernel signature; its `ptab` is never touched (OPEN-DECODE-ONE-CONTEXT).
    merged = merged_image(spec)
    lin_ctx, full_ctx = ("layer", "layer") if merged else ("lx", "ax")
    if tail_in_layer(spec):
        # The tail is the image's third stream (dux.py part 2): the final norm on the norm helper,
        # the head on the main cores, in the layer context. Its six arguments in the image's
        # order: the head pool, xres, the final norm's weight (as consts), logits (as state), a
        # scratch act (hn, and the norm helper's junk stages), ptab (untouched).
        del out["contexts"]["ln"], out["contexts"]["lm"], out["kernels"]["ln"]
        out["kernels"]["lm"] = {"context": "layer", "insts": "lm/insts.bin", "build": "lm"}
        out["tail"] = [{"op": "run", "kernel": "lm", "args": ["lmpool", "xres", "normw", "logits", "lmact", "ptab"]}]
        for g in ("zero", "xresf", "hn"):
            del out["globals"][g]
        out["globals"]["lmact"] = 64 * 1024
    f32 = spec.quant == "q4_1_f32"
    lx_set = "lx_f32" if f32 else "lx"
    ax_set = "ax_f32" if f32 else "ax"
    if spec.has_linear:
        args = ["pool", "xres", "consts", "state", "act", "ptab"] if merged else ["pool", "xres", "consts", "state", "act"]
        check_buffer_args("lx", args)
        out["contexts"][lin_ctx] = f"{lx_set}/final.xclbin"
        out["kernels"]["lx"] = {"context": lin_ctx, "insts": f"{lx_set}/insts.bin", "build": lx_set}
        out["layer_types"][LINEAR] = {
            "buffers": {"consts": L.C_BYTES, "act": L.A_BYTES,
                        "state": {"kind": "linear", "bytes": L.STATE_BYTES}},
            "program": [{"op": "run", "kernel": "lx", "args": args}],
        }
    if spec.has_full:
        args = ["pool", "xres", "consts", "state", "act", "ptab"]
        check_buffer_args("ax", args)
        out["contexts"].setdefault(full_ctx, f"{ax_set}/final.xclbin")
        out["kernels"]["ax"] = {"context": full_ctx, "insts": f"{ax_set}/insts.bin", "patch": "attnpos", "build": ax_set}
        A = recipe(spec).attn
        if merged and A.RB > 1 and not A.KVSLICE:
            # attn.h ATTN_BLOCK_WIN (dux.py): the host streams the window as whole blocks of RB
            # rows, padded past `pos`; a kernel and a driver that disagree deadlock the fifo
            out["kernels"]["ax"]["rb_win"] = A.RB
        elif A.KVSLICE:
            # per-core window fills padded to whole elements (OPEN-ATTN-KVSLICE); the new row is its own block
            out["kernels"]["ax"]["kvslice"] = A.KVSLICE
        elif A.BLOCK:
            # attn.h ATTN_BLOCK_ONLY: pad the cached window before the new row.
            out["kernels"]["ax"]["rb"] = A.RB
        out["layer_types"][FULL] = {
            "buffers": {"consts": L.CA_BYTES, "act": L.AA_BYTES,
                        "state": {"kind": "kv", "row": L.KV_ROW}},
            "program": [{"op": "run", "kernel": "ax", "args": args}],
        }
    if verify_image(spec):
        # own context on the decode image's buffers; only xres, logits and lmact need width rows
        vg = verify_geometry(spec)
        out["contexts"]["verify"] = "vlx/final.xclbin"
        out["kernels"]["lx"]["patch"] = "stateslot"
        out["kernels"]["vlx"] = {"context": "verify", "insts": "vlx/insts.bin", "build": "vlx", "patch": "stateslot"}
        out["kernels"]["vax"] = {"context": "verify", "insts": "vax/insts.bin", "build": "vax", "patch": "attnposv",
                                 "rb_win": recipe(spec).attn.RB}
        out["kernels"]["vlm"] = {"context": "verify", "insts": "vlm/insts.bin", "build": "vlm"}
        w = vg["width"]
        # narrower passes: their own streams on the same image (its cores read n from run-time words)
        for n in range(2, w):
            out["kernels"][f"vlx{n}"] = {"context": "verify", "insts": f"vlx{n}/insts.bin", "build": f"vlx{n}",
                                         "patch": "stateslot"}
            out["kernels"][f"vax{n}"] = {"context": "verify", "insts": f"vax{n}/insts.bin", "build": f"vax{n}",
                                         "patch": "attnposv", "rb_win": recipe(spec).attn.RB, "nq": n}
            out["kernels"][f"vlm{n}"] = {"context": "verify", "insts": f"vlm{n}/insts.bin", "build": f"vlm{n}"}
        out["globals"]["vxres"] = w * spec.hidden * 4
        out["globals"]["vlogits"] = w * spec.vocab * 4
        out["globals"]["vlmact"] = w * 64 * 1024
        va = ["pool", "vxres", "consts", "state", "act", "ptab"]
        out["verify"] = {**vg, "xres": "vxres", "logits": "vlogits",
                         "programs": {LINEAR: [{"op": "run", "kernel": "vlx", "args": va}],
                                      FULL: [{"op": "run", "kernel": "vax", "args": va}]},
                         "tail": [{"op": "run", "kernel": "vlm",
                                   "args": ["lmpool", "vxres", "normw", "vlogits", "vlmact", "ptab"]}],
                         "narrow": {str(n): {"programs": {LINEAR: [{"op": "run", "kernel": f"vlx{n}", "args": va}],
                                                          FULL: [{"op": "run", "kernel": f"vax{n}", "args": va}]},
                                             "tail": [{"op": "run", "kernel": f"vlm{n}",
                                                       "args": ["lmpool", "vxres", "normw", "vlogits", "vlmact", "ptab"]}]}
                                    for n in range(2, w)}}
    # PrismML GGUF: QWEN35_PRISM_BLOCK=0 leaves out the t2 block route (OPEN-GEMM-T2) and prefills on the decode image
    r = None if spec.hadamard and os.environ.get("QWEN35_PRISM_BLOCK") == "0" else gemm_route(spec)
    if r:
        for k in ("contexts", "kernels", "globals"):
            out[k].update(r[k])
        for lt, gb in r["layer_types"].items():
            out["layer_types"][lt]["gemm_block"] = gb
        if block_loop_validated(spec):
            out["block_loop_preferred"] = True
    sec = GGUF.section(spec, max_ctx, programs, twins_built=not gguf_block_view(spec))
    if sec:
        # The GGUF-direct twin: the same layer designs against the f32-scale pool
        # layout (the q4_1 codes with f32 block scales). The engine swaps this whole
        # section in when the model ships a model.gguf, and the f32-scale kernel sets
        # are the *_f32 builds the export makes.
        out["gguf"] = sec
    return out


# ---- the GGUF view (OPEN-FAMILY-SALUKI): the manifest itself, every pack op read from a llama.cpp
# `qwen35` GGUF by the runtime's q35_* ops (upstream-patches/saluki-runtime.patch over
# qwen35moe-gguf-runtime.patch). An all-q8 spec's projections stream as q35_q8 (q8_perm's
# half-tiles; an i-quant block keeps its integer codes, rounding only its scale to bf16) and its
# block-route weights are q35_mat's exact q4_1 split of the same q8 values. The opt-in q4_1
# view reads the GGUF into the base program's pools so prefill can reuse the decode weights.
GGUF_DENSE_MAT = {"mlp.up_proj.weight": "ffn_up.weight", "mlp.gate_proj.weight": "ffn_gate.weight",
                  "mlp.down_proj.weight": "ffn_down.weight"}


def _gguf_proj(spec: ModelSpec, op: dict) -> dict:
    """A std_perm / q8_perm projection (or a route weight's std_perm split half) -> q35_mat / q35_q8."""
    if op["op"] == "q35_t2ab":
        return op
    stem = op["tensor"].replace("model.layers.{l}.", "")
    name = GGUF_DENSE_MAT.get(stem) or M.GGUF_MAT.get(stem)
    if not name:
        raise OpRangeError(f"gguf view: no GGUF form for the projection {op['tensor']}")
    hd, kd, vd, kh = spec.head_dim, spec.lin_key_dim, spec.lin_value_dim, spec.lin_key_heads
    kinds = {"std_perm": "q35_mat", "q8_perm": "q35_q8", "bf16_gemm": "q35_bf16", "t2_perm": "q35_t2"}
    g = {"op": kinds[op["op"]], "tensor": M._G + name, "dst": op["dst"],
         "nch": op["nch"], "in_dim": op["in_dim"]}
    if op["op"] == "t2_perm":
        g["chunk_bytes"] = op["chunk_bytes"]
    if op.get("split"):
        g["split"] = op["split"]
    if op.get("via"):
        g["via"] = op["via"]
    if stem == "self_attn.q_proj.weight":
        # [q_h | gate_h] per head in the GGUF; the container's chunk0 picked the half
        g.update(period=2 * hd, take=hd, offset=hd if op.get("chunk0", 0) else 0)
    elif stem == "linear_attn.qkv_proj.weight":
        g.update(M.gguf_vtile(spec, 2 * kh * kd, vd))
    elif stem == "self_attn.gate_proj.weight":
        g.update(M.gguf_vtile(spec, 0, vd))
    elif stem == "linear_attn.ssm_out_proj.weight" and not spec.hadamard:
        # PrismML's rotated GGUF keeps ssm_out's columns grouped (prism.hadamard.gdn_v_grouped)
        g.update(M.gguf_vtile(spec, 0, vd, axis=1))
    return g


def _gguf_op(spec: ModelSpec, op: dict) -> dict:
    """One container pack op of this family's plan -> the q35_* op that writes it from the GGUF."""
    o, t = op["op"], op.get("tensor", "")
    stem = t.replace("model.layers.{l}.", "")
    if o == "t2_perm" and t == "lm_head.weight":
        return {"op": "q35_t2", "tensor": M.GGUF_GLOBALS[t], "dst": op["dst"], "nch": op["nch"],
                "in_dim": op["in_dim"], "chunk_bytes": op["chunk_bytes"]}
    if o in ("std_perm", "q8_perm", "t2_perm"):
        return _gguf_proj(spec, op)
    if o == "lmhead_q8":
        return {"op": "q35_lmhead", "tensor": M.GGUF_GLOBALS[t], "dst": op["dst"], "in_dim": op["in_dim"]}
    if o == "put":
        if stem in M.GGUF_PUT:
            return {"op": "put", "tensor": M._G + M.GGUF_PUT[stem], "dst": op["dst"], "cap": op["cap"]}
        if stem in ("linear_attn.ssm_a", "linear_attn.ssm_dt.bias"):
            return {"op": "q35_vec", "tensor": M._G + ("ssm_a" if stem.endswith("ssm_a") else "ssm_dt.bias"),
                    "dst": op["dst"], "cap": op["cap"], "elem": 4, **M.gguf_vtile(spec, 0, 1)}
    if o == "transpose" and stem in ("linear_attn.ssm_alpha_proj.bf16.weight", "linear_attn.ssm_beta_proj.bf16.weight"):
        g = {"op": "q35_t", "tensor": M._G + ("ssm_alpha.weight" if "alpha" in stem else "ssm_beta.weight"),
             "dst": op["dst"], "rows": op["rows"], "cols": op["cols"], **M.gguf_vtile(spec, 0, 1)}
        if op.get("dst_rows"):
            g["dst_rows"] = op["dst_rows"]
        return g
    if o == "conv_transpose":
        return {"op": "q35_conv", "tensor": M._G + "ssm_conv1d.weight", "dst": op["dst"], "taps": op["taps"],
                "groups": op["groups"], "width": op["width"],
                **M.gguf_vtile(spec, 2 * spec.lin_key_heads * spec.lin_key_dim, spec.lin_value_dim)}
    raise OpRangeError(f"gguf view: no GGUF form for pack op {o} ({t})")


def gguf_block_view(spec: ModelSpec) -> bool:
    return (os.environ.get("QWEN35_GGUF_BLOCK") == "1" and not spec.hadamard
            and spec.quant == "q4_1" and not spec.q8_roles)


def gguf_flash_view(spec: ModelSpec) -> bool:
    # PrismML t2: q, k and v leave the GEMM un-rotated, so attn_fa256 reads the cache as for any Qwen3.5
    prism = spec.hadamard and M.is_t2(spec) and os.environ.get("QWEN35_PRISM_BLOCK") != "0"
    return (os.environ.get("QWEN35_GGUF_FLASH") == "1" and (prism or not spec.hadamard) and spec.num_kv_heads in (2, 4)
            and (prism or gguf_block_view(spec) or Q8_ROLES <= spec.q8_roles))


def gguf_bf16_view(spec: ModelSpec) -> bool:
    return (os.environ.get("QWEN35_GGUF_BF16") == "1" and not spec.hadamard
            and (gguf_block_view(spec) or Q8_ROLES <= spec.q8_roles))


def gguf_verify_row_set() -> list[int]:
    """Widths of the GGUF verify passes, ascending: QWEN35_GGUF_VERIFY_ROWS is one of 2 (default), 3 or 4, or a
    comma list ("2,4") for one set holding a pass of each width, so a short draft pays for a narrow pass."""
    raw = os.environ.get("QWEN35_GGUF_VERIFY_ROWS", "2")
    try:
        rows = sorted({int(r) for r in raw.split(",")})
    except ValueError:
        rows = []
    if not rows or any(r not in (2, 3, 4) for r in rows):
        raise OpRangeError(f"QWEN35_GGUF_VERIFY_ROWS={raw}: 2, 3 or 4, or a comma list of them")
    return rows


def gguf_verify_rows() -> int:
    """Token rows of the widest GGUF verify pass, the one the manifest's `verify` names."""
    return gguf_verify_row_set()[-1]


def gguf_verify_head_rows(spec: ModelSpec, rows: int | None = None) -> int:
    """Rows a head dispatch takes: 4 for a 4-row pass whose 4-token table fits a head core (hidden <= 2560; the 9B's
    4096 would need 68.6 KB), else 2, run once a row pair."""
    rows = gguf_verify_rows() if rows is None else rows
    return 4 if rows == 4 and spec.hidden <= 2560 else 2


def _verify_names(spec: ModelSpec, rows: int) -> dict[str, str]:
    """Kernel names of the `rows`-wide pass: the widest is dv_*, a narrower one dv{rows}_*; a head of the same
    width as the widest pass's is shared."""
    top = gguf_verify_rows()
    pre = "dv" if rows == top else f"dv{rows}"
    head = "dv_lm" if gguf_verify_head_rows(spec, rows) == gguf_verify_head_rows(spec, top) else f"{pre}_lm"
    return {"lx": f"{pre}_lx", "ax": f"{pre}_ax", "lm": head}


def gguf_verify_builds(spec: ModelSpec) -> dict:
    if (os.environ.get("QWEN35_GGUF_VERIFY") != "1" or spec.hadamard
            or not (spec.has_linear and spec.has_full)):
        return {}
    all_q8 = spec.hidden == 2048 and spec.intermediate == 6144 and Q8_ROLES <= spec.q8_roles
    compact_q4 = ((spec.hidden, spec.intermediate) in ((2560, 9216), (4096, 12288))
                  and gguf_block_view(spec))
    if not (all_q8 or compact_q4):
        return {}
    r = recipe(spec)
    if (r.ln_split or r.ffn.DOWN_SPLIT or r.linear.CONV_F32 or r.linear.GLUE_HALF_OUTER
            or r.attn.XN_F32 or r.attn.KV_PAIR
            or (r.attn.RB != 1 and not (r.attn.BLOCK and r.attn.RB == 4))
            or (compact_q4 and r.common.PER_CALL != 1)):
        raise OpRangeError("QWEN35_GGUF_VERIFY needs the ordinary BF16 norm, convolution, and KV paths")
    row_set = gguf_verify_row_set()
    if row_set != [2] and not compact_q4:
        raise OpRangeError("a verify pass past two rows is built for the compact Q4 4B / 9B shapes")
    builds = {}
    for rows in row_set:
        suffix = f"{spec.hidden}_{spec.spec_hash()[7:19]}" + ("" if rows == 2 else f"_r{rows}")
        rows_env = {} if rows == 2 else {"VERIFY_ROWS": str(rows)}
        n = _verify_names(spec, rows)
        head_rows = gguf_verify_head_rows(spec, rows)
        builds[n["lx"]] = {"design": "layer_x/vlx.py", "build_dir": f"layer_x/build_dense_vlx_{suffix}",
                           "env": {"VLX_PART": "0", **rows_env}}
        builds[n["ax"]] = {"design": "layer_x/vax.py", "build_dir": f"layer_x/build_dense_vax_{suffix}",
                           "env": {"VAX_PART": "0", **rows_env}}
        builds.setdefault(n["lm"], {"design": "lm_head_q8/lm_head_q8.py",
                                    "build_dir": f"lm_head_q8/build_dense_verify_{suffix}",
                                    "env": {"LMHEAD_N": str(spec.vocab), "LMHEAD_K": str(spec.hidden),
                                            "LMHEAD_CORES": str(LIMITS["n_cols"]), "LMHEAD_ROWS": str(head_rows)}})
    return builds


def gguf_verify_program(spec: ModelSpec, view: dict) -> None:
    """The widest pass is each layer type's `verify` and the manifest's `verify_tail`; a narrower one goes in
    `verify_narrow` (per layer type) and `verify_narrow_tails[rows]`, over the same globals and state slots."""
    builds = gguf_verify_builds(spec)
    if not builds:
        return
    row_set = gguf_verify_row_set()
    top = row_set[-1]
    L = layout(spec)
    attention = recipe(spec).attn
    for name in builds:
        view["contexts"][name] = f"{name}/final.xclbin"
        view["kernels"][name] = {"context": name, "insts": f"{name}/insts.bin", "build": name}
    view["globals"].update(vxres=top * spec.hidden * 4, vhn=top * spec.hidden * 2,
                           vlogits=top * spec.vocab * 4)
    for rows in row_set:
        n = _verify_names(spec, rows)
        view["kernels"][n["ax"]]["patch"] = "attnpos"
        if attention.BLOCK:
            view["kernels"][n["ax"]]["rb"] = attention.RB
        for kind, name, act in ((LINEAR, n["lx"], L.A_BYTES), (FULL, n["ax"], L.AA_BYTES)):
            args = ["pool", "vxres", "consts", "state", "vact"]
            if kind == FULL:
                args.append("ptab")
            v = {"rows": rows, "act": rows * act, "state_slots": rows + 1 if kind == LINEAR else 0,
                 "program": [{"op": "run", "kernel": name, "args": args}]}
            if rows == top:
                view["layer_types"][kind]["verify"] = v
            else:
                view["layer_types"][kind].setdefault("verify_narrow", []).append(v)
        hr = gguf_verify_head_rows(spec, rows)
        # a row's slice of a global is its share of the widest pass's buffer: name@r:n is n rows from row r
        rng = (lambda p, k: f"@{p}:{k}") if rows != top or hr != rows else (lambda p, k: "")
        tail = [{"op": "run", "kernel": "ln", "args": [f"vxres@{r}", "zero", "normw", "xresf", f"vhn@{r}"]}
                for r in range(rows)]
        if hr == rows:
            tail.append({"op": "run", "kernel": n["lm"], "args": ["lmpool", f"vhn{rng(0, rows)}", f"vlogits{rng(0, rows)}"]})
        else:
            # the two-row head once a pair; an odd last row shares a pass with the row before it
            tail += [{"op": "run", "kernel": n["lm"], "args": ["lmpool", f"vhn@{min(p, rows - 2)}:2", f"vlogits@{min(p, rows - 2)}:2"]}
                     for p in range(0, rows, 2)]
        if rows == top:
            view["verify_tail"] = tail
        else:
            view.setdefault("verify_narrow_tails", {})[str(rows)] = tail


def gguf_view(spec: ModelSpec, base: dict) -> dict | None:
    """The manifest's `gguf` section: the manifest itself (kernels, programs, block
    route, layouts) with every pack op -- the layers' pool and consts, the head, and the route's own
    `pack` weights -- translated by `_gguf_op`, in the same order at the same offsets."""
    if not (spec.hadamard or gguf_block_view(spec) or Q8_ROLES <= spec.q8_roles):
        return None
    import copy
    g = copy.deepcopy({k: v for k, v in base.items() if k != "gguf"})
    if spec.hadamard and os.environ.get("QWEN35_PRISM_BLOCK") == "0":
        for lt in g["layer_types"].values():
            lt.pop("gemm_block", None)
    flash, bf16 = gguf_flash_view(spec), gguf_bf16_view(spec)
    if flash or bf16:
        route = gemm_route(spec, flash=flash, bf16=bf16)
        if route:
            for section in ("contexts", "kernels", "globals"):
                g[section].update(route[section])
            for name, gb in route["layer_types"].items():
                g["layer_types"][name]["gemm_block"] = gb
    gguf_verify_program(spec, g)
    for lt in g["layer_types"].values():
        for key in ("pool", "consts"):
            lt["pack"][key] = [_gguf_op(spec, op) for op in lt["pack"][key]]
        gb = lt.get("gemm_block")
        for key in ("weights", "shared_weights", "ffn_weights"):
            for w in ((gb or {}).get(key) or {}).values():
                if w.get("from") == "pack":
                    w["pack"] = [_gguf_proj(spec, op) for op in w["pack"]]
    pk = g["pack"]
    pk["lm_head"]["ops"] = [_gguf_op(spec, op) for op in pk["lm_head"]["ops"]]
    pk["embed"]["tensor"] = M.GGUF_GLOBALS[pk["embed"]["tensor"]]
    pk["norm"]["tensor"] = M.GGUF_GLOBALS[pk["norm"]["tensor"]]
    return g


# GGUF types the q4_1 law holds as they stand (codes kept; q35_put): anything else in a projection
# (the i-quants, Q2_K, Q5_x, Q6_K, Q8_0) makes the GGUF view stream every role at q8, where an
# i-quant block keeps its integer codes (OPEN-FAMILY-SALUKI)
Q4_EXACT_GGUF = frozenset({"Q4_0", "Q4_1", "Q4_K"})
GGUF_PROJ_SUFFIXES = ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight",
                      "attn_v.weight", "attn_output.weight", "ffn_up.weight", "ffn_gate.weight", "ffn_down.weight")


def quant_for_gguf(spec: ModelSpec, path) -> dict | None:
    """recipes/load.py's hook for a GGUF-only model directory: every role at q8 when some projection
    is a type the q4_1 law cannot hold, else None (the spec's default and its f32-scale twin)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gguf_pool import read_gguf
    _, tensors, _ = read_gguf(str(path))
    types = set()
    for name, tensor in tensors.items():
        scope, _, layer_and_name = name.partition(".")
        layer, _, stem = layer_and_name.partition(".")
        if scope == "blk" and layer.isdecimal() and int(layer) < spec.num_layers and stem in GGUF_PROJ_SUFFIXES:
            types.add(tensor["type"])
    if types == {"PQ2_0"}:
        return None                          # PrismML ternary: q4_1 here, then t2 (spec_from_model_dir)
    if types and not types <= Q4_EXACT_GGUF:
        return {r: "q8" for r in sorted(Q8_ROLES)}
    return None


def finalize_gguf_manifest(spec: ModelSpec, manifest: dict) -> None:
    """recipes/manifest.py's family hook: add the GGUF view (`gguf_view`) where no twin is shipped."""
    if "gguf" in manifest:
        return
    view = gguf_view(spec, manifest)
    if view is not None:
        from .manifest import GEMM_POOL_MANIFEST_VERSION, has_gemm_pool_op
        if has_gemm_pool_op(view["layer_types"], ("q35_bf16",)):
            view["manifest_version"] = max(view["manifest_version"], GEMM_POOL_MANIFEST_VERSION)
        manifest["gguf"] = view


def hf_config_check(spec: ModelSpec) -> dict:
    return {"hidden_size": spec.hidden, "num_hidden_layers": spec.num_layers, "vocab_size": spec.vocab,
            "intermediate_size": spec.intermediate, "head_dim": spec.head_dim,
            "num_attention_heads": spec.num_heads, "num_key_value_heads": spec.num_kv_heads,
            "linear_num_value_heads": spec.lin_value_heads, "layer_types": list(spec.layer_types)}


def manifest_layout(spec: ModelSpec, max_ctx: int) -> dict:
    """The manifest's `layout` block. No `moe`, no `rout_idx_off`: the engine's
    `has_moe` goes false and nothing asks for the router record."""
    L = layout(spec, max_ctx)
    return {
        **({"attn_kv_dtype": "bfloat16_pair", "attn_output_dtype": "float32"} if M.paired_attention(spec) else {}),
        **({"attn_entry_dtype": "float32"} if M.attention_entry_fp32(spec) else {}),
        **({"linear_entry_dtype": "float32", "linear_conv_dtype": "float32"} if M.linear_fp32(spec) else {}),
        **({"linear_recurrence": "factored_compensated"} if M.factored_recurrence(spec) else {}),
        **({"q4_activation_sum": "quantized_fp32"} if M.consistent_q4_sum(spec) else {}),
        **({"ffn_norm_dtype": "float32"} if ffn_geometry(spec).XM_F32 else {}),
        "hidden": spec.hidden, "vocab": spec.vocab, "real_vocab": spec.real_vocab,
        "chunk_bytes": M.pool_chunk(spec), "pool_bytes": L.POOL_BYTES,
        "lmhead_pool_bytes": lm_head_plan(spec)["pool_bytes"],
        "lmhead_chunk_bytes": LM_T2_CHUNK if head_t2(spec) else Q8_CHUNK,
        "kv_row": L.KV_ROW, "ptab_row": L.PTAB_ROW, "rotary_dim": spec.rotary_dim,
        "rope_theta": spec.rope_theta, "rope_inv_freq": spec.rope_inv_freq(),
    }


def builds(spec: ModelSpec) -> dict[str, dict]:
    """name -> {design, build_dir, env}. One build per layer type (one instruction stream
    each), plus the norm at this width and the q8 head at this K."""
    n = LIMITS["n_cols"]
    b: dict[str, dict] = {}
    qh = spec.quant_hash()
    sfx = f"_q{qh}" if qh else ""          # a q8 variant is a different kernel set (OPEN-QUANT-Q8)
    if merged_image(spec):
        # Same set names (lx, ax), so the manifest's kernel names and an export's --only list
        # do not move: one design, two parts, one image (OPEN-DECODE-ONE-CONTEXT).
        for name, part in (("lx", 0), ("ax", 1)) + ((("lm", 2),) if tail_in_layer(spec) else ()):
            b[name] = {"design": "layer_x/dux.py",
                       "build_dir": f"layer_x/build_{spec.family}_dux{part}_h{spec.hidden}{sfx}",
                       "env": {"DUX_PART": str(part)}}
        if verify_image(spec):
            for name, part in (("vlx", 0), ("vax", 1), ("vlm", 2)):
                b[name] = {"design": "verify/vux.py",
                           "build_dir": f"verify/build_{spec.family}_vux{part}_h{spec.hidden}{sfx}",
                           "env": {"VUX_PART": str(part)}}
                for n in range(2, VERIFY_W):
                    b[f"{name}{n}"] = {"design": "verify/vux.py",
                                       "build_dir": f"verify/build_{spec.family}_vux{part}n{n}_h{spec.hidden}{sfx}",
                                       "env": {"VUX_PART": str(part), "VUX_N": str(n)}}
        if tail_in_layer(spec):
            return {**b, **(gemm_route(spec, flash=gguf_flash_view(spec), bf16=gguf_bf16_view(spec)) or {}).get("builds", {})}
    else:
        if spec.has_linear:
            b["lx"] = {"design": "layer_x/lx.py",
                       "build_dir": f"layer_x/build_{spec.family}_lx_h{spec.hidden}{sfx}",
                       "env": {"LX_PART": "0"}}
        if spec.has_full:
            b["ax"] = {"design": "layer_x/ax.py",
                       "build_dir": f"layer_x/build_{spec.family}_ax_h{spec.hidden}{sfx}",
                       "env": {"AX_PART": "0"}}
    b["ln"] = {"design": "ln/ln.py", "build_dir": f"ln/build_{spec.hidden}_{spec.norm_eps:g}",
               "env": {"LN_N": str(spec.hidden), "LN_EPS": f"{spec.norm_eps:g}"}}
    if head_t2(spec):
        b["lm_head_t2"] = {"design": "lm_head_t2/lm_head_t2.py",
                           "build_dir": f"lm_head_t2/build_{spec.vocab}_k{spec.hidden}",
                           "env": {"LMHEAD_N": str(spec.vocab), "LMHEAD_K": str(spec.hidden),
                                   "LMHEAD_CORES": str(n)}}
    else:
        b["lm_head_q8"] = {"design": "lm_head_q8/lm_head_q8.py",
                           "build_dir": f"lm_head_q8/build_{spec.vocab}_k{spec.hidden}",
                           "env": {"LMHEAD_N": str(spec.vocab), "LMHEAD_K": str(spec.hidden),
                                   "LMHEAD_CORES": str(n)}}
    if spec.quant == "q4_1" and not gguf_block_view(spec):
        # The GGUF-direct twins: the same layer designs against the f32-scale pool
        # layout (the q4_1 codes with f32 block scales). The env says which variant
        # to build (designs/layer_x/layout.py reads it); the q4_1 builds above are
        # untouched, so a shipped model keeps the kernels it has.
        b.update(GGUF.twin_builds(b, skip=("ln", "lm_head_q8", "lm_head_t2")))
    r = gemm_route(spec)
    if r:
        b.update(r["builds"])
    flash, bf16 = gguf_flash_view(spec), gguf_bf16_view(spec)
    if flash or bf16:
        r = gemm_route(spec, flash=flash, bf16=bf16)
        if r:
            b.update(r["builds"])
    b.update(gguf_verify_builds(spec))
    return b


GEN_KERNELS = "designs/layer_x/gen_kernels.py"
KERNEL_SOURCES = [
    "designs/layer_x/*.py", "designs/layer_x/*.h", "designs/verify/*.py", "designs/verify/*.h",
    "designs/gemv_q4/gemv_q4.h", "designs/gemv_q4/gemv_tab.h", "designs/gemv_q4/gemv_q4.py",
    "designs/attn/*.cc", "designs/attn/*.h",
    "designs/dn_glue/*.cc", "designs/dn_glue/*.h", "designs/dn_post/*.cc",
    "designs/ln/ln.h", "designs/ln/*.cc", "designs/ln/ln.py", "designs/lin_layer/ln_nr.cc",
    "designs/lm_head_q8/*.py", "designs/lm_head_q8/*.cc", "designs/lm_head_q8/*.h",
    "designs/gemm_q4_prefill/*.py", "designs/gemm_q4_prefill/*.cc", "designs/gemm_q4_prefill/*.h",
    "designs/attn_block/attn_gemm.py", "../npu_offload/gemm_rtp/gemm_pretiled.py", "../npu_offload/gemm_rtp/npue.py",
    "designs/attn_fa256/attn_fa256.py", "designs/attn_fa256/attn_fa256.cc",
    "include/vecmath.h", "include/scalar_fp.h", "ironutil.py", "build_design.py",
]
KERNEL_SOURCES_Q8 = ["designs/gemv_q4/gemv_q8.h"]
# a rotated ternary head (head_t2) compiles these; listed only for such a spec (recipes/cache.py),
# so no other kernel set's build key moves
KERNEL_SOURCES_T2_HEAD = ["designs/lm_head_t2/*.py", "designs/lm_head_t2/*.cc",
                          "designs/gemv_q4/gemv_t2.h", "designs/gemv_q4/wht.h",
                          "designs/gemv_q4/wht_int.h"]     # the t2 layers' preps (same specs only)
# every projection this family runs goes through `gemv_q4_gy` or `gemv_q4_gms`, both of
# which have q8 twins, so every role it has can be streamed at q8 (OPEN-QUANT-Q8)
Q8_ROLES = frozenset({"attn", "linear", "linear_out", "ffn"})
