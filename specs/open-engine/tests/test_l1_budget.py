# Traces: OPEN-OP-RANGE
"""The main-core L1 budget charges the dense design's real x-fifo depth.

`core_l1` used to hard-code `2 * ELEM` for the x fifo, but the dense design
(`designs/dense/dx.py`) acquires the whole xn at once, so its `of_x` depth is
`max(2, XN_ELEMS, OG_ELEMS, XM_ELEMS)`. For hidden > 4096 that is 3+ elements,
and the formula under-counted the fifo by one 4 KB element per extra -- exactly
the size of `L1_BUDGET`'s safety margin under the real 64 KB. The dense recipe
now passes its real depth; the layer_x designs keep the default 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "open_kernels"))

from recipes import dense, qwen36moe as M
from recipes.spec import ModelSpec


def _dense(hidden: int, qw: int, intermediate: int = 13824) -> ModelSpec:
    return ModelSpec(
        family="qwen3", hidden=hidden, num_layers=1, layer_types=("dense",),
        vocab=151936, real_vocab=151669, num_heads=qw // 128, num_kv_heads=4,
        head_dim=128, rotary_dim=128, rope_theta=5e6, qk_norm=True, attn_gate=False,
        intermediate=intermediate)


def test_x_fifo_depth_matches_the_dense_design():
    # XN_ELEMS = roundup(hid*2, ELEM)//ELEM = ceil(hid/2048)
    assert dense._x_fifo_depth(_dense(4096, 4096)) == 2
    assert dense._x_fifo_depth(_dense(5120, 5120)) == 3      # Qwen3-14B
    assert dense._x_fifo_depth(_dense(8192, 8192)) == 4      # 4 x 4 KB = 16 KB


def test_core_l1_charges_the_real_x_fifo():
    tab = M.tab_bytes(5120)
    # The old formula under-counted the dense x fifo by exactly one 4 KB element
    # for hidden 5120 -- the size of L1_BUDGET's margin under the 64 KB tile.
    assert M.core_l1(tab, 2 * M.BAND_ROWS, 0, 1) + M.ELEM == \
        M.core_l1(tab, 2 * M.BAND_ROWS, 0, 1, x_elems=3)


def test_core_l1_default_is_unchanged_for_the_layer_x_designs():
    # The MoE / Qwen35 designs stream x and keep the fifo at 2; the default must
    # stay 2 so their per_call / down_split decisions do not move.
    tab = M.tab_bytes(4096)
    assert M.core_l1(tab, M.FFN_MS_FLOATS, M.DN_SCRATCH_FLOATS, 1) == \
        M.core_l1(tab, M.FFN_MS_FLOATS, M.DN_SCRATCH_FLOATS, 1, x_elems=2)


def test_dense_per_call_still_resolves():
    # A wide dense model must still choose a per_call (now against the real fifo),
    # not trip the "does not leave room" refusal.
    assert dense.per_call(_dense(5120, 5120)) in (1, 2)
    assert dense.per_call(_dense(4096, 4096)) in (1, 2)
