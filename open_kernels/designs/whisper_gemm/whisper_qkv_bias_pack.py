"""Whisper Turbo QKV projection with fused bias and head-major BF16 output."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "npu_offload/gemm_rtp"))
from gemm_pretiled import pretiled_array

DESIGN = pretiled_array
native = os.environ.get("WG_QKV_NATIVE_WEIGHTS") == "1"
SPECIALIZE = dict(M=1536, K=1344, N=3840, m=96, k=64, n=32, n_aie_cols=8,
                  dtype_in_str="bf16", dtype_out_str="f32", rtp=True, tg_depth=2,
                  c_bf16=True, epilogue="whisper_qkv_bias_pack", emulate_bf16_mmul_with_bfp16=True,
                  qkv_native_weights=native, replay_b_panels=native,
                  qkv_packed_qk=os.environ.get("WG_QK_ATTENTION_PACKED") == "1")
