"""Whisper Turbo FC1 with an FP32 bias tile and BF16 GELU output."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "npu_offload/gemm_rtp"))
from gemm_pretiled import pretiled_array

epilogue = "whisper_fc1_bias_gelu" + ("_poly" if os.environ.get("WG_FC1_POLY") == "1" else "")
DESIGN = pretiled_array
SPECIALIZE = dict(M=1536, K=1344, N=5120, m=96, k=64, n=32, n_aie_cols=8,
                  dtype_in_str="bf16", dtype_out_str="f32", rtp=True, tg_depth=2,
                  c_bf16=True, epilogue=epilogue, replay_b_panels=True,
                  emulate_bf16_mmul_with_bfp16=True,
                  tile_ffn_activations=os.environ.get("WG_TILE_FFN_ACTIVATIONS") == "1",
                  compact_fc1_input=os.environ.get("WG_COMPACT_FC1_INPUT") == "1",
                  fc1_native_operands=os.environ.get("WG_FC1_NATIVE_OPERANDS") == "1",
                  fc1_pack_output=os.environ.get("WG_FC1_PACK_OUTPUT") == "1")
