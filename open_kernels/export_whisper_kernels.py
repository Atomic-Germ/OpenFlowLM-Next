r"""Build the open Whisper engine's kernel set (issue #72): ONE xclbin carrying an
instruction stream per encoder GEMM shape, plus fa/ (the bidirectional FlashAttention
kernel, NpuEmbeddings task 0181), plus the files the engine reads beside them.

    . C:\dev\mlir-aie\iron_env.ps1          # or: source ~/ironenv142/bin/activate
    python open_kernels/export_whisper_kernels.py [--out DIR] [--build-dir DIR] [--only qkv,o] [--force] [--no-fa]

By default the set is written to src/xclbins/Whisper-V3-Turbo-NPU2/open_kernels/ -- the
same place the other open engines' exporters write theirs, which the build tree's
xclbins junction and the install step already cover, so the engine finds it with no
configuration (src/common/whisper/whisper_engine_select.cpp, find_open_kernels).

Each GEMM stream is designs/whisper_gemm/whisper_gemm.py specialised to one (M, K, N) and
built by build_design.py in its own directory. The set is only valid if every stream's
final.xclbin is the SAME static configuration -- the instruction streams are swapped over
one hardware context, so a stream whose core program or DMA topology differed would run
against the wrong one. That is checked, not assumed: fc1 and xkv drain C one row block at
a time (tb_n_rows = 1) and conv2 has K = 3840, so they are exactly the streams that could
diverge. The comparison is npu_offload/gemm_rtp's xclbin_identical_mod_uuid, the one the
embedding exporter already uses.

fa/ can run in a SEPARATE hardware context (its own xclbin, its own fixed shape -- H=20, dk=dv=64,
lq=lk=1536, valid_len=1500 -- src/open_whisper/fa_attention.hpp's contract), built from
designs/whisper_fa/attn_fa.py the same way, by the same build_design.py, with the same
pinned toolchain -- so the whole kernel set, GEMM and attention alike, now comes from our
own IRON source and never needs a kernel built elsewhere (e.g. AMD's MLIR-AIR toolchain)
copied in. `--no-fa` skips it (the engine then falls back to host attention, OW_ATTN=auto).
It is built into a temporary staging directory and only renamed to <out>/fa/ once every
file in it exists and is verified -- a failed or partial fa build must never leave a
directory at <out>/fa/ that OW_ATTN=auto could pick up and dispatch against.

--one-context links all seven GEMM streams and FlashAttention into whisper.elf.
The native worker selects it with OW_ONE_CONTEXT=1.
--encoder-shared-ffn adds one resident dispatch for both native feed-forward projections.
--encoder-shared-ffn-paired-k keeps accumulators across two K blocks and overlaps DMA with four operand slots.
--encoder-device-attention keeps QKV packing and the attention output on the device.
--encoder-npu-stem keeps convolution bias, GELU, layout and position additions on the device.
--encoder-npu-cross-cache packs the resident decoder's cross-attention cache on the device.
--npu-head builds the tied-head kernel selected by OW_DEC_HEAD=npu.
--npu-ffn builds the decoder feed-forward kernel selected by OW_DEC_FFN=npu.
--npu-projections builds the shared decoder context selected by OW_DEC_PROJECTIONS=npu.
--npu-decoder-attention builds experimental attention selected by OW_DEC_CROSS_ATTN=npu
and OW_DEC_SELF_ATTN=npu.

Output (DIR):
    final.xclbin, insts.bin (= the first GEMM stream), insts_<stream>.bin
    design.json          what open_npue's npu::Design parses (buffers sized for the
                         largest stream), plus the per-stream table
    toolchain.json       which mlir-aie / Peano / git HEAD built it (T39)
    whisper_kernels.json the marker the engine's kernel lookup accepts, with the model
                         geometry it was built for (hf_config_check)
    build/<stream>/      each GEMM stream's own build, kept for the identity evidence
    fa/air.xclbin, fa/air.insts.bin, fa/fa.json   the FlashAttention kernel (see above)
    whisper.elf          optional shared GEMM and FlashAttention hardware context
    head/                optional tied-head xclbin and instruction stream
    ffn/                 optional decoder feed-forward xclbin and instruction stream
    decoder/             optional shared xclbin and streams for all decoder projections
    decoder_attention/   optional shared self- and cross-attention xclbin and instruction streams
    build/fa/            its own build, kept for the identity evidence
    (--build-dir DIR puts both builds in DIR instead, so a shipped set carries no build cache)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEMM_RTP = HERE.parent / "npu_offload" / "gemm_rtp"
sys.path.insert(0, str(GEMM_RTP))
sys.path.insert(0, str(HERE / "designs" / "whisper_gemm"))
sys.path.insert(0, str(HERE / "designs" / "whisper_fa"))

from npue import gemm_b_layout, layout_hash  # noqa: E402
from toolchain_provenance import write_toolchain_json  # noqa: E402

DESIGN = HERE / "designs" / "whisper_gemm" / "whisper_gemm.py"
# OW_TEST_FA_DESIGN_OVERRIDE: test-only escape hatch (PR #111 review, finding D
# verification) to point the fa/ build at a broken design source, so a failed/
# interrupted fa/ build can be simulated and shown NOT to leave a stale-but-accepted
# kernel set. Never set this in production; it is not documented in --help.
FA_DESIGN = Path(os.environ.get("OW_TEST_FA_DESIGN_OVERRIDE") or str(HERE / "designs" / "whisper_fa" / "attn_fa.py"))
FA_SOURCES = ["attn_fa.py", "attn_npu2.cc", "attn_cascade_wrap.cc", "packed_qk.hpp",
              "rescale_bf16.hpp", "zero.cc"]
STREAM_SOURCES = [DESIGN, GEMM_RTP / "gemm_pretiled.py", GEMM_RTP / "npue.py", HERE / "build_design.py"]
FORMAT = "oflm-open-whisper-kernels-v1"
# The directory name src/model_list.json gives whisper-v3:turbo; the engine looks for
# <xclbins root>/xclbins/<this>/open_kernels (Whisper_Config::model_name).
MODEL_NAME = "Whisper-V3-Turbo-NPU2"

# whisper_gemm.py is the single source of the shapes and knobs; read them from it rather
# than restating them (a second copy is a chance to drift).
import whisper_gemm as wg  # noqa: E402

# FA_SHAPE is NOT read from attn_fa.py's own SPECIALIZE dict: that dict is perturbable by
# FA_* environment variables (a debugging/smoke-shape convenience -- attn_fa.py's own
# README), so importing it here would let a developer's ambient shell silently change what
# this exporter believes it shipped. This exporter owns the production shape it ships,
# the same way build_stream() below owns each GEMM stream's (M, K, N) rather than reading
# WG_M/K/N from the environment -- and sets exactly these values in the subprocess env,
# never inheriting FA_* from whatever the caller's shell happens to have (mirrors
# WG_BFP16's own comment in build_stream: "SET here, never inherited"). Matches
# attn_fa.py's own SPECIALIZE defaults and src/open_whisper/fa_attention.hpp's fixed-shape
# contract; a change to either must be made in both, the same duplication
# whisper_kernels.json's HF_CONFIG_CHECK below already accepts against config.json.
FA_SHAPE = {
    "lq": 1536, "lk": 1536, "lqp": 256, "lkp": 64, "dk": 64, "dv": 64,
    "num_heads": 20, "num_heads_per_unroll": 2, "num_cascade_stages": 4,
    "valid_len": 1500,
}

HF_CONFIG_CHECK = {"model_type": "whisper", "d_model": 1280, "encoder_layers": 32,
                   "decoder_layers": 4, "encoder_attention_heads": 20,
                   "decoder_attention_heads": 20, "encoder_ffn_dim": 5120,
                   "decoder_ffn_dim": 5120, "num_mel_bins": 128,
                   "max_source_positions": 1500, "max_target_positions": 448,
                   "vocab_size": 51866}


def xclbin_identical_mod_uuid(a: bytes, b: bytes):
    # Imported lazily: export_gemm_rtp pulls in IRON at module level.
    from export_gemm_rtp import xclbin_identical_mod_uuid as same
    return same(a, b)


def stage_resident_assets(source: Path, output: Path) -> None:
    """Copy the decoder, sampler, and aligner from a prepared resident build."""
    greedy = source / "greedy"
    with (greedy / "resident.json").open() as manifest:
        identity = json.load(manifest)
    model = (greedy / "source.gguf").resolve(strict=True)
    if model.stat().st_size != identity["model_bytes"] or not identity.get("device_capture"):
        raise ValueError("the resident bundle must match its source model and capture alignment on the device")
    runtime_files = ("probability.elf", "probability.json", "alignment.elf", "alignment.json")
    for name in runtime_files:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    target = output / "resident"
    shutil.copytree(greedy, target / "greedy", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("source.gguf"))
    link = target / "greedy" / "source.gguf"
    link.unlink(missing_ok=True)
    link.symlink_to(os.path.relpath(model, link.parent))
    for name in runtime_files:
        shutil.copy2(source / name, target / name)


def build_stream(name: str, build_root: Path, force: bool, bfp16: bool, tile_n: int,
                 shape: tuple[int, int, int] | None = None, *,
                 replay_b_panels: bool = False, tile_ffn_activations: bool = False,
                 native_fc2: bool = False) -> Path:
    M, K, N = shape if shape is not None else wg.STREAMS[name]
    suffix = "_tile" if tile_ffn_activations else "_panel" if replay_b_panels else ""
    if native_fc2:
        suffix = "_native"
    bdir = build_root / (name + suffix)
    identity = _stream_stamp(M, K, N, bfp16, tile_n)
    if replay_b_panels:
        identity["replay_b_panels"] = True
    if tile_ffn_activations:
        identity["tile_ffn_activations"] = True
    if native_fc2:
        operand_source = HERE / "designs/whisper_gemm/whisper_fc1_prepacked_ab.cc"
        identity["native_fc2"] = hashlib.sha256(operand_source.read_bytes()).hexdigest()
    if not force and (bdir / "final.xclbin").is_file() and (bdir / "insts.bin").is_file():
        stamp = bdir / "shape.json"
        if _read_stamp(stamp) == identity:
            print(f"  {name:6s} {M}x{K}x{N}  (kept)")
            return bdir
    # WG_BFP16 is SET here, never inherited: an exporter that let the environment
    # decide its datapath would record whatever this function was written to assume
    # (see the emulate_bfp16 note below), which is how the two sets became
    # indistinguishable in the first place.
    env = dict(os.environ, WG_M=str(M), WG_K=str(K), WG_N=str(N), WG_N_TILE=str(tile_n),
               WG_BFP16="1" if bfp16 else "0", WG_REPLAY_B_PANELS=str(int(replay_b_panels)),
               WG_TILE_FFN_ACTIVATIONS=str(int(tile_ffn_activations)), WG_FC2_NATIVE_OPERANDS=str(int(native_fc2)))
    # Compilation may overwrite only one output before it fails. Even a
    # forced rebuild of the same shape must invalidate the old cache entry.
    (bdir / "shape.json").unlink(missing_ok=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "build_design.py"), str(DESIGN), str(bdir)],
                       env=env, cwd=str(HERE), capture_output=True, text=True)
    if r.returncode != 0 or "BUILD_OK" not in r.stdout:
        sys.stdout.write(r.stdout[-4000:])
        sys.stderr.write(r.stderr[-4000:])
        raise SystemExit(f"build of stream {name} failed (exit {r.returncode})")
    (bdir / "shape.json").write_text(json.dumps(identity))
    print(f"  {name:6s} {M}x{K}x{N}  built in {time.time() - t0:.0f} s")
    return bdir


def build_fc1_gelu(build_root: Path, force: bool, polynomial: bool, *,
                   tile_ffn_activations: bool = False, compact_input: bool = False,
                   native_operands: bool = False, pack_output: bool = False) -> Path:
    design = DESIGN.with_name("whisper_fc1_gelu.py")
    name = "fc1_gelu_compact" if compact_input else ("fc1_gelu_tile" if tile_ffn_activations else "fc1_gelu")
    if native_operands:
        name = "fc1_native_handoff" if pack_output else "fc1_native"
    out = build_root / name
    stamp = out / "sources.json"
    sources = [design, design.with_suffix(".cc"), HERE / "include/vecmath.h", *STREAM_SOURCES]
    if native_operands:
        sources.append(design.with_name("whisper_fc1_prepacked_ab.cc"))
    identity = {"polynomial": polynomial, "tile_ffn_activations": tile_ffn_activations,
                "compact_input": compact_input, "native_operands": native_operands, "pack_output": pack_output,
                "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sources},
                "toolchain": _toolchain_versions()}
    if not force and (out / "final.prj/aie.mlir").is_file() and _read_stamp(stamp) == identity:
        return out / "final.prj"
    stamp.unlink(missing_ok=True)
    subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                   cwd=str(HERE), env=dict(os.environ, WG_FC1_POLY=str(int(polynomial)),
                                           WG_TILE_FFN_ACTIVATIONS=str(int(tile_ffn_activations)),
                                           WG_COMPACT_FC1_INPUT=str(int(compact_input)),
                                           WG_FC1_NATIVE_OPERANDS=str(int(native_operands)),
                                           WG_FC1_PACK_OUTPUT=str(int(pack_output))),
                   check=True)
    stamp.write_text(json.dumps(identity))
    return out / "final.prj"


def build_fc1_pack(build_root: Path, force: bool) -> Path:
    design = HERE / "designs/whisper_fc1_pack/pack.py"
    out = build_root / "fc1_pack"
    stamp = out / "sources.json"
    sources = [design, design.with_suffix(".cc"), HERE / "build_design.py"]
    identity = {"sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sources},
                "toolchain": _toolchain_versions()}
    if force or _read_stamp(stamp) != identity or not (out / "final.prj/aie.mlir").is_file():
        stamp.unlink(missing_ok=True)
        subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                       cwd=str(HERE), check=True)
        stamp.write_text(json.dumps(identity))
    return out / "final.prj"


def build_paired_ffn_objects(build_root: Path) -> Path:
    from aie.utils import config

    output = build_root / "ffn_paired_objects"
    output.mkdir(parents=True, exist_ok=True)
    compiler = Path(config.peano_install_dir()) / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
    headers = Path(config.cxx_header_path())
    common = [str(compiler), "--target=aie2p-none-unknown-elf", "-O2", "-std=c++20",
              "-DNDEBUG", "-D__AIE_API_AIE_ADF_HPP__", f"-I{HERE / 'include'}",
              f"-I{headers}", f"-I{headers / 'aie_kernels'}"]
    sources = (
        ("whisper_fc1_prepacked_ab.cc", "whisper_fc1_prepacked_ab.o", ["-DWHISPER_FC1_PAIRED_K"]),
        ("whisper_fc1_gelu.cc", "whisper_fc1_gelu_pack.o",
         ["-fno-strict-aliasing", "-DVECMATH_COMPACT=1", "-DWHISPER_FC1_POLYNOMIAL",
          "-DWHISPER_FC1_TILE_ROWS=96", "-DWHISPER_FC1_PACK_OUTPUT", "-DWHISPER_FC1_INPLACE_PACK"]),
    )
    for source, obj, options in sources:
        subprocess.run([*common, *options, "-c", str(DESIGN.with_name(source)), "-o", str(output / obj)],
                       check=True)
    return output


def build_encoder_norm(build_root: Path, force: bool) -> dict:
    directory = HERE / "designs/whisper_encoder_norm"
    design = directory / "whisper_encoder_norm.py"
    sources = [design, directory / "norm_param.cc", directory / "residual_norm.cc",
               HERE / "include/vecmath.h", HERE / "ironutil.py", HERE / "build_design.py"]
    result = {}
    images = {}
    for name, stride in (("packed", 1280), ("padded", 1344)):
        out = build_root / f"encoder_norm_{name}"
        stamp = out / "sources.json"
        identity = {"stride": stride,
                    "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sources},
                    "toolchain": _toolchain_versions()}
        image = out / "final.xclbin"
        if (force or _read_stamp(stamp) != identity or not image.is_file()
                or not (out / "final.prj/aie.mlir").is_file()):
            stamp.unlink(missing_ok=True)
            subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                           cwd=str(HERE), env=dict(os.environ, OW_NORM_STRIDE=str(stride)), check=True)
            stamp.write_text(json.dumps(identity))
        result[("encoder_norm", name)] = out / "final.prj"
        images[name] = image.read_bytes()
    same, detail = xclbin_identical_mod_uuid(images["packed"], images["padded"])
    if not same:
        raise SystemExit(f"encoder norm streams require different static configurations: {detail}")
    return result


def build_cross_cache(build_root: Path, force: bool) -> Path:
    design = HERE / "designs/whisper_xkv_pack/xkv_pack.py"
    out = build_root / "xkv_pack"
    stamp = out / "sources.json"
    sources = [design, design.with_suffix(".cc"), HERE / "ironutil.py", HERE / "build_design.py"]
    identity = {
        "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sources},
        "toolchain": _toolchain_versions(),
    }
    if force or _read_stamp(stamp) != identity or not (out / "final.prj/aie.mlir").is_file():
        stamp.unlink(missing_ok=True)
        subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                       cwd=str(HERE), check=True)
        stamp.write_text(json.dumps(identity))
    return out / "final.prj"


def build_encoder_stem(build_root: Path, force: bool) -> dict:
    directory = HERE / "designs/whisper_stem"
    common = [directory / "stem.py", directory / "stem_gelu.h", HERE / "include/vecmath.h",
              HERE / "ironutil.py", HERE / "build_design.py"]
    result = {}
    for name, kernel in (("conv1", "conv1_pack.cc"), ("conv2", "conv2_position.cc")):
        design = directory / f"stem_{name}.py"
        out = build_root / f"encoder_stem_{name}"
        stamp = out / "sources.json"
        identity = {
            "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [design, directory / kernel, *common]},
            "toolchain": _toolchain_versions(),
        }
        if force or _read_stamp(stamp) != identity or not (out / "final.prj/aie.mlir").is_file():
            stamp.unlink(missing_ok=True)
            subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                           cwd=str(HERE), check=True)
            stamp.write_text(json.dumps(identity))
        result[(f"stem_{name}", "activate")] = out / "final.prj"
    return result


def build_encoder_frontend(build_root: Path, force: bool) -> dict:
    directory = HERE / "designs/whisper_frontend"
    common = [directory / "frontend.py", HERE / "include/vecmath.h",
              HERE / "ironutil.py", HERE / "build_design.py"]
    result = {}
    for name, shape in (("dft", (3072, 1344, 512)), ("mel", (3072, 256, 256))):
        # Shared-exponent truncation spoils low-energy spectral bins.
        out = build_stream(f"frontend_{name}", build_root, force, False, 32, shape)
        result[("frontend_gemm", name)] = out / "final.prj"
    for name in ("pcm", "power", "maximum", "conv_input"):
        design = directory / f"frontend_{name}.py"
        out = build_root / f"frontend_{name}"
        stamp = out / "sources.json"
        identity = {
            "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [design, directory / f"{name}.cc", *common]},
            "toolchain": _toolchain_versions(),
        }
        if force or _read_stamp(stamp) != identity or not (out / "final.prj/aie.mlir").is_file():
            stamp.unlink(missing_ok=True)
            subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                           cwd=str(HERE), check=True)
            stamp.write_text(json.dumps(identity))
        result[(f"frontend_{name}", "run")] = out / "final.prj"
    return result


def build_device_attention(build_root: Path, force: bool, fused_qkv: bool = False,
                           native_qkv: bool = False) -> dict:
    designs = [("qkv_pack", "pack", HERE / "designs/whisper_qkv_pack/qkv_pack.py",
                [HERE / "ironutil.py", HERE / "build_design.py"])]
    if fused_qkv:
        designs.append(("qkv_fused", "project", DESIGN.with_name("whisper_qkv_bias_pack.py"),
                        STREAM_SOURCES))
    if native_qkv:
        for family in ("qkv_native", "qkv_native_attention"):
            designs.append((family, "project", DESIGN.with_name("whisper_qkv_bias_pack.py"),
                            [*STREAM_SOURCES, DESIGN.with_name("whisper_qkv_prepacked_b.cc")]))
    projects = {}
    for family, stream, design, dependencies in designs:
        sources = [design, design.with_suffix(".cc"), *dependencies]
        out = build_root / family
        stamp = out / "sources.json"
        identity = {
            "sources": {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sources},
            "toolchain": _toolchain_versions(),
        }
        env = dict(os.environ,
                   WG_QKV_NATIVE_WEIGHTS=str(int(family in ("qkv_native", "qkv_native_attention"))),
                   WG_QK_ATTENTION_PACKED=str(int(family == "qkv_native_attention")))
        prj = out / "final.prj"
        if force or _read_stamp(stamp) != identity or not (prj / "aie.mlir").is_file():
            stamp.unlink(missing_ok=True)
            subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(out)],
                           cwd=str(HERE), env=env, check=True)
            stamp.write_text(json.dumps(identity))
        projects[(family, stream)] = prj

    row_major = build_root / "fa_row_major"
    if (force or not (row_major / "final.xclbin").is_file()
            or _read_stamp(row_major / "shape.json") != _fa_stamp(row_major=True, zero_padded_queries=True)):
        _run_fa_build(row_major, row_major=True, zero_padded_queries=True)
    same, detail = xclbin_identical_mod_uuid(
        (build_root / "fa/final.xclbin").read_bytes(), (row_major / "final.xclbin").read_bytes())
    if not same:
        raise SystemExit(f"attention layouts require different static configurations: {detail}")
    projects[("fa", "row_major")] = row_major / "final.prj"
    if native_qkv:
        packed = build_root / "fa_qk"
        packed_shape = dict(row_major=True, zero_padded_queries=True, packed_qk=True)
        if (force or not (packed / "final.xclbin").is_file()
                or _read_stamp(packed / "shape.json") != _fa_stamp(**packed_shape)):
            _run_fa_build(packed, **packed_shape)
        projects[("fa_qk", "row_major")] = packed / "final.prj"
    return projects


def _git_blob_hash(repo_root: Path, path: Path) -> str:
    # git hash-object needs no commit -- it hashes the file's CURRENT bytes on disk,
    # which is what "the design source that actually built this" means while this very
    # tree is uncommitted. "unavailable" (never a guess) if git or the file is missing.
    try:
        rel = str(path.relative_to(repo_root)).replace("\\", "/")
        r = subprocess.run(["git", "hash-object", rel], cwd=str(repo_root),
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unavailable"
    except Exception:
        return "unavailable"


def _read_stamp(path: Path):
    # A missing, truncated or otherwise unreadable stamp means "rebuild", never a crash --
    # the stamp only decides whether a build may be kept.
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fa_stamp(row_major: bool = False, zero_padded_queries: bool = False, packed_qk: bool = False) -> dict:
    # What a kept fa build must match: the shape AND the bytes of every source that went
    # into it. A shape-only stamp would keep a stale build after an edit to attn_npu2.cc
    # or attn_fa.py -- the "stale binary fails open" family (NpuEmbeddings CLAUDE.md traps
    # 7c/7d): the kernel set would carry the old kernel while fa.json's blob hashes named
    # the new sources.
    # And the toolchain that compiles them: after an mlir-aie or Peano change a kept build
    # would otherwise ship next to a fa.json naming the NEW versions.
    fa_dir = HERE / "designs" / "whisper_fa"
    return {"shape": FA_SHAPE, "row_major": row_major,
            "zero_padded_queries": zero_padded_queries, "packed_qk": packed_qk,
            "sources": {f: hashlib.sha256((fa_dir / f).read_bytes()).hexdigest() for f in FA_SOURCES},
            "toolchain": _toolchain_versions()}


def _stream_stamp(M: int, K: int, N: int, bfp16: bool, tile_n: int) -> dict:
    # Sources and toolchain too, as for fa: the CMake target runs this without --force.
    return {"M": M, "K": K, "N": N, "bfp16": bfp16,
            "tile_m": wg.tile_rows(M, tile_n, bfp16), "tile_n": tile_n,
            "sources": {f.relative_to(HERE.parent).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in STREAM_SOURCES},
            "toolchain": _toolchain_versions()}


def _toolchain_versions() -> dict:
    import importlib.metadata as md

    def _ver(pkg: str) -> str:
        try:
            return md.version(pkg)
        except Exception:
            return "unavailable"

    return {"mlir_aie": _ver("mlir_aie"), "llvm-aie": _ver("llvm-aie")}


def _remove_stale_fa(out: Path) -> bool:
    """--no-fa must leave a GEMM-only/host-attention set: OW_ATTN=auto discovers a kernel
    purely from <out>/fa/'s presence (fa_kernel_present() in encoder.cpp), so a `fa/` left
    over from an earlier `--fa` build of the same --out would still be picked up and used,
    silently defeating --no-fa (PR #111 review). <out>/build/fa (the build cache) is left
    alone -- it is never discovered by the engine and keeping it avoids re-paying the ~45 s
    IRON build if --fa is turned back on later.

    Removed atomically: rename fa/ out of the way first, then delete the renamed copy, so
    the canonical path either has a complete fa/ or none at all -- never a directory
    mid-rmtree that still satisfies the engine's file-presence check.
    """
    final_dir = out / "fa"
    if not final_dir.exists():
        return False
    stale = out / ".fa_stale"
    shutil.rmtree(stale, ignore_errors=True)
    final_dir.rename(stale)
    shutil.rmtree(stale, ignore_errors=True)
    return True


def build_fa(out: Path, build_root: Path, force: bool, zero_padded_queries: bool = False) -> Path:
    """Build designs/whisper_fa/attn_fa.py at the fixed production shape (FA_SHAPE) and
    stage it into <out>/fa/ (air.xclbin, air.insts.bin, fa.json) -- see the module
    docstring for why this is staged rather than built directly into <out>/fa/.
    """
    bdir = build_root / "fa"
    if not force and (bdir / "final.xclbin").is_file() and (bdir / "insts.bin").is_file():
        stamp = bdir / "shape.json"
        if _read_stamp(stamp) == _fa_stamp(zero_padded_queries=zero_padded_queries):
            print("  fa      (kept)")
        else:
            _run_fa_build(bdir, zero_padded_queries=zero_padded_queries)
    else:
        _run_fa_build(bdir, zero_padded_queries=zero_padded_queries)

    # Stage every file fa/ needs in a directory nothing reads yet, then become <out>/fa/
    # in one rename -- a build failure above already raised SystemExit before this point,
    # so nothing here runs unless final.xclbin/insts.bin exist and are the shape recorded
    # in shape.json; this staging step is about atomicity of the RENAME itself, not about
    # catching a build failure a second time.
    staging = out / ".fa_staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    shutil.copyfile(bdir / "final.xclbin", staging / "air.xclbin")
    shutil.copyfile(bdir / "insts.bin", staging / "air.insts.bin")

    tc = write_toolchain_json(staging)  # also leaves toolchain.json in fa/, same as design.json's
    fa_dir = HERE / "designs" / "whisper_fa"
    fa_json = dict(FA_SHAPE)
    fa_json.update({
        "heads": FA_SHAPE["num_heads"],
        # fp32_state / emulate_bfp16 are not flags of this exporter -- attn_fa.py's
        # flash_attn() compiles FP32_STATE and AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
        # unconditionally (see its compile_flags list), so True is the only value this
        # design ever builds, not a default being assumed.
        "fp32_state": True,
        "emulate_bfp16": True,
        "mlir_aie_version": tc["mlir_aie_version"],
        "peano_version": tc["peano_version"],
        "design_source": {
            "path": "open_kernels/designs/whisper_fa",
            "blob_sha1": {f: _git_blob_hash(HERE.parent, fa_dir / f) for f in FA_SOURCES},
            "mlir_aie_git_head": tc["mlir_aie_git_head"],
        },
    })
    (staging / "fa.json").write_text(json.dumps(fa_json, indent=2) + "\n", encoding="utf-8")

    final_dir = out / "fa"
    shutil.rmtree(final_dir, ignore_errors=True)
    staging.rename(final_dir)
    print(f"  fa      H={FA_SHAPE['num_heads']} dk=dv={FA_SHAPE['dk']} "
          f"lq=lk={FA_SHAPE['lq']} valid_len={FA_SHAPE['valid_len']}  -> {final_dir}")
    return final_dir


def _run_fa_build(bdir: Path, row_major: bool = False,
                  zero_padded_queries: bool = False, packed_qk: bool = False) -> None:
    (bdir / "shape.json").unlink(missing_ok=True)
    # FA_* is SET here, never inherited -- same reasoning as build_stream's WG_BFP16: an
    # exporter that let the environment decide the shape it ships would record whatever
    # this function was written to assume, not what actually got built.
    env = dict(os.environ)
    for k in ("FA_LQ", "FA_LK", "FA_LQP", "FA_LKP", "FA_DK", "FA_DV", "FA_NUM_HEADS",
             "FA_HEADS_PER_UNROLL", "FA_CASCADE_STAGES", "FA_VALID_LEN"):
        env.pop(k, None)
    env.update({
        "FA_LQ": str(FA_SHAPE["lq"]), "FA_LK": str(FA_SHAPE["lk"]),
        "FA_LQP": str(FA_SHAPE["lqp"]), "FA_LKP": str(FA_SHAPE["lkp"]),
        "FA_DK": str(FA_SHAPE["dk"]), "FA_DV": str(FA_SHAPE["dv"]),
        "FA_NUM_HEADS": str(FA_SHAPE["num_heads"]),
        "FA_HEADS_PER_UNROLL": str(FA_SHAPE["num_heads_per_unroll"]),
        "FA_CASCADE_STAGES": str(FA_SHAPE["num_cascade_stages"]),
        "FA_VALID_LEN": str(FA_SHAPE["valid_len"]),
        "FA_SCALE_ONE": "0",
        "FA_ROW_MAJOR_OUTPUT": str(int(row_major)),
        "FA_ZERO_PADDED_QUERIES": str(int(zero_padded_queries)),
        "FA_PACKED_QK": str(int(packed_qk)),
        "FA_RUNTIME_VALID_LEN": "0",
        "FA_NATIVE_BF16": "0",
    })
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "build_design.py"), str(FA_DESIGN), str(bdir)],
                       env=env, cwd=str(HERE), capture_output=True, text=True)
    if r.returncode != 0 or "BUILD_OK" not in r.stdout:
        sys.stdout.write(r.stdout[-4000:])
        sys.stderr.write(r.stderr[-4000:])
        raise SystemExit(f"build of fa failed (exit {r.returncode})")
    (bdir / "shape.json").write_text(json.dumps(_fa_stamp(row_major, zero_padded_queries, packed_qk)))
    print(f"  fa      built in {time.time() - t0:.0f} s")


def build_decoder_projection(out: Path, build_root: Path, name: str, k: int, n: int,
                             per_column_input: bool = False, runtime_bands: bool = False) -> None:
    bdir = build_root / name
    design = HERE / "designs" / "lm_head_q8" / "lm_head_q8.py"
    env = dict(os.environ, LMHEAD_K=str(k), LMHEAD_N=str(n), LMHEAD_CORES="8",
               LMHEAD_ROWS="1", LMHEAD_SCALES_F32="1", LMHEAD_NULL="0", LMHEAD_WRING="0",
               LMHEAD_PER_COLUMN_INPUT=str(int(per_column_input)),
               LMHEAD_RUNTIME_BANDS=str(int(runtime_bands)))
    result = subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(bdir)],
                            env=env, cwd=str(HERE), capture_output=True, text=True)
    if result.returncode != 0 or "BUILD_OK" not in result.stdout:
        sys.stdout.write(result.stdout[-4000:])
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit(f"build of Whisper NPU {name} failed (exit {result.returncode})")
    target = out / name
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("final.xclbin", "insts.bin"):
        shutil.copyfile(bdir / filename, target / filename)


def build_decoder_attention(out: Path, build_root: Path) -> dict:
    from designs.whisper_decode_attn.geometry import BLOCK_ROWS, BLOCKS, HEADS, SELF_BLOCKS, WIDTH

    design = HERE / "designs" / "whisper_decode_attn" / "attn.py"
    builds = {}
    for name, blocks in (("cross", BLOCKS), ("self", SELF_BLOCKS)):
        bdir = build_root / "decoder_attention" / name
        env = dict(os.environ, WHISPER_DECODER_ATTN_BLOCKS=str(blocks))
        result = subprocess.run([sys.executable, str(HERE / "build_design.py"), str(design), str(bdir)],
                                env=env, cwd=str(HERE), capture_output=True, text=True)
        if result.returncode != 0 or "BUILD_OK" not in result.stdout:
            sys.stdout.write(result.stdout[-4000:])
            sys.stderr.write(result.stderr[-4000:])
            raise SystemExit(f"build of Whisper decoder {name}-attention failed (exit {result.returncode})")
        builds[name] = bdir

    cross_image = builds["cross"] / "final.xclbin"
    self_image = builds["self"] / "final.xclbin"
    same, details = xclbin_identical_mod_uuid(cross_image.read_bytes(), self_image.read_bytes())
    if not same:
        raise SystemExit(f"Whisper decoder attention streams changed the static xclbin: {details}")
    target = out / "decoder_attention"
    target.mkdir(exist_ok=True)
    shutil.copyfile(cross_image, target / "final.xclbin")
    shutil.copyfile(builds["cross"] / "insts.bin", target / "insts.bin")
    shutil.copyfile(builds["self"] / "insts.bin", target / "insts_self.bin")
    return {"format": "whisper_decoder_attention_v2", "heads": HEADS, "head_dim": WIDTH,
            "encoder_rows": HF_CONFIG_CHECK["max_source_positions"], "block_rows": BLOCK_ROWS,
            "self_rows": SELF_BLOCKS * BLOCK_ROWS}


def build_shared_decoder(out: Path, build_root: Path) -> dict:
    k = HF_CONFIG_CHECK["d_model"]
    shapes = {"head": (HF_CONFIG_CHECK["vocab_size"] + 127) // 128 * 128,
              "ffn": HF_CONFIG_CHECK["decoder_ffn_dim"], "qkv": 3 * k, "linear": k}
    parts = build_root / "decoder_parts"
    target = out / "decoder"
    target.mkdir(exist_ok=True)
    for mode, rows in shapes.items():
        build_decoder_projection(parts / "exports", parts / "build", mode, k, rows,
                                 per_column_input=True, runtime_bands=True)
    graph = (parts / "exports" / "head" / "final.xclbin").read_bytes()
    for mode in shapes:
        source = parts / "exports" / mode
        same, details = xclbin_identical_mod_uuid(graph, (source / "final.xclbin").read_bytes())
        if not same:
            raise SystemExit(f"Whisper decoder stream {mode} changed the static xclbin: {details}")
    (target / "final.xclbin").write_bytes(graph)
    for mode in shapes:
        shutil.copyfile(parts / "exports" / mode / "insts.bin", target / f"insts_{mode}.bin")
    return {"format": "whisper_decoder_projections_q8_v1", "K": k, "columns": 8, "header_words": 16,
            "streams": shapes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None,
                    help="destination (default src/xclbins/<--model-name>/open_kernels)")
    ap.add_argument("--model-name", default=MODEL_NAME,
                    help="the model directory name the server resolves the tag to "
                         "(default %(default)s, whisper-v3:turbo in src/model_list.json)")
    ap.add_argument("--build-dir", type=Path, default=None,
                    help="where each stream's and fa's build is kept (default <out>/build)")
    ap.add_argument("--only", default=None, help="comma-separated stream names (debugging)")
    ap.add_argument("--force", action="store_true", help="rebuild streams already built")
    ap.add_argument("--tile-n", type=int, choices=tuple(wg.TILE_ROWS), default=wg.DEFAULT_N_TILE,
                    help="GEMM output columns per core tile (32 with 64 rows, or 80 with 32 rows)")
    # Default changed 2026-09-23 (task 0180 Parts 9/11/15): the golden-token-path gate
    # this help text used to cite (2 of 6 paths, enc.out cosine 0.99943 -> 0.99303) was
    # measured under the legacy decode protocol, whose 16-token watchdog truncations
    # dominate the noise floor (round 1, p = 0.044). Under the hf protocol, on the WER
    # gate (1200 utterances, LibriSpeech + FLEURS, 9 languages) that actually gates this
    # engine, bfp16 is statistically indistinguishable from bf16 (H4 vs H0: 8/16 texts
    # differ favourably, sign test not significant) and worth 1.71x on the array /
    # 5.67 RTFx end to end -- so it is now the default datapath. --no-emulate-bfp16
    # builds the plain bf16 matmul on the fp32 vector unit instead (measured slower).
    ap.add_argument("--emulate-bfp16", dest="emulate_bfp16", default=True,
                    action=argparse.BooleanOptionalAction,
                    help="compile the bf16 matmul onto the MMAC unit via bfp16 emulation "
                         "(default: on). See tasks/0180 Parts 9/11/15 in NpuEmbeddings for "
                         "the WER evidence; --no-emulate-bfp16 builds plain bf16 instead.")
    # Default changed 2026-09-24 (NpuEmbeddings task 0181): the FlashAttention kernel used
    # to have no build path in this repository at all -- fa/ had to be produced by AMD's
    # MLIR-AIR toolchain (route A) and copied in by hand. designs/whisper_fa/attn_fa.py is
    # now our own IRON port of that kernel, verified byte-identical to AIR's own build at
    # production shape (0181's TASK.md), so the normal kernel-set build makes it too.
    # --no-fa skips it (the engine then falls back to host attention, OW_ATTN=auto).
    ap.add_argument("--fa", dest="build_fa", default=True, action=argparse.BooleanOptionalAction,
                    help="also build the FlashAttention kernel into <out>/fa/ (default: on). "
                         "--no-fa skips it.")
    ap.add_argument("--one-context", action="store_true",
                    help="also link all GEMM streams and attention into whisper.elf")
    ap.add_argument("--fuse-encoder-fc1", action="store_true",
                    help="include the encoder FC1 FP32 bias and BF16 GELU stream in whisper.elf")
    ap.add_argument("--encoder-npu-norm", action="store_true",
                    help="stage encoder residuals and LayerNorm in the shared ELF")
    ap.add_argument("--encoder-npu-cross-cache", action="store_true",
                    help="build the resident decoder's cross-attention cache on the NPU")
    ap.add_argument("--encoder-npu-stem", action="store_true",
                    help="keep convolution stem activations and positions in the shared ELF")
    ap.add_argument("--encoder-npu-frontend", action="store_true",
                    help="run PCM windowing, log-mel, and Conv1 input staging in the shared ELF")
    ap.add_argument("--encoder-device-attention", action="store_true",
                    help="keep QKV packing and attention activations on the NPU")
    ap.add_argument("--fuse-encoder-qkv", action="store_true",
                    help="emit packed BF16 heads directly from the QKV projection")
    ap.add_argument("--resident-assets", type=Path,
                    help="package greedy/, probability.elf/.json, and alignment.elf/.json "
                         "for device-only inference")
    ap.add_argument("--encoder-gelu-polynomial", action="store_true",
                    help="use the experimental polynomial in the fused encoder FC1 stream")
    ap.add_argument("--encoder-shared-ffn", action="store_true",
                    help="run both native encoder feed-forward projections in one dispatch")
    ap.add_argument("--encoder-shared-ffn-paired-k", action="store_true",
                    help="retain FP32 accumulators across paired K blocks in the shared FFN")
    ap.add_argument("--npu-head", action="store_true",
                    help="build the optional NPU tied-head stream")
    ap.add_argument("--npu-ffn", action="store_true",
                    help="build the optional NPU feed-forward projections")
    ap.add_argument("--npu-projections", action="store_true",
                    help="build one NPU context for all decoder projections")
    ap.add_argument("--npu-decoder-attention", action="store_true",
                    help="build the experimental NPU decoder self- and cross-attention kernels")
    args = ap.parse_args()

    names = list(wg.STREAMS) if not args.only else args.only.split(",")
    unknown = [n for n in names if n not in wg.STREAMS]
    if unknown:
        raise SystemExit(f"unknown stream(s) {unknown}; known: {list(wg.STREAMS)}")
    if args.one_context and (names != list(wg.STREAMS) or not args.build_fa):
        ap.error("--one-context requires every GEMM stream and FlashAttention")
    if args.encoder_npu_cross_cache and not args.one_context:
        ap.error("--encoder-npu-cross-cache requires --one-context")
    if args.encoder_device_attention and not args.one_context:
        ap.error("--encoder-device-attention requires --one-context")
    if args.fuse_encoder_qkv and (not args.encoder_device_attention or args.tile_n != 32
                                  or not args.emulate_bfp16):
        ap.error("--fuse-encoder-qkv requires --encoder-device-attention and 32-column BFP16 GEMM")
    if args.encoder_npu_frontend and not args.encoder_npu_stem:
        ap.error("--encoder-npu-frontend requires --encoder-npu-stem")
    if args.encoder_npu_stem and not args.encoder_npu_norm:
        ap.error("--encoder-npu-stem requires --encoder-npu-norm")
    if args.encoder_npu_norm and not args.fuse_encoder_fc1:
        ap.error("--encoder-npu-norm requires --fuse-encoder-fc1")
    if args.encoder_gelu_polynomial and not args.fuse_encoder_fc1:
        ap.error("--encoder-gelu-polynomial requires --fuse-encoder-fc1")
    if args.encoder_shared_ffn and not (args.resident_assets and args.encoder_gelu_polynomial):
        ap.error("--encoder-shared-ffn requires --resident-assets and --encoder-gelu-polynomial")
    if args.encoder_shared_ffn_paired_k and not args.encoder_shared_ffn:
        ap.error("--encoder-shared-ffn-paired-k requires --encoder-shared-ffn")
    if args.fuse_encoder_fc1 and (not args.one_context or args.tile_n != 32 or not args.emulate_bfp16):
        ap.error("--fuse-encoder-fc1 requires --one-context and 32-column BFP16 GEMM")
    if args.resident_assets and not (args.one_context and args.encoder_npu_frontend
                                     and args.encoder_npu_cross_cache and args.fuse_encoder_qkv):
        ap.error("--resident-assets requires the shared encoder with device frontend, cross-cache and fused QKV")
    out = (args.out if args.out is not None
           else HERE.parent / "src" / "xclbins" / args.model_name / "open_kernels").resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_root = (args.build_dir if args.build_dir is not None else out / "build").resolve()
    print(f"whisper kernel set -> {out}")

    # PR #111 review, finding D: invalidate first, write the marker last. A PREVIOUS
    # successful export may have left <out>/whisper_kernels.json (and, if it built one,
    # fa/) from an earlier run. whisper_engine_select.cpp's find_open_kernels() accepts
    # that marker purely on `"complete": true` + the right format -- it never checks
    # that the stream files it names, or fa/, still match what is on disk NOW. Without
    # this, a run that dies partway through the copies/builds BELOW (a `final.xclbin`/
    # `insts_*.bin` already overwritten, but `build_fa` failing, or the process being
    # killed, before the NEW marker at the bottom of this function is reached) leaves a
    # directory that still parses as a complete, valid kernel set and is actually a MIX
    # of the old and new build. Removing the marker (and any existing fa/, via the same
    # atomic remove `--no-fa` already uses) here, before anything below touches a served
    # file, means any interruption between here and the final marker write leaves this
    # directory unrecognisable to auto-discovery -- never silently half-new.
    marker_path = out / "whisper_kernels.json"
    if marker_path.exists():
        marker_path.unlink()
    _remove_stale_fa(out)

    dirs = {n: build_stream(n, build_root, args.force, args.emulate_bfp16, args.tile_n) for n in names}

    ref_name = names[0]
    ref = (dirs[ref_name] / "final.xclbin").read_bytes()
    for n in names[1:]:
        ok, detail = xclbin_identical_mod_uuid(ref, (dirs[n] / "final.xclbin").read_bytes())
        print(f"  xclbin {n:6s} vs {ref_name}: {'same' if ok else 'DIFFERENT'} ({detail})")
        if not ok:
            raise SystemExit(f"stream {n}'s xclbin is a different static configuration from "
                             f"{ref_name}'s; they cannot share one hardware context")

    shutil.copyfile(dirs[ref_name] / "final.xclbin", out / "final.xclbin")
    shutil.copyfile(dirs[ref_name] / "insts.bin", out / "insts.bin")
    streams = []
    for slot, n in enumerate(names):
        fn = f"insts_{n}.bin"
        shutil.copyfile(dirs[n] / "insts.bin", out / fn)
        M, K, N = wg.STREAMS[n]
        streams.append({"op": n, "slot": slot, "file": fn, "M": M, "K": K, "N": N})

    shapes = [wg.STREAMS[n] for n in names]
    b_layout = gemm_b_layout(wg.K_TILE, args.tile_n, dtype="BF16")
    # Key order matters: npu::Design's reader takes the FIRST occurrence of a key, so the
    # top-level M/K/N must precede the per-stream table.
    meta = {
        "name": "whisper_gemm", "kind": "gemm_rtp", "kernel": "MLIR_AIE",
        "M": max(s[0] for s in shapes), "K": max(s[1] for s in shapes),
        "N": max(s[2] for s in shapes),
        "buffers": [max(M * K * 2 for M, K, _ in shapes),
                    max(K * N * 2 for _, K, N in shapes),
                    max(M * N * 4 for M, _, N in shapes)],
        # THE VALUE THAT WAS BUILT, never the one this exporter assumes. It was a
        # hardcoded False until 2026-09-22, so a bfp16 set declared itself bf16 --
        # two sets that differ in 2 of 6 golden token paths were indistinguishable
        # by their own metadata, which is the failure design.json exists to prevent.
        "c_dtype": "f32", "a_dtype": "bf16", "emulate_bfp16": bool(args.emulate_bfp16),
        "b_layout_hash": layout_hash(b_layout), "b_layout": b_layout,
        "cols": wg.N_COLS,
        "tile": {"m": wg.tile_rows(shapes[0][0], args.tile_n, args.emulate_bfp16),
                 "k": wg.K_TILE, "n": args.tile_n},
        "tb_max_n_rows": 4, "tg_depth": wg.TG_DEPTH,
        "streams": streams,
    }
    (out / "design.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tc = write_toolchain_json(out)

    fa_built = False
    if args.build_fa:
        build_fa(out, build_root, args.force, zero_padded_queries=args.encoder_device_attention)
        fa_built = True
    else:
        removed = _remove_stale_fa(out)
        print("  fa      skipped (--no-fa)" + (", removed stale fa/" if removed else ""))

    marker = {"format": FORMAT, "design": "design.json",
              "streams": [s["op"] for s in streams],
              "complete": names == list(wg.STREAMS),
              "emulate_bfp16": bool(args.emulate_bfp16),
              "fa": fa_built,
              "hf_config_check": HF_CONFIG_CHECK}
    if args.one_context:
        from compose_elf import build_configured_elf

        projects = {("gemm", name): path / "final.prj" for name, path in dirs.items()}
        if "fc2" in dirs and args.emulate_bfp16 and args.tile_n == wg.DEFAULT_N_TILE:
            panel = build_stream("fc2", build_root, args.force, True, args.tile_n,
                                 replay_b_panels=True)
            projects[("fc2_panel", "fc2")] = panel / "final.prj"
            marker["encoder_fc2_panel_replay"] = True
        projects[("fa", "attention")] = build_root / "fa" / "final.prj"
        if args.fuse_encoder_fc1:
            fc1 = build_fc1_gelu(build_root, args.force, args.encoder_gelu_polynomial)
            projects[("fc1_gelu", "fc1")] = fc1
            marker["encoder_fc1_gelu"] = "fp32_bias_bf16_v1"
            if marker.get("encoder_fc2_panel_replay"):
                fc1_tile = build_fc1_gelu(build_root, args.force, args.encoder_gelu_polynomial,
                                          tile_ffn_activations=True)
                fc2_tile = build_stream("fc2", build_root, args.force, True, args.tile_n,
                                         replay_b_panels=True, tile_ffn_activations=True) / "final.prj"
                for original, tiled in ((fc1, fc1_tile), (panel / "final.prj", fc2_tile)):
                    compatible, detail = xclbin_identical_mod_uuid(
                        (original.parent / "final.xclbin").read_bytes(),
                        (tiled.parent / "final.xclbin").read_bytes(),
                    )
                    if not compatible:
                        raise SystemExit(f"{tiled}: FFN activation layout changed its static configuration ({detail})")
                projects[("fc1_gelu", "fc1_tile")] = fc1_tile
                projects[("fc2_panel", "fc2_tile")] = fc2_tile
                marker["encoder_ffn_activation_layout"] = "bf16_m96k64_v1"
                if args.encoder_npu_norm:
                    fc1_compact = build_fc1_gelu(build_root, args.force, args.encoder_gelu_polynomial,
                                                tile_ffn_activations=True, compact_input=True)
                    projects[("fc1_compact", "fc1")] = fc1_compact
                    marker["encoder_fc1_compact_input"] = "bf16_k1280_v1"
                    if args.resident_assets:
                        projects[("fc1_native", "fc1")] = build_fc1_gelu(
                            build_root, args.force, args.encoder_gelu_polynomial,
                            tile_ffn_activations=True, compact_input=True, native_operands=True,
                            pack_output=True)
                        projects[("fc1_pack", "pack")] = build_fc1_pack(build_root, args.force)
                        fc2_native = build_stream("fc2", build_root, args.force, True, args.tile_n,
                                                  replay_b_panels=True, tile_ffn_activations=True, native_fc2=True)
                        projects[("fc2_native", "fc2")] = fc2_native / "final.prj"
                        marker["encoder_fc1_operand_layout"] = "bfp16ebs8_pair_v2"
                        if args.encoder_shared_ffn:
                            from designs.whisper_gemm.resident_ffn import pin_paired_buffers, prepare_shared_ffn

                            paired = args.encoder_shared_ffn_paired_k
                            objects = build_paired_ffn_objects(build_root) if paired else None
                            shared_ffn = prepare_shared_ffn(
                                projects[("fc1_native", "fc1")], projects[("fc2_native", "fc2")],
                                build_root / ("ffn_native_paired" if paired else "ffn_native"),
                                paired_objects=objects)
                            if paired:
                                pin_paired_buffers(shared_ffn)
                            projects[("ffn_native", "project")] = shared_ffn
                            marker["encoder_ffn_dispatch"] = "shared_native_v1"
        if args.encoder_npu_norm:
            projects.update(build_encoder_norm(build_root, args.force))
            marker["encoder_npu_norm"] = "residual_layernorm_v1"
        if args.encoder_npu_cross_cache:
            projects[("xkv_pack", "pack")] = build_cross_cache(build_root, args.force)
            marker["encoder_npu_cross_cache"] = "resident_int8_v1"
        if args.encoder_npu_stem:
            projects.update(build_encoder_stem(build_root, args.force))
            marker["encoder_npu_stem"] = "bias_gelu_position_v1"
        if args.encoder_npu_frontend:
            projects.update(build_encoder_frontend(build_root, args.force))
            marker["encoder_npu_frontend"] = "pcm_logmel_v1"
        if args.encoder_device_attention:
            native_qkv = args.fuse_encoder_qkv and bool(args.resident_assets)
            projects.update(build_device_attention(build_root, args.force, args.fuse_encoder_qkv, native_qkv))
            marker["encoder_device_attention"] = "bf16_qkv_and_rowmajor_o_v1"
            if args.fuse_encoder_qkv:
                marker["encoder_fused_qkv"] = "fp32_bias_bf16_head_major_v1"
            if native_qkv:
                marker["encoder_qkv_native_weights"] = "bfp16ebs8_panel_replay_v1"
                marker["encoder_qk_attention_layout"] = "bfp16ebs8_pair_v1"
        elf = out / "whisper.elf"
        build_configured_elf(elf, build_root / "elf_build", projects)
        marker["encoder_elf"] = elf.name
    if args.npu_head:
        k = HF_CONFIG_CHECK["d_model"]
        n = (HF_CONFIG_CHECK["vocab_size"] + 127) // 128 * 128
        build_decoder_projection(out, build_root, "head", k, n)
        marker["head_q8"] = {"format": "lm_head_q8_f32_v1", "K": k, "N": n}
    if args.npu_ffn:
        k = HF_CONFIG_CHECK["d_model"]
        n = HF_CONFIG_CHECK["decoder_ffn_dim"]
        build_decoder_projection(out, build_root, "ffn", k, n, per_column_input=True)
        marker["ffn_q8"] = {"format": "whisper_ffn_q8_v1", "K": k, "N": n, "columns": 8}
    if args.npu_projections:
        marker["decoder_projections_q8"] = build_shared_decoder(out, build_root)
    if args.npu_decoder_attention:
        marker["decoder_attention"] = build_decoder_attention(out, build_root)
    if args.resident_assets:
        stage_resident_assets(args.resident_assets, out)
        marker["resident_decoder"] = "guarded_v1"
    (out / "whisper_kernels.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    print(f"  toolchain  mlir_aie {tc['mlir_aie_version']}, peano {tc['peano_version']}")
    print(f"wrote {out}: one xclbin, {len(streams)} streams"
          + ("" if marker["complete"] else "  (INCOMPLETE: --only)")
          + (", fa/" if fa_built else ", NO fa/ (--no-fa)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
