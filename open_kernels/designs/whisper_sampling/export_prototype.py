"""Compose native Whisper embedding, dense decoder and probability streams."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from aie.utils.config import peano_install_dir

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
sys.path.insert(0, str(KERNELS))
from compose_elf import arg_count, build_configured_elf
from designs.whisper_sampling.embedding_pieces import collect_pieces, embedding_only
from designs.whisper_sampling.position_geometry import use_position_geometry

sys.path.insert(0, str(HERE.parent / "whisper_decoder_layer"))
from resident_alignment import ALIGNMENT_HEADS, alignment_source

SELF_BLOCKS = 14


def sampling_draw(projects):
    nm = Path(peano_install_dir()) / "bin/llvm-nm"
    algorithms = set()
    for project in projects:
        source = (project / "aie.mlir").read_text()
        sampler = re.search(r'func.func private @whisper_sampling_scan\([^\n]*link_with = "([^"]+)"', source)
        if sampler is None:
            raise ValueError(f"missing Whisper sampler in {project}")
        obj = project / sampler[1]
        symbols = subprocess.check_output([nm, "--defined-only", obj], text=True)
        algorithms.add("philox2x32-10" if re.search(r"\bwhisper_sampling_philox_2x32_10$", symbols, re.M) else "host")
    if len(algorithms) != 1:
        raise ValueError("Whisper streams use different sampling draw algorithms")
    return algorithms.pop()


def write_variant(target, source, original, objects=None):
    target.mkdir(parents=True, exist_ok=True)
    (target / "aie.mlir").write_text(source)
    for obj in original.glob("*.o"):
        if objects is not None and obj.name.startswith("whisper_layer_attn_"):
            obj = objects / obj.name
        shutil.copy2(obj, target / obj.name)


def without_vocabulary(source):
    # All body DMAs have drained by the first head weight descriptor.
    start = re.search(r"(?m)^      %\d+ = aiex\.dma_configure_task_for @in0_0 \{\n"
                      r"        aie\.dma_bd\(%arg3 : memref<54566400xui8> offset = 0 ", source)
    if start is None:
        raise ValueError("missing native Whisper vocabulary in the fused stream")
    return source[:start.start()] + "    }\n  }\n}\n"


def with_alignment(projects, output, objects, device_capture):
    aligned = {}
    for (family, stream), path in projects.items():
        source = (path / "aie.mlir").read_text()
        for capture, name in ((False, stream), (True, stream.replace("extent", "capture", 1))):
            target = output / name
            write_variant(target, alignment_source(source, objects, capture, device_capture), path, objects)
            aligned[(family, name)] = target
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_decoder", type=Path,
                        help="dense native Q6_K decoder build with layers-1 through layers-14")
    parser.add_argument("output", type=Path)
    parser.add_argument("--attention-objects", type=Path,
                        help="enable score capture with matching WHISPER_LAYER_ATTN_CAPTURE objects")
    parser.add_argument("--device-capture", action="store_true", help="capture word timing scores in a separate device buffer")
    parser.add_argument("--adaptive-project", type=Path, help="include the adaptive decision kernel's final.prj")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    out = args.output.resolve()
    dense = args.dense_decoder.resolve()
    projects = {("dense", f"extent{i}"): dense / f"layers-{i}/final.prj"
                for i in range(1, SELF_BLOCKS + 1)}
    for path in projects.values():
        if not (path / "aie.mlir").is_file():
            parser.error(f"missing dense decoder project {path}")
    counts = {arg_count(path) for path in projects.values()}
    if counts not in ({5}, {8}, {10}):
        parser.error("expected consistently separate or fused sampling streams")
    fused = counts in ({8}, {10})
    resident_embedding = counts == {10}
    if args.device_capture and (not resident_embedding or not args.attention_objects):
        parser.error("--device-capture requires resident embedding and alignment objects")
    out.mkdir(parents=True, exist_ok=True)
    if args.attention_objects:
        projects = with_alignment(projects, out / "aligned", args.attention_objects.resolve(), args.device_capture)
    if fused:
        for i in range(1, SELF_BLOCKS + 1):
            source = projects[("dense", f"extent{i}")]
            prefix = out / "prefix" / f"extent{i}"
            write_variant(prefix, without_vocabulary((source / "aie.mlir").read_text()), source)
            projects[("dense", f"prefix{i}")] = prefix
    auxiliary = [] if resident_embedding else [("embedding", "token", "embedding")]
    if not fused:
        auxiliary.append(("probability", "sample", "selection"))
    for family, stream, design in auxiliary:
        target = out / family
        subprocess.run([sys.executable, str(KERNELS / "build_design.py"),
                        str(HERE / f"{design}.py"), str(target)], check=True)
        projects[(family, stream)] = target / "final.prj"
    draw_projects = ([projects[("dense", f"extent{i}")] for i in range(1, SELF_BLOCKS + 1)]
                     if fused else [projects[("probability", "sample")]])
    draw = sampling_draw(draw_projects)
    history = {
        "func.func private @whisper_sampling_advance(" in (project / "aie.mlir").read_text()
        for project in draw_projects
    }
    if len(history) != 1:
        parser.error("Whisper streams use different sampled history layouts")
    resident_history = history == {True}
    if resident_history and (not resident_embedding or draw != "philox2x32-10"):
        parser.error("resident sampled history requires fused embedding and device draws")
    adaptive_pieces = False
    adaptive_scores = False
    if args.adaptive_project:
        project = args.adaptive_project.resolve()
        adaptive_args = arg_count(project)
        if adaptive_args in (3, 4) and (project / "whisper_adaptive_records.o").is_file():
            if not resident_embedding:
                parser.error("device adaptive records require resident embedding")
            adaptive_pieces = True
            adaptive_scores = adaptive_args == 4
            # All decoder extents share the same core image, including the
            # embedding-only extent used for the final context token.
            for key, source in list(projects.items()):
                _, stream = key
                target = out / "adaptive-pieces" / stream
                text = collect_pieces((source / "aie.mlir").read_text())
                write_variant(target, text, source)
                projects[key] = target
            source = projects[("dense", "prefix1")]
            piece = out / "adaptive-pieces" / "piece"
            write_variant(piece, embedding_only((source / "aie.mlir").read_text()), source)
            projects[("dense", "piece")] = piece
        elif adaptive_args != 2 or not (project / "whisper_adaptive_deflate.o").is_file():
            parser.error("--adaptive-project requires the Whisper adaptive decision kernel")
        projects[("adaptive", "decide")] = project
    if resident_embedding:
        for key, source in list(projects.items()):
            family, stream = key
            if family == "dense" and stream != "piece":
                target = out / "position-geometry" / stream
                write_variant(target, use_position_geometry((source / "aie.mlir").read_text()), source)
                projects[key] = target
    build_configured_elf(out / "probability.elf", out / "link", projects, jobs=args.jobs)
    metadata = {"abi": 1, "fused_sampling": fused, "resident_embedding": resident_embedding,
                "device_capture": args.device_capture, "sampling_draw": draw,
                "alignment_heads": ALIGNMENT_HEADS if args.attention_objects else []}
    if resident_embedding:
        metadata["position_geometry"] = "embedding-position-v1"
    if resident_history:
        metadata["sampled_history"] = "selector-l1-v1"
    if args.adaptive_project:
        metadata["adaptive_policy"] = "miniz-oxide-0.9.1"
    if adaptive_pieces:
        metadata["adaptive_pieces"] = "embedding-position-v1"
    if adaptive_scores:
        metadata["adaptive_scores"] = "selector-position-v1"
    (out / "probability.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
