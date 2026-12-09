"""Export the four Whisper alignment stages in one configure-only ELF."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
sys.path.insert(0, str(KERNELS))
from compose_elf import build_configured_elf

TOKEN_EXTENTS = (16, 32, 64, 128, 256, 448)
DTW_EXTENTS = (16, 32, 64, 128, 192, 244)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device-capture", action="store_true", help="read the sampled decoder's device capture buffer")
    parser.add_argument("--device-diagonals", action="store_true", help="transpose alignment scores into DTW diagonals on the device")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    streams = {}
    stages = [("softmax", "extent"), ("scores", "extent"), ("reduce", "extent"), ("dtw", "extent")]
    if args.device_capture:
        stages.append(("softmax", "capture"))
    for stage, variant in stages:
        for extent in DTW_EXTENTS if stage == "dtw" else TOKEN_EXTENTS:
            key = (stage, f"{variant}{extent}")
            dest = output / (f"{stage}{extent}" if variant == "extent" else f"{stage}-capture{extent}")
            variable = "WHISPER_DTW_BLOCKS" if stage == "dtw" else "WHISPER_ALIGNMENT_TOKENS"
            sources = (HERE / f"{stage}.py", HERE / f"{stage}.cc", KERNELS / "ironutil.py",
                       KERNELS / "build_design.py", KERNELS / "include/vecmath.h")
            if stage == "dtw" and args.device_diagonals:
                sources = (*sources, HERE / "skew.cc")
            digest = hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()
            stamp = dest / "alignment-source.sha256"
            if (not (dest / "final.prj/aie.mlir").is_file() or not stamp.is_file() or
                    stamp.read_text().strip() != digest):
                subprocess.run([sys.executable, str(KERNELS / "build_design.py"),
                                str(HERE / f"{stage}.py"), str(dest)], check=True,
                               env=dict(os.environ, WHISPER_ALIGNMENT_CAPTURE=str(int(variant == "capture")),
                                        WHISPER_ALIGNMENT_DEVICE_DIAGONALS=str(int(args.device_diagonals)),
                                        **{variable: str(extent)}))
                stamp.write_text(digest + "\n")
            streams[key] = dest / "final.prj"
    build_configured_elf(output / "alignment.elf", output / "link", streams, jobs=4)
    (output / "alignment.json").write_text(json.dumps({"device_capture": args.device_capture, "device_diagonals": args.device_diagonals}) + "\n")


if __name__ == "__main__":
    main()
