"""Export independently dispatchable streams for the Whisper decoder-layer experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from geometry import PROJECTIONS, STAGES

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
sys.path.insert(0, str(KERNELS))
from export_whisper_kernels import xclbin_identical_mod_uuid  # noqa: E402


def build(output, name, placement, step, **knobs):
    destination = output / name
    env = dict(os.environ, WHISPER_LAYER_PLACEMENT=placement, WHISPER_LAYER_STAGE=step, **knobs)
    command = [sys.executable, str(KERNELS / "build_design.py"), str(HERE / "layer.py"), str(destination)]
    process = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    print(process.stdout, end="", flush=True)


def compare_images(control, variants):
    reference = control.read_bytes()
    static = control.parent / "final.prj/cdo_main"
    artifacts = {path.name: path.read_bytes() for path in static.glob("*.bin")}
    if not artifacts:
        raise RuntimeError(f"{control}: no static configuration binaries")
    for variant in variants:
        same, detail = xclbin_identical_mod_uuid(reference, variant.read_bytes())
        if not same:
            raise RuntimeError(f"{variant}: static image differs from {control}: {detail}")
        other = variant.parent / "final.prj/cdo_main"
        for name, data in artifacts.items():
            if (other / name).read_bytes() != data:
                raise RuntimeError(f"{variant}: {name} differs from {control}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    build(output, "shared", "shared", "layer")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = []
        for name in STAGES:
            tasks.append(pool.submit(build, output, f"shared-{name}", "shared", name))
            placement = "projection" if name in PROJECTIONS else "attention"
            tasks.append(pool.submit(build, output, f"separate-{name}", placement, name))
        for task in tasks:
            try:
                task.result()
            except subprocess.CalledProcessError as e:
                raise RuntimeError(e.stdout + e.stderr) from e

    def image(name):
        return output / name / "final.xclbin"

    compare_images(image("shared"), (image(f"shared-{op}") for op in STAGES))
    compare_images(image("separate-qkv"), (image(f"separate-{op}") for op in PROJECTIONS))
    compare_images(image("separate-self"), [image("separate-cross")])
    print("Shared and separate instruction streams matched their static images.", flush=True)


if __name__ == "__main__":
    main()
