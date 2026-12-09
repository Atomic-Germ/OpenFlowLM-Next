r"""One hardware context for Inkling 2's prefill streams: a full ELF with the kernel sets a prefill visit runs.

A visit launches on four images in turn (dense input, near attention, dense output, experts), and a full-attention
visit on the older-key image as well. As xclbin contexts each entry costs about 4 ms on Strix Halo under Linux,
whatever the image's size; as sets of one ELF a set change is a configure-only kernel of 0.6-1.4 ms (register
writes in the control code, `aiecc --expand-load-pdis`). The steps are those of `open_kernels/compose_elf.py`,
which explains them: one configuration build with every set's device and a `main` device of `cfg_<set>`
sequences, one build a stream for its control code, then `aiebu-asm -t aie2_config`. The loop controller streams
stay out: the engine runs the controllers on the host, and their device route is a test switch.

    python inkling2_prefill_elf.py --build-dir <export builds> --bundle <bundle dir> [--jobs 6]

writes `<bundle>/prefill.elf` and the manifest's `prefill_elf` entry:

    {"format": "inkling2-prefill-elf-v1", "file": "prefill.elf",
     "streams": {"<instruction file of the bundle>": "<set>:<kernel>"},
     "configure": {"<set>": ["main:cfg_<set>_a", "main:cfg_<set>_b"]}}

The engine runs a stream named there as that ELF kernel (buffer arguments from 0) and issues the set's configure
kernel when the set changes, alternating the two variants (compose_elf.cfg_variants). It keeps every run of an ELF
kernel for the context's life and binds its arguments again: destroying a completed run after a later one was made
hung a later launch (inkling2_npu.cpp, ElfSets). The expert legs are the slot-argument builds
(`prefill-<quant>-<leg>-slots`, INKLING2_COMPACT_SLOT_WEIGHTS=1): a slot's weights are an argument of their own,
because an ELF kernel's control code cannot be rewritten from launch to launch. The bundle keeps its xclbin images
and instruction streams; a reader without ELF support ignores the entry.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compose_elf as ce  # noqa: E402

FORMAT = "inkling2-prefill-elf-v1"
# set -> (build directory under the export builds, the bundle's instruction file it stands for)
SETS = {
    "dense": (("dense-bfp16-fused", "dense-bfp16-fused.bin"), ("dense-bfp16-query", "dense-bfp16-query.bin"),
              ("dense-bfp16-kv", "dense-bfp16-kv.bin"), ("dense-bfp16-output", "dense-bfp16-output.bin")),
    "near": (("near-attention", "near-attention.bin"),
             *((f"near-attention-{c}", f"near-attention-{c}.bin") for c in (16, 32, 48, 64))),
    "xiq4": (("prefill-iq4-up-slots", "prefill-iq4-up.bin"), ("prefill-iq4-down-slots", "prefill-iq4-down.bin")),
    "xq8": (("prefill-q8-up-slots", "prefill-q8-up.bin"), ("prefill-q8-down-slots", "prefill-q8-down.bin")),
    "wide": (("wide-old-attention-4096", "wide-old-attention-4096.bin"),
             ("wide-old-attention-16384", "wide-old-attention-16384.bin")),
}
# Sets a bundle may lack (their builds are options of the export), and streams a set may lack.
OPTIONAL = ("wide",)


def kernel_name(build: str) -> str:
    return build.replace("-", "_")


def set_device(prj: Path, kset: str, stream: str, staging: Path) -> tuple[str, list[Path]]:
    """The stream's device for the composed module, and its kernel objects under names of its set: two sets may
    link an object of the same name and different contents (the IQ4_NL and Q8_0 builds of one kernel file)."""
    text = ce.device_text(prj, kset, stream)
    staging.mkdir(parents=True, exist_ok=True)
    objs = []
    for obj in ce._objs(prj):
        if f'"{obj.name}"' not in text:
            continue  # built beside the design and not linked by it
        renamed = staging / f"{kset}__{obj.name}"
        if not renamed.is_file() or renamed.read_bytes() != obj.read_bytes():
            renamed.write_bytes(obj.read_bytes())
        text = text.replace(f'"{obj.name}"', f'"{renamed.name}"')
        objs.append(renamed)
    return text, objs


def compose(build_dir: Path, bundle: Path, jobs: int = 6, log=print) -> dict:
    """Builds <bundle>/prefill.elf from the stream builds and returns the manifest's `prefill_elf` entry."""
    chosen = {s: streams for s, streams in SETS.items()
              if s not in OPTIONAL or all((bundle / instruction).is_file() for _, instruction in streams)}
    # The short near attention streams only when the bundle carries them.
    chosen["near"] = tuple(st for st in chosen["near"] if (bundle / st[1]).is_file())
    prjs = {(s, kernel_name(b)): build_dir / b / "final.prj" for s, streams in chosen.items() for b, _ in streams}
    for key, prj in prjs.items():
        if not (prj / "aie.mlir").is_file():
            raise SystemExit(f"{prj / 'aie.mlir'} is missing: build stream {key[1]} of set {key[0]}")
    work = build_dir / "prefill-elf"
    sets = list(chosen)
    first = {s: kernel_name(SETS[s][0][0]) for s in sets}
    devices = {key: set_device(prj, key[0], key[1], work / "_objects") for key, prj in prjs.items()}
    cfg_text = ce.module_text([devices[(s, first[s])][0] for s in sets], sets)
    cfg_objs = {obj.name: obj for s in sets for obj in devices[(s, first[s])][1]}

    def one(key):
        text, objs = devices[key]
        return key, ce._aiecc(work / key[0] / key[1], ce.module_text([text], [key[0]]), objs)

    with ThreadPoolExecutor(jobs) as pool:
        cfg_future = pool.submit(ce._aiecc, work / "_config", cfg_text, sorted(cfg_objs.values()))
        built = dict(pool.map(one, prjs))
        cfg_prj = cfg_future.result()
    cfg = json.loads((cfg_prj / "full_elf_config.json").read_text())
    kernels = {k["name"]: k for k in cfg["xrt-kernels"]}
    if set(kernels) != {"main", *sets}:
        raise SystemExit(f"the configuration build has kernels {sorted(kernels)}, expected main and {sets}")
    pdis = kernels["main"]["PDIs"]
    empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
    if len(empties) != 2:
        raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
    cfg_dir = work / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    instances = []
    for s in sets:
        for name, code in zip((f"cfg_{s}_a", f"cfg_{s}_b"),
                              ce.cfg_variants((cfg_prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)):
            (cfg_dir / f"{name}.bin").write_bytes(code)
            instances.append({"TXN_ctrl_code_file": str((cfg_dir / f"{name}.bin").resolve()), "id": name})

    def arguments(count):
        return [{"name": f"arg_{i}", "offset": hex(8 * i), "type": "char *"} for i in range(count)]

    out = [{"name": "main", "PDIs": pdis, "arguments": kernels["main"]["arguments"], "instance": instances}]
    streams = {}
    for s in sets:
        inst = []
        for build, instruction in SETS[s]:
            n = kernel_name(build)
            code = built[(s, n)] / f"npu_insts_full_elf_{s}_{n}.bin"
            if not code.is_file():
                raise SystemExit(f"{code} is missing")
            inst.append({"TXN_ctrl_code_file": str(code.resolve()), "id": n})
            streams[instruction] = f"{s}:{n}"
        count = max(ce.arg_count(prjs[(s, kernel_name(b))]) for b, _ in SETS[s])
        out.append({"name": s, "PDIs": pdis, "arguments": arguments(count), "instance": inst})
    config = work / "full_elf_config.json"
    config.write_text(json.dumps({"xrt-kernels": out}, indent=2))
    elf = bundle / "prefill.elf"
    tmp = bundle / "prefill.elf.tmp"
    run = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(config), "-o", str(tmp)],
                         capture_output=True, text=True)
    if run.returncode or not tmp.is_file():
        raise SystemExit(f"aiebu-asm failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    tmp.replace(elf)
    log(f"{elf} ({elf.stat().st_size / 2**20:.1f} MiB): {len(streams)} streams in {len(sets)} sets")
    return {"format": FORMAT, "file": elf.name, "streams": streams,
            "configure": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in sets}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", required=True, type=Path, help="the export's stream builds")
    parser.add_argument("--bundle", required=True, type=Path, help="a packaged bundle: gets prefill.elf and its manifest entry")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    manifest_path = args.bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["prefill_elf"] = compose(args.build_dir.resolve(), args.bundle.resolve(), args.jobs)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
