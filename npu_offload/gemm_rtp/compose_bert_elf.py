r"""Compose BERT's GEMM streams with attention or LayerNorm in one hardware context.

The ELF holds a `gemm` device whose kernels are the design's streams (`gemm:<op>_b<batch>`),
an `fa` device with the attention stream (`fa:attn`), and a `main` device with configure-only
kernels per set in two variants (`main:cfg_<set>_a` / `_b`, alternate them: F-0159). A runner
issues a configure only when the set changes. Built from the kept per-stream projects with
`open_kernels/compose_elf.py`'s pieces.

    source .plans/bert/iron_env.sh   # aiecc and aiebu-asm on PATH
    python npu_offload/gemm_rtp/compose_bert_elf.py --design <dir>/gemm_rtp --attention <dir> --out <dir>

When supplied, attention is copied to the output directory. LayerNorm can also be composed
with only the projection streams for a route with a separate attention context.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "open_kernels"))
import compose_elf as ce  # noqa: E402

CACHE = Path.home() / ".npu" / "cache"


def streams(design: Path, attention: Path | None, norm: dict[int, Path],
            qkv: dict[int, Path]) -> dict[tuple[str, str], Path]:
    meta = json.loads((design / "design.json").read_text(encoding="utf-8"))
    out = {}
    for s in meta.get("streams") or meta["stream_meta"]:
        prj = design / s["elf_project"] if "elf_project" in s else CACHE / s["src"]
        if not (prj / "aie.mlir").is_file():
            raise SystemExit(f"{prj}: missing MLIR project for {s['op']}@b{s['batch']}")
        out[("gemm", f"{s['op']}_b{s['batch']}")] = prj
    if attention:
        out[("fa", "attn")] = attention / "final.prj"
    for batch, directory in sorted(norm.items()):
        name = f"norm_b{batch}"
        out[(name if len(norm) > 1 else "norm", name)] = directory / "final.prj"
    for batch, directory in sorted(qkv.items()):
        name = f"qkv_b{batch}"
        out[(name, name)] = directory / "final.prj"
    for project in out.values():
        if not (project / "aie.mlir").is_file():
            raise SystemExit(f"{project}/aie.mlir is missing")
    return out


def norm_metadata(design: Path, norm: dict[int, Path]) -> dict | None:
    if not norm:
        return None
    meta = json.loads((design / "design.json").read_text(encoding="utf-8"))
    tiers = {s["batch"]: s["M"] for s in meta["streams"] if s["op"] == "qkv"}
    if not meta.get("bert_gate") or norm.keys() != tiers.keys():
        raise SystemExit("LayerNorm requires a gated projection and one graph per batch tier")
    graphs = [json.loads((norm[batch] / "layernorm.json").read_text(encoding="utf-8")) for batch in sorted(norm)]
    columns = graphs[0]["cores_per_column"]
    if columns not in (1, 2):
        raise SystemExit("LayerNorm graph has unsupported core geometry")
    for batch, graph in zip(sorted(norm), graphs):
        if (graph["rows"], graph["width"], graph["cores_per_column"]) != (tiers[batch], 768, columns):
            raise SystemExit(f"LayerNorm graph for batch {batch} has wrong geometry")
    return {"cores_per_column": columns, "tiers": sorted(norm)}


def qkv_metadata(design: Path, qkv: dict[int, Path], norm: dict[int, Path]) -> dict | None:
    meta = json.loads((design / "design.json").read_text(encoding="utf-8"))
    if not qkv:
        if meta.get("bert_attention_head_major"):
            raise SystemExit("head-major attention output projection requires QKV preparation")
        return None
    tiers = {s["batch"]: s["M"] for s in meta["streams"] if s["op"] == "qkv"}
    if qkv.keys() != tiers.keys() or qkv.keys() != norm.keys() or not meta.get("bert_attention_head_major"):
        raise SystemExit("QKV preparation requires LayerNorm and head-major attention output projection")
    layout = "batch,QKV,head,row,channel"
    for batch, directory in qkv.items():
        graph = json.loads((directory / "qkv.json").read_text(encoding="utf-8"))
        expected = {"rows": tiers[batch], "sequence": meta["seq"], "heads": 12,
                    "head_dim": 64, "layout": layout}
        if graph != expected:
            raise SystemExit(f"QKV graph for batch {batch} has wrong geometry or layout")
    return {"layout": layout, "tiers": sorted(qkv)}


def length_kernels(code: bytes, marker: int, capacity: int, directory: Path) -> list[dict]:
    # Control code inside an ELF cannot be patched per request, so each valid length gets its own head.
    words = [int(i) for i in np.nonzero(np.frombuffer(code, np.uint32) == marker)[0]]
    head, tail = ce.split_valid_len(code, words)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "attn.bin").write_bytes(tail)
    out = [{"TXN_ctrl_code_file": str((directory / "attn.bin").resolve()), "id": "attn"}]
    hw = np.frombuffer(head, np.uint32).copy()
    at = [(op[1] + ce.WRITE32_VALUE) // 4 for op in ce.txn_ops(head)]
    for n in range(1, capacity + 1):
        hw[at] = n
        f = directory / f"attn_vl{n}.bin"
        f.write_bytes(hw.tobytes())
        out.append({"TXN_ctrl_code_file": str(f.resolve()), "id": f"attn_vl{n}"})
    return out


def build(design: Path, attention: Path | None, out_dir: Path, jobs: int = 6,
          layernorm: dict[int, Path] | None = None, prepare: dict[int, Path] | None = None) -> dict:
    norm = layernorm or {}
    qkv = prepare or {}
    norm_info = norm_metadata(design, norm)
    qkv_info = qkv_metadata(design, qkv, norm)
    out_dir.mkdir(parents=True, exist_ok=True)
    if attention:
        for name in ("attention.json", "final.xclbin", "insts.bin"):
            shutil.copy2(attention / name, out_dir / name)
    out = out_dir / "full.elf"
    prjs = streams(design, attention, norm, qkv)
    sets = list(dict.fromkeys(s for s, _ in prjs))
    first = {s: next(n for (k, n) in prjs if k == s) for s in sets}
    work = out_dir / "build"
    cfg_text = ce.module_text([ce.device_text(prjs[(s, first[s])], s, first[s]) for s in sets], sets)
    cfg_objs = list({o.name: o for s in sets for o in ce._objs(prjs[(s, first[s])])}.values())

    def one(key):
        s, n = key
        return key, ce._aiecc(work / s / n, ce.module_text([ce.device_text(prjs[key], s, n)], [s]),
                              ce._objs(prjs[key]))

    with ThreadPoolExecutor(jobs) as ex:
        cfg_f = ex.submit(ce._aiecc, work / "_config", cfg_text, cfg_objs)
        built = dict(ex.map(one, prjs))
        cfg_prj = cfg_f.result()

    cfg = json.loads((cfg_prj / "full_elf_config.json").read_text())
    kernels = {k["name"]: k for k in cfg["xrt-kernels"]}
    pdis = kernels["main"]["PDIs"]
    empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
    if len(empties) != 2:
        raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
    cfg_dir = work / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_inst = []
    for s in sets:
        a, b = ce.cfg_variants((cfg_prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)
        for name, code in ((f"cfg_{s}_a", a), (f"cfg_{s}_b", b)):
            f = cfg_dir / f"{name}.bin"
            f.write_bytes(code)
            cfg_inst.append({"TXN_ctrl_code_file": str(f.resolve()), "id": name})
    out_kernels = [{"name": "main", "PDIs": pdis, "arguments": kernels["main"]["arguments"], "instance": cfg_inst}]
    attn = json.loads((attention / "attention.json").read_text(encoding="utf-8")) if attention else None
    for s in sets:
        names = [n for (k, n) in prjs if k == s]
        inst = [{"TXN_ctrl_code_file": str((built[(s, n)] / f"npu_insts_full_elf_{s}_{n}.bin").resolve()), "id": n}
                for n in names if s != "fa"]
        if s == "fa":
            inst += length_kernels((built[("fa", "attn")] / "npu_insts_full_elf_fa_attn.bin").read_bytes(),
                                   int(attn["length_marker"]), int(attn["sequence"]), work / "vl")
        n_args = max(ce.arg_count(prjs[(s, n)]) for n in names)
        out_kernels.append({"name": s, "PDIs": pdis, "instance": inst,
                            "arguments": [{"name": f"arg_{i}", "offset": hex(8 * i), "type": "char *"}
                                          for i in range(n_args)]})
    cfg_json = work / "full_elf_config.json"
    cfg_json.write_text(json.dumps({"xrt-kernels": out_kernels}, indent=2))
    r = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(cfg_json), "-o", str(out)],
                       capture_output=True, text=True)
    if r.returncode or not out.is_file():
        raise SystemExit(f"aiebu-asm failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    meta = {"elf": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "design": str(design),
            "kernels": {s: [n for (k, n) in prjs if k == s] for s in sets},
            "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in sets}}
    if attn:
        meta.update(attention=str(attention), attention_capacity=int(attn["sequence"]),
                    valid_length_head="fa:attn_vl{n}")
    if norm_info:
        if len(norm) > 1:
            norm_info["per_batch_config"] = True
        meta["layernorm"] = norm_info
    if qkv_info:
        meta["qkv_prepare"] = qkv_info
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design", type=Path, required=True, help="a gemm_rtp design directory")
    ap.add_argument("--attention", type=Path, help="an exported attention directory with final.prj")
    ap.add_argument("--layernorm", action="append", default=[], metavar="BATCH=DIR",
                    help="an exported LayerNorm graph for one projection batch tier")
    ap.add_argument("--qkv", action="append", default=[], metavar="BATCH=DIR",
                    help="an exported QKV preparation graph for one projection batch tier")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if not a.attention and not a.layernorm:
        ap.error("provide --attention or --layernorm")
    def batch_graphs(items, operation):
        graphs = {}
        for item in items:
            batch, sep, path = item.partition("=")
            if not sep or not batch.isdecimal() or int(batch) <= 0 or int(batch) in graphs or not path:
                ap.error(f"invalid {operation} batch and directory: {item}")
            graphs[int(batch)] = Path(path).resolve()
        return graphs

    meta = build(a.design.resolve(), a.attention.resolve() if a.attention else None, a.out.resolve(), a.jobs,
                 batch_graphs(a.layernorm, "LayerNorm"), batch_graphs(a.qkv, "QKV"))
    print(json.dumps({k: meta[k] for k in ("elf", "sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
