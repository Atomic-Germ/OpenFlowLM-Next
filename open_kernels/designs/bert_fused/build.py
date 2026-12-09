"""Compile the fused BERT encoder into build/ (six layers) or build_<tag>/; see README.md (2026-11-29)."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--slots', type=int, default=1, help='256-token slots a dispatch; 2 builds bert_slots.py (512 tokens)')
    p.add_argument('--wide', action='store_true', help='build bert_wide.py: width 768 or 1024, 128 tokens a dispatch')
    p.add_argument('--width', type=int, choices=(768, 1024), default=768, help='width of a --wide build')
    p.add_argument('--rope', action='store_true', help='rotary positions on Q and K (wide builds)')
    p.add_argument('--gate', choices=('silu', 'gelu'), help='gated FFN with this gate activation (wide builds)')
    p.add_argument('--stub', default='', help="'all', or comma-separated kernels (pre,step,out) that return immediately")
    p.add_argument('--bdepth', type=int, choices=(1, 2, 3), default=2, help='Broadcast FIFO depth')
    p.add_argument('--defs', default='', help='Comma-separated kernel macros')
    p.add_argument('--export', type=Path, help='also copy the graph to DIR/bert_fused/, the design folder of the embedding worker')
    a = p.parse_args()
    os.environ.update(BERT_FUSED_LAYERS=str(a.layers), BERT_FUSED_STUB=a.stub, BERT_FUSED_BDEPTH=str(a.bdepth),
                      BERT_FUSED_DEFS=a.defs, BERT_FUSED_SLOTS=str(a.slots), BERT_FUSED_WIDTH=str(a.width),
                      BERT_FUSED_ROPE=str(int(a.rope)), BERT_FUSED_GATE=str({None: 0, 'silu': 1, 'gelu': 2}[a.gate]))
    packager = os.environ.get('AIE_XCLBINUTIL') or shutil.which('xclbinutil')
    if not packager:
        raise RuntimeError('Set AIE_XCLBINUTIL or put xclbinutil on PATH')
    os.environ['AIE_XCLBINUTIL'] = str(packager)
    import aie.iron as iron
    from aie.iron.device import from_name
    iron.set_current_device(from_name('npu2', n_cols=8))
    if a.wide and a.slots > 1:
        import bert_wide_slots as d
    elif a.wide:
        import bert_wide as d
    elif a.slots > 1:
        import bert_slots as d
    else:
        import bert_design as d
    # Keep failed compiler products for diagnosing the 16 KiB core budget.
    import aie.utils.compile.jit.compilabledesign as compiler_module
    compiler_module._cleanup_failed_compilation = lambda path: None
    tag = ((f'W{a.width}_' if a.wide else '') + ('rope_' if a.rope else '') + (f'{a.gate}_' if a.gate else '') + (f'S{a.slots}_' if a.slots > 1 else '') + f'L{a.layers}_d{a.bdepth}' + ''.join('_' + m.replace('=', '').lower() for m in a.defs.split(',') if m)
           + (f"_stub-{a.stub.replace(',', '+')}" if a.stub else ''))
    out = ROOT / ('build' if tag == 'L6_d2' else f'build_{tag}')
    out.mkdir(exist_ok=True)
    work = (out / 'final.prj').resolve()
    if work.exists():
        shutil.rmtree(work)
    start = time.perf_counter()
    d.DESIGN.specialize(**d.SPECIALIZE).compile(xclbin_path=str(out / 'final.xclbin'), inst_path=str(out / 'insts.bin'))
    size_tool = Path(os.environ['PEANO_INSTALL_DIR']) / ('bin/llvm-size.exe' if os.name == 'nt' else 'bin/llvm-size')
    sections = subprocess.check_output([str(size_tool), '-A', str(work / 'elfs_main_core_0_2/elfs_main_core_0_2.elf')], text=True)
    size = {name: int(value) for name, value in re.findall(r'^\.(text|data|bss|rodata\S*)\s+(\d+)', sections, re.MULTILINE)}
    report = {'tag': tag, 'stub': a.stub, 'broadcast_depth': a.bdepth, 'defs': [m for m in a.defs.split(',') if m],
              'layers': a.layers, 'slots': a.slots, 'width': a.width if a.wide else 384,
              'rope': a.rope, 'gate': a.gate,
              'tokens': (128 if a.wide else 256) * a.slots, 'cores': 16 if a.wide else 32, 'element_bytes': d.ESZ,
              'elements_per_layer': d.ELEMS, 'weight_bytes': (1 + a.layers * d.ELEMS) * d.ESZ,
              'kv_bytes': (a.width // 64 if a.wide else 12) * a.slots * 8 * 4096,
              'out_bytes': 2 * (16 if a.wide else 32) * d.OSZ,
              'x_bytes': (a.width if a.wide else 768) * 512 if a.slots == 1 else a.slots * (16 if a.wide else 32) * d.CORE,
              'program_text_bytes': size.get('text'), 'sections': size, 'stack_bytes_per_core': d.STACK,
              'mlir_aie': importlib.metadata.version('mlir_aie'), 'llvm_aie': importlib.metadata.version('llvm-aie'),
              'source_sha256': {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in d.SOURCES},
              'artifact_sha256': {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ('final.xclbin', 'insts.bin')},
              'build_seconds': time.perf_counter() - start}
    (out / 'build.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if a.export:
        target = a.export / 'bert_fused'
        target.mkdir(parents=True, exist_ok=True)
        for name in ('final.xclbin', 'insts.bin'):
            shutil.copyfile(out / name, target / name)
        shutil.copyfile(out / 'build.json', target / 'design.json')


if __name__ == '__main__':
    main()
