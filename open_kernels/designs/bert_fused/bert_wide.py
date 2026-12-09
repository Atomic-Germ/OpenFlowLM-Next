"""Fused BERT encoder of width 768: 16 cores with their north neighbours' memory, 128 tokens; see README.md (2026-11-29)."""
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, InOut, Out, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent))
from ironutil import Pipeline, include_dirs  # noqa: E402

LAYERS = int(os.environ.get('BERT_FUSED_LAYERS', '12'))
STUB = {s for s in os.environ.get('BERT_FUSED_STUB', '').split(',') if s}
BDEPTH = int(os.environ.get('BERT_FUSED_BDEPTH', '2'))
DEFS = [s for s in os.environ.get('BERT_FUSED_DEFS', '').split(',') if s]
D = int(os.environ.get('BERT_FUSED_WIDTH', '768'))
HEADS = D // 64
ROPE = int(os.environ.get('BERT_FUSED_ROPE', '0'))    # rotary positions on Q and K (Nomic, GTE)
GATE = int(os.environ.get('BERT_FUSED_GATE', '0'))    # gated FFN: 1 = SiLU gate (Nomic), 2 = GELU gate (GTE)
ESZ = 8192          # an element pair: one 8-channel packet, or two K/V elements
HSZ = ESZ // 2      # stream element
HEAD = 1152         # bert_wide.h kHeadBytes
OSZ = HEADS * HEAD     # core output packet: 12 heads' K/V, or part of the final states
STACK = int(os.environ.get('BERT_FUSED_STACK', '0x900'), 0)
NC = 8
CORES = 2 * NC      # compute cores: rows 2 and 4 of each column; rows 3 and 5 lend their memory
PROJECTION = D // 8 + (D == 1024)                 # element pairs of a projection: one packet of 8 output channels each
QKV = 3 * PROJECTION
ATTENTION = HEADS * 4               # element pairs of a layer's K/V: 8 elements of 2 cores a head
ELEMS = (16 if GATE else 12) * PROJECTION + 2   # weight pairs a layer: Q K V O, LayerNorm, the FFN groups, LayerNorm
PREAMBLE = 2 + D // 32 + 4 * ROPE   # mask, the half's input states, rotary tables, the input LayerNorm (bw_pre)
STEPS = ELEMS + ATTENTION           # bw_step calls a layer
KV_STEPS = 2 * PROJECTION + 2       # steps a core holds its output packet: K, V and two Q steps
STATE = D * 8 * 4                   # a core's states in bytes


@iron.jit(aiecc_flags=['--dynamic-objFifos', '--alloc-scheme=basic-sequential'])
def encoder(wts: In, mask: In, x: In, kv: InOut, out: Out, *, depth: CompileTime[int], srchash: CompileTime[int]):
    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(OSZ,), np.dtype[np.uint8]]
    X = np.ndarray[(D * 8,), np.dtype[np.float32]]
    P = np.ndarray[(1024,), np.dtype[np.float32]]
    Q = np.ndarray[(D * 8,), np.dtype[bfloat16]]
    AQ = np.ndarray[(D * 16,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    B = np.ndarray[(1024,), np.dtype[bfloat16]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    # bert_wide.h aux: the width-1024 cache, the rotary table and parked chunks, the gate's activations.
    PC = np.ndarray[(max(64, 6144 * (D == 1024) + 5120 * ROPE + D * 16 * (GATE > 0)),), np.dtype[np.uint8]]
    i32 = np.int32

    def kernel(name, args):
        return ExternalFunction(name, source_file=str(ROOT / f'{name}.cc'), arg_types=args,
                                include_dirs=[str(ROOT)] + include_dirs(),
                                compile_flags=[f'-DBW_D={D}', f'-DBW_HEADS={HEADS}', f'-DBW_ROPE={ROPE}', f'-DBW_GATE={GATE}']
                                + (['-DBF_STUB'] if STUB & {'all', name[3:]} else [])
                                + [f'-D{m}' for m in DEFS])
    pre = kernel('bw_pre', [H, H, X, B, ST, PC, i32])
    step = kernel('bw_step', [H, H, X, Q, P, ML, B, AQ, PAT, O, ST, PC])
    xo = kernel('bw_out', [X, O, i32])
    streams = [(ObjectFifo(H, name=f'stream_a{s}', depth=BDEPTH), ObjectFifo(H, name=f'stream_b{s}', depth=BDEPTH))
               for s in range(2)]
    outputs, workers = [], []

    def make_body(core):
        def body(ca, cb, oy, xv, q, par, aq, pat, ml, bias, st, pc, pref, stepf, outf):
            for _ in range_(PREAMBLE):
                a = ca.acquire(1); b = cb.acquire(1); pref(a, b, xv, bias, st, pc, core); ca.release(1); cb.release(1)
            for _ in range_(depth):
                # K, V and two Q steps hold the output packet; K and V then cross the cores while Q computes.
                dest = oy.acquire(1)
                for _ in range_(KV_STEPS):
                    a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, bias, aq, pat, dest, st, pc); ca.release(1); cb.release(1)
                oy.release(1)
                for _ in range_(STEPS - KV_STEPS):
                    a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, bias, aq, pat, dest, st, pc); ca.release(1); cb.release(1)
            dest = oy.acquire(1); outf(xv, dest, 0); oy.release(1)
            dest = oy.acquire(1); outf(xv, dest, 1); oy.release(1)
        return body

    for c in range(NC):
        for part in range(2):
            row = 2 + 2 * part
            lend = Tile(c, row + 1)      # the north neighbour has no worker: its data memory holds the larger buffers
            fo = ObjectFifo(O, name=f'y{c}_{part}', depth=1)
            outputs.append(fo.cons(tile=Tile(c, 0)))
            sa, sb = streams[c // 4]
            args = [sa.cons(), sb.cons(), fo.prod(),
                    Buffer(X, tile=lend), Buffer(Q), Buffer(P, tile=lend), Buffer(AQ, tile=lend), Buffer(PAT, tile=lend),
                    Buffer(ML, tile=lend), Buffer(B), Buffer(ST, initial_value=np.zeros(16, np.int32)), Buffer(PC, tile=lend),
                    pre, step, xo]
            workers.append(Worker(make_body(2 * c + part), fn_args=args, tile=Tile(c, row), stack_size=STACK))

    WT = (1 + depth * ELEMS) * ESZ   # the input LayerNorm's pair, then the layers
    KV = HEADS * 8 * 4096            # K/V: [head][element][2 cores][2048]
    XO = 2 * CORES * OSZ             # final states: [half][core][OSZ]
    XB = CORES * STATE
    MB = ESZ + ROPE * CORES * HSZ    # the segment IDs' pair, then a rotary table of 4096 bytes a core

    def halves(total, offset, n, half):
        """n 4096-byte halves of consecutive 8192-byte pairs from offset: half 0 (stream A) or 1 (B)."""
        return TensorAccessPattern((1, total), offset + half * HSZ, [1, 1, n, HSZ], [0, 0, ESZ, 1])

    def column(total, offset, size):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, size], [0, 0, 0, 1])

    def sequence(w, m, xs, scratch, o, pa0, pb0, pa1, pb1, outs):
        eps = ((pa0, pb0), (pa1, pb1))      # each half's two streams
        pipe = Pipeline(inflight=3)
        for s in range(2):
            for h, ep in enumerate(eps[s]):
                pipe.fill(ep, m, halves(MB, 0, 1, h))
                pipe.fill(ep, xs, halves(XB, s * (XB // 2), XB // 2 // ESZ, h))
                if ROPE:
                    pipe.fill(ep, m, halves(MB, ESZ + s * 4 * ESZ, 4, h))
                pipe.fill(ep, w, halves(WT, 0, 1, h))
        for layer in range(depth):
            base = (1 + layer * ELEMS) * ESZ
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, base, QKV, h))
            tk = TaskGroup()
            for n in range(CORES):
                # Core n fills place n % 2 of element (head, n // 2): each head's 1152 bytes into 2048.
                outs[n].drain(scratch, tap=TensorAccessPattern(
                    (1, KV), n * 2048, [1, 1, HEADS, HEAD], [0, 0, 8 * 4096, 1]), wait=True, group=tk)
            tk.finish()
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, scratch, halves(KV, 0, ATTENTION, h))
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, base + QKV * ESZ, ELEMS - QKV, h))
        to = TaskGroup()
        for n in range(CORES):
            for half in range(2):
                outs[n].drain(o, tap=column(XO, (half * CORES + n) * OSZ, OSZ), wait=True, group=to)
        to.finish()
        pipe.finish()

    rt = Runtime(sequence, [np.ndarray[(WT,), np.dtype[np.uint8]], np.ndarray[(MB,), np.dtype[np.uint8]],
                            np.ndarray[(XB,), np.dtype[np.uint8]],
                            np.ndarray[(KV,), np.dtype[np.uint8]], np.ndarray[(XO,), np.dtype[np.uint8]],
                            streams[0][0].prod(tile=Tile(0, 0)), streams[0][1].prod(tile=Tile(1, 0)),
                            streams[1][0].prod(tile=Tile(4, 0)), streams[1][1].prod(tile=Tile(5, 0)), outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = encoder
SOURCES = ['bert_wide.h', 'silu_lut.h' if GATE == 1 else 'gelu_lut.h', 'bert_wide.py', '../../include/vecmath.h'] + sorted(p.name for p in ROOT.glob('bw_*.cc'))
SPECIALIZE = {'depth': LAYERS, 'srchash': int(hashlib.sha256(b''.join(
    (ROOT / name).read_bytes() for name in SOURCES) + f'{sorted(STUB)}{BDEPTH}{DEFS}{STACK}{D}{ROPE}{GATE}'.encode()).hexdigest()[:8], 16)}
