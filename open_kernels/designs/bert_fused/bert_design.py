"""Fused BERT encoder (width 384, int8 weights), every layer in one 32-core dispatch; see README.md (2026-11-29)."""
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

LAYERS = int(os.environ.get('BERT_FUSED_LAYERS', '6'))
STUB = {s for s in os.environ.get('BERT_FUSED_STUB', '').split(',') if s}
BDEPTH = int(os.environ.get('BERT_FUSED_BDEPTH', '2'))
DEFS = [s for s in os.environ.get('BERT_FUSED_DEFS', '').split(',') if s]
ESZ = 8192          # a layer element: two packets, one on each stream
HSZ = ESZ // 2      # stream element
HEAD = 576          # bert_fused.h kHeadBytes
OSZ = 12 * HEAD     # core output packet: 12 heads' K/V, or half the final states
STACK = int(os.environ.get('BERT_FUSED_STACK', '0x900'), 0)
NC, NR = 8, 4
PROJECTION = 24     # element pairs of a 384 x 384 projection (48 packets of 8 output channels)
QKV = 3 * PROJECTION
ATTENTION = 12 * 4  # element pairs of a layer's K/V: 12 heads, 8 elements of 4 cores each
ELEMS = 4 * PROJECTION + 1 + 8 * PROJECTION + 1   # weight elements a layer: Q K V O, LayerNorm, FFN, LayerNorm
PREAMBLE = 26       # mask, the half's input states in 24 pairs, the input LayerNorm (bf_pre)
STEPS = ELEMS + ATTENTION   # bf_step calls a layer
KV_STEPS = 2 * PROJECTION + 2   # steps a core holds its output packet: K, V and two Q steps


@iron.jit(aiecc_flags=['--dynamic-objFifos', '--alloc-scheme=basic-sequential'])
def encoder(wts: In, mask: In, x: In, kv: InOut, out: Out, *, depth: CompileTime[int], srchash: CompileTime[int]):
    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(OSZ,), np.dtype[np.uint8]]
    OC = np.ndarray[(NR // 2 * OSZ,), np.dtype[np.uint8]]
    X = np.ndarray[(3072,), np.dtype[np.float32]]
    P = np.ndarray[(768,), np.dtype[np.float32]]
    Q = np.ndarray[(3072,), np.dtype[bfloat16]]
    AQ = np.ndarray[(6144,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    B = np.ndarray[(2048,), np.dtype[bfloat16]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    i32 = np.int32

    def kernel(name, args):
        return ExternalFunction(name, source_file=str(ROOT / f'{name}.cc'), arg_types=args,
                                include_dirs=[str(ROOT)] + include_dirs(),
                                compile_flags=(['-DBF_STUB'] if STUB & {'all', name[3:]} else []) + [f'-D{m}' for m in DEFS])
    pre = kernel('bf_pre', [H, H, X, B, ST, i32])
    step = kernel('bf_step', [H, H, X, Q, P, ML, B, AQ, PAT, O, ST])
    xo = kernel('bf_out', [X, O, i32])
    streams = [(ObjectFifo(H, name=f'stream_a{s}', depth=BDEPTH), ObjectFifo(H, name=f'stream_b{s}', depth=BDEPTH))
               for s in range(2)]
    outputs, workers = [], []

    def make_body(core):
        def body(ca, cb, oy, xv, q, par, aq, pat, ml, bias, st, pref, stepf, outf):
            for _ in range_(PREAMBLE):
                a = ca.acquire(1); b = cb.acquire(1); pref(a, b, xv, bias, st, core); ca.release(1); cb.release(1)
            # Constant loop counts are preserved by dynamic FIFO lowering.
            for _ in range_(depth):
                # K, V and two Q steps hold the output packet; K and V then cross the cores while Q computes.
                dest = oy.acquire(1)
                for _ in range_(KV_STEPS):
                    a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, bias, aq, pat, dest, st); ca.release(1); cb.release(1)
                oy.release(1)
                # The rest of the layer, which never writes the packet: dest only fills the argument.
                for _ in range_(STEPS - KV_STEPS):
                    a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, bias, aq, pat, dest, st); ca.release(1); cb.release(1)
            # The final states, in two packets.
            dest = oy.acquire(1); outf(xv, dest, 0); oy.release(1)
            dest = oy.acquire(1); outf(xv, dest, 1); oy.release(1)
        return body

    for c in range(NC):
        # Rows 0-1 and rows 2-3 leave on separate shim channels (outputs[2c + part]): the K/V drain twice as fast.
        outs = []
        for part in range(2):
            fo = ObjectFifo(OC, name=f'yo{c}_{part}', depth=1)
            outs += fo.prod().join([r * OSZ for r in range(NR // 2)], tile=Tile(c, 1), obj_types=[O] * (NR // 2),
                                   names=[f'y{c}_{2 * part + r}' for r in range(NR // 2)], depths=[1] * (NR // 2))
            outputs.append(fo.cons(tile=Tile(c, 0)))
        for r in range(NR):
            sa, sb = streams[c // 4]
            args = [sa.cons(), sb.cons(), outs[r].prod(),
                    Buffer(X), Buffer(Q), Buffer(P), Buffer(AQ), Buffer(PAT), Buffer(ML), Buffer(B),
                    Buffer(ST, initial_value=np.zeros(16, np.int32)), pre, step, xo]
            workers.append(Worker(make_body(c * NR + r), fn_args=args, tile=Tile(c, 2 + r), stack_size=STACK))

    WT = (1 + depth * ELEMS) * ESZ   # the input LayerNorm's element, then the layers
    KV = 12 * 8 * 4096               # K/V: [head][element][4 cores][1024]
    XO = 2 * NC * NR * OSZ           # final states: [half][column][4 cores][OSZ]
    XB = 256 * 384 * 4

    def halves(total, offset, n, half):
        """n 4096-byte halves of consecutive 8192-byte elements from offset: half 0 (stream A) or 1 (B)."""
        return TensorAccessPattern((1, total), offset + half * HSZ, [1, 1, n, HSZ], [0, 0, ESZ, 1])

    def column(total, offset, size):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, size], [0, 0, 0, 1])

    def sequence(w, m, xs, scratch, o, pa0, pb0, pa1, pb1, outs):
        eps = ((pa0, pb0), (pa1, pb1))      # each half's two streams
        pipe = Pipeline(inflight=3)
        for s in range(2):
            for h, ep in enumerate(eps[s]):
                pipe.fill(ep, m, halves(ESZ, 0, 1, h))
                pipe.fill(ep, xs, halves(XB, s * (XB // 2), XB // 2 // ESZ, h))
                pipe.fill(ep, w, halves(WT, 0, 1, h))
        for layer in range(depth):
            base = (1 + layer * ELEMS) * ESZ
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, base, QKV, h))
            tk = TaskGroup()
            for c in range(NC):
                for part in range(2):
                    # Column c fills element (head, c): each head's 576 bytes into its 1024-byte place.
                    outs[2 * c + part].drain(scratch, tap=TensorAccessPattern(
                        (1, KV), c * 4096 + part * 2048, [1, NR // 2, 12, HEAD], [0, 1024, 8 * 4096, 1]),
                        wait=True, group=tk)
            tk.finish()
            # The K/V, elements (head, 2k) on stream A and (head, 2k + 1) on stream B.
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, scratch, halves(KV, 0, ATTENTION, h))
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, base + QKV * ESZ, ELEMS - QKV, h))
        to = TaskGroup()
        for c in range(NC):
            for half in range(2):
                for part in range(2):
                    outs[2 * c + part].drain(o, tap=column(XO, (half * NC + c) * NR * OSZ + part * (NR // 2) * OSZ, (NR // 2) * OSZ),
                                             wait=True, group=to)
        to.finish()
        pipe.finish()

    rt = Runtime(sequence, [np.ndarray[(WT,), np.dtype[np.uint8]], np.ndarray[(ESZ,), np.dtype[np.uint8]],
                            np.ndarray[(XB,), np.dtype[np.uint8]],
                            np.ndarray[(KV,), np.dtype[np.uint8]], np.ndarray[(XO,), np.dtype[np.uint8]],
                            streams[0][0].prod(tile=Tile(0, 0)), streams[0][1].prod(tile=Tile(1, 0)),
                            streams[1][0].prod(tile=Tile(4, 0)), streams[1][1].prod(tile=Tile(5, 0)), outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = encoder
SOURCES = ['bert_fused.h', 'gelu_lut.h', 'bert_design.py', '../../include/vecmath.h'] + sorted(p.name for p in ROOT.glob('bf_*.cc'))
SPECIALIZE = {'depth': LAYERS, 'srchash': int(hashlib.sha256(b''.join(
    (ROOT / name).read_bytes() for name in SOURCES) + f'{sorted(STUB)}{BDEPTH}{DEFS}{STACK}'.encode()).hexdigest()[:8], 16)}
