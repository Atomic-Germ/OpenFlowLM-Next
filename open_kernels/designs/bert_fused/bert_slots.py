"""Fused BERT encoder for inputs over 256 tokens: 256-token slots take turns on the cores; see README.md (2026-11-29)."""
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent))
from ironutil import Pipeline, include_dirs  # noqa: E402

LAYERS = int(os.environ.get('BERT_FUSED_LAYERS', '12'))
SLOTS = int(os.environ.get('BERT_FUSED_SLOTS', '2'))
STUB = {s for s in os.environ.get('BERT_FUSED_STUB', '').split(',') if s}
BDEPTH = int(os.environ.get('BERT_FUSED_BDEPTH', '2'))
DEFS = [s for s in os.environ.get('BERT_FUSED_DEFS', '').split(',') if s]
ESZ = 8192          # a layer element: two packets, one on each stream
HSZ = ESZ // 2      # stream element
HEAD = 576          # bert_fused.h kHeadBytes
OSZ = 12 * HEAD     # core output packet: 12 heads' K/V, or half a core's states
CORE = 2 * OSZ      # a core's place in the states buffer: 12,288 bytes of states, then padding
STACK = int(os.environ.get('BERT_FUSED_STACK', '0x900'), 0)
NC, NR = 8, 4
PROJECTION = 24     # element pairs of a 384 x 384 projection
ELEMS = 4 * PROJECTION + 1 + 8 * PROJECTION + 1   # weight elements a layer (bert_ref.weight_stream)
LOAD = 50           # stream A elements of a state load: control, 48 of states, the input LayerNorm (bs_load)
STEPS0 = 2 * PROJECTION                       # phase 0: K and V
STEPS1 = ELEMS - STEPS0 + 12 * 4 * SLOTS      # phase 1: the other weight elements and the K/V pairs
assert SLOTS == 2   # bs_step's plan and the 512 segment IDs are for two slots


@iron.jit(aiecc_flags=['--dynamic-objFifos', '--alloc-scheme=basic-sequential'])
def encoder(wts: In, control: In, x: InOut, kv: InOut, *, depth: CompileTime[int], srchash: CompileTime[int]):
    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(OSZ,), np.dtype[np.uint8]]
    OC = np.ndarray[(NR // 2 * OSZ,), np.dtype[np.uint8]]
    X = np.ndarray[(3072,), np.dtype[np.float32]]
    P = np.ndarray[(768,), np.dtype[np.float32]]
    Q = np.ndarray[(3072,), np.dtype[bfloat16]]
    AQ = np.ndarray[(6144,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    SEG = np.ndarray[(256 * SLOTS,), np.dtype[np.int32]]
    BT = np.ndarray[(256,), np.dtype[bfloat16]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    i32 = np.int32

    def kernel(name, args):
        return ExternalFunction(name, source_file=str(ROOT / f'{name}.cc'), arg_types=args,
                                include_dirs=[str(ROOT)] + include_dirs(),
                                compile_flags=(['-DBF_STUB'] if STUB & {'all', name[3:]} else []) + [f'-D{m}' for m in DEFS])
    load = kernel('bs_load', [H, X, SEG, ST, i32])
    step = kernel('bs_step', [H, H, X, Q, P, ML, SEG, BT, AQ, PAT, O, ST, i32])
    xo = kernel('bs_out', [X, O, i32])
    streams = [(ObjectFifo(H, name=f'stream_a{s}', depth=BDEPTH), ObjectFifo(H, name=f'stream_b{s}', depth=BDEPTH))
               for s in range(2)]
    outputs, workers = [], []

    def make_body(core):
        def body(ca, cb, oy, xv, q, par, aq, pat, ml, seg, bt, st, loadf, stepf, outf):
            for _ in range_(depth):
                for _ in range_(SLOTS):
                    for _ in range_(LOAD):
                        a = ca.acquire(1); loadf(a, xv, seg, st, core); ca.release(1)
                    dest = oy.acquire(1)
                    for _ in range_(STEPS0):
                        a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, seg, bt, aq, pat, dest, st, 2 * core); ca.release(1); cb.release(1)
                    oy.release(1)
                for _ in range_(SLOTS):
                    for _ in range_(LOAD):
                        a = ca.acquire(1); loadf(a, xv, seg, st, core); ca.release(1)
                    # Phase 1 writes the packet only at its end; it holds the packet so the call has its argument.
                    dest = oy.acquire(1)
                    for _ in range_(STEPS1):
                        a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, seg, bt, aq, pat, dest, st, 2 * core + 1); ca.release(1); cb.release(1)
                    outf(xv, dest, 0); oy.release(1)
                    dest = oy.acquire(1); outf(xv, dest, 1); oy.release(1)
        return body

    for c in range(NC):
        outs = []
        for part in range(2):
            fo = ObjectFifo(OC, name=f'yo{c}_{part}', depth=1)
            outs += fo.prod().join([r * OSZ for r in range(NR // 2)], tile=Tile(c, 1), obj_types=[O] * (NR // 2),
                                   names=[f'y{c}_{2 * part + r}' for r in range(NR // 2)], depths=[1] * (NR // 2))
            outputs.append(fo.cons(tile=Tile(c, 0)))
        for r in range(NR):
            sa, sb = streams[c // 4]
            args = [sa.cons(), sb.cons(), outs[r].prod(),
                    Buffer(X), Buffer(Q), Buffer(P), Buffer(AQ), Buffer(PAT), Buffer(ML), Buffer(SEG), Buffer(BT),
                    Buffer(ST, initial_value=np.zeros(16, np.int32)), load, step, xo]
            workers.append(Worker(make_body(c * NR + r), fn_args=args, tile=Tile(c, 2 + r), stack_size=STACK))

    WT = (1 + depth * ELEMS) * ESZ       # the input LayerNorm's element, then the layers
    CTL = 2 * SLOTS * HSZ                # control elements: [first layer or not][slot]
    XS = SLOTS * NC * NR * CORE          # states: [slot][core][CORE]
    KV = 12 * SLOTS * 8 * 4096           # K/V: [head][slot][element][4 cores][1024]

    def halves(total, offset, n, half):
        """n 4096-byte halves of consecutive 8192-byte elements from offset: half 0 (stream A) or 1 (B)."""
        return TensorAccessPattern((1, total), offset + half * HSZ, [1, 1, n, HSZ], [0, 0, ESZ, 1])

    def one(total, offset):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, HSZ], [0, 0, 0, 1])

    def sequence(w, ctl, xs, scratch, pa0, pb0, pa1, pb1, outs):
        eps = ((pa0, pb0), (pa1, pb1))      # each half's two streams
        pipe = Pipeline(inflight=3)

        def load_states(slot, first):
            for s in range(2):
                a = eps[s][0]
                pipe.fill(a, ctl, one(CTL, (2 * first + slot) * HSZ))
                # The 16 cores of this half: each core's 12,288 bytes in four pieces.
                pipe.fill(a, xs, TensorAccessPattern((1, XS), (slot * NC * NR + 16 * s) * CORE, [1, 16, 4, 3072], [0, CORE, 3072, 1]))
                pipe.fill(a, w, one(WT, 0))

        def weights(offset, n):
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, offset, n, h))

        for layer in range(depth):
            base = (1 + layer * ELEMS) * ESZ
            first = 1 if layer == 0 else 0
            for slot in range(SLOTS):
                load_states(slot, first)
                weights(base, STEPS0)
                tk = TaskGroup()
                for c in range(NC):
                    for part in range(2):
                        outs[2 * c + part].drain(scratch, tap=TensorAccessPattern(
                            (1, KV), (slot * 8 + c) * 4096 + part * 2048, [1, NR // 2, 12, HEAD], [0, 1024, SLOTS * 8 * 4096, 1]),
                            wait=True, group=tk)
                tk.finish()
            for slot in range(SLOTS):
                load_states(slot, first)
                weights(base + STEPS0 * ESZ, PROJECTION)
                for s in range(2):
                    for h, ep in enumerate(eps[s]):
                        pipe.fill(ep, scratch, halves(KV, 0, 12 * 4 * SLOTS, h))
                weights(base + (STEPS0 + PROJECTION) * ESZ, ELEMS - STEPS0 - PROJECTION)
                to = TaskGroup()
                for c in range(NC):
                    for half in range(2):
                        for part in range(2):
                            # Two cores' packets: 6,912 bytes each, into their places in three pieces.
                            outs[2 * c + part].drain(xs, tap=TensorAccessPattern(
                                (1, XS), (slot * NC * NR + 4 * c + 2 * part) * CORE + half * OSZ, [1, NR // 2, 3, OSZ // 3], [0, CORE, OSZ // 3, 1]),
                                wait=True, group=to)
                to.finish()
        pipe.finish()

    rt = Runtime(sequence, [np.ndarray[(WT,), np.dtype[np.uint8]], np.ndarray[(CTL,), np.dtype[np.uint8]],
                            np.ndarray[(XS,), np.dtype[np.uint8]], np.ndarray[(KV,), np.dtype[np.uint8]],
                            streams[0][0].prod(tile=Tile(0, 0)), streams[0][1].prod(tile=Tile(1, 0)),
                            streams[1][0].prod(tile=Tile(4, 0)), streams[1][1].prod(tile=Tile(5, 0)), outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = encoder
SOURCES = ['bert_fused.h', 'gelu_lut.h', 'bert_slots.py', '../../include/vecmath.h'] + sorted(p.name for p in ROOT.glob('bs_*.cc'))
SPECIALIZE = {'depth': LAYERS, 'srchash': int(hashlib.sha256(b''.join(
    (ROOT / name).read_bytes() for name in SOURCES) + f'{sorted(STUB)}{BDEPTH}{DEFS}{STACK}{SLOTS}'.encode()).hexdigest()[:8], 16)}
