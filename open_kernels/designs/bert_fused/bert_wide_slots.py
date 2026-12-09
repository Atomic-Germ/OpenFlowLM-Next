"""Width-768 fused BERT encoder for inputs over 128 tokens: 128-token slots take turns; see README.md (2026-11-29)."""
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
SLOTS = int(os.environ.get('BERT_FUSED_SLOTS', '4'))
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
OSZ = HEADS * HEAD     # core output packet: 12 heads' K/V, or part of a core's states
CORE = 2 * OSZ      # a core's place in the states buffer: 24,576 bytes of states, then padding
STACK = int(os.environ.get('BERT_FUSED_STACK', '0x900'), 0)
NC = 8
CORES = 2 * NC      # compute cores: rows 2 and 4 of each column; rows 3 and 5 lend their memory
PROJECTION = D // 8 + (D == 1024)                 # element pairs of a projection
ELEMS = (16 if GATE else 12) * PROJECTION + 2   # weight pairs a layer (bert_ref.weight_stream)
LOAD = 2 + D // 16 + 8 * ROPE       # stream A elements of a state load: control, states, rotary tables, a spare (bws_load)
ATTENTION = HEADS * 4 * SLOTS       # element pairs of the K/V of all slots
KV_FILL = 256                       # element pairs of one K/V transfer
STEPS0 = 1 + 2 * PROJECTION                       # phase 0: the input LayerNorm's pair, K and V
STEPS1 = 1 + ELEMS - 2 * PROJECTION + ATTENTION   # phase 1: that pair, the other weight pairs and the K/V pairs
assert SLOTS in (2, 4, 8, 16)


@iron.jit(aiecc_flags=['--dynamic-objFifos', '--alloc-scheme=basic-sequential'])
def encoder(wts: In, control: In, x: InOut, kv: InOut, *, depth: CompileTime[int], srchash: CompileTime[int]):
    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(OSZ,), np.dtype[np.uint8]]
    X = np.ndarray[(D * 8,), np.dtype[np.float32]]
    P = np.ndarray[(1024,), np.dtype[np.float32]]
    Q = np.ndarray[(D * 8,), np.dtype[bfloat16]]
    AQ = np.ndarray[(D * 16,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    SEG = np.ndarray[(16,), np.dtype[np.int32]]      # the core's own rows; the keys' IDs come in the K/V places
    BT = np.ndarray[(128,), np.dtype[bfloat16]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    # bert_wide.h aux: the width-1024 cache, the rotary table and parked chunks, the gate's activations.
    PC = np.ndarray[(max(64, 6144 * (D == 1024) + 5120 * ROPE + D * 16 * (GATE > 0)),), np.dtype[np.uint8]]
    i32 = np.int32

    def kernel(name, args):
        return ExternalFunction(name, source_file=str(ROOT / f'{name}.cc'), arg_types=args,
                                include_dirs=[str(ROOT)] + include_dirs(),
                                compile_flags=[f'-DBW_SLOTS={SLOTS}', f'-DBW_D={D}', f'-DBW_HEADS={HEADS}',
                                               f'-DBW_ROPE={ROPE}', f'-DBW_GATE={GATE}']
                                + (['-DBF_STUB'] if STUB & {'all', name[4:]} else [])
                                + [f'-D{m}' for m in DEFS])
    load = kernel('bws_load', [H, X, SEG, ST, PC, i32])
    step = kernel('bws_step', [H, H, X, Q, P, ML, SEG, BT, AQ, PAT, O, ST, PC, i32])
    xo = kernel('bws_out', [X, O, i32])
    streams = [(ObjectFifo(H, name=f'stream_a{s}', depth=BDEPTH), ObjectFifo(H, name=f'stream_b{s}', depth=BDEPTH))
               for s in range(2)]
    outputs, workers = [], []

    def make_body(core):
        def body(ca, cb, oy, xv, q, par, aq, pat, ml, seg, bt, st, pc, loadf, stepf, outf):
            for _ in range_(depth):
                for _ in range_(SLOTS):
                    for _ in range_(LOAD):
                        a = ca.acquire(1); loadf(a, xv, seg, st, pc, core); ca.release(1)
                    dest = oy.acquire(1)
                    for _ in range_(STEPS0):
                        a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, seg, bt, aq, pat, dest, st, pc, 2 * core); ca.release(1); cb.release(1)
                    oy.release(1)
                for _ in range_(SLOTS):
                    for _ in range_(LOAD):
                        a = ca.acquire(1); loadf(a, xv, seg, st, pc, core); ca.release(1)
                    # Phase 1 writes the packet only at its end; it holds the packet so the call has its argument.
                    dest = oy.acquire(1)
                    for _ in range_(STEPS1):
                        a = ca.acquire(1); b = cb.acquire(1); stepf(a, b, xv, q, par, ml, seg, bt, aq, pat, dest, st, pc, 2 * core + 1); ca.release(1); cb.release(1)
                    outf(xv, dest, 0); oy.release(1)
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
                    Buffer(ML, tile=lend), Buffer(SEG, tile=lend), Buffer(BT, tile=lend),
                    Buffer(ST, initial_value=np.zeros(16, np.int32)), Buffer(PC, tile=lend), load, step, xo]
            workers.append(Worker(make_body(2 * c + part), fn_args=args, tile=Tile(c, row), stack_size=STACK))

    WT = (1 + depth * ELEMS) * ESZ       # the input LayerNorm's pair, then the layers
    TABLES = 2 * SLOTS * HSZ             # rotary tables follow the control elements: [slot][core][4096]
    CTL = TABLES + ROPE * SLOTS * CORES * HSZ   # control elements: [first layer or not][slot]
    XS = SLOTS * CORES * CORE            # states: [slot][core][CORE]
    KV = HEADS * SLOTS * 8 * 4096        # K/V: [head][slot][element][2 cores][2048]

    def halves(total, offset, n, half):
        """n 4096-byte halves of consecutive 8192-byte pairs from offset: half 0 (stream A) or 1 (B)."""
        return TensorAccessPattern((1, total), offset + half * HSZ, [1, 1, n, HSZ], [0, 0, ESZ, 1])

    def one(total, offset):
        return TensorAccessPattern((1, total), offset, [1, 1, 1, HSZ], [0, 0, 0, 1])

    def sequence(w, ctl, xs, scratch, pa0, pb0, pa1, pb1, outs):
        eps = ((pa0, pb0), (pa1, pb1))      # each half's two streams
        pipe = Pipeline(inflight=3)

        def load_states(slot, first):
            for s in range(2):
                a = eps[s][0]
                control = one(CTL, (SLOTS * first + slot) * HSZ)
                pipe.fill(a, ctl, control)
                # The 8 cores of this half: each core's states in 2048-byte pieces.
                pipe.fill(a, xs, TensorAccessPattern((1, XS), (slot * CORES + 8 * s) * CORE, [1, 8, D // 64, 2048], [0, CORE, 2048, 1]))
                if ROPE:
                    pipe.fill(a, ctl, TensorAccessPattern((1, CTL), TABLES + (slot * CORES + 8 * s) * HSZ, [1, 1, 8, HSZ], [0, 0, HSZ, 1]))
                pipe.fill(a, ctl, control)

        def weights(offset, n):
            for s in range(2):
                for h, ep in enumerate(eps[s]):
                    pipe.fill(ep, w, halves(WT, offset, n, h))

        for layer in range(depth):
            base = (1 + layer * ELEMS) * ESZ
            first = 1 if layer == 0 else 0
            for slot in range(SLOTS):
                load_states(slot, first)
                weights(0, 1)
                weights(base, 2 * PROJECTION)
                tk = TaskGroup()
                for n in range(CORES):
                    outs[n].drain(scratch, tap=TensorAccessPattern(
                        (1, KV), slot * 8 * 4096 + n * 2048, [1, 1, HEADS, HEAD], [0, 0, SLOTS * 8 * 4096, 1]), wait=True, group=tk)
                tk.finish()
            for slot in range(SLOTS):
                load_states(slot, first)
                weights(0, 1)
                weights(base + 2 * PROJECTION * ESZ, PROJECTION)
                for s in range(2):
                    for h, ep in enumerate(eps[s]):
                        for start in range(0, ATTENTION, KV_FILL):
                            pipe.fill(ep, scratch, halves(KV, start * ESZ, min(KV_FILL, ATTENTION - start), h))
                weights(base + 3 * PROJECTION * ESZ, ELEMS - 3 * PROJECTION)
                to = TaskGroup()
                for n in range(CORES):
                    for half in range(2):
                        outs[n].drain(xs, tap=TensorAccessPattern(
                            (1, XS), (slot * CORES + n) * CORE + half * OSZ, [1, 1, 1, OSZ], [0, 0, 0, 1]), wait=True, group=to)
                to.finish()
        pipe.finish()

    rt = Runtime(sequence, [np.ndarray[(WT,), np.dtype[np.uint8]], np.ndarray[(CTL,), np.dtype[np.uint8]],
                            np.ndarray[(XS,), np.dtype[np.uint8]], np.ndarray[(KV,), np.dtype[np.uint8]],
                            streams[0][0].prod(tile=Tile(0, 0)), streams[0][1].prod(tile=Tile(1, 0)),
                            streams[1][0].prod(tile=Tile(4, 0)), streams[1][1].prod(tile=Tile(5, 0)), outputs])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


DESIGN = encoder
SOURCES = ['bert_wide.h', 'silu_lut.h' if GATE == 1 else 'gelu_lut.h', 'bert_wide_slots.py', '../../include/vecmath.h'] + sorted(p.name for p in ROOT.glob('bws_*.cc'))
SPECIALIZE = {'depth': LAYERS, 'srchash': int(hashlib.sha256(b''.join(
    (ROOT / name).read_bytes() for name in SOURCES) + f'{sorted(STUB)}{BDEPTH}{DEFS}{STACK}{SLOTS}{D}{ROPE}{GATE}'.encode()).hexdigest()[:8], 16)}
