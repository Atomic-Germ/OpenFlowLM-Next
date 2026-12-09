"""Run Inkling attention and grouped expert decode on two shared input channels."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from ml_dtypes import bfloat16
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from gguf_pool import IQ4_NL_PAIRS, IQ4_NL_VALUES  # noqa: E402
from ironutil import include_dirs  # noqa: E402
from recipes.inkling2_attention import (  # noqa: E402
    GATED_CHUNKS, GROUP, KV_BYTES, KV_FORMAT, KV_KEY_BITS, KV_STATIC_BYTES, KV_STATIC_CHUNKS, KV_VALUE_BITS, LINE_CHUNKS,
    OUT_FLOATS, QUERY_BYTES,
    SHARED_FRAME_FLOATS as FRAME_VALUES,
    SHARED_FRAMES as OUT_FRAMES, SHARED_ROWS as ROWS, TK, TQ, shared_query_frames, shared_weight_bytes,
)
from recipes.inkling2_block import TN  # noqa: E402

SLOTS, EXPERT_WIDTH = 8, 2304
# The screening head in the singleton image (an IQ4_NL plane of the Q8_0 head, recipes/inkling2_routed.py): 33 bands
# of 96 outputs on each of the 32 cores, half the padded vocabulary a launch, so that decode never leaves its context.
HEAD_BANDS = 33
ACT_GROUP, ACT_BYTES = 4, 320
BANDS = EXPERT_WIDTH // TN // ROWS
assert OUT_FRAMES == BANDS
UP_K, DOWN_K, PAIRS = 2304, 1152, BANDS // 2


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def shared_decode(w: In, x: In, y: Out, *, k: CompileTime[int], iq4: CompileTime[bool],
                  chunks: CompileTime[int], singleton: CompileTime[bool] = False,
                  bands: CompileTime[int] = BANDS, moe: CompileTime[bool] = False,
                  static: CompileTime[bool] = False, slots: CompileTime[int] = SLOTS,
                  last_bands: CompileTime[int] = 0, one_input: CompileTime[bool] = False,
                  lined: CompileTime[bool] = False, merged: CompileTime[int] = 0,
                  iq4_columns: CompileTime[int] = 0, source_hash: CompileTime[int] = 0):
    # `one_input`: a dense projection's columns all read the same activations (one token's, or the same rows of a
    # verify block), so they read one copy at offset 0 and the host packs and syncs it once.
    if one_input and (not singleton or not k or moe):
        raise ValueError("only a singleton dense projection reads one input for all columns")
    # `last_bands`: a dense projection whose output tiles do not fill every band (the fused input's 8,600 rows are
    # 90 tiles of 96) leaves the last column's bands from `last_bands` out: that column streams, computes and drains
    # fewer bands, and the engine places no output tile there (shared_dense::Shape::last_bands).
    last_bands = last_bands or bands
    if last_bands != bands and (not singleton or not k or moe or slots != SLOTS or not 1 <= last_bands < bands):
        raise ValueError("only a singleton dense projection on every column can shorten its last column")
    if moe:
        # Gate/up, SiTU and down of one token in one launch; the down leg sets the band geometry.
        if not singleton or chunks or bands != BANDS:
            raise ValueError("the fused expert stream needs the singleton image")
        k = DOWN_K
    if static and (k or not singleton or not KV_STATIC_BYTES or chunks != KV_STATIC_CHUNKS):
        raise ValueError("the static attention tier needs the singleton image of a quantized K/V cache")
    # `lined`: an attention tier for one decode row whose bias is in the query records (relative_attention.cc):
    # the stream reads each chunk record up to its scales and leaves the record's own bias in DDR.
    if lined and (k or static or not singleton or not KV_STATIC_BYTES or not 1 <= chunks <= LINE_CHUNKS):
        raise ValueError("a lined attention tier needs the singleton image of a quantized K/V cache and few chunks")
    # `merged`: a lined attention tier that goes on, in the same launch, to the output projection of `merged`
    # inputs on `slots` columns. The head cores write the row's gated output as the projection's activation tiles
    # (gated_output.h), one frame of four tiles a head; the stream drains them and reads them back from DDR.
    # `iq4_columns`: a Q8_0 dense projection whose last columns read IQ4_NL records (a part of its outputs
    # requantized, shared_dense::Shape::iq4_columns): those columns' cores get the IQ4_NL flag, their stripes hold
    # half the records, and the weight buffer has the Q8_0 columns' stripes first.
    if iq4_columns and (not singleton or not k or moe or iq4 or slots != SLOTS or not 0 < iq4_columns < SLOTS
                        or (k // TK) % 2):
        raise ValueError("only a singleton Q8_0 dense projection on every column can have IQ4_NL columns")
    if merged and (not lined or not KV_KEY_BITS or chunks > GATED_CHUNKS or merged != SLOTS * GROUP * ACT_GROUP * TK):
        raise ValueError("a merged stream is a lined attention tier and the projection of every head's output")
    # A dense projection with fewer output tiles than the array has cores reads and drains `slots` columns: the
    # engine packs its tiles a column at a time. The other columns' cores wait for the next launch's first record.
    if slots != SLOTS and (not 1 <= slots < SLOTS or not singleton or not (k or merged) or moe):
        raise ValueError("only a singleton dense projection can leave columns out")
    if k == 0:
        if not 1 <= chunks <= (KV_STATIC_CHUNKS if static else 128) or bands != OUT_FRAMES:
            raise ValueError("invalid shared attention tier")
    elif (chunks or k not in ((1152, 2304, 3072) if singleton else (1152, 2304))
          or not (1 <= bands <= BANDS or (singleton and iq4 and k == UP_K and bands == HEAD_BANDS and not moe))
          or (not singleton and bands != BANDS)
          or k % (TK * ACT_GROUP)):
        raise ValueError("invalid shared projection shape")
    tiles = k // TK
    a_frame = ACT_GROUP * ACT_BYTES
    b_frame = TN * 36 if singleton else shared_weight_bytes(iq4)
    # A static tier's records end after the scales (recipes/inkling2_attention.py); a lined tier reads that much
    # of a full record.
    record_bytes = KV_STATIC_BYTES if static else KV_BYTES
    read_bytes = KV_STATIC_BYTES if lined else record_bytes
    a_bytes = tiles * ACT_BYTES if k else chunks * record_bytes
    nfq = (QUERY_BYTES + b_frame - 1) // b_frame if singleton else shared_query_frames(iq4)
    records = tiles // 2 if singleton and iq4 else tiles
    stripe = (bands * records if k else nfq) * b_frame
    b_bytes = ROWS * stripe
    c_elems = ROWS * bands * FRAME_VALUES

    def byte_type(count):
        return np.ndarray[(count,), np.dtype[np.uint8]]

    def float_type(count):
        return np.ndarray[(count,), np.dtype[np.float32]]

    aty, bty, cty = byte_type(a_frame), byte_type(b_frame), float_type(FRAME_VALUES)
    q_ty, kv_ty, o_ty = byte_type(QUERY_BYTES), byte_type(KV_BYTES), float_type(OUT_FLOATS)
    scores_ty = float_type(TQ * TK)
    probs_ty = np.ndarray[(TK * 64,), np.dtype[bfloat16]]
    # The singleton image reads two IQ4_NL codes a lookup (iq4_lut.h: the same values in half the table reads; a
    # column step of the projection 172 to 109 bundles). INKLING2_SHARED_PAIR_LUT=0 keeps the nibble table.
    pair_lut = singleton and os.environ.get("INKLING2_SHARED_PAIR_LUT", "1") == "1"
    table_ty = np.ndarray[(len(IQ4_NL_PAIRS) if pair_lut else 32,), np.dtype[np.int16]]
    control_size = 1 if singleton else 2
    control_ty = np.ndarray[(control_size,), np.dtype[np.int32]]
    lookup = IQ4_NL_PAIRS if pair_lut else np.tile(IQ4_NL_VALUES, 2).astype(np.int16)
    ex_args = [aty, bty, table_ty, table_ty, cty] + ([cty] if singleton else []) + [np.int32, np.int32]
    symbol = "inkling_shared_project" if singleton else "inkling_shared_expert"
    null = bool(os.environ.get("INKLING2_SHARED_NULL"))  # timing builds only: all DMA, no arithmetic
    flags = [os.environ.get("INKLING2_SHARED_OPT", "-O2"), "-DBLOCK_ROWS=4"]
    flags += ["-DINKLING2_SINGLETON", "-DVECMATH_COMPACT"] if singleton else [f"-DIQ4_WEIGHTS={int(iq4)}"]
    flags += ["-DIQ4_PAIR_LUT=1"] if pair_lut else []
    if KV_FORMAT != "bf16" and not singleton:
        raise ValueError("a quantized K/V cache needs the singleton image")
    flags += [f"-DINKLING2_QUERY_BYTES={QUERY_BYTES}"]
    flags += ["-DEXPERT_NULL"] if null else []
    external = ExternalFunction(symbol, source_file=str(HERE / "shared_decode.cc"), arg_types=ex_args,
                                include_dirs=include_dirs(), compile_flags=flags)
    eo = external.object_file_name
    expert = Kernel(symbol, eo, ex_args)
    situ = Kernel("inkling_shared_situ", eo, [cty, cty, np.int32]) if singleton else None
    # The singleton worker works on copies of its operands (fetch below).
    hold_w = Kernel("inkling_shared_hold_w", eo, [bty, bty]) if singleton else None
    hold_a = Kernel("inkling_shared_hold_a", eo, [aty, aty]) if singleton else None
    copy_query = Kernel("inkling_shared_query", eo, [bty, q_ty, np.int32])
    copy_kv = Kernel("inkling_shared_kv", eo, [aty, kv_ty, np.int32])
    emit = Kernel("inkling_shared_output", eo, [o_ty, cty, np.int32])
    # Quantized K/V only: the header of a BF16 query record has no word for it.
    gate = Kernel("inkling_shared_gate", eo, [o_ty, q_ty]) if singleton and KV_KEY_BITS else None
    emit_zero = Kernel("inkling_shared_zero", eo, [cty])
    external = ExternalFunction("inkling_attn_init", source_file=str(HERE / "relative_attention.cc"),
                                arg_types=[q_ty, o_ty], include_dirs=include_dirs(),
                                compile_flags=[os.environ.get("INKLING2_SHARED_OPT", "-O2"), "-DVECMATH_COMPACT",
                                               "-DINKLING2_ALIGNED_CHUNKS"]
                                              + (["-DINKLING2_EXP32"] if singleton else [])
                                              + (["-DINKLING2_KV_Q8", f"-DINKLING2_KV_KEY_BITS={KV_KEY_BITS}",
                                                  f"-DINKLING2_KV_VALUE_BITS={KV_VALUE_BITS}"] if KV_KEY_BITS else [])
                                              + (["-DINKLING2_ATTENTION_NULL"] if null else []))
    ao = external.object_file_name
    init = Kernel("inkling_attn_init", ao, [q_ty, o_ty])
    step = Kernel("inkling_attn_chunk_aligned", ao, [q_ty, kv_ty, o_ty, scores_ty, probs_ty, np.int32])

    def expert_band(a, b, c, first, count, lut0, lut1, project, pair):
        result = c.acquire(1)
        activations = a.acquire(1)
        project(activations, first, lut0, lut1, result, 0, 1)
        b.release(1)
        for i in range(1, ACT_GROUP // pair):
            weights = b.acquire(1)
            project(activations, weights, lut0, lut1, result, i * pair, 0)
            b.release(1)
        a.release(1)
        for _ in range_(count - 1):
            activations = a.acquire(1)
            for i in range(ACT_GROUP // pair):
                weights = b.acquire(1)
                project(activations, weights, lut0, lut1, result, i * pair, 0)
                b.release(1)
            a.release(1)
        c.release(1)

    def fetch(fifo, hold, copy):
        # A record is copied out of its fifo buffer (about 90 cycles for a weight record) and the buffer released
        # before the record is used, so the next record comes in while the core works on this one. A second
        # buffer would do the same, but its index would have to be carried through every loop of the worker,
        # and the image has under 1 KB of program memory left. On a quiet machine the long streams are bound by
        # the NPU's port to DDR either way; with the memory bus shared (a GPU job running) the launches are 5-15%
        # shorter.
        hold(fifo.acquire(1), copy)
        fifo.release(1)

    def singleton_band(a, b, result, scratch, held, frame, count, records, flags, project, hold, lut0, lut1):
        # `held` holds the band's first B record (fetch); `frame` takes the activation frames.
        fetch_w, fetch_a = hold
        fetch(a, fetch_a, frame)
        project(frame, held, lut0, lut1, result, scratch, 0, flags + 1)
        for i in range_(1, records):
            fetch(b, fetch_w, held)
            project(frame, held, lut0, lut1, result, scratch, i, flags)
        for _ in range_(count - 1):
            fetch(a, fetch_a, frame)
            for i in range_(records):
                fetch(b, fetch_w, held)
                project(frame, held, lut0, lut1, result, scratch, i, flags)

    def make_worker(is_query_head):
        def work(a, b, c, mode, lut0, lut1, query, kv, result, scores, probs, *rest):
            gate, halves, held, held_a, kernels = rest if singleton else (None, None, None, None, rest[0])
            (expert_fn, situ_fn, copy_q, copy_k, init_fn, step_fn, emit_fn, zero_fn, hold_w_fn, hold_a_fn,
             gate_fn) = kernels
            hold = (hold_w_fn, hold_a_fn)
            first = b.acquire(1)
            # The first B record always arrives after the RTP writes. This orders
            # the mode read on every launch without a core reset or barrier lock.
            if singleton:
                # One control word a core (pack_mode): five RTP writes a core were a sixth of a launch's own cost.
                word = mode[0]
                hold_w_fn(first, held)
                b.release(1)
                first = held
                # Fields by mask: a remainder was a call into the runtime's division, 160 bytes of the image.
                kind = word & 1
                fused = (word // 2) & 1
                flags = ((word // 4) & 3) * 2
                band_count = (word // 16) & 63
                count = word // 1024
                records = 4 - flags  # 4 Q8_0 records or 2 IQ4_NL records per activation frame
                for _ in range_(fused):
                    for _ in range_(PAIRS):
                        frame = c.acquire(1)
                        # The gate band goes to the scratch (flag 4), its up band to the frame.
                        for half in range_(2):
                            for _ in range_(half):
                                fetch(b, hold_w_fn, held)
                            singleton_band(a, b, frame, gate, held, held_a, UP_K // TK // ACT_GROUP, records,
                                           flags + halves[half], expert_fn, hold, lut0, lut1)
                        for t in range_(3):
                            situ_fn(gate, frame, t)
                        c.release(1)
                        # After the last pair this waits for the down leg, which needs the frame drained first.
                        fetch(b, hold_w_fn, held)
                for _ in range_(1 - kind):
                    frame = c.acquire(1)
                    singleton_band(a, b, frame, gate, held, held_a, count, records, flags, expert_fn, hold, lut0,
                                   lut1)
                    c.release(1)
                    for _ in range_(band_count - 1):
                        fetch(b, hold_w_fn, held)
                        frame = c.acquire(1)
                        singleton_band(a, b, frame, gate, held, held_a, count, records, flags, expert_fn, hold,
                                       lut0, lut1)
                        c.release(1)
            else:
                kind, count = mode[0], mode[1]
                for _ in range_(1 - kind):
                    expert_band(a, b, c, first, count, lut0, lut1, expert_fn, 1)
                    for _ in range_(BANDS - 1):
                        weights = b.acquire(1)
                        expert_band(a, b, c, weights, count, lut0, lut1, expert_fn, 1)
            for _ in range_(kind):
                if is_query_head:
                    copy_q(first, query, 0)
                if not singleton:
                    b.release(1)
                for i in range_(1, nfq):
                    frame = b.acquire(1)
                    if is_query_head:
                        copy_q(frame, query, i)
                    b.release(1)
                if is_query_head:
                    init_fn(query, result)
                for chunk in range_(count):
                    # The singleton stream says how many frames a chunk record has (a static one is shorter).
                    for i in range_(band_count if singleton else KV_BYTES // a_frame):
                        frame = a.acquire(1)
                        if is_query_head:
                            copy_k(frame, kv, i)
                        a.release(1)
                    if is_query_head:
                        step_fn(query, kv, result, scores, probs, chunk)
                if is_query_head and gate_fn is not None:
                    # A gated launch's first frame is the output projection's input (gated_output.h).
                    gate_fn(result, query)
                for i in range_(OUT_FRAMES):
                    frame = c.acquire(1)
                    if is_query_head:
                        emit_fn(result, frame, i)
                    else:
                        zero_fn(frame)
                    c.release(1)
        return work

    ap, bp, cp, workers, controls = [], [], [], [], []
    for col in range(SLOTS):
        mem, shim = Tile(col, 1), Tile(col, 0)
        a = ObjectFifo(aty, depth=2, name=f"A_{col}")
        # Two objects in the memtile, one in a core: a core copies its frame out at once (fetch).
        a_core = a.cons().forward(tile=mem, obj_type=aty, depth=2 if singleton else 1)
        b = ObjectFifo(byte_type(ROWS * b_frame), depth=2, name=f"B_{col}")
        b_core = b.cons().split([i * b_frame for i in range(ROWS)], tile=mem, obj_types=[bty] * ROWS,
                                depths=[1] * ROWS)
        c = ObjectFifo(float_type(ROWS * FRAME_VALUES), depth=2, name=f"C_{col}")
        c_core = c.prod().join([i * FRAME_VALUES for i in range(ROWS)], tile=mem, obj_types=[cty] * ROWS,
                               depths=[1] * ROWS)
        for row in range(ROWS):
            has_head = row < GROUP
            mode = Buffer(control_ty, initial_value=np.zeros(control_size, np.int32), use_write_rtp=True)
            controls.append(mode)
            scratch = [Buffer(ty if has_head else byte_type(64)) for ty in (q_ty, kv_ty, o_ty, scores_ty, probs_ty)]
            if singleton:
                scratch += [Buffer(cty), Buffer(np.ndarray[(16,), np.dtype[np.int32]],
                                                 initial_value=np.array([4] + [0] * 15, np.int32)),
                            Buffer(bty), Buffer(aty)]
            workers.append(Worker(make_worker(has_head), tile=Tile(col, 2 + row), stack_size=0x2000, fn_args=[
                a_core.cons(depth=1) if singleton else a_core.cons(), b_core[row].cons(), c_core[row].prod(), mode,
                Buffer(table_ty, initial_value=lookup, address=0xBC00 if pair_lut else 0xBFC0),
                Buffer(table_ty, initial_value=lookup, address=0xFC00 if pair_lut else 0xFFC0), *scratch,
                (expert, situ, copy_query, copy_kv, init, step, emit, emit_zero, hold_w, hold_a, gate),
            ]))
        ap.append(a.prod(tile=shim))
        bp.append(b.prod(tile=shim))
        cp.append(c.cons(tile=shim))

    def pack_mode(kind, count, band_count, flags, fused):
        # The worker's control word: kind (1 bit), fused (1), flags / 2 (2), band count (6), then the count. For
        # an attention tier the band count is the frames of a chunk record that the stream reads.
        assert kind in (0, 1) and fused in (0, 1) and flags in (0, 2) and 0 < band_count < 64 and 0 <= count < 2 ** 20
        return kind + 2 * fused + 4 * (flags // 2) + 16 * band_count + 1024 * count

    def column_bands(col):
        return last_bands if col == SLOTS - 1 else bands

    # Column formats of a dense stream with IQ4_NL columns.
    stripe4 = bands * (tiles // 2) * b_frame

    def column_iq4(col):
        return iq4 or col >= SLOTS - iq4_columns

    def column_base(col):
        first = SLOTS - iq4_columns
        return col * b_bytes if col <= first else first * b_bytes + (col - first) * ROWS * stripe4

    def set_modes():
        for index, mode in enumerate(controls):
            count = tiles // ACT_GROUP if k else chunks
            if singleton:
                mode[0] = pack_mode(int(not k), count, column_bands(index // ROWS) if k else read_bytes // a_frame,
                                    2 * int(column_iq4(index // ROWS)), int(moe))
            else:
                mode[0] = int(not k)
                mode[1] = count

    def weight_tap(total, col, per_slot, slot_stripe):
        if slot_stripe // b_frame > 1023:
            # The head's stripes: a band's records, then the next band (a BD dimension holds at most 1,023).
            per_band = records * b_frame
            return TensorAccessPattern((SLOTS, total // SLOTS), col * per_slot,
                                       [slot_stripe // per_band, records, ROWS, b_frame],
                                       [per_band, b_frame, slot_stripe, 1])
        return TensorAccessPattern((SLOTS, total // SLOTS), col * per_slot, [1, slot_stripe // b_frame, ROWS, b_frame],
                                   [0, b_frame, slot_stripe, 1])

    def sequence(first, second, out, a_prods, b_prods, c_conss):
        set_modes()
        group = TaskGroup()
        for col in range(slots):
            col_bands = column_bands(col) if k else bands
            col_elems = ROWS * col_bands * FRAME_VALUES if k else c_elems
            c_conss[col].drain(out, tap=TensorAccessPattern(
                (SLOTS, c_elems), col * c_elems, [1, 1, col_elems // 256, 256], [0, 0, 256, 1]),
                wait=True, group=group)
            if k:
                a_tap = TensorAccessPattern(((1 if one_input else SLOTS), a_bytes), 0 if one_input else col * a_bytes,
                                            [col_bands, 1, tiles, ACT_BYTES], [0, 0, ACT_BYTES, 1])
            elif lined:
                # The first read_bytes of each record.
                a_tap = TensorAccessPattern((SLOTS, a_bytes), col * a_bytes, [1, chunks, read_bytes // 256, 256],
                                            [0, record_bytes, 256, 1])
            else:
                blocks = a_bytes // 256
                inner = max(i for i in range(1, 1024) if blocks % i == 0)
                a_tap = TensorAccessPattern((SLOTS, a_bytes), col * a_bytes, [1, blocks // inner, inner, 256],
                                            [0, inner * 256, 256, 1])
            a_prods[col].fill(second, tap=a_tap, group=group)
            if iq4_columns:
                # The column's stripes at its own base, with the records of its format.
                col_records = tiles // 2 if column_iq4(col) else records
                b_prods[col].fill(first, tap=TensorAccessPattern(
                    (column_base(SLOTS),), column_base(col), [1, col_bands * col_records, ROWS, b_frame],
                    [0, b_frame, bands * col_records * b_frame, 1]), group=group)
            elif k and col_bands != bands:
                # The column's first col_bands bands of each core row's stripe.
                b_prods[col].fill(first, tap=TensorAccessPattern(
                    (SLOTS, b_bytes), col * b_bytes, [1, col_bands * records, ROWS, b_frame], [0, b_frame, stripe, 1]),
                    group=group)
            else:
                b_prods[col].fill(first, tap=weight_tap(SLOTS * b_bytes, col, b_bytes, stripe), group=group)
        group.finish()

    # Fused stream buffers: gate/up pool, one packed token, down pool, then [y of all slots | SiTU wire].
    up_tiles = UP_K // TK
    up_stripe = BANDS * (up_tiles // 2 if iq4 else up_tiles) * b_frame
    x_bytes = up_tiles * ACT_BYTES
    wire_elems = ROWS * PAIRS * FRAME_VALUES
    out_elems = SLOTS * (c_elems + wire_elems)

    def fused_sequence(up_weights, token, down_weights, out, a_prods, b_prods, c_conss):
        set_modes()
        group = TaskGroup()
        for col in range(SLOTS):
            # Core r's band pair j holds K32 tiles 3(3r + j) to 3(3r + j) + 2: frame slot 3r + j.
            c_conss[col].drain(out, tap=TensorAccessPattern(
                (out_elems,), SLOTS * c_elems + col * wire_elems, [1, PAIRS, ROWS, FRAME_VALUES],
                [0, FRAME_VALUES, PAIRS * FRAME_VALUES, 1]), wait=True, group=group)
            a_prods[col].fill(token, tap=TensorAccessPattern((x_bytes,), 0, [BANDS, 1, up_tiles, ACT_BYTES],
                                                             [0, 0, ACT_BYTES, 1]), group=group)
            b_prods[col].fill(up_weights, tap=weight_tap(SLOTS * ROWS * up_stripe, col, ROWS * up_stripe, up_stripe),
                              group=group)
        group.finish()
        # The down leg reads the wire back through DDR only after its drain has finished.
        group = TaskGroup()
        for col in range(SLOTS):
            c_conss[col].drain(out, tap=TensorAccessPattern(
                (out_elems,), col * c_elems, [1, 1, c_elems // 256, 256], [0, 0, 256, 1]), wait=True, group=group)
            a_prods[col].fill(out, tap=TensorAccessPattern(
                (out_elems,), SLOTS * c_elems + col * wire_elems, [BANDS, 1, ROWS * PAIRS, 3 * ACT_BYTES // 4],
                [0, 0, FRAME_VALUES, 1]), group=group)
            b_prods[col].fill(down_weights, tap=weight_tap(SLOTS * b_bytes, col, b_bytes, stripe), group=group)
        group.finish()

    # Merged stream buffers: the query records, the chunk records, the projection's weights (the layout of the
    # singleton output stream: one band of Q8_0 records a core), then [y of all slots | the attention's frames].
    m_tiles = merged // TK
    m_stripe = m_tiles * b_frame
    m_b_bytes = ROWS * m_stripe
    m_c_elems = ROWS * FRAME_VALUES
    m_out = SLOTS * (m_c_elems + c_elems)

    def merged_sequence(queries, records, weights, out, a_prods, b_prods, c_conss):
        for mode in controls:
            mode[0] = pack_mode(1, chunks, read_bytes // a_frame, 0, 0)
        group = TaskGroup()
        for col in range(SLOTS):
            c_conss[col].drain(out, tap=TensorAccessPattern(
                (m_out,), SLOTS * m_c_elems + col * c_elems, [1, 1, c_elems // 256, 256], [0, 0, 256, 1]),
                wait=True, group=group)
            a_prods[col].fill(records, tap=TensorAccessPattern(
                (SLOTS, a_bytes), col * a_bytes, [1, chunks, read_bytes // 256, 256], [0, record_bytes, 256, 1]),
                group=group)
            b_prods[col].fill(queries, tap=weight_tap(SLOTS * b_bytes, col, b_bytes, stripe), group=group)
        group.finish()
        # The projection: every core's control word again, then its records. Each column reads the heads' first
        # frames in head order (a head's frame is its core's first of the column's first joined object).
        for mode in controls:
            mode[0] = pack_mode(0, m_tiles // ACT_GROUP, 1, 0, 0)
        group = TaskGroup()
        for col in range(slots):
            c_conss[col].drain(out, tap=TensorAccessPattern(
                (m_out,), col * m_c_elems, [1, 1, m_c_elems // 256, 256], [0, 0, 256, 1]), wait=True, group=group)
            a_prods[col].fill(out, tap=TensorAccessPattern(
                (m_out,), SLOTS * m_c_elems, [1, SLOTS, GROUP, ACT_GROUP * ACT_BYTES // 4],
                [0, c_elems, FRAME_VALUES, 1]), group=group)
            b_prods[col].fill(weights, tap=TensorAccessPattern(
                (SLOTS, m_b_bytes), col * m_b_bytes, [1, m_stripe // b_frame, ROWS, b_frame],
                [0, b_frame, m_stripe, 1]), group=group)
        group.finish()

    if merged:
        runtime = Runtime(merged_sequence, [byte_type(SLOTS * b_bytes), byte_type(SLOTS * a_bytes),
                                            byte_type(SLOTS * m_b_bytes), float_type(m_out), ap, bp, cp])
    elif moe:
        runtime = Runtime(fused_sequence, [byte_type(SLOTS * ROWS * up_stripe), byte_type(x_bytes),
                                           byte_type(SLOTS * b_bytes), float_type(out_elems), ap, bp, cp])
    else:
        runtime = Runtime(sequence, [byte_type(column_base(SLOTS) if iq4_columns else SLOTS * b_bytes),
                                     byte_type((1 if one_input else SLOTS) * a_bytes),
                                     float_type(SLOTS * c_elems), ap, bp, cp])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


DESIGN = shared_decode
SPECIALIZE = {
    "k": int(os.environ.get("INKLING2_SHARED_K", EXPERT_WIDTH)),
    "iq4": os.environ.get("INKLING2_SHARED_FORMAT", "iq4") == "iq4",
    "chunks": int(os.environ.get("INKLING2_SHARED_CHUNKS", "0")),
    "singleton": bool(int(os.environ.get("INKLING2_SHARED_SINGLETON", "0"))),
    "bands": int(os.environ.get("INKLING2_SHARED_BANDS", str(BANDS))),
    "moe": bool(int(os.environ.get("INKLING2_SHARED_MOE", "0"))),
    "static": bool(int(os.environ.get("INKLING2_SHARED_STATIC", "0"))),
    "slots": int(os.environ.get("INKLING2_SHARED_SLOTS", str(SLOTS))),
    "last_bands": int(os.environ.get("INKLING2_SHARED_LAST_BANDS", "0")),
    "one_input": bool(int(os.environ.get("INKLING2_SHARED_ONE_INPUT", "0"))),
    "lined": bool(int(os.environ.get("INKLING2_SHARED_LINED", "0"))),
    "merged": int(os.environ.get("INKLING2_SHARED_MERGED", "0")),
    "iq4_columns": int(os.environ.get("INKLING2_SHARED_IQ4_COLUMNS", "0")),
    "source_hash": int(hashlib.sha256(IQ4_NL_VALUES.tobytes() + IQ4_NL_PAIRS.tobytes()
                                      + os.environ.get("INKLING2_SHARED_PAIR_LUT", "1").encode()
                                      + os.environ.get("INKLING2_SHARED_NULL", "").encode()
                                      + KV_FORMAT.encode()
                                      + b"".join(p.read_bytes() for p in (
        HERE / "shared_decode.cc", HERE / "block_expert.cc", HERE / "iq4_lut.h", HERE / "relative_attention.cc",
        HERE.parents[1] / "include/vecmath.h", HERE.parents[1] / "recipes/inkling2_attention.py", HERE / "situ.h",
        HERE / "gated_output.h",
    ))).hexdigest()[:8], 16),
}
