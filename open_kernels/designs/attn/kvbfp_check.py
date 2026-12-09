r"""kvbfp_check: inputs for kvbfp_probe, the run, and the scores against kvbfp.py (G4E_KVBFP unit gate).

    python kvbfp_check.py <probe build dir> [--norms e2b_norms.npz] [--pos 37] [--seed 0]

Checks the decode writer's record (bit-exact against kvbfp.record of the bf16 rows the core quantized), the
q tiles (against the core's own normed q), and the attention output against (a) the scorer's arithmetic in
float64 from the core's q tiles and records, (b) exact attention over the unquantized rows.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
from designs.attn import kvbfp as KB  # noqa: E402

HD, ROT, NHL, PAIR = 512, 128, 2, 256
REC, QT = KB.record_bytes(HD), HD // 8 * 72
CB = 4 * HD + 4 * ROT + 64   # whole 64-byte lines: the row kernels load aligned vectors
RUNNER = Path.home() / "models/qwen36moe/harness/run_kernel"


def norm(x, w=None, eps=1e-6):
    y = x / np.sqrt((x * x).mean() + eps)
    return y * w if w is not None else y


def rope(x, c, s):
    y = x.copy()
    a, b = x[:ROT // 2], x[PAIR:PAIR + ROT // 2]
    y[:ROT // 2], y[PAIR:PAIR + ROT // 2] = a * c - b * s, b * c + a * s
    return y


def bf(x):
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float64)


def tiles_to_q(qa):
    m = qa[:HD // 8 * 64].view(np.int8).reshape(HD // 8, 8, 8)
    e = np.broadcast_to(qa[HD // 8 * 64:HD // 8 * 64 + 8], (HD // 8, 8))   # one exponent a head
    v = m.astype(np.float64) * np.exp2(e.astype(np.float64) - KB.E0)[:, :, None]
    return v.transpose(1, 0, 2).reshape(8, HD)


def faithful(qv, recs, blocks):
    """the kernel's arithmetic: log2-domain scores, integer row maxima per block, P' bfp16 per block"""
    K, _ = KB.kv(recs)
    s = qv @ K.T
    vm = recs[:, HD + 8:2 * HD + 8].view(np.int8).astype(np.float64)
    ev = recs[:, HD + 1].astype(np.float64)
    m, l, o = np.full(len(qv), -16384.0), np.zeros(len(qv)), np.zeros((len(qv), HD))
    for b0, n in blocks:
        sb = s[:, b0:b0 + n]
        mn = np.maximum(m, np.round(sb.max(axis=1).astype(np.float32).astype(bfloat16).astype(np.float64)))
        f = np.exp2(np.maximum(m - mn, -126))
        p = bf(np.exp2(sb - mn[:, None]))
        l = l * f + p.sum(axis=1)
        pf = np.zeros((len(qv), 8))
        pf[:, :n] = p * np.exp2(ev[b0:b0 + n] - KB.E0)[None]
        pm, pe = KB.quant(pf, 8)
        o = o * f[:, None] + KB.dequant(pm, pe, 8)[:, :n] @ vm[b0:b0 + n]
        m = mn
    return o / l[:, None]


def cos(a, b):
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("--norms")
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--pos", type=int, default=37)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    b = Path(a.build)
    rng = np.random.default_rng(a.seed)
    pos = a.pos
    nblk = pos // 8 + 1
    if a.norms:
        W = np.load(a.norms)
        qn, kn = W[f"blk.{a.layer}.attn_q_norm.weight"], W[f"blk.{a.layer}.attn_k_norm.weight"]
    else:
        qn, kn = rng.uniform(0.5, 1.5, HD), rng.uniform(0.02, 0.06, HD)
    qn, kn = bf(qn), bf(kn)
    ang = pos * 1e6 ** (-np.arange(ROT // 2) / (HD // 2))
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    basis = rng.standard_normal((16, HD))
    hq = rng.standard_normal((NHL, HD)) + rng.standard_normal((NHL, 16)) @ basis * 0.6
    hk = rng.standard_normal((pos + 1, HD)) + rng.standard_normal((pos + 1, 16)) @ basis * 0.6
    hv = rng.standard_normal((pos + 1, HD)) * np.exp(rng.standard_normal(HD) * 0.3)
    k_all = np.array([norm(x, kn) for x in hk])
    v_all = np.array([norm(x) for x in hv])
    k_new = rope(norm(hk[pos].astype(np.float32).astype(np.float64), kn), c, s)
    q = np.array([rope(norm(x.astype(np.float32).astype(np.float64), qn), c, s) for x in hq])
    k_all[pos], v_all[pos] = k_new, norm(hv[pos].astype(np.float32).astype(np.float64))

    recs = KB.record(k_all.astype(np.float32), v_all.astype(np.float32))
    cache_recs = np.concatenate([recs[:pos], rng.integers(0, 256, (8 * nblk - pos, REC), dtype=np.uint8)])
    W_ = np.concatenate([KB.block(cache_recs[i:i + 8]) for i in range(0, 8 * nblk, 8)])
    X = np.zeros((5, CB), np.uint8)
    for i, row in enumerate([hq[0], hq[1], hk[pos], hv[pos]]):
        X[i, :4 * HD] = row.astype(np.float32).view(np.uint8)
    X[4, :2 * HD] = qn.astype(np.float32).astype(bfloat16).view(np.uint8)
    X[4, 2 * HD:4 * HD] = kn.astype(np.float32).astype(bfloat16).view(np.uint8)
    X[4, 4 * HD:4 * HD + 4 * ROT] = np.concatenate([c, s]).view(np.uint8)
    X[4, 4 * HD + 4 * ROT:4 * HD + 4 * ROT + 32] = np.array([pos, pos, 0, 0, 0, 0, 0, 0], np.int32).view(np.uint8)
    DBG = (NHL * HD * 2 + REC + QT + 128 + 63) // 64 * 64
    YB = DBG + 20 * HD
    X.tofile(b / "x.bin")
    W_.tofile(b / "w.bin")
    (b / "run.cfg").write_text(f"device\nxclbin G {b}/final.xclbin\nkernelx k G {b}/insts.bin\n"
                               f"buf x {X.size} {b}/x.bin\nbuf w {W_.size} {b}/w.bin\nbuf y {YB}\n"
                               f"run k x w y\ndump y {b}/y.bin {YB}\n")
    r = subprocess.run([str(RUNNER), str(b / "run.cfg")], capture_output=True, text=True, timeout=120)
    print(r.stdout.strip()[-400:], r.stderr.strip()[-400:])
    y = np.fromfile(b / "y.bin", np.uint8)
    og = y[:NHL * HD * 2].view(bfloat16).astype(np.float64).reshape(NHL, HD)
    rec = y[NHL * HD * 2:NHL * HD * 2 + REC]
    qa = y[NHL * HD * 2 + REC:NHL * HD * 2 + REC + QT]
    o = NHL * HD * 2 + REC + QT
    ml = y[o:o + 128].view(np.float32)
    dbg = y[DBG:]
    qk = dbg[:8 * HD].view(np.float32).astype(np.float64).reshape(2, HD)
    kb, vb = dbg[16 * HD:18 * HD].view(np.uint16), dbg[18 * HD:20 * HD].view(np.uint16)
    print(f"norms: q vs host {np.abs(qk - q).max() / np.abs(q).max():.4f}, k {np.abs(kb.view(bfloat16).astype(float) - k_new).max() / np.abs(k_new).max():.4f}")
    ok = True

    want = KB.record(kb[None], vb[None])[0]
    Kd, Vd = KB.kv(np.stack([rec, want]))
    dk, dv = np.abs(Kd[0] - Kd[1]).max(), np.abs(Vd[0] - Vd[1]).max()
    stepk, stepv = 2.0 ** (int(want[HD]) - KB.E0), 2.0 ** (int(want[HD + 1]) - KB.E0)
    print(f"record: {int((rec != want).sum())} bytes differ; exps got {rec[HD]},{rec[HD + 1]} want {want[HD]},{want[HD + 1]}; "
          f"max K diff {dk / stepk:.2f} steps, V {dv / stepv:.2f} steps; pad zero {not rec[HD + 2:HD + 8].any() and not rec[-8:].any()}")
    print("  differing bytes at", np.nonzero(rec != want)[0][:16])
    ok &= bool((rec == want).all())

    qv = tiles_to_q(qa)
    qwant = qk * np.log2(np.e)
    print(f"q tiles: rows 2-7 zero {not qv[NHL:].any()}; max rel diff {np.abs(qv[:NHL] - qwant).max() / np.abs(qwant).max():.4f}")
    ok &= not qv[NHL:].any() and np.abs(qv[:NHL] - qwant).max() <= np.abs(qwant).max() * 2 ** -6

    rec_all = np.concatenate([recs[:pos], rec[None]])
    k_all[pos], v_all[pos] = kb.view(bfloat16).astype(np.float64), vb.view(bfloat16).astype(np.float64)
    blocks = [(i, 8) for i in range(0, 8 * (nblk - 1), 8)] + [(8 * (nblk - 1), pos % 8 + 1)]
    ref = faithful(qv[:NHL], rec_all, blocks)
    ex = KB.attend_exact(qk, k_all, v_all)
    cf, ce = cos(og, ref).min(), cos(og, ex).min()
    df = np.abs(og - ref).max() / np.abs(ref).max()
    print(f"attention: vs the scorer's arithmetic cos {cf:.6f} max rel diff {df:.4f}; vs exact cos {ce:.6f}; "
          f"l {ml[16:16 + NHL]} m {ml[:NHL].view(np.int32)}")
    ok &= cf > 0.9999 and df < 0.02 and ce > 0.999
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
