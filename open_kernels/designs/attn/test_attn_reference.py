r"""Oracle regression check, no NPU: `python3 test_attn_reference.py`.

Guards the property the attention gate's saturated case probes: under qk_norm,
norm_rope is scale-invariant in x for BOTH weight placements. The post-RoPE
branch once skipped the RMS entirely (only the weight multiplied), so a
40x-scaled input produced a 40x-scaled reference and every HunYuan-shaped
geometry failed the gate against a correct kernel. eps=0 makes the invariance
exact; the eps case checks it holds to the eps's own (tiny) breaking of it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from attn_reference import cos_sin, norm_rope  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(2964)
    x = rng.normal(0, 0.6, (3, 128))
    w = rng.uniform(0.8, 1.2, (128,))
    cs = cos_sin(17, 128, 11158840.0)
    ok = True
    for post in (False, True):
        for interleaved in (False, True):
            y = norm_rope(x, w, cs, 0.0, True, post, interleaved=interleaved)
            for scale in (40.0, 0.01):
                ys = norm_rope(scale * x, w, cs, 0.0, True, post, interleaved=interleaved)
                good = np.allclose(ys, y, rtol=0, atol=1e-12)
                ok &= good
                print(f"{'PASS' if good else 'FAIL'} scale-invariance post={post} "
                      f"interleaved={interleaved} scale={scale} "
                      f"maxdiff={np.max(np.abs(ys - y)):.3g}")
            y_eps = norm_rope(x, w, cs, 1e-5, True, post, interleaved=interleaved)
            ys_eps = norm_rope(40.0 * x, w, cs, 1e-5, True, post, interleaved=interleaved)
            good = np.allclose(ys_eps, y_eps, rtol=1e-4, atol=1e-6)
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} scale-invariance(eps=1e-5) post={post} "
                  f"interleaved={interleaved} maxdiff={np.max(np.abs(ys_eps - y_eps)):.3g}")
    # The weight placement must actually move: with a non-uniform w the two
    # orders differ, with a uniform w they coincide (a scalar commutes).
    pre = norm_rope(x, w, cs, 0.0, True, False)
    post = norm_rope(x, w, cs, 0.0, True, True)
    good = not np.allclose(pre, post)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} post differs from pre for non-uniform w")
    ones = np.ones(128)
    good = np.allclose(norm_rope(x, ones, cs, 0.0, True, False),
                       norm_rope(x, ones, cs, 0.0, True, True), rtol=0, atol=1e-12)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} post == pre for uniform w")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
