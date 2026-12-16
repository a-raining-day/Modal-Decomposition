import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils import mirror, MIRROR_MODS
from Modal_Decomposition.Utils.Poly import fast_poly

rng = np.random.default_rng(0)
print("=== mirror: structural invariants across modes / nbsym / signals ===")
problems = 0
for trial in range(60):
    n = int(rng.integers(20, 200))
    t = np.linspace(0, 1, n)
    freqs = rng.uniform(1, 10, size=2)
    S = np.sin(2 * np.pi * freqs[0] * t) + 0.5 * np.sin(2 * np.pi * freqs[1] * t)
    for mod in ("extrema", "polynomial", "parallel", "BLCSE"):
        for nbsym in (0, 1, 2, 3, 4):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    T, A, is_max = mirror(S, mod=mod, nbsym=nbsym, poly_order=2, time_poly_order=2)
            except Exception as e:
                if "nbsym must be" in str(e) or "no extrema" in str(e) or "at least" in str(e) or "BLCSE" in str(e):
                    continue
                problems += 1
                print(f"  RAISED mod={mod} nbsym={nbsym} n={n}: {type(e).__name__}: {str(e)[:80]}")
                continue
            # invariants
            if np.any(np.diff(T) <= 0):
                problems += 1
                print(f"  NON-INCREASING T mod={mod} nbsym={nbsym} n={n}: {T}")
            if T.size != A.size or T.size != is_max.size:
                problems += 1
                print(f"  SIZE MISMATCH mod={mod} nbsym={nbsym}: {T.size}/{A.size}/{is_max.size}")
            if T.size >= 2:
                alt = np.all(is_max[1:] != is_max[:-1])
                if not alt:
                    problems += 1
                    print(f"  NOT ALTERNATING mod={mod} nbsym={nbsym} n={n}: {is_max.astype(int)}")
print("structural problems:", problems)

print("\n=== mirror mode exact values ===")
S = np.arange(6.0)
print("S=arange(6), nbsym=2 ->", mirror(S, nbsym=2).tolist(), "(doc: [2,1,0,1,2,3,4,5,4,3])")
print("nbsym=0 ->", mirror(S, nbsym=0).tolist())
print("nbsym=5 (== len-1) ->", mirror(S, nbsym=5).tolist())
print("nbsym=6 (> len-1) ->", mirror(S, nbsym=6).tolist())
S1 = np.array([7.0])
print("len-1 signal, nbsym=3 ->", mirror(S1, nbsym=3).tolist())

print("\n=== T handling in mirror modes ===")
n = 100
t = np.linspace(0, 1, n)
S = np.sin(2 * np.pi * 5 * t)
for desc_t in (None, t, t[::-1]):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = mirror(S, T=desc_t, mod="extrema", nbsym=2, verbose=True)
            print(f"T={type(desc_t).__name__}: T_range=({out[0][0]:.3f},{out[0][-1]:.3f}) n={out[0].size} warn={[str(x.message)[:40] for x in w]}")
        except Exception as e:
            print(f"T={type(desc_t).__name__}: RAISED {type(e).__name__}: {str(e)[:70]}")

print("\n=== fast_poly vs np.polyfit ===")
bad = 0
for trial in range(100):
    m = int(rng.integers(3, 20))
    x = np.sort(rng.standard_normal(m)) * 10 + 5
    y = rng.standard_normal(m)
    order = int(rng.integers(1, min(m, 5) + 1))
    xnew = np.linspace(x.min() - 2, x.max() + 2, 7)
    got = fast_poly(x, y, order, xnew, safe="safe")
    coef = np.polyfit(x, y, order)
    ref = np.polyval(coef, xnew)
    err = np.max(np.abs(got - ref))
    if err > 1e-8:
        bad += 1
        print(f"  mismatch m={m} order={order} err={err:.2e}")
print("fast_poly mismatches:", bad)
