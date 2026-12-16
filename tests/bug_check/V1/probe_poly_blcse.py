import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils.Poly import fast_poly

rng = np.random.default_rng(0)
bad = 0
worst = 0.0
for trial in range(500):
    m = int(rng.integers(3, 30))
    x = np.sort(rng.standard_normal(m)) * 10 + 5
    y = rng.standard_normal(m)
    order = int(rng.integers(1, m))          # well-posed: order < m
    xnew = np.linspace(x.min() - 2, x.max() + 2, 7)
    got = fast_poly(x, y, order, xnew, safe="safe")
    coef = np.polyfit(x, y, order)
    ref = np.polyval(coef, xnew)
    err = float(np.max(np.abs(got - ref)))
    worst = max(worst, err)
    if err > 1e-8:
        bad += 1
        if bad <= 5:
            print(f"mismatch m={m} order={order} err={err:.2e}")
print("fast_poly well-posed mismatches:", bad, "worst:", worst)

print("\n=== extreme scales ===")
for scale in (1e-12, 1.0, 1e12):
    x = np.linspace(0, 1, 20) * scale + 5 * scale
    y = np.sin(np.linspace(0, 3, 20))
    xnew = np.linspace(-0.1, 1.1, 5) * scale + 5 * scale
    got = fast_poly(x, y, 2, xnew, safe="safe")
    # affine-invariant reference
    coef = np.polyfit(x, y, 2)
    ref = np.polyval(coef, xnew)
    print(f"scale={scale:g}: max|fast-fit|={np.max(np.abs(got-ref)):.2e}")

print("\n=== minimal BLCSE non-alternation repro ===")
from Modal_Decomposition.Utils import mirror, MIRROR_MODS
n = 79
t = np.linspace(0, 1, n)
S = np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.sin(2 * np.pi * 2.0 * t)
T, A, is_max = mirror(S, mod="BLCSE", nbsym=1)
print("n=79 is_max:", is_max.astype(int))
print("alternating:", np.all(is_max[1:] != is_max[:-1]))
print("T:", np.round(T, 4))
print("diffs positive:", np.all(np.diff(T) > 0))

# the offending case from fuzz: find one
rng2 = np.random.default_rng(0)
for trial in range(60):
    n = int(rng2.integers(20, 200))
    tt = np.linspace(0, 1, n)
    freqs = rng2.uniform(1, 10, size=2)
    S = np.sin(2 * np.pi * freqs[0] * tt) + 0.5 * np.sin(2 * np.pi * freqs[1] * tt)
    for nbsym in (1, 2, 3, 4):
        T, A, is_max = mirror(S, mod="BLCSE", nbsym=nbsym)
        if not np.all(is_max[1:] != is_max[:-1]):
            print(f"\nrepro trial={trial} n={n} nbsym={nbsym} freqs={np.round(freqs,3)}")
            print("is_max:", is_max.astype(int))
            print("T last 6:", np.round(T[-6:], 3), "types:", is_max[-6:].astype(int))
            break
    else:
        continue
    break
