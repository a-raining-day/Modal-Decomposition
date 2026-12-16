import sys
import itertools
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils import monotonic, give_monotony, Monotony, Monotony as M
from Modal_Decomposition.Utils.Peaks import find_peaks
from Modal_Decomposition.Base import Chunk


def ref_monotony(a):
    if a.size < 2:
        return M.Equal
    gt = int(np.sum(np.diff(a) > 0))
    lt = int(np.sum(np.diff(a) < 0))
    m = a.size - 1
    if gt == m:
        return M.StrictIncreasing
    if lt == m:
        return M.StrictDecreasing
    if gt == 0:
        return M.MixedDecreasing if lt > 0 else M.Equal
    if lt == 0:
        return M.MixedIncreasing
    return M.No


rng = np.random.default_rng(0)
bad = 0
for trial in range(400):
    n = int(rng.integers(1, 60))
    kind = trial % 6
    if kind == 0:
        a = np.sort(rng.standard_normal(n))
    elif kind == 1:
        a = np.sort(rng.standard_normal(n))[::-1]
    elif kind == 2:
        a = np.full(n, 3.0)
    elif kind == 3:
        a = rng.integers(0, 5, n).astype(float)
    elif kind == 4:
        a = np.sort(rng.standard_normal(n))
        if n > 1:
            a[rng.integers(1, n)] = a[0]
    else:
        a = rng.standard_normal(n)
    exp = ref_monotony(a)
    for cs in (1, 2, 3, 5, 8, 64):
        got = give_monotony(a, chunk_size=cs)
        if got is not exp:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH trial={trial} n={n} cs={cs} kind={kind} exp={exp} got={got} a={np.round(a,2)}")
        for mod in ("increasing", "decreasing", "monotonic"):
            for strict in (False, True):
                if mod == "monotonic":
                    exp_b = exp is not M.No and (exp in (M.StrictIncreasing, M.StrictDecreasing) if strict else True)
                elif mod == "increasing":
                    exp_b = all((a[1:] > a[:-1]) if strict else (a[1:] >= a[:-1]))
                else:
                    exp_b = all((a[1:] < a[:-1]) if strict else (a[1:] <= a[:-1]))
                got_b = monotonic(a, strict=strict, mod=mod, chunk_size=cs)
                if got_b != exp_b:
                    bad += 1
                    if bad <= 10:
                        print(f"MISMATCH-B trial={trial} n={n} cs={cs} kind={kind} mod={mod} strict={strict} exp={exp_b} got={got_b} a={np.round(a,2)}")
print("mismatches:", bad)

print("\n=== find_peaks backends agreement (no plateau) ===")
from scipy.signal import find_peaks as sp_find_peaks
bad = 0
for trial in range(200):
    n = int(rng.integers(3, 100))
    a = rng.standard_normal(n)
    for mode in ("max", "min", "both"):
        outs = {}
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            for backend in ("numpy", "scipy", "numba"):
                try:
                    outs[backend] = find_peaks(a, mod=mode, backend=backend, safe="safe")
                except Exception as e:
                    outs[backend] = ("ERR", type(e).__name__, str(e)[:40])
        ref = outs["scipy"]
        for backend in ("numpy", "numba"):
            if isinstance(ref, tuple) and isinstance(outs[backend], tuple):
                if not np.array_equal(outs[backend][0], ref[0]):
                    bad += 1
                    if bad <= 10:
                        print(f"peaks mismatch mode={mode} backend={backend} n={n} idx numpy={outs[backend][0]} scipy={ref[0]}")
            else:
                print("numba unavailable?", outs[backend])
print("peak mismatches (no plateau):", bad)

print("\n=== find_peaks with height/threshold/distance vs scipy ===")
bad = 0
for trial in range(100):
    n = int(rng.integers(5, 80))
    a = rng.standard_normal(n)
    for mode in ("max", "min"):
        for kw in (dict(height=0.0), dict(height=(-0.5, 0.5)), dict(threshold=0.1),
                   dict(distance=3), dict(height=0.2, distance=2)):
            with __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore")
                ref = find_peaks(a, mod=mode, backend="scipy", safe="safe", **kw)
                got = find_peaks(a, mod=mode, backend="numpy", safe="safe", **kw)
            if not np.array_equal(ref[0], got[0]):
                bad += 1
                if bad <= 8:
                    print(f"peaks-filter mismatch mode={mode} kw={kw} numpy={got[0]} scipy={ref[0]} a={np.round(a,2)}")
print("filtered peak mismatches:", bad)
