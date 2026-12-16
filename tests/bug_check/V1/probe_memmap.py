import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class
from Modal_Decomposition.Base import Memory

METHODS = ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD",
           "EFD", "CEEFD", "MEMD", "SSA", "FMD", "LMD", "VMD", "EWT", "SVMD"]
KW = {
    "EMD": dict(num_imf=2), "EEMD": dict(num_imf=2, M=2), "CEEMD": dict(num_imf=2, M=2),
    "CEEMDAN": dict(num_imf=2, M=2), "ICEEMDAN": dict(num_imf=2, M=2),
    "RPSEMD": dict(num_imf=2, sin_smaple_num=2), "EFD": dict(max_IMFs=2), "CEEFD": dict(),
    "MEMD": dict(k=8, max_imf=1), "SSA": dict(window_size=16), "FMD": dict(K=2, max_iter=3),
    "LMD": dict(max_pf=2), "VMD": dict(num_imf=2, n=20), "EWT": dict(num_imfs=2),
    "SVMD": dict(num_modes=2, max_iter=10),
}

N = 256
rng = np.random.default_rng(0)
t = np.arange(N) / N
S = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)

print("=== output_memmap=True ===")
for name in METHODS:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.set_seed(42, verbose=False)
            r = getattr(Function, name)(S, **KW[name], output_memmap=True)
        kinds = []
        kinds.append(("IMFs", type(r.IMFs).__name__))
        if r.Res is not None:
            kinds.append(("Res", type(r.Res).__name__))
        info_mm = [k for k, v in r.info.items() if isinstance(v, np.memmap)]
        print(f"{name:9s} {kinds} memmap_in_info={info_mm}")
    except Exception as e:
        print(f"{name:9s} RAISED {type(e).__name__}: {str(e)[:90]}")

print("\n=== output_memmap type validation ===")
for bad in (1, 0, "yes", None):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.EFD(S, output_memmap=bad)
        kind = "memmap" if isinstance(r.IMFs, np.memmap) else "ndarray"
        print(f"output_memmap={bad!r:6} accepted ({kind})")
    except Exception as e:
        print(f"output_memmap={bad!r:6} rejected: {type(e).__name__}: {str(e)[:60]}")

print("\n=== memmap registry / cleanup ===")
print("registered before cleanup:", len(Memory._MM_FILES))
ok = Memory.cleanup_memmaps()
print("cleanup ->", ok, "registered after:", len(Memory._MM_FILES), "errors:", len(Memory._ERROR_FILES))

print("\n=== output_memmap equality with in-RAM path ===")
for name in METHODS:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.set_seed(42, verbose=False)
            a = getattr(Function, name)(S, **KW[name], output_memmap=False)
            md.set_seed(42, verbose=False)
            b = getattr(Function, name)(S, **KW[name], output_memmap=True)
        eq = np.array_equal(np.asarray(a.IMFs), np.asarray(b.IMFs))
        if not eq:
            print(f"{name:9s} MISMATCH maxdiff={np.max(np.abs(np.asarray(a.IMFs)-np.asarray(b.IMFs))):.3e}")
        else:
            print(f"{name:9s} equal")
    except Exception as e:
        print(f"{name:9s} RAISED {type(e).__name__}: {str(e)[:80]}")
Memory.cleanup_memmaps()
