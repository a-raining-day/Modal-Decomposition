import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function

N, fs = 512, 500.0
t = np.arange(N) / fs
S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
     + 0.3 * np.sin(2 * np.pi * 150 * t))


def run(name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md.set_seed(42, verbose=False)
        return getattr(Function, name)(S, **kw)


print("=== prefix consistency: full run vs num_imf=k run ===")
for name, base in [("EMD", {}), ("CEEMDAN", dict(M=10)), ("ICEEMDAN", dict(M=10)),
                   ("EEMD", dict(M=10)), ("CEEMD", dict(M=10))]:
    full = run(name, num_imf=-1, **base)
    print(f"\n{name}: full K={full.IMFs.shape[0]}")
    for k in (1, 2, 3):
        part = run(name, num_imf=k, **base)
        n = min(k, full.IMFs.shape[0], part.IMFs.shape[0])
        if n == 0:
            print(f"  k={k}: empty")
            continue
        diff = float(np.max(np.abs(full.IMFs[:n] - part.IMFs[:n])))
        print(f"  k={k}: K={part.IMFs.shape[0]} prefix maxdiff(={n}) = {diff:.3e}")

print("\n=== full run residual equals residual of last prefix? ===")
for name, base in [("EMD", {}), ("CEEMDAN", dict(M=10)), ("ICEEMDAN", dict(M=10))]:
    full = run(name, num_imf=-1, **base)
    K = full.IMFs.shape[0]
    part = run(name, num_imf=K, **base)
    print(f"{name}: full K={K} part K={part.IMFs.shape[0]}"
          f" imfdiff={np.max(np.abs(full.IMFs - part.IMFs)) if K == part.IMFs.shape[0] else 'n/a'}"
          f" resdiff={np.max(np.abs(full.Res - part.Res)) if K == part.IMFs.shape[0] else 'n/a'}")
