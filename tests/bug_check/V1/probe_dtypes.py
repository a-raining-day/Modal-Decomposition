import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function

METHODS = ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD",
           "EFD", "CEEFD", "MEMD", "SSA", "FMD", "LMD", "VMD", "EWT", "SVMD"]
KW = {
    "EMD": dict(num_imf=3),
    "EEMD": dict(num_imf=3, M=3),
    "CEEMD": dict(num_imf=3, M=3),
    "CEEMDAN": dict(num_imf=3, M=3),
    "ICEEMDAN": dict(num_imf=3, M=3),
    "RPSEMD": dict(num_imf=3, sin_smaple_num=2),
    "EFD": dict(max_IMFs=3),
    "CEEFD": dict(),
    "MEMD": dict(k=16, max_imf=2),
    "SSA": dict(window_size=32),
    "FMD": dict(K=2, max_iter=5),
    "LMD": dict(max_pf=3),
    "VMD": dict(num_imf=3, n=50),
    "EWT": dict(num_imfs=3),
    "SVMD": dict(num_modes=3, max_iter=30),
}

N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
base = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)

variants = {
    "float64": base.astype(np.float64),
    "float32": base.astype(np.float32),
    "int64  ": np.round(base * 100).astype(np.int64),
    "bool   ": (base > 0),
}

print("=== dtype matrix over public facade (T omitted) ===")
for name in METHODS:
    row = []
    for label, sig in variants.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = getattr(Function, name)(sig, **KW[name])
            row.append(f"{label}:OK{tuple(r.IMFs.shape)}")
        except Exception as e:
            row.append(f"{label}:{type(e).__name__}({str(e)[:48]})")
    print(f"{name:9s} " + " | ".join(row))
