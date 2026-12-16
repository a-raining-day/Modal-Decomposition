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
    "EMD": dict(num_imf=2),
    "EEMD": dict(num_imf=2, M=2),
    "CEEMD": dict(num_imf=2, M=2),
    "CEEMDAN": dict(num_imf=2, M=2),
    "ICEEMDAN": dict(num_imf=2, M=2),
    "RPSEMD": dict(num_imf=2, sin_smaple_num=2),
    "EFD": dict(max_IMFs=2),
    "CEEFD": dict(),
    "MEMD": dict(k=8, max_imf=1),
    "SSA": dict(window_size=4),
    "FMD": dict(K=1, max_iter=3),
    "LMD": dict(max_pf=2),
    "VMD": dict(num_imf=2, n=20),
    "EWT": dict(num_imfs=2),
    "SVMD": dict(num_modes=2, max_iter=10),
}


def run(name, S, label):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.set_seed(42, verbose=False)
            r = getattr(Function, name)(S, **KW[name])
        K = r.IMFs.shape[0]
        if r.IMFs.size:
            finite = bool(np.all(np.isfinite(r.IMFs)))
        else:
            finite = True
        rec = np.sum(r.IMFs, axis=0) if r.IMFs.size else np.zeros(np.asarray(S).shape[-1])
        if r.Res is not None:
            rec = rec + r.Res
        err = float(np.max(np.abs(np.asarray(rec) - np.asarray(S, dtype=float)))) if np.size(S) else 0.0
        return f"OK K={K} finite={finite} recon_err={err:.1e}"
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:70]}"


cases = {}
for n in (1, 2, 3, 4, 5, 6, 7, 8, 12):
    tt = np.arange(n) / max(n, 1)
    cases[f"n={n}"] = np.sin(2 * np.pi * tt)
cases["const"] = np.ones(64)
cases["zeros"] = np.zeros(64)
cases["impulse"] = (np.arange(64) == 32).astype(float)
cases["ramp"] = np.linspace(-1, 1, 64)
cases["step"] = np.r_[np.zeros(32), np.ones(32)]
cases["huge"] = 1e12 * np.sin(np.linspace(0, 20, 64))
cases["tiny"] = 1e-12 * np.sin(np.linspace(0, 20, 64))

for label, S in cases.items():
    print(f"\n--- {label} (N={np.size(S)}) ---")
    for name in METHODS:
        print(f"  {name:9s} {run(name, S, label)}")
