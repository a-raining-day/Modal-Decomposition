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
NO_RES = {"SSA", "VMD"}

N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
base = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)


def recon(r):
    total = np.sum(r.IMFs, axis=0) if r.IMFs.size else np.zeros(r.IMFs.shape[-1])
    if r.Res is not None:
        total = total + r.Res
    return total


print("=== sum(IMFs)+Res vs S ===")
for name in METHODS:
    for dt in (np.float64, np.float32):
        S = base.astype(dt)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = getattr(Function, name)(S, **KW[name])
            rec = recon(r)
            err = float(np.max(np.abs(rec - S)))
            rel = err / float(np.max(np.abs(S)))
            dtype_ok = (r.IMFs.dtype == np.dtype(dt)) if r.IMFs.size else True
            print(f"{name:9s} {np.dtype(dt).name:8s} K={r.IMFs.shape[0]:3d} "
                  f"abs_err={err:.3e} rel={rel:.1e} imf_dtype={r.IMFs.dtype} "
                  f"input_dtype_kept={dtype_ok} Res={'None' if r.Res is None else str(np.asarray(r.Res).dtype)}")
        except Exception as e:
            print(f"{name:9s} {np.dtype(dt).name:8s} RAISED {type(e).__name__}: {e}")
