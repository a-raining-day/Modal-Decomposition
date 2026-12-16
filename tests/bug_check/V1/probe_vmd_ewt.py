import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class

N = 1024
fs = 1000.0
t = np.arange(N) / fs
S = np.sin(2 * np.pi * 37 * t) + 0.5 * np.sin(2 * np.pi * 180 * t)

print("=== VMD quality vs iteration count (K=2, 37/180 Hz) ===")
for n in (50, 200, 500, 2000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md.set_seed(42, verbose=False)
        r = Function.VMD(S, num_imf=2, n=n, alpha=2000.0)
    rr = r.info.get("residual_ratio")
    w = r.info.get("omega_hz")
    print(f"n={n:5d} residual_ratio={rr:.3e} omega_hz={np.round(w, 3)} converged={r.info['converged']} n_iter={r.info['n_iter']}")

print("\n=== VMD quality vs alpha (K=2) ===")
for alpha in (500.0, 1000.0, 2000.0, 4000.0, 10000.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = Function.VMD(S, num_imf=2, n=1000, alpha=alpha)
    print(f"alpha={alpha:8.0f} residual={r.info['residual_ratio']:.3e} omega_hz={np.round(r.info['omega_hz'], 2)}")

print("\n=== VMD K=3 on 2-tone ===")
for n in (200, 1000):
    r = Function.VMD(S, num_imf=3, n=n)
    print(f"n={n} residual={r.info['residual_ratio']:.3e} omega_hz={np.round(r.info['omega_hz'], 2)}")

print("\n=== EWT on 2-tone ===")
r = Function.EWT(S, num_imfs=2, fs=fs)
print("shapes:", r.IMFs.shape, "res norm:", np.linalg.norm(r.Res), "sum err:", np.max(np.abs(r.IMFs.sum(0) + r.Res - S)))
print("boundaries:", r.info.get("boundaries"))
print("mfb shape:", getattr(r.info.get("mfb"), "shape", None))

print("\n=== EWT default num_imfs=8 on 2-tone, check reconstruction ===")
r = Function.EWT(S, fs=fs)
print("K=", r.IMFs.shape, "recon err:", np.max(np.abs(r.IMFs.sum(0) + r.Res - S)))
print("config:", r.config)

print("\n=== EWT output_memmap keyword ===")
r = Function.EWT(S, fs=fs, num_imfs=2, output_memmap=False)
print("ok:", type(r.IMFs).__name__)
try:
    r = Function.EWT(S, T=None, fs=fs, num_imfs=2, output_memmap=True)
    print("output_memmap=True ->", type(r.IMFs).__name__, type(r.Res).__name__)
except Exception as e:
    print("output_memmap=True raised:", type(e).__name__, e)
