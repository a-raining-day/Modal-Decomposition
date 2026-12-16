import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from PyEMD import CEEMDAN as P_CEEMDAN
import Modal_Decomposition as md
from Modal_Decomposition import Function

N, fs = 512, 500.0
t = np.arange(N) / fs
S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
     + 0.3 * np.sin(2 * np.pi * 150 * t))
freq = np.fft.rfftfreq(N, 1 / fs)


def desc(a):
    sp = np.abs(np.fft.rfft(a))
    return f"{freq[np.argmax(sp)]:6.1f}Hz/std{np.std(a):.3f}"


print("=== PyEMD CEEMDAN with epsilon matched to native noise_amp ===")
for eps in (0.005, 0.05, 0.1, 0.2, 0.3):
    np.random.seed(42)
    p = P_CEEMDAN(trials=50, epsilon=eps, parallel=False)(S, max_imf=3)
    p = np.atleast_2d(np.asarray(p))
    print(f"pyemd eps={eps:5.3f} K={p.shape[0]}: " + " | ".join(desc(x) for x in p))

print("\n=== native CEEMDAN same amplitudes ===")
for eps in (0.005, 0.05, 0.1, 0.2, 0.3):
    md.set_seed(42, verbose=False)
    r = Function.CEEMDAN(S, num_imf=3, M=50, noise_amp=eps)
    print(f"native eps={eps:5.3f} K={r.IMFs.shape[0]}: " + " | ".join(desc(x) for x in r.IMFs) +
          f" | Res std {np.std(r.Res):.3f}")

print("\n=== double-check whether PyEMD uses epsilon as std-relative multiplier ===")
import inspect
from PyEMD.CEEMDAN import CEEMDAN
src = inspect.getsource(CEEMDAN.ceemdan)
for line in src.splitlines():
    if "noise" in line or "epsilon" in line or "normal" in line:
        print("   ", line.strip()[:120])
