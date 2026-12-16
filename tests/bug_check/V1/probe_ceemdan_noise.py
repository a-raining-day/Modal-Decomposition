import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function
from PyEMD import CEEMDAN as P_CEEMDAN

N, fs = 512, 500.0
t = np.arange(N) / fs
S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
     + 0.3 * np.sin(2 * np.pi * 150 * t))
freq = np.fft.rfftfreq(N, 1 / fs)


def desc(a):
    sp = np.abs(np.fft.rfft(a))
    return f"peak={freq[np.argmax(sp)]:6.2f} std={np.std(a):.4f}"


print("=== CEEMDAN as a function of noise_amp (M=50, num_imf=3) ===")
for na in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
    md.set_seed(42, verbose=False)
    r = Function.CEEMDAN(S, num_imf=3, M=50, noise_amp=na)
    print(f"noise_amp={na:5.3f} K={r.IMFs.shape[0]}  " +
          " | ".join(desc(imf) for imf in r.IMFs) +
          f" | Res std={np.std(r.Res):.3f}")

print("\n=== PyEMD CEEMDAN for reference ===")
for trials, nw in [(50, 0.05), (50, 0.2), (50, 0.005)]:
    np.random.seed(42)
    p = P_CEEMDAN(trials=trials, noise_width=nw, parallel=False)(S, max_imf=3)
    p = np.atleast_2d(np.asarray(p))
    print(f"pyemd trials={trials} noise_width={nw}: " + " | ".join(desc(imf) for imf in p))

print("\n=== ICEEMDAN vs noise_amp (M=50, num_imf=3) ===")
for na in (0.005, 0.02, 0.05, 0.3):
    md.set_seed(42, verbose=False)
    r = Function.ICEEMDAN(S, num_imf=3, M=50, noise_amp=na)
    print(f"noise_amp={na:5.3f} K={r.IMFs.shape[0]}  " +
          " | ".join(desc(imf) for imf in r.IMFs) +
          f" | Res std={np.std(r.Res):.3f}")
