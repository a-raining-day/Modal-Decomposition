import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function

from PyEMD import EMD as P_EMD, EEMD as P_EEMD, CEEMDAN as P_CEEMDAN

N = 512
fs = 500.0
rng = np.random.default_rng(0)
t = np.arange(N) / fs
S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
     + 0.3 * np.sin(2 * np.pi * 150 * t))
S_clean = S.copy()
S = S + 0.03 * rng.standard_normal(N)


def imf_freqs(imfs, fs):
    out = []
    for imf in imfs:
        sp = np.abs(np.fft.rfft(imf))
        f = np.fft.rfftfreq(imf.size, 1 / fs)
        out.append(float(f[np.argmax(sp)]))
    return out


print("=== native EMD vs PyEMD ===")
r = Function.EMD(S, num_imf=3)
p = P_EMD()(S, max_imf=3)
print("native K:", r.IMFs.shape, "freqs:", np.round(imf_freqs(r.IMFs, fs), 2))
print("pyemd  K:", np.asarray(p).shape, "freqs:", np.round(imf_freqs(np.atleast_2d(p), fs), 2))
print("native recon err:", np.max(np.abs(r.IMFs.sum(0) + r.Res - S)))
print("native IMF std:", np.round(np.std(r.IMFs, axis=1), 4))
print("native IMF mean:", np.round(np.mean(r.IMFs, axis=1), 2e-9 if False else 6))

print("\n=== native EEMD vs PyEMD EEMD (M=10) ===")
md.set_seed(42, verbose=False)
np.random.seed(42)
r = Function.EEMD(S, num_imf=3, M=10)
md.set_seed(42, verbose=False)
np.random.seed(42)
p = P_EEMD(trials=10, noise_width=0.3, parallel=False)(S, max_imf=3)
print("native K:", r.IMFs.shape, "freqs:", np.round(imf_freqs(r.IMFs, fs), 2))
print("pyemd  K:", np.asarray(p).shape, "freqs:", np.round(imf_freqs(np.atleast_2d(np.asarray(p)), fs), 2))

print("\n=== native CEEMDAN vs PyEMD CEEMDAN (M=10) ===")
md.set_seed(42, verbose=False)
np.random.seed(42)
r = Function.CEEMDAN(S, num_imf=3, M=10)
md.set_seed(42, verbose=False)
np.random.seed(42)
try:
    p = P_CEEMDAN(trials=10, parallel=False)(S, max_imf=3)
    print("native K:", r.IMFs.shape, "freqs:", np.round(imf_freqs(r.IMFs, fs), 2))
    print("pyemd  K:", np.asarray(p).shape, "freqs:", np.round(imf_freqs(np.atleast_2d(np.asarray(p)), fs), 2))
except Exception as e:
    print("PyEMD CEEMDAN raised:", type(e).__name__, e)

print("\n=== EMD on noise-free 3-tone: expected 3 IMFs at 10/70/150 ===")
for num_imf in (-1, 1, 2, 3, 4):
    r = Function.EMD(S_clean, num_imf=num_imf)
    print(f"num_imf={num_imf:2d} -> K={r.IMFs.shape[0]} freqs={np.round(imf_freqs(r.IMFs, fs), 1)} recon_err={np.max(np.abs(r.IMFs.sum(0)+r.Res-S_clean)):.1e}")
