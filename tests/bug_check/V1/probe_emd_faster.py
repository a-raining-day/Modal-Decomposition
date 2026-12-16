import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class
from PyEMD import EMD as P_EMD

N = 512
fs = 500.0
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, 1 / fs)


def fr(imfs):
    out = []
    for x in imfs:
        sp = np.abs(np.fft.rfft(x))
        out.append(round(float(freq[np.argmax(sp)]), 2))
    return out


signals = {
    "clean 5+20": np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t),
    "clean 5+20+80": np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.3 * np.sin(2 * np.pi * 80 * t),
    "clean 2+40": np.sin(2 * np.pi * 2 * t) + 0.7 * np.sin(2 * np.pi * 40 * t),
}

for label, S in signals.items():
    print(f"\n=== {label} ===")
    for faster in (True, False):
        r = Function.EMD(S, num_imf=4, faster=faster, store_iter_info=False)
        print(f"  native faster={faster!s:5s} K={r.IMFs.shape[0]} freqs={fr(r.IMFs)} "
              f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()} "
              f"recon={np.max(np.abs(r.IMFs.sum(0) + r.Res - S)):.1e}")
    r = Function.EMD(S, num_imf=4, faster=False, store_iter_info=True)
    print("  faster=False iterations per IMF:", r.info["iterations"], "final_sd:", np.round(r.info["final_sd"], 4))
    p = np.atleast_2d(np.asarray(P_EMD()(S, max_imf=4)))
    print(f"  pyemd         K={p.shape[0]} freqs={fr(p)} std={np.round(np.std(p, axis=1), 3).tolist()}")

print("\n=== does end() ever accept? (iterations vs internal_iter) ===")
S = signals["clean 5+20"]
for ii in (5, 10, 50, 200):
    r = Function.EMD(S, num_imf=3, faster=False, internal_iter=ii)
    print(f"  internal_iter={ii:4d} iterations={r.info['iterations']} freqs={fr(r.IMFs)}")
for ii in (5, 10, 50):
    r = Function.EMD(S, num_imf=3, faster=True, internal_iter=ii)
    print(f"  faster=True internal_iter={ii:4d} iterations={r.info['iterations']} freqs={fr(r.IMFs)}")
