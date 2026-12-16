"""
Isolate which part of ``EMD.end`` causes the ``faster=False`` degradation.

Control A (already run elsewhere): PyEMD's full check (no narrowband test +
PyEMD thresholds) restores normal separation.

Control B (here): keep the native envelope-sign test and native thresholds,
drop ONLY the zero-crossing/extrema narrowband test.  If the decomposition
recovers the 5 Hz tone, that single condition is the cause.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function
from Modal_Decomposition.EMD import EMD
from Modal_Decomposition.Utils.Peaks import find_peaks

N, fs = 512, 500.0
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, 1 / fs)


def fr(imfs):
    return [round(float(freq[np.argmax(np.abs(np.fft.rfft(x)))]), 2) for x in imfs]


def end_no_zc(self, h, h_old, up, dn):
    # condition 2 (unchanged)
    if np.any(up < 0) or np.any(dn > 0):
        return False
    # condition 3 (unchanged native thresholds)
    delta = h_old - h
    span = float(np.max(h_old) - np.min(h_old))
    if span <= 0.0:
        return True
    if float(np.dot(delta, delta)) / span < 0.001:
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        std = float(np.sum((delta / h) ** 2))
    return std < 0.2


orig = EMD.end
EMD.end = end_no_zc
print("=== faster=False, zc/extrema condition removed only ===")
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(N))
    r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
    print(f"  seed={seed}: iters={r.info['iterations']} freqs={fr(r.IMFs)} "
          f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()}")
EMD.end = orig
