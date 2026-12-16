"""
Control experiment: replace EMD.end with PyEMD's check_imf criteria
(no zero-crossing/extrema narrowband test) at runtime, keeping the rest of the
native sifting loop unchanged.  If the decomposition quality then matches
PyEMD, the extra narrowband test is the cause of the ``faster=False``
degradation.
"""

import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function
from Modal_Decomposition.EMD import EMD
from Modal_Decomposition.Utils.Peaks import find_peaks
from PyEMD import EMD as P_EMD

N, fs = 512, 500.0
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, 1 / fs)


def fr(imfs):
    out = []
    for x in imfs:
        sp = np.abs(np.fft.rfft(x))
        out.append(round(float(freq[np.argmax(sp)]), 2))
    return out


def pyemd_only(self, h, h_old, up, dn):
    """PyEMD check_imf: extrema sign + (svar | std) only."""
    m_idx, m_val = find_peaks(h, mod="max", safe="safe")
    n_idx, n_val = find_peaks(h, mod="min", safe="safe")
    if m_val.size and np.any(m_val < 0):
        return False
    if n_val.size and np.any(n_val > 0):
        return False
    delta = h_old - h
    span = float(np.max(h_old) - np.min(h_old))
    if span <= 0.0:
        return True
    if float(np.dot(delta, delta)) / span < 0.05:      # PyEMD svar_thr default
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        std = float(np.sum((delta / h) ** 2))
    return std < 0.05                                   # PyEMD std_thr default


orig = EMD.end
EMD.end = pyemd_only

print("=== faster=False with PyEMD-only check ===")
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(N))
    r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
    print(f"  seed={seed}: iters={r.info['iterations']} freqs={fr(r.IMFs)} "
          f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()} "
          f"recon={np.max(np.abs(r.IMFs.sum(0) + r.Res - S)):.1e}")
    p = np.atleast_2d(np.asarray(P_EMD()(S, max_imf=3)))
    print(f"           pyemd freqs={fr(p)} std={np.round(np.std(p, axis=1), 3).tolist()}")

EMD.end = orig
