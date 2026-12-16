"""Further isolate EMD.end: thresholds vs envelope-sign test vs zc test."""

import sys
import numpy as np
from pathlib import Path

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition import Function
from Modal_Decomposition.EMD import EMD
from Modal_Decomposition.Utils.Peaks import find_peaks

N, fs = 512, 500.0
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, 1 / fs)


def fr(imfs):
    return [round(float(freq[np.argmax(np.abs(np.fft.rfft(x)))]), 2) for x in imfs]


def make_end(use_zc, use_sign, svar_thr, std_thr):
    def end(self, h, h_old, up, dn):
        if use_zc:
            s1, s2 = h[:-1], h[1:]
            zc = int(np.sum(s1 * s2 < 0))
            if np.any(h == 0):
                indz = np.nonzero(h == 0)[0]
                if np.any(np.diff(indz) == 1):
                    zero = h == 0
                    dz = np.diff(np.concatenate(([0], zero, [0])))
                    zc += int(np.nonzero(dz == 1)[0].size)
            m_idx, _ = find_peaks(h, mod="max", safe="safe")
            n_idx, _ = find_peaks(h, mod="min", safe="safe")
            if abs(zc - (m_idx.size + n_idx.size)) > 1:
                return False
        if use_sign and (np.any(up < 0) or np.any(dn > 0)):
            return False
        delta = h_old - h
        span = float(np.max(h_old) - np.min(h_old))
        if span <= 0.0:
            return True
        if float(np.dot(delta, delta)) / span < svar_thr:
            return True
        with np.errstate(divide="ignore", invalid="ignore"):
            std = float(np.sum((delta / h) ** 2))
        return std < std_thr

    return end


orig = EMD.end
cases = [
    ("native (zc+sign, 0.001/0.2)", dict(use_zc=True, use_sign=True, svar_thr=0.001, std_thr=0.2)),
    ("thresholds only (0.05/0.05)", dict(use_zc=True, use_sign=True, svar_thr=0.05, std_thr=0.05)),
    ("no sign test", dict(use_zc=True, use_sign=False, svar_thr=0.001, std_thr=0.2)),
    ("no zc test", dict(use_zc=False, use_sign=True, svar_thr=0.001, std_thr=0.2)),
    ("PyEMD-style (no zc, no sign? sign kept, 0.05)", dict(use_zc=False, use_sign=True, svar_thr=0.05, std_thr=0.05)),
]

for label, kw in cases:
    EMD.end = make_end(**kw)
    rows = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
             + 0.05 * rng.standard_normal(N))
        r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
        freqs = fr(r.IMFs)
        rows.append(f"seed{seed}:{freqs} iters{max(r.info['iterations'])}")
    print(f"{label:55s} " + " | ".join(rows))

EMD.end = orig
