"""Pin down the exact criterion behind the EMD faster=False degradation.

PyEMD defaults are svar_thr=0.001, std_thr=0.2, energy_ratio_thr=0.2 -- the
first two match the native ``end()`` exactly.  The native ``end()`` instead
has an extra narrowband test and uses the interpolated envelopes for the sign
test, and it omits PyEMD's energy-ratio test.
"""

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


def make_end(use_zc, sign_on_extrema, use_energy, svar=0.001, std=0.2, er=0.2):
    def end(self, h, h_old, up, dn):
        m_idx, m_val = find_peaks(h, mod="max", safe="safe")
        n_idx, n_val = find_peaks(h, mod="min", safe="safe")
        if use_zc:
            s1, s2 = h[:-1], h[1:]
            zc = int(np.sum(s1 * s2 < 0))
            if np.any(h == 0):
                indz = np.nonzero(h == 0)[0]
                if np.any(np.diff(indz) == 1):
                    zero = h == 0
                    dz = np.diff(np.concatenate(([0], zero, [0])))
                    zc += int(np.nonzero(dz == 1)[0].size)
            if abs(zc - (m_idx.size + n_idx.size)) > 1:
                return False
        if sign_on_extrema:
            if m_val.size and np.any(m_val < 0):
                return False
            if n_val.size and np.any(n_val > 0):
                return False
        else:
            if np.any(up < 0) or np.any(dn > 0):
                return False
        delta = h_old - h
        span = float(np.max(h_old) - np.min(h_old))
        if span <= 0.0:
            return True
        d2 = float(np.dot(delta, delta))
        if d2 / span < svar:
            return True
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = float(np.sum((delta / h) ** 2))
        if sd < std:
            return True
        if use_energy:
            old2 = float(np.dot(h_old, h_old))
            if old2 > 0 and d2 / old2 < er:
                return True
        return False

    return end


orig = EMD.end
cases = [
    ("native: zc + full-envelope sign", dict(use_zc=True, sign_on_extrema=False, use_energy=False)),
    ("native + energy ratio", dict(use_zc=True, sign_on_extrema=False, use_energy=True)),
    ("native, extrema-value sign", dict(use_zc=True, sign_on_extrema=True, use_energy=False)),
    ("no zc + full-envelope sign", dict(use_zc=False, sign_on_extrema=False, use_energy=False)),
    ("PyEMD: no zc + extrema sign + energy", dict(use_zc=False, sign_on_extrema=True, use_energy=True)),
    ("no zc + extrema sign (no energy)", dict(use_zc=False, sign_on_extrema=True, use_energy=False)),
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
        five = [f for f in freqs if abs(f - 5) <= 1]
        rows.append(f"s{seed}:{freqs} it={max(r.info['iterations']):2d} five={'Y' if five else 'N'}")
    print(f"{label:42s} " + " | ".join(rows))

EMD.end = orig
