"""
Diagnose the EMD ``faster=False`` branch.

The claim in the docs is that ``end()`` implements the PyEMD ``check_imf``
criteria.  We instrument ``EMD.end`` (runtime only -- the source tree is not
touched) to record which of its three conditions rejects a candidate, and we
compare the resulting decomposition with (a) ``faster=True`` and (b) PyEMD.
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


stats = {"calls": 0, "zc": 0, "sign": 0, "svar": 0, "std": 0, "span": 0}


def instrumented_end(self, h, h_old, up, dn):
    stats["calls"] += 1
    # condition 1 (replica)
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
        stats["zc"] += 1
        return False
    # condition 2 (replica, full interpolated envelopes)
    bad_up = int(np.sum(up < 0))
    bad_dn = int(np.sum(dn > 0))
    if bad_up or bad_dn:
        stats["sign"] += 1
        return False
    # condition 3
    delta = h_old - h
    span = float(np.max(h_old) - np.min(h_old))
    if span <= 0.0:
        stats["span"] += 1
        return True
    if float(np.dot(delta, delta)) / span < 0.001:
        stats["svar"] += 1
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        std = float(np.sum((delta / h) ** 2))
    if std < 0.2:
        stats["std"] += 1
        return True
    stats["sign"] += 0
    return False


orig_end = EMD.end
EMD.end = instrumented_end

print("=== instrumented end(): rejection reasons, faster=False, num_imf=3 ===")
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(N))
    for k in stats:
        stats[k] = 0
    r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
    print(f"seed={seed}: calls={stats['calls']} reject(zc)={stats['zc']} "
          f"reject(envelope sign)={stats['sign']} accept(svar)={stats['svar']} "
          f"accept(std)={stats['std']}  iters={r.info['iterations']} freqs={fr(r.IMFs)} "
          f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()}")

EMD.end = orig_end

print("\n=== control: replace condition 2 with PyEMD's extrema-value test ===")


def pyemd_style_end(self, h, h_old, up, dn):
    """PyEMD check_imf: 'local max > 0 and local min < 0' using EXTREMA VALUES.

    ``up``/``dn`` are the interpolated envelopes, but the extrema-value test is
    exactly ``np.any(up[peaks] < 0)``-free: for a spline through the maxima the
    maxima are by definition the spline's interpolation points, so we can test
    the *values* by re-detecting extrema on the candidate.
    """
    s1, s2 = h[:-1], h[1:]
    zc = int(np.sum(s1 * s2 < 0))
    m_idx, m_val = find_peaks(h, mod="max", safe="safe")
    n_idx, n_val = find_peaks(h, mod="min", safe="safe")
    if abs(zc - (m_idx.size + n_idx.size)) > 1:
        return False
    if np.any(m_val <= 0) or np.any(n_val >= 0):
        return False
    delta = h_old - h
    span = float(np.max(h_old) - np.min(h_old))
    if span <= 0.0:
        return True
    if float(np.dot(delta, delta)) / span < 0.001:
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        std = float(np.sum((delta / h) ** 2))
    return std < 0.2


EMD.end = pyemd_style_end
print("faster=False with extrema-value sign test:")
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(N))
    r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
    print(f"  seed={seed}: iters={r.info['iterations']} freqs={fr(r.IMFs)} "
          f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()}")
    p = np.atleast_2d(np.asarray(P_EMD()(S, max_imf=3)))
    print(f"            pyemd freqs={fr(p)} std={np.round(np.std(p, axis=1), 3).tolist()}")
EMD.end = orig_end
