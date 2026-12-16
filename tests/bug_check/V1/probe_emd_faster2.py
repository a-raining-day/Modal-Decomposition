import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function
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


for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(N))
    print(f"\n=== noisy 5+20 seed={seed} ===")
    for faster in (True, False):
        r = Function.EMD(S, num_imf=3, faster=faster, store_iter_info=True)
        print(f"  faster={faster!s:5s} K={r.IMFs.shape[0]} freqs={fr(r.IMFs)} "
              f"std={np.round(np.std(r.IMFs, axis=1), 3).tolist()} "
              f"iters={r.info['iterations']} sds={np.round(r.info['final_sd'], 5).tolist()}")
        print(f"           IMF row means={np.round(np.mean(r.IMFs, axis=1), 4).tolist()} "
              f"recon={np.max(np.abs(r.IMFs.sum(0) + r.Res - S)):.1e}")
    p = np.atleast_2d(np.asarray(P_EMD()(S, max_imf=3)))
    print(f"  pyemd    K={p.shape[0]} freqs={fr(p)} std={np.round(np.std(p, axis=1), 3).tolist()}")

    # check each native IMF's zero-crossing / extremum balance
    r = Function.EMD(S, num_imf=3, faster=False)
    for i, row in enumerate(r.IMFs):
        zc = int(np.sum(row[:-1] * row[1:] < 0))
        print(f"    faster=False IMF{i+1}: zeros={zc} min={row.min():.3f} max={row.max():.3f} "
              f"mean={row.mean():.4f} std={row.std():.3f}")
