import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function


def imf_freqs(imfs, fs, N):
    out = []
    for imf in imfs:
        sp = np.abs(np.fft.rfft(imf))
        f = np.fft.rfftfreq(N, 1 / fs)
        out.append(float(f[np.argmax(sp)]))
    return np.round(out, 2)


def imf_std(imfs):
    return np.round(np.std(imfs, axis=1), 4)


for N, fs in [(512, 500.0), (1024, 500.0)]:
    rng = np.random.default_rng(0)
    t = np.arange(N) / fs
    S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
         + 0.3 * np.sin(2 * np.pi * 150 * t))
    print(f"\n########## N={N} fs={fs} (tones 10 / 70 / 150 Hz) ##########")
    for name in ("EMD", "CEEMDAN", "ICEEMDAN", "CEEMD", "EEMD"):
        for M in (10, 50, 100):
            kw = dict(num_imf=3)
            if name in ("EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN"):
                kw["M"] = M
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    md.set_seed(42, verbose=False)
                    r = Function.__dict__[name](S, **kw)
                print(f"  {name:9s} M={M:3d} K={r.IMFs.shape[0]} "
                      f"freqs={imf_freqs(r.IMFs, fs, N)} "
                      f"std={imf_std(r.IMFs)} "
                      f"recon={np.max(np.abs(r.IMFs.sum(0)+r.Res-S)):.1e}")
            except Exception as e:
                print(f"  {name:9s} M={M:3d} RAISED {type(e).__name__}: {str(e)[:70]}")
    print()
