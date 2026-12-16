import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class

N = 512
rng = np.random.default_rng(0)
t = np.linspace(0, 1, N, endpoint=False)
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N))


def freqs(imfs):
    f = np.fft.rfftfreq(N, 1 / N)
    return [round(float(f[np.argmax(np.abs(np.fft.rfft(x)))]), 1) for x in imfs]


print("=== EMD mirror_mod / nbsym / faster / backends ===")
for mm in ("mirror", "extrema", "polynomial", "parallel", "BLCSE"):
    for nbsym in (0, 2, 4):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = Function.EMD(S, num_imf=3, mirror_mod=mm, nbsym=nbsym)
            err = np.max(np.abs(r.IMFs.sum(0) + r.Res - S))
            print(f"  mirror_mod={mm:10s} nbsym={nbsym} K={r.IMFs.shape[0]} err={err:.1e}")
        except Exception as e:
            print(f"  mirror_mod={mm:10s} nbsym={nbsym} RAISED {type(e).__name__}: {str(e)[:70]}")
for faster in (True, False):
    for backend in ("numpy", "scipy", "numba"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = Function.EMD(S, num_imf=3, faster=faster, peaks_backend=backend)
            print(f"  faster={faster!s:5s} peaks={backend:6s} K={r.IMFs.shape[0]} freqs={freqs(r.IMFs)}")
        except Exception as e:
            print(f"  faster={faster!s:5s} peaks={backend:6s} RAISED {type(e).__name__}: {str(e)[:70]}")

print("\n=== EMD internal_iter / poly_order edge ===")
for ii in (-1, 0, 1, 50, 1000):
    try:
        r = Function.EMD(S, num_imf=2, internal_iter=ii)
        print(f"  internal_iter={ii:5d} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  internal_iter={ii:5d} RAISED {type(e).__name__}: {str(e)[:70]}")
for po in (1, 2, 3, 10):
    try:
        r = Function.EMD(S, num_imf=2, nbsym=4, mirror_mod="polynomial", poly_order=po, time_poly_order=po)
        print(f"  poly_order={po} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  poly_order={po} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== pre_decompose_noise (CEEMDAN / ICEEMDAN) ===")
for name in ("CEEMDAN", "ICEEMDAN"):
    for pre in (False, True):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = getattr(Function, name)(S, num_imf=3, M=4, pre_decompose_noise=pre)
            err = np.max(np.abs(r.IMFs.sum(0) + r.Res - S))
            print(f"  {name:9s} pre_decompose_noise={pre!s:5s} K={r.IMFs.shape[0]} err={err:.1e}")
        except Exception as e:
            print(f"  {name:9s} pre_decompose_noise={pre!s:5s} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== SSA internal: OLA(rect) vs diagonal_average_fast ===")
g = np.random.default_rng(3).standard_normal((5, 7))
for L, s in ((3, 1), (4, 1), (4, 2), (5, 3)):
    K = g.shape[1]
    block = g[:L, :]                       # X_rec must be (L, K)
    a = Class.SSA.diagonal_average_fast(block, L, K, s)
    win = np.ones(L)
    b = Class.SSA._ola_windowed(block, win, L, s, K)
    print(f"  L={L} stride={s}: maxdiff={np.max(np.abs(a - b)):.1e} len={a.size}")
