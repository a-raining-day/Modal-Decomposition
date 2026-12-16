import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class


def sig(n=256, seed=0, kind="two"):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n, endpoint=False)
    if kind == "two":
        return np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(n)
    if kind == "amfm":
        return (1 + 0.5 * np.sin(2 * np.pi * 2 * t)) * np.sin(2 * np.pi * 15 * t)
    return np.sin(2 * np.pi * 3 * t) + 0.4 * np.sin(2 * np.pi * 11 * t) + 0.2 * np.sin(2 * np.pi * 33 * t)


S = sig()

print("=== LMD options ===")
for env in ("midpoint", "hilbert"):
    for hmod in ("scipy", "FHT"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = Function.LMD(S, max_pf=3, envelope=env, hilbert_mod=hmod)
            err = np.max(np.abs(r.IMFs.sum(0) + r.Res - S))
            print(f"  env={env:9s} hilbert_mod={hmod:5s} K={r.IMFs.shape[0]} err={err:.1e}")
        except Exception as e:
            print(f"  env={env:9s} hilbert_mod={hmod:5s} RAISED {type(e).__name__}: {str(e)[:80]}")
for mp in (None, -1, 1, 0):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.LMD(S, max_pf=mp)
        print(f"  max_pf={str(mp):5s} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  max_pf={str(mp):5s} RAISED {type(e).__name__}: {str(e)[:80]}")
for miter in (0, 1, 100):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.LMD(S, max_pf=2, max_iter=miter)
        print(f"  max_iter={miter:4d} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  max_iter={miter:4d} RAISED {type(e).__name__}: {str(e)[:80]}")
for sw in (5, 4, 100, 0):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.LMD(S, max_pf=2, smooth_window=sw)
        print(f"  smooth_window={sw:4d} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  smooth_window={sw:4d} RAISED {type(e).__name__}: {str(e)[:100]}")

print("\n=== FMD options ===")
S2 = sig(n=512, kind="three")
for K in (-1, 1, 2, 5):
    for solver in ("ck", "??"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = Function.FMD(S2, K=K, max_iter=5, seed=0, solver=solver)
            print(f"  K={K:2d} solver={solver!r:5s} -> {r.IMFs.shape[0]} modes")
        except Exception as e:
            print(f"  K={K:2d} solver={solver!r:5s} RAISED {type(e).__name__}: {str(e)[:80]}")
for M in (2, 8, None):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.FMD(S2, K=3, M=M, max_iter=5, seed=0)
        print(f"  M={str(M):5s} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  M={str(M):5s} RAISED {type(e).__name__}: {str(e)[:80]}")
for nh in (1, 2, 8):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.FMD(S2, K=3, num_hand=nh, max_iter=5, seed=0)
        print(f"  num_hand={nh} K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  num_hand={nh} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== MEMD 2-D ===")
multi = np.stack([S, np.roll(S, 5)], axis=0)
for k, max_imf in ((16, 2), (8, 3), (32, 1)):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.MEMD(multi, k=k, max_imf=max_imf)
        rec = r.IMFs.sum(0) + r.Res if r.Res is not None else r.IMFs.sum(0)
        print(f"  2ch k={k} max_imf={max_imf}: IMFs={r.IMFs.shape} recon={np.max(np.abs(rec - multi)):.1e}")
    except Exception as e:
        print(f"  2ch k={k} max_imf={max_imf}: RAISED {type(e).__name__}: {str(e)[:80]}")
try:
    r = Function.MEMD(multi, d=3, k=8, max_imf=1)
    print("  declared d=3 on 2ch:", r.IMFs.shape)
except Exception as e:
    print(f"  declared d=3 on 2ch RAISED: {type(e).__name__}: {str(e)[:70]}")
try:
    r = Function.MEMD(S, k=8, max_imf=1)
    print("  1-D input -> shape:", r.IMFs.shape, "Res:", np.shape(r.Res))
except Exception as e:
    print(f"  1-D input RAISED: {type(e).__name__}: {str(e)[:70]}")

print("\n=== EFD / CEEFD options ===")
for m in (-1, 1, 2, 5, 50):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.EFD(S, max_IMFs=m)
        print(f"  EFD max_IMFs={m:3d} K={r.IMFs.shape[0]} err={np.max(np.abs(r.IMFs.sum(0)+r.Res-S)):.1e}")
    except Exception as e:
        print(f"  EFD max_IMFs={m:3d} RAISED {type(e).__name__}: {str(e)[:80]}")
for fs in (1.0, 1000.0):
    for di in (1, 10, 100):
        for it in (0, 1, 5):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = Function.CEEFD(S, fs=fs, min_peak_distance=di, envelop_iter=it)
                print(f"  CEEFD fs={fs:6.0f} dist={di:3d} iter={it} K={r.IMFs.shape[0]} "
                      f"err={np.max(np.abs(r.IMFs.sum(0)+r.Res-S)):.1e} n_bands={r.info['n_bands']}")
            except Exception as e:
                print(f"  CEEFD fs={fs:6.0f} dist={di:3d} iter={it} RAISED {type(e).__name__}: {str(e)[:70]}")
