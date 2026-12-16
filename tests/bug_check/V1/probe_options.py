import sys
import warnings
import itertools
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class, EWT


def sig(n=256, seed=0, kind="two"):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n, endpoint=False)
    if kind == "two":
        return np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(n)
    return np.sin(2 * np.pi * 3 * t) + 0.4 * np.sin(2 * np.pi * 11 * t) + 0.2 * np.sin(2 * np.pi * 33 * t) + 0.02 * rng.standard_normal(n)


S = sig()


def check(r, S):
    rec = r.IMFs.sum(0) + (r.Res if r.Res is not None else 0)
    return float(np.max(np.abs(rec - S))), r.IMFs.shape


print("=== EWT boundary_mod x pre_deal ===")
for bm, pd in itertools.product(["maximum", "max-min", "scale-space", "envelope"],
                                [None, "no-dc", "no-trend", "window", "Slepian-Optimize", "Smooth",
                                 ["no-dc", "window"], ["Smooth", "Slepian-Optimize"]]):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.EWT(S, num_imfs=4, boundary_mod=bm, pre_deal=pd, fs=100.0)
        err, shp = check(r, S)
        print(f"  bm={bm:11s} pre_deal={str(pd):30s} K={shp[0]} err={err:.1e} nb={r.info.get('n_bands')}")
    except Exception as e:
        print(f"  bm={bm:11s} pre_deal={str(pd):30s} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== EWT band_factor / mirror / num_imfs ===")
for bf in ("auto", 0.05, 0.2, 0.5):
    for mir in (True, False):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = Function.EWT(S, num_imfs=3, band_factor=bf, mirror=mir)
            err, shp = check(r, S)
            print(f"  bf={str(bf):5s} mirror={mir!s:5s} K={shp[0]} err={err:.1e} cfg_bf={r.config.band_factor:.4f}")
        except Exception as e:
            print(f"  bf={str(bf):5s} mirror={mir!s:5s} RAISED {type(e).__name__}: {str(e)[:80]}")
for k in (1, 2, 8, 32):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.EWT(S, num_imfs=k)
        err, shp = check(r, S)
        print(f"  num_imfs={k:3d} K={shp[0]} err={err:.1e}")
    except Exception as e:
        print(f"  num_imfs={k:3d} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== SSA options ===")
for stride in (1, 2, 3, 8):
    for win in ("rect", "hann", "hamming"):
        try:
            r = Function.SSA(S, window_size=32, stride=stride, window=win)
            rec = r.IMFs.sum(0)
            print(f"  stride={stride} win={win:8s} K={r.IMFs.shape[0]} recon_err={np.max(np.abs(rec-S)):.1e}")
        except Exception as e:
            print(f"  stride={stride} win={win:8s} RAISED {type(e).__name__}: {str(e)[:80]}")
for rule in (None, "energy", "svht", "svht_clip"):
    for w in (None, 32):
        try:
            r = Function.SSA(S, window_size=w, rank_rule=rule)
            print(f"  rank_rule={str(rule):10s} win={str(w):4s} K={r.IMFs.shape[0]} k_info={r.info.get('k')} cfg_win={r.config.window_size}")
        except Exception as e:
            print(f"  rank_rule={str(rule):10s} win={str(w):4s} RAISED {type(e).__name__}: {str(e)[:80]}")
print("  groups:")
for groups in ([(0, 1)], [(0,), (1, 2)], [], [(0, 1), (1, 2)]):
    try:
        r = Function.SSA(S, window_size=16, groups=groups)
        print(f"    groups={groups} K={r.IMFs.shape[0]} cfg={r.config.groups}")
    except Exception as e:
        print(f"    groups={groups} RAISED {type(e).__name__}: {str(e)[:80]}")

print("\n=== VMD options ===")
S2 = sig(512, kind="three")
for init in ("uniform", "peak", "zero"):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.VMD(S2, num_imf=3, n=100, init_mod=init)
        print(f"  init={init:8s} K={r.IMFs.shape[0]} omega_hz={np.round(r.info['omega_hz'], 3)} residual={r.info['residual_ratio']:.2e}")
    except Exception as e:
        print(f"  init={init:8s} RAISED {type(e).__name__}: {str(e)[:90]}")
for eng in ("auto", "ram", "chunked"):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = Function.VMD(S2, num_imf=3, n=100, engine=eng, chunk_size=64)
        same = r.info["engine"]
        print(f"  engine={eng:8s} -> {same} chunk={r.info['chunk_size']} ooc={r.info['out_of_core']} residual={r.info['residual_ratio']:.2e}")
    except Exception as e:
        print(f"  engine={eng:8s} RAISED {type(e).__name__}: {str(e)[:90]}")
for dc in (True, False):
    try:
        r = Function.VMD(S2 + 5.0, num_imf=3, n=100, DC=dc)
        print(f"  DC={dc!s:5s} omega_hz={np.round(r.info['omega_hz'], 3)} residual={r.info['residual_ratio']:.2e}")
    except Exception as e:
        print(f"  DC={dc!s:5s} RAISED {type(e).__name__}: {str(e)[:90]}")
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = Function.VMD(S2, num_imf=2, n=20, store_history=True)
    print("  store_history:", r.info["omega_history"].shape)
except Exception as e:
    print("  store_history RAISED", type(e).__name__, e)
try:
    r = Function.VMD(S2, num_imf=2, n=20, vmdpy=True)
    print("  vmdpy: OK", r.IMFs.shape)
except Exception as e:
    print("  vmdpy RAISED", type(e).__name__, str(e)[:100])
