import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils import hilbert, HILBERT_MODS
from Modal_Decomposition.Utils.Slepian import slepian, available_backends, resolve_backend
import scipy.signal as ss
from scipy.signal.windows import dpss

print("=== Hilbert backends vs scipy.signal.hilbert ===")
rng = np.random.default_rng(0)
for n in [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 64, 100, 127, 128, 255, 512, 513, 1024]:
    x = rng.standard_normal(n)
    ref = ss.hilbert(x)
    row = []
    for mod in ("FFT", "FHT", "scipy"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z = hilbert(x, mod=mod)
            err = float(np.max(np.abs(z - ref)))
            row.append(f"{mod}={err:.2e}")
        except Exception as e:
            row.append(f"{mod}=ERR:{type(e).__name__}")
    print(f"n={n:5d}  " + "  ".join(row))

print("\n=== Hilbert matlab_phase=False == scipy conjugate? ===")
for n in (8, 9, 16, 100):
    x = rng.standard_normal(n)
    ref = np.conj(ss.hilbert(x))
    for mod in ("FFT", "FHT"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = hilbert(x, mod=mod, matlab_phase=False)
        print(f"n={n:4d} {mod}: err={np.max(np.abs(z - ref)):.2e}")

print("\n=== Hilbert edge inputs ===")
for label, arr in [("empty", np.array([])), ("2-dim", np.ones((2, 8))),
                   ("int", np.arange(8)), ("f32", np.arange(8, dtype=np.float32)),
                   ("complex", np.ones(8, complex)), ("const", np.ones(8))]:
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            z = hilbert(arr, mod="FFT")
        print(f"{label:8s} OK dtype={z.dtype} shape={z.shape} warn={[str(x.message)[:40] for x in w]}")
    except Exception as e:
        print(f"{label:8s} RAISED {type(e).__name__}: {e}")

print("\n=== Slepian backends vs scipy ===")
print("available:", available_backends())
for N, NW, K, sym in [(8, 2.5, 3, True), (16, 3.0, 4, True), (32, 4.0, 5, True),
                      (17, 3.0, 3, True), (16, 3.0, 4, False), (8, 3.0, 4, False),
                      (8, 3.0, 9, False), (4, 3.0, 1, True), (5, 3.0, 2, True),
                      (64, 3.5, 6, True)]:
    try:
        ref = dpss(N, NW, K, sym=sym, norm=None)
        ref = np.atleast_2d(ref)
        outs = {}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for mod in ("scipy", "numpy", "C"):
                try:
                    t = slepian(N, NW, K, mod=mod, sym=sym, cache=False)
                    err = float(np.max(np.abs(np.abs(t) - np.abs(ref))))
                    outs[mod] = f"{err:.1e}"
                except Exception as e:
                    outs[mod] = f"{type(e).__name__}:{str(e)[:40]}"
        print(f"N={N:3d} NW={NW} K={K} sym={sym!s:5s} " +
              "  ".join(f"{m}={v}" for m, v in outs.items()) +
              f"  warn={[str(x.message)[:45] for x in w]}")
    except Exception as e:
        print(f"N={N} NW={NW} K={K} sym={sym}: reference raised {type(e).__name__}: {e}")
