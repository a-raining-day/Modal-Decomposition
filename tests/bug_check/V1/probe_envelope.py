import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils import envelope, ENVELOPE_MODS

fs = 10000.0
fc = 1000.0
cf = 200.0
t = np.arange(4000) / fs
S = (1 + 0.5 * np.sin(2 * np.pi * 20 * t)) * np.cos(2 * np.pi * fc * t)
truth = 1 + 0.5 * np.sin(2 * np.pi * 20 * t)

for method, kw in [
    ("Hilbert", {}),
    ("Lowpass", dict(fs=fs, cf=cf)),
    ("IQ", dict(fs=fs, fc=fc, cf=cf)),
    ("PeakInterpolation", {}),
    ("Lowpass", dict(fs=fs)),                    # missing cf
    ("IQ", dict(fs=fs, fc=fc)),                  # missing cf
    ("IQ", dict(fs=fs, cf=cf)),                  # missing fc
    ("PeakInterpolation", dict(fs=fs, fc=fc)),   # doc says needs fs/fc
    ("bogus", {}),
]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = envelope(S, method=method, **kw)
        trim = slice(200, -200)
        rmse = float(np.sqrt(np.mean((env[trim] - truth[trim]) ** 2)))
        print(f"{method:18s} {str(kw):38s} -> shape={env.shape} rmse={rmse:.3e}")
    except Exception as e:
        print(f"{method:18s} {str(kw):38s} -> {type(e).__name__}: {str(e)[:90]}")

print("\n=== envelope edge inputs ===")
for label, args, kw in [
    ("2-D", (np.ones((2, 10)),), {}),
    ("empty", (np.array([]),), {}),
    ("constant", (np.ones(64),), {}),
    ("non-array", ([1, 2, 3],), {}),
]:
    try:
        env = envelope(*args, **kw)
        print(f"{label:9s}: OK shape={env.shape}")
    except Exception as e:
        print(f"{label:9s}: {type(e).__name__}: {str(e)[:80]}")

print("\n=== PeakInterpolation with custom spline ===")
try:
    from scipy.interpolate import PchipInterpolator
    env = envelope(S, method="PeakInterpolation", spline=PchipInterpolator)
    print("PchipInterpolator: OK", env.shape)
except Exception as e:
    print("PchipInterpolator:", type(e).__name__, str(e)[:80])
try:
    env = envelope(S, method="PeakInterpolation", spline=PchipInterpolator, distance=5)
    print("with distance kw: OK", env.shape)
except Exception as e:
    print("with distance kw:", type(e).__name__, str(e)[:100])
