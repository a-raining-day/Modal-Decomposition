"""
Shared helpers for the V1 bug-check probes.

The whole point of this directory is to exercise *the source tree*
(``<repo>/src``), never the wheel that happens to be installed in the venv,
so ``src`` is forced to the front of ``sys.path`` before anything imports
``Modal_Decomposition``.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np


def two_tone(n=256, fs=1.0, dtype=np.float64):
    """Two-tone signal with light noise (deterministic)."""
    rng = np.random.default_rng(0)
    t = np.arange(n) / (n / fs)
    s = (1.0 * np.sin(2 * np.pi * 5 * t)
         + 0.5 * np.sin(2 * np.pi * 20 * t)
         + 0.05 * rng.standard_normal(n))
    return t, np.asarray(s, dtype=dtype)


def check_reconstruction(result, S, rtol=1e-9, atol=1e-9):
    """Return (max_abs_err, allclose) for sum(IMFs)+Res vs S."""
    rec = result.reconstruct()
    err = float(np.max(np.abs(np.asarray(rec) - np.asarray(S))))
    ok = np.allclose(rec, S, rtol=rtol, atol=atol)
    return err, ok
