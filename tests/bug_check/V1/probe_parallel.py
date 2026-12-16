import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function


def main():
    N = 512
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, N, endpoint=False)
    S = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)

    print("=== serial vs parallel ===")
    for name in ("EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN"):
        kw = dict(num_imf=3, M=4)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                a = getattr(Function, name)(S, **kw, parallel=False)
                md.set_seed(42, verbose=False)
                b = getattr(Function, name)(S, **kw, parallel=True, num_workers=2)
            same = a.IMFs.shape == b.IMFs.shape
            diff = np.max(np.abs(a.IMFs - b.IMFs)) if same else None
            print(f"  {name:9s} serial {a.IMFs.shape} parallel {b.IMFs.shape} maxdiff={diff}")
            err = np.max(np.abs(b.IMFs.sum(0) + b.Res - S))
            print(f"            parallel recon err={err:.1e} rows={b.info.get('rows')}")
        except Exception as e:
            print(f"  {name:9s} RAISED {type(e).__name__}: {str(e)[:150]}")

    print("\n=== parallel reproducibility (same seed twice) ===")
    for name in ("EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                a = getattr(Function, name)(S, num_imf=3, M=4, parallel=True, num_workers=2)
                md.set_seed(42, verbose=False)
                b = getattr(Function, name)(S, num_imf=3, M=4, parallel=True, num_workers=2)
            print(f"  {name:9s} reproducible={np.array_equal(a.IMFs, b.IMFs)}")
        except Exception as e:
            print(f"  {name:9s} RAISED {type(e).__name__}: {str(e)[:150]}")

    print("\n=== parallel num_workers edge values ===")
    for nw in (0, 1, 100, 1.5):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = Function.EEMD(S, num_imf=2, M=4, parallel=True, num_workers=nw)
            print(f"  num_workers={nw!r}: OK {r.IMFs.shape}")
        except Exception as e:
            print(f"  num_workers={nw!r}: {type(e).__name__}: {str(e)[:100]}")


if __name__ == "__main__":
    main()
