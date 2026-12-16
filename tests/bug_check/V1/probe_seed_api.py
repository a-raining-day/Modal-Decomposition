import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class

N = 256
rng = np.random.default_rng(0)
t = np.arange(N) / N
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N))

print("=== local  seed=... accepted? (README: random methods accept local seed) ===")
for name in ["EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD", "FMD", "VMD"]:
    try:
        md.set_seed(42, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = getattr(Function, name)(S, seed=0, num_imf=3, **({"M": 3} if name in ("EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN") else {}),
                                       **({"sin_smaple_num": 2} if name == "RPSEMD" else {}),
                                       **({"K": 2, "max_iter": 5} if name == "FMD" else {}),
                                       **({"num_imf": 2, "n": 50} if name == "VMD" else {}))
        print(f"{name:9s} accepted")
    except Exception as e:
        print(f"{name:9s} REJECTED {type(e).__name__}: {str(e)[:90]}")

print("\n=== global seed override of local seed ===")
md.set_seed(123, verbose=False)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = Function.FMD(S, seed=0, K=2, max_iter=5)
print("FMD info seed:", r.info.get("seed"), "warnings:", [str(x.message)[:70] for x in w])

md.set_seed(123, verbose=False)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = Function.VMD(S, seed=0, num_imf=2, n=20)
print("VMD info seed:", r.info.get("seed"), "warnings:", [str(x.message)[:70] for x in w])

print("\n=== set_seed warning behaviour ===")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    md.set_seed(42)
print("set_seed(42) again -> warnings:", [str(x.message) for x in w])

print("\n=== set_seed type handling ===")
for v in [np.int64(5), np.uint8(5), True, 1.0, -1]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.set_seed(v)
        print(f"set_seed({v!r:>10}) -> OK, now {md.get_seed()}")
    except Exception as e:
        print(f"set_seed({v!r:>10}) -> {type(e).__name__}: {str(e)[:70]}")
