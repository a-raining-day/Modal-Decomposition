import sys
import inspect
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Class, Function

METHODS = ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD",
           "EFD", "CEEFD", "MEMD", "SSA", "FMD", "LMD", "VMD", "EWT", "SVMD"]

print("=== signature contract: decompose(self, S, T=None, output_memmap=False) & f_X(S, T=None, ...) ===")
for name in METHODS:
    cls = getattr(Class, name)
    fn = getattr(Function, name)
    sig_d = inspect.signature(cls.decompose)
    sig_f = inspect.signature(fn)
    params_d = list(sig_d.parameters)
    params_f = list(sig_f.parameters)
    ok_d = params_d[:3] == ["self", "S", "T"]
    ok_f = params_f[:2] == ["S", "T"]
    print(f"{name:9s} decompose{params_d[:4]!s:45s} {'OK' if ok_d else '<<< NO T'}   f{params_f[:3]!s:40s} {'OK' if ok_f else '<<< NO T'}")

print("\n=== facade equivalence: Function.X(S) vs Class.X().decompose(S) ===")
rng = np.random.default_rng(0)
N = 128
t = np.arange(N) / N
S = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)
S = S.astype(np.float64)
kwargs = {
    "EMD": dict(num_imf=3),
    "EEMD": dict(num_imf=3, M=5),
    "CEEMD": dict(num_imf=3, M=5),
    "CEEMDAN": dict(num_imf=3, M=5),
    "ICEEMDAN": dict(num_imf=3, M=5),
    "RPSEMD": dict(num_imf=3, sin_smaple_num=4),
    "EFD": dict(max_IMFs=3),
    "CEEFD": dict(),
    "MEMD": dict(k=32, max_imf=3),
    "SSA": dict(window_size=32),
    "FMD": dict(K=2, max_iter=5),
    "LMD": dict(max_pf=3),
    "VMD": dict(num_imf=3, n=100),
    "EWT": dict(num_imfs=3),
    "SVMD": dict(num_modes=3, max_iter=50),
}
md.set_seed(42, verbose=False)
for name in METHODS:
    try:
        r1 = getattr(Function, name)(S, **kwargs[name])
        md.set_seed(42, verbose=False)
        r2 = getattr(Class, name)(**kwargs[name]).decompose(S)
        same_shape = r1.IMFs.shape == r2.IMFs.shape
        same_vals = same_shape and np.allclose(r1.IMFs, r2.IMFs)
        print(f"{name:9s} shapes {r1.IMFs.shape} vs {r2.IMFs.shape}  equal={same_vals}")
    except Exception as e:
        print(f"{name:9s} RAISED {type(e).__name__}: {e}")

print("\n=== T positional on facade ===")
for name in METHODS:
    try:
        r = getattr(Function, name)(S, t, **kwargs[name])
        print(f"{name:9s} accepted T -> IMFs {r.IMFs.shape}")
    except Exception as e:
        print(f"{name:9s} REJECTED T -> {type(e).__name__}: {str(e)[:110]}")
