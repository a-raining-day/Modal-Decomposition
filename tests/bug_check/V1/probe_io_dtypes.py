import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function

METHODS = ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD",
           "EFD", "CEEFD", "MEMD", "SSA", "FMD", "LMD", "VMD", "EWT", "SVMD"]
KW = {
    "EMD": dict(num_imf=2), "EEMD": dict(num_imf=2, M=2), "CEEMD": dict(num_imf=2, M=2),
    "CEEMDAN": dict(num_imf=2, M=2), "ICEEMDAN": dict(num_imf=2, M=2),
    "RPSEMD": dict(num_imf=2, sin_smaple_num=2), "EFD": dict(max_IMFs=2), "CEEFD": dict(),
    "MEMD": dict(k=8, max_imf=1), "SSA": dict(window_size=16), "FMD": dict(K=2, max_iter=3),
    "LMD": dict(max_pf=2), "VMD": dict(num_imf=2, n=20), "EWT": dict(num_imfs=2),
    "SVMD": dict(num_modes=2, max_iter=10),
}
N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
base = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)

print("=== float16 / complex inputs ===")
for label, S in [("float16", base.astype(np.float16)),
                 ("complex", (base + 1j * base).astype(np.complex128))]:
    print(f"-- {label}")
    for name in METHODS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md.set_seed(42, verbose=False)
                r = getattr(Function, name)(S, **KW[name])
            print(f"  {name:9s} OK K={r.IMFs.shape[0]} dtype={r.IMFs.dtype}")
        except Exception as e:
            print(f"  {name:9s} {type(e).__name__}: {str(e)[:70]}")

print("\n=== .npy path input ===")
tmpdir = tempfile.mkdtemp(prefix="md_bugcheck_")
path = str(Path(tmpdir) / "sig.npy")
np.save(path, base.astype(np.float64))
for name in ("EMD", "EFD", "SSA", "VMD", "EWT"):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.set_seed(42, verbose=False)
            r = getattr(Function, name)(path, **KW[name])
        print(f"  {name:9s} OK K={r.IMFs.shape[0]}")
    except Exception as e:
        print(f"  {name:9s} {type(e).__name__}: {str(e)[:90]}")

print("\n=== name-only float16 EMD dtype output ===")
r = Function.EMD(base.astype(np.float16), num_imf=2)
print("IMFs dtype:", r.IMFs.dtype, "Res dtype:", r.Res.dtype)
r = Function.EFD(base.astype(np.float16), max_IMFs=2)
print("EFD IMFs dtype:", r.IMFs.dtype)
