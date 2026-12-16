import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Class, Function

rng = np.random.default_rng(0)
N = 128
t = np.arange(N) / N
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N)).astype(np.float64)

for name, kw in [("CEEMD", dict(num_imf=3, M=5)),
                 ("CEEMDAN", dict(num_imf=3, M=5)),
                 ("ICEEMDAN", dict(num_imf=3, M=5)),
                 ("EEMD", dict(num_imf=3, M=5))]:
    print("==", name)
    a = getattr(Function, name)(S, **kw)
    md.set_seed(42, verbose=False)
    b = getattr(Function, name)(S, **kw)
    md.set_seed(42, verbose=False)
    c = getattr(Class, name)(**kw).decompose(S)
    md.set_seed(42, verbose=False)
    d = getattr(Class, name)(**kw).decompose(S)
    print("  f1 vs f2  equal:", np.allclose(a.IMFs, b.IMFs), "maxdiff", np.max(np.abs(a.IMFs - b.IMFs)))
    print("  f1 vs c   equal:", np.allclose(a.IMFs, c.IMFs), "maxdiff", np.max(np.abs(a.IMFs - c.IMFs)))
    print("  c  vs d   equal:", np.allclose(c.IMFs, d.IMFs), "maxdiff", np.max(np.abs(c.IMFs - d.IMFs)))
    print("  shapes", a.IMFs.shape, c.IMFs.shape)
    print("  EMD configs:", c.config.EMD_config if hasattr(c.config, "EMD_config") else None)
