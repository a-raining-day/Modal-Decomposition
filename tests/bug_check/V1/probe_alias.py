import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function, Class

N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N)).astype(np.float64)
kw = dict(num_imf=3, M=5)

# ---- 1. is the returned IMFs array stable after the call? ----
np.random.seed(42)
r1 = Function.EEMD(S, **kw)
snap = r1.IMFs.copy()
print("EEMD: IMFs is own data:", r1.IMFs.flags.owndata, " base:", type(r1.IMFs.base).__name__)
np.random.seed(42)
r2 = Function.EEMD(S, **kw)
print("snapshot vs later rerun equal:", np.allclose(snap, r2.IMFs))
print("r1.IMFs mutated by later call:", not np.allclose(snap, r1.IMFs),
      "maxdiff:", np.max(np.abs(snap - r1.IMFs)))
print("r1.IMFs and r2.IMFs share memory:", np.shares_memory(r1.IMFs, r2.IMFs))

# ---- 2. does the result alias the internal EMD buffer? ----
e = Class.EEMD(num_imf=3, M=5)
np.random.seed(42)
res = e.decompose(S)
snap2 = res.IMFs.copy()
print("\nclass path: shares memory with e.EMD.imfs:", np.shares_memory(res.IMFs, e.EMD.imfs))
print("result.IMFs base chain:", type(res.IMFs.base).__name__, res.IMFs.base.shape if res.IMFs.base is not None else None)

# a second decompose on the SAME instance must not corrupt the first result
np.random.seed(7)
res2 = e.decompose(S)
print("first result mutated after 2nd decompose:", not np.allclose(snap2, res.IMFs),
      "maxdiff:", np.max(np.abs(snap2 - res.IMFs)))

# ---- 3. determinism with explicit seed, 10 repeats ----
vals = []
for i in range(5):
    np.random.seed(42)
    vals.append(Function.EEMD(S, **kw).IMFs.copy())
print("\n5 identical runs, pairwise maxdiff vs first:",
      [float(np.max(np.abs(v - vals[0]))) for v in vals])
