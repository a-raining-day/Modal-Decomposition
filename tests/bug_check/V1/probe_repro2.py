import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Class, Function

N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N)).astype(np.float64)
kw = dict(num_imf=3, M=5)

# instrument np.random.normal at call entry
orig_normal = np.random.normal
log = []


def traced_normal(*a, **k):
    out = orig_normal(*a, **k)
    if not hasattr(traced_normal, "n"):
        traced_normal.n = 0
    traced_normal.n += 1
    if traced_normal.n <= 2:
        log.append((traced_normal.n, float(np.asarray(out).ravel()[0])))
    return out


np.random.normal = traced_normal

a = Function.EEMD(S, **kw)
print("after f1 : rng peek =", np.random.random())
md.set_seed(42, verbose=False)
print("after seed: rng peek =", np.random.random(), " (consumes!)")
# reseed again so the two calls below see the same state
md.set_seed(42, verbose=False)
b = Function.EEMD(S, **kw)
print("b log:", log[:2]); log.clear()
md.set_seed(42, verbose=False)
print("c log:", log[:2])
c = Class.EEMD(**kw).decompose(S)
print("b vs c equal:", np.allclose(b.IMFs, c.IMFs), np.max(np.abs(b.IMFs - c.IMFs)))

# direct comparison: explicit numpy seed
np.random.seed(42)
d = Class.EEMD(**kw).decompose(S)
np.random.seed(42)
e = Function.EEMD(S, **kw)
print("d vs e equal:", np.allclose(d.IMFs, e.IMFs), np.max(np.abs(d.IMFs - e.IMFs)))
