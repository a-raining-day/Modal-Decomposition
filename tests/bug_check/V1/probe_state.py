import sys
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Function

N = 128
rng = np.random.default_rng(0)
t = np.arange(N) / N
S = (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
     + 0.05 * rng.standard_normal(N)).astype(np.float64)
kw = dict(num_imf=3, M=5)


def state_hash():
    st = np.random.get_state()
    return hash(st[1].tobytes()) ^ int(st[2])


print("initial state hash:", state_hash())
a = Function.EEMD(S, **kw)
print("after a:", state_hash())
md.set_seed(42, verbose=False)
print("after set_seed(42):", state_hash())
b = Function.EEMD(S, **kw)
print("after b:", state_hash())
md.set_seed(42, verbose=False)
print("after set_seed(42):", state_hash())
c = Function.EEMD(S, **kw)
print("after c:", state_hash())
print("a vs b:", np.max(np.abs(a.IMFs - b.IMFs)))
print("b vs c:", np.max(np.abs(b.IMFs - c.IMFs)))
print("b IMFs sum row0:", float(b.IMFs[0].sum()), "c:", float(c.IMFs[0].sum()))
