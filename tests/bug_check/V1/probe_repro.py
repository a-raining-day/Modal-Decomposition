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

print("raw numpy reproducibility check")
np.random.seed(42)
a = np.random.normal(size=4)
md.set_seed(42, verbose=False)
b = np.random.normal(size=4)
print("  np.random.seed vs md.set_seed -> equal:", np.array_equal(a, b), a, b)

print("\nEEMD with explicit np.random.seed before each call")
np.random.seed(42)
r1 = Function.EEMD(S, num_imf=3, M=5)
np.random.seed(42)
r2 = Function.EEMD(S, num_imf=3, M=5)
print("  equal:", np.allclose(r1.IMFs, r2.IMFs), "maxdiff:", np.max(np.abs(r1.IMFs - r2.IMFs)))

print("\nwith md.set_seed")
md.set_seed(42, verbose=False)
r3 = Function.EEMD(S, num_imf=3, M=5)
md.set_seed(42, verbose=False)
r4 = Function.EEMD(S, num_imf=3, M=5)
print("  equal:", np.allclose(r3.IMFs, r4.IMFs), "maxdiff:", np.max(np.abs(r3.IMFs - r4.IMFs)))

print("\nsame class instance, twice, reseeded")
e = md.Class.EEMD(num_imf=3, M=5)
md.set_seed(42, verbose=False)
x1 = e.decompose(S)
md.set_seed(42, verbose=False)
x2 = e.decompose(S)
print("  equal:", np.allclose(x1.IMFs, x2.IMFs), "maxdiff:", np.max(np.abs(x1.IMFs - x2.IMFs)))

print("\nnoise vectors under md.set_seed(42) twice")
md.set_seed(42, verbose=False)
w1 = np.random.normal(0, 1.0, 3)
md.set_seed(42, verbose=False)
w2 = np.random.normal(0, 1.0, 3)
print("  ", w1, w2, np.array_equal(w1, w2))
