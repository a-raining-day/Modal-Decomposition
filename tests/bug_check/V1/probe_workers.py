import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Class


class FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


N = 256
rng = np.random.default_rng(0)
t = np.linspace(0, 1, N, endpoint=False)
S = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(N)

print("=== worker-level parallel_decompose (no pipes) ===")
for name in ("EEMD", "CEEMD"):
    cls = getattr(Class, name)
    e = cls(num_imf=3, M=4, parallel=True, num_workers=2)
    noise_std = 0.3 * S.std()
    q = FakeQueue()
    md.set_seed(42, verbose=False)
    task = {"index": 0, "start": 0, "end": 2, "seeds": np.array([1, 2])}
    try:
        e.parallel_decompose(S, noise_std, q, task)
        item = q.items[0]
        print(f"  {name}: item0={item[0]} acc={None if item[1] is None else item[1].shape} "
              f"n_trials={item[2]} rows={item[3]}")
        print(f"    acc finite: {np.all(np.isfinite(item[1]))}")
    except Exception as ex:
        print(f"  {name}: RAISED {type(ex).__name__}: {ex}")

# CEEMDAN/ICEEMDAN worker signatures differ; inspect
import inspect
for name in ("CEEMDAN", "ICEEMDAN"):
    cls = getattr(Class, name)
    if hasattr(cls, "parallel_decompose"):
        print(f"\n{name}.parallel_decompose signature: {inspect.signature(cls.parallel_decompose)}")
    else:
        print(f"\n{name}: no parallel_decompose")

print("\n=== CEEMDAN worker (signature-based) ===")
e = Class.CEEMDAN(num_imf=3, M=4, parallel=True, num_workers=2)
sig = inspect.signature(e.parallel_decompose)
print("params:", list(sig.parameters))
# try with plausible args: S, noise_block, pointer, task
q = FakeQueue()
task = {"index": 0, "start": 0, "end": 2}
noise_block = 0.3 * S.std() * np.random.default_rng(1).standard_normal((2, N))
try:
    e.parallel_decompose(S, noise_block, q, task)
    print("  ok:", [(it[0], None if it[1] is None else it[1].shape) for it in q.items])
except Exception as ex:
    print(f"  RAISED {type(ex).__name__}: {ex}")

print("\n=== ICEEMDAN worker ===")
e = Class.ICEEMDAN(num_imf=3, M=4, parallel=True, num_workers=2)
sig = inspect.signature(e.parallel_decompose)
print("params:", list(sig.parameters))
q = FakeQueue()
try:
    e.parallel_decompose(S, noise_block, q, task)
    print("  ok:", [(it[0], None if it[1] is None else it[1].shape) for it in q.items])
except Exception as ex:
    print(f"  RAISED {type(ex).__name__}: {ex}")
