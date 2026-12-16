import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

from Modal_Decomposition.Utils import Check_Time_and_Signal, Check


def show(name, fn):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = fn()
        extra = out if not isinstance(out, tuple) else tuple(
            (None if o is None else (o.dtype, o.shape)) if isinstance(o, np.ndarray) else o
            for o in out
        )
        print(f"[OK  ] {name}: {extra}  warnings={[str(x.message)[:60] for x in w]}")
    except Exception as e:
        print(f"[RAISE] {name}: {type(e).__name__}: {e}")


N = 16
t_float = np.linspace(0, 1, N)
t_desc = t_float[::-1]

print("=== T dtype handling ===")
show("float S + float T", lambda: Check_Time_and_Signal(np.sin(t_float), T=t_float))
show("int S + int T", lambda: Check_Time_and_Signal(np.arange(N), T=np.arange(N)))
show("int S + float T", lambda: Check_Time_and_Signal(np.arange(N), T=t_float))
show("bool S + float T", lambda: Check_Time_and_Signal(np.ones(N, bool), T=t_float))
show("float32 S + float64 T", lambda: Check_Time_and_Signal(np.sin(t_float).astype(np.float32), T=t_float))

print("\n=== descending axis ===")


def desc():
    S = np.arange(N, dtype=float)
    return Check_Time_and_Signal(S, T=t_desc)


show("descending T", desc)

print("\n=== invalid axes ===")
show("T with duplicates", lambda: Check_Time_and_Signal(np.arange(N, dtype=float), T=np.zeros(N)))
show("T length mismatch", lambda: Check_Time_and_Signal(np.arange(N, dtype=float), T=np.arange(N + 1)))
show("T 2-d", lambda: Check_Time_and_Signal(np.arange(N, dtype=float), T=np.arange(N).reshape(1, -1)))

print("\n=== signals ===")
show("empty", lambda: Check_Time_and_Signal(np.array([], dtype=float)))
show("0-d", lambda: Check_Time_and_Signal(np.array(1.0)))
show("bool S, no T", lambda: Check_Time_and_Signal(np.ones(N, bool)))
show("bool S need_T=False", lambda: Check_Time_and_Signal(np.ones(N, bool), need_T=False))
show("complex S", lambda: Check_Time_and_Signal(np.ones(N, complex)))
show("object S", lambda: Check_Time_and_Signal(np.array([1, "a"] * (N // 2))))
show("NaN", lambda: Check_Time_and_Signal(np.r_[np.nan, np.ones(N - 1)]))
show("inf", lambda: Check_Time_and_Signal(np.r_[np.inf, np.ones(N - 1)]))
show("2-d column", lambda: Check_Time_and_Signal(np.ones((N, 1))))
show("2-d rows", lambda: Check_Time_and_Signal(np.ones((2, N))))
show("list", lambda: Check_Time_and_Signal(list(np.arange(N, dtype=float))))
show("npy path", lambda: (np.save(r"C:\PythonPorject\Github_Project\Modal_Decomposition\.scratch\_probe.npy", np.arange(N, dtype=float)),
                          Check_Time_and_Signal(r"C:\PythonPorject\Github_Project\Modal_Decomposition\.scratch\_probe.npy"))[-1])
show("txt path", lambda: Check_Time_and_Signal(r"C:\PythonPorject\Github_Project\Modal_Decomposition\.scratch\_probe.txt"))

print("\n=== copy semantics ===")
S = np.arange(N, dtype=float)
out = Check_Time_and_Signal(S, copy=False)
out[0][0] = 123.0
print("copy=False aliases input:", S[0] == 123.0)
S2 = np.arange(N, dtype=float)
out2 = Check_Time_and_Signal(S2, copy=True)
out2[0][0] = 999.0
print("copy=True aliases input :", S2[0] == 999.0)

print("\n=== Check primitives ===")
show("is_duplicates 0-d", lambda: Check.is_duplicates(np.array(1.0)))
show("is_uniform 2-d (2,N)", lambda: Check.is_uniform(np.ones((2, N))))
show("require_length_match msg", lambda: Check.require_length_match(np.arange(3), np.arange(5)))
show("chunk_size(np.int64)", lambda: Check.chunk_size(np.int64(1024)) if hasattr(Check, "chunk_size") else "n/a")
