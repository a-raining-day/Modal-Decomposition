import sys
import os
import warnings
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition.Utils.Slepian as Sl
from Modal_Decomposition.Utils.Slepian import slepian, resolve_backend, available_backends, cache_info, clear_cache
from Modal_Decomposition.Base import Memory

print("=== Slepian resolve_backend: documented order C then numpy ===")
print("SLEPIAN_SMALL_N_ORDER =", Sl.SLEPIAN_SMALL_N_ORDER)
print("available:", available_backends())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = resolve_backend(4, "scipy", halfBW=3.0)
print("resolve_backend(N=4, scipy, halfBW=3.0) ->", r)
print("warnings:", [str(x.message)[:100] for x in w])

print("\n=== nTapers cap for sym=False ===")
for mod in ("scipy", "numpy", "C"):
    for K in (8, 9, 10):
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t = slepian(8, 3.0, K, mod=mod, sym=False, cache=False)
            print(f"mod={mod:6s} K={K}: shape={t.shape} warn={[str(x.message)[:40] for x in w]}")
        except Exception as e:
            print(f"mod={mod:6s} K={K}: {type(e).__name__}: {str(e)[:80]}")

print("\n=== nTapers=None default ===")
for N, NW in [(8, 3.0), (16, 3.0), (4, 1.5)]:
    for mod in ("scipy", "C"):
        try:
            t = slepian(N, NW, mod=mod, cache=False)
            print(f"N={N} NW={NW} mod={mod}: shape={t.shape}")
        except Exception as e:
            print(f"N={N} NW={NW} mod={mod}: {type(e).__name__}: {str(e)[:70]}")

print("\n=== norm='subsample' (scipy supports it) ===")
try:
    t = slepian(16, 3.0, 4, mod="scipy", norm="subsample")
    print("accepted, shape:", t.shape)
except Exception as e:
    print(f"{type(e).__name__}: {e}")

print("\n=== cache behaviour ===")
clear_cache()
a = slepian(16, 3.0, 4, mod="numpy")
info1 = cache_info()
b = slepian(16, 3.0, 4, mod="numpy")
info2 = cache_info()
print("first call:", info1)
print("second call:", info2)
b[0, 0] = 12345.0
c = slepian(16, 3.0, 4, mod="numpy")
print("cache copy protected:", c[0, 0] != 12345.0)
clear_cache()

print("\n=== Memory cleanup with live reference (temp file leak) ===")
mm = Memory.temp_memmap((100,), np.float64)
path = mm.filename
mm[:] = 1.0
mm.flush()
print("file exists after creation:", os.path.exists(path))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ok = Memory.cleanup_memmaps()
print("cleanup with live ref ->", ok, "warnings:", [str(x.message)[:100] for x in w])
print("file still exists:", os.path.exists(path))
print("registered entries now:", len(Memory._MM_FILES), "error entries:", len(Memory._ERROR_FILES))
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    ok2 = Memory.cleanup_memmaps(force=True)
print("second cleanup(force=True) ->", ok2, "file still exists:", os.path.exists(path))
try:
    Memory.drop_memmap(mm, force=True)
    print("drop_memmap -> ok, file exists:", os.path.exists(path))
except Exception as e:
    print("drop_memmap ->", type(e).__name__, str(e)[:80])
del mm
print("after dropping last ref, manual remove works:", end=" ")
try:
    os.remove(path)
    print(True)
except Exception as e:
    print(False, type(e).__name__, e)
