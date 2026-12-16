import sys
from pathlib import Path

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import numpy as np
import Modal_Decomposition as md
import Modal_Decomposition.Utils as U
from Modal_Decomposition.Base import CPU
import Modal_Decomposition.Define.ConstDefine as C

print("version:", md.__version__)
print("module:", md.__file__)
print("has set_memmap_ratio :", hasattr(md, "set_memmap_ratio"))
print("has set_absolute_limit:", hasattr(md, "set_absolute_limit"))
print("has Utils.FFT        :", hasattr(U, "FFT"))
print("has Utils.Spline     :", hasattr(U, "Spline"))
print("has Utils.Chunk      :", hasattr(U, "Chunk"))
print("Utils public names   :", sorted(x for x in dir(U) if not x.startswith("_")))

print("\n--- CPU setter ---")
print("before: cpu_num=%r allocable=%r" % (CPU.cpu_num, CPU.allocable_cpu_num))
try:
    md.set_allocable_cpu_ratio(0.1)
    print("called set_allocable_cpu_ratio(0.1) -> OK")
except Exception as e:
    print("raised:", type(e).__name__, e)
print("after : cpu_num=%r allocable=%r" % (CPU.cpu_num, CPU.allocable_cpu_num))
print("module-level md.DEFAULT_ALLOCABLE_CPU_RATIO =", md.DEFAULT_ALLOCABLE_CPU_RATIO)
print("Define.ConstDefine value                     =", C.DEFAULT_ALLOCABLE_CPU_RATIO)
try:
    print("CPU.set_allocable(0.1) direct ->", CPU.set_allocable(0.1))
except Exception as e:
    print("CPU.set_allocable(0.1) raised:", type(e).__name__, e)

print("\n--- numpy default type setter ---")
print("before ConstDefine.DEFAULT_NUMPY_TYPE =", C.DEFAULT_NUMPY_TYPE)
print("before md.DEFAULT_NUMPY_TYPE          =", md.DEFAULT_NUMPY_TYPE)
try:
    md.set_numpy_default_type(np.float32)
    print("called set_numpy_default_type(np.float32) -> OK")
except Exception as e:
    print("raised:", type(e).__name__, e)
print("after  ConstDefine.DEFAULT_NUMPY_TYPE =", C.DEFAULT_NUMPY_TYPE)
print("after  md.DEFAULT_NUMPY_TYPE          =", md.DEFAULT_NUMPY_TYPE)
import Modal_Decomposition.Utils.Check as Chk
print("Check module sees DEFAULT_NUMPY_TYPE  =", Chk.__dict__.get("DEFAULT_NUMPY_TYPE"))
