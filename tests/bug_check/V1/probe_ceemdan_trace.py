import sys
import warnings
from pathlib import Path

import numpy as np

SRC = Path(r"C:\PythonPorject\Github_Project\Modal_Decomposition\src")
sys.path.insert(0, str(SRC))

import Modal_Decomposition as md
from Modal_Decomposition import Class, Function

N, fs = 512, 500.0
rng = np.random.default_rng(0)
t = np.arange(N) / fs
S = (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
     + 0.3 * np.sin(2 * np.pi * 150 * t))
freq = np.fft.rfftfreq(N, 1 / fs)


def peaks_at(a):
    sp = np.abs(np.fft.rfft(a))
    return float(freq[np.argmax(sp)]), float(np.std(a))


for M in (10, 30, 50):
    md.set_seed(42, verbose=False)
    r = Function.CEEMDAN(S, num_imf=-1, M=M)
    print(f"\nCEEMDAN num_imf=-1 M={M} -> K={r.IMFs.shape[0]} rows={r.info.get('rows')}")
    for i, imf in enumerate(r.IMFs):
        f0, sd = peaks_at(imf)
        print(f"   IMF{i+1}: peak={f0:6.2f} Hz std={sd:.4f}")
    print(f"   Res: peak/std={peaks_at(r.Res)} norm={np.linalg.norm(r.Res):.4f}")

print("\n\n=== stage-by-stage manual replication (M=50) ===")
md.set_seed(42, verbose=False)
c = Class.CEEMDAN(num_imf=3, M=50)
r = c.decompose(S)
print("library rows:", r.info.get("rows"), "K:", r.IMFs.shape)
for i, imf in enumerate(r.IMFs):
    print(f"  IMF{i+1}: {peaks_at(imf)}")

# manual
inner = Class.EMD(num_imf=1)
rng2 = np.random.default_rng(7)
noises = 0.3 * S.std() * rng2.standard_normal((50, N))
S_work = S.copy()
for stage in range(3):
    acc = None
    for m in range(50):
        res = inner.decompose(S_work + noises[m])
        imf = res.IMFs
        if imf.shape[0] < 1:
            continue
        acc = imf if acc is None else acc + imf
        noises[m] = res.Res
    row = acc.squeeze() / 50
    print(f"manual IMF{stage+1}: {peaks_at(row)}")
    S_work = S_work - row
print("manual residual:", peaks_at(S_work), np.linalg.norm(S_work))
