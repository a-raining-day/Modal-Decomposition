"""
V1 bug-check suite — one test per confirmed defect.

Convention
----------
Every test below asserts the **correct / documented** behaviour and is marked
``xfail(strict=True)``: it currently fails because the defect is present, and it
will turn into a *failure* (XPASS) as soon as the defect is fixed — that is the
signal to drop the marker.

Positive tests at the bottom pin down the baseline that *does* work, so a green
run means "the rest of the contract is intact, only the documented defects
remain".

Run with::

    python -m pytest tests/bug_check/V1 -q

See ``bug/V1/bug.md`` for the full report (location / expected / actual /
evidence / suggested direction).
"""

import inspect
import os
import warnings

import numpy as np
import pytest

import Modal_Decomposition as MD
from Modal_Decomposition import Class, Function
from Modal_Decomposition.Base import CPU, Memory
from Modal_Decomposition.Utils import Check, Check_Time_and_Signal, envelope, mirror
from Modal_Decomposition.Utils.Slepian import available_backends, resolve_backend, slepian
from Modal_Decomposition.Define import DecompositionResult

METHODS = ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD",
           "EFD", "CEEFD", "MEMD", "SSA", "FMD", "LMD", "VMD", "EWT", "SVMD"]

KW = {
    "EMD": dict(num_imf=2), "EEMD": dict(num_imf=2, M=2), "CEEMD": dict(num_imf=2, M=2),
    "CEEMDAN": dict(num_imf=2, M=2), "ICEEMDAN": dict(num_imf=2, M=2),
    "RPSEMD": dict(num_imf=2, sin_smaple_num=2), "EFD": dict(max_IMFs=2), "CEEFD": dict(),
    "MEMD": dict(k=8, max_imf=1), "SSA": dict(window_size=16), "FMD": dict(K=2, max_iter=3),
    "LMD": dict(max_pf=2), "VMD": dict(num_imf=2, n=20), "EWT": dict(num_imfs=2),
    "SVMD": dict(num_modes=2, max_iter=10),
}

NO_RES = {"SSA", "VMD"}


def _two_tone(n=256, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n, endpoint=False)
    return (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
            + 0.05 * rng.standard_normal(n))


def _three_tone(n=512, fs=500.0):
    t = np.arange(n) / fs
    return (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 70 * t)
            + 0.3 * np.sin(2 * np.pi * 150 * t))


def _dominant_freqs(imfs, n, fs):
    freq = np.fft.rfftfreq(n, 1 / fs)
    out = []
    for row in np.atleast_2d(imfs):
        out.append(float(freq[np.argmax(np.abs(np.fft.rfft(row)))]))
    return out


# --------------------------------------------------------------------------- #
# BUG-01 — EMD faster=False (documented "quality branch") degrades the result
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-01: EMD(end) rejects valid IMFs -> max_iter sifting")
def test_bug01_emd_faster_false_separates_both_tones():
    S = _two_tone(512, seed=0)
    r = Function.EMD(S, num_imf=3, faster=False, store_iter_info=True)
    freqs = _dominant_freqs(r.IMFs, S.size, 500.0)
    near_5 = [f for f in freqs if abs(f - 5.0) <= 1.0]
    assert len(near_5) == 1, (
        f"5 Hz tone should appear in exactly one IMF, got dominant freqs {freqs} "
        f"(iterations={r.info['iterations']})"
    )
    assert len({round(f, 1) for f in freqs}) == len(freqs), (
        f"two IMFs share the same dominant band: {freqs}"
    )


# --------------------------------------------------------------------------- #
# BUG-02 — six of the fifteen methods silently dropped the T parameter
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-02: EMD/EEMD/CEEMD/CEEMDAN/ICEEMDAN/RPSEMD have no T parameter")
@pytest.mark.parametrize("name", ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD"])
def test_bug02_decompose_accepts_time_axis(name):
    S = _two_tone(256)
    T = np.arange(S.size) / 256.0
    r = getattr(Class, name)(**KW[name]).decompose(S, T)
    assert isinstance(r, DecompositionResult)


@pytest.mark.xfail(strict=True, reason="BUG-02: facades no longer expose the uniform (S, T, output_memmap) signature")
@pytest.mark.parametrize("name", ["EMD", "EEMD", "CEEMD", "CEEMDAN", "ICEEMDAN", "RPSEMD"])
def test_bug02_facade_accepts_time_axis(name):
    S = _two_tone(256)
    T = np.arange(S.size) / 256.0
    r = getattr(Function, name)(S, T, **KW[name])
    assert isinstance(r, DecompositionResult)


# --------------------------------------------------------------------------- #
# BUG-03 — DecompositionResult lacks the documented reconstruct() / tuple API
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-03: DecompositionResult.reconstruct() is documented but absent")
def test_bug03_result_has_reconstruct():
    S = _two_tone(256)
    r = Function.EFD(S, max_IMFs=3)
    rec = r.reconstruct()
    assert np.allclose(rec, S, atol=1e-12)


@pytest.mark.xfail(strict=True, reason="BUG-03: DecompositionResult is documented as a 3-tuple but is not iterable")
def test_bug03_result_unpackable_as_tuple():
    S = _two_tone(256)
    IMFs, Res, info = Function.EFD(S, max_IMFs=3)
    assert IMFs.ndim == 2 and Res.ndim == 1 and isinstance(info, dict)


# --------------------------------------------------------------------------- #
# BUG-04 — CEEMDAN default noise level duplicates a band and misses the 10 Hz tone
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-04: CEEMDAN default noise_amp=0.3 leaves 10 Hz in Res and repeats 70 Hz")
def test_bug04_ceemdan_default_separates_three_tones():
    N, fs = 512, 500.0
    S = _three_tone(N, fs)
    r = Function.CEEMDAN(S, num_imf=3, M=50)          # all other params default
    freqs = _dominant_freqs(r.IMFs, N, fs)
    for target in (10.0, 70.0, 150.0):
        hits = [f for f in freqs if abs(f - target) <= 5.0]
        assert len(hits) == 1, (
            f"{target} Hz should be carried by exactly one IMF, got {np.round(freqs, 2)}"
        )


# --------------------------------------------------------------------------- #
# BUG-05 — the input layer casts T to S.dtype (int/bool signals break)
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-05: T is cast to the integer signal dtype -> false 'duplicate axis'")
def test_bug05_integer_signal_with_float_time_axis():
    S = np.arange(16, dtype=np.int64)
    T = np.linspace(0.0, 1.0, S.size)
    out_S, out_T, N = Check_Time_and_Signal(S, T=T)
    assert out_T.dtype.kind == "f"
    assert np.allclose(out_T, T)


@pytest.mark.xfail(strict=True, reason="BUG-05: default arange(N) uses the bool signal dtype -> numpy TypeError")
def test_bug05_bool_signal_with_default_axis():
    S = np.ones(16, dtype=bool)
    out_S, out_T, N = Check_Time_and_Signal(S)        # default_T=True
    assert out_T.shape == (S.size,)


# --------------------------------------------------------------------------- #
# BUG-06 — RPSEMD cannot take bool input (all other methods can)
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-06: RPSEMD(bool signal) leaks numpy arange(dtype=bool) TypeError")
def test_bug06_rpsemd_accepts_bool_signal():
    S = (_two_tone(256) > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        MD.set_seed(42, verbose=False)
        r = Function.RPSEMD(S, num_imf=2, sin_smaple_num=2)
    assert isinstance(r, DecompositionResult)


# --------------------------------------------------------------------------- #
# BUG-07 — public CPU / numpy-default setters are no-ops
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-07: setters only rebind the top-level namespace; Base.CPU / Define stay unchanged")
def test_bug07_public_setters_take_effect():
    import Modal_Decomposition.Define.ConstDefine as C

    old_alloc = CPU.allocable_cpu_num
    old_dtype = C.DEFAULT_NUMPY_TYPE
    try:
        MD.set_allocable_cpu_ratio(0.25)
        assert CPU.allocable_cpu_num == max(1, int(CPU.cpu_num * 0.25)), (
            f"CPU.allocable_cpu_num={CPU.allocable_cpu_num} after set_allocable_cpu_ratio(0.25)"
        )
        MD.set_numpy_default_type(np.float32)
        assert np.dtype(C.DEFAULT_NUMPY_TYPE) == np.float32, (
            f"Define.DEFAULT_NUMPY_TYPE={C.DEFAULT_NUMPY_TYPE}"
        )
    finally:
        CPU.set_allocable(old_alloc)
        C.DEFAULT_NUMPY_TYPE = old_dtype


@pytest.mark.xfail(strict=True, reason="BUG-07b: set_numpy_default_type(np.float32) rejects the dtype class")
def test_bug07b_set_numpy_default_type_accepts_dtype_class():
    import Modal_Decomposition.Define.ConstDefine as C

    old_dtype = C.DEFAULT_NUMPY_TYPE
    try:
        MD.set_numpy_default_type(np.float32)      # the natural spelling
    finally:
        C.DEFAULT_NUMPY_TYPE = old_dtype


# --------------------------------------------------------------------------- #
# BUG-08 — cleanup_memmaps() leaks files that are still referenced
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-08: file unlinked before its mapping closes; no retry -> temp file leak")
def test_bug08_cleanup_memmaps_removes_live_files():
    mm = Memory.temp_memmap((64,), np.float64)
    path = mm.filename
    mm[:] = 1.0
    mm.flush()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = Memory.cleanup_memmaps()
        assert ok is True
        assert not os.path.exists(path), "temporary memmap file left on disk"
    finally:
        try:
            mm._mmap.close()
        except Exception:
            pass
        del mm
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Memory.cleanup_memmaps()


# --------------------------------------------------------------------------- #
# BUG-09 — Slepian small-N backend order picks the LAST candidate
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-09: loop keeps overwriting alt, so 'numpy' wins over 'C'")
def test_bug09_slepian_small_n_order_prefers_first_available():
    if not available_backends()["C"]:
        pytest.skip("Slepian 'C' backend is not built")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = resolve_backend(4, "scipy", halfBW=3.0)
    assert got == "C", f"documented order ['C', 'numpy'] should pick 'C', got {got!r}"


# --------------------------------------------------------------------------- #
# BUG-10 — sym=False allows nTapers=N+1, which the default scipy backend rejects
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-10: _check_args caps at N+1 but scipy.dpss needs Kmax < M")
def test_bug10_slepian_scipy_sym_false_tapers():
    tapers = slepian(8, 3.0, 9, mod="scipy", sym=False, cache=False)
    assert tapers.shape == (9, 8)


# --------------------------------------------------------------------------- #
# BUG-11 — VMD ignores a process-level global seed override
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-11: VMD prefers its local seed silently; README says global seed overrides with a warning")
def test_bug11_vmd_global_seed_overrides_local_seed():
    S = _two_tone(256)
    MD.set_seed(123, verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = Function.VMD(S, num_imf=2, n=20, seed=0)
    assert r.info["seed"] == 123
    assert any("override" in str(w.message).lower() for w in caught)


# --------------------------------------------------------------------------- #
# BUG-12 — envelope() missing-parameter validation is broken
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-12: guard only checks 'all three are None'; missing cf leaks a TypeError")
def test_bug12_envelope_lowpass_requires_cutoff():
    S = np.sin(np.linspace(0.0, 20.0, 400))
    with pytest.raises(ValueError):
        envelope(S, method="Lowpass", fs=1000.0)          # cf missing


@pytest.mark.xfail(strict=True, reason="BUG-12: IQ without fc/cf leaks a TypeError instead of ValueError")
def test_bug12_envelope_iq_requires_carrier_and_cutoff():
    S = np.sin(np.linspace(0.0, 20.0, 400))
    with pytest.raises(ValueError):
        envelope(S, method="IQ", fs=1000.0, fc=1000.0)    # cf missing


# --------------------------------------------------------------------------- #
# BUG-13 — BLCSE mirror returns two consecutive extrema of the same type
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-13: BLCSE synthetic end points are ordered by time, not by required type alternation")
def test_bug13_blcse_extrema_alternate():
    n = 79
    t = np.linspace(0.0, 1.0, n)
    S = np.sin(2 * np.pi * 3.0 * t) + 0.5 * np.sin(2 * np.pi * 9.0 * t)
    T, A, is_max = mirror(S, mod="BLCSE", nbsym=1)
    assert np.all(is_max[1:] != is_max[:-1]), (
        f"extrema types are not alternating: {is_max.astype(int).tolist()}"
    )


# --------------------------------------------------------------------------- #
# BUG-14 — EWT "auto" band factor depends on mirror although boundaries do not
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-14: _resolve_band_factor's safety margin uses frequency.size, which mirror doubles")
def test_bug14_ewt_auto_band_factor_is_mirror_independent():
    S = _two_tone(256)
    r_on = Function.EWT(S, num_imfs=3, band_factor="auto", mirror=True)
    r_off = Function.EWT(S, num_imfs=3, band_factor="auto", mirror=False)
    assert np.allclose(r_on.info["boundaries"], r_off.info["boundaries"])
    assert r_on.config.band_factor == pytest.approx(r_off.config.band_factor, rel=1e-12)


# --------------------------------------------------------------------------- #
# BUG-15 — length-mismatch message labels both operands "S"
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-15: message says 'between S (len_T) and S (len_S)' instead of T and S")
def test_bug15_length_mismatch_message_names_both_operands():
    with pytest.raises(ValueError) as excinfo:
        Check.require_length_match(np.arange(3), np.arange(5))
    message = str(excinfo.value)
    assert "T" in message, message


# --------------------------------------------------------------------------- #
# BUG-16 — seed type handling accepts bool and rejects numpy integers
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-16: Seed.validate accepts bool (int subclass) and rejects np.int64")
def test_bug16_seed_accepts_numpy_int_rejects_bool():
    MD.set_seed(np.int64(5), verbose=False)      # should be accepted
    with pytest.raises(TypeError):
        MD.set_seed(True, verbose=False)         # should be rejected
    MD.set_seed(42, verbose=False)


# --------------------------------------------------------------------------- #
# BUG-17 — documented public API that does not exist in the source tree
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="BUG-17: README documents APIs absent from src (set_memmap_ratio/set_absolute_limit/EWTpy/Utils.FFT/Utils.Spline)")
def test_bug17_documented_apis_exist():
    assert hasattr(MD, "set_memmap_ratio")
    assert hasattr(MD, "set_absolute_limit")
    assert hasattr(Class, "EWTpy") and hasattr(Function, "EWTpy")
    assert hasattr(MD.Utils, "FFT")
    assert hasattr(MD.Utils, "Spline")


# --------------------------------------------------------------------------- #
# Baseline: the rest of the contract holds
# --------------------------------------------------------------------------- #
def test_baseline_all_methods_run_and_return_decomposition_result():
    S = _two_tone(256)
    for name in METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            MD.set_seed(42, verbose=False)
            r = getattr(Function, name)(S, **KW[name])
        assert isinstance(r, DecompositionResult), name
        assert isinstance(r.IMFs, np.ndarray) and r.IMFs.ndim >= 2, name
        assert r.IMFs.shape[-1] == S.size, name
        assert isinstance(r.info, dict), name
        assert isinstance(r.config.to_dict(), dict), name


def test_baseline_reconstruction_identity():
    S = _two_tone(256)
    for name in METHODS:
        if name in NO_RES:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            MD.set_seed(42, verbose=False)
            r = getattr(Function, name)(S, **KW[name])
        err = float(np.max(np.abs(np.asarray(r.IMFs).sum(axis=0) + np.asarray(r.Res) - S)))
        assert err < 1e-6, f"{name}: reconstruction error {err:.3e}"


def test_baseline_input_not_mutated():
    S = _two_tone(256)
    S0 = S.copy()
    for name in METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            MD.set_seed(42, verbose=False)
            getattr(Function, name)(S, **KW[name])
        assert np.array_equal(S, S0), name


def test_baseline_facade_matches_class():
    S = _two_tone(256)
    for name in ("EFD", "CEEFD", "SSA", "VMD", "EWT", "SVMD"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            MD.set_seed(42, verbose=False)
            a = getattr(Class, name)(**KW[name]).decompose(S)
            MD.set_seed(42, verbose=False)
            b = getattr(Function, name)(S, **KW[name])
        assert np.array_equal(np.asarray(a.IMFs), np.asarray(b.IMFs)), name


def test_baseline_kernel_module_is_src():
    import Modal_Decomposition
    assert str(MD.__file__).endswith(os.path.join("src", "Modal_Decomposition", "__init__.py")), MD.__file__
