# Modal-Decomposition

`Modal-Decomposition` is a Python library of 15 modal decomposition methods
behind a common interface. Every method returns a `DecompositionResult` with
modes, optional residual, diagnostics and a configuration snapshot, and is
available both as a reusable class and as a one-call function.

- **All methods are implemented in this package** using NumPy/SciPy. No
  third-party decomposition library is required.
- **Two entry points**: `Class.X(**params).decompose(S, ...)` and
  `Function.X(S, ...)`.
- **Large-signal aware**: inputs are staged through temporary memmaps when the
  memory budget requires it, and outputs can be returned as memmaps.
- **Reproducible**: a process-level seed helper covers both the library seed
  and NumPy's legacy global RNG used by the noisy ensemble methods.

Current version: **0.5.1** · Python **>= 3.10** · License **Apache-2.0**

## Methods

| Method | Description | Mode-count argument | Reference |
|---|---|---|---|
| `EMD` | Empirical Mode Decomposition | `num_imf` | [10.1098/rspa.1998.0193](https://doi.org/10.1098/rspa.1998.0193) |
| `EEMD` | Ensemble Empirical Mode Decomposition | `num_imf` | [10.1142/S1793536909000047](https://doi.org/10.1142/S1793536909000047) |
| `CEEMD` | Complementary Ensemble Empirical Mode Decomposition | `num_imf` | [10.1016/j.jhydrol.2020.124647](https://doi.org/10.1016/j.jhydrol.2020.124647) |
| `CEEMDAN` | Complete Ensemble Empirical Mode Decomposition with Adaptive Noise | `num_imf` | [10.1109/ICASSP.2011.5947265](https://doi.org/10.1109/ICASSP.2011.5947265) |
| `ICEEMDAN` | Improved Complete Ensemble Empirical Mode Decomposition with Adaptive Noise | `num_imf` | [10.1007/s10470-021-01901-3](https://doi.org/10.1007/s10470-021-01901-3) |
| `RPSEMD` | Random Phase Sinusoidal Assisted Empirical Mode Decomposition | `num_imf` | [10.1109/LSP.2016.2537376](https://doi.org/10.1109/LSP.2016.2537376) |
| `EFD` | Empirical Fourier Decomposition | `max_IMFs` | [10.1016/j.ymssp.2021.108155](https://doi.org/10.1016/j.ymssp.2021.108155) |
| `CEEFD` | Cyclic Envelop Empirical Fourier Decomposition | — | [10.3969/j.issn.1001-4551.2023.07.001](https://doi.org/10.3969/j.issn.1001-4551.2023.07.001) |
| `MEMD` | Multivariate Empirical Mode Decomposition | `max_imf` | [10.48550/arXiv.2206.00926](https://doi.org/10.48550/arXiv.2206.00926) |
| `SSA` | Singular Spectrum Analysis | — | [10.1016/j.mex.2020.101015](https://doi.org/10.1016/j.mex.2020.101015) |
| `FMD` | Filtered Mode Decomposition | `K` | [10.1109/TIE.2022.3156156](https://doi.org/10.1109/TIE.2022.3156156) |
| `LMD` | Local Mean Decomposition | `max_pf` | [10.1098/rsif.2005.0058](https://doi.org/10.1098/rsif.2005.0058) |
| `VMD` | Variational Mode Decomposition | `num_imf` | [10.1109/TSP.2013.2288675](https://doi.org/10.1109/TSP.2013.2288675) |
| `EWT` | Empirical Wavelet Transform | `num_imfs` | [10.48550/arXiv.2304.06274](https://doi.org/10.48550/arXiv.2304.06274) |
| `SVMD` | Successive Variational Mode Decomposition | `num_modes` | [10.1016/j.sigpro.2020.107610](https://doi.org/10.1016/j.sigpro.2020.107610) |

The mode-count argument follows each method's own terminology; the Methods
table shows the name used by its constructor. `CEEFD` and `SSA` have no single
mode-count argument: CEEFD derives its components from `fs`,
`min_peak_distance` and `envelop_iter`, while SSA returns the components
selected by `window_size`, `groups` and `rank_rule`.

## Installation

Runtime requirements:

| Package | Purpose |
|---|---|
| `numpy` | Arrays, FFTs and numerical kernels |
| `scipy` | Splines, filtering, interpolation, peaks and related numerical helpers |
| `psutil` | Memory and commit-available readings for the memory policy |

Python **3.10 or newer** is required.

Install the published wheel:

```shell
python -m pip install Modal-Decomposition
```

Or install an editable copy from source:

```shell
git clone https://github.com/a-raining-day/Modal-Decomposition.git
cd Modal-Decomposition
python -m pip install -r requirements.txt   # pinned build/development environment
python -m pip install -e .
```

### Native extensions

Two optional native extensions can be built from the source tree:

- `Modal_Decomposition.Utils._Hilbert._fht_native` — Cython wrapper around the
  SAO FHT/Hilbert C routines (used by the `"FHT"` Hilbert backend; the pure
  NumPy path and the `"FFT"`/`"scipy"` backends work without it).
- `Modal_Decomposition.Utils._Slepian._C._slepian_native` — C core for the
  Slepian/DPSS backend (`"C"`); if absent, the Slepian module falls back to its
  `"scipy"` (default) or `"numpy"` backends.

Source builds compile them through `setup.py`. When a compiled module is
present it is loaded automatically; when it is absent, the fallback path is
used. To build them in place in a checkout:

```shell
python setup.py build_ext --inplace
```

Both extensions are optional at runtime: when a compiled module is missing,
the corresponding pure NumPy/SciPy implementation is used instead.

### Optional VMD parity backend

`vmdpy` is **not** a runtime dependency. It is imported lazily, and only when
you explicitly request the third-party VMD implementation:

```python
from Modal_Decomposition import VMD

res = VMD(num_imf=3, vmdpy=True).decompose(S)
```

In that branch only even-length signals are accepted, `init_mod` must be
`"zero"`, `"uniform"` or `"random"`, and the optional package must be
installed (`python -m pip install vmdpy`). The default `VMD()` path is the
native implementation and requires nothing beyond NumPy/SciPy.

## Quick Start

```python
import numpy as np
from Modal_Decomposition import Function as f

fs = 1000
t = np.arange(fs) / fs
S = np.sin(2 * np.pi * 37 * t) + 0.5 * np.sin(2 * np.pi * 180 * t)

result = f.VMD(S, num_imf=4, alpha=3000)

print(type(result).__name__)          # DecompositionResult
print(result.IMFs.shape)              # (4, 1000)
print(result.Res is None)             # True
print(result.n_imfs, result.shape)    # 4 (4, 1000)
print(type(result.config).__name__)   # VMDConfig
```

The same run through the class interface:

```python
from Modal_Decomposition import Class

result = Class.VMD(num_imf=4, alpha=3000).decompose(S)
```

## API

At the package level, `Modal_Decomposition` exposes two namespaces:

- **`Class`** — the decomposer classes. Construct one with the method
  parameters, then call `decompose(S, ...)`:

  ```python
  from Modal_Decomposition import Class

  result = Class.EMD(num_imf=4).decompose(S)
  ```

- **`Function`** — convenience functions. `Function.X(S, ...)` constructs
  `Class.X(...)` with the same parameters and immediately calls `decompose`:

  ```python
  from Modal_Decomposition import Function as f

  result = f.EMD(S, num_imf=4)
  ```

The shared constructor parameters use the same names and defaults in both
entry points. Individual classes, configuration dataclasses and facade
functions are also available directly, for example
`from Modal_Decomposition import VMD, VMDConfig, f_VMD`. Class constructors
validate their parameters at construction time.

Use `inspect.signature` to see the exact signature of a method:

```python
import inspect
from Modal_Decomposition import Class, Function

inspect.signature(Class.VMD)             # constructor parameters
inspect.signature(Class.VMD.decompose)   # decompose parameters
inspect.signature(Function.VMD)          # one-call facade
```

### Time axis and `output_memmap`

`decompose` signatures differ slightly between methods:

| Methods | `decompose` signature |
|---|---|
| `EMD`, `EEMD`, `CEEMD`, `CEEMDAN`, `ICEEMDAN`, `RPSEMD` | `decompose(S, output_memmap=False)` |
| `EFD`, `CEEFD`, `MEMD`, `SSA`, `FMD`, `LMD`, `VMD`, `SVMD` | `decompose(S, T=None, output_memmap=False)` |
| `EWT` | `decompose(S, T=None, fs=1.0, output_memmap=False)` |

For the `Function` entry point, `S` comes first; when present, optional `T`
(and `fs` for EWT) and `output_memmap` follow in the same order as the class
`decompose` method, and the method parameters are keyword-only.

`T` is optional and defaults to `None`. It is accepted for interface
compatibility: MEMD, SSA and EWT validate a supplied axis (length, duplicate
values and monotonic order; out-of-order axes are sorted with a warning) but
the current algorithms work on the sample index. EFD, CEEFD, FMD, LMD, VMD and
SVMD accept `T` in the signature without using its values. The six EMD-family
methods do not accept a `T` argument at all. `EWT` uses `fs` as the sampling
frequency for its frequency axis and boundary report in Hz.

`output_memmap` must be a real `bool`; when `True` the returned `IMFs`, `Res`
and NumPy arrays inside `info` are backed by temporary `np.memmap` files. See
[Memory and large inputs](#memory-and-large-inputs).

### Return value

Every decomposition returns a frozen `DecompositionResult`:

| Attribute | Meaning |
|---|---|
| `.IMFs` | Decomposed modes. Shape `(K, N)` for 1-D input; MEMD accepts `(d, N)` channel-first input and returns `(K, d, N)`. |
| `.Res` | Residual, shape `(N,)` (or `(d, N)` for multivariate MEMD); `None` for `SSA` and `VMD`. |
| `.info` | Method-specific diagnostics (`dict`), for example frequencies, iteration counts or convergence flags. |
| `.config` | Frozen, method-specific configuration dataclass for the run (for example `VMDConfig` or `EMDConfig`). Use `.to_dict()` for a JSON-friendly plain dict. |
| `.n_imfs` | Read-only property: number of returned modes (`IMFs.shape[0]`). |
| `.shape` | Read-only property: shape of `IMFs`. |

`MEMD` treats a 1-D input as a single channel and returns `(K, N)`; a genuinely
two-dimensional `(d, N)` input returns `(K, d, N)` modes and a `(d, N)`
residual. All other methods operate on 1-D signals.

The input layer accepts NumPy arrays, Python lists/tuples, and paths to `.npy`
files.

## Seeds and reproducibility

Two helpers control randomness at package level:

```python
from Modal_Decomposition import set_seed, get_seed

set_seed(0, verbose=False)   # also seeds numpy's legacy global RNG
print(get_seed())            # 0
```

`set_seed(seed, lock=False, verbose=True)` writes the value to both
`numpy.random.seed(int(seed))` and the library's `Base.Seed.GLOBAL_SEED`, and
returns the seed. By default, setting a seed when one already exists emits a
`UserWarning`; pass `verbose=False` to suppress it. `lock=True` locks the
stored `Seed` value against later changes. `get_seed()` returns the library
seed (not NumPy's RNG state).

How random numbers are consumed:

- **`EEMD`, `CEEMD`, `CEEMDAN`, `ICEEMDAN`** draw their injected noise from
  NumPy's legacy global RNG (`np.random.normal`). Seed before **each**
  decomposition call (or reset `np.random.seed(...)` yourself) when you need
  identical runs.
- **`VMD` and `FMD`** read `Seed.get()` when the decomposer instance is
  constructed and use a local `numpy.random.Generator`. Call `set_seed(...)`
  before creating the instance; an existing instance keeps the seed it
  captured. VMD uses it for `init_mod="random"` initial centre frequencies,
  and FMD for its random filter candidates.
- The remaining methods do not consume random numbers and are deterministic
  for fixed inputs and parameters.

There are no per-instance or per-call `seed` parameters; use `set_seed` /
`get_seed` (or seed NumPy directly for the legacy-RNG methods).

## Memory and large inputs

### Automatic input staging

The input layer (`Utils.Check_Time_and_Signal`) decides whether a signal
should be served through a temporary `np.memmap` rather than copied into RAM.
The decision is budget-based rather than fixed-size: `should_use_memmap(nbytes,
extra=0)` compares the projected size against `memory_budget()`.

`MemoryPolicy` holds the policy knobs:

- `MemoryPolicy.memory_reserve_ratio` (default `0.25`) — fraction of available
  memory kept out of allocation decisions;
- `MemoryPolicy.commit_ratio_limit` (default `0.6`) — fraction of the
  commit-available headroom that may be used;
- `MemoryPolicy.set_memory_reserve(ratio)` — set the reserve ratio, in
  `[0, 0.9]`;
- `MemoryPolicy.policy()` — return the current policy as a dict.

`memory_budget(extras_bytes=0)` reports `budget`, `physical`, `commit`,
`reserve`, `limited_by` and `ok`. Helper functions also expose the underlying
readings: `get_memory_snapshot()`, `get_available_memory()`,
`get_commit_available()` and `get_process_memory()`.

Large NumPy arrays and long lists/tuples are staged into temporary memmaps by
the input layer when the budget requires it; `.npy` inputs are memory-mapped
read-only when the policy selects that path. Some methods also expose their
own chunking controls for large data — for example VMD's
`engine="auto"|"ram"|"chunked"`, `chunk_size` and `out_of_core`. See the
method docstrings for details.

### Memory-mapped outputs

Pass `output_memmap=True` to `decompose` (or to a `Function.X` call) to have
`IMFs`, `Res` and the NumPy arrays inside `info` returned as `np.memmap`
objects backed by temporary files. Numerical values are identical to the
regular ndarray path; 0-D arrays and non-array values are left untouched.

```python
from Modal_Decomposition import Class, cleanup_memmaps

result = Class.EMD(num_imf=3).decompose(S, output_memmap=True)
print(type(result.IMFs).__name__)   # memmap
del result
cleanup_memmaps()                   # retry deleting tracked temporary files
```

### Temporary files and cleanup

Temporary memmaps created without `persist=True` are tracked by
`Base.Memory`:

- `cleanup_memmaps(try_times=5, force=False)` attempts to delete the backing
  files and retries on `PermissionError`. It **does not force-close mappings
  that are still referenced**; a file that cannot be removed yet stays
  registered and is retried by a later call. The `force` argument is accepted
  for backwards compatibility.
- At interpreter exit, an `atexit` handler closes the still-live tracked
  mappings and removes their files.
- `temp_memmap(shape, dtype=..., temp_dir=None, persist=False)` creates a
  temporary mapping; `persist=True` leaves the file untracked and owned by the
  caller (cleanup functions will not remove it).
- `drop_memmap(mm, try_times=5, force=False)` removes one registered mapping
  early; with `force=True` it also flushes and closes its mmap handle first
  (only use that when no view will touch the mapping afterwards).

Because live mappings are not force-closed, release references to large
`output_memmap=True` results before expecting `cleanup_memmaps()` to reclaim
their disk space on platforms that lock mapped files.

## Repository layout

```text
src/Modal_Decomposition/
├── __init__.py        # Class / Function namespaces, version, set_seed / get_seed
├── EMD.py ... SVMD.py # one module per method: Config, Decomposer subclass, f_<METHOD>
├── Define/            # DecompositionResult, Decomposer ABC, Config, metadata, constants
├── Base/              # Cache, CPU, Memory, Chunk, Seed
├── Utils/             # Check, Envelope, Hilbert, Mirror, Monotonicity, Peaks, Poly, Slepian
│   ├── _Hilbert/      # Hilbert backends and optional SAO FHT C kernel
│   └── _Slepian/      # Slepian backends and optional C core
├── Operator/          # Daubechies transition and empirical-wavelet helpers
└── Error/             # RealizationError, PreError
tests/                 # pytest suites and benchmark/experiment harnesses
docs/                  # validation reports and experiment notes
```

Method modules: `EMD`, `EEMD`, `CEEMD`, `CEEMDAN`, `ICEEMDAN`, `RPSEMD`, `EFD`,
`CEEFD`, `MEMD`, `SSA`, `FMD`, `LMD`, `VMD`, `EWT`, `SVMD`. Each defines its
own `Config` dataclass, a `Decomposer` subclass and a matching `f_<METHOD>`
facade; the package-level `Class` and `Function` namespaces alias them.

## Tests

Run the test suite from the repository root:

```shell
python -m pytest tests
```

The test configuration adds `src/` to `sys.path`, so an editable install is
not required to run the tests against a checkout. The `tests/` tree also
contains longer benchmark and experiment harnesses under `tests/comparison/`,
`tests/test_memory/` and `tests/size_axis/`; those are separate from the
regular pytests and may need additional time or optional tooling.

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Acknowledgements

The `FHT` Hilbert backend under
`src/Modal_Decomposition/Utils/_Hilbert/_C/_fht/` contains **third-party C
code**:

- Originally written by the **Smithsonian Astrophysical Observatory**,
  Submillimeter Receiver Laboratory (Scott Paine), as part of the *am*
  atmospheric model: <https://www.cfa.harvard.edu/~spaine/am/>
- Acquired from
  [waddafunk/Smithsonians_Discrete_Hilbert_Fourier_Hartley_Transforms](https://github.com/waddafunk/Smithsonians_Discrete_Hilbert_Fourier_Hartley_Transforms)
  (Jacopo Piccirillo, 13/10/2020), where the transform routines were isolated
  for standalone C/C++ use.

Smithsonian *am* license notice:

> This computer program containing an atmospheric propagation model for the
> submillimeter band is a work of the United States and may be used freely,
> with attribution and credit to the Smithsonian Astrophysical Observatory.
> The program is intended for educational, scholarly or research purposes. In
> connection with any commercial use of the program, the user should disclose
> clearly and conspicuously all of the information contained in the first
> sentence of this notice.

**Hilbert-transform phase convention:** the SAO implementation shifts the
phase by **+90°** — *not* the **−90°** used by MATLAB/SciPy. For a real input,
multiply the imaginary part of the analytic signal by −1
(`matlab_phase=True`) to obtain the MATLAB/SciPy-compatible result. The public
`Utils.hilbert` dispatcher defaults to `matlab_phase=True` for its `"FFT"` and
`"FHT"` backends; the low-level SAO primitives (`fht_forward`, `fht_inverse`,
`hilbert_transform`) retain the raw SAO convention, and `matlab_phase=False`
exposes it through the dispatcher.

Project homepage / repository:
<https://github.com/a-raining-day/Modal-Decomposition>
