"""
Pytest configuration for the V1 bug-check experiments.

The experiments must exercise the **source tree** (``<repo>/src``) and never the
wheel that happens to be installed in the venv, so ``src`` is forced to the
front of ``sys.path`` before anything imports ``Modal_Decomposition``.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest

import Modal_Decomposition


@pytest.fixture(autouse=True)
def _restore_process_state():
    """Reset process-level state that the probes deliberately touch."""
    yield
    setter = getattr(Modal_Decomposition, "set_seed", None)
    if setter is not None:
        try:
            setter(42, verbose=False)
        except Exception:
            pass
