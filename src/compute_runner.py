"""Portable 8-core-capped compute context for public SignalCapPlay runs.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Iterator

OWNER = "SignalCapPlay"
MAX_THREADS = 8
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def priority_env(threads: int = MAX_THREADS, base_env: dict[str, str] | None = None) -> dict[str, str]:
    capped = max(1, min(int(threads), MAX_THREADS))
    env = dict(os.environ if base_env is None else base_env)
    for var in THREAD_ENV_VARS:
        env[var] = str(capped)
    return env


@contextmanager
def priority_compute(
    reason: str,
    *,
    ttl_min: int = 120,
    threads: int = MAX_THREADS,
    allow_blackout: bool = False,
    check_resources: bool = True,
) -> Iterator[dict]:
    """Portable thread-capped context manager (no local cluster lock required)."""
    del reason, ttl_min, allow_blackout, check_resources
    capped = max(1, min(int(threads), MAX_THREADS))
    yield {"owner": OWNER, "threads": capped}
