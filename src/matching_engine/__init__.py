"""Core two-sided matching & Bayesian finite-attention screening engine (Reference + 8-core Numba).

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from .models import MarketRunResult, TwoSidedMarketInputs
from .numba_engine import run_market_numba, verify_no_blocking_pairs
from .reference_engine import run_market_reference

__all__ = [
    "MarketRunResult",
    "TwoSidedMarketInputs",
    "run_market_numba",
    "run_market_reference",
    "verify_no_blocking_pairs",
]
