"""Gate G3 3-solver self-play equilibrium & sensitivity package for SignalCapPlay.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from .market_builder import (
    FOCAL_PARTNER_CBSAS,
    MarketBundle,
    anchor_era1_action_cost,
    build_hiring_market,
    build_partner_market,
)
from .solvers import (
    EquilibriumSolution,
    TAU_GRID,
    solve_damped_ibr,
    solve_multiplicative_weights,
    solve_smoothed_fictitious_play,
)

__all__ = [
    "EquilibriumSolution",
    "FOCAL_PARTNER_CBSAS",
    "MarketBundle",
    "TAU_GRID",
    "anchor_era1_action_cost",
    "build_hiring_market",
    "build_partner_market",
    "solve_damped_ibr",
    "solve_multiplicative_weights",
    "solve_smoothed_fictitious_play",
]
