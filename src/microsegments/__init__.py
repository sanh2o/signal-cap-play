"""Hierarchical micro-segment schema, IPF synthesizer, and YMMV quantile helpers.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from .ipf_synthesizer import (
    IPFResult,
    MarginalConstraint,
    fit_ipf,
    summarize_ymmv_quantiles,
    synthesize_micro_population,
)
from .schema import (
    HIRING_AXES,
    PARTNER_AXES,
    HiringMarketAxes,
    MicroSegmentDistribution,
    PartnerMarketAxes,
    PlatformEraRegime,
    REGIME_ERA_2014_2019,
    REGIME_ERA_2020_2026,
    COUNTERFACTUAL_MECHANISMS,
)

__all__ = [
    "COUNTERFACTUAL_MECHANISMS",
    "HIRING_AXES",
    "HiringMarketAxes",
    "IPFResult",
    "MarginalConstraint",
    "MicroSegmentDistribution",
    "PARTNER_AXES",
    "PartnerMarketAxes",
    "PlatformEraRegime",
    "REGIME_ERA_2014_2019",
    "REGIME_ERA_2020_2026",
    "fit_ipf",
    "summarize_ymmv_quantiles",
    "synthesize_micro_population",
]
