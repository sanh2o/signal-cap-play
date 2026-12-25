"""Input/output dataclasses for SignalCapPlay two-sided matching engine.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class TwoSidedMarketInputs:
    """Complete deterministic specification of one two-sided matching market instance."""

    n_proposers: int
    n_receivers: int
    proposer_segment: np.ndarray        # int64 (n_proposers,)
    receiver_segment: np.ndarray        # int64 (n_receivers,)
    proposer_vertical: np.ndarray       # float64 (n_proposers,) in [0, 1]
    receiver_vertical: np.ndarray       # float64 (n_receivers,) in [0, 1]
    proposer_wtp: np.ndarray            # float64 (n_proposers,) >= 0
    proposer_action_cost: np.ndarray    # float64 (n_proposers,) >= 0
    proposer_sponsorship_need: np.ndarray  # uint8 (n_proposers,) 0/1
    receiver_sponsorship_ok: np.ndarray    # uint8 (n_receivers,) 0/1
    receiver_attention_k: np.ndarray    # int64 (n_receivers,) >= 1
    receiver_capacity: np.ndarray       # int64 (n_receivers,) >= 1
    segment_affinity_matrix: np.ndarray | None = None  # float64 (n_p_seg, n_r_seg) optional
    sigma_ymmv: float = 0.45
    beta_vertical: float = 1.15
    gamma_affinity: float = 0.35
    boost_bonus: float = 0.45
    boost_base_price: float = 8.0
    reservation_threshold: float = 0.30
    proposer_threshold: float = 0.0
    proposer_selectivity_threshold: np.ndarray | None = None  # float64 (n_proposers,) optional override
    proposer_boost_override: np.ndarray | None = None         # bool_ (n_proposers,) optional override
    seed: int = 20261225

    def validate(self) -> None:
        if self.n_proposers <= 0 or self.n_receivers <= 0:
            raise ValueError("n_proposers and n_receivers must be positive")
        if self.proposer_segment.shape != (self.n_proposers,):
            raise ValueError("proposer_segment shape mismatch")
        if self.receiver_segment.shape != (self.n_receivers,):
            raise ValueError("receiver_segment shape mismatch")
        if self.proposer_vertical.shape != (self.n_proposers,):
            raise ValueError("proposer_vertical shape mismatch")
        if self.receiver_vertical.shape != (self.n_receivers,):
            raise ValueError("receiver_vertical shape mismatch")
        if self.proposer_wtp.shape != (self.n_proposers,):
            raise ValueError("proposer_wtp shape mismatch")
        if self.proposer_action_cost.shape != (self.n_proposers,):
            raise ValueError("proposer_action_cost shape mismatch")
        if self.proposer_sponsorship_need.shape != (self.n_proposers,):
            raise ValueError("proposer_sponsorship_need shape mismatch")
        if self.receiver_sponsorship_ok.shape != (self.n_receivers,):
            raise ValueError("receiver_sponsorship_ok shape mismatch")
        if self.receiver_attention_k.shape != (self.n_receivers,):
            raise ValueError("receiver_attention_k shape mismatch")
        if self.receiver_capacity.shape != (self.n_receivers,):
            raise ValueError("receiver_capacity shape mismatch")
        if self.proposer_selectivity_threshold is not None and self.proposer_selectivity_threshold.shape != (self.n_proposers,):
            raise ValueError("proposer_selectivity_threshold shape mismatch")
        if self.proposer_boost_override is not None and self.proposer_boost_override.shape != (self.n_proposers,):
            raise ValueError("proposer_boost_override shape mismatch")
        if np.any(self.receiver_attention_k < 1):
            raise ValueError("receiver_attention_k must be >= 1")
        if np.any(self.receiver_capacity < 1):
            raise ValueError("receiver_capacity must be >= 1")


@dataclass(frozen=True)
class MarketRunResult:
    """Outputs of a single deterministic matching-market clearing run."""

    regime_id: str
    matched_proposer_to_receiver: np.ndarray  # int64 (n_proposers,), -1 if unmatched
    n_matches: int
    match_rate: float
    total_outbound_signals: int
    mean_outbound_signals: float
    bayesian_snr: float
    unscreened_backlog_share: float
    ghosted_signal_share: float
    n_boosted_proposers: int
    total_boost_spend: float
    total_net_welfare: float
    max_signals_sent: int
    effective_cap: int | None
    segment_ymmv_quantiles: dict[int, dict[str, float]] = field(default_factory=dict)
    agent_net_utility: np.ndarray | None = None      # float64 (n_proposers,)
    receiver_vis_cutoffs: np.ndarray | None = None   # float64 (n_receivers,)
    receiver_clear_cutoffs: np.ndarray | None = None  # float64 (n_receivers,)
