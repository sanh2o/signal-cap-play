"""Reference-vs-Numba parity, Gale-Shapley stability, and Hypothesis property tests.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

from hypothesis import given, settings, strategies as st
import numpy as np

MAIN_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matching_engine import (  # noqa: E402
    TwoSidedMarketInputs,
    run_market_numba,
    run_market_reference,
    verify_no_blocking_pairs,
)
from microsegments.schema import (  # noqa: E402
    COUNTERFACTUAL_MECHANISMS,
    REGIME_ERA_2014_2019,
    REGIME_ERA_2020_2026,
)


def _make_market(n_p: int = 80, n_r: int = 60, seed: int = 20261225, cap_val: int = 2) -> TwoSidedMarketInputs:
    rng = np.random.default_rng(seed)
    return TwoSidedMarketInputs(
        n_proposers=n_p,
        n_receivers=n_r,
        proposer_segment=rng.integers(0, 6, size=n_p, dtype=np.int64),
        receiver_segment=rng.integers(0, 6, size=n_r, dtype=np.int64),
        proposer_vertical=rng.beta(2.0, 2.0, size=n_p),
        receiver_vertical=rng.beta(2.0, 2.0, size=n_r),
        proposer_wtp=rng.lognormal(2.5, 0.8, size=n_p),
        proposer_action_cost=rng.uniform(0.15, 0.65, size=n_p),
        proposer_sponsorship_need=(rng.random(n_p) < 0.2).astype(np.uint8),
        receiver_sponsorship_ok=(rng.random(n_r) < 0.65).astype(np.uint8),
        receiver_attention_k=rng.integers(4, 14, size=n_r, dtype=np.int64),
        receiver_capacity=np.full(n_r, cap_val, dtype=np.int64),
        segment_affinity_matrix=np.eye(6, dtype=np.float64) * 0.4,
        sigma_ymmv=0.45,
        seed=seed,
    )


def test_exact_reference_vs_numba_parity_all_regimes() -> None:
    inp = _make_market(n_p=80, n_r=60, seed=77, cap_val=2)
    regimes = (REGIME_ERA_2014_2019, REGIME_ERA_2020_2026, *COUNTERFACTUAL_MECHANISMS)
    for reg in regimes:
        r_ref = run_market_reference(inp, reg)
        r_num = run_market_numba(inp, reg)
        assert np.array_equal(r_ref.matched_proposer_to_receiver, r_num.matched_proposer_to_receiver), reg.regime_id
        assert r_ref.n_matches == r_num.n_matches
        assert r_ref.total_outbound_signals == r_num.total_outbound_signals
        assert r_ref.n_boosted_proposers == r_num.n_boosted_proposers
        assert abs(r_ref.match_rate - r_num.match_rate) < 1e-11
        assert abs(r_ref.bayesian_snr - r_num.bayesian_snr) < 1e-11
        assert abs(r_ref.unscreened_backlog_share - r_num.unscreened_backlog_share) < 1e-11
        assert abs(r_ref.ghosted_signal_share - r_num.ghosted_signal_share) < 1e-11
        assert abs(r_ref.total_boost_spend - r_num.total_boost_spend) < 1e-11
        assert abs(r_ref.total_net_welfare - r_num.total_net_welfare) < 1e-11
        # Enforce zero sponsorship gate violations
        m = r_num.matched_proposer_to_receiver
        for i in range(inp.n_proposers):
            j = int(m[i])
            if j >= 0 and inp.proposer_sponsorship_need[i] == 1:
                assert inp.receiver_sponsorship_ok[j] == 1
        # Enforce receiver capacity bounds
        if r_num.n_matches > 0:
            counts = np.bincount(m[m >= 0], minlength=inp.n_receivers)
            assert np.all(counts <= inp.receiver_capacity)
        # Enforce cap_eff bounds when capped
        if r_num.effective_cap is not None:
            assert r_num.max_signals_sent <= r_num.effective_cap
        # Enforce 0 blocking pairs under Gale-Shapley batch clearing
        if reg.batch_clearing:
            assert verify_no_blocking_pairs(inp, reg, m) == 0


@given(
    n_p=st.integers(min_value=10, max_value=45),
    n_r=st.integers(min_value=8, max_value=35),
    cap_val=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=1, max_value=10000),
)
@settings(max_examples=20, deadline=None)
def test_hypothesis_gale_shapley_stability_and_parity(n_p: int, n_r: int, cap_val: int, seed: int) -> None:
    inp = _make_market(n_p=n_p, n_r=n_r, seed=seed, cap_val=cap_val)
    m6 = COUNTERFACTUAL_MECHANISMS[-1]
    r_ref = run_market_reference(inp, m6)
    r_num = run_market_numba(inp, m6)
    assert np.array_equal(r_ref.matched_proposer_to_receiver, r_num.matched_proposer_to_receiver)
    assert abs(r_ref.total_net_welfare - r_num.total_net_welfare) < 1e-11
    assert verify_no_blocking_pairs(inp, m6, r_num.matched_proposer_to_receiver) == 0


def test_congestion_monotonicity_under_falling_action_cost() -> None:
    inp = _make_market(n_p=120, n_r=80, seed=99, cap_val=1)
    high_cost = replace(REGIME_ERA_2014_2019, action_cost_multiplier=1.0, signal_cap_k=None)
    low_cost = replace(REGIME_ERA_2014_2019, action_cost_multiplier=0.02, signal_cap_k=None)
    r_hi = run_market_numba(inp, high_cost)
    r_lo = run_market_numba(inp, low_cost)
    assert r_lo.mean_outbound_signals >= r_hi.mean_outbound_signals
    assert r_lo.unscreened_backlog_share >= r_hi.unscreened_backlog_share
    assert r_lo.bayesian_snr <= r_hi.bayesian_snr


def test_numba_throughput_smoke() -> None:
    inp = _make_market(n_p=2500, n_r=1000, seed=2027, cap_val=2)
    m6 = COUNTERFACTUAL_MECHANISMS[-1]
    # Warm JIT compile once
    _ = run_market_numba(_make_market(n_p=40, n_r=30, seed=1), m6)
    t0 = time.perf_counter()
    res = run_market_numba(inp, m6)
    elapsed = time.perf_counter() - t0
    assert res.n_matches > 0
    assert elapsed < 10.0, f"Numba throughput too slow: {elapsed:.2f} s"
