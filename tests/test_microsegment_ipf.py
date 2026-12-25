"""Tests for hierarchical micro-segment schema, IPF synthesizer, and YMMV dispersion.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

MAIN_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from microsegments import (  # noqa: E402
    COUNTERFACTUAL_MECHANISMS,
    HIRING_AXES,
    PARTNER_AXES,
    REGIME_ERA_2014_2019,
    REGIME_ERA_2020_2026,
    MarginalConstraint,
    MicroSegmentDistribution,
    fit_ipf,
    summarize_ymmv_quantiles,
    synthesize_micro_population,
)


def test_axis_dimensions_and_era_regimes() -> None:
    assert HIRING_AXES.n_candidate_segments == 6480
    assert HIRING_AXES.n_vacancy_segments == 540
    assert PARTNER_AXES.n_segments == 10500
    assert "12420_Austin" in PARTNER_AXES.cbsas
    assert "19100_DFW" in PARTNER_AXES.cbsas
    assert "26420_Houston" in PARTNER_AXES.cbsas
    assert "South_Asian_Asian_Indian" in PARTNER_AXES.origin_strata
    assert REGIME_ERA_2020_2026.action_cost_multiplier < REGIME_ERA_2014_2019.action_cost_multiplier
    assert REGIME_ERA_2020_2026.free_reach_throttle > REGIME_ERA_2014_2019.free_reach_throttle
    assert len(COUNTERFACTUAL_MECHANISMS) == 6

    seg = MicroSegmentDistribution(
        track="partner",
        segment_id=0,
        axis_indices=(0, 0, 0, 0, 0, 0),
        population_weight=100.0,
    )
    seg.validate()


def test_ipf_3way_exact_marginal_reconstruction() -> None:
    rng = np.random.default_rng(42)
    shape = (5, 4, 3)
    true_joint = rng.uniform(10.0, 200.0, size=shape)
    m_0 = MarginalConstraint(axes=(0,), target=true_joint.sum(axis=(1, 2)), name="ax0")
    m_12 = MarginalConstraint(axes=(1, 2), target=true_joint.sum(axis=0), name="ax12")
    m_02 = MarginalConstraint(axes=(0, 2), target=true_joint.sum(axis=1), name="ax02")

    res = fit_ipf(shape, [m_0, m_12, m_02], prior_strength=1e-3, max_iter=500, tol=1e-10)
    assert res.converged is True
    assert res.max_marginal_l1_error < 1e-6
    assert np.isclose(res.weights.sum(), true_joint.sum(), rtol=1e-9)


def test_ipf_4way_sparse_thin_cells_shrinkage() -> None:
    shape = (6, 2, 5, 7)
    # Build positive 1D/2D marginals with deliberately skewed very small strata
    m_cbsa = np.array([120.0, 300.0, 280.0, 450.0, 210.0, 40.0])
    m_sex = np.array([690.0, 710.0])
    m_age = np.array([260.0, 360.0, 340.0, 250.0, 190.0])
    m_origin = np.array([45.0, 95.0, 620.0, 180.0, 360.0, 35.0, 65.0])
    # 2D table slightly coupling CBSA x origin
    base_2d = np.outer(m_cbsa, m_origin)
    base_2d = base_2d / base_2d.sum() * m_cbsa.sum()

    res = fit_ipf(
        shape,
        [
            MarginalConstraint(axes=(0,), target=m_cbsa, name="cbsa"),
            MarginalConstraint(axes=(1,), target=m_sex, name="sex"),
            MarginalConstraint(axes=(2,), target=m_age, name="age"),
            MarginalConstraint(axes=(3,), target=m_origin, name="origin"),
            MarginalConstraint(axes=(0, 3), target=base_2d, name="cbsa_x_origin"),
        ],
        prior_strength=1e-2,
        max_iter=300,
        tol=1e-9,
    )
    assert res.converged is True
    assert res.max_marginal_l1_error < 1e-6
    assert np.all(np.isfinite(res.weights))
    assert np.all(res.weights > 0.0)


def test_ipf_handles_structural_zero_marginal_cleanly() -> None:
    shape = (3, 2, 2)
    m_0 = np.array([100.0, 200.0, 150.0])
    m_12 = np.array([[150.0, 0.0], [150.0, 150.0]])
    res = fit_ipf(
        shape,
        [
            MarginalConstraint(axes=(0,), target=m_0, name="ax0"),
            MarginalConstraint(axes=(1, 2), target=m_12, name="ax12"),
        ],
        prior_strength=1e-3,
    )
    assert res.converged is True
    assert res.max_marginal_l1_error < 1e-6
    assert np.all(res.weights[:, 0, 1] == 0.0)
    assert np.all(np.isfinite(res.weights))


def test_synthesize_micro_population_deterministic_and_ymmv_dispersion() -> None:
    weights = np.array([[50.0, 150.0], [300.0, 500.0]])
    pop1 = synthesize_micro_population(weights, 10_000, seed=1234, sigma_ymmv=0.4)
    pop2 = synthesize_micro_population(weights, 10_000, seed=1234, sigma_ymmv=0.4)
    assert np.array_equal(pop1["segment_id"], pop2["segment_id"])
    assert np.allclose(pop1["vertical_score"], pop2["vertical_score"])
    assert np.allclose(pop1["ymmv_shock"], pop2["ymmv_shock"])

    # Exact stratified counts match largest-remainder allocation
    counts = np.bincount(pop1["segment_id"], minlength=4)
    assert list(counts) == [500, 1500, 3000, 5000]

    # Within-segment YMMV dispersion is strictly non-degenerate
    seg3_mask = pop1["segment_id"] == 3
    q = summarize_ymmv_quantiles(pop1["ymmv_shock"][seg3_mask])
    assert q["p10"] < q["p25"] < q["p50"] < q["p75"] < q["p90"]
    assert q["iqr"] > 0.35
    assert q["n"] == 5000.0
    assert np.all((pop1["vertical_score"] > 0.0) & (pop1["vertical_score"] < 1.0))
