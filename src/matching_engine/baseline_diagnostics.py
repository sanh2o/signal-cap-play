#!/usr/bin/env python3
"""Gate G2 non-strategic single-pass baseline wiring diagnostics.

Verifies end-to-end compatibility between Gate G1 calibrated micro-segment Parquets
and the 8-core Numba matching engine across static Era 1 vs. static Era 2 inputs —
strictly ZERO self-play equilibrium iteration and ZERO M4-M6 counterfactual sweeps
(preserving clean preregistration prior to freezing PREREG_V1.md).

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq

MAIN_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compute_runner  # noqa: E402
from matching_engine import TwoSidedMarketInputs, run_market_numba  # noqa: E402
from microsegments.schema import PARTNER_AXES, REGIME_ERA_2014_2019, REGIME_ERA_2020_2026  # noqa: E402

DERIVED = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))


def build_hiring_sample(n_p: int = 2000, n_r: int = 500, seed: int = 20261225, sigma_ymmv: float = 0.378) -> TwoSidedMarketInputs:
    cand = pq.read_table(DERIVED / "hiring_candidates_200k.parquet")
    vac = pq.read_table(DERIVED / "hiring_vacancies_25k.parquet")
    rng = np.random.default_rng(seed)
    c_idx = rng.choice(cand.num_rows, size=n_p, replace=False)
    v_idx = rng.choice(vac.num_rows, size=n_r, replace=False)

    # Collapse segments to CBSA+SOC coarse index for compact diagnostic affinity matrix
    p_seg_full = cand["segment_id"].to_numpy()[c_idx]
    r_seg_full = vac["segment_id"].to_numpy()[v_idx]
    p_seg = (p_seg_full % 18).astype(np.int64)
    r_seg = (r_seg_full % 18).astype(np.int64)
    aff = np.eye(18, dtype=np.float64) * 0.25

    return TwoSidedMarketInputs(
        n_proposers=n_p,
        n_receivers=n_r,
        proposer_segment=p_seg,
        receiver_segment=r_seg,
        proposer_vertical=cand["vertical_score"].to_numpy()[c_idx].astype(np.float64),
        receiver_vertical=vac["vertical_score"].to_numpy()[v_idx].astype(np.float64),
        proposer_wtp=cand["willingness_to_pay"].to_numpy()[c_idx].astype(np.float64),
        proposer_action_cost=rng.uniform(0.25, 0.70, size=n_p),
        proposer_sponsorship_need=cand["sponsorship_flag"].to_numpy()[c_idx].astype(np.uint8),
        receiver_sponsorship_ok=vac["sponsorship_flag"].to_numpy()[v_idx].astype(np.uint8),
        receiver_attention_k=rng.integers(10, 28, size=n_r, dtype=np.int64),
        receiver_capacity=np.full(n_r, 1, dtype=np.int64),
        segment_affinity_matrix=aff,
        sigma_ymmv=sigma_ymmv,
        seed=seed,
    )


def build_partner_sample(n_p: int = 1200, n_r: int = 1200, seed: int = 20261226, sigma_ymmv: float = 0.378) -> TwoSidedMarketInputs:
    part = pq.read_table(DERIVED / "partner_agents_200k.parquet")
    seg_all = part["segment_id"].to_numpy()
    coords = np.unravel_index(seg_all, PARTNER_AXES.shape)
    male_pool = np.flatnonzero(coords[1] == 1)
    female_pool = np.flatnonzero(coords[1] == 0)

    rng = np.random.default_rng(seed)
    m_idx = rng.choice(male_pool, size=n_p, replace=False)
    f_idx = rng.choice(female_pool, size=n_r, replace=False)

    # Origin-stratum affinity (small empirical homophily from SpeedDating gamma=0.032 scaled mildly)
    p_orig = coords[3][m_idx].astype(np.int64)
    r_orig = coords[3][f_idx].astype(np.int64)
    aff = np.eye(7, dtype=np.float64) * 0.12

    return TwoSidedMarketInputs(
        n_proposers=n_p,
        n_receivers=n_r,
        proposer_segment=p_orig,
        receiver_segment=r_orig,
        proposer_vertical=part["vertical_score"].to_numpy()[m_idx].astype(np.float64),
        receiver_vertical=part["vertical_score"].to_numpy()[f_idx].astype(np.float64),
        proposer_wtp=part["willingness_to_pay"].to_numpy()[m_idx].astype(np.float64),
        proposer_action_cost=rng.uniform(0.25, 0.70, size=n_p),
        proposer_sponsorship_need=np.zeros(n_p, dtype=np.uint8),
        receiver_sponsorship_ok=np.ones(n_r, dtype=np.uint8),
        receiver_attention_k=rng.integers(8, 22, size=n_r, dtype=np.int64),
        receiver_capacity=np.full(n_r, 1, dtype=np.int64),
        segment_affinity_matrix=aff,
        sigma_ymmv=sigma_ymmv,
        seed=seed,
    )


def _summarize_res(res, elapsed_s: float) -> dict:
    iqrs = [q["iqr"] for q in res.segment_ymmv_quantiles.values() if q["n"] > 10]
    return {
        "regime_id": res.regime_id,
        "elapsed_s": round(elapsed_s, 4),
        "n_matches": int(res.n_matches),
        "match_rate": round(float(res.match_rate), 6),
        "mean_outbound_signals": round(float(res.mean_outbound_signals), 4),
        "bayesian_snr": round(float(res.bayesian_snr), 6),
        "unscreened_backlog_share": round(float(res.unscreened_backlog_share), 6),
        "n_boosted_proposers": int(res.n_boosted_proposers),
        "total_boost_spend": round(float(res.total_boost_spend), 2),
        "total_net_welfare": round(float(res.total_net_welfare), 2),
        "min_segment_iqr": round(float(min(iqrs)) if iqrs else 0.0, 4),
        "median_segment_iqr": round(float(np.median(iqrs)) if iqrs else 0.0, 4),
    }


def main() -> int:
    sd = json.loads((DERIVED / "empirical_bilateral_fit.json").read_text())
    sigma_ymmv = float(sd["sigma_ymmv_calibrated"])

    t_all = time.perf_counter()
    out: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "sigma_ymmv": sigma_ymmv, "tracks": {}}
    with compute_runner.priority_compute("gate-g2-static-baseline-diagnostics", ttl_min=10, threads=8, allow_blackout=True):
        # Warm JIT once
        _ = run_market_numba(build_hiring_sample(60, 30, seed=1, sigma_ymmv=sigma_ymmv), REGIME_ERA_2014_2019)

        for track_name, inp in (
            ("hiring_static_sample", build_hiring_sample(2000, 500, seed=20261225, sigma_ymmv=sigma_ymmv)),
            ("partner_static_sample", build_partner_sample(1200, 1200, seed=20261226, sigma_ymmv=sigma_ymmv)),
        ):
            track_res = {}
            for reg in (REGIME_ERA_2014_2019, REGIME_ERA_2020_2026):
                t0 = time.perf_counter()
                r = run_market_numba(inp, reg)
                dt = time.perf_counter() - t0
                track_res[reg.regime_id] = _summarize_res(r, dt)
            out["tracks"][track_name] = track_res

    out["total_elapsed_s"] = round(time.perf_counter() - t_all, 3)
    out["note"] = "Strictly static single-pass wiring check; zero self-play equilibrium iteration and zero M4-M6 counterfactual sweeps."
    (DERIVED / "g2_baseline_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
