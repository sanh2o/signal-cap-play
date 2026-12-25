"""Stratified market builders & Era 1 action-cost anchoring for Gate G3 self-play.

Draws deterministic stratified micro-populations from Gate G1 IPF-calibrated Parquets
(data/) preserving local CBSA unmarried M:F ratios, sponsorship
constraints, and Horvitz-Thompson population weights.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from matching_engine import TwoSidedMarketInputs
from matching_engine.reference_engine import build_pairwise_matrices
from microsegments.schema import HIRING_AXES, PARTNER_AXES, PlatformEraRegime

DERIVED_DIR = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))

FOCAL_PARTNER_CBSAS: tuple[str, ...] = (
    "12420_Austin",
    "41940_SanJose",
    "41860_SF",
    "19100_DFW",
    "26420_Houston",
    "35620_NYC",
    "16980_Chicago",
    "14460_Boston",
)


@dataclass(frozen=True)
class MarketBundle:
    """Market inputs alongside micro-segment metadata and precomputed pairwise arrays."""

    track: str
    inputs: TwoSidedMarketInputs
    eps_p: np.ndarray
    eps_r: np.ndarray
    eligible: np.ndarray
    aff: np.ndarray
    pop_weights: np.ndarray
    segment_labels: dict[int, str]
    squeezed_mask: np.ndarray
    baseline_modal_mask: np.ndarray
    cbsa_ids: np.ndarray  # int64 (n_proposers,) for same-CBSA YMMV overlap checks


def _load_defaults() -> tuple[float, float]:
    sd = json.loads((DERIVED_DIR / "empirical_bilateral_fit.json").read_text(encoding="utf-8"))
    return float(sd["sigma_ymmv_calibrated"]), 0.08


def build_hiring_market(
    *,
    n_p: int = 2400,
    n_r: int = 600,
    seed: int = 20261225,
    sigma_ymmv: float | None = None,
    attention_k_scale: float = 1.0,
    homophily_scale: float = 1.0,
    action_cost_scale: float = 1.0,
    boost_base_price: float = 0.045,
) -> MarketBundle:
    """Build stratified Track A Hiring market across 6 SOC x 3 Sponsorship = 18 strata."""
    default_sigma, _ = _load_defaults()
    sigma = float(default_sigma if sigma_ymmv is None else sigma_ymmv)

    cand = pq.read_table(DERIVED_DIR / "hiring_candidates_200k.parquet")
    vac = pq.read_table(DERIVED_DIR / "hiring_vacancies_25k.parquet")
    rng = np.random.default_rng(seed)

    c_seg_full = cand["segment_id"].to_numpy()
    c_coords = np.unravel_index(c_seg_full, HIRING_AXES.candidate_shape)
    c_soc = c_coords[1]
    c_spons = c_coords[4]
    c_stratum = (c_soc * 3 + c_spons).astype(np.int64)  # 0..17
    c_cbsa_all = c_coords[0].astype(np.int64)

    # Guarantee adequate sample in every stratum (esp. Software_AI x New_Visa_Sponsorship = stratum 2)
    chosen_c: list[np.ndarray] = []
    pop_w_c: list[np.ndarray] = []
    base_quota = np.full(18, 95, dtype=np.int64)
    base_quota[0] = 240   # Software_AI x Citizen_PR
    base_quota[1] = 150   # Software_AI x Transfer_EAD
    base_quota[2] = 150   # Software_AI x New_Visa_Sponsorship
    if int(base_quota.sum()) > n_p:
        scaled_q = np.maximum(12, np.floor(base_quota.astype(np.float64) / float(base_quota.sum()) * n_p).astype(np.int64))
        while int(scaled_q.sum()) > n_p:
            scaled_q[int(np.argmax(scaled_q))] -= 1
        base_quota = scaled_q
    remaining = n_p - int(base_quota.sum())
    if remaining > 0:
        counts_all = np.bincount(c_stratum, minlength=18).astype(np.float64)
        extra = np.round(counts_all / counts_all.sum() * remaining).astype(np.int64)
        diff = remaining - int(extra.sum())
        extra[int(np.argmax(counts_all))] += diff
        base_quota += extra

    for st_id in range(18):
        pool = np.flatnonzero(c_stratum == st_id)
        take = min(int(base_quota[st_id]), pool.size)
        if take <= 0:
            continue
        pick = rng.choice(pool, size=take, replace=False)
        chosen_c.append(pick)
        pop_w_c.append(np.full(take, float(pool.size) / float(take), dtype=np.float64))

    c_idx = np.concatenate(chosen_c)
    pop_weights = np.concatenate(pop_w_c)
    if c_idx.size < n_p:
        need = n_p - c_idx.size
        avail = np.setdiff1d(np.arange(cand.num_rows), c_idx, assume_unique=True)
        add = rng.choice(avail, size=need, replace=False)
        c_idx = np.concatenate([c_idx, add])
        pop_weights = np.concatenate([pop_weights, np.ones(need, dtype=np.float64)])
    elif c_idx.size > n_p:
        c_idx = c_idx[:n_p]
        pop_weights = pop_weights[:n_p]

    # Stratified vacancy sample across the 18 (SOC x Sponsorship_ok) strata
    v_seg_full = vac["segment_id"].to_numpy()
    v_coords = np.unravel_index(v_seg_full, HIRING_AXES.vacancy_shape)
    v_stratum = (v_coords[1] * 3 + v_coords[2]).astype(np.int64)
    v_pick_list: list[np.ndarray] = []
    v_counts = np.bincount(v_stratum, minlength=18).astype(np.float64)
    v_quotas = np.maximum(8, np.round(v_counts / v_counts.sum() * n_r).astype(np.int64))
    while int(v_quotas.sum()) > n_r:
        v_quotas[int(np.argmax(v_quotas))] -= 1
    while int(v_quotas.sum()) < n_r:
        v_quotas[int(np.argmax(v_counts))] += 1
    for st_id in range(18):
        pool = np.flatnonzero(v_stratum == st_id)
        take = min(int(v_quotas[st_id]), pool.size)
        if take > 0:
            v_pick_list.append(rng.choice(pool, size=take, replace=False))
    v_idx = np.concatenate(v_pick_list)
    if v_idx.size < n_r:
        avail = np.setdiff1d(np.arange(vac.num_rows), v_idx, assume_unique=True)
        v_idx = np.concatenate([v_idx, rng.choice(avail, size=n_r - v_idx.size, replace=False)])
    v_idx = v_idx[:n_r]

    p_seg = c_stratum[c_idx]
    r_seg = v_stratum[v_idx]
    # Segment affinity: same SOC cluster gets positive match boost
    p_soc_mat = (np.arange(18) // 3)[:, None]
    r_soc_mat = (np.arange(18) // 3)[None, :]
    aff_mat = np.where(p_soc_mat == r_soc_mat, 0.35 * homophily_scale, -0.35 * homophily_scale)

    # Attention K_j scaled around [12..28]
    k_raw = rng.integers(12, 29, size=n_r).astype(np.float64) * float(attention_k_scale)
    attention_k = np.maximum(3, np.round(k_raw).astype(np.int64))

    action_cost = rng.uniform(0.75, 1.25, size=n_p) * float(action_cost_scale)
    labels = {
        soc_i * 3 + sp_i: f"{HIRING_AXES.soc_clusters[soc_i]}|{HIRING_AXES.sponsorship_regimes[sp_i]}"
        for soc_i in range(6)
        for sp_i in range(3)
    }

    inp = TwoSidedMarketInputs(
        n_proposers=n_p,
        n_receivers=n_r,
        proposer_segment=p_seg,
        receiver_segment=r_seg,
        proposer_vertical=cand["vertical_score"].to_numpy()[c_idx].astype(np.float64),
        receiver_vertical=vac["vertical_score"].to_numpy()[v_idx].astype(np.float64),
        proposer_wtp=cand["willingness_to_pay"].to_numpy()[c_idx].astype(np.float64),
        proposer_action_cost=action_cost,
        proposer_sponsorship_need=cand["sponsorship_flag"].to_numpy()[c_idx].astype(np.uint8),
        receiver_sponsorship_ok=vac["sponsorship_flag"].to_numpy()[v_idx].astype(np.uint8),
        receiver_attention_k=attention_k,
        receiver_capacity=np.full(n_r, 1, dtype=np.int64),
        segment_affinity_matrix=aff_mat,
        sigma_ymmv=sigma,
        beta_vertical=1.15,
        gamma_affinity=1.0,
        boost_bonus=0.45,
        boost_base_price=float(boost_base_price),
        reservation_threshold=0.30,
        proposer_threshold=0.0,
        seed=seed,
    )
    eps_p, eps_r, eligible, aff = build_pairwise_matrices(inp)
    squeezed_mask = p_seg == 2          # Software_AI | New_Visa_Sponsorship
    baseline_modal_mask = p_seg == 0    # Software_AI | Citizen_PR
    return MarketBundle(
        track="hiring",
        inputs=inp,
        eps_p=eps_p,
        eps_r=eps_r,
        eligible=eligible,
        aff=aff,
        pop_weights=pop_weights,
        segment_labels=labels,
        squeezed_mask=squeezed_mask,
        baseline_modal_mask=baseline_modal_mask,
        cbsa_ids=c_cbsa_all[c_idx],
    )


def build_partner_market(
    *,
    n_p: int = 1800,
    n_r: int = 1800,
    seed: int = 20261226,
    sigma_ymmv: float | None = None,
    attention_k_scale: float = 1.0,
    homophily_scale: float = 1.0,
    action_cost_scale: float = 1.0,
    boost_base_price: float = 0.045,
) -> MarketBundle:
    """Build stratified Track B Partner-Search market preserving local CBSA M:F ratios."""
    default_sigma, _ = _load_defaults()
    sigma = float(default_sigma if sigma_ymmv is None else sigma_ymmv)

    part = pq.read_table(DERIVED_DIR / "partner_agents_200k.parquet")
    cell_w = pq.read_table(DERIVED_DIR / "partner_cell_weights.parquet")["weight"].to_numpy().reshape(PARTNER_AXES.shape)
    rng = np.random.default_rng(seed)

    seg_all = part["segment_id"].to_numpy()
    coords = np.unravel_index(seg_all, PARTNER_AXES.shape)
    c_all, sx_all, orig_all = coords[0], coords[1], coords[3]

    focal_indices = [PARTNER_AXES.cbsas.index(c) for c in FOCAL_PARTNER_CBSAS]
    n_f = len(focal_indices)

    # Compute exact empirical CBSA unmarried M:F ratio from calibrated cell weights
    m_mass = np.array([float(cell_w[ci, 1].sum()) for ci in focal_indices])
    f_mass = np.array([float(cell_w[ci, 0].sum()) for ci in focal_indices])
    # Allocate proposers (Male) and receivers (Female) across focal CBSAs preserving local M:F ratios
    tot_pair = m_mass + f_mass
    m_prop = m_mass / m_mass.sum()
    f_prop = f_mass / f_mass.sum()

    m_quotas = np.maximum(110, np.round(m_prop * n_p).astype(np.int64))
    while int(m_quotas.sum()) > n_p:
        m_quotas[int(np.argmax(m_quotas))] -= 1
    while int(m_quotas.sum()) < n_p:
        m_quotas[int(np.argmax(m_mass))] += 1

    f_quotas = np.maximum(110, np.round(f_prop * n_r).astype(np.int64))
    while int(f_quotas.sum()) > n_r:
        f_quotas[int(np.argmax(f_quotas))] -= 1
    while int(f_quotas.sum()) < n_r:
        f_quotas[int(np.argmax(f_mass))] += 1

    m_picks: list[np.ndarray] = []
    f_picks: list[np.ndarray] = []
    pop_w_m: list[np.ndarray] = []
    cbsa_m_list: list[np.ndarray] = []

    for fi, ci in enumerate(focal_indices):
        pool_m = np.flatnonzero((c_all == ci) & (sx_all == 1))
        pool_f = np.flatnonzero((c_all == ci) & (sx_all == 0))
        q_m = min(int(m_quotas[fi]), pool_m.size)
        q_f = min(int(f_quotas[fi]), pool_f.size)

        # Ensure >= 90 South Asian males in Austin (ci=0) and San Jose (ci=4) for tight H2b statistics
        if ci in (0, 4) and q_m >= 90:
            sa_m = np.flatnonzero((c_all == ci) & (sx_all == 1) & (orig_all == 0))
            other_m = np.flatnonzero((c_all == ci) & (sx_all == 1) & (orig_all != 0))
            take_sa = min(90, sa_m.size)
            take_ot = min(q_m - take_sa, other_m.size)
            p_sa = rng.choice(sa_m, size=take_sa, replace=False)
            p_ot = rng.choice(other_m, size=take_ot, replace=False)
            pick_m = np.concatenate([p_sa, p_ot])
            w_m = np.concatenate([
                np.full(take_sa, float(sa_m.size) / float(take_sa), dtype=np.float64),
                np.full(take_ot, float(other_m.size) / float(take_ot), dtype=np.float64),
            ])
        else:
            pick_m = rng.choice(pool_m, size=q_m, replace=False)
            w_m = np.full(q_m, float(pool_m.size) / float(q_m), dtype=np.float64)

        pick_f = rng.choice(pool_f, size=q_f, replace=False)
        m_picks.append(pick_m)
        f_picks.append(pick_f)
        pop_w_m.append(w_m)
        cbsa_m_list.append(np.full(pick_m.size, fi, dtype=np.int64))

    m_idx = np.concatenate(m_picks)
    f_idx = np.concatenate(f_picks)
    pop_weights = np.concatenate(pop_w_m)
    p_fi = np.concatenate(cbsa_m_list)
    r_fi = np.array([focal_indices.index(int(c)) for c in c_all[f_idx]], dtype=np.int64)

    # Encode segment as (local_cbsa_idx * 7 + origin_idx) => 56 segments
    p_orig = orig_all[m_idx].astype(np.int64)
    r_orig = orig_all[f_idx].astype(np.int64)
    p_seg = (p_fi * 7 + p_orig).astype(np.int64)
    r_seg = (r_fi * 7 + r_orig).astype(np.int64)

    # Cross-CBSA penalty -1.25 (local metro market pools) + same-origin homophily 0.08 * scale
    s_c = (np.arange(n_f * 7) // 7)[:, None]
    t_c = (np.arange(n_f * 7) // 7)[None, :]
    s_o = (np.arange(n_f * 7) % 7)[:, None]
    t_o = (np.arange(n_f * 7) % 7)[None, :]
    aff_mat = np.where(s_c == t_c, 0.0, -1.25) + np.where((s_c == t_c) & (s_o == t_o), 0.08 * homophily_scale, 0.0)

    k_raw = rng.integers(10, 23, size=f_idx.size).astype(np.float64) * float(attention_k_scale)
    attention_k = np.maximum(3, np.round(k_raw).astype(np.int64))
    action_cost = rng.uniform(0.75, 1.25, size=m_idx.size) * float(action_cost_scale)

    labels = {
        fi * 7 + oi: f"{FOCAL_PARTNER_CBSAS[fi]}|{PARTNER_AXES.origin_strata[oi]}"
        for fi in range(n_f)
        for oi in range(7)
    }

    inp = TwoSidedMarketInputs(
        n_proposers=int(m_idx.size),
        n_receivers=int(f_idx.size),
        proposer_segment=p_seg,
        receiver_segment=r_seg,
        proposer_vertical=part["vertical_score"].to_numpy()[m_idx].astype(np.float64),
        receiver_vertical=part["vertical_score"].to_numpy()[f_idx].astype(np.float64),
        proposer_wtp=part["willingness_to_pay"].to_numpy()[m_idx].astype(np.float64),
        proposer_action_cost=action_cost,
        proposer_sponsorship_need=np.zeros(m_idx.size, dtype=np.uint8),
        receiver_sponsorship_ok=np.ones(f_idx.size, dtype=np.uint8),
        receiver_attention_k=attention_k,
        receiver_capacity=np.full(f_idx.size, 1, dtype=np.int64),
        segment_affinity_matrix=aff_mat,
        sigma_ymmv=sigma,
        beta_vertical=1.15,
        gamma_affinity=1.0,
        boost_bonus=0.45,
        boost_base_price=float(boost_base_price),
        reservation_threshold=0.30,
        proposer_threshold=0.0,
        seed=seed,
    )
    eps_p, eps_r, eligible, aff = build_pairwise_matrices(inp)
    # Squeezed: South Asian Male in Austin (fi=0, orig=0) and San Jose (fi=1, orig=0) where local M:F > 1.12
    squeezed_mask = np.isin(p_seg, [0, 7])
    # Modal balanced baseline: NonHisp_White (orig=2) in NYC (fi=5) & DFW (fi=3) where local M:F ~ 0.99-1.00
    baseline_modal_mask = np.isin(p_seg, [3 * 7 + 2, 5 * 7 + 2])
    return MarketBundle(
        track="partner",
        inputs=inp,
        eps_p=eps_p,
        eps_r=eps_r,
        eligible=eligible,
        aff=aff,
        pop_weights=pop_weights,
        segment_labels=labels,
        squeezed_mask=squeezed_mask,
        baseline_modal_mask=baseline_modal_mask,
        cbsa_ids=p_fi,
    )


def anchor_era1_action_cost(
    bundle: MarketBundle,
    *,
    target_low: float = 14.0,
    target_high: float = 22.0,
    max_bisect: int = 16,
) -> tuple[MarketBundle, float, float]:
    """1D bisection anchoring baseline action_cost_scale so unboosted Era 1 lands in [14, 22] signals."""
    from .solvers import solve_damped_ibr

    era1_unboosted = PlatformEraRegime(
        regime_id="era1_anchor_check",
        label="Era 1 Unboosted Anchor",
        era="2014-2019",
        action_cost_multiplier=1.0,
        signal_cap_k=None,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
    )
    base_cost = bundle.inputs.proposer_action_cost.copy()
    lo, hi = 0.05, 4.0
    best_scale = 1.0
    best_sig = 0.0
    target_mid = 0.5 * (target_low + target_high)

    for _ in range(max_bisect):
        mid = 0.5 * (lo + hi)
        test_inp = replace(bundle.inputs, proposer_action_cost=base_cost * mid)
        test_b = replace(bundle, inputs=test_inp)
        sol = solve_damped_ibr(test_b, era1_unboosted, max_iter=16, damping=0.55)
        sig = sol.result.mean_outbound_signals
        if abs(sig - target_mid) < abs(best_sig - target_mid) or best_sig == 0.0:
            best_scale = mid
            best_sig = sig
        if target_low <= sig <= target_high:
            best_scale = mid
            best_sig = sig
            break
        if sig > target_high:
            lo = mid
        else:
            hi = mid

    anchored_inp = replace(bundle.inputs, proposer_action_cost=base_cost * best_scale)
    return replace(bundle, inputs=anchored_inp), float(best_scale), float(best_sig)
