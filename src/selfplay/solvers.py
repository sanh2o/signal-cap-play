"""Three independent self-play equilibrium solvers on 8-core Numba for Gate G3.

1. Damped Iterated Best Response (IBR)
2. Smoothed Fictitious Play / Quantal Response Equilibrium (QRE)
3. Multiplicative-Weights / Replicator Dynamics (Hedge)

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from numba import njit, prange
import numpy as np

from matching_engine import MarketRunResult, run_market_numba
from matching_engine.reference_engine import compute_effective_cap
from microsegments.schema import PlatformEraRegime
from .market_builder import MarketBundle

TAU_GRID = np.array([-0.40, -0.15, 0.05, 0.25, 0.45, 0.65, 0.85, 1.10, 1.40], dtype=np.float64)
PHI_GOLDEN = 0.6180339887498949


@dataclass(frozen=True)
class EquilibriumSolution:
    solver: str
    regime_id: str
    result: MarketRunResult
    iterations: int
    converged: bool
    eps_nash_pct: float
    policy_probs: np.ndarray
    thresh_vec: np.ndarray
    boost_vec: np.ndarray
    exact_audit_mean_regret: float | None = None


@njit(cache=True)
def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


@njit(cache=True)
def _sort_desc_pairs(vals: np.ndarray, ids: np.ndarray, n: int) -> None:
    """In-place deterministic insertion sort on short candidate lists."""
    for i in range(1, n):
        v = vals[i]
        idx = ids[i]
        j = i - 1
        while j >= 0 and (vals[j] < v or (vals[j] == v and ids[j] > idx)):
            vals[j + 1] = vals[j]
            ids[j + 1] = ids[j]
            j -= 1
        vals[j + 1] = v
        ids[j + 1] = idx


@njit(parallel=True, cache=True)
def _compute_atomistic_payoffs_kernel(
    n_p: int,
    n_r: int,
    proposer_vertical: np.ndarray,
    receiver_vertical: np.ndarray,
    aff: np.ndarray,
    eps_p: np.ndarray,
    eps_r: np.ndarray,
    eligible: np.ndarray,
    c_eff: np.ndarray,
    eff_boost_cost_vec: np.ndarray,
    vis_cut: np.ndarray,
    clear_cut: np.ndarray,
    tau_grid: np.ndarray,
    allow_boost: bool,
    has_cap: bool,
    cap_eff: int,
    beta_vertical: float,
    gamma_affinity: float,
    bayesian_snr: float,
    boost_bonus: float,
    free_reach_throttle: float,
) -> np.ndarray:
    """Compute smoothed unilateral expected payoff V[i, a] across all seekers and menu actions."""
    n_tau = tau_grid.shape[0]
    n_actions = n_tau * 2 if allow_boost else n_tau
    payoffs = np.empty((n_p, n_actions), dtype=np.float64)
    scale = 0.06
    t_pen_unboosted = free_reach_throttle * 0.55

    for i in prange(n_p):
        ci = c_eff[i]
        vi_p = proposer_vertical[i]
        b_cost_i = eff_boost_cost_vec[i]

        # Pre-rank eligible receivers by u_p[i, j] descending (keep top up to max_keep = 160 for speed)
        cand_ids = np.empty(n_r, dtype=np.int64)
        cand_up = np.empty(n_r, dtype=np.float64)
        cnt = 0
        min_tau = tau_grid[0]
        for j in range(n_r):
            if not eligible[i, j]:
                continue
            up = beta_vertical * receiver_vertical[j] + gamma_affinity * aff[i, j] + eps_p[i, j]
            if up - ci > min_tau:
                cand_ids[cnt] = j
                cand_up[cnt] = up
                cnt += 1

        if cnt == 0:
            for ti in range(n_tau):
                payoffs[i, ti] = 0.0
                if allow_boost:
                    payoffs[i, n_tau + ti] = -b_cost_i
            continue

        # Simple bottom-up sort or selection; sort full list if small enough
        _sort_desc_pairs(cand_up, cand_ids, cnt)
        cap_scan = cnt
        if has_cap and cap_scan > cap_eff:
            cap_scan = cap_eff

        # Precompute per-candidate unboosted & boosted clearing probabilities
        p_nob = np.empty(cap_scan, dtype=np.float64)
        p_bst = np.empty(cap_scan, dtype=np.float64)
        for pos in range(cap_scan):
            j = cand_ids[pos]
            ur_true = beta_vertical * vi_p + gamma_affinity * aff[i, j] + eps_r[i, j]
            vis_base = beta_vertical * vi_p + bayesian_snr * (gamma_affinity * aff[i, j] + eps_r[i, j])
            p_acc = _sigmoid((ur_true - clear_cut[j]) / scale)
            p_nob[pos] = _sigmoid((vis_base - t_pen_unboosted - vis_cut[j]) / scale) * p_acc
            p_bst[pos] = _sigmoid((vis_base + boost_bonus - vis_cut[j]) / scale) * p_acc

        # Evaluate each tau level in ascending order (descending sent count)
        for ti in range(n_tau):
            tau = tau_grid[ti]
            cut_val = tau + ci
            n_send = 0
            for pos in range(cap_scan):
                if cand_up[pos] > cut_val:
                    n_send = pos + 1
                else:
                    break
            surv_nob = 1.0
            ev_nob = 0.0
            surv_bst = 1.0
            ev_bst = 0.0
            for pos in range(n_send):
                up_j = cand_up[pos]
                pn = p_nob[pos]
                ev_nob += surv_nob * pn * up_j
                surv_nob *= (1.0 - pn)
                if allow_boost:
                    pb = p_bst[pos]
                    ev_bst += surv_bst * pb * up_j
                    surv_bst *= (1.0 - pb)
            cost_send = n_send * ci
            payoffs[i, ti] = ev_nob - cost_send
            if allow_boost:
                payoffs[i, n_tau + ti] = ev_bst - cost_send - b_cost_i

    return payoffs


def _realize_actions(policy_probs: np.ndarray, allow_boost: bool) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic golden-ratio realization of mixed policy P[i, a]."""
    n_p, _n_a = policy_probs.shape
    n_tau = TAU_GRID.shape[0]
    u = ((np.arange(n_p, dtype=np.float64) + 0.5) * PHI_GOLDEN) % 1.0
    cdf = np.cumsum(policy_probs, axis=1)
    # Guard floating sum slightly below 1.0
    cdf[:, -1] = 1.0
    a_idx = np.argmax(cdf >= u[:, None], axis=1)
    tau_idx = a_idx % n_tau
    thresh_vec = TAU_GRID[tau_idx].astype(np.float64)
    if allow_boost:
        boost_vec = (a_idx >= n_tau).astype(np.bool_)
    else:
        boost_vec = np.zeros(n_p, dtype=np.bool_)
    return thresh_vec, boost_vec


def _prepare_boost_cost_vec(bundle: MarketBundle, regime: PlatformEraRegime) -> tuple[bool, float, np.ndarray]:
    allow_boost = bool(regime.paid_boost_enabled and regime.boost_price_index > 0.0)
    if not allow_boost:
        return False, 0.0, np.zeros(bundle.inputs.n_proposers, dtype=np.float64)
    eff_price = float(
        bundle.inputs.boost_base_price * regime.boost_price_index * (1.0 - regime.implicit_subsidy_rate)
    )
    med_wtp = max(1e-6, float(np.median(bundle.inputs.proposer_wtp)))
    wtp_rel = np.clip(bundle.inputs.proposer_wtp / med_wtp, 0.4, 2.5)
    # Private effective utility cost decreases with willingness-to-pay
    return True, eff_price, (eff_price / wtp_rel).astype(np.float64)


def _eval_market(bundle: MarketBundle, regime: PlatformEraRegime, thresh_vec: np.ndarray, boost_vec: np.ndarray) -> MarketRunResult:
    inp = replace(
        bundle.inputs,
        proposer_selectivity_threshold=thresh_vec,
        proposer_boost_override=boost_vec if (regime.paid_boost_enabled and regime.boost_price_index > 0.0) else None,
    )
    return run_market_numba(inp, regime, eps_p=bundle.eps_p, eps_r=bundle.eps_r, eligible=bundle.eligible, aff=bundle.aff)


def _compute_eps_nash(payoffs: np.ndarray, probs: np.ndarray, res: MarketRunResult) -> float:
    best_v = payoffs.max(axis=1)
    cur_v = np.sum(payoffs * probs, axis=1)
    mean_gain = float(np.mean(np.maximum(0.0, best_v - cur_v)))
    denom = max(0.25, abs(float(res.total_net_welfare)) / max(1.0, float(res.n_matches)) if res.n_matches > 0 else 0.25)
    return float(mean_gain / denom * 100.0)


def _make_initial_policy(bundle: MarketBundle, regime: PlatformEraRegime) -> np.ndarray:
    allow_boost = bool(regime.paid_boost_enabled and regime.boost_price_index > 0.0)
    n_tau = TAU_GRID.shape[0]
    n_a = n_tau * 2 if allow_boost else n_tau
    probs = np.zeros((bundle.inputs.n_proposers, n_a), dtype=np.float64)
    # Start near tau=0.05 (index 2) split 50/50 boost if allowed
    if allow_boost:
        probs[:, 2] = 0.5
        probs[:, n_tau + 2] = 0.5
    else:
        probs[:, 2] = 1.0
    return probs


def _payoffs_for_state(
    bundle: MarketBundle,
    regime: PlatformEraRegime,
    snr: float,
    vis_cut: np.ndarray,
    clear_cut: np.ndarray,
    allow_boost: bool,
    eff_boost_cost_vec: np.ndarray,
) -> np.ndarray:
    cap_eff = compute_effective_cap(regime)
    c_eff = np.ascontiguousarray(bundle.inputs.proposer_action_cost * regime.action_cost_multiplier, dtype=np.float64)
    return _compute_atomistic_payoffs_kernel(
        bundle.inputs.n_proposers,
        bundle.inputs.n_receivers,
        np.ascontiguousarray(bundle.inputs.proposer_vertical, dtype=np.float64),
        np.ascontiguousarray(bundle.inputs.receiver_vertical, dtype=np.float64),
        np.ascontiguousarray(bundle.aff, dtype=np.float64),
        np.ascontiguousarray(bundle.eps_p, dtype=np.float64),
        np.ascontiguousarray(bundle.eps_r, dtype=np.float64),
        np.ascontiguousarray(bundle.eligible, dtype=np.bool_),
        c_eff,
        np.ascontiguousarray(eff_boost_cost_vec, dtype=np.float64),
        np.ascontiguousarray(vis_cut, dtype=np.float64),
        np.ascontiguousarray(clear_cut, dtype=np.float64),
        TAU_GRID,
        allow_boost,
        cap_eff is not None,
        int(cap_eff) if cap_eff is not None else 0,
        float(bundle.inputs.beta_vertical),
        float(bundle.inputs.gamma_affinity),
        float(snr),
        float(bundle.inputs.boost_bonus),
        float(regime.free_reach_throttle),
    )


def solve_damped_ibr(
    bundle: MarketBundle,
    regime: PlatformEraRegime,
    *,
    max_iter: int = 35,
    damping: float = 0.50,
    tol_pct: float = 0.95,
) -> EquilibriumSolution:
    """Solver 1: Damped Iterated Best Response."""
    allow_boost, _ep, b_cost_vec = _prepare_boost_cost_vec(bundle, regime)
    probs = _make_initial_policy(bundle, regime)
    n_p, n_a = probs.shape
    thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
    res = _eval_market(bundle, regime, thresh_vec, boost_vec)
    eps = 100.0
    conv = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        payoffs = _payoffs_for_state(
            bundle, regime, res.bayesian_snr, res.receiver_vis_cutoffs, res.receiver_clear_cutoffs, allow_boost, b_cost_vec
        )
        eps = _compute_eps_nash(payoffs, probs, res)
        if it >= 3 and eps < tol_pct:
            conv = True
            break
        br_idx = np.argmax(payoffs, axis=1)
        br_probs = np.zeros_like(probs)
        br_probs[np.arange(n_p), br_idx] = 1.0
        step = damping if it <= 15 else max(0.18, damping * 0.6)
        probs = (1.0 - step) * probs + step * br_probs
        thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
        res = _eval_market(bundle, regime, thresh_vec, boost_vec)

    return EquilibriumSolution("damped_ibr", regime.regime_id, res, iters, conv, round(eps, 5), probs, thresh_vec, boost_vec)


def solve_smoothed_fictitious_play(
    bundle: MarketBundle,
    regime: PlatformEraRegime,
    *,
    max_iter: int = 50,
    tol_pct: float = 0.95,
) -> EquilibriumSolution:
    """Solver 2: Smoothed Fictitious Play with linear-weighted cutoffs & annealed logit QRE."""
    allow_boost, _ep, b_cost_vec = _prepare_boost_cost_vec(bundle, regime)
    probs = _make_initial_policy(bundle, regime)
    thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
    res = _eval_market(bundle, regime, thresh_vec, boost_vec)
    avg_snr = float(res.bayesian_snr)
    avg_vis = res.receiver_vis_cutoffs.copy()
    avg_clr = res.receiver_clear_cutoffs.copy()
    eps = 100.0
    conv = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        w = 2.0 / float(it + 2)
        avg_snr = (1.0 - w) * avg_snr + w * float(res.bayesian_snr)
        avg_vis = (1.0 - w) * avg_vis + w * res.receiver_vis_cutoffs
        avg_clr = (1.0 - w) * avg_clr + w * res.receiver_clear_cutoffs
        payoffs = _payoffs_for_state(bundle, regime, avg_snr, avg_vis, avg_clr, allow_boost, b_cost_vec)
        eps = _compute_eps_nash(payoffs, probs, res)
        if it >= 5 and eps < tol_pct:
            conv = True
            break
        lam = 12.0 + (45.0 - 12.0) * (float(it) / float(max_iter))
        z = lam * (payoffs - payoffs.max(axis=1, keepdims=True))
        ez = np.exp(np.clip(z, -40.0, 0.0))
        qre = ez / np.maximum(1e-30, ez.sum(axis=1, keepdims=True))
        probs = (1.0 - w) * probs + w * qre
        thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
        res = _eval_market(bundle, regime, thresh_vec, boost_vec)

    return EquilibriumSolution("smoothed_fp_qre", regime.regime_id, res, iters, conv, round(eps, 5), probs, thresh_vec, boost_vec)


def solve_multiplicative_weights(
    bundle: MarketBundle,
    regime: PlatformEraRegime,
    *,
    max_iter: int = 40,
    eta: float = 4.0,
    tol_pct: float = 0.95,
) -> EquilibriumSolution:
    """Solver 3: Multiplicative-Weights / Hedge Replicator Dynamics."""
    allow_boost, _ep, b_cost_vec = _prepare_boost_cost_vec(bundle, regime)
    probs = _make_initial_policy(bundle, regime)
    n_p, n_a = probs.shape
    probs = np.full((n_p, n_a), 1.0 / float(n_a), dtype=np.float64)
    thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
    res = _eval_market(bundle, regime, thresh_vec, boost_vec)
    eps = 100.0
    conv = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        payoffs = _payoffs_for_state(
            bundle, regime, res.bayesian_snr, res.receiver_vis_cutoffs, res.receiver_clear_cutoffs, allow_boost, b_cost_vec
        )
        eps = _compute_eps_nash(payoffs, probs, res)
        if it >= 5 and eps < tol_pct:
            conv = True
            break
        centered = payoffs - payoffs.max(axis=1, keepdims=True)
        probs = probs * np.exp(np.clip(eta * centered, -30.0, 0.0))
        probs = probs / np.maximum(1e-30, probs.sum(axis=1, keepdims=True))
        thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
        res = _eval_market(bundle, regime, thresh_vec, boost_vec)

    return EquilibriumSolution("multiplicative_weights", regime.regime_id, res, iters, conv, round(eps, 5), probs, thresh_vec, boost_vec)


def audit_exact_resim_regret(
    bundle: MarketBundle,
    regime: PlatformEraRegime,
    sol: EquilibriumSolution,
    *,
    n_sample: int = 30,
    seed: int = 123,
) -> float:
    """Audit unilateral deviation regret by exact full-market re-simulation on stratified sample."""
    allow_boost, eff_price, b_cost_vec = _prepare_boost_cost_vec(bundle, regime)
    rng = np.random.default_rng(seed)
    idx_sample = rng.choice(bundle.inputs.n_proposers, size=min(n_sample, bundle.inputs.n_proposers), replace=False)
    base_u = sol.result.agent_net_utility
    regrets = []
    # Check 3 representative tau deviations (+/- boost)
    cand_taus = (TAU_GRID[0], TAU_GRID[3], TAU_GRID[6])
    for i in idx_sample:
        cur_u = float(base_u[i])
        best_u = cur_u
        for tau in cand_taus:
            for b_flag in ((False, True) if allow_boost else (False,)):
                t_try = sol.thresh_vec.copy()
                b_try = sol.boost_vec.copy()
                t_try[i] = tau
                b_try[i] = b_flag
                r_try = _eval_market(bundle, regime, t_try, b_try)
                u_try = float(r_try.agent_net_utility[i])
                if b_flag and eff_price > 0.0:
                    # Compare using same private WTP scaling as solver menu
                    u_try = u_try + eff_price - float(b_cost_vec[i])
                if u_try > best_u:
                    best_u = u_try
        regrets.append(max(0.0, best_u - cur_u))
    return float(np.mean(regrets)) if regrets else 0.0
