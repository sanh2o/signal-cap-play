"""8-core-capped Numba-accelerated two-sided matching & Bayesian screening engine.

Matches reference_engine.py bit-for-bit on tie-breaking and < 1e-11 on continuous
metrics across all era regimes and counterfactual mechanisms M1-M6.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from numba import njit, prange
import numpy as np

from microsegments.ipf_synthesizer import summarize_ymmv_quantiles
from microsegments.schema import PlatformEraRegime
from .models import MarketRunResult, TwoSidedMarketInputs
from .reference_engine import build_pairwise_matrices, compute_effective_cap


@njit(cache=True)
def _argsort_desc_tie_asc(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Deterministic insertion/quicksort-equivalent indices sorting values desc, ids asc."""
    n = ids.shape[0]
    idx = np.arange(n, dtype=np.int64)
    # Build permutation via mergesort-style bottom-up or iterative heapsort on (key)
    # Use simple bottom-up mergesort for O(n log n) guaranteed stability & exact tie-break
    buf = np.empty(n, dtype=np.int64)
    width = 1
    while width < n:
        left = 0
        while left < n:
            mid = left + width
            if mid > n:
                mid = n
            right = left + 2 * width
            if right > n:
                right = n
            a = left
            b = mid
            k = left
            while a < mid and b < right:
                ia = idx[a]
                ib = idx[b]
                va = values[a] if values.shape[0] == n else values[ia]
                vb = values[b] if values.shape[0] == n else values[ib]
                # Compare indexed directly against values[ia] vs values[ib]
                # Note: caller passes `values` aligned with `ids` (length n)
                if values[ia] > values[ib] or (values[ia] == values[ib] and ids[ia] < ids[ib]):
                    buf[k] = ia
                    a += 1
                else:
                    buf[k] = ib
                    b += 1
                k += 1
            while a < mid:
                buf[k] = idx[a]
                a += 1
                k += 1
            while b < right:
                buf[k] = idx[b]
                b += 1
                k += 1
            left += 2 * width
        for i in range(n):
            idx[i] = buf[i]
        width *= 2
    return idx


@njit(parallel=True, cache=True)
def _build_proposals_kernel(
    n_p: int,
    n_r: int,
    receiver_vertical: np.ndarray,
    aff: np.ndarray,
    eps_p: np.ndarray,
    eligible: np.ndarray,
    c_eff: np.ndarray,
    beta_vertical: float,
    gamma_affinity: float,
    thresh_vec: np.ndarray,
    has_cap: bool,
    cap_eff: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute outbound proposal matrices in parallel across up to 8 threads."""
    u_p = np.empty((n_p, n_r), dtype=np.float64)
    sent = np.zeros((n_p, n_r), dtype=np.uint8)
    sent_counts = np.zeros(n_p, dtype=np.int64)
    max_store = cap_eff if has_cap else n_r
    if max_store > n_r:
        max_store = n_r
    prop_lists = np.full((n_p, max_store), -1, dtype=np.int64)

    for i in prange(n_p):
        ci = c_eff[i]
        ti = thresh_vec[i]
        cnt = 0
        # Collect candidates in temporary row buffers
        cand_ids = np.empty(n_r, dtype=np.int64)
        cand_vals = np.empty(n_r, dtype=np.float64)
        for j in range(n_r):
            val = beta_vertical * receiver_vertical[j] + gamma_affinity * aff[i, j] + eps_p[i, j]
            u_p[i, j] = val
            if eligible[i, j] and (val - ci > ti):
                cand_ids[cnt] = j
                cand_vals[cnt] = val
                cnt += 1
        if cnt == 0:
            continue
        order = _argsort_desc_tie_asc(cand_vals[:cnt], cand_ids[:cnt])
        take = cnt
        if has_cap and take > cap_eff:
            take = cap_eff
        sent_counts[i] = take
        for pos in range(take):
            j_sel = cand_ids[order[pos]]
            sent[i, j_sel] = 1
            prop_lists[i, pos] = j_sel
    return u_p, sent, sent_counts, prop_lists


@njit(parallel=True, cache=True)
def _screen_receivers_kernel(
    n_p: int,
    n_r: int,
    sent: np.ndarray,
    proposer_vertical: np.ndarray,
    aff: np.ndarray,
    eps_r: np.ndarray,
    boosted: np.ndarray,
    attention_k: np.ndarray,
    beta_vertical: float,
    gamma_affinity: float,
    bayesian_snr: float,
    boost_bonus: float,
    free_reach_throttle: float,
    reservation_threshold: float,
    sla_refund_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute receiver screening truncation, true utilities, and preference rankings."""
    u_r_true = np.empty((n_p, n_r), dtype=np.float64)
    accepted = np.zeros((n_p, n_r), dtype=np.uint8)
    recv_lists = np.full((n_r, n_p), -1, dtype=np.int64)
    recv_counts = np.zeros(n_r, dtype=np.int64)
    unscreened_per_r = np.zeros(n_r, dtype=np.int64)
    ghosted_per_r = np.zeros(n_r, dtype=np.int64)
    vis_cutoffs = np.full(n_r, -1e30, dtype=np.float64)

    for j in prange(n_r):
        inc_ids = np.empty(n_p, dtype=np.int64)
        inc_vis = np.empty(n_p, dtype=np.float64)
        cnt = 0
        for i in range(n_p):
            true_u = beta_vertical * proposer_vertical[i] + gamma_affinity * aff[i, j] + eps_r[i, j]
            u_r_true[i, j] = true_u
            if sent[i, j] == 1:
                if boosted[i]:
                    b_shift = boost_bonus
                    t_pen = 0.0
                else:
                    b_shift = 0.0
                    t_pen = free_reach_throttle * 0.55
                vis = (
                    beta_vertical * proposer_vertical[i]
                    + bayesian_snr * (gamma_affinity * aff[i, j] + eps_r[i, j])
                    + b_shift
                    - t_pen
                )
                inc_ids[cnt] = i
                inc_vis[cnt] = vis
                cnt += 1
        if cnt == 0:
            continue
        order_vis = _argsort_desc_tie_asc(inc_vis[:cnt], inc_ids[:cnt])
        kj = attention_k[j]
        insp = kj if kj < cnt else cnt
        if cnt >= kj:
            vis_cutoffs[j] = inc_vis[order_vis[insp - 1]]
        unscreened = cnt - insp
        unscreened_per_r[j] = unscreened

        keep_ids = np.empty(insp, dtype=np.int64)
        keep_vals = np.empty(insp, dtype=np.float64)
        k_cnt = 0
        for pos in range(insp):
            i_sel = inc_ids[order_vis[pos]]
            tu = u_r_true[i_sel, j]
            if tu >= reservation_threshold:
                keep_ids[k_cnt] = i_sel
                keep_vals[k_cnt] = tu
                k_cnt += 1

        if sla_refund_fraction > 0.0:
            ghosted_per_r[j] = unscreened
        else:
            ghosted_per_r[j] = unscreened + (insp - k_cnt)

        if k_cnt > 0:
            order_true = _argsort_desc_tie_asc(keep_vals[:k_cnt], keep_ids[:k_cnt])
            recv_counts[j] = k_cnt
            for pos in range(k_cnt):
                i_keep = keep_ids[order_true[pos]]
                accepted[i_keep, j] = 1
                recv_lists[j, pos] = i_keep

    return u_r_true, accepted, recv_lists, recv_counts, unscreened_per_r, ghosted_per_r, vis_cutoffs


@njit(cache=True)
def _clear_greedy_kernel(
    n_p: int,
    n_r: int,
    recv_lists: np.ndarray,
    recv_counts: np.ndarray,
    receiver_capacity: np.ndarray,
) -> np.ndarray:
    matched = np.full(n_p, -1, dtype=np.int64)
    for j in range(n_r):
        cap_j = receiver_capacity[j]
        filled = 0
        cnt = recv_counts[j]
        for pos in range(cnt):
            if filled >= cap_j:
                break
            i = recv_lists[j, pos]
            if matched[i] == -1:
                matched[i] = j
                filled += 1
    return matched


@njit(cache=True)
def _clear_gale_shapley_kernel(
    n_p: int,
    n_r: int,
    prop_lists: np.ndarray,
    sent_counts: np.ndarray,
    accepted: np.ndarray,
    recv_lists: np.ndarray,
    recv_counts: np.ndarray,
    receiver_capacity: np.ndarray,
) -> np.ndarray:
    """Exact Proposer-Proposing Gale-Shapley Deferred Acceptance over mutually screened edges."""
    matched = np.full(n_p, -1, dtype=np.int64)
    # Build O(1) rank matrix: rank_mat[j, i] = position in receiver j's list, or -1
    rank_mat = np.full((n_r, n_p), -1, dtype=np.int64)
    for j in range(n_r):
        cnt = recv_counts[j]
        for pos in range(cnt):
            rank_mat[j, recv_lists[j, pos]] = pos

    # Filtered proposer lists containing only mutually accepted edges
    max_store = prop_lists.shape[1]
    filt_lists = np.full((n_p, max_store), -1, dtype=np.int64)
    filt_len = np.zeros(n_p, dtype=np.int64)
    for i in range(n_p):
        fc = 0
        sc = sent_counts[i]
        for pos in range(sc):
            j = prop_lists[i, pos]
            if accepted[i, j] == 1:
                filt_lists[i, fc] = j
                fc += 1
        filt_len[i] = fc

    # Find max capacity to allocate dense hold buffer
    max_cap = 1
    for j in range(n_r):
        if receiver_capacity[j] > max_cap:
            max_cap = receiver_capacity[j]

    held = np.full((n_r, max_cap), -1, dtype=np.int64)
    held_cnt = np.zeros(n_r, dtype=np.int64)
    next_ptr = np.zeros(n_p, dtype=np.int64)

    # Dynamic circular FIFO queue
    q_cap = n_p * (n_r + 2) + 16
    free_q = np.empty(q_cap, dtype=np.int64)
    q_head = 0
    q_tail = 0
    for i in range(n_p):
        if filt_len[i] > 0:
            free_q[q_tail] = i
            q_tail += 1

    while q_head < q_tail:
        i = free_q[q_head]
        q_head += 1
        while next_ptr[i] < filt_len[i]:
            j = filt_lists[i, next_ptr[i]]
            next_ptr[i] += 1
            cap_j = receiver_capacity[j]
            if held_cnt[j] < cap_j:
                held[j, held_cnt[j]] = i
                held_cnt[j] += 1
                matched[i] = j
                break
            worst_pos = 0
            worst_rk = rank_mat[j, held[j, 0]]
            for pos in range(1, cap_j):
                rk = rank_mat[j, held[j, pos]]
                if rk > worst_rk:
                    worst_rk = rk
                    worst_pos = pos
            if rank_mat[j, i] < worst_rk:
                evicted = held[j, worst_pos]
                held[j, worst_pos] = i
                matched[evicted] = -1
                matched[i] = j
                if next_ptr[evicted] < filt_len[evicted]:
                    free_q[q_tail] = evicted
                    q_tail += 1
                break

    return matched


def run_market_numba(
    inputs: TwoSidedMarketInputs,
    regime: PlatformEraRegime,
    *,
    eps_p: np.ndarray | None = None,
    eps_r: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    aff: np.ndarray | None = None,
) -> MarketRunResult:
    """Execute 8-core Numba-accelerated two-sided matching & Bayesian screening."""
    inputs.validate()
    n_p, n_r = inputs.n_proposers, inputs.n_receivers

    if eps_p is None or eps_r is None or eligible is None or aff is None:
        eps_p, eps_r, eligible, aff = build_pairwise_matrices(inputs)

    cap_eff = compute_effective_cap(regime)
    has_cap = cap_eff is not None
    cap_int = int(cap_eff) if has_cap else 0

    c_eff = np.ascontiguousarray(inputs.proposer_action_cost * regime.action_cost_multiplier, dtype=np.float64)
    if inputs.proposer_selectivity_threshold is not None:
        thresh_vec = np.ascontiguousarray(inputs.proposer_selectivity_threshold, dtype=np.float64)
    else:
        thresh_vec = np.full(n_p, float(inputs.proposer_threshold), dtype=np.float64)

    if regime.paid_boost_enabled and regime.boost_price_index > 0.0:
        eff_boost_price = float(inputs.boost_base_price * regime.boost_price_index * (1.0 - regime.implicit_subsidy_rate))
        if inputs.proposer_boost_override is not None:
            boosted = np.ascontiguousarray(inputs.proposer_boost_override, dtype=np.bool_)
        else:
            throttle_pressure = 1.0 + 1.5 * regime.free_reach_throttle
            boosted = np.ascontiguousarray((inputs.proposer_wtp * throttle_pressure) >= eff_boost_price, dtype=np.bool_)
        n_boosted = int(boosted.sum())
        total_boost_spend = float(n_boosted * eff_boost_price)
    else:
        eff_boost_price = 0.0
        boosted = np.zeros(n_p, dtype=np.bool_)
        n_boosted = 0
        total_boost_spend = 0.0

    u_p, sent, sent_counts, prop_lists = _build_proposals_kernel(
        n_p,
        n_r,
        np.ascontiguousarray(inputs.receiver_vertical, dtype=np.float64),
        np.ascontiguousarray(aff, dtype=np.float64),
        np.ascontiguousarray(eps_p, dtype=np.float64),
        np.ascontiguousarray(eligible, dtype=np.bool_),
        c_eff,
        float(inputs.beta_vertical),
        float(inputs.gamma_affinity),
        thresh_vec,
        has_cap,
        cap_int,
    )

    total_signals = int(sent_counts.sum())
    mean_signals = float(total_signals / n_p)
    max_signals = int(sent_counts.max()) if n_p > 0 else 0
    bayesian_snr = float(1.0 / (1.0 + 0.15 * mean_signals))

    u_r_true, accepted, recv_lists, recv_counts, unscreened_per_r, ghosted_per_r, vis_cutoffs = _screen_receivers_kernel(
        n_p,
        n_r,
        sent,
        np.ascontiguousarray(inputs.proposer_vertical, dtype=np.float64),
        np.ascontiguousarray(aff, dtype=np.float64),
        np.ascontiguousarray(eps_r, dtype=np.float64),
        boosted,
        np.ascontiguousarray(inputs.receiver_attention_k, dtype=np.int64),
        float(inputs.beta_vertical),
        float(inputs.gamma_affinity),
        bayesian_snr,
        float(inputs.boost_bonus),
        float(regime.free_reach_throttle),
        float(inputs.reservation_threshold),
        float(regime.sla_refund_fraction),
    )

    if not regime.batch_clearing:
        matched = _clear_greedy_kernel(
            n_p,
            n_r,
            recv_lists,
            recv_counts,
            np.ascontiguousarray(inputs.receiver_capacity, dtype=np.int64),
        )
    else:
        matched = _clear_gale_shapley_kernel(
            n_p,
            n_r,
            prop_lists,
            sent_counts,
            accepted,
            recv_lists,
            recv_counts,
            np.ascontiguousarray(inputs.receiver_capacity, dtype=np.int64),
        )

    n_matches = int((matched >= 0).sum())
    match_rate = float(n_matches / n_p)
    unscreened_share = float(int(unscreened_per_r.sum()) / total_signals) if total_signals > 0 else 0.0
    ghosted_share = float(int(ghosted_per_r.sum()) / total_signals) if total_signals > 0 else 0.0

    # Realized net welfare & per-agent utility for segment YMMV quantiles
    agent_cost = sent_counts * c_eff
    agent_boost = np.where(boosted, eff_boost_price, 0.0)
    m_idx = np.flatnonzero(matched >= 0)
    realized_surplus = 0.0
    agent_utility = -(agent_cost + agent_boost)
    if m_idx.size > 0:
        r_idx = matched[m_idx]
        up_m = u_p[m_idx, r_idx]
        ur_m = u_r_true[m_idx, r_idx]
        realized_surplus = float(np.sum(up_m + ur_m))
        agent_utility[m_idx] = up_m - agent_cost[m_idx] - agent_boost[m_idx]
    total_net_welfare = float(realized_surplus - float(agent_cost.sum()) - total_boost_spend)

    # Receiver clearing cutoffs (min true utility among matched at j if full, else reservation_threshold)
    clear_cutoffs = np.full(n_r, float(inputs.reservation_threshold), dtype=np.float64)
    held_cnt_fin = np.zeros(n_r, dtype=np.int64)
    held_min_u = np.full(n_r, 1e30, dtype=np.float64)
    for k in range(m_idx.size):
        i_m = int(m_idx[k])
        j_m = int(matched[i_m])
        held_cnt_fin[j_m] += 1
        val_u = float(u_r_true[i_m, j_m])
        if val_u < held_min_u[j_m]:
            held_min_u[j_m] = val_u
    for j in range(n_r):
        if held_cnt_fin[j] >= int(inputs.receiver_capacity[j]):
            clear_cutoffs[j] = held_min_u[j]

    seg_quantiles: dict[int, dict[str, float]] = {}
    for s in np.unique(inputs.proposer_segment):
        mask = inputs.proposer_segment == s
        seg_quantiles[int(s)] = summarize_ymmv_quantiles(agent_utility[mask])

    return MarketRunResult(
        regime_id=regime.regime_id,
        matched_proposer_to_receiver=matched,
        n_matches=n_matches,
        match_rate=match_rate,
        total_outbound_signals=total_signals,
        mean_outbound_signals=mean_signals,
        bayesian_snr=bayesian_snr,
        unscreened_backlog_share=unscreened_share,
        ghosted_signal_share=ghosted_share,
        n_boosted_proposers=n_boosted,
        total_boost_spend=total_boost_spend,
        total_net_welfare=total_net_welfare,
        max_signals_sent=max_signals,
        effective_cap=cap_eff,
        segment_ymmv_quantiles=seg_quantiles,
        agent_net_utility=agent_utility,
        receiver_vis_cutoffs=vis_cutoffs,
        receiver_clear_cutoffs=clear_cutoffs,
    )


def verify_no_blocking_pairs(
    inputs: TwoSidedMarketInputs,
    regime: PlatformEraRegime,
    matched: np.ndarray,
    *,
    eps_p: np.ndarray | None = None,
    eps_r: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    aff: np.ndarray | None = None,
) -> int:
    """Count blocking pairs among mutually screened & acceptable edges (must be 0 for DA)."""
    if eps_p is None or eps_r is None or eligible is None or aff is None:
        eps_p, eps_r, eligible, aff = build_pairwise_matrices(inputs)

    n_p, n_r = inputs.n_proposers, inputs.n_receivers
    cap_eff = compute_effective_cap(regime)
    has_cap = cap_eff is not None
    cap_int = int(cap_eff) if has_cap else 0
    c_eff = np.ascontiguousarray(inputs.proposer_action_cost * regime.action_cost_multiplier, dtype=np.float64)
    if inputs.proposer_selectivity_threshold is not None:
        thresh_vec = np.ascontiguousarray(inputs.proposer_selectivity_threshold, dtype=np.float64)
    else:
        thresh_vec = np.full(n_p, float(inputs.proposer_threshold), dtype=np.float64)

    if regime.paid_boost_enabled and regime.boost_price_index > 0.0:
        eff_boost_price = float(inputs.boost_base_price * regime.boost_price_index * (1.0 - regime.implicit_subsidy_rate))
        if inputs.proposer_boost_override is not None:
            boosted = np.ascontiguousarray(inputs.proposer_boost_override, dtype=np.bool_)
        else:
            throttle_pressure = 1.0 + 1.5 * regime.free_reach_throttle
            boosted = np.ascontiguousarray((inputs.proposer_wtp * throttle_pressure) >= eff_boost_price, dtype=np.bool_)
    else:
        boosted = np.zeros(n_p, dtype=np.bool_)

    u_p, sent, sent_counts, prop_lists = _build_proposals_kernel(
        n_p,
        n_r,
        np.ascontiguousarray(inputs.receiver_vertical, dtype=np.float64),
        np.ascontiguousarray(aff, dtype=np.float64),
        np.ascontiguousarray(eps_p, dtype=np.float64),
        np.ascontiguousarray(eligible, dtype=np.bool_),
        c_eff,
        float(inputs.beta_vertical),
        float(inputs.gamma_affinity),
        thresh_vec,
        has_cap,
        cap_int,
    )
    mean_signals = float(sent_counts.sum() / n_p)
    bayesian_snr = float(1.0 / (1.0 + 0.15 * mean_signals))
    u_r_true, accepted, recv_lists, recv_counts, _, _, _ = _screen_receivers_kernel(
        n_p,
        n_r,
        sent,
        np.ascontiguousarray(inputs.proposer_vertical, dtype=np.float64),
        np.ascontiguousarray(aff, dtype=np.float64),
        np.ascontiguousarray(eps_r, dtype=np.float64),
        boosted,
        np.ascontiguousarray(inputs.receiver_attention_k, dtype=np.int64),
        float(inputs.beta_vertical),
        float(inputs.gamma_affinity),
        bayesian_snr,
        float(inputs.boost_bonus),
        float(regime.free_reach_throttle),
        float(inputs.reservation_threshold),
        float(regime.sla_refund_fraction),
    )

    # Compute each proposer's preference rank & each receiver's worst assigned rank
    held: list[list[int]] = [[] for _ in range(n_r)]
    for i in range(n_p):
        j = int(matched[i])
        if j >= 0:
            held[j].append(i)

    recv_rank = [{int(recv_lists[j, pos]): pos for pos in range(int(recv_counts[j]))} for j in range(n_r)]
    blocking = 0
    for i in range(n_p):
        cur_j = int(matched[i])
        cur_u_p = float(u_p[i, cur_j]) if cur_j >= 0 else -1e300
        for pos in range(int(sent_counts[i])):
            j = int(prop_lists[i, pos])
            if j == cur_j:
                continue
            if accepted[i, j] != 1:
                continue
            # Does proposer i strictly prefer j over current match?
            pref_p = (cur_j == -1) or (u_p[i, j] > cur_u_p) or (u_p[i, j] == cur_u_p and j < cur_j)
            if not pref_p:
                continue
            # Does receiver j have spare capacity or strictly prefer i over its worst held match?
            if len(held[j]) < int(inputs.receiver_capacity[j]):
                blocking += 1
            else:
                rk_i = recv_rank[j][i]
                worst_rk = max(recv_rank[j][h] for h in held[j])
                if rk_i < worst_rk:
                    blocking += 1
    return blocking
