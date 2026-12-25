"""Exact pure-NumPy reference oracle for two-sided matching & Bayesian screening.

Guarantees identical float64 arithmetic and deterministic tie-breaking by agent ID so
numba_engine.py can be verified to < 1e-11 parity (and 100% identical assignments).

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

import numpy as np

from microsegments.ipf_synthesizer import summarize_ymmv_quantiles
from microsegments.schema import PlatformEraRegime
from .models import MarketRunResult, TwoSidedMarketInputs


def compute_effective_cap(regime: PlatformEraRegime) -> int | None:
    if regime.signal_cap_k is None:
        return None
    denom = max(0.15, 1.0 - 0.5 * regime.sla_refund_fraction)
    return max(1, int(round(regime.signal_cap_k / denom)))


def build_pairwise_matrices(inputs: TwoSidedMarketInputs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic (eps_p, eps_r, eligible, affinity) matrices of shape (N_p, N_r)."""
    rng = np.random.default_rng(inputs.seed)
    n_p, n_r = inputs.n_proposers, inputs.n_receivers
    eps_p = rng.normal(0.0, inputs.sigma_ymmv, size=(n_p, n_r))
    eps_r = rng.normal(0.0, inputs.sigma_ymmv, size=(n_p, n_r))

    # Structural compatibility gate (e.g., visa sponsorship required vs. supported)
    eligible = ~((inputs.proposer_sponsorship_need[:, None] == 1) & (inputs.receiver_sponsorship_ok[None, :] == 0))

    if inputs.segment_affinity_matrix is not None:
        aff = inputs.segment_affinity_matrix[inputs.proposer_segment[:, None], inputs.receiver_segment[None, :]]
    else:
        aff = np.zeros((n_p, n_r), dtype=np.float64)

    return eps_p, eps_r, eligible, aff


def run_market_reference(
    inputs: TwoSidedMarketInputs,
    regime: PlatformEraRegime,
    *,
    eps_p: np.ndarray | None = None,
    eps_r: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    aff: np.ndarray | None = None,
) -> MarketRunResult:
    """Execute exact pure-NumPy two-sided matching & Bayesian finite-attention screening."""
    inputs.validate()
    n_p, n_r = inputs.n_proposers, inputs.n_receivers

    if eps_p is None or eps_r is None or eligible is None or aff is None:
        eps_p, eps_r, eligible, aff = build_pairwise_matrices(inputs)

    cap_eff = compute_effective_cap(regime)

    # 1. Proposer outbound value & action cost decision
    c_eff = inputs.proposer_action_cost * regime.action_cost_multiplier
    # Expected proposer value of matching with receiver j (including horizontal taste eps_p)
    u_p = inputs.beta_vertical * inputs.receiver_vertical[None, :] + inputs.gamma_affinity * aff + eps_p
    net_val_p = u_p - c_eff[:, None]

    # Boost purchase decision (rational upgrade when WTP covers boost price under throttling, or override)
    if regime.paid_boost_enabled and regime.boost_price_index > 0.0:
        eff_boost_price = inputs.boost_base_price * regime.boost_price_index * (1.0 - regime.implicit_subsidy_rate)
        if inputs.proposer_boost_override is not None:
            boosted = np.asarray(inputs.proposer_boost_override, dtype=bool)
        else:
            throttle_pressure = 1.0 + 1.5 * regime.free_reach_throttle
            boosted = (inputs.proposer_wtp * throttle_pressure) >= eff_boost_price
        n_boosted = int(boosted.sum())
        total_boost_spend = float(n_boosted * eff_boost_price)
    else:
        eff_boost_price = 0.0
        boosted = np.zeros(n_p, dtype=bool)
        n_boosted = 0
        total_boost_spend = 0.0

    # Per-proposer selectivity threshold (default broadcasts scalar proposer_threshold)
    if inputs.proposer_selectivity_threshold is not None:
        thresh_vec = np.asarray(inputs.proposer_selectivity_threshold, dtype=np.float64)
    else:
        thresh_vec = np.full(n_p, float(inputs.proposer_threshold), dtype=np.float64)

    # Proposal matrix: proposer sends to eligible receivers with net_val_p > thresh[i], up to cap_eff
    sent = np.zeros((n_p, n_r), dtype=bool)
    prop_order: list[list[int]] = []
    for i in range(n_p):
        cand = np.flatnonzero(eligible[i] & (net_val_p[i] > thresh_vec[i]))
        if cand.size == 0:
            prop_order.append([])
            continue
        # Deterministic sort: descending u_p[i, j], tie-break ascending j
        scores = u_p[i, cand]
        order = np.lexsort((cand, -scores))
        chosen = cand[order]
        if cap_eff is not None and chosen.size > cap_eff:
            chosen = chosen[:cap_eff]
        sent[i, chosen] = True
        prop_order.append(chosen.tolist())

    total_signals = int(sent.sum())
    mean_signals = float(total_signals / n_p)
    max_signals = max((len(x) for x in prop_order), default=0)

    # 2. Bayesian Signal-to-Noise decay under congestion
    bayesian_snr = float(1.0 / (1.0 + 0.15 * mean_signals))

    # Receiver true utility (depends on vertical + affinity + idiosyncratic eps_r)
    u_r_true = inputs.beta_vertical * inputs.proposer_vertical[:, None] + inputs.gamma_affinity * aff + eps_r

    # Receiver visibility ranking score (paid boost offsets organic free-reach throttling)
    throttle_penalty = np.where(boosted, 0.0, regime.free_reach_throttle * 0.55)
    boost_shift = np.where(boosted, inputs.boost_bonus, 0.0)
    vis_score = (
        inputs.beta_vertical * inputs.proposer_vertical[:, None]
        + bayesian_snr * (inputs.gamma_affinity * aff + eps_r)
        + boost_shift[:, None]
        - throttle_penalty[:, None]
    )

    # 3. Finite-attention top-K screening truncation per receiver
    screened = np.zeros((n_p, n_r), dtype=bool)
    accepted = np.zeros((n_p, n_r), dtype=bool)
    unscreened_count = 0
    ghosted_count = 0
    recv_pref_lists: list[list[int]] = []
    receiver_vis_cutoffs = np.full(n_r, -1e30, dtype=np.float64)

    for j in range(n_r):
        incoming = np.flatnonzero(sent[:, j])
        if incoming.size == 0:
            recv_pref_lists.append([])
            continue
        k_j = int(inputs.receiver_attention_k[j])
        order_vis = np.lexsort((incoming, -vis_score[incoming, j]))
        inspected = incoming[order_vis[:k_j]]
        if incoming.size >= k_j:
            receiver_vis_cutoffs[j] = float(vis_score[inspected[-1], j])
        unscreened_count += max(0, int(incoming.size - inspected.size))
        screened[inspected, j] = True

        # Receiver evaluates true utility on inspected proposals against reservation threshold
        keep = inspected[u_r_true[inspected, j] >= inputs.reservation_threshold]
        # Ghosted: inspected and rejected or unscreened without SLA reply
        ghost_rate = max(0.0, 1.0 - regime.sla_refund_fraction)
        unscreened_ghost = max(0, int(incoming.size - inspected.size))
        if regime.sla_refund_fraction > 0.0:
            ghosted_count += int(unscreened_ghost)
        else:
            ghosted_count += int(unscreened_ghost + (inspected.size - keep.size))
        _ = ghost_rate

        if keep.size > 0:
            accepted[keep, j] = True
            # Rank accepted candidates by true receiver utility (desc), tie-break ascending proposer_id
            order_true = np.lexsort((keep, -u_r_true[keep, j]))
            recv_pref_lists.append(keep[order_true].tolist())
        else:
            recv_pref_lists.append([])

    # 4. Clearing: Greedy receiver-priority vs. Proposer-Proposing Gale-Shapley DA
    matched = np.full(n_p, -1, dtype=np.int64)
    if not regime.batch_clearing:
        # Sequential / greedy clearing in receiver rank order across ascending j
        # (reflects non-coordinated FIFO / platform rolling offers)
        for j in range(n_r):
            cap_j = int(inputs.receiver_capacity[j])
            filled = 0
            for i in recv_pref_lists[j]:
                if filled >= cap_j:
                    break
                if matched[i] == -1:
                    matched[i] = j
                    filled += 1
    else:
        # Exact Proposer-Proposing Gale-Shapley Deferred Acceptance over mutually screened edges
        # Precompute rank lookup for O(1) comparisons per receiver
        recv_rank: list[dict[int, int]] = [{i: rk for rk, i in enumerate(pl)} for pl in recv_pref_lists]
        # Filter each proposer's preference list to mutually accepted edges, preserving proposer order
        filt_prop_order: list[list[int]] = [
            [j for j in prop_order[i] if accepted[i, j]] for i in range(n_p)
        ]
        next_ptr = [0] * n_p
        held: list[list[int]] = [[] for _ in range(n_r)]
        free_stack = [i for i in range(n_p) if filt_prop_order[i]]
        # Process free proposers deterministically
        idx_free = 0
        free_queue = list(free_stack)
        while idx_free < len(free_queue):
            i = free_queue[idx_free]
            idx_free += 1
            while next_ptr[i] < len(filt_prop_order[i]):
                j = filt_prop_order[i][next_ptr[i]]
                next_ptr[i] += 1
                cap_j = int(inputs.receiver_capacity[j])
                rk_map = recv_rank[j]
                if len(held[j]) < cap_j:
                    held[j].append(i)
                    matched[i] = j
                    break
                # Find worst currently held proposer at receiver j
                worst_pos = 0
                worst_rk = rk_map[held[j][0]]
                for pos in range(1, len(held[j])):
                    rk = rk_map[held[j][pos]]
                    if rk > worst_rk:
                        worst_rk = rk
                        worst_pos = pos
                if rk_map[i] < worst_rk:
                    evicted = held[j][worst_pos]
                    held[j][worst_pos] = i
                    matched[evicted] = -1
                    matched[i] = j
                    if next_ptr[evicted] < len(filt_prop_order[evicted]):
                        free_queue.append(evicted)
                    break

    matched_mask = matched >= 0
    n_matches = int(matched_mask.sum())
    match_rate = float(n_matches / n_p)
    unscreened_share = float(unscreened_count / total_signals) if total_signals > 0 else 0.0
    ghosted_share = float(ghosted_count / total_signals) if total_signals > 0 else 0.0

    # Net welfare: sum of realized match surplus minus effective action cost minus boost spend
    realized_surplus = 0.0
    agent_utility = np.zeros(n_p, dtype=np.float64)
    for i in range(n_p):
        cost_i = len(prop_order[i]) * c_eff[i]
        boost_i = eff_boost_price if boosted[i] else 0.0
        j = int(matched[i])
        if j >= 0:
            surplus_ij = float(u_p[i, j] + u_r_true[i, j])
            realized_surplus += surplus_ij
            agent_utility[i] = float(u_p[i, j]) - cost_i - boost_i
        else:
            agent_utility[i] = -cost_i - boost_i
    total_net_welfare = float(realized_surplus - np.sum([len(prop_order[i]) * c_eff[i] for i in range(n_p)]) - total_boost_spend)

    # Compute receiver clearing cutoffs (min true utility among matched at j if full, else reservation_threshold)
    receiver_clear_cutoffs = np.full(n_r, float(inputs.reservation_threshold), dtype=np.float64)
    held_final: list[list[int]] = [[] for _ in range(n_r)]
    for i in range(n_p):
        j = int(matched[i])
        if j >= 0:
            held_final[j].append(i)
    for j in range(n_r):
        if len(held_final[j]) >= int(inputs.receiver_capacity[j]):
            receiver_clear_cutoffs[j] = float(min(u_r_true[i, j] for i in held_final[j]))

    # Compute per-segment YMMV dispersion quantiles on realized proposer net utility
    seg_quantiles: dict[int, dict[str, float]] = {}
    unique_segs = np.unique(inputs.proposer_segment)
    for s in unique_segs:
        m = inputs.proposer_segment == s
        seg_quantiles[int(s)] = summarize_ymmv_quantiles(agent_utility[m])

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
        receiver_vis_cutoffs=receiver_vis_cutoffs,
        receiver_clear_cutoffs=receiver_clear_cutoffs,
    )
