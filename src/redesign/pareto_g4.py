#!/usr/bin/env python3
"""Gate G4 EXPLORATORY (Post-PREREG_V1) k-cap Pareto Frontier & Shrouded-Odds Sensitivity.

Does NOT modify PREREG_V1.md or overwrite Gate G3 falsified verdicts (H1=FALSIFIED,
H2=FALSIFIED, H3=FALSIFIED, Sobol=0/64). Instead maps:
  - Sweep A: 48 non-purchasable k-token mechanisms per track (96 equilibria) across
    k in {2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 35, None} x SLA refund {0.0, 0.75} x
    clearing {continuous_greedy, batch_gs}, plus 3-solver cross-checks on top k* designs.
  - Sweep B: Shrouded-odds opacity & perceived-boost-efficacy diagnostic (m in [1.0..3.0]
    plus pooled-odds opacity) explaining why H2b failed under full-information rational
    expectations and testing when squeezed segments overspend ex-ante.
  - Rich per-stratum YMMV quantile export (P10/P25/P50/P75/P90/IQR) for the observatory.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MAIN_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compute_runner  # noqa: E402
from microsegments.ipf_synthesizer import summarize_ymmv_quantiles  # noqa: E402
from microsegments.schema import (  # noqa: E402
    COUNTERFACTUAL_MECHANISMS,
    PlatformEraRegime,
    REGIME_ERA_2014_2019,
)
from publish_guard import DISCLAIMER  # noqa: E402
from selfplay.evaluate_g3 import ERA2_NOBOOST_UNTHROTTLED, SOLVERS, _sol_summary  # noqa: E402
from selfplay.market_builder import (  # noqa: E402
    anchor_era1_action_cost,
    build_hiring_market,
    build_partner_market,
)
from selfplay.solvers import (  # noqa: E402
    TAU_GRID,
    _compute_atomistic_payoffs_kernel,
    _compute_eps_nash,
    _eval_market,
    _make_initial_policy,
    _prepare_boost_cost_vec,
    _realize_actions,
    solve_damped_ibr,
)
from matching_engine.reference_engine import compute_effective_cap  # noqa: E402

ANALYSIS_TIER = "EXPLORATORY_POST_PREREG_V1"
SCDATA_DIR = Path(os.environ.get("SCDATA_DIR", str(Path.home() / "scdata")))
DERIVED_DIR = SCDATA_DIR / "derived"
PREREG_PATH = MAIN_DIR / "docs" / "PREREG_V1.md"
REPORT_MD = MAIN_DIR / "docs" / "G4_PARETO_REPORT.md"

K_GRID: tuple[int | None, ...] = (2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 35, None)
SLA_GRID: tuple[float, ...] = (0.0, 0.75)
BATCH_GRID: tuple[bool, ...] = (False, True)
PERCEIVED_M_GRID: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def _pareto_mask(rows: list[dict]) -> list[bool]:
    """Non-dominated Pareto mask maximizing (welfare, matches, -backlog, bot_q_p50)."""
    pts = np.array(
        [
            [
                float(r["total_net_welfare"]),
                float(r["n_matches"]),
                -float(r["unscreened_backlog_share"]),
                float(r["bottom_quintile_seg_p50"]),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    n = pts.shape[0]
    flags = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(pts[j] >= pts[i] - 1e-9) and np.any(pts[j] > pts[i] + 1e-9):
                flags[i] = False
                break
    return flags


def _make_k_regime(k_cap: int | None, sla_refund: float, batch_clearing: bool) -> PlatformEraRegime:
    k_tag = "inf" if k_cap is None else f"k{k_cap}"
    sla_tag = "sla75" if sla_refund > 0 else "sla0"
    clr_tag = "gs" if batch_clearing else "gr"
    k_lbl = "Unlimited" if k_cap is None else f"k={k_cap}"
    sla_lbl = f"+ {int(round(sla_refund * 100))}% SLA refund" if sla_refund > 0 else "no SLA"
    clr_lbl = "Batch Gale-Shapley" if batch_clearing else "Continuous Greedy"
    return PlatformEraRegime(
        regime_id=f"EXP_{k_tag}_{sla_tag}_{clr_tag}",
        label=f"{k_lbl} {sla_lbl} ({clr_lbl})",
        era="exploratory_g4",
        action_cost_multiplier=0.08,
        signal_cap_k=k_cap,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
        sla_refund_fraction=sla_refund,
        batch_clearing=batch_clearing,
    )


def _select_recommended_kstar(rows: list[dict], m1: dict) -> dict:
    """Pick track-specific recommended k* maximizing welfare subject to >=90% match retention."""
    eligible = [
        r for r in rows
        if r["match_retention_vs_m1"] >= 0.90
        and r["total_net_welfare"] >= m1["total_net_welfare"]
        and r["unscreened_backlog_share"] < m1["unscreened_backlog_share"]
    ]
    if not eligible:
        eligible = [r for r in rows if r["match_retention_vs_m1"] >= 0.90]
    if not eligible:
        eligible = rows
    # Among >=90% match-retaining designs, prefer lowest backlog if within 2% of best welfare, else max welfare
    best_w = max(r["total_net_welfare"] for r in eligible)
    near_best = [r for r in eligible if r["total_net_welfare"] >= best_w - 0.02 * abs(best_w)]
    near_best.sort(key=lambda r: (r["unscreened_backlog_share"], -r["total_net_welfare"]))
    return near_best[0]


def _extract_ymmv_strata(bundle, res_by_regime: dict[str, object]) -> dict:
    """Export per-stratum P10/P25/P50/P75/P90/IQR net utility distributions for key regimes."""
    out: dict[str, dict] = {}
    for reg_id, r in res_by_regime.items():
        u = r.agent_net_utility
        p_seg = bundle.inputs.proposer_segment
        strata_rows = []
        for seg_id in sorted(bundle.segment_labels.keys()):
            mask = p_seg == seg_id
            n_seg = int(np.sum(mask))
            if n_seg < 8:
                continue
            q = summarize_ymmv_quantiles(u[mask])
            if bundle.track == "partner":
                # Keep focal CBSAs (Austin, SanJose, SF, DFW) plus aggregate origin summaries
                lbl = bundle.segment_labels[seg_id]
                parts = lbl.split("|")
                cbsa_lbl = parts[0] if len(parts) > 0 else ""
                if cbsa_lbl not in ("12420_Austin", "41940_SanJose", "41860_SF", "19100_DFW"):
                    continue
            strata_rows.append(
                {
                    "segment_id": int(seg_id),
                    "label": bundle.segment_labels[seg_id],
                    "n": n_seg,
                    "p10": round(float(q["p10"]), 4),
                    "p25": round(float(q["p25"]), 4),
                    "p50": round(float(q["p50"]), 4),
                    "p75": round(float(q["p75"]), 4),
                    "p90": round(float(q["p90"]), 4),
                    "iqr": round(float(q["iqr"]), 4),
                }
            )
        strata_rows.sort(key=lambda x: x["p50"])
        out[reg_id] = {
            "squeezed_quantiles": summarize_ymmv_quantiles(u[bundle.squeezed_mask]),
            "baseline_modal_quantiles": summarize_ymmv_quantiles(u[bundle.baseline_modal_mask]),
            "strata": strata_rows,
        }
    return out


def _solve_shrouded_m1(
    bundle,
    regime: PlatformEraRegime,
    *,
    perceived_boost_mult: float = 1.0,
    pooled_odds: bool = False,
    max_iter: int = 35,
    damping: float = 0.50,
    tol_pct: float = 0.95,
) -> dict:
    """Solve M1 seeker choices under distorted boost-efficacy belief or pooled-odds opacity,
    then evaluate realized outcomes in the TRUE M1 market."""
    allow_boost, eff_price, b_cost_vec = _prepare_boost_cost_vec(bundle, regime)
    probs = _make_initial_policy(bundle, regime)
    n_p, _n_a = probs.shape
    thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
    res = _eval_market(bundle, regime, thresh_vec, boost_vec)
    cap_eff = compute_effective_cap(regime)
    c_eff = np.ascontiguousarray(bundle.inputs.proposer_action_cost * regime.action_cost_multiplier, dtype=np.float64)
    perceived_bonus = float(bundle.inputs.boost_bonus * perceived_boost_mult)
    eps = 100.0
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        if pooled_odds:
            # Seekers see only market-wide mean visibility/clearing cutoffs (hides segment bottlenecks)
            vis_seen = np.full_like(res.receiver_vis_cutoffs, float(np.mean(res.receiver_vis_cutoffs)))
            clr_seen = np.full_like(res.receiver_clear_cutoffs, float(np.mean(res.receiver_clear_cutoffs)))
        else:
            vis_seen = res.receiver_vis_cutoffs
            clr_seen = res.receiver_clear_cutoffs

        payoffs = _compute_atomistic_payoffs_kernel(
            bundle.inputs.n_proposers,
            bundle.inputs.n_receivers,
            np.ascontiguousarray(bundle.inputs.proposer_vertical, dtype=np.float64),
            np.ascontiguousarray(bundle.inputs.receiver_vertical, dtype=np.float64),
            np.ascontiguousarray(bundle.aff, dtype=np.float64),
            np.ascontiguousarray(bundle.eps_p, dtype=np.float64),
            np.ascontiguousarray(bundle.eps_r, dtype=np.float64),
            np.ascontiguousarray(bundle.eligible, dtype=np.bool_),
            c_eff,
            np.ascontiguousarray(b_cost_vec, dtype=np.float64),
            np.ascontiguousarray(vis_seen, dtype=np.float64),
            np.ascontiguousarray(clr_seen, dtype=np.float64),
            TAU_GRID,
            allow_boost,
            cap_eff is not None,
            int(cap_eff) if cap_eff is not None else 0,
            float(bundle.inputs.beta_vertical),
            float(bundle.inputs.gamma_affinity),
            float(res.bayesian_snr),
            perceived_bonus,
            float(regime.free_reach_throttle),
        )
        eps = _compute_eps_nash(payoffs, probs, res)
        if it >= 3 and eps < tol_pct:
            break
        br_idx = np.argmax(payoffs, axis=1)
        br_probs = np.zeros_like(probs)
        br_probs[np.arange(n_p), br_idx] = 1.0
        step = damping if it <= 15 else max(0.18, damping * 0.6)
        probs = (1.0 - step) * probs + step * br_probs
        thresh_vec, boost_vec = _realize_actions(probs, allow_boost)
        # Always evaluate realized clearing and welfare in the TRUE market
        res = _eval_market(bundle, regime, thresh_vec, boost_vec)

    sq_m = bundle.squeezed_mask
    bl_m = bundle.baseline_modal_mask
    boost_spend_vec = np.where(boost_vec, eff_price, 0.0)
    sq_spend = float(boost_spend_vec[sq_m].mean())
    bl_spend = float(boost_spend_vec[bl_m].mean())
    spend_ratio = (sq_spend / bl_spend) if bl_spend > 1e-9 else (9.99 if sq_spend > 0 else 1.0)
    u_vec = res.agent_net_utility
    return {
        "perceived_boost_mult": float(perceived_boost_mult),
        "pooled_odds": bool(pooled_odds),
        "label": ("Pooled-odds opacity" if pooled_odds else f"Efficacy belief {perceived_boost_mult:.2f}x"),
        "iterations": int(iters),
        "perceived_eps_nash_pct": round(float(eps), 4),
        "n_matches": int(res.n_matches),
        "match_rate": round(float(res.match_rate), 6),
        "n_boosted_proposers": int(res.n_boosted_proposers),
        "boost_adoption_pct": round(float(res.n_boosted_proposers) / float(n_p) * 100.0, 2),
        "total_boost_spend": round(float(res.total_boost_spend), 2),
        "total_net_welfare": round(float(res.total_net_welfare), 2),
        "squeezed_mean_boost_spend": round(sq_spend, 5),
        "baseline_mean_boost_spend": round(bl_spend, 5),
        "spend_ratio_sq_to_bl": round(spend_ratio, 4),
        "squeezed_boost_rate_pct": round(float(np.mean(boost_vec[sq_m])) * 100.0, 2),
        "baseline_boost_rate_pct": round(float(np.mean(boost_vec[bl_m])) * 100.0, 2),
        "squeezed_mean_net_utility": round(float(np.mean(u_vec[sq_m])), 5),
        "baseline_mean_net_utility": round(float(np.mean(u_vec[bl_m])), 5),
        "h2b_flipped_ge_1_25x": bool(spend_ratio >= 1.25),
    }


def write_g4_report(payload: dict) -> None:
    lines = [
        f"> {DISCLAIMER}",
        "",
        "# G4 Exploratory Mechanism Pareto Frontier & Shrouded-Odds Report",
        "",
        "> **EXPLORATORY (`Post-PREREG_V1`) Notice:** All sweeps in this report were designed **after** Gate G3 evaluated frozen `PREREG_V1.md` (`sha256: 82e3be6969ec0a00…`, git tag `prereg-v1`). The three preregistered Gate G3 verdicts remain permanently **`H1 = FALSIFIED`**, **`H2 = FALSIFIED`**, **`H3 = FALSIFIED`** (`Sobol M5=0/64, M6=0/64`).",
        "",
        f"_Generated UTC: {payload['generated_utc']} · Elapsed: **`{payload['elapsed_s']:.1f} s`** (`<= 8` CPU threads)_",
        "",
        "## 1. Track-Specific Exploratory `k*` Recommendations (`>= 90%` Match Retention vs. `M1`)",
        "",
        "| Track | Baseline `M1` (Matches / Backlog / W / Spend) | Recommended `k*` Design | `k*` (Matches / Retain / Backlog / W / Spend) | Backlog Δ | Welfare Δ |",
        "|---|---|---|---|---:|---:|",
    ]
    for tr in ("hiring", "partner"):
        td = payload["tracks"][tr]
        m1 = td["m1_baseline"]
        rk = td["recommended_kstar"]
        bl_pct = (rk["unscreened_backlog_share"] - m1["unscreened_backlog_share"]) / m1["unscreened_backlog_share"] * 100.0
        w_pct = (rk["total_net_welfare"] - m1["total_net_welfare"]) / max(1e-6, abs(m1["total_net_welfare"])) * 100.0
        lines.append(
            f"| `{tr}` | {m1['n_matches']} / {m1['unscreened_backlog_share']*100:.1f}% / {m1['total_net_welfare']:+.1f} / {m1['total_boost_spend']:.1f} | `{rk['regime_id']}` | {rk['n_matches']} / {rk['match_retention_vs_m1']*100:.1f}% / {rk['unscreened_backlog_share']*100:.1f}% / {rk['total_net_welfare']:+.1f} / 0.0 | {bl_pct:+.1f}% | {w_pct:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Three-Solver Cross-Check on Recommended `k*` Designs",
            "",
            "| Track | Regime | `damped_ibr` (M / W / `ε`%) | `smoothed_fp_qre` (M / W / `ε`%) | `multiplicative_weights` (M / W / `ε`%) |",
            "|---|---|---|---|---|",
        ]
    )
    for tr in ("hiring", "partner"):
        xs = payload["tracks"][tr]["recommended_3solver_check"]
        a, b, c = xs["damped_ibr"], xs["smoothed_fp_qre"], xs["multiplicative_weights"]
        lines.append(
            f"| `{tr}` | `{a['regime_id']}` | {a['n_matches']} / {a['total_net_welfare']:+.1f} / {a['eps_nash_pct']:.2f}% | {b['n_matches']} / {b['total_net_welfare']:+.1f} / {b['eps_nash_pct']:.2f}% | {c['n_matches']} / {c['total_net_welfare']:+.1f} / {c['eps_nash_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Pareto Frontier Slice (`batch_clearing=True, sla_refund=0.75`)",
            "",
            "### Track A — Hiring (`4:1` Candidate-to-Vacancy Ratio)",
            "",
            "| `k` | Matches | Retain vs `M1` | Signals/Seeker | SNR | Backlog % | Net Welfare | Bot-Q P50 | Pareto |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for tr_key, hdr in (("hiring", None), ("partner", "### Track B — Partner Search (`1:1` Balanced Ratio, `68.4%` Idiosyncratic `YMMV` Variance)")):
        if hdr:
            lines.extend(["", hdr, "", "| `k` | Matches | Retain vs `M1` | Signals/Seeker | SNR | Backlog % | Net Welfare | Bot-Q P50 | Pareto |", "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"])
        sl = [r for r in payload["tracks"][tr_key]["pareto_grid"] if r["sla_refund_fraction"] == 0.75 and r["batch_clearing"]]
        for r in sl:
            k_str = "∞" if r["signal_cap_k"] is None else str(r["signal_cap_k"])
            lines.append(
                f"| {k_str} | {r['n_matches']} | {r['match_retention_vs_m1']*100:.1f}% | {r['mean_outbound_signals']:.2f} | {r['bayesian_snr']:.3f} | {r['unscreened_backlog_share']*100:.1f}% | {r['total_net_welfare']:+.1f} | {r['bottom_quintile_seg_p50']:+.3f} | {'★' if r['on_pareto_frontier'] else '—'} |"
            )

    lines.extend(
        [
            "",
            "## 4. Exploratory Shrouded-Odds & Perceived-Boost-ROI Diagnostic (`M1_baseline_unlimited`)",
            "",
            "Tests why Gate G3's `H2b` (squeezed segments spend `>= 1.25×` more on boosts) **failed** under full-information rational expectations (`0.276×` Hiring, `0.786×` Partner) and whether optimism bias or pooled-odds opacity reverses the ratio.",
            "",
            "| Track | Belief Regime | Boost Rate % | Total Spend | Squeezed Spend | Baseline Spend | Spend Ratio (`Sq/Bl`) | Realized Welfare | `>=1.25×`? |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for tr in ("hiring", "partner"):
        for r in payload["tracks"][tr]["shrouded_odds_sensitivity"]:
            lines.append(
                f"| `{tr}` | {r['label']} | {r['boost_adoption_pct']:.1f}% | {r['total_boost_spend']:.1f} | {r['squeezed_mean_boost_spend']:.4f} | {r['baseline_mean_boost_spend']:.4f} | {r['spend_ratio_sq_to_bl']:.3f}× | {r['total_net_welfare']:+.1f} | {'YES' if r['h2b_flipped_ge_1_25x'] else 'NO'} |"
            )

    lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    g3_path = DERIVED_DIR / "g3_equilibrium_results.json"
    g3 = json.loads(g3_path.read_text(encoding="utf-8"))
    h_scale = float(g3["central"]["hiring"]["anchor_cost_scale"])
    p_scale = float(g3["central"]["partner"]["anchor_cost_scale"])

    parquet_rows: list[dict] = []
    tracks_out: dict[str, dict] = {}

    with compute_runner.priority_compute("gate-g4-exploratory-pareto", ttl_min=30, threads=8, allow_blackout=True):
        bundles = (
            ("hiring", build_hiring_market(n_p=2400, n_r=600, seed=20261225, action_cost_scale=h_scale)),
            ("partner", build_partner_market(n_p=1800, n_r=1800, seed=20261226, action_cost_scale=p_scale)),
        )
        m1_reg = COUNTERFACTUAL_MECHANISMS[0]
        m6_reg = COUNTERFACTUAL_MECHANISMS[5]

        for tr_name, bundle in bundles:
            print(f"[G4] Running {tr_name} M1 baseline & YMMV strata...", flush=True)
            m1_sol = solve_damped_ibr(bundle, m1_reg)
            m1_sum = _sol_summary(bundle, m1_reg, m1_sol)
            era1_sol = solve_damped_ibr(bundle, REGIME_ERA_2014_2019)
            m6_sol = solve_damped_ibr(bundle, m6_reg)

            grid_rows: list[dict] = []
            for k_cap in K_GRID:
                for sla in SLA_GRID:
                    for batch in BATCH_GRID:
                        reg = _make_k_regime(k_cap, sla, batch)
                        sol = solve_damped_ibr(bundle, reg)
                        s = _sol_summary(bundle, reg, sol)
                        rec = {
                            "track": tr_name,
                            "analysis_tier": ANALYSIS_TIER,
                            "regime_id": reg.regime_id,
                            "label": reg.label,
                            "signal_cap_k": None if k_cap is None else int(k_cap),
                            "effective_cap": None if sol.result.effective_cap is None else int(sol.result.effective_cap),
                            "sla_refund_fraction": float(sla),
                            "batch_clearing": bool(batch),
                            "n_matches": int(s["n_matches"]),
                            "match_rate": float(s["match_rate"]),
                            "match_retention_vs_m1": round(float(s["n_matches"]) / max(1, m1_sum["n_matches"]), 4),
                            "mean_outbound_signals": float(s["mean_outbound_signals"]),
                            "bayesian_snr": float(s["bayesian_snr"]),
                            "unscreened_backlog_share": float(s["unscreened_backlog_share"]),
                            "ghosted_signal_share": float(s["ghosted_signal_share"]),
                            "total_net_welfare": float(s["total_net_welfare"]),
                            "welfare_delta_vs_m1": round(float(s["total_net_welfare"]) - float(m1_sum["total_net_welfare"]), 2),
                            "backlog_delta_pct_vs_m1": round(
                                (float(s["unscreened_backlog_share"]) - float(m1_sum["unscreened_backlog_share"]))
                                / max(1e-6, float(m1_sum["unscreened_backlog_share"])) * 100.0,
                                2,
                            ),
                            "bottom_quintile_seg_p50": float(s["bottom_quintile_seg_p50"]),
                            "squeezed_mean_net_utility": float(s["squeezed_mean_net_utility"]),
                            "baseline_mean_net_utility": float(s["baseline_mean_net_utility"]),
                            "eps_nash_pct": float(s["eps_nash_pct"]),
                            "total_boost_spend": 0.0,
                        }
                        grid_rows.append(rec)
                k_disp = "inf" if k_cap is None else str(k_cap)
                print(f"[G4] {tr_name} Sweep A k={k_disp} complete", flush=True)

            p_flags = _pareto_mask(grid_rows)
            for r, pf in zip(grid_rows, p_flags):
                r["on_pareto_frontier"] = bool(pf)
                parquet_rows.append(dict(r))

            rec_k = _select_recommended_kstar(grid_rows, m1_sum)
            rec_reg = _make_k_regime(rec_k["signal_cap_k"], rec_k["sla_refund_fraction"], rec_k["batch_clearing"])
            rec_3solver = {}
            rec_sol_ibr = None
            for sn, sfn in SOLVERS:
                sol_x = sfn(bundle, rec_reg)
                if sn == "damped_ibr":
                    rec_sol_ibr = sol_x
                rec_3solver[sn] = _sol_summary(bundle, rec_reg, sol_x)

            # Sweep B: Shrouded-odds & perceived-boost-efficacy sensitivity
            shrouded_rows = []
            for m_mult in PERCEIVED_M_GRID:
                sr = _solve_shrouded_m1(bundle, m1_reg, perceived_boost_mult=m_mult, pooled_odds=False)
                shrouded_rows.append(sr)
            shrouded_rows.append(_solve_shrouded_m1(bundle, m1_reg, perceived_boost_mult=1.0, pooled_odds=True))
            shrouded_rows.append(_solve_shrouded_m1(bundle, m1_reg, perceived_boost_mult=2.0, pooled_odds=True))
            shrouded_rows[-1]["label"] = "Pooled-odds + 2.00x efficacy"
            print(f"[G4] {tr_name} Sweep B shrouded-odds complete", flush=True)

            ymmv_strata = _extract_ymmv_strata(
                bundle,
                {
                    "era_2014_2019_subsidy": era1_sol.result,
                    "M1_baseline_unlimited": m1_sol.result,
                    "M6_batch_gs_tokens": m6_sol.result,
                    rec_reg.regime_id: rec_sol_ibr.result,
                },
            )

            tracks_out[tr_name] = {
                "m1_baseline": m1_sum,
                "recommended_kstar": rec_k,
                "recommended_3solver_check": rec_3solver,
                "pareto_count": int(sum(1 for r in grid_rows if r["on_pareto_frontier"])),
                "pareto_grid": grid_rows,
                "shrouded_odds_sensitivity": shrouded_rows,
                "ymmv_strata": ymmv_strata,
            }

    # Write Parquet grid (convert None -> -1 for clean int64 column)
    pq_cols = {}
    keys = list(parquet_rows[0].keys())
    for k in keys:
        vals = [(-1 if (k in ("signal_cap_k", "effective_cap") and r[k] is None) else r[k]) for r in parquet_rows]
        pq_cols[k] = vals
    pq.write_table(pa.table(pq_cols), DERIVED_DIR / "g4_pareto_grid.parquet", compression="zstd")

    elapsed = time.perf_counter() - t0
    payload = {
        "analysis_tier": ANALYSIS_TIER,
        "disclaimer": DISCLAIMER,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 2),
        "prereg_sha256": prereg_sha,
        "prereg_g3_verdicts_unchanged": {
            "H1": g3["hypotheses"]["H1"]["verdict"],
            "H2": g3["hypotheses"]["H2"]["verdict"],
            "H3": g3["hypotheses"]["H3"]["verdict"],
            "sobol_m5_pass": g3["sobol_summary"]["joint_m5_pass"],
            "sobol_m6_pass": g3["sobol_summary"]["joint_m6_pass"],
            "sobol_total": g3["sobol_summary"]["n_points"],
        },
        "tracks": tracks_out,
    }
    (DERIVED_DIR / "g4_pareto_frontier.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_g4_report(payload)
    print(
        f"[G4] DONE in {elapsed:.1f}s | hiring k*={tracks_out['hiring']['recommended_kstar']['regime_id']} "
        f"| partner k*={tracks_out['partner']['recommended_kstar']['regime_id']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
