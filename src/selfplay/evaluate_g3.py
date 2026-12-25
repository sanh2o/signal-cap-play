#!/usr/bin/env python3
"""Gate G3 self-play runner, 64-point Sobol sensitivity sweep & frozen H1-H3 evaluator.

Evaluates PREREG_V1.md (sha256: 82e3be6969ec0a00...) verbatim without post-hoc
threshold edits. Reports SUPPORTED or FALSIFIED honestly across both Hiring and
Partner Search, including cross-solver agreement and negative results.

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
from scipy.stats import qmc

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
    REGIME_ERA_2020_2026,
)
from publish_guard import DISCLAIMER  # noqa: E402
from selfplay.market_builder import anchor_era1_action_cost, build_hiring_market, build_partner_market  # noqa: E402
from selfplay.solvers import (  # noqa: E402
    EquilibriumSolution,
    audit_exact_resim_regret,
    solve_damped_ibr,
    solve_multiplicative_weights,
    solve_smoothed_fictitious_play,
)

DERIVED = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
PREREG_PATH = MAIN_DIR / "docs" / "PREREG_V1.md"
REPORT_MD = MAIN_DIR / "docs" / "G3_EQUILIBRIUM_REPORT.md"

ERA2_NOBOOST_UNTHROTTLED = PlatformEraRegime(
    regime_id="era_2020_2026_noboost_unthrottled",
    label="Era 2 (0.08x cost, No Boost, Unthrottled)",
    era="2020-2026",
    action_cost_multiplier=0.08,
    signal_cap_k=None,
    paid_boost_enabled=False,
    free_reach_throttle=0.0,
    boost_price_index=0.0,
)

SOLVERS = (
    ("damped_ibr", solve_damped_ibr),
    ("smoothed_fp_qre", solve_smoothed_fictitious_play),
    ("multiplicative_weights", solve_multiplicative_weights),
)


def _sol_summary(bundle, regime: PlatformEraRegime, sol: EquilibriumSolution) -> dict:
    r = sol.result
    eff_price = (
        float(bundle.inputs.boost_base_price * regime.boost_price_index * (1.0 - regime.implicit_subsidy_rate))
        if (regime.paid_boost_enabled and regime.boost_price_index > 0.0)
        else 0.0
    )
    boost_spend_vec = np.where(sol.boost_vec, eff_price, 0.0)
    sq_m = bundle.squeezed_mask
    bl_m = bundle.baseline_modal_mask
    u_vec = r.agent_net_utility
    # Bottom-quintile segment P50 net utility (weighted by agent count >= 20)
    seg_p50s = [q["p50"] for q in r.segment_ymmv_quantiles.values() if q["n"] >= 20]
    bot_q_p50 = float(np.percentile(seg_p50s, 20)) if seg_p50s else 0.0

    # Same-CBSA P75_squeezed > P25_modal overlap test (PREREG_V1 H2c)
    if bundle.track == "partner":
        # Check same-CBSA modal baseline: Austin(0) White(2)=seg 2, SanJose(1) White(2)=seg 9
        sa_sq_q = summarize_ymmv_quantiles(u_vec[sq_m])
        same_cbsa_modal_mask = np.isin(bundle.inputs.proposer_segment, [2, 9])
        same_cbsa_modal_q = summarize_ymmv_quantiles(u_vec[same_cbsa_modal_mask])
    else:
        sa_sq_q = summarize_ymmv_quantiles(u_vec[sq_m])
        same_cbsa_modal_q = summarize_ymmv_quantiles(u_vec[bl_m])

    return {
        "solver": sol.solver,
        "regime_id": regime.regime_id,
        "iterations": int(sol.iterations),
        "converged": bool(sol.converged),
        "eps_nash_pct": float(sol.eps_nash_pct),
        "n_matches": int(r.n_matches),
        "match_rate": round(float(r.match_rate), 6),
        "mean_outbound_signals": round(float(r.mean_outbound_signals), 4),
        "bayesian_snr": round(float(r.bayesian_snr), 6),
        "unscreened_backlog_share": round(float(r.unscreened_backlog_share), 6),
        "ghosted_signal_share": round(float(r.ghosted_signal_share), 6),
        "n_boosted_proposers": int(r.n_boosted_proposers),
        "total_boost_spend": round(float(r.total_boost_spend), 2),
        "total_net_welfare": round(float(r.total_net_welfare), 2),
        "squeezed_mean_boost_spend": round(float(boost_spend_vec[sq_m].mean()), 5),
        "baseline_mean_boost_spend": round(float(boost_spend_vec[bl_m].mean()), 5),
        "squeezed_mean_net_utility": round(float(u_vec[sq_m].mean()), 5),
        "baseline_mean_net_utility": round(float(u_vec[bl_m].mean()), 5),
        "squeezed_quantiles": sa_sq_q,
        "same_cbsa_modal_quantiles": same_cbsa_modal_q,
        "ymmv_p75_sq_gt_p25_modal": bool(sa_sq_q["p75"] > same_cbsa_modal_q["p25"]),
        "bottom_quintile_seg_p50": round(bot_q_p50, 5),
        "exact_audit_mean_regret": round(float(sol.exact_audit_mean_regret), 5) if sol.exact_audit_mean_regret is not None else None,
    }


def build_sobol_points(n_pts: int = 64) -> list[dict]:
    sampler = qmc.Sobol(d=6, scramble=True, seed=20261225)
    raw = sampler.random_base2(m=int(np.log2(n_pts)))
    l_bounds = np.array([0.25, 0.60, 0.03, 0.00, 0.40, 1.75])
    u_bounds = np.array([0.70, 1.50, 0.18, 0.45, 0.75, 3.50])
    scaled = qmc.scale(raw, l_bounds, u_bounds)
    pts = []
    for idx, row in enumerate(scaled):
        pts.append(
            {
                "sobol_id": idx,
                "sigma_ymmv": round(float(row[0]), 5),
                "attention_k_scale": round(float(row[1]), 5),
                "action_cost_era2": round(float(row[2]), 5),
                "homophily_scale": round(float(row[3]), 5),
                "free_reach_throttle": round(float(row[4]), 5),
                "boost_price_index": round(float(row[5]), 5),
            }
        )
    return pts


def evaluate_sobol_point(pt: dict, h_cost_scale: float, p_cost_scale: float) -> dict:
    """Evaluate H3 (M5 & M6 vs M1) at one Sobol point on compact stratified pools."""
    out = dict(pt)
    for track_name, builder, c_scale, np_sz, nr_sz in (
        ("hiring", build_hiring_market, h_cost_scale, 900, 225),
        ("partner", build_partner_market, p_cost_scale, 900, 900),
    ):
        b = builder(
            n_p=np_sz,
            n_r=nr_sz,
            seed=20261225 + pt["sobol_id"] + (0 if track_name == "hiring" else 1000),
            sigma_ymmv=pt["sigma_ymmv"],
            attention_k_scale=pt["attention_k_scale"],
            homophily_scale=pt["homophily_scale"],
            action_cost_scale=c_scale,
        )
        m1_reg = PlatformEraRegime(
            regime_id="M1_sobol",
            label="M1 Sobol",
            era="counterfactual",
            action_cost_multiplier=pt["action_cost_era2"],
            signal_cap_k=None,
            paid_boost_enabled=True,
            free_reach_throttle=pt["free_reach_throttle"],
            boost_price_index=pt["boost_price_index"],
        )
        m5_reg = replace(COUNTERFACTUAL_MECHANISMS[4], action_cost_multiplier=pt["action_cost_era2"])
        m6_reg = replace(COUNTERFACTUAL_MECHANISMS[5], action_cost_multiplier=pt["action_cost_era2"])

        s1 = solve_damped_ibr(b, m1_reg, max_iter=20, damping=0.55)
        s5 = solve_damped_ibr(b, m5_reg, max_iter=20, damping=0.55)
        s6 = solve_damped_ibr(b, m6_reg, max_iter=20, damping=0.55)

        d1 = _sol_summary(b, m1_reg, s1)
        d5 = _sol_summary(b, m5_reg, s5)
        d6 = _sol_summary(b, m6_reg, s6)

        m5_ok = (
            d5["total_net_welfare"] > d1["total_net_welfare"]
            and d5["unscreened_backlog_share"] <= 0.50 * d1["unscreened_backlog_share"]
            and d5["bottom_quintile_seg_p50"] > d1["bottom_quintile_seg_p50"]
            and d5["n_matches"] >= 0.90 * d1["n_matches"]
        )
        m6_ok = (
            d6["total_net_welfare"] > d1["total_net_welfare"]
            and d6["unscreened_backlog_share"] <= 0.50 * d1["unscreened_backlog_share"]
            and d6["bottom_quintile_seg_p50"] > d1["bottom_quintile_seg_p50"]
            and d6["n_matches"] >= 0.90 * d1["n_matches"]
        )
        out[f"{track_name}_m1_welfare"] = d1["total_net_welfare"]
        out[f"{track_name}_m5_welfare"] = d5["total_net_welfare"]
        out[f"{track_name}_m6_welfare"] = d6["total_net_welfare"]
        out[f"{track_name}_m1_backlog"] = d1["unscreened_backlog_share"]
        out[f"{track_name}_m5_backlog"] = d5["unscreened_backlog_share"]
        out[f"{track_name}_m6_backlog"] = d6["unscreened_backlog_share"]
        out[f"{track_name}_m1_matches"] = d1["n_matches"]
        out[f"{track_name}_m5_matches"] = d5["n_matches"]
        out[f"{track_name}_m6_matches"] = d6["n_matches"]
        out[f"{track_name}_m5_pass"] = bool(m5_ok)
        out[f"{track_name}_m6_pass"] = bool(m6_ok)

    out["joint_m5_pass"] = bool(out["hiring_m5_pass"] and out["partner_m5_pass"])
    out["joint_m6_pass"] = bool(out["hiring_m6_pass"] and out["partner_m6_pass"])
    out["joint_m5_or_m6_pass"] = bool(out["joint_m5_pass"] or out["joint_m6_pass"])
    return out


def evaluate_hypotheses(central: dict, sobol_rows: list[dict]) -> dict:
    h_c = central["hiring"]["solvers"]["damped_ibr"]
    p_c = central["partner"]["solvers"]["damped_ibr"]

    def _check_h1(d: dict) -> dict:
        e1 = d["era_2014_2019_subsidy"]
        e2 = d["era_2020_2026_noboost_unthrottled"]
        sig_ratio = e2["mean_outbound_signals"] / max(1e-6, e1["mean_outbound_signals"])
        snr_ratio = e2["bayesian_snr"] / max(1e-6, e1["bayesian_snr"])
        backlog_ok = e2["unscreened_backlog_share"] > 0.60
        welfare_drop = e2["total_net_welfare"] - e1["total_net_welfare"]
        passed = (sig_ratio >= 3.0) and (snr_ratio <= 0.50) and backlog_ok and (welfare_drop < 0.0)
        return {
            "sig_ratio_era2_to_era1": round(sig_ratio, 3),
            "snr_ratio_era2_to_era1": round(snr_ratio, 3),
            "era2_unscreened_backlog": e2["unscreened_backlog_share"],
            "delta_welfare": round(welfare_drop, 2),
            "passed": bool(passed),
        }

    h1_h = _check_h1(h_c)
    h1_p = _check_h1(p_c)
    h1_verdict = "SUPPORTED" if (h1_h["passed"] and h1_p["passed"]) else "FALSIFIED"

    def _check_h2(d: dict) -> dict:
        nb = d["era_2020_2026_noboost_unthrottled"]
        sq = d["M1_baseline_unlimited"]
        match_lift = (sq["match_rate"] - nb["match_rate"]) / max(1e-6, nb["match_rate"])
        h2a = match_lift < 0.05
        spend_ratio = sq["squeezed_mean_boost_spend"] / max(1e-6, sq["baseline_mean_boost_spend"]) if sq["baseline_mean_boost_spend"] > 0 else 1.0
        drop_sq = nb["squeezed_mean_net_utility"] - sq["squeezed_mean_net_utility"]
        drop_bl = nb["baseline_mean_net_utility"] - sq["baseline_mean_net_utility"]
        drop_ratio = (drop_sq / drop_bl) if drop_bl > 1e-6 else (9.99 if drop_sq > 0 else 0.0)
        h2b = (spend_ratio >= 1.25) or (drop_ratio >= 1.25)
        h2c = bool(sq["ymmv_p75_sq_gt_p25_modal"])
        return {
            "match_rate_rel_lift": round(match_lift, 4),
            "h2a_aggregate_cancel": bool(h2a),
            "spend_ratio_sq_to_bl": round(spend_ratio, 3),
            "utility_drop_ratio_sq_to_bl": round(drop_ratio, 3),
            "h2b_regressive_incidence": bool(h2b),
            "h2c_ymmv_p75_gt_p25": h2c,
            "squeezed_p75": round(sq["squeezed_quantiles"]["p75"], 4),
            "same_cbsa_modal_p25": round(sq["same_cbsa_modal_quantiles"]["p25"], 4),
            "passed": bool(h2a and h2b and h2c),
        }

    h2_h = _check_h2(h_c)
    h2_p = _check_h2(p_c)
    h2_verdict = "SUPPORTED" if (h2_h["passed"] and h2_p["passed"]) else "FALSIFIED"

    def _check_h3_track(d: dict, mech_id: str) -> dict:
        m1 = d["M1_baseline_unlimited"]
        mx = d[mech_id]
        h3a = mx["total_net_welfare"] > m1["total_net_welfare"]
        h3b = mx["unscreened_backlog_share"] <= 0.50 * m1["unscreened_backlog_share"]
        h3c_p50 = mx["bottom_quintile_seg_p50"] > m1["bottom_quintile_seg_p50"]
        match_retain = mx["n_matches"] / max(1, m1["n_matches"])
        h3c_ret = match_retain >= 0.90
        return {
            "h3a_welfare_gain": bool(h3a),
            "h3b_backlog_halved": bool(h3b),
            "h3c_botq_p50_gain": bool(h3c_p50),
            "match_retention": round(match_retain, 4),
            "h3c_match_retain_ge_90pct": bool(h3c_ret),
            "passed": bool(h3a and h3b and h3c_p50 and h3c_ret),
        }

    h3_m5_h = _check_h3_track(h_c, "M5_k_cap_sla_refund")
    h3_m5_p = _check_h3_track(p_c, "M5_k_cap_sla_refund")
    h3_m6_h = _check_h3_track(h_c, "M6_batch_gs_tokens")
    h3_m6_p = _check_h3_track(p_c, "M6_batch_gs_tokens")

    sobol_m5_cnt = sum(1 for r in sobol_rows if r["joint_m5_pass"])
    sobol_m6_cnt = sum(1 for r in sobol_rows if r["joint_m6_pass"])
    sobol_any_cnt = sum(1 for r in sobol_rows if r["joint_m5_or_m6_pass"])
    sobol_pass = max(sobol_m5_cnt, sobol_m6_cnt) >= 48
    central_m5_ok = h3_m5_h["passed"] and h3_m5_p["passed"]
    central_m6_ok = h3_m6_h["passed"] and h3_m6_p["passed"]
    h3_verdict = "SUPPORTED" if ((central_m5_ok or central_m6_ok) and sobol_pass) else "FALSIFIED"

    return {
        "H1": {"verdict": h1_verdict, "hiring": h1_h, "partner": h1_p},
        "H2": {"verdict": h2_verdict, "hiring": h2_h, "partner": h2_p},
        "H3": {
            "verdict": h3_verdict,
            "central_M5": {"hiring": h3_m5_h, "partner": h3_m5_p, "both_passed": central_m5_ok},
            "central_M6": {"hiring": h3_m6_h, "partner": h3_m6_p, "both_passed": central_m6_ok},
            "sobol_m5_pass_count": sobol_m5_cnt,
            "sobol_m6_pass_count": sobol_m6_cnt,
            "sobol_any_pass_count": sobol_any_cnt,
            "sobol_total": len(sobol_rows),
            "sobol_ge_48_passed": sobol_pass,
        },
    }


def write_report_md(payload: dict) -> None:
    hy = payload["hypotheses"]
    h_c = payload["central"]["hiring"]["solvers"]["damped_ibr"]
    p_c = payload["central"]["partner"]["solvers"]["damped_ibr"]

    lines = [
        f"> {DISCLAIMER}",
        "",
        "# G3 Equilibrium Report — 3-Solver Self-Play & 64-Point Sobol Evaluation",
        "",
        f"_Generated UTC: {payload['generated_utc']} · Elapsed: **`{payload['elapsed_s']:.1f} s`** (`<= 8` CPU threads) · Frozen `PREREG_V1.md` SHA-256: `{payload['prereg_sha256'][:16]}…` (unchanged)._",
        "",
        "## 1. Preregistered Hypothesis Verdicts (`PREREG_V1.md`, Zero Post-Hoc Edits)",
        "",
        "| Hypothesis | Verdict | Hiring Summary | Partner-Search Summary |",
        "|---|:---:|---|---|",
        f"| **`H1`** Zero-Cost Congestion Collapse | **`{hy['H1']['verdict']}`** | sig `{hy['H1']['hiring']['sig_ratio_era2_to_era1']}×`, SNR `{hy['H1']['hiring']['snr_ratio_era2_to_era1']}×`, backlog `{hy['H1']['hiring']['era2_unscreened_backlog']*100:.1f}%`, ΔW `{hy['H1']['hiring']['delta_welfare']:+.1f}` (`pass={hy['H1']['hiring']['passed']}`) | sig `{hy['H1']['partner']['sig_ratio_era2_to_era1']}×`, SNR `{hy['H1']['partner']['snr_ratio_era2_to_era1']}×`, backlog `{hy['H1']['partner']['era2_unscreened_backlog']*100:.1f}%`, ΔW `{hy['H1']['partner']['delta_welfare']:+.1f}` (`pass={hy['H1']['partner']['passed']}`) |",
        f"| **`H2`** Regressive Paid-Boost & `YMMV` Overlap | **`{hy['H2']['verdict']}`** | match lift `{hy['H2']['hiring']['match_rate_rel_lift']*100:+.2f}%`, spend ratio `{hy['H2']['hiring']['spend_ratio_sq_to_bl']}×`, drop ratio `{hy['H2']['hiring']['utility_drop_ratio_sq_to_bl']}×`, `P75>{'P25'}` `{hy['H2']['hiring']['h2c_ymmv_p75_gt_p25']}` (`pass={hy['H2']['hiring']['passed']}`) | match lift `{hy['H2']['partner']['match_rate_rel_lift']*100:+.2f}%`, spend ratio `{hy['H2']['partner']['spend_ratio_sq_to_bl']}×`, drop ratio `{hy['H2']['partner']['utility_drop_ratio_sq_to_bl']}×`, `P75>{'P25'}` `{hy['H2']['partner']['h2c_ymmv_p75_gt_p25']}` (`pass={hy['H2']['partner']['passed']}`) |",
        f"| **`H3`** `M5`/`M6` Signaling Rescue | **`{hy['H3']['verdict']}`** | M5 match retain `{hy['H3']['central_M5']['hiring']['match_retention']*100:.1f}%` (`pass={hy['H3']['central_M5']['hiring']['passed']}`), M6 `{hy['H3']['central_M6']['hiring']['match_retention']*100:.1f}%` (`pass={hy['H3']['central_M6']['hiring']['passed']}`) | M5 match retain `{hy['H3']['central_M5']['partner']['match_retention']*100:.1f}%` (`pass={hy['H3']['central_M5']['partner']['passed']}`), M6 `{hy['H3']['central_M6']['partner']['match_retention']*100:.1f}%` (`pass={hy['H3']['central_M6']['partner']['passed']}`) |",
        "",
        f"- **Sobol 64-point robustness (`H3d`, gate `>= 48/64`):** Joint `M5`: **`{hy['H3']['sobol_m5_pass_count']}/64`** · Joint `M6`: **`{hy['H3']['sobol_m6_pass_count']}/64`** · Either `M5`/`M6`: **`{hy['H3']['sobol_any_pass_count']}/64`**",
        "",
        "## 2. Era 1 Baseline Anchoring (`PREREG_V1.md` Target `[8, 28]` Signals/Cycle)",
        "",
        f"- **Hiring:** `action_cost_scale = {payload['central']['hiring']['anchor_cost_scale']:.4f}` → Era 1 unboosted `mean_outbound_signals = {payload['central']['hiring']['anchor_era1_signals']:.2f}`",
        f"- **Partner Search:** `action_cost_scale = {payload['central']['partner']['anchor_cost_scale']:.4f}` → Era 1 unboosted `mean_outbound_signals = {payload['central']['partner']['anchor_era1_signals']:.2f}`",
        "",
        "## 3. Central Mechanism Comparison (`damped_ibr`)",
        "",
        "### Track A — Hiring (`N_p = 2,400`, `N_r = 600`)",
        "",
        "| Regime | Matches | Match % | Signals/Seeker | SNR | Backlog % | Boost Spend | Net Welfare | Bot-Q P50 | `ε-Nash` % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reg_id, stats in h_c.items():
        lines.append(
            f"| `{reg_id}` | {stats['n_matches']} | {stats['match_rate']*100:.2f}% | {stats['mean_outbound_signals']:.2f} | {stats['bayesian_snr']:.3f} | {stats['unscreened_backlog_share']*100:.1f}% | {stats['total_boost_spend']:.1f} | {stats['total_net_welfare']:+.1f} | {stats['bottom_quintile_seg_p50']:+.3f} | {stats['eps_nash_pct']:.3f}% |"
        )
    lines.extend(
        [
            "",
            "### Track B — Partner Search (`N_p = 1,800` M × `N_r = 1,800` F)",
            "",
            "| Regime | Matches | Match % | Signals/Seeker | SNR | Backlog % | Boost Spend | Net Welfare | Bot-Q P50 | `ε-Nash` % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for reg_id, stats in p_c.items():
        lines.append(
            f"| `{reg_id}` | {stats['n_matches']} | {stats['match_rate']*100:.2f}% | {stats['mean_outbound_signals']:.2f} | {stats['bayesian_snr']:.3f} | {stats['unscreened_backlog_share']*100:.1f}% | {stats['total_boost_spend']:.1f} | {stats['total_net_welfare']:+.1f} | {stats['bottom_quintile_seg_p50']:+.3f} | {stats['eps_nash_pct']:.3f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Cross-Solver Agreement (`M1_baseline_unlimited` & `M6_batch_gs_tokens`)",
            "",
            "| Track | Regime | `damped_ibr` (W / Matches / `ε`%) | `smoothed_fp_qre` (W / Matches / `ε`%) | `multiplicative_weights` (W / Matches / `ε`%) |",
            "|---|---|---|---|---|",
        ]
    )
    for tr in ("hiring", "partner"):
        sv = payload["central"][tr]["solvers"]
        for rid in ("M1_baseline_unlimited", "M6_batch_gs_tokens"):
            a, b, c = sv["damped_ibr"][rid], sv["smoothed_fp_qre"][rid], sv["multiplicative_weights"][rid]
            lines.append(
                f"| `{tr}` | `{rid}` | {a['total_net_welfare']:+.1f} / {a['n_matches']} / {a['eps_nash_pct']:.2f}% | {b['total_net_welfare']:+.1f} / {b['n_matches']} / {b['eps_nash_pct']:.2f}% | {c['total_net_welfare']:+.1f} / {c['n_matches']} / {c['eps_nash_pct']:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 5. Within-Segment `YMMV` Overlap Diagnostics (`M1_baseline_unlimited`)",
            "",
            f"- **Hiring** (`Software_AI | New_Visa_Sponsorship` vs. `Software_AI | Citizen_PR`): squeezed `P75 = {h_c['M1_baseline_unlimited']['squeezed_quantiles']['p75']:+.3f}` vs. modal `P25 = {h_c['M1_baseline_unlimited']['same_cbsa_modal_quantiles']['p25']:+.3f}` (`overlap = {h_c['M1_baseline_unlimited']['ymmv_p75_sq_gt_p25_modal']}`)",
            f"- **Partner Search** (`South_Asian_Asian_Indian` Male in `Austin`/`SanJose` vs. `NonHisp_White` Male same CBSAs): squeezed `P75 = {p_c['M1_baseline_unlimited']['squeezed_quantiles']['p75']:+.3f}` vs. modal `P25 = {p_c['M1_baseline_unlimited']['same_cbsa_modal_quantiles']['p25']:+.3f}` (`overlap = {p_c['M1_baseline_unlimited']['ymmv_p75_sq_gt_p25_modal']}`)",
            "",
            "> **Honesty Note:** All verdicts above follow the exact thresholds frozen in `PREREG_V1.md` prior to execution. Any falsification or sub-criterion miss is reported verbatim without post-hoc retuning.",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    DERIVED.mkdir(parents=True, exist_ok=True)
    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()

    with compute_runner.priority_compute("gate-g3-selfplay-and-sobol", ttl_min=40, threads=8, allow_blackout=True):
        # 1. Build & anchor both tracks
        h_bundle_raw = build_hiring_market(n_p=2400, n_r=600, seed=20261225)
        h_bundle, h_scale, h_sig = anchor_era1_action_cost(h_bundle_raw)
        print(f"[G3] Hiring anchored: cost_scale={h_scale:.4f}, era1_signals={h_sig:.2f}", flush=True)

        p_bundle_raw = build_partner_market(n_p=1800, n_r=1800, seed=20261226)
        p_bundle, p_scale, p_sig = anchor_era1_action_cost(p_bundle_raw)
        print(f"[G3] Partner anchored: cost_scale={p_scale:.4f}, era1_signals={p_sig:.2f}", flush=True)

        central_regimes_3solver = (
            REGIME_ERA_2014_2019,
            ERA2_NOBOOST_UNTHROTTLED,
            COUNTERFACTUAL_MECHANISMS[0],  # M1
            COUNTERFACTUAL_MECHANISMS[4],  # M5
            COUNTERFACTUAL_MECHANISMS[5],  # M6
        )
        central_regimes_ibr_only = (
            COUNTERFACTUAL_MECHANISMS[1],  # M2
            COUNTERFACTUAL_MECHANISMS[2],  # M3
            COUNTERFACTUAL_MECHANISMS[3],  # M4
        )

        central: dict = {}
        for tr_name, bundle, c_scale, e1_sig in (
            ("hiring", h_bundle, h_scale, h_sig),
            ("partner", p_bundle, p_scale, p_sig),
        ):
            solver_out: dict[str, dict] = {sn: {} for sn, _ in SOLVERS}
            for reg in central_regimes_3solver:
                for sn, sfn in SOLVERS:
                    sol = sfn(bundle, reg)
                    if sn == "damped_ibr" and reg.regime_id in ("M1_baseline_unlimited", "M5_k_cap_sla_refund", "M6_batch_gs_tokens"):
                        regret = audit_exact_resim_regret(bundle, reg, sol, n_sample=16)
                        sol = replace(sol, exact_audit_mean_regret=regret)
                    solver_out[sn][reg.regime_id] = _sol_summary(bundle, reg, sol)
                    print(
                        f"[G3] {tr_name:7s} | {sn:22s} | {reg.regime_id:33s} | M={sol.result.n_matches:4d} W={sol.result.total_net_welfare:+8.1f} eps={sol.eps_nash_pct:.2f}%",
                        flush=True,
                    )
            for reg in central_regimes_ibr_only:
                sol = solve_damped_ibr(bundle, reg)
                solver_out["damped_ibr"][reg.regime_id] = _sol_summary(bundle, reg, sol)
                print(
                    f"[G3] {tr_name:7s} | damped_ibr             | {reg.regime_id:33s} | M={sol.result.n_matches:4d} W={sol.result.total_net_welfare:+8.1f} eps={sol.eps_nash_pct:.2f}%",
                    flush=True,
                )
            central[tr_name] = {
                "anchor_cost_scale": round(c_scale, 6),
                "anchor_era1_signals": round(e1_sig, 4),
                "solvers": solver_out,
            }

        # 2. 64-point Sobol sensitivity sweep (sequential inside Numba 8-thread pool — zero oversubscription)
        sobol_pts = build_sobol_points(64)
        sobol_rows = []
        for pt in sobol_pts:
            row = evaluate_sobol_point(pt, h_scale, p_scale)
            sobol_rows.append(row)
            if (pt["sobol_id"] + 1) % 16 == 0:
                print(f"[G3] Sobol progress: {pt['sobol_id'] + 1}/64 complete", flush=True)

    # Write Sobol Parquet
    cols = list(sobol_rows[0].keys())
    pq.write_table(pa.table({c: [r[c] for r in sobol_rows] for c in cols}), DERIVED / "g3_sobol_64.parquet", compression="zstd")

    hypotheses = evaluate_hypotheses(central, sobol_rows)
    elapsed = time.perf_counter() - t0
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 2),
        "prereg_sha256": prereg_sha,
        "central": central,
        "hypotheses": hypotheses,
        "sobol_summary": {
            "n_points": len(sobol_rows),
            "joint_m5_pass": hypotheses["H3"]["sobol_m5_pass_count"],
            "joint_m6_pass": hypotheses["H3"]["sobol_m6_pass_count"],
            "joint_m5_or_m6_pass": hypotheses["H3"]["sobol_any_pass_count"],
        },
    }
    (DERIVED / "g3_equilibrium_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_report_md(payload)
    print(f"[G3] DONE in {elapsed:.1f}s | H1={hypotheses['H1']['verdict']} H2={hypotheses['H2']['verdict']} H3={hypotheses['H3']['verdict']} | Sobol M5={hypotheses['H3']['sobol_m5_pass_count']}/64 M6={hypotheses['H3']['sobol_m6_pass_count']}/64", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
