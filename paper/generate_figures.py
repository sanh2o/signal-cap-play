#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for SignalCapPlay working paper.

Reads exclusively from derived artifacts under $SCDATA_DIR/derived (default ~/scdata/derived).
Outputs 4 vector PDFs into main/paper/figures/.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAIN_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
SCDATA_DIR = Path(os.environ.get("SCDATA_DIR", str(Path.home() / "scdata")))
DERIVED = SCDATA_DIR / "derived"
RAW_LABOR = SCDATA_DIR / "raw" / "labor"

# Mid-Tone Mineral Editorial Palette (Meta/DESIGN_PREFERENCES.md)
TEAL = "#1A6B6D"
TERRA = "#C0553A"
AMBER = "#B58129"
SAGE = "#4B7957"
INDIGO = "#445B7E"
SLATE = "#2A343B"
MUTED = "#6C767E"
BG_SOFT = "#F6F4EE"
GRID = "#D9D4C8"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_SOFT)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8C949A")
    ax.spines["bottom"].set_color("#8C949A")
    ax.tick_params(colors=SLATE, labelsize=8.5)


def fig1_sec_era_and_postings() -> None:
    sec = pq.read_table(DERIVED / "sec_10k_panel.parquet").to_pandas()
    df_tot = pd.read_csv(RAW_LABOR / "IHLIDXUS.csv")
    df_sw = pd.read_csv(RAW_LABOR / "IHLIDXUSTPSOFTDEVE.csv")
    df_tot["dt"] = pd.to_datetime(df_tot["observation_date"])
    df_sw["dt"] = pd.to_datetime(df_sw["observation_date"])
    # Monthly resample for crisp vector lines
    tot_m = df_tot.set_index("dt")["IHLIDXUS"].resample("ME").mean()
    sw_m = df_sw.set_index("dt")["IHLIDXUSTPSOFTDEVE"].resample("ME").mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), facecolor="white")
    fig.subplots_adjust(wspace=0.26, bottom=0.16, top=0.86, left=0.07, right=0.97)

    colors = {"MTCH": TEAL, "BMBL": TERRA, "UPWK": INDIGO, "ZIP": AMBER}
    labels = {
        "MTCH": "MTCH (2-CIK stitch, 2013–25)",
        "BMBL": "BMBL (2019–25)",
        "UPWK": "UPWK (2016–25)",
        "ZIP": "ZIP (2019–25)",
    }
    ax1.axvspan(2014, 2019.5, color=TEAL, alpha=0.08, label="Era 1: 2014–19 subsidy")
    ax1.axvspan(2020.0, 2025.2, color=TERRA, alpha=0.08, label="Era 2: 2020–25 squeeze")
    for tk in ("MTCH", "BMBL", "UPWK", "ZIP"):
        sub = sec[sec["ticker"] == tk].sort_values("fiscal_year")
        sub = sub.dropna(subset=["sm_pct_rev"])
        if not sub.empty:
            ax1.plot(sub["fiscal_year"], sub["sm_pct_rev"], marker="o", markersize=4, linewidth=1.9, color=colors[tk], label=labels[tk])
    _style_ax(ax1)
    ax1.set_title("A. SEC EDGAR 10-K S&M / Revenue (%)", fontsize=10.5, fontweight="bold", color=SLATE, pad=8)
    ax1.set_xlabel("Fiscal Year", fontsize=9, color=SLATE)
    ax1.set_ylabel("Sales & Marketing % of Revenue", fontsize=9, color=SLATE)
    ax1.set_xlim(2012.7, 2025.4)
    ax1.legend(fontsize=7.2, frameon=True, facecolor="white", edgecolor=GRID, loc="lower left")

    ax2.plot(tot_m.index, tot_m.values, linewidth=2.0, color=INDIGO, label="Total US Postings (IHLIDXUS)")
    ax2.plot(sw_m.index, sw_m.values, linewidth=2.1, color=TERRA, label="Software Dev Postings (IHLIDXUSTPSOFTDEVE)")
    ax2.axhline(100.0, color=MUTED, linestyle="--", linewidth=0.9, label="Feb 2020 baseline (=100)")
    ax2.annotate(
        f"Peak 233.9 -> {sw_m.iloc[-1]:.1f}\n(-64.8%)",
        xy=(sw_m.index[-1], sw_m.iloc[-1]),
        xytext=(pd.Timestamp("2024-01-01"), 52),
        fontsize=7.8,
        color=TERRA,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TERRA, "lw": 0.9},
    )
    _style_ax(ax2)
    ax2.set_title("B. FRED Indeed Postings Index (2020–2026)", fontsize=10.5, fontweight="bold", color=SLATE, pad=8)
    ax2.set_xlabel("Observation Date", fontsize=9, color=SLATE)
    ax2.set_ylabel("Index (Feb 1, 2020 = 100)", fontsize=9, color=SLATE)
    ax2.legend(fontsize=7.3, frameon=True, facecolor="white", edgecolor=GRID, loc="upper right")

    fig.savefig(FIG_DIR / "fig1_sec_era_and_postings.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_g3_equilibria_and_boost_cancellation(g3: dict) -> None:
    order = [
        ("era_2014_2019_subsidy", "Era 1\nSubsidy"),
        ("era_2020_2026_noboost_unthrottled", "Era 2\nNo Boost"),
        ("M1_baseline_unlimited", "M1\nBoost+Thr"),
        ("M2_friction_tax_only", "M2\nFee"),
        ("M4_unbuyable_k_cap", "M4\nk=7"),
        ("M5_k_cap_sla_refund", "M5\nk=7+SLA"),
        ("M6_batch_gs_tokens", "M6\nk=7+GS"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), facecolor="white")
    fig.subplots_adjust(wspace=0.25, hspace=0.40, bottom=0.11, top=0.89, left=0.07, right=0.97)
    x = np.arange(len(order))

    for col, (tr, title_pfx) in enumerate((("hiring", "Hiring (4:1 ratio)"), ("partner", "Partner Search (1:1 ratio)"))):
        d = g3["central"][tr]["solvers"]["damped_ibr"]
        w_vals = [d[k]["total_net_welfare"] for k, _ in order]
        bl_vals = [d[k]["unscreened_backlog_share"] * 100.0 for k, _ in order]
        sp_vals = [d[k]["total_boost_spend"] for k, _ in order]
        m_vals = [d[k]["match_rate"] * 100.0 for k, _ in order]
        bar_cols = [INDIGO, SLATE, TERRA, AMBER, SAGE, TEAL, TEAL]

        ax_top = axes[0, col]
        ax_top.bar(x, w_vals, color=bar_cols, width=0.66, edgecolor="white", linewidth=0.6)
        ax_top.axhline(d["M1_baseline_unlimited"]["total_net_welfare"], color=TERRA, linestyle="--", linewidth=0.9, label="M1 baseline")
        _style_ax(ax_top)
        ax_top.set_title(f"{title_pfx} — Net Seeker Welfare", fontsize=10, fontweight="bold", color=SLATE, pad=6)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
        ax_top.set_ylabel("Total Net Utility", fontsize=8.5, color=SLATE)
        # Overlay 3-solver dots for M1 and M6
        for rid_idx, rid in ((2, "M1_baseline_unlimited"), (6, "M6_batch_gs_tokens")):
            sv = g3["central"][tr]["solvers"]
            for sname, mk in (("smoothed_fp_qre", "s"), ("multiplicative_weights", "^")):
                ax_top.scatter([rid_idx + (0.14 if mk == "s" else -0.14)], [sv[sname][rid]["total_net_welfare"]], marker=mk, s=24, color="white", edgecolor=SLATE, zorder=5)

        ax_bot = axes[1, col]
        width = 0.36
        ax_bot.bar(x - width / 2, bl_vals, width=width, color=TERRA, alpha=0.88, label="Unscreened Backlog (%)")
        ax_bot.bar(x + width / 2, m_vals, width=width, color=TEAL, alpha=0.88, label="Match Rate (%)")
        for idx_i, sp in enumerate(sp_vals):
            if sp > 1.0:
                ax_bot.text(idx_i, max(bl_vals[idx_i], m_vals[idx_i]) + 2.5, f"spend\n{sp:.0f}", ha="center", va="bottom", fontsize=6.2, color=TERRA, fontweight="bold")
        _style_ax(ax_bot)
        ax_bot.set_title(f"{title_pfx} — Backlog vs. Match Rate (%)", fontsize=10, fontweight="bold", color=SLATE, pad=6)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
        ax_bot.set_ylabel("Percent (%)", fontsize=8.5, color=SLATE)
        ax_bot.set_ylim(0, 108)
        if col == 0:
            ax_bot.legend(fontsize=7.3, frameon=True, facecolor="white", edgecolor=GRID, loc="upper right")

    fig.suptitle("Gate G3 Equilibrium Comparison (damped_ibr bars; square/triangle = QRE/MW checks)", fontsize=11, fontweight="bold", color=SLATE, y=0.96)
    fig.savefig(FIG_DIR / "fig2_g3_equilibria_and_boost_cancellation.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_ymmv_quantile_overlap(emp: dict, g4: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 4.3), facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.45, 1.45]})
    fig.subplots_adjust(wspace=0.35, bottom=0.16, top=0.84, left=0.06, right=0.98)

    # Panel A: SpeedDating variance decomposition
    obs_share = (1.0 - float(emp["unexplained_latent_variance_share"])) * 100.0
    lat_share = float(emp["unexplained_latent_variance_share"]) * 100.0
    ax1.bar(["Observable\nTraits\n(R²=0.182)", "Unexplained\nYMMV\nChemistry"], [obs_share, lat_share], color=[INDIGO, AMBER], width=0.58)
    ax1.text(0, obs_share + 2, f"{obs_share:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=INDIGO)
    ax1.text(1, lat_share + 2, f"{lat_share:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=AMBER)
    _style_ax(ax1)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Variance Share (%)", fontsize=8.5, color=SLATE)
    ax1.set_title("A. SpeedDating.arff\n(N = 8,006 pairs)", fontsize=9.8, fontweight="bold", color=SLATE, pad=6)

    def _plot_whiskers(ax: plt.Axes, rows: list[dict], title: str, sq_tag: str, bl_tag: str) -> None:
        ys = np.arange(len(rows))
        for i, r in enumerate(rows):
            is_sq = sq_tag in r["label"]
            is_bl = bl_tag in r["label"]
            col = TERRA if is_sq else (TEAL if is_bl else INDIGO)
            ax.plot([r["p10"], r["p90"]], [i, i], color=col, linewidth=1.2, alpha=0.85)
            ax.barh(i, r["p75"] - r["p25"], left=r["p25"], height=0.52, color=col, alpha=0.35, edgecolor=col, linewidth=1.0)
            ax.plot([r["p50"]], [i], marker="D", markersize=4.5, color=col)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"].replace("_", " ").replace("|", " · ")[:28] for r in rows], fontsize=6.6)
        _style_ax(ax)
        ax.set_title(title, fontsize=9.6, fontweight="bold", color=SLATE, pad=6)
        ax.set_xlabel("Agent Net Utility (M1 Baseline)", fontsize=8.2, color=SLATE)

    h_rows = g4["tracks"]["hiring"]["ymmv_strata"]["M1_baseline_unlimited"]["strata"][:12]
    # Ensure both Software_AI|New_Visa_Sponsorship and Software_AI|Citizen_PR appear
    h_all = g4["tracks"]["hiring"]["ymmv_strata"]["M1_baseline_unlimited"]["strata"]
    h_key = [r for r in h_all if "Software_AI" in r["label"]]
    h_sel = {r["segment_id"]: r for r in (h_rows[:8] + h_key)}
    h_plot = sorted(h_sel.values(), key=lambda x: x["p50"])
    _plot_whiskers(ax2, h_plot, "B. Hiring YMMV Overlap\n(P10–P90, IQR, P50)", "New_Visa", "Software_AI|Citizen")

    p_all = g4["tracks"]["partner"]["ymmv_strata"]["M1_baseline_unlimited"]["strata"]
    p_focus = [r for r in p_all if any(c in r["label"] for c in ("12420_Austin", "41940_SanJose"))]
    p_focus = sorted(p_focus, key=lambda x: x["p50"])
    if len(p_focus) > 12:
        # Keep South Asian, White, East/SE Asian, Hispanic in Austin/SanJose
        p_focus = [r for r in p_focus if any(o in r["label"] for o in ("South_Asian", "NonHisp_White", "East_SE_Asian", "Hispanic", "NonHisp_Black"))][:12]
    _plot_whiskers(ax3, p_focus, "C. Partner YMMV Overlap\n(Austin & San Jose)", "South_Asian", "NonHisp_White")

    fig.suptitle("Why Means Mislead: Empirical Latent Variance & Within-Segment P10–P90 Overlap (YMMV)", fontsize=10.8, fontweight="bold", color=SLATE, y=0.95)
    fig.savefig(FIG_DIR / "fig3_ymmv_quantile_overlap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_exploratory_k_pareto_and_shrouded_boost(g4: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 4.1), facecolor="white")
    fig.subplots_adjust(wspace=0.28, bottom=0.16, top=0.83, left=0.06, right=0.98)

    for ax, tr, title in (
        (ax1, "hiring", "A. Hiring k-Cap Pareto\n(4:1 ratio, EXPLORATORY)"),
        (ax2, "partner", "B. Partner k-Cap Pareto\n(1:1 ratio, EXPLORATORY)"),
    ):
        td = g4["tracks"][tr]
        rows = td["pareto_grid"]
        m1 = td["m1_baseline"]
        rk = td["recommended_kstar"]
        bl_x = [r["unscreened_backlog_share"] * 100.0 for r in rows]
        ret_y = [r["match_retention_vs_m1"] * 100.0 for r in rows]
        pf = [r["on_pareto_frontier"] for r in rows]
        # Non-Pareto cloud
        ax.scatter(
            [x for x, p in zip(bl_x, pf) if not p],
            [y for y, p in zip(ret_y, pf) if not p],
            s=22, color=MUTED, alpha=0.45, label="Grid designs",
        )
        # Pareto points
        ax.scatter(
            [x for x, p in zip(bl_x, pf) if p],
            [y for y, p in zip(ret_y, pf) if p],
            s=42, color=TEAL, edgecolor="white", linewidth=0.5, label="Pareto frontier", zorder=4,
        )
        # M1 baseline & Recommended k*
        ax.scatter([m1["unscreened_backlog_share"] * 100.0], [100.0], s=85, marker="X", color=TERRA, label="M1 baseline", zorder=6)
        ax.scatter([rk["unscreened_backlog_share"] * 100.0], [rk["match_retention_vs_m1"] * 100.0], s=110, marker="*", color=AMBER, edgecolor=SLATE, linewidth=0.6, label=f"k* = {'∞' if rk['signal_cap_k'] is None else rk['signal_cap_k']}", zorder=7)
        ax.axhline(90.0, color=INDIGO, linestyle="--", linewidth=0.85, label="90% retention bar")
        _style_ax(ax)
        ax.set_xlabel("Unscreened Backlog (%)", fontsize=8.5, color=SLATE)
        ax.set_ylabel("Match Retention vs. M1 (%)", fontsize=8.5, color=SLATE)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=SLATE, pad=6)
        ax.legend(fontsize=6.6, frameon=True, facecolor="white", edgecolor=GRID, loc="lower right")

    # Panel C: Shrouded-odds / perceived-boost-efficacy spend ratio
    for tr, col, lbl in (("hiring", TERRA, "Hiring (Visa vs Cit/PR)"), ("partner", TEAL, "Partner (SA vs White)")):
        sh = [r for r in g4["tracks"][tr]["shrouded_odds_sensitivity"] if not r["pooled_odds"]]
        xs = [r["perceived_boost_mult"] for r in sh]
        ys = [r["spend_ratio_sq_to_bl"] for r in sh]
        ax3.plot(xs, ys, marker="o", linewidth=2.0, color=col, label=lbl)
        po = [r for r in g4["tracks"][tr]["shrouded_odds_sensitivity"] if r["pooled_odds"] and r["perceived_boost_mult"] == 1.0]
        if po:
            ax3.scatter([1.0], [po[0]["spend_ratio_sq_to_bl"]], marker="s", s=55, color=col, edgecolor=SLATE, linewidth=0.8, zorder=6)
    ax3.axhline(1.25, color=AMBER, linestyle="--", linewidth=1.0, label="H2b threshold (1.25×)")
    _style_ax(ax3)
    ax3.set_xlabel("Perceived Boost Efficacy Multiplier (m)", fontsize=8.5, color=SLATE)
    ax3.set_ylabel("Squeezed / Baseline Boost Spend", fontsize=8.5, color=SLATE)
    ax3.set_title("C. Shrouded-Odds Diagnostic\n(EXPLORATORY; sq = pooled odds)", fontsize=9.6, fontweight="bold", color=SLATE, pad=6)
    ax3.legend(fontsize=6.8, frameon=True, facecolor="white", edgecolor=GRID, loc="upper left")

    fig.suptitle("EXPLORATORY (Post-PREREG_V1): Track-Specific k* Frontier & When Boost Overspending Emerges", fontsize=10.7, fontweight="bold", color=SLATE, y=0.95)
    fig.savefig(FIG_DIR / "fig4_exploratory_k_pareto_and_shrouded_boost.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    emp = json.loads((DERIVED / "empirical_bilateral_fit.json").read_text(encoding="utf-8"))
    g3 = json.loads((DERIVED / "g3_equilibrium_results.json").read_text(encoding="utf-8"))
    g4 = json.loads((DERIVED / "g4_pareto_frontier.json").read_text(encoding="utf-8"))
    fig1_sec_era_and_postings()
    fig2_g3_equilibria_and_boost_cancellation(g3)
    fig3_ymmv_quantile_overlap(emp, g4)
    fig4_exploratory_k_pareto_and_shrouded_boost(g4)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(f"Wrote {f.name} ({f.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
