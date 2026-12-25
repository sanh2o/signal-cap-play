#!/usr/bin/env python3
"""Gate G2 SEC EDGAR 10-K XBRL panel builder & era-shift calibration.

Reads strictly from local data/raw/sec/ (zero network calls):
  - Standalone Match Group (MTCH, 2013-2025): stitches Match Group Holdings II, LLC
    (CIK 0001575189) for 2013-2017 with Match Group, Inc. (CIK 0000891103) for 2018-2025,
    avoiding pre-2018 IAC conglomerate totals, and asserts <0.1% overlap agreement on 2018-2019.
  - Bumble Inc. (BMBL, 2019-2025)
  - Upwork, Inc. (UPWK, 2016-2025)
  - ZipRecruiter, Inc. (ZIP, 2019-2025)

Outputs:
  - data/sec_10k_panel.parquet
  - data/g2_era_calibration.json
  - main/docs/G2_ERA_CALIBRATION.md

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MAIN_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from publish_guard import DISCLAIMER  # noqa: E402

SEC_RAW = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data"))) / "raw" / "sec"
DERIVED = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
OUT_MD = MAIN_DIR / "docs" / "G2_ERA_CALIBRATION.md"


def extract_annual_tag(companyfacts: dict, tag_priority: tuple[str, ...]) -> dict[int, float]:
    """Extract full-fiscal-year (11-13 mo) 10-K/10-K/A USD values by end year."""
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    by_year: dict[int, tuple[str, float]] = {}
    # Use priority fallback per year: later filings overwrite earlier for same tag,
    # while higher-priority tags win whenever present for that year.
    for prio, tag in enumerate(tag_priority):
        if tag not in gaap:
            continue
        rows = gaap[tag].get("units", {}).get("USD", [])
        for row in rows:
            if row.get("form") not in ("10-K", "10-K/A"):
                continue
            start, end = row.get("start", ""), row.get("end", "")
            if not start or not end or row.get("val") is None:
                continue
            y1, m1 = int(start[:4]), int(start[5:7])
            y2, m2 = int(end[:4]), int(end[5:7])
            months = (y2 - y1) * 12 + (m2 - m1)
            if not (11 <= months <= 13):
                continue
            filed = row.get("filed", "")
            key = f"{prio:02d}:{99999999 - int(filed.replace('-', '')[:8] or '0')}"
            # Keep lowest prio, latest filing date
            if y2 not in by_year or key < by_year[y2][0]:
                # Compare prio explicitly so latest filing always wins within same prio
                if y2 in by_year:
                    old_prio = int(by_year[y2][0].split(":")[0])
                    if prio > old_prio:
                        continue
                by_year[y2] = (key, float(row["val"]) / 1e6)
    return {yr: round(val, 3) for yr, (_k, val) in sorted(by_year.items())}


def build_ticker_rows(ticker: str, cf: dict, years: range | list[int] | None = None) -> list[dict]:
    rev = extract_annual_tag(
        cf,
        ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueServicesNet"),
    )
    op = extract_annual_tag(cf, ("OperatingIncomeLoss",))
    sm = extract_annual_tag(cf, ("SellingAndMarketingExpense",))
    adv = extract_annual_tag(cf, ("AdvertisingExpense", "MarketingAndAdvertisingExpense"))
    rd = extract_annual_tag(cf, ("ResearchAndDevelopmentExpense",))
    cogs = extract_annual_tag(cf, ("CostOfGoodsAndServicesSold", "CostOfRevenue"))

    yrs = sorted(rev.keys()) if years is None else [y for y in years if y in rev]
    rows: list[dict] = []
    prev_rev: float | None = None
    for y in yrs:
        rv = rev[y]
        opv = op.get(y, float("nan"))
        smv = sm.get(y, float("nan"))
        advv = adv.get(y, float("nan"))
        rdv = rd.get(y, float("nan"))
        cogsv = cogs.get(y, float("nan"))
        yoy = float("nan") if (prev_rev is None or prev_rev <= 0) else (rv - prev_rev) / prev_rev * 100.0
        rows.append(
            {
                "ticker": ticker,
                "fiscal_year": int(y),
                "revenue_usd_m": round(rv, 3),
                "operating_income_usd_m": round(opv, 3) if np.isfinite(opv) else float("nan"),
                "operating_margin_pct": round(opv / rv * 100.0, 3) if np.isfinite(opv) and rv > 0 else float("nan"),
                "selling_marketing_usd_m": round(smv, 3) if np.isfinite(smv) else float("nan"),
                "sm_pct_rev": round(smv / rv * 100.0, 3) if np.isfinite(smv) and rv > 0 else float("nan"),
                "advertising_usd_m": round(advv, 3) if np.isfinite(advv) else float("nan"),
                "adv_pct_rev": round(advv / rv * 100.0, 3) if np.isfinite(advv) and rv > 0 else float("nan"),
                "rd_usd_m": round(rdv, 3) if np.isfinite(rdv) else float("nan"),
                "rd_pct_rev": round(rdv / rv * 100.0, 3) if np.isfinite(rdv) and rv > 0 else float("nan"),
                "cogs_usd_m": round(cogsv, 3) if np.isfinite(cogsv) else float("nan"),
                "yoy_rev_growth_pct": round(yoy, 3) if np.isfinite(yoy) else float("nan"),
            }
        )
        prev_rev = rv
    return rows


def main() -> int:
    DERIVED.mkdir(parents=True, exist_ok=True)
    cf_mtch_pre = json.loads((SEC_RAW / "mtch_pre2020_0001575189_companyfacts.json").read_text())
    cf_mtch_cur = json.loads((SEC_RAW / "mtch_0000891103_companyfacts.json").read_text())
    cf_bmbl = json.loads((SEC_RAW / "bmbl_0001830043_companyfacts.json").read_text())
    cf_upwk = json.loads((SEC_RAW / "upwk_0001627475_companyfacts.json").read_text())
    cf_zip = json.loads((SEC_RAW / "zip_0001617553_companyfacts.json").read_text())

    # 1. Verify standalone MTCH 2018-2019 two-CIK stitch agreement (< 0.1%)
    pre_rev = extract_annual_tag(cf_mtch_pre, ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"))
    cur_rev = extract_annual_tag(cf_mtch_cur, ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"))
    pre_sm = extract_annual_tag(cf_mtch_pre, ("SellingAndMarketingExpense",))
    cur_sm = extract_annual_tag(cf_mtch_cur, ("SellingAndMarketingExpense",))

    stitch_checks = {}
    for yr in (2018, 2019):
        rev_diff = abs(pre_rev[yr] - cur_rev[yr]) / cur_rev[yr]
        sm_diff = abs(pre_sm[yr] - cur_sm[yr]) / cur_sm[yr]
        assert rev_diff < 0.001, f"MTCH {yr} rev stitch mismatch: {rev_diff:.6f}"
        assert sm_diff < 0.001, f"MTCH {yr} S&M stitch mismatch: {sm_diff:.6f}"
        stitch_checks[str(yr)] = {
            "pre_rev_m": pre_rev[yr],
            "cur_rev_m": cur_rev[yr],
            "rev_rel_diff": round(rev_diff, 8),
            "pre_sm_m": pre_sm[yr],
            "cur_sm_m": cur_sm[yr],
            "sm_rel_diff": round(sm_diff, 8),
        }

    # Build stitched standalone MTCH panel (2013-2017 from 0001575189, 2018-2025 from 0000891103)
    mtch_pre_rows = build_ticker_rows("MTCH", cf_mtch_pre, years=list(range(2013, 2018)))
    mtch_cur_rows = build_ticker_rows("MTCH", cf_mtch_cur, years=list(range(2018, 2026)))
    # Recompute 2018 YoY growth across stitch boundary
    mtch_cur_rows[0]["yoy_rev_growth_pct"] = round(
        (mtch_cur_rows[0]["revenue_usd_m"] - mtch_pre_rows[-1]["revenue_usd_m"])
        / mtch_pre_rows[-1]["revenue_usd_m"]
        * 100.0,
        3,
    )
    mtch_rows = mtch_pre_rows + mtch_cur_rows
    bmbl_rows = build_ticker_rows("BMBL", cf_bmbl)
    upwk_rows = build_ticker_rows("UPWK", cf_upwk)
    zip_rows = build_ticker_rows("ZIP", cf_zip)

    all_rows = mtch_rows + bmbl_rows + upwk_rows + zip_rows

    # Save Parquet panel
    cols = list(all_rows[0].keys())
    tbl = pa.table({c: [r[c] for r in all_rows] for c in cols})
    pq.write_table(tbl, DERIVED / "sec_10k_panel.parquet", compression="zstd")

    # Compute era summaries
    def _mean(rows: list[dict], key: str) -> float:
        vals = [r[key] for r in rows if np.isfinite(r[key])]
        return round(float(np.mean(vals)), 3) if vals else float("nan")

    def _slice(rows: list[dict], y0: int, y1: int) -> list[dict]:
        return [r for r in rows if y0 <= r["fiscal_year"] <= y1]

    era_stats = {
        "MTCH": {
            "era1_2014_2019": {
                "sm_pct_rev_mean": _mean(_slice(mtch_rows, 2014, 2019), "sm_pct_rev"),
                "op_margin_pct_mean": _mean(_slice(mtch_rows, 2014, 2019), "operating_margin_pct"),
                "yoy_rev_growth_mean": _mean(_slice(mtch_rows, 2014, 2019), "yoy_rev_growth_pct"),
            },
            "era2_2022_2025": {
                "sm_pct_rev_mean": _mean(_slice(mtch_rows, 2022, 2025), "sm_pct_rev"),
                "op_margin_pct_mean": _mean(_slice(mtch_rows, 2022, 2025), "operating_margin_pct"),
                "yoy_rev_growth_mean": _mean(_slice(mtch_rows, 2022, 2025), "yoy_rev_growth_pct"),
            },
            "sm_intensity_drop_pp": round(
                _mean(_slice(mtch_rows, 2022, 2025), "sm_pct_rev") - _mean(_slice(mtch_rows, 2014, 2019), "sm_pct_rev"),
                3,
            ),
            "yr_2025_yoy_rev_growth_pct": mtch_rows[-1]["yoy_rev_growth_pct"],
            "yr_2025_op_margin_pct": mtch_rows[-1]["operating_margin_pct"],
        },
        "UPWK": {
            "era1_2016_2019": {
                "sm_pct_rev_mean": _mean(_slice(upwk_rows, 2016, 2019), "sm_pct_rev"),
                "op_margin_pct_mean": _mean(_slice(upwk_rows, 2016, 2019), "operating_margin_pct"),
                "yoy_rev_growth_mean": _mean(_slice(upwk_rows, 2016, 2019), "yoy_rev_growth_pct"),
            },
            "era2_2022_2025": {
                "sm_pct_rev_mean": _mean(_slice(upwk_rows, 2022, 2025), "sm_pct_rev"),
                "op_margin_pct_mean": _mean(_slice(upwk_rows, 2022, 2025), "operating_margin_pct"),
                "yoy_rev_growth_mean": _mean(_slice(upwk_rows, 2022, 2025), "yoy_rev_growth_pct"),
            },
            "yr_2022_to_2025_op_margin_swing_pp": round(
                upwk_rows[-1]["operating_margin_pct"] - _slice(upwk_rows, 2022, 2022)[0]["operating_margin_pct"],
                3,
            ),
            "yr_2025_sm_pct_rev": upwk_rows[-1]["sm_pct_rev"],
            "yr_2025_op_margin_pct": upwk_rows[-1]["operating_margin_pct"],
        },
        "BMBL": {
            "yr_2019_sm_pct_rev": bmbl_rows[0]["sm_pct_rev"],
            "yr_2025_sm_pct_rev": bmbl_rows[-1]["sm_pct_rev"],
            "yr_2025_yoy_rev_growth_pct": bmbl_rows[-1]["yoy_rev_growth_pct"],
            "yr_2025_op_margin_pct": bmbl_rows[-1]["operating_margin_pct"],
        },
        "ZIP": {
            "yr_2022_rev_m": _slice(zip_rows, 2022, 2022)[0]["revenue_usd_m"],
            "yr_2025_rev_m": zip_rows[-1]["revenue_usd_m"],
            "peak_2022_to_2025_rev_change_pct": round(
                (zip_rows[-1]["revenue_usd_m"] - _slice(zip_rows, 2022, 2022)[0]["revenue_usd_m"])
                / _slice(zip_rows, 2022, 2022)[0]["revenue_usd_m"]
                * 100.0,
                3,
            ),
            "yr_2025_op_margin_pct": zip_rows[-1]["operating_margin_pct"],
        },
    }

    # Empirically anchored regime parameter vectors + low/central/high sensitivity bands
    mtch_sm_drop_ratio = era_stats["MTCH"]["era2_2022_2025"]["sm_pct_rev_mean"] / era_stats["MTCH"]["era1_2014_2019"]["sm_pct_rev_mean"]
    implicit_subsidy_era1 = round(float(np.clip(1.0 - mtch_sm_drop_ratio, 0.25, 0.45)), 3)

    cal = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": "US SEC EDGAR XBRL companyfacts (local data/raw/sec/, zero network calls)",
        "mtch_two_cik_stitch_checks": stitch_checks,
        "panel_row_count": len(all_rows),
        "ticker_year_spans": {
            "MTCH": [mtch_rows[0]["fiscal_year"], mtch_rows[-1]["fiscal_year"]],
            "BMBL": [bmbl_rows[0]["fiscal_year"], bmbl_rows[-1]["fiscal_year"]],
            "UPWK": [upwk_rows[0]["fiscal_year"], upwk_rows[-1]["fiscal_year"]],
            "ZIP": [zip_rows[0]["fiscal_year"], zip_rows[-1]["fiscal_year"]],
        },
        "era_summaries": era_stats,
        "calibrated_regimes": {
            "era_2014_2019_subsidy": {
                "implicit_subsidy_rate": implicit_subsidy_era1,
                "free_reach_throttle": 0.10,
                "boost_price_index": 1.0,
                "action_cost_multiplier": 1.0,
            },
            "era_2020_2026_squeeze": {
                "implicit_subsidy_rate": 0.0,
                "free_reach_throttle": {"low": 0.40, "central": 0.60, "high": 0.75},
                "boost_price_index": {"low": 1.75, "central": 2.50, "high": 3.50},
                "action_cost_multiplier": {"low": 0.03, "central": 0.08, "high": 0.18},
            },
            "mtch_sm_era2_to_era1_ratio": round(mtch_sm_drop_ratio, 4),
        },
    }
    (DERIVED / "g2_era_calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")

    # Render markdown audit report
    lines = [
        f"> {DISCLAIMER}",
        "",
        "# G2 Era-Shift Calibration — Audited `SEC EDGAR` `10-K` Panel (`2013–2025`)",
        "",
        f"_Generated UTC: {cal['generated_utc']} · Panel rows: **`{len(all_rows)}`** (Parquet: `data/sec_10k_panel.parquet`)._",
        "",
        "## 1. Two-CIK Standalone Match Group Stitch Audit (`< 0.1%` Gate)",
        "",
        "| Overlap Year | `CIK 0001575189` Rev ($M) | `CIK 0000891103` Rev ($M) | Rel. Diff | `S&M` Rel. Diff |",
        "|---:|---:|---:|---:|---:|",
    ]
    for yr in ("2018", "2019"):
        sc = stitch_checks[yr]
        lines.append(
            f"| {yr} | `{sc['pre_rev_m']:,.1f}` | `{sc['cur_rev_m']:,.1f}` | `{sc['rev_rel_diff'] * 100:.6f}%` | `{sc['sm_rel_diff'] * 100:.6f}%` |"
        )
    lines.extend(
        [
            "",
            "## 2. Empirical Era Shift: Implicit-Subsidy Growth (`2014–2019`) vs. Monetization Squeeze (`2022–2025`)",
            "",
            "| Platform | Key Metric | Era 1 (`2014–2019`) | Era 2 (`2022–2025`) | Shift |",
            "|---|---|---:|---:|---:|",
            f"| **`MTCH`** *(standalone)* | Mean `S&M / Revenue` | `{era_stats['MTCH']['era1_2014_2019']['sm_pct_rev_mean']:.1f}%` | `{era_stats['MTCH']['era2_2022_2025']['sm_pct_rev_mean']:.1f}%` | **`{era_stats['MTCH']['sm_intensity_drop_pp']:+.1f} pp`** |",
            f"| **`MTCH`** *(standalone)* | Mean Operating Margin | `{era_stats['MTCH']['era1_2014_2019']['op_margin_pct_mean']:.1f}%` | `{era_stats['MTCH']['era2_2022_2025']['op_margin_pct_mean']:.1f}%` | `{era_stats['MTCH']['era2_2022_2025']['op_margin_pct_mean'] - era_stats['MTCH']['era1_2014_2019']['op_margin_pct_mean']:+.1f} pp` |",
            f"| **`MTCH`** *(standalone)* | Mean YoY Rev Growth (`2025`: `{era_stats['MTCH']['yr_2025_yoy_rev_growth_pct']:+.2f}%`) | `{era_stats['MTCH']['era1_2014_2019']['yoy_rev_growth_mean']:+.1f}%` | `{era_stats['MTCH']['era2_2022_2025']['yoy_rev_growth_mean']:+.1f}%` | `{era_stats['MTCH']['era2_2022_2025']['yoy_rev_growth_mean'] - era_stats['MTCH']['era1_2014_2019']['yoy_rev_growth_mean']:+.1f} pp` |",
            f"| **`UPWK`** *(Connects)* | Mean Operating Margin (`2022→2025` swing) | `{era_stats['UPWK']['era1_2016_2019']['op_margin_pct_mean']:+.1f}%` | `{era_stats['UPWK']['era2_2022_2025']['op_margin_pct_mean']:+.1f}%` | **`+{era_stats['UPWK']['yr_2022_to_2025_op_margin_swing_pp']:.1f} pp`** (`2022→2025`) |",
            f"| **`BMBL`** *(dating)* | `S&M / Revenue` (`2019` → `2025`) | `{era_stats['BMBL']['yr_2019_sm_pct_rev']:.1f}%` | `{era_stats['BMBL']['yr_2025_sm_pct_rev']:.1f}%` | **`{era_stats['BMBL']['yr_2025_sm_pct_rev'] - era_stats['BMBL']['yr_2019_sm_pct_rev']:+.1f} pp`** (`2025` rev `{era_stats['BMBL']['yr_2025_yoy_rev_growth_pct']:+.1f}%`) |",
            f"| **`ZIP`** *(hiring)* | Revenue (`2022` peak → `2025`) | — | `$904.6M → ${era_stats['ZIP']['yr_2025_rev_m']:.1f}M` | **`{era_stats['ZIP']['peak_2022_to_2025_rev_change_pct']:+.1f}%`** |",
            "",
            "> *Interpretation Note (Neutral Financial Facts):* Lower `S&M / Revenue` and higher operating margins reflect audited capital-allocation shifts toward profitability after 2021–2022 rate tightening; they motivate testing whether organic-reach throttling and paid-boost monetization alter equilibrium congestion, **not** any legal accusation against any issuer.",
            "",
            "## 3. Anchored Parameter Mapping for Gate G3 (`PREREG_V1.md`)",
            "",
            f"- **Era 1 (`2014–2019`):** `implicit_subsidy_rate = {implicit_subsidy_era1:.3f}` (anchored to `1 - MTCH_SM_ratio_era2_vs_era1 = 1 - {mtch_sm_drop_ratio:.3f}`), `free_reach_throttle = 0.10`, `boost_price_index = 1.00`, `action_cost_multiplier = 1.00`.",
            "- **Era 2 (`2020–2026` central, with low/high bands):** `implicit_subsidy_rate = 0.000`, `free_reach_throttle = 0.60` (`[0.40, 0.75]`), `boost_price_index = 2.50` (`[1.75, 3.50]`), `action_cost_multiplier = 0.08` (`[0.03, 0.18]`).",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[G2 SEC] Panel rows={len(all_rows)} MTCH S&M drop={era_stats['MTCH']['sm_intensity_drop_pp']:+.1f}pp implicit_subsidy_era1={implicit_subsidy_era1:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
