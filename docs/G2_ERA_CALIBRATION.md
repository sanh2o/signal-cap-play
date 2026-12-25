> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# G2 Era-Shift Calibration — Audited `SEC EDGAR` `10-K` Panel (`2013–2025`)

_Generated UTC: 2026-12-25T03:40:20.970280+00:00 · Panel rows: **`37`** (Parquet: `data/sec_10k_panel.parquet`)._

## 1. Two-CIK Standalone Match Group Stitch Audit (`< 0.1%` Gate)

| Overlap Year | `CIK 0001575189` Rev ($M) | `CIK 0000891103` Rev ($M) | Rel. Diff | `S&M` Rel. Diff |
|---:|---:|---:|---:|---:|
| 2018 | `1,729.8` | `1,729.8` | `0.000000%` | `0.000000%` |
| 2019 | `2,051.3` | `2,051.3` | `0.000000%` | `0.000000%` |

## 2. Empirical Era Shift: Implicit-Subsidy Growth (`2014–2019`) vs. Monetization Squeeze (`2022–2025`)

| Platform | Key Metric | Era 1 (`2014–2019`) | Era 2 (`2022–2025`) | Shift |
|---|---|---:|---:|---:|
| **`MTCH`** *(standalone)* | Mean `S&M / Revenue` | `30.0%` | `17.5%` | **`-12.5 pp`** |
| **`MTCH`** *(standalone)* | Mean Operating Margin | `27.9%` | `23.0%` | `-4.9 pp` |
| **`MTCH`** *(standalone)* | Mean YoY Rev Growth (`2025`: `+0.23%`) | `+17.3%` | `+4.0%` | `-13.2 pp` |
| **`UPWK`** *(Connects)* | Mean Operating Margin (`2022→2025` swing) | `-5.3%` | `+2.1%` | **`+31.4 pp`** (`2022→2025`) |
| **`BMBL`** *(dating)* | `S&M / Revenue` (`2019` → `2025`) | `29.2%` | `17.1%` | **`-12.1 pp`** (`2025` rev `-9.9%`) |
| **`ZIP`** *(hiring)* | Revenue (`2022` peak → `2025`) | — | `$904.6M → $449.0M` | **`-50.4%`** |

> *Interpretation Note (Neutral Financial Facts):* Lower `S&M / Revenue` and higher operating margins reflect audited capital-allocation shifts toward profitability after 2021–2022 rate tightening; they motivate testing whether organic-reach throttling and paid-boost monetization alter equilibrium congestion, **not** any legal accusation against any issuer.

## 3. Anchored Parameter Mapping for Gate G3 (`PREREG_V1.md`)

- **Era 1 (`2014–2019`):** `implicit_subsidy_rate = 0.417` (anchored to `1 - MTCH_SM_ratio_era2_vs_era1 = 1 - 0.583`), `free_reach_throttle = 0.10`, `boost_price_index = 1.00`, `action_cost_multiplier = 1.00`.
- **Era 2 (`2020–2026` central, with low/high bands):** `implicit_subsidy_rate = 0.000`, `free_reach_throttle = 0.60` (`[0.40, 0.75]`), `boost_price_index = 2.50` (`[1.75, 3.50]`), `action_cost_multiplier = 0.08` (`[0.03, 0.18]`).
