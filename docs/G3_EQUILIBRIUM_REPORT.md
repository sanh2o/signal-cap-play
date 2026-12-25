> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# G3 Equilibrium Report — 3-Solver Self-Play & 64-Point Sobol Evaluation

_Generated UTC: 2026-12-25T04:11:42.283631+00:00 · Elapsed: **`161.9 s`** (`<= 8` CPU threads) · Frozen `PREREG_V1.md` SHA-256: `82e3be6969ec0a00…` (unchanged)._

## 1. Preregistered Hypothesis Verdicts (`PREREG_V1.md`, Zero Post-Hoc Edits)

| Hypothesis | Verdict | Hiring Summary | Partner-Search Summary |
|---|:---:|---|---|
| **`H1`** Zero-Cost Congestion Collapse | **`FALSIFIED`** | sig `2.427×`, SNR `0.532×`, backlog `81.4%`, ΔW `+995.0` (`pass=False`) | sig `3.91×`, SNR `0.346×`, backlog `70.0%`, ΔW `+1178.9` (`pass=False`) |
| **`H2`** Regressive Paid-Boost & `YMMV` Overlap | **`FALSIFIED`** | match lift `+0.17%`, spend ratio `0.276×`, drop ratio `-1.238×`, `P75>P25` `True` (`pass=False`) | match lift `+0.37%`, spend ratio `0.786×`, drop ratio `0.526×`, `P75>P25` `True` (`pass=False`) |
| **`H3`** `M5`/`M6` Signaling Rescue | **`FALSIFIED`** | M5 match retain `91.8%` (`pass=False`), M6 `91.3%` (`pass=False`) | M5 match retain `78.2%` (`pass=False`), M6 `76.5%` (`pass=False`) |

- **Sobol 64-point robustness (`H3d`, gate `>= 48/64`):** Joint `M5`: **`0/64`** · Joint `M6`: **`0/64`** · Either `M5`/`M6`: **`0/64`**

## 2. Era 1 Baseline Anchoring (`PREREG_V1.md` Target `[8, 28]` Signals/Cycle)

- **Hiring:** `action_cost_scale = 0.0501` → Era 1 unboosted `mean_outbound_signals = 10.71`
- **Partner Search:** `action_cost_scale = 0.0501` → Era 1 unboosted `mean_outbound_signals = 12.34`

## 3. Central Mechanism Comparison (`damped_ibr`)

### Track A — Hiring (`N_p = 2,400`, `N_r = 600`)

| Regime | Matches | Match % | Signals/Seeker | SNR | Backlog % | Boost Spend | Net Welfare | Bot-Q P50 | `ε-Nash` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `era_2014_2019_subsidy` | 581 | 24.21% | 10.68 | 0.384 | 65.2% | 11.1 | +597.9 | -0.309 | 0.889% |
| `era_2020_2026_noboost_unthrottled` | 588 | 24.50% | 25.92 | 0.205 | 81.4% | 0.0 | +1592.9 | -0.024 | 0.900% |
| `M1_baseline_unlimited` | 589 | 24.54% | 24.36 | 0.215 | 80.4% | 78.9 | +1539.8 | -0.024 | 0.928% |
| `M5_k_cap_sla_refund` | 541 | 22.54% | 8.30 | 0.445 | 62.4% | 0.0 | +1692.4 | -0.033 | 0.122% |
| `M6_batch_gs_tokens` | 538 | 22.42% | 8.29 | 0.446 | 62.4% | 0.0 | +1704.9 | -0.030 | 0.109% |
| `M2_friction_tax_only` | 583 | 24.29% | 12.24 | 0.353 | 67.9% | 0.0 | +937.4 | -0.205 | 0.846% |
| `M3_paid_super_signals` | 589 | 24.54% | 24.08 | 0.217 | 80.2% | 89.6 | +1529.6 | -0.025 | 0.944% |
| `M4_unbuyable_k_cap` | 518 | 21.58% | 5.88 | 0.531 | 55.9% | 0.0 | +1642.1 | -0.023 | 0.048% |

### Track B — Partner Search (`N_p = 1,800` M × `N_r = 1,800` F)

| Regime | Matches | Match % | Signals/Seeker | SNR | Backlog % | Boost Spend | Net Welfare | Bot-Q P50 | `ε-Nash` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `era_2014_2019_subsidy` | 1346 | 74.78% | 12.30 | 0.352 | 38.0% | 15.9 | +2374.2 | +0.505 | 1.344% |
| `era_2020_2026_noboost_unthrottled` | 1630 | 90.56% | 48.09 | 0.122 | 70.0% | 0.0 | +3553.1 | +0.930 | 1.605% |
| `M1_baseline_unlimited` | 1636 | 90.89% | 46.20 | 0.126 | 69.2% | 159.1 | +3439.8 | +0.896 | 3.294% |
| `M5_k_cap_sla_refund` | 1280 | 71.11% | 10.29 | 0.393 | 34.0% | 0.0 | +3266.9 | +1.284 | 0.342% |
| `M6_batch_gs_tokens` | 1251 | 69.50% | 10.36 | 0.392 | 34.1% | 0.0 | +3271.6 | +1.314 | 0.030% |
| `M2_friction_tax_only` | 1423 | 79.06% | 16.00 | 0.294 | 44.0% | 0.0 | +2702.6 | +0.605 | 1.340% |
| `M3_paid_super_signals` | 1636 | 90.89% | 44.64 | 0.130 | 68.5% | 179.8 | +3441.7 | +0.893 | 3.565% |
| `M4_unbuyable_k_cap` | 1136 | 63.11% | 6.78 | 0.496 | 23.5% | 0.0 | +2973.3 | +1.358 | 0.105% |

## 4. Cross-Solver Agreement (`M1_baseline_unlimited` & `M6_batch_gs_tokens`)

| Track | Regime | `damped_ibr` (W / Matches / `ε`%) | `smoothed_fp_qre` (W / Matches / `ε`%) | `multiplicative_weights` (W / Matches / `ε`%) |
|---|---|---|---|---|
| `hiring` | `M1_baseline_unlimited` | +1539.8 / 589 / 0.93% | +1494.8 / 588 / 0.95% | +1522.7 / 592 / 0.82% |
| `hiring` | `M6_batch_gs_tokens` | +1704.9 / 538 / 0.11% | +1684.9 / 538 / 0.37% | +1685.7 / 538 / 0.36% |
| `partner` | `M1_baseline_unlimited` | +3439.8 / 1636 / 3.29% | +3433.7 / 1641 / 1.28% | +3425.6 / 1635 / 1.13% |
| `partner` | `M6_batch_gs_tokens` | +3271.6 / 1251 / 0.03% | +3267.9 / 1251 / 0.11% | +3268.0 / 1251 / 0.11% |

## 5. Within-Segment `YMMV` Overlap Diagnostics (`M1_baseline_unlimited`)

- **Hiring** (`Software_AI | New_Visa_Sponsorship` vs. `Software_AI | Citizen_PR`): squeezed `P75 = -0.013` vs. modal `P25 = -0.045` (`overlap = True`)
- **Partner Search** (`South_Asian_Asian_Indian` Male in `Austin`/`SanJose` vs. `NonHisp_White` Male same CBSAs): squeezed `P75 = +1.114` vs. modal `P25 = +0.878` (`overlap = True`)

> **Honesty Note:** All verdicts above follow the exact thresholds frozen in `PREREG_V1.md` prior to execution. Any falsification or sub-criterion miss is reported verbatim without post-hoc retuning.
