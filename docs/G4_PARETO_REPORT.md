> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# G4 Exploratory Mechanism Pareto Frontier & Shrouded-Odds Report

> **EXPLORATORY (`Post-PREREG_V1`) Notice:** All sweeps in this report were designed **after** Gate G3 evaluated frozen `PREREG_V1.md` (`sha256: 82e3be6969ec0a00…`, git tag `prereg-v1`). The three preregistered Gate G3 verdicts remain permanently **`H1 = FALSIFIED`**, **`H2 = FALSIFIED`**, **`H3 = FALSIFIED`** (`Sobol M5=0/64, M6=0/64`).

_Generated UTC: 2026-12-25T04:25:03.190776+00:00 · Elapsed: **`96.7 s`** (`<= 8` CPU threads)_

## 1. Track-Specific Exploratory `k*` Recommendations (`>= 90%` Match Retention vs. `M1`)

| Track | Baseline `M1` (Matches / Backlog / W / Spend) | Recommended `k*` Design | `k*` (Matches / Retain / Backlog / W / Spend) | Backlog Δ | Welfare Δ |
|---|---|---|---|---:|---:|
| `hiring` | 589 / 80.4% / +1539.8 / 78.9 | `EXP_k15_sla0_gs` | 555 / 94.2% / 66.7% / +1737.8 / 0.0 | -17.0% | +12.9% |
| `partner` | 1636 / 69.2% / +3439.8 / 159.1 | `EXP_k20_sla75_gs` | 1519 / 92.8% / 56.9% / +3680.8 / 0.0 | -17.9% | +7.0% |

## 2. Three-Solver Cross-Check on Recommended `k*` Designs

| Track | Regime | `damped_ibr` (M / W / `ε`%) | `smoothed_fp_qre` (M / W / `ε`%) | `multiplicative_weights` (M / W / `ε`%) |
|---|---|---|---|---|
| `hiring` | `EXP_k15_sla0_gs` | 555 / +1737.8 / 0.19% | 555 / +1705.9 / 0.61% | 555 / +1707.1 / 0.59% |
| `partner` | `EXP_k20_sla75_gs` | 1519 / +3680.8 / 0.70% | 1473 / +3515.1 / 0.94% | 1475 / +3525.7 / 0.91% |

## 3. Selected Pareto Frontier Slice (`batch_clearing=True, sla_refund=0.75`)

### Track A — Hiring (`4:1` Candidate-to-Vacancy Ratio)

| `k` | Matches | Retain vs `M1` | Signals/Seeker | SNR | Backlog % | Net Welfare | Bot-Q P50 | Pareto |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 436 | 74.0% | 2.88 | 0.698 | 44.0% | +1419.2 | -0.011 | ★ |
| 3 | 492 | 83.5% | 4.50 | 0.597 | 51.8% | +1587.0 | -0.018 | ★ |
| 4 | 501 | 85.1% | 5.21 | 0.561 | 54.1% | +1611.7 | -0.020 | ★ |
| 5 | 525 | 89.1% | 6.51 | 0.506 | 57.7% | +1675.8 | -0.026 | ★ |
| 7 | 538 | 91.3% | 8.29 | 0.446 | 62.4% | +1704.9 | -0.030 | ★ |
| 10 | 562 | 95.4% | 10.93 | 0.379 | 67.6% | +1752.7 | -0.030 | ★ |
| 12 | 569 | 96.6% | 12.45 | 0.349 | 70.1% | +1757.5 | -0.030 | ★ |
| 15 | 580 | 98.5% | 14.84 | 0.310 | 73.5% | +1767.2 | -0.030 | ★ |
| 20 | 591 | 100.3% | 18.34 | 0.267 | 77.2% | +1761.4 | -0.027 | ★ |
| 25 | 594 | 100.8% | 21.65 | 0.235 | 80.0% | +1723.1 | -0.028 | ★ |
| 35 | 597 | 101.4% | 23.03 | 0.224 | 80.5% | +1710.6 | -0.027 | ★ |
| ∞ | 599 | 101.7% | 27.16 | 0.197 | 82.1% | +1649.8 | -0.026 | ★ |

### Track B — Partner Search (`1:1` Balanced Ratio, `68.4%` Idiosyncratic `YMMV` Variance)

| `k` | Matches | Retain vs `M1` | Signals/Seeker | SNR | Backlog % | Net Welfare | Bot-Q P50 | Pareto |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 864 | 52.8% | 2.97 | 0.692 | 7.8% | +2359.4 | -0.010 | — |
| 3 | 1019 | 62.3% | 4.90 | 0.576 | 16.4% | +2742.3 | +1.286 | — |
| 4 | 1082 | 66.1% | 5.86 | 0.532 | 20.1% | +2887.5 | +1.365 | ★ |
| 5 | 1173 | 71.7% | 7.72 | 0.463 | 26.4% | +3095.7 | +1.356 | ★ |
| 7 | 1251 | 76.5% | 10.36 | 0.392 | 34.1% | +3271.6 | +1.314 | ★ |
| 10 | 1362 | 83.2% | 14.54 | 0.314 | 42.7% | +3473.5 | +1.259 | ★ |
| 12 | 1402 | 85.7% | 16.88 | 0.283 | 46.5% | +3546.4 | +1.232 | ★ |
| 15 | 1454 | 88.9% | 20.60 | 0.245 | 51.5% | +3616.6 | +1.205 | ★ |
| 20 | 1519 | 92.8% | 25.72 | 0.206 | 56.9% | +3680.8 | +1.164 | ★ |
| 25 | 1553 | 94.9% | 29.16 | 0.186 | 59.6% | +3709.3 | +1.136 | ★ |
| 35 | 1603 | 98.0% | 34.84 | 0.161 | 63.5% | +3733.7 | +1.186 | ★ |
| ∞ | 1702 | 104.0% | 49.08 | 0.120 | 70.5% | +3772.5 | +1.108 | ★ |

## 4. Exploratory Shrouded-Odds & Perceived-Boost-ROI Diagnostic (`M1_baseline_unlimited`)

Tests why Gate G3's `H2b` (squeezed segments spend `>= 1.25×` more on boosts) **failed** under full-information rational expectations (`0.276×` Hiring, `0.786×` Partner) and whether optimism bias or pooled-odds opacity reverses the ratio.

| Track | Belief Regime | Boost Rate % | Total Spend | Squeezed Spend | Baseline Spend | Spend Ratio (`Sq/Bl`) | Realized Welfare | `>=1.25×`? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `hiring` | Efficacy belief 1.00x | 29.2% | 78.9 | 0.0058 | 0.0212 | 0.276× | +1539.8 | NO |
| `hiring` | Efficacy belief 1.25x | 32.8% | 88.5 | 0.0088 | 0.0256 | 0.343× | +1560.6 | NO |
| `hiring` | Efficacy belief 1.50x | 38.0% | 102.7 | 0.0073 | 0.0326 | 0.224× | +1546.8 | NO |
| `hiring` | Efficacy belief 2.00x | 46.3% | 125.0 | 0.0110 | 0.0622 | 0.176× | +1484.2 | NO |
| `hiring` | Efficacy belief 2.50x | 56.0% | 151.2 | 0.0175 | 0.0807 | 0.217× | +1432.2 | NO |
| `hiring` | Efficacy belief 3.00x | 52.2% | 140.8 | 0.0102 | 0.0829 | 0.123× | +1451.8 | NO |
| `hiring` | Pooled-odds opacity | 0.8% | 2.0 | 0.0007 | 0.0009 | 0.828× | +1599.2 | NO |
| `hiring` | Pooled-odds + 2.00x efficacy | 1.3% | 3.5 | 0.0015 | 0.0013 | 1.104× | +1597.5 | NO |
| `partner` | Efficacy belief 1.00x | 78.6% | 159.1 | 0.0725 | 0.0922 | 0.786× | +3439.8 | NO |
| `partner` | Efficacy belief 1.25x | 80.9% | 163.8 | 0.0703 | 0.0955 | 0.736× | +3531.1 | NO |
| `partner` | Efficacy belief 1.50x | 81.0% | 164.0 | 0.0681 | 0.0972 | 0.701× | +3512.4 | NO |
| `partner` | Efficacy belief 2.00x | 81.6% | 165.3 | 0.0703 | 0.0943 | 0.746× | +3425.1 | NO |
| `partner` | Efficacy belief 2.50x | 79.3% | 160.7 | 0.0711 | 0.0922 | 0.770× | +3410.2 | NO |
| `partner` | Efficacy belief 3.00x | 78.8% | 159.6 | 0.0725 | 0.0922 | 0.786× | +3404.5 | NO |
| `partner` | Pooled-odds opacity | 0.5% | 1.0 | 0.0007 | 0.0012 | 0.597× | +3419.5 | NO |
| `partner` | Pooled-odds + 2.00x efficacy | 0.7% | 1.4 | 0.0007 | 0.0012 | 0.597× | +3419.1 | NO |
