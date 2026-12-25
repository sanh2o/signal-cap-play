> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# G1 Calibration Audit — Empirical Micro-Segment Synthesis & `YMMV` Variance

_Generated UTC: 2026-12-25T03:07:21.982918+00:00 · Elapsed: **`4.97 s`** (`<= 8` CPU threads, Priority-1 claim released)._

## 1. Empirical Bilateral Choice & `YMMV` Variance (`SpeedDating.arff`, `N = 8,006` complete pairs)

| Metric | Value |
|---|---:|
| Total rows parsed / complete fitted | `8,378` / **`8,006`** |
| Partner yes-rate (overall / male raters / female raters) | `0.430` / `0.486` / `0.375` |
| Mutual match rate | `0.170` |
| Logistic `beta_vertical` (standardized `[0,1]` rating) | **`8.266`** |
| Logistic `gamma_homophily` (`samerace`) | `0.032` |
| Female selectivity threshold offset | `0.380` |
| McFadden pseudo-R² (observable attributes alone) | **`0.182`** |
| Unexplained latent variance share (**empirical `YMMV` basis**) | **`68.4%`** |
| Calibrated engine `sigma_ymmv` | **`0.378`** |

## 2. FRED Labor-Market Tightness Anchors

| Series | Peak | Latest | Change vs. Peak |
|---|---|---|---:|
| Indeed Total US (`IHLIDXUS`) | `161.15` (2022-03-31) | `107.47` (2026-12-11) | `-33.31%` |
| Indeed Software Dev US (`IHLIDXUSTPSOFTDEVE`) | `233.85` (2022-02-28) | `82.43` (2026-12-11) | **`-64.75%`** |
| JOLTS Openings / Hires (`JTSJOL` / `JTSHIL`, 2026-10-01) | — | `7,739k` / `5,365k` | ratio `1.44×` |

## 3. Track A — Hiring IPF Calibration (`6,480` Candidate × `540` Vacancy Cells)

- **IPF converged:** `True` in `13` iterations · **Max marginal L1 error:** **`0.000000%`** (`< 1.0%` gate)
- **Synthesized pools:** `200,000` candidates (`hiring_candidates_200k.parquet`), `25,000` vacancies (`hiring_vacancies_25k.parquet`)
- **Software/AI share:** `5.68%` · **New-visa-sponsorship share:** `4.95%`

## 4. Track B — Partner-Search IPF Calibration (`10,500` Micro-Segment Cells)

- **IPF converged:** `True` in `1` iterations · **Max marginal L1 error:** **`0.000000%`** (`< 1.0%` gate)
- **Synthesized pool:** `200,000` unmarried agents (`partner_agents_200k.parquet`)

### Selected Metro Diagnostics (ACS Unmarried Pool Estimates, `22–49` Scaled; `YMMV`)

| CBSA Metro | Unmarried Mass (est.) | Overall M:F Ratio | South Asian Share | South Asian M:F (ACS Asian Proxy) |
|---|---:|---:|---:|---:|
| `12420_Austin` | 512,762 | `1.114` | `2.62%` | `1.185` |
| `19100_DFW` | 1,452,303 | `0.999` | `2.91%` | `1.105` |
| `26420_Houston` | 1,358,760 | `1.026` | `2.08%` | `1.145` |
| `41860_SF` | 870,918 | `1.081` | `4.82%` | `1.134` |
| `41940_SanJose` | 356,752 | `1.209` | `8.83%` | `1.290` |
| `35620_NYC` | 3,654,151 | `0.985` | `3.46%` | `1.013` |

> *Caveat on `South Asian M:F (ACS Asian Proxy)`:* Public Census Reporter `B12002D` reports marital status by sex for the combined `Asian Alone` group (not disaggregated `B02015` Indian-only marital status). Local `B02015` weights provide South Asian share while `B12002D` supplies the unmarried sex ratio proxy. Full subgroup uncertainty is carried forward into Gate G3 sensitivity bands.
