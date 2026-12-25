> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# PREREG_V1 — Preregistered Experimental Protocol (`SignalCapPlay`, Tier 0)

**Status:** FROZEN prior to Gate G3 self-play sweeps (local annotated git tag: `prereg-v1`).  
**Date:** `2026-12-25` · **Hard CPU cap:** `<= 8` threads (`compute_runner.MAX_THREADS = 8`).  
**Anchored inputs:** `data/g1_calibration_summary.json`, `data/empirical_bilateral_fit.json`, `data/g2_era_calibration.json`, `data/sec_10k_panel.parquet`.

> **Pre-freeze wiring diagnostic disclosure (`g2_baseline_diagnostics.json`):** Static single-pass wiring checks (`N_p = 2,000 × N_r = 500` Hiring; `1,200 × 1,200` Partner) executed in `1.009 s` with finite outputs and positive within-segment `YMMV` `IQR`. However, unscaled diagnostic `proposer_action_cost ~ U(0.25, 0.70)` allowed proposers to message `274–700` targets even in Era 1. In Gate G3, baseline Era 1 action cost is explicitly anchored so rational unboosted Era 1 outbound volume targets the empirical moderate-search range (`mean_outbound_signals ∈ [8, 28]` per cycle) **before** comparing Era 1 vs. Era 2 vs. `M1–M6`. Zero Gate G3 self-play equilibrium sweeps or `M4–M6` counterfactual runs were executed prior to freezing this document.

---

## 1. Endogenous Three-Player Self-Play Game Specification (Gate G3)

Both **Track A (Hiring)** and **Track B (Partner Search)** draw stratified micro-populations from the Gate G1 IPF-calibrated Parquets (`hiring_candidates_200k.parquet`, `hiring_vacancies_25k.parquet`, `partner_agents_200k.parquet`), using empirical `sigma_ymmv = 0.378` (`SpeedDating.arff`, `N = 8,006`, `68.4%` unexplained latent variance share) and SEC `10-K`-anchored era regimes (`g2_era_calibration.json`).

### Strategic Decision Variables
- **Player 1 — Side A Seekers (by micro-segment type `s`):** Choose endogenous outbound search intensity (selectivity threshold / target count `m_s`) and binary/fractional paid-boost adoption `b_s ∈ [0, 1]` to maximize expected match utility minus effective action cost and boost spend.
- **Player 2 — Side B Screeners (finite attention `K_j`):** Observe incoming proposals, update posterior weight on horizontal fit via Bayesian signal-to-noise `bayesian_snr = 1 / (1 + 0.15 * mean_outbound_signals)`, rank by visibility (vertical + Bayesian-weighted horizontal + boost shift − organic throttle penalty), inspect only top `K_j` proposals, and accept above reservation threshold.
- **Player 3 — Platform Regime:** Fixed exogenously per scenario (`Era 1: 2014–2019` implicit-subsidy rate `0.417`, `free_reach_throttle = 0.10`, `boost_price_index = 1.00`, `action_cost_multiplier = 1.00`; `Era 2: 2020–2026` subsidy `0.000`, `free_reach_throttle = 0.60`, `boost_price_index = 2.50`, `action_cost_multiplier = 0.08`; and counterfactual mechanisms `M1–M6`).

### Equilibrium Solvers & Cross-Solver Tolerance
To avoid single-solver artifacts, Gate G3 must solve the central specification via **three independent algorithms**:
1. **Damped Iterated Best Response (IBR)**
2. **Smoothed Fictitious Play / Quantal Response Equilibrium (QRE)**
3. **Multiplicative-Weights / Replicator Dynamics**

**Convergence target:** `ε-Nash < 1.0%` relative utility deviation, with cross-solver outcome agreement reported explicitly (including any non-convergence or multiplicity).

### Sensitivity Grid (`64`-Point Sobol Quasi-Random Sequence)
Swept jointly across `6` parameters:
1. `sigma_ymmv ∈ [0.25, 0.70]`
2. `attention_k_scale ∈ [0.60, 1.50]`
3. `action_cost_era2 ∈ [0.03, 0.18]`
4. `homophily_scale ∈ [0.00, 0.45]`
5. `free_reach_throttle ∈ [0.40, 0.75]`
6. `boost_price_index ∈ [1.75, 3.50]`

---

## 2. Primary Preregistered Hypotheses & Falsification Rules

### `H1` — Endogenous Zero-Cost Congestion Collapse
Comparing **Era 1 (`action_cost_multiplier = 1.00`)** vs. **Unthrottled No-Boost Era 2 (`action_cost_multiplier = 0.08`, no signal cap)** in endogenous self-play equilibrium under central calibration:
- **Pass criteria (ALL required in BOTH tracks):**
  1. `mean_outbound_signals_era2 / mean_outbound_signals_era1 >= 3.0`
  2. `bayesian_snr_era2 / bayesian_snr_era1 <= 0.50` (`>= 50%` SNR drop)
  3. `unscreened_backlog_share_era2 > 0.60` (`> 60%`)
  4. `total_net_welfare_era2 - total_net_welfare_era1 < 0` (`ΔW < 0`)
- **Falsification rule:** Falsified if `ΔW >= 0` or `unscreened_backlog_share_era2 <= 0.60` in either track.

### `H2` — Regressive Post-2020 Paid-Boost Prisoner's Dilemma & Within-Segment `YMMV` Overlap
Comparing **Era 2 Monetization Squeeze (`free_reach_throttle = 0.60`, `paid_boost_enabled = True`, `boost_price_index = 2.50`)** vs. **Unthrottled No-Boost Era 2 (`free_reach_throttle = 0.00`, `paid_boost_enabled = False`)** at identical `action_cost_multiplier = 0.08`:
- **`(H2a)` Aggregate cancellation:** Relative lift in aggregate match rate is `< 5.0%` (`(match_rate_boost - match_rate_noboost) / match_rate_noboost < 0.05`).
- **`(H2b)` Regressive micro-segment incidence:** Structurally squeezed micro-segments exhibit `>= 1.25×` higher per-capita boost spend **or** `>= 1.25×` larger net-utility drop relative to baseline segments:
  - Track A (Hiring): `New_Visa_Sponsorship` in `Software_AI` vs. `Citizen_PR` in `Software_AI`.
  - Track B (Partner Search): CBSA × origin × sex segments with local unmarried M:F ratio `> 1.12` (specifically including `South_Asian_Asian_Indian` Male in `12420_Austin` and `41940_SanJose`) vs. balanced modal segments (`0.95 <= M:F <= 1.05`).
- **`(H2c)` Mandatory `YMMV` within-segment overlap:** Realized net utility `P75` in those squeezed micro-segments strictly exceeds `P25` of the modal baseline segment in the same CBSA (`P75_squeezed > P25_modal`).
- **Falsification rule:** Falsified if any of `(H2a)`, `(H2b)`, or `(H2c)` fails under central calibration.

### `H3` — Non-Purchasable Preference-Signaling Rescue (`M5` / `M6` vs. `M1`)
Replacing **`M1`** (Era 2 unlimited + paid boosts + `0.60` throttling) with **`M5`** (equal non-purchasable `k = 7` cap + `75%` Reply-SLA anti-ghosting refund) or **`M6`** (`M5` + Batch Gale-Shapley clearing) under self-play equilibrium:
- **`(H3a)` Aggregate welfare gain:** Strictly higher total net user welfare in both tracks (`W_M5 > W_M1` or `W_M6 > W_M1`).
- **`(H3b)` Backlog reduction:** `unscreened_backlog_share` cut by `>= 50%` relative (`<= 0.50 * backlog_M1`).
- **`(H3c)` Distributional lift & match preservation:** Bottom-quintile micro-segment median net utility (`P50`) improves **while** retaining `>= 90%` of `M1` aggregate match volume (`matches >= 0.90 * matches_M1`).
- **`(H3d)` Sobol robustness:** Joint `(H3a) & (H3b) & (H3c)` holds across `>= 48 / 64` (`>= 75%`) of the Sobol sensitivity grid.
- **Falsification rule:** Falsified if match volume drops `> 10%` under central calibration or fewer than `48 / 64` Sobol points pass.

---

## 3. Reporting Commitments, Negative Results & Scope Limits
1. **Negative results are first-class:** Any falsified hypothesis, solver discrepancy, or boundary where paid boosts *do* lift matches is reported verbatim without post-hoc threshold tuning.
2. **Subgroup proxy caveat:** As documented in `G1_CALIBRATION_AUDIT.md`, Census `B12002D` reports combined Asian-alone marital status; South Asian unmarried sex ratios are explicitly noted as proxies and tested across uncertainty perturbations.
3. **Deviation discipline:** Any exploratory sweep run after seeing Gate G3 results must be labeled `EXPLORATORY` outside this preregistered test set (mirroring `PillarTwoPlay/main/sweeps/`).
4. **Neutrality & zero private data:** Zero named individual accusations, zero polemics, mandatory `YMMV` disclaimer on all artifacts.
