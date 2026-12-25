# SignalCapPlay (Tier 0)

> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

**Interactive Observatory:** [https://sanh2o.github.io/signal-cap-play/](https://sanh2o.github.io/signal-cap-play/) · **Working Paper PDF:** [`paper/signal_cap_play.pdf`](paper/signal_cap_play.pdf) · **60-Second Brief:** [`docs/EXECUTIVE_BRIEF.md`](docs/EXECUTIVE_BRIEF.md) · **Storyboard:** [`docs/SHORT_60S.md`](docs/SHORT_60S.md) · **Portfolio:** [sanh2o.github.io](https://sanh2o.github.io/)

**SignalCapPlay** is an open-source, preregistered **two-sided matching congestion, post-2020 implicit-subsidy withdrawal, and preference-signaling self-play simulator** across finely subdivided US micro-segments:
- **Track A — Hiring & Labor Markets:** `6,480` candidate cells × `540` employer vacancy cells (`84.2M` employment mass; IPF max marginal L1 error `8.90e-10`).
- **Track B — Partner-Search / Dating Markets:** `10,500` micro-segment cells (`24.8M` unmarried 22–49 mass; IPF max marginal L1 error `6.47e-16`).

---

## In Plain English: What We Found & How It Works

**The everyday question:** When applying for jobs or swiping on dating apps becomes nearly effortless — and platforms pull back 2010s growth spending in favor of paywalls and paid "boosts" — do boosts actually create more matches, and what simple rule change helps?

- **How we tested it (zero private user data):** We combined 15 official public datasets (US Census across 29 metros, Federal Reserve job postings, audited SEC `10-K` filings for Match Group, Bumble, Upwork, and ZipRecruiter, and Columbia's 8,006-pair speed-dating study — leaving out unarchived blog posts), built finely subdivided local groups, let simulated people adapt to the rules ("self-play"), and checked every key answer with 3 independent math solvers.
- **Paid boosts mostly cancel out:** Total matches rose only **`+0.17%`** (jobs) and **`+0.37%`** (dating) despite steady boost fees — like everyone standing on tiptoes at a concert.
- **We locked 3 predictions first — and all 3 failed honestly (`FALSIFIED`):**
  1. Cheaper applying *did* flood inboxes (`81%` / `70%` unread) and blur message clarity, **but** applicant well-being still rose when recruiter burnout cost wasn't subtracted (`H1`).
  2. When odds were transparent, people in tougher spots rationally bought *fewer* boosts (`0.28×` / `0.79×`) instead of overspending (`H2`); even hiding segment odds behind averages + `2×` optimism only moved hiring spend ratio to `1.10×`.
  3. A single cap of `7` free messages worked poorly for dating — keeping only `76.5%` of matches (`H3`).
- **Tailored "speed limits" work much better (exploratory follow-up):** Replacing paid boosts with equal, non-buyable free tokens kept over `92%` of matches while cutting clutter and lifting user well-being — around **`15` tokens + batch matching** for crowded `4:1` job hunting (`94.2%` kept, `+12.9%` well-being) and **`20` tokens + `75%` reply refund** for `1:1` dating (`92.8%` kept, `+7.0%` well-being, zero boost fees).
- **Averages are not destiny (`YMMV`):** In 8,006 real speed-dating meetings, observable traits explained under one-third of choices; **`68.4%`** was unpredictable two-way human chemistry.

> **New to economics or game theory?** Open the **[Start Here: Plain-English Guide](https://sanh2o.github.io/signal-cap-play/#tab-guide)** on the live site for a 2-minute walkthrough, an interactive 3-world visual comparison, and a plain-English jargon translator.

---

## Empirical Calibration Anchors (15/15 SHA-256 Official Public Datasets)

- **`68.4%` Unexplained `YMMV` Latent Variance:** Bilateral logit fit on Fisman et al. (QJE 2006) OpenML `40536` `SpeedDating.arff` (`N = 8,006` complete pairs) yields `McFadden R² = 0.182` (`σ_ymmv = 0.378`). Unarchived 2014–2016 dating-app blog commentary is excluded from core calibration.
- **`-12.5 pp` Implicit-Subsidy Withdrawal:** Standalone two-CIK `MTCH` SEC EDGAR `10-K` stitch (`CIK 0001575189` 2013–2017 + `CIK 0000891103` 2018–2025; **`0.000000%` overlap discrepancy** in 2018 and 2019) shows `S&M / Revenue` fell **`30.0% → 17.5%`**. `UPWK` operating margin swung **`+31.4 pp`** (2022–2025); `BMBL` `S&M/Rev` fell `29.2% → 17.1%`; `ZIP` revenue dropped **`-50.4%`**.
- **`-64.75%` Software Postings Contraction:** FRED `IHLIDXUSTPSOFTDEVE` fell from `233.85` (Feb 2022) to `82.43` (Dec 2026), versus `-33.31%` across all US postings (`IHLIDXUS`).
- **Census Proxy Disclosure:** Table `B12002D` reports combined Asian-alone marital status by sex rather than disaggregating South Asian vs. East/SE Asian unmarried counts; metro origin shares derive from `B02015`.

---

## Honest Preregistered Verdicts (`PREREG_V1.md`, Tag `prereg-v1`)

All three preregistered hypotheses were evaluated verbatim across **three independent equilibrium solvers** (`damped_ibr`, `smoothed_fp_qre`, `multiplicative_weights`) and a **64-point Sobol sweep** — zero post-hoc threshold edits:

| Hypothesis | Verdict | Result Summary |
|---|:---:|---|
| **`H1`** Zero-Cost Congestion Collapse | **`FALSIFIED`** | Action cost `1.00× → 0.08×` surged signals `2.43×` (Hiring) / `3.91×` (Partner), spiked backlog to `81.4%` / `70.0%`, and slashed Bayesian SNR to `0.532×` / `0.346×` — **but** net seeker welfare *rose* (`+995.0` / `+1,178.9`) because effort savings exceeded congestion loss when screener overload cost is excluded. |
| **`H2`** Regressive Paid Boosts & `YMMV` | **`FALSIFIED`** | `(H2a)` Zero-sum cancellation supported (`+0.17%` / `+0.37%` match lift despite `78.9` / `159.1` boost spend); `(H2c)` `YMMV` overlap supported (`P75_sq > P25_modal` on both tracks); `(H2b)` **failed**: rational squeezed seekers spent *less* (`0.276×` / `0.786×`) due to lower expected ROI. |
| **`H3`** Fixed `k=7` Signaling Rescue | **`FALSIFIED`** | `Sobol 64-pt`: Joint `M5 = 0/64`, Joint `M6 = 0/64`. Hiring `k=7` lifted welfare `+10.7%` but cut backlog only `22%`; Partner `k=7` halved backlog and lifted bottom-quintile `P50` `+46.7%` but retained only `76.5%` of matches (`< 90%`). |

> **Preregistration Redaction Note:** Local frozen `PREREG_V1.md` (git tag `prereg-v1`, commit `80234ac`) has SHA-256 `82e3be6969ec0a00f342059109c21733af670a2a0d84f1a42a2cbd46b8503b46`. In the staged public copy [`docs/PREREG_V1.md`](docs/PREREG_V1.md), strictly the four local filesystem prefixes on line 7 were replaced with `data/` (zero other byte edits; staged SHA-256 `257467f53a22fe34868682dc85d4f1149ccf4cbe3629259f9710cc17ea1da3ff`). Reversibility back to the exact original hash is verified automatically in [`tests/test_public_release.py`](tests/test_public_release.py).

---

## Exploratory Post-`PREREG_V1` Redesign (`EXPLORATORY`)

All sweeps in [`docs/G4_PARETO_REPORT.md`](docs/G4_PARETO_REPORT.md) were designed **after** Gate G3 evaluated `PREREG_V1.md` and do not alter the three `FALSIFIED` verdicts above:

| Track | Baseline `M1` (Matches / Backlog / W / Spend) | Recommended `k*` Design | `k*` (Matches / Retain / Backlog / W / Spend) | 3-Solver Matches |
|---|---|---|---|---|
| **Hiring (`4:1` ratio)** | `589` / `80.4%` / `+1539.8` / `78.9` | `EXP_k15_sla0_gs` (`k=15`, Batch GS) | **`555`** / **`94.2%`** / `66.7%` (`-17.0%`) / **`+1737.8` (`+12.9%`)** / `0.0` | `555 / 555 / 555` |
| **Partner (`1:1` ratio)** | `1636` / `69.2%` / `+3439.8` / `159.1` | `EXP_k20_sla75_gs` (`k=20`, `75%` SLA, Batch GS) | **`1519`** / **`92.8%`** / `56.9%` (`-17.9%`) / **`+3680.8` (`+7.0%`)** / `0.0` | `1519 / 1473 / 1475` |

Under `M1_baseline_unlimited`, uniform perceived-efficacy inflation (`1.0× → 3.0×`) raises overall boost adoption (`29.2% → 56.0%` Hiring at `2.5×`, lowering realized welfare) while keeping squeezed-to-baseline spend `< 1.0×`; adding pooled-odds opacity + `2.0×` efficacy moves Hiring `Sq/Bl` from **`0.276× → 1.104×`** (still `< 1.25×`).

---

## Repository Contents

- `src/microsegments/` — Axis definitions, log-domain N-way IPF synthesizer, G1 & SEC `10-K` calibration scripts
- `src/matching_engine/` — Exact NumPy oracle + 8-core Numba parallel matching & Bayesian screening engine (Gale-Shapley DA + greedy)
- `src/selfplay/` — Stratified market builders, 3 independent equilibrium solvers (`damped_ibr`, `smoothed_fp_qre`, `multiplicative_weights`), Gate G3 evaluator
- `src/redesign/` — Exploratory post-`PREREG_V1` `k`-cap Pareto frontier & shrouded-odds diagnostic
- `data/` — Compact aggregate summaries (`JSON` / `YAML` / plain `CSV`: `sec_10k_panel.csv`, `g3_sobol_64.csv`, `g4_pareto_grid.csv`; zero raw downloads or `.parquet` agent blobs)
- `docs/` — Frozen `PREREG_V1.md` (path-redacted copy), `G1..G4` reports, `EXECUTIVE_BRIEF.md`, `SHORT_60S.md`
- `paper/` — LaTeX source, `generate_figures.py`, 4 vector PDF figures, and compiled 7-page `signal_cap_play.pdf`
- `site/` — Zero-CDN, CSP-strict D3 v7 static observatory deployed to GitHub Pages
- `tests/` — Standalone `pytest` suite covering IPF synthesis, Numba-vs-reference parity, Gale-Shapley stability, reversible `PREREG_V1.md` hash, `YMMV` disclaimer, and Pages integrity

## Quickstart & Reproducibility

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests/
```

All solvers, calibration scripts, and verification tests are **100% deterministic / zero-LLM** and capped at `<= 8` CPU threads (`src/compute_runner.py:MAX_THREADS = 8`). Licensed under the [MIT License](LICENSE).
