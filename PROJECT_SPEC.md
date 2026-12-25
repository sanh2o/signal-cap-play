> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# PROJECT_SPEC — SignalCapPlay (Tier 0)

## 1. Objective & Tier 0 Classification
`SignalCapPlay` is a **Tier 0** original research project (alongside `PillarTwoPlay`, one step ahead of `GlobalFloodBench`) delivering an open-source, preregistered **two-sided matching congestion, post-2020 implicit-subsidy withdrawal / monetization-squeeze, and preference-signaling self-play simulator** across finely subdivided micro-segments in two everyday high-stakes markets:

1. **Track A — Hiring & Labor Markets**
2. **Track B — Partner-Search / Dating Markets**

All equilibrium results **explicitly quantify within-segment variance** (`P10`, `P25`, `P50`, `P75`, `P90`, `IQR`) driven by idiosyncratic human taste and unobserved attributes (`sigma_ymmv`) so every chart and table demonstrates mathematically why **`YMMV` (Your Mileage May Vary)** holds even inside narrowly defined micro-segments.

## 2. Two-Track Micro-Segment Architecture (Hierarchical IPF + Empirical-Bayes)
Rather than modeling a homogeneous average user, `SignalCapPlay` reconstructs finely subdivided micro-segment distributions strictly from **public aggregate marginals** via N-dimensional log-domain Iterative Proportional Fitting (`main/src/microsegments/ipf_synthesizer.py`) with Empirical-Bayes Dirichlet shrinkage against zero-cell collapse:

- **Track A (`HiringMarketAxes`):** `30` US CBSAs/Remote × `6` SOC occupation clusters (`Software_AI`, `Other_Engineering_STEM`, `Finance_Business`, `Healthcare`, `Skilled_Ops_Trades`, `Early_Career_General`) × `4` seniority bands × `3` credential tiers × `3` work-authorization/sponsorship regimes (`Citizen_PR`, `Transfer_EAD`, `New_Visa_Sponsorship`) = **`6,480` candidate micro-segments** × **`540` employer vacancy segments**.
- **Track B (`PartnerMarketAxes`):** `25` major US CBSAs (explicitly including Texas metros `Austin 12420`, `DFW 19100`, `Houston 26420` alongside `SF 41860`, `San Jose 41940`, `Seattle 42660`, `NYC 35620`, `Chicago 16980`, `Boston 14460`, `LA 31080`, `DC 47900`, `Atlanta 12060`, etc.) × `2` sexes × `5` age bands (`22_25`, `26_29`, `30_34`, `35_39`, `40_47`) × `7` Census ACS detailed origin/demographic strata (explicitly separating `South_Asian_Asian_Indian` via `B02015`, `East_SE_Asian`, `NonHisp_White`, `NonHisp_Black`, `Hispanic_Latino`, `MENA_Other_Asian`, `Multiracial_Other`) × `3` education/income quantiles × `2` intent horizons = **`10,500` fine-grained micro-segment cells**.

Each micro-segment stores:
- Calibrated population weight (`sum` matches public marginal tables within `< 1.0%` L1 relative error at Gate G1)
- Within-cell vertical attribute distribution (`Beta(a, b)`)
- Horizontal / idiosyncratic taste shock scale (`sigma_ymmv`) driving within-segment overlap
- Baseline application/action cost (`LogNormal(mu, sigma)`) and receiving-side attention bandwidth `K`

## 3. Three-Player Game & Era Regimes
- **Player 1 — Side A Seekers:** Job candidates / partner seekers selecting outbound signal count, target selectivity, and (where enabled) paid-boost purchase to maximize expected match utility minus effort and fee outlays.
- **Player 2 — Side B Screeners:** Employers/recruiters / prospective partners operating under **finite human attention bandwidth `K`**, choosing acceptance/reply thresholds and screening order (FIFO, score-ranked, or signal-weighted).
- **Player 3 — Platform Objective & Regime Shift:**
  - **`2014–2019` Implicit-Subsidy Growth Era:** Low-interest-rate/VC user-acquisition subsidy (`implicit_subsidy_rate > 0`), moderate action cost (`1.0×`), lower free-reach paywall throttling (`~10%`).
  - **`2020–2026` Post-Subsidy Monetization Squeeze & Spam Era:** Near-zero marginal outbound action cost (`c_apply -> 0` via 1-click/AI apply and mass-swiping), high organic free-reach throttling (`~60%`), and elevated paid-boost pricing (`~2.5×`) calibrated to public `SEC 10-K` `RPP`/`ARPPU`/revenue trends (`MTCH`, `BMBL`, `ZIP`, `UPWK`).
  - **Counterfactual Mechanisms `M1–M6`:** (`M1`) Unlimited Free + Paid Boosts baseline; (`M2`) Small Fixed Fee (no cap); (`M3`) Purchasable Super-Signals; (`M4`) Equal Non-Purchasable `k`-Token Cap (`k=7`); (`M5`) `k`-Token Cap + Reply-SLA Anti-Ghosting Refund (`75%`); (`M6`) `k`-Token Cap + SLA Refund + Batch Gale-Shapley Clearing.

## 4. Preregistered Hypotheses Preview (Locked at Gate G2 in `PREREG_V1.md`)
- **H1 (Zero-Cost Congestion Phase Transition):** As outbound action cost falls toward zero without a hard signal cap, Bayesian signal-to-noise collapses nonlinearly, depressing median match rate and increasing unscreened queue backlog across both tracks.
- **H2 (Regressive Paid-Boost Monetization Squeeze):** Under post-2020 free-reach throttling and purchasable boosts, equilibrium spend acts as a Prisoner's Dilemma tax falling disproportionately on thin, visa-sponsorship-constrained, or skewed-sex-ratio micro-segments — with explicit `P10–P90` overlap tests showing high within-segment variance (`YMMV`).
- **H3 (Non-Purchasable Signaling & Clearing Dominance):** Equal non-purchasable `k*` token caps paired with reply-SLA anti-ghosting refunds (`M5`/`M6`) Pareto-dominate unlimited-plus-paid-boost baselines (`M1`/`M3`) on median match probability and unscreened backlog across `low / central / high` friction regimes.

Negative results, parameter sensitivity (`low / central / high` `sigma_ymmv` and friction), and non-identifiability limits are first-class deliverables.

## 5. Non-Polemical Evidence & Objectivity Rules
- **Peer-reviewed & audited sources only:** Census ACS (via Census Reporter keyless API), FRED JOLTS/Indeed, OpenML Speed Dating (Fisman et al. *QJE 2006*), Hitsch et al. (*AER 2010*), Coles et al. (*AEJ: Micro 2013*), Bruch & Newman (*Science Advances 2018*), Kline et al. (*QJE 2022*), public NRMP summaries, and `SEC EDGAR` `10-K` filings (`2015–2025`). Unverified blog folklore (including unarchived OkCupid commentary) is never treated as ground truth.
- **No private data, no polemics, no deterministic demographic claims:** Enforced automatically by `main/src/publish_guard.py`.
- **Mandatory verbatim `YMMV` disclaimer** on README, spec, docs, code modules, paper, and every HTML view.

## 6. Execution Gates & Approvals
Approvals require explicit owner yes in chat (`method: chat`), recorded verbatim in `main/config/gate_approvals.yaml`. One approval unlocks one gate:
- **G0 (this run):** Scaffold, lean `.venv`, `publish_guard.py` (`YMMV`), `compute_runner.py` (`MAX_THREADS = 8`), 4-ledger `zerogpu_client.py`, `microsegments/` IPF core, live source audit (`main/SOURCES.md`), spec/compute plan/starter prompt, tests, local git init, `Meta/` Tier 0 registration.
- **G1:** Full public aggregate download into `data/raw/`, empirical micro-segment calibration (`< 1.0%` L1 error), vectorized core matching + Bayesian screening engine (exact vs. Numba parity), unit/property tests.
- **G2:** Era-shift `SEC 10-K` calibration (`2014–2019` vs. `2020–2026`), baseline diagnostics, and frozen `main/docs/PREREG_V1.md` (local git tag `prereg-v1`).
- **G3:** Multi-solver equilibrium & sensitivity sweeps (`<= 8` CPU threads via `compute_runner.py` / `Meta/scripts/sweep.py`), `M1–M6` counterfactuals, H1–H3 evaluation & negative results report.
- **G4:** arXiv-grade LaTeX/PDF monograph (`main/paper/signal_cap_play.pdf`), short-equivalent `EXECUTIVE_BRIEF.md` + `SHORT_60S.md`, CSP-strict owner-only FrontDoor observatory (`127.0.0.1:8795` → `/signal-cap-play/`).
- **G5:** Public **Tier 0** release (`sanh2o/signal-cap-play` + GitHub Pages + `tier-0` topic + profile README promotion) — **only** after explicit owner approval in chat.
