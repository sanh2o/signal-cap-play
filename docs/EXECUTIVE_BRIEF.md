> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# SignalCapPlay — 60-Second Executive Brief

**Question:** What happens when two-sided matching platforms (hiring & partner search) shift from VC-subsidized growth (`2014–2019`) to low-friction mass signaling + post-2020 monetization squeeze — and does a uniform `k = 7` token cap fix congestion?

## Headline Numbers (15/15 SHA-256 Public Datasets · Zero Private Data)

- **`68.4%` Unexplained `YMMV` Variance:** In Fisman et al. (QJE 2006) `SpeedDating.arff` (`N = 8,006` complete pairs), observable traits explain only `McFadden R² = 0.182` (`σ_ymmv = 0.378`). Individual outcomes overlap heavily across segments.
- **`-12.5 pp` Implicit-Subsidy Drop:** Standalone two-CIK `MTCH` SEC `10-K` stitch (`0.000000%` overlap diff, `2013–2025`) shows `S&M / Revenue` fell **`30.0% → 17.5%`**. `UPWK` op. margin swung **`+31.4 pp`** (`2022–2025`); `ZIP` revenue fell **`-50.4%`**.
- **`-64.75%` Software Postings Drop:** FRED `IHLIDXUSTPSOFTDEVE` fell from `233.85` (Feb 2022) to `82.43` (Dec 2026), nearly double total US (`-33.31%`).

## Honest Frozen `prereg-v1` Verdicts (All 3 `FALSIFIED`)

| Hypothesis | Verdict | One-Line Structural Takeaway |
|---|:---:|---|
| **`H1`** Zero-Cost Congestion Collapse | **`FALSIFIED`** | Signals surged `2.43×` / `3.91×` and SNR collapsed to `0.532×` / `0.346×`, **but** net seeker welfare *rose* (`+995` / `+1,179`) because effort savings outweighed congestion loss when screener overload cost is excluded. |
| **`H2`** Regressive Paid Boosts & `YMMV` | **`FALSIFIED`** | Paid boosts cancelled out (`+0.17%` / `+0.37%` match lift, `H2a` ✓) and `P75_sq > P25_modal` overlapped (`H2c` ✓), **but** rational squeezed seekers spent *less* (`0.276×` / `0.786×`), failing `H2b`. |
| **`H3`** Fixed `k=7` Signaling Rescue | **`FALSIFIED`** | `Sobol 0/64`: `k=7` left Hiring backlog too high (`62.4%`) and cut Partner matches below `90%` (`76.5%` retention). |

## Exploratory Post-`PREREG_V1` Takeaways

- **One Cap Does Not Fit Both Markets:** At `>= 90%` match retention with zero paid boosts:
  - **Hiring (`4:1` ratio):** `EXP_k15_sla0_gs` (`k = 15`, Batch GS) retains **`94.2%`** matches (`555/555/555` across 3 solvers), cuts backlog **`-17.0%`**, and raises net welfare **`+12.9%`**.
  - **Partner Search (`1:1` ratio, high `YMMV`):** `EXP_k20_sla75_gs` (`k = 20`, 75% SLA refund, Batch GS) retains **`92.8%`** matches, cuts backlog **`-17.9%`**, and raises net welfare **`+7.0%`**.
- **Opacity Moves Spend Ratio, Still `< 1.25×`:** Pooled-odds opacity + `2×` boost-efficacy belief raised Hiring `Sq/Bl` spend from **`0.276× → 1.104×`** (total boost spend jumped to `151.2` at `2.5×` belief, hurting welfare), indicating `>= 1.25×` overspending requires targeted asymmetry beyond uniform optimism.

## Full Deliverables (Local / Owner-Only Through Gate G4)

- **60-Second Video Storyboard:** [SHORT_60S.md](../docs/SHORT_60S.md)
- **Working Paper PDF:** [signal_cap_play.pdf](../paper/signal_cap_play.pdf)
- **Interactive Observatory:** `/signal-cap-play/` (loopback `127.0.0.1:8795`, owner-only Tailnet FrontDoor)
- **Exploratory Report:** [G4_PARETO_REPORT.md](../docs/G4_PARETO_REPORT.md)
