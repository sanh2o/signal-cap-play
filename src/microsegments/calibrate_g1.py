#!/usr/bin/env python3
"""Gate G1 empirical calibration: SpeedDating bilateral fit + Track A/B micro-segment IPF.

Reads strictly from data/raw/ and writes derived Parquet/JSON artifacts under
data/, plus main/docs/G1_CALIBRATION_AUDIT.md.

Runs under compute_runner.priority_compute(..., threads=8) — strictly <= 8 CPU threads.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

MAIN_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = MAIN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compute_runner  # noqa: E402
from microsegments.ipf_synthesizer import (  # noqa: E402
    MarginalConstraint,
    fit_ipf,
    summarize_ymmv_quantiles,
    synthesize_micro_population,
)
from microsegments.schema import HIRING_AXES, PARTNER_AXES  # noqa: E402
from publish_guard import DISCLAIMER  # noqa: E402

RAW_DIR = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data"))) / "raw"
DERIVED_DIR = Path(os.environ.get("SCDATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
AUDIT_MD = MAIN_DIR / "docs" / "G1_CALIBRATION_AUDIT.md"

CONCRETE_CBSAS = [c for c in HIRING_AXES.cbsas if not c.startswith("00000_")]
CONCRETE_GEOS = [f"31000US{c.split('_')[0]}" for c in CONCRETE_CBSAS]
PARTNER_GEOS = [f"31000US{c.split('_')[0]}" for c in PARTNER_AXES.cbsas]


def _get(data_geo: dict, table_id: str, col_id: str) -> float:
    tbl = data_geo.get(table_id, {})
    est = tbl.get("estimate", {})
    val = est.get(col_id, 0.0)
    if val is None or not np.isfinite(float(val)):
        return 0.0
    return max(0.0, float(val))


def load_census_all() -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for batch_idx in (1, 2, 3):
        p = RAW_DIR / "census" / f"census_acs_batch_{batch_idx}.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        merged.update(obj["data"])
    return merged


def fit_speed_dating_bilateral() -> dict:
    """Fit logistic bilateral decision model on Fisman et al. (QJE 2006) SpeedDating.arff."""
    arff_path = RAW_DIR / "matching" / "SpeedDating.arff"
    lines = arff_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    attr_names: list[str] = []
    data_start = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        low = s.lower()
        if low.startswith("@attribute "):
            # Parse attribute name (may be quoted)
            rest = s[len("@attribute "):].strip()
            if rest.startswith("'"):
                name = rest[1:rest.index("'", 1)]
            else:
                name = rest.split()[0]
            attr_names.append(name)
        elif low == "@data":
            data_start = idx + 1
            break

    col_idx = {n: i for i, n in enumerate(attr_names)}
    needed = ("gender", "attractive_o", "intelligence_o", "sinsere_o", "samerace", "decision_o", "match")
    for k in needed:
        if k not in col_idx:
            raise RuntimeError(f"SpeedDating.arff missing expected attribute: {k}")

    rows_x = []
    rows_y = []
    rows_match = []
    total_rows = 0
    reader = csv.reader(lines[data_start:], quotechar="'", skipinitialspace=True)
    for row in reader:
        if not row or len(row) < len(attr_names):
            continue
        total_rows += 1
        try:
            g_str = row[col_idx["gender"]].strip().lower()
            is_female_rater = 1.0 if g_str == "male" else 0.0  # decision_o is partner's decision toward row subject
            att = float(row[col_idx["attractive_o"]])
            intel = float(row[col_idx["intelligence_o"]])
            sinc = float(row[col_idx["sinsere_o"]])
            same = 1.0 if row[col_idx["samerace"]].strip() == "1" else 0.0
            dec_o = 1.0 if row[col_idx["decision_o"]].strip() == "1" else 0.0
            mtch = 1.0 if row[col_idx["match"]].strip() == "1" else 0.0
        except ValueError:
            continue
        # Normalize 1..10 ratings into [0, 1]
        v_score = np.clip((0.55 * att + 0.25 * intel + 0.20 * sinc) / 10.0, 0.0, 1.0)
        rows_x.append([1.0, v_score, same, is_female_rater])
        rows_y.append(dec_o)
        rows_match.append(mtch)

    X = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=np.float64)
    m_arr = np.asarray(rows_match, dtype=np.float64)

    # Regularized logistic regression MLE via L-BFGS-B
    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ params
        p = expit(z)
        eps = 1e-12
        loss = -float(np.sum(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
        loss += 0.5 * 1e-3 * float(np.sum(params[1:] ** 2))
        grad = X.T @ (p - y)
        grad[1:] += 1e-3 * params[1:]
        return loss, grad

    opt = minimize(nll_and_grad, x0=np.zeros(4), jac=True, method="L-BFGS-B")
    intercept, beta_vert, gamma_same, delta_female_rater = [float(v) for v in opt.x]
    p_hat = expit(X @ opt.x)

    # Pseudo-R2 (McFadden) vs. intercept-only model -> unexplained share quantifies YMMV variance!
    p_bar = float(y.mean())
    ll_null = float(np.sum(y * np.log(p_bar + 1e-12) + (1.0 - y) * np.log(1.0 - p_bar + 1e-12)))
    ll_model = -float(nll_and_grad(opt.x)[0])
    mcfadden_r2 = float(max(0.0, 1.0 - (ll_model / ll_null)))

    # Standard logistic latent error std = pi / sqrt(3) (~1.8138)
    # Rescale onto unit-spread vertical utility space so sigma_ymmv is directly comparable to beta_vertical=1.15
    var_obs_lin = float(np.var(beta_vert * X[:, 1] + gamma_same * X[:, 2]))
    var_logit_err = (np.pi ** 2) / 3.0
    unexplained_latent_share = float(var_logit_err / (var_obs_lin + var_logit_err))
    # Rescale so signal/noise ratio matches empirical SpeedDating latent ratio at engine beta_vertical=1.15
    obs_std = max(1e-6, float(np.sqrt(var_obs_lin)))
    emp_snr_ratio = obs_std / float(np.sqrt(var_logit_err))
    # Engine vertical score ~ Beta(2,2) => std ≈ 0.2236; keep sigma_ymmv directly scaled to empirical ratio
    engine_vert_std = float(1.15 * np.sqrt(1.0 / 20.0))
    sigma_ymmv_calibrated = float(np.clip(engine_vert_std / max(0.15, emp_snr_ratio), 0.25, 0.85))

    result = {
        "source": "Fisman, Iyengar, Kamenica & Simonson (QJE 2006), OpenML 40536 SpeedDating.arff",
        "total_rows_parsed": int(total_rows),
        "complete_cases_fitted": int(len(y)),
        "mean_partner_yes_rate": round(p_bar, 6),
        "mean_mutual_match_rate": round(float(m_arr.mean()), 6),
        "male_rater_yes_rate": round(float(y[X[:, 3] == 0.0].mean()), 6),
        "female_rater_yes_rate": round(float(y[X[:, 3] == 1.0].mean()), 6),
        "intercept": round(intercept, 6),
        "beta_vertical_logit": round(beta_vert, 6),
        "gamma_homophily_logit": round(gamma_same, 6),
        "tau_female_selectivity_offset_logit": round(-delta_female_rater, 6),
        "mcfadden_pseudo_r2": round(mcfadden_r2, 6),
        "unexplained_latent_variance_share": round(unexplained_latent_share, 6),
        "empirical_obs_to_noise_ratio": round(emp_snr_ratio, 6),
        "sigma_ymmv_calibrated": round(sigma_ymmv_calibrated, 6),
        "brier_score": round(float(np.mean((p_hat - y) ** 2)), 6),
        "converged": bool(opt.success),
    }
    return result


def load_fred_metrics() -> dict:
    """Extract JOLTS and Indeed Software peak-to-latest labor tightness metrics."""
    def _read_csv(name: str) -> list[tuple[str, float]]:
        rows = []
        with (RAW_DIR / "labor" / f"{name}.csv").open(encoding="utf-8") as f:
            rdr = csv.reader(f)
            next(rdr, None)
            for dt, val in rdr:
                if val and val.strip() not in (".", ""):
                    try:
                        rows.append((dt.strip(), float(val)))
                    except ValueError:
                        continue
        return rows

    jolts_o = _read_csv("JTSJOL")
    jolts_h = _read_csv("JTSHIL")
    ind_tot = _read_csv("IHLIDXUS")
    ind_sw = _read_csv("IHLIDXUSTPSOFTDEVE")

    sw_peak = max(ind_sw, key=lambda x: x[1])
    tot_peak = max(ind_tot, key=lambda x: x[1])
    sw_latest = ind_sw[-1]
    tot_latest = ind_tot[-1]
    sw_2019 = 100.0
    sw_drop_pct = float((sw_latest[1] - sw_peak[1]) / sw_peak[1] * 100.0)
    tot_drop_pct = float((tot_latest[1] - tot_peak[1]) / tot_peak[1] * 100.0)
    return {
        "jolts_openings_latest_k": jolts_o[-1][1],
        "jolts_openings_latest_date": jolts_o[-1][0],
        "jolts_hires_latest_k": jolts_h[-1][1],
        "jolts_openings_to_hires_latest": round(jolts_o[-1][1] / max(1.0, jolts_h[-1][1]), 4),
        "indeed_total_peak": {"date": tot_peak[0], "index": round(tot_peak[1], 2)},
        "indeed_total_latest": {"date": tot_latest[0], "index": round(tot_latest[1], 2)},
        "indeed_total_drop_from_peak_pct": round(tot_drop_pct, 2),
        "indeed_software_peak": {"date": sw_peak[0], "index": round(sw_peak[1], 2)},
        "indeed_software_latest": {"date": sw_latest[0], "index": round(sw_latest[1], 2)},
        "indeed_software_drop_from_peak_pct": round(sw_drop_pct, 2),
        "indeed_software_vs_total_ratio_latest": round(sw_latest[1] / max(1.0, tot_latest[1]), 4),
        "indeed_software_baseline_2020_02": sw_2019,
    }


def _rake_2d_to_marginals(mat: np.ndarray, row_target: np.ndarray, col_target: np.ndarray, n_iter: int = 200) -> np.ndarray:
    m = np.maximum(mat.astype(np.float64).copy(), 1e-6)
    rt = np.maximum(row_target.astype(np.float64), 0.0)
    ct = np.maximum(col_target.astype(np.float64), 0.0)
    tot = float(rt.sum())
    ct = ct * (tot / max(1e-12, float(ct.sum())))
    for _ in range(n_iter):
        rs = m.sum(axis=1)
        nz = rs > 0
        m[nz] *= (rt[nz] / rs[nz])[:, None]
        cs = m.sum(axis=0)
        nzc = cs > 0
        m[:, nzc] *= (ct[nzc] / cs[nzc])[None, :]
    return m


def calibrate_hiring(census: dict[str, dict], fred: dict, sigma_ymmv: float) -> dict:
    """Calibrate Track A Hiring (30 x 6 x 4 x 3 x 3 = 6,480 candidate cells + 540 vacancy cells)."""
    n_c = len(HIRING_AXES.cbsas)  # 30 (29 concrete + 00000_RemoteUS)
    geos = CONCRETE_GEOS + ["01000US"]

    # 1. C24010 occupation counts per geo (shape 30 x 6)
    soc_raw = np.zeros((n_c, 6), dtype=np.float64)
    for gi, g in enumerate(geos):
        d = census[g]
        sw = _get(d, "C24010", "C24010008") + _get(d, "C24010", "C24010044")
        eng = sum(_get(d, "C24010", f"C24010{c:03d}") for c in (9, 10, 45, 46))
        fin = sum(_get(d, "C24010", f"C24010{c:03d}") for c in (5, 6, 41, 42))
        hlth = sum(_get(d, "C24010", f"C24010{c:03d}") for c in (16, 20, 52, 56))
        ops = sum(_get(d, "C24010", f"C24010{c:03d}") for c in (30, 34, 66, 70))
        gen = sum(_get(d, "C24010", f"C24010{c:03d}") for c in (11, 21, 24, 25, 26, 27, 47, 57, 60, 61, 62, 63))
        soc_raw[gi] = [sw, eng, fin, hlth, ops, gen]

    # Set RemoteUS pool share = 14% of combined 29-CBSA employment total
    cbsa_emp_totals = soc_raw[:29].sum(axis=1)
    remote_target = float(cbsa_emp_totals.sum()) * (0.14 / 0.86)
    nat_soc_share = soc_raw[29] / max(1.0, soc_raw[29].sum())
    # Slightly tilt remote share toward Software/Finance/General
    remote_tilt = np.array([2.2, 1.2, 1.6, 0.35, 0.15, 0.9], dtype=np.float64)
    remote_soc = nat_soc_share * remote_tilt
    remote_soc = remote_soc / remote_soc.sum() * remote_target
    soc_raw[29] = remote_soc

    total_mass = float(soc_raw.sum())
    cbsa_totals = soc_raw.sum(axis=1)

    # 2. B15002 credential tiers per geo (30 x 3): [Tier1_Flagship(Grad+), Tier2_Standard(BA), Tier3_NonTrad(Sub-BA)]
    cred_raw = np.zeros((n_c, 3), dtype=np.float64)
    for gi, g in enumerate(geos):
        d = census[g]
        tot_m = _get(d, "B15002", "B15002002")
        tot_f = _get(d, "B15002", "B15002019")
        grad = sum(_get(d, "B15002", f"B15002{c:03d}") for c in (16, 17, 18, 33, 34, 35))
        ba = _get(d, "B15002", "B15002015") + _get(d, "B15002", "B15002032")
        sub_ba = max(1.0, (tot_m + tot_f) - grad - ba)
        raw = np.array([grad, ba, sub_ba], dtype=np.float64)
        cred_raw[gi] = raw / max(1.0, raw.sum()) * cbsa_totals[gi]

    # 3. B05003 citizenship / sponsorship regimes (30 x 3): [Citizen_PR, Transfer_EAD, New_Visa_Sponsorship]
    spons_raw = np.zeros((n_c, 3), dtype=np.float64)
    for gi, g in enumerate(geos):
        d = census[g]
        cit = sum(_get(d, "B05003", f"B05003{c:03d}") for c in (9, 11, 20, 22))
        non_cit = _get(d, "B05003", "B05003012") + _get(d, "B05003", "B05003023")
        raw = np.array([cit, 0.55 * non_cit, 0.45 * non_cit], dtype=np.float64)
        spons_raw[gi] = raw / max(1.0, raw.sum()) * cbsa_totals[gi]

    # 4. M_soc_x_spons (6 x 3) raked to exact global SOC and sponsorship marginals
    soc_totals = soc_raw.sum(axis=0)
    spons_totals = spons_raw.sum(axis=0)
    intensity = np.array([3.4, 2.3, 1.0, 0.85, 0.35, 0.25], dtype=np.float64)
    spons_seed = np.zeros((6, 3), dtype=np.float64)
    spons_seed[:, 0] = soc_totals * 0.88
    spons_seed[:, 1] = soc_totals * 0.066 * intensity
    spons_seed[:, 2] = soc_totals * 0.054 * intensity
    soc_x_spons = _rake_2d_to_marginals(spons_seed, soc_totals, spons_totals)

    # 5. Seniority marginal (4,) derived from B01001 working-age bands (22-29, 30-39, 40-49, 50-64)
    age_buckets = np.zeros(4, dtype=np.float64)
    for g in CONCRETE_GEOS:
        d = census[g]
        age_buckets[0] += sum(_get(d, "B01001", f"B01001{c:03d}") for c in (10, 11, 34, 35))
        age_buckets[1] += sum(_get(d, "B01001", f"B01001{c:03d}") for c in (12, 13, 36, 37))
        age_buckets[2] += sum(_get(d, "B01001", f"B01001{c:03d}") for c in (14, 15, 38, 39))
        age_buckets[3] += sum(_get(d, "B01001", f"B01001{c:03d}") for c in (16, 17, 18, 19, 40, 41, 42, 43))
    sen_weights = np.array([
        [0.65, 0.25, 0.08, 0.02],
        [0.15, 0.55, 0.22, 0.08],
        [0.02, 0.18, 0.52, 0.28],
        [0.00, 0.02, 0.18, 0.80],
    ], dtype=np.float64)
    sen_marg = age_buckets @ sen_weights
    sen_marg = sen_marg / sen_marg.sum() * total_mass

    constraints = [
        MarginalConstraint(axes=(0, 1), target=soc_raw, name="cbsa_x_soc"),
        MarginalConstraint(axes=(0, 3), target=cred_raw, name="cbsa_x_cred"),
        MarginalConstraint(axes=(0, 4), target=spons_raw, name="cbsa_x_spons"),
        MarginalConstraint(axes=(1, 4), target=soc_x_spons, name="soc_x_spons"),
        MarginalConstraint(axes=(2,), target=sen_marg, name="seniority"),
    ]
    res = fit_ipf(HIRING_AXES.candidate_shape, constraints, prior_strength=1e-3, max_iter=500, tol=1e-9)
    if res.max_marginal_l1_error >= 0.01:
        raise RuntimeError(f"Hiring IPF exceeded 1% L1 error: {res.max_marginal_l1_error}")

    # Sponsorship flag (1 if Transfer_EAD or New_Visa_Sponsorship)
    spons_flag_grid = np.zeros(HIRING_AXES.candidate_shape, dtype=np.uint8)
    spons_flag_grid[:, :, :, :, 1:] = 1
    pop = synthesize_micro_population(
        res.weights,
        200_000,
        seed=20261225,
        beta_a=2.1,
        beta_b=2.1,
        sigma_ymmv=sigma_ymmv,
        sponsorship_axis_values=spons_flag_grid,
        wtp_log_mu=2.8,
        wtp_log_sigma=0.75,
    )

    # Employer vacancy weights (30 x 6 x 3) incorporating FRED software tightness ratio
    sw_ratio = float(fred["indeed_software_vs_total_ratio_latest"])
    vac_soc_mult = np.array([sw_ratio, 0.92, 0.98, 1.18, 1.05, 0.95], dtype=np.float64)
    vac_spons_share = np.array([0.82, 0.11, 0.07], dtype=np.float64)
    vac_weights = (soc_raw * vac_soc_mult[None, :])[:, :, None] * vac_spons_share[None, None, :]
    vac_total = total_mass * float(fred["jolts_openings_latest_k"]) / max(1.0, float(fred["jolts_hires_latest_k"]) * 20.0)
    vac_weights = vac_weights / vac_weights.sum() * vac_total
    vac_spons_ok = np.zeros(HIRING_AXES.vacancy_shape, dtype=np.uint8)
    vac_spons_ok[:, :, 1:] = 1
    vac_pop = synthesize_micro_population(
        vac_weights,
        25_000,
        seed=20261226,
        beta_a=2.0,
        beta_b=2.0,
        sigma_ymmv=sigma_ymmv,
        sponsorship_axis_values=vac_spons_ok,
        wtp_log_mu=3.1,
        wtp_log_sigma=0.7,
    )

    # Save zstd Parquet files
    pq.write_table(
        pa.table({"segment_id": np.arange(res.weights.size, dtype=np.int64), "weight": res.weights.ravel()}),
        DERIVED_DIR / "hiring_cell_weights.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.table({"vacancy_segment_id": np.arange(vac_weights.size, dtype=np.int64), "weight": vac_weights.ravel()}),
        DERIVED_DIR / "hiring_vacancy_weights.parquet",
        compression="zstd",
    )
    pq.write_table(pa.table(pop), DERIVED_DIR / "hiring_candidates_200k.parquet", compression="zstd")
    pq.write_table(pa.table(vac_pop), DERIVED_DIR / "hiring_vacancies_25k.parquet", compression="zstd")

    # Summary slices for audit
    seg_coords = np.unravel_index(pop["segment_id"], HIRING_AXES.candidate_shape)
    sw_mask = seg_coords[1] == 0
    nv_mask = seg_coords[4] == 2
    return {
        "n_candidate_cells": int(res.weights.size),
        "n_vacancy_cells": int(vac_weights.size),
        "ipf_iterations": int(res.iterations),
        "ipf_converged": bool(res.converged),
        "max_marginal_l1_error": float(res.max_marginal_l1_error),
        "marginal_l1_errors": {k: float(v) for k, v in res.marginal_l1_errors.items()},
        "total_employment_mass": round(float(res.total_mass), 1),
        "n_candidates_synthesized": 200_000,
        "n_vacancies_synthesized": 25_000,
        "software_ai_share": round(float(sw_mask.mean()), 5),
        "new_visa_sponsorship_share": round(float(nv_mask.mean()), 5),
        "ymmv_shock_quantiles_all": summarize_ymmv_quantiles(pop["ymmv_shock"]),
    }


def calibrate_partner(census: dict[str, dict], sigma_ymmv: float) -> dict:
    """Calibrate Track B Partner Search (25 x 2 x 5 x 7 x 3 x 2 = 10,500 micro-segment cells)."""
    n_c = len(PARTNER_AXES.cbsas)  # 25
    cbsa_origin_sex = np.zeros((n_c, 7, 2), dtype=np.float64)  # sex: 0=Female, 1=Male
    cbsa_age = np.zeros((n_c, 5), dtype=np.float64)
    cbsa_edu = np.zeros((n_c, 3), dtype=np.float64)

    for gi, g in enumerate(PARTNER_GEOS):
        d = census[g]
        # Overall unmarried counts by sex from B12001 (Never married + Separated + Divorced)
        unm_m_tot = _get(d, "B12001", "B12001003") + _get(d, "B12001", "B12001007") + _get(d, "B12001", "B12001010")
        unm_f_tot = _get(d, "B12001", "B12001012") + _get(d, "B12001", "B12001016") + _get(d, "B12001", "B12001019")
        tot_m_15 = max(1.0, _get(d, "B12001", "B12001002"))
        tot_f_15 = max(1.0, _get(d, "B12001", "B12001011"))
        unm_rate_m_all = np.clip(unm_m_tot / tot_m_15, 0.15, 0.85)
        unm_rate_f_all = np.clip(unm_f_tot / tot_f_15, 0.15, 0.85)

        def _grp_unm_rates(tbl: str) -> tuple[float, float]:
            tm = _get(d, tbl, f"{tbl}002")
            tf = _get(d, tbl, f"{tbl}008")
            um = _get(d, tbl, f"{tbl}003") + _get(d, tbl, f"{tbl}005") + _get(d, tbl, f"{tbl}007")
            uf = _get(d, tbl, f"{tbl}009") + _get(d, tbl, f"{tbl}011") + _get(d, tbl, f"{tbl}013")
            rm = float(np.clip(um / tm, 0.15, 0.85)) if tm > 50 else unm_rate_m_all
            rf = float(np.clip(uf / tf, 0.15, 0.85)) if tf > 50 else unm_rate_f_all
            return rm, rf

        rm_b, rf_b = _grp_unm_rates("B12002B")
        rm_a, rf_a = _grp_unm_rates("B12002D")
        rm_w, rf_w = _grp_unm_rates("B12002H")
        rm_h, rf_h = _grp_unm_rates("B12002I")

        # Origin totals from B03002 + B02015 detailed Asian split
        nh_white = _get(d, "B03002", "B03002003")
        nh_black = _get(d, "B03002", "B03002004")
        nh_asian = _get(d, "B03002", "B03002006")
        hisp = _get(d, "B03002", "B03002012")
        multi_other = (
            _get(d, "B03002", "B03002005")
            + _get(d, "B03002", "B03002007")
            + _get(d, "B03002", "B03002008")
            + _get(d, "B03002", "B03002009")
        )

        # B02015 detailed Asian split (South Asian = 021..028, East+SE = 002..020, Other/Central = 029..035)
        sa = sum(_get(d, "B02015", f"B02015{c:03d}") for c in range(21, 29))
        esea = sum(_get(d, "B02015", f"B02015{c:03d}") for c in range(2, 21))
        other_a = sum(_get(d, "B02015", f"B02015{c:03d}") for c in range(29, 36))
        a_sum = max(1.0, sa + esea + other_a)
        sa_pop = nh_asian * (sa / a_sum)
        esea_pop = nh_asian * (esea / a_sum)
        mena_oa_pop = nh_asian * (other_a / a_sum)

        # Local overall sex balance from B01001 22-49
        pop_m_2249 = sum(_get(d, "B01001", f"B01001{c:03d}") for c in range(10, 16))
        pop_f_2249 = sum(_get(d, "B01001", f"B01001{c:03d}") for c in range(34, 40))
        sm = pop_m_2249 / max(1.0, pop_m_2249 + pop_f_2249)
        sf = 1.0 - sm

        # Combine into (7, 2) unmarried [Female, Male] counts per CBSA
        # Use race-specific B12002* unmarried counts to capture true group x sex ratio differences
        raw_grp = np.array([
            [sa_pop * sf * rf_a, sa_pop * sm * rm_a],
            [esea_pop * sf * rf_a, esea_pop * sm * rm_a],
            [nh_white * sf * rf_w, nh_white * sm * rm_w],
            [nh_black * sf * rf_b, nh_black * sm * rm_b],
            [hisp * sf * rf_h, hisp * sm * rm_h],
            [mena_oa_pop * sf * rf_a, mena_oa_pop * sm * rm_a],
            [multi_other * sf * unm_rate_f_all, multi_other * sm * unm_rate_m_all],
        ], dtype=np.float64)
        # Rake local group x sex to match exact B12001 unmarried Female/Male target scaled to 22-49 share
        target_2249_unm_f = unm_f_tot * (pop_f_2249 / tot_f_15)
        target_2249_unm_m = unm_m_tot * (pop_m_2249 / tot_m_15)
        r_tot = raw_grp.sum(axis=1)
        scale_grp = (target_2249_unm_f + target_2249_unm_m) / max(1.0, float(r_tot.sum()))
        raked = _rake_2d_to_marginals(
            raw_grp * scale_grp,
            r_tot * scale_grp,
            np.array([target_2249_unm_f, target_2249_unm_m]),
        )
        cbsa_origin_sex[gi] = raked

        cbsa_tot = float(raked.sum())
        # Age bands from B01001: 22-24, 25-29, 30-34, 35-39, 40-49
        age_raw = np.array([
            _get(d, "B01001", "B01001010") + _get(d, "B01001", "B01001034"),
            _get(d, "B01001", "B01001011") + _get(d, "B01001", "B01001035"),
            _get(d, "B01001", "B01001012") + _get(d, "B01001", "B01001036"),
            _get(d, "B01001", "B01001013") + _get(d, "B01001", "B01001037"),
            _get(d, "B01001", "B01001014") + _get(d, "B01001", "B01001038"),
        ], dtype=np.float64)
        cbsa_age[gi] = age_raw / max(1.0, age_raw.sum()) * cbsa_tot

        # Education/income quantile proxy from B15002
        tot_m = _get(d, "B15002", "B15002002")
        tot_f = _get(d, "B15002", "B15002019")
        grad = sum(_get(d, "B15002", f"B15002{c:03d}") for c in (16, 17, 18, 33, 34, 35))
        ba = _get(d, "B15002", "B15002015") + _get(d, "B15002", "B15002032")
        sub_ba = max(1.0, (tot_m + tot_f) - grad - ba)
        edu_raw = np.array([sub_ba, ba, grad], dtype=np.float64)
        cbsa_edu[gi] = edu_raw / max(1.0, edu_raw.sum()) * cbsa_tot

    # Intent horizon by age band: (5, 2) [Long_Term, Exploratory_Short]
    age_totals = cbsa_age.sum(axis=0)
    intent_shares = np.array([
        [0.42, 0.58],
        [0.60, 0.40],
        [0.74, 0.26],
        [0.80, 0.20],
        [0.82, 0.18],
    ], dtype=np.float64)
    age_x_intent = age_totals[:, None] * intent_shares

    # Build (cbsa, sex, origin) ordered axes=(0, 1, 3) from cbsa_origin_sex (25, 7, 2)
    cbsa_sex_origin = np.transpose(cbsa_origin_sex, (0, 2, 1))
    constraints = [
        MarginalConstraint(axes=(0, 1, 3), target=cbsa_sex_origin, name="cbsa_x_sex_x_origin"),
        MarginalConstraint(axes=(0, 2), target=cbsa_age, name="cbsa_x_age"),
        MarginalConstraint(axes=(0, 4), target=cbsa_edu, name="cbsa_x_edu"),
        MarginalConstraint(axes=(2, 5), target=age_x_intent, name="age_x_intent"),
    ]
    res = fit_ipf(PARTNER_AXES.shape, constraints, prior_strength=1e-3, max_iter=500, tol=1e-9)
    if res.max_marginal_l1_error >= 0.01:
        raise RuntimeError(f"Partner IPF exceeded 1% L1 error: {res.max_marginal_l1_error}")

    pop = synthesize_micro_population(
        res.weights,
        200_000,
        seed=20261227,
        beta_a=2.0,
        beta_b=2.0,
        sigma_ymmv=sigma_ymmv,
        wtp_log_mu=2.6,
        wtp_log_sigma=0.85,
    )

    pq.write_table(
        pa.table({"segment_id": np.arange(res.weights.size, dtype=np.int64), "weight": res.weights.ravel()}),
        DERIVED_DIR / "partner_cell_weights.parquet",
        compression="zstd",
    )
    pq.write_table(pa.table(pop), DERIVED_DIR / "partner_agents_200k.parquet", compression="zstd")

    # Key diagnostic slices (Austin, DFW, Houston, SF, San Jose, NYC)
    metro_stats = {}
    for label in ("12420_Austin", "19100_DFW", "26420_Houston", "41860_SF", "41940_SanJose", "35620_NYC"):
        idx = PARTNER_AXES.cbsas.index(label)
        f_all = float(res.weights[idx, 0].sum())
        m_all = float(res.weights[idx, 1].sum())
        f_sa = float(res.weights[idx, 0, :, 0].sum())
        m_sa = float(res.weights[idx, 1, :, 0].sum())
        metro_stats[label] = {
            "unmarried_22_49_mass": round(f_all + m_all, 1),
            "overall_m_to_f_ratio": round(m_all / max(1.0, f_all), 4),
            "south_asian_share_pct": round((f_sa + m_sa) / max(1.0, f_all + m_all) * 100.0, 2),
            "south_asian_m_to_f_ratio": round(m_sa / max(1.0, f_sa), 4),
        }

    return {
        "n_cells": int(res.weights.size),
        "ipf_iterations": int(res.iterations),
        "ipf_converged": bool(res.converged),
        "max_marginal_l1_error": float(res.max_marginal_l1_error),
        "marginal_l1_errors": {k: float(v) for k, v in res.marginal_l1_errors.items()},
        "total_unmarried_mass": round(float(res.total_mass), 1),
        "n_agents_synthesized": 200_000,
        "metro_diagnostics": metro_stats,
        "ymmv_shock_quantiles_all": summarize_ymmv_quantiles(pop["ymmv_shock"]),
    }


def write_audit_md(summary: dict) -> None:
    sd = summary["speed_dating_fit"]
    fr = summary["fred_labor"]
    hr = summary["hiring"]
    pt = summary["partner"]

    lines = [
        f"> {DISCLAIMER}",
        "",
        "# G1 Calibration Audit — Empirical Micro-Segment Synthesis & `YMMV` Variance",
        "",
        f"_Generated UTC: {summary['generated_utc']} · Elapsed: **`{summary['elapsed_s']:.2f} s`** (`<= 8` CPU threads, Priority-1 claim released)._",
        "",
        "## 1. Empirical Bilateral Choice & `YMMV` Variance (`SpeedDating.arff`, `N = " + f"{sd['complete_cases_fitted']:,}" + "` complete pairs)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total rows parsed / complete fitted | `{sd['total_rows_parsed']:,}` / **`{sd['complete_cases_fitted']:,}`** |",
        f"| Partner yes-rate (overall / male raters / female raters) | `{sd['mean_partner_yes_rate']:.3f}` / `{sd['male_rater_yes_rate']:.3f}` / `{sd['female_rater_yes_rate']:.3f}` |",
        f"| Mutual match rate | `{sd['mean_mutual_match_rate']:.3f}` |",
        f"| Logistic `beta_vertical` (standardized `[0,1]` rating) | **`{sd['beta_vertical_logit']:.3f}`** |",
        f"| Logistic `gamma_homophily` (`samerace`) | `{sd['gamma_homophily_logit']:.3f}` |",
        f"| Female selectivity threshold offset | `{sd['tau_female_selectivity_offset_logit']:.3f}` |",
        f"| McFadden pseudo-R² (observable attributes alone) | **`{sd['mcfadden_pseudo_r2']:.3f}`** |",
        f"| Unexplained latent variance share (**empirical `YMMV` basis**) | **`{sd['unexplained_latent_variance_share'] * 100:.1f}%`** |",
        f"| Calibrated engine `sigma_ymmv` | **`{sd['sigma_ymmv_calibrated']:.3f}`** |",
        "",
        "## 2. FRED Labor-Market Tightness Anchors",
        "",
        "| Series | Peak | Latest | Change vs. Peak |",
        "|---|---|---|---:|",
        f"| Indeed Total US (`IHLIDXUS`) | `{fr['indeed_total_peak']['index']}` ({fr['indeed_total_peak']['date']}) | `{fr['indeed_total_latest']['index']}` ({fr['indeed_total_latest']['date']}) | `{fr['indeed_total_drop_from_peak_pct']:+.2f}%` |",
        f"| Indeed Software Dev US (`IHLIDXUSTPSOFTDEVE`) | `{fr['indeed_software_peak']['index']}` ({fr['indeed_software_peak']['date']}) | `{fr['indeed_software_latest']['index']}` ({fr['indeed_software_latest']['date']}) | **`{fr['indeed_software_drop_from_peak_pct']:+.2f}%`** |",
        f"| JOLTS Openings / Hires (`JTSJOL` / `JTSHIL`, {fr['jolts_openings_latest_date']}) | — | `{fr['jolts_openings_latest_k']:,.0f}k` / `{fr['jolts_hires_latest_k']:,.0f}k` | ratio `{fr['jolts_openings_to_hires_latest']:.2f}×` |",
        "",
        "## 3. Track A — Hiring IPF Calibration (`6,480` Candidate × `540` Vacancy Cells)",
        "",
        f"- **IPF converged:** `{hr['ipf_converged']}` in `{hr['ipf_iterations']}` iterations · **Max marginal L1 error:** **`{hr['max_marginal_l1_error'] * 100:.6f}%`** (`< 1.0%` gate)",
        f"- **Synthesized pools:** `{hr['n_candidates_synthesized']:,}` candidates (`hiring_candidates_200k.parquet`), `{hr['n_vacancies_synthesized']:,}` vacancies (`hiring_vacancies_25k.parquet`)",
        f"- **Software/AI share:** `{hr['software_ai_share'] * 100:.2f}%` · **New-visa-sponsorship share:** `{hr['new_visa_sponsorship_share'] * 100:.2f}%`",
        "",
        "## 4. Track B — Partner-Search IPF Calibration (`10,500` Micro-Segment Cells)",
        "",
        f"- **IPF converged:** `{pt['ipf_converged']}` in `{pt['ipf_iterations']}` iterations · **Max marginal L1 error:** **`{pt['max_marginal_l1_error'] * 100:.6f}%`** (`< 1.0%` gate)",
        f"- **Synthesized pool:** `{pt['n_agents_synthesized']:,}` unmarried agents (`partner_agents_200k.parquet`)",
        "",
        "### Selected Metro Diagnostics (ACS Unmarried Pool Estimates, `22–49` Scaled; `YMMV`)",
        "",
        "| CBSA Metro | Unmarried Mass (est.) | Overall M:F Ratio | South Asian Share | South Asian M:F (ACS Asian Proxy) |",
        "|---|---:|---:|---:|---:|",
    ]
    for metro, st in pt["metro_diagnostics"].items():
        lines.append(
            f"| `{metro}` | {st['unmarried_22_49_mass']:,.0f} | `{st['overall_m_to_f_ratio']:.3f}` | `{st['south_asian_share_pct']:.2f}%` | `{st['south_asian_m_to_f_ratio']:.3f}` |"
        )
    lines.extend(
        [
            "",
            "> *Caveat on `South Asian M:F (ACS Asian Proxy)`:* Public Census Reporter `B12002D` reports marital status by sex for the combined `Asian Alone` group (not disaggregated `B02015` Indian-only marital status). Local `B02015` weights provide South Asian share while `B12002D` supplies the unmarried sex ratio proxy. Full subgroup uncertainty is carried forward into Gate G3 sensitivity bands.",
            "",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    with compute_runner.priority_compute("gate-g1-ipf-calibration", ttl_min=30, threads=8, allow_blackout=True):
        sd_fit = fit_speed_dating_bilateral()
        (DERIVED_DIR / "empirical_bilateral_fit.json").write_text(json.dumps(sd_fit, indent=2) + "\n", encoding="utf-8")
        print(f"[G1] SpeedDating fit: N={sd_fit['complete_cases_fitted']} pseudo_R2={sd_fit['mcfadden_pseudo_r2']:.3f} sigma_ymmv={sd_fit['sigma_ymmv_calibrated']:.3f}")

        census = load_census_all()
        fred = load_fred_metrics()
        print(f"[G1] FRED Software drop from peak: {fred['indeed_software_drop_from_peak_pct']:+.2f}% (ratio vs total: {fred['indeed_software_vs_total_ratio_latest']:.3f})")

        hiring_sum = calibrate_hiring(census, fred, sd_fit["sigma_ymmv_calibrated"])
        print(f"[G1] Hiring IPF: conv={hiring_sum['ipf_converged']} iters={hiring_sum['ipf_iterations']} max_L1={hiring_sum['max_marginal_l1_error']:.2e}")

        partner_sum = calibrate_partner(census, sd_fit["sigma_ymmv_calibrated"])
        print(f"[G1] Partner IPF: conv={partner_sum['ipf_converged']} iters={partner_sum['ipf_iterations']} max_L1={partner_sum['max_marginal_l1_error']:.2e}")

    elapsed = time.perf_counter() - t0
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 3),
        "speed_dating_fit": sd_fit,
        "fred_labor": fred,
        "hiring": hiring_sum,
        "partner": partner_sum,
    }
    (DERIVED_DIR / "g1_calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_audit_md(summary)
    print(f"[G1] Complete in {elapsed:.2f} s -> {AUDIT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
