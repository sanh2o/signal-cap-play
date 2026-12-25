"""Public release integrity tests for SignalCapPlay (Tier 0)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_LOCAL_PREREG_SHA256 = "82e3be6969ec0a00f342059109c21733af670a2a0d84f1a42a2cbd46b8503b46"
DISCLAIMER = (
    "Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching "
    "equilibria model statistical distributions calibrated to public aggregate datasets, "
    "not individual outcomes. Real-world hiring and partner search depend heavily on "
    "unobserved individual attributes, offline networks, timing, and idiosyncratic human "
    "chemistry — YMMV. Independent computational economics and market-design research; "
    "zero private user data."
)


def test_prereg_reversible_sha256_preserved() -> None:
    p = ROOT / "docs" / "PREREG_V1.md"
    assert p.is_file()
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    orig_prefix = "/" + "home" + "/" + "dev" + "/scdata/derived/"
    assert lines[6].count("data/") == 4
    lines[6] = lines[6].replace("data/", orig_prefix)
    reconstructed = "".join(lines).encode("utf-8")
    assert hashlib.sha256(reconstructed).hexdigest() == EXPECTED_LOCAL_PREREG_SHA256


def test_ymmv_disclaimer_and_honest_verdicts() -> None:
    for rel in (
        "README.md",
        "docs/EXECUTIVE_BRIEF.md",
        "docs/SHORT_60S.md",
        "docs/G3_EQUILIBRIUM_REPORT.md",
        "docs/G4_PARETO_REPORT.md",
        "paper/signal_cap_play.tex",
        "site/index.html",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert DISCLAIMER in txt, f"Missing verbatim YMMV disclaimer in {rel}"
        assert "FALSIFIED" in txt, f"Missing honest FALSIFIED verdict in {rel}"


def test_pdfs_and_aggregate_csv_counts() -> None:
    for rel in (
        "paper/signal_cap_play.pdf",
        "site/paper/signal_cap_play.pdf",
        "paper/figures/fig1_sec_era_and_postings.pdf",
        "paper/figures/fig2_g3_equilibria_and_boost_cancellation.pdf",
        "paper/figures/fig3_ymmv_quantile_overlap.pdf",
        "paper/figures/fig4_exploratory_k_pareto_and_shrouded_boost.pdf",
    ):
        fp = ROOT / rel
        assert fp.is_file() and fp.stat().st_size > 10_000
        assert fp.read_bytes()[:5] == b"%PDF-"

    g3 = json.loads((ROOT / "data" / "g3_equilibrium_results.json").read_text(encoding="utf-8"))
    assert g3["hypotheses"]["H1"]["verdict"] == "FALSIFIED"
    assert g3["hypotheses"]["H2"]["verdict"] == "FALSIFIED"
    assert g3["hypotheses"]["H3"]["verdict"] == "FALSIFIED"

    g4 = json.loads((ROOT / "data" / "g4_pareto_frontier.json").read_text(encoding="utf-8"))
    assert g4["analysis_tier"] == "EXPLORATORY_POST_PREREG_V1"
    assert g4["prereg_g3_verdicts_unchanged"]["H1"] == "FALSIFIED"

    assert len(pd.read_csv(ROOT / "data" / "sec_10k_panel.csv")) == 37
    assert len(pd.read_csv(ROOT / "data" / "g3_sobol_64.csv")) == 64
    assert len(pd.read_csv(ROOT / "data" / "g4_pareto_grid.csv")) == 96


def test_static_site_csp_and_bundle() -> None:
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert 'id="tab-guide"' in html and "Plain-English Guide" in html
    scripts = re.findall(r"<script\b[^>]*>", html, flags=re.I)
    assert scripts == ['<script src="vendor/d3.v7.min.js">', '<script src="app.js">']
    assert not re.search(r"\son[a-z]+=", html, flags=re.I)
    assert not re.search(r"\sstyle=", html, flags=re.I)
    assert (ROOT / "site" / "vendor" / "d3.v7.min.js").is_file()
    b = json.loads((ROOT / "site" / "data" / "observatory_bundle.json").read_text(encoding="utf-8"))
    assert b["meta"]["disclaimer"] == DISCLAIMER
    assert b["meta"]["prereg_sha256"] == EXPECTED_LOCAL_PREREG_SHA256


def test_sha256sums_valid() -> None:
    res = subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
