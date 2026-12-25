> Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.

# SOURCES — SignalCapPlay Public Aggregate Data Audit (Gate G0)

_Generated UTC: 2026-12-25T02:40:49.110895+00:00 · Verified probes: **`17/17`** · Total probe bytes saved in `data/raw/probes/`: **`1172.2 KB`** (`< 4 MB` Gate G0 cap)._

## Hard Data Governance Rules
- Strictly **public aggregate datasets, open academic benchmarks, bibliographic metadata, and SEC EDGAR filings** — zero private user profiles, zero scraped dating/job accounts, zero PII.
- Every JSON/CSV/ARFF endpoint is content-validated so HTML key-error or block pages fail cleanly.
- Full downloads happen only in Gate G1+ under `data/raw/` (off Drive backup, never committed to Git).

## US Census ACS Aggregates (Census Reporter Keyless API)

| ID | Dataset / Endpoint | HTTP | Valid | Bytes | SHA-256 (first 16) | Gate | License |
|---|---|---:|:---:|---:|---|:---:|---|
| `census_acs_cbsa_asian_marital` | [Tables B02015 (Asian Detailed Groups incl. Asian Indian), B12002D (Asian Marital x Sex x Age), B15002 (Education x Sex) — 5 CBSAs](https://api.censusreporter.org/1.0/data/show/latest?table_ids=B02015,B12002D,B15002&geo_ids=31000US12420,31000US19100,31000US26420,31000US41860,31000US35620) | 200 | **PASS** | 21,940 | `a54926e66bbe17a0` | G1 | Public domain (US Census Bureau ACS via Census Reporter API) |
| `census_acs_cbsa_demographics_all` | [Tables B12001 (Marital x Sex), B03002 (Hispanic/Race), B05003 (Nativity/Citizenship x Sex x Age) — 5 CBSAs](https://api.censusreporter.org/1.0/data/show/latest?table_ids=B12001,B03002,B05003&geo_ids=31000US12420,31000US19100,31000US26420,31000US41860,31000US35620) | 200 | **PASS** | 17,510 | `cbec0601c95ba9db` | G1 | Public domain (US Census Bureau ACS via Census Reporter API) |

## FRED Public Labor & Hiring Cycle Series

| ID | Dataset / Endpoint | HTTP | Valid | Bytes | SHA-256 (first 16) | Gate | License |
|---|---|---:|:---:|---:|---|:---:|---|
| `fred_jolts_openings` | [JOLTS Total Nonfarm Job Openings (JTSJOL)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=JTSJOL) | 200 | **PASS** | 5,020 | `18b1d53fc77699f4` | G1 | Public US BLS series served via FRED (attribution required) |
| `fred_jolts_hires` | [JOLTS Total Nonfarm Hires (JTSHIL)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=JTSHIL) | 200 | **PASS** | 5,000 | `acb0902f4534ee07` | G1 | Public US BLS series served via FRED (attribution required) |
| `fred_indeed_total` | [Indeed Job Postings Index — Total US (IHLIDXUS)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=IHLIDXUS) | 200 | **PASS** | 64,836 | `53c256dfb115acd1` | G1 | Indeed Hiring Lab via FRED (public research use; attribution required) |
| `fred_indeed_software` | [Indeed Job Postings Index — Software Development US (IHLIDXUSTPSOFTDEVE)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=IHLIDXUSTPSOFTDEVE) | 200 | **PASS** | 63,484 | `562de20d3bb5a3d9` | G1 | Indeed Hiring Lab via FRED (public research use; attribution required) |

## Empirical Bilateral Matching & Signaling Benchmarks

| ID | Dataset / Endpoint | HTTP | Valid | Bytes | SHA-256 (first 16) | Gate | License |
|---|---|---:|:---:|---:|---|:---:|---|
| `openml_fisman_speed_dating` | [Fisman et al. (QJE 2006 / RES 2008) Speed Dating Dataset (OpenML 40536, prefix probe 256 KB)](https://www.openml.org/data/v1/download/13153954/SpeedDating.arff) | 206 | **PASS** | 262,144 | `23795c89df358895` | G1 | Public academic benchmark (OpenML ID 40536; cite Fisman, Iyengar, Kamenica & Simonson) |
| `epmc_bruch_newman_2018` | [Bruch & Newman (Science Advances 2018) metadata — Aspirational Pursuit / Desirability Hierarchy](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1126/sciadv.aap9815&format=json) | 200 | **PASS** | 979 | `17c72eaa6d8fd3c6` | G1 | Open bibliographic metadata (Europe PMC API; paper CC BY-NC) |
| `crossref_hitsch_2010` | [Hitsch, Hortacsu & Ariely (AER 2010) metadata — Matching and Sorting in Online Dating](https://api.crossref.org/works/10.1257/aer.100.1.130) | 200 | **PASS** | 5,144 | `1a8611105b036697` | G1 | CC0 bibliographic metadata (Crossref REST API) |
| `crossref_coles_2013` | [Coles, Kushnir & Niederle (AEJ: Micro 2013) metadata — Preference Signaling in Matching Markets](https://api.crossref.org/works/10.1257/mic.5.2.99) | 200 | **PASS** | 4,874 | `b47c7139b3fee380` | G1 | CC0 bibliographic metadata (Crossref REST API) |
| `crossref_kline_2022` | [Kline, Rose & Walters (QJE 2022) metadata — Systemic Discrimination Among Large US Employers](https://api.crossref.org/works/10.1093/qje/qjac024) | 200 | **PASS** | 30,677 | `484903609a603bb9` | G1 | CC0 bibliographic metadata (Crossref REST API) |
| `nrmp_match_portal` | [NRMP Residency Match Historical Data Portal (application inflation & preference signals)](https://www.nrmp.org/match-data/) | 200 | **PASS** | 131,072 | `4696d8db580e9e1a` | G1 | Public summary reports (NRMP; cite original report) |

## SEC EDGAR 10-K Platform Monetization & Subsidy Filings (2015-2025)

| ID | Dataset / Endpoint | HTTP | Valid | Bytes | SHA-256 (first 16) | Gate | License |
|---|---|---:|:---:|---:|---|:---:|---|
| `sec_mtch_current` | [Match Group, Inc. (CIK 0000891103) EDGAR submissions index](https://data.sec.gov/submissions/CIK0000891103.json) | 200 | **PASS** | 160,028 | `a3df861e034ceae7` | G1 | Public domain (US SEC EDGAR) |
| `sec_mtch_pre2020` | [Match Group Holdings II, LLC (CIK 0001575189) EDGAR submissions index (pre-2020 spine)](https://data.sec.gov/submissions/CIK0001575189.json) | 200 | **PASS** | 80,808 | `64344d2241ccc9f5` | G1 | Public domain (US SEC EDGAR) |
| `sec_bmbl` | [Bumble Inc. (CIK 0001830043) EDGAR submissions index](https://data.sec.gov/submissions/CIK0001830043.json) | 200 | **PASS** | 74,127 | `bb5033d7daeb119a` | G1 | Public domain (US SEC EDGAR) |
| `sec_ziprecruiter` | [ZipRecruiter, Inc. (CIK 0001617553) EDGAR submissions index](https://data.sec.gov/submissions/CIK0001617553.json) | 200 | **PASS** | 149,448 | `37790af77a55d4ec` | G1 | Public domain (US SEC EDGAR) |
| `sec_upwork` | [Upwork, Inc. (CIK 0001627475) EDGAR submissions index (Connects paid-boost benchmark)](https://data.sec.gov/submissions/CIK0001627475.json) | 200 | **PASS** | 123,282 | `e2f764a84a54a153` | G1 | Public domain (US SEC EDGAR) |

## Explicit Notes & Gate G1 Additions
- **`api.census.gov` keyless HTML redirect:** Direct `api.census.gov` returns HTTP 200 HTML (`Missing Key`) without an API key; **`api.censusreporter.org`** serves the exact same public US Census Bureau ACS tables as keyless JSON and is pinned as the primary ACS endpoint.
- **NRMP / AAMC ERAS:** `aamc.org` interactive stats endpoint returned HTTP `403` during pre-check and is intentionally excluded from automated scraping. Historical NRMP/ERAS application-inflation tables will be manually transcribed from cited public PDF reports (with page/table provenance) at Gate G1.
- **Note on `openml_fisman_speed_dating`:** Gate G0 stores a `256 KB` prefix range probe (`fisman_speed_dating_probe.arff`); full file is ingested at Gate G1.
- **Note on OkCupid (2014–2016 blog archives) & undisclosed platform internals:** Never treated as unverified gospel. Only peer-reviewed empirical studies (Fisman et al. *QJE 2006*, Hitsch et al. *AER 2010*, Coles et al. *AEJ: Micro 2013*, Bruch & Newman *Science Advances 2018*, Kline et al. *QJE 2022*) and audited `SEC 10-K` filings serve as calibration anchors; any external unarchived figure is explicitly marked as sensitivity-prior or omitted.

## Gate G1 Full Public Aggregate Ingestion

_Ingested UTC: 2026-12-25T03:06:08.553629+00:00 · Verified files: **`15/15`** · Total raw bytes in `data/raw/`: **`14.75 MB`** (manifest: `data/raw/g1_raw_manifest.json`)._

| ID | File (`~/scdata/raw/...`) | HTTP | Valid | Bytes | SHA-256 (first 16) | Note |
|---|---|---:|:---:|---:|---|---|
| `census_acs_batch_1` | `census/census_acs_batch_1.json` | 200 | **PASS** | 145,029 | `ca3baad41b1b8d75` | valid complete JSON |
| `census_acs_batch_2` | `census/census_acs_batch_2.json` | 200 | **PASS** | 144,295 | `86e32e8c23187fdf` | valid complete JSON |
| `census_acs_batch_3` | `census/census_acs_batch_3.json` | 200 | **PASS** | 143,531 | `5d72bad1427f8c84` | valid complete JSON |
| `fred_jtsjol` | `labor/JTSJOL.csv` | 200 | **PASS** | 5,020 | `18b1d53fc77699f4` | valid CSV (311 data rows) |
| `fred_jtshil` | `labor/JTSHIL.csv` | 200 | **PASS** | 5,000 | `acb0902f4534ee07` | valid CSV (311 data rows) |
| `fred_jtsqul` | `labor/JTSQUL.csv` | 200 | **PASS** | 5,000 | `9bc47bf4eb70a177` | valid CSV (311 data rows) |
| `fred_unrate` | `labor/UNRATE.csv` | 200 | **PASS** | 14,241 | `2e01edb288c3e74a` | valid CSV (947 data rows) |
| `fred_ihlidxus` | `labor/IHLIDXUS.csv` | 200 | **PASS** | 64,836 | `53c256dfb115acd1` | valid CSV (2506 data rows) |
| `fred_ihlidxustpsoftdeve` | `labor/IHLIDXUSTPSOFTDEVE.csv` | 200 | **PASS** | 63,484 | `562de20d3bb5a3d9` | valid CSV (2506 data rows) |
| `openml_speed_dating_full` | `matching/SpeedDating.arff` | 200 | **PASS** | 4,996,633 | `121ad0ca93e82c21` | valid complete ARFF |
| `sec_facts_mtch_0000891103` | `sec/mtch_0000891103_companyfacts.json` | 200 | **PASS** | 4,547,838 | `27b375d231fb43a8` | valid complete JSON |
| `sec_facts_mtch_pre2020_0001575189` | `sec/mtch_pre2020_0001575189_companyfacts.json` | 200 | **PASS** | 1,210,400 | `5ca676fb14ef4daf` | valid complete JSON |
| `sec_facts_bmbl_0001830043` | `sec/bmbl_0001830043_companyfacts.json` | 200 | **PASS** | 1,271,516 | `ad0b8286ac7e9475` | valid complete JSON |
| `sec_facts_zip_0001617553` | `sec/zip_0001617553_companyfacts.json` | 200 | **PASS** | 1,206,778 | `2653254ec8847cbc` | valid complete JSON |
| `sec_facts_upwk_0001627475` | `sec/upwk_0001627475_companyfacts.json` | 200 | **PASS** | 1,643,174 | `85719c944bcb6818` | valid complete JSON |
