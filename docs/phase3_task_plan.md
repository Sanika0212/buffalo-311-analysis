---
title: "EAS 587 — Phase 3 Task Division Plan"
subtitle: "Apache Spark, Delta Lake & Databricks"
date: "April 8, 2026 | Last updated: April 24, 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{xcolor}
  - \definecolor{bronzecolor}{RGB}{140,80,20}
  - \definecolor{silvercolor}{RGB}{80,80,80}
  - \definecolor{goldcolor}{RGB}{160,120,0}
---

# Team

| # | Name | Phase 2 Role |
|---|------|-------------|
| 1 | **Vaishak G Kumar** | Time-series forecasting (SARIMA, Prophet) |
| 2 | **Sanika Najan** | Classification (RF, XGBoost, KNN) |
| 3 | **Hariharaa Sudan S** | Classification & statistical analysis |
| 4 | **Rohan Marar** | Clustering (K-Means), EDA |

**Project:** Buffalo 311 Urban Service Delivery Efficiency & Equity Analysis  
**Workshop:** April 17, 2026 &nbsp;|&nbsp; **Final Due:** April 24, 2026 @ 11:59 PM

---

# Status Summary (as of April 24, 2026)

| Deliverable | File | Status |
|-------------|------|--------|
| Bronze Layer | `01_bronze_layer.ipynb` | ✅ Done |
| Silver Layer | `02_silver_layer.ipynb` | ✅ Done |
| Gold Layer | `03_gold_layer.ipynb` | ✅ Done |
| MLlib Models | `04_mllib_models.ipynb` + `.py` | ✅ Done |
| Additional Data + Combined Model | `05_additional_data_v2 (1).ipynb` | ✅ Done |
| Forecasting with Weather Regressors | `06_forecasting_weather_regressors.ipynb` | ✅ Done |
| Anomaly Detection | `07_anomaly_detection (1).ipynb` | ✅ Done |
| Phase 3 Summary PDF | `report/Phase3_summary (1).pdf` | ✅ Done |
| Workshop Demo (Apr 17) | — | ✅ Done |
| README Phase 3 section | `README.md` | ✅ Done |
| **SUBMISSION.txt (Phase 3 version)** | `SUBMISSION.txt` | ❌ Not done — still has Phase 2 content |
| **Google Doc (Phase 3) shared with instructors** | external | ❓ Unverified — Rohan to confirm |

---

# Remaining Tasks Before 11:59 PM Tonight

## 🔴 Critical — Must be done before submission

### 1. Update SUBMISSION.txt for Phase 3 (Rohan)
The current `SUBMISSION.txt` still references Phase 2 content.  
It needs to include:
- Phase 3 GitHub repo link (same repo, confirm it's the right branch)
- Phase 3 Google Doc link (the new Phase 3 report, not Phase 2)
- Phase 3 PDF path: `report/Phase3_summary (1).pdf`
- Names of all Phase 3 notebooks and owners

### 2. Confirm Google Doc is shared with instructors (Rohan)
- Phase 3 summary report must be in a **new or updated** Google Doc
- Share with instructor emails at **Commenter** access
- Paste the link into SUBMISSION.txt

---

## 🟡 Nice to Have (if time permits)

### 3. Rename files with spaces/parentheses (anyone)
Files like `06_forecasting_weather_regressors (1).ipynb` and `07_anomaly_detection (1).ipynb` have spaces and `(1)` suffixes from upload — cleaner names make the repo more professional.

### 4. Verify notebook run order in README
Notebooks 06 and 07 were added after the README was last updated. README currently lists 5 notebooks; should now include 06 and 07.

---

# Task Assignments (original)

## Person 1 — Vaishak G Kumar
### Infrastructure, Bronze Layer & Repo Setup
**Points scope:** Task 1 Steps 1–2 (part of 45 pts)

**Deliverables:**

- Set up shared Databricks workspace; invite all team members
- Upload Buffalo 311 CSV data to Databricks (DBFS or UB Box link)
- **`notebooks/databricks/01_bronze_layer.ipynb`** — load raw data into Spark DataFrame; save as Delta table `bronze_buffalo311` (no cleaning — raw as received)
- Update `notebooks/databricks/` folder structure in GitHub
- Update `README.md` with Phase 3 section: data upload instructions, notebook run order
- Update `requirements.txt` with PySpark/Delta Lake dependencies

**Status: ✅ Complete**

---

## Person 2 — Sanika Najan
### Silver Layer & Gold Layer
**Points scope:** Task 1 Steps 3–4 (part of 45 pts)

**Deliverables:**

- **`notebooks/databricks/02_silver_layer.ipynb`** — read from `bronze_buffalo311`; apply:
  - Handle nulls (drop or impute based on Phase 1 cleaning logic)
  - Fix data types (timestamps, numeric casts)
  - Remove duplicates
  - Standardize string values (e.g., neighborhood names)
  - Save as Delta table `silver_buffalo311`
- **`notebooks/databricks/03_gold_layer.ipynb`** — read from `silver_buffalo311`; create:
  - Response time metrics by neighborhood and request type
  - Monthly/seasonal demand aggregates
  - Neighborhood equity score features
  - Save as Delta table(s) `gold_response_metrics`, `gold_demand_forecast_features`

**Status: ✅ Complete**

---

## Person 3 — Hariharaa Sudan S
### Spark MLlib Models
**Points scope:** Task 1 Step 5 (part of 45 pts)

**Deliverables:**

- **`notebooks/databricks/04_mllib_models.ipynb`** — re-implement **3 Phase 2 models** using Spark MLlib:
  1. **Random Forest Classifier** — predict request type category
  2. **Gradient Boosted Trees** — predict late response (binary)
  3. **Linear Regression** — predict response time (in hours)
- Pipeline API, CrossValidator, comparison table vs Phase 2 sklearn metrics

**Status: ✅ Complete**

---

## Person 4 — Rohan Marar
### Additional Data Source, Combined Model & Summary Report
**Points scope:** Task 2 (20 pts) + Task 3 (10 pts) = 30 pts

**Deliverables:**

- **`notebooks/databricks/05_additional_data_v2 (1).ipynb`** — weather integration + combined model ✅
- **`report/Phase3_summary (1).pdf`** — 2–3 page summary report ✅
- **Google Doc** shared with instructors at Commenter access ❓ (confirm)
- **`SUBMISSION.txt`** updated for Phase 3 ❌ (pending)

**Status: ⚠️ Mostly done — SUBMISSION.txt and Google Doc confirmation pending**

---

# Shared Responsibilities

| Task | Owner | Status |
|------|-------|--------|
| Databricks workspace invite & cluster config | Vaishak | ✅ |
| GitHub branch management | Vaishak | ✅ |
| Workshop demo (Apr 17) | Vaishak leads | ✅ |
| Final `.txt` submission to UBLearns | Rohan | ❌ Pending |
| Google Doc shared with instructors | Rohan | ❓ Confirm |
| Code review across all notebooks | Everyone | ✅ |

---

# Notebook Run Order (updated)

1. `01_bronze_layer.ipynb` — ingest raw 311 data
2. `02_silver_layer.ipynb` — clean and transform
3. `03_gold_layer.ipynb` — business aggregates and ML features
4. `04_mllib_models.ipynb` — Spark MLlib classification and regression
5. `05_additional_data_v2 (1).ipynb` — weather data integration and combined model
6. `06_forecasting_weather_regressors.ipynb` — time-series forecasting with weather regressors
7. `07_anomaly_detection (1).ipynb` — anomaly detection on 311 volume

---

# Point Distribution Summary

| Task | Points | Owner(s) | Status |
|------|--------|----------|--------|
| Bronze Layer | ~10 | Vaishak | ✅ |
| Silver Layer | ~10 | Sanika | ✅ |
| Gold Layer | ~10 | Sanika | ✅ |
| MLlib Models | ~15 | Hariharaa | ✅ |
| Task 2: Additional Data Source | 20 | Rohan | ✅ |
| Task 3: Summary Report | 10 | Rohan | ⚠️ PDF done, submission pending |
| **Total** | **75** | | |

> Note: Commit history is reviewed — commit iteratively, not in bulk.
> Use conventional commit messages: `feat:`, `fix:`, `refactor:`, `docs:`
