---
title: "EAS 587 — Phase 3 Task Division Plan"
subtitle: "Apache Spark, Delta Lake & Databricks"
date: "April 8, 2026"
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

# Task Assignments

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

**Timeline:**

| Date | Milestone |
|------|-----------|
| Apr 8–9 | Workspace setup, upload data |
| Apr 9–10 | Bronze notebook complete, Delta table saved |
| Apr 10 | Push to GitHub, README updated |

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

**Timeline:**

| Date | Milestone |
|------|-----------|
| Apr 9–11 | Silver notebook: transformations complete |
| Apr 11–13 | Gold notebook: aggregations and feature tables |
| Apr 13 | Both notebooks pushed to GitHub |

---

## Person 3 — Hariharaa Sudan S
### Spark MLlib Models
**Points scope:** Task 1 Step 5 (part of 45 pts)

**Deliverables:**

- **`notebooks/databricks/04_mllib_models.ipynb`** — re-implement **3 Phase 2 models** using Spark MLlib:
  1. **Random Forest Classifier** — predict request type category (from `gold_response_metrics`)
  2. **Gradient Boosted Trees** (XGBoost equivalent in MLlib) — predict late response (binary)
  3. **Linear Regression** — predict response time (in hours)
- For each model, use the **Pipeline API**: `VectorAssembler` → `StandardScaler` → model
- Use **`CrossValidator`** with `ParamGridBuilder` for hyperparameter tuning (at least 2 params per model)
- Output a comparison table: Phase 2 sklearn metrics vs. Phase 3 MLlib metrics
- Save all trained models with `.write().overwrite().save()`

**Timeline:**

| Date | Milestone |
|------|-----------|
| Apr 10–12 | RF + GBT pipelines with CrossValidator |
| Apr 12–14 | Linear regression + all models saved |
| Apr 14–15 | Comparison table written, notebook polished |
| Apr 15 | Push to GitHub |

---

## Person 4 — Rohan Marar
### Additional Data Source, Combined Model & Summary Report
**Points scope:** Task 2 (20 pts) + Task 3 (10 pts) = 30 pts

**Deliverables:**

**Additional Data Source:**

- Identify a complementary dataset. Recommended: **Buffalo Weather Data** (NOAA daily weather for Buffalo, NY — temperature, precipitation, snow) — naturally explains 311 demand spikes
- **`notebooks/databricks/05_additional_data.ipynb`**:
  - Load weather data as Delta table `bronze_weather`
  - Clean and join with `gold_demand_forecast_features` on date key
  - Generate **3+ new insights**, for example:
    1. Snow/precipitation days correlate with spike in pothole & debris requests
    2. Extreme heat linked to increased park/sanitation complaints
    3. Neighborhood response time disparity widens in winter months
  - Train **1 combined model** using features from both sources (e.g., GBT predicting monthly request volume using weather + historical 311 features)

**Summary Report (`Phase3_summary.pdf`, 2–3 pages):**

- Section 1: **Medallion Architecture** — describe Bronze/Silver/Gold transformations
- Section 2: **Spark MLlib Models** — copy the comparison table from Person 3's notebook
- Section 3: **Additional Data Source** — weather data justification, join logic, 3+ insights
- Section 4: **Challenges & Lessons Learned**
- Also write the **Google Doc** version (shared with instructors, Commenter access)

**Timeline:**

| Date | Milestone |
|------|-----------|
| Apr 9–11 | Identify & download weather dataset; Bronze weather table |
| Apr 11–14 | Joins complete, 3 insights documented |
| Apr 14–15 | Combined model trained and saved |
| Apr 17–20 | Summary report drafted (pull content from other notebooks) |
| Apr 21 | Google Doc shared with instructors |
| Apr 23 | Final PDF + `.txt` submission file ready |

---

# Shared Responsibilities

| Task | Owner |
|------|-------|
| Databricks workspace invite & cluster config | Vaishak |
| GitHub branch management | Vaishak |
| Workshop demo (Apr 17) — screen share | Vaishak leads, all present |
| Final `.txt` submission to UBLearns | Rohan |
| Google Doc shared with instructors | Rohan |
| Code review across all notebooks | Everyone |

---

# Critical Path & Timeline

```
Apr  8  ->  Vaishak: workspace + Bronze start
Apr 10  ->  Bronze complete | Sanika: Silver start
Apr 12  ->  Silver complete | Hariharaa: MLlib models
Apr 13  ->  Gold complete   | Rohan: weather joins
Apr 15  ->  ALL notebooks complete + pushed
Apr 16  ->  End-to-end run test (all notebooks in order)
Apr 17  <-- WORKSHOP DEMO  [*]
Apr 20  ->  Report draft complete
Apr 23  ->  Final review + submission prep
Apr 24  <-- FINAL SUBMISSION @ 11:59 PM  [*]
```

---

# Notebook Run Order (for README)

1. `01_bronze_layer.ipynb` — ingest raw 311 data
2. `02_silver_layer.ipynb` — clean and transform
3. `03_gold_layer.ipynb` — business aggregates and ML features
4. `04_mllib_models.ipynb` — Spark MLlib classification and regression
5. `05_additional_data.ipynb` — weather data integration and combined model

---

# Point Distribution Summary

| Task | Points | Owner(s) |
|------|--------|----------|
| Task 1: Databricks + Lakehouse (45 pts total) | | |
| &nbsp;&nbsp;Bronze Layer | ~10 | Vaishak |
| &nbsp;&nbsp;Silver Layer | ~10 | Sanika |
| &nbsp;&nbsp;Gold Layer | ~10 | Sanika |
| &nbsp;&nbsp;MLlib Models | ~15 | Hariharaa |
| Task 2: Additional Data Source | 20 | Rohan |
| Task 3: Summary Report | 10 | Rohan |
| **Total** | **75** | |

> Note: Commit history is reviewed — commit iteratively, not in bulk.
> Use conventional commit messages: `feat:`, `fix:`, `refactor:`, `docs:`
