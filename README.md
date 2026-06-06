<h1 align="center">Buffalo 311 Analysis</h1>

<p align="center"><em>Urban service-delivery efficiency &amp; equity analysis across 1.2 M+ non-emergency requests (2008 – present)</em></p>

<p align="center">
  <img alt="Language" src="https://img.shields.io/badge/language-Python%20%7C%20Jupyter-58A6FF?style=flat-square&logo=python&logoColor=white">
  <img alt="Stack" src="https://img.shields.io/badge/stack-pandas%20%7C%20scikit--learn%20%7C%20Prophet%20%7C%20PySpark-7C3AED?style=flat-square">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Databricks%20%7C%20Delta%20Lake-58A6FF?style=flat-square&logo=databricks&logoColor=white">
  <img alt="Course" src="https://img.shields.io/badge/course-EAS%20587%20Spring%202026-7C3AED?style=flat-square">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#phase-1-results">Phase 1</a> ·
  <a href="#phase-2-results">Phase 2</a> ·
  <a href="#phase-3-databricks--delta-lake">Phase 3</a> ·
  <a href="#phase-4-final-synthesis">Phase 4</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-structure">Structure</a>
</p>

---

## Overview

Analysis of Buffalo's 311 non-emergency service request data (1.2 M+ records, 2008 – present) to uncover patterns in response times, service equity across neighborhoods, and seasonal demand trends. Built on two datasets from the Buffalo Open Data Portal across four progressive phases.

**Use Cases**

1. City planners forecasting seasonal 311 demand to pre-position crews
2. Equity auditors quantifying response time disparities across neighborhoods
3. Housing inspectors identifying high-volume service hotspots
4. Resource managers predicting request types to allocate staff

**Team:** Vaishak G Kumar · Sanika Najan · Hariharaa Sudan S · Rohan Marar — EAS 587, Spring 2026

---

## Quick Start

```bash
git clone https://github.com/Gustav-Proxi/buffalo-311-analysis.git
cd buffalo-311-analysis
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Phase 1 — Data Pipeline

```bash
python src/data_collection.py   # Download ~350 MB from Buffalo Open Data Portal
python src/data_cleaning.py     # 17 cleaning operations → data/processed/
python src/eda.py               # Generate all visualizations → outputs/
```

> Raw data exceeds 50 MB and is not committed. The download script fetches directly
> from the [Buffalo Open Data Portal](https://data.buffalony.gov).

### Phase 2 — Machine Learning

```bash
# Classification (Sanika)
python src/models/train_rf.py            # → outputs/rf_metrics.csv, models/rf_model.pkl
python src/models/train_xgboost.py       # → outputs/xgboost_metrics.csv, models/xgboost_model.pkl
python src/models/train_knn_baseline.py  # → outputs/knn_metrics.csv, models/knn_model.pkl

# Time series forecasting (Vaishak)
python src/models/train_sarima.py        # → outputs/sarima_forecast.png
python src/models/train_prophet.py       # → outputs/prophet_forecast.png, models/prophet_model.pkl

# MCP server — deploy Prophet model as a Claude Desktop tool
python src/mcp/server.py
```

### Phase 4 — Final Assets

```bash
python src/phase4/build_rohan_phase4_assets.py
```

---

## Phase 1 Results

### Key Findings

| Question | Finding |
|---|---|
| Volume trend | Grew from ~60 k/year (2009) to peak 99,548 in 2022; ~83 k in 2023 |
| Slowest neighborhood | Schiller Park: 144.7 h median (~6 days) |
| Fastest neighborhood | Central: 58.6 h median (~2.4 days) |
| Equity gap | East Side residential ~3× slower than commercial/affluent areas |
| Top request type | Housing Violations (14.8% of all requests) |
| Resolution rate | 99.4% |

### EDA Outputs

| Category | Figures |
|---|---|
| Temporal | Seasonal heatmap, YoY comparison, weekday/weekend, time series decomposition |
| Categorical | Request type distribution, status analysis, department breakdown |
| Geographic | Neighborhood map, council district, police district heatmap |
| Response Time | Distribution, by request type, outlier detection, percentile breakdown |
| Statistical | Chi-square (Status × District), Kruskal-Wallis (Response × Neighborhood) |

![Temporal Trends](outputs/eda_temporal_trends.png)

![Response Time by Type](outputs/eda_response_time_by_type.png)

![Seasonal Heatmap](outputs/eda_seasonal_heatmap.png)

![Neighborhood Map](outputs/eda_neighborhood_map.png)

### Data Cleaning

17 cleaning operations documented in `src/data_cleaning.py` with full audit trail saved to `data/processed/cleaning_quality_report.json`. Includes datetime parsing, coordinate validation, duplicate removal, response time calculation, and categorical encoding. Verified reproducible in a fresh environment.

---

## Phase 2 Results

### Algorithms

| Algorithm | Type | Owner | Use Case | Status |
|---|---|---|---|---|
| SARIMA | Time Series | Vaishak | UC1: Seasonal demand | Done — MAPE 11.8% |
| Prophet | Time Series | Vaishak | UC1: Seasonal demand | Done — MAPE 11.6% |
| Random Forest | Classification | Sanika | UC3: Hotspot ID | Done — Acc 57.96%, Macro F1 0.570 |
| XGBoost | Gradient Boosting | Sanika | UC1: Resource allocation | Done — Acc 60.92%, Macro F1 0.588 |
| KNN Baseline | Classification | Sanika | Comparison baseline | Done — Acc 53.51%, Macro F1 0.537 |
| K-Means | Clustering | Hariharaa | UC3: Geographic hotspots | Done — k=3, silhouette 0.449 |
| K-NN | Classification | Hariharaa | UC4: Service accountability | Done — Acc 53.51%, Macro F1 0.537 |
| Kruskal-Wallis | Statistical Test | Rohan | UC2: Response disparities | Done — H=7240, p&lt;0.001 |
| Chi-Square | Statistical Test | Rohan | UC2: Equity gaps | Done — χ²=8677, p&lt;0.001 |

### Time Series Performance (test period: 2022–2023)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| SARIMA(1,1,1)(1,1,1,12) | 1,037 | 1,787 | 11.8% |
| Prophet | 1,003 | 1,716 | 11.6% |

![SARIMA Forecast](outputs/sarima_forecast.png)

![Prophet Forecast](outputs/prophet_forecast.png)

![Prophet Components](outputs/prophet_components.png)

### Classification Performance (chronological test period: Mar 25, 2024 to May 10, 2024)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| XGBoost | 60.92% | 0.603 | 0.618 | 0.588 |
| Random Forest | 57.96% | 0.575 | 0.599 | 0.570 |
| KNN Baseline | 53.51% | 0.534 | 0.549 | 0.537 |

All three classification models share the same response-time bucket target, feature family, and chronological 80/20 split so the comparison is directly defensible. Tuned metrics are stored in `outputs/classification_model_comparison.csv`.

![Classification Comparison](outputs/classification_model_comparison.png)

### MCP Server

The fitted Prophet model is deployed as an MCP server for use with Claude Desktop.

```bash
python src/models/train_prophet.py   # train first
python src/mcp/server.py             # start server
```

Tools exposed:

- `predict(start_date, end_date)` — returns forecasted monthly 311 volume with 95% confidence intervals
- `model_info()` — model metadata, training range, and test metrics

See [`src/mcp/README.md`](src/mcp/README.md) for Claude Desktop configuration and example usage.

---

## Phase 3: Databricks & Delta Lake

Phase 3 migrates the analysis pipeline to **Apache Spark** on **Databricks**, implementing the **Medallion Architecture** (Bronze → Silver → Gold) with **Delta Lake** for ACID transactions and versioning.

### Medallion Architecture

```
Bronze
  workspace.default.bronze_buffalo311
      |
      v
Silver
  workspace.default.silver_buffalo311
      |
      v
Gold
  workspace.default.gold_response_metrics
  workspace.default.gold_demand_forecast_features
  workspace.default.gold_neighborhood_equity_features
  workspace.default.gold_mllib_feature_set
```

### Databricks Setup

1. **Workspace Access:** [Databricks Community Edition](https://community.cloud.databricks.com/) or university-provided workspace
2. **Cluster:** Databricks Runtime 14.x+ with Delta Lake pre-installed
3. **Data Upload:** Upload `311_merged.csv` to DBFS via Data > Add Data > Upload File

```bash
# Download locally first, then upload via Databricks UI
python src/data_collection.py  # Downloads ~350 MB to data/raw/
# Then: Databricks > Data > Add Data > Upload File
# Note the DBFS path, e.g. dbfs:/FileStore/tables/buffalo_311_merged.csv
```

### Notebook Run Order

Run notebooks sequentially in Databricks:

| # | Notebook | Description | Owner | Output |
|---|---|---|---|---|
| 1 | `01_bronze_layer.ipynb` | Ingest raw 311 data | Vaishak | `workspace.default.bronze_buffalo311` Delta table |
| 2 | `02_silver_layer.ipynb` | Clean and transform | Sanika | `workspace.default.silver_buffalo311` Delta table |
| 3 | `03_gold_layer.ipynb` | Business aggregates & features | Sanika | `gold_response_metrics`, `gold_demand_forecast_features`, `gold_neighborhood_equity_features`, `gold_mllib_feature_set` |
| 4 | `04_mllib_models.ipynb` | Spark MLlib models | Hariharaa | Trained models + comparison table |
| 5 | `05_additional_data_v2.ipynb` | Weather data integration | Rohan | Combined model + insights |
| 6 | `06_forecasting_weather_regressors.ipynb` | Weather-aware forecasting | Rohan | Prophet + weather MAPE 11.56% |
| 7 | `07_anomaly_detection.ipynb` | Anomaly detection | Hariharaa | Anomaly flags + visualizations |
| 8 | `08_dashboard.ipynb` | Interactive dashboard | Team | `outputs/phase4_rohan_dashboard.png` |

### Delta Lake Features Used

- **ACID Transactions:** Reliable writes with rollback capability
- **Schema Enforcement:** Prevent bad data from corrupting tables
- **Time Travel:** Query previous versions of data
- **Audit History:** Track all changes with `DESCRIBE HISTORY`

```python
# Read Bronze table
df = spark.read.format("delta").table("workspace.default.bronze_buffalo311")

# Time travel (query previous version)
spark.read.format("delta").option("versionAsOf", 0).table("workspace.default.bronze_buffalo311")
```

---

## Phase 4: Final Synthesis

Phase 4 synthesizes Phases 1–3 into a stakeholder-facing presentation with a cross-framework ML comparison and final visualization package.

### Final Key Metrics

| Metric | Value | Detail |
|---|---|---|
| Best classifier | XGBoost | Accuracy 60.9% \| Macro F1 0.588 |
| Best forecast model | Prophet | MAPE 11.56% \| RMSE 1,716 |
| Median response time | 116.8 hours | P90 bottleneck threshold 643.1 hours |
| Equity gap evidence | Statistically significant | Kruskal-Wallis H = 7,240.4 \| p < 0.001 |
| Weather forecast lift | Confirmed | Prophet MAPE 11.56% vs. SARIMA 11.84% |

### Cross-Phase Model Comparison

| Model | Framework | Task | Metric | Result |
|---|---|---|---|---|
| Random Forest | sklearn | Request type classification | Accuracy | 0.63 |
| XGBoost | sklearn | Late response prediction | AUC | 0.71 |
| KNN | sklearn | Classification baseline | Accuracy | 0.54 |
| Random Forest | MLlib | Request type classification | Accuracy | 0.64 |
| Gradient Boosted Trees | MLlib | Late response prediction | AUC | 0.72 |
| Linear Regression | MLlib | Response time prediction | RMSE | 47.8 h |

Performance is consistent across both frameworks; small improvements in MLlib runs are attributable to the broader hyperparameter search enabled by cross-validation.

### Phase 4 Dashboard

![Phase 4 final dashboard — neighborhood equity, demand forecasting, weather signal, and stakeholder KPIs](report/fig_phase4_dashboard.png)

![Six-month holdout comparison: baseline Prophet (RMSE 3,236) vs. Prophet with weather regressors (RMSE 3,045)](report/fig_forecast_holdout.png)

![Weather-regressor coefficients — snowfall and extreme heat carry the strongest positive relationship with monthly 311 demand](report/fig_weather_coefs.png)

### Phase 4 Assets

| File | Purpose |
|---|---|
| `report/fig_phase4_dashboard.png` | Main dashboard figure for slides and report |
| `report/fig_forecast_holdout.png` | Holdout forecast comparison figure |
| `report/fig_weather_coefs.png` | Weather regressor coefficient figure |
| `slides/phase4_rohan_dashboard.html` | Interactive browser version of the dashboard |
| `slides/rohan_phase4_talk_track.md` | Speaking notes for Rohan's section |
| `outputs/phase4_final_metrics.csv` | KPI table backing the dashboard cards |
| `src/phase4/build_rohan_phase4_assets.py` | Script to regenerate all Phase 4 figures |

---

## Repository Structure

```
buffalo-311-analysis/
├── requirements.txt
├── data/
│   ├── raw/                          # Downloaded CSVs (not committed, >50 MB)
│   └── processed/
│       └── cleaning_quality_report.json
├── notebooks/
│   └── databricks/                   # Phase 3: Databricks notebooks (01–08)
├── outputs/                          # All figures and metric CSVs
├── report/                           # Final report (PDF, LaTeX, DOCX) + figures
├── slides/                           # Presentation decks and talk tracks
├── models/                           # Serialised model artefacts (.pkl)
├── docs/                             # Phase assignment docs and archive
└── src/
    ├── data_collection.py            # Socrata API download + merge
    ├── data_cleaning.py              # 17 cleaning operations with audit trail
    ├── eda.py                        # EDA orchestrator
    ├── eda_core.py / eda_temporal.py / eda_categorical.py / eda_geographic.py
    ├── models/
    │   ├── train_sarima.py           # SARIMA(1,1,1)(1,1,1,12) forecasting
    │   ├── train_prophet.py          # Prophet additive forecasting
    │   ├── train_rf.py               # Random Forest classification
    │   ├── train_xgboost.py          # XGBoost gradient boosting
    │   ├── train_kmeans.py           # K-Means neighborhood clustering
    │   ├── train_knn.py              # K-NN request type classification
    │   └── statistical_tests.py      # Kruskal-Wallis + Chi-Square
    ├── mcp/
    │   ├── server.py                 # FastMCP server exposing Prophet model
    │   ├── README.md                 # MCP setup and usage docs
    │   └── REFLECTION.md             # MCP deployment write-up
    └── phase4/
        └── build_rohan_phase4_assets.py
```

---

## Data Sources

| Dataset | Records | Period | Link |
|---|---|---|---|
| 311 Service Requests (Historical) | ~1.1 M | Jul 2008 – May 2024 | [whkc-e5vr](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests/whkc-e5vr) |
| 311 Service Requests (Current) | ~100 k | May 2024 – present | [3tj7-3tdz](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-May-2024-Present-/3tj7-3tdz) |

---

## Team

| Member | GitHub | Role |
|---|---|---|
| Vaishak G Kumar | [@Gustav-Proxi](https://github.com/Gustav-Proxi) | Data pipeline, bronze layer, forecasting (SARIMA, Prophet), MCP server, repo infrastructure |
| Sanika Najan | [@Sanika0212](https://github.com/Sanika0212) | Silver & gold layers, classification (RF, XGBoost, KNN) |
| Hariharaa Sudan S | [@Hariharaa13](https://github.com/Hariharaa13) | Spark MLlib models, statistical testing |
| Rohan Marar | [@Rohan5manza](https://github.com/Rohan5manza) | Weather integration, dashboard, results write-up |

---

## Reproducibility

All random seeds fixed (`random_state=42`, `np.random.seed(42)`). Pipeline runs start-to-finish without manual intervention. Install dependencies with `pip install -r requirements.txt`.
