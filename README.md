# Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

**Course:** EAS 587 — Spring 2026
**Team:** Vaishak G Kumar · Sanika Najan · Hariharaa Sudan S · Rohan Marar
**Phase 1:** Data Acquisition, Cleaning & EDA — complete
**Phase 2:** Machine Learning & Forecasting — complete

---

## Overview

Analysis of Buffalo's 311 non-emergency service request data (1.2M+ records, 2008–present) to uncover patterns in response times, service equity across neighborhoods, and seasonal demand trends. Built on two datasets from the Buffalo Open Data Portal.

**Use Cases:**
1. City planners forecasting seasonal 311 demand to pre-position crews
2. Equity auditors quantifying response time disparities across neighborhoods
3. Housing inspectors identifying high-volume service hotspots
4. Resource managers predicting request types to allocate staff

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
python src/data_collection.py   # Download ~350MB from Buffalo Open Data Portal
python src/data_cleaning.py     # 17 cleaning operations → data/processed/
python src/eda.py               # Generate all visualizations → outputs/
```

> Raw data exceeds 50MB and is not committed. The download script fetches directly
> from the [Buffalo Open Data Portal](https://data.buffalony.gov).

### Phase 2 — Machine Learning

```bash
# Classification (Sanika)
python src/models/train_rf.py            # → outputs/rf_metrics.csv, models/rf_model.pkl
python src/models/train_xgboost.py       # → outputs/xgboost_metrics.csv, models/xgboost_model.pkl
python src/models/train_knn_baseline.py  # → outputs/knn_metrics.csv, models/knn_model.pkl

# Time series forecasting (Vaishak)
python src/models/train_sarima.py      # → outputs/sarima_forecast.png
python src/models/train_prophet.py     # → outputs/prophet_forecast.png, models/prophet_model.pkl

# MCP server — deploy Prophet model as a Claude Desktop tool
python src/mcp/server.py
```

Other teammates' models (Sanika, Hariharaa, Rohan) run similarly via their respective scripts in `src/models/`.

---

## Repository Structure

```
buffalo-311-analysis/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                        # Downloaded CSVs (not committed, >50MB)
│   └── processed/
│       └── cleaning_quality_report.json
├── slides/
│   └── Buffalo 311 Workshop Slides.pptx
├── report/
│   ├── phase1_report.tex
│   └── phase1_report.docx
├── models/
│   ├── prophet_model.pkl           # Trained Prophet model (MCP server)
│   └── sarima_model.pkl
├── src/
│   ├── data_collection.py          # Socrata API download + merge
│   ├── data_cleaning.py            # 17 cleaning operations with audit trail
│   ├── eda.py                      # EDA orchestrator
│   ├── eda_core.py                 # Shared utilities and config
│   ├── eda_temporal.py             # Time-based analysis
│   ├── eda_categorical.py          # Request type and status analysis
│   ├── eda_geographic.py           # Neighborhood and response time analysis
│   ├── models/
│   │   ├── train_sarima.py         # SARIMA(1,1,1)(1,1,1,12) forecasting
│   │   ├── train_prophet.py        # Prophet additive forecasting
│   │   ├── train_rf.py             # Random Forest classification
│   │   ├── train_xgboost.py        # XGBoost gradient boosting
│   │   ├── train_kmeans.py         # K-Means neighborhood clustering
│   │   ├── train_knn.py            # K-NN request type classification
│   │   └── statistical_tests.py    # Kruskal-Wallis + Chi-Square
│   └── mcp/
│       ├── server.py               # FastMCP server exposing Prophet model
│       ├── README.md               # MCP setup and usage docs
│       └── REFLECTION.md           # MCP deployment write-up
└── outputs/                        # All figures and metric CSVs
```

---

## Phase 1 Results

### Key Findings

| Question | Finding |
|----------|---------|
| Volume trend | Grew from ~60k/year (2009) to peak 99,548 in 2022; ~83k in 2023 |
| Slowest neighborhood | Schiller Park: 144.7h median (~6 days) |
| Fastest neighborhood | Central: 58.6h median (~2.4 days) |
| Equity gap | East Side residential ~3× slower than commercial/affluent areas |
| Top request type | Housing Violations (14.8% of all requests) |
| Resolution rate | 99.4% |

### EDA Outputs

| Category | Figures |
|----------|---------|
| Temporal | Seasonal heatmap, YoY comparison, weekday/weekend, time series decomposition |
| Categorical | Request type distribution, status analysis, department breakdown |
| Geographic | Neighborhood map, council district, police district heatmap |
| Response Time | Distribution, by request type, outlier detection, percentile breakdown |
| Statistical | Chi-square (Status × District), Kruskal-Wallis (Response × Neighborhood) |

![Temporal Trends](outputs/eda_temporal_trends.png)
![Response Time](outputs/eda_response_time.png)
![Seasonal Heatmap](outputs/eda_seasonal_heatmap.png)
![Neighborhood Map](outputs/eda_neighborhood_map.png)

### Data Cleaning

17 cleaning operations documented in `src/data_cleaning.py` with full audit trail saved to `data/processed/cleaning_quality_report.json`. Includes datetime parsing, coordinate validation, duplicate removal, response time calculation, and categorical encoding. Verified reproducible in a fresh environment.

---

## Phase 2 Results

### Algorithms

| Algorithm | Type | Owner | Use Case | Status |
|-----------|------|-------|----------|--------|
| SARIMA | Time Series | Vaishak | UC1: Seasonal demand | Done — MAPE 11.8% |
| Prophet | Time Series | Vaishak | UC1: Seasonal demand | Done — MAPE 11.6% |
| Random Forest | Classification | Sanika | UC3: Hotspot ID | Done — Acc 57.96%, Macro F1 0.570 |
| XGBoost | Gradient Boosting | Sanika | UC1: Resource allocation | Done — Acc 60.92%, Macro F1 0.588 |
| KNN Baseline | Classification | Sanika | Comparison baseline | Done — Acc 53.51%, Macro F1 0.537 |
| K-Means | Clustering | Hariharaa | UC3: Geographic hotspots | Done — k=3, silhouette 0.449 |
| K-NN | Classification | Hariharaa | UC4: Service accountability | Done — Acc 53.51%, Macro F1 0.537 |
| Kruskal-Wallis | Statistical Test | Rohan | UC2: Response disparities | Done — H=7240, p<0.001 |
| Chi-Square | Statistical Test | Rohan | UC2: Equity gaps | Done — χ²=8677, p<0.001 |

### Time Series Performance (test period: 2022–2023)

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| SARIMA(1,1,1)(1,1,1,12) | 1,037 | 1,787 | 11.8% |
| Prophet | 1,003 | 1,716 | 11.6% |

![SARIMA Forecast](outputs/sarima_forecast.png)
![Prophet Forecast](outputs/prophet_forecast.png)
![Prophet Components](outputs/prophet_components.png)

### Classification Performance (chronological test period: Mar 25, 2024 to May 10, 2024)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|-------|----------|-----------------|--------------|----------|
| XGBoost | 60.92% | 0.603 | 0.618 | 0.588 |
| Random Forest | 57.96% | 0.575 | 0.599 | 0.570 |
| KNN Baseline | 53.51% | 0.534 | 0.549 | 0.537 |

Sanika's classification models share the same response-time bucket target, feature family, and chronological 80/20 split so the comparison is directly defensible. Tuned metrics are stored in `outputs/classification_model_comparison.csv` and the ready-to-paste report draft is in `report/sanika_phase2_writeup.md`.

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

## Data Sources

| Dataset | Records | Period | Link |
|---------|---------|--------|------|
| 311 Service Requests (Historical) | ~1.1M | Jul 2008 – May 2024 | [whkc-e5vr](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests/whkc-e5vr) |
| 311 Service Requests (Current) | ~100k | May 2024 – present | [3tj7-3tdz](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-May-2024-Present-/3tj7-3tdz) |

---

## Team

| Member | GitHub | Phase 2 Role |
|--------|--------|--------------|
| Vaishak G Kumar | [@Gustav-Proxi](https://github.com/Gustav-Proxi) | SARIMA + Prophet + MCP + README |
| Sanika Najan | [@Sanika0212](https://github.com/Sanika0212) | RF + XGBoost + Report Structure |
| Hariharaa Sudan S | [@Hariharaa13](https://github.com/Hariharaa13) | K-Means + K-NN + Visualizations |
| Rohan Marar | [@Rohan5manza](https://github.com/Rohan5manza) | Statistical Tests + Design Decisions |

---

## Reproducibility

All random seeds fixed (`random_state=42`, `np.random.seed(42)`). Pipeline runs start-to-finish without manual intervention. Install dependencies with `pip install -r requirements.txt`.
