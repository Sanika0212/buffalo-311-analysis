# Project Context — Buffalo 311 Analysis

**Course:** EAS 587, Spring 2026
**Team:** Vaishak G Kumar, Sanika Najan, Hariharaa Sudan S, Rohan Marar
**Repo:** github.com/Gustav-Proxi/buffalo-311-analysis
**Current Phase:** Phase 2 — ML & Forecasting (due 2026-03-27)

---

## What This Project Does

Analyzes Buffalo's 311 non-emergency service request data (1.2M+ records, 2008–present) to answer:
1. How do request volumes and types shift seasonally and over 16 years?
2. Which neighborhoods experience inequitable response times?
3. Can we forecast monthly demand to proactively allocate city resources?
4. Can we identify service hotspots and predict request types?

---

## Data

- **Historical:** Buffalo Open Data Portal, dataset `whkc-e5vr` (July 2008–May 2024)
- **Current:** dataset `3tj7-3tdz` (May 2024–present, column name `createddate` differs from historical `open_date`)
- Raw data not committed (>350MB). Scripts fetch from Socrata API or local CSVs in `data/raw/`.
- Processed summaries in `data/processed/`.

---

## Architecture

```
src/
├── data_collection.py      Download from Socrata API
├── data_cleaning.py        17 cleaning operations with audit trail
├── eda.py                  EDA orchestrator
├── eda_core.py / eda_temporal.py / eda_categorical.py / eda_geographic.py
├── models/
│   ├── train_sarima.py     SARIMA(1,1,1)(1,1,1,12) monthly forecasting
│   ├── train_prophet.py    Prophet additive forecasting + US holidays
│   ├── train_rf.py         Random Forest (Sanika)
│   ├── train_xgboost.py    XGBoost (Sanika)
│   ├── train_kmeans.py     K-Means clustering (Hariharaa)
│   ├── train_knn.py        K-NN classification (Hariharaa)
│   └── statistical_tests.py Kruskal-Wallis + Chi-Square (Rohan)
└── mcp/
    ├── server.py           FastMCP server deploying Prophet model
    ├── README.md           Setup and usage docs
    └── REFLECTION.md       MCP deployment write-up (8 marks)

models/
├── prophet_model.pkl       Trained Prophet (used by MCP server)
└── sarima_model.pkl        Trained SARIMA

outputs/                    All figures and metric CSVs
```

---

## Phase 1 Key Findings

- Peak year: 2022 (99,548 requests), up from ~60k in 2009–2013
- Slowest neighborhood: Schiller Park (144.7h median), fastest: Central (58.6h)
- Equity gap: East Side residential ~3× slower than commercial/affluent areas
- Top request type: Housing Violations (14.8%)
- 17 cleaning operations; 97% of geocoordinates were invalid (0,0 or out-of-bounds)

---

## Phase 2 — Vaishak's Deliverables (Complete)

| Deliverable | File | Status |
|-------------|------|--------|
| SARIMA forecasting | `src/models/train_sarima.py` | Done — MAE=1037, MAPE=11.8% |
| Prophet forecasting | `src/models/train_prophet.py` | Done — MAE=1003, MAPE=11.6% |
| MCP server | `src/mcp/server.py` | Done — FastMCP, 2 tools |
| MCP docs | `src/mcp/README.md` | Done |
| MCP reflection | `src/mcp/REFLECTION.md` | Done — 3 sections, 8 marks |
| README update | `README.md` | Done |
| requirements update | `requirements.txt` | Done |

Both models train on 2009–2021 data, test on 2022–2023, forecast 12 months ahead.
Data is fetched from Socrata API (monthly aggregations) — no need to download full CSVs.

---

## Running the Full Pipeline

```bash
pip install -r requirements.txt

# Phase 1
python src/data_collection.py
python src/data_cleaning.py
python src/eda.py

# Phase 2 — time series
python src/models/train_sarima.py
python src/models/train_prophet.py

# MCP server (after training)
python src/mcp/server.py
```
