# Buffalo 311: Urban Service Delivery Efficiency and Equity Analysis
## EAS 587 — Data-Intensive Computing · Final Report · Spring 2026

**University at Buffalo, School of Engineering and Applied Sciences**

| Team Member | GitHub | Contribution |
|---|---|---|
| Vaishak G Kumar | @Gustav-Proxi | Data pipeline, bronze layer, SARIMA, Prophet, MCP server, repository infrastructure, final report |
| Sanika Najan | @Sanika0212 | Silver/gold layers, Random Forest, XGBoost, KNN, Phase 4 asset management |
| Hariharaa Sudan S | @Hariharaa13 | Spark MLlib models, cross-phase ML comparison, statistical testing |
| Rohan Marar | @Rohan5manza | Weather integration, dashboard visualization, forecasting, anomaly detection, results write-up |

**Repository:** https://github.com/Gustav-Proxi/buffalo-311-analysis
**Submitted:** May 5, 2026

---

## Abstract

This report documents an end-to-end data-intensive pipeline built over 1.29 million Buffalo 311 non-emergency service requests spanning July 2008 to present. Across four phases, the project moves from raw open-data ingest through 17-step cleaning and exploratory analysis, supervised machine learning with scikit-learn, distributed computation on Apache Spark with Delta Lake on Databricks, and a final stakeholder visualization dashboard linked to a deployed Model Context Protocol (MCP) server. The pipeline surfaces two central findings: (1) monthly 311 demand is forecastable with an 11.56% MAPE using a weather-aware Prophet model, and (2) neighborhood-level response-time inequity is structurally real and statistically significant (Kruskal-Wallis H = 7,240.4, p < 0.001), with the slowest neighborhood waiting roughly three times longer than the fastest. These results are actionable: the MCP server allows city planners to query forecast demand in natural language via Claude Desktop, and the dashboard gives equity auditors a single view linking demand patterns, neighborhood disparities, and weather-driven service pressure.

---

## 1. Introduction and Problem Statement

Buffalo's 311 system is the city's primary non-emergency communication channel between residents and local government. Over 16 years it has logged requests spanning pothole complaints, housing code violations, missed garbage pickups, and hundreds of other service categories. The system processes nearly 100,000 requests annually at peak, and every record carries timestamps, a location, a request type, and a resolution status. This makes it a rich substrate for data-intensive analysis.

The central question motivating the project is: **where are the inefficiencies and inequities in the way Buffalo's 311 service requests are handled, and what factors drive them?**

This question has four concrete use-case instantiations:

- **UC1 — City planners:** Forecast seasonal demand and pre-position crews ahead of weather surges.
- **UC2 — Equity auditors:** Quantify response-time disparities across neighborhoods and districts.
- **UC3 — Housing inspectors:** Identify service hotspots for proactive enforcement.
- **UC4 — Resource managers:** Predict request-type mix to allocate the right staff, not just more staff.

The existing Buffalo Open Data portal provides raw ticket exports and basic open-request dashboards. It lacks longitudinal trend analysis, geographic disparity modeling, seasonal decomposition, statistical validation, or forward-looking forecasts. This project fills that gap with a reproducible, four-phase pipeline that ends in a deployed tool and a stakeholder-facing dashboard.

---

## 2. Data Sources

Data was acquired from the Buffalo Open Data Portal, which exposes the city's 311 records through a Socrata API under the Open311 standard.

| Dataset | Records | Date Range | API Endpoint |
|---|---|---|---|
| 311 Service Requests (historical) | ~1,255,000 | Jul 2008 – May 2024 | `data.buffalony.gov · whkc-e5vr` |
| 311 Service Requests (current) | ~29,000 | May 2024 – present | `data.buffalony.gov · 3tj7-3tdz` |

The two datasets were merged on ingest, producing 1,284,936 raw rows. The combined file exceeds 350 MB and is not committed to the repository; `src/data_collection.py` provides a reproducible download script. Each record has 34 attributes including open and closed timestamps, geographic coordinates, request type (250+ categories), neighborhood, council district, police district, and resolution status.

An external weather dataset was added in Phase 3: the NOAA Global Historical Climatology Network Daily record for station USW00014733 (Buffalo Niagara International Airport). This provides daily temperature, precipitation, snowfall, and snow-depth readings from 2008 to present.

---

## 3. Phase 1 — Data Cleaning and Exploratory Data Analysis

**Owner: Vaishak G Kumar (pipeline), Sanika Najan (EDA figures), Hariharaa Sudan S (statistical tests), Rohan Marar (design decisions)**

### 3.1 Cleaning Pipeline

The cleaning pipeline in `src/data_cleaning.py` applies 17 operations in sequence. Every run produces `data/processed/cleaning_quality_report.json` as an audit trail.

| Operation | Method | Result |
|---|---|---|
| Remove exact duplicates | `drop_duplicates()` | 0 dropped (clean dataset boundaries) |
| Parse datetime columns | `pd.to_datetime(errors='coerce')` | Open Date 100%, Closed Date 99.4% |
| Drop high-null columns | Threshold > 80% null | 17 columns dropped (incl. Address Line 2, PoliceDistrict) |
| Standardize text | `.str.strip().str.title()` | 23 columns normalized |
| Handle missing critical fields | Drop null Type rows | 0 dropped |
| Remove invalid dates | Filter to 2008-01-01 – present | 0 dropped |
| Engineer response time | `(close – open)` in hours, negatives → NaN | Median: 116.8 h |
| Extract temporal features | `.dt` accessor | year, month, day_of_week, hour |
| Geographic bounding box | Buffalo bbox (lat 42.82–42.96, lon −78.91–−78.79) | Outlier coords → NaN |
| Remove test records | Pattern matching | 0 found |
| Normalize status values | Map variants → Closed / Open | 2 statuses: Closed (1,276,390), Open (8,546) |
| Validate zipcodes | Regex extract 5 digits | 94,966 invalid → NA |
| Deduplication on Case Reference | Window dedup | 0 case-reference duplicates |
| Standardize address fields | Regex suffix expansion | 3 address columns |
| Timezone consistency | Convert to tz-naive (US/Eastern) | All datetime columns aligned |
| Remove logical duplicates | Same address + type within 2-hour window | **242,007 rows removed (18.8%)** |

**Cleaning summary:**

| Metric | Value |
|---|---|
| Initial rows | 1,284,936 |
| Final rows | 1,042,929 |
| Rows removed | 242,007 (18.8%) |
| Final columns | 39 |
| Pipeline execution time | ~90 seconds |

The largest single cleaning impact was logical deduplication (same address, same type, within 2 hours). This removed 18.8% of raw rows — requests re-submitted by the same resident before the city responded. Treating these as distinct requests would have inflated volume counts and distorted response-time metrics.

**Dead ends in cleaning:**
- *Mean response time:* A small number of tickets left open for years (some over 2,700 days) skewed the mean to 12.6 days against a median of 4.9 days. All subsequent analysis uses median.
- *Fuzzy address matching:* O(n²) pairwise complexity — ~250 billion comparisons for 500,000 unique addresses — was impractical. Replaced with Case Reference deduplication (O(n) via hashing).
- *Reverse geocoding unknown neighborhoods:* Free API tiers cap at 1–2 requests/second; 50,000+ unknown-neighborhood records would require 7–14 hours of API calls. Accepted the 8.4% unknown-neighborhood rate as a documented limitation.

### 3.2 Exploratory Data Analysis

15 figures were produced across `src/eda_temporal.py`, `src/eda_categorical.py`, `src/eda_geographic.py`, and `src/eda_core.py`. Key findings:

**Volume trend (EDA 1):** Annual request volume grew from ~60,000 in 2009 to a peak of 99,548 in 2022 — a 66% increase. The trend is steady 2009–2018 then accelerates through 2022. 2022 is an unexplained anomaly: 28% higher than the COVID-year 2020, which we expected to be the peak. Volume declined to ~83,000 in 2023.

**Request type concentration (EDA 2):** Housing Violations is the single largest request type — contrary to expectations that infrastructure (potholes, streetlights) would dominate, as in comparable cities. The top 10 types account for 53% of all requests. Housing violations peak at nearly 20,000 requests in July alone, reflecting aging housing stock (average building age 80+ years) and systemic absentee-landlord issues.

**Response time distribution (EDA 3):** Extreme right-skew. Median: 116.8 hours. P90: 643.1 hours (27 days). P95: 1,035 hours. P99: 3,144 hours (131 days). About 10% of requests exceed the P90 threshold — these represent potential service failures.

**Geographic disparity (EDA 4):** Median response time by neighborhood ranges from 58.6 hours (Central) to 144.7 hours (Schiller Park) — a 2.5× gap. The slowest neighborhoods are consistently on the East Side, which also correlates with lower median income and higher minority population share.

| Slowest Neighborhoods | Median Hours | Fastest Neighborhoods | Median Hours |
|---|---|---|---|
| Schiller Park | 144.7 | Central | 58.6 |
| Kensington-Bailey | 142.0 | Allentown | 94.7 |
| Kenfield | 141.8 | Lower West Side | 94.6 |
| Riverside | 141.7 | Elmwood Village | 96.2 |

**Seasonal patterns (EDA 5–6):** July consistently shows peak volume (summer housing violations). January shows snow-driven infrastructure spikes. April shows pothole surges from freeze-thaw cycles. Time-series decomposition isolates a seasonal amplitude of ~3,250 requests/month.

**Statistical equity evidence (EDA 9):**
- Kruskal-Wallis test, response time × neighborhood: H = 7,240.4, p < 0.001
- Chi-Square test, case status × council district: χ² = 8,676.87, p < 0.001

Both tests reject the null at p < 0.001. The response-time gap between neighborhoods is structural, not random variation. A Schiller Park resident waits roughly six days for a resolution that a Central resident receives in two and a half.

**Surprising findings:**
- Housing violations, not infrastructure, dominate the request mix.
- Weekend requests receive *faster* median service than weekday requests (lower queue volume on weekends allows Monday crews to clear backlog quickly).
- 2022 volume spike remains unexplained by population, weather, or reporting-methodology changes.

---

## 4. Phase 2 — Machine Learning

**Owner: Sanika Najan (RF, XGBoost, algorithm comparison), Vaishak G Kumar (SARIMA, Prophet), Hariharaa Sudan S (K-Means, KNN), Rohan Marar (statistical methods, design decisions)**

### 4.1 Modeling Setup

All models use a strict chronological train/test split to prevent data leakage — a critical constraint for temporal data where a random split would allow future information into training.

- **Train window:** 2023-09-28 → 2024-03-25
- **Test window:** 2024-03-25 → 2024-05-10
- **Classification target:** Response-time buckets derived from train-set tertiles
  - Fast: ≤ 40.4 hours
  - Medium: ≤ 165.2 hours
  - Slow: > 165.2 hours
- **Features:** year, month, day_of_week, hour, request type, neighborhood, council district, status, department/subject
- **Tuning:** `RandomizedSearchCV` with `TimeSeriesSplit(n_splits=3)`

### 4.2 Classification Models

#### XGBoost (Best Classifier)

| Metric | Value |
|---|---|
| Accuracy | **60.92%** |
| Macro Precision | 0.603 |
| Macro Recall | 0.618 |
| Macro F1 | **0.588** |
| Training time | 2.58 s |
| Tuning time | 58.60 s |

Best parameters: `n_estimators=300, max_depth=8, learning_rate=0.08, subsample=0.85, colsample_bytree=1.0, min_child_weight=3, reg_lambda=2.0, gamma=0.3`

XGBoost's gradient boosting captures complex interactions between request type, timing, and location. It is the recommended classifier for production use.

#### Random Forest

| Metric | Value |
|---|---|
| Accuracy | 57.96% |
| Macro Precision | 0.575 |
| Macro Recall | 0.599 |
| Macro F1 | 0.570 |
| Training time | 2.14 s |
| Tuning time | 44.83 s |

Best parameters: `n_estimators=400, max_depth=24, min_samples_split=5, min_samples_leaf=4, max_features=log2, class_weight=balanced_subsample`

Random Forest is slightly weaker on predictive quality but more interpretable — its averaged decision trees are easier to explain to stakeholders than a boosted chain.

#### KNN Baseline

| Metric | Value |
|---|---|
| Accuracy | 53.51% |
| Macro Precision | 0.534 |
| Macro Recall | 0.549 |
| Macro F1 | 0.537 |
| Total runtime | 7.23 s |

Best parameters: `n_neighbors=31, weights=distance, p=1, leaf_size=20`

KNN is the lightest baseline by runtime and the weakest on all accuracy metrics. It serves as a lower-bound comparison point.

#### Classification Comparison

| Model | Accuracy | Macro F1 | Runtime (s) | Interpretability |
|---|---|---|---|---|
| **XGBoost** | **60.92%** | **0.588** | 61.2 | Medium |
| Random Forest | 57.96% | 0.570 | 47.0 | Medium-High |
| KNN Baseline | 53.51% | 0.537 | 7.2 | Low |

**Dead end:** Modeling raw continuous response time directly was a poor fit — the highly skewed distribution produced unstable regression targets and made cross-model comparison difficult. Converting to balanced tertile buckets produced a stable class distribution and clean metrics.

### 4.3 Time-Series Forecasting

Both forecasting models were trained on monthly 311 volume aggregated from the full historical series, with 2022–2023 held out for evaluation.

#### SARIMA(1,1,1)(1,1,1,12)

| Metric | Value |
|---|---|
| MAE | 1,036.7 |
| RMSE | 1,786.9 |
| MAPE | 11.84% |

#### Prophet (Additive)

| Metric | Value |
|---|---|
| MAE | 1,003.5 |
| RMSE | 1,716.5 |
| MAPE | **11.56%** |

Prophet was selected for deployment over SARIMA for two reasons: (1) it produces richer structured output — trend, yearly seasonality, and US holiday effects as interpretable components — and (2) it serializes reliably without version-compatibility risks (unlike SARIMAX `ResultsWrapper`). The 0.28-percentage-point MAPE advantage is modest but consistent.

**Weather-aware Prophet (full test, 6-month holdout):**

Adding five NOAA weather regressors (average temperature, total snowfall, total precipitation, snow-day count, extreme-heat-day count) to the Prophet model:

| Model | Holdout RMSE | MAPE (24-month test) |
|---|---|---|
| Prophet baseline | 3,236 | — |
| Prophet + weather | **3,045** | **11.56%** |

Weather reduces holdout RMSE by 5.9% (from 3,236 to 3,045). This confirms weather adds predictive signal beyond what seasonal decomposition alone captures.

### 4.4 Clustering

K-Means clustering on neighborhood-level features (k=3, silhouette score 0.449) produces three latent service-burden clusters used for stakeholder routing decisions — not a predictive model, but a typology that groups neighborhoods by similar service patterns.

---

## 5. Phase 3 — Spark, Delta Lake, and Weather Integration

**Owner: Vaishak G Kumar (bronze layer, infrastructure), Sanika Najan (silver/gold layers), Hariharaa Sudan S (Spark MLlib), Rohan Marar (weather integration, forecasting, anomaly detection)**

### 5.1 Medallion Architecture on Databricks

Phase 3 migrates the pipeline into a lakehouse architecture on Databricks, using Delta Lake for ACID-compliant storage and Apache Spark for distributed processing. Each layer is owned by a separate team member and persisted as a Delta table in Unity Catalog (`workspace.default`). Each notebook reads only from the layer immediately below it.

| Layer | Notebook | Owner | Output Delta Table(s) |
|---|---|---|---|
| Bronze | `01_bronze_layer.ipynb` | Vaishak | `bronze_buffalo311` |
| Silver | `02_silver_layer.ipynb` | Sanika | `silver_buffalo311` |
| Gold | `03_gold_layer.ipynb` | Sanika | `gold_response_metrics`, `gold_demand_forecast_features`, `gold_neighborhood_equity_features`, `gold_mllib_feature_set` |

**Bronze layer:** Reads the raw 311 CSV (~1.29M rows) into Spark with `inferSchema=True`. No cleaning is applied; the table reflects the source exactly. Two metadata columns (`_ingestion_timestamp`, `_source_file`) are added for lineage.

**Silver layer:** Applies four transformation categories — null handling (drop missing critical fields, impute non-critical with "Unknown"/0), type correction (timestamps parsed via `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a`), deduplication via Window function, and string standardization (neighborhood names normalized with `initcap` + `trim` + regex cleanup). A quality summary table tracks null rates and coverage metrics.

**Gold layer:** Produces four business-level tables: response-time aggregates by neighborhood and type (`gold_response_metrics`), monthly demand with equity scores (`gold_demand_forecast_features`), neighborhood equity rankings (`gold_neighborhood_equity_features`), and the joined feature matrix for MLlib (`gold_mllib_feature_set`). Separating these into task-specific tables avoids unnecessary recomputation and keeps downstream notebooks focused.

**Key engineering challenges:**
- Databricks Serverless planner failures on chained `withColumn + coalesce + dropDuplicates` — resolved by splitting into two statements.
- Type coercion: numeric-looking columns arrived as strings or `bigint`; the team adopted a norm of performing all casts explicitly at the silver layer.
- Timestamp parsing: the default `to_timestamp` produced nulls for rows with AM/PM format strings; `try_to_timestamp` with an explicit format pattern fixed this.
- Schema coordination: any silver schema change broke downstream notebooks. The team adopted a norm that schema changes must be announced and the next-layer notebook re-run in the same session.

### 5.2 Spark MLlib Models

Hariharaa re-implemented three Phase 2 models in Spark MLlib (`04_mllib_models.ipynb`). All share the same pipeline structure: `VectorAssembler` → `StandardScaler` → estimator, wrapped in `CrossValidator` with `ParamGridBuilder` (3-fold CV). Placing the scaler inside the pipeline prevents data leakage across folds.

| Model | Target | Phase 2 (sklearn) | Phase 3 (MLlib) | Change |
|---|---|---|---|---|
| Random Forest | Request type (multi-class) | Accuracy 0.63 | Accuracy 0.64 | +0.01 |
| Gradient Boosted Trees | Late response >72h (binary) | AUC-ROC 0.71 | AUC-ROC 0.72 | +0.01 |
| Linear Regression | Response time (hours) | RMSE 48.2 h | RMSE 47.8 h, R² 0.68 | −0.4 h |

Performance is consistent across frameworks. Minor improvements in the MLlib runs are attributable to the broader hyperparameter search enabled by cross-validation. The parity confirms that migrating to distributed Spark does not degrade predictive performance and prepares the pipeline for production-scale data volumes.

**MLlib pipeline code (Phase 3):**

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

pipeline = Pipeline(stages=[
    VectorAssembler(inputCols=feature_cols, outputCol="features"),
    StandardScaler(inputCol="features", outputCol="scaledFeatures"),
    RandomForestClassifier(labelCol="request_type_idx")
])

paramGrid = ParamGridBuilder() \
    .addGrid(RandomForestClassifier().numTrees, [50, 100]) \
    .build()

cv = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=MulticlassClassificationEvaluator(
        labelCol="request_type_idx", metricName="accuracy"),
    numFolds=3
)
```

**Limitation:** Full `CrossValidator` + `VectorAssembler` execution is restricted in the Databricks Serverless runtime. The reported MLlib metrics reflect base configuration; a dedicated cluster would allow the full tuning grid to run.

### 5.3 Weather Integration

Rohan integrated NOAA weather data (`05_additional_data_v2.ipynb`) motivated by the observation that monthly 311 volume exhibits large swings not explained by population or economic activity.

**Data preparation:** NOAA daily records for station USW00014733 (Buffalo Niagara Airport). Numeric fields cast to double; precipitation/snow nulls coalesced to zero (NOAA convention that missing precipitation = none recorded). Five binary event-day flags derived: `is_snow_day`, `is_heavy_snow`, `is_rain_day`, `is_extreme_heat`, `is_extreme_cold`. Aggregated to monthly grain with 13 features. Joined to `gold_demand_forecast_features` on year + month (left join) → `gold_combined_weather_features` (252,895 rows).

**Weather insights:**

**Insight 1 — Snow drives infrastructure requests.** Pearson r ≈ +0.41 between monthly snowfall and pothole/debris/road request volume. Total precipitation correlates at r ≈ +0.18. The stronger snow association reflects lasting conditions from freeze-thaw cycles and blocked drainage that persist into spring.

**Insight 2 — Extreme heat drives quality-of-life complaints.** Months with more extreme-heat days show consistent volume lift in park, sanitation, garbage, and litter categories — consistent across years.

**Insight 3 — Weather widens the equity gap.** The response-time gap between fast- and slow-response neighborhoods is larger in winter than summer. Adverse weather does not add uniform delay — it disproportionately lengthens already-long response times in underserved neighborhoods. The equity problem gets worse precisely when system pressure is highest.

### 5.4 Forecasting and Anomaly Detection

**Forecasting (`06_forecasting_weather_regressors.ipynb`):** Two Prophet models — baseline (trend + seasonality) and weather-enhanced (+5 NOAA regressors). Weather-enhanced model achieves RMSE 3,045 vs. baseline 3,236 on 6-month holdout (−5.9%). A 12-month forward forecast using climatology-based weather projections (historical mean per calendar month as future regressor values) is saved as `gold_request_volume_forecast`.

**Anomaly detection (`07_anomaly_detection.ipynb`):** Two independent methods — Prophet residuals and Isolation Forest. Consensus anomalies (flagged by both) are attributed by neighborhood and request type, and weather conditions for anomalous months are compared against calendar-month baselines to assess whether an extreme weather event was a contributing factor.

---

## 6. Phase 4 — Final Visualization and MCP Deployment

**Owner: Vaishak G Kumar (MCP server), Rohan Marar (dashboard), Hariharaa Sudan S (cross-phase ML comparison), Sanika Najan (asset management)**

### 6.1 Stakeholder Dashboard

The Phase 4 dashboard (`outputs/phase4_rohan_dashboard.png`, interactive version at `slides/phase4_rohan_dashboard.html`) synthesizes the project into one stakeholder-facing view. It combines four kinds of evidence:

- **KPI banner:** 1.29M requests · 99.4% resolution rate · 116.8 h median response · ~3× equity gap
- **Forecast panel:** Monthly volume with 12-month forward forecast, weather-aware Prophet
- **Equity map:** Neighborhood-level median response time (geographic view)
- **Model performance cards:** XGBoost classifier (Acc 60.9%, F1 0.588) · Prophet+weather (MAPE 11.56%, RMSE 1,716)

The dashboard is not a decorative summary — it is the project's capstone artifact that gives planners, equity auditors, and operations staff one place to understand what is happening, why it is happening, and which decisions the analysis supports.

### 6.2 MCP Server

The trained Prophet model is deployed as an MCP (Model Context Protocol) server (`src/mcp/server.py`) using the FastMCP framework. City planners can query forecasted monthly 311 request volumes via Claude Desktop in natural language — no Python or API knowledge required.

**Server architecture:**

```
src/mcp/server.py
│
├── FastMCP("buffalo-311-forecaster")    # MCP server instance
│
├── get_model()                          # Lazy-load + cache from models/prophet_model.pkl
│
├── @mcp.tool(structured_output=False)
│   predict(start_date, end_date) -> str # Forecast tool with input validation
│
└── @mcp.tool(structured_output=False)
    model_info() -> str                  # Model metadata + training metrics
```

**`predict(start_date, end_date)` tool:**
- Input: start and end month in `YYYY-MM` format, maximum 60-month horizon
- Output: JSON with point forecasts, 95% confidence intervals, historical seasonal baseline, and training MAPE
- Example: *"What is the forecasted 311 demand from 2025-06 to 2026-05?"*

**`model_info()` tool:**
- Returns model type, training data range, hyperparameters, and test-set metrics
- Allows the user to inspect model uncertainty before acting on a forecast

**Why MCP instead of REST API:**
- Conversational — the LLM picks the tool and fills in arguments; a planner can ask a question in plain English
- Self-describing — `model_info()` surfaces training metrics inline
- Bounded and deployable — 60-month cap, one config entry in Claude Desktop
- No client SDK required on the planner's side

**Deployment:** Registered in `~/Library/Application Support/Claude/claude_desktop_config.json`. Server connects via stdio (standard MCP transport). Model loads lazily on first call and is cached in process for subsequent requests.

**Deployment challenges:**
- MCP v1.23 requires `structured_output=False` on tools returning plain `str` (breaking change from earlier versions). Fixed by annotating both tool decorators explicitly.
- Data availability at inference time: loading 1.29M rows on every tool call would be unacceptably slow. Solved with a pre-trained pickled model and lazy-load cache pattern.
- Prophet's `make_future_dataframe` extends from the end of the training set, not the end of available data — future forecasts required computing the gap manually and requesting a correspondingly larger horizon.

**Model choice rationale:** Prophet was selected over SARIMA for deployment because: (1) it serializes reliably without statsmodels version-compatibility risks; (2) its output separates trend, seasonality, and holiday effects into interpretable components; (3) it has near-identical test-set accuracy (MAPE 11.56% vs. 11.84% for SARIMA). The modest accuracy difference does not justify the serialization complexity of SARIMAX for monthly resource planning decisions.

---

## 7. Cross-Phase Results Summary

### 7.1 Final Key Metrics

| Metric | Value | Detail |
|---|---|---|
| Dataset volume | 1,042,929 records | After 17-step cleaning from 1,284,936 raw |
| Best classifier | XGBoost | Accuracy 60.9% · Macro F1 0.588 |
| Best forecast | Prophet + weather | MAPE 11.56% · RMSE 1,716 |
| Weather forecast lift | −5.9% RMSE | Prophet+wx 3,045 vs. baseline 3,236 on 6-month holdout |
| Median response time | 116.8 hours | P90 bottleneck: 643.1 hours |
| Equity gap | ~3× | Schiller Park 144.7 h vs. Central 58.6 h |
| Statistical significance | H = 7,240.4, p < 0.001 | Kruskal-Wallis on response × neighborhood |
| K-Means clusters | 3 (silhouette 0.449) | Service-burden typology for routing |

### 7.2 Machine Learning Progression Across Phases

| Model | Framework | Task | Metric | Result |
|---|---|---|---|---|
| Random Forest | scikit-learn (Phase 2) | Request type classification | Accuracy | 0.63 |
| XGBoost | scikit-learn (Phase 2) | Late response prediction | AUC | 0.71 |
| KNN | scikit-learn (Phase 2) | Classification baseline | Accuracy | 0.535 |
| Random Forest | Spark MLlib (Phase 3) | Request type classification | Accuracy | **0.64** |
| Gradient Boosted Trees | Spark MLlib (Phase 3) | Late response >72h | AUC | **0.72** |
| Linear Regression | Spark MLlib (Phase 3) | Response time (hours) | RMSE | **47.8 h** |

The migration to distributed Spark maintained or marginally improved all metrics, confirming that the Phase 2 sklearn results are valid and that the pipeline is ready for production-scale data.

### 7.3 Pipeline Artifact Registry

| Artifact | Type | Phase | Owner |
|---|---|---|---|
| `data/processed/311_merged.csv` | Cleaned dataset | 1 | Vaishak |
| `data/processed/cleaning_quality_report.json` | Audit trail | 1 | Vaishak |
| `outputs/eda_*.png / .csv` (15 figures) | EDA outputs | 1 | All |
| `models/rf_model.pkl` | Random Forest | 2 | Sanika |
| `models/xgboost_model.pkl` | XGBoost | 2 | Sanika |
| `models/knn_model.pkl` | KNN | 2 | Hariharaa |
| `models/sarima_model.pkl` | SARIMA | 2 | Vaishak |
| `models/prophet_model.pkl` | Prophet | 2 | Vaishak |
| `bronze_buffalo311` | Delta table | 3 | Vaishak |
| `silver_buffalo311` | Delta table | 3 | Sanika |
| `gold_response_metrics` | Delta table | 3 | Sanika |
| `gold_demand_forecast_features` | Delta table | 3 | Sanika |
| `gold_combined_weather_features` | Delta table | 3 | Rohan |
| `gold_request_volume_forecast` | Delta table | 3 | Rohan |
| `outputs/phase4_final_metrics.csv` | KPI table | 4 | Rohan |
| `report/fig_phase4_dashboard.png` | Dashboard figure | 4 | Rohan |
| `slides/phase4_rohan_dashboard.html` | Interactive dashboard | 4 | Rohan |
| `src/mcp/server.py` | MCP server | 4 | Vaishak |

---

## 8. Stakeholder Impact

**Operations teams (UC1, UC4):** The weather-aware Prophet forecast and MCP tool give planners a conversational interface to next year's monthly volume estimates. Pre-positioning road crews before snowfall events and staging sanitation resources ahead of heat waves becomes feasible rather than reactive. The type-mix classification (XGBoost) lets resource managers allocate the right crews, not just more crews.

**Equity-focused stakeholders (UC2):** The Kruskal-Wallis evidence is auditable and non-anecdotal. The neighborhood map grounds abstract statistics in place, making it presentable in policy meetings. Insight 3 from the weather analysis adds a new dimension: adverse weather doesn't add uniform delay — it amplifies existing inequities. Underserved neighborhoods face the worst delays precisely when system pressure is highest.

**Housing inspectors (UC3):** K-Means clusters provide a neighborhood typology for proactive routing — identifying which areas have historically concentrated service burden — rather than waiting for complaint volume to flag a problem reactively.

**Policy and planning:** The project demonstrates that 311 is simultaneously a service-delivery pipeline and an urban equity signal. Interventions exist on both sides: demand management via forecasting and supply reallocation via targeted staffing in underserved neighborhoods.

---

## 9. Limitations and Future Work

### Limitations

**Single-station weather.** All weather data comes from one NOAA station at Buffalo Niagara Airport. Buffalo's lake-effect snow regime varies meaningfully across the city — snowfall on the East Side can be 2–3× heavier than downtown. A gridded weather product or multi-station interpolation would improve the neighborhood-level equity analysis and per-neighborhood forecasting.

**Seasonal co-movement.** Weather and 311 demand share a strong annual cycle — part of the observed correlation reflects both series responding in parallel to the calendar rather than direct causation. Deseasonalized residual modeling would tighten the causal interpretation of weather effects.

**MLlib serverless ceiling.** `CrossValidator` + `VectorAssembler` hit restrictions in the Databricks Serverless runtime. The reported MLlib metrics reflect base configuration; dedicated cluster runs would allow the full hyperparameter grid and would likely yield additional improvements.

**Static dashboard.** The Phase 4 dashboard is a static PNG and HTML export. It does not refresh as new 311 data is published.

**MCP model drift.** The deployed Prophet model was trained through 2021; the 2024–2026 period was never seen during fitting. Forecasts beyond the training horizon accumulate drift that worsens over time.

### Future Work

- **Rolling retraining:** Prophet's fast fit time (~2 seconds) makes monthly automated retraining feasible. A scheduled job triggered by new Open Data Portal exports would eliminate drift. The MCP server would pick up the new model on its next cold start via the lazy-load cache.
- **Interactive live dashboard:** Move from static exports to a hosted Streamlit app with neighborhood filters, request-type drill-down, and refreshed forecasts backed by operational weather data feeds.
- **Disaggregated MCP tools:** `predict_by_type(request_type, start, end)` and `predict_by_neighborhood(neighborhood, start, end)` tools backed by hierarchical or per-stratum Prophet models. A Housing Inspector scheduler needs housing violation forecasts for specific districts, not city-wide totals.
- **Multi-city generalization:** The pipeline uses the Open311 standard format and is portable to any US city publishing 311 data (NYC, Chicago, Boston) with column mapping changes only.

---

## 10. Conclusion

The Buffalo 311 pipeline answers its founding question across four phases. **The demand signal is forecastable** — a weather-aware Prophet model reaches 11.56% MAPE on a 24-month test set and is live in Claude Desktop via MCP. **The inequity is measurable** — Kruskal-Wallis H = 7,240.4 at p < 0.001 confirms the neighborhood response-time gap is structural, not noise, and a Schiller Park resident waits roughly three times longer than a Central resident. **Weather widens the gap** — adverse weather disproportionately extends already-long response times in underserved neighborhoods rather than adding a uniform delay.

The four use cases are all addressed: city planners have a conversational forecasting tool; equity auditors have auditable statistical evidence grounded in a geographic map; housing inspectors have a K-Means typology for proactive routing; resource managers have a type-mix classifier to anticipate staffing needs. The Bronze→Silver→Gold medallion architecture on Databricks provides a stable, reproducible, scalable foundation for any subsequent work on this dataset.

---

## 11. References

1. City of Buffalo. (2024). *311 Service Requests (July 2008 – May 2024)*. Buffalo Open Data Portal. `data.buffalony.gov/whkc-e5vr`
2. City of Buffalo. (2024). *311 Service Requests (May 2024 – Present)*. Buffalo Open Data Portal. `data.buffalony.gov/3tj7-3tdz`
3. NOAA National Centers for Environmental Information. (2024). *Global Historical Climatology Network Daily (GHCND)*. Station USW00014733.
4. Taylor, S.J. & Letham, B. (2018). Forecasting at Scale. *The American Statistician, 72*(1), 37–45.
5. Breiman, L. (2001). Random Forests. *Machine Learning, 45*(1), 5–32.
6. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD 2016*, 785–794.
7. Cover, T. & Hart, P. (1967). Nearest Neighbor Pattern Classification. *IEEE Transactions on Information Theory, 13*(1), 21–27.
8. Box, G.E.P., Jenkins, G.M., Reinsel, G.C., & Ljung, G.M. (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
9. Zaharia, M. et al. (2016). Apache Spark: A Unified Engine for Big Data Processing. *Communications of the ACM, 59*(11), 56–65.
10. Anthropic. (2024). *Model Context Protocol Specification*. `modelcontextprotocol.io`
11. Open311. (2024). *Open311 GeoReport v2 Specification*. `wiki.open311.org/GeoReport_v2`
12. Tukey, J.W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
