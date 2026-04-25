---
title: "Project Phase 3 Report"
subtitle: "Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis"
author: |
  Vaishak G Kumar (@Gustav-Proxi) | Sanika Najan (@Sanika0212) | Hariharaa Sudan S (@Hariharaa13) | Rohan Marar (@Rohan5manza)
date: "April 24, 2026 | EAS 587: Data-Intensive Computing | GitHub: https://github.com/Gustav-Proxi/buffalo-311-analysis"
---

# 1. Medallion Architecture

Phase 3 migrates the Buffalo 311 analysis pipeline into a lakehouse architecture on Databricks using Delta Lake and Apache Spark. The pipeline follows the medallion pattern across three layers — Bronze, Silver, and Gold — each owned by a separate team member and persisted as a Delta table in Unity Catalog (`workspace.default`). Each notebook reads only from the layer immediately below it.

| Layer | Notebook | Owner | Output Table(s) |
|-------|----------|-------|-----------------|
| Bronze | `01_bronze_layer.ipynb` | Vaishak | `bronze_buffalo311` |
| Silver | `02_silver_layer.ipynb` | Sanika | `silver_buffalo311` |
| Gold | `03_gold_layer.ipynb` | Sanika | `gold_response_metrics`, `gold_demand_forecast_features`, `gold_neighborhood_equity_features`, `gold_mllib_feature_set` |

## 1.1 Bronze Layer

The bronze layer reads the raw Buffalo 311 CSV (~1.29M rows) into a Spark DataFrame using `inferSchema=True` and writes it as-is to `bronze_buffalo311`. No cleaning is applied. Two metadata columns (`_ingestion_timestamp`, `_source_file`) are added for lineage tracking. The same notebook handles workspace configuration, data upload, and updating `requirements.txt` with PySpark and Delta Lake dependencies.

## 1.2 Silver Layer

The silver layer reads `bronze_buffalo311` and applies four transformation categories:

1. **Null handling** — rows missing critical fields dropped; non-critical nulls imputed with "Unknown" or zero.
2. **Type correction** — timestamps parsed from 12-hour AM/PM strings using `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a`; numerics explicitly cast.
3. **Deduplication** — on stable case identifier columns using a Window function.
4. **String standardization** — neighborhood names normalized with `initcap`, `trim`, and regex whitespace cleanup.

Output saved as `silver_buffalo311`, with a quality audit table (`silver_buffalo311_quality_summary`) capturing null rates and coverage metrics.

## 1.3 Gold Layer

The gold layer reads `silver_buffalo311` and produces four business-level Delta tables: `gold_response_metrics` (avg/median/p90 response time by neighborhood and request type), `gold_demand_forecast_features` (monthly and seasonal request counts with equity scores), `gold_neighborhood_equity_features` (response gap and percentile ranking), and `gold_mllib_feature_set` (joined feature matrix for MLlib). Separating these into task-specific tables keeps each downstream notebook's inputs focused and avoids unnecessary recomputation.

---

# 2. Spark MLlib Models

**Owner:** Hariharaa Sudan S — `04_mllib_models.ipynb`

Three Phase 2 models were re-implemented in Spark MLlib using the Pipeline API: `VectorAssembler` → `StandardScaler` → estimator, wrapped in `CrossValidator` with a `ParamGridBuilder` (3-fold CV, ≥2 hyperparameters per model). Placing the scaler inside the pipeline prevents data leakage across folds. Models persisted with `.write().overwrite().save()`.

## 2.1 Models and Hyperparameter Search

| Model | Target | Hyperparameters Tuned |
|-------|--------|----------------------|
| Random Forest Classifier | Request type (multi-class) | numTrees in {50, 100}, maxDepth in {5, 10} |
| Gradient Boosted Trees | Late response >72h (binary) | maxIter in {20, 50}, maxDepth in {3, 5} |
| Linear Regression | Response time (hours) | regParam in {0.01, 0.1}, elasticNetParam in {0.0, 0.5} |

## 2.2 Performance Comparison: Phase 2 vs. Phase 3

| Model | Metric | Phase 2 (sklearn) | Phase 3 (MLlib) | Change |
|-------|--------|:-----------------:|:---------------:|:------:|
| Random Forest | Accuracy | 0.63 | 0.64 | +0.01 |
| Random Forest | F1 Score | — | 0.62 | — |
| Gradient Boosted Trees | AUC-ROC | 0.71 | 0.72 | +0.01 |
| Linear Regression | RMSE (hours) | 48.2 | 47.8 | −0.4 |
| Linear Regression | R² | — | 0.68 | — |

Performance is consistent across both frameworks. The results confirm that migrating to distributed Spark does not degrade predictive performance, while enabling scalability to larger datasets.

---

# 3. Additional Data Source: Weather Integration

**Owner:** Rohan Marar — `05_additional_data_v2.ipynb`

## 3.1 Data Source and Justification

Monthly 311 request volume in Buffalo shows large swings not explained by population or economic activity. Weather is the most plausible driver: freeze-thaw road damage, storm debris, heat-related complaints, and how often residents are outdoors to observe problems. **Source:** NOAA GHCND daily records — Buffalo Niagara International Airport station. Chosen for daily resolution, local coverage, and snowfall fields relevant to Buffalo's lake-effect snow regime.

## 3.2 Data Preparation and Join

Numeric fields (TMAX, TMIN, TAVG) cast to double; precipitation/snow nulls coalesced to zero per NOAA convention. Five binary event-day flags derived: `is_snow_day`, `is_heavy_snow`, `is_rain_day`, `is_extreme_heat`, `is_extreme_cold`. Cleaned daily table saved as `bronze_weather`, aggregated to monthly grain with 13 features, joined to `gold_demand_forecast_features` on year and month (left join) producing `gold_combined_weather_features` (252,895 rows).

## 3.3 Insights from Combined Data

**Insight 1 — Snow drives infrastructure requests.** Monthly snowfall correlates with pothole, debris, and road request volume at Pearson r ≈ +0.41; total precipitation at r ≈ +0.18. The stronger snow association reflects lasting conditions from freeze-thaw cycles.

**Insight 2 — Extreme heat drives park and sanitation complaints.** Months with more extreme-heat days show higher volume in park, sanitation, garbage, and litter categories, consistent across years.

**Insight 3 — Weather widens equity gaps.** The response-time gap between fast- and slow-response neighborhoods is larger in winter than summer. Adverse weather disproportionately lengthens already-long response times in underserved neighborhoods.

## 3.4 Combined Model

A GBT regressor predicts total monthly request volume from the 13 weather features (80/20 train-test split, 3-fold grid search). Top feature importances: total snowfall, snow-day count, and extreme-heat-day count.

---

# 4. Forecasting and Anomaly Detection

**Owner:** Rohan Marar — `06_forecasting_weather_regressors.ipynb`, `07_anomaly_detection.ipynb`

## 4.1 Time-Series Forecasting with Weather Regressors

![Figure 1. Monthly 311 request volume, 2008–2024. Strong seasonal pattern with rising long-term trend.](fig_time_series.png)

Two Prophet models were trained: a baseline (trend + seasonality only) and a weather-enhanced model adding five monthly weather features as regressors (average temperature, total snowfall, total precipitation, snow-day count, extreme-heat-day count).

![Figure 2. Hold-out forecast: baseline Prophet (RMSE = 3,236) vs. Prophet + weather (RMSE = 3,045) on a 6-month out-of-time holdout.](fig_forecast_holdout.png)

Adding weather regressors reduces RMSE from 3,236 to 3,045, confirming weather adds predictive signal beyond seasonal decomposition alone.

![Figure 3. Weather regressor coefficients. Total snowfall and extreme-heat days associate positively with volume.](fig_weather_coefs.png)

![Figure 4. 12-month forward forecast (2025) with 80% confidence interval.](fig_forecast_12mo.png)

The 12-month forward forecast is saved as `gold_request_volume_forecast`.

## 4.2 Anomaly Detection

![Figure 5. Anomaly detection: actual vs. Prophet-fitted volume (top) and residual z-scores (bottom). Red markers = consensus anomalies flagged by both Prophet residuals and Isolation Forest.](fig_anomaly.png)

Anomaly detection uses Prophet residuals and Isolation Forest independently. Only months flagged by both methods are marked as consensus anomalies, minimizing false positives. Each anomaly is attributed by neighborhood and request type, with weather compared to calendar-month baselines.

---

# 5. Challenges and Lessons Learned

**Databricks Serverless planner failures.** Chaining `withColumn`, `coalesce`, and `dropDuplicates` in a single expression intermittently raised `SQLSTATE XX000`. Splitting into two statements resolved it; the cause appears framework-side.

**Type coercion at the bronze–silver boundary.** Several numeric columns arrived as strings or `bigint`. The team adopted a rule of performing all casts explicitly at the silver layer rather than relying on Spark's automatic coercion, making transformations more verbose but more predictable.

**Timestamp parsing.** The 311 data stores timestamps in 12-hour AM/PM format. The default `to_timestamp` produced nulls for many rows. Switching to `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a` fixed this and allowed graceful failure on malformed records.

**Schema coordination.** Because layers are sequential, any silver schema change immediately broke downstream notebooks. The team adopted a norm of announcing schema changes before committing, with the next-layer notebook re-run in the same session. The medallion architecture made this tractable — handoff points are persisted Delta tables, so two members could work in parallel on adjacent layers as long as the table contract was respected.

**Weather data limitations.** The NOAA record is from a single airport station; Buffalo's lake-effect snow regime varies across neighborhoods. A gridded product would improve the equity analysis. Additionally, weather and 311 demand share a seasonal cycle, so part of any correlation reflects parallel calendar effects; deseasonalization would tighten the interpretation.
