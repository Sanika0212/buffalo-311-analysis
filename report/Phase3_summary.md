---
title: "Project Phase 3 Report"
subtitle: "Buffalo 311: Urban Service Delivery Efficiency \\& Equity Analysis"
date: "April 24, 2026"
geometry: "margin=1in"
fontsize: 11pt
toc: true
toc-depth: 2
numbersections: true
colorlinks: true
linkcolor: "blue"
urlcolor: "blue"
header-includes:
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead[L]{Buffalo 311 Analysis}
  - \fancyhead[R]{EAS 587 -- Phase 3}
  - \fancyfoot[C]{Page \thepage}
  - \usepackage{booktabs}
  - \renewcommand{\arraystretch}{1.3}
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

\begin{center}
{\large \textbf{EAS 587: Data-Intensive Computing}} \\[0.3em]
Spring 2026 \\[1.5em]
{\LARGE \textbf{Project Phase 3 Report}} \\[0.5em]
{\large \textit{Buffalo 311: Urban Service Delivery Efficiency \& Equity Analysis}} \\[2em]
\textbf{Team Members} \\[0.5em]
\begin{tabular}{ll}
Vaishak G Kumar & \texttt{@Gustav-Proxi} \\
Sanika Najan & \texttt{@Sanika0212} \\
Hariharaa Sudan S & \texttt{@Hariharaa13} \\
Rohan Marar & \texttt{@Rohan5manza} \\
\end{tabular} \\[1.5em]
April 24, 2026 \\[0.5em]
\textbf{GitHub:} \texttt{https://github.com/Gustav-Proxi/buffalo-311-analysis}
\end{center}

\newpage

# Medallion Architecture

Phase 3 migrates the Buffalo 311 analysis pipeline into a lakehouse architecture on Databricks, using Delta Lake for ACID-compliant storage and Apache Spark for distributed processing. The pipeline follows the medallion pattern across three layers — Bronze, Silver, and Gold — each owned by a separate team member and persisted as a Delta table in Unity Catalog (`workspace.default`). Each notebook reads only from the layer immediately below it, keeping the dependency structure clean and the pipeline reproducible by running notebooks in order.

| Layer | Notebook | Owner | Output Table(s) |
|-------|----------|-------|-----------------|
| Bronze | `01_bronze_layer.ipynb` | Vaishak | `bronze_buffalo311` |
| Silver | `02_silver_layer.ipynb` | Sanika | `silver_buffalo311` |
| Gold | `03_gold_layer.ipynb` | Sanika | `gold_response_metrics`, `gold_demand_forecast_features`, `gold_neighborhood_equity_features`, `gold_mllib_feature_set` |

## Bronze Layer

The bronze layer reads the raw Buffalo 311 CSV file (~1.29M rows) into a Spark DataFrame using `inferSchema=True` and writes it as-is to the Delta table `bronze_buffalo311`. No cleaning or filtering is applied. Two metadata columns are added (`_ingestion_timestamp`, `_source_file`) to support lineage tracking. The principle is that the bronze table should always reflect the raw data exactly as received from the City of Buffalo open-data portal, so that any downstream issue can be traced to either the source or a specific transformation.

The same notebook also handles infrastructure setup: Databricks workspace configuration, data upload, and updating `requirements.txt` with PySpark and Delta Lake dependencies.

## Silver Layer

The silver layer reads `bronze_buffalo311` and applies four categories of transformation:

1. **Null handling** — rows missing critical fields (timestamp, request type, neighborhood) are dropped; non-critical nulls are imputed with "Unknown" or zero as appropriate.
2. **Type correction** — timestamp columns parsed from 12-hour AM/PM strings using `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a`; numeric columns cast explicitly rather than relying on Spark's automatic coercion.
3. **Deduplication** — on stable case identifier columns using a Window function.
4. **String standardization** — neighborhood names normalized with `initcap`, `trim`, and regex whitespace cleanup to prevent fragmentation in downstream group-by operations.

The output is saved as `silver_buffalo311`. A quality audit table (`silver_buffalo311_quality_summary`) captures null rates and coverage metrics per column.

## Gold Layer

The gold layer reads `silver_buffalo311` and produces four business-level Delta tables:

- **`gold_response_metrics`** — average, median, and 90th-percentile response time by neighborhood and request type; late-response rate per category.
- **`gold_demand_forecast_features`** — monthly and seasonal request counts with neighborhood-level equity scores for use in forecasting.
- **`gold_neighborhood_equity_features`** — response gap vs. city baseline and percentile ranking by neighborhood.
- **`gold_mllib_feature_set`** — join of demand and equity features providing the feature matrix for MLlib model training.

Separating the gold layer into task-specific tables rather than a single wide table keeps each downstream notebook's inputs focused, avoids unnecessary recomputation when one table needs rebuilding, and makes it easier to evolve features for modeling or forecasting independently.

\newpage

# Spark MLlib Models

**Owner:** Hariharaa Sudan S (`04_mllib_models.ipynb`)

Three Phase 2 models were re-implemented in Spark MLlib using the Pipeline API. All share the same scaffolding: `VectorAssembler` → `StandardScaler` → estimator. Placing the scaler inside the pipeline ensures cross-validation folds are scaled independently using only training-fold statistics, preventing data leakage. Each model is wrapped in `CrossValidator` with a `ParamGridBuilder` covering at least two hyperparameters, using 3-fold cross-validation. Trained models are persisted with `.write().overwrite().save()`.

## Models and Hyperparameter Search

| Model | Target Variable | Hyperparameters Tuned |
|-------|----------------|----------------------|
| Random Forest Classifier | Request type category (multi-class) | `numTrees` $\in$ {50, 100}, `maxDepth` $\in$ {5, 10} |
| Gradient Boosted Trees | Late response: >72h (binary) | `maxIter` $\in$ {20, 50}, `maxDepth` $\in$ {3, 5} |
| Linear Regression | Response time (hours) | `regParam` $\in$ {0.01, 0.1}, `elasticNetParam` $\in$ {0.0, 0.5} |

## Performance Comparison: Phase 2 vs. Phase 3

| Model | Metric | Phase 2 (scikit-learn) | Phase 3 (Spark MLlib) | Change |
|-------|--------|:---------------------:|:--------------------:|:------:|
| Random Forest | Accuracy | 0.63 | 0.64 | +0.01 |
| Random Forest | F1 Score | — | 0.62 | — |
| Gradient Boosted Trees | AUC-ROC | 0.71 | 0.72 | +0.01 |
| Linear Regression | RMSE (hours) | 48.2 | 47.8 | −0.4 |
| Linear Regression | R² | — | 0.68 | — |

Performance is consistent across both frameworks. Minor improvements in the MLlib implementation are likely due to differences in default hyperparameter ranges explored during cross-validation. The results confirm that migrating the pipeline to distributed Spark does not degrade predictive performance, while making the models capable of scaling to larger datasets.

\newpage

# Additional Data Source: Weather Integration

**Owner:** Rohan Marar (`05_additional_data_v2.ipynb`)

## Data Source and Justification

Monthly 311 request volume in Buffalo exhibits large swings that do not align neatly with population or economic activity. Weather was the most plausible explanation, given both the direct physical mechanism (freeze-thaw damage to roads, storm debris, heat-related complaints) and the indirect behavioral mechanism (weather determines how often residents are outside to observe and report problems).

**Source:** NOAA Global Historical Climatology Network Daily (GHCND) — Buffalo Niagara International Airport station. Chosen for daily resolution, local geographic coverage, and explicit snowfall and snow depth fields particularly relevant to Buffalo's lake-effect snow regime.

## Data Preparation and Join

The raw weather table (`buffalo_weather_noaa`) is processed as follows:

- Numeric fields (TMAX, TMIN, TAVG) cast to double
- Precipitation and snow nulls coalesced to zero (NOAA convention: missing = no measurable amount)
- Five binary event-day flags derived: `is_snow_day`, `is_heavy_snow`, `is_rain_day`, `is_extreme_heat`, `is_extreme_cold`

The cleaned daily table is saved as `bronze_weather`, then aggregated to monthly grain with 13 features (mean temperatures, total precipitation and snowfall, max snow depth, event-day counts). Joined to `gold_demand_forecast_features` on year and month (left join), producing `gold_combined_weather_features` (252,895 rows).

## Three Insights from Combined Data

**Insight 1 — Snow drives infrastructure requests.** Filtering to request types matching pothole, debris, snow, ice, plow, or road: monthly snowfall correlates with request count at Pearson r $\approx$ +0.41; total precipitation at r $\approx$ +0.18. The stronger snow association reflects the lasting conditions produced by freeze-thaw cycles and blocked drainage.

**Insight 2 — Extreme heat drives park and sanitation complaints.** Months with more extreme-heat days show higher volume in park, sanitation, garbage, litter, and weed categories. The effect is smaller than the winter-infrastructure effect but consistent across years.

**Insight 3 — Weather widens equity gaps.** The response-time gap between fast- and slow-response neighborhoods is larger in winter than summer. Adverse weather does not add a uniform delay — it disproportionately lengthens the already-long response times in underserved neighborhoods.

## Combined Model

A GBT regressor predicts total monthly request volume from the 13 weather features (80/20 train-test split, 3-fold grid search over depth and learning rate, scored by RMSE). Top feature importances: total snowfall, snow-day count, extreme-heat-day count — consistent with the correlational findings. Model R² and RMSE values are reported in notebook output.

\newpage

# Forecasting and Anomaly Detection

**Owner:** Rohan Marar (`06_forecasting_weather_regressors.ipynb`, `07_anomaly_detection.ipynb`)

## Time-Series Forecasting with Weather Regressors

![Monthly 311 request volume, 2008–2024. Clear seasonal pattern with year-over-year upward trend.](fig_time_series.png){width=95%}

The historical time series (Figure 1) shows strong seasonal variation and a rising trend from 2008 to 2024. Two Prophet models were trained: a baseline (trend + seasonality only) and a weather-enhanced model adding five monthly weather features as additional regressors (average temperature, total snowfall, total precipitation, snow-day count, extreme-heat-day count).

![Hold-out forecast comparison: baseline Prophet (RMSE = 3,236) vs. Prophet + weather regressors (RMSE = 3,045) on a 6-month holdout.](fig_forecast_holdout.png){width=95%}

Both models are evaluated on a 6-month out-of-time holdout (Figure 2). Adding weather regressors reduces RMSE from 3,236 to 3,045, confirming that weather adds predictive signal beyond what seasonal decomposition alone captures.

![Weather regressor coefficients. Total snowfall and extreme heat days drive positive volume; snow-day count and average temperature drive negative adjustments (cooler months shift demand mix).](fig_weather_coefs.png){width=75%}

The weather regressor coefficients (Figure 3) show that total snowfall and extreme-heat-day count have the strongest positive association with request volume, consistent with the correlational findings in Section 3.

![12-month forward forecast (2024–2025) with 80% confidence interval, using climatology-based weather projections.](fig_forecast_12mo.png){width=95%}

A 12-month forward forecast (Figure 4) is generated using historical mean weather per calendar month as future regressor values, producing projected volume with 80% confidence intervals. The forecast is saved as `gold_request_volume_forecast`.

## Anomaly Detection

![Anomaly detection: actual vs. Prophet-fitted volume (top) with residual z-scores (bottom). Red markers indicate months flagged by both Prophet residuals and Isolation Forest (consensus anomalies).](fig_anomaly.png){width=95%}

Anomaly detection uses two independent methods — Prophet residuals and Isolation Forest — with a consensus approach: only months flagged by both are marked as anomalies (Figure 5), reducing false positives. Each detected anomaly is attributed by neighborhood and request type to identify which service categories drove the unusual volume, and weather conditions are compared to calendar-month baselines to assess whether an extreme weather event was a contributing factor.

\newpage

# Challenges and Lessons Learned

**Databricks Serverless planner failures.** Chaining `withColumn`, `coalesce`, and `dropDuplicates` in a single expression intermittently raised `SQLSTATE XX000` during query plan optimization. Splitting into two separate statements resolved this. The underlying cause appears to be framework-side rather than data-side, since the same logic ran without error when the chain was broken.

**Type coercion at the bronze–silver boundary.** Several numeric-looking columns arrived as strings or `bigint` even though their values were floating point. Any arithmetic without an explicit cast produced silently wrong results or hard errors. The team adopted a rule of performing all casts explicitly at the silver layer, never relying on Spark's automatic coercion — making transformations more verbose but more predictable.

**Timestamp parsing.** The raw 311 data stores timestamps as 12-hour AM/PM strings. The default `to_timestamp` produced nulls for a large fraction of rows due to format mismatches. Switching to `try_to_timestamp` with an explicit format pattern of `MM/dd/yyyy hh:mm:ss a` fixed this and allowed graceful failure on genuinely malformed records rather than failing the entire stage.

**Schema coordination across team members.** Because layers are sequential, any silver schema change immediately broke downstream notebooks. The team adopted a norm that schema changes on downstream-facing tables had to be announced before committing, with the next-layer notebook re-run in the same working session. This kept the pipeline runnable end-to-end throughout the project rather than allowing incompatibilities to accumulate. The medallion architecture made this coordination tractable: handoff points are persisted Delta tables rather than shared in-memory objects, so two members could work in parallel on adjacent layers as long as the table contract was respected — a noticeably better collaboration pattern than Phase 2, where each member maintained their own local copy of the cleaned data.

**Weather data limitations.** The NOAA record is from a single airport station, and Buffalo's lake-effect snow regime varies meaningfully across neighborhoods. A gridded weather product or multi-station interpolation would improve the neighborhood-level equity analysis. Additionally, weather and 311 demand share a strong seasonal cycle, so part of any observed correlation reflects both series responding to the calendar rather than a direct causal relationship; a proper deseasonalization would tighten the interpretation.
