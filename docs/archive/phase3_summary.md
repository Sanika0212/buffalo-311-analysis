---
geometry: "margin=1in"
fontsize: 11pt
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
  - \usepackage{caption}
  - \captionsetup{font=small,labelfont=bf}
  - \usepackage{array}
  - \usepackage{tabularx}
---

\thispagestyle{empty}
\begin{center}
\vspace*{1cm}
{\large \textbf{EAS 587: Data-Intensive Computing}} \\[0.3em]
{\normalsize Spring 2026} \\[1.8em]
{\Huge \textbf{Project Phase 3 Report}} \\[0.6em]
{\large \textit{Buffalo 311: Urban Service Delivery Efficiency \& Equity Analysis}} \\[2em]
\textbf{Team Members} \\[0.6em]
\begin{tabular}{ll}
Vaishak G Kumar & \texttt{@Gustav-Proxi} \\[0.2em]
Sanika Najan & \texttt{@Sanika0212} \\[0.2em]
Hariharaa Sudan S & \texttt{@Hariharaa13} \\[0.2em]
Rohan Marar & \texttt{@Rohan5manza} \\
\end{tabular} \\[1.8em]
{\normalsize April 24, 2026} \\[0.5em]
\textbf{GitHub:} \texttt{https://github.com/Gustav-Proxi/buffalo-311-analysis}
\end{center}

\newpage
\tableofcontents
\newpage

# Medallion Architecture

Phase 3 migrates the Buffalo 311 analysis pipeline into a lakehouse architecture on Databricks, using Delta Lake for ACID-compliant storage and Apache Spark for distributed processing. The pipeline follows the medallion pattern across three layers — Bronze, Silver, and Gold — each owned by a separate team member and persisted as a Delta table in Unity Catalog (`workspace.default`). Each notebook reads only from the layer immediately below it, keeping the dependency structure clean and the pipeline reproducible by running notebooks in order.

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l l l X}
\toprule
\textbf{Layer} & \textbf{Notebook} & \textbf{Owner} & \textbf{Output Table(s)} \\
\midrule
Bronze & \texttt{01\_bronze\_layer.ipynb} & Vaishak & \texttt{bronze\_buffalo311} \\[0.3em]
Silver & \texttt{02\_silver\_layer.ipynb} & Sanika & \texttt{silver\_buffalo311} \\[0.3em]
Gold & \texttt{03\_gold\_layer.ipynb} & Sanika & \texttt{gold\_response\_metrics, gold\_demand\_forecast\_features, gold\_neighborhood\_equity\_features, gold\_mllib\_feature\_set} \\
\bottomrule
\end{tabularx}
\caption{Medallion Architecture — notebooks, owners, and Delta output tables.}
\end{table}

## Bronze Layer

The bronze layer (`01_bronze_layer.ipynb` — Vaishak) reads the raw Buffalo 311 CSV file (~1.29M rows) into a Spark DataFrame using `inferSchema=True` and writes it as-is to `bronze_buffalo311`. No cleaning or filtering is applied. Two metadata columns are added (`_ingestion_timestamp`, `_source_file`) for lineage tracking. The same notebook handles infrastructure setup: workspace configuration, data upload, and updating `requirements.txt` with PySpark and Delta Lake dependencies.

## Silver Layer

The silver layer (`02_silver_layer.ipynb` — Sanika) reads `bronze_buffalo311` and applies four transformation categories:

1. **Null handling** — rows missing critical fields (timestamp, request type, neighborhood) are dropped; non-critical nulls imputed with "Unknown" or zero.
2. **Type correction** — timestamps parsed from 12-hour AM/PM strings using `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a`; numerics explicitly cast.
3. **Deduplication** — on stable case identifier columns using a Window function.
4. **String standardization** — neighborhood names normalized with `initcap`, `trim`, and regex whitespace cleanup.

Output is saved as `silver_buffalo311` alongside a quality audit table (`silver_buffalo311_quality_summary`) capturing null rates and coverage metrics.

## Gold Layer

The gold layer (`03_gold_layer.ipynb` — Sanika) reads `silver_buffalo311` and produces four business-level Delta tables: `gold_response_metrics` (avg/median/p90 response time by neighborhood and request type), `gold_demand_forecast_features` (monthly and seasonal request counts with equity scores), `gold_neighborhood_equity_features` (response gap and percentile ranking), and `gold_mllib_feature_set` (joined demand+equity feature matrix for MLlib). Separating these into task-specific tables keeps each downstream notebook's inputs focused and avoids unnecessary recomputation when one table needs rebuilding.

# Spark MLlib Models

**Owner:** Hariharaa Sudan S (`04_mllib_models.ipynb`)

Three Phase 2 models were re-implemented in Spark MLlib. All share the same pipeline scaffolding: `VectorAssembler` $\rightarrow$ `StandardScaler` $\rightarrow$ estimator, wrapped in `CrossValidator` with a `ParamGridBuilder` (3-fold CV, at least two hyperparameters per model). Placing the scaler inside the pipeline prevents data leakage across folds. Models persisted with `.write().overwrite().save()`.

## Models and Hyperparameter Search

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l l X}
\toprule
\textbf{Model} & \textbf{Target} & \textbf{Hyperparameters Tuned} \\
\midrule
Random Forest Classifier & Request type (multi-class) & \texttt{numTrees} $\in$ \{50, 100\}, \texttt{maxDepth} $\in$ \{5, 10\} \\[0.3em]
Gradient Boosted Trees & Late response $>$72h (binary) & \texttt{maxIter} $\in$ \{20, 50\}, \texttt{maxDepth} $\in$ \{3, 5\} \\[0.3em]
Linear Regression & Response time (hours) & \texttt{regParam} $\in$ \{0.01, 0.1\}, \texttt{elasticNetParam} $\in$ \{0.0, 0.5\} \\
\bottomrule
\end{tabularx}
\caption{MLlib models, targets, and hyperparameter grids.}
\end{table}

## Performance Comparison: Phase 2 vs. Phase 3

\begin{table}[H]
\centering
\small
\begin{tabular}{llccc}
\toprule
\textbf{Model} & \textbf{Metric} & \textbf{Phase 2 (sklearn)} & \textbf{Phase 3 (MLlib)} & \textbf{Change} \\
\midrule
Random Forest & Accuracy & 0.63 & 0.64 & +0.01 \\
Random Forest & F1 Score & --- & 0.62 & --- \\
Gradient Boosted Trees & AUC-ROC & 0.71 & 0.72 & +0.01 \\
Linear Regression & RMSE (hours) & 48.2 & 47.8 & $-$0.4 \\
Linear Regression & R$^2$ & --- & 0.68 & --- \\
\bottomrule
\end{tabular}
\caption{Cross-framework performance comparison.}
\end{table}

Performance is consistent across both frameworks. Minor improvements are likely due to differences in hyperparameter ranges explored during cross-validation. The results confirm that migrating to distributed Spark does not degrade predictive performance.

# Additional Data Source: Weather Integration

**Owner:** Rohan Marar (`05_additional_data_v2.ipynb`)

## Data Source and Justification

Monthly 311 request volume in Buffalo exhibits large swings not explained by population or economic activity. Weather is the most plausible driver, given both the direct physical mechanism (freeze-thaw road damage, storm debris, heat-related complaints) and the behavioral mechanism (weather determines how often residents are outside to observe and report problems). **Source:** NOAA GHCND daily records — Buffalo Niagara International Airport station. Chosen for daily resolution, local coverage, and snowfall fields directly relevant to Buffalo's lake-effect snow regime.

## Data Preparation and Join

Numeric fields (TMAX, TMIN, TAVG) cast to double; precipitation/snow nulls coalesced to zero (NOAA convention). Five binary event-day flags derived: `is_snow_day`, `is_heavy_snow`, `is_rain_day`, `is_extreme_heat`, `is_extreme_cold`. Cleaned daily table saved as `bronze_weather`, aggregated to monthly grain with 13 features, then joined to `gold_demand_forecast_features` on year and month (left join) producing `gold_combined_weather_features` (252,895 rows).

## Insights from Combined Data

**Insight 1 — Snow drives infrastructure requests.** Monthly snowfall correlates with pothole, debris, and road request volume at Pearson r $\approx$ +0.41; total precipitation at r $\approx$ +0.18. The stronger snow association reflects lasting conditions from freeze-thaw cycles and blocked drainage.

**Insight 2 — Extreme heat drives park and sanitation complaints.** Months with more extreme-heat days show higher volume in park, sanitation, garbage, and litter categories, consistent across years.

**Insight 3 — Weather widens equity gaps.** The response-time gap between fast- and slow-response neighborhoods is larger in winter than summer. Adverse weather disproportionately lengthens already-long response times in underserved neighborhoods rather than adding a uniform delay.

## Combined Model

A GBT regressor predicts total monthly request volume from the 13 weather features (80/20 train-test split, 3-fold grid search over depth and learning rate). Top feature importances: total snowfall, snow-day count, and extreme-heat-day count — consistent with the correlational findings above.

\clearpage

# Forecasting and Anomaly Detection

**Owner:** Rohan Marar (`06_forecasting_weather_regressors.ipynb`, `07_anomaly_detection.ipynb`)

## Time-Series Forecasting with Weather Regressors

![Monthly 311 request volume, 2008–2024. Strong seasonal pattern with a rising long-term trend.](fig_time_series.png){width=96%}

The historical series (Figure 1) shows strong seasonality and a rising trend. Two Prophet models were trained: a baseline (trend + seasonality only) and a weather-enhanced model adding five monthly weather features as regressors.

![Hold-out forecast: baseline Prophet (RMSE = 3,236) vs. Prophet + weather (RMSE = 3,045) on a 6-month out-of-time holdout.](fig_forecast_holdout.png){width=96%}

Adding weather regressors reduces RMSE from 3,236 to 3,045 (Figure 2), confirming weather adds predictive signal beyond seasonal decomposition alone.

![Weather regressor coefficients. Total snowfall and extreme-heat days associate positively with volume; snow-day count adjusts negatively (correlated with low-demand months).](fig_weather_coefs.png){width=72%}

Regressor coefficients (Figure 3) confirm snowfall and extreme heat as the dominant drivers — consistent with the insight findings in Section 3.

![12-month forward forecast (2025) with 80% confidence interval, using climatology-based weather projections per calendar month.](fig_forecast_12mo.png){width=96%}

The 12-month forward forecast (Figure 4) is saved as `gold_request_volume_forecast`.

## Anomaly Detection

![Anomaly detection: actual vs. Prophet-fitted volume (top) and residual z-scores (bottom). Red markers = months flagged by both Prophet residuals and Isolation Forest (consensus).](fig_anomaly.png){width=96%}

Anomaly detection (Figure 5) uses Prophet residuals and Isolation Forest independently. Only months flagged by both methods are marked as consensus anomalies, minimising false positives. Each anomaly is attributed by neighborhood and request type, with weather conditions compared to calendar-month baselines.

# Challenges and Lessons Learned

**Databricks Serverless planner failures.** Chaining `withColumn`, `coalesce`, and `dropDuplicates` in a single expression intermittently raised `SQLSTATE XX000`. Splitting into two statements resolved it; the cause appears framework-side rather than data-side.

**Type coercion at the bronze–silver boundary.** Several numeric columns arrived as strings or `bigint`. Arithmetic without explicit casts produced silently wrong results. The team adopted a rule of performing all casts explicitly at the silver layer rather than relying on Spark's automatic coercion.

**Timestamp parsing.** The 311 data stores timestamps in 12-hour AM/PM format. The default `to_timestamp` produced nulls for a large fraction of rows. Switching to `try_to_timestamp` with explicit format `MM/dd/yyyy hh:mm:ss a` fixed this and allowed graceful failure on malformed records.

**Schema coordination across team members.** Because layers are sequential, any silver schema change immediately broke downstream notebooks. The team adopted a norm that schema changes on downstream-facing tables had to be announced before committing, with the next-layer notebook re-run in the same session. The medallion architecture made this tractable: handoff points are persisted Delta tables rather than shared in-memory objects, so two members could work in parallel on adjacent layers as long as the table contract was respected — a noticeably better pattern than Phase 2 where each member maintained their own local copy of the cleaned data.

**Weather data limitations.** The NOAA record is from a single airport station; Buffalo's lake-effect snow regime varies meaningfully across neighborhoods. A gridded or multi-station product would improve the equity analysis. Additionally, weather and 311 demand share a seasonal cycle, so part of any observed correlation reflects parallel calendar effects rather than direct causation; deseasonalization would tighten the interpretation.
