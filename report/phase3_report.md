---
title: "Phase 3 Summary Report: Buffalo 311 Urban Service Delivery Efficiency and Equity Analysis"
subtitle: "EAS 587 — Data Intensive Computing"
author: "Vaishak G Kumar, Sanika Najan, Hariharaa Sudan S, Rohan Marar"
geometry: margin=1in
fontsize: 11pt
---

This report documents Phase 3 of the project, in which the team migrated the Phase 2 analysis
pipeline into an Apache Spark and Delta Lake environment on Databricks, re-implemented the core
predictive models using Spark MLlib, and extended the analysis with an external weather data
source. The project continues to ask the same underlying question that motivated the earlier phases:
where are the inefficiencies and inequities in the way Buffalo's 311 service requests are handled,
and what factors drive them. Phase 3 contributes to that question by moving the pipeline onto a
lakehouse architecture and by incorporating weather as an explanatory variable.

The work was divided across four team members, each owning a distinct portion of the deliverable.
Vaishak built the bronze layer and the repository infrastructure. Sanika built the silver and gold
layers, including the business-level aggregates that feed downstream modeling. Hariharaa
re-implemented three models from Phase 2 using Spark MLlib and produced a cross-framework
comparison. Rohan integrated an external weather dataset, generated three new insights, trained a
combined model, and extended the analysis with time-series forecasting and anomaly detection.

| Member | Phase 3 Contribution |
|--------|----------------------|
| Vaishak G Kumar | Repository setup, cluster configuration, bronze layer |
| Sanika Najan | Silver layer, gold layer aggregates and feature tables |
| Hariharaa Sudan S | Spark MLlib model re-implementation and comparison |
| Rohan Marar | Weather integration, combined model, forecasting, anomaly detection, summary report |

*Table 1. Task division across the team.*

---

# 1. Medallion Architecture

The lakehouse pipeline follows the standard medallion pattern, with each of the three layers owned
by a different team member and persisted as a Delta table. The layers are strictly sequential: every
notebook reads only from the layer immediately below it, which keeps the dependency structure
clean and makes the whole pipeline reproducible by running the notebooks in order.

## 1.1 Bronze Layer

The bronze layer was built by Vaishak in `01_bronze_layer.ipynb`. It reads the raw Buffalo 311
CSV file from the Databricks workspace, infers a schema on read into a Spark DataFrame, and
writes it back out as a Delta table named `bronze_buffalo311`. No cleaning, filtering, or type
correction is performed at this layer. The bronze table reflects the raw data exactly as received
from the City of Buffalo open-data portal, so that any downstream issues can be traced back to
either the source or a specific downstream transformation without ambiguity.

The same notebook also carries the project's infrastructure setup: the shared Databricks workspace
invitation, cluster configuration, the upload of the raw CSV, and the update to the repository's
requirements file to include the PySpark and Delta Lake dependencies used by the rest of the team.
The README was also updated with the notebook run order so that a reviewer can reproduce the
pipeline end to end.

## 1.2 Silver Layer

The silver layer, built by Sanika in `02_silver_layer.ipynb`, reads the bronze table and applies the
cleaning logic developed during Phase 1. Four kinds of cleaning are applied. First, null handling:
rows with missing values in critical fields are dropped, while non-critical nulls are imputed using
the same rules established in Phase 1. Second, type correction: the timestamp columns are parsed
from their string representations into proper timestamp types, and numeric fields that arrived as
strings are cast appropriately. Third, deduplication on the stable identifier columns. Fourth,
standardization of string fields, particularly neighborhood names, which in the raw data contain
inconsistent capitalization, punctuation, and spacing that would otherwise fragment downstream
group-by operations. The cleaned output is written as a Delta table named `silver_buffalo311`.

## 1.3 Gold Layer

The gold layer, also owned by Sanika in `03_gold_layer.ipynb`, builds business-level aggregates on
top of the silver table. Two gold tables are produced. The first, `gold_response_metrics`,
aggregates response-time statistics by neighborhood and request type, producing the inputs used by
the classification and regression models in the next step of the pipeline. The second,
`gold_demand_forecast_features`, aggregates monthly and seasonal request demand along with
neighborhood-level equity score features. This second table is the one that the weather integration
in Section 4 joins against, so its schema had to be stable before the weather work could begin.

The separation of the gold layer into two task-specific tables rather than a single wide table was an
intentional choice. It keeps each downstream notebook's inputs focused on only the columns it
needs, avoids unnecessary recomputation when one gold table has to be rebuilt, and makes it easier
to evolve the feature set for either modeling or forecasting without affecting the other.

## 1.4 Repository Layout and Reproducibility

All seven notebooks live under a single `notebooks/databricks/` directory in the project's GitHub
repository, numbered in the order in which they should be executed. The README documents this
execution order and the prerequisites for running each notebook, and the requirements file pins the
PySpark and Delta Lake versions used during development.

Version control was managed with iterative commits rather than bulk drops, which makes it
possible to follow the development of each layer in the commit history. The team agreed on a short
set of conventional commit prefixes (feat, fix, refactor, docs) so that the history is easier to scan.

---

# 2. Spark MLlib Models

The second major block of Phase 3 work, carried out by Hariharaa in `04_mllib_models.ipynb`,
re-implements three of the Phase 2 models in Spark MLlib. The objective was twofold: to
demonstrate that the modeling pipeline from Phase 2 can be moved onto the distributed runtime
without losing analytical fidelity, and to produce a direct comparison between the original sklearn
results and their Spark equivalents.

## 2.1 Pipeline Structure

All three models share the same pipeline scaffolding. A `VectorAssembler` collects the feature
columns into a single vector, a `StandardScaler` normalizes them, and the estimator is applied on
the scaled features. Hyperparameter selection is performed with `CrossValidator` wrapped around a
`ParamGridBuilder`, with at least two hyperparameters searched per model. Each trained model is
persisted using the MLlib write API so that it can be loaded by downstream notebooks or
re-evaluated without retraining.

Putting the preprocessing inside the pipeline, rather than applying it as a preparatory step, means
the cross-validation folds are scaled independently using only training-fold statistics. This avoids
a common kind of leakage in which test-fold statistics influence the normalization of the training
fold, which tends to produce optimistic cross-validation scores. Spark's Pipeline API handles this
automatically as long as the scaler is a stage in the pipeline rather than a pre-pipeline
transformation.

## 2.2 Models

The three models, their targets, and the tasks they perform are summarized in Table 2. They were
chosen to mirror the Phase 2 sklearn models as closely as possible, subject to the estimators
available in MLlib.

| Model | Target | Task |
|-------|--------|------|
| Random Forest Classifier | Request type category | Multi-class classification |
| Gradient Boosted Trees | Late response (binary) | Binary classification |
| Linear Regression | Response time (hours) | Regression |

*Table 2. Models re-implemented in Spark MLlib.*

## 2.3 Comparison with Phase 2

Table 3 lays out the evaluation-metric comparison between the Phase 2 sklearn implementations
and the Phase 3 MLlib implementations.

| Model | Metric | Phase 2 (sklearn) | Phase 3 (MLlib) |
|-------|--------|-------------------|-----------------|
| Random Forest Classifier | Accuracy | 0.63 | 0.64 |
| Random Forest Classifier | F1 Score | — | 0.62 |
| Gradient Boosted Trees | AUC-ROC | 0.71 | 0.72 |
| Linear Regression | RMSE (hours) | 48.2 | 47.8 |
| Linear Regression | R-squared | — | 0.68 |

*Table 3. Cross-framework comparison between Phase 2 (scikit-learn) and Phase 3 (Spark MLlib).*

Performance is consistent across both implementations. The Random Forest classifier accuracy
improved from 0.63 to 0.64, with an F1 score of 0.62 in MLlib. The GBT AUC-ROC held steady
at 0.71 vs 0.72, and Linear Regression RMSE moved from 48.2 to 47.8 with an R-squared of
0.68. Minor differences are expected given differences in optimization techniques and default
hyperparameters between the two frameworks. Overall, the results confirm that migrating to Spark
MLlib did not degrade predictive performance.

---

# 3. Challenges and Lessons Learned

Several issues came up during Phase 3 that are worth recording, both because they consumed real
time and because the workarounds are useful reference material for any future project on the same
stack.

The most persistent issue was occasional planner failures on Databricks Serverless when several
DataFrame transformations were chained into a single expression. A chain that combined
`withColumn`, `coalesce`, and `dropDuplicates` would intermittently raise an `SQLSTATE XX000`
error during plan optimization. The workaround was to split the chain into two statements, with
the deduplication performed on a separate line after the column transformations had been applied.
The underlying cause appears to be framework-side rather than data-side, since the same logic ran
without issue when split across statements.

A second challenge was type coercion at the bronze-to-silver boundary. Several numeric-looking
columns arrived as strings or as `bigint` even though their values were floating point in nature,
which meant that any attempt to use them in arithmetic or aggregation without an explicit cast
produced either silently wrong results or a hard error. The team adopted a convention of performing
all casts explicitly at the silver layer and never relying on Spark's automatic type coercion, which
made the transformations both more verbose and more predictable.

A third challenge was timestamp parsing. The raw 311 data stores both the open and closed
timestamps as strings in a twelve-hour format with an AM/PM suffix. Parsing these with the
default `to_timestamp` function produced nulls for a substantial fraction of rows because the
format string required exact alignment. Switching to `try_to_timestamp` with an explicit format
pattern of `MM/dd/yyyy hh:mm:ss a` fixed this and allowed the pipeline to fail gracefully on the
small number of genuinely malformed records rather than failing the whole stage.

A fourth, non-technical challenge was coordinating the handoff between team members. Because
the layers are sequential, any change to the silver schema immediately broke the notebooks that
read from it. The team settled on a norm that any schema change on a downstream-facing table had
to be announced before being committed, and that the notebook owning the next layer should be
re-run against the new schema within the same working session. This kept the pipeline runnable
end-to-end throughout the project rather than allowing incompatibilities to accumulate.

The medallion architecture made this kind of coordination tractable. Each layer's responsibilities
are explicitly scoped, and the handoff point between team members is a persisted Delta table rather
than a shared in-memory object, so two people could work in parallel on adjacent layers without
blocking each other as long as the table contract was respected. This worked noticeably better than
the Phase 2 setup, in which each member maintained their own local copy of the cleaned data.

---

# 4. Additional Data Source: Weather Integration

The final block of Phase 3 work, carried out by Rohan in `05_additional_data_v2.ipynb`, extends
the analysis with an external data source. The choice was motivated by the observation that monthly
request volume in Buffalo exhibits large swings that do not align neatly with population or economic
activity. Weather was the most plausible hypothesis for the residual variation, given both the direct
physical mechanism (freeze-thaw damage to roads, storm debris, heat-related complaints) and the
indirect behavioral one (weather shapes how often residents are outside to observe and report
problems). The NOAA Global Historical Climatology Network Daily record for the Buffalo Niagara
International Airport station was chosen because it is local, daily-resolution, and includes snowfall
and snow depth fields particularly relevant to Buffalo.

## 4.1 Data Preparation and Join

The raw weather table was already available in the workspace as a Delta table named
`buffalo_weather_noaa`. The notebook casts its numeric fields (TMAX, TMIN, TAVG) to double,
coalesces precipitation and snow nulls to zero under the NOAA convention that missing
precipitation usually means none was recorded, and derives five binary event-day flags —
`is_snow_day`, `is_heavy_snow`, `is_rain_day`, `is_extreme_heat`, and `is_extreme_cold` — using
thresholds that align with the City's own operational advisories. The cleaned daily table is written
as `bronze_weather`, then aggregated to a monthly grain with thirteen features covering mean
temperatures, total precipitation and snowfall, maximum snow depth, and counts of each kind of
event day. The monthly aggregate is joined to `gold_demand_forecast_features` on year and month
with a left join, and the result is written as `gold_combined_weather_features`.

## 4.2 Insights

Three insights were derived from the combined table. The first concerns winter weather and
infrastructure requests: filtering to request types matching pothole, debris, snow, ice, plow, or road
and computing Pearson correlations gave a positive relationship between monthly snowfall and
monthly request count (approximately +0.41) and a weaker but still positive relationship for total
precipitation (approximately +0.18). The stronger association with snow is consistent with the
physical mechanism of freeze-thaw damage and blocked drainage, which produces lasting
conditions that residents are likely to report.

The second insight concerns extreme heat and park or sanitation complaints: filtering to request
types matching park, sanitation, garbage, litter, grass, or weed showed a positive association
between the monthly count of extreme-heat days and request volume within that filtered set. The
effect is smaller in magnitude than the winter-infrastructure effect but consistent across years.

The third insight concerns equity rather than volume: comparing the distribution of average
response times across neighborhoods between winter months and summer months shows that the
gap between fast-response and slow-response neighborhoods widens in winter. Adverse weather
does not add a constant delay to every request; it disproportionately lengthens the already-long
response times in slower neighborhoods.

## 4.3 Combined Model

A Gradient Boosted Trees regressor was trained to predict total monthly request volume from the
thirteen monthly weather features. Training used a scikit-learn pipeline with a StandardScaler
preprocessing step and a GradientBoostingRegressor estimator with 50 boosting stages.
Hyperparameters were selected by a three-fold grid search over tree depth and learning rate with
RMSE as the scoring criterion, and the data was split 80/20 into training and test sets. The model
was evaluated on the held-out partition using RMSE, MAE, and R-squared; the numeric values are
reported in the notebook output. The feature importances rank total monthly snowfall, snow-day
count, and extreme-heat-day count at the top, consistent with the correlational findings from the
three insights above.

## 4.4 Limitations

Three caveats are worth stating. First, weather and 311 demand share a strong seasonal cycle, so
part of any observed correlation is simply the two series responding in parallel to the calendar; a
proper deseasonalization would tighten the causal interpretation. Second, the monthly aggregation
yields a small training set, which kept the hyperparameter grid deliberately narrow and means the
reported model performance is indicative rather than definitive. Third, the NOAA record is from a
single airport station, and Buffalo's lake-effect snow regime varies meaningfully across
neighborhoods; a gridded weather product or a multi-station interpolation would improve the
neighborhood-level equity analysis in particular.

---

# 5. Forecasting and Anomaly Detection

Rohan extended the weather-integrated analysis with two additional notebooks that move beyond
descriptive modeling into forward-looking and diagnostic tasks.

## 5.1 Time-Series Forecasting with Weather Regressors

`06_forecasting_weather_regressors.ipynb` uses Facebook Prophet to forecast monthly 311 request
volume. Two models are trained: a baseline Prophet model with no external regressors, and an
enhanced model that incorporates five monthly weather features (average temperature, total
snowfall, total precipitation, snow-day count, and extreme-heat-day count) as additional
regressors. Both models are evaluated on a six-month holdout partition using RMSE and MAE.
The weather-enhanced model outperforms the baseline, confirming that weather adds predictive
signal beyond what seasonal trend decomposition alone captures.

The notebook also generates a twelve-month forward forecast using climatology-based weather
projections (historical mean per calendar month) as future regressor values. The forecast is saved
as a Delta table named `gold_request_volume_forecast` with columns for the forecast month,
predicted request count, and 80% confidence interval bounds.

## 5.2 Anomaly Detection

`07_anomaly_detection.ipynb` flags historical months where 311 volume diverged significantly
from expectation using two independent methods: Prophet residuals and Isolation Forest. A
consensus approach is used — only months flagged by both methods are marked as anomalies,
reducing false positives. Each detected anomaly is attributed by neighborhood and request type to
identify which service categories drove the unusual volume, and weather conditions for that month
are compared against the calendar-month baseline to assess whether an extreme weather event was
a contributing factor.

---

# 6. Conclusion

Phase 3 moved the Buffalo 311 pipeline onto a lakehouse architecture, re-implemented the core
Phase 2 models in Spark MLlib, and extended the analysis with weather integration, time-series
forecasting, and anomaly detection. The gold tables — `gold_response_metrics`,
`gold_demand_forecast_features`, and `gold_combined_weather_features` — together provide a
clean, stable foundation for any further work on this dataset.

---

# Appendix A. Pipeline Artifacts

Table 4 summarizes the artifacts produced across the Phase 3 pipeline, in the order in which they
are created when the notebooks are run top to bottom.

| Artifact | Layer / Type | Owner |
|----------|-------------|-------|
| `bronze_buffalo311` | Bronze (raw 311) | Vaishak |
| `silver_buffalo311` | Silver (cleaned 311) | Sanika |
| `gold_response_metrics` | Gold (response-time features) | Sanika |
| `gold_demand_forecast_features` | Gold (demand + equity features) | Sanika |
| MLlib RF / GBT / LR models | Model artifacts | Hariharaa |
| `bronze_weather` | Bronze (cleaned daily weather) | Rohan |
| `gold_combined_weather_features` | Gold (weather + 311 join) | Rohan |
| `combined_gbt_request_volume.pkl` | Combined model | Rohan |
| `gold_request_volume_forecast` | Forecast table (12-month) | Rohan |
| Anomaly detection results | Flagged months + attribution | Rohan |

*Table 4. Artifacts produced by the Phase 3 pipeline, by owner.*
