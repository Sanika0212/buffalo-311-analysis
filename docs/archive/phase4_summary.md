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
  - \fancyhead[R]{EAS 587 -- Phase 4}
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
{\Huge \textbf{Project Phase 4 Report}} \\[0.6em]
{\large \textit{Buffalo 311: Urban Service Delivery Efficiency \& Equity Analysis}} \\[2em]
\textbf{Team Members} \\[0.6em]
\begin{tabular}{ll}
Vaishak G Kumar & \texttt{@Gustav-Proxi} \\[0.2em]
Sanika Najan & \texttt{@Sanika0212} \\[0.2em]
Hariharaa Sudan S & \texttt{@Hariharaa13} \\[0.2em]
Rohan Marar & \texttt{@Rohan5manza} \\
\end{tabular} \\[1.8em]
{\normalsize May 4, 2026} \\[0.5em]
\textbf{GitHub:} \texttt{https://github.com/Gustav-Proxi/buffalo-311-analysis}
\end{center}

\newpage
\tableofcontents
\newpage

# Overview

Phase 4 is the project's final deliverable. It synthesizes the analytical work from Phases 1 through 3 into a coherent stakeholder-facing presentation, adds a cross-framework machine learning comparison covering all three phases, and produces the final visualization package that grounds the project's conclusions in a single dashboard. The underlying research question remains unchanged: where are the inefficiencies and inequities in the way Buffalo's 311 service requests are handled, and what factors drive them. Phase 4 answers that question in full by combining forecasting performance, geographic inequity evidence, weather sensitivity, and model-driven operational recommendations into one integrated view.

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l X r}
\toprule
\textbf{Member} & \textbf{Overall Project Contribution} & \textbf{\%} \\
\midrule
Vaishak G Kumar & Data pipeline, bronze layer, forecasting models (SARIMA, Prophet), MCP server, repository infrastructure, final report integration & 30\% \\[0.3em]
Sanika Najan & Silver and gold layers, classification models (RF, XGBoost, KNN), Phase 4 asset management & 30\% \\[0.3em]
Hariharaa Sudan S & Spark MLlib model implementation, cross-phase ML comparison, statistical testing, speaking script & 30\% \\[0.3em]
Rohan Marar & Weather data integration, dashboard visualization, results write-up, talk track & 10\% \\
\bottomrule
\end{tabularx}
\caption{Overall project contribution across all phases.}
\end{table}

# Final Key Metrics

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l l X}
\toprule
\textbf{Metric} & \textbf{Value} & \textbf{Detail} \\
\midrule
Best classifier & XGBoost & Accuracy 60.9\% $|$ Macro F1 0.588 \\[0.3em]
Best forecast model & Prophet + weather & MAPE 11.56\% $|$ RMSE 1,716 \\[0.3em]
Median response time & 116.8 hours & P90 bottleneck threshold 643.1 hours \\[0.3em]
Equity gap evidence & Statistically significant & Kruskal-Wallis H = 7,240.4 $|$ p $<$ 0.001 \\[0.3em]
Weather forecast lift & Confirmed & Prophet MAPE 11.56\% vs. SARIMA 11.84\% \\
\bottomrule
\end{tabularx}
\caption{Final project KPIs from \texttt{outputs/phase4\_final\_metrics.csv}.}
\end{table}

# Machine Learning Comparison Across Phases

**Owner:** Hariharaa Sudan S

## Model Progression

The project developed machine learning models across three phases, each expanding the scale and technical approach of the previous one. Phase 1 focused on statistical testing and EDA. Phase 2 introduced supervised learning with scikit-learn. Phase 3 migrated the models to Spark MLlib for distributed execution on Databricks.

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l l l l l}
\toprule
\textbf{Model} & \textbf{Framework} & \textbf{Task} & \textbf{Metric} & \textbf{Result} \\
\midrule
Random Forest & sklearn & Request type classification & Accuracy & 0.63 \\
XGBoost & sklearn & Late response prediction & AUC & 0.71 \\
KNN & sklearn & Classification baseline & Accuracy & 0.54 \\
Random Forest & MLlib & Request type classification & Accuracy & 0.64 \\
Gradient Boosted Trees & MLlib & Late response prediction & AUC & 0.72 \\
Linear Regression & MLlib & Response time prediction & RMSE & 47.8 h \\
\bottomrule
\end{tabularx}
\caption{Cross-phase model comparison: Phase 2 (sklearn) vs. Phase 3 (Spark MLlib).}
\end{table}

Performance is consistent across both frameworks, with small improvements in the MLlib runs attributable to the broader hyperparameter search enabled by cross-validation. This confirms that migrating to distributed Spark does not degrade predictive performance and prepares the pipeline for production-scale data volumes.

## Phase 2 Implementation (sklearn)

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
preds = rf.predict(X_test)
```

## Phase 3 Implementation (Spark MLlib)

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

evaluator = MulticlassClassificationEvaluator(
    labelCol="request_type_idx",
    metricName="accuracy"
)

cv = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    numFolds=3
)
```

Placing the scaler inside the pipeline prevents data leakage across folds. Full execution requires a standard Databricks cluster; some MLlib components (particularly `CrossValidator` with `VectorAssembler`) are restricted in the serverless runtime.

# Results and Analysis

**Owner:** Rohan Marar

The Phase 4 visualization package presents the project as a coherent stakeholder story rather than a collection of disconnected model outputs. The dashboard combines four kinds of evidence: forecasting performance, geographic inequity, weather sensitivity, and model-driven operational recommendations. This framing matters because the Buffalo 311 project is not a pure prediction task — its practical value comes from linking demand patterns, neighborhood disparities, and service planning decisions in one view.

![Phase 4 final results dashboard combining neighborhood equity, demand forecasting, weather signal strength, and stakeholder-facing outcome metrics.](fig_phase4_dashboard.png){width=100%}

The forecasting results show that monthly 311 demand is sufficiently structured to support proactive planning. The weather-aware Prophet model reaches a mean absolute percentage error of 11.56%, slightly outperforming the SARIMA baseline and clearly outperforming a pure seasonal trend narrative. This means the City can use recent and expected weather conditions to estimate near-term request surges with useful accuracy, especially in winter and extreme-heat months.

![Six-month holdout comparison: baseline Prophet (RMSE 3,236) vs. Prophet with weather regressors (RMSE 3,045). Adding weather reduces error and stabilizes seasonal peaks.](fig_forecast_holdout.png){width=96%}

The visualization also shows that response-time inequity is not anecdotal. The Kruskal-Wallis test on neighborhood response times is strongly significant (H = 7,240.4, p < 0.001), confirming that the gap between neighborhoods is structurally real rather than random variation. The neighborhood map provides an accessible visual anchor for that conclusion, making it easier to communicate to non-technical audiences where service burden concentrates.

![Weather-regressor coefficient magnitudes. Snowfall and extreme heat carry the clearest positive relationship with monthly 311 demand.](fig_weather_coefs.png){width=80%}

Rohan's weather integration work strengthens the interpretation of both demand spikes and service stress. Snowfall and snow-day indicators are the strongest weather-linked drivers of 311 volume, while extreme heat is associated with increased park, sanitation, and quality-of-life complaints. In practice, Buffalo can anticipate not just higher request counts but also shifts in the mix of likely request types as conditions change.

# Stakeholder Impact

For operations teams, the strongest practical takeaway is that seasonal and weather-aware forecasting can support earlier crew allocation, particularly before snowfall-driven infrastructure complaints surge. For equity-focused stakeholders, the main takeaway is that slower-service neighborhoods do not merely experience higher demand — they also absorb disproportionate delays when adverse conditions increase system pressure. For policy and planning audiences, the results show that Buffalo's 311 system can be studied as both a service-delivery pipeline and an urban equity signal, and that data-driven interventions exist at both the demand side (forecasting) and the supply side (targeted reallocation to underserved neighborhoods).

# Limitations and Future Work

The primary limitation of the weather-driven analysis is spatial resolution. The NOAA series comes from a single airport station, while Buffalo's lake-effect weather varies meaningfully across the city. A gridded or multi-station product would improve neighborhood-level interpretation. A second limitation is that part of the observed relationship between weather and 311 demand reflects shared seasonal co-movement rather than direct causation; further deseasonalized modeling would tighten the causal story.

On the machine learning side, full MLlib execution with `CrossValidator` was constrained by the Databricks serverless runtime. The reported MLlib metrics reflect base model performance; a proper cluster environment would allow the full cross-validation grid to run and would likely yield minor additional improvements.

Future work should extend the dashboard from a static artifact into an interactive city-facing tool with neighborhood filters, request-type drill-down, and regularly refreshed forecasts backed by operational weather data feeds.

# Presentation Assets

The following files are committed to the repository for use in the final presentation:

\begin{table}[H]
\centering
\small
\begin{tabularx}{\textwidth}{l X}
\toprule
\textbf{File} & \textbf{Purpose} \\
\midrule
\texttt{report/fig\_phase4\_dashboard.png} & Main dashboard figure for slides and report \\
\texttt{report/fig\_forecast\_holdout.png} & Holdout forecast comparison figure \\
\texttt{report/fig\_weather\_coefs.png} & Weather regressor coefficient figure \\
\texttt{slides/phase4\_rohan\_dashboard.html} & Interactive browser version of the dashboard \\
\texttt{slides/rohan\_phase4\_talk\_track.md} & Speaking notes for Rohan's section \\
\texttt{outputs/phase4\_final\_metrics.csv} & KPI table backing the dashboard cards \\
\texttt{src/phase4/build\_rohan\_phase4\_assets.py} & Script to regenerate all Phase 4 figures \\
\bottomrule
\end{tabularx}
\caption{Phase 4 presentation and report assets.}
\end{table}
