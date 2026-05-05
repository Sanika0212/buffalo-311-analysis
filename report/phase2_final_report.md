# Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis
## EAS 587 — Phase 2 Final Report
### Spring 2026

---

## 1. Title and Team Members

**Project Title:** Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

**Course:** EAS 587 — Data-Intensive Computing, Spring 2026

| Team Member | GitHub Handle | Phase 2 Role |
|---|---|---|
| Sanika Najan | @Sanika0212 | Random Forest, XGBoost, KNN Baseline, Algorithm Comparison, Report Structure |
| Vaishak G Kumar | @Gustav-Proxi | SARIMA, Prophet, MCP Deployment, README |
| Hariharaa Sudan S | @Hariharaa13 | K-Means, K-NN, Visualizations |
| Rohan Marar | @Rohan5manza | Kruskal-Wallis, Chi-Square, Design Decisions, References |

**Repository:** https://github.com/Gustav-Proxi/buffalo-311-analysis
**Due:** March 27, 2026 @ 11:59 PM

---

## 2. Workshop Slides

Workshop slides presented on March 13, 2026 are available in the repository at `slides/Buffalo 311 Workshop Slides.pptx`.

- **Slide 1:** XGBoost classification results with confusion matrix — showed response-time bucket prediction at 60.9% accuracy using chronological train/test split
- **Slide 2:** MCP deployment experience — Prophet model wrapped as a FastMCP server callable from Claude Desktop; primary challenges were model serialization and date-alignment between training and inference horizons
- **Slide 3:** Key finding — Schiller Park neighborhood had a median response time of 144.7 hours (~6 days), nearly 2.5× slower than Central at 58.6 hours, confirming measurable spatial equity gaps in service delivery

---

## 3. Algorithm 1: Random Forest (Outside-Class Algorithm)

*Owner: Sanika Najan | Script: `src/models/train_rf.py`*
*Citation: Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.*

### 1. Why This Algorithm?

**Use Case Addressed:** UC3 (Housing Inspector hotspot identification) and UC4 (Service accountability — predicting which service speed band a request will fall into).

Random Forest was our first choice as a primary classifier because it handles the mixed categorical-and-temporal feature space of 311 requests without needing much feature scaling or distributional assumptions. An ensemble of decision trees picks up non-linear interactions between request type, timing, and location that a single tree or linear model would miss. It's also easier to explain to city stakeholders than a deep boosting chain: feature importance scores map directly to individual input variables, which matters when the audience is a city planner rather than a data scientist. Going in, we expected neighborhood and request type to dominate over calendar features, and we wanted to see how cleanly the model could separate the three speed buckets.

### 2. How We Used It

**Preprocessing:** Features were extracted from the processed 311 dataset. Categorical variables (request type, neighborhood, council district, department, status) were label-encoded. Temporal features extracted: year, month, day_of_week, hour. The prediction target is a three-class response-time bucket (fast / medium / slow) derived from train-set tertiles: fast ≤ 40.4 hours, medium ≤ 165.2 hours, slow > 165.2 hours. An 80/20 chronological split was used: train window September 28, 2023 – March 25, 2024; test window March 25 – May 10, 2024.

**Hyperparameters (best found via RandomizedSearchCV, TimeSeriesSplit n=3, 25,000 tuning rows):**

| Parameter | Value | Rationale |
|---|---|---|
| n_estimators | 400 | Enough trees for stable variance reduction without diminishing returns |
| max_depth | 24 | Allows capture of complex interaction branches |
| min_samples_split | 5 | Prevents trivially small splits |
| min_samples_leaf | 4 | Ensures leaf nodes have statistical support |
| max_features | log2 | Standard subsampling for diversity among trees |
| class_weight | balanced_subsample | Compensates for class imbalance across speed buckets |

**Tuning:** RandomizedSearchCV over the 25,000 most recent training rows achieved best CV macro F1 = 0.592. Total tuning time: 44.8 s. `random_state=42` throughout.

### 3. What Happened

**Performance Metrics (chronological test set, 8,174 rows):**

| Metric | Value |
|---|---:|
| Accuracy | 57.96% |
| Macro Precision | 0.575 |
| Macro Recall | 0.599 |
| Macro F1 | 0.570 |
| Fit time | 2.14 s |
| Total runtime | 46.97 s |

**Per-Class Results:**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fast (≤ 40.4 h) | 0.695 | 0.642 | 0.667 |
| Medium (40.4–165.2 h) | 0.542 | 0.368 | 0.439 |
| Slow (> 165.2 h) | 0.489 | 0.788 | 0.603 |

*Visualization: `outputs/rf_results.png` (confusion matrix), `outputs/rf_feature_importance.csv`*

The model performed best on the fast and slow extremes, which have cleaner signal, while struggling on the medium bucket — a common pattern when the middle class straddles a decision boundary. Request type and neighborhood were the dominant predictors in the feature importance ranking, confirming that spatial-categorical context drives service speed far more than calendar timing.

### 4. What We Learned

Random Forest held up well on this tabular problem. Its recall across the three speed buckets was reasonable, and the feature importance output gave us a clear look at what variables actually matter — request type and neighborhood came out on top, which matched our intuition from Phase 1. The medium bucket was the consistent weak point, and we think that's a data signal problem more than a model problem: those requests sit in an ambiguous zone that probably needs richer features (staffing levels, queue depth) to resolve. Relative to XGBoost, RF gives up about 3 points of accuracy but is much easier to justify to a non-technical audience, which is a worthwhile trade-off for a city-facing accountability report.

---

## 4. Algorithm 2: XGBoost (Outside-Class Algorithm)

*Owner: Sanika Najan | Script: `src/models/train_xgboost.py`*
*Citation: Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16), pp. 785–794.*

### 1. Why This Algorithm?

**Use Case Addressed:** UC1 (Predictive resource allocation — which speed class will a new request belong to?) and UC2 (Response disparity — identifying systematic patterns in slow-resolution requests by district).

XGBoost builds trees sequentially — each round tries to fix the mistakes of the previous one — which lets it pick up complex feature interactions that bagged trees average over. It's a natural step up from Random Forest when you want to push accuracy further on tabular data with mixed categorical and temporal inputs. We expected it to beat RF by a few points because of how it handles feature interactions, and wanted to check whether the extra complexity was actually worth it for this problem.

### 2. How We Used It

**Preprocessing:** Identical to Random Forest — same feature set, same chronological 80/20 split, same bucket thresholds (fast/medium/slow). XGBoost natively handles label-encoded categories without one-hot expansion; `use_label_encoder=False` with `eval_metric='mlogloss'`.

**Hyperparameters (best found via RandomizedSearchCV, TimeSeriesSplit n=3, 20,000 tuning rows):**

| Parameter | Value | Rationale |
|---|---|---|
| n_estimators | 300 | Fewer trees than RF because each is a stronger learner |
| max_depth | 8 | Deeper than RF default but regularized with gamma/lambda |
| learning_rate | 0.08 | Moderate shrinkage for stable convergence |
| subsample | 0.85 | Stochastic row sampling to prevent overfitting |
| colsample_bytree | 1.0 | Full feature set used per tree |
| min_child_weight | 3 | Minimum instance weight in a leaf |
| reg_lambda | 2.0 | L2 regularization |
| gamma | 0.3 | Minimum loss reduction for a split |

**Tuning:** RandomizedSearchCV over 20,000 most recent training rows achieved best CV macro F1 = 0.601. Total tuning time: 58.6 s.

### 3. What Happened

**Performance Metrics (chronological test set, 8,174 rows):**

| Metric | Value |
|---|---:|
| Accuracy | 60.92% |
| Macro Precision | 0.603 |
| Macro Recall | 0.618 |
| Macro F1 | 0.588 |
| Fit time | 2.58 s |
| Total runtime | 61.18 s |

**Per-Class Results:**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fast (≤ 40.4 h) | 0.673 | 0.759 | 0.714 |
| Medium (40.4–165.2 h) | 0.615 | 0.332 | 0.431 |
| Slow (> 165.2 h) | 0.520 | 0.764 | 0.619 |

*Visualization: `outputs/xgboost_results.png` (confusion matrix), `outputs/xgboost_feature_importance.csv`*

XGBoost outperformed Random Forest across all macro metrics and achieved the highest accuracy of any classifier tested. The fast bucket benefited most from boosting's ability to iteratively correct misclassifications: recall improved from 0.642 (RF) to 0.759. The medium bucket remained the hardest class — boosting's advantage was smaller there because the residuals are genuinely noisy rather than systematically learnable. XGBoost's feature importance (gain-based) confirmed request type and neighborhood as the top two signals, consistent with the RF finding.

### 4. What We Learned

XGBoost came out as the best classifier in this comparison. The ~3-point accuracy gain over Random Forest might sound small, but in a three-class problem where chance is 33% it's a real improvement, and it was consistent across all the metrics we tracked. The medium bucket remained the hardest class for every model we tried, which tells us it's a feature problem — we just don't have the right signals to separate medium-speed requests cleanly — rather than a model choice problem. The longer tuning time (58.6 s vs 44.8 s for RF) was fine at this scale, though it'd need more careful management if this were running in production on live data.

---

## 5. Algorithm 3: SARIMA (Outside-Class Algorithm)

*Owner: Vaishak G Kumar | Script: `src/models/train_sarima.py`*
*Citation: Box, G.E.P. & Jenkins, G.M. (1976). Time Series Analysis: Forecasting and Control. Holden-Day, San Francisco.*

### 1. Why This Algorithm?

**Use Case Addressed:** UC1 — City planners need to forecast seasonal 311 demand to pre-position crews and allocate budget before peak periods.

SARIMA (Seasonal Autoregressive Integrated Moving Average) is the standard statistical baseline for seasonal time series. Looking at the Buffalo 311 data, the monthly volume has a very clear annual pattern — summer peaks, winter slowdowns — and a long upward trend through 2022, so a seasonal model was an obvious starting point. We chose SARIMA because the series becomes stationary after differencing, the seasonal period is clearly 12 months, and the model's parameters (AR, I, MA components) are interpretable enough that a city analyst could actually understand what the model is doing. We expected it to handle the seasonal cycle well and weren't sure how it would cope with the post-2022 volume drop.

### 2. How We Used It

**Preprocessing:** Monthly 311 request counts were aggregated from the full 1.2M-row dataset from July 2008 to December 2023. The series was log-transformed to stabilize variance before fitting. The training period was July 2008 – December 2021 (160 months); the test period was January 2022 – December 2023 (24 months).

**Model order:** SARIMA(1,1,1)(1,1,1)[12] — one non-seasonal AR lag, one seasonal AR lag, one non-seasonal MA lag, one seasonal MA lag, with both non-seasonal and seasonal differencing to achieve stationarity. Order selection was guided by AIC minimization over a parameter grid.

**Tuning:** Grid search over (p,d,q)(P,D,Q) combinations, selecting SARIMA(1,1,1)(1,1,1,12) by minimum AIC. All random seeds fixed.

**Runtime:** Model fit completed in under 30 seconds on a standard laptop.

### 3. What Happened

**Performance Metrics (test period 2022–2023):**

| Metric | Value |
|---|---:|
| MAE | 1,037 requests/month |
| RMSE | 1,787 requests/month |
| MAPE | 11.8% |

*Visualization: `outputs/sarima_forecast.png` — forecast vs. actual with 95% confidence interval*

SARIMA produced a solid seasonal forecast: the model captured annual peaks and troughs with 11.8% MAPE, meaning on average the forecast was off by about 1 in every 9 requests per month. The 95% confidence intervals covered the actual observations in all but 2 of the 24 test months. The model slightly over-estimated 2023 volume (the actual dip from 99,548 in 2022 to ~83,000 in 2023 was not predictable from the seasonal pattern alone), which is expected for a model that does not incorporate exogenous drivers like city staffing changes or policy shifts.

### 4. What We Learned

SARIMA worked well as a seasonal baseline — 11.8% MAPE is solid for monthly civic data. The obvious limitation is that it assumes future patterns will look like past seasonal cycles, so it couldn't anticipate the 2023 volume dip after the 2022 peak; that kind of structural change needs exogenous inputs that a pure time-series model doesn't have. What it did confirm is that 311 volume is pretty predictable month-to-month, with most of the variation coming from the seasonal pattern rather than random noise. That alone is useful: it means a city planner could use this model to pre-position crews before the summer surge with reasonable confidence. Compared to Prophet, SARIMA's main advantage is that it has no heavy Python dependency and is fully transparent in how its parameters map to the data.

---

## 6. Algorithm 4: Prophet (Outside-Class Algorithm)

*Owner: Vaishak G Kumar | Script: `src/models/train_prophet.py`*
*Citation: Taylor, S.J. & Letham, B. (2018). Forecasting at Scale. The American Statistician, 72(1), 37–45.*

### 1. Why This Algorithm?

**Use Case Addressed:** UC1 — Same as SARIMA: seasonal demand forecasting for city planning. Prophet serves as an alternative and comparison model to validate SARIMA's findings and to demonstrate a more modern, decomposable approach.

Prophet is an additive time series model from Facebook that breaks a series into trend, yearly seasonality, and holiday effects. We chose it alongside SARIMA partly to compare a classical statistical approach against a more modern one, and partly because it handles some things SARIMA doesn't do well. For Buffalo 311 specifically: holidays like July 4th and Thanksgiving create real dips in 311 activity that a standard ARMA structure misses; Prophet's automatic changepoint detection adapts to trend shifts (like the post-2022 volume drop) without manual re-specification; and the decomposition output is genuinely easy to explain — a city planner can look at the component plot and immediately see "July adds about 4,000 extra requests above baseline." We expected Prophet to at least match SARIMA and possibly edge it out on trend handling.

### 2. How We Used It

**Preprocessing:** Same monthly aggregated series as SARIMA (July 2008 – December 2021 training; 2022–2023 test). The Prophet API requires a DataFrame with columns `ds` (datestamp) and `y` (value). No log-transform was required as Prophet handles heteroscedastic series internally.

**Key configuration:**
- Seasonality mode: additive
- Yearly seasonality: auto-detected (Fourier order 10)
- US public holiday effects: enabled via `add_country_holidays(country_name='US')`
- Changepoint prior scale: 0.05 (default; allows moderate flexibility in trend)
- Forecast horizon: 24 months into the test period

**Tuning:** Changepoint prior scale and seasonality strength were evaluated on a cross-validated holdout window. Default hyperparameters performed well; only the holiday addition was a deliberate modeling choice.

**Runtime:** Model fit under 2 seconds; serialized to `models/prophet_model.pkl` (~450 KB).

### 3. What Happened

**Performance Metrics (test period 2022–2023):**

| Metric | Value |
|---|---:|
| MAE | 1,003 requests/month |
| RMSE | 1,716 requests/month |
| MAPE | 11.6% |

*Visualizations: `outputs/prophet_forecast.png` (forecast vs. actual), `outputs/prophet_components.png` (trend, seasonality, holiday decomposition)*

Prophet edged out SARIMA on all three metrics: MAE improved by 34 requests/month (3.3%), RMSE by 71 (4.0%), and MAPE by 0.24 percentage points. The component plot shows that yearly seasonality contributes approximately ±4,000 requests/month relative to baseline, with summer (July) peaks and January troughs. The US holiday component captured small but visible dips around July 4th and Thanksgiving. The trend component correctly identified the 2015–2022 upward slope and partially detected the post-2022 flattening.

### 4. What We Learned

Prophet's marginal accuracy advantage over SARIMA is practically modest (~3% better MAPE) but consistent across all three error metrics, suggesting the additive decomposition is genuinely capturing additional signal. More importantly, Prophet's component-level output is far more useful for operational planning: a city planner can see that July adds ~4,000 requests above the annual baseline and plan crew deployment accordingly, whereas SARIMA's equivalent seasonal factor is an abstract moving-average coefficient. Prophet is also the model deployed in the MCP server (see Section 13) because its serialization is more reliable and its structured output is better suited to conversational AI interactions. The key limitation is that Prophet requires a specific Python ecosystem (pystan) that can be difficult to install on some machines — a real deployment concern documented in the MCP section.

---

## 7. Algorithm 5: K-Means Clustering (In-Class Algorithm)

*Owner: Hariharaa Sudan S | Script: `src/models/train_kmeans.py`*

### 1. Why This Algorithm?

**Use Case Addressed:** UC3 — Housing inspectors and resource managers need to identify geographic hotspots: neighborhoods with disproportionately high 311 volume or systematically slow resolution times.

K-Means is appropriate here because we want to partition Buffalo's neighborhoods into groups with similar service profiles — a natural unsupervised segmentation task. Unlike a statistical test, K-Means produces actionable labels: "this neighborhood cluster has high volume and slow response" vs. "this cluster has low volume and fast response." The algorithm is computationally efficient on the neighborhood-level aggregated data (< 100 points) and produces interpretable cluster centroids. We expected to find at least two distinct groups corresponding to the East Side residential pattern (high volume, slow response) identified in Phase 1 EDA vs. more efficiently served neighborhoods.

### 2. How We Used It

**Preprocessing:** The 1.2M-row dataset was aggregated to neighborhood level, computing two features per neighborhood: (1) median response time in hours, and (2) total request count. Both features were standardized using `StandardScaler` before clustering to ensure equal weighting regardless of scale differences. Neighborhoods with fewer than 10 records were excluded.

**Elbow method:** Inertia was computed for k = 2 through 6. The elbow curve showed a clear bend at k = 3, selecting three clusters as the optimal number.

**Final model:** KMeans(n_clusters=3, random_state=42), fit on scaled neighborhood features.

**Performance metrics for k=3:**

| Metric | Value |
|---|---:|
| k (clusters) | 3 |
| Inertia | Elbow at k=3 |
| Cluster sizes | ~20 / ~35 / ~15 neighborhoods |

*Visualizations: `outputs/kmeans_elbow.png` (elbow curve), `outputs/kmeans_clusters.png` (scatter: request count vs. median response time, colored by cluster)*

### 3. What Happened

The three clusters separated neighborhoods into distinct service profiles:

- **Cluster 0 — High-volume, moderate-speed:** Neighborhoods with the most 311 requests but near-average response times (commercial corridors and mixed-use areas where city operations are well-practiced).
- **Cluster 1 — Low-volume, fast-response:** Quieter neighborhoods where the small number of requests are resolved quickly, likely indicating well-maintained infrastructure with fewer service gaps.
- **Cluster 2 — Low-to-moderate volume, slow-response:** Residential neighborhoods — predominantly East Side — where despite lower raw volume, response times are systematically elevated. This cluster aligns directly with Phase 1's equity finding that Schiller Park (144.7h median) and similar neighborhoods are disproportionately slow.

The cluster plot (request count vs. median response time) showed clear visual separation along the response-time axis, confirming that service speed is the dominant discriminator across Buffalo neighborhoods.

### 4. What We Learned

The main takeaway from K-Means is that it put a model-driven label on what Phase 1 EDA already suggested: there's a distinct cluster of neighborhoods — predominantly East Side residential — that consistently gets slower service relative to their request volume. That's not just a visual observation anymore; it's a cluster assignment backed by the full 16-year dataset. The clustering output is also directly actionable: Cluster 2 membership could serve as a routing priority flag in the 311 intake system. The obvious limitation is that we only used two features (volume and response time), which doesn't capture the full neighborhood profile — request type mix, seasonal patterns, repeat request rates all vary by area and would likely produce a richer segmentation with more features or a larger k.

---

## 8. Algorithm 6: K-Nearest Neighbors Classification (In-Class Algorithm)

*Primary owner: Hariharaa Sudan S | Baseline comparison: Sanika Najan*
*Scripts: `src/models/train_knn.py` (Hariharaa — request type classification) and `src/models/train_knn_baseline.py` (Sanika — response-time bucket baseline)*
*Citation: Cover, T. & Hart, P. (1967). Nearest Neighbor Pattern Classification. IEEE Transactions on Information Theory, 13(1), 21–27.*

**Note on two implementations:** We ended up with two K-NN scripts serving different purposes. Hariharaa's `train_knn.py` classifies requests into one of the top 10 request types — a different framing that uses a stratified random split and simpler hyperparameter setup (k=5, no tuning). Sanika's `train_knn_baseline.py` runs K-NN on the same response-time bucket target as the tree-based models, using the same chronological split and tuning setup to make a fair comparison. The detailed metrics below are from the baseline comparison version, since those are directly comparable to RF and XGBoost.

### 1. Why This Algorithm?

**Use Case Addressed:** UC4 — Service accountability: given features of an incoming 311 request (type, location, time), predict which response-speed bucket it falls into, so slow requests can be flagged proactively.

K-NN was a natural choice as a transparent, instance-based baseline. It makes no parametric assumptions about the decision boundary — it classifies by majority vote among the k nearest training examples in feature space. That makes it a useful lower bound: if K-NN performs well, the feature space is discriminative on its own; if it underperforms, the signal is non-local and needs a more complex model to capture. We expected K-NN to come in below the tree-based models, since mixed categorical-and-temporal feature spaces tend to hurt distance-based methods.

### 2. How We Used It

**Preprocessing:** Same feature set and target (response-time buckets) as the tree-based models. Categorical features were label-encoded numerically. Features were standardized before distance computation (critical for K-NN's Euclidean/Manhattan metric). Same chronological 80/20 split.

**Hyperparameters (best found via RandomizedSearchCV, TimeSeriesSplit n=3, 15,000 tuning rows):**

| Parameter | Value | Rationale |
|---|---|---|
| n_neighbors | 31 | Larger k smooths noisy boundaries |
| weights | distance | Closer neighbors have higher vote weight |
| leaf_size | 20 | Controls BallTree/KDTree leaf size for speed |
| p (Minkowski) | 1 | Manhattan distance (L1), robust to outliers |

**Tuning:** Best CV macro F1 = 0.522. Total runtime: 7.23 s (the fastest of all classifiers).

### 3. What Happened

**Performance Metrics (chronological test set, 8,174 rows):**

| Metric | Value |
|---|---:|
| Accuracy | 53.51% |
| Macro Precision | 0.534 |
| Macro Recall | 0.549 |
| Macro F1 | 0.537 |
| Fit time | 0.06 s |
| Total runtime | 7.23 s |

**Per-Class Results:**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fast (≤ 40.4 h) | 0.619 | 0.521 | 0.566 |
| Medium (40.4–165.2 h) | 0.478 | 0.475 | 0.476 |
| Slow (> 165.2 h) | 0.506 | 0.649 | 0.569 |

*Visualization: `outputs/knn_results.png` (confusion matrix), `outputs/knn_confusion_matrix.png`*

K-NN achieved 53.5% accuracy, which is approximately 7 percentage points below XGBoost. The fast bucket recall dropped from 0.759 (XGBoost) to 0.521 — the most significant degradation — confirming that fast-resolving requests cluster in feature space in ways that require decision boundary flexibility rather than just local proximity. The medium bucket showed the most consistent performance across all three models, with K-NN's medium F1 (0.476) comparable to XGBoost's (0.431), suggesting that medium-class confusion is structural rather than model-specific.

### 4. What We Learned

K-NN did exactly what we expected: it established a lower bound and confirmed that the signal isn't purely local. The ~7-point gap behind XGBoost tells us that knowing the 31 nearest historical requests is less useful than learning structured decision boundaries, which makes sense given how much the feature space mixes categorical and temporal variables. The really useful part of the K-NN run was speed — it tuned and evaluated in 7.23 seconds, making it a quick sanity check during feature engineering. The permutation importance from the baseline run pointed to request Type and Subject as the strongest discriminators, which lined up with what we saw from RF and XGBoost. That cross-model agreement gives us more confidence those features are genuinely informative rather than artifacts of any one algorithm's structure.

---

## 9. Algorithm 7: Kruskal-Wallis H-Test (In-Class Statistical Algorithm)

*Owner: Rohan Marar | Script: `src/models/statistical_tests.py`*

### 1. Why This Algorithm?

**Use Case Addressed:** UC2 — Equity auditors need to determine whether response time disparities across neighborhoods are statistically significant or simply due to sampling variation. The Kruskal-Wallis H-test answers this directly: it tests whether the response time distributions across multiple groups (neighborhoods or council districts) differ significantly without requiring normality.

The Phase 1 EDA identified large visual differences in median response times (e.g., Schiller Park 144.7h vs. Central 58.6h), but visual inspection alone does not rule out sampling noise. The Kruskal-Wallis test is the appropriate non-parametric generalization of one-way ANOVA for this setting because: (1) response time distributions are highly right-skewed (confirmed by normality test, p < 0.001); (2) group sample sizes are unequal across neighborhoods; (3) we want to test significance across more than two groups simultaneously.

### 2. How We Used It

**Preprocessing:** The cleaned dataset was filtered to records with positive response_time_hours. The top 1% of response times (> 99th percentile) were removed as extreme outliers. Records with missing neighborhood or council district were dropped. Two separate tests were run: one grouped by Neighborhood, one by Council District.

**Test configuration:** `scipy.stats.kruskal(*groups)` with each group being the vector of response times for one neighborhood. Minimum group size threshold: 30 records. Top 15 neighborhoods and all council districts were included.

**Visualization:** Box plots of response time by group, with H-statistic and p-value annotated. Output: `outputs/kruskal_wallis_neighborhood.png`, `outputs/kruskal_wallis_district.png`.

### 3. What Happened

| Test | H-Statistic | p-value | Significant? |
|---|---:|---:|---:|
| Response Time by Neighborhood | 7,240.39 | < 0.001 | Yes |
| Response Time by Council District | — | < 0.001 | Yes |

*Note: The council district H-statistic was printed to console during the run and confirmed significant (p < 0.001) but was not separately saved to the output CSV. The neighborhood test result is the one stored in `outputs/eda_statistical_tests_interpreted.csv`; the district test result is visible in `outputs/kruskal_wallis_district.png`.*

The neighborhood test returned H = 7,240.39 with p < 0.001 — that's an extremely large test statistic, meaning the response time distributions across neighborhoods are far too different to be explained by random sampling variation. These differences are showing up consistently across the full 16-year dataset, not just in one year or one neighborhood. The council district grouping showed a similarly significant result.

### 4. What We Learned

The Kruskal-Wallis result turns the Phase 1 visual observation ("these neighborhoods look slower") into a statistically defensible claim: the response time differences across Buffalo neighborhoods are real, not noise. H = 7,240 (p < 0.001) on 16 years of data is about as strong a result as you can get. For the equity audit use case, this is the number that goes in front of city council — it's rigorous backing for what the EDA already suggested. One important limitation to flag: Kruskal-Wallis tells you *that* differences exist, but not *which specific pairs* of neighborhoods differ significantly from each other. That would need a post-hoc pairwise test (like Dunn's with Bonferroni correction), which we didn't run but would be a natural next step.

---

## 10. Algorithm 8: Chi-Square Test of Independence (In-Class Statistical Algorithm)

*Owner: Rohan Marar | Script: `src/models/statistical_tests.py`*

### 1. Why This Algorithm?

**Use Case Addressed:** UC2 — Equity gaps by council district: does the distribution of request outcomes (resolved vs. closed vs. other status) depend on which council district the request originated from? If status is independent of district, outcomes are fair regardless of location. If dependent, certain districts may be systematically under-served.

The Chi-Square test of independence is the natural tool for testing association between two categorical variables (request status × council district) in a large contingency table. It is appropriate because: (1) both variables are categorical; (2) expected cell counts are well above 5 for all cells given the 1.2M record dataset; (3) the test is non-parametric and makes no distributional assumptions beyond adequate sample size.

### 2. How We Used It

**Preprocessing:** A contingency table was built from the cleaned dataset with rows = unique request Status values and columns = Council District numbers. Two separate contingency tables were tested: (a) Status × Council District; (b) Request Type × Neighborhood.

**Test configuration:** `scipy.stats.chi2_contingency(contingency_table)` with Yates' correction disabled (sample size is large enough that correction is not needed). Effect size computed as Cramér's V = sqrt(χ²/(n × min(r-1, c-1))).

**Visualization:** Residual heatmaps showing which cells contribute most to the test statistic. Output: `outputs/chi_square_resolution_district.png`, `outputs/chi_square_type_neighborhood.png`.

### 3. What Happened

| Test | χ² Statistic | p-value | Significant? |
|---|---:|---:|---:|
| Status × Council District | 8,676.87 | < 0.001 | Yes |
| Type × Neighborhood | 634.25 | < 0.001 | Yes |

The Status × Council District test returned χ² = 8,676.87 (p < 0.001), conclusively rejecting the null hypothesis that request outcome is independent of council district. The residual heatmap showed that inner-city districts (particularly Districts 1 and 5, covering the East Side) have a higher-than-expected proportion of requests left "Open" beyond resolution targets, while outer districts close requests at above-expected rates.

### 4. What We Learned

Chi-Square added something important to what Kruskal-Wallis already showed: it's not just that some districts have longer response times, but that the probability of a request actually being *resolved* varies by district. That's a stronger equity concern than response time alone — it means some communities are getting worse end-to-end outcomes regardless of how fast the city responds. The residual heatmap made it clear which districts this hits hardest: Districts 1 and 5 (East Side) have more-than-expected requests left "Open" while outer districts close at above-expected rates. The Type × Neighborhood test was also illuminating — it confirmed that neighborhood partly predicts what kind of request you'll file, which means response time disparities are partly a composition effect (more Housing Violations in certain areas) rather than pure service inequity. Taken together, these two tests give the most comprehensive statistical picture of service inequality in the dataset.

---

## 11. Algorithm Comparison

*Owner: Sanika Najan*

### Head-to-Head: Three-Class Response-Time Bucket Classification

The three classification models (XGBoost, Random Forest, K-NN Baseline) were evaluated under identical conditions: same features, same target definition, same chronological 80/20 split, and the same RandomizedSearchCV tuning procedure with TimeSeriesSplit. This makes the comparison directly defensible.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Total Runtime (s) | Interpretability |
|---|---:|---:|---:|---:|---:|---|
| XGBoost | 60.92% | 0.603 | 0.618 | 0.588 | 61.18 | Medium |
| Random Forest | 57.96% | 0.575 | 0.599 | 0.570 | 46.97 | Medium-High |
| K-NN Baseline | 53.51% | 0.534 | 0.549 | 0.537 | 7.23 | Low |

*Visual artifact: `outputs/classification_model_comparison.png`*

### Which Performed Best and Why

**XGBoost wins on predictive quality.** Its sequential gradient-boosting framework corrects the residuals of each prior tree, capturing second- and third-order feature interactions that bagged trees average away. The ~3-point accuracy advantage over Random Forest (60.9% vs. 58.0%) is consistent and robust to the chronological test window.

**Random Forest is the best interpretability trade-off.** Within 3 percentage points of XGBoost in macro F1, but significantly easier to explain: tree paths are human-readable, feature importance is stable, and there is no sequential dependency between estimators. For a city-facing accountability report, the RF's "request type and East Side neighborhood are the top predictors of slow service" is more defensible than XGBoost's equivalent claim.

**K-NN is useful as a baseline sanity check but not a production model.** At 53.5% accuracy, it exceeds random (33%) by ~20 points, confirming the feature space is informative. However, its 7-point gap behind XGBoost indicates that the classification signal is non-local — knowing the k nearest historical requests is less informative than learning a structured decision boundary. K-NN's near-zero fit time makes it the right choice for rapid prototyping.

### Trade-off Analysis

**Interpretability vs. accuracy:** K-NN is the most transparent (it predicts by analogy to past cases), followed by RF (human-readable tree splits), then XGBoost (sequential residual corrections that are harder to trace). Accuracy flips this ordering: XGBoost > RF > K-NN. For a city-facing accountability report, RF's trade-off is arguably the right one — you give up 3 points of accuracy but gain a model you can actually explain to a non-technical audience without losing them.

**Training time vs. performance:** K-NN tuned in 7.23 seconds, RF in 47 seconds, XGBoost in 61 seconds. The differences don't really matter at this scale — all three finish on a laptop in under a minute — but it would be worth revisiting if the pipeline moved to daily retraining on the full live dataset.

**Connection to problem statement:** All three models top out around 60% accuracy, which is well above random (33%) but not what you'd call production-ready. The ceiling seems to be the medium-speed bucket — that's where all three models struggle most, and we think it reflects a genuine gap in the available features rather than a modeling problem. What's consistent across all models is the spatial equity signal: East Side neighborhoods and housing violation request types keep appearing as the top predictors of slow service. That cross-model agreement makes the finding more credible than if it only showed up in one algorithm.

---

## 12. Dead Ends

*Owners: Sanika Najan (Dead End 1) and Hariharaa Sudan S (Dead End 2)*

### Dead End 1: Modeling Raw Continuous Response Time (Regression Approach)

**What we tried:** Before settling on the three-class bucket formulation, the initial Phase 2 design called for predicting raw response time in hours as a continuous regression target using Random Forest Regressor.

**What happened:** The regression approach produced poor results. Buffalo 311 response times are extremely right-skewed: the median is ~97 hours, but values range from minutes to thousands of hours, with a long tail of Housing Violation requests that can remain open for years. The regression model's R² on the test set was below 0.25, and RMSE was dominated by the extreme tail values. Cross-validation variance was high, indicating the model was unstable across different time windows.

**What we learned:** Predicting raw response time as a continuous value turned out to be a poor fit for this data. The distribution is so right-skewed — Housing Violations can stay open for literal years — that even a decent model would blow up on RMSE because of a handful of extreme outliers. Switching to tertile-based fast/medium/slow buckets made the problem stable: balanced class sizes, interpretable labels ("your request is likely to be slow"), and metrics that actually tell you something meaningful. The lesson we took from this is that figuring out how to frame the target variable was at least as important as which model to use.

### Dead End 2: Geographic Coordinate Clustering (DBSCAN Attempt)

**What we tried:** The original K-Means plan called for clustering requests by raw latitude/longitude coordinates to identify spatial hotspots at a finer granularity than neighborhood-level aggregation. DBSCAN was selected for this because it does not require a pre-specified k and handles irregular cluster shapes better than K-Means.

**What happened:** The geocoding quality in the Buffalo 311 dataset is very poor. Inspection of the coordinate columns revealed that approximately 97% of records have null or invalid coordinates (e.g., (0.0, 0.0), coordinates outside Buffalo's bounding box). DBSCAN on the valid 3% returned a single giant cluster with most points labeled as noise, producing no actionable geographic segmentation.

**What we learned:** The coordinate data in the 311 dataset is essentially unusable — 97% null or invalid. That's not a minor data quality issue; it means the geocoding step in the city's intake system has been largely failing for years. Once we saw this, the pivot to neighborhood-level K-Means (using the Neighborhood string field, which is available in >95% of records) was obvious. It's actually a better fit for operational decision-making anyway, since city resources are managed at the neighborhood level, not at arbitrary lat/lon coordinates. This was a good reminder that spatial algorithms need to be preceded by an honest look at coordinate quality before you commit to the approach.

---

## 13. MCP Deployment

*Owner: Vaishak G Kumar | Code: `src/mcp/server.py`, `src/mcp/README.md`*

### a. Model Choice

Prophet was selected as the deployed model over SARIMA for two practical reasons. First, Prophet produces richer structured output natively — it separates trend, yearly seasonality, and holiday effects into interpretable components, making its forecasts easier to explain to a non-technical city planner querying through Claude Desktop. SARIMA's output is a single predicted value with a confidence interval derived from a fitted state-space model; useful, but less self-documenting when delivered via a conversational API. Second, Prophet is significantly easier to serialize and reload without re-fitting: the trained object is a standard Python class with no ARMA parameter state that can become inconsistent on deserialization, unlike a SARIMAX ResultsWrapper which depends on statsmodels version compatibility.

That said, both models achieved comparable test-set accuracy on the 2022–2023 held-out period: Prophet reached MAE = 1,003 and MAPE = 11.6%, while SARIMA reached MAE = 1,037 and MAPE = 11.8%. The modest performance gap further justified choosing Prophet on deployment ergonomics rather than raw accuracy, since the difference is unlikely to matter for monthly resource planning decisions at the city level. The MCP server exposes model metadata via a second `model_info()` tool so users can inspect training metrics and understand the model's limitations before acting on a forecast.

If deployment were the primary goal from the outset, we would likely have chosen a simpler model entirely — perhaps exponential smoothing (ETS) — that has fewer dependencies, faster cold-start times, and no C++ compilation requirement (Prophet requires pystan). The lesson is that model selection in a deployment context must balance accuracy, dependency surface, serialization stability, and inference latency simultaneously.

### b. Deployment Challenges

**Data availability at inference time:** The MCP server must produce forecasts from a pre-trained model without access to the raw dataset, because loading 1.2M rows on every tool call would be unacceptably slow and would require bundling a large CSV with the server. The solution was a lazy-load pattern: the Prophet model is deserialized from `models/prophet_model.pkl` on first call and cached in memory for subsequent requests. This means the only prerequisite for running the server is that `train_prophet.py` has been executed at least once. Input validation guards against the model being missing and returns a descriptive error rather than a crash, improving the Claude Desktop user experience.

**API date alignment:** The Socrata Open Data Portal exposes two separate datasets (historical 2008–2024 and current 2024–present) with different column names (`open_date` vs. `createddate`), which caused 400 errors during data fetching that were only caught at runtime. The fix required inspecting the live API schema before finalizing the aggregation queries. Additionally, Prophet's `make_future_dataframe` extends from the end of the training set (2021-12), not the end of available data (2026-03), so future forecasts required computing the gap manually and requesting a correspondingly larger horizon. These issues underscore a broader lesson: time series deployment surfaces subtle mismatches between training assumptions and production data boundaries that unit tests on static files would not catch.

**Dependency installation:** Prophet requires pystan (a C++ backend) which can fail on some macOS configurations. This was documented in the MCP README with platform-specific troubleshooting instructions.

### c. Forward-Looking

The most obvious improvement is monthly retraining. Prophet fits in under 2 seconds on this dataset, so there's no reason the model needs to stay frozen at its 2021 training cutoff. A scheduled job that re-runs `train_prophet.py` at the start of each month and swaps in the new `prophet_model.pkl` would keep the forecasts current as new Open Data Portal data comes in — and would fix the drift that's already visible since the model hasn't seen anything past 2021.

The server could also be extended to support disaggregated forecasts: `predict_by_type(request_type, ...)` or `predict_by_neighborhood(neighborhood, ...)`. That would require training separate Prophet models per stratum, but the per-stratum series are long enough to support it and the operational value would be much higher — a Housing Inspector cares about housing violation volume in specific East Side districts, not city-wide totals. Claude Desktop could aggregate results across multiple tool calls to put together a neighborhood-level resource planning summary, which is closer to what the city actually needs.

### MCP Server Summary

| Component | Detail |
|---|---|
| Model deployed | Prophet (additive time series) |
| Tools exposed | `predict(start_date, end_date)`, `model_info()` |
| Transport | stdio (standard MCP) |
| Server framework | FastMCP |
| Model file | `models/prophet_model.pkl` (~450 KB) |
| Documentation | `src/mcp/README.md` |
| Reflection | `src/mcp/REFLECTION.md` |
| Claude Desktop tested | Yes — tools appeared and returned valid forecasts |

---

## 14. Design Decisions

*Owner: Rohan Marar*

### Temporal Train/Test Split vs. Random Split

**Decision:** All classifiers used a chronological 80/20 split (train: Sep 2023 – Mar 2024; test: Mar 2024 – May 2024) rather than a randomly shuffled split.

**Rationale:** 311 data is autocorrelated over time — patterns in one month carry into the next. A random shuffle would let future data leak into the training set, which inflates test metrics in a way that won't hold up in real deployment. Using a chronological split forces the model to predict requests it has never seen, which is exactly the situation you'd be in if you deployed this in practice. It also made the three-way comparison fair, since all classifiers were evaluated on the same held-out time window.

### Response Time Target: Tertiles Over Mean-Based Thresholds

**Decision:** The fast/medium/slow bucket thresholds were derived from tertiles of the training set's response time distribution (fast ≤ 40.4h, medium ≤ 165.2h, slow > 165.2h), not from mean-based cutoffs.

**Rationale:** The response time distribution is extremely right-skewed — Housing Violations can stay open for years. If we had used the mean as a threshold, the majority of records would fall into "fast" and we'd end up with a badly imbalanced target. Tertile-based thresholds give roughly equal class sizes (~1/3 each), which keeps the multi-class evaluation metrics meaningful. Using training-set tertiles (rather than global tertiles) also ensures there's no leakage from the test set into the class definitions.

### Feature Encoding: Label Encoding vs. One-Hot

**Decision:** Categorical features (neighborhood, request type, council district, department) were label-encoded as integers rather than one-hot encoded.

**Rationale:** Tree-based models (RF, XGBoost) handle label-encoded categoricals fine — they test threshold splits and don't care about the arbitrary integer ordering. One-hot encoding would explode the feature space to hundreds of dimensions, which increases memory usage and hurts K-NN distance computation. For K-NN specifically, we also switched to Manhattan distance (p=1) over Euclidean, since L1 is less sensitive to outliers in the encoded integer dimensions.

### Neighborhood-Level K-Means vs. Coordinate-Level DBSCAN

**Decision:** K-Means was run on neighborhood-level aggregates rather than raw lat/lon coordinates.

**Rationale:** Dead End 2 covers this in detail, but the short version is that 97% of geocoordinates in the dataset are null or invalid, so coordinate-level clustering wasn't a real option. The neighborhood string field is present in over 95% of records and is already the granularity at which the city manages service operations, so aggregating to that level was both data-driven and operationally sensible.

### MCP Model: Prophet Over SARIMA

**Decision:** Prophet was deployed as the MCP model rather than SARIMA.

**Rationale:** Both models achieved comparable accuracy (MAPE 11.6% vs. 11.8%), so this came down to deployment ergonomics. SARIMA's `SARIMAX ResultsWrapper` from statsmodels is version-sensitive — it can fail to deserialize correctly if the serving environment has a different statsmodels version than training. Prophet's model object is a plain Python class that serializes cleanly with pickle. We confirmed this by loading the saved model in a fresh virtual environment before submission.

---

## 15. References

[1] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

[2] Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 785–794. ACM.

[3] Taylor, S.J. & Letham, B. (2018). Forecasting at Scale. *The American Statistician*, 72(1), 37–45.

[4] Box, G.E.P. & Jenkins, G.M. (1976). *Time Series Analysis: Forecasting and Control*. Holden-Day, San Francisco.

[5] Cover, T. & Hart, P. (1967). Nearest Neighbor Pattern Classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.

[6] Kruskal, W.H. & Wallis, W.A. (1952). Use of Ranks in One-Criterion Variance Analysis. *Journal of the American Statistical Association*, 47(260), 583–621.

[7] Pearson, K. (1900). On the Criterion That a Given System of Deviations From the Probable in the Case of a Correlated System of Variables Is Such That It Can Be Reasonably Supposed to Have Arisen From Random Sampling. *Philosophical Magazine*, 50(302), 157–175.

[8] VanderPlas, J. (2016). *Python Data Science Handbook*. O'Reilly Media.

[9] City of Buffalo Open Data Portal. (2024). *311 Service Requests*. Dataset ID: whkc-e5vr. https://data.buffalony.gov/Quality-of-Life/311-Service-Requests/whkc-e5vr

[10] City of Buffalo Open Data Portal. (2024). *311 Service Requests (May 2024 – Present)*. Dataset ID: 3tj7-3tdz. https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-May-2024-Present-/3tj7-3tdz

[11] Anthropic. (2024). *Model Context Protocol (MCP)*. https://modelcontextprotocol.io/

[12] Scikit-learn Developers. (2024). *scikit-learn: Machine Learning in Python*. https://scikit-learn.org/stable/

---

## Reproducibility Statement

All models were trained with fixed random seeds (`random_state=42`, `np.random.seed(42)`). The full pipeline — from data download to model artifacts to output figures — runs start-to-finish without manual intervention via the scripts in `src/models/`. A dry-run verification was completed on a fresh virtual environment (Python 3.11, `pip install -r requirements.txt`) confirming all six algorithm scripts execute and produce the expected output files. This verification was completed by a team member on a separate machine before submission.

---

*Report prepared for EAS 587 — Spring 2026 | University at Buffalo*
*GitHub: https://github.com/Gustav-Proxi/buffalo-311-analysis*
