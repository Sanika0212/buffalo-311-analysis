# MCP Reflection Write-up
**Vaishak G Kumar — Buffalo 311 Forecasting MCP Server**

---

## 1. Model Choice (1–2 paragraphs)

Prophet was selected as the deployed model over SARIMA for two practical reasons. First, Prophet produces richer structured output natively — it separates trend, yearly seasonality, and holiday effects into interpretable components, making its forecasts easier to explain to a non-technical city planner querying through Claude Desktop. SARIMA's output is a single predicted value with a confidence interval derived from a fitted state-space model; useful, but less self-documenting when delivered via a conversational API. Second, Prophet is significantly easier to serialize and reload without re-fitting: the trained object is a standard Python class with no ARMA parameter state that can become inconsistent on deserialization, unlike a SARIMAX ResultsWrapper which depends on statsmodels version compatibility.

That said, both models achieved comparable test-set accuracy on the 2022–2023 held-out period: Prophet reached MAE = 1,003 and MAPE = 11.6%, while SARIMA reached MAE = 1,037 and MAPE = 11.8%. The modest performance gap further justified choosing Prophet on deployment ergonomics rather than raw accuracy, since the difference is unlikely to matter for monthly resource planning decisions at the city level. The MCP server exposes model metadata via a second `model_info()` tool so users can inspect training metrics and understand the model's limitations before acting on a forecast.

---

## 2. Deployment Challenges (1–2 paragraphs)

The primary deployment challenge was data availability at inference time. The MCP server must produce forecasts from a pre-trained model without access to the raw dataset, because loading 1.2M rows on every tool call would be unacceptably slow and would require bundling a large CSV with the server. The solution was a lazy-load pattern: the Prophet model is deserialized from `models/prophet_model.pkl` on first call and cached in memory for subsequent requests. This means the only prerequisite for running the server is that `train_prophet.py` has been executed at least once. Input validation guards against the model being missing and returns a descriptive error rather than a crash, improving the Claude Desktop user experience.

A secondary challenge was API date alignment. The Socrata Open Data Portal exposes two separate datasets (historical 2008–2024 and current 2024–present) with different column names (`open_date` vs. `createddate`), which caused 400 errors during data fetching that were only caught at runtime. The fix required inspecting the live API schema before finalizing the aggregation queries. Additionally, Prophet's `make_future_dataframe` extends from the end of the training set (2021-12), not the end of available data (2026-03), so future forecasts required computing the gap manually and requesting a correspondingly larger horizon. These issues underscore a broader lesson: time series deployment surfaces subtle mismatches between training assumptions and production data boundaries that unit tests on static files would not catch.

---

## 3. Forward-Looking (1–2 paragraphs)

The most impactful near-term improvement would be retraining the model on a rolling basis — ideally monthly, triggered automatically as new 311 data is published to the Open Data Portal. Prophet's fast fit time (under 2 seconds on this dataset) makes online retraining feasible. A scheduled job could re-run `train_prophet.py` on the first of each month and atomically replace `prophet_model.pkl`, with the MCP server picking up the new model on its next cold start. This would eliminate the drift that accumulates between training cutoff and forecast date, which is already visible: the model was trained through 2021 and the 2024–2026 period was never seen during fitting.

Longer-term, the MCP server could be extended to support disaggregated forecasts — for example, `predict_by_type(request_type, start_date, end_date)` or `predict_by_neighborhood(neighborhood, start_date, end_date)`. These would require training separate Prophet or hierarchical models per stratum, but would be far more actionable for operational planning: a Housing Inspector scheduler cares about housing violation volume in specific districts, not city-wide totals. The MCP protocol is well-suited to this kind of structured tool composition, and Claude Desktop's context window could aggregate results across multiple tool calls to produce a comprehensive resource allocation report in natural language.
