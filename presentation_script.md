# Buffalo 311 · Phase 4 Presentation Script
**EAS 587 · Data-Intensive Computing · Spring 2026**
**Presenters: Vaishak · Sanika · Hari · Rohan**
**Target time: ~15–18 minutes + Q&A**

---

## Speaker Summary

| Speaker | Slides | Topic |
|---------|--------|-------|
| Vaishak | 1–3 | Intro, problem framing, pipeline overview |
| Sanika | 4–5 | Phase 1 — cleaning, EDA, equity evidence |
| Hari | 6–7 | Phase 2 — ML models + weather-aware forecasting |
| Rohan | 8–14 | Phase 3 (Spark, MCP), dashboard, weather, stakeholder impact, limitations, close + Q&A |

---

## VAISHAK — Slides 1–3 (~4 min)

---

### Slide 1 — Title

Good afternoon. We're presenting Phase 4 of the Buffalo 311 Analysis project for EAS 587. My name is Vaishak G Kumar. With me today are Sanika Najan, Hariharaa Sudan, and Rohan Marar.

Our project builds an end-to-end data-intensive pipeline over 1.29 million Buffalo 311 service requests — spanning four phases, from raw data ingest to a deployed MCP tool running inside Claude Desktop. The question driving all of it: where are the inefficiencies, and who bears the cost of those delays?

---

### Slide 2 — The 311 System at a Glance

Let me set the stage. Buffalo's 311 system has logged 1.29 million service requests since 2008. The resolution rate looks healthy at 99.4%, but the median response time is 116.8 hours — almost five days. And that average hides a lot.

The slowest neighborhood, Schiller Park, waits roughly three times longer than Central — 144 hours versus 58. Housing violations make up nearly 15% of all requests across 250-plus categories.

We framed the work around four stakeholder use cases. City planners need to forecast seasonal demand and pre-position crews before weather hits. Equity auditors need to quantify which neighborhoods are treated differently. Housing inspectors need hotspot maps for proactive enforcement. And resource managers need to predict the type-mix of incoming requests, not just the volume.

311 is the city's largest qualitative feedback loop — and the data that drives operations is the same data that reveals who gets pushed to the back of the queue.

---

### Slide 3 — End-to-End Pipeline

Here's the architecture that ties all four phases together.

Every layer is either a persisted Delta table or a serialized model, so the entire flow is reproducible from a single run. Raw CSVs come in from the Buffalo Open Data Portal via the Socrata API. Phase 1 cleans and explores. Phase 2 runs the machine learning. Phase 3 moves the workloads onto Spark and Databricks with a Bronze→Silver→Gold medallion architecture, and deploys the forecast model as an MCP server. Phase 4 brings it all together in a stakeholder dashboard.

I'll hand off to Sanika, who will walk through Phase 1.

---

## SANIKA — Slides 4–5 (~4 min)

---

### Slide 4 — Phase 1: Cleaning & EDA

Thanks Vaishak. Phase 1 was about getting the data into a state we could actually trust.

We wrote 17 cleaning operations in `src/data_cleaning.py`. The key ones: datetime parsing with AM/PM handling using `try_to_timestamp`, coordinate validation bounding every point to the Buffalo bounding box, deduplication on stable Case IDs using a window function, and computing response time as close-minus-open in hours. Every run produces an audit JSON — `cleaning_quality_report.json` — so we can reproduce or inspect any cleaning decision.

On the EDA side, annual 311 volume grew from roughly 60,000 requests in 2009 to 99,548 by 2023 — a steady climb through 2018 that accelerates sharply in the final years. That growth signal matters for forecasting: the model needs to handle trend, not just seasonality.

---

### Slide 5 — Phase 1: The Equity Question

This slide is the one I want you to sit with for a moment.

The bar chart shows median response time by neighborhood. This is not a random distribution. We ran two statistical tests. Kruskal-Wallis on response time versus neighborhood gives an H-statistic of 7,240 with p less than 0.001. Chi-Square on case status versus district gives chi-squared of 8,677, also p less than 0.001. Both tests reject the null — the gap is structural, not noise.

To make that concrete: a resident in Schiller Park waits roughly six days for a request that a resident in Central sees resolved in two and a half. That's not a service level variation. That's a policy question.

I'll hand off to Hari, who will take you through the machine learning work in Phase 2.

---

## HARI — Slides 6–7 (~4 min)

---

### Slide 6 — Phase 2: Machine Learning

Thanks Sanika. In Phase 2 we trained across two distinct problem families — time-series forecasting and multi-class classification — both on a strict chronological split to prevent data leakage.

For forecasting, we compared SARIMA and Prophet. SARIMA achieved an MAE of 1,037 and MAPE of 11.8% on a 2022–2023 hold-out. Prophet was slightly better — MAE 1,003, MAPE 11.6%. Both models hit below 12% MAPE, which is strong for a public service demand signal.

For classification — predicting which request type is coming in — XGBoost led with 60.9% accuracy and an F1 of 0.588. Random Forest followed at 58%, and KNN served as our baseline at 53.5%. The chronological train/test boundary was March 24, 2024, which mirrors how you'd actually deploy this system.

We also ran K-Means clustering on neighborhood-level features at k=3, achieving a silhouette score of 0.449. That gives us three latent service-burden clusters — not a predictive model, but a useful stakeholder lens for routing decisions.

---

### Slide 7 — Forecast in Action

The headline result: adding NOAA weather regressors to Prophet cuts hold-out RMSE by about 6%, from 3,236 down to 3,045. On the full 24-month test set, Prophet plus weather achieves an MAPE of 11.56%.

What does that actually buy the city? You can pre-position road crews before a snowfall event rather than reacting after. You can stage sanitation and parks resources ahead of heat waves. And critically, you can anticipate a shift in the type-mix of requests, not just total volume — so you're deploying the right crews, not just more crews.

I'll hand off to Rohan, who will take you through Phase 3 and the final dashboard.

---

## ROHAN — Slides 8–14 (~6 min)

---

### Slide 8 — Phase 3: Spark + Delta Lake on Databricks

Thanks Hari. In Phase 3 we moved the workload onto Databricks with a Medallion architecture — Bronze for raw ingest, Silver for cleaned and validated data, Gold for feature-ready tables.

On the MLlib side, we built a full pipeline: `VectorAssembler`, `StandardScaler`, `RandomForestClassifier`, and `CrossValidator` — with the scaler inside the pipeline to prevent leakage. The MLlib models match or slightly beat the scikit-learn equivalents: Random Forest accuracy improves from 0.63 to 0.64, GBT AUC from 0.71 to 0.72. That parity validates our Phase 2 results and confirms the pipeline is sound.

Delta Lake gives us four things: ACID writes, schema enforcement, time travel for reproducibility, and a clean handoff contract between pipeline stages.

---

### Slide 9 — Phase 3: MCP Integration

The other Phase 3 deliverable is the MCP server. We took the pickled Prophet model and wrapped it with FastMCP, deploying it as a tool inside Claude Desktop.

The registration is clean: a `predict` function takes a start date and end date, calls the model, and returns a JSON payload with point estimates, 95% confidence intervals, and the training MAPE so the user knows what uncertainty they're working with.

Why MCP instead of a REST API? Three reasons. First, it's conversational — the LLM picks the tool and fills in the arguments. A planner can type "what does demand look like next February?" and Claude handles the rest. Second, it's self-describing — we expose a `model_info()` tool that surfaces training metrics. Third, it's bounded and deployable with a single config entry.

---

### Slide 10 — Phase 4: Final Dashboard

Phase 4 brought everything together. The top banner shows the four headline metrics so a stakeholder can orient immediately. Below that: monthly volume with a 12-month forward forecast, the neighborhood response-time map, top request types, and model performance cards — XGBoost at 60.9% and Prophet plus weather at 11.56% MAPE.

---

### Slide 11 — Why Weather Earns Its Place

Three weather insights worth calling out explicitly.

First: snow drives infrastructure. Pearson correlation between monthly snowfall and pothole, debris, and road-related requests is approximately 0.41 — and the freeze-thaw effect carries that signal into spring.

Second: extreme heat drives quality-of-life complaints. More extreme-heat days means consistent lift in park, sanitation, and litter categories.

Third — and this connects back to Sanika's equity slide — weather widens the gap. Adverse weather doesn't add uniform delay. It stretches already-long times in underserved neighborhoods disproportionately. The equity problem gets worse when the system is under pressure.

---

### Slide 12 — Stakeholder Impact

All four use cases are addressed. Operations teams get seasonal forecasting and an MCP tool that delivers next year's monthly volume in a chat reply. Equity auditors get Kruskal-Wallis evidence that's auditable, tied to a map they can show in a policy meeting. Housing inspectors get K-Means clusters as a routing tool.

The key framing: 311 is both a service pipeline and an equity signal. Interventions exist on both sides — demand via forecasting, supply via targeted reallocation to underserved neighborhoods.

---

### Slide 13 — Limitations & Future Work

Three limitations to flag honestly.

Weather data comes from a single NOAA station at Buffalo Niagara Airport — lake-effect snow varies across the city, so a gridded or multi-station product would improve the model. Second, weather and 311 demand share an annual cycle, so part of the correlation reflects calendar effects rather than direct causation — deseasonalized residual modeling would untangle that. Third, the serverless Databricks environment hit restrictions with CrossValidator, so MLlib metrics reflect a base configuration; a dedicated cluster would let us tune further.

The clear next step is a live Streamlit app with neighborhood filters, request-type drill-down, and refreshed forecasts from a scheduled Databricks job.

---

### Slide 14 — Thank You & Questions

That's the full picture. Buffalo's 311 system is forecastable, its inequity is measurable, and weather widens the gap.

A few questions we anticipate:

**Why MAPE and not MAE alone?** MAPE is scale-invariant — it lets us compare forecast quality across windows with different volume levels.

**Why FastMCP over a REST endpoint?** The conversational interface means the LLM handles argument resolution — no client SDK required on the planner's side.

**What does K-Means actually buy you?** A neighborhood typology for stakeholder communication, not a predictive model. A decision-making lens, not a forecast.

**Is the dashboard going into production?** Version one is static today. Hosted Streamlit with live data is the planned next step.

The repository is at github.com/Gustav-Proxi/buffalo-311-analysis. Thank you.
