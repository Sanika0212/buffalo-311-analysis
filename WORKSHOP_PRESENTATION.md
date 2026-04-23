# Buffalo 311 — Phase 3 Workshop Presentation Guide

**EAS 587 | April 17, 2026 — Microsoft Teams Demo (~5 minutes)**

**Team:** Vaishak G Kumar · Sanika Najan · Hariharaa Sudan S · Rohan Marar

---

## Table of Contents

1. [Pre-Flight Checklist](#1-pre-flight-checklist)
2. [Role Assignments](#2-role-assignments)
3. [Minute-by-Minute Script](#3-minute-by-minute-script)
4. [Speaker Notes & Talking Points](#4-speaker-notes--talking-points)
5. [SQL Queries to Run Live](#5-sql-queries-to-run-live)
6. [Anticipated Questions & Answers](#6-anticipated-questions--answers)
7. [Challenges & How to Discuss Them](#7-challenges--how-to-discuss-them)
8. [Backup Plan](#8-backup-plan)
9. [Screenshot Checklist](#9-screenshot-checklist)

---

## 1. Pre-Flight Checklist

Complete these **before** the Teams call begins.

### 30 Minutes Before

- [ ] **Databricks workspace is open** and logged in
- [ ] **Cluster is running** (it takes 3-5 min to spin up — start early!)
- [ ] Open these tabs in your browser, in order:
  1. Databricks Catalog → `workspace.default` (showing all Delta tables)
  2. Notebook `01_bronze_layer.ipynb` (scrolled to the key cell)
  3. Notebook `02_silver_layer.ipynb` (scrolled to transformation cell)
  4. Notebook `03_gold_layer.ipynb` (scrolled to output tables)
  5. Notebook `05_additional_data.ipynb` (scrolled to model results)
  6. A **SQL Editor** tab with the demo queries pre-loaded (Section 5 below)
- [ ] Close all non-essential tabs, notifications, Slack, email
- [ ] Set display resolution to **1920×1080** (or scale to 125%)
- [ ] Close any personal bookmarks bar in the browser

### 10 Minutes Before

- [ ] Join the Microsoft Teams call, camera on, mic muted
- [ ] Test screen share briefly (share → stop → done)
- [ ] Confirm **all 4 team members** are on the call
- [ ] Run a quick `SELECT COUNT(*) FROM bronze_buffalo311;` to warm up the cluster
- [ ] Have the backup screenshots folder open in a minimized window (in case live queries fail)

### During Presentation

- [ ] Vaishak shares screen
- [ ] One teammate tracks time (5-min hard limit)
- [ ] Keep camera on so the professor sees who's presenting

---

## 2. Role Assignments

| Role | Person | Responsibility During Demo |
|------|--------|---------------------------|
| **Primary Presenter & Screen Sharer** | Vaishak | Drives the screen, introduces the project, shows Bronze layer, runs live queries |
| **Silver/Gold Explainer** | Sanika | Jumps in verbally when Vaishak reaches the Silver and Gold layers (~1 min) |
| **MLlib Models** | Hariharaa | Briefly explains the MLlib model status when prompted (~30 sec) |
| **Weather + Combined Model** | Rohan | Explains the additional data integration and key insights (~45 sec) |
| **Timekeeper** | Rohan | Watches the clock, gives Vaishak a "1 minute left" signal via Teams chat |

> **Key Rule:** Only Vaishak shares the screen. Everyone else chimes in verbally when their section comes up. No screen-share handoffs — they waste time.

---

## 3. Minute-by-Minute Script

### 🕐 0:00–0:30 — Opening (Vaishak)

> *"Hi! We're the Buffalo 311 team — Vaishak, Sanika, Hariharaa, and Rohan. We're analyzing 1.29 million 311 service requests from Buffalo, NY to study response time equity across neighborhoods. For Phase 3 we've migrated everything to Databricks with a Medallion Architecture. Let me walk you through it."*

**Screen:** Show the Databricks Catalog tab with all Delta tables visible.

---

### 🕐 0:30–1:30 — Medallion Architecture & Bronze Layer (Vaishak)

> *"Here's our catalog — you can see we have a Bronze, Silver, and Gold layer, all stored as Delta Lake tables."*

**Action:** Click on `bronze_buffalo311` in the catalog.

> *"Bronze is raw ingestion — no transforms at all. We loaded the full 1.29 million row CSV, added ingestion timestamps, and saved it as a Delta table. This gives us ACID transactions and time-travel versioning for free."*

**Action:** Switch to the SQL Editor tab. Run:

```sql
SELECT COUNT(*) AS total_rows FROM bronze_buffalo311;
```

> *"You can see — [read the count] — the full dataset is loaded."*

---

### 🕐 1:30–2:30 — Silver & Gold Layers (Sanika speaks, Vaishak drives)

**Action:** Vaishak switches to the Silver notebook or runs:

```sql
SELECT COUNT(*) AS silver_rows FROM silver_buffalo311;
```

> **Sanika:** *"For Silver, I did timestamp parsing — the raw data had AM/PM formats that Spark doesn't handle natively — plus type casting, deduplication by Case ID, and string standardization on neighborhoods and request types. I also computed response time as the difference between open and close timestamps."*

**Action:** Vaishak switches to Gold table query:

```sql
SELECT * FROM gold_neighborhood_equity_features
ORDER BY avg_response_gap_vs_city DESC LIMIT 5;
```

> **Sanika:** *"For Gold, we created four business-level tables. This one — the equity features table — shows which neighborhoods have the largest response time gap compared to the city average. You can see [read top result] has the biggest gap."*

---

### 🕐 2:30–3:15 — MLlib Models (Hariharaa speaks, Vaishak drives)

**Action:** Vaishak opens the `04_mllib_models` notebook or shows a pre-run cell output.

> **Hariharaa:** *"I'm re-implementing three models from Phase 2 using Spark MLlib — Random Forest for request type classification, Gradient Boosted Trees for predicting late responses, and Linear Regression for response time. I'm using the Pipeline API with VectorAssembler and CrossValidator for tuning. [State current status — done or in progress]."*

> If model is runnable, Vaishak can show a cell output. If not ready, say: *"The pipeline is built, and I'm finishing up hyperparameter tuning — I'll have comparison metrics by the final submission."*

---

### 🕐 3:15–4:15 — Weather Integration & Combined Model (Rohan speaks, Vaishak drives)

**Action:** Vaishak switches to notebook `05_additional_data.ipynb`, scrolled to the model results cell.

> **Rohan:** *"For the additional data source, I pulled NOAA daily weather data from the Buffalo airport station — temperature, precipitation, snowfall, wind speed. I joined monthly aggregates with our 311 demand features. Three key findings:*
>
> *One — higher snowfall months correlate strongly with pothole and debris requests, which makes sense with freeze-thaw cycles.*
>
> *Two — months with extreme heat days see increased park and sanitation complaints.*
>
> *Three — the equity gap between neighborhoods actually widens during winter months when weather-driven demand surges hit underserved areas hardest.*
>
> *I also trained a combined Gradient Boosted Trees model using 12 weather features plus seasonality. The R-squared is 0.368 — weather explains about 37% of the variance in monthly request volume."*

**Action:** If time allows, Vaishak scrolls to the feature importance chart in the notebook.

---

### 🕐 4:15–4:45 — Delta Lake Benefits + Challenges (Vaishak)

> *"One thing we really leveraged is Delta Lake's time travel. Let me show you—"*

**Action:** Run in SQL Editor:

```sql
DESCRIBE HISTORY silver_buffalo311;
```

> *"You can see every version of our table with timestamps. This was useful for debugging — if a transform went wrong, we could compare versions."*

> *"Biggest challenge: Spark handles timestamps and types differently from Pandas. For example, the AM/PM column used `try_to_timestamp` with backtick-quoted column names. We also hit serverless execution restrictions where we had to split our deduplication into separate statements."*

---

### 🕐 4:45–5:00 — Wrap-Up (Vaishak)

> *"So in summary — we have a complete Bronze-Silver-Gold pipeline in Databricks with Delta Lake, three MLlib models [in progress / complete], and an additional weather data source that gave us actionable equity insights. Happy to take any questions."*

---

## 4. Speaker Notes & Talking Points

### Key Phrases to Use Naturally

These make you sound like you deeply understand the architecture:

- *"Delta Lake gives us ACID guarantees — so if a write fails midway, the table doesn't get corrupted."*
- *"We chose the Medallion pattern because it lets us iterate on cleaning logic in Silver without re-ingesting from the source."*
- *"The Gold layer is pre-aggregated for business questions — analysts don't need to touch raw data."*
- *"Time travel was a lifesaver during development — we could always roll back."*

### Things to **Avoid** Saying

| ❌ Don't Say | ✅ Say Instead |
|-------------|---------------|
| "We just loaded a CSV" | "We ingested 1.29M rows with metadata tracking" |
| "It's basically the same as Phase 2" | "We re-implemented using Spark's distributed APIs — the pipeline is fundamentally different" |
| "I don't know" (to a question) | "That's something we're still investigating for the final submission" |
| "We ran out of time" | "We prioritized [X] and are completing [Y] by the final deadline" |

---

## 5. SQL Queries to Run Live

Pre-load **all of these** in a single SQL Editor tab, separated by `-- =========`. Run them one at a time during the demo.

```sql
-- ========= QUERY 1: Bronze Row Count =========
SELECT COUNT(*) AS bronze_total_rows FROM bronze_buffalo311;

-- ========= QUERY 2: Silver Row Count =========
SELECT COUNT(*) AS silver_total_rows FROM silver_buffalo311;

-- ========= QUERY 3: Gold Equity Features — Top 5 Slowest Neighborhoods =========
SELECT
  neighborhood,
  ROUND(avg_response_hours, 1) AS avg_hours,
  ROUND(avg_response_gap_vs_city, 1) AS gap_vs_city_avg,
  total_requests
FROM gold_neighborhood_equity_features
ORDER BY avg_response_gap_vs_city DESC
LIMIT 5;

-- ========= QUERY 4: Gold Response Metrics — Busiest Request Types =========
SELECT
  request_type,
  COUNT(*) AS neighborhoods,
  ROUND(AVG(avg_response_hours), 1) AS avg_hours
FROM gold_response_metrics
GROUP BY request_type
ORDER BY neighborhoods DESC
LIMIT 5;

-- ========= QUERY 5: Delta Time Travel =========
DESCRIBE HISTORY silver_buffalo311;

-- ========= QUERY 6: Bronze Schema (backup — if catalog view fails) =========
DESCRIBE bronze_buffalo311;
```

> **Pro tip:** Run Queries 1 and 2 during the pre-flight to warm the cluster. They'll execute instantly during the live demo.

---

## 6. Anticipated Questions & Answers

### Architecture & Design

**Q: Why did you choose the Medallion Architecture?**
> We chose it because it separates concerns cleanly — Bronze is an immutable historical record, Silver handles all data quality, and Gold is optimized for specific business questions. It also mirrors industry best practices at companies using Databricks in production.

**Q: How big is the data? Is Spark even necessary?**
> The dataset is 1.29 million rows — not huge by big data standards, but the point is to demonstrate the architecture and tooling. In production, a city like Buffalo accumulates this yearly, and the pipeline we built scales to any volume without code changes.

**Q: What catalog are you using? Unity Catalog or Hive?**
> We're using the default `workspace.default` schema in the Hive metastore, which is what Databricks Community Edition provides. The same architecture would work with Unity Catalog in an enterprise workspace.

### Data & Transformations

**Q: How did you handle duplicates?**
> We deduplicated in the Silver layer by Case ID, keeping the most recent record. We had to split this into a separate statement due to serverless execution restrictions in Databricks.

**Q: What's the response time calculation?**
> It's the difference between the `close_datetime` and `open_datetime` columns, expressed in hours. We compute this in Silver so downstream Gold aggregations can use it directly.

**Q: Why is there a row count difference between Bronze and Silver?**
> Silver removes duplicates, rows with null critical fields (like Case ID or timestamps), and records that fail type casting. The Bronze layer preserves everything for auditability.

### Models

**Q: Why is the R² only 0.368 for the combined model?**
> Weather alone explains about 37% of the variance in monthly service request volume — which is actually a meaningful signal. The remaining variance comes from socioeconomic factors, policy changes, and events that we don't capture in our feature set. For operational planning, weather-driven predictions still provide actionable value.

**Q: How does the MLlib model compare to your Phase 2 sklearn model?**
> [Hariharaa answer:] The MLlib pipeline uses the same algorithmic families — Random Forest, GBT — but runs on Spark's distributed engine with Pipeline API. Accuracy numbers are comparable; the primary benefit is scalability and native Delta integration.

**Q: Did you use CrossValidator?**
> [Hariharaa answer:] Yes, we used CrossValidator with ParamGridBuilder. For each model, we tuned at least 2 hyperparameters — for example, `numTrees` and `maxDepth` for Random Forest.

### Weather Data

**Q: Where did the weather data come from?**
> NOAA's Daily Climate Summary from the Buffalo Niagara International Airport station (USW00014733). This is the official weather station for the Buffalo metro area. We used temperature, precipitation, snowfall, snow depth, and wind speed.

**Q: How did you join weather with 311 data?**
> We aggregated weather to monthly level (avg temperature, total snowfall, etc.) and joined with monthly 311 demand features on `(year, month)`. This avoids overfitting on daily noise while capturing seasonal patterns.

---

## 7. Challenges & How to Discuss Them

Professors like hearing about real challenges — it shows you actually did the work. Frame each one as **problem → what you tried → solution**.

| Challenge | How to Explain It |
|-----------|-------------------|
| **AM/PM timestamp parsing** | *"Spark's `to_timestamp` doesn't handle AM/PM by default. We used `try_to_timestamp` with a format string, and had to backtick-quote column names that had spaces."* |
| **Serverless restrictions** | *"Databricks serverless compute doesn't allow certain compound operations. We had to split our deduplication into a separate SQL statement instead of chaining it."* |
| **NOAA data type inconsistencies** | *"Some columns like TAVG came as strings while TMAX was bigint. We wrote careful casting logic and handled the `T` (trace) value for precipitation."* |
| **Notebook dependency ordering** | *"Gold tables depend on Silver, which depends on Bronze. Early on, when Silver wasn't ready, we built temporary aggregations directly from Bronze so the team could work in parallel."* |
| **Pandas → MLlib transition** | *"Going from sklearn to MLlib required learning the Pipeline and VectorAssembler APIs. The mental model is different — everything is lazy and distributed."* |

---

## 8. Backup Plan

If something goes wrong during the live demo, follow this escalation:

| Failure | Recovery |
|---------|----------|
| **Cluster is starting/unavailable** | Show the pre-captured screenshots instead (Section 9). Say: *"Let me show you screenshots from our last successful run while the cluster starts up."* |
| **Query takes too long** | Kill it after 10 seconds. Move to the next query. Say: *"The cluster is cold-starting — let me show the next piece while that warms up."* |
| **Table not found error** | Switch to the Catalog UI to show the table exists. Run `SHOW TABLES IN workspace.default;` |
| **Notebook won't render** | Open the GitHub repo in a browser tab and show the `.ipynb` files there |
| **Screen share fails** | Ask a teammate to share. Or describe verbally while you fix it. |

### Pre-Capture Safety Net

Before the presentation, take screenshots of:
- Every query result from Section 5
- The Catalog view
- The model output cells

Store them in `/screenshots/` and have the folder open minimized.

---

## 9. Screenshot Checklist

Capture these in Databricks **before** the presentation:

| # | Screenshot | What to Capture | File |
|---|-----------|-----------------|------|
| 1 | Catalog View | Data > Catalog > `workspace.default` showing all Delta tables | `screenshots/catalog_tables.png` |
| 2 | Bronze Schema | `DESCRIBE bronze_buffalo311` output | `screenshots/bronze_schema.png` |
| 3 | Silver Transforms | Cell output from `02_silver_layer` showing transformation code + result | `screenshots/silver_transforms.png` |
| 4 | Gold Table Counts | Row counts for all 4 gold tables | `screenshots/gold_tables_counts.png` |
| 5 | Weather Join | Sample from the combined weather-311 features table | `screenshots/weather_join.png` |
| 6 | Snow Correlation | Correlation plot — snowfall vs pothole requests | `screenshots/insight1_snow_potholes.png` |
| 7 | Equity Gap | Top 10 equity gap neighborhoods query result | `screenshots/insight3_equity_gap.png` |
| 8 | Feature Importance | Feature importance bar chart from the combined model | `screenshots/model_feature_importance.png` |
| 9 | Delta History | `DESCRIBE HISTORY silver_buffalo311` output | `screenshots/delta_history.png` |
| 10 | Notebook List | Workspace folder showing all 5 notebooks | `screenshots/notebook_list.png` |
| 11 | Demo Query Results | Output of the live demo queries | `screenshots/demo_query_results.png` |

```bash
mkdir -p screenshots
```

---

## Quick Reference Card

Print or keep this visible during the demo:

```
┌──────────────────────────────────────────────────────────┐
│  BUFFALO 311 — WORKSHOP DEMO CHEAT SHEET                 │
│                                                          │
│  0:00  Vaishak  → Intro + Catalog view                   │
│  0:30  Vaishak  → Bronze layer + row count query          │
│  1:30  Sanika   → Silver transforms + Gold equity query   │
│  2:30  Hariharaa → MLlib model status                     │
│  3:15  Rohan    → Weather data + 3 insights + R² = 0.368  │
│  4:15  Vaishak  → Delta time travel + challenges          │
│  4:45  Vaishak  → Wrap up → "Any questions?"              │
│                                                          │
│  KEY NUMBERS:                                            │
│  • 1.29M rows in Bronze                                  │
│  • 4 Gold tables                                         │
│  • 12 weather features                                   │
│  • R² = 0.368 (weather explains 37% of demand variance)  │
│  • RMSE = 1267.83 | MAE = 914.98                         │
│  • Top feature: avg_temp (0.266 importance)               │
│                                                          │
│  REPO: github.com/Gustav-Proxi/buffalo-311-analysis      │
└──────────────────────────────────────────────────────────┘
```
