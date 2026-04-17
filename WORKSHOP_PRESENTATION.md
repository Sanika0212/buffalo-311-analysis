# Buffalo 311 — Phase 3 Workshop
## Apache Spark, Delta Lake & Databricks

**EAS 587 | April 17, 2026**

**Team:** Vaishak G Kumar | Sanika Najan | Hariharaa Sudan S | Rohan Marar

---

## Agenda

1. Medallion Architecture Overview
2. Bronze / Silver / Gold Layers
3. Weather Data Integration
4. Combined Model Results
5. Challenges & Lessons Learned
6. Live Demo

---

## 1. Medallion Architecture

```
CSV (1.29M rows)
       |
       v
+------------------+
|     BRONZE       |  Raw ingestion, no transforms
|  bronze_buffalo  |  ACID + time-travel versioning
|      311         |
+------------------+
       |
       v
+------------------+
|     SILVER       |  Cleaned, typed, deduplicated
| silver_buffalo   |  Null handling, standardization
|      311         |
+------------------+
       |
       v
+------------------+
|      GOLD        |  Business aggregates
| gold_response_   |  ML feature tables
|    metrics       |  Equity scoring
+------------------+
```

---

## 2. Layer Details

### Bronze Layer (Vaishak)
- Raw 311 CSV loaded to Delta table
- No transformations — data as received
- Metadata: `_ingestion_timestamp`, `_source_file`
- **Output:** `bronze_buffalo311`

### Silver Layer (Sanika)
- Timestamp parsing (AM/PM format handling)
- Type casting (numeric, datetime)
- Deduplication by Case ID
- String standardization (neighborhoods, request types)
- Response time calculation
- **Output:** `silver_buffalo311`

### Gold Layer (Sanika)
| Table | Purpose |
|-------|---------|
| `gold_response_metrics` | Avg response time by neighborhood + type |
| `gold_demand_forecast_features` | Monthly/seasonal aggregates |
| `gold_neighborhood_equity_features` | Equity gap scoring |
| `gold_mllib_feature_set` | Joined features for ML |

---

## 3. Weather Data Integration (Rohan)

**Source:** NOAA Daily Summary — Buffalo Niagara Airport (USW00014733)

**Features Used:**
- TMAX, TMIN, TAVG (temperature)
- PRCP, SNOW, SNWD (precipitation)
- AWND (wind speed)
- Derived: snow days, extreme heat/cold days

**Join:** Weather monthly aggregates + 311 demand features on `(year, month)`

---

## 4. Key Insights from Weather Analysis

### Insight 1: Snow Drives Pothole Requests
- Higher snowfall months correlate with pothole/debris spikes
- Freeze-thaw cycles cause rapid pavement degradation

### Insight 2: Heat Increases Park/Sanitation Complaints
- Months with 5+ days above 85F show elevated complaints
- Organic decomposition + increased park usage

### Insight 3: Winter Widens Equity Gap
- High-need neighborhoods have longer response times in winter
- Weather-driven demand surges hit underserved areas hardest

---

## 5. Combined Model Results

| Parameter | Value |
|-----------|-------|
| Model | Gradient Boosted Trees Regressor |
| Target | Monthly 311 Request Volume |
| Features | 12 weather + seasonality |
| Train/Test | 152 / 39 months |
| **RMSE** | **1267.83** |
| **MAE** | **914.98** |
| **R-squared** | **0.368** |

**Top Features:**
1. `avg_temp` (0.266)
2. `total_snow` (0.177)
3. `avg_wind_speed` (0.156)

---

## 6. Challenges & Lessons Learned

| Challenge | Solution |
|-----------|----------|
| Pandas to Spark MLlib | Used sklearn on aggregated monthly data (appropriate scale) |
| Notebook dependencies | Built aggregations from raw table when gold not ready |
| NOAA mixed types | Careful casting (TMAX bigint, TAVG string, DATE date) |
| AM/PM timestamps | `try_to_timestamp` with backtick-quoted column names |
| Serverless restrictions | Split deduplication into separate statement |

---

## 7. Delta Lake Benefits

- **ACID Transactions** — Reliable concurrent writes
- **Schema Enforcement** — Prevents bad data ingestion
- **Time Travel** — Query any previous version
- **Audit History** — `DESCRIBE HISTORY table_name`

```sql
-- Query previous version
SELECT * FROM bronze_buffalo311 VERSION AS OF 0;

-- View change history
DESCRIBE HISTORY silver_buffalo311;
```

---

## 8. Notebook Run Order

```
01_bronze_layer.ipynb      --> bronze_buffalo311
        |
        v
02_silver_layer.ipynb      --> silver_buffalo311
        |
        v
03_gold_layer.ipynb        --> gold_* tables
        |
        v
05_additional_data.ipynb   --> weather integration + model
```

---

## 9. Live Demo

1. Show Delta tables in Databricks catalog
2. Query `bronze_buffalo311` row count
3. Show Silver layer transformations
4. Query Gold equity features
5. Display weather-311 correlation
6. Run combined model prediction

```sql
-- Quick validation
SELECT COUNT(*) FROM bronze_buffalo311;
SELECT COUNT(*) FROM silver_buffalo311;
SELECT * FROM gold_neighborhood_equity_features
ORDER BY avg_response_gap_vs_city DESC LIMIT 5;
```

---

## 10. Summary

| Task | Owner | Status |
|------|-------|--------|
| Bronze Layer | Vaishak | Done |
| Silver Layer | Sanika | Done |
| Gold Layer | Sanika | Done |
| MLlib Models | Hariharaa | In Progress |
| Weather + Combined Model | Rohan | Done |
| Summary Report | Rohan | Done |

**Repository:** github.com/Gustav-Proxi/buffalo-311-analysis

---

## Questions?
