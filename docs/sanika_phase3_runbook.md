# Sanika Phase 3 Runbook

This runbook documents Sanika Najan's assigned Phase 3 notebooks: the Silver and Gold layers of the Buffalo 311 Databricks lakehouse.

## Prerequisites

- Run `01_bronze_layer.ipynb` first.
- Confirm the Delta table `workspace.default.bronze_buffalo311` exists.
- Use a Databricks Runtime with Delta Lake enabled.
- Silver and Gold notebooks write managed Unity Catalog tables with `saveAsTable`; they do not write to Public DBFS root paths such as `dbfs:/delta/...`.

## Run Order

1. `02_silver_layer.ipynb`
2. `03_gold_layer.ipynb`

## Silver Layer Output

`02_silver_layer.ipynb` reads `workspace.default.bronze_buffalo311` and writes:

- `workspace.default.silver_buffalo311`

Main transformations:

- Normalizes raw column names into Spark-friendly names.
- Detects key Buffalo 311 fields such as open date, closed date, request type, neighborhood, council district, status, and location.
- Casts timestamps and numeric location fields.
- Computes response-time features and late-response flags.
- Standardizes string values and fills missing categorical fields with `Unknown`.
- Removes duplicate case records while preserving rows that do not have a case ID.

## Gold Layer Output

`03_gold_layer.ipynb` reads `workspace.default.silver_buffalo311` and writes:

- `workspace.default.gold_response_metrics`
- `workspace.default.gold_demand_forecast_features`
- `workspace.default.gold_neighborhood_equity_features`
- `workspace.default.gold_mllib_feature_set`

Main outputs:

- Response-time metrics by neighborhood and request type.
- Monthly and seasonal demand aggregates for forecasting/modeling.
- Neighborhood equity features comparing each neighborhood against citywide response-time baselines.
- Joined MLlib feature table for downstream Spark model notebooks.

## Quick Validation Queries

```sql
SELECT COUNT(*) FROM workspace.default.silver_buffalo311;
SELECT COUNT(*) FROM workspace.default.gold_response_metrics;
SELECT COUNT(*) FROM workspace.default.gold_demand_forecast_features;
SELECT COUNT(*) FROM workspace.default.gold_neighborhood_equity_features;
SELECT COUNT(*) FROM workspace.default.gold_mllib_feature_set;
```

```sql
SELECT *
FROM workspace.default.gold_neighborhood_equity_features
ORDER BY avg_response_gap_vs_city DESC
LIMIT 10;
```

## Handoff Notes

- `04_mllib_models.ipynb` should read from Gold tables rather than directly from raw Bronze data.
- `workspace.default.gold_response_metrics` is best for neighborhood/request-type response modeling.
- `workspace.default.gold_demand_forecast_features` is best for monthly demand forecasting and weather joins.
- `workspace.default.gold_neighborhood_equity_features` is best for equity-focused analysis and summary reporting.
- `workspace.default.gold_mllib_feature_set` is best as a direct input for downstream Spark MLlib experiments.
