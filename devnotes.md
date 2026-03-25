# Dev Notes — Buffalo 311 Analysis

## Phase 2 Implementation Notes (March 2026)

### SARIMA + Prophet Data Loading

**Gotcha:** The two Socrata datasets have different date column names.
- Historical (`whkc-e5vr`): `open_date`
- Current (`3tj7-3tdz`): `createddate`

Using the wrong column name causes a `400 Bad Request` from the API — the error message doesn't say which column is wrong, you have to inspect the schema manually:
```bash
curl "https://data.buffalony.gov/resource/3tj7-3tdz.json?$limit=1"
```

**Fix applied:** Both `train_sarima.py` and `train_prophet.py` use the correct column names in the Socrata SoQL aggregation queries.

---

### Prophet Future Forecast Off-By-Many-Months Bug

`model.make_future_dataframe(periods=12, freq="MS")` extends from the **end of the training set** (2021-12), not from the end of available data (2026-03). Calling this with `periods=12` gives forecasts through 2022-12, which are all in the past — `future_fc` ends up empty.

**Fix:** Compute the gap between training end and data end, then add it to the desired horizon:
```python
extra = (last_ds.year - train_end.year) * 12 + (last_ds.month - train_end.month)
future = model.make_future_dataframe(periods=extra + periods, freq="MS")
```

---

### MCP Server — Model Must Be Pre-Trained

The MCP server (`src/mcp/server.py`) loads `models/prophet_model.pkl` at first call. If the pkl doesn't exist, the server starts fine but every tool call returns a JSON error. Run `train_prophet.py` first.

Lazy-load pattern used to avoid loading the model on import (which would block server startup if the file is missing).

---

### SARIMA Model Order Choice

Used `SARIMA(1,1,1)(1,1,1,12)` — standard seasonal ARIMA for monthly data.
- `d=1` confirmed by ADF test (p=0.706, non-stationary at level)
- `s=12` for annual seasonality
- AIC: 2120.9, BIC: 2135.2 on 156-month training set

Did not auto-fit order (auto-arima / pmdarima) to keep the script dependency-free and reproducible with a fixed order that's well-documented in the literature.

---

### Prophet Configuration

Key settings and why:
- `yearly_seasonality=True` — strong annual cycle confirmed in EDA (winter snow, spring potholes, summer housing violations)
- `weekly_seasonality=False` — monthly data, no within-week variation
- `changepoint_prior_scale=0.05` — slightly flexible trend to capture the 2014–2015 growth inflection
- `add_country_holidays("US")` — reduces demand on holiday weeks
- `seasonality_mode="additive"` — seasonal swings are roughly constant in absolute magnitude across the series

---

### Train/Test Split Strategy

Both models: train 2009-01 → 2021-12, test 2022-01 → 2023-12 (~2 years held out).
- Temporal split (not random) — mandatory for time series to avoid data leakage
- 2024+ excluded from test since partial-year data creates misleading MAPE

---

## Phase 1 Gotchas (from prior work)

- 97% of lat/lon coordinates were (0,0) or outside Buffalo bounds — set to NaN, don't use for spatial ML features
- Fuzzy duplicate detection via Levenshtein was O(n²) — switched to Case Reference ID dedup
- Mixed date formats in raw data — `pd.to_datetime(..., errors="coerce")` handles both MM/DD/YYYY and ISO 8601
- 8.4% of records have unknown neighborhood — accepted as limitation, not imputed

---

## TODO (Phase 2 remaining)

- [ ] Verify MCP server with Claude Desktop end-to-end
- [ ] Add `predict_by_neighborhood` tool to MCP server (future work)
- [ ] After teammates push their models, run algorithm comparison metrics
