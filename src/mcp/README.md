# Buffalo 311 Forecasting MCP Server

MCP server that exposes a trained Prophet time series model as a conversational
tool. City planners can query forecasted monthly 311 request volumes via Claude
Desktop.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
cd /path/to/repo
python src/models/train_prophet.py
```

This downloads data from the Buffalo Open Data Portal, fits the Prophet model,
and saves it to `models/prophet_model.pkl`.

### 3. Run the MCP server

```bash
python src/mcp/server.py
```

### 4. Connect Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "buffalo-311-forecaster": {
      "command": "python",
      "args": ["/absolute/path/to/repo/src/mcp/server.py"]
    }
  }
}
```

Restart Claude Desktop. The tools will appear automatically.

## Tools

### `predict(start_date, end_date)`

Forecast monthly 311 request volume for a date range.

**Parameters:**
- `start_date` — start month in `YYYY-MM` format (e.g. `"2025-01"`)
- `end_date` — end month in `YYYY-MM` format (e.g. `"2025-12"`)

**Constraints:**
- Maximum forecast horizon: 60 months
- Dates must be in chronological order

**Example prompt in Claude Desktop:**
> "What is the forecasted 311 request volume for each month in 2025?"

**Example response (truncated):**
```json
{
  "model": "Prophet (additive time series)",
  "forecast_period": { "start": "2025-01", "end": "2025-12", "n_months": 12 },
  "predictions": [
    { "month": "2025-01", "forecast": 6420, "lower_95": 5810, "upper_95": 7030 },
    { "month": "2025-07", "forecast": 7850, "lower_95": 7100, "upper_95": 8600 }
  ]
}
```

### `model_info()`

Returns model metadata, training data range, and test-set performance metrics.

**Example prompt:**
> "Tell me about the forecasting model."

## Architecture

```
src/mcp/server.py
│
├── FastMCP("buffalo-311-forecaster")    # MCP server instance
│
├── get_model()                          # Lazy-load from models/prophet_model.pkl
│
├── @mcp.tool() predict(start, end)      # Forecast tool with input validation
│
└── @mcp.tool() model_info()             # Model metadata tool
```

The model is loaded once on first call and cached in memory for subsequent
requests. The server communicates via stdio (standard MCP transport).

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `mcp` | ≥1.0.0 | MCP Python SDK |
| `prophet` | ≥1.1.5 | Time series forecasting |
| `pandas` | ≥2.0.0 | Data handling |
| `numpy` | ≥1.24.0 | Numerical operations |

## Troubleshooting

**"Model file not found"**
→ Run `python src/models/train_prophet.py` first.

**"mcp not installed"**
→ Run `pip install mcp`.

**"prophet not installed"**
→ Run `pip install prophet`. On macOS, you may need `pip install pystan==3.x` first.

**Claude Desktop doesn't show the tools**
→ Check that the absolute path in `claude_desktop_config.json` is correct, then
restart Claude Desktop.
