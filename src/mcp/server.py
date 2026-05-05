"""
server.py — Buffalo 311 Forecasting MCP Server

Deploys the fitted Prophet model as an MCP (Model Context Protocol) server.
Exposes a `predict` tool that accepts a date range and returns forecasted
monthly 311 request volumes.

Usage:
    python src/mcp/server.py

Test with Claude Desktop by adding to claude_desktop_config.json:
    {
      "mcpServers": {
        "buffalo-311-forecaster": {
          "command": "python",
          "args": ["/path/to/repo/src/mcp/server.py"]
        }
      }
    }
"""

import json
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print("ERROR: mcp not installed. Run: pip install mcp", file=sys.stderr)
    sys.exit(1)

try:
    from prophet import Prophet
except ImportError:
    print("ERROR: prophet not installed. Run: pip install prophet", file=sys.stderr)
    sys.exit(1)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "prophet_model.pkl"

# ── MCP Server ─────────────────────────────────────────────────────────────────
mcp = FastMCP("buffalo-311-forecaster")

# ── Model Loading (lazy, once per process) ────────────────────────────────────
_model_cache: dict[str, Any] = {}


def get_model() -> dict[str, Any]:
    """Load model from disk (cached after first call)."""
    if not _model_cache:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Please run: python src/models/train_prophet.py"
            )
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        _model_cache["model"] = data["model"]
        _model_cache["df"] = data["df"]
        _model_cache["metrics"] = data["metrics"]
        _model_cache["loaded_at"] = datetime.now().isoformat()
    return _model_cache


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool(structured_output=False)
def predict(start_date: str, end_date: str) -> str:
    """
    Forecast monthly Buffalo 311 request volume for a given date range.

    Args:
        start_date: Start of forecast period (YYYY-MM format, e.g. '2025-01')
        end_date:   End of forecast period (YYYY-MM format, e.g. '2025-12')

    Returns:
        JSON string with monthly forecasts including point estimates and
        95% uncertainty intervals.
    """
    # Input validation
    if not start_date or not end_date:
        return json.dumps({"error": "Both start_date and end_date are required."})

    try:
        start_dt = pd.Timestamp(start_date + "-01")
        end_dt = pd.Timestamp(end_date + "-01")
    except Exception:
        return json.dumps({
            "error": "Invalid date format. Use YYYY-MM (e.g. '2025-01')."
        })

    if start_dt > end_dt:
        return json.dumps({"error": "start_date must be before end_date."})

    max_horizon_months = 60
    n_months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month) + 1
    if n_months > max_horizon_months:
        return json.dumps({
            "error": f"Forecast range cannot exceed {max_horizon_months} months. "
                     f"Requested {n_months} months."
        })

    if n_months < 1:
        return json.dumps({"error": "Forecast range must be at least 1 month."})

    # Load model
    try:
        cache = get_model()
        model: Prophet = cache["model"]
        df: pd.DataFrame = cache["df"]
        metrics: dict = cache["metrics"]
        loaded_at: str = cache["loaded_at"]
    except FileNotFoundError as e:
        return json.dumps({"error": str(e)})

    # Build future dataframe covering the requested range
    future_dates = pd.date_range(start=start_dt, end=end_dt, freq="MS")
    future_df = pd.DataFrame({"ds": future_dates})

    # Generate forecast
    forecast = model.predict(future_df)

    # Build response
    predictions = []
    for _, row in forecast.iterrows():
        predictions.append({
            "month": row["ds"].strftime("%Y-%m"),
            "forecast": max(0, round(row["yhat"])),
            "lower_95": max(0, round(row["yhat_lower"])),
            "upper_95": max(0, round(row["yhat_upper"])),
        })

    # Historical context: average for same months across training data
    df["month_num"] = df["ds"].dt.month
    monthly_avg = df.groupby("month_num")["y"].mean().to_dict()
    seasonal_context = {
        row["month"]: round(monthly_avg.get(pd.Timestamp(row["month"] + "-01").month, 0))
        for row in predictions
    }

    response = {
        "model": "Prophet (additive time series)",
        "model_loaded_at": loaded_at,
        "training_metrics": {
            "MAE": round(metrics.get("MAE", 0)),
            "RMSE": round(metrics.get("RMSE", 0)),
            "MAPE_pct": round(metrics.get("MAPE (%)", 0), 1),
        },
        "forecast_period": {
            "start": start_date,
            "end": end_date,
            "n_months": n_months,
        },
        "predictions": predictions,
        "seasonal_baseline": seasonal_context,
        "note": (
            "Forecasts represent monthly 311 request volume. "
            "Use for resource planning — higher volumes suggest increased "
            "staffing needs for sanitation, housing inspection, and road crews."
        ),
    }

    return json.dumps(response, indent=2)


@mcp.tool(structured_output=False)
def model_info() -> str:
    """
    Return information about the deployed forecasting model.

    Returns:
        JSON string with model details, training data range, and performance metrics.
    """
    try:
        cache = get_model()
        df: pd.DataFrame = cache["df"]
        metrics: dict = cache["metrics"]
    except FileNotFoundError as e:
        return json.dumps({"error": str(e)})

    info = {
        "model_name": "Prophet",
        "model_type": "Additive time series with yearly seasonality + US holidays",
        "citation": (
            "Taylor, S.J. & Letham, B. (2018). Forecasting at Scale. "
            "The American Statistician, 72(1), 37-45."
        ),
        "use_case": "Use Case 1: City Planners — seasonal demand forecasting",
        "training_data": {
            "source": "Buffalo 311 Service Requests (Open Data Portal)",
            "start": df["ds"].min().strftime("%Y-%m"),
            "end": df["ds"].max().strftime("%Y-%m"),
            "n_months": len(df),
        },
        "test_metrics": {
            "MAE": round(metrics.get("MAE", 0)),
            "RMSE": round(metrics.get("RMSE", 0)),
            "MAPE_pct": round(metrics.get("MAPE (%)", 0), 1),
            "test_period": "2022-01 to 2023-12",
        },
        "hyperparameters": {
            "yearly_seasonality": True,
            "weekly_seasonality": False,
            "seasonality_mode": "additive",
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10.0,
            "holidays": "US national holidays",
        },
        "max_forecast_horizon_months": 60,
    }

    return json.dumps(info, indent=2)


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Buffalo 311 Forecasting MCP Server...", file=sys.stderr)
    print(f"Model path: {MODEL_PATH}", file=sys.stderr)
    if not MODEL_PATH.exists():
        print(
            "WARNING: Model file not found. Run train_prophet.py first.",
            file=sys.stderr
        )
    mcp.run()
