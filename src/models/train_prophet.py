"""
train_prophet.py
Facebook Prophet additive time series forecasting for Buffalo 311 monthly
request volume — comparison baseline against SARIMA.

Use Case 1: City Planners need seasonal demand forecasting to proactively
schedule crews and allocate resources.

Citation: Taylor, S.J. & Letham, B. (2018). Forecasting at Scale.
The American Statistician, 72(1), 37-45.
"""

import sys
import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
np.random.seed(42)

try:
    from prophet import Prophet
except ImportError:
    print("ERROR: prophet not installed. Run: pip install prophet")
    sys.exit(1)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

SOCRATA_HISTORICAL = (
    "https://data.buffalony.gov/resource/whkc-e5vr.json"
    "?$select=date_trunc_ym(open_date)%20as%20month,count(*)%20as%20volume"
    "&$group=month&$limit=5000"
)
SOCRATA_CURRENT = (
    "https://data.buffalony.gov/resource/3tj7-3tdz.json"
    "?$select=date_trunc_ym(createddate)%20as%20month,count(*)%20as%20volume"
    "&$group=month&$limit=5000"
)


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_monthly_data() -> pd.DataFrame:
    """
    Load monthly 311 request counts and return Prophet-format DataFrame
    with columns ['ds', 'y'].

    Priority:
    1. Local raw CSV files
    2. Socrata API aggregation query
    """
    raw_dir = BASE_DIR / "data" / "raw"
    csv_files = list(raw_dir.glob("buffalo_311*.csv"))

    if csv_files:
        print(f"Loading from {len(csv_files)} local CSV file(s)...")
        dfs = []
        for f in csv_files:
            df = pd.read_csv(f, low_memory=False)
            date_col = next(
                (c for c in df.columns
                 if any(k in c.lower() for k in ["open_dt", "open date", "created"])),
                None
            )
            if date_col:
                df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
                dfs.append(df[["_date"]].dropna())
        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            monthly = (
                combined.groupby(combined["_date"].dt.to_period("M"))
                .size()
                .reset_index()
            )
            monthly.columns = ["period", "y"]
            monthly["ds"] = monthly["period"].dt.to_timestamp()
            return monthly[["ds", "y"]].sort_values("ds").reset_index(drop=True)

    print("Fetching monthly aggregations from Buffalo Open Data Portal...")
    frames = []
    for url in [SOCRATA_HISTORICAL, SOCRATA_CURRENT]:
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            if df.empty:
                continue
            df["ds"] = pd.to_datetime(df["month"], errors="coerce")
            df["y"] = pd.to_numeric(df["volume"], errors="coerce")
            frames.append(df[["ds", "y"]].dropna())
        except Exception as e:
            print(f"  Warning: {e}")

    if not frames:
        raise RuntimeError(
            "No data available. Run src/data_collection.py first, or check "
            "internet connectivity for Socrata API access."
        )

    combined = pd.concat(frames).drop_duplicates("ds").sort_values("ds")
    # Aggregate to period then back to timestamp (handles any overlap)
    combined["period"] = pd.DatetimeIndex(combined["ds"]).to_period("M")
    result = combined.groupby("period")["y"].sum().reset_index()
    result["ds"] = result["period"].dt.to_timestamp()
    return result[["ds", "y"]].sort_values("ds").reset_index(drop=True)


# ── Training ───────────────────────────────────────────────────────────────────

def train_prophet(df: pd.DataFrame):
    """
    Fit Prophet with yearly + weekly seasonality and US holidays.

    Model choice rationale:
    - Yearly seasonality captures the annual 311 demand cycle (winter snow
      plowing peaks, spring pothole peaks, summer housing violations, etc.)
    - US holidays handle suppressed call volumes on public holidays
    - Additive mode appropriate since seasonal swings stay roughly constant
      in absolute terms regardless of trend level
    - changepoint_prior_scale=0.05 (slightly flexible trend) to allow the
      trend shift visible around 2014-2015 when volume grew ~10k/year
    """
    # Remove first and last partial months
    df = df.iloc[1:-1].copy()
    df = df[df["ds"] >= pd.Timestamp("2009-01-01")].reset_index(drop=True)

    cutoff = pd.Timestamp("2022-01-01")
    train = df[df["ds"] < cutoff].copy()
    test = df[(df["ds"] >= cutoff) & (df["ds"] < pd.Timestamp("2024-01-01"))].copy()

    print(f"\nTrain: {train['ds'].min().date()} → {train['ds'].max().date()} ({len(train)} months)")
    print(f"Test:  {test['ds'].min().date()} → {test['ds'].max().date()} ({len(test)} months)")

    print("\nFitting Prophet model...  [est. 5–15s on 156 months]")
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,   # Monthly data — no weekly effect
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        seasonality_mode="additive",
        uncertainty_samples=1000,
    )
    # Add US public holidays (reduces demand on holiday weeks)
    model.add_country_holidays(country_name="US")

    t0 = pd.Timestamp.now()
    model.fit(train)
    elapsed = (pd.Timestamp.now() - t0).total_seconds()
    print(f"  Fit complete in {elapsed:.1f}s")
    return model, train, test, df


def evaluate(model, train: pd.DataFrame, test: pd.DataFrame):
    """Evaluate on test set and compute MAE, RMSE, MAPE."""
    future_test = model.make_future_dataframe(
        periods=len(test), freq="MS", include_history=False
    )
    # Align future_test dates to actual test dates
    future_test = test[["ds"]].copy()
    forecast = model.predict(future_test)

    y_true = test["y"].values
    y_pred = forecast["yhat"].values

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape}
    print("\n── Test Set Metrics ──────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}")

    return forecast, metrics


def forecast_future(model, df: pd.DataFrame, periods: int = 12):
    """Generate future forecast beyond available data."""
    last_ds = df["ds"].max()
    train_end = pd.Timestamp(model.history_dates.max())
    # Months from training cutoff to end of df, plus desired horizon
    extra = (last_ds.year - train_end.year) * 12 + (last_ds.month - train_end.month)
    future = model.make_future_dataframe(periods=extra + periods, freq="MS")
    forecast = model.predict(future)
    return forecast[forecast["ds"] > last_ds].reset_index(drop=True)


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(model, df, train, test, test_forecast, future_fc, metrics):
    """Three-panel figure: full forecast, test close-up, components."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(
        "Prophet — Buffalo 311 Monthly Request Volume",
        fontsize=14, fontweight="bold"
    )

    # Full historical + forecast
    ax = axes[0]
    full_future = model.make_future_dataframe(
        periods=len(future_fc), freq="MS"
    )
    full_forecast = model.predict(full_future)

    ax.plot(df["ds"], df["y"], color="#2C5F8A", label="Actual", lw=1.5, alpha=0.8)
    ax.plot(full_forecast["ds"], full_forecast["yhat"],
            color="#C0392B", linestyle="--", label="Prophet fit/forecast", lw=1.5)
    ax.fill_between(full_forecast["ds"],
                    full_forecast["yhat_lower"], full_forecast["yhat_upper"],
                    alpha=0.2, color="#C0392B", label="Uncertainty interval")
    ax.axvline(pd.Timestamp("2022-01-01"), color="gray", linestyle=":", lw=1)
    ax.set_title("Historical Data + Prophet Forecast")
    ax.set_ylabel("Monthly Requests")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Test period close-up
    ax = axes[1]
    ax.plot(test["ds"], test["y"], color="#E8824A", marker="o", label="Actual", lw=1.5)
    ax.plot(test_forecast["ds"], test_forecast["yhat"],
            color="#C0392B", marker="s", linestyle="--", label="Forecast", lw=1.5)
    ax.fill_between(test_forecast["ds"],
                    test_forecast["yhat_lower"], test_forecast["yhat_upper"],
                    alpha=0.3, color="#C0392B")
    ax.set_title(
        f"Test Period (2022–2023) | MAE={metrics['MAE']:.0f} | "
        f"RMSE={metrics['RMSE']:.0f} | MAPE={metrics['MAPE (%)']:.1f}%"
    )
    ax.set_ylabel("Monthly Requests")
    ax.legend(fontsize=9)

    # 12-month future forecast
    ax = axes[2]
    recent = df[df["ds"] >= pd.Timestamp("2022-01-01")]
    ax.plot(recent["ds"], recent["y"], color="#2C5F8A", label="Recent actual", lw=1.5)
    ax.plot(future_fc["ds"], future_fc["yhat"],
            color="#27AE60", linestyle="--", label="12-month forecast", lw=1.5)
    ax.fill_between(future_fc["ds"],
                    future_fc["yhat_lower"], future_fc["yhat_upper"],
                    alpha=0.2, color="#27AE60", label="Uncertainty interval")
    ax.axvline(df["ds"].max(), color="gray", linestyle=":", lw=1)
    ax.set_title("12-Month Future Forecast")
    ax.set_ylabel("Monthly Requests")
    ax.legend(fontsize=9)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "prophet_forecast.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nForecast plot saved → {out_path}")
    plt.close(fig)

    # Prophet components plot
    fig2 = model.plot_components(
        model.predict(model.make_future_dataframe(periods=12, freq="MS"))
    )
    fig2.suptitle("Prophet Components — Trend + Seasonality", fontsize=12)
    comp_path = OUTPUT_DIR / "prophet_components.png"
    fig2.savefig(comp_path, dpi=150, bbox_inches="tight")
    print(f"Components plot saved → {comp_path}")
    plt.close(fig2)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Prophet — Buffalo 311 Time Series Forecasting")
    print("=" * 60)

    # 1. Load data
    df = load_monthly_data()
    print(f"\nLoaded {len(df)} monthly observations "
          f"({df['ds'].min().date()} → {df['ds'].max().date()})")
    print(f"Volume range: {df['y'].min():.0f} – {df['y'].max():.0f} requests/month")

    # 2. Train
    model, train, test, df_clean = train_prophet(df)

    # 3. Evaluate
    test_forecast, metrics = evaluate(model, train, test)

    # 4. Future forecast
    future_fc = forecast_future(model, df_clean, periods=12)
    print("\n── 12-Month Future Forecast ─────────────────────────")
    for _, row in future_fc.iterrows():
        print(f"  {row['ds'].strftime('%Y-%m')}: {row['yhat']:.0f}  "
              f"[{row['yhat_lower']:.0f}, {row['yhat_upper']:.0f}]")

    # 5. Plot
    plot_results(model, df_clean, train, test, test_forecast, future_fc, metrics)

    # 6. Save model (used by MCP server)
    model_path = MODEL_DIR / "prophet_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "df": df_clean, "metrics": metrics}, f)
    print(f"\nModel saved → {model_path}")

    # 7. Save metrics CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_df["model"] = "Prophet"
    metrics_df.to_csv(OUTPUT_DIR / "prophet_metrics.csv", index=False)
    print(f"Metrics saved → {OUTPUT_DIR / 'prophet_metrics.csv'}")

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
