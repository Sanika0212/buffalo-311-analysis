"""
train_sarima.py
SARIMA time series forecasting for Buffalo 311 monthly request volume.

Use Case 1: City Planners need seasonal demand forecasting to allocate
resources proactively (e.g., snow plowing crews in winter, pothole crews
in spring).

Citation: Box, G.E.P. & Jenkins, G.M. (1976). Time Series Analysis:
Forecasting and Control. Holden-Day.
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
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Socrata API: monthly aggregation queries (avoids downloading 1.2M rows)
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

def load_monthly_data() -> pd.Series:
    """
    Load monthly 311 request counts.

    Priority:
    1. Local raw CSV files (if data was already downloaded)
    2. Socrata API aggregation query
    """
    raw_dir = BASE_DIR / "data" / "raw"
    csv_files = list(raw_dir.glob("buffalo_311*.csv"))

    if csv_files:
        print(f"Loading from {len(csv_files)} local CSV file(s)...")
        dfs = []
        for f in csv_files:
            df = pd.read_csv(f, low_memory=False)
            # Find the open date column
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
                .rename("volume")
            )
            monthly.index = monthly.index.to_timestamp()
            return monthly.sort_index()

    # Fall back to Socrata API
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
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
            frames.append(df[["ds", "volume"]].dropna())
        except Exception as e:
            print(f"  Warning: {e}")

    if not frames:
        raise RuntimeError(
            "No data available. Run src/data_collection.py first, or check "
            "internet connectivity for Socrata API access."
        )

    combined = pd.concat(frames).drop_duplicates("ds").sort_values("ds")
    combined = combined.set_index("ds")["volume"]
    combined.index = pd.DatetimeIndex(combined.index).to_period("M").to_timestamp()
    return combined.groupby(combined.index).sum().sort_index()


def stationarity_check(series: pd.Series) -> int:
    """ADF test to determine differencing order d."""
    result = adfuller(series.dropna())
    p_value = result[1]
    print(f"  ADF statistic: {result[0]:.4f}, p-value: {p_value:.4f}")
    return 0 if p_value < 0.05 else 1


# ── Training ───────────────────────────────────────────────────────────────────

def train_sarima(series: pd.Series):
    """
    Fit SARIMA(1,1,1)(1,1,1,12) on training data.

    Model choice rationale:
    - AR(1): short-term autocorrelation in monthly counts
    - I(1): remove trend non-stationarity
    - MA(1): correct for residual one-step dependencies
    - Seasonal (P,D,Q,s)=(1,1,1,12): annual seasonal pattern in 311 requests
      (winter spikes for snow, spring for potholes, etc.)
    """
    # Train on 2008–2021, test on 2022–2023 (leave ~2 years for evaluation)
    cutoff = pd.Timestamp("2022-01-01")
    train = series[series.index < cutoff]
    test = series[(series.index >= cutoff) & (series.index < pd.Timestamp("2024-01-01"))]

    print(f"\nTrain: {train.index[0].date()} → {train.index[-1].date()} ({len(train)} months)")
    print(f"Test:  {test.index[0].date()} → {test.index[-1].date()} ({len(test)} months)")

    print("\nStationarity check on training series:")
    d = stationarity_check(train)
    print(f"  Recommended d = {d}")

    print("\nFitting SARIMA(1,1,1)(1,1,1,12)...  [est. 15–30s on 156 months]")
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    t0 = pd.Timestamp.now()
    result = model.fit(disp=False)
    elapsed = (pd.Timestamp.now() - t0).total_seconds()
    print(f"  Fit complete in {elapsed:.1f}s")
    print(result.summary().tables[0])

    return result, train, test


def evaluate(result, train: pd.Series, test: pd.Series):
    """Compute MAE, RMSE, MAPE on test set and print results."""
    # In-sample fit
    fitted = result.fittedvalues

    # Out-of-sample forecast over test period
    forecast_obj = result.get_forecast(steps=len(test))
    forecast = forecast_obj.predicted_mean
    forecast.index = test.index
    conf_int = forecast_obj.conf_int()
    conf_int.index = test.index

    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = np.mean(np.abs((test.values - forecast.values) / test.values)) * 100

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape}
    print("\n── Test Set Metrics ──────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}")

    return forecast, conf_int, fitted, metrics


def forecast_future(result, series: pd.Series, periods: int = 12):
    """Generate future forecast beyond available data."""
    fc_obj = result.get_forecast(steps=periods)
    fc = fc_obj.predicted_mean
    ci = fc_obj.conf_int()
    # Set proper future index
    last = series.index[-1]
    future_idx = pd.date_range(
        start=last + pd.DateOffset(months=1), periods=periods, freq="MS"
    )
    fc.index = future_idx
    ci.index = future_idx
    return fc, ci


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(series, train, test, forecast, conf_int, future_fc, future_ci, metrics):
    """Three-panel figure: decomposition, test forecast, future forecast."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(
        "SARIMA(1,1,1)(1,1,1,12) — Buffalo 311 Monthly Request Volume",
        fontsize=14, fontweight="bold"
    )

    # Panel 1: Full history + test forecast
    ax = axes[0]
    ax.plot(train.index, train.values, color="#2C5F8A", label="Training data", lw=1.5)
    ax.plot(test.index, test.values, color="#E8824A", label="Actual (test)", lw=1.5)
    ax.plot(forecast.index, forecast.values, color="#C0392B", linestyle="--",
            label="SARIMA forecast", lw=1.5)
    ax.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                    alpha=0.2, color="#C0392B", label="95% CI")
    ax.axvline(pd.Timestamp("2022-01-01"), color="gray", linestyle=":", lw=1)
    ax.set_title("Historical Data + Test Forecast")
    ax.set_ylabel("Monthly Requests")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel 2: Test period close-up
    ax = axes[1]
    ax.plot(test.index, test.values, color="#E8824A", marker="o", label="Actual", lw=1.5)
    ax.plot(forecast.index, forecast.values, color="#C0392B", marker="s",
            linestyle="--", label="Forecast", lw=1.5)
    ax.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                    alpha=0.3, color="#C0392B")
    ax.set_title(
        f"Test Period (2022–2023) | MAE={metrics['MAE']:.0f} | "
        f"RMSE={metrics['RMSE']:.0f} | MAPE={metrics['MAPE (%)']:.1f}%"
    )
    ax.set_ylabel("Monthly Requests")
    ax.legend(fontsize=9)

    # Panel 3: 12-month future forecast
    ax = axes[2]
    recent = series[series.index >= pd.Timestamp("2022-01-01")]
    ax.plot(recent.index, recent.values, color="#2C5F8A", label="Recent actual", lw=1.5)
    ax.plot(future_fc.index, future_fc.values, color="#27AE60", linestyle="--",
            label="12-month forecast", lw=1.5)
    ax.fill_between(future_ci.index, future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                    alpha=0.2, color="#27AE60", label="95% CI")
    ax.axvline(series.index[-1], color="gray", linestyle=":", lw=1)
    ax.set_title("12-Month Future Forecast")
    ax.set_ylabel("Monthly Requests")
    ax.legend(fontsize=9)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "sarima_forecast.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("SARIMA — Buffalo 311 Time Series Forecasting")
    print("=" * 60)

    # 1. Load data
    series = load_monthly_data()
    # Remove partial months (first and last) to avoid edge effects
    series = series.iloc[1:-1]
    # Filter to complete years with adequate data
    series = series[series.index >= pd.Timestamp("2009-01-01")]
    print(f"\nLoaded {len(series)} monthly observations "
          f"({series.index[0].date()} → {series.index[-1].date()})")
    print(f"Volume range: {series.min():.0f} – {series.max():.0f} requests/month")

    # 2. Train
    result, train, test = train_sarima(series)

    # 3. Evaluate
    forecast, conf_int, fitted, metrics = evaluate(result, train, test)

    # 4. Future forecast
    future_fc, future_ci = forecast_future(result, series, periods=12)
    print("\n── 12-Month Future Forecast ─────────────────────────")
    for date, val in future_fc.items():
        lo, hi = future_ci.loc[date]
        print(f"  {date.strftime('%Y-%m')}: {val:.0f}  [{lo:.0f}, {hi:.0f}]")

    # 5. Plot
    plot_results(series, train, test, forecast, conf_int, future_fc, future_ci, metrics)

    # 6. Save model
    model_path = MODEL_DIR / "sarima_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"result": result, "series": series, "metrics": metrics}, f)
    print(f"Model saved → {model_path}")

    # 7. Save metrics CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_df["model"] = "SARIMA(1,1,1)(1,1,1,12)"
    metrics_df.to_csv(OUTPUT_DIR / "sarima_metrics.csv", index=False)
    print(f"Metrics saved → {OUTPUT_DIR / 'sarima_metrics.csv'}")

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
