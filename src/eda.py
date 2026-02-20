"""
eda.py
Exploratory Data Analysis for Buffalo 311 service request data.
Implements 10+ significant EDA operations with figures and tables.
Follows John Tukey's principles of EDA.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ── Config ─────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
INPUT_FILE = os.path.join(PROCESSED_DIR, "311_cleaned.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plotting style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 150


def load_data():
    """Load cleaned dataset with proper dtypes."""
    print("Loading cleaned dataset...")
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    # Re-parse datetime columns
    for col in df.columns:
        if any(kw in col.lower() for kw in ["date", "time", "created", "closed"]):
            df[col] = pd.to_datetime(df[col], errors="coerce")

    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def save_fig(fig, name):
    """Save figure to outputs directory."""
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# EDA OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════


def eda_01_dataset_overview(df):
    """
    EDA 1: Dataset shape, dtypes, and summary statistics.
    Establishes baseline understanding of the data.
    """
    print("\n── EDA 1: Dataset Overview ──")
    print(f"Shape: {df.shape}")
    print(f"\nColumn types:\n{df.dtypes.value_counts()}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0].sort_values(ascending=False)}")
    print(f"\nNumeric summary:\n{df.describe()}")

    # Save summary table
    summary = df.describe(include="all").T
    summary.to_csv(os.path.join(OUTPUT_DIR, "eda_01_summary_stats.csv"))
    print(f"  Saved summary statistics table.")


def eda_02_request_volume_over_time(df):
    """
    EDA 2: 311 request volume over time (yearly and monthly trends).
    Reveals long-term trends and seasonal patterns.
    """
    print("\n── EDA 2: Request Volume Over Time ──")

    if "year" not in df.columns:
        print("  Skipping: 'year' column not found.")
        return

    # Yearly trend
    yearly = df.groupby("year").size()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].bar(yearly.index, yearly.values, color="#0891B2", edgecolor="white")
    axes[0].set_title("Annual 311 Request Volume", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Number of Requests")
    axes[0].tick_params(axis="x", rotation=45)

    # Monthly seasonality (aggregated across years)
    if "month" in df.columns:
        monthly = df.groupby("month").size()
        axes[1].plot(monthly.index, monthly.values, marker="o", color="#F59E0B", linewidth=2)
        axes[1].set_title("Monthly Seasonality (All Years)", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Month")
        axes[1].set_ylabel("Total Requests")
        axes[1].set_xticks(range(1, 13))
        axes[1].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

    plt.tight_layout()
    save_fig(fig, "eda_02_volume_over_time")


def eda_03_top_request_types(df):
    """
    EDA 3: Distribution of request types (top 15).
    Identifies which service categories dominate 311 activity.
    """
    print("\n── EDA 3: Top Request Types ──")

    type_col = next((c for c in df.columns if any(kw in c.lower()
                     for kw in ["type", "category", "complaint"])), None)
    if not type_col:
        print("  Skipping: No request type column found.")
        return

    top_types = df[type_col].value_counts().head(15)
    print(f"  Top 15 request types:\n{top_types}")

    fig, ax = plt.subplots(figsize=(12, 8))
    top_types.plot(kind="barh", ax=ax, color="#0891B2", edgecolor="white")
    ax.set_title("Top 15 Service Request Types", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Requests")
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig(fig, "eda_03_top_request_types")


def eda_04_status_distribution(df):
    """
    EDA 4: Distribution of request statuses.
    Shows resolution rates and backlog.
    """
    print("\n── EDA 4: Status Distribution ──")

    status_col = next((c for c in df.columns if "status" in c.lower()), None)
    if not status_col:
        print("  Skipping: No status column found.")
        return

    status_counts = df[status_col].value_counts()
    print(f"  Status breakdown:\n{status_counts}")

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = sns.color_palette("muted", len(status_counts))
    ax.pie(status_counts.values, labels=status_counts.index, autopct="%1.1f%%",
           colors=colors, startangle=140)
    ax.set_title("Request Status Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "eda_04_status_distribution")


def eda_05_response_time_analysis(df):
    """
    EDA 5: Response/resolution time distribution.
    Key metric for service delivery efficiency.
    """
    print("\n── EDA 5: Response Time Analysis ──")

    if "response_time_hours" not in df.columns:
        print("  Skipping: 'response_time_hours' not found.")
        return

    rt = df["response_time_hours"].dropna()
    print(f"  Count: {len(rt):,}")
    print(f"  Mean: {rt.mean():.1f} hours")
    print(f"  Median: {rt.median():.1f} hours")
    print(f"  Std: {rt.std():.1f} hours")
    print(f"  95th percentile: {rt.quantile(0.95):.1f} hours")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Histogram (cap at 95th percentile for visibility)
    cap = rt.quantile(0.95)
    axes[0].hist(rt[rt <= cap], bins=50, color="#0891B2", edgecolor="white", alpha=0.8)
    axes[0].set_title("Response Time Distribution (≤95th pctile)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Hours")
    axes[0].set_ylabel("Frequency")

    # Box plot by day of week
    if "day_of_week" in df.columns:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        plot_df = df[df["response_time_hours"] <= cap].copy()
        sns.boxplot(data=plot_df, x="day_of_week", y="response_time_hours",
                    order=day_order, ax=axes[1], palette="muted")
        axes[1].set_title("Response Time by Day of Week", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Day")
        axes[1].set_ylabel("Hours")
        axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_fig(fig, "eda_05_response_time")


def eda_06_day_of_week_patterns(df):
    """
    EDA 6: Request volume by day of week.
    Reveals workday vs. weekend patterns in citizen reporting.
    """
    print("\n── EDA 6: Day of Week Patterns ──")

    if "day_of_week" not in df.columns:
        print("  Skipping: 'day_of_week' not found.")
        return

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_counts = df["day_of_week"].value_counts().reindex(day_order)
    print(f"  Day of week volume:\n{dow_counts}")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#0891B2"] * 5 + ["#F59E0B"] * 2  # Blue weekday, orange weekend
    ax.bar(dow_counts.index, dow_counts.values, color=colors, edgecolor="white")
    ax.set_title("311 Requests by Day of Week", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Requests")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    save_fig(fig, "eda_06_day_of_week")


def eda_07_hourly_patterns(df):
    """
    EDA 7: Request volume by hour of day.
    Shows when citizens report issues most frequently.
    """
    print("\n── EDA 7: Hourly Patterns ──")

    if "hour" not in df.columns:
        print("  Skipping: 'hour' not found.")
        return

    hourly = df.groupby("hour").size()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(hourly.index, hourly.values, alpha=0.3, color="#0891B2")
    ax.plot(hourly.index, hourly.values, marker="o", color="#0891B2", linewidth=2)
    ax.set_title("311 Requests by Hour of Day", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour (24h)")
    ax.set_ylabel("Total Requests")
    ax.set_xticks(range(0, 24))
    plt.tight_layout()
    save_fig(fig, "eda_07_hourly_patterns")


def eda_08_geographic_distribution(df):
    """
    EDA 8: Geographic distribution of requests (scatter map).
    Shows spatial patterns and potential equity issues.
    """
    print("\n── EDA 8: Geographic Distribution ──")

    lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
    lon_col = next((c for c in df.columns if "lon" in c.lower() or "lng" in c.lower()), None)

    if not (lat_col and lon_col):
        print("  Skipping: No lat/lon columns found.")
        return

    geo_df = df[[lat_col, lon_col]].dropna()
    print(f"  Geocoded records: {len(geo_df):,}")

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(geo_df[lon_col], geo_df[lat_col], s=0.1, alpha=0.1, color="#0891B2")
    ax.set_title("Geographic Distribution of 311 Requests", fontsize=14, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    plt.tight_layout()
    save_fig(fig, "eda_08_geographic_distribution")


def eda_09_correlation_analysis(df):
    """
    EDA 9: Correlation matrix of numeric features.
    Identifies relationships between variables for later modeling.
    """
    print("\n── EDA 9: Correlation Analysis ──")

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        print("  Skipping: Fewer than 2 numeric columns.")
        return

    corr = numeric_df.corr()
    print(f"  Correlation matrix ({corr.shape}):\n{corr.round(2)}")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "eda_09_correlation_matrix")


def eda_10_yearly_type_evolution(df):
    """
    EDA 10: How top request types have changed over time.
    Reveals shifting city priorities and emerging issues.
    """
    print("\n── EDA 10: Request Type Evolution ──")

    type_col = next((c for c in df.columns if any(kw in c.lower()
                     for kw in ["type", "category", "complaint"])), None)
    if not type_col or "year" not in df.columns:
        print("  Skipping: Missing type or year column.")
        return

    top5 = df[type_col].value_counts().head(5).index
    pivot = df[df[type_col].isin(top5)].groupby(["year", type_col]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(14, 7))
    pivot.plot(ax=ax, linewidth=2, marker="o", markersize=4)
    ax.set_title("Top 5 Request Types Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Requests")
    ax.legend(title="Request Type", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    save_fig(fig, "eda_10_type_evolution")


def eda_11_response_time_by_type(df):
    """
    EDA 11: Response time comparison across top request types.
    Shows which issues get resolved fastest/slowest.
    """
    print("\n── EDA 11: Response Time by Request Type ──")

    type_col = next((c for c in df.columns if any(kw in c.lower()
                     for kw in ["type", "category", "complaint"])), None)

    if not type_col or "response_time_hours" not in df.columns:
        print("  Skipping: Missing type or response_time_hours column.")
        return

    top10 = df[type_col].value_counts().head(10).index
    plot_df = df[(df[type_col].isin(top10)) &
                 (df["response_time_hours"] <= df["response_time_hours"].quantile(0.95))]

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.boxplot(data=plot_df, y=type_col, x="response_time_hours",
                order=top10, ax=ax, palette="muted")
    ax.set_title("Response Time by Request Type (Top 10)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hours")
    ax.set_ylabel("")
    plt.tight_layout()
    save_fig(fig, "eda_11_response_time_by_type")


def main():
    print("=" * 60)
    print("BUFFALO 311 — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = load_data()

    eda_01_dataset_overview(df)
    eda_02_request_volume_over_time(df)
    eda_03_top_request_types(df)
    eda_04_status_distribution(df)
    eda_05_response_time_analysis(df)
    eda_06_day_of_week_patterns(df)
    eda_07_hourly_patterns(df)
    eda_08_geographic_distribution(df)
    eda_09_correlation_analysis(df)
    eda_10_yearly_type_evolution(df)
    eda_11_response_time_by_type(df)

    print(f"\n{'=' * 60}")
    print(f"EDA complete! All figures saved to: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
