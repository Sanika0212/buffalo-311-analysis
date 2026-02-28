"""
eda_temporal.py
Temporal analysis functions for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from eda_core import COLORS, save_figure, save_table


def eda_temporal_trends(df):
    """Analyze yearly, monthly, and daily trends."""
    print("\n── TEMPORAL TRENDS ──")

    if 'year' not in df.columns:
        print("  No 'year' column found.")
        return

    yearly = df.groupby('year').size()
    print(f"  Year range: {int(df['year'].min())} - {int(df['year'].max())}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Yearly trend
    ax = axes[0, 0]
    ax.bar(yearly.index, yearly.values, color=COLORS['primary'], alpha=0.7)
    ax.set_title('Annual 311 Request Volume')
    ax.set_xlabel('Year')
    ax.set_ylabel('Requests')

    # Monthly seasonality
    if 'month' in df.columns:
        ax = axes[0, 1]
        monthly = df.groupby('month').size()
        ax.bar(monthly.index, monthly.values, color=COLORS['secondary'])
        ax.set_title('Monthly Seasonality')
        ax.set_xticks(range(1, 13))

    # Day of week
    if 'day_of_week' in df.columns:
        ax = axes[1, 0]
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow = df['day_of_week'].value_counts().reindex(day_order)
        colors = [COLORS['primary']]*5 + [COLORS['secondary']]*2
        ax.bar(range(7), dow.values, color=colors)
        ax.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        ax.set_title('Requests by Day of Week')

    # Hourly
    if 'hour' in df.columns:
        ax = axes[1, 1]
        hourly = df.groupby('hour').size()
        ax.plot(hourly.index, hourly.values, marker='o', color=COLORS['primary'])
        ax.set_title('Requests by Hour')
        ax.set_xlabel('Hour (24h)')

    save_figure(fig, 'eda_temporal_trends')
    return yearly


def eda_yoy_comparison(df):
    """Year-over-year comparison."""
    print("\n── YEAR-OVER-YEAR COMPARISON ──")

    if 'year' not in df.columns:
        return

    recent_years = sorted(df['year'].dropna().unique())[-5:]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Monthly pattern by year
    if 'month' in df.columns:
        ax = axes[0]
        for year in recent_years:
            monthly = df[df['year'] == year].groupby('month').size()
            ax.plot(monthly.index, monthly.values, marker='o', label=int(year))
        ax.set_title('Monthly Pattern by Year')
        ax.legend()

    # Yearly volume
    ax = axes[1]
    yearly = df.groupby('year').size()
    ax.bar(yearly.index, yearly.values, color=COLORS['primary'])
    ax.set_title('Annual Volume')

    save_figure(fig, 'eda_yoy_comparison')


def eda_seasonal_heatmap(df):
    """Seasonal heatmap (month × year)."""
    print("\n── SEASONAL HEATMAP ──")

    if 'year' not in df.columns or 'month' not in df.columns:
        print("  Missing year/month columns.")
        return

    pivot = (
        df.groupby(['year', 'month'])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax)
    ax.set_title('Seasonal Heatmap: Requests by Month and Year')
    ax.set_xlabel('Month')
    ax.set_ylabel('Year')

    save_figure(fig, 'eda_seasonal_heatmap')
    save_table(pivot, 'eda_seasonal_heatmap_table')
    return pivot


def eda_weekday_weekend(df):
    """Compare weekday vs weekend volume and response times."""
    print("\n── WEEKDAY VS WEEKEND ──")

    if 'day_of_week' not in df.columns:
        print("  Missing day_of_week column.")
        return

    weekend_days = {'Saturday', 'Sunday'}
    df_tmp = df.copy()
    df_tmp['is_weekend'] = df_tmp['day_of_week'].isin(weekend_days)

    volume = df_tmp['is_weekend'].value_counts().rename(index={False: 'Weekday', True: 'Weekend'})
    stats = pd.DataFrame({
        'Request_Count': volume,
    })

    if 'response_time_hours' in df_tmp.columns:
        df_tmp['response_time_days'] = df_tmp['response_time_hours'] / 24
        median_rt = df_tmp.groupby('is_weekend')['response_time_days'].median().rename(index={False: 'Weekday', True: 'Weekend'})
        mean_rt = df_tmp.groupby('is_weekend')['response_time_days'].mean().rename(index={False: 'Weekday', True: 'Weekend'})
        stats['Median_Response_Days'] = median_rt
        stats['Mean_Response_Days'] = mean_rt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.bar(stats.index.astype(str), stats['Request_Count'], color=[COLORS['primary'], COLORS['secondary']])
    ax.set_title('Request Volume: Weekday vs Weekend')
    ax.set_ylabel('Requests')

    ax = axes[1]
    if 'Median_Response_Days' in stats.columns:
        ax.bar(stats.index.astype(str), stats['Median_Response_Days'], color=[COLORS['primary'], COLORS['secondary']])
        ax.set_title('Median Response Time (Days)')
        ax.set_ylabel('Days')
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, "Response time not available", ha='center', va='center')

    save_figure(fig, 'eda_weekday_weekend')
    save_table(stats, 'eda_weekday_weekend_summary')
    return stats


def eda_time_series_decomposition(df):
    """Decompose time series into trend, seasonal, and residual components."""
    print("\n── TIME SERIES DECOMPOSITION ──")

    if 'year' not in df.columns or 'month' not in df.columns:
        print("  Missing year/month columns for time series decomposition.")
        return

    # Aggregate data by month
    df_monthly = (
        df.groupby(['year', 'month'])
        .size()
        .reset_index(name='count')
    )

    # Create a proper datetime index
    df_monthly['date'] = pd.to_datetime(
        df_monthly['year'].astype(int).astype(str) + '-' +
        df_monthly['month'].astype(int).astype(str) + '-01'
    )
    df_monthly = df_monthly.set_index('date').sort_index()
    ts = df_monthly['count']

    # Check if we have enough data points for decomposition
    # seasonal_decompose requires at least 2 full periods (24 months for monthly data)
    if len(ts) < 24:
        print(f"  Insufficient data for decomposition: {len(ts)} months (need at least 24).")
        return

    print(f"  Time range: {ts.index.min().strftime('%Y-%m')} to {ts.index.max().strftime('%Y-%m')}")
    print(f"  Total months: {len(ts)}")

    # Perform seasonal decomposition (additive model)
    try:
        decomposition = seasonal_decompose(ts, model='additive', period=12)
    except Exception as e:
        print(f"  Decomposition failed: {e}")
        return

    # Plot the decomposition
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    # Original series
    ax = axes[0]
    ax.plot(ts.index, ts.values, color=COLORS['primary'], linewidth=1.5)
    ax.set_title('Original Time Series (Monthly 311 Requests)', fontsize=12)
    ax.set_ylabel('Requests')
    ax.grid(True, alpha=0.3)

    # Trend component
    ax = axes[1]
    ax.plot(decomposition.trend.index, decomposition.trend.values,
            color=COLORS['secondary'], linewidth=2)
    ax.set_title('Trend Component', fontsize=12)
    ax.set_ylabel('Trend')
    ax.grid(True, alpha=0.3)

    # Seasonal component
    ax = axes[2]
    ax.plot(decomposition.seasonal.index, decomposition.seasonal.values,
            color=COLORS['primary'], linewidth=1.5)
    ax.set_title('Seasonal Component (12-month cycle)', fontsize=12)
    ax.set_ylabel('Seasonal')
    ax.grid(True, alpha=0.3)

    # Residual component
    ax = axes[3]
    ax.plot(decomposition.resid.index, decomposition.resid.values,
            color='gray', linewidth=1, alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax.set_title('Residual Component', fontsize=12)
    ax.set_ylabel('Residual')
    ax.set_xlabel('Date')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, 'eda_time_series_decomposition')

    # Print summary statistics
    print(f"  Trend range: {decomposition.trend.min():.0f} - {decomposition.trend.max():.0f}")
    print(f"  Seasonal amplitude: {decomposition.seasonal.max() - decomposition.seasonal.min():.0f}")
    print(f"  Residual std: {decomposition.resid.std():.0f}")

    return decomposition
