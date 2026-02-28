"""
eda_temporal.py
Temporal analysis functions for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from eda_core import COLORS, save_figure, save_table, find_column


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


def analyze_response_time_outliers(df):
    """
    Analyze response time anomalies and outliers.

    This function:
    1. Calculates 90th, 95th, 99th percentile response times
    2. Identifies requests exceeding 90th percentile as potential bottlenecks
    3. Breaks down outliers by request type and neighborhood
    4. Creates visualization showing the tail of the distribution
    5. Saves figure as 'eda_response_time_outliers.png'
    6. Saves table as 'eda_response_time_percentiles.csv'

    Parameters
    ----------
    df : pandas.DataFrame
        The cleaned 311 dataset with response time information.

    Returns
    -------
    dict
        Dictionary containing percentiles, outlier counts, and breakdown DataFrames.
    """
    print("\n── RESPONSE TIME ANOMALY DETECTION ──")

    # Find response time column
    response_col = find_column(
        df,
        keywords=['response', 'time', 'hours'],
        exact=['response_time_hours', 'Response_Time_Hours']
    )

    if not response_col:
        # Try alternative column names
        response_col = find_column(
            df,
            keywords=['response', 'time'],
            exact=['response_time_days', 'Response_Time_Days', 'Days_to_Resolve']
        )

    if not response_col:
        print("  No response time column found.")
        return None

    # Get valid response times (positive values only)
    valid_mask = df[response_col].notna() & (df[response_col] > 0)
    response_times = df.loc[valid_mask, response_col].copy()

    if len(response_times) == 0:
        print("  No valid response time data found.")
        return None

    # Determine unit (hours vs days) based on column name
    is_hours = 'hour' in response_col.lower()
    unit = 'hours' if is_hours else 'days'

    print(f"  Analyzing {len(response_times):,} requests with valid response times ({unit})")

    # ── 1. Calculate Percentiles ─────────────────────────────────────────────────
    percentiles = {
        'p50': np.percentile(response_times, 50),
        'p90': np.percentile(response_times, 90),
        'p95': np.percentile(response_times, 95),
        'p99': np.percentile(response_times, 99),
        'max': response_times.max(),
        'mean': response_times.mean(),
    }

    print(f"  Median (P50): {percentiles['p50']:.2f} {unit}")
    print(f"  P90 threshold: {percentiles['p90']:.2f} {unit}")
    print(f"  P95 threshold: {percentiles['p95']:.2f} {unit}")
    print(f"  P99 threshold: {percentiles['p99']:.2f} {unit}")
    print(f"  Maximum: {percentiles['max']:.2f} {unit}")

    # ── 2. Identify Outliers (Above P90) ─────────────────────────────────────────
    p90_threshold = percentiles['p90']
    outlier_mask = valid_mask & (df[response_col] > p90_threshold)
    outliers_df = df[outlier_mask].copy()

    total_outliers = len(outliers_df)
    outlier_pct = (total_outliers / len(response_times)) * 100

    print(f"\n  Potential bottlenecks (> P90): {total_outliers:,} requests ({outlier_pct:.1f}%)")

    # ── 3. Breakdown by Request Type ─────────────────────────────────────────────
    type_col = find_column(df, keywords=['type'], exact=['type', 'Type', 'request_type', 'Request_Type'])

    breakdown_by_type = None
    if type_col and type_col in outliers_df.columns:
        breakdown_by_type = (
            outliers_df.groupby(type_col)
            .agg({
                response_col: ['count', 'median', 'mean', 'max']
            })
            .round(2)
        )
        breakdown_by_type.columns = ['Outlier_Count', 'Median_Response', 'Mean_Response', 'Max_Response']
        breakdown_by_type = breakdown_by_type.sort_values('Outlier_Count', ascending=False)

        print(f"\n  Top 5 request types with outliers:")
        for idx, (req_type, row) in enumerate(breakdown_by_type.head(5).iterrows()):
            print(f"    {idx+1}. {req_type}: {int(row['Outlier_Count'])} outliers (median: {row['Median_Response']:.1f} {unit})")

    # ── 4. Breakdown by Neighborhood ─────────────────────────────────────────────
    neighborhood_col = find_column(
        df,
        keywords=['neighborhood'],
        exact=['Neighborhood', 'neighborhood', 'NEIGHBORHOOD']
    )

    breakdown_by_neighborhood = None
    if neighborhood_col and neighborhood_col in outliers_df.columns:
        breakdown_by_neighborhood = (
            outliers_df.groupby(neighborhood_col)
            .agg({
                response_col: ['count', 'median', 'mean', 'max']
            })
            .round(2)
        )
        breakdown_by_neighborhood.columns = ['Outlier_Count', 'Median_Response', 'Mean_Response', 'Max_Response']
        breakdown_by_neighborhood = breakdown_by_neighborhood.sort_values('Outlier_Count', ascending=False)

        print(f"\n  Top 5 neighborhoods with outliers:")
        for idx, (neighborhood, row) in enumerate(breakdown_by_neighborhood.head(5).iterrows()):
            print(f"    {idx+1}. {neighborhood}: {int(row['Outlier_Count'])} outliers (median: {row['Median_Response']:.1f} {unit})")

    # ── 5. Create Visualization ──────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Distribution tail (histogram of response times above median)
    ax = axes[0, 0]
    tail_data = response_times[response_times > percentiles['p50']]

    # Cap at 99.5 percentile for better visualization
    cap_value = np.percentile(response_times, 99.5)
    tail_data_capped = tail_data[tail_data <= cap_value]

    ax.hist(tail_data_capped, bins=50, color=COLORS['primary'], alpha=0.7, edgecolor='white')
    ax.axvline(percentiles['p90'], color=COLORS['secondary'], linestyle='--', linewidth=2, label=f'P90: {percentiles["p90"]:.1f}')
    ax.axvline(percentiles['p95'], color=COLORS['danger'], linestyle='--', linewidth=2, label=f'P95: {percentiles["p95"]:.1f}')
    ax.axvline(percentiles['p99'], color='purple', linestyle='--', linewidth=2, label=f'P99: {percentiles["p99"]:.1f}')
    ax.set_title(f'Response Time Distribution (Tail: > P50)', fontsize=12)
    ax.set_xlabel(f'Response Time ({unit})')
    ax.set_ylabel('Frequency')
    ax.legend(loc='upper right')

    # Plot 2: Box plot of outliers by top request types
    ax = axes[0, 1]
    if type_col and type_col in outliers_df.columns:
        top_types = breakdown_by_type.head(8).index.tolist()
        plot_data = outliers_df[outliers_df[type_col].isin(top_types)]

        # Cap outliers for visualization
        plot_data = plot_data.copy()
        cap_99 = np.percentile(plot_data[response_col], 99)
        plot_data.loc[:, response_col] = plot_data[response_col].clip(upper=cap_99)

        if len(plot_data) > 0:
            sns.boxplot(
                data=plot_data,
                y=type_col,
                x=response_col,
                order=top_types,
                palette=COLORS['palette'],
                ax=ax
            )
            ax.set_title('Response Time Outliers by Request Type (Top 8)', fontsize=12)
            ax.set_xlabel(f'Response Time ({unit})')
            ax.set_ylabel('')
    else:
        ax.text(0.5, 0.5, 'Request type data not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Response Time Outliers by Request Type')

    # Plot 3: Top neighborhoods by outlier count
    ax = axes[1, 0]
    if breakdown_by_neighborhood is not None:
        top_neighborhoods = breakdown_by_neighborhood.head(10)
        colors = [COLORS['danger'] if i < 3 else COLORS['secondary'] if i < 6 else COLORS['primary']
                  for i in range(len(top_neighborhoods))]
        ax.barh(range(len(top_neighborhoods)), top_neighborhoods['Outlier_Count'], color=colors)
        ax.set_yticks(range(len(top_neighborhoods)))
        ax.set_yticklabels(top_neighborhoods.index)
        ax.invert_yaxis()
        ax.set_title('Top 10 Neighborhoods by Outlier Count', fontsize=12)
        ax.set_xlabel('Number of Outliers (> P90)')
    else:
        ax.text(0.5, 0.5, 'Neighborhood data not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Neighborhoods by Outlier Count')

    # Plot 4: Percentile summary bar chart
    ax = axes[1, 1]
    percentile_labels = ['P50\n(Median)', 'P90', 'P95', 'P99', 'Max']
    percentile_values = [percentiles['p50'], percentiles['p90'], percentiles['p95'], percentiles['p99'], percentiles['max']]

    # Cap max for visualization if it's extreme
    display_values = percentile_values.copy()
    if percentiles['max'] > percentiles['p99'] * 3:
        display_values[-1] = percentiles['p99'] * 1.5
        percentile_labels[-1] = f'Max\n(capped)'

    bars = ax.bar(percentile_labels, display_values,
                  color=[COLORS['success'], COLORS['secondary'], COLORS['danger'], 'purple', COLORS['neutral']])
    ax.set_title('Response Time Percentile Thresholds', fontsize=12)
    ax.set_ylabel(f'Response Time ({unit})')

    # Add value labels on bars
    for bar, val in zip(bars, percentile_values):
        height = bar.get_height()
        ax.annotate(f'{val:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.suptitle('Response Time Anomaly Detection', fontsize=14, fontweight='bold', y=1.02)
    save_figure(fig, 'eda_response_time_outliers')

    # ── 6. Save Percentiles Table ────────────────────────────────────────────────
    percentiles_df = pd.DataFrame({
        'Percentile': ['P50 (Median)', 'P90', 'P95', 'P99', 'Maximum', 'Mean'],
        f'Response_Time_{unit.capitalize()}': [
            percentiles['p50'], percentiles['p90'], percentiles['p95'],
            percentiles['p99'], percentiles['max'], percentiles['mean']
        ],
        'Description': [
            'Median response time',
            'Threshold for potential bottlenecks (top 10%)',
            'Severe delays (top 5%)',
            'Extreme outliers (top 1%)',
            'Longest response time',
            'Average response time'
        ]
    })
    percentiles_df[f'Response_Time_{unit.capitalize()}'] = percentiles_df[f'Response_Time_{unit.capitalize()}'].round(2)

    # Add breakdown summaries if available
    if breakdown_by_type is not None:
        save_table(breakdown_by_type, 'eda_response_time_outliers_by_type')

    if breakdown_by_neighborhood is not None:
        save_table(breakdown_by_neighborhood, 'eda_response_time_outliers_by_neighborhood')

    save_table(percentiles_df.set_index('Percentile'), 'eda_response_time_percentiles')

    return {
        'percentiles': percentiles,
        'total_outliers': total_outliers,
        'outlier_percentage': outlier_pct,
        'breakdown_by_type': breakdown_by_type,
        'breakdown_by_neighborhood': breakdown_by_neighborhood
    }


def analyze_workload_variance(df):
    """
    Analyze workload variance by request type to help city planners
    allocate resources for unpredictable demand.

    This function:
    1. Calculates monthly variance for each request type
    2. Identifies top 10 request types with highest volume variance
    3. Creates visualization showing variance comparison
    4. Saves outputs for planning purposes

    Parameters
    ----------
    df : pandas.DataFrame
        The cleaned 311 dataset with columns including year, month, and request type.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing variance statistics for top request types.
    """
    print("\n── WORKLOAD VARIANCE ANALYSIS ──")

    # Check required columns
    if 'year' not in df.columns or 'month' not in df.columns:
        print("  Missing year/month columns for variance analysis.")
        return None

    # Find request type column
    type_col = find_column(df, keywords=['type'], exact=['Type', 'type', 'Request Type', 'request_type', 'Subject', 'subject'])

    if type_col is None:
        print("  Missing request type column.")
        return None

    print(f"  Using request type column: {type_col}")

    # Create year-month period for grouping
    df_work = df.copy()
    df_work['year_month'] = df_work['year'].astype(int).astype(str) + '-' + df_work['month'].astype(int).astype(str).str.zfill(2)

    # Calculate monthly counts for each request type
    monthly_counts = (
        df_work.groupby([type_col, 'year_month'])
        .size()
        .unstack(fill_value=0)
    )

    # Calculate variance statistics for each request type
    variance_stats = pd.DataFrame({
        'mean_monthly_volume': monthly_counts.mean(axis=1),
        'variance': monthly_counts.var(axis=1),
        'std_dev': monthly_counts.std(axis=1),
        'min_monthly': monthly_counts.min(axis=1),
        'max_monthly': monthly_counts.max(axis=1),
        'total_volume': monthly_counts.sum(axis=1),
        'num_months': (monthly_counts > 0).sum(axis=1)
    })

    # Calculate coefficient of variation (CV) - normalized measure of dispersion
    variance_stats['cv'] = variance_stats['std_dev'] / variance_stats['mean_monthly_volume']
    variance_stats['cv'] = variance_stats['cv'].replace([np.inf, -np.inf], np.nan)

    # Calculate range (max - min)
    variance_stats['range'] = variance_stats['max_monthly'] - variance_stats['min_monthly']

    # Filter to request types with meaningful data (at least 6 months of data)
    variance_stats = variance_stats[variance_stats['num_months'] >= 6].copy()

    # Sort by variance (highest first) and get top 10
    top_10_variance = variance_stats.nlargest(10, 'variance').copy()
    top_10_variance = top_10_variance.round(2)

    print(f"  Analyzed {len(variance_stats)} request types with 6+ months of data")
    print(f"  Top 10 most variable request types identified")

    # Print summary of top 5
    print("\n  Top 5 Most Variable Request Types:")
    for i, (req_type, row) in enumerate(top_10_variance.head().iterrows(), 1):
        print(f"    {i}. {req_type[:40]}")
        print(f"       Variance: {row['variance']:,.0f} | CV: {row['cv']:.2f} | Range: {row['range']:,.0f}")

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Variance comparison bar chart
    ax = axes[0, 0]
    y_pos = np.arange(len(top_10_variance))
    labels = [name[:30] + '...' if len(name) > 30 else name for name in top_10_variance.index]
    bars = ax.barh(y_pos, top_10_variance['variance'], color=COLORS['primary'], alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Monthly Volume Variance')
    ax.set_title('Top 10 Request Types by Monthly Volume Variance', fontweight='bold')
    ax.invert_yaxis()

    # Add variance values on bars
    for i, (bar, val) in enumerate(zip(bars, top_10_variance['variance'])):
        ax.text(val + max(top_10_variance['variance']) * 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:,.0f}', va='center', fontsize=8)

    # Plot 2: Coefficient of Variation comparison
    ax = axes[0, 1]
    colors_cv = [COLORS['danger'] if cv > 1 else COLORS['secondary'] if cv > 0.5 else COLORS['success']
                 for cv in top_10_variance['cv']]
    bars = ax.barh(y_pos, top_10_variance['cv'], color=colors_cv, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Coefficient of Variation (CV)')
    ax.set_title('Demand Unpredictability (CV > 1 = High Variance)', fontweight='bold')
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=1.5, label='High variance threshold')
    ax.axvline(x=0.5, color='orange', linestyle='--', linewidth=1.5, label='Moderate variance threshold')
    ax.legend(loc='lower right', fontsize=8)
    ax.invert_yaxis()

    # Plot 3: Monthly range (min-max) visualization
    ax = axes[1, 0]
    for i, (req_type, row) in enumerate(top_10_variance.iterrows()):
        ax.plot([row['min_monthly'], row['max_monthly']], [i, i],
                color=COLORS['primary'], linewidth=3, alpha=0.7)
        ax.scatter([row['min_monthly']], [i], color=COLORS['success'], s=80, zorder=5, label='Min' if i == 0 else '')
        ax.scatter([row['max_monthly']], [i], color=COLORS['danger'], s=80, zorder=5, label='Max' if i == 0 else '')
        ax.scatter([row['mean_monthly_volume']], [i], color=COLORS['secondary'], s=100, marker='D', zorder=6, label='Mean' if i == 0 else '')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Monthly Request Volume')
    ax.set_title('Monthly Volume Range by Request Type', fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)

    # Plot 4: Variance vs Mean scatter (to identify truly unpredictable demand)
    ax = axes[1, 1]
    # Use all variance_stats for context, highlight top 10
    ax.scatter(variance_stats['mean_monthly_volume'], variance_stats['variance'],
               alpha=0.3, color=COLORS['neutral'], s=30, label='Other types')
    ax.scatter(top_10_variance['mean_monthly_volume'], top_10_variance['variance'],
               alpha=0.9, color=COLORS['danger'], s=100, edgecolor='black', linewidth=1, label='Top 10 variable')

    # Add labels for top 5
    for i, (req_type, row) in enumerate(top_10_variance.head().iterrows()):
        label = req_type[:20] + '...' if len(req_type) > 20 else req_type
        ax.annotate(label, (row['mean_monthly_volume'], row['variance']),
                    xytext=(5, 5), textcoords='offset points', fontsize=7,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax.set_xlabel('Mean Monthly Volume')
    ax.set_ylabel('Monthly Volume Variance')
    ax.set_title('Variance vs. Mean Volume\n(High variance at low mean = highly unpredictable)', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8)

    # Add grid
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    plt.suptitle('Workload Variance Analysis for Resource Planning', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'eda_workload_variance')

    # Prepare output table with planning recommendations
    output_table = top_10_variance.copy()
    output_table['planning_recommendation'] = output_table['cv'].apply(
        lambda cv: 'High: Requires flexible staffing' if cv > 1
        else 'Moderate: Plan for seasonal variation' if cv > 0.5
        else 'Stable: Standard resource allocation'
    )
    output_table = output_table.reset_index().rename(columns={'index': 'request_type'})
    # Handle case where the column name might already be 'request_type'
    if output_table.columns[0] != 'request_type':
        output_table = output_table.rename(columns={output_table.columns[0]: 'request_type'})

    save_table(output_table, 'eda_workload_variance_table')

    print("\n  Planning Insights:")
    high_var = (output_table['cv'] > 1).sum()
    mod_var = ((output_table['cv'] > 0.5) & (output_table['cv'] <= 1)).sum()
    print(f"    - {high_var} request types require flexible staffing (CV > 1)")
    print(f"    - {mod_var} request types need seasonal planning (0.5 < CV <= 1)")

    return output_table
