"""
eda_temporal.py
Temporal analysis functions for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from eda_core import COLORS, save_figure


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
