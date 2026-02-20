"""
eda_geographic.py
Geographic and response time analysis for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eda_core import COLORS, save_figure, save_table


def eda_geographic(df):
    """Analyze geographic distribution."""
    print("\n── GEOGRAPHIC ANALYSIS ──")

    if 'Neighborhood' not in df.columns:
        print("  No Neighborhood column.")
        return

    neighborhood_counts = df['Neighborhood'].value_counts()
    print(f"  Total neighborhoods: {df['Neighborhood'].nunique()}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top neighborhoods
    ax = axes[0]
    top_15 = neighborhood_counts.head(15)
    ax.barh(range(len(top_15)), top_15.values, color=COLORS['primary'])
    ax.set_yticks(range(len(top_15)))
    ax.set_yticklabels(top_15.index)
    ax.set_title('Top 15 Neighborhoods')
    ax.invert_yaxis()

    # Council district
    if 'Council District' in df.columns:
        ax = axes[1]
        district = df['Council District'].value_counts().sort_index()
        ax.bar(district.index.astype(str), district.values, color=COLORS['secondary'])
        ax.set_title('Requests by Council District')

    save_figure(fig, 'eda_geographic')
    save_table(neighborhood_counts.reset_index(), 'eda_neighborhood_counts')
    return neighborhood_counts


def eda_response_time(df):
    """Analyze response times."""
    print("\n── RESPONSE TIME ANALYSIS ──")

    if 'response_time_hours' not in df.columns:
        print("  No response_time_hours column.")
        return

    rt = df['response_time_hours'].dropna()
    rt_positive = rt[rt > 0]
    rt_days = rt_positive / 24

    print(f"  Median: {rt_days.median():.1f} days")
    print(f"  Mean: {rt_days.mean():.1f} days")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Distribution
    ax = axes[0]
    cap = rt_days.quantile(0.95)
    ax.hist(rt_days[rt_days <= cap], bins=50, color=COLORS['primary'], alpha=0.7)
    ax.axvline(rt_days.median(), color=COLORS['danger'], linestyle='--', label=f'Median: {rt_days.median():.1f}')
    ax.set_title('Response Time Distribution (≤95th pctl)')
    ax.set_xlabel('Days')
    ax.legend()

    # By year
    if 'year' in df.columns:
        ax = axes[1]
        yearly = df.groupby('year')['response_time_hours'].median() / 24
        ax.bar(yearly.index, yearly.values, color=COLORS['primary'])
        ax.set_title('Median Response Time by Year')
        ax.set_ylabel('Days')

    save_figure(fig, 'eda_response_time')
    return rt.describe()


def eda_zipcode(df):
    """Analyze by zipcode."""
    print("\n── ZIPCODE ANALYSIS ──")

    if 'Zipcode' not in df.columns:
        return

    df_zip = df[df['Zipcode'].notna()].copy()
    df_zip['Zipcode'] = df_zip['Zipcode'].astype(str).str[:5]
    zipcode_counts = df_zip['Zipcode'].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    top_15 = zipcode_counts.head(15)
    ax.bar(top_15.index, top_15.values, color=COLORS['primary'])
    ax.set_title('Top 15 Zipcodes')
    ax.tick_params(axis='x', rotation=45)

    save_figure(fig, 'eda_zipcode')
    return zipcode_counts
