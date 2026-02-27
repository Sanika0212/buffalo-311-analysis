"""
eda_geographic.py
Geographic and response time analysis for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eda_core import COLORS, save_figure, save_table, find_column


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


def eda_neighborhood_map(df):
    """Neighborhood map visualization using lat/lon density."""
    print("\n── NEIGHBORHOOD MAP ──")

    lat_col = find_column(df, keywords=['lat'])
    lon_col = find_column(df, keywords=['lon'])

    if not lat_col or not lon_col:
        print("  No lat/lon columns found.")
        return

    df_geo = df[[lat_col, lon_col]].dropna()
    if df_geo.empty:
        print("  No valid geocoded rows.")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    hb = ax.hexbin(
        df_geo[lon_col],
        df_geo[lat_col],
        gridsize=60,
        cmap="viridis",
        mincnt=1
    )
    ax.set_title('Request Density Map (Lat/Lon)')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    fig.colorbar(hb, ax=ax, label='Request Count')

    save_figure(fig, 'eda_neighborhood_map')
    return df_geo.describe()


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


def eda_council_district_analysis(df):
    """Council district deep dive."""
    print("\n── COUNCIL DISTRICT ANALYSIS ──")

    council_col = find_column(df, exact=['Council District'], keywords=['council', 'district'])
    if not council_col:
        print("  No Council District column.")
        return

    counts = df[council_col].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(counts.index.astype(str), counts.values, color=COLORS['secondary'])
    ax.set_title('Requests by Council District')
    ax.set_xlabel('Council District')
    ax.set_ylabel('Requests')

    ax = axes[1]
    if 'response_time_hours' in df.columns:
        rt = df.groupby(council_col)['response_time_hours'].median() / 24
        ax.bar(rt.index.astype(str), rt.values, color=COLORS['primary'])
        ax.set_title('Median Response Time by Council District')
        ax.set_xlabel('Council District')
        ax.set_ylabel('Days')
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, "Response time not available", ha='center', va='center')

    save_figure(fig, 'eda_council_district_analysis')
    save_table(counts.to_frame(name='request_count'), 'eda_council_district_counts')
    if 'response_time_hours' in df.columns:
        save_table(rt.to_frame(name='median_response_days'), 'eda_council_district_response_time')
    return counts


def eda_police_district_by_type(df):
    """Police district vs request type analysis (heatmap)."""
    print("\n── POLICE DISTRICT VS REQUEST TYPE ──")

    police_col = find_column(df, exact=['Police District'], keywords=['police', 'district'])
    type_col = find_column(df, exact=['Type', 'Request Type', 'Service Request Type'], keywords=['type'])

    if not police_col or not type_col:
        print("  Missing police district or type column.")
        return

    top_types = df[type_col].value_counts().head(10).index
    df_tmp = df[df[type_col].isin(top_types)]

    pivot = pd.crosstab(df_tmp[police_col], df_tmp[type_col]).sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, cmap="Blues", ax=ax)
    ax.set_title('Police District vs Request Type (Top 10 Types)')
    ax.set_xlabel('Request Type')
    ax.set_ylabel('Police District')
    ax.tick_params(axis='x', rotation=35)

    save_figure(fig, 'eda_police_district_by_type')
    save_table(pivot, 'eda_police_district_by_type_table')
    return pivot
