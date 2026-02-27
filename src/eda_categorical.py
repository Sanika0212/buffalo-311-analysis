"""
eda_categorical.py
Categorical analysis functions for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eda_core import COLORS, save_figure, save_table, find_column


def eda_request_types(df):
    """Analyze request types distribution."""
    print("\n── REQUEST TYPES ANALYSIS ──")

    type_col = find_column(df, exact=['Type', 'Request Type', 'Service Request Type'], keywords=['type'])
    if not type_col:
        print("  No type column found.")
        return

    type_counts = df[type_col].value_counts()
    top_10 = type_counts.head(10)

    print(f"  Total types: {df[type_col].nunique()}")
    print(f"  Top 10 cover {top_10.sum()/len(df)*100:.1f}% of requests")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top 15 types
    ax = axes[0]
    top_15 = type_counts.head(15)
    ax.barh(range(len(top_15)), top_15.values, color=COLORS['primary'])
    ax.set_yticks(range(len(top_15)))
    ax.set_yticklabels([t[:35]+'...' if len(str(t))>35 else t for t in top_15.index], fontsize=9)
    ax.set_title('Top 15 Request Types')
    ax.invert_yaxis()

    # Type evolution
    if 'year' in df.columns:
        ax = axes[1]
        top_5 = type_counts.head(5).index
        pivot = df[df[type_col].isin(top_5)].groupby(['year', type_col]).size().unstack(fill_value=0)
        pivot.plot(ax=ax, marker='o')
        ax.set_title('Top 5 Types Over Time')
        ax.legend(fontsize=8)

    save_figure(fig, 'eda_request_types')
    save_table(type_counts.reset_index(), 'eda_type_counts')
    return type_counts


def eda_response_time_by_type(df):
    """Response time by request type (boxplot)."""
    print("\n── RESPONSE TIME BY TYPE ──")

    type_col = find_column(df, exact=['Type', 'Request Type', 'Service Request Type'], keywords=['type'])
    if not type_col or 'response_time_hours' not in df.columns:
        print("  Missing type or response time columns.")
        return

    df_tmp = df[[type_col, 'response_time_hours']].dropna().copy()
    df_tmp['response_time_days'] = df_tmp['response_time_hours'] / 24

    # Focus on top 10 request types by volume
    top_10 = df_tmp[type_col].value_counts().head(10).index
    df_top = df_tmp[df_tmp[type_col].isin(top_10)].copy()

    # Cap extreme outliers for readability
    cap = df_top['response_time_days'].quantile(0.95)
    df_top = df_top[df_top['response_time_days'] <= cap]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=df_top,
        x=type_col,
        y='response_time_days',
        ax=ax,
        color=COLORS['primary']
    )
    ax.set_title('Response Time by Request Type (Top 10)')
    ax.set_xlabel('Request Type')
    ax.set_ylabel('Response Time (Days)')
    ax.tick_params(axis='x', rotation=35)

    save_figure(fig, 'eda_response_time_by_type')

    summary = (
        df_tmp.groupby(type_col)['response_time_days']
        .median()
        .sort_values()
        .to_frame(name='median_response_days')
    )
    save_table(summary, 'eda_response_time_by_type_table')
    return summary


def eda_top_growing_types(df):
    """Top 10 growing request types (recent window)."""
    print("\n── TOP GROWING REQUEST TYPES ──")

    type_col = find_column(df, exact=['Type', 'Request Type', 'Service Request Type'], keywords=['type'])
    if not type_col or 'year' not in df.columns:
        print("  Missing type or year column.")
        return

    recent_years = sorted(df['year'].dropna().unique())
    if len(recent_years) < 2:
        print("  Not enough years for growth analysis.")
        return

    window_years = recent_years[-5:] if len(recent_years) >= 5 else recent_years
    start_year, end_year = window_years[0], window_years[-1]

    counts = (
        df[df['year'].isin(window_years)]
        .groupby(['year', type_col])
        .size()
        .unstack(fill_value=0)
    )

    base = counts.loc[start_year]
    latest = counts.loc[end_year]

    # Only consider types with meaningful baseline volume
    valid = base[base >= 50].index
    growth = ((latest - base) / base * 100).loc[valid].sort_values(ascending=False)

    top_10 = growth.head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_10.index, top_10.values, color=COLORS['success'])
    ax.set_title(f'Top 10 Growing Request Types ({int(start_year)} → {int(end_year)})')
    ax.set_xlabel('Percent Growth')
    ax.invert_yaxis()

    save_figure(fig, 'eda_top_growing_types')
    save_table(growth.to_frame(name='percent_growth'), 'eda_top_growing_types_table')
    return top_10


def eda_status_analysis(df):
    """Analyze request status distribution."""
    print("\n── STATUS ANALYSIS ──")

    if 'Status' not in df.columns:
        return

    status_counts = df['Status'].value_counts()
    resolution_rate = status_counts.get('Closed', 0) / len(df) * 100

    print(f"  Resolution rate: {resolution_rate:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    ax = axes[0]
    colors = [COLORS['success'] if s == 'Closed' else COLORS['secondary'] for s in status_counts.index]
    ax.pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%', colors=colors)
    ax.set_title('Status Distribution')

    # By year
    if 'year' in df.columns:
        ax = axes[1]
        yearly_res = df.groupby('year').apply(lambda x: (x['Status'] == 'Closed').mean() * 100)
        ax.bar(yearly_res.index, yearly_res.values, color=COLORS['primary'])
        ax.axhline(resolution_rate, color=COLORS['danger'], linestyle='--')
        ax.set_title('Resolution Rate by Year')
        ax.set_ylabel('%')

    save_figure(fig, 'eda_status_analysis')
    return status_counts


def eda_department_analysis(df):
    """Analyze by department/subject."""
    print("\n── DEPARTMENT ANALYSIS ──")

    if 'Subject' not in df.columns:
        return

    subject_counts = df['Subject'].value_counts()

    fig, ax = plt.subplots(figsize=(10, 6))
    top_10 = subject_counts.head(10)
    ax.barh(range(len(top_10)), top_10.values, color=COLORS['primary'])
    ax.set_yticks(range(len(top_10)))
    ax.set_yticklabels(top_10.index)
    ax.set_title('Request Volume by Department')
    ax.invert_yaxis()

    save_figure(fig, 'eda_department_analysis')
    return subject_counts
