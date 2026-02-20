"""
eda_categorical.py
Categorical analysis functions for EDA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eda_core import COLORS, save_figure, save_table


def eda_request_types(df):
    """Analyze request types distribution."""
    print("\n── REQUEST TYPES ANALYSIS ──")

    type_col = 'Type' if 'Type' in df.columns else None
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
