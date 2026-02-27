"""
eda_core.py
Core utilities and configuration for EDA.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_FILE = PROCESSED_DIR / "311_cleaned.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'figure.dpi': 150,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'figure.facecolor': 'white',
    'savefig.bbox': 'tight',
})

# Color palette
COLORS = {
    'primary': '#2563EB',
    'secondary': '#F59E0B',
    'success': '#10B981',
    'danger': '#EF4444',
    'neutral': '#6B7280',
    'palette': ['#2563EB', '#F59E0B', '#10B981', '#EF4444', '#8B5CF6', '#EC4899']
}


def load_data():
    """Load cleaned dataset."""
    print("Loading data from:", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    # Parse datetime columns
    date_cols = [c for c in df.columns if 'date' in c.lower()]
    for col in date_cols:
        if df[col].dtype == 'object':
            df[col] = pd.to_datetime(df[col], errors='coerce')

    print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def save_figure(fig, name):
    """Save figure to outputs directory."""
    path = OUTPUT_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    print(f"  Saved: {path.name}")


def save_table(df, name):
    """Save DataFrame as CSV."""
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=True)
    print(f"  Saved: {path.name}")


def find_column(df, keywords=None, exact=None):
    """
    Find a column by exact name match or by keyword containment.
    keywords: list of lowercase fragments that must all appear in the column name.
    exact: list of exact column names to check first.
    """
    if exact:
        for col in exact:
            if col in df.columns:
                return col

    if not keywords:
        return None

    for col in df.columns:
        col_lc = col.lower().replace("_", " ")
        if all(k in col_lc for k in keywords):
            return col

    return None
