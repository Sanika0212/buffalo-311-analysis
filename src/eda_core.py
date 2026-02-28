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
from scipy import stats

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


def run_statistical_tests(df):
    """
    Perform statistical tests on the 311 service request data.

    This function runs:
    1. Chi-square test for independence between Status and Council District
    2. Kruskal-Wallis H-test for response time differences across neighborhoods

    Parameters
    ----------
    df : pandas.DataFrame
        The cleaned 311 dataset with columns including Status, Council District,
        Neighborhood, and response time information.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing test results with columns: Test, Statistic, P_Value, Interpretation

    Notes
    -----
    Results are saved to 'eda_statistical_tests_interpreted.csv' in the outputs directory.
    """
    print("\n" + "="*60)
    print("STATISTICAL TESTS")
    print("="*60)

    results = []
    alpha = 0.05  # Significance level

    # ── 1. Chi-Square Test: Status vs Council District ────────────────────────
    print("\n1. Chi-Square Test: Status vs Council District")
    print("-" * 50)

    status_col = find_column(df, keywords=['status'], exact=['Status', 'status'])
    district_col = find_column(df, keywords=['council', 'district'], exact=['Council District', 'council_district'])

    if status_col and district_col:
        # Create contingency table
        contingency = pd.crosstab(df[status_col], df[district_col])

        # Perform chi-square test
        chi2, p_value_chi2, dof, expected = stats.chi2_contingency(contingency)

        # Interpret results
        if p_value_chi2 < alpha:
            interpretation_chi2 = (
                f"Statistically significant (p < {alpha}). "
                f"Status and Council District are NOT independent. "
                f"The distribution of request statuses varies significantly across council districts."
            )
        else:
            interpretation_chi2 = (
                f"Not statistically significant (p >= {alpha}). "
                f"Status and Council District appear to be independent. "
                f"No significant relationship detected between status and district."
            )

        print(f"  Chi-Square Statistic: {chi2:.4f}")
        print(f"  Degrees of Freedom: {dof}")
        print(f"  P-Value: {p_value_chi2:.4e}")
        print(f"  Interpretation: {interpretation_chi2}")

        results.append({
            'Test': 'Chi-Square (Status vs Council District)',
            'Statistic': round(chi2, 4),
            'P_Value': p_value_chi2,
            'Interpretation': interpretation_chi2
        })
    else:
        print(f"  Skipped: Could not find required columns (Status: {status_col}, Council District: {district_col})")
        results.append({
            'Test': 'Chi-Square (Status vs Council District)',
            'Statistic': None,
            'P_Value': None,
            'Interpretation': 'Skipped: Required columns not found'
        })

    # ── 2. Kruskal-Wallis H-Test: Response Time across Neighborhoods ──────────
    print("\n2. Kruskal-Wallis H-Test: Response Time across Neighborhoods")
    print("-" * 50)

    neighborhood_col = find_column(df, keywords=['neighborhood'], exact=['Neighborhood', 'neighborhood'])
    response_col = find_column(df, keywords=['response', 'time'], exact=['Response_Time_Days', 'response_time_days', 'Response Time Days'])

    # Also check for alternative response time column names
    if not response_col:
        response_col = find_column(df, keywords=['days', 'resolve'], exact=['Days_to_Resolve', 'days_to_resolve'])

    if neighborhood_col and response_col:
        # Filter out missing values and get valid data
        valid_data = df[[neighborhood_col, response_col]].dropna()

        # Filter to neighborhoods with sufficient data (at least 30 observations)
        neighborhood_counts = valid_data[neighborhood_col].value_counts()
        valid_neighborhoods = neighborhood_counts[neighborhood_counts >= 30].index.tolist()
        valid_data = valid_data[valid_data[neighborhood_col].isin(valid_neighborhoods)]

        if len(valid_neighborhoods) >= 2:
            # Group response times by neighborhood
            groups = [group[response_col].values for name, group in valid_data.groupby(neighborhood_col)]

            # Perform Kruskal-Wallis H-test
            h_stat, p_value_kw = stats.kruskal(*groups)

            # Interpret results
            if p_value_kw < alpha:
                interpretation_kw = (
                    f"Statistically significant (p < {alpha}). "
                    f"Response times differ significantly across neighborhoods. "
                    f"At least one neighborhood has a different median response time than others."
                )
            else:
                interpretation_kw = (
                    f"Not statistically significant (p >= {alpha}). "
                    f"No significant difference in response times across neighborhoods detected. "
                    f"Median response times appear similar across neighborhoods."
                )

            print(f"  H-Statistic: {h_stat:.4f}")
            print(f"  Number of Groups: {len(valid_neighborhoods)}")
            print(f"  P-Value: {p_value_kw:.4e}")
            print(f"  Interpretation: {interpretation_kw}")

            results.append({
                'Test': 'Kruskal-Wallis H-Test (Response Time by Neighborhood)',
                'Statistic': round(h_stat, 4),
                'P_Value': p_value_kw,
                'Interpretation': interpretation_kw
            })
        else:
            print(f"  Skipped: Not enough neighborhoods with sufficient data (found {len(valid_neighborhoods)})")
            results.append({
                'Test': 'Kruskal-Wallis H-Test (Response Time by Neighborhood)',
                'Statistic': None,
                'P_Value': None,
                'Interpretation': f'Skipped: Not enough neighborhoods with >= 30 observations (found {len(valid_neighborhoods)})'
            })
    else:
        print(f"  Skipped: Could not find required columns (Neighborhood: {neighborhood_col}, Response Time: {response_col})")
        results.append({
            'Test': 'Kruskal-Wallis H-Test (Response Time by Neighborhood)',
            'Statistic': None,
            'P_Value': None,
            'Interpretation': 'Skipped: Required columns not found'
        })

    # ── Save Results ──────────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    output_path = OUTPUT_DIR / "eda_statistical_tests_interpreted.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\n  Saved: {output_path.name}")

    return results_df


def add_high_level_categories(df):
    """
    Map 311 request types to high-level categories and visualize distribution.

    This function:
    1. Creates a mapping of 311 request types to broader categories
    2. Adds a 'Category_HighLevel' column to the dataframe
    3. Creates a bar chart showing request counts by high-level category
    4. Saves the figure as 'eda_highlevel_categories.png'

    Parameters
    ----------
    df : pandas.DataFrame
        The 311 dataset with a request type column.

    Returns
    -------
    pandas.DataFrame
        The input dataframe with the new 'Category_HighLevel' column added.

    Categories
    ----------
    - Infrastructure: potholes, street lights, sidewalks, traffic signals
    - Sanitation: garbage, recycling, bulk pickup, illegal dumping
    - Housing: housing violations, building permits, code enforcement
    - Public Safety: abandoned vehicles, graffiti, noise complaints
    - Utilities: water, sewer, drainage
    - Other: everything else
    """
    print("\n── HIGH-LEVEL CATEGORY MAPPING ──")

    # Find the request type column
    type_col = find_column(df, exact=['Type', 'Request Type', 'Service Request Type'], keywords=['type'])
    if not type_col:
        print("  No request type column found.")
        return df

    # Define keyword patterns for each high-level category (case-insensitive matching)
    category_keywords = {
        'Infrastructure': [
            'pothole', 'street light', 'streetlight', 'sidewalk', 'traffic signal',
            'traffic light', 'road', 'pavement', 'curb', 'sign', 'crosswalk',
            'intersection', 'street repair', 'street maintenance', 'bridge'
        ],
        'Sanitation': [
            'garbage', 'trash', 'recycling', 'bulk pickup', 'bulk item',
            'illegal dumping', 'litter', 'refuse', 'waste', 'debris',
            'dead animal', 'rodent', 'rat', 'pest'
        ],
        'Housing': [
            'housing', 'building permit', 'code enforcement', 'code violation',
            'property', 'vacant', 'demolition', 'zoning', 'inspection',
            'rental', 'landlord', 'tenant', 'residential'
        ],
        'Public Safety': [
            'abandoned vehicle', 'graffiti', 'noise', 'complaint',
            'safety', 'hazard', 'fire', 'police', 'crime', 'vandalism',
            'illegal parking', 'parking violation'
        ],
        'Utilities': [
            'water', 'sewer', 'drainage', 'drain', 'hydrant', 'flood',
            'pipe', 'meter', 'utility', 'storm', 'catch basin'
        ]
    }

    def categorize_type(request_type):
        """Map a request type to a high-level category."""
        if pd.isna(request_type):
            return 'Other'

        request_lower = str(request_type).lower()

        for category, keywords in category_keywords.items():
            for keyword in keywords:
                if keyword in request_lower:
                    return category

        return 'Other'

    # Apply the mapping
    df['Category_HighLevel'] = df[type_col].apply(categorize_type)

    # Get category counts
    category_counts = df['Category_HighLevel'].value_counts()

    # Print summary
    print(f"  Mapped {len(df):,} requests to {len(category_counts)} high-level categories:")
    for cat, count in category_counts.items():
        pct = count / len(df) * 100
        print(f"    {cat}: {count:,} ({pct:.1f}%)")

    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 6))

    # Define colors for each category
    category_colors = {
        'Infrastructure': '#2563EB',  # Blue
        'Sanitation': '#10B981',      # Green
        'Housing': '#F59E0B',         # Orange
        'Public Safety': '#EF4444',   # Red
        'Utilities': '#8B5CF6',       # Purple
        'Other': '#6B7280'            # Gray
    }

    # Sort categories for consistent display (put 'Other' at the end)
    category_order = ['Infrastructure', 'Sanitation', 'Housing', 'Public Safety', 'Utilities', 'Other']
    sorted_counts = category_counts.reindex([c for c in category_order if c in category_counts.index])

    colors = [category_colors.get(cat, '#6B7280') for cat in sorted_counts.index]

    bars = ax.bar(range(len(sorted_counts)), sorted_counts.values, color=colors)

    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, sorted_counts.values)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sorted_counts.values) * 0.01,
                f'{count:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(sorted_counts)))
    ax.set_xticklabels(sorted_counts.index, rotation=30, ha='right', fontsize=11)
    ax.set_xlabel('High-Level Category', fontsize=12)
    ax.set_ylabel('Number of Requests', fontsize=12)
    ax.set_title('311 Service Requests by High-Level Category', fontsize=14, fontweight='bold')

    # Add percentage annotations
    total = sorted_counts.sum()
    for i, (cat, count) in enumerate(sorted_counts.items()):
        pct = count / total * 100
        ax.annotate(f'({pct:.1f}%)', xy=(i, count / 2),
                    ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    save_figure(fig, 'eda_highlevel_categories')

    # Save category mapping summary
    summary_df = category_counts.reset_index()
    summary_df.columns = ['Category_HighLevel', 'Count']
    summary_df['Percentage'] = (summary_df['Count'] / summary_df['Count'].sum() * 100).round(2)
    save_table(summary_df.set_index('Category_HighLevel'), 'eda_highlevel_categories')

    return df
