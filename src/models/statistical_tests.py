"""
statistical_tests.py
EAS 587 — Phase 2 | Buffalo 311 Analysis
Author: Rohan Marar (@Rohan5manza)
Algorithms: Kruskal-Wallis H-test + Chi-Square Test of Independence
Use Case 2: Quantifying service equity gaps across neighborhoods/council districts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal, chi2_contingency
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_data(filepath='../data/processed/311_cleaned.csv'):
    """Load processed Buffalo 311 dataset."""
    df = pd.read_csv(filepath, parse_dates=['Open Date', 'Closed Date'])
    print(f"Loaded {len(df):,} records.")
    return df


def preprocess(df):
    """Use pre-computed response_time_hours; drop nulls needed for tests."""
    df = df.copy()

    # response_time_hours already computed by data_cleaning.py
    df = df[df['response_time_hours'] > 0]
    upper = df['response_time_hours'].quantile(0.99)
    df = df[df['response_time_hours'] <= upper]

    required = ['response_time_hours', 'Neighborhood', 'Council District', 'Type']
    df = df.dropna(subset=required)

    # Convert categoricals to string for groupby compatibility
    for col in ['Neighborhood', 'Council District', 'Type', 'Status']:
        if col in df.columns:
            df[col] = df[col].astype(str)

    print(f"After preprocessing: {len(df):,} records retained.")
    return df


# ─────────────────────────────────────────────
# 2. KRUSKAL-WALLIS H-TEST
# ─────────────────────────────────────────────

def run_kruskal_wallis(df, group_col='Neighborhood', value_col='response_time_hours',
                       min_group_size=30, top_n=15):
    """
    Kruskal-Wallis H-test: are response time distributions significantly
    different across neighborhoods or council districts?
    Non-parametric equivalent of one-way ANOVA. Does not assume normality.
    Supports Use Case 2: quantifying service equity gaps.
    """
    print(f"\n{'='*60}")
    print(f"KRUSKAL-WALLIS H-TEST")
    print(f"Group: {group_col} | Value: {value_col}")
    print(f"{'='*60}")

    counts = df[group_col].value_counts()
    valid_groups = counts[counts >= min_group_size].index
    df_filtered = df[df[group_col].isin(valid_groups)]

    if len(valid_groups) > top_n:
        top_groups = (df_filtered.groupby(group_col)[value_col]
                      .median().nlargest(top_n).index)
        df_filtered = df_filtered[df_filtered[group_col].isin(top_groups)]

    groups = [grp[value_col].values for _, grp in df_filtered.groupby(group_col)]

    h_stat, p_value = kruskal(*groups)

    n = len(df_filtered)
    k = len(groups)
    eta_squared = (h_stat - k + 1) / (n - k)

    print(f"Groups tested      : {k}")
    print(f"Total records      : {n:,}")
    print(f"H-statistic        : {h_stat:.4f}")
    print(f"p-value            : {p_value:.2e}")
    print(f"Eta-squared (eta2) : {eta_squared:.4f}")
    print(f"Result             : {'SIGNIFICANT (p < 0.05)' if p_value < 0.05 else 'NOT SIGNIFICANT'}")

    return {
        'h_stat': h_stat, 'p_value': p_value,
        'eta_squared': eta_squared, 'k_groups': k, 'n': n,
        'df_filtered': df_filtered, 'group_col': group_col, 'value_col': value_col
    }


def plot_kruskal_wallis(results, output_path='../outputs/kruskal_wallis_boxplot.png'):
    """Box plot of response time distributions across groups."""
    df = results['df_filtered']
    group_col = results['group_col']
    value_col = results['value_col']

    order = (df.groupby(group_col)[value_col]
               .median().sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=df, x=group_col, y=value_col, order=order,
                palette='RdYlGn_r', fliersize=2, ax=ax)

    ax.set_title(
        f'Response Time Distribution by {group_col}\n'
        f'Kruskal-Wallis H={results["h_stat"]:.2f}, p={results["p_value"]:.2e}, '
        f'eta2={results["eta_squared"]:.3f}',
        fontsize=13
    )
    ax.set_xlabel(group_col, fontsize=11)
    ax.set_ylabel('Response Time (hours)', fontsize=11)
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────
# 3. CHI-SQUARE TEST OF INDEPENDENCE
# ─────────────────────────────────────────────

def run_chi_square(df, row_col, col_col, label=''):
    """
    Chi-Square Test of Independence.
    (A) request type vs. neighborhood
    (B) resolution rate vs. council district
    """
    print(f"\n{'='*60}")
    print(f"CHI-SQUARE TEST: {label}")
    print(f"Row: {row_col} | Column: {col_col}")
    print(f"{'='*60}")

    contingency = pd.crosstab(df[row_col], df[col_col])
    chi2, p_value, dof, expected = chi2_contingency(contingency)

    n = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0

    print(f"Contingency table  : {contingency.shape[0]} x {contingency.shape[1]}")
    print(f"Chi2 statistic     : {chi2:.4f}")
    print(f"Degrees of freedom : {dof}")
    print(f"p-value            : {p_value:.2e}")
    print(f"Cramer's V         : {cramers_v:.4f}")
    print(f"Result             : {'SIGNIFICANT (p < 0.05)' if p_value < 0.05 else 'NOT SIGNIFICANT'}")

    return {
        'chi2': chi2, 'p_value': p_value, 'dof': dof,
        'cramers_v': cramers_v, 'contingency': contingency,
        'expected': pd.DataFrame(expected, index=contingency.index,
                                 columns=contingency.columns),
        'label': label
    }


def plot_chi_square_residuals(results, output_path='../outputs/chi_square_residuals.png'):
    """Heatmap of standardized Pearson residuals."""
    observed = results['contingency'].values.astype(float)
    expected = results['expected'].values.astype(float)
    residuals = (observed - expected) / np.sqrt(expected)

    res_df = pd.DataFrame(
        residuals,
        index=results['contingency'].index,
        columns=results['contingency'].columns
    )

    top_rows = res_df.abs().sum(axis=1).nlargest(12).index
    top_cols = res_df.abs().sum(axis=0).nlargest(10).index
    res_df = res_df.loc[top_rows, top_cols]

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(res_df, cmap='RdBu_r', center=0, annot=False,
                linewidths=0.3, ax=ax,
                cbar_kws={'label': 'Standardized Residual'})
    ax.set_title(
        f'Chi-Square Residuals: {results["label"]}\n'
        f'chi2={results["chi2"]:.2f}, df={results["dof"]}, '
        f'p={results["p_value"]:.2e}, V={results["cramers_v"]:.3f}',
        fontsize=13
    )
    ax.set_xlabel(results['contingency'].columns.name)
    ax.set_ylabel(results['contingency'].index.name)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────
# 4. RESOLUTION RATE HELPER
# ─────────────────────────────────────────────

def add_resolution_flag(df, status_col='Status'):
    """Classify as Closed vs Still Open."""
    df = df.copy()
    df['resolved'] = df[status_col].str.lower().str.strip().apply(
        lambda x: 'Closed' if x == 'closed' else 'Still Open'
    )
    # Only keep rows where distinction is meaningful
    df = df[df[status_col].str.lower().isin(['closed', 'open', 'new', 'in progress', 'on hold'])]
    return df
# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def main():
    import os
    os.makedirs('../outputs', exist_ok=True)

    df = load_data()
    df = preprocess(df)

    # Kruskal-Wallis: response time by neighborhood
    kw_neighborhood = run_kruskal_wallis(df, group_col='Neighborhood',
                                         value_col='response_time_hours')
    plot_kruskal_wallis(kw_neighborhood,
                        output_path='../outputs/kruskal_wallis_neighborhood.png')

    # Kruskal-Wallis: response time by council district
    kw_district = run_kruskal_wallis(df, group_col='Council District',
                                     value_col='response_time_hours', top_n=9)
    plot_kruskal_wallis(kw_district,
                        output_path='../outputs/kruskal_wallis_district.png')

    # Chi-Square A: request type vs neighborhood
    top_types = df['Type'].value_counts().nlargest(10).index
    top_hoods = df['Neighborhood'].value_counts().nlargest(15).index
    df_chi_a = df[df['Type'].isin(top_types) & df['Neighborhood'].isin(top_hoods)]
    chi_a = run_chi_square(df_chi_a, row_col='Type', col_col='Neighborhood',
                           label='Request Type vs Neighborhood')
    plot_chi_square_residuals(chi_a,
                              output_path='../outputs/chi_square_type_neighborhood.png')

    # Chi-Square B: request type vs council district
    top_types_b = df['Type'].value_counts().nlargest(10).index
    df_chi_b = df[df['Type'].isin(top_types_b)]
    chi_b = run_chi_square(df_chi_b, row_col='Type', col_col='Council District',
                           label='Request Type vs Council District')
    plot_chi_square_residuals(chi_b,
                              output_path='../outputs/chi_square_resolution_district.png')

    # Summary
    print("\n" + "="*60)
    print("SUMMARY OF STATISTICAL TESTS")
    print("="*60)
    rows = [
        ["Kruskal-Wallis", "Neighborhood", f"H={kw_neighborhood['h_stat']:.2f}",
         f"{kw_neighborhood['p_value']:.2e}", f"eta2={kw_neighborhood['eta_squared']:.3f}"],
        ["Kruskal-Wallis", "Council District", f"H={kw_district['h_stat']:.2f}",
         f"{kw_district['p_value']:.2e}", f"eta2={kw_district['eta_squared']:.3f}"],
        ["Chi-Square", "Type vs Neighborhood", f"chi2={chi_a['chi2']:.2f}",
         f"{chi_a['p_value']:.2e}", f"V={chi_a['cramers_v']:.3f}"],
    ]
    if chi_b:
        rows.append(["Chi-Square", "Resolution vs District", f"chi2={chi_b['chi2']:.2f}",
                     f"{chi_b['p_value']:.2e}", f"V={chi_b['cramers_v']:.3f}"])
    summary = pd.DataFrame(rows, columns=['Test', 'Grouping', 'Statistic', 'p-value', 'Effect Size'])
    print(summary.to_string(index=False))
    print("\nAll statistical tests complete.")


if __name__ == '__main__':
    main()