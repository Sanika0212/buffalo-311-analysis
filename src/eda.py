"""
eda.py
Main EDA orchestrator for Buffalo 311 analysis.
Runs all EDA modules and generates visualizations.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from eda_core import load_data, OUTPUT_DIR, run_statistical_tests, add_high_level_categories
from eda_temporal import eda_temporal_trends, eda_yoy_comparison, eda_seasonal_heatmap, eda_weekday_weekend, eda_time_series_decomposition, analyze_response_time_outliers, analyze_workload_variance
from eda_categorical import (
    eda_request_types,
    eda_status_analysis,
    eda_department_analysis,
    eda_response_time_by_type,
    eda_top_growing_types,
)
from eda_geographic import (
    eda_geographic,
    eda_response_time,
    eda_zipcode,
    eda_neighborhood_map,
    eda_council_district_analysis,
    eda_police_district_by_type,
)


def main():
    """Run complete EDA pipeline."""
    print("="*60)
    print("BUFFALO 311 — EXPLORATORY DATA ANALYSIS")
    print("="*60)

    df = load_data()

    # Temporal analysis
    eda_temporal_trends(df)
    eda_yoy_comparison(df)
    eda_seasonal_heatmap(df)
    eda_weekday_weekend(df)
    eda_time_series_decomposition(df)
    analyze_response_time_outliers(df)
    analyze_workload_variance(df)

    # Categorical analysis
    eda_request_types(df)
    eda_status_analysis(df)
    eda_department_analysis(df)
    eda_response_time_by_type(df)
    eda_top_growing_types(df)

    # Geographic & response time
    eda_geographic(df)
    eda_neighborhood_map(df)
    eda_council_district_analysis(df)
    eda_police_district_by_type(df)
    eda_response_time(df)
    eda_zipcode(df)

    # High-level category mapping
    df = add_high_level_categories(df)

    # Statistical tests
    run_statistical_tests(df)

    print("\n" + "="*60)
    print("EDA COMPLETE")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
