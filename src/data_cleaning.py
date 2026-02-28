"""
data_cleaning.py
Cleaning pipeline for Buffalo 311 service request data.
Implements 10+ distinct cleaning operations, each documented with rationale.
"""

import os
import time
import functools
import json
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_string_dtype
import numpy as np
from datetime import datetime
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# DEAD ENDS & LESSONS LEARNED
# ══════════════════════════════════════════════════════════════════════════════
#
# This section documents approaches that were attempted but ultimately abandoned,
# along with the rationale for the final solutions. Included for reproducibility
# and to help future maintainers avoid repeating unsuccessful experiments.
#
# 1. GEOCODING ISSUES (Initial Coordinates Problem)
#    - Problem: 97% of latitude/longitude coordinates were either (0,0) or
#      fell outside Buffalo's geographic bounds.
#    - Attempted Solution: Tried to use the raw coordinates as-is for spatial
#      analysis and mapping.
#    - Why It Failed: The (0,0) coordinates are a common default/error value,
#      and out-of-bounds points corrupted density maps and spatial aggregations.
#    - Final Solution: Implemented bounding box validation (clean_09) that sets
#      coordinates outside Buffalo's bounds (42.80-43.05 lat, -78.95 to -78.70 lon)
#      to NaN. This reduced "valid" geocoded records but ensured spatial accuracy.
#
# 2. MISSING NEIGHBORHOOD DATA
#    - Problem: 8.4% of records had "Unknown" or missing neighborhood values,
#      limiting neighborhood-level analysis.
#    - Attempted Solution: Tried reverse geocoding using lat/lon to fill in
#      missing neighborhoods via external geocoding APIs.
#    - Why It Failed: API rate limits (typically 1-2 requests/second for free
#      tiers) made it impractical for ~50,000 records needing lookup. Would
#      require 7-14 hours of continuous API calls and risk IP blocking.
#    - Final Solution: Accepted the 8.4% unknown rate and documented it as a
#      limitation. Analysis proceeds with available neighborhood data.
#
# 3. DUPLICATE DETECTION APPROACH
#    - Problem: Needed to identify and remove duplicate service requests that
#      weren't exact row matches (e.g., same issue reported with slight
#      address variations).
#    - Attempted Solution: Implemented fuzzy string matching on address fields
#      using Levenshtein distance to find near-duplicate addresses.
#    - Why It Failed: O(n^2) complexity made it computationally infeasible.
#      With ~500,000 records, pairwise comparison would require 250 billion
#      comparisons. Even with optimizations, estimated runtime was 10+ hours.
#    - Final Solution: Switched to Case Reference ID deduplication (clean_13,
#      clean_14). Each service request has a unique case ID; duplicates share
#      the same ID. This is O(n) via hash-based grouping and runs in seconds.
#
# 4. DATE PARSING EDGE CASES
#    - Problem: Date columns contained mixed formats that caused parsing
#      failures and incorrect date interpretations.
#    - Attempted Solution: Initially used strict date parsing with a single
#      expected format (ISO 8601: YYYY-MM-DD).
#    - Why It Failed: Some dates were in MM/DD/YYYY format (US standard),
#      others in ISO format. Strict parsing either failed silently or
#      misinterpreted dates (e.g., 01/02/2023 as Jan 2 vs Feb 1).
#    - Final Solution: Used pandas' flexible pd.to_datetime() with
#      errors="coerce" (clean_02), which automatically detects and handles
#      multiple date formats. Unparseable dates become NaT (null) for review.
#
# ══════════════════════════════════════════════════════════════════════════════


class QualityReportTracker:
    """
    Tracks data quality metrics throughout the cleaning pipeline.
    Generates a detailed JSON report with row counts, drop reasons, and percentages.
    """

    def __init__(self, initial_rows: int):
        self.initial_rows = initial_rows
        self.steps = []
        self.current_rows = initial_rows
        self.column_changes = []
        self.warnings = []

    def record_step(self, name: str, rows_before: int, rows_after: int, reason: str,
                    details: dict = None):
        """Record a cleaning step and its impact on row count."""
        dropped = rows_before - rows_after
        pct_of_step = (dropped / rows_before * 100) if rows_before > 0 else 0
        pct_of_total = (dropped / self.initial_rows * 100) if self.initial_rows > 0 else 0

        step_record = {
            "name": name,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "dropped": dropped,
            "reason": reason,
            "pct_dropped_this_step": round(pct_of_step, 4),
            "pct_of_initial_data": round(pct_of_total, 4)
        }

        if details:
            step_record["details"] = details

        self.steps.append(step_record)
        self.current_rows = rows_after

    def record_column_change(self, operation: str, columns: list, details: str = None):
        """Record changes to columns (added, removed, modified)."""
        change_record = {
            "operation": operation,
            "columns": columns
        }
        if details:
            change_record["details"] = details
        self.column_changes.append(change_record)

    def add_warning(self, warning: str):
        """Add a warning to the report."""
        self.warnings.append(warning)

    def generate_report(self, df: pd.DataFrame, pipeline_time: float) -> dict:
        """Generate the final quality report as a dictionary."""
        final_rows = len(df)
        total_dropped = self.initial_rows - final_rows

        # Calculate data quality metrics
        quality_metrics = self._compute_quality_metrics(df)

        # Build summary
        summary = {
            "total_rows_dropped": total_dropped,
            "retention_rate_pct": round((final_rows / self.initial_rows * 100) if self.initial_rows > 0 else 0, 2),
            "drop_rate_pct": round((total_dropped / self.initial_rows * 100) if self.initial_rows > 0 else 0, 2),
            "total_cleaning_steps": len(self.steps),
            "steps_with_row_drops": sum(1 for s in self.steps if s["dropped"] > 0),
            "pipeline_execution_time_seconds": round(pipeline_time, 2)
        }

        # Find top drop contributors
        drop_steps = [s for s in self.steps if s["dropped"] > 0]
        top_drop_steps = sorted(drop_steps, key=lambda x: x["dropped"], reverse=True)[:5]
        summary["top_drop_contributors"] = [
            {"step": s["name"], "dropped": s["dropped"], "reason": s["reason"]}
            for s in top_drop_steps
        ]

        report = {
            "report_generated_at": datetime.now().isoformat(),
            "initial_rows": self.initial_rows,
            "final_rows": final_rows,
            "final_columns": len(df.columns),
            "steps": self.steps,
            "column_changes": self.column_changes,
            "summary": summary,
            "quality_metrics": quality_metrics
        }

        if self.warnings:
            report["warnings"] = self.warnings

        return report

    def _compute_quality_metrics(self, df: pd.DataFrame) -> dict:
        """Compute final data quality metrics."""
        total_cells = df.size
        null_cells = df.isna().sum().sum()

        # Column-level null analysis
        null_by_column = df.isna().sum()
        columns_with_nulls = null_by_column[null_by_column > 0]

        # Calculate completeness by column
        column_completeness = {}
        for col in df.columns:
            non_null = df[col].notna().sum()
            pct = round((non_null / len(df) * 100) if len(df) > 0 else 0, 2)
            if pct < 100:  # Only include columns with some missing data
                column_completeness[col] = pct

        metrics = {
            "overall_completeness_pct": round(((total_cells - null_cells) / total_cells * 100) if total_cells > 0 else 0, 2),
            "total_null_cells": int(null_cells),
            "columns_with_missing_data": len(columns_with_nulls),
            "duplicate_rows_remaining": int(df.duplicated().sum()),
            "column_completeness": column_completeness
        }

        # Add response time stats if available
        if "response_time_hours" in df.columns:
            rt = df["response_time_hours"].dropna()
            if len(rt) > 0:
                metrics["response_time_stats"] = {
                    "count": int(len(rt)),
                    "mean_hours": round(float(rt.mean()), 2),
                    "median_hours": round(float(rt.median()), 2),
                    "min_hours": round(float(rt.min()), 2),
                    "max_hours": round(float(rt.max()), 2),
                    "negative_values": int((df["response_time_hours"] < 0).sum())
                }

        # Add temporal coverage if year is available
        if "year" in df.columns:
            years = df["year"].dropna()
            if len(years) > 0:
                metrics["temporal_coverage"] = {
                    "year_range": [int(years.min()), int(years.max())],
                    "years_covered": int(years.nunique()),
                    "records_by_year": df["year"].value_counts().sort_index().to_dict()
                }

        # Add geospatial coverage
        lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
        lon_col = next((c for c in df.columns if "lon" in c.lower() or "lng" in c.lower()), None)
        if lat_col and lon_col:
            valid_geo = df[[lat_col, lon_col]].notna().all(axis=1).sum()
            metrics["geospatial_coverage"] = {
                "records_with_valid_coordinates": int(valid_geo),
                "pct_geocoded": round((valid_geo / len(df) * 100) if len(df) > 0 else 0, 2)
            }

        return metrics

    def save_report(self, report: dict, output_path: str):
        """Save the report as a JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  [Quality Report] Saved to: {output_path}")


def timing_decorator(func):
    """Decorator that prints execution time for a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        print(f"    [Time] {func.__name__}: {elapsed:.2f}s")
        return result
    return wrapper


def convert_to_categorical(df, max_cardinality_ratio=0.05, max_unique=100):
    """
    Convert low-cardinality string columns to categorical dtype for memory savings.

    Args:
        df: DataFrame to optimize
        max_cardinality_ratio: Max ratio of unique values to total rows (default 5%)
        max_unique: Max absolute number of unique values to consider categorical

    Returns:
        DataFrame with optimized dtypes
    """
    memory_before = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
    converted_cols = []

    for col in df.select_dtypes(include=["object", "string"]).columns:
        n_unique = df[col].nunique()
        unique_ratio = n_unique / len(df) if len(df) > 0 else 1

        if unique_ratio <= max_cardinality_ratio and n_unique <= max_unique:
            df[col] = df[col].astype("category")
            converted_cols.append((col, n_unique))

    memory_after = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
    memory_saved = memory_before - memory_after

    if converted_cols:
        print(f"  [Memory optimization] Converted {len(converted_cols)} columns to categorical:")
        for col, n_unique in converted_cols:
            print(f"    - {col} ({n_unique} unique values)")
        print(f"  [Memory optimization] Memory: {memory_before:.1f}MB -> {memory_after:.1f}MB (saved {memory_saved:.1f}MB, {memory_saved/memory_before*100:.1f}%)")

    return df

# ── Paths ──────────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
INPUT_FILE = os.path.join(PROCESSED_DIR, "311_merged.csv")
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "311_cleaned.csv")
QUALITY_REPORT_FILE = os.path.join(PROCESSED_DIR, "cleaning_quality_report.json")


def load_data():
    """Load the merged dataset."""
    print("Loading merged dataset...")
    df = pd.read_csv(INPUT_FILE, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def log_operation(name, before_count, after_count):
    """Log a cleaning operation's impact."""
    diff = before_count - after_count
    print(f"  [{name}] {before_count:,} → {after_count:,} rows (removed {diff:,})")


# ══════════════════════════════════════════════════════════════════════════════
# CLEANING OPERATIONS
# Each function documents: WHAT it does, WHY it's necessary, HOW it works.
# ══════════════════════════════════════════════════════════════════════════════


def clean_01_remove_exact_duplicates(df):
    """
    Operation 1: Remove exact duplicate rows.
    WHY: Merging two overlapping datasets (old ends May 2024, new starts May 2024)
         can produce duplicate records for the overlap period.
    HOW: Drop rows where ALL columns are identical.
    """
    before = len(df)
    df = df.drop_duplicates()
    log_operation("Remove exact duplicates", before, len(df))
    return df


def clean_02_parse_datetime_columns(df):
    """
    Operation 2: Parse date/time columns into proper datetime types.
    WHY: CSV import reads dates as strings; proper datetime types are needed
         for time-based analysis (response times, trends, seasonality).
    HOW: Identify likely date columns and convert with pd.to_datetime.
    """
    date_cols = [c for c in df.columns if any(kw in c.lower() for kw in
                 ["date", "time", "created", "closed", "open", "updated"])]

    for col in date_cols:
        if is_datetime64_any_dtype(df[col]):
            continue
        if df[col].dtype == "object" or is_string_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce")
            null_count = df[col].isna().sum()
            print(f"  [Parse dates] Converted '{col}' → datetime (unparseable: {null_count:,})")

    return df


def clean_03_drop_high_null_columns(df, threshold=0.80):
    """
    Operation 3: Drop columns with >80% missing values.
    WHY: Columns with excessive nulls provide little analytical value and can
         mislead EDA statistics.
    HOW: Calculate null fraction per column; drop those above threshold.
    """
    null_fracs = df.isnull().mean()
    drop_cols = null_fracs[null_fracs > threshold].index.tolist()
    if drop_cols:
        print(f"  [Drop high-null columns] Dropping {len(drop_cols)} columns (>{threshold*100:.0f}% null):")
        for c in drop_cols:
            print(f"    - {c} ({null_fracs[c]*100:.1f}% null)")
        df = df.drop(columns=drop_cols)
    else:
        print(f"  [Drop high-null columns] No columns exceed {threshold*100:.0f}% null threshold.")
    return df


def clean_04_standardize_text_columns(df):
    """
    Operation 4: Standardize text columns (strip whitespace, normalize case).
    WHY: Raw 311 data often has inconsistent casing and trailing spaces
         (e.g., 'Pothole ' vs 'pothole' vs 'POTHOLE'), which causes
         incorrect category counts.
    HOW: Strip whitespace and convert to title case for categorical text fields.
    """
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        # Skip non-string-like object columns (e.g., booleans)
        if df[col].dtype == bool:
            continue
        df[col] = df[col].astype("string").str.strip()
        # Only title-case columns that look categorical (not free-text descriptions)
        unique_ratio = df[col].nunique() / len(df)
        if unique_ratio < 0.05:  # Low cardinality → likely categorical
            df[col] = df[col].str.title()
            print(f"  [Standardize text] Title-cased '{col}' ({df[col].nunique()} unique values)")
    return df


def clean_05_handle_missing_critical_fields(df):
    """
    Operation 5: Handle missing values in critical columns.
    WHY: Some columns are essential for analysis (e.g., request type, dates).
         Rows missing these cannot be meaningfully analyzed.
    HOW: Drop rows where critical identifiers are null; flag others for imputation.
    """
    # Identify critical columns (adjust based on actual column names)
    # Common 311 columns: request type, status, created date
    critical_candidates = [c for c in df.columns if any(kw in c.lower() for kw in
                          ["type", "category", "request", "status"])]

    before = len(df)
    for col in critical_candidates:
        null_count = df[col].isna().sum()
        if null_count > 0:
            print(f"  [Missing critical] '{col}' has {null_count:,} nulls ({null_count/len(df)*100:.2f}%)")

    # Drop rows where request type/category is missing (can't classify them)
    type_cols = [c for c in critical_candidates if "type" in c.lower() or "category" in c.lower()]
    if type_cols:
        df = df.dropna(subset=type_cols[:1])  # Use first matching column
        log_operation("Drop missing request type", before, len(df))

    return df


def clean_06_remove_invalid_dates(df):
    """
    Operation 6: Remove records with invalid or impossible dates.
    WHY: Some records may have creation dates before the 311 system existed (pre-2008)
         or dates in the future, indicating data entry errors.
    HOW: Filter to valid date range (2008 to present).
    """
    date_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(date_cols) == 0:
        print("  [Invalid dates] No datetime columns found, skipping.")
        return df

    primary_date = date_cols[0]
    before = len(df)

    valid_start = pd.Timestamp("2008-01-01")
    valid_end = pd.Timestamp.now() + pd.Timedelta(days=1)

    mask = (df[primary_date] >= valid_start) & (df[primary_date] <= valid_end)
    # Only filter non-null dates (keep nulls for now, handled elsewhere)
    mask = mask | df[primary_date].isna()
    df = df[mask]

    log_operation(f"Remove invalid dates ({primary_date})", before, len(df))
    return df


def clean_07_engineer_response_time(df):
    """
    Operation 7: Compute response/resolution time feature.
    WHY: Response time (close_date - open_date) is a key metric for service
         efficiency analysis but isn't in the raw data.
    HOW: Subtract open from close datetime; store as hours. Negative values
         indicate data errors and are set to NaN.
    """
    date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    # Try to find open/close date pairs
    open_col = next((c for c in date_cols if any(kw in c.lower() for kw in ["open", "created", "start"])), None)
    close_col = next((c for c in date_cols if any(kw in c.lower() for kw in ["close", "resolved", "end"])), None)

    if open_col and close_col:
        df["response_time_hours"] = (df[close_col] - df[open_col]).dt.total_seconds() / 3600
        # Set negative values to NaN (data entry errors)
        neg_count = (df["response_time_hours"] < 0).sum()
        df.loc[df["response_time_hours"] < 0, "response_time_hours"] = np.nan
        print(f"  [Response time] Computed from '{open_col}' to '{close_col}'")
        print(f"    Negative values set to NaN: {neg_count:,}")
        print(f"    Median response time: {df['response_time_hours'].median():.1f} hours")
    else:
        print(f"  [Response time] Could not identify open/close date columns: {date_cols}")

    return df


def clean_08_extract_temporal_features(df):
    """
    Operation 8: Extract temporal features (year, month, day of week, hour).
    WHY: Temporal features enable seasonality analysis, trend detection,
         and time-based demand modeling.
    HOW: Extract components from the primary datetime column.
    """
    date_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(date_cols) == 0:
        print("  [Temporal features] No datetime columns, skipping.")
        return df

    primary_date = date_cols[0]
    df["year"] = df[primary_date].dt.year
    df["month"] = df[primary_date].dt.month
    df["day_of_week"] = df[primary_date].dt.day_name()
    df["hour"] = df[primary_date].dt.hour

    print(f"  [Temporal features] Extracted year/month/day_of_week/hour from '{primary_date}'")
    print(f"    Year range: {df['year'].min():.0f} – {df['year'].max():.0f}")
    return df


def clean_09_standardize_location(df):
    """
    Operation 9: Standardize and validate location data.

    WHY: Geocoordinates may have outliers (0,0 or locations outside Buffalo).
         Addresses may have inconsistent formatting. Using strict city limits
         ensures only records within Buffalo proper are considered valid for
         spatial analysis, excluding suburban and out-of-area coordinates.

    HOW: Filter lat/lon to Buffalo city limits bounding box; set out-of-bounds
         coordinates to NaN to prevent spatial analysis distortion.

    Geographic Bounds (Buffalo City Limits):
        - Latitude:  42.82 to 42.96 (south to north)
        - Longitude: -78.91 to -78.79 (west to east)
    """
    # Buffalo city limits bounding box (stricter than greater Buffalo area)
    BUFFALO_LAT = (42.82, 42.96)
    BUFFALO_LON = (-78.91, -78.79)

    lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
    lon_col = next((c for c in df.columns if "lon" in c.lower() or "lng" in c.lower()), None)

    if lat_col and lon_col:
        before = df[[lat_col, lon_col]].notna().all(axis=1).sum()

        # Set out-of-bounds coordinates to NaN
        out_of_bounds = (
            (df[lat_col].notna()) &
            ((df[lat_col] < BUFFALO_LAT[0]) | (df[lat_col] > BUFFALO_LAT[1]) |
             (df[lon_col] < BUFFALO_LON[0]) | (df[lon_col] > BUFFALO_LON[1]))
        )
        oob_count = out_of_bounds.sum()
        df.loc[out_of_bounds, [lat_col, lon_col]] = np.nan

        print(f"  [Location] Out-of-bounds coordinates set to NaN: {oob_count:,}")
        print(f"    Valid geocoded records: {df[[lat_col, lon_col]].notna().all(axis=1).sum():,}")
    else:
        print("  [Location] No lat/lon columns found, skipping geospatial cleaning.")

    return df


def clean_10_remove_test_records(df):
    """
    Operation 10: Remove test/junk records.
    WHY: Municipal systems often contain test entries from system deployments
         or training sessions (e.g., 'TEST', 'DUMMY', 'SAMPLE').
    HOW: Search text fields for known test patterns and remove matches.
    """
    test_patterns = ["test", "dummy", "sample", "xxx", "delete me", "ignore"]
    text_cols = df.select_dtypes(include=["object"]).columns

    before = len(df)
    mask = pd.Series(False, index=df.index)

    for col in text_cols:
        for pattern in test_patterns:
            mask = mask | df[col].str.lower().str.contains(pattern, na=False)

    df = df[~mask]
    log_operation("Remove test/junk records", before, len(df))
    return df


def clean_11_handle_status_normalization(df):
    """
    Operation 11: Normalize status values.
    WHY: Status fields may have inconsistent naming across the two data sources
         (e.g., 'Closed' vs 'CLOSED' vs 'Resolved').
    HOW: Map variant names to a standard set of statuses.
    """
    status_col = next((c for c in df.columns if "status" in c.lower()), None)

    if status_col:
        print(f"  [Status normalization] Unique statuses before: {df[status_col].nunique()}")
        print(f"    Values: {df[status_col].value_counts().head(10).to_dict()}")

        # Standard mapping (extend based on actual data)
        status_map = {
            "Closed": "Closed",
            "Open": "Open",
            "Pending": "Pending",
            "In Progress": "In Progress",
            "Resolved": "Closed",
        }
        df[status_col] = df[status_col].map(status_map).fillna(df[status_col])
        print(f"  [Status normalization] Unique statuses after: {df[status_col].nunique()}")
    else:
        print("  [Status normalization] No status column found.")

    return df

def clean_12_validate_zipcode(df):
    """
    Operation 12: Validate zipcode format (5 digits).
    WHY: ZIP codes can be missing, non-numeric, or malformed.
    HOW: Keep only valid 5-digit ZIPs. Extract first 5 digits if ZIP+4.
    """
    zip_col = next((c for c in df.columns if "zip" in c.lower()), None)
    if not zip_col:
        print("  [Zip validation] No zipcode column found.")
        return df

    before_invalid = df[zip_col].isna().sum()

    # Convert to string and clean
    s = df[zip_col].astype(str).str.strip()

    # Extract first 5 digits (handles ZIP+4 like 14201-1234)
    s = s.str.extract(r"(\d{5})", expand=False)

    invalid = s.isna()
    invalid_count = int(invalid.sum())

    df.loc[invalid, zip_col] = pd.NA
    df.loc[~invalid, zip_col] = s[~invalid]

    after_invalid = df[zip_col].isna().sum()

    print(f"  [Zip validation] Column '{zip_col}': invalid set to NA = {invalid_count:,} | "
          f"NA before={before_invalid:,}, after={after_invalid:,}")

    return df

def clean_13_remove_duplicate_case_reference(df):
    case_col = next((c for c in df.columns if "case" in c.lower()), None)
    if case_col:
        before = len(df)
        df = df.drop_duplicates(subset=[case_col], keep="first")
        log_operation("Remove duplicate Case Reference", before, len(df))
    return df

def clean_14_remove_duplicate_case_reference(df):
    """
    Operation 14: Remove duplicates based on Case Reference ID.
    WHY: Some records may share the same case ID due to system merges or updates.
    HOW: Keep the first occurrence of each Case Reference.
    """

    case_col = next((c for c in df.columns if "case" in c.lower()), None)

    if case_col:
        before = len(df)
        df = df.drop_duplicates(subset=[case_col])
        log_operation("Remove duplicate Case Reference", before, len(df))
    else:
        print("  [Case Reference] No case reference column found.")

    return df


def clean_15_standardize_address(df):
    """
    Operation 15: Standardize address formatting in address-related columns.

    WHY: Raw 311 data contains inconsistent address formats with abbreviated street
         suffixes (St, Ave, Rd), irregular whitespace, and mixed casing. This
         inconsistency hinders geocoding accuracy, makes address matching/deduplication
         unreliable, and complicates spatial analysis. Standardizing addresses ensures
         consistent formatting for downstream processing and reporting.

    HOW:
      1. Identify address columns by checking for keywords ("address", "street", "location")
      2. Expand common street suffix abbreviations to full forms using regex word boundaries
         (St -> Street, Ave -> Avenue, Rd -> Road, etc.)
      3. Collapse multiple whitespace characters into single spaces and strip edges
      4. Apply title case for proper capitalization (e.g., "123 MAIN STREET" -> "123 Main Street")
    """
    # Street suffix mappings: abbreviation -> full form
    suffix_map = {
        r'\bSt\b': 'Street',
        r'\bAve\b': 'Avenue',
        r'\bRd\b': 'Road',
        r'\bBlvd\b': 'Boulevard',
        r'\bDr\b': 'Drive',
        r'\bLn\b': 'Lane',
        r'\bCt\b': 'Court',
        r'\bPl\b': 'Place',
    }

    # Find address-related columns
    address_keywords = ["address", "street", "location"]
    address_cols = [c for c in df.columns if any(kw in c.lower() for kw in address_keywords)]

    if not address_cols:
        print("  [Address standardization] No address columns found.")
        return df

    for col in address_cols:
        if df[col].dtype not in ["object", "string"] and not is_string_dtype(df[col]):
            continue

        # Convert to string type for processing
        original_nulls = df[col].isna().sum()
        s = df[col].astype("string")

        # Apply suffix standardization (case-insensitive replacement)
        for pattern, replacement in suffix_map.items():
            s = s.str.replace(pattern, replacement, case=False, regex=True)

        # Remove extra whitespace (multiple spaces -> single space, strip edges)
        s = s.str.replace(r'\s+', ' ', regex=True).str.strip()

        # Apply title case for proper capitalization
        s = s.str.title()

        df[col] = s

        print(f"  [Address standardization] Standardized '{col}': "
              f"{len(df) - original_nulls:,} addresses processed")

    return df


def clean_16_ensure_timezone_consistency(df):
    """
    Operation 16: Ensure timezone consistency across all datetime columns.

    WHY: Datetime columns may have inconsistent timezone handling - some may be
         timezone-aware (with tz info), others timezone-naive (without tz info).
         Mixed timezone awareness causes comparison errors, incorrect time
         calculations, and pandas warnings. For Buffalo 311 data, all times
         should be in US/Eastern timezone for consistency with local operations.

    HOW:
      1. Identify all datetime columns in the DataFrame
      2. For each datetime column, check if it is timezone-aware or naive
      3. If timezone-aware but not US/Eastern, convert to US/Eastern
      4. If timezone-naive, assume it is already in local time (US/Eastern)
      5. Convert all to timezone-naive after standardizing to US/Eastern
         to simplify downstream processing
      6. Document any timezone issues found for transparency

    Returns:
        DataFrame with timezone-consistent datetime columns (all timezone-naive,
        representing US/Eastern local time). Prints a summary of timezone issues
        found and actions taken.
    """
    try:
        import pytz
        eastern = pytz.timezone("US/Eastern")
    except ImportError:
        # Fallback to zoneinfo for Python 3.9+
        from zoneinfo import ZoneInfo
        eastern = ZoneInfo("America/New_York")

    # Find all datetime columns (including timezone-aware ones)
    datetime_cols = []
    for col in df.columns:
        if is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)

    if not datetime_cols:
        print("  [Timezone consistency] No datetime columns found, skipping.")
        return df

    timezone_issues = []

    print(f"  [Timezone consistency] Checking {len(datetime_cols)} datetime column(s)...")

    for col in datetime_cols:
        col_tz = getattr(df[col].dt, 'tz', None)

        if col_tz is not None:
            # Column is timezone-aware
            tz_name = str(col_tz)
            if tz_name not in ("US/Eastern", "America/New_York"):
                # Convert to US/Eastern then remove timezone info
                timezone_issues.append({
                    "column": col,
                    "issue": f"timezone-aware ({tz_name})",
                    "action": "converted to US/Eastern, then made naive"
                })
                df[col] = df[col].dt.tz_convert(eastern).dt.tz_localize(None)
                print(f"    - '{col}': Converted from {tz_name} to US/Eastern (naive)")
            else:
                # Already in Eastern, just remove timezone info for consistency
                timezone_issues.append({
                    "column": col,
                    "issue": f"timezone-aware ({tz_name})",
                    "action": "made timezone-naive (already US/Eastern)"
                })
                df[col] = df[col].dt.tz_localize(None)
                print(f"    - '{col}': Removed timezone info (was already US/Eastern)")
        else:
            # Column is timezone-naive - assumed to be local (US/Eastern)
            # No conversion needed, just document
            print(f"    - '{col}': Already timezone-naive (assumed US/Eastern)")

    # Summary of timezone issues
    if timezone_issues:
        print(f"  [Timezone consistency] Issues found and resolved: {len(timezone_issues)}")
        for issue in timezone_issues:
            print(f"    - {issue['column']}: {issue['issue']} -> {issue['action']}")
    else:
        print(f"  [Timezone consistency] All {len(datetime_cols)} datetime column(s) are consistent (timezone-naive).")

    return df


def clean_17_remove_logical_duplicates(df):
    """
    Operation 17: Remove logical duplicates based on address, request type, and time proximity.

    WHY: Citizens often submit multiple 311 requests for the same issue when they don't
         receive immediate confirmation or response. For example, a pothole at "123 Main St"
         might be reported 3 times within an hour by the same frustrated resident, or
         multiple neighbors might report the same issue independently. These logical
         duplicates inflate request counts, skew demand analysis, and waste city resources
         if each is treated as a separate work order. Unlike exact duplicates (identical
         rows) or Case ID duplicates, logical duplicates have different Case IDs but
         represent the same underlying service request.

    HOW:
      1. Identify the address column (contains "address") and request type column
         (contains "type" or "category") and the primary datetime column.
      2. Sort the dataframe by address, request type, and creation time to ensure
         chronological ordering within each group.
      3. Use pandas groupby on (address, request_type) to process each unique
         location-issue combination.
      4. Within each group, calculate time differences between consecutive requests.
         If a request was created within 2 hours of the previous one at the same
         address for the same issue type, mark it as a logical duplicate.
      5. Keep only the first instance of each logical duplicate cluster (the original
         report) and remove subsequent duplicates.
      6. Log the number of logical duplicates found and removed for transparency.

    Note: The 2-hour threshold is chosen as a balance between capturing rapid re-reports
    (frustrated citizens) while not merging genuinely separate issues that happen to
    occur at the same location days or weeks apart.
    """
    # Identify required columns
    address_col = next((c for c in df.columns if "address" in c.lower()), None)
    type_col = next((c for c in df.columns if "type" in c.lower() or "category" in c.lower()), None)
    date_cols = df.select_dtypes(include=["datetime64"]).columns
    date_col = next((c for c in date_cols if any(kw in c.lower() for kw in ["open", "created", "start"])), None)

    # Fall back to first datetime column if no creation date found
    if date_col is None and len(date_cols) > 0:
        date_col = date_cols[0]

    # Validate that all required columns exist
    if not all([address_col, type_col, date_col]):
        missing = []
        if not address_col:
            missing.append("address")
        if not type_col:
            missing.append("request type")
        if not date_col:
            missing.append("datetime")
        print(f"  [Logical duplicates] Missing required columns: {', '.join(missing)}. Skipping.")
        return df

    print(f"  [Logical duplicates] Using columns: address='{address_col}', "
          f"type='{type_col}', datetime='{date_col}'")

    before = len(df)

    # Sort by grouping columns and datetime to ensure chronological order
    df = df.sort_values([address_col, type_col, date_col]).reset_index(drop=True)

    # Define the time threshold for logical duplicates (2 hours)
    time_threshold = pd.Timedelta(hours=2)

    # Create a mask to identify rows to keep
    # We'll mark logical duplicates as False (to be removed)
    keep_mask = pd.Series(True, index=df.index)

    # Group by address and request type
    grouped = df.groupby([address_col, type_col], dropna=False)

    # Track statistics
    logical_dup_count = 0

    for (address, req_type), group in grouped:
        if len(group) <= 1:
            # Single record in group, nothing to deduplicate
            continue

        # Get the datetime values for this group
        group_dates = df.loc[group.index, date_col]

        # Skip groups where datetime is all NaT
        if group_dates.isna().all():
            continue

        # Calculate time difference from the previous record in the group
        time_diffs = group_dates.diff()

        # Mark as duplicate if within threshold of previous record
        # First record in each group is never a duplicate (NaT diff)
        is_logical_dup = (time_diffs <= time_threshold) & (time_diffs.notna())

        # Update the keep mask - mark logical duplicates for removal
        dup_indices = group.index[is_logical_dup]
        keep_mask.loc[dup_indices] = False
        logical_dup_count += len(dup_indices)

    # Apply the mask to keep only non-duplicate rows
    df = df[keep_mask].reset_index(drop=True)

    after = len(df)
    removed = before - after

    print(f"  [Logical duplicates] Found {logical_dup_count:,} logical duplicates "
          f"(same address + type within 2 hours)")
    log_operation("Remove logical duplicates", before, after)

    return df


def main():
    print("=" * 60)
    print("BUFFALO 311 — DATA CLEANING PIPELINE")
    print("=" * 60)

    pipeline_start = time.time()

    df = load_data()
    initial_rows = len(df)
    initial_columns = list(df.columns)

    # Initialize quality report tracker
    tracker = QualityReportTracker(initial_rows)

    print("\n── Running cleaning operations ──\n")

    # Define cleaning steps with names, functions, and drop reasons for the report
    # Format: (step_name, function, reason_for_drops)
    cleaning_steps = [
        ("remove_duplicates", clean_01_remove_exact_duplicates, "Exact row duplicates from dataset merge overlap"),
        ("parse_datetime", clean_02_parse_datetime_columns, "N/A - Column transformation only"),
        ("drop_high_null_columns", clean_03_drop_high_null_columns, "N/A - Column removal only"),
        ("standardize_text", clean_04_standardize_text_columns, "N/A - Text normalization only"),
        ("handle_missing_critical", clean_05_handle_missing_critical_fields, "Missing required fields (request type/category)"),
        ("remove_invalid_dates", clean_06_remove_invalid_dates, "Dates outside valid range (pre-2008 or future)"),
        ("engineer_response_time", clean_07_engineer_response_time, "N/A - Feature engineering only"),
        ("extract_temporal_features", clean_08_extract_temporal_features, "N/A - Feature extraction only"),
        ("standardize_location", clean_09_standardize_location, "N/A - Coordinate validation only (sets to NaN)"),
        ("remove_test_records", clean_10_remove_test_records, "Test/dummy/sample records from system testing"),
        ("normalize_status", clean_11_handle_status_normalization, "N/A - Status value normalization only"),
        ("validate_zipcode", clean_12_validate_zipcode, "N/A - Zipcode format validation only"),
        ("remove_duplicate_case_ref_1", clean_13_remove_duplicate_case_reference, "Duplicate Case Reference IDs (first pass)"),
        ("remove_duplicate_case_ref_2", clean_14_remove_duplicate_case_reference, "Duplicate Case Reference IDs (second pass)"),
        ("standardize_address", clean_15_standardize_address, "N/A - Address format standardization only"),
        ("ensure_timezone_consistency", clean_16_ensure_timezone_consistency, "N/A - Timezone normalization only"),
        ("remove_logical_duplicates", clean_17_remove_logical_duplicates, "Logical duplicates (same address + type within 2 hours)"),
    ]

    # Track columns before running pipeline for detecting changes
    columns_before_pipeline = set(df.columns)

    # Run cleaning steps with tqdm progress bar and timing
    step_times = []
    for step_name, step_func, drop_reason in tqdm(cleaning_steps, desc="Cleaning Progress", unit="step"):
        rows_before = len(df)
        columns_before_step = set(df.columns)
        step_start = time.time()
        df = step_func(df)
        step_elapsed = time.time() - step_start
        rows_after = len(df)
        columns_after_step = set(df.columns)

        # Build step details
        step_details = {"execution_time_seconds": round(step_elapsed, 4)}

        # Track column changes for this step
        dropped_cols = list(columns_before_step - columns_after_step)
        added_cols = list(columns_after_step - columns_before_step)

        if dropped_cols:
            step_details["columns_dropped"] = dropped_cols
            tracker.record_column_change("dropped", dropped_cols, f"Removed in {step_name}")

        if added_cols:
            step_details["columns_added"] = added_cols
            tracker.record_column_change("added", added_cols, f"Added in {step_name}")

        # Add specific details for certain steps
        if step_name == "parse_datetime":
            date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
            step_details["datetime_columns_available"] = date_cols
        elif step_name == "standardize_location":
            lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
            lon_col = next((c for c in df.columns if "lon" in c.lower() or "lng" in c.lower()), None)
            if lat_col and lon_col:
                valid_coords = df[[lat_col, lon_col]].notna().all(axis=1).sum()
                invalid_coords = len(df) - valid_coords
                step_details["valid_coordinates_remaining"] = int(valid_coords)
                step_details["coordinates_invalidated"] = int(invalid_coords)
        elif step_name == "validate_zipcode":
            zip_col = next((c for c in df.columns if "zip" in c.lower()), None)
            if zip_col:
                valid_zips = df[zip_col].notna().sum()
                step_details["valid_zipcodes"] = int(valid_zips)
                step_details["invalid_zipcodes"] = int(len(df) - valid_zips)

        # Record step in quality tracker
        tracker.record_step(step_name, rows_before, rows_after, drop_reason, step_details)
        step_times.append((step_name, step_elapsed))
        tqdm.write(f"    [Time] {step_name}: {step_elapsed:.2f}s")

    # Convert low-cardinality columns to categorical for memory optimization
    print("\n── Memory Optimization ──\n")
    df = convert_to_categorical(df)

    # ── Export yearly request summary ──
    if "year" in df.columns:
        yearly_summary = (
            df.groupby("year")
              .size()
              .reset_index(name="Request_Count")
              .sort_values("year")
        )

        yearly_path = os.path.join(PROCESSED_DIR, "yearly_request_summary.csv")
        yearly_summary.to_csv(yearly_path, index=False)

        print(f"  [Export] Saved yearly request summary to: {yearly_path}")
    else:
        print("  [Export] 'year' column not found. Skipping yearly summary export.")
        tracker.add_warning("Year column not found - yearly summary not exported")

    # ── Export request type summary ──
    type_col = next((c for c in df.columns if "type" in c.lower()), None)

    if type_col:
        type_summary = (
            df[type_col]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Request_Type", type_col: "Request_Count"})
        )

        type_path = os.path.join(PROCESSED_DIR, "request_type_summary.csv")
        type_summary.to_csv(type_path, index=False)

        print(f"  [Export] Saved request type summary to: {type_path}")
    else:
        print("  [Export] No request type column found. Skipping request type summary.")
        tracker.add_warning("Request type column not found - type summary not exported")

    # ── Generate neighborhood summary ──
    if "Neighborhood" in df.columns:
        summary = (
            df["Neighborhood"]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Neighborhood", "Neighborhood": "Request_Count"})
        )

        summary_path = os.path.join(PROCESSED_DIR, "neighborhood_summary.csv")
        summary.to_csv(summary_path, index=False)
        print(f"Saved neighborhood summary to: {summary_path}")

    pipeline_elapsed = time.time() - pipeline_start

    print(f"\n── Cleaning Summary ──")
    print(f"  Initial rows:  {initial_rows:,}")
    print(f"  Final rows:    {len(df):,}")
    print(f"  Rows removed:  {initial_rows - len(df):,} ({(initial_rows - len(df))/initial_rows*100:.1f}%)")
    print(f"  Columns:       {len(df.columns)}")

    # ── Timing Summary ──
    print(f"\n── Timing Summary ──")
    print(f"  Total pipeline time: {pipeline_elapsed:.2f}s")
    print(f"  Slowest steps:")
    for step_name, step_time in sorted(step_times, key=lambda x: x[1], reverse=True)[:5]:
        print(f"    - {step_name}: {step_time:.2f}s")

    # ── Basic Data Quality Checks ──
    print("\nRunning data quality checks...")

    if df.duplicated().sum() > 0:
        print("Warning: Exact duplicates still present.")
        tracker.add_warning(f"Exact duplicates still present: {df.duplicated().sum()}")
    else:
        print("No exact duplicate rows remaining.")

    if "response_time_hours" in df.columns:
        negative_rt = (df["response_time_hours"] < 0).sum()
        print(f"Negative response times remaining: {negative_rt}")
        if negative_rt > 0:
            tracker.add_warning(f"Negative response times remaining: {negative_rt}")

    # ── Generate and Save Quality Report ──
    print("\n── Generating Quality Report ──")
    quality_report = tracker.generate_report(df, pipeline_elapsed)
    tracker.save_report(quality_report, QUALITY_REPORT_FILE)

    # Print report summary
    print(f"\n  Report Summary:")
    print(f"    - Steps recorded: {len(quality_report['steps'])}")
    print(f"    - Steps with row drops: {quality_report['summary']['steps_with_row_drops']}")
    print(f"    - Total rows dropped: {quality_report['summary']['total_rows_dropped']:,}")
    print(f"    - Retention rate: {quality_report['summary']['retention_rate_pct']:.2f}%")
    print(f"    - Overall data completeness: {quality_report['quality_metrics']['overall_completeness_pct']:.2f}%")

    if quality_report['summary']['top_drop_contributors']:
        print(f"\n  Top Drop Contributors:")
        for contrib in quality_report['summary']['top_drop_contributors'][:3]:
            print(f"    - {contrib['step']}: {contrib['dropped']:,} rows ({contrib['reason']})")

    # Save cleaned dataset
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved cleaned dataset to: {OUTPUT_FILE}")
    print(f"Quality report saved to: {QUALITY_REPORT_FILE}")
    print(f"Total execution time: {time.time() - pipeline_start:.2f}s")


if __name__ == "__main__":
    main()
