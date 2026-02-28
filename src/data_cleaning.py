"""
data_cleaning.py
Cleaning pipeline for Buffalo 311 service request data.
Implements 10+ distinct cleaning operations, each documented with rationale.
"""

import os
import time
import functools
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
         Addresses may have inconsistent formatting.
    HOW: Filter lat/lon to Buffalo bounding box; standardize address formatting.
    """
    # Buffalo approximate bounding box (expanded to include greater Buffalo area)
    BUFFALO_LAT = (42.80, 43.05)
    BUFFALO_LON = (-78.95, -78.70)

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


def main():
    print("=" * 60)
    print("BUFFALO 311 — DATA CLEANING PIPELINE")
    print("=" * 60)

    pipeline_start = time.time()

    df = load_data()
    initial_rows = len(df)

    print("\n── Running cleaning operations ──\n")

    # Define cleaning steps with names for progress tracking
    cleaning_steps = [
        ("Remove exact duplicates", clean_01_remove_exact_duplicates),
        ("Parse datetime columns", clean_02_parse_datetime_columns),
        ("Drop high-null columns", clean_03_drop_high_null_columns),
        ("Standardize text columns", clean_04_standardize_text_columns),
        ("Handle missing critical fields", clean_05_handle_missing_critical_fields),
        ("Remove invalid dates", clean_06_remove_invalid_dates),
        ("Engineer response time", clean_07_engineer_response_time),
        ("Extract temporal features", clean_08_extract_temporal_features),
        ("Standardize location", clean_09_standardize_location),
        ("Remove test records", clean_10_remove_test_records),
        ("Normalize status", clean_11_handle_status_normalization),
        ("Validate zipcode", clean_12_validate_zipcode),
        ("Remove duplicate case ref (1)", clean_13_remove_duplicate_case_reference),
        ("Remove duplicate case ref (2)", clean_14_remove_duplicate_case_reference),
        ("Standardize address", clean_15_standardize_address),
    ]

    # Run cleaning steps with tqdm progress bar and timing
    step_times = []
    for step_name, step_func in tqdm(cleaning_steps, desc="Cleaning Progress", unit="step"):
        step_start = time.time()
        df = step_func(df)
        step_elapsed = time.time() - step_start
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
    else:
        print("No exact duplicate rows remaining.")

    if "response_time_hours" in df.columns:
        negative_rt = (df["response_time_hours"] < 0).sum()
        print(f"Negative response times remaining: {negative_rt}")

    # Save cleaned dataset
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved cleaned dataset to: {OUTPUT_FILE}")
    print(f"Total execution time: {time.time() - pipeline_start:.2f}s")


if __name__ == "__main__":
    main()
