"""
data_collection.py
Downloads and merges Buffalo 311 service request datasets.
Sources:
  - 311 Service Requests (July 2008 – May 2024)
  - 311 Service Requests (May 2024 – Present)
"""

import os
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

FILE_OLD = os.path.join(RAW_DIR, "311_requests_2008_2024.csv")
FILE_NEW = os.path.join(RAW_DIR, "311_requests_2024_present.csv")
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "311_merged.csv")


def load_datasets():
    """Load both raw CSV files and return as DataFrames."""
    print("Loading old dataset (2008–2024)...")
    if not os.path.exists(FILE_OLD):
        raise FileNotFoundError(
            f"Missing: {FILE_OLD}\n"
            "Download from: https://data.buffalony.gov/api/views/whkc-e5vr/rows.csv?accessType=DOWNLOAD"
        )
    df_old = pd.read_csv(FILE_OLD, low_memory=False)
    print(f"  Loaded {len(df_old):,} rows, {len(df_old.columns)} columns")

    print("Loading new dataset (May 2024–present)...")
    if not os.path.exists(FILE_NEW):
        raise FileNotFoundError(
            f"Missing: {FILE_NEW}\n"
            "Download from: https://data.buffalony.gov/api/views/3tj7-3tdz/rows.csv?accessType=DOWNLOAD"
        )
    df_new = pd.read_csv(FILE_NEW, low_memory=False)
    print(f"  Loaded {len(df_new):,} rows, {len(df_new.columns)} columns")

    return df_old, df_new


def inspect_schemas(df_old, df_new):
    """Print column comparison between datasets."""
    cols_old = set(df_old.columns)
    cols_new = set(df_new.columns)

    print("\n── Schema Comparison ──")
    print(f"Old dataset columns ({len(cols_old)}): {sorted(cols_old)}")
    print(f"New dataset columns ({len(cols_new)}): {sorted(cols_new)}")
    print(f"Common columns: {sorted(cols_old & cols_new)}")
    print(f"Only in old: {sorted(cols_old - cols_new)}")
    print(f"Only in new: {sorted(cols_new - cols_old)}")


def merge_datasets(df_old, df_new):
    """
    Merge datasets on common columns.
    Handles schema differences between old and new 311 systems.
    """
    common_cols = sorted(set(df_old.columns) & set(df_new.columns))

    if not common_cols:
        print("WARNING: No common columns found. Concatenating with all columns (NaN fill).")
        df_merged = pd.concat([df_old, df_new], ignore_index=True)
    else:
        print(f"\nMerging on {len(common_cols)} common columns...")
        # Add source tag before merging
        df_old = df_old.copy()
        df_new = df_new.copy()
        df_old["_source"] = "2008-2024"
        df_new["_source"] = "2024-present"

        df_merged = pd.concat([df_old, df_new], ignore_index=True)

    print(f"Merged dataset: {len(df_merged):,} rows, {len(df_merged.columns)} columns")
    return df_merged


def save_merged(df_merged):
    """Save merged dataset to processed directory."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_merged.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved merged dataset to: {OUTPUT_FILE}")


def main():
    print("=" * 60)
    print("BUFFALO 311 — DATA COLLECTION & MERGING")
    print("=" * 60)

    df_old, df_new = load_datasets()
    inspect_schemas(df_old, df_new)
    df_merged = merge_datasets(df_old, df_new)
    save_merged(df_merged)

    print("\n── Quick Summary ──")
    print(df_merged.info())
    print(f"\nDone! Total records: {len(df_merged):,}")


if __name__ == "__main__":
    main()
