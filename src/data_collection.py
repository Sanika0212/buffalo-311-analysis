"""
data_collection.py
Downloads and prepares the Buffalo 311 Service Requests dataset.

Data Source: City of Buffalo Open Data Portal
- Historical (July 2008 - May 2024): https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-July-2008-May-2024-/whkc-e5vr
- Current (May 2024 - Present): https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-May-2024-Present-/3tj7-3tdz

The 311 system is a toll-free number for non-emergency calls to police and city services.
"""

import os
import sys
import requests
import pandas as pd
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Socrata Open Data API endpoints (CSV export)
DATASETS = {
    "historical": {
        "name": "311 Service Requests (July 2008 - May 2024)",
        "id": "whkc-e5vr",
        "url": "https://data.buffalony.gov/api/views/whkc-e5vr/rows.csv?accessType=DOWNLOAD",
        "filename": "buffalo_311_historical.csv"
    },
    "current": {
        "name": "311 Service Requests (May 2024 - Present)",
        "id": "3tj7-3tdz",
        "url": "https://data.buffalony.gov/api/views/3tj7-3tdz/rows.csv?accessType=DOWNLOAD",
        "filename": "buffalo_311_current.csv"
    }
}


def ensure_directories():
    """Create data directories if they don't exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Data directories ready:")
    print(f"  Raw: {RAW_DIR}")
    print(f"  Processed: {PROCESSED_DIR}")


def download_dataset(dataset_key, force=False):
    """
    Download a dataset from the Buffalo Open Data Portal.

    Args:
        dataset_key: Key from DATASETS dict ('historical' or 'current')
        force: If True, re-download even if file exists

    Returns:
        Path to downloaded file
    """
    config = DATASETS[dataset_key]
    output_path = RAW_DIR / config["filename"]

    if output_path.exists() and not force:
        print(f"[{dataset_key}] File already exists: {output_path}")
        print(f"  Size: {output_path.stat().st_size / (1024*1024):.1f} MB")
        return output_path

    print(f"\n[{dataset_key}] Downloading: {config['name']}")
    print(f"  URL: {config['url']}")

    try:
        response = requests.get(config["url"], stream=True, timeout=300)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0

        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = (downloaded / total_size) * 100
                    print(f"\r  Progress: {pct:.1f}% ({downloaded/(1024*1024):.1f} MB)", end="")

        print(f"\n  Saved to: {output_path}")
        print(f"  Size: {output_path.stat().st_size / (1024*1024):.1f} MB")
        return output_path

    except requests.RequestException as e:
        print(f"  ERROR: Download failed - {e}")
        return None


def validate_dataset(filepath):
    """
    Validate downloaded CSV file.

    Returns:
        dict with validation results
    """
    print(f"\n[Validating] {filepath.name}")

    try:
        # Read just the header and a sample
        df_sample = pd.read_csv(filepath, nrows=1000, low_memory=False)
        df_count = sum(1 for _ in open(filepath)) - 1  # Subtract header

        results = {
            "valid": True,
            "rows": df_count,
            "columns": len(df_sample.columns),
            "column_names": list(df_sample.columns),
            "sample_types": df_sample.dtypes.value_counts().to_dict()
        }

        print(f"  Rows: {results['rows']:,}")
        print(f"  Columns: {results['columns']}")
        print(f"  Column types: {results['sample_types']}")

        # Check for required columns
        required_patterns = ["date", "type", "status"]
        found = []
        for pattern in required_patterns:
            matches = [c for c in df_sample.columns if pattern.lower() in c.lower()]
            if matches:
                found.append(f"{pattern}: {matches[0]}")
        print(f"  Key columns found: {', '.join(found)}")

        return results

    except Exception as e:
        print(f"  ERROR: Validation failed - {e}")
        return {"valid": False, "error": str(e)}


def merge_datasets():
    """
    Merge historical and current datasets into a single file.
    Handles potential column name differences and deduplication.

    Returns:
        Path to merged file
    """
    print("\n" + "="*60)
    print("MERGING DATASETS")
    print("="*60)

    files = []
    for key in ["historical", "current"]:
        filepath = RAW_DIR / DATASETS[key]["filename"]
        if filepath.exists():
            files.append((key, filepath))
            print(f"  Found: {filepath.name}")

    if not files:
        print("  ERROR: No datasets found to merge")
        return None

    # Load datasets
    dfs = []
    for key, filepath in files:
        print(f"\n  Loading {key}...")
        df = pd.read_csv(filepath, low_memory=False)
        df["_source"] = key
        print(f"    Rows: {len(df):,}, Columns: {len(df.columns)}")
        dfs.append(df)

    # Concatenate
    print("\n  Concatenating...")
    merged = pd.concat(dfs, ignore_index=True, sort=False)
    print(f"    Combined rows: {len(merged):,}")

    # Remove exact duplicates (potential overlap between datasets)
    before = len(merged)
    # Don't include _source in duplicate check
    dup_cols = [c for c in merged.columns if c != "_source"]
    merged = merged.drop_duplicates(subset=dup_cols, keep="first")
    print(f"    After deduplication: {len(merged):,} (removed {before - len(merged):,})")

    # Save
    output_path = PROCESSED_DIR / "311_merged.csv"
    merged.to_csv(output_path, index=False)
    print(f"\n  Saved merged dataset: {output_path}")
    print(f"  Size: {output_path.stat().st_size / (1024*1024):.1f} MB")

    return output_path


def get_data_summary():
    """Print summary of available data files."""
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)

    for directory, label in [(RAW_DIR, "Raw"), (PROCESSED_DIR, "Processed")]:
        print(f"\n{label} data ({directory}):")
        if directory.exists():
            csv_files = list(directory.glob("*.csv"))
            if csv_files:
                for f in csv_files:
                    size_mb = f.stat().st_size / (1024*1024)
                    print(f"  - {f.name}: {size_mb:.1f} MB")
            else:
                print("  (no CSV files)")
        else:
            print("  (directory does not exist)")


def main():
    """Main data collection pipeline."""
    print("="*60)
    print("BUFFALO 311 DATA COLLECTION")
    print("="*60)

    ensure_directories()

    # Check if raw data already exists
    historical_path = RAW_DIR / "buffalo_311_requests.csv"
    if historical_path.exists():
        print(f"\nFound existing raw data: {historical_path}")
        print(f"Size: {historical_path.stat().st_size / (1024*1024):.1f} MB")

        # Validate it
        validation = validate_dataset(historical_path)

        if validation["valid"] and validation["rows"] >= 50000:
            print(f"\nDataset meets requirements (50k+ rows).")

            # Copy to processed as merged (since we have a single source)
            merged_path = PROCESSED_DIR / "311_merged.csv"
            if not merged_path.exists():
                print(f"\nCopying to processed directory...")
                import shutil
                shutil.copy(historical_path, merged_path)
                print(f"Saved: {merged_path}")

            get_data_summary()
            return

    # Download datasets
    downloaded = []
    for key in DATASETS:
        result = download_dataset(key)
        if result:
            downloaded.append(key)
            validate_dataset(result)

    # Merge if we have multiple datasets
    if len(downloaded) > 1:
        merge_datasets()
    elif len(downloaded) == 1:
        # Single dataset - copy to processed
        src = RAW_DIR / DATASETS[downloaded[0]]["filename"]
        dst = PROCESSED_DIR / "311_merged.csv"
        import shutil
        shutil.copy(src, dst)
        print(f"\nSingle dataset copied to: {dst}")

    get_data_summary()

    print("\n" + "="*60)
    print("DATA COLLECTION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
