"""
Shared utilities for Sanika's Phase 2 classification models.

These helpers standardize how the Random Forest and XGBoost scripts:
1. load Buffalo 311 data from local CSVs or the open data portal,
2. engineer the common temporal/location features from the task plan,
3. perform a chronological 80/20 split,
4. bucket response time into fast/medium/slow classes for classification,
5. save metrics, plots, and model artifacts in a consistent format.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
DEFAULT_MAX_ROWS = 200_000

BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

LOCAL_DATA_CANDIDATES = [
    DATA_DIR / "processed" / "311_cleaned.csv",
    DATA_DIR / "processed" / "311_merged.csv",
]

REMOTE_DATASETS = {
    "historical": "https://data.buffalony.gov/api/views/whkc-e5vr/rows.csv?accessType=DOWNLOAD",
    "current": "https://data.buffalony.gov/api/views/3tj7-3tdz/rows.csv?accessType=DOWNLOAD",
}


def find_column(
    df: pd.DataFrame,
    exact: list[str] | None = None,
    keywords: list[str] | None = None,
) -> str | None:
    """Find the first column matching exact names or keyword fragments."""
    exact = exact or []
    keywords = keywords or []

    lowered = {col.lower(): col for col in df.columns}
    for name in exact:
        match = lowered.get(name.lower())
        if match:
            return match

    for col in df.columns:
        col_lower = col.lower()
        if keywords and all(word in col_lower for word in keywords):
            return col

    for col in df.columns:
        col_lower = col.lower()
        if keywords and any(word in col_lower for word in keywords):
            return col

    return None


def keep_relevant_column(name: str) -> bool:
    """Select only the columns needed for Sanika's models."""
    lowered = name.lower()
    keywords = [
        "case",
        "open",
        "created",
        "close",
        "closed",
        "resolved",
        "response",
        "status",
        "type",
        "subject",
        "reason",
        "neighborhood",
        "council",
        "district",
        "department",
    ]
    return any(word in lowered for word in keywords)


def _read_csv(path_or_url: str | Path) -> pd.DataFrame:
    """Read one CSV while keeping only relevant columns."""
    return pd.read_csv(
        path_or_url,
        low_memory=False,
        usecols=lambda col: keep_relevant_column(col),
    )


def load_source_dataframe(max_rows: int = DEFAULT_MAX_ROWS) -> tuple[pd.DataFrame, str]:
    """
    Load Buffalo 311 data.

    Priority:
    1. Cleaned local dataset
    2. Merged local dataset
    3. Raw local CSVs
    4. Direct CSV download from the Buffalo Open Data Portal
    """
    for path in LOCAL_DATA_CANDIDATES:
        if path.exists():
            df = _read_csv(path)
            print(f"Loading local dataset: {path.relative_to(BASE_DIR)}")
            return trim_dataset(df, max_rows=max_rows), str(path.relative_to(BASE_DIR))

    raw_files = sorted((DATA_DIR / "raw").glob("buffalo_311*.csv"))
    if raw_files:
        print(f"Loading {len(raw_files)} local raw CSV file(s)...")
        frames = [_read_csv(path) for path in raw_files]
        df = pd.concat(frames, ignore_index=True, sort=False)
        return trim_dataset(df, max_rows=max_rows), "data/raw/*.csv"

    print("No local CSVs found. Downloading relevant columns from Buffalo Open Data...")
    try:
        frames = [_read_csv(url) for url in REMOTE_DATASETS.values()]
    except Exception as exc:
        raise RuntimeError(
            "No local data found and the Buffalo Open Data download failed. "
            "Run src/data_collection.py and src/data_cleaning.py, or retry "
            "with internet connectivity."
        ) from exc

    df = pd.concat(frames, ignore_index=True, sort=False)
    return trim_dataset(df, max_rows=max_rows), "Buffalo Open Data Portal"


def trim_dataset(df: pd.DataFrame, max_rows: int = DEFAULT_MAX_ROWS) -> pd.DataFrame:
    """Keep the most recent rows when the dataset is too large for quick iteration."""
    if len(df) <= max_rows:
        return df

    primary_date = (
        find_column(df, exact=["open_date"], keywords=["open"])
        or find_column(df, exact=["createddate"], keywords=["created"])
    )

    if primary_date:
        ordered = df.copy()
        ordered[primary_date] = pd.to_datetime(ordered[primary_date], errors="coerce")
        ordered = ordered.sort_values(primary_date, na_position="last")
        trimmed = ordered.tail(max_rows).reset_index(drop=True)
        print(f"Trimmed dataset to most recent {len(trimmed):,} rows for faster training.")
        return trimmed

    trimmed = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"Randomly sampled {len(trimmed):,} rows for faster training.")
    return trimmed


def prepare_classification_dataframe(
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Build the shared modeling dataframe for Random Forest and XGBoost.

    Target:
    - response_time_bucket: fast / medium / slow

    Features from the task plan:
    - month
    - day_of_week
    - hour
    - neighborhood
    - request type
    - council district
    """
    df, source_name = load_source_dataframe(max_rows=max_rows)

    open_col = (
        find_column(df, exact=["open_date"], keywords=["open"])
        or find_column(df, exact=["createddate"], keywords=["created"])
    )
    close_col = (
        find_column(df, exact=["closed_date", "closeddate"], keywords=["close"])
        or find_column(df, keywords=["resolved"])
    )
    type_col = find_column(
        df,
        exact=["Type", "Request Type", "Service Request Type", "type", "subject"],
        keywords=["type"],
    )
    neighborhood_col = find_column(df, exact=["Neighborhood", "neighborhood"], keywords=["neighborhood"])
    council_col = find_column(
        df,
        exact=["Council District", "council_district", "councildistrict"],
        keywords=["council", "district"],
    )
    status_col = find_column(df, exact=["Status", "status"], keywords=["status"])
    department_col = (
        find_column(df, exact=["Subject", "subject", "Department", "department"], keywords=["subject"])
        or find_column(df, keywords=["department"])
    )

    if open_col is None or close_col is None:
        raise RuntimeError(
            "Could not identify open/close date columns required to compute "
            "response time for classification."
        )
    if type_col is None:
        raise RuntimeError("Could not identify a request-type column for classification features.")

    df = df.copy()
    df[open_col] = pd.to_datetime(df[open_col], errors="coerce")
    df[close_col] = pd.to_datetime(df[close_col], errors="coerce")
    df["response_time_hours"] = (df[close_col] - df[open_col]).dt.total_seconds() / 3600

    df = df.dropna(subset=[open_col, "response_time_hours"]).copy()
    df = df[df["response_time_hours"] >= 0].copy()

    df["year"] = df[open_col].dt.year
    df["month"] = df[open_col].dt.month
    df["day_of_week"] = df[open_col].dt.day_name()
    df["hour"] = df[open_col].dt.hour

    feature_columns = ["year", "month", "day_of_week", "hour", type_col]
    for column in [neighborhood_col, council_col, status_col, department_col]:
        if column and column not in feature_columns:
            feature_columns.append(column)

    model_df = df[[open_col, "response_time_hours", *feature_columns]].copy()
    model_df = model_df.sort_values(open_col).reset_index(drop=True)

    if len(model_df) < 500:
        raise RuntimeError(
            "Not enough usable rows remained after preprocessing. "
            "Run src/data_collection.py and src/data_cleaning.py first, or "
            "retry with a larger/local dataset."
        )

    metadata = {
        "source_name": source_name,
        "date_column": open_col,
        "feature_columns": feature_columns,
        "type_column": type_col,
        "neighborhood_column": neighborhood_col,
        "council_column": council_col,
        "status_column": status_col,
        "department_column": department_col,
    }
    return model_df, metadata


def split_and_bucket(
    model_df: pd.DataFrame,
    date_column: str,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Create a chronological split and response-time buckets from train tertiles."""
    split_index = int(len(model_df) * (1 - test_fraction))
    split_index = min(max(split_index, 1), len(model_df) - 1)

    train_df = model_df.iloc[:split_index].copy()
    test_df = model_df.iloc[split_index:].copy()

    q1, q2 = train_df["response_time_hours"].quantile([1 / 3, 2 / 3]).tolist()
    if q1 == q2:
        q1, q2 = train_df["response_time_hours"].quantile([0.25, 0.75]).tolist()

    bins = [-np.inf, q1, q2, np.inf]
    labels = ["fast", "medium", "slow"]
    category_dtype = pd.CategoricalDtype(categories=labels, ordered=True)

    for frame in (train_df, test_df):
        frame["response_time_bucket"] = pd.cut(
            frame["response_time_hours"],
            bins=bins,
            labels=labels,
            include_lowest=True,
        ).astype(category_dtype)
        frame["target_code"] = frame["response_time_bucket"].cat.codes

    threshold_info = {
        "fast_max_hours": float(q1),
        "medium_max_hours": float(q2),
        "train_start": str(train_df[date_column].min().date()),
        "train_end": str(train_df[date_column].max().date()),
        "test_start": str(test_df[date_column].min().date()),
        "test_end": str(test_df[date_column].max().date()),
    }
    return train_df, test_df, threshold_info


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Build the shared preprocessing pipeline for both classifiers."""
    numeric_features = [col for col in feature_columns if col in {"year", "month", "hour"}]
    categorical_features = [col for col in feature_columns if col not in numeric_features]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def save_results_plot(
    pipeline: Pipeline,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_stem: str,
    model_name: str,
) -> pd.DataFrame:
    """Save a confusion matrix and top feature-importance chart."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    model = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    top_importances = importances.head(15).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{model_name} Confusion Matrix")
    axes[0].set_xlabel("Predicted Bucket")
    axes[0].set_ylabel("Actual Bucket")

    axes[1].barh(top_importances.index, top_importances.values, color="#2C5F8A")
    axes[1].set_title(f"{model_name} Top Feature Importances")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plot_path = OUTPUT_DIR / f"{output_stem}_results.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    importance_df = (
        importances.rename("importance")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    importance_df.to_csv(OUTPUT_DIR / f"{output_stem}_feature_importance.csv", index=False)
    print(f"Results plot saved → {plot_path}")
    print(f"Feature importances saved → {OUTPUT_DIR / f'{output_stem}_feature_importance.csv'}")
    return importance_df


def update_comparison_table() -> None:
    """Refresh the shared comparison CSV using any available classification metrics."""
    metrics_files = [
        OUTPUT_DIR / "rf_metrics.csv",
        OUTPUT_DIR / "xgboost_metrics.csv",
        OUTPUT_DIR / "knn_metrics.csv",
    ]

    rows = []
    for path in metrics_files:
        if path.exists():
            rows.append(pd.read_csv(path))

    if not rows:
        return

    comparison = pd.concat(rows, ignore_index=True, sort=False)
    preferred_order = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "balanced_accuracy",
        "fit_seconds",
        "train_rows",
        "test_rows",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
    ]
    ordered_cols = [col for col in preferred_order if col in comparison.columns]
    remaining_cols = [col for col in comparison.columns if col not in ordered_cols]
    comparison = comparison[ordered_cols + remaining_cols]

    output_path = OUTPUT_DIR / "classification_model_comparison.csv"
    comparison.to_csv(output_path, index=False)
    print(f"Comparison table updated → {output_path}")


def train_and_save_classifier(
    model_name: str,
    estimator,
    output_stem: str,
    citation: str,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, object]:
    """Train, evaluate, plot, and serialize a classification model."""
    model_df, metadata = prepare_classification_dataframe(max_rows=max_rows)
    train_df, test_df, threshold_info = split_and_bucket(model_df, metadata["date_column"])

    print(f"\nSource: {metadata['source_name']}")
    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    print(
        "Response-time buckets (hours): "
        f"fast <= {threshold_info['fast_max_hours']:.1f}, "
        f"medium <= {threshold_info['medium_max_hours']:.1f}, "
        "slow > medium"
    )

    feature_columns = metadata["feature_columns"]
    class_names = ["fast", "medium", "slow"]

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df["target_code"].to_numpy()
    y_test = test_df["target_code"].to_numpy()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns)),
            ("classifier", estimator),
        ]
    )

    print(f"Fitting {model_name}...")
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    y_pred = pipeline.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "fit_seconds": fit_seconds,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "source_name": metadata["source_name"],
        "citation": citation,
        **threshold_info,
    }

    save_results_plot(
        pipeline=pipeline,
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        output_stem=output_stem,
        model_name=model_name,
    )

    model_path = MODEL_DIR / f"{output_stem}_model.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(
            {
                "pipeline": pipeline,
                "metrics": metrics,
                "feature_columns": feature_columns,
                "class_names": class_names,
            },
            handle,
        )
    print(f"Model saved → {model_path}")

    metrics_df = pd.DataFrame([metrics])
    metrics_path = OUTPUT_DIR / f"{output_stem}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Metrics saved → {metrics_path}")

    update_comparison_table()
    return metrics
