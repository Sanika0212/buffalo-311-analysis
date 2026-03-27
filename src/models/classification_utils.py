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

import json
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def build_preprocessor(
    feature_columns: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build the shared preprocessing pipeline for both classifiers."""
    numeric_features = [col for col in feature_columns if col in {"year", "month", "hour"}]
    categorical_features = [col for col in feature_columns if col not in numeric_features]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=numeric_steps),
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


def build_model_pipeline(
    feature_columns: list[str],
    estimator,
    scale_numeric: bool = False,
) -> Pipeline:
    """Create a reusable preprocessing + classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns, scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )


def compute_permutation_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_true: np.ndarray,
) -> pd.Series:
    """Measure importance on raw input features so all classifiers are comparable."""
    sample_X = X_test
    sample_y = y_true

    if len(X_test) > 1_500:
        sample_idx = np.linspace(0, len(X_test) - 1, 1_500, dtype=int)
        sample_X = X_test.iloc[sample_idx].copy()
        sample_y = y_true[sample_idx]

    importance = permutation_importance(
        pipeline,
        sample_X,
        sample_y,
        scoring="f1_macro",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    return (
        pd.Series(importance.importances_mean, index=sample_X.columns)
        .fillna(0.0)
        .sort_values(ascending=False)
    )


def save_tuning_results(search: RandomizedSearchCV, output_stem: str) -> None:
    """Persist the top search results for the report appendix."""
    results = pd.DataFrame(search.cv_results_)
    columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "std_fit_time",
        "params",
    ]
    available = [col for col in columns if col in results.columns]
    summary = results[available].sort_values("rank_test_score").head(10)

    output_path = OUTPUT_DIR / f"{output_stem}_tuning_results.csv"
    summary.to_csv(output_path, index=False)
    print(f"Tuning results saved → {output_path}")


def save_classification_report_csv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_stem: str,
) -> None:
    """Persist per-class precision, recall, and F1 for report tables."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "label"})
    output_path = OUTPUT_DIR / f"{output_stem}_classification_report.csv"
    report_df.to_csv(output_path, index=False)
    print(f"Classification report saved → {output_path}")


def save_bucket_distribution_csv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_stem: str,
) -> None:
    """Persist train/test bucket balance for methodological transparency."""
    frames = []
    for split_name, frame in [("train", train_df), ("test", test_df)]:
        counts = frame["response_time_bucket"].value_counts(dropna=False).reindex(["fast", "medium", "slow"], fill_value=0)
        split_df = counts.rename_axis("bucket").reset_index(name="count")
        split_df["split"] = split_name
        split_df["share"] = split_df["count"] / split_df["count"].sum()
        frames.append(split_df[["split", "bucket", "count", "share"]])

    output_path = OUTPUT_DIR / f"{output_stem}_bucket_distribution.csv"
    pd.concat(frames, ignore_index=True).to_csv(output_path, index=False)
    print(f"Bucket distribution saved → {output_path}")


def save_run_manifest(
    output_stem: str,
    model_name: str,
    metadata: dict[str, object],
    threshold_info: dict[str, float],
    metrics: dict[str, object],
    tuning_details: dict[str, object],
) -> None:
    """Save a compact JSON summary of one completed model run."""
    manifest = {
        "model_name": model_name,
        "source_name": metadata["source_name"],
        "date_column": metadata["date_column"],
        "feature_columns": metadata["feature_columns"],
        "threshold_info": threshold_info,
        "metrics": metrics,
        "tuning_details": tuning_details,
    }
    output_path = OUTPUT_DIR / f"{output_stem}_run_manifest.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Run manifest saved → {output_path}")


def tune_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    tuning_config: dict[str, object] | None,
    output_stem: str,
) -> tuple[Pipeline, dict[str, object]]:
    """Run a lightweight time-aware random search before the final fit."""
    if not tuning_config:
        return pipeline, {
            "tuning_method": "none",
            "cv_splits": 0,
            "tuning_rows": len(X_train),
            "best_cv_score": np.nan,
            "tuning_seconds": 0.0,
            "best_params": "",
        }

    max_train_rows = int(tuning_config.get("max_train_rows", len(X_train)))
    if len(X_train) > max_train_rows:
        X_tune = X_train.iloc[-max_train_rows:].copy()
        y_tune = y_train[-max_train_rows:]
        print(f"Tuning on the most recent {len(X_tune):,} training rows.")
    else:
        X_tune = X_train
        y_tune = y_train

    cv_splits = int(tuning_config.get("cv_splits", 3))
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=tuning_config["param_distributions"],
        n_iter=int(tuning_config.get("n_iter", 8)),
        scoring=str(tuning_config.get("scoring", "f1_macro")),
        cv=TimeSeriesSplit(n_splits=cv_splits),
        n_jobs=1,
        refit=False,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    print(
        f"Running RandomizedSearchCV for {output_stem} "
        f"({search.n_iter} candidates, {cv_splits} time-aware folds)..."
    )
    started = time.perf_counter()
    search.fit(X_tune, y_tune)
    tuning_seconds = time.perf_counter() - started

    save_tuning_results(search, output_stem)
    best_params = json.dumps(search.best_params_, sort_keys=True)
    print(f"Best params → {best_params}")

    return pipeline.set_params(**search.best_params_), {
        "tuning_method": "RandomizedSearchCV",
        "cv_splits": cv_splits,
        "tuning_rows": len(X_tune),
        "best_cv_score": float(search.best_score_),
        "tuning_seconds": tuning_seconds,
        "best_params": best_params,
    }


def save_results_plot(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_stem: str,
    model_name: str,
) -> pd.DataFrame:
    """Save a confusion matrix and top feature-importance chart."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{name}" for name in class_names],
        columns=[f"predicted_{name}" for name in class_names],
    )
    cm_path = OUTPUT_DIR / f"{output_stem}_confusion_matrix.csv"
    cm_df.to_csv(cm_path, index=True)
    print(f"Confusion matrix saved → {cm_path}")

    importances = compute_permutation_importances(pipeline, X_test=X_test, y_true=y_true)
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
    axes[1].set_title(f"{model_name} Top Permutation Importances")
    axes[1].set_xlabel("Mean Macro-F1 Decrease")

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
        "tuning_seconds",
        "total_runtime_seconds",
        "tuning_method",
        "cv_splits",
        "tuning_rows",
        "best_cv_score",
        "best_params",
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
    save_comparison_plot(comparison)


def save_comparison_plot(comparison: pd.DataFrame) -> None:
    """Create a report-friendly side-by-side model comparison figure."""
    plot_df = comparison.copy()
    if "macro_f1" in plot_df.columns:
        plot_df = plot_df.sort_values("macro_f1", ascending=False).reset_index(drop=True)

    runtime_col = (
        "total_runtime_seconds"
        if "total_runtime_seconds" in plot_df.columns
        else "fit_seconds"
    )
    metric_names = ["accuracy", "macro_f1", "balanced_accuracy"]
    metric_labels = {
        "accuracy": "Accuracy",
        "macro_f1": "Macro F1",
        "balanced_accuracy": "Balanced Acc",
    }
    available_metrics = [metric for metric in metric_names if metric in plot_df.columns]
    metric_frame = (
        plot_df[["model", *available_metrics]]
        .melt(id_vars="model", var_name="metric", value_name="score")
        .replace({"metric": metric_labels})
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.8),
        gridspec_kw={"width_ratios": [1.7, 1]},
    )

    sns.barplot(
        data=metric_frame,
        x="model",
        y="score",
        hue="metric",
        palette=["#1F4E79", "#D97A2B", "#4E9F71"][: len(available_metrics)],
        ax=axes[0],
    )
    axes[0].set_title("Classification Quality Comparison")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, max(0.7, metric_frame["score"].max() * 1.12))
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=2, fontsize=8)

    runtime_colors = ["#2C5F8A" if model != "XGBoost" else "#B14A3B" for model in plot_df["model"]]
    runtime_bars = axes[1].bar(
        plot_df["model"],
        plot_df[runtime_col],
        color=runtime_colors,
    )
    axes[1].set_title("Runtime Comparison")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Seconds")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].bar_label(runtime_bars, fmt="%.2f", padding=3, fontsize=8)

    fig.suptitle("Buffalo 311 Response-Time Classifier Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    output_path = OUTPUT_DIR / "classification_model_comparison.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison plot saved → {output_path}")


def train_and_save_classifier(
    model_name: str,
    estimator,
    output_stem: str,
    citation: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    tuning_config: dict[str, object] | None = None,
    scale_numeric: bool = False,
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
    save_bucket_distribution_csv(train_df=train_df, test_df=test_df, output_stem=output_stem)

    pipeline = build_model_pipeline(
        feature_columns=feature_columns,
        estimator=estimator,
        scale_numeric=scale_numeric,
    )
    pipeline, tuning_details = tune_pipeline(
        pipeline=pipeline,
        X_train=X_train,
        y_train=y_train,
        tuning_config=tuning_config,
        output_stem=output_stem,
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
        "tuning_seconds": tuning_details["tuning_seconds"],
        "total_runtime_seconds": fit_seconds + tuning_details["tuning_seconds"],
        "tuning_method": tuning_details["tuning_method"],
        "cv_splits": tuning_details["cv_splits"],
        "tuning_rows": tuning_details["tuning_rows"],
        "best_cv_score": tuning_details["best_cv_score"],
        "best_params": tuning_details["best_params"],
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "source_name": metadata["source_name"],
        "citation": citation,
        **threshold_info,
    }

    save_results_plot(
        pipeline=pipeline,
        X_test=X_test,
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        output_stem=output_stem,
        model_name=model_name,
    )
    save_classification_report_csv(
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        output_stem=output_stem,
    )

    model_path = MODEL_DIR / f"{output_stem}_model.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(
            {
                "pipeline": pipeline,
                "metrics": metrics,
                "feature_columns": feature_columns,
                "class_names": class_names,
                "tuning_details": tuning_details,
            },
            handle,
        )
    print(f"Model saved → {model_path}")

    metrics_df = pd.DataFrame([metrics])
    metrics_path = OUTPUT_DIR / f"{output_stem}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Metrics saved → {metrics_path}")

    save_run_manifest(
        output_stem=output_stem,
        model_name=model_name,
        metadata=metadata,
        threshold_info=threshold_info,
        metrics=metrics,
        tuning_details=tuning_details,
    )

    update_comparison_table()
    return metrics
