"""
train_knn_baseline.py
K-nearest neighbors baseline for Buffalo 311 response-time buckets.

Purpose:
- provide a third classification model for Sanika's Phase 2 comparison table
- keep the target, feature set, and temporal split aligned with the RF/XGBoost runs

Citation:
Cover, T. & Hart, P. (1967). Nearest neighbor pattern classification.
IEEE Transactions on Information Theory, 13(1), 21-27.
"""

from __future__ import annotations

import argparse

from sklearn.neighbors import KNeighborsClassifier

from classification_utils import DEFAULT_MAX_ROWS, train_and_save_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the KNN baseline Buffalo 311 classifier.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on rows used for training.")
    parser.add_argument("--tuning-iter", type=int, default=None, help="Optional override for RandomizedSearchCV iterations.")
    return parser.parse_args()


def main() -> dict[str, object]:
    args = parse_args()
    print("=" * 60)
    print("KNN Baseline — Buffalo 311 Response-Time Classification")
    print("=" * 60)

    estimator = KNeighborsClassifier(
        n_neighbors=21,
        weights="distance",
        p=2,
        leaf_size=30,
        n_jobs=-1,
    )
    tuning_config = {
        "param_distributions": {
            "classifier__n_neighbors": [5, 11, 21, 31, 41],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
            "classifier__leaf_size": [20, 30, 40],
        },
        "n_iter": 8,
        "cv_splits": 3,
        "scoring": "f1_macro",
        "max_train_rows": 15_000,
    }
    if args.tuning_iter is not None:
        tuning_config["n_iter"] = args.tuning_iter

    metrics = train_and_save_classifier(
        model_name="KNN Baseline",
        estimator=estimator,
        output_stem="knn",
        citation="Cover & Hart (1967) Nearest Neighbor",
        max_rows=args.max_rows if args.max_rows is not None else DEFAULT_MAX_ROWS,
        tuning_config=tuning_config,
        scale_numeric=True,
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
