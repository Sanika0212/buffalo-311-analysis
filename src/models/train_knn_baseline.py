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

from sklearn.neighbors import KNeighborsClassifier

from classification_utils import train_and_save_classifier


def main() -> dict[str, object]:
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

    metrics = train_and_save_classifier(
        model_name="KNN Baseline",
        estimator=estimator,
        output_stem="knn",
        citation="Cover & Hart (1967) Nearest Neighbor",
        tuning_config=tuning_config,
        scale_numeric=True,
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
