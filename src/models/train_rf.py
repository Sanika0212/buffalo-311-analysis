"""
train_rf.py
Random Forest classification for Buffalo 311 response-time buckets.

Use Cases:
- UC3: identify which request contexts are more likely to become operational hotspots
- UC4: flag likely slow-resolution requests for service-accountability review

Target:
- fast / medium / slow response-time buckets derived from chronological
  training-set tertiles

Citation:
Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
"""

from __future__ import annotations

import argparse

from sklearn.ensemble import RandomForestClassifier

from classification_utils import DEFAULT_MAX_ROWS, RANDOM_STATE, train_and_save_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Random Forest Buffalo 311 classifier.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on rows used for training.")
    parser.add_argument("--tuning-iter", type=int, default=None, help="Optional override for RandomizedSearchCV iterations.")
    return parser.parse_args()


def main() -> dict[str, object]:
    args = parse_args()
    print("=" * 60)
    print("Random Forest — Buffalo 311 Response-Time Classification")
    print("=" * 60)

    estimator = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_split=20,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    tuning_config = {
        "param_distributions": {
            "classifier__n_estimators": [200, 300, 400, 500],
            "classifier__max_depth": [10, 14, 18, 24, None],
            "classifier__min_samples_split": [2, 5, 10, 20],
            "classifier__min_samples_leaf": [1, 2, 4, 8],
            "classifier__max_features": ["sqrt", "log2", 0.7],
            "classifier__class_weight": ["balanced", "balanced_subsample", None],
        },
        "n_iter": 10,
        "cv_splits": 3,
        "scoring": "f1_macro",
        "max_train_rows": 25_000,
    }
    if args.tuning_iter is not None:
        tuning_config["n_iter"] = args.tuning_iter

    metrics = train_and_save_classifier(
        model_name="Random Forest",
        estimator=estimator,
        output_stem="rf",
        citation="Breiman (2001) Random Forests",
        max_rows=args.max_rows if args.max_rows is not None else DEFAULT_MAX_ROWS,
        tuning_config=tuning_config,
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
