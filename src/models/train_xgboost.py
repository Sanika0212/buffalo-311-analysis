"""
train_xgboost.py
XGBoost classification for Buffalo 311 response-time buckets.

Use Cases:
- UC1: estimate service-speed bands to support staffing and resource allocation
- UC2: surface patterns linked to slower service outcomes across request contexts

Target:
- fast / medium / slow response-time buckets derived from chronological
  training-set tertiles

Citation:
Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
Proceedings of KDD '16.
"""

from __future__ import annotations

import argparse
import sys

from classification_utils import DEFAULT_MAX_ROWS, RANDOM_STATE, train_and_save_classifier

try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: xgboost not installed. Run: pip install xgboost")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the XGBoost Buffalo 311 classifier.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on rows used for training.")
    parser.add_argument("--tuning-iter", type=int, default=None, help="Optional override for RandomizedSearchCV iterations.")
    return parser.parse_args()


def main() -> dict[str, object]:
    args = parse_args()
    print("=" * 60)
    print("XGBoost — Buffalo 311 Response-Time Classification")
    print("=" * 60)

    estimator = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=350,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    tuning_config = {
        "param_distributions": {
            "classifier__n_estimators": [200, 300, 350, 450],
            "classifier__max_depth": [4, 6, 8],
            "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "classifier__subsample": [0.7, 0.85, 1.0],
            "classifier__colsample_bytree": [0.7, 0.85, 1.0],
            "classifier__min_child_weight": [1, 3, 5],
            "classifier__reg_lambda": [0.5, 1.0, 2.0],
            "classifier__gamma": [0.0, 0.1, 0.3],
        },
        "n_iter": 10,
        "cv_splits": 3,
        "scoring": "f1_macro",
        "max_train_rows": 20_000,
    }
    if args.tuning_iter is not None:
        tuning_config["n_iter"] = args.tuning_iter

    metrics = train_and_save_classifier(
        model_name="XGBoost",
        estimator=estimator,
        output_stem="xgboost",
        citation="Chen & Guestrin (2016) XGBoost",
        max_rows=args.max_rows if args.max_rows is not None else DEFAULT_MAX_ROWS,
        tuning_config=tuning_config,
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
