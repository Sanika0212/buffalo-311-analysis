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

import sys

from classification_utils import RANDOM_STATE, train_and_save_classifier

try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: xgboost not installed. Run: pip install xgboost")
    sys.exit(1)


def main() -> dict[str, object]:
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
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    metrics = train_and_save_classifier(
        model_name="XGBoost",
        estimator=estimator,
        output_stem="xgboost",
        citation="Chen & Guestrin (2016) XGBoost",
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
