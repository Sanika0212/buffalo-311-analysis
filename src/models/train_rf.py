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

from sklearn.ensemble import RandomForestClassifier

from classification_utils import RANDOM_STATE, train_and_save_classifier


def main() -> dict[str, object]:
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

    metrics = train_and_save_classifier(
        model_name="Random Forest",
        estimator=estimator,
        output_stem="rf",
        citation="Breiman (2001) Random Forests",
    )

    print("\nDone.")
    return metrics


if __name__ == "__main__":
    main()
