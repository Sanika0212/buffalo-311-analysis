# Sanika Phase 2 Write-Up Draft

This draft is ready to paste into the shared Google Doc for Sanika's assigned Phase 2 sections. All three comparison models below use the same response-time bucket target, the same feature family, and the same chronological 80/20 split so the metrics are directly comparable.

## Shared Modeling Setup

- Data source used in the executed runs: Buffalo Open Data Portal
- Train window: `2023-09-28` to `2024-03-25`
- Test window: `2024-03-25` to `2024-05-10`
- Target: response-time buckets built from train-set tertiles
- Bucket thresholds: `fast <= 40.4 hours`, `medium <= 165.2 hours`, `slow > 165.2 hours`
- Features: `year`, `month`, `day_of_week`, `hour`, request type, neighborhood, council district, status, department/subject when present
- Tuning method: `RandomizedSearchCV` with `TimeSeriesSplit(n_splits=3)`

## Random Forest

### Why This Algorithm?

Random Forest is a strong baseline for tabular service-request data because it can capture non-linear interactions between request type, timing, and location without heavy feature engineering. It is also easier to explain than boosted ensembles because it averages many decision trees rather than building a deep sequential boosting chain.

### How We Used It

- Script: `src/models/train_rf.py`
- Search space tuned: number of trees, depth, split thresholds, leaf size, feature subsampling, class weighting
- Tuning rows: `25,000` most recent training rows
- Best CV score: `0.592` macro F1
- Best parameters: `n_estimators=400`, `max_depth=24`, `min_samples_split=5`, `min_samples_leaf=4`, `max_features=log2`, `class_weight=balanced_subsample`

### What Happened

| Metric | Value |
|---|---:|
| Accuracy | 0.580 |
| Macro Precision | 0.575 |
| Macro Recall | 0.599 |
| Macro F1 | 0.570 |
| Final fit time | 2.14 s |
| Tuning time | 44.83 s |
| Total runtime | 46.97 s |

Artifacts:
- `outputs/rf_metrics.csv`
- `outputs/rf_tuning_results.csv`
- `outputs/rf_results.png`
- `outputs/rf_feature_importance.csv`
- `models/rf_model.pkl`

### What We Learned

Random Forest performed reliably and produced balanced recall across the three service-speed buckets. It was slightly weaker than XGBoost on the held-out temporal test set, but it remains a strong report candidate because its behavior is easier to explain and its runtime stayed practical.

## XGBoost

### Why This Algorithm?

XGBoost is designed for high-performing tabular prediction and can capture more complex interactions than a bagged-tree baseline. It is a strong fit when the goal is to maximize predictive quality on structured civic-service data with mixed categorical and temporal features.

### How We Used It

- Script: `src/models/train_xgboost.py`
- Search space tuned: number of trees, depth, learning rate, subsampling, column subsampling, regularization, gamma, minimum child weight
- Tuning rows: `20,000` most recent training rows
- Best CV score: `0.601` macro F1
- Best parameters: `n_estimators=300`, `max_depth=8`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=1.0`, `min_child_weight=3`, `reg_lambda=2.0`, `gamma=0.3`

### What Happened

| Metric | Value |
|---|---:|
| Accuracy | 0.609 |
| Macro Precision | 0.603 |
| Macro Recall | 0.618 |
| Macro F1 | 0.588 |
| Final fit time | 2.58 s |
| Tuning time | 58.60 s |
| Total runtime | 61.18 s |

Artifacts:
- `outputs/xgboost_metrics.csv`
- `outputs/xgboost_tuning_results.csv`
- `outputs/xgboost_results.png`
- `outputs/xgboost_feature_importance.csv`
- `models/xgboost_model.pkl`

### What We Learned

XGBoost was the best overall classifier in this comparison. It achieved the highest accuracy, recall, and macro F1, which makes it the strongest candidate if the team wants to emphasize predictive performance over simplicity.

## Algorithm Comparison

### Head-to-Head Summary

| Model | Accuracy | Macro F1 | Total Runtime (s) | Interpretability |
|---|---:|---:|---:|---|
| XGBoost | 0.609 | 0.588 | 61.18 | Medium |
| Random Forest | 0.580 | 0.570 | 46.97 | Medium-High |
| KNN Baseline | 0.535 | 0.537 | 7.23 | Low |

### Comparison Discussion

- XGBoost is the strongest model on predictive quality and should be presented as the best-performing classifier.
- Random Forest is slightly weaker than XGBoost but easier to justify in a report because tree-based reasoning and feature effects are more intuitive.
- KNN is the lightest baseline in total runtime, but it trails both tree-based models in accuracy and macro F1, so it works better as a comparison point than as the final selected classifier.
- Because all three models used the same target definition and the same chronological split, the comparison is fair and directly defensible.

Repo artifacts:
- `outputs/classification_model_comparison.csv`
- `outputs/classification_model_comparison.png`
- `outputs/knn_metrics.csv`
- `outputs/knn_tuning_results.csv`
- `outputs/knn_results.png`
- `models/knn_model.pkl`

## Dead End

The initial idea was to model raw continuous response time directly. That approach was a poor fit because Buffalo 311 resolution times are highly skewed, include very long tails, and are harder to evaluate cleanly as a direct prediction target. Converting the target into balanced service-speed buckets produced a more stable class distribution, clearer metrics, and a stronger comparison across multiple algorithms.

## Reporting Notes

- The executed runs used the live Buffalo Open Data portal because no cleaned Phase 2 CSV is committed in this branch.
- The repo-side outputs are complete for Sanika's sections, but the final submission still requires copying this material into the team Google Doc and doing a formatting pass there.
