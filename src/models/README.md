# Classification Workflow

This note covers the Phase 2 classification workflow used for Sanika's Buffalo 311 deliverables.

## Scripts

- `train_rf.py`: tuned Random Forest classifier for response-time buckets
- `train_xgboost.py`: tuned XGBoost classifier for response-time buckets
- `train_knn_baseline.py`: tuned KNN comparison baseline using the same target and split
- `train_classification_suite.py`: runs the three scripts above in sequence
- `verify_classification_outputs.py`: checks that all report-facing artifacts exist and match expectations

## Standard Run

```bash
python src/models/train_classification_suite.py
python src/models/verify_classification_outputs.py
```

## Faster Iteration Run

```bash
python src/models/train_classification_suite.py --max-rows 50000 --tuning-iter 3
python src/models/verify_classification_outputs.py
```

## Shared Modeling Choices

- Target: `fast`, `medium`, `slow` response-time buckets
- Split strategy: chronological 80/20 train/test split
- Tuning: `RandomizedSearchCV` with `TimeSeriesSplit(n_splits=3)`
- Core features: time fields, request type, neighborhood, council district, status, department/subject

## Key Outputs

Each classifier writes:

- `*_metrics.csv`
- `*_classification_report.csv`
- `*_confusion_matrix.csv`
- `*_bucket_distribution.csv`
- `*_feature_importance.csv`
- `*_tuning_results.csv`
- `*_run_manifest.json`
- `*_results.png`
- `models/*_model.pkl`

Shared comparison output:

- `outputs/classification_model_comparison.csv`
- `outputs/classification_model_comparison.png`

Report-ready writeup:

- `report/sanika_phase2_writeup.md`
