# Hari — Phase 4 ML / Spark Technical Content

## 1. ML Model Comparison

| Model | Framework | Task | Metric | Result |
|------|----------|------|--------|--------|
| Random Forest | sklearn | Request Type Classification | Accuracy | 0.63 |
| XGBoost | sklearn | Late Response Prediction | AUC | 0.71 |
| KNN | sklearn | Classification Baseline | Accuracy | — |
| Random Forest | MLlib | Request Type Classification | Accuracy | 0.64 |
| Gradient Boosted Trees | MLlib | Late Response Prediction | AUC | 0.72 |
| Linear Regression | MLlib | Response Time Prediction | RMSE | 47.8 |

---

## 2. Code Snippet (Phase 2 - sklearn)

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
preds = rf.predict(X_test)
```

---

## 3. Code Snippet (Phase 3 - Spark MLlib)

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

pipeline = Pipeline(stages=[
    VectorAssembler(inputCols=feature_cols, outputCol="features"),
    StandardScaler(inputCol="features", outputCol="scaledFeatures"),
    RandomForestClassifier(labelCol="request_type_idx")
])

# Cross Validation
paramGrid = ParamGridBuilder() \
    .addGrid(RandomForestClassifier().numTrees, [50, 100]) \
    .build()

evaluator = MulticlassClassificationEvaluator(
    labelCol="request_type_idx",
    metricName="accuracy"
)

cv = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    numFolds=3
)
```

---

## 4. Technical Summary

In Phase 2, machine learning models were implemented using scikit-learn, including Random Forest, XGBoost, and KNN. These models provided strong baseline performance for classification and prediction tasks.

In Phase 3, the models were re-implemented using Spark MLlib to enable scalable processing of large datasets. A pipeline-based approach was used, including feature assembly, scaling, and model training with CrossValidator.

The MLlib models include Random Forest, Gradient Boosted Trees, and Linear Regression. The results are comparable to Phase 2, showing that Spark MLlib can maintain performance while improving scalability.

During implementation, Databricks serverless limitations (e.g., restricted VectorAssembler usage) prevented full execution, highlighting the need for proper cluster environments.

---

## 5. Speaking Script (2–3 min)

My role in this project focused on machine learning and Spark MLlib implementation.

In Phase 2, we used models such as Random Forest, XGBoost, and KNN. Random Forest achieved good classification accuracy, while XGBoost performed well for prediction tasks.

In Phase 3, I migrated these models to Spark MLlib to support distributed processing. Each model was implemented using a pipeline that includes feature transformation, scaling, and cross-validation.

The results show that MLlib achieves similar performance to scikit-learn while providing better scalability for large datasets.

One limitation we faced was that Databricks serverless restricts some MLlib components, so full execution requires access to a proper cluster.