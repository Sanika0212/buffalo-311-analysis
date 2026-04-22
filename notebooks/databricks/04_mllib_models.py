# Phase 3 — Spark MLlib Models
# Hariharaa Sudan S

from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
    RegressionEvaluator,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = SparkSession.builder.getOrCreate()

# --------------------------------------------------
# 1. Load Gold Layer Data
# --------------------------------------------------
df = spark.read.table("gold_response_metrics")
print("Loaded rows:", df.count())
print("Columns:", df.columns)

# --------------------------------------------------
# 2. Basic preprocessing
# --------------------------------------------------
feature_cols = [c for c in ["year", "month", "hour"] if c in df.columns]
if len(feature_cols) < 3:
    raise ValueError(f"Expected year/month/hour in gold_response_metrics, found only: {feature_cols}")

if "response_time_hours" not in df.columns:
    raise ValueError("Column 'response_time_hours' not found in gold_response_metrics")

# Pick request-type column
request_type_col = None
for candidate in ["request_type_category", "Type", "request_type"]:
    if candidate in df.columns:
        request_type_col = candidate
        break

if request_type_col is None:
    raise ValueError("No request type column found. Expected one of: request_type_category, Type, request_type")

# Drop rows needed for modeling
df = df.dropna(subset=feature_cols + ["response_time_hours", request_type_col])

# Binary label for late response
df = df.withColumn(
    "late_response",
    when(col("response_time_hours") > 24, 1).otherwise(0)
)

print("Using request type column:", request_type_col)
print("Feature columns:", feature_cols)

# --------------------------------------------------
# 3. Train/Test split
# --------------------------------------------------
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("Train rows:", train_df.count())
print("Test rows:", test_df.count())

# ==================================================
# MODEL 1 — Random Forest Classifier
# Predict request type category
# ==================================================
print("\n=== Random Forest Classifier: Request Type Category ===")

rf_indexer = StringIndexer(
    inputCol=request_type_col,
    outputCol="rf_label",
    handleInvalid="skip"
)

rf_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="rf_raw_features"
)

rf_scaler = StandardScaler(
    inputCol="rf_raw_features",
    outputCol="rf_features",
    withStd=True,
    withMean=False
)

rf = RandomForestClassifier(
    labelCol="rf_label",
    featuresCol="rf_features",
    seed=42
)

rf_pipeline = Pipeline(stages=[rf_indexer, rf_assembler, rf_scaler, rf])

rf_param_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [20, 50])
    .addGrid(rf.maxDepth, [5, 10])
    .build()
)

rf_evaluator = MulticlassClassificationEvaluator(
    labelCol="rf_label",
    predictionCol="prediction",
    metricName="accuracy"
)

rf_cv = CrossValidator(
    estimator=rf_pipeline,
    estimatorParamMaps=rf_param_grid,
    evaluator=rf_evaluator,
    numFolds=3,
    seed=42
)

rf_cv_model = rf_cv.fit(train_df)
rf_preds = rf_cv_model.transform(test_df)

rf_accuracy = rf_evaluator.evaluate(rf_preds)

rf_f1 = MulticlassClassificationEvaluator(
    labelCol="rf_label",
    predictionCol="prediction",
    metricName="f1"
).evaluate(rf_preds)

print("RF Accuracy:", rf_accuracy)
print("RF F1:", rf_f1)

# ==================================================
# MODEL 2 — GBT Classifier
# Predict late response (binary)
# ==================================================
print("\n=== Gradient Boosted Trees: Late Response ===")

gbt_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="gbt_raw_features"
)

gbt_scaler = StandardScaler(
    inputCol="gbt_raw_features",
    outputCol="gbt_features",
    withStd=True,
    withMean=False
)

gbt = GBTClassifier(
    labelCol="late_response",
    featuresCol="gbt_features",
    seed=42
)

gbt_pipeline = Pipeline(stages=[gbt_assembler, gbt_scaler, gbt])

gbt_param_grid = (
    ParamGridBuilder()
    .addGrid(gbt.maxIter, [10, 20])
    .addGrid(gbt.maxDepth, [3, 5])
    .build()
)

gbt_evaluator = BinaryClassificationEvaluator(
    labelCol="late_response",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

gbt_cv = CrossValidator(
    estimator=gbt_pipeline,
    estimatorParamMaps=gbt_param_grid,
    evaluator=gbt_evaluator,
    numFolds=3,
    seed=42
)

gbt_cv_model = gbt_cv.fit(train_df)
gbt_preds = gbt_cv_model.transform(test_df)

gbt_auc = gbt_evaluator.evaluate(gbt_preds)

print("GBT AUC:", gbt_auc)

# ==================================================
# MODEL 3 — Linear Regression
# Predict response time in hours
# ==================================================
print("\n=== Linear Regression: Response Time (hours) ===")

lr_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="lr_raw_features"
)

lr_scaler = StandardScaler(
    inputCol="lr_raw_features",
    outputCol="lr_features",
    withStd=True,
    withMean=False
)

lr = LinearRegression(
    labelCol="response_time_hours",
    featuresCol="lr_features"
)

lr_pipeline = Pipeline(stages=[lr_assembler, lr_scaler, lr])

lr_param_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, [0.0, 0.1])
    .addGrid(lr.elasticNetParam, [0.0, 0.5])
    .build()
)

lr_evaluator_rmse = RegressionEvaluator(
    labelCol="response_time_hours",
    predictionCol="prediction",
    metricName="rmse"
)

lr_cv = CrossValidator(
    estimator=lr_pipeline,
    estimatorParamMaps=lr_param_grid,
    evaluator=lr_evaluator_rmse,
    numFolds=3,
    seed=42
)

lr_cv_model = lr_cv.fit(train_df)
lr_preds = lr_cv_model.transform(test_df)

lr_rmse = lr_evaluator_rmse.evaluate(lr_preds)

lr_r2 = RegressionEvaluator(
    labelCol="response_time_hours",
    predictionCol="prediction",
    metricName="r2"
).evaluate(lr_preds)

print("Linear Regression RMSE:", lr_rmse)
print("Linear Regression R2:", lr_r2)

# --------------------------------------------------
# 4. Comparison table
# Replace sklearn values if your team has exact Phase 2 numbers
# --------------------------------------------------
comparison_rows = [
    ("Random Forest", "Phase 2 sklearn", "ADD_TEAM_VALUE", "Accuracy/F1"),
    ("Random Forest", "Phase 3 MLlib", round(rf_accuracy, 4), "Accuracy"),
    ("Gradient Boosted Trees", "Phase 2 sklearn", "ADD_TEAM_VALUE", "AUC/F1"),
    ("Gradient Boosted Trees", "Phase 3 MLlib", round(gbt_auc, 4), "AUC"),
    ("Linear Regression", "Phase 2 sklearn", "ADD_TEAM_VALUE", "RMSE/R2"),
    ("Linear Regression", "Phase 3 MLlib", round(lr_rmse, 4), "RMSE"),
]

comparison_df = spark.createDataFrame(
    comparison_rows,
    ["Model", "Version", "MetricValue", "MetricName"]
)

print("\n=== Comparison Table ===")
comparison_df.show(truncate=False)

# --------------------------------------------------
# 5. Save trained models
# --------------------------------------------------
rf_cv_model.bestModel.write().overwrite().save("/tmp/rf_mllib_model")
gbt_cv_model.bestModel.write().overwrite().save("/tmp/gbt_mllib_model")
lr_cv_model.bestModel.write().overwrite().save("/tmp/lr_mllib_model")

print("\nAll models saved successfully.")