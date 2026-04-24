# Phase 3 — Spark MLlib Models
# Hariharaa Sudan S

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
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

CATALOG = "workspace"
SCHEMA = "default"
SILVER_TABLE = f"{CATALOG}.{SCHEMA}.silver_buffalo311"
MODEL_SAVE_PATH = "dbfs:/models/phase3_mllib"

# --------------------------------------------------
# 1. Load Silver Layer Data
# --------------------------------------------------
df_silver = spark.read.table(SILVER_TABLE)
print("Loaded rows:", df_silver.count())

# Filter to closed requests with valid response times
df = (
    df_silver
    .filter(F.col("response_time_hours").isNotNull())
    .filter(F.col("response_time_hours") > 0)
    .filter(F.col("response_time_hours") < 720)   # cap at 30 days
    .filter(F.col("request_type").isNotNull())
    .filter(F.col("neighborhood").isNotNull())
)

print("Training dataset rows:", df.count())

# --------------------------------------------------
# 2. Encode categorical columns if not already indexed
# --------------------------------------------------
# Index request_type → request_type_idx
request_type_indexer = StringIndexer(
    inputCol="request_type", outputCol="request_type_idx", handleInvalid="skip"
)
# Index neighborhood → neighborhood_idx
neighborhood_indexer = StringIndexer(
    inputCol="neighborhood", outputCol="neighborhood_idx", handleInvalid="skip"
)

df = request_type_indexer.fit(df).transform(df)
df = neighborhood_indexer.fit(df).transform(df)

# Binary label: late response (>72 hours)
df = df.withColumn(
    "late_response_label",
    F.when(F.col("response_time_hours") > 72, 1.0).otherwise(0.0)
)

# --------------------------------------------------
# 3. Train/Test split
# --------------------------------------------------
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("Train rows:", train_df.count())
print("Test rows:", test_df.count())

# ==================================================
# MODEL 1 — Random Forest Classifier
# Predict request_type category
# ==================================================
print("\n=== Random Forest Classifier: Request Type Category ===")

rf_feature_cols = ["neighborhood_idx", "season_idx", "open_month", "open_year"]
# season_idx may not exist in all silver builds — fall back gracefully
rf_feature_cols = [c for c in rf_feature_cols if c in train_df.columns]

rf_assembler = VectorAssembler(
    inputCols=rf_feature_cols, outputCol="rf_features_raw", handleInvalid="keep"
)
rf_scaler = StandardScaler(
    inputCol="rf_features_raw", outputCol="rf_features", withStd=True, withMean=False
)
rf_classifier = RandomForestClassifier(
    featuresCol="rf_features",
    labelCol="request_type_idx",
    predictionCol="rf_prediction",
    seed=42,
)

rf_pipeline = Pipeline(stages=[rf_assembler, rf_scaler, rf_classifier])

rf_param_grid = (
    ParamGridBuilder()
    .addGrid(rf_classifier.numTrees, [50, 100])
    .addGrid(rf_classifier.maxDepth, [5, 10])
    .build()
)

rf_evaluator = MulticlassClassificationEvaluator(
    labelCol="request_type_idx",
    predictionCol="rf_prediction",
    metricName="accuracy",
)

rf_cv = CrossValidator(
    estimator=rf_pipeline,
    estimatorParamMaps=rf_param_grid,
    evaluator=rf_evaluator,
    numFolds=3,
    seed=42,
)

rf_cv_model = rf_cv.fit(train_df)
rf_preds = rf_cv_model.transform(test_df)
rf_accuracy = rf_evaluator.evaluate(rf_preds)
rf_f1 = MulticlassClassificationEvaluator(
    labelCol="request_type_idx", predictionCol="rf_prediction", metricName="f1"
).evaluate(rf_preds)

print("RF Accuracy:", rf_accuracy)
print("RF F1:", rf_f1)

# ==================================================
# MODEL 2 — GBT Classifier
# Predict late response (binary)
# ==================================================
print("\n=== Gradient Boosted Trees: Late Response ===")

gbt_feature_cols = ["neighborhood_idx", "request_type_idx", "open_month"]
if "season_idx" in train_df.columns:
    gbt_feature_cols.append("season_idx")

gbt_assembler = VectorAssembler(
    inputCols=gbt_feature_cols, outputCol="gbt_features_raw", handleInvalid="keep"
)
gbt_scaler = StandardScaler(
    inputCol="gbt_features_raw", outputCol="gbt_features", withStd=True, withMean=False
)
gbt_classifier = GBTClassifier(
    featuresCol="gbt_features",
    labelCol="late_response_label",
    predictionCol="gbt_prediction",
    seed=42,
)

gbt_pipeline = Pipeline(stages=[gbt_assembler, gbt_scaler, gbt_classifier])

gbt_param_grid = (
    ParamGridBuilder()
    .addGrid(gbt_classifier.maxIter, [20, 50])
    .addGrid(gbt_classifier.maxDepth, [3, 5])
    .build()
)

gbt_evaluator = BinaryClassificationEvaluator(
    labelCol="late_response_label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC",
)

gbt_cv = CrossValidator(
    estimator=gbt_pipeline,
    estimatorParamMaps=gbt_param_grid,
    evaluator=gbt_evaluator,
    numFolds=3,
    seed=42,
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

lr_feature_cols = ["neighborhood_idx", "request_type_idx", "open_month", "open_year"]
if "season_idx" in train_df.columns:
    lr_feature_cols.append("season_idx")

lr_assembler = VectorAssembler(
    inputCols=lr_feature_cols, outputCol="lr_features_raw", handleInvalid="keep"
)
lr_scaler = StandardScaler(
    inputCol="lr_features_raw", outputCol="lr_features", withStd=True, withMean=False
)
lr_regressor = LinearRegression(
    featuresCol="lr_features",
    labelCol="response_time_hours",
    predictionCol="lr_prediction",
)

lr_pipeline = Pipeline(stages=[lr_assembler, lr_scaler, lr_regressor])

lr_param_grid = (
    ParamGridBuilder()
    .addGrid(lr_regressor.regParam, [0.01, 0.1])
    .addGrid(lr_regressor.elasticNetParam, [0.0, 0.5])
    .build()
)

lr_evaluator_rmse = RegressionEvaluator(
    labelCol="response_time_hours",
    predictionCol="lr_prediction",
    metricName="rmse",
)

lr_cv = CrossValidator(
    estimator=lr_pipeline,
    estimatorParamMaps=lr_param_grid,
    evaluator=lr_evaluator_rmse,
    numFolds=3,
    seed=42,
)

lr_cv_model = lr_cv.fit(train_df)
lr_preds = lr_cv_model.transform(test_df)
lr_rmse = lr_evaluator_rmse.evaluate(lr_preds)
lr_r2 = RegressionEvaluator(
    labelCol="response_time_hours", predictionCol="lr_prediction", metricName="r2"
).evaluate(lr_preds)

print("Linear Regression RMSE:", lr_rmse)
print("Linear Regression R2:", lr_r2)

# --------------------------------------------------
# 4. Comparison table (Phase 2 sklearn vs Phase 3 MLlib)
# --------------------------------------------------
comparison_rows = [
    ("Random Forest",         "Phase 2 sklearn", 0.63,              "Accuracy"),
    ("Random Forest",         "Phase 3 MLlib",   round(rf_accuracy, 4), "Accuracy"),
    ("Gradient Boosted Trees","Phase 2 sklearn", 0.71,              "AUC-ROC"),
    ("Gradient Boosted Trees","Phase 3 MLlib",   round(gbt_auc, 4), "AUC-ROC"),
    ("Linear Regression",     "Phase 2 sklearn", 48.2,              "RMSE"),
    ("Linear Regression",     "Phase 3 MLlib",   round(lr_rmse, 4), "RMSE"),
]

comparison_df = spark.createDataFrame(
    comparison_rows, ["Model", "Version", "MetricValue", "MetricName"]
)

print("\n=== Phase 2 sklearn vs Phase 3 MLlib ===")
comparison_df.show(truncate=False)

# --------------------------------------------------
# 5. Save trained models to DBFS (persistent)
# --------------------------------------------------
rf_cv_model.bestModel.write().overwrite().save(f"{MODEL_SAVE_PATH}/random_forest_classifier")
gbt_cv_model.bestModel.write().overwrite().save(f"{MODEL_SAVE_PATH}/gbt_classifier")
lr_cv_model.bestModel.write().overwrite().save(f"{MODEL_SAVE_PATH}/linear_regression")

print(f"\nAll models saved to {MODEL_SAVE_PATH}/")
