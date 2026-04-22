# Phase 3 - Spark MLlib Models

from pyspark.sql import SparkSession
from pyspark.sql.functions import when

spark = SparkSession.builder.getOrCreate()

# ----------------------------
# 1. Load Gold Layer Data
# ----------------------------
df = spark.read.table("gold_response_metrics")

df = df.dropna()

print("Data loaded")

# ----------------------------
# 2. Create Label
# ----------------------------
df = df.withColumn(
    "label",
    when(df["response_time_hours"] > 24, 1).otherwise(0)
)

print("Label created")

# ----------------------------
# 3. Feature Engineering
# ----------------------------
from pyspark.ml.feature import VectorAssembler

features = ["year", "month", "hour"]

assembler = VectorAssembler(
    inputCols=features,
    outputCol="features"
)

df = assembler.transform(df)

# ----------------------------
# 4. Train/Test Split
# ----------------------------
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

print("Split completed")

# ----------------------------
# 5. Random Forest Model
# ----------------------------
from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=20
)

rf_model = rf.fit(train_df)

rf_preds = rf_model.transform(test_df)

# ----------------------------
# 6. GBT Model
# ----------------------------
from pyspark.ml.classification import GBTClassifier

gbt = GBTClassifier(
    labelCol="label",
    featuresCol="features"
)

gbt_model = gbt.fit(train_df)

gbt_preds = gbt_model.transform(test_df)

# ----------------------------
# 7. Evaluation
# ----------------------------
from pyspark.ml.evaluation import BinaryClassificationEvaluator

evaluator = BinaryClassificationEvaluator(labelCol="label")

rf_auc = evaluator.evaluate(rf_preds)
gbt_auc = evaluator.evaluate(gbt_preds)

print("=== MODEL RESULTS ===")
print("Random Forest AUC:", rf_auc)
print("GBT AUC:", gbt_auc)

# ----------------------------
# 8. Save Models
# ----------------------------
rf_model.write().overwrite().save("/tmp/rf_model")
gbt_model.write().overwrite().save("/tmp/gbt_model")

print("Models saved")