# Phase 3 - MLlib Models

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Load data
df = spark.read.table("gold_response_metrics")

print("Columns:", df.columns)

# Feature engineering
from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(
    inputCols=["year", "month", "hour"],
    outputCol="features"
)

df = assembler.transform(df)

# Train model
from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(labelCol="label", featuresCol="features")

model = rf.fit(df)

print("Model trained successfully")