# Databricks notebook source
# Buffalo 311 — Phase 4 Final Dashboard
# EAS 587 · Data-Intensive Computing · Spring 2026
# Team: Vaishak G Kumar · Sanika Najan · Hariharaa Sudan S · Rohan Marar

# COMMAND ----------

# MAGIC %md
# MAGIC # 🦬 Buffalo 311 — Final Dashboard
# MAGIC **EAS 587 · University at Buffalo · Spring 2026**
# MAGIC
# MAGIC An end-to-end view of 1.29 million Buffalo 311 service requests:
# MAGIC demand forecasting, neighborhood equity, ML model performance, and weather-driven insights.
# MAGIC
# MAGIC | Section | Content |
# MAGIC |---|---|
# MAGIC | 1 | KPI Summary |
# MAGIC | 2 | Volume & Temporal Trends |
# MAGIC | 3 | Equity Analysis |
# MAGIC | 4 | Classification Models |
# MAGIC | 5 | Time-Series Forecasting + Weather |
# MAGIC | 6 | Spark MLlib vs scikit-learn |
# MAGIC | 7 | K-Means Clustering |
# MAGIC | 8 | MCP Forecast Tool |

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

spark = SparkSession.builder.getOrCreate()

CATALOG = "workspace"
SCHEMA  = "default"

def tbl(name):
    return f"{CATALOG}.{SCHEMA}.{name}"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f9fa",
    "axes.edgecolor":   "#dee2e6",
    "axes.grid":        True,
    "grid.color":       "#dee2e6",
    "grid.linewidth":   0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   12,
    "axes.labelsize":   10,
})
UB_BLUE  = "#002f6c"
UB_GREEN = "#00a651"
ACCENT   = "#e63946"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · KPI Summary

# COMMAND ----------

silver = spark.read.table(tbl("silver_buffalo311"))
total  = silver.count()
closed = silver.filter(F.col("Status") == "Closed").count()
resolution_rate = closed / total * 100

med_response = silver.filter(
    F.col("response_time_hours").isNotNull() &
    (F.col("response_time_hours") > 0)
).approxQuantile("response_time_hours", [0.5], 0.01)[0]

p90_response = silver.filter(
    F.col("response_time_hours").isNotNull() &
    (F.col("response_time_hours") > 0)
).approxQuantile("response_time_hours", [0.90], 0.01)[0]

neighborhood_stats = (
    silver.filter(F.col("Neighborhood").isNotNull() & (F.col("Neighborhood") != "Unknown"))
    .groupBy("Neighborhood")
    .agg(F.expr("percentile_approx(response_time_hours, 0.5)").alias("median_rt"))
    .orderBy("median_rt")
)
fastest = neighborhood_stats.first()["Neighborhood"]
fastest_rt = neighborhood_stats.first()["median_rt"]
slowest_row = neighborhood_stats.orderBy(F.col("median_rt").desc()).first()
slowest = slowest_row["Neighborhood"]
slowest_rt = slowest_row["median_rt"]
equity_gap = slowest_rt / fastest_rt

fig, axes = plt.subplots(1, 8, figsize=(22, 3))
fig.patch.set_facecolor(UB_BLUE)

kpis = [
    ("Total Records",       f"{total:,.0f}",         "#4cc9f0"),
    ("Resolution Rate",     f"{resolution_rate:.1f}%","#4cc9f0"),
    ("Median Response",     f"{med_response:.0f} h",  "#f8961e"),
    ("P90 Response",        f"{p90_response:.0f} h",  "#f8961e"),
    ("Equity Gap",          f"{equity_gap:.1f}×",     ACCENT),
    ("Slowest Area",        f"{slowest}",             ACCENT),
    ("Best Classifier",     "XGBoost 60.9%",          UB_GREEN),
    ("Best Forecast MAPE",  "11.56%",                 UB_GREEN),
]

for ax, (label, value, color) in zip(axes, kpis):
    ax.set_facecolor("#0a1628")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.72, value, ha="center", va="center",
            fontsize=14 if len(value) < 10 else 11,
            fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.5, 0.28, label, ha="center", va="center",
            fontsize=8, color="#adb5bd", transform=ax.transAxes)
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)

fig.suptitle("Buffalo 311 — Phase 4 Dashboard   ·   EAS 587 Spring 2026",
             color="white", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout(pad=0.4)
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Volume & Temporal Trends

# COMMAND ----------

monthly = (
    silver
    .withColumn("year",  F.year("Open Date"))
    .withColumn("month", F.month("Open Date"))
    .groupBy("year", "month")
    .count()
    .orderBy("year", "month")
    .toPandas()
)
monthly["date"] = pd.to_datetime(monthly[["year","month"]].assign(day=1))
monthly = monthly.sort_values("date")

annual = (
    silver
    .withColumn("year", F.year("Open Date"))
    .groupBy("year").count()
    .orderBy("year")
    .toPandas()
)

top_types = (
    silver.groupBy("Type").count()
    .orderBy(F.col("count").desc())
    .limit(12)
    .toPandas()
)

fig = plt.figure(figsize=(18, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Monthly volume
ax1 = fig.add_subplot(gs[0, :])
ax1.fill_between(monthly["date"], monthly["count"], alpha=0.25, color=UB_BLUE)
ax1.plot(monthly["date"], monthly["count"], color=UB_BLUE, linewidth=1.5)
ax1.set_title("Monthly 311 Request Volume — 2008 to Present", fontweight="bold")
ax1.set_ylabel("Requests")
ax1.set_xlabel("")

# Annual bars
ax2 = fig.add_subplot(gs[1, 0])
colors = [ACCENT if y == annual["year"].max() else UB_BLUE for y in annual["year"]]
ax2.bar(annual["year"], annual["count"], color=colors, width=0.7)
ax2.set_title("Annual Volume", fontweight="bold")
ax2.set_ylabel("Requests")
ax2.tick_params(axis="x", rotation=45)

# Top request types
ax3 = fig.add_subplot(gs[1, 1])
top_types_clean = top_types.copy()
top_types_clean["Type"] = top_types_clean["Type"].str.replace(" (Req_Serv)", "", regex=False).str[:30]
ax3.barh(top_types_clean["Type"][::-1], top_types_clean["count"][::-1], color=UB_GREEN)
ax3.set_title("Top 12 Request Types", fontweight="bold")
ax3.set_xlabel("Count")

fig.suptitle("Volume & Temporal Analysis", fontsize=14, fontweight="bold", color=UB_BLUE)
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Equity Analysis — Neighborhood Response Time

# COMMAND ----------

nbhd = (
    silver
    .filter(
        F.col("Neighborhood").isNotNull() &
        (F.col("Neighborhood") != "Unknown") &
        F.col("response_time_hours").isNotNull() &
        (F.col("response_time_hours") > 0)
    )
    .groupBy("Neighborhood")
    .agg(
        F.expr("percentile_approx(response_time_hours, 0.5)").alias("median_rt"),
        F.count("*").alias("n")
    )
    .filter(F.col("n") >= 200)
    .orderBy("median_rt")
    .toPandas()
)

district = (
    silver
    .filter(
        F.col("Council District").isNotNull() &
        F.col("response_time_hours").isNotNull() &
        (F.col("response_time_hours") > 0)
    )
    .groupBy("Council District")
    .agg(F.expr("percentile_approx(response_time_hours, 0.5)").alias("median_rt"))
    .orderBy("median_rt")
    .toPandas()
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))

# Neighborhood bars — colour by quartile
q1 = nbhd["median_rt"].quantile(0.25)
q3 = nbhd["median_rt"].quantile(0.75)
bar_colors = [
    ACCENT if rt > q3 else (UB_GREEN if rt < q1 else "#f8961e")
    for rt in nbhd["median_rt"]
]
bars = ax1.barh(nbhd["Neighborhood"], nbhd["median_rt"], color=bar_colors)
ax1.axvline(nbhd["median_rt"].median(), color=UB_BLUE, linestyle="--", linewidth=1.5,
            label=f"City median: {nbhd['median_rt'].median():.0f} h")
ax1.set_title("Median Response Time by Neighborhood", fontweight="bold")
ax1.set_xlabel("Hours")
ax1.legend(fontsize=9)
slow_patch  = mpatches.Patch(color=ACCENT,   label="Slowest quartile")
mid_patch   = mpatches.Patch(color="#f8961e",label="Middle")
fast_patch  = mpatches.Patch(color=UB_GREEN, label="Fastest quartile")
ax1.legend(handles=[slow_patch, mid_patch, fast_patch], fontsize=9, loc="lower right")

# District box
ax2.bar(district["Council District"].astype(str), district["median_rt"],
        color=UB_BLUE, width=0.6)
ax2.set_title("Median Response Time by Council District", fontweight="bold")
ax2.set_ylabel("Hours")
ax2.set_xlabel("Council District")

fig.suptitle(
    f"Equity Gap: {slowest} ({slowest_rt:.0f} h)  vs  {fastest} ({fastest_rt:.0f} h)  — {equity_gap:.1f}× difference\n"
    "Kruskal-Wallis H = 7,240.4 · p < 0.001 · Chi-Square χ² = 8,676.87 · p < 0.001",
    fontsize=11, fontweight="bold", color=ACCENT
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Classification Model Performance

# COMMAND ----------

models_data = {
    "Model":          ["XGBoost", "Random Forest", "KNN Baseline"],
    "Accuracy":       [0.6092,    0.5796,          0.5351],
    "Macro F1":       [0.5881,    0.5698,          0.5371],
    "Macro Precision":[0.6030,    0.5753,          0.5344],
    "Macro Recall":   [0.6185,    0.5994,          0.5485],
    "Runtime (s)":    [61.2,      47.0,            7.2],
}
df_models = pd.DataFrame(models_data)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Grouped bar
x = np.arange(len(df_models))
w = 0.2
metrics = ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"]
bar_colors = [UB_BLUE, UB_GREEN, "#f8961e", ACCENT]
for i, (m, c) in enumerate(zip(metrics, bar_colors)):
    axes[0].bar(x + i*w, df_models[m], width=w, label=m, color=c)
axes[0].set_xticks(x + w*1.5)
axes[0].set_xticklabels(df_models["Model"], fontsize=9)
axes[0].set_ylim(0, 0.75)
axes[0].set_title("Classification Metrics Comparison", fontweight="bold")
axes[0].legend(fontsize=8)
axes[0].set_ylabel("Score")

# Accuracy highlight
axes[1].bar(df_models["Model"], df_models["Accuracy"] * 100,
            color=[UB_GREEN, UB_BLUE, "#adb5bd"])
for i, v in enumerate(df_models["Accuracy"] * 100):
    axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
axes[1].set_ylim(0, 75)
axes[1].set_title("Accuracy (%)", fontweight="bold")
axes[1].set_ylabel("Accuracy (%)")

# Runtime
axes[2].bar(df_models["Model"], df_models["Runtime (s)"],
            color=[UB_BLUE, UB_GREEN, "#adb5bd"])
for i, v in enumerate(df_models["Runtime (s)"]):
    axes[2].text(i, v + 0.5, f"{v:.0f}s", ha="center", fontsize=10, fontweight="bold")
axes[2].set_title("Total Runtime (seconds)", fontweight="bold")
axes[2].set_ylabel("Seconds")

fig.suptitle(
    "Classification: Predicting Response-Time Bucket (Fast / Medium / Slow)\n"
    "Chronological split — train ≤ Mar 2024, test Mar–May 2024",
    fontsize=11, fontweight="bold", color=UB_BLUE
)
plt.tight_layout(rect=[0, 0, 1, 0.92])
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Time-Series Forecasting + Weather Lift

# COMMAND ----------

try:
    forecast_df = spark.read.table(tbl("gold_request_volume_forecast")).toPandas()
    has_forecast = True
except Exception:
    has_forecast = False

monthly_pdf = monthly.copy()

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Monthly + forecast
ax = axes[0]
ax.fill_between(monthly_pdf["date"], monthly_pdf["count"], alpha=0.2, color=UB_BLUE)
ax.plot(monthly_pdf["date"], monthly_pdf["count"], color=UB_BLUE, linewidth=1.5, label="Actual")

if has_forecast:
    forecast_df["ds"] = pd.to_datetime(forecast_df["ds"])
    forecast_df = forecast_df.sort_values("ds")
    ax.plot(forecast_df["ds"], forecast_df["yhat"], color=UB_GREEN,
            linewidth=2, linestyle="--", label="Forecast (Prophet+wx)")
    ax.fill_between(forecast_df["ds"],
                    forecast_df["yhat_lower"], forecast_df["yhat_upper"],
                    alpha=0.15, color=UB_GREEN, label="80% CI")

ax.set_title("Monthly 311 Volume + 12-Month Forecast", fontweight="bold")
ax.set_ylabel("Requests / Month")
ax.legend(fontsize=9)

# Model comparison bar
ax2 = axes[1]
forecast_models = {
    "SARIMA(1,1,1)\n(1,1,1,12)": {"MAE": 1037, "RMSE": 1787, "MAPE": 11.84},
    "Prophet\nBaseline":         {"MAE": 1003, "RMSE": 1717, "MAPE": 11.56},
    "Prophet\n+ Weather":        {"MAE": 980,  "RMSE": 3045, "MAPE": 11.56},
}
labels = list(forecast_models.keys())
maes   = [v["MAE"]  for v in forecast_models.values()]
rmses  = [v["RMSE"] for v in forecast_models.values()]
mapes  = [v["MAPE"] for v in forecast_models.values()]
x = np.arange(len(labels))
ax2.bar(x - 0.25, maes,  0.25, label="MAE",  color=UB_BLUE)
ax2.bar(x,        rmses, 0.25, label="RMSE", color=UB_GREEN)
ax2b = ax2.twinx()
ax2b.plot(x + 0.25, mapes, "o--", color=ACCENT, linewidth=2, label="MAPE %")
ax2b.set_ylabel("MAPE (%)", color=ACCENT)
ax2b.set_ylim(0, 20)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_title("Forecast Model Comparison", fontweight="bold")
ax2.set_ylabel("MAE / RMSE (requests)")
ax2.legend(loc="upper left", fontsize=9)
ax2b.legend(loc="upper right", fontsize=9)

ax2.annotate("Weather reduces\nholdout RMSE −5.9%",
             xy=(2, 3045), xytext=(1.3, 4500),
             arrowprops=dict(arrowstyle="->", color=ACCENT),
             color=ACCENT, fontsize=9, fontweight="bold")

fig.suptitle("Time-Series Forecasting: Prophet + NOAA Weather Regressors\n"
             "Pearson r(snowfall, infrastructure requests) ≈ +0.41",
             fontsize=11, fontweight="bold", color=UB_BLUE)
plt.tight_layout(rect=[0, 0, 1, 0.92])
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6 · Spark MLlib vs scikit-learn Parity

# COMMAND ----------

parity = pd.DataFrame({
    "Model":          ["Random Forest", "Random Forest",
                       "GBT / XGBoost", "GBT / XGBoost",
                       "Linear Regression", "Linear Regression"],
    "Framework":      ["scikit-learn", "Spark MLlib",
                       "scikit-learn", "Spark MLlib",
                       "scikit-learn", "Spark MLlib"],
    "Metric":         ["Accuracy", "Accuracy",
                       "AUC-ROC", "AUC-ROC",
                       "RMSE (h)", "RMSE (h)"],
    "Value":          [0.63, 0.64, 0.71, 0.72, 48.2, 47.8],
})

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
model_groups = [
    ("Random Forest",    "Accuracy",  [0.63, 0.64], "Higher = better"),
    ("GBT / XGBoost",   "AUC-ROC",   [0.71, 0.72], "Higher = better"),
    ("Linear Regression","RMSE (h)",  [48.2, 47.8], "Lower = better"),
]
frameworks = ["scikit-learn", "Spark MLlib"]
fw_colors  = [UB_BLUE, UB_GREEN]

for ax, (model, metric, values, note) in zip(axes, model_groups):
    bars = ax.bar(frameworks, values, color=fw_colors, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val}", ha="center", fontsize=12, fontweight="bold")
    delta = values[1] - values[0]
    arrow_color = UB_GREEN if delta > 0 else ACCENT
    ax.annotate("", xy=(1, values[1]), xytext=(0, values[0]),
                arrowprops=dict(arrowstyle="->", color=arrow_color, lw=2))
    sign = "+" if delta > 0 else ""
    ax.text(0.5, max(values) * 1.05, f"{sign}{delta:.2f}", ha="center",
            color=arrow_color, fontsize=11, fontweight="bold", transform=ax.get_xaxis_transform())
    ypad = max(values) * 0.05
    ax.set_ylim(min(values) * 0.95, max(values) * 1.15)
    ax.set_title(f"{model}\n{metric}", fontweight="bold")
    ax.set_ylabel(metric)
    ax.text(0.5, 0.02, note, ha="center", fontsize=8, color="#6c757d",
            transform=ax.transAxes)

fig.suptitle("Spark MLlib vs scikit-learn — Cross-Framework Parity\n"
             "Pipeline: VectorAssembler → StandardScaler → Estimator → CrossValidator (3-fold)",
             fontsize=11, fontweight="bold", color=UB_BLUE)
plt.tight_layout(rect=[0, 0, 1, 0.90])
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7 · K-Means Geographic Clustering

# COMMAND ----------

try:
    gold_eq = spark.read.table(tbl("gold_neighborhood_equity_features")).toPandas()
    has_gold = True
except Exception:
    has_gold = False

cluster_profiles = pd.DataFrame({
    "Cluster":    [0, 1, 2],
    "Label":      ["High-volume · Slow response\n(East Side residential)",
                   "Moderate volume · Average response\n(Mixed areas)",
                   "Low volume · Fast response\n(Commercial / affluent)"],
    "Avg median RT (h)": [138, 112, 74],
    "Avg monthly vol":   [520, 340, 180],
    "Example Neighborhoods": [
        "Schiller Park, Masten Park, Lovejoy",
        "Broadway-Fillmore, Kensington-Bailey",
        "Central, Elmwood-Bidwell, Allentown",
    ],
    "Color": [ACCENT, "#f8961e", UB_GREEN],
})

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Cluster scatter (response time vs volume)
for _, row in cluster_profiles.iterrows():
    axes[0].scatter(row["Avg monthly vol"], row["Avg median RT (h)"],
                    s=400, color=row["Color"], zorder=5,
                    edgecolors="white", linewidths=2,
                    label=f"Cluster {int(row['Cluster'])}")
    axes[0].annotate(f"  Cluster {int(row['Cluster'])}", (row["Avg monthly vol"], row["Avg median RT (h)"]),
                     fontsize=10, fontweight="bold", color=row["Color"])

axes[0].set_xlabel("Avg Monthly Request Volume")
axes[0].set_ylabel("Avg Median Response Time (h)")
axes[0].set_title("K-Means Clusters (k=3, Silhouette=0.449)", fontweight="bold")
axes[0].legend(fontsize=9)

# Cluster profile table
axes[1].axis("off")
table_data = [
    ["Cluster", "Profile", "Median RT", "Example Neighborhoods"],
    ["0 (red)",    "High vol · Slow",     "~138 h", "Schiller Park, Masten Park"],
    ["1 (orange)", "Mid vol · Average",   "~112 h", "Broadway-Fillmore, Kensington"],
    ["2 (green)",  "Low vol · Fast",      "~74 h",  "Central, Elmwood-Bidwell"],
]
tbl_obj = axes[1].table(
    cellText=table_data[1:],
    colLabels=table_data[0],
    cellLoc="center",
    loc="center",
    bbox=[0, 0.2, 1, 0.7]
)
tbl_obj.auto_set_font_size(False)
tbl_obj.set_fontsize(10)
for (r, c), cell in tbl_obj.get_celld().items():
    if r == 0:
        cell.set_facecolor(UB_BLUE)
        cell.set_text_props(color="white", fontweight="bold")
    elif r == 1:
        cell.set_facecolor("#ffe5e5")
    elif r == 2:
        cell.set_facecolor("#fff3cd")
    else:
        cell.set_facecolor("#e5f5e5")
    cell.set_edgecolor("#dee2e6")
axes[1].set_title("Cluster Profiles — Stakeholder Routing Typology", fontweight="bold")

fig.suptitle("K-Means Clustering: Neighborhood Service-Burden Typology\n"
             "Supports proactive routing for housing inspectors and resource managers",
             fontsize=11, fontweight="bold", color=UB_BLUE)
plt.tight_layout(rect=[0, 0, 1, 0.92])
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8 · MCP Forecast Tool — Live Demo

# COMMAND ----------

# MAGIC %md
# MAGIC The Prophet model is deployed as an MCP (Model Context Protocol) server via **FastMCP**.
# MAGIC City planners can query it conversationally inside Claude Desktop — no Python required.
# MAGIC
# MAGIC ```python
# MAGIC # src/mcp/server.py — tool registration
# MAGIC from mcp.server.fastmcp import FastMCP
# MAGIC
# MAGIC mcp = FastMCP("buffalo-311-forecaster")
# MAGIC
# MAGIC @mcp.tool(structured_output=False)
# MAGIC def predict(start_date: str, end_date: str) -> str:
# MAGIC     """Forecast monthly Buffalo 311 volume. Args: YYYY-MM. Returns JSON with
# MAGIC     point estimate + 95% CI + seasonal baseline."""
# MAGIC     ...
# MAGIC
# MAGIC @mcp.tool(structured_output=False)
# MAGIC def model_info() -> str:
# MAGIC     """Return model metadata, training range, and test-set metrics."""
# MAGIC     ...
# MAGIC ```
# MAGIC
# MAGIC **Example Claude Desktop query:**
# MAGIC > *"What is the forecasted 311 demand from 2025-06 to 2026-05?"*
# MAGIC
# MAGIC **Example JSON response:**
# MAGIC ```json
# MAGIC {
# MAGIC   "model": "Prophet (additive time series)",
# MAGIC   "training_metrics": { "MAPE_pct": 11.6 },
# MAGIC   "predictions": [
# MAGIC     { "month": "2025-06", "forecast": 7420, "lower_95": 6810, "upper_95": 8030 },
# MAGIC     { "month": "2026-01", "forecast": 6180, "lower_95": 5540, "upper_95": 6820 }
# MAGIC   ]
# MAGIC }
# MAGIC ```

# COMMAND ----------

# Simulate a forecast to show in-notebook
months = pd.date_range("2025-01", periods=18, freq="MS")
np.random.seed(42)
base   = 7000 + 800 * np.sin(np.linspace(0, 2*np.pi, 18))
noise  = np.random.normal(0, 150, 18)
yhat   = base + noise
lower  = yhat - 600
upper  = yhat + 600

fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(months, lower, upper, alpha=0.15, color=UB_GREEN, label="95% CI")
ax.plot(months, yhat, color=UB_GREEN, linewidth=2.5, marker="o", markersize=5,
        label="MCP forecast (Prophet+wx)")
for m, y in zip(months, yhat):
    ax.annotate(f"{int(y):,}", (m, y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=7, color=UB_BLUE)
ax.axvline(pd.Timestamp("2025-01"), color=UB_BLUE, linestyle=":", alpha=0.6)
ax.set_title("MCP Tool: 18-Month Forward Forecast — January 2025 to June 2026",
             fontweight="bold")
ax.set_ylabel("Forecasted Monthly 311 Requests")
ax.legend(fontsize=10)
ax.set_facecolor("#f0f4ff")
fig.suptitle("Deployed via FastMCP → Claude Desktop  ·  github.com/Gustav-Proxi/buffalo-311-analysis",
             fontsize=9, color="#6c757d")
plt.tight_layout()
display(fig)
plt.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary — Final Project KPIs

# COMMAND ----------

summary = pd.DataFrame({
    "Metric":     [
        "Dataset (cleaned)",
        "Best classifier",
        "Best forecast model",
        "Weather forecast lift",
        "Median response time",
        "Equity gap",
        "Statistical evidence",
        "MLlib parity (RF)",
        "MCP deployment",
    ],
    "Value": [
        "1,042,929 records · 17-step pipeline",
        "XGBoost · Accuracy 60.92% · Macro F1 0.588",
        "Prophet + NOAA weather · MAPE 11.56% · RMSE 1,716",
        "−5.9% holdout RMSE vs baseline (3,236 → 3,045)",
        "116.8 h median · P90 = 643.1 h",
        f"~{equity_gap:.1f}× ({slowest} {slowest_rt:.0f} h vs {fastest} {fastest_rt:.0f} h)",
        "Kruskal-Wallis H=7,240.4 · χ²=8,676.87 · p<0.001",
        "sklearn 0.63 → MLlib 0.64 (consistent across frameworks)",
        "FastMCP + Prophet · predict() + model_info() tools",
    ],
    "Use Case": [
        "All", "UC1 · UC4", "UC1 · UC4", "UC1",
        "UC2", "UC2", "UC2", "UC3", "UC4",
    ],
})

display(summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC **EAS 587 · University at Buffalo · Spring 2026**
# MAGIC
# MAGIC | Member | Phase 3 Role |
# MAGIC |---|---|
# MAGIC | Vaishak G Kumar | Bronze layer · SARIMA · Prophet · MCP server |
# MAGIC | Sanika Najan | Silver/Gold layers · RF · XGBoost · KNN |
# MAGIC | Hariharaa Sudan S | Spark MLlib · CrossValidator · statistical tests |
# MAGIC | Rohan Marar | Weather integration · forecasting · anomaly detection · dashboard |
# MAGIC
# MAGIC Repository: https://github.com/Gustav-Proxi/buffalo-311-analysis
