import streamlit as st
import pandas as pd
from PIL import Image
import os
import plotly.figure_factory as ff
import numpy as np

BASE = os.path.dirname(__file__)
OUT = os.path.join(BASE, "outputs")

st.set_page_config(
    page_title="Buffalo 311 Analysis Dashboard",
    page_icon="🦬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🦬 UB — EAS 587")
st.sidebar.title("Buffalo 311 Analysis")
st.sidebar.caption("EAS 587 · Spring 2026")
st.sidebar.markdown("**Team**")
st.sidebar.markdown("Vaishak G Kumar · Sanika Najan  \nHariharaa Sudan S · Rohan Marar")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "EDA", "Classification Models", "Time Series", "Statistical Tests", "Clustering"],
)

def img(name):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        try:
            return Image.open(path)
        except Exception:
            return None
    return None

def confusion_heatmap(csv_name, title="Confusion Matrix"):
    path = os.path.join(OUT, csv_name)
    if not os.path.exists(path):
        st.info(f"{csv_name} not found")
        return
    df_cm = pd.read_csv(path, index_col=0)
    labels = [c.replace("predicted_", "").replace("actual_", "").capitalize() for c in df_cm.columns]
    z = df_cm.values.tolist()
    fig = ff.create_annotated_heatmap(
        z=z,
        x=labels, y=labels,
        colorscale="Blues",
        showscale=True,
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Overview ─────────────────────────────────────────────────────────────────
if page == "Overview":
    st.title("🦬 Buffalo 311 Urban Service Analysis")
    st.markdown("Analysis of **1,042,928** non-emergency service requests (2008–2024) to uncover response time patterns, equity gaps, and seasonal demand.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", "1,042,928")
    c2.metric("Years Covered", "16 years")
    c3.metric("Neighborhoods", "40+")
    c4.metric("Resolution Rate", "99.4%")

    st.divider()
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Best Classifier", "XGBoost · 60.9%")
    c6.metric("Prophet MAPE", "11.6%")
    c7.metric("Equity Gap", "2.5×")
    c8.metric("Slowest Area", "Schiller Park · 144.7h")

    st.divider()
    st.subheader("Pipeline Overview")
    i = img("eda_overview.png")
    if i:
        st.image(i, use_container_width=True)
    else:
        st.info("outputs/eda_overview.png not found")

    st.subheader("Data Profile")
    i2 = img("eda_01_data_profile.png")
    if i2:
        st.image(i2, use_container_width=True)

    st.subheader("Top Request Types")
    df_types = pd.read_csv(os.path.join(OUT, "eda_type_counts.csv"), index_col=0)
    df_types.columns = ["Type", "Count"]
    df_types["Type"] = df_types["Type"].str.replace(" (Req_Serv)", "", regex=False)
    st.bar_chart(df_types.set_index("Type").head(12))


# ── EDA ───────────────────────────────────────────────────────────────────────
elif page == "EDA":
    st.title("Exploratory Data Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Temporal", "Geographic", "Response Time", "Categories", "Seasonal"]
    )

    with tab1:
        st.subheader("Temporal Trends")
        i = img("eda_temporal_trends.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Year-over-Year Comparison")
        i = img("eda_yoy_comparison.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Weekday vs Weekend")
        i = img("eda_weekday_weekend.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Time Series Decomposition")
        i = img("eda_time_series_decomposition.png")
        if i: st.image(i, use_container_width=True)

    with tab2:
        st.subheader("Neighborhood Request Map")
        i = img("eda_neighborhood_map.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Geographic Distribution")
        i = img("eda_geographic.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Top Neighborhoods by Volume")
        df_n = pd.read_csv(os.path.join(OUT, "eda_neighborhood_counts.csv"), index_col=0)
        df_n.columns = ["Neighborhood", "Count"]
        df_n = df_n[df_n["Neighborhood"] != "Unknown"].head(15)
        st.bar_chart(df_n.set_index("Neighborhood"))
        st.subheader("Police District Analysis")
        i = img("eda_police_district_by_type.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Council District Analysis")
        i = img("eda_council_district_analysis.png")
        if i: st.image(i, use_container_width=True)

    with tab3:
        st.subheader("Response Time Distribution")
        i = img("eda_response_time.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Response Time by Request Type")
        i = img("eda_response_time_by_type.png")
        if i: st.image(i, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Outliers by Neighborhood")
            df_out = pd.read_csv(os.path.join(OUT, "eda_response_time_outliers_by_neighborhood.csv"), index_col=0)
            st.dataframe(df_out.head(15), use_container_width=True)
        with col2:
            st.subheader("Percentile Breakdown")
            df_pct = pd.read_csv(os.path.join(OUT, "eda_response_time_percentiles.csv"), index_col=0)
            st.dataframe(df_pct, use_container_width=True)

        st.subheader("Outlier Detection")
        i = img("eda_response_time_outliers.png")
        if i: st.image(i, use_container_width=True)

    with tab4:
        st.subheader("Request Type Distribution")
        i = img("eda_request_types.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Status Analysis")
        i = img("eda_status_analysis.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Department Analysis")
        i = img("eda_department_analysis.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Top Growing Request Types")
        i = img("eda_top_growing_types.png")
        if i: st.image(i, use_container_width=True)

    with tab5:
        st.subheader("Seasonal Heatmap")
        i = img("eda_seasonal_heatmap.png")
        if i: st.image(i, use_container_width=True)
        df_sh = pd.read_csv(os.path.join(OUT, "eda_seasonal_heatmap_table.csv"), index_col=0)
        st.dataframe(df_sh, use_container_width=True)
        st.subheader("Workload Variance")
        i = img("eda_workload_variance.png")
        if i: st.image(i, use_container_width=True)


# ── Classification Models ─────────────────────────────────────────────────────
elif page == "Classification Models":
    st.title("Classification Models")
    st.markdown("Target: response-time bucket — **Fast** (≤40.4h) · **Medium** (≤165.2h) · **Slow** (>165.2h)  \nSplit: chronological 80/20 (train to Mar 2024, test Mar–May 2024)")

    df = pd.read_csv(os.path.join(OUT, "classification_model_comparison.csv"))
    disp = df[["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "tuning_seconds"]].copy()
    disp.columns = ["Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Tuning Time (s)"]
    disp["Accuracy"] = (disp["Accuracy"] * 100).round(2).astype(str) + "%"
    for col in ["Macro Precision", "Macro Recall", "Macro F1"]:
        disp[col] = disp[col].round(3)
    disp["Tuning Time (s)"] = disp["Tuning Time (s)"].round(1)
    st.dataframe(disp, use_container_width=True, hide_index=True)

    st.divider()
    tab1, tab2, tab3 = st.tabs(["XGBoost", "Random Forest", "KNN Baseline"])

    with tab1:
        st.subheader("XGBoost — Best Model · 60.9% Accuracy")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", "60.92%")
        col2.metric("Macro Precision", "0.603")
        col3.metric("Macro Recall", "0.618")
        col4.metric("Macro F1", "0.588")
        i = img("xgboost_results.png")
        if i: st.image(i, use_container_width=True)
        confusion_heatmap("xgboost_confusion_matrix.csv", "XGBoost Confusion Matrix")
        st.subheader("Feature Importance")
        df_fi = pd.read_csv(os.path.join(OUT, "xgboost_feature_importance.csv"), index_col=0)
        st.bar_chart(df_fi.set_index(df_fi.columns[0])[df_fi.columns[1]].head(15))
        st.subheader("Classification Report")
        df_cr = pd.read_csv(os.path.join(OUT, "xgboost_classification_report.csv"), index_col=0)
        st.dataframe(df_cr, use_container_width=True)

    with tab2:
        st.subheader("Random Forest · 57.96% Accuracy")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", "57.96%")
        col2.metric("Macro Precision", "0.575")
        col3.metric("Macro Recall", "0.599")
        col4.metric("Macro F1", "0.570")
        i = img("rf_results.png")
        if i: st.image(i, use_container_width=True)
        confusion_heatmap("rf_confusion_matrix.csv", "Random Forest Confusion Matrix")
        st.subheader("Feature Importance")
        df_fi = pd.read_csv(os.path.join(OUT, "rf_feature_importance.csv"), index_col=0)
        st.bar_chart(df_fi.set_index(df_fi.columns[0])[df_fi.columns[1]].head(15))
        st.subheader("Classification Report")
        df_cr = pd.read_csv(os.path.join(OUT, "rf_classification_report.csv"), index_col=0)
        st.dataframe(df_cr, use_container_width=True)

    with tab3:
        st.subheader("KNN Baseline · 53.51% Accuracy")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", "53.51%")
        col2.metric("Macro Precision", "0.534")
        col3.metric("Macro Recall", "0.549")
        col4.metric("Macro F1", "0.537")
        i = img("knn_results.png")
        if i: st.image(i, use_container_width=True)
        confusion_heatmap("knn_confusion_matrix.csv", "KNN Confusion Matrix")
        st.subheader("Classification Report")
        df_cr = pd.read_csv(os.path.join(OUT, "knn_classification_report.csv"), index_col=0)
        st.dataframe(df_cr, use_container_width=True)

    st.divider()
    st.subheader("Model Comparison Chart")
    i = img("classification_model_comparison.png")
    if i: st.image(i, use_container_width=True)


# ── Time Series ───────────────────────────────────────────────────────────────
elif page == "Time Series":
    st.title("Time Series Forecasting")
    st.markdown("Monthly 311 demand forecasting — test period: **2022–2023**")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Prophet MAE", "1,003")
        st.metric("Prophet RMSE", "1,716")
        st.metric("Prophet MAPE", "11.6%")
    with col2:
        st.metric("SARIMA MAE", "1,037")
        st.metric("SARIMA RMSE", "1,787")
        st.metric("SARIMA MAPE", "11.8%")

    st.divider()
    tab1, tab2 = st.tabs(["Prophet", "SARIMA"])

    with tab1:
        st.subheader("Prophet Forecast")
        i = img("prophet_forecast.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Prophet Components")
        i = img("prophet_components.png")
        if i: st.image(i, use_container_width=True)

    with tab2:
        st.subheader("SARIMA(1,1,1)(1,1,1,12) Forecast")
        i = img("sarima_forecast.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Monthly Trend")
        i = img("monthly_trend.png")
        if i: st.image(i, use_container_width=True)


# ── Statistical Tests ─────────────────────────────────────────────────────────
elif page == "Statistical Tests":
    st.title("Statistical Tests — Equity Analysis")
    st.markdown("Testing whether response time and service status differ significantly across neighborhoods and districts.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Kruskal-Wallis H", "7,240.39")
        st.metric("p-value", "< 0.001")
        st.caption("Response time differs significantly across neighborhoods")
    with col2:
        st.metric("Chi-Square χ²", "8,676.87")
        st.metric("p-value", "< 0.001")
        st.caption("Service status distribution differs across neighborhoods")

    st.divider()
    tab1, tab2 = st.tabs(["Kruskal-Wallis", "Chi-Square"])

    with tab1:
        st.subheader("Kruskal-Wallis: Response Time by Neighborhood")
        i = img("kruskal_wallis_neighborhood.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Kruskal-Wallis: Response Time by District")
        i = img("kruskal_wallis_district.png")
        if i: st.image(i, use_container_width=True)

    with tab2:
        st.subheader("Chi-Square: Resolution Rate by District")
        i = img("chi_square_resolution_district.png")
        if i: st.image(i, use_container_width=True)
        st.subheader("Chi-Square: Type by Neighborhood")
        i = img("chi_square_type_neighborhood.png")
        if i: st.image(i, use_container_width=True)

    st.divider()
    st.subheader("Key Equity Finding")
    st.error("**2.5× response time gap:** East Side residential neighborhoods (e.g., Schiller Park: 144.7h median) vs. Central commercial areas (58.6h median). Both statistical tests confirm this disparity is not due to chance (p < 0.001).")

    df_tests = pd.read_csv(os.path.join(OUT, "eda_statistical_tests_interpreted.csv"), index_col=0)
    st.dataframe(df_tests, use_container_width=True)


# ── Clustering ────────────────────────────────────────────────────────────────
elif page == "Clustering":
    st.title("K-Means Geographic Clustering")
    st.markdown("Unsupervised clustering of neighborhoods by service demand, response time, and request type mix.")

    col1, col2 = st.columns(2)
    col1.metric("Optimal k", "3 clusters")
    col2.metric("Silhouette Score", "0.449")

    st.divider()
    st.subheader("Cluster Map")
    i = img("kmeans_clusters.png")
    if i: st.image(i, use_container_width=True)
    st.subheader("Elbow Curve")
    i = img("kmeans_elbow.png")
    if i: st.image(i, use_container_width=True)

    st.subheader("Cluster Interpretation")
    st.markdown("""
| Cluster | Profile | Neighborhoods |
|---------|---------|---------------|
| 0 | High-volume, slow response — residential East Side | Schiller Park, Masten Park, Lovejoy |
| 1 | Moderate volume, average response — mixed areas | Broadway Fillmore, Kensington-Bailey |
| 2 | Low volume, fast response — commercial/affluent | Central, Elmwood Bidwell |
""")
