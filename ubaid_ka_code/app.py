import streamlit as st
import pandas as pd
import plotly.express as px

# ============================
# Page Configuration
# ============================
st.set_page_config(
    page_title="Supplier Risk Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# ============================
# Title
# ============================
st.title("📊 Intelligence Dashboard")
st.caption("Machine Learning–Based Supplier Risk Monitoring System")

# ============================
# Load Data
# ============================
@st.cache_data
def load_data():
    return pd.read_csv("final_supplier_risk_scores.csv")

df = load_data()

# ============================
# Data Cleaning (Safe)
# ============================
df["final_risk_category"] = (
    df["final_risk_category"]
    .astype(str)
    .str.strip()
    .str.capitalize()
)

df["final_risk_score_0_100"] = pd.to_numeric(
    df["final_risk_score_0_100"],
    errors="coerce"
)

df = df.dropna(subset=["final_risk_score_0_100"])

# ============================
# Sidebar Controls
# ============================
st.sidebar.header("🔎 Filters")

risk_filter = st.sidebar.multiselect(
    "Risk Category",
    options=df["final_risk_category"].unique().tolist(),
    default=df["final_risk_category"].unique().tolist()
)

score_min = float(df["final_risk_score_0_100"].min())
score_max = float(df["final_risk_score_0_100"].max())

score_range = st.sidebar.slider(
    "Risk Score Range (0–100)",
    score_min,
    score_max,
    (score_min, score_max)
)

search_supplier = st.sidebar.text_input("Search Supplier ID")

# ============================
# What-If Analysis
# ============================
st.sidebar.subheader("⚖️ What-If Analysis")
w_struct = st.sidebar.slider("Structural Risk Weight", 0.0, 1.0, 0.6)
w_dis = 1.0 - w_struct

# ============================
# Apply Filters
# ============================
df_filtered = df[
    (df["final_risk_category"].isin(risk_filter)) &
    (df["final_risk_score_0_100"].between(score_range[0], score_range[1]))
]

if search_supplier:
    df_filtered = df_filtered[
        df_filtered["Supplier_ID"].astype(str).str.contains(search_supplier)
    ]

# ============================
# Empty State
# ============================
if df_filtered.empty:
    st.warning("⚠ No suppliers match the selected filters.")

# ============================
# KPIs
# ============================
st.subheader("📌 Key Risk Indicators")

col1, col2, col3, col4 = st.columns(4)

total_suppliers = len(df_filtered)
low_count = int((df_filtered["final_risk_category"] == "Low").sum())
medium_count = int((df_filtered["final_risk_category"] == "Medium").sum())
high_count = int((df_filtered["final_risk_category"] == "High").sum())

avg_risk = round(df_filtered["final_risk_score_0_100"].mean(), 2) if total_suppliers else 0

col1.metric("Total Suppliers", total_suppliers)
col2.metric("Low Risk", low_count)
col3.metric("Medium Risk", medium_count)
col4.metric("Average Risk Score", avg_risk)

# ============================
# High-Risk Alert
# ============================
if high_count > 0:
    st.error(f"🚨 ALERT: {high_count} suppliers are classified as HIGH RISK!")

st.divider()

# ============================
# Risk Summary Table
# ============================
st.subheader("📋 Risk Summary")

risk_summary = (
    df_filtered["final_risk_category"]
    .value_counts()
    .reset_index()
)
risk_summary.columns = ["Risk Category", "Count"]

st.dataframe(risk_summary, use_container_width=True)

# ============================
# Risk Category Distribution
# ============================
st.subheader("📊 Risk Category Distribution")

fig_bar = px.bar(
    risk_summary,
    x="Risk Category",
    y="Count",
    color="Risk Category",
    color_discrete_map={
        "Low": "green",
        "Medium": "orange",
        "High": "red"
    }
)

st.plotly_chart(fig_bar, use_container_width=True)

# ============================
# Risk Score Distribution
# ============================
st.subheader("📈 Risk Score Distribution (0–100)")

fig_hist = px.histogram(
    df_filtered,
    x="final_risk_score_0_100",
    nbins=25,
    color="final_risk_category",
    color_discrete_map={
        "Low": "green",
        "Medium": "orange",
        "High": "red"
    }
)

st.plotly_chart(fig_hist, use_container_width=True)

# ============================
# Risk Banding
# ============================
st.subheader("🧭 Risk Bands")

def risk_band(score):
    if score < 25:
        return "Very Low"
    elif score < 50:
        return "Low"
    elif score < 75:
        return "Medium"
    else:
        return "High"

df_filtered["risk_band"] = df_filtered["final_risk_score_0_100"].apply(risk_band)

band_counts = df_filtered["risk_band"].value_counts().reset_index()
band_counts.columns = ["Risk Band", "Count"]

fig_pie = px.pie(
    band_counts,
    names="Risk Band",
    values="Count",
    hole=0.4
)

st.plotly_chart(fig_pie, use_container_width=True)

# ============================
# Supplier Ranking
# ============================
st.subheader("🥇 Supplier Risk Ranking")

df_filtered["risk_rank"] = df_filtered["final_risk_score_0_100"].rank(
    ascending=False, method="dense"
)

st.dataframe(
    df_filtered.sort_values("risk_rank").head(10),
    use_container_width=True
)

# ============================
# Explainability
# ============================
st.subheader("🧠 Risk Explainability")

st.info(
    "Final Risk Score is computed as:\n\n"
    "**Final Score = 0.6 × Structural Risk + 0.4 × Disruption Risk**\n\n"
    "Structural risk reflects long-term supplier performance, while "
    "disruption risk captures external uncertainties."
)

# ============================
# Supplier Drill-Down
# ============================
st.subheader("🔍 Supplier Drill-Down")

selected_supplier = st.selectbox(
    "Select a Supplier",
    df_filtered["Supplier_ID"].unique()
)

supplier_row = df_filtered[
    df_filtered["Supplier_ID"] == selected_supplier
]

st.dataframe(supplier_row, use_container_width=True)

# ============================
# Full Table
# ============================
st.subheader("📄 All Suppliers")

st.dataframe(
    df_filtered.sort_values("final_risk_score_0_100", ascending=False),
    use_container_width=True
)

# ============================
# Download
# ============================
st.subheader("⬇ Download Results")

st.download_button(
    "Download Filtered Results (CSV)",
    df_filtered.to_csv(index=False),
    "filtered_supplier_risk_scores.csv",
    "text/csv"
)

st.markdown("---")
st.markdown(
    "✅ **System Capabilities:** ML-based risk scoring • Supplier prioritization "
    "• Explainable analytics • What-if analysis • Decision support"
)
