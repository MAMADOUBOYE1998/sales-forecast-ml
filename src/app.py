"""Streamlit dashboard — B2B Sales Forecast vs Actuals."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from src.generate_data import generate_sales_data, PRODUCTS
from src.preprocess import add_time_features, add_lag_features, get_feature_cols
from src.train import walk_forward_validate, train_final_model

st.set_page_config(page_title="Sales Forecast", page_icon="📈", layout="wide")
st.title("📈 B2B Sales Forecasting Dashboard")
st.caption("XGBoost walk-forward forecast — synthetic B2B sales data")


@st.cache_data(show_spinner="Generating data and training model…")
def prepare_everything():
    df = generate_sales_data(n_years=4)
    df = add_time_features(df)
    df_feat, label_enc = add_lag_features(df)
    feature_cols = get_feature_cols(df_feat)
    results, metrics = walk_forward_validate(df_feat, feature_cols, n_test_months=12)
    final_model = train_final_model(df_feat, feature_cols)
    return df, df_feat, feature_cols, results, metrics, final_model, label_enc


df, df_feat, feature_cols, results, metrics, final_model, label_enc = prepare_everything()

with st.sidebar:
    st.header("Filters")
    selected_product = st.selectbox("Product line", ["All"] + PRODUCTS)
    show_confidence = st.checkbox("Show ±10% confidence band", value=True)

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"€{metrics['MAE']:,.0f}")
col2.metric("RMSE", f"€{metrics['RMSE']:,.0f}")
col3.metric("MAPE", f"{metrics['MAPE_%']}%")

st.markdown("---")

plot_data = results.copy() if selected_product == "All" else results[results["product"] == selected_product]
actuals = df_feat if selected_product == "All" else df_feat[df_feat["product"] == selected_product]

test_start = results["date"].min()

st.subheader("Forecast vs Actuals")
if selected_product != "All":
    fig = go.Figure()
    hist = actuals[actuals["date"] < test_start].sort_values("date")
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["revenue"], name="Historical", line=dict(color="#4C72B0")))
    pred = plot_data.sort_values("date")
    fig.add_trace(go.Scatter(
        x=pred["date"], y=pred["revenue"], name="Actual (test)", line=dict(color="#55A868")))
    fig.add_trace(go.Scatter(
        x=pred["date"], y=pred["predicted"], name="Forecast", line=dict(color="#DD8452", dash="dash")))
    if show_confidence:
        fig.add_trace(go.Scatter(
            x=list(pred["date"]) + list(pred["date"])[::-1],
            y=list(pred["predicted"] * 1.1) + list(pred["predicted"] * 0.9)[::-1],
            fill="toself", fillcolor="rgba(221,132,82,0.15)", line=dict(width=0),
            name="±10% band", showlegend=True))
    fig.update_layout(xaxis_title="Date", yaxis_title="Revenue (€)", height=450)
    st.plotly_chart(fig, use_container_width=True)
else:
    agg = results.groupby("date")[["revenue", "predicted"]].sum().reset_index()
    fig = px.line(agg, x="date", y=["revenue", "predicted"],
                  labels={"value": "Revenue (€)", "variable": "Series"},
                  title="Total revenue — Actual vs Forecast (all products)")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Per-product MAPE (%)")
per_prod = (
    results.groupby("product")
    .apply(lambda g: round(
        (np.abs((g["revenue"] - g["predicted"]) / g["revenue"])).mean() * 100, 2))
    .reset_index(name="MAPE_%")
    .sort_values("MAPE_%")
)
fig2 = px.bar(per_prod, x="MAPE_%", y="product", orientation="h",
              color="MAPE_%", color_continuous_scale="RdYlGn_r")
fig2.update_layout(showlegend=False)
st.plotly_chart(fig2, use_container_width=True)
