from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.monitoring.monitor import ModelMonitor

st.set_page_config(page_title="Model Performance Monitoring Dashboard", layout="wide")
st.title("Model Performance Monitoring Dashboard")

DATA_PATH = Path("data/monitoring_runs.csv")

if not DATA_PATH.exists():
    st.warning("No monitoring data found. Run `python generate_sample_data.py` first.")
    st.stop()

monitor_df = ModelMonitor.load_runs(DATA_PATH)
metric_columns = ["accuracy", "precision", "recall", "f1"]
enriched_df = ModelMonitor.add_rolling_metrics(monitor_df, metric_columns, window=3)

st.subheader("Latest Metrics")
latest = enriched_df.sort_values("run_date").iloc[-1]
cols = st.columns(5)
cols[0].metric("Accuracy", f"{latest['accuracy']:.3f}")
cols[1].metric("Precision", f"{latest['precision']:.3f}")
cols[2].metric("Recall", f"{latest['recall']:.3f}")
cols[3].metric("F1", f"{latest['f1']:.3f}")
cols[4].metric("Drifted Features", int(latest["drifted_feature_count"]))

st.subheader("Metric Trends")
selected_metric = st.selectbox("Choose metric", metric_columns)
chart_df = enriched_df[["run_date", selected_metric, f"{selected_metric}_rolling_3"]].set_index("run_date")
st.line_chart(chart_df)

st.subheader("Monitoring History")
st.dataframe(enriched_df, use_container_width=True)

performance_drop = (enriched_df[selected_metric].max() - enriched_df[selected_metric].iloc[-1]) * 100
st.info(f"Observed drop from peak {selected_metric}: {performance_drop:.2f}%")
