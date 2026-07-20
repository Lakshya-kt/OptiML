"""
Streamlit dashboard - run with: streamlit run dashboard/app.py
Reads reports/leaderboard.csv produced by run_pipeline.py.
"""
import pandas as pd
import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from visualization.pareto import plot_pareto, recommend

st.set_page_config(page_title="OptiML Compression Dashboard", layout="wide")
st.title("OptiML — Model Compression Benchmark Dashboard")

try:
    df = pd.read_csv("reports/leaderboard.csv")
except FileNotFoundError:
    st.warning("No results yet. Run `python run_pipeline.py` first.")
    st.stop()

st.subheader("Leaderboard")
st.dataframe(df, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Accuracy vs Model Size")
    st.pyplot(plot_pareto(df, "size_mb", "accuracy"))
with col2:
    st.subheader("Accuracy vs Latency")
    st.pyplot(plot_pareto(df, "latency_ms", "accuracy"))

st.subheader("Recommendation")
priority = st.selectbox("Your priority", ["mobile", "accuracy", "smallest", "balanced"])
st.success(recommend(df, priority))
