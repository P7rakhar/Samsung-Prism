from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st


DB_PATH = Path("./local_data/events.db")


def load_scores(limit: int = 5000) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["ts", "agent", "score"])
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            f"SELECT ts, agent, score FROM scores ORDER BY ts DESC LIMIT {int(limit)};",
            conn,
        )
    return df.sort_values("ts")


def load_features(limit: int = 1000) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["ts", "agent", "feature", "value"])
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            f"SELECT ts, agent, feature, value FROM events ORDER BY ts DESC LIMIT {int(limit)};",
            conn,
        )
    return df.sort_values("ts")


st.set_page_config(page_title="On-Device Anomaly Detection", layout="wide")
st.title("On-Device Multi-Agent Anomaly Detection (Local Dashboard)")

st.sidebar.header("Instructions")
st.sidebar.write("1. In a terminal, run: `python -m src.run_demo` to stream data.")
st.sidebar.write("2. Keep this dashboard open to visualize scores.")

limit = st.sidebar.slider("Rows to load", min_value=500, max_value=20000, value=5000, step=500)

scores = load_scores(limit)
features = load_features(limit // 5)

if scores.empty:
    st.info("No data yet. Start the demo producer.")
else:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Per-Agent Scores")
        st.line_chart(scores.pivot_table(index="ts", columns="agent", values="score").fillna(0.0))
    with col2:
        st.subheader("Recent Events (sample)")
        st.dataframe(features.tail(200), use_container_width=True)




