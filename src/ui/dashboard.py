from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List
import time
import streamlit.components.v1 as components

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

rows_scores = st.sidebar.slider("Score rows (history)", min_value=500, max_value=20000, value=5000, step=500)
rows_events = st.sidebar.slider("Event rows (table)", min_value=100, max_value=5000, value=1000, step=100)
interval_ms = st.sidebar.slider("Refresh interval (ms)", min_value=500, max_value=5000, value=1000, step=100)
live = st.sidebar.toggle("Live update", value=True)

chart_ph = st.empty()
table_ph = st.empty()
msg_ph = st.empty()
stats_ph = st.empty()


def render_once() -> None:
	scores_df = load_scores(rows_scores)
	events_df = load_features(rows_events)
	if scores_df.empty:
		msg_ph.info("No data yet. Start the demo producer.")
		return
	msg_ph.empty()
	# Status line
	last_ts = int(scores_df["ts"].max()) if not scores_df.empty else 0
	stats_ph.write(f"DB: {DB_PATH} | rows(scores)={len(scores_df)} rows(events)={len(events_df)} | last_ts={last_ts}")
	col1, col2 = st.columns(2)
	with col1:
		st.subheader("Per-Agent Scores (live)")
		chart_ph.line_chart(scores_df.pivot_table(index="ts", columns="agent", values="score").fillna(0.0))
	with col2:
		st.subheader("Recent Events (live)")
		# Show most recent chunk prominently
		table_ph.dataframe(events_df.tail(200), width="stretch")


render_once()

# Reliable auto-refresh using Streamlit's rerun()
if live:
	time.sleep(interval_ms / 1000.0)
	st.rerun()
