"""
InsightEd — Page 4: Admin View (Admin Only)
Cross-batch historical trends from SQLite, counselor breakdown, timeline charts.
"""

import os
import sys
import pandas as pd
import streamlit as st
import altair as alt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.auth import get_authenticator, get_role, render_logout, require_role, check_auth_config_exists
from utils.db import get_history, get_batch_summary, init_db

st.set_page_config(page_title="Admin View | InsightEd", page_icon="🔑", layout="wide")

# ─── Auth Guard ───────────────────────────────────────────────────────────────
check_auth_config_exists()
authenticator, _ = get_authenticator()
auth_status = st.session_state.get("authentication_status")
username = st.session_state.get("username")
name = st.session_state.get("name")

if not auth_status:
    st.error("🔒 Please log in from the Home page first.")
    st.stop()

role = get_role(username)
with st.sidebar:
    st.markdown(f"**👤 {name}** · `{role}`")
    render_logout(authenticator)

# Admin-only
require_role(username, "admin")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🔑 Admin View — Historical Trends")
st.markdown("<p style='color:#94a3b8;'>Cross-batch, cross-counselor analytics from all uploaded prediction batches.</p>", unsafe_allow_html=True)

init_db()

# ─── Load Data ────────────────────────────────────────────────────────────────
history_df = get_history(admin=True)
batch_df = get_batch_summary(admin=True)

if history_df.empty:
    st.info("📭 No prediction history yet. Upload student CSV files first to generate data.")
    st.stop()

# ─── Summary KPIs ─────────────────────────────────────────────────────────────
total_students = len(history_df["student_id"].unique())
total_batches = len(batch_df)
total_counselors = len(history_df["uploaded_by"].unique())
avg_risk = history_df["risk_score"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Unique Students Scored", f"{total_students:,}")
c2.metric("Total Batches Uploaded", total_batches)
c3.metric("Active Counselors", total_counselors)
c4.metric("Avg. Risk Score (All Time)", f"{avg_risk:.1%}")

# ─── Batch History Table ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Batch Upload History")

if not batch_df.empty:
    batch_display = batch_df.copy()
    batch_display["upload_time"] = pd.to_datetime(batch_display["upload_time"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M").fillna("Unknown")
    batch_display["avg_risk_score"] = batch_display["avg_risk_score"].map("{:.1%}".format)
    st.dataframe(batch_display, use_container_width=True)
else:
    st.info("No batch data available.")

# ─── Risk Trend Over Time ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 Risk Distribution Over Time")

history_df["timestamp"] = pd.to_datetime(history_df["timestamp"], utc=True, errors="coerce")
history_df["date"] = history_df["timestamp"].dt.date.astype(str)

timeline_df = (
    history_df.groupby(["date", "risk_tier"])
    .size()
    .reset_index(name="count")
)

if not timeline_df.empty:
    color_scale = alt.Scale(
        domain=["High", "Medium", "Low"],
        range=["#ff4757", "#ffa502", "#2ed573"]
    )

    chart = alt.Chart(timeline_df).mark_bar().encode(
        x=alt.X("date:T", title="Upload Date", axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8")),
        y=alt.Y("count:Q", title="Number of Students", axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8")),
        color=alt.Color("risk_tier:N", scale=color_scale, legend=alt.Legend(titleColor="#94a3b8", labelColor="#e2e8f0")),
        tooltip=["date:T", "risk_tier:N", "count:Q"]
    ).properties(
        height=300,
    ).configure_view(
        fill="#0d1b2e",
        stroke="#2d4a7a"
    ).configure_axis(
        gridColor="#1e3a5f",
    )
    st.altair_chart(chart, use_container_width=True)

# ─── Avg Risk Score Over Time ─────────────────────────────────────────────────
st.markdown("### 📉 Average Risk Score Trend")
avg_by_date = history_df.groupby("date")["risk_score"].mean().reset_index()
avg_by_date.columns = ["date", "avg_risk_score"]

if not avg_by_date.empty:
    line_chart = alt.Chart(avg_by_date).mark_line(
        color="#63b3ed", strokeWidth=2.5, point=alt.OverlayMarkDef(color="#63b3ed", size=60)
    ).encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8")),
        y=alt.Y("avg_risk_score:Q", title="Avg Risk Score", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8", format=".0%")),
        tooltip=["date:T", alt.Tooltip("avg_risk_score:Q", format=".1%")]
    ).properties(height=250).configure_view(
        fill="#0d1b2e", stroke="#2d4a7a"
    ).configure_axis(gridColor="#1e3a5f")
    st.altair_chart(line_chart, use_container_width=True)

# ─── Per-Counselor Breakdown ──────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 👥 Counselor-Level Breakdown")

counselor_df = (
    history_df.groupby("uploaded_by")
    .agg(
        total_students=("student_id", "count"),
        batches=("batch_id", "nunique"),
        high_risk=("risk_tier", lambda x: (x == "High").sum()),
        avg_risk=("risk_score", "mean"),
        last_upload=("timestamp", "max"),
    )
    .reset_index()
    .rename(columns={"uploaded_by": "Counselor"})
)
counselor_df["avg_risk"] = counselor_df["avg_risk"].map("{:.1%}".format)
counselor_df["last_upload"] = counselor_df["last_upload"].dt.strftime("%Y-%m-%d %H:%M")
st.dataframe(counselor_df, use_container_width=True)

# ─── Student Risk History ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🕒 Student Risk Over Time")
st.markdown("<p style='color:#94a3b8; font-size:0.85rem;'>Track a specific student's risk score across multiple batch uploads.</p>", unsafe_allow_html=True)

all_students = sorted(history_df["student_id"].unique().tolist())
selected_student = st.selectbox("Select Student ID", all_students)

if selected_student:
    student_hist = history_df[history_df["student_id"] == selected_student].sort_values("timestamp")
    if not student_hist.empty:
        st.markdown(f"**{selected_student}** — {len(student_hist)} records")

        student_chart = alt.Chart(student_hist).mark_line(
            color="#9f7aea", strokeWidth=2, point=alt.OverlayMarkDef(color="#9f7aea", size=60)
        ).encode(
            x=alt.X("timestamp:T", title="Upload Time"),
            y=alt.Y("risk_score:Q", title="Risk Score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            tooltip=["timestamp:T", alt.Tooltip("risk_score:Q", format=".1%"), "risk_tier:N", "uploaded_by:N"]
        ).properties(height=220).configure_view(
            fill="#0d1b2e", stroke="#2d4a7a"
        ).configure_axis(gridColor="#1e3a5f", labelColor="#94a3b8", titleColor="#94a3b8")
        st.altair_chart(student_chart, use_container_width=True)
        st.dataframe(student_hist[["timestamp", "batch_id", "risk_score", "risk_tier", "threshold", "uploaded_by"]].reset_index(drop=True), use_container_width=True)
