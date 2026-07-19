"""
InsightEd — Page 5: About
Project overview, tech stack, dataset info, and usage guide.
"""

import os
import sys
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.auth import get_authenticator, get_role, render_logout, check_auth_config_exists

st.set_page_config(page_title="About | InsightEd", page_icon="ℹ️", layout="wide")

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

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 2.5rem 2rem; background: linear-gradient(135deg, rgba(99,179,237,0.08), rgba(159,122,234,0.08)); border: 1px solid rgba(99,179,237,0.15); border-radius: 16px; margin-bottom: 2rem;'>
    <div style='font-size:3rem; margin-bottom:0.5rem;'>🎓</div>
    <h1 style='font-size:2.2rem; background: linear-gradient(90deg, #63b3ed, #9f7aea); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>InsightEd</h1>
    <p style='color:#94a3b8; font-size:1.1rem; margin-top:0.5rem;'>AI-Powered Student Dropout Prediction Dashboard</p>
    <p style='color:#64748b; font-size:0.85rem; max-width:600px; margin: 1rem auto 0;'>
        InsightEd helps academic counselors identify at-risk students early using 
        explainable AI — combining a Random Forest classifier with SHAP explanations 
        so staff understand <em>why</em> a student is flagged, not just <em>whether</em> they are.
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Problem Statement ────────────────────────────────────────────────────────
st.markdown("## 🎯 Problem Statement")
st.markdown("""
<p style='color:#94a3b8;'>
Universities generate enough enrollment, attendance, and performance data to predict dropout risk — 
but this data is rarely turned into an actionable, explainable signal for the staff who could intervene. 
Counselors need to know not just <strong style='color:#e2e8f0;'>who</strong> is at risk, 
but <strong style='color:#e2e8f0;'>why</strong>, so they can have a targeted, useful conversation with that student.
</p>
""", unsafe_allow_html=True)

# ─── Key Features ─────────────────────────────────────────────────────────────
st.markdown("## ✨ Key Features")

features = [
    ("🤖", "Random Forest Classifier", "Trained on the UCI 'Predict Students' Dropout and Academic Success' dataset (~4,400 students). SMOTE applied for class imbalance. Benchmarked against Logistic Regression."),
    ("📊", "SHAP Explainability", "Every prediction is explained using SHAP TreeExplainer — both cohort-level beeswarm plots and per-student waterfall charts showing the top risk drivers."),
    ("🎚️", "Dynamic Risk Threshold", "Counselors can tune the risk threshold (20%–80%) to match their intervention capacity — no hardcoded cutoffs."),
    ("🔒", "Role-Based Auth", "Login gate via streamlit-authenticator. Counselors see their own batches; Administrators see cross-counselor trends."),
    ("💾", "Persistent History", "Every batch is stored in SQLite with student ID, risk score, tier, timestamp, and uploader. Enables risk tracking over time."),
    ("📄", "Exportable Reports", "CSV and PDF exports per batch or per student — designed to be handed directly to a counselor for an intervention meeting."),
]

col1, col2 = st.columns(2)
for i, (icon, title, desc) in enumerate(features):
    col = col1 if i % 2 == 0 else col2
    with col:
        st.markdown(f"""
        <div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.15); border-radius:10px; padding:1.2rem; margin-bottom:1rem;'>
            <div style='font-size:1.5rem; margin-bottom:0.4rem;'>{icon}</div>
            <div style='color:#e2e8f0; font-weight:600; margin-bottom:0.3rem;'>{title}</div>
            <div style='color:#94a3b8; font-size:0.85rem;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Tech Stack ───────────────────────────────────────────────────────────────
st.markdown("## 🛠️ Tech Stack")

stack = [
    ("UI / App Framework", "Streamlit"),
    ("ML Model", "scikit-learn — Random Forest Classifier"),
    ("Class Imbalance", "imbalanced-learn — SMOTE"),
    ("Explainability", "SHAP — TreeExplainer"),
    ("Authentication", "streamlit-authenticator (bcrypt)"),
    ("Storage", "SQLite (sqlite3)"),
    ("Visualization", "Matplotlib (SHAP plots), Altair (charts)"),
    ("Data Handling", "Pandas, NumPy"),
    ("PDF Export", "fpdf2"),
    ("Dataset", "UCI ML Repository — ID 697"),
]

tech_data = {"Layer": [s[0] for s in stack], "Technology": [s[1] for s in stack]}
import pandas as pd
st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
st.markdown("## 📂 Dataset")
st.markdown("""
<div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.15); border-radius:10px; padding:1.2rem;'>
    <div style='color:#63b3ed; font-weight:600; margin-bottom:0.5rem;'>UCI — Predict Students' Dropout and Academic Success</div>
    <div style='color:#94a3b8; font-size:0.85rem; line-height:1.8;'>
        <div>🔗 <a href='https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success' target='_blank' style='color:#63b3ed;'>UCI ML Repository — Dataset ID 697</a></div>
        <div>📊 ~4,424 students across 36 features (academic, demographic, macroeconomic)</div>
        <div>🎯 Target classes: Dropout (minority), Graduate, Enrolled → binarized to Dropout vs. Non-Dropout</div>
        <div>⚖️ Class imbalance corrected with SMOTE during training</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Demo Credentials ─────────────────────────────────────────────────────────
st.markdown("## 🔑 Demo Credentials")
st.markdown("""
<div style='background:rgba(15,23,42,0.9); border:1px solid rgba(255,165,0,0.3); border-radius:10px; padding:1.2rem;'>
    <div style='color:#ffa502; font-weight:600; margin-bottom:0.5rem;'>⚠️ For demonstration purposes only</div>
    <table style='color:#94a3b8; font-size:0.9rem; border-collapse:collapse; width:100%;'>
        <tr style='border-bottom:1px solid rgba(99,179,237,0.1);'>
            <th style='text-align:left; padding:0.5rem; color:#e2e8f0;'>Username</th>
            <th style='text-align:left; padding:0.5rem; color:#e2e8f0;'>Password</th>
            <th style='text-align:left; padding:0.5rem; color:#e2e8f0;'>Role</th>
            <th style='text-align:left; padding:0.5rem; color:#e2e8f0;'>Access</th>
        </tr>
        <tr style='border-bottom:1px solid rgba(99,179,237,0.05);'>
            <td style='padding:0.5rem;'><code>admin</code></td>
            <td style='padding:0.5rem;'><code>admin123</code></td>
            <td style='padding:0.5rem;'><span style='color:#63b3ed;'>Administrator</span></td>
            <td style='padding:0.5rem;'>All pages + Admin View</td>
        </tr>
        <tr>
            <td style='padding:0.5rem;'><code>counselor</code></td>
            <td style='padding:0.5rem;'><code>counselor123</code></td>
            <td style='padding:0.5rem;'><span style='color:#9f7aea;'>Counselor</span></td>
            <td style='padding:0.5rem;'>Upload, Dashboard, Evaluation</td>
        </tr>
    </table>
</div>
""", unsafe_allow_html=True)
