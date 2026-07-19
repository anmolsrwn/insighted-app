"""
InsightEd — Page 3: Model Evaluation
Precision, recall, F1, ROC-AUC, confusion matrix, RF vs LR comparison.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.auth import get_authenticator, get_role, render_logout, check_auth_config_exists

st.set_page_config(page_title="Model Evaluation | InsightEd", page_icon="🏆", layout="wide")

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

# ─── Load Metrics ─────────────────────────────────────────────────────────────
METRICS_PATH = os.path.join(BASE_DIR, "model", "eval_metrics.json")

st.markdown("# 🏆 Model Evaluation")
st.markdown("<p style='color:#94a3b8;'>Performance metrics for the trained Random Forest classifier on the UCI dropout dataset hold-out test set.</p>", unsafe_allow_html=True)

if not os.path.exists(METRICS_PATH):
    st.warning("⚠️ Evaluation metrics not found. Please run `python model/train_model.py` first.")
    st.code("python model/train_model.py", language="bash")
    st.stop()

with open(METRICS_PATH) as f:
    metrics = json.load(f)

rf = metrics.get("random_forest", {})
lr = metrics.get("logistic_regression", {})

# ─── RF Headline Metrics ──────────────────────────────────────────────────────
st.markdown("### 🌲 Random Forest — Dropout Class Performance")
st.markdown("<p style='color:#94a3b8; font-size:0.85rem;'>Precision, Recall, and F1 are computed specifically for the <em>dropout</em> (minority) class — not average accuracy.</p>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
metric_style = "background: rgba(13,27,46,0.9); border: 1px solid rgba(99,179,237,0.25); border-radius:12px; padding:1.2rem; text-align:center;"

def metric_card(col, label, value, color="#63b3ed", desc=""):
    col.markdown(f"""
    <div style='{metric_style}'>
        <div style='color:{color}; font-size:2rem; font-weight:700;'>{value:.3f}</div>
        <div style='color:#e2e8f0; font-weight:600; margin-top:0.3rem;'>{label}</div>
        <div style='color:#64748b; font-size:0.75rem; margin-top:0.2rem;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

metric_card(c1, "Precision", rf.get("precision", 0), "#63b3ed", "Correct of those flagged")
metric_card(c2, "Recall", rf.get("recall", 0), "#f56565", "Dropouts actually caught")
metric_card(c3, "F1 Score", rf.get("f1", 0), "#9f7aea", "Precision-recall balance")
metric_card(c4, "ROC-AUC", rf.get("roc_auc", 0), "#48bb78", "Discrimination ability")

# ─── Confusion Matrix ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Confusion Matrix (Random Forest)")

cm = rf.get("confusion_matrix")
if cm:
    cm_arr = np.array(cm)

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111)
    fig.set_facecolor("#0d1b2e")
    ax.set_facecolor("#0d1b2e")

    im = ax.imshow(cm_arr, cmap="Blues", aspect="auto")

    labels = ["Not Dropout", "Dropout"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#e2e8f0", fontsize=10)
    ax.set_yticklabels(labels, color="#e2e8f0", fontsize=10)
    ax.set_xlabel("Predicted", color="#94a3b8", fontsize=11)
    ax.set_ylabel("Actual", color="#94a3b8", fontsize=11)
    ax.set_title("Confusion Matrix", color="#e2e8f0", fontsize=12, pad=10)

    for i in range(2):
        for j in range(2):
            val = cm_arr[i, j]
            color = "white" if val > cm_arr.max() / 2 else "#e2e8f0"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=16, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_edgecolor("#2d4a7a")

    plt.tight_layout()
    colf1, colf2 = st.columns([1, 2])
    with colf1:
        st.pyplot(fig, use_container_width=True)
    plt.close("all")

    with colf2:
        tn, fp, fn, tp = cm_arr.ravel()
        st.markdown(f"""
        <div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.15); border-radius:10px; padding:1.2rem;'>
            <div style='color:#94a3b8; font-size:0.85rem; line-height:1.8;'>
                <div>✅ <strong style='color:#48bb78;'>True Positives (TP):</strong> <span style='color:#e2e8f0;'>{tp}</span> — Correctly predicted dropout</div>
                <div>✅ <strong style='color:#48bb78;'>True Negatives (TN):</strong> <span style='color:#e2e8f0;'>{tn}</span> — Correctly predicted non-dropout</div>
                <div>❌ <strong style='color:#f56565;'>False Positives (FP):</strong> <span style='color:#e2e8f0;'>{fp}</span> — Non-dropouts flagged as risk</div>
                <div>❌ <strong style='color:#f56565;'>False Negatives (FN):</strong> <span style='color:#e2e8f0;'>{fn}</span> — Dropouts missed by model</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Model Comparison Table ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("### ⚖️ Model Comparison: Random Forest vs Logistic Regression")
st.markdown("<p style='color:#94a3b8; font-size:0.85rem;'>Both models were trained on the same SMOTE-balanced dataset. Random Forest was selected based on the precision-recall tradeoff for the dropout class.</p>", unsafe_allow_html=True)

comparison_data = {
    "Metric": ["Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Random Forest 🌲": [
        rf.get("precision", 0), rf.get("recall", 0),
        rf.get("f1", 0), rf.get("roc_auc", 0)
    ],
    "Logistic Regression 📉": [
        lr.get("precision", 0), lr.get("recall", 0),
        lr.get("f1", 0), lr.get("roc_auc", 0)
    ],
}
comp_df = pd.DataFrame(comparison_data)

def highlight_winner(row):
    rf_val = row["Random Forest 🌲"]
    lr_val = row["Logistic Regression 📉"]
    styles = ["", "", ""]
    if rf_val > lr_val:
        styles[1] = "background-color: rgba(72,187,120,0.2); color: #86efac; font-weight: 600;"
        styles[2] = ""
    elif lr_val > rf_val:
        styles[1] = ""
        styles[2] = "background-color: rgba(72,187,120,0.2); color: #86efac; font-weight: 600;"
    else:
        styles[1] = styles[2] = "color: #94a3b8;"
    return styles

styled_comp = comp_df.style.apply(highlight_winner, axis=1, subset=["Metric", "Random Forest 🌲", "Logistic Regression 📉"])
st.dataframe(styled_comp.format({"Random Forest 🌲": "{:.4f}", "Logistic Regression 📉": "{:.4f}"}), use_container_width=True)

# ─── Dataset Info ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Training Details")
info_col1, info_col2 = st.columns(2)
with info_col1:
    st.markdown(f"""
    <div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.15); border-radius:10px; padding:1rem;'>
        <div style='color:#63b3ed; font-weight:600; margin-bottom:0.5rem;'>Dataset</div>
        <div style='color:#94a3b8; font-size:0.85rem; line-height:1.8;'>
            <div>📂 UCI "Predict Students Dropout and Academic Success"</div>
            <div>🔢 Features: <strong style='color:#e2e8f0;'>{rf.get("n_features", "—")}</strong></div>
            <div>📈 Train samples (after SMOTE): <strong style='color:#e2e8f0;'>{rf.get("n_train_samples", "—")}</strong></div>
            <div>🧪 Test samples: <strong style='color:#e2e8f0;'>{rf.get("n_test_samples", "—")}</strong></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with info_col2:
    st.markdown("""
    <div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.15); border-radius:10px; padding:1rem;'>
        <div style='color:#63b3ed; font-weight:600; margin-bottom:0.5rem;'>Methodology</div>
        <div style='color:#94a3b8; font-size:0.85rem; line-height:1.8;'>
            <div>⚖️ SMOTE applied to balance dropout class</div>
            <div>📐 StandardScaler for feature normalization</div>
            <div>🔀 80/20 stratified train/test split</div>
            <div>🌲 RF: 200 trees, depth 12, balanced class weights</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
