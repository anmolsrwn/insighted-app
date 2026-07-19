"""
InsightEd — Page 1: Upload & Predict
CSV upload, validation, batch inference, SHAP computation, and DB persistence.
"""

import os
import sys
import uuid
import pickle
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.auth import get_authenticator, get_role, render_logout, check_auth_config_exists
from utils.db import init_db, save_predictions
from utils.preprocess import validate_csv, prepare_features, load_feature_names
from utils.predict import batch_predict
from utils.explain import get_explainer, get_shap_values, get_global_shap_figure, get_feature_importance_df

st.set_page_config(page_title="Upload & Predict | InsightEd", page_icon="📤", layout="wide")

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

# ─── Load artifacts ───────────────────────────────────────────────────────────
model = st.session_state.get("model")
scaler = st.session_state.get("scaler")

if model is None or scaler is None:
    MODEL_PATH = os.path.join(BASE_DIR, "model", "dropout_model.pkl")
    SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        st.session_state["model"] = model
        st.session_state["scaler"] = scaler
    else:
        st.error("⚠️ Model not found. Please run `python model/train_model.py` to train the model first.")
        st.info("```bash\ncd insighted_streamlit\npython model/train_model.py\n```")
        st.stop()

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 📤 Upload & Predict")
st.markdown("<p style='color:#94a3b8;'>Upload a student roster CSV to generate dropout risk predictions.</p>", unsafe_allow_html=True)

# ─── Threshold Slider ─────────────────────────────────────────────────────────
st.markdown("---")
col_t1, col_t2 = st.columns([2, 1])
with col_t1:
    threshold_pct = st.slider(
        "🎚️ Risk Threshold",
        min_value=20,
        max_value=80,
        value=50,
        step=1,
        format="%d%%",
        help="Students with predicted dropout probability ≥ this value are flagged as **High Risk**. Lower = more sensitive; Higher = more conservative."
    )
    threshold = threshold_pct / 100.0
with col_t2:
    st.markdown(f"""
    <div style='background: rgba(99,179,237,0.1); border: 1px solid rgba(99,179,237,0.3); border-radius: 10px; padding: 1rem; margin-top: 1.5rem;'>
        <div style='color:#63b3ed; font-weight:600; font-size:1.2rem;'>{threshold_pct}%</div>
        <div style='color:#94a3b8; font-size:0.8rem;'>Current threshold</div>
        <div style='color:#64748b; font-size:0.75rem; margin-top:0.3rem;'>Medium: ≥{int(threshold_pct * 0.6)}%</div>
    </div>
    """, unsafe_allow_html=True)

# ─── File Upload ──────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📂 Upload Student Roster CSV")

sample_path = os.path.join(BASE_DIR, "data", "sample_students.csv")
if os.path.exists(sample_path):
    with open(sample_path, "rb") as f:
        st.download_button(
            "⬇️ Download Synthetic Test Data (50 students)",
            data=f.read(),
            file_name="synthetic_students.csv",
            mime="text/csv",
            help="Download a dynamically generated 50-student dataset to test predictions and SHAP explanations."
        )

uploaded_file = st.file_uploader(
    "Drop your CSV here or click to browse",
    type=["csv"],
    help="CSV must include `student_id` and all model feature columns."
)

if uploaded_file is None:
    st.markdown("""
    <div style='text-align:center; padding:2rem; color:#4a5568;'>
        <div style='font-size:2rem;'>📋</div>
        <div>Upload a CSV to begin</div>
        <div style='font-size:0.8rem; margin-top:0.4rem;'>Download the sample CSV above to see the required format</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Load & Validate ──────────────────────────────────────────────────────────
df_raw = pd.read_csv(uploaded_file)
st.markdown(f"**Uploaded:** `{uploaded_file.name}` — {len(df_raw):,} rows × {len(df_raw.columns)} columns")

is_valid, validation_msgs = validate_csv(df_raw)

for msg in validation_msgs:
    if msg.startswith("❌"):
        st.error(msg)
    else:
        st.warning(msg)

if not is_valid:
    st.stop()

with st.expander("👁️ Preview uploaded data (first 5 rows)", expanded=False):
    st.dataframe(df_raw.head(), use_container_width=True)

# ─── Run Predictions ──────────────────────────────────────────────────────────
if st.button("🚀 Run Predictions", type="primary", use_container_width=True):
    with st.spinner("⚙️ Running inference and computing SHAP explanations..."):
        try:
            X_scaled, df_clean, feature_names, dropped = prepare_features(df_raw, scaler)

            if dropped > 0:
                st.warning(f"⚠️ {dropped} row(s) with missing values were dropped before inference.")

            # Batch predict
            results_df = batch_predict(df_clean, X_scaled, model, threshold, feature_names)

            # SHAP explanations
            explainer = get_explainer(model)
            shap_vals = get_shap_values(explainer, X_scaled)



            # Generate batch ID
            batch_id = str(uuid.uuid4())[:8].upper()

            # Persist to SQLite
            init_db()
            save_predictions(results_df[["student_id", "risk_score", "risk_tier"]], batch_id, username, threshold)

            # Store in session state for Dashboard page
            st.session_state["results_df"] = results_df
            st.session_state["X_scaled"] = X_scaled
            st.session_state["shap_vals"] = shap_vals
            st.session_state["feature_names"] = feature_names
            st.session_state["explainer"] = explainer
            st.session_state["batch_id"] = batch_id
            st.session_state["threshold"] = threshold

            st.success(f"✅ Predictions complete! **Batch ID: {batch_id}** — {len(results_df):,} students scored.")

        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            st.exception(e)
            st.stop()

    # ─── Summary Metrics ──────────────────────────────────────────────────────
    high = (results_df["risk_tier"] == "High").sum()
    medium = (results_df["risk_tier"] == "Medium").sum()
    low = (results_df["risk_tier"] == "Low").sum()

    st.markdown("### 📊 Cohort Risk Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", len(results_df))
    c2.metric("🔴 High Risk", high, delta=f"{high/len(results_df)*100:.1f}%", delta_color="inverse")
    c3.metric("🟡 Medium Risk", medium)
    c4.metric("🟢 Low Risk", low, delta=f"{low/len(results_df)*100:.1f}%")

    # ─── Global SHAP Summary ──────────────────────────────────────────────────
    st.markdown("### 🌐 Cohort-Level Feature Importance (SHAP)")
    st.markdown("<p style='color:#94a3b8; font-size:0.9rem;'>The beeswarm plot shows how each feature pushes predictions toward dropout (red) or away (blue) across all students.</p>", unsafe_allow_html=True)

    try:
        shap_fig = get_global_shap_figure(shap_vals, feature_names, max_display=15)
        st.pyplot(shap_fig, use_container_width=True)
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception as e:
        st.warning(f"⚠️ SHAP summary plot could not render: {e}")
        # Fallback: bar chart
        importance_df = get_feature_importance_df(shap_vals, feature_names)
        st.bar_chart(importance_df.set_index("Feature")["Mean |SHAP|"].head(15))

    st.info("📋 Head to the **Dashboard** page to drill into individual students and export reports.")
