"""
InsightEd — Main App Entry Point
Authentication gate with role-aware navigation.
Loads model/scaler artifacts once via @st.cache_resource.
"""

import os
import sys
import pickle
import streamlit as st

# ─── Page Config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="InsightEd — AI Dropout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global reset */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2e 50%, #0a1628 100%);
    min-height: 100vh;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2e 0%, #0a1628 100%);
    border-right: 1px solid rgba(99, 179, 237, 0.15);
}
[data-testid="stSidebar"] .stMarkdown p {
    color: #94a3b8;
    font-size: 0.85rem;
}

/* Cards / containers */
.metric-card {
    background: linear-gradient(135deg, rgba(16, 30, 54, 0.9), rgba(20, 40, 70, 0.7));
    border: 1px solid rgba(99, 179, 237, 0.2);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    backdrop-filter: blur(10px);
    transition: border-color 0.2s ease, transform 0.15s ease;
}
.metric-card:hover {
    border-color: rgba(99, 179, 237, 0.5);
    transform: translateY(-2px);
}

/* Risk tier badges */
.badge-high   { background:#ff4757; color:#fff; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; }
.badge-medium { background:#ffa502; color:#fff; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; }
.badge-low    { background:#2ed573; color:#000; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; }

/* Headers */
h1, h2, h3 { color: #e2e8f0 !important; }
h1 { background: linear-gradient(90deg, #63b3ed, #9f7aea); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1a56db, #7e3af2);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

/* File uploader */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(99, 179, 237, 0.35) !important;
    border-radius: 12px !important;
    background: rgba(10, 25, 50, 0.4) !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(13, 27, 46, 0.8);
    border: 1px solid rgba(99, 179, 237, 0.15);
    border-radius: 10px;
}

/* Slider */
.stSlider > div > div > div { background: #63b3ed; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { background: transparent; border-bottom: 1px solid rgba(99, 179, 237, 0.2); }
.stTabs [data-baseweb="tab"] { color: #94a3b8; font-weight: 500; }
.stTabs [aria-selected="true"] { color: #63b3ed !important; border-bottom: 2px solid #63b3ed; }

/* DataFrames */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #2d4a7a; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "dropout_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

# ─── Cached Model Loading ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_scaler():
    if not os.path.exists(SCALER_PATH):
        return None
    with open(SCALER_PATH, "rb") as f:
        return pickle.load(f)

# ─── Authentication ───────────────────────────────────────────────────────────
# Add utils to path
sys.path.insert(0, BASE_DIR)
from utils.auth import get_authenticator, get_role, render_logout, check_auth_config_exists
from utils.db import init_db

# Initialize DB
init_db()

# Check config exists BEFORE calling get_authenticator (which is cached and can't show errors)
check_auth_config_exists()
authenticator, config = get_authenticator()

# Login widget
try:
    authenticator.login(location="main")
except TypeError:
    authenticator.login("Login", "main")

name = st.session_state.get("name")
auth_status = st.session_state.get("authentication_status")
username = st.session_state.get("username")

# ─── Unauthenticated View ─────────────────────────────────────────────────────
if not auth_status:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align:center; padding: 3rem 2rem;'>
            <div style='font-size: 4rem; margin-bottom: 1rem;'>🎓</div>
            <h1 style='font-size: 2.5rem; margin-bottom: 0.5rem;'>InsightEd</h1>
            <p style='color: #94a3b8; font-size: 1.1rem; margin-bottom: 2rem;'>
                AI-Powered Student Dropout Prediction Dashboard
            </p>
            <div style='display:flex; gap: 1rem; justify-content: center; flex-wrap: wrap; margin-bottom: 2rem;'>
                <div style='background: rgba(99,179,237,0.1); border: 1px solid rgba(99,179,237,0.3); border-radius: 8px; padding: 0.6rem 1.2rem; color: #63b3ed; font-size: 0.9rem;'>🤖 Random Forest + SHAP</div>
                <div style='background: rgba(159,122,234,0.1); border: 1px solid rgba(159,122,234,0.3); border-radius: 8px; padding: 0.6rem 1.2rem; color: #9f7aea; font-size: 0.9rem;'>📊 Explainable AI</div>
                <div style='background: rgba(72,187,120,0.1); border: 1px solid rgba(72,187,120,0.3); border-radius: 8px; padding: 0.6rem 1.2rem; color: #48bb78; font-size: 0.9rem;'>🔒 Role-Based Access</div>
            </div>
            <p style='color: #64748b; font-size: 0.85rem;'>Sign in above to access the dashboard</p>
        </div>
        """, unsafe_allow_html=True)

        if auth_status is False:
            st.error("❌ Incorrect username or password.")

    st.stop()

# ─── Authenticated View ───────────────────────────────────────────────────────
role = get_role(username)
model = load_model()
scaler = load_scaler()

# Store in session state for pages to access
st.session_state["username"] = username
st.session_state["name"] = name
st.session_state["role"] = role
st.session_state["model"] = model
st.session_state["scaler"] = scaler

# Sidebar
with st.sidebar:
    st.markdown(f"""
    <div style='padding: 1rem; background: rgba(99,179,237,0.08); border-radius: 10px; border: 1px solid rgba(99,179,237,0.2); margin-bottom: 1rem;'>
        <div style='color: #63b3ed; font-weight: 600; font-size: 1rem; margin-bottom: 0.3rem;'>🎓 InsightEd</div>
        <div style='color: #94a3b8; font-size: 0.8rem;'>Signed in as <strong style='color:#e2e8f0'>{name}</strong></div>
        <div style='margin-top:0.4rem;'>
            <span style='background:{"rgba(99,179,237,0.2)" if role=="admin" else "rgba(159,122,234,0.2)"}; color:{"#63b3ed" if role=="admin" else "#9f7aea"}; padding: 2px 8px; border-radius: 10px; font-size: 0.75rem; font-weight:600;'>
                {"🔑 Administrator" if role == "admin" else "👤 Counselor"}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_logout(authenticator)

    st.markdown("---")
    st.markdown("<p style='color:#64748b; font-size:0.8rem;'>Navigate using the pages above ↑</p>", unsafe_allow_html=True)

    # Model status
    if model is None:
        st.warning("⚠️ Model not found. Run `python model/train_model.py` first.")
    else:
        st.success("✅ Model loaded")

# ─── Home Page Content ────────────────────────────────────────────────────────
st.markdown("# 🎓 Welcome to InsightEd")
st.markdown(f"<p style='color:#94a3b8;'>Hello, <strong style='color:#e2e8f0'>{name}</strong>! Use the sidebar navigation to get started.</p>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div class='metric-card'>
        <div style='font-size:1.8rem; margin-bottom:0.5rem;'>📤</div>
        <div style='color:#63b3ed; font-weight:600; margin-bottom:0.3rem;'>Upload & Predict</div>
        <div style='color:#94a3b8; font-size:0.85rem;'>Upload a student roster CSV and get instant dropout risk predictions with SHAP explanations.</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown("""
    <div class='metric-card'>
        <div style='font-size:1.8rem; margin-bottom:0.5rem;'>📊</div>
        <div style='color:#9f7aea; font-weight:600; margin-bottom:0.3rem;'>Risk Dashboard</div>
        <div style='color:#94a3b8; font-size:0.85rem;'>Color-coded risk table with per-student SHAP waterfall explanations and exportable reports.</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown("""
    <div class='metric-card'>
        <div style='font-size:1.8rem; margin-bottom:0.5rem;'>🏆</div>
        <div style='color:#48bb78; font-weight:600; margin-bottom:0.3rem;'>Model Evaluation</div>
        <div style='color:#94a3b8; font-size:0.85rem;'>Precision, recall, F1, and ROC-AUC metrics — not just accuracy — for the dropout class.</div>
    </div>
    """, unsafe_allow_html=True)

if role == "admin":
    st.markdown("""
    <div class='metric-card' style='margin-top:1rem; border-color: rgba(99,179,237,0.4);'>
        <div style='color:#63b3ed; font-weight:600;'>🔑 Admin Access</div>
        <div style='color:#94a3b8; font-size:0.85rem; margin-top:0.3rem;'>You have administrator access. The <strong>Admin View</strong> page shows cross-batch historical trends across all counselors.</div>
    </div>
    """, unsafe_allow_html=True)
