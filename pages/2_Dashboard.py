"""
InsightEd — Page 2: Risk Dashboard
Color-coded risk table, per-student SHAP waterfall, suggestions, CSV/PDF export.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.auth import get_authenticator, get_role, render_logout, check_auth_config_exists
from utils.explain import get_local_shap_figure
from utils.export import to_csv_bytes, to_pdf_bytes

st.set_page_config(page_title="Dashboard | InsightEd", page_icon="📊", layout="wide")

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

# ─── Check for results ────────────────────────────────────────────────────────
results_df = st.session_state.get("results_df")
explainer = st.session_state.get("explainer")
X_scaled = st.session_state.get("X_scaled")
feature_names = st.session_state.get("feature_names", [])
batch_id = st.session_state.get("batch_id", "—")
threshold = st.session_state.get("threshold", 0.5)

if results_df is None:
    st.markdown("# 📊 Risk Dashboard")
    st.info("📤 No predictions yet. Go to **Upload & Predict** to upload a CSV first.")
    st.stop()

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 📊 Risk Dashboard")
st.markdown(f"<p style='color:#94a3b8;'>Batch ID: <code>{batch_id}</code> · Threshold: <strong>{threshold*100:.0f}%</strong> · {len(results_df):,} students</p>", unsafe_allow_html=True)

# ─── KPI Metrics ──────────────────────────────────────────────────────────────
high   = (results_df["risk_tier"] == "High").sum()
medium = (results_df["risk_tier"] == "Medium").sum()
low    = (results_df["risk_tier"] == "Low").sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Students", len(results_df))
c2.metric("🔴 High Risk", high)
c3.metric("🟡 Medium Risk", medium)
c4.metric("🟢 Low Risk", low)

# ─── Filter Controls ──────────────────────────────────────────────────────────
st.markdown("---")
col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
with col_f1:
    search_id = st.text_input("🔍 Filter by Student ID", placeholder="e.g. S0001", label_visibility="collapsed")
with col_f2:
    tier_filter = st.multiselect("Risk Tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
with col_f3:
    sort_by = st.selectbox("Sort by", ["risk_score ↓", "risk_score ↑", "student_id"])

display_df = results_df.copy()
if search_id:
    display_df = display_df[display_df["student_id"].astype(str).str.contains(search_id, case=False)]
if tier_filter:
    display_df = display_df[display_df["risk_tier"].isin(tier_filter)]
if sort_by == "risk_score ↓":
    display_df = display_df.sort_values("risk_score", ascending=False)
elif sort_by == "risk_score ↑":
    display_df = display_df.sort_values("risk_score", ascending=True)
else:
    display_df = display_df.sort_values("student_id")

display_df = display_df.reset_index(drop=True)

# ─── Color-coded Table ────────────────────────────────────────────────────────
def style_tier(val):
    colors = {"High": "background-color:#7f1d1d;color:#fca5a5;font-weight:600",
              "Medium": "background-color:#78350f;color:#fcd34d;font-weight:600",
              "Low": "background-color:#14532d;color:#86efac;font-weight:600"}
    return colors.get(val, "")

table_cols = ["student_id", "risk_score", "risk_tier"]
table_cols = [c for c in table_cols if c in display_df.columns]
# Use .map() — applymap() was deprecated in pandas 2.1
try:
    styled = display_df[table_cols].style.map(style_tier, subset=["risk_tier"])
except AttributeError:
    styled = display_df[table_cols].style.applymap(style_tier, subset=["risk_tier"])
st.dataframe(styled, use_container_width=True, height=320)

# ─── Export Buttons ───────────────────────────────────────────────────────────
st.markdown("---")
exp_col1, exp_col2 = st.columns(2)
with exp_col1:
    csv_bytes = to_csv_bytes(display_df[table_cols])
    st.download_button(
        "⬇️ Export Table as CSV",
        data=csv_bytes,
        file_name=f"insighted_batch_{batch_id}.csv",
        mime="text/csv",
        use_container_width=True
    )
with exp_col2:
    try:
        pdf_bytes = to_pdf_bytes(display_df, title=f"InsightEd Risk Report — Batch {batch_id}")
        st.download_button(
            "📄 Export Report as PDF",
            data=pdf_bytes,
            file_name=f"insighted_batch_{batch_id}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    except Exception as e:
        st.warning(f"PDF export unavailable: {e}")

# ─── Per-Student Drill-Down ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔍 Individual Student Analysis")
st.markdown("<p style='color:#94a3b8; font-size:0.9rem;'>Expand any student to see their SHAP waterfall explanation and counselor suggestions.</p>", unsafe_allow_html=True)

# Pre-index the FULL results_df by student_id for fast feature value lookups
# (display_df only has 3 cols; feature values must come from results_df)
results_by_sid = results_df.set_index("student_id")

tier_icons = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

for idx, row in display_df.iterrows():
    sid = row["student_id"]
    tier = row["risk_tier"]
    score = row["risk_score"]
    icon = tier_icons.get(tier, "⚪")

    with st.expander(f"{icon} **{sid}** — Risk: {tier}  ({score*100:.1f}%)", expanded=False):
        dcol1, dcol2 = st.columns([1, 2])

        # ── Compute SHAP for this student first (needed by both columns) ─────────
        this_top_drivers = []
        shap_err_msg = ""  # initialize to avoid NameError
        if explainer is not None and X_scaled is not None and len(feature_names) > 0:
            orig_idx_candidates = results_df[results_df["student_id"] == sid].index.tolist()
            if orig_idx_candidates:
                orig_idx = orig_idx_candidates[0]
                X_row = X_scaled[orig_idx:orig_idx+1]
                try:
                    fig, top_feats, this_top_drivers = get_local_shap_figure(
                        explainer, X_row, feature_names, max_display=8
                    )
                    shap_fig_ready = True
                except Exception as shap_err:
                    shap_fig_ready = False
                    shap_err_msg = str(shap_err)
            else:
                shap_fig_ready = False
        else:
            shap_fig_ready = False

        # ── Feature label & action plan lookup ──────────────────────────────────
        # Keys match actual UCI dataset column names (with spaces/parens)
        FEATURE_LABELS = {
            "Curricular units 2nd sem (approved)": "Units passed (2nd sem)",
            "Curricular units 1st sem (approved)": "Units passed (1st sem)",
            "Curricular units 2nd sem (grade)":    "Grade avg (2nd sem)",
            "Curricular units 1st sem (grade)":    "Grade avg (1st sem)",
            "Curricular units 2nd sem (enrolled)": "Units enrolled (2nd sem)",
            "Curricular units 1st sem (enrolled)": "Units enrolled (1st sem)",
            "Curricular units 2nd sem (evaluations)": "Exams taken (2nd sem)",
            "Curricular units 1st sem (evaluations)": "Exams taken (1st sem)",
            "Curricular units 2nd sem (without evaluations)": "Units w/o exam (2nd sem)",
            "Curricular units 1st sem (without evaluations)": "Units w/o exam (1st sem)",
            "Tuition fees up to date": "Tuition fees up to date",
            "Scholarship holder":      "Scholarship holder",
            "Age at enrollment":       "Age at enrollment",
            "Debtor":                  "Has outstanding debt",
            "Displaced":               "Geographically displaced",
            "Gender":                  "Gender",
            "Application mode":        "Application mode",
            "Course":                  "Course enrolled",
            "Daytime/evening attendance": "Daytime/Evening attendance",
            "Previous qualification":  "Previous qualification",
            "Previous qualification (grade)": "Prev. qualification grade",
            "Admission grade":         "Admission grade",
            "Marital Status":          "Marital status",
            "Unemployment rate":       "Unemployment rate",
            "Inflation rate":          "Inflation rate",
            "GDP":                     "GDP growth rate",
            "Mother's qualification":  "Mother's education",
            "Father's qualification":  "Father's education",
            "International":           "International student",
        }

        # ── Raw Value Formatter ───────────────────────────────────────────────
        def format_raw_value(feat_name, val):
            try:
                v = float(val)
            except (ValueError, TypeError):
                return str(val)

            # Binary variables
            if feat_name in ["Tuition fees up to date", "Debtor", "Scholarship holder",
                             "Displaced", "International", "Educational special needs"]:
                return "Yes" if v == 1 else "No"
            if feat_name == "Gender":
                return "Male" if v == 1 else "Female"
            if feat_name == "Daytime/evening attendance":
                return "Daytime" if v == 1 else "Evening"

            # Qualifications
            if "qualification" in feat_name.lower():
                if v <= 1: return "Secondary Education"
                if v <= 6: return "Basic Education"
                return "Higher Education"

            # Grades (out of 200 in UCI dataset)
            if "grade" in feat_name.lower():
                return f"{v:.1f}"

            # Economics
            if "rate" in feat_name.lower() or feat_name == "GDP":
                return f"{v:+.1f}%"

            # Default numeric
            return str(int(v)) if v == int(v) else f"{v:.2f}"

        # Per-feature action items (risk-increasing direction)
        # Returns: (icon, human_readable_title, counselor_action)
        # Keys match actual UCI dataset column names
        def get_risk_action(feat_name, raw_val_str):
            actions = {
                "Curricular units 2nd sem (approved)": (
                    "📚", f"Low 2nd-semester pass rate (Passed: {raw_val_str} units)",
                    "Schedule academic support or tutoring sessions. Review course load — student may be over-enrolled relative to their capacity."
                ),
                "Curricular units 1st sem (approved)": (
                    "📚", f"Low 1st-semester pass rate (Passed: {raw_val_str} units)",
                    "Early academic difficulty detected. Consider a learning needs assessment and connect with subject tutors immediately."
                ),
                "Curricular units 2nd sem (grade)": (
                    "📝", f"Low grades in 2nd semester (Avg: {raw_val_str})",
                    "Arrange a grade review meeting. Explore remedial classes or peer study groups for underperforming subjects."
                ),
                "Curricular units 1st sem (grade)": (
                    "📝", f"Low grades in 1st semester (Avg: {raw_val_str})",
                    "Flag for early intervention — low 1st-semester grades strongly predict future dropout. Assign an academic mentor."
                ),
                "Tuition fees up to date": (
                    "💰", "Tuition fees are overdue",
                    "Refer to the financial aid office immediately. Check eligibility for emergency bursaries, payment plans, or scholarships."
                ),
                "Debtor": (
                    "💳", "Outstanding financial debt",
                    "Connect with student financial services. Outstanding debt is a high-risk dropout signal — explore debt relief or deferral options."
                ),
                "Scholarship holder": (
                    "🎓", "No scholarship support",
                    "Assess eligibility for institutional or external scholarships. Financial pressure without support is a key dropout driver."
                ),
                "Curricular units 2nd sem (without evaluations)": (
                    "⚠️", f"Skipping exams (Units w/o exam: {raw_val_str})",
                    "Student is not sitting exams for enrolled units — investigate attendance and engagement. This may indicate disengagement."
                ),
                "Curricular units 1st sem (without evaluations)": (
                    "⚠️", f"Skipping exams early on (Units w/o exam: {raw_val_str})",
                    "Exam non-attendance in 1st semester is a serious early warning sign. Immediate outreach and welfare check recommended."
                ),
                "Age at enrollment": (
                    "🧑", f"Non-traditional enrollment age ({raw_val_str} yrs old)",
                    "Older students may face competing work/life responsibilities. Explore flexible scheduling, online options, or part-time enrollment."
                ),
                "Displaced": (
                    "🏠", "Geographically displaced student",
                    "Check whether the student has stable housing and transport access. Connect with student welfare services."
                ),
                "Unemployment rate": (
                    "📉", f"High regional unemployment ({raw_val_str})",
                    "Economic stress may be affecting study motivation. Discuss career pathways and connect with job placement services."
                ),
                "Inflation rate": (
                    "📊", f"High inflation economic context ({raw_val_str})",
                    "Cost-of-living pressures may be impacting this student. Review financial support options and cost-of-living allowances."
                ),
                "Curricular units 2nd sem (enrolled)": (
                    "📋", f"Low unit enrollment ({raw_val_str} units)",
                    "Student may be withdrawing from courses. Verify the reason — voluntary reduction vs forced withdrawal due to other pressures."
                ),
                "Admission grade": (
                    "🏫", f"Low admission grade ({raw_val_str})",
                    "Student entered with below-average preparation. Consider a bridging program or additional foundational support."
                ),
                "Previous qualification (grade)": (
                    "📖", f"Low prior qualification grade ({raw_val_str})",
                    "Academic history suggests this student may need additional support to meet current course expectations."
                ),
            }
            # Fallback
            default_title = FEATURE_LABELS.get(feat_name, feat_name)
            return actions.get(feat_name, (
                "⚡", f"{default_title} (Value: {raw_val_str})",
                "This factor is significantly elevating dropout risk. Review with the student and identify targeted support options."
            ))

        def get_protective_explanation(feat_name, raw_val_str):
            explanations = {
                "Curricular units 2nd sem (approved)": f"Strong academic progress (Passed {raw_val_str} units in 2nd semester).",
                "Curricular units 1st sem (approved)": f"Strong early academic progress (Passed {raw_val_str} units in 1st semester).",
                "Curricular units 2nd sem (grade)": f"High grade average in 2nd semester ({raw_val_str}).",
                "Curricular units 1st sem (grade)": f"High early grade average ({raw_val_str}).",
                "Tuition fees up to date": "Financial stability (Tuition fees are fully up to date).",
                "Scholarship holder": "Financial support (Student is a scholarship holder).",
                "Debtor": "Financial health (No outstanding institutional debt).",
                "Age at enrollment": f"Typical enrollment age profile ({raw_val_str} yrs old).",
                "Mother's qualification": f"Strong family educational background (Mother: {raw_val_str}).",
                "Father's qualification": f"Strong family educational background (Father: {raw_val_str}).",
                "Admission grade": f"Strong academic foundation (Admission grade: {raw_val_str}).",
                "Previous qualification (grade)": f"Strong prior academic history (Prev. grade: {raw_val_str}).",
                "Unemployment rate": f"Favorable regional employment context ({raw_val_str}).",
                "GDP": f"Favorable economic growth ({raw_val_str}).",
            }
            default_title = FEATURE_LABELS.get(feat_name, feat_name)
            return explanations.get(feat_name, f"Positive influence from {default_title} ({raw_val_str}).")

        # Build personalized action plan from top drivers
        risk_drivers = []
        protective_drivers = []

        if this_top_drivers:
            # Pull the raw (unscaled) feature value from the FULL results_df
            # using the pre-built index. display_df only has 3 cols so row.get() would always return "".
            full_student_row = results_by_sid.loc[sid] if sid in results_by_sid.index else None
            for feat, shap_val in this_top_drivers:
                actual_val = full_student_row[feat] if (full_student_row is not None and feat in full_student_row.index) else ""
                if shap_val > 0:
                    if len(risk_drivers) < 4:
                        risk_drivers.append((feat, shap_val, actual_val))
                elif shap_val < 0:
                    if len(protective_drivers) < 2:
                        protective_drivers.append((feat, shap_val, actual_val))

        with dcol1:
            st.markdown(f"""
                <div style='background:rgba(13,27,46,0.8); border:1px solid rgba(99,179,237,0.2); border-radius:10px; padding:1rem;'>
                    <div style='color:#94a3b8; font-size:0.8rem; margin-bottom:0.5rem;'>STUDENT ID</div>
                    <div style='color:#e2e8f0; font-weight:700; font-size:1.1rem;'>{sid}</div>
                    <hr style='border-color:rgba(99,179,237,0.1); margin:0.7rem 0;'>
                    <div style='color:#94a3b8; font-size:0.8rem;'>DROPOUT PROBABILITY</div>
                    <div style='color:{"#ff4757" if tier=="High" else "#ffa502" if tier=="Medium" else "#2ed573"}; font-weight:700; font-size:1.5rem;'>{score*100:.1f}%</div>
                    <hr style='border-color:rgba(99,179,237,0.1); margin:0.7rem 0;'>
                    <div style='color:#94a3b8; font-size:0.8rem;'>RISK TIER</div>
                    <div style='display:inline-block; margin-top:0.3rem; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem;
                        background:{"#ff4757" if tier=="High" else "#ffa502" if tier=="Medium" else "#2ed573"};
                        color:{"#fff" if tier in ["High","Medium"] else "#000"};'>{tier}</div>
                </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

            # ── Top Risk Factors Summary ──────────────────────────────────────
            if risk_drivers:
                st.markdown("**🔴 Top Risk Factors**")
                for feat, shap_val, actual_val in risk_drivers:
                    label = FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
                    val_str = format_raw_value(feat, actual_val)
                    pct = int(abs(shap_val) / max(abs(v) for _, v in this_top_drivers) * 100) if this_top_drivers else 50
                    st.markdown(f"""
                    <div style='margin-bottom:0.4rem;'>
                        <div style='display:flex; justify-content:space-between; margin-bottom:2px;'>
                            <span style='color:#e2e8f0; font-size:0.82rem;'>{label} <span style='color:#94a3b8;'>({val_str})</span></span>
                            <span style='color:#ff4757; font-size:0.78rem; font-weight:600;'>+{shap_val:.3f}</span>
                        </div>
                        <div style='background:#1e3a5f; border-radius:3px; height:5px;'>
                            <div style='background:#ff4757; width:{pct}%; height:5px; border-radius:3px;'></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            if protective_drivers:
                st.markdown("**🟢 Protective Factors**")
                for feat, shap_val, actual_val in protective_drivers:
                    label = FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
                    val_str = format_raw_value(feat, actual_val)
                    pct = int(abs(shap_val) / max(abs(v) for _, v in this_top_drivers) * 100) if this_top_drivers else 30
                    st.markdown(f"""
                    <div style='margin-bottom:0.4rem;'>
                        <div style='display:flex; justify-content:space-between; margin-bottom:2px;'>
                            <span style='color:#e2e8f0; font-size:0.82rem;'>{label} <span style='color:#94a3b8;'>({val_str})</span></span>
                            <span style='color:#2ed573; font-size:0.78rem; font-weight:600;'>{shap_val:.3f}</span>
                        </div>
                        <div style='background:#1e3a5f; border-radius:3px; height:5px;'>
                            <div style='background:#2ed573; width:{pct}%; height:5px; border-radius:3px;'></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

            # Per-student CSV export
            student_csv = to_csv_bytes(display_df[display_df["student_id"] == sid][table_cols])
            st.download_button(
                f"⬇️ Export {sid}",
                data=student_csv,
                file_name=f"insighted_{sid}.csv",
                mime="text/csv",
                key=f"csv_{sid}_{idx}"
            )

        with dcol2:
            # ── SHAP Waterfall ────────────────────────────────────────────────
            if shap_fig_ready:
                st.markdown("**📈 SHAP Waterfall — Risk Drivers**")
                st.pyplot(fig, use_container_width=True)
                plt.close("all")
            elif explainer is None:
                st.info("SHAP explanations not available. Re-run predictions.")
            else:
                st.warning(f"SHAP plot unavailable: {shap_err_msg}")

            # ── Personalized Action Plan ──────────────────────────────────────
            st.markdown("**🎯 Personalized Counselor Action Plan**")
            if not risk_drivers:
                st.markdown(
                    "<div style='background:rgba(46,213,115,0.1); border:1px solid rgba(46,213,115,0.3); "
                    "border-radius:8px; padding:1rem; color:#86efac;'>✅ No major risk factors detected. "
                    "Student appears on track — continue routine monitoring.</div>",
                    unsafe_allow_html=True
                )
            else:
                for i, (feat, shap_val, actual_val) in enumerate(risk_drivers, 1):
                    val_str = format_raw_value(feat, actual_val)
                    icon_c, title, action = get_risk_action(feat, val_str)
                    
                    st.markdown(f"""
                    <div style='margin-bottom:0.8rem; padding:0.9rem 1rem;
                        background:rgba(127,29,29,0.15); border-radius:10px;
                        border-left:4px solid #ff4757;'>
                        <div style='color:#fca5a5; font-weight:700; font-size:0.9rem; margin-bottom:0.35rem;'>
                            {icon_c} #{i} — {title}
                        </div>
                        <div style='color:#cbd5e1; font-size:0.85rem; line-height:1.6;'>{action}</div>
                        <div style='color:#4a5568; font-size:0.75rem; margin-top:0.4rem;'>SHAP contribution: +{shap_val:.4f}</div>
                    </div>
                    """, unsafe_allow_html=True)

                if protective_drivers:
                    prot_html_list = []
                    for feat, shap_val, actual_val in protective_drivers:
                        val_str = format_raw_value(feat, actual_val)
                        explanation = get_protective_explanation(feat, val_str)
                        prot_html_list.append(f"<li style='margin-bottom:0.3rem;'>{explanation}</li>")
                        
                    st.markdown(f"""
                    <div style='margin-top:0.5rem; padding:0.8rem 1rem;
                        background:rgba(14,53,26,0.3); border-radius:10px;
                        border-left:4px solid #2ed573;'>
                        <div style='color:#86efac; font-weight:600; font-size:0.85rem; margin-bottom:0.3rem;'>✅ Existing Protective Factors</div>
                        <div style='color:#94a3b8; font-size:0.83rem;'>
                            <ul style='margin-top:0.2rem; margin-bottom:0; padding-left:1.2rem;'>
                                {"".join(prot_html_list)}
                            </ul>
                            <div style='margin-top:0.4rem; font-style:italic;'>These factors are actively working in this student's favor. Reinforce and maintain these strengths.</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


