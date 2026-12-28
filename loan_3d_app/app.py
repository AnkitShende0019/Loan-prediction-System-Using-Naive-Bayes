"""AurumRisk 3D — Creative Streamlit deployment frontend for Loan_pridetion_using_Naive_Bayes.pkl."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from model_utils import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    HOME_OWNERSHIP_MAP,
    LOAN_INTENT_MAP,
    NOTEBOOK_METRICS,
    PREVIOUS_DEFAULT_MAP,
    build_feature_frame,
    compute_log_likelihood_deltas,
    load_model,
)
from scene_3d import build_3d_core_html

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AurumRisk 3D · Loan Approval Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Luxury Theme CSS — Midnight Teal · Champagne Gold · Glacier Aqua
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap');

:root {
    --bg-deep: #06131A;
    --bg-mid: #0A212C;
    --surface: rgba(11, 31, 41, 0.72);
    --surface-strong: rgba(13, 36, 48, 0.88);
    --line-subtle: rgba(212, 232, 238, 0.12);
    --line-gold: rgba(232, 193, 112, 0.28);
    --text-main: #F2F5F7;
    --text-muted: #96B0BA;
    --gold: #E8C170;
    --aqua: #2EE6C5;
    --mint: #1CE8A0;
    --coral: #FF6B6B;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-main);
}

.stApp {
    background:
        radial-gradient(ellipse 80% 55% at 12% 8%, rgba(28, 92, 108, 0.34), transparent 62%),
        radial-gradient(ellipse 65% 45% at 88% 12%, rgba(232, 193, 112, 0.10), transparent 58%),
        radial-gradient(ellipse 70% 60% at 50% 100%, rgba(12, 52, 64, 0.40), transparent 68%),
        linear-gradient(165deg, #040E13 0%, #06131A 45%, #091E28 100%);
    color: var(--text-main);
}

.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(6, 20, 27, 0.96) 0%, rgba(9, 28, 37, 0.96) 100%);
    border-right: 1px solid var(--line-subtle);
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Sora', sans-serif;
    color: var(--gold);
    letter-spacing: -0.01em;
}

/* Typography */
h1, h2, h3 {
    font-family: 'Sora', sans-serif;
    letter-spacing: -0.025em;
}

/* Hero header */
.hero-wrap {
    padding: 1.35rem 1.75rem;
    border-radius: 22px;
    background: linear-gradient(135deg, rgba(12, 36, 47, 0.78) 0%, rgba(7, 22, 30, 0.88) 100%);
    border: 1px solid var(--line-subtle);
    box-shadow:
        0 18px 42px rgba(0, 0, 0, 0.34),
        inset 0 1px 0 rgba(232, 193, 112, 0.24);
    margin-bottom: 1.35rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    flex-wrap: wrap;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 0.38rem;
}
.hero-title {
    font-family: 'Sora', sans-serif;
    font-size: clamp(1.55rem, 2.8vw, 2.25rem);
    font-weight: 700;
    line-height: 1.15;
    color: var(--text-main);
    margin: 0;
}
.hero-sub {
    color: var(--text-muted);
    font-size: 0.94rem;
    margin-top: 0.45rem;
    max-width: 650px;
    line-height: 1.5;
}
.hero-stat-row {
    display: flex;
    gap: 0.9rem;
    flex-wrap: wrap;
}
.hero-stat {
    padding: 0.7rem 1.05rem;
    border-radius: 14px;
    background: rgba(6, 19, 26, 0.65);
    border: 1px solid var(--line-subtle);
    min-width: 112px;
}
.hero-stat-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.11em;
    color: var(--text-muted);
}
.hero-stat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--gold);
    margin-top: 0.18rem;
}

/* Section panel wrappers */
.panel-heading {
    font-family: 'Sora', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--gold);
    letter-spacing: 0.02em;
    margin: 0.25rem 0 0.7rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid var(--line-subtle);
}

/* Verdict card */
.verdict-card {
    padding: 1.15rem 1.35rem;
    border-radius: 18px;
    background: var(--surface-strong);
    border: 1px solid var(--line-subtle);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    margin-top: 0.75rem;
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.verdict-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 18px 36px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(232, 193, 112, 0.22);
}
.verdict-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}
.verdict-title {
    font-family: 'Sora', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    margin: 0;
}
.verdict-desc {
    color: var(--text-muted);
    font-size: 0.85rem;
    margin-top: 0.35rem;
    line-height: 1.45;
}

/* Metric strip */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem;
    margin-top: 0.75rem;
}
.metric-box {
    padding: 0.8rem 0.9rem;
    border-radius: 14px;
    background: rgba(6, 19, 26, 0.62);
    border: 1px solid var(--line-subtle);
}
.metric-box-label {
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-muted);
}
.metric-box-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text-main);
    margin-top: 0.2rem;
}

/* Source banner */
.source-note {
    padding: 0.72rem 0.95rem;
    border-radius: 12px;
    font-size: 0.80rem;
    line-height: 1.45;
    border: 1px solid var(--line-subtle);
    background: rgba(11, 31, 41, 0.75);
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}
.source-note strong {
    color: var(--gold);
}

/* Refine Streamlit buttons & tabs */
.stButton > button {
    border-radius: 12px;
    border: 1px solid var(--line-subtle);
    background: rgba(11, 31, 41, 0.75);
    color: var(--text-main);
    font-weight: 600;
    font-size: 0.82rem;
    padding: 0.48rem 0.85rem;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: var(--gold);
    color: var(--gold);
    background: rgba(232, 193, 112, 0.08);
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--line-subtle);
    padding-bottom: 0.2rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 0.58rem 1.05rem;
    font-family: 'Sora', sans-serif;
    font-size: 0.84rem;
    color: var(--text-muted);
    background: transparent;
}
.stTabs [aria-selected="true"] {
    color: var(--gold) !important;
    background: rgba(232, 193, 112, 0.08) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px !important;
    border-color: rgba(212, 232, 238, 0.13) !important;
    background: rgba(10, 29, 39, 0.58) !important;
}

/* Probability bar */
.prob-bar-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
    margin-top: 0.65rem;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}

/* Palette swatch strip */
.swatch-row {
    display: flex;
    gap: 6px;
    margin-top: 0.5rem;
}
.swatch {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    border: 1px solid rgba(255, 255, 255, 0.18);
}

/* Hide Streamlit footer chrome cleanly */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

@media (max-width: 768px) {
    .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-wrap { padding: 1.05rem 1.15rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Preset Applicant Profiles (for instant interactive exploration)
# ---------------------------------------------------------------------------
PRESETS = {
    "Approval Candidate": {
        "person_age": 25,
        "person_income": 46000,
        "person_emp_exp": 3,
        "home_ownership": "RENT",
        "loan_amnt": 18500,
        "loan_intent": "MEDICAL",
        "loan_int_rate": 15.25,
        "cb_person_cred_hist_length": 4,
        "credit_score": 665,
        "previous_default": "No",
    },
    "Borderline Profile": {
        "person_age": 31,
        "person_income": 68000,
        "person_emp_exp": 7,
        "home_ownership": "RENT",
        "loan_amnt": 12000,
        "loan_intent": "EDUCATION",
        "loan_int_rate": 12.10,
        "cb_person_cred_hist_length": 6,
        "credit_score": 635,
        "previous_default": "No",
    },
    "Prior Default Case": {
        "person_age": 27,
        "person_income": 88000,
        "person_emp_exp": 5,
        "home_ownership": "MORTGAGE",
        "loan_amnt": 6500,
        "loan_intent": "PERSONAL",
        "loan_int_rate": 9.80,
        "cb_person_cred_hist_length": 5,
        "credit_score": 615,
        "previous_default": "Yes",
    },
}

if "preset_loaded" not in st.session_state:
    for k, v in PRESETS["Approval Candidate"].items():
        st.session_state[k] = v
    st.session_state["preset_loaded"] = True

# ---------------------------------------------------------------------------
# Sidebar — Model Loader & Deployment Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ◆ AurumRisk 3D")
    st.caption("Gaussian Naive Bayes Loan Deployment Studio")
    st.markdown("---")

    st.markdown("### Model Source (`.pkl`)")
    uploaded_pkl = st.file_uploader(
        "Upload `Loan_pridetion_using_Naive_Bayes.pkl`",
        type=["pkl", "joblib", "sav"],
        help="Drop the exact .pkl exported from Step 10 of your notebook.",
    )

    model, source_mode, warning_msg = load_model(uploaded_pkl)

    if warning_msg:
        st.warning(warning_msg)

    if source_mode == "uploaded":
        st.success("Loaded uploaded `.pkl` model")
    elif source_mode == "local_pkl":
        st.success("Loaded local `Loan_pridetion_using_Naive_Bayes.pkl`")
    else:
        st.markdown(
            """
            <div class="source-note">
                <strong>Preview Demo Mode</strong><br/>
                No <code>.pkl</code> file found yet in app directory. Running a synthetic
                <code>GaussianNB</code> calibrated to your notebook's Step 7 &amp; Step 9 outputs.
                Upload your exact <code>.pkl</code> above anytime.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Color System")
    st.caption("Midnight Teal · Champagne Gold · Glacier Aqua")
    st.markdown(
        """
        <div class="swatch-row">
            <div class="swatch" title="Midnight Teal #06131A" style="background:#06131A;"></div>
            <div class="swatch" title="Deep Lagoon #0B2531" style="background:#0B2531;"></div>
            <div class="swatch" title="Champagne Gold #E8C170" style="background:#E8C170;"></div>
            <div class="swatch" title="Glacier Aqua #2EE6C5" style="background:#2EE6C5;"></div>
            <div class="swatch" title="Emerald Mint #1CE8A0" style="background:#1CE8A0;"></div>
            <div class="swatch" title="Terracotta Coral #FF6B6B" style="background:#FF6B6B;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### Quick Presets")
    for preset_name, values in PRESETS.items():
        if st.button(preset_name, key=f"preset_{preset_name}", width="stretch"):
            for k, v in values.items():
                st.session_state[k] = v
            st.rerun()

    st.markdown("---")
    override_ratio = st.toggle("Manually override Loan / Income Ratio", value=False)
    st.caption("By default, `loan_percent_income` is auto-computed as `loan_amnt / person_income`.")

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
mode_label = {
    "uploaded": "Live Uploaded PKL",
    "local_pkl": "Live Local PKL",
    "demo_fallback": "Calibrated Demo",
}[source_mode]

st.markdown(
    f"""
<div class="hero-wrap">
    <div>
        <div class="hero-eyebrow">Loan Approval Classification · GaussianNB 3D Console</div>
        <h1 class="hero-title">AurumRisk 3D Studio</h1>
        <p class="hero-sub">
            Interactive 3D deployment frontend tailored to the exact 11-feature schema and
            <code>LabelEncoder</code> pipeline from <code>Loan_pridetion_using_Naive_Bayes.ipynb</code>.
        </p>
    </div>
    <div class="hero-stat-row">
        <div class="hero-stat">
            <div class="hero-stat-label">Model Mode</div>
            <div class="hero-stat-val" style="color:#2EE6C5; font-size:0.92rem; padding-top:0.2rem;">{mode_label}</div>
        </div>
        <div class="hero-stat">
            <div class="hero-stat-label">Features</div>
            <div class="hero-stat-val">{len(FEATURE_COLUMNS)}</div>
        </div>
        <div class="hero-stat">
            <div class="hero-stat-label">Notebook Acc.</div>
            <div class="hero-stat-val">{NOTEBOOK_METRICS['accuracy']*100:.0f}%</div>
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Interactive 2-Column Workspace
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.08, 1.0], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="panel-heading">01 · Applicant Profile</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            person_age = st.slider("Age (years)", min_value=18, max_value=80, step=1, key="person_age")
            person_income = st.number_input(
                "Annual Income ($)",
                min_value=4000,
                max_value=500000,
                step=1000,
                key="person_income",
            )
        with c2:
            person_emp_exp = st.slider("Employment Experience (yrs)", min_value=0, max_value=50, step=1, key="person_emp_exp")
            home_ownership = st.selectbox(
                "Home Ownership",
                options=list(HOME_OWNERSHIP_MAP.keys()),
                key="home_ownership",
            )

        st.markdown('<div class="panel-heading" style="margin-top:0.8rem;">02 · Loan Structure</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            loan_amnt = st.number_input(
                "Loan Amount ($)",
                min_value=500,
                max_value=100000,
                step=500,
                key="loan_amnt",
            )
            loan_intent = st.selectbox(
                "Loan Intent",
                options=list(LOAN_INTENT_MAP.keys()),
                key="loan_intent",
            )
        with c4:
            loan_int_rate = st.slider("Interest Rate (%)", min_value=5.0, max_value=24.0, step=0.05, key="loan_int_rate")
            computed_ratio = min(float(loan_amnt) / max(float(person_income), 1.0), 1.0)
            if override_ratio:
                loan_percent_income = st.slider(
                    "Loan / Income Ratio",
                    min_value=0.01,
                    max_value=1.00,
                    value=float(round(computed_ratio, 2)),
                    step=0.01,
                )
            else:
                loan_percent_income = computed_ratio
                st.markdown(
                    f"""
<div style="margin-top:0.45rem; padding:0.65rem 0.85rem; border-radius:12px; background:rgba(6,19,26,0.68); border:1px solid rgba(212,232,238,0.14);">
<div style="font-size:0.70rem; text-transform:uppercase; letter-spacing:0.08em; color:#96B0BA;">Auto Loan / Income Ratio</div>
<div style="font-family:'JetBrains Mono',monospace; font-size:1.12rem; font-weight:700; color:#E8C170; margin-top:0.15rem; white-space:nowrap;">{loan_percent_income:.2f} <span style="font-size:0.86rem; color:#96B0BA; font-weight:500;">({loan_percent_income*100:.1f}%)</span></div>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="panel-heading" style="margin-top:0.8rem;">03 · Credit Profile</div>', unsafe_allow_html=True)
        c5, c6, c7 = st.columns([1, 1, 1])
        with c5:
            credit_score = st.slider("Credit Score", min_value=390, max_value=850, step=1, key="credit_score")
        with c6:
            cb_person_cred_hist_length = st.slider(
                "Credit History (yrs)",
                min_value=1,
                max_value=35,
                step=1,
                key="cb_person_cred_hist_length",
            )
        with c7:
            previous_default = st.radio(
                "Previous Default?",
                options=list(PREVIOUS_DEFAULT_MAP.keys()),
                horizontal=True,
                key="previous_default",
            )

# Assemble feature DataFrame matching notebook training order
x_input = build_feature_frame(
    person_age=person_age,
    person_income=person_income,
    person_emp_exp=person_emp_exp,
    home_ownership=home_ownership,
    loan_amnt=loan_amnt,
    loan_intent=loan_intent,
    loan_int_rate=loan_int_rate,
    loan_percent_income=loan_percent_income,
    cb_person_cred_hist_length=cb_person_cred_hist_length,
    credit_score=credit_score,
    previous_default=previous_default,
)

prediction = int(model.predict(x_input)[0])
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(x_input)[0]
    prob_rejected = float(probs[0])
    prob_approved = float(probs[1])
else:
    prob_approved = 1.0 if prediction == 1 else 0.0
    prob_rejected = 1.0 - prob_approved

with right_col:
    scene_html = build_3d_core_html(
        prediction=prediction,
        prob_approved=prob_approved,
        prob_rejected=prob_rejected,
        credit_score=credit_score,
        loan_pct_income=loan_percent_income,
        interest_rate=loan_int_rate,
        loan_amount=loan_amnt,
        height=395,
    )
    components.html(scene_html, height=400, scrolling=False)

    is_approved = prediction == 1
    accent = "#1CE8A0" if is_approved else "#FF6B6B"
    verdict_heading = "Loan Approved (Class 1)" if is_approved else "Loan Not Approved (Class 0)"
    verdict_summary = (
        "Gaussian Naive Bayes posterior favors approval based on this applicant's combined credit, rate, and default profile."
        if is_approved
        else "Model posterior places this profile in Class 0 (Not Approved). Inspect the Feature Impact tab to see which signals weigh heaviest."
    )
    bar_gradient = (
        "linear-gradient(90deg, #2EE6C5 0%, #1CE8A0 65%, #E8C170 100%)"
        if is_approved
        else "linear-gradient(90deg, #E8C170 0%, #FF6B6B 100%)"
    )

    st.markdown(
        f"""
<div class="verdict-card">
<div class="verdict-tag" style="color:{accent};">GaussianNB Decision Verdict</div>
<div class="verdict-title" style="color:{accent};">{verdict_heading}</div>
<div class="verdict-desc">{verdict_summary}</div>
<div class="prob-bar-track"><div class="prob-bar-fill" style="width:{prob_approved*100:.1f}%; background-color:{accent}; background:{bar_gradient}; box-shadow:0 0 12px {accent}55;"></div></div>
<div class="metric-grid">
<div class="metric-box"><div class="metric-box-label" style="white-space:nowrap;">P(Approved)</div><div class="metric-box-value" style="color:#5FF7C2;">{prob_approved*100:.1f}%</div></div>
<div class="metric-box"><div class="metric-box-label" style="white-space:nowrap;">P(Rejected)</div><div class="metric-box-value" style="color:#FF9999;">{prob_rejected*100:.1f}%</div></div>
<div class="metric-box"><div class="metric-box-label" style="white-space:nowrap;">Loan / Income</div><div class="metric-box-value" style="color:#E8C170;">{loan_percent_income*100:.1f}%</div></div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Lower Analytical Studio — 3D Surface, Explainability & Deployment
# ---------------------------------------------------------------------------
st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
tab_surface, tab_explain, tab_batch, tab_model = st.tabs(
    [
        "◆ 3D Decision Surface",
        "◈ Feature Impact",
        "⊞ Batch CSV Scorer",
        "◎ Model & Deployment Specs",
    ]
)

with tab_surface:
    st.markdown(
        "Explore how the loaded model's **Approval Probability P(1)** evolves across two continuous dimensions while holding all other 9 applicant attributes constant. Drag to rotate, scroll to zoom."
    )
    surface_mode = st.radio(
        "Choose 3D Axes",
        options=[
            "Loan / Income Ratio × Interest Rate",
            "Credit Score × Annual Income",
        ],
        horizontal=True,
    )

    grid_n = 28
    base_row = x_input.iloc[0].to_dict()

    if surface_mode == "Loan / Income Ratio × Interest Rate":
        x_vals = np.linspace(0.03, 0.65, grid_n)
        y_vals = np.linspace(5.5, 20.5, grid_n)
        xx, yy = np.meshgrid(x_vals, y_vals)
        grid_df = pd.DataFrame([base_row] * (grid_n * grid_n), columns=FEATURE_COLUMNS)
        grid_df["loan_percent_income"] = xx.ravel()
        grid_df["loan_int_rate"] = yy.ravel()
        x_title, y_title = "Loan / Income Ratio", "Interest Rate (%)"
        cur_x, cur_y = float(loan_percent_income), float(loan_int_rate)
    else:
        x_vals = np.linspace(450, 820, grid_n)
        y_vals = np.linspace(15000, 180000, grid_n)
        xx, yy = np.meshgrid(x_vals, y_vals)
        grid_df = pd.DataFrame([base_row] * (grid_n * grid_n), columns=FEATURE_COLUMNS)
        grid_df["credit_score"] = xx.ravel()
        grid_df["person_income"] = yy.ravel()
        x_title, y_title = "Credit Score", "Annual Income ($)"
        cur_x, cur_y = float(credit_score), float(person_income)

    if hasattr(model, "predict_proba"):
        zz = model.predict_proba(grid_df)[:, 1].reshape(grid_n, grid_n) * 100.0
    else:
        zz = model.predict(grid_df).reshape(grid_n, grid_n) * 100.0

    fig3d = go.Figure()
    fig3d.add_trace(
        go.Surface(
            x=xx,
            y=yy,
            z=zz,
            colorscale=[
                [0.0, "#3D1821"],
                [0.25, "#9C3F4D"],
                [0.50, "#E8C170"],
                [0.75, "#1FA89A"],
                [1.0, "#2EE6C5"],
            ],
            opacity=0.88,
            showscale=True,
            colorbar=dict(
                title=dict(text="P(Approved) %", font=dict(color="#E8C170", size=12)),
                tickfont=dict(color="#D7E6EC"),
                thickness=14,
            ),
            contours=dict(
                z=dict(show=True, usecolormap=False, color="rgba(255,255,255,0.22)", width=1)
            ),
            hovertemplate=f"{x_title}: %{{x:.2f}}<br>{y_title}: %{{y:.1f}}<br>P(Approved): %{{z:.1f}}%<extra></extra>",
        )
    )
    fig3d.add_trace(
        go.Scatter3d(
            x=[cur_x],
            y=[cur_y],
            z=[prob_approved * 100.0 + 1.5],
            mode="markers+text",
            text=["Current Applicant"],
            textposition="top center",
            textfont=dict(color="#E8C170", size=12),
            marker=dict(
                size=9,
                color="#E8C170",
                symbol="diamond",
                line=dict(color="#06131A", width=2),
            ),
            hovertemplate=f"<b>Current Applicant</b><br>{x_title}: {cur_x:.2f}<br>{y_title}: {cur_y:.1f}<br>P(Approved): {prob_approved*100:.1f}%<extra></extra>",
            name="Applicant",
        )
    )
    fig3d.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=12, b=0),
        paper_bgcolor="rgba(6, 19, 26, 0.0)",
        font=dict(color="#D7E6EC", family="Plus Jakarta Sans"),
        scene=dict(
            bgcolor="rgba(6, 19, 26, 0.55)",
            xaxis=dict(title=x_title, gridcolor="rgba(150,176,186,0.18)", backgroundcolor="rgba(9,28,37,0.65)", color="#D7E6EC"),
            yaxis=dict(title=y_title, gridcolor="rgba(150,176,186,0.18)", backgroundcolor="rgba(9,28,37,0.65)", color="#D7E6EC"),
            zaxis=dict(title="Approval Prob (%)", range=[0, 105], gridcolor="rgba(150,176,186,0.18)", backgroundcolor="rgba(9,28,37,0.65)", color="#D7E6EC"),
            camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
        ),
    )
    st.plotly_chart(fig3d, width="stretch")

with tab_explain:
    deltas_df = compute_log_likelihood_deltas(model, x_input)
    if deltas_df is not None:
        st.markdown(
            "For `GaussianNB`, each feature independently contributes a log-likelihood ratio: "
            "`log P(x | Approved) − log P(x | Not Approved)`. Positive bars push toward **Approved (1)**; "
            "negative bars push toward **Not Approved (0)**."
        )
        colors = ["#1CE8A0" if d >= 0 else "#FF6B6B" for d in deltas_df["delta"]]
        fig_imp = go.Figure(
            go.Bar(
                x=deltas_df["delta"],
                y=deltas_df["feature"],
                orientation="h",
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.15)", width=0.8)),
                hovertemplate="<b>%{y}</b><br>Log-Likelihood Δ: %{x:.3f}<extra></extra>",
            )
        )
        fig_imp.update_layout(
            height=420,
            margin=dict(l=16, r=20, t=20, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8, 25, 34, 0.55)",
            font=dict(color="#E6EFF2", family="Plus Jakarta Sans"),
            xaxis=dict(
                title="Log-Likelihood Shift (← Not Approved | Approved →)",
                gridcolor="rgba(150,176,186,0.16)",
                zerolinecolor="#E8C170",
                zerolinewidth=1.5,
            ),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_imp, width="stretch")
    else:
        st.info("Per-feature log-likelihood breakdown is available for `GaussianNB` estimators containing `theta_` and `var_`.")

with tab_batch:
    st.markdown(
        "Upload a CSV containing the 11 feature columns (either raw text labels like `RENT`/`MEDICAL`/`No` "
        "or already integer-encoded values) to score multiple applicants in bulk and download the predictions."
    )
    sample_df = pd.DataFrame(
        [
            {
                "person_age": 24, "person_income": 48000, "person_emp_exp": 2,
                "person_home_ownership": "RENT", "loan_amnt": 19000, "loan_intent": "MEDICAL",
                "loan_int_rate": 15.1, "loan_percent_income": 0.40, "cb_person_cred_hist_length": 3,
                "credit_score": 660, "previous_loan_defaults_on_file": "No",
            },
            {
                "person_age": 35, "person_income": 92000, "person_emp_exp": 11,
                "person_home_ownership": "MORTGAGE", "loan_amnt": 8000, "loan_intent": "PERSONAL",
                "loan_int_rate": 9.4, "loan_percent_income": 0.09, "cb_person_cred_hist_length": 9,
                "credit_score": 710, "previous_loan_defaults_on_file": "Yes",
            },
        ]
    )
    st.download_button(
        "Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_loan_applicants.csv",
        mime="text/csv",
    )

    batch_file = st.file_uploader("Upload applicants CSV", type=["csv"], key="batch_csv")
    if batch_file is not None:
        try:
            bdf = pd.read_csv(batch_file)
            missing = [c for c in FEATURE_COLUMNS if c not in bdf.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                scored_input = bdf[FEATURE_COLUMNS].copy()
                if not pd.api.types.is_numeric_dtype(scored_input["person_home_ownership"]):
                    scored_input["person_home_ownership"] = scored_input["person_home_ownership"].astype(str).str.strip().str.upper().map(HOME_OWNERSHIP_MAP)
                if not pd.api.types.is_numeric_dtype(scored_input["loan_intent"]):
                    scored_input["loan_intent"] = scored_input["loan_intent"].astype(str).str.strip().str.upper().map(LOAN_INTENT_MAP)
                if not pd.api.types.is_numeric_dtype(scored_input["previous_loan_defaults_on_file"]):
                    scored_input["previous_loan_defaults_on_file"] = scored_input["previous_loan_defaults_on_file"].astype(str).str.strip().str.capitalize().map(PREVIOUS_DEFAULT_MAP)

                if scored_input.isna().any().any():
                    st.error("Some categorical labels or numeric fields could not be mapped. Check exact spelling against the Model Specs tab.")
                else:
                    preds = model.predict(scored_input)
                    out = bdf.copy()
                    out["predicted_loan_status"] = preds
                    out["decision"] = np.where(preds == 1, "Approved", "Not Approved")
                    if hasattr(model, "predict_proba"):
                        out["prob_approved"] = np.round(model.predict_proba(scored_input)[:, 1] * 100, 1)
                    st.dataframe(out, width="stretch")
                    st.download_button(
                        "Download Scored Predictions CSV",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="scored_loan_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Failed to score CSV: {exc}")

with tab_model:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### Notebook Benchmark (Step 9)")
        metrics_tbl = pd.DataFrame(
            [
                {"Class": "Not Approved (0)", "Precision": 0.83, "Recall": 0.96, "F1-Score": 0.89, "Support": 6990},
                {"Class": "Approved (1)", "Precision": 0.66, "Recall": 0.31, "F1-Score": 0.42, "Support": 2010},
                {"Class": "Macro Avg", "Precision": 0.75, "Recall": 0.63, "F1-Score": 0.65, "Support": 9000},
                {"Class": "Weighted Avg", "Precision": 0.79, "Recall": 0.81, "F1-Score": 0.78, "Support": 9000},
            ]
        )
        st.dataframe(metrics_tbl, hide_index=True, width="stretch")
        st.caption(f"Expected local model path: `{DEFAULT_MODEL_PATH}`")
        st.caption(f"Active estimator: `{type(model).__name__}`  ·  Active mode: `{mode_label}`")

    with col_b:
        st.markdown("#### Exact `LabelEncoder` Mappings")
        enc_rows = (
            [{"Feature": "person_home_ownership", "Category": k, "Code": v} for k, v in HOME_OWNERSHIP_MAP.items()]
            + [{"Feature": "loan_intent", "Category": k, "Code": v} for k, v in LOAN_INTENT_MAP.items()]
            + [{"Feature": "previous_loan_defaults_on_file", "Category": k, "Code": v} for k, v in PREVIOUS_DEFAULT_MAP.items()]
        )
        st.dataframe(pd.DataFrame(enc_rows), hide_index=True, width="stretch")

    st.markdown("#### Live Encoded Vector Sent to `model.predict()`")
    st.dataframe(x_input, hide_index=True, width="stretch")
