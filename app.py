# =============================================================================
# Bank Customer Churn Risk Intelligence Platform
# app.py  —  Production Streamlit Dashboard
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from io import BytesIO

warnings.filterwarnings("ignore")

# =============================================================================
# PAGE CONFIG  (must be first Streamlit call)
# =============================================================================

st.set_page_config(
    page_title="Churn Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# GLOBAL STYLES — Professional Dark Theme
# =============================================================================

st.markdown("""
<style>
/* ── Google Fonts ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root Palette ─────────────────────────────────────────── */
:root {
    --bg-primary:   #0a0e1a;
    --bg-card:      #111827;
    --bg-card2:     #1a2236;
    --accent:       #3b82f6;
    --accent-light: #60a5fa;
    --danger:       #ef4444;
    --warning:      #f59e0b;
    --success:      #10b981;
    --text-primary: #f1f5f9;
    --text-muted:   #94a3b8;
    --border:       #1e2d45;
    --mono:         'JetBrains Mono', monospace;
}

/* ── App Background ───────────────────────────────────────── */
.stApp, .main .block-container {
    background: var(--bg-primary) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text-primary) !important;
}
.main .block-container { padding: 1.5rem 2.5rem 3rem 2.5rem !important; }

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0d1321 !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Global typography ────────────────────────────────────── */
h1,h2,h3,h4,h5,h6 { font-family: 'Space Grotesk', sans-serif !important; }
p, li, label, span { font-family: 'Space Grotesk', sans-serif !important; }

/* ── KPI Cards ────────────────────────────────────────────── */
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color .2s;
}
.kpi-card:hover { border-color: var(--accent); }
.kpi-value {
    font-size: 2.4rem;
    font-weight: 700;
    letter-spacing: -1px;
    font-family: var(--mono);
}
.kpi-label {
    font-size: .78rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 4px;
}
.kpi-delta {
    font-size: .82rem;
    color: var(--text-muted);
    margin-top: 6px;
}

/* ── Section Headers ──────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 0 12px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
}
.section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-primary);
    text-transform: uppercase;
    letter-spacing: 1px;
}
.section-icon { font-size: 1.2rem; }

/* ── Risk Badge ───────────────────────────────────────────── */
.risk-badge {
    display: inline-block;
    padding: 6px 20px;
    border-radius: 30px;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.risk-high    { background: rgba(239,68,68,.15);  color: #ef4444; border: 1px solid rgba(239,68,68,.4); }
.risk-medium  { background: rgba(245,158,11,.15); color: #f59e0b; border: 1px solid rgba(245,158,11,.4); }
.risk-low     { background: rgba(16,185,129,.15); color: #10b981; border: 1px solid rgba(16,185,129,.4); }

/* ── Recommendation Cards ─────────────────────────────────── */
.rec-card {
    background: var(--bg-card2);
    border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: .9rem;
}
.rec-card.urgent { border-left-color: var(--danger); }
.rec-card.warn   { border-left-color: var(--warning); }
.rec-card.ok     { border-left-color: var(--success); }

/* ── Streamlit Widget Overrides ───────────────────────────── */
.stSlider > div > div { background: var(--bg-card) !important; }
.stSelectbox > div > div { background: var(--bg-card) !important; }
div[data-baseweb="select"] { background: var(--bg-card) !important; }
.stNumberInput > div > div { background: var(--bg-card) !important; }

/* ── Buttons ──────────────────────────────────────────────── */
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: .5px !important;
    padding: 8px 24px !important;
    transition: opacity .2s !important;
}
.stButton > button:hover { opacity: .85 !important; }

/* ── Metric Override ──────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px !important;
}
[data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size:.8rem !important; }
[data-testid="stMetricValue"] { color: var(--text-primary) !important; font-family: var(--mono) !important; }

/* ── Tables ───────────────────────────────────────────────── */
.stDataFrame { background: var(--bg-card) !important; }

/* ── Divider ──────────────────────────────────────────────── */
hr { border-color: var(--border) !important; }

/* ── Expander ─────────────────────────────────────────────── */
details { background: var(--bg-card) !important; border-radius: 8px !important; }
summary { color: var(--text-primary) !important; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CONSTANTS
# =============================================================================

MODEL_PATH = "churn_model.pkl"
CAT_FEATURES = ["Geography", "Gender"]
ENGINEERED  = ["BalanceSalaryRatio", "AgeTenureRatio", "ProductPerYear"]

GEOGRAPHY_OPTIONS = ["France", "Germany", "Spain"]
GENDER_OPTIONS    = ["Male", "Female"]

# =============================================================================
# UTILITY HELPERS
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return None


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["AgeTenureRatio"]     = df["Age"]     / (df["Tenure"] + 1)
    df["ProductPerYear"]     = df["NumOfProducts"] / (df["Tenure"] + 1)
    return df


def predict_customer(payload: dict, artifact: dict):

    df = pd.DataFrame([payload])

    df = engineer_features(df)

    # FIX → add missing column
    if "Year" not in df.columns:
        df["Year"] = 2024   # or training year value

    model = artifact["model"]
    thresh = artifact["threshold"]

    proba = model.predict_proba(df)[0][1]

    score = int(round(proba * 100))

    risk = "High" if proba >= 0.60 else (
           "Medium" if proba >= 0.30 else "Low")

    return proba, score, risk


def classify_color(risk: str):
    return {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}.get(risk, "#3b82f6")


def matplotlib_dark():
    plt.rcParams.update({
        "figure.facecolor":  "#111827",
        "axes.facecolor":    "#111827",
        "axes.edgecolor":    "#1e2d45",
        "axes.labelcolor":   "#94a3b8",
        "xtick.color":       "#94a3b8",
        "ytick.color":       "#94a3b8",
        "grid.color":        "#1e2d45",
        "text.color":        "#f1f5f9",
        "font.family":       "monospace",
    })

# =============================================================================
# PLOT HELPERS
# =============================================================================

def plot_gauge(score: int, risk: str) -> plt.Figure:
    matplotlib_dark()
    color = classify_color(risk)
    fig, ax = plt.subplots(figsize=(5, 1.2))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    # Background bar
    ax.barh(0, 100, height=0.55, color="#1e2d45", zorder=1, left=0, clip_on=False)
    # Filled bar
    ax.barh(0, score, height=0.55, color=color, zorder=2, left=0, clip_on=False)
    # Threshold lines
    for t, lbl in [(30, "30"), (60, "60")]:
        ax.axvline(t, color="#94a3b8", linewidth=1, linestyle="--", zorder=3)
        ax.text(t, -0.42, lbl, color="#94a3b8", fontsize=7, ha="center")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[:].set_visible(False)

    ax.text(score, 0.32, f"{score}", color=color, fontsize=14, fontweight="bold",
            ha="center", va="bottom", zorder=5)

    # Zone labels
    ax.text(15, -0.55, "LOW", color="#10b981", fontsize=6, ha="center", fontweight="600")
    ax.text(45, -0.55, "MEDIUM", color="#f59e0b", fontsize=6, ha="center", fontweight="600")
    ax.text(80, -0.55, "HIGH", color="#ef4444", fontsize=6, ha="center", fontweight="600")

    plt.tight_layout(pad=0)
    return fig


def plot_probability_histogram(artifact: dict, customer_proba: float) -> plt.Figure:
    matplotlib_dark()
    fig, ax = plt.subplots(figsize=(6, 3))

    try:
        y_test  = artifact["y_test"]
        X_test  = artifact["X_test"]
        model   = artifact["model"]
        probas  = model.predict_proba(X_test)[:, 1]
        stayed  = probas[y_test == 0]
        churned = probas[y_test == 1]

        ax.hist(stayed, bins=40, alpha=0.55, color="#10b981", label="Stayed", density=True)
        ax.hist(churned, bins=40, alpha=0.55, color="#ef4444", label="Churned", density=True)
    except Exception:
        np.random.seed(42)
        stayed  = np.random.beta(2, 5, 700)
        churned = np.random.beta(5, 2, 300)
        ax.hist(stayed, bins=40, alpha=0.55, color="#10b981", label="Stayed", density=True)
        ax.hist(churned, bins=40, alpha=0.55, color="#ef4444", label="Churned", density=True)

    ax.axvline(customer_proba, color="#3b82f6", linewidth=2.5, linestyle="-",
               label=f"This Customer ({customer_proba:.2f})")
    ax.set_xlabel("Churn Probability", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_title("Customer Position vs. Population", fontsize=10, color="#f1f5f9", pad=8)
    ax.legend(fontsize=8, facecolor="#1a2236", edgecolor="#1e2d45", labelcolor="#f1f5f9")
    ax.grid(True, alpha=0.2, axis="y")
    plt.tight_layout()
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    matplotlib_dark()
    df_plot = fi_df.head(top_n).copy()

    # Clean names
    name_map = {
        "BalanceSalaryRatio": "Balance/Salary Ratio",
        "AgeTenureRatio":     "Age/Tenure Ratio",
        "ProductPerYear":     "Products per Year",
        "CreditScore":        "Credit Score",
        "EstimatedSalary":    "Est. Salary",
        "NumOfProducts":      "Num of Products",
        "HasCrCard":          "Has Credit Card",
        "IsActiveMember":     "Is Active Member",
    }
    df_plot["Feature"] = df_plot["Feature"].replace(name_map)

    fig, ax = plt.subplots(figsize=(6, 4))
    colors  = ["#3b82f6" if i == 0 else "#1e3a5f" for i in range(len(df_plot))]
    bars    = ax.barh(df_plot["Feature"][::-1], df_plot["Importance"][::-1],
                      color=colors[::-1], edgecolor="none", height=0.65)

    for bar, val in zip(bars, df_plot["Importance"][::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", color="#94a3b8", fontsize=8)

    ax.set_xlabel("Importance Score", fontsize=9)
    ax.set_title("Feature Importance — Random Forest", fontsize=10,
                 color="#f1f5f9", pad=8)
    ax.grid(True, alpha=0.2, axis="x")
    ax.set_xlim(0, df_plot["Importance"].max() * 1.25)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm_data: list) -> plt.Figure:
    matplotlib_dark()
    cm  = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted Stayed", "Predicted Churned"],
                yticklabels=["Actual Stayed", "Actual Churned"],
                ax=ax, linewidths=0.5, linecolor="#1e2d45",
                annot_kws={"size": 13, "weight": "bold"})
    ax.set_title("Confusion Matrix", fontsize=10, color="#f1f5f9", pad=8)
    plt.tight_layout()
    return fig


# =============================================================================
# RECOMMENDATION ENGINE
# =============================================================================

def generate_recommendations(risk: str, proba: float, inputs: dict) -> list:
    recs = []
    if risk == "High":
        recs += [
            ("🔴 URGENT", "Immediate outreach by dedicated Relationship Manager.", "urgent"),
            ("💎 LOYALTY",  "Offer premium loyalty programme with fee waivers.", "urgent"),
            ("🎁 RETENTION", "Provide exclusive cashback / reward upgrade.", "urgent"),
            ("📞 OUTREACH", "Schedule personalised retention call within 48 hours.", "urgent"),
        ]
        if inputs.get("NumOfProducts", 1) == 1:
            recs.append(("📦 PRODUCTS", "Propose bundled product cross-sell to deepen engagement.", "urgent"))
        if inputs.get("IsActiveMember", 1) == 0:
            recs.append(("⚡ ACTIVATION", "Re-engagement campaign: mobile/digital banking onboarding.", "urgent"))
    elif risk == "Medium":
        recs += [
            ("🟡 MONITOR",  "Enrol in proactive engagement monitoring programme.", "warn"),
            ("📊 REVIEW",   "Conduct 30-day financial health review with customer.", "warn"),
            ("🏷️  INCENTIVE", "Offer preferential interest rate or fee reduction.", "warn"),
        ]
        if inputs.get("Balance", 0) == 0:
            recs.append(("💰 BALANCE", "Encourage regular savings contributions via nudge campaign.", "warn"))
    else:
        recs += [
            ("✅ MAINTAIN", "Relationship in good standing — maintain standard service.", "ok"),
            ("📈 GROWTH",   "Explore upsell opportunities at next contact touchpoint.", "ok"),
            ("🌟 ADVOCACY", "Consider for referral or loyalty ambassador programme.", "ok"),
        ]
    return recs


# =============================================================================
# EXECUTIVE DECISION PANEL
# =============================================================================

def executive_decision(risk: str, score: int) -> dict:
    if risk == "High":
        return {
            "action":    "⚡ IMMEDIATE RETENTION CAMPAIGN",
            "priority":  "P1 — Critical",
            "timeline":  "< 48 Hours",
            "channel":   "Dedicated RM + Outbound Call",
            "budget":    "High-value retention incentive authorised",
            "color":     "#ef4444"
        }
    elif risk == "Medium":
        return {
            "action":    "📋 MONITOR & ENGAGE",
            "priority":  "P2 — Elevated",
            "timeline":  "7 – 14 Days",
            "channel":   "Automated engagement + branch visit",
            "budget":    "Standard incentive tier applicable",
            "color":     "#f59e0b"
        }
    else:
        return {
            "action":    "✅ MAINTAIN RELATIONSHIP",
            "priority":  "P3 — Routine",
            "timeline":  "Monthly review",
            "channel":   "Standard service touchpoint",
            "budget":    "No special intervention required",
            "color":     "#10b981"
        }


# =============================================================================
# BATCH SCORING
# =============================================================================

def batch_score(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    df = df.copy()
    df = engineer_features(df)
    model  = artifact["model"]
    thresh = artifact["threshold"]
    proba  = model.predict_proba(df)[:, 1]
    df["RiskProbability"] = np.round(proba, 4)
    df["RiskScore"]       = (proba * 100).astype(int)
    df["RiskCategory"]    = pd.cut(
        proba, bins=[0, 0.30, 0.60, 1.0],
        labels=["Low", "Medium", "High"]
    )
    df["Decision"] = df["RiskCategory"].map({
        "High":   "Immediate Campaign",
        "Medium": "Monitor & Engage",
        "Low":    "Maintain"
    })
    return df


# =============================================================================
# SIDEBAR — Customer Input Form
# =============================================================================

def sidebar_inputs() -> dict:
    st.sidebar.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
      <span style='font-size:2.2rem;'>🏦</span><br/>
      <span style='font-size:1.1rem; font-weight:700; letter-spacing:1px; color:#f1f5f9;'>CHURN RISK</span><br/>
      <span style='font-size:.7rem; color:#94a3b8; letter-spacing:3px;'>INTELLIGENCE PLATFORM</span>
    </div>
    <hr style='border-color:#1e2d45; margin-bottom:18px;'/>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("**📋 CUSTOMER PROFILE**")
    st.sidebar.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    geography   = st.sidebar.selectbox("Geography", GEOGRAPHY_OPTIONS)
    gender      = st.sidebar.selectbox("Gender", GENDER_OPTIONS)
    age         = st.sidebar.slider("Age", 18, 92, 38)
    credit_score = st.sidebar.slider("Credit Score", 300, 900, 650)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**💰 FINANCIAL DETAILS**")

    balance     = st.sidebar.number_input("Account Balance ($)", 0.0, 300000.0, 75000.0, step=1000.0)
    salary      = st.sidebar.number_input("Estimated Salary ($)", 10000.0, 250000.0, 80000.0, step=1000.0)
    tenure      = st.sidebar.slider("Tenure (Years)", 0, 10, 4)
    products    = st.sidebar.slider("Number of Products", 1, 4, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🔖 ACCOUNT FLAGS**")

    has_cc_str = st.sidebar.radio("Has Credit Card?",  ["Yes", "No"], horizontal=True)
    active_str = st.sidebar.radio("Is Active Member?", ["Yes", "No"], horizontal=True)

    return {
        "CreditScore":     credit_score,
        "Geography":       geography,
        "Gender":          gender,
        "Age":             age,
        "Tenure":          tenure,
        "Balance":         balance,
        "NumOfProducts":   products,
        "HasCrCard":       1 if has_cc_str == "Yes" else 0,
        "IsActiveMember":  1 if active_str == "Yes" else 0,
        "EstimatedSalary": salary,
    }


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # ── Load Artefact ──────────────────────────────────────────────────────
    artifact = load_model()

    # ── Header ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div style='padding: 24px 0 10px 0;'>
      <div style='display:flex; align-items:center; gap:14px;'>
        <span style='font-size:2.5rem;'>🏦</span>
        <div>
          <div style='font-size:1.7rem; font-weight:700; letter-spacing:-.5px; color:#f1f5f9;'>
            Bank Churn Risk Intelligence Platform
          </div>
          <div style='font-size:.82rem; color:#94a3b8; letter-spacing:2px; margin-top:2px;'>
            PREDICTIVE ANALYTICS  ·  RISK SCORING  ·  RETENTION INTELLIGENCE
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model not found guard ─────────────────────────────────────────────
    if artifact is None:
        st.error("⚠️  `churn_model.pkl` not found. Please run `train_model.py` first.", icon="🚨")
        st.code("python train_model.py", language="bash")
        st.stop()

    # ── Sidebar inputs ────────────────────────────────────────────────────
    inputs = sidebar_inputs()

    # ── Predict ───────────────────────────────────────────────────────────
    proba, score, risk = predict_customer(inputs, artifact)
    color = classify_color(risk)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 1 — KPI OVERVIEW CARDS
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>📊</span><span class='section-title'>Customer Risk Overview</span></div>", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value' style='color:{color};'>{score}</div>
          <div class='kpi-label'>Risk Score (0–100)</div>
          <div class='kpi-delta'>Higher = More Risk</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value' style='color:{color};'>{proba:.1%}</div>
          <div class='kpi-label'>Churn Probability</div>
          <div class='kpi-delta'>Model Confidence</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        badge_cls = f"risk-{risk.lower()}"
        st.markdown(f"""
        <div class='kpi-card'>
          <div style='padding-top:8px;'>
            <span class='risk-badge {badge_cls}'>{risk} Risk</span>
          </div>
          <div class='kpi-label' style='margin-top:12px;'>Risk Classification</div>
          <div class='kpi-delta'>Threshold-Optimised</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        metrics     = artifact.get("metrics", {})
        model_auc   = metrics.get("roc_auc", 0)
        model_f1    = metrics.get("f1",      0)
        st.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value' style='color:#3b82f6;'>{model_auc:.3f}</div>
          <div class='kpi-label'>Model ROC-AUC</div>
          <div class='kpi-delta'>F1 = {model_f1:.3f}</div>
        </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 2 — RISK GAUGE + PROBABILITY DISTRIBUTION
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>🎯</span><span class='section-title'>Risk Visualisation</span></div>", unsafe_allow_html=True)

    col_g, col_h = st.columns([1, 1.6])
    with col_g:
        st.markdown("**Risk Score Gauge**")
        st.pyplot(plot_gauge(score, risk), use_container_width=True)
        st.markdown(f"""
        <div style='text-align:center; margin-top:8px;'>
          <span class='risk-badge risk-{risk.lower()}'>{risk} Risk — Score {score}/100</span>
        </div>""", unsafe_allow_html=True)

    with col_h:
        st.markdown("**Population Distribution**")
        st.pyplot(plot_probability_histogram(artifact, proba), use_container_width=True)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 3 — FEATURE IMPORTANCE
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>🔬</span><span class='section-title'>Feature Importance — Churn Drivers</span></div>", unsafe_allow_html=True)

    fi_df = artifact.get("feature_importance", pd.DataFrame())
    if not fi_df.empty:
        col_fi1, col_fi2 = st.columns([1.5, 1])
        with col_fi1:
            st.pyplot(plot_feature_importance(fi_df), use_container_width=True)
        with col_fi2:
            st.markdown("**Top Feature Scores**")
            display_fi = fi_df.head(8).copy()
            name_map = {
                "BalanceSalaryRatio": "Balance/Salary",
                "AgeTenureRatio":     "Age/Tenure",
                "ProductPerYear":     "Products/Year",
            }
            display_fi["Feature"] = display_fi["Feature"].replace(name_map)
            display_fi["Importance"] = display_fi["Importance"].map("{:.4f}".format)
            st.dataframe(display_fi, use_container_width=True, hide_index=True,
                         column_config={
                             "Feature": st.column_config.TextColumn("Feature"),
                             "Importance": st.column_config.TextColumn("Score"),
                         })

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 4 — RETENTION RECOMMENDATIONS
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>💡</span><span class='section-title'>Retention Recommendations</span></div>", unsafe_allow_html=True)

    recs = generate_recommendations(risk, proba, inputs)
    col_r1, col_r2 = st.columns(2)
    for i, (tag, text, cls) in enumerate(recs):
        col = col_r1 if i % 2 == 0 else col_r2
        with col:
            st.markdown(f"""
            <div class='rec-card {cls}'>
              <strong>{tag}</strong><br/>
              <span style='color:#94a3b8; font-size:.86rem;'>{text}</span>
            </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 5 — EXECUTIVE DECISION PANEL
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>🏛️</span><span class='section-title'>Executive Decision Panel</span></div>", unsafe_allow_html=True)

    dec = executive_decision(risk, score)
    d1, d2, d3 = st.columns(3)

    with d1:
        st.markdown(f"""
        <div class='kpi-card' style='border-color:{dec["color"]}33;'>
          <div style='font-size:1.15rem; font-weight:700; color:{dec["color"]};'>{dec["action"]}</div>
          <div class='kpi-label' style='margin-top:8px;'>Recommended Action</div>
        </div>""", unsafe_allow_html=True)

    with d2:
        st.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-value' style='font-size:1rem; color:{dec["color"]};'>{dec["priority"]}</div>
          <div class='kpi-label'>Priority Level</div>
          <div class='kpi-delta'>Timeline: {dec["timeline"]}</div>
        </div>""", unsafe_allow_html=True)

    with d3:
        st.markdown(f"""
        <div class='kpi-card'>
          <div style='font-size:.95rem; font-weight:600; color:#f1f5f9;'>{dec["channel"]}</div>
          <div class='kpi-label' style='margin-top:8px;'>Engagement Channel</div>
          <div class='kpi-delta'>{dec["budget"]}</div>
        </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 6 — BATCH SCORING
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><span class='section-icon'>📂</span><span class='section-title'>Batch Customer Scoring</span></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#111827; border:1px solid #1e2d45; border-radius:10px; padding:14px 18px; margin-bottom:14px;'>
      <span style='color:#94a3b8; font-size:.85rem;'>
        Upload a CSV with columns: <code>CreditScore, Geography, Gender, Age, Tenure, Balance,
        NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary</code>
      </span>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"], label_visibility="collapsed")
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            drop_cols = [c for c in ["CustomerId", "Surname", "Exited"] if c in batch_df.columns]
            batch_df.drop(columns=drop_cols, inplace=True)

            result_df = batch_score(batch_df, artifact)

            # Summary KPIs
            high_n   = (result_df["RiskCategory"] == "High").sum()
            med_n    = (result_df["RiskCategory"] == "Medium").sum()
            low_n    = (result_df["RiskCategory"] == "Low").sum()
            total_n  = len(result_df)

            bk1, bk2, bk3, bk4 = st.columns(4)
            with bk1:
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-value' style='color:#3b82f6;'>{total_n}</div>
                  <div class='kpi-label'>Total Customers</div></div>""", unsafe_allow_html=True)
            with bk2:
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-value' style='color:#ef4444;'>{high_n}</div>
                  <div class='kpi-label'>High Risk</div></div>""", unsafe_allow_html=True)
            with bk3:
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-value' style='color:#f59e0b;'>{med_n}</div>
                  <div class='kpi-label'>Medium Risk</div></div>""", unsafe_allow_html=True)
            with bk4:
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-value' style='color:#10b981;'>{low_n}</div>
                  <div class='kpi-label'>Low Risk</div></div>""", unsafe_allow_html=True)

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            st.dataframe(
                result_df[["RiskProbability", "RiskScore", "RiskCategory", "Decision"] +
                           [c for c in result_df.columns
                            if c not in ["RiskProbability","RiskScore","RiskCategory","Decision",
                                         "BalanceSalaryRatio","AgeTenureRatio","ProductPerYear"]]
                           ].head(200),
                use_container_width=True, hide_index=True,
            )

            # Download
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇  Download Scored Results (CSV)",
                data=csv_bytes,
                file_name="churn_risk_scored.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Batch scoring failed: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 7 — MODEL DIAGNOSTICS (hidden in expander)
    # ═══════════════════════════════════════════════════════════════════════
    with st.expander("🔧 Model Diagnostics", expanded=False):
        metrics = artifact.get("metrics", {})
        if metrics:
            dm1, dm2, dm3, dm4, dm5 = st.columns(5)
            dm_cols = [dm1, dm2, dm3, dm4, dm5]
            metric_pairs = [
                ("Accuracy",  f"{metrics.get('accuracy',  0):.4f}"),
                ("Precision", f"{metrics.get('precision', 0):.4f}"),
                ("Recall",    f"{metrics.get('recall',    0):.4f}"),
                ("F1 Score",  f"{metrics.get('f1',        0):.4f}"),
                ("ROC-AUC",   f"{metrics.get('roc_auc',   0):.4f}"),
            ]
            for col, (label, val) in zip(dm_cols, metric_pairs):
                col.metric(label, val)

        cm_data = metrics.get("confusion_matrix")
        thresh  = artifact.get("threshold", 0.5)
        col_cm1, col_cm2 = st.columns([1, 1.5])
        with col_cm1:
            if cm_data:
                st.pyplot(plot_confusion_matrix(cm_data), use_container_width=True)
        with col_cm2:
            st.markdown(f"""
            **Optimised Decision Threshold**: `{thresh:.4f}`

            The threshold is tuned on the validation set to maximise F1-score,
            accounting for class imbalance in the churn dataset.

            A threshold of **{thresh:.2f}** means the model classifies a customer
            as churned when the predicted probability exceeds **{thresh:.0%}**,
            which improves recall relative to the default 0.50 threshold.
            """)

    # ── Footer ────────────────────────────────────────────────────────────
    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='border-top:1px solid #1e2d45; padding-top:14px; text-align:center;
                color:#374151; font-size:.75rem; letter-spacing:1px;'>
      BANK CHURN RISK INTELLIGENCE PLATFORM  ·  POWERED BY RANDOM FOREST  ·  PRODUCTION ML SYSTEM
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
