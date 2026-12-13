"""
app.py
-------
Streamlit dashboard for Explainable Phishing URL Detection.

Loads the trained hybrid ensemble + SHAP explainer produced by
train_model.py and renders, for any user-supplied URL:
  - Legitimate / Phishing prediction with confidence
  - A 0-100 normalized Risk Score with a visual gauge
  - Extracted lexical/domain/structural features
  - SHAP local explanation (waterfall + force plots) showing which
    features pushed the prediction toward phishing vs. legitimate

Run with:
    streamlit run app.py
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from feature_extraction import extract_features

MODEL_DIR = "models"

st.set_page_config(
    page_title="Explainable Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
)

# --------------------------------------------------------------------------
# CUSTOM CSS — Perfectly aligned result cards, clear hierarchy, high contrast
# --------------------------------------------------------------------------
CUSTOM_CSS = """
<style>

html, body, [class*="css"] {
    font-family: 'Segoe UI', 'Inter', -apple-system, sans-serif;
    color: #000000 !important;
}

.stApp {
    background: linear-gradient(180deg, #eaf4ff 0%, #dcedfc 50%, #cfe6fb 100%);
}

/* Page container top padding */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 1400px;
}

/* ---------- Hero banner ---------- */
.hero-banner {
    background: linear-gradient(135deg, #2b5876 0%, #4e4376 100%);
    padding: 1.5rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15);
}

.hero-title {
    font-size: 2.8rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    margin: 0 0 0.5rem 0 !important;
    letter-spacing: -0.5px;
    line-height: 1.2;
}

.hero-subtitle {
    color: #f1f5f9 !important;
    font-size: 1.05rem !important;
    margin: 0 !important;
    font-weight: 400;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #d6ebff 0%, #c3e0fb 100%);
    border-right: 1px solid rgba(0, 0, 0, 0.1);
}

section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li {
    color: #000000 !important;
    font-size: 0.9rem;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #0f172a !important;
    font-weight: 700;
}

/* ---------- Input Label & Inputs ---------- */
label, .stMarkdown p, div[data-testid="stWidgetLabel"] p {
    color: #000000 !important;
    font-weight: 600 !important;
}

.stTextInput > div > div > input {
    background-color: #ffffff;
    color: #000000 !important;
    border: 1.5px solid #64748b;
    border-radius: 8px;
    padding: 0.5rem 0.8rem;
    font-weight: 500;
}

.stTextInput > div > div > input:focus {
    border: 1.5px solid #0284c7;
    box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.2);
}

.stButton > button {
    background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
    color: #ffffff !important;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.5rem;
    box-shadow: 0 4px 12px rgba(2, 132, 199, 0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.5);
}

/* ---------- Result cards ---------- */
.result-card {
    border-radius: 10px;
    padding: 0.8rem 1rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 85px;
    box-sizing: border-box;
}

.result-card-phishing {
    background: linear-gradient(135deg, #fee2e2 0%, #fca5a5 100%);
    border: 1.5px solid #ef4444;
}

.result-card-legit {
    background: linear-gradient(135deg, #dcfce7 0%, #86efac 100%);
    border: 1.5px solid #22c55e;
}

.result-card h3 {
    margin: 0;
    color: #0f172a !important;
    font-size: 1.25rem !important;
    font-weight: 800;
}

/* ---------- Metric widgets ---------- */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1.5px solid #cbd5e1;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    min-height: 85px;
    box-sizing: border-box;
}

div[data-testid="stMetricLabel"] {
    color: #0f172a !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
}

div[data-testid="stMetricValue"] {
    color: #0284c7 !important;
    font-weight: 800;
    font-size: 1.6rem !important;
}

/* ---------- Section headers ---------- */
h2, h3, h4, h5 {
    color: #0f172a !important;
    font-weight: 800 !important;
}

.stCaption {
    color: #000000 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}

hr {
    margin: 1.2rem 0 !important;
    border-color: #cbd5e1;
}

/* ---------- Dataframe container ---------- */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1.5px solid #cbd5e1;
}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "hybrid_model.joblib"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    explainer_path = os.path.join(MODEL_DIR, "shap_explainer.joblib")
    explainer = joblib.load(explainer_path) if os.path.exists(explainer_path) else None
    return model, feature_names, explainer


def risk_gauge(score: float):
    color = "#2ecc71" if score < 40 else "#f1c40f" if score < 70 else "#e74c3c"
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=score,
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#000000"},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0, 40], "color": "rgba(46, 204, 113, 0.25)"},
                {"range": [40, 70], "color": "rgba(241, 196, 15, 0.25)"},
                {"range": [70, 100], "color": "rgba(231, 76, 60, 0.25)"},
            ],
            "threshold": {
                "line": {"color": "#0f172a", "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        title={
            "text": "<b>Phishing Risk Score</b>",
            "y": 0.95,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
            "font": {"color": "#000000", "size": 15, "family": "Segoe UI, sans-serif"}
        },
        height=180,
        margin=dict(l=20, r=20, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#000000"},
    )
    return fig


def main():
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">🛡️ Explainable AI for Phishing URL Detection</h1>
            <p class="hero-subtitle">
                Hybrid ML ensemble (Random Forest + Gradient-Boosted Trees → Logistic Regression Stacking) with SHAP local interpretability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_path = os.path.join(MODEL_DIR, "hybrid_model.joblib")
    if not os.path.exists(model_path):
        st.error(
            "No trained model found. Run `python train_model.py` first to "
            "generate model artifacts in the `models/` directory."
        )
        st.stop()

    model, feature_names, explainer = load_artifacts()

    with st.sidebar:
        st.header("About")
        st.write(
            "Extracts lexical, domain, and structural features directly "
            "from a raw URL (no network/WHOIS calls) and uses a hybrid "
            "stacking ensemble to classify it as **Legitimate** or "
            "**Phishing**. SHAP explains each prediction."
        )
        st.markdown("---")
        st.write("**Model:** Stacking(RF, GBM) → LogisticRegression")
        st.write("**Explainability:** SHAP (Permutation explainer)")
        if explainer is None:
            st.warning(
                "SHAP explainer artifact not found. Install `shap` and "
                "re-run `train_model.py` to enable the explanation panel."
            )

    top_col1, top_col2 = st.columns([3, 1], vertical_alignment="bottom")
    with top_col1:
        url = st.text_input(
            "Enter a URL to analyze",
            placeholder="e.g., http://secure-paypal-login.tk/update/confirm",
        )
    with top_col2:
        analyze = st.button("Analyze URL", type="primary")

    if analyze and url.strip():
        with st.spinner("Extracting features and running inference..."):
            feats = extract_features(url)
            X_input = pd.DataFrame([feats])[feature_names]

            proba = model.predict_proba(X_input)[0]
            pred_class = int(np.argmax(proba))
            label = "Phishing" if pred_class == 1 else "Legitimate"
            confidence = proba[pred_class] * 100
            risk_score = proba[1] * 100  # P(phishing) normalized to 0-100

        if explainer is not None:
            with st.spinner("Computing SHAP attributions..."):
                shap_values = explainer(X_input)
            try:
                sv_phish = shap_values[0, :, 1]
            except Exception:
                sv_phish = shap_values[0]
        else:
            sv_phish = None

        # ---------- Row 1: Aligned Prediction, Confidence & Gauge ----------
        col1, col2, col3 = st.columns([1.2, 1, 1.4], vertical_alignment="top")

        with col1:
            card_class = "result-card-phishing" if label == "Phishing" else "result-card-legit"
            icon = "⚠️" if label == "Phishing" else "✅"
            st.markdown(
                f"""
                <div class="result-card {card_class}">
                    <h3>{icon} Prediction: {label}</h3>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.metric("Confidence", f"{confidence:.2f}%")

        with col3:
            st.plotly_chart(risk_gauge(risk_score), width="stretch")

        st.markdown("---")

        # ---------- Row 2: SHAP explanations below ----------
        st.markdown("### 🧠 SHAP Explanation — Why this decision?")

        if explainer is None or sv_phish is None:
            st.info(
                "SHAP explainer not available in this deployment. "
                "Install `shap` and re-run `train_model.py` to enable this section."
            )
        else:
            import shap

            shap_col1, shap_col2, shap_col3 = st.columns([1, 1, 1], vertical_alignment="top")

            with shap_col1:
                st.caption("Waterfall Plot")
                fig = plt.figure(figsize=(4.5, 4))
                shap.plots.waterfall(sv_phish, show=False, max_display=8)
                st.pyplot(fig, bbox_inches="tight", width="stretch")
                plt.close(fig)

            with shap_col2:
                st.caption("Force Plot")
                force_fig = shap.plots.force(sv_phish, matplotlib=True, show=False)
                force_fig.set_size_inches(4.5, 3)
                st.pyplot(force_fig, bbox_inches="tight", width="stretch")
                plt.close(force_fig)

            with shap_col3:
                st.caption("Top Contributing Features")
                contrib_df = pd.DataFrame({
                    "feature": feature_names,
                    "shap_value": np.array(sv_phish.values),
                    "feature_value": X_input.iloc[0].values,
                }).sort_values("shap_value", key=np.abs, ascending=False).head(6)
                st.dataframe(contrib_df, width="stretch", height=220)

            st.caption(
                "Positive SHAP values push the prediction toward **Phishing**; "
                "negative values push it toward **Legitimate**."
            )

    elif analyze:
        st.warning("Please enter a URL.")


if __name__ == "__main__":
    main()