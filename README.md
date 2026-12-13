# Explainable AI for Phishing URL Detection

A hybrid Machine Learning + SHAP-based Explainable AI system for detecting
phishing URLs from raw lexical, domain, and structural characteristics —
with an interactive Streamlit dashboard.

## Architecture

```
phishing_xai/
├── feature_extraction.py   # URL -> 30-dim lexical/domain/structural feature vector
├── train_model.py          # Trains hybrid stacking ensemble + fits SHAP explainer
├── app.py                  # Streamlit UI: prediction, risk gauge, SHAP plots
├── requirements.txt
├── models/                 # Generated artifacts (after running train_model.py)
│   ├── hybrid_model.joblib
│   ├── feature_names.joblib
│   ├── shap_explainer.joblib
│   ├── shap_background.csv
│   └── metrics.txt
└── README.md
```

### 1. Feature Extraction (`feature_extraction.py`)
Extracts 30 features directly from the raw URL string — no DNS/WHOIS/network
calls, so it's instant and works fully offline. Categories:

| Category    | Examples |
|-------------|----------|
| Lexical     | `url_length`, `num_digits`, `digit_ratio`, `url_entropy`, `count_special_chars` |
| Domain      | `hostname_length`, `has_ip`, `num_subdomains`, `has_suspicious_tld`, `domain_entropy` |
| Structural  | `path_depth`, `num_params`, `has_https`, `has_port`, `has_shortening_service`, `has_double_slash_redirect` |

### 2. Hybrid Model (`train_model.py`)
A **stacking ensemble** combining two complementary base learners with a
linear meta-learner:

- **Random Forest** (bagging) — robust to noisy/irrelevant features, low variance
- **XGBoost** (boosting) — captures complex, non-linear feature interactions,
  low bias (falls back to scikit-learn's `HistGradientBoostingClassifier`
  automatically if `xgboost` isn't installed, so the pipeline remains
  fully runnable)
- **Logistic Regression** — meta-learner that calibrates and combines the
  two base learners' out-of-fold predictions (5-fold stacking CV)

This bagging + boosting + linear-stacking design is a common "hybrid model"
architecture in phishing-detection literature, balancing variance reduction,
bias reduction, and calibrated probability outputs.

**Note on the bundled dataset:** since this environment has no internet
access, `train_model.py` ships with a synthetic URL generator so the whole
pipeline runs end-to-end out of the box. **For real experiments or a
research paper, replace it** with a public benchmark (PhishTank, the UCI
"Phishing Websites" dataset, or a Kaggle phishing-URL corpus) via:

```bash
python train_model.py --data path/to/urls.csv   # CSV columns: url,label (0=legit, 1=phishing)
```

### 3. Explainability (SHAP)
`train_model.py` fits a **model-agnostic `shap.Explainer`** wrapping
`model.predict_proba`, using a 100-row background sample from the training
set. Because it's model-agnostic, it works regardless of which base
learners are in the stack. `app.py` calls this explainer at inference time
to produce:
- **Waterfall plot** — how each feature pushed the prediction away from the
  base rate, for the specific URL entered
- **Force plot** — the same attribution as an additive push/pull diagram
- **Top contributing features table** — ranked by |SHAP value|

### 4. Deployment UI (`app.py`)
Streamlit app with:
- URL text input + "Analyze" button
- Legitimate/Phishing verdict with confidence %
- 0–100 **Risk Score** gauge (`P(phishing) × 100`)
- Extracted feature table
- SHAP waterfall & force plots, top-feature ranking

## Setup

```bash
pip install -r requirements.txt
python train_model.py            # trains on synthetic demo data by default
streamlit run app.py
```

To train on a real dataset:
```bash
python train_model.py --data data/phishing_urls.csv
```

## Evaluation

`train_model.py` reports accuracy, precision, recall, F1, and ROC-AUC on a
held-out 20% test split, and writes them to `models/metrics.txt` along with
the confusion matrix and full classification report — ready to drop into a
results table.

## Suggested Paper Structure

1. **Introduction** — phishing threat landscape, motivation for lexical-only
   (URL-string) detection and for explainability in security ML
2. **Related Work** — ML-based phishing detection, SHAP/LIME in security XAI
3. **Methodology**
   - 3.1 Feature Engineering (30 lexical/domain/structural features — Table)
   - 3.2 Hybrid Ensemble Architecture (RF + Boosted Trees → LR stacking — diagram)
   - 3.3 SHAP-based Local Explanation methodology
4. **Experimental Setup** — dataset, train/test split, hyperparameters
5. **Results** — accuracy/precision/recall/F1/ROC-AUC, confusion matrix,
   SHAP global feature-importance summary (aggregate `|shap_value|` across
   the test set), case-study waterfall plots for representative phishing
   and legitimate URLs
6. **Discussion** — most predictive features, model interpretability vs.
   detection performance trade-offs, limitations (lexical-only ignores
   page content/visual cloning), false-positive analysis
7. **Conclusion & Future Work** — combining lexical features with HTML/DOM
   or screenshot-based features, real-time deployment considerations

## Limitations & Ethical Note

This is a defensive security research tool. It classifies URLs using only
public, surface-level string characteristics; it does not fetch, render, or
interact with the target page, and it is not a substitute for browser
phishing protections, email security gateways, or user awareness training.
