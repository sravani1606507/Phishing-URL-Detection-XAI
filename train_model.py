"""
train_model.py
----------------
Trains a HYBRID ensemble model for phishing URL detection:

    Base learners : Random Forest (bagging, variance reduction)
                     + Gradient-Boosted Trees (boosting, bias reduction) —
                       uses XGBoost if installed, otherwise falls back to
                       scikit-learn's HistGradientBoostingClassifier so the
                       pipeline still runs in restricted/offline environments.
    Meta learner  : Logistic Regression (stacking generalizer)

This "hybrid" bagging+boosting stacking design is a common architecture in
phishing-detection literature because it combines RF's robustness to noisy
features with GBM's ability to model complex feature interactions, and a
linear meta-learner that calibrates the combination.

A SHAP model-agnostic Explainer (built on model.predict_proba + a background
sample) is fit and persisted alongside the model so app.py can generate local
explanations for any URL at inference time.

Usage
-----
    python train_model.py --data path/to/urls.csv     # csv columns: url,label (0=legit,1=phishing)
    python train_model.py                              # falls back to a bundled synthetic demo dataset

NOTE FOR RESEARCH PAPER USE
----------------------------
The synthetic generator below exists ONLY so this repository runs end-to-end
without external downloads. For a real evaluation / publication, replace it
with a public benchmark such as PhishTank, UCI "Phishing Websites" dataset,
or a Kaggle phishing-URL corpus, and pass it via --data.
"""

import argparse
import os
import random
import string

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

from feature_extraction import extract_features, FEATURE_NAMES

RANDOM_STATE = 42
MODEL_DIR = "models"

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


# --------------------------------------------------------------------------
# Synthetic dataset generator (fallback only — see NOTE above)
# --------------------------------------------------------------------------
LEGIT_DOMAINS = [
    "google.com", "wikipedia.org", "github.com", "nytimes.com", "amazon.com",
    "microsoft.com", "apple.com", "stackoverflow.com", "linkedin.com",
    "bbc.com", "nasa.gov", "harvard.edu", "who.int", "python.org", "mozilla.org",
    "cloudflare.com", "reuters.com", "spotify.com", "dropbox.com", "adobe.com",
]
LEGIT_PATHS = [
    "", "/about", "/products", "/news/2025/report", "/docs/api",
    "/search?q=weather", "/user/settings", "/blog/latest", "/careers", "/support",
]

# Real brand domains paired with realistic "sensitive" subdomains/paths
# (accounts.google.com/signin, secure.bankofamerica.com/login, etc.).
# These teach the model that words like "login"/"account"/"secure" are NOT
# inherently suspicious — what matters is whether they sit on the brand's
# actual registrable domain (brand_in_subdomain_not_domain == 0) or not.
BRAND_REAL_DOMAINS = {
    "google": "google.com", "paypal": "paypal.com", "amazon": "amazon.com",
    "apple": "apple.com", "microsoft": "microsoft.com", "netflix": "netflix.com",
    "facebook": "facebook.com", "instagram": "instagram.com", "ebay": "ebay.com",
    "linkedin": "linkedin.com", "dropbox": "dropbox.com", "adobe": "adobe.com",
    "chase": "chase.com", "wellsfargo": "wellsfargo.com",
}
SENSITIVE_SUBDOMAINS = ["accounts.", "secure.", "login.", "signin.", "my.", ""]
SENSITIVE_PATHS = ["/login", "/signin", "/account", "/account/security",
                    "/secure/verify", "/update-billing", "/password/reset"]

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank",
    "confirm", "password", "billing", "suspend", "unlock",
]
SUSPICIOUS_TLDS = ["tk", "ml", "ga", "cf", "xyz", "top", "click", "gq"]
BRANDS = ["paypal", "bankofamerica", "apple", "amazon", "netflix", "microsoft", "chase", "wellsfargo"]


def _rand_str(n):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def generate_synthetic_dataset(n_samples=4000, seed=RANDOM_STATE) -> pd.DataFrame:
    """
    IMPORTANT DESIGN NOTE
    ----------------------
    An earlier version of this generator always used https:// for legitimate
    URLs and http:// for phishing URLs. That made `has_https` an almost
    perfect predictor on its own, so the model learned that shortcut instead
    of real phishing patterns — it then failed on real-world cases (a plain
    "instagram.com" typed without a scheme, or an HTTPS phishing site like
    "amazon.secure.login-web.com"). This version deliberately:
      - mixes http/https on BOTH classes (many real phishing kits use free
        TLS certs, so https is not a reliable signal on its own)
      - adds brand-impersonation-via-subdomain patterns
        (e.g. amazon.secure.login-web.com — brand token present, but the
        actual registrable domain is unrelated) so the brand_in_subdomain
        feature has real signal to learn from
      - adds more diverse, harder legitimate examples (subdomains, query
        params, no-www, mixed scheme) so the model can't shortcut on
        superficial structure alone
    """
    random.seed(seed)
    rows = []

    def rand_scheme(p_https):
        return "https" if random.random() < p_https else "http"

    # ---- Legitimate examples (mostly https, but not exclusively) ----
    n_legit = n_samples // 2
    n_sensitive = int(n_legit * 0.25)  # 25% are "sensitive-path-on-real-domain" examples

    for _ in range(n_legit - n_sensitive):
        domain = random.choice(LEGIT_DOMAINS)
        path = random.choice(LEGIT_PATHS)
        scheme = rand_scheme(p_https=0.85)
        use_www = random.random() < 0.6
        subdomain = "www." if use_www else random.choice(["", "mail.", "docs.", "support.", ""])
        url = f"{scheme}://{subdomain}{domain}{path}"
        rows.append((url, 0))

    for _ in range(n_sensitive):
        brand, domain = random.choice(list(BRAND_REAL_DOMAINS.items()))
        sub = random.choice(SENSITIVE_SUBDOMAINS)
        path = random.choice(SENSITIVE_PATHS)
        scheme = rand_scheme(p_https=0.95)  # real login pages are almost always https
        url = f"{scheme}://{sub}{domain}{path}"
        rows.append((url, 0))

    # ---- Phishing examples (mixed scheme, varied deception patterns) ----
    for _ in range(n_samples - n_samples // 2):
        pattern = random.choice([
            "ip", "hyphen_brand", "suspicious_tld", "long_random",
            "at_symbol", "brand_subdomain_deception",
        ])
        brand = random.choice(BRANDS)
        word = random.choice(SUSPICIOUS_WORDS)
        scheme = rand_scheme(p_https=0.45)  # attackers increasingly use HTTPS too

        if pattern == "ip":
            ip = ".".join(str(random.randint(1, 255)) for _ in range(4))
            url = f"{scheme}://{ip}/{word}/{_rand_str(6)}.php"
        elif pattern == "hyphen_brand":
            tld = random.choice(SUSPICIOUS_TLDS)
            url = f"{scheme}://{brand}-{word}-{_rand_str(4)}.{tld}/{word}"
        elif pattern == "suspicious_tld":
            tld = random.choice(SUSPICIOUS_TLDS)
            url = f"{scheme}://{brand}{_rand_str(5)}.{tld}/{word}.html"
        elif pattern == "long_random":
            url = f"{scheme}://{_rand_str(20)}.com/{word}/{_rand_str(15)}?id={_rand_str(10)}"
        elif pattern == "brand_subdomain_deception":
            # brand appears as a fake subdomain of an unrelated malicious domain
            fake_domain = f"{word}-{_rand_str(5)}"
            tld = random.choice(SUSPICIOUS_TLDS + ["com", "net"])
            url = f"{scheme}://{brand}.{word}.{fake_domain}.{tld}/{random.choice(SUSPICIOUS_WORDS)}"
        else:  # '@' redirect trick
            url = f"{scheme}://{brand}.com@{_rand_str(8)}.{random.choice(SUSPICIOUS_TLDS)}/{word}"

        rows.append((url, 1))

    # ---- Hard / ambiguous examples ----
    # Real-world phishing and legitimate URLs overlap far more than the
    # clean-cut patterns above. A model scoring 100% on data this separable
    # is a red flag, not a good result — it means the "hard cases" that
    # matter for a research paper aren't in the training/test distribution.
    # These additions create genuine class overlap:

    n_hard = max(int(n_samples * 0.12), 20)

    # (a) Typosquats: single-character edits of a real brand domain, on a
    #     normal TLD, https, no suspicious words, no IP, no long random
    #     strings — lexically almost indistinguishable from the real thing.
    for _ in range(n_hard // 2):
        brand_domain = random.choice(list(BRAND_REAL_DOMAINS.values()))
        name, dot, tld = brand_domain.partition(".")
        typo_ops = ["swap", "drop", "double", "adjacent"]
        op = random.choice(typo_ops)
        chars = list(name)
        if op == "swap" and len(chars) > 3:
            i = random.randint(1, len(chars) - 2)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif op == "drop" and len(chars) > 3:
            i = random.randint(1, len(chars) - 2)
            del chars[i]
        elif op == "double":
            i = random.randint(0, len(chars) - 1)
            chars.insert(i, chars[i])
        else:  # adjacent-key substitution (rough keyboard-neighbor sim)
            i = random.randint(0, len(chars) - 1)
            chars[i] = random.choice(string.ascii_lowercase)
        typo_domain = "".join(chars) + dot + tld
        scheme = rand_scheme(p_https=0.8)
        path = random.choice(["", "/login", "/account", "/home"])
        url = f"{scheme}://www.{typo_domain}{path}"
        rows.append((url, 1))

    # (b) Legit-but-unusual URLs: real-ish sites that happen to use longer
    #     random-looking tokens, extra params, or hyphenated marketing
    #     slugs — legitimate patterns that lexically resemble phishing.
    for _ in range(n_hard - n_hard // 2):
        domain = random.choice(LEGIT_DOMAINS)
        campaign_id = _rand_str(random.choice([6, 10, 14]))
        path_style = random.choice([
            f"/campaign-{campaign_id}?ref={_rand_str(8)}&utm_source={_rand_str(5)}",
            f"/promo/{campaign_id}/limited-time-offer",
            f"/r/{_rand_str(12)}",
            f"/verify-email?token={_rand_str(20)}",
        ])
        scheme = rand_scheme(p_https=0.9)
        url = f"{scheme}://www.{domain}{path_style}"
        rows.append((url, 0))

    random.shuffle(rows)
    df = pd.DataFrame(rows, columns=["url", "label"])

    # ---- Label noise ----
    # Simulates real-world annotation noise (mislabeled samples in public
    # phishing blocklists/allowlists are common). ~4% flip rate keeps the
    # task learnable but prevents the model from reaching artificial 100%.
    noise_rate = 0.04
    n_flip = int(len(df) * noise_rate)
    flip_idx = df.sample(n=n_flip, random_state=seed).index
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    return df.reset_index(drop=True)


def build_feature_matrix(df: pd.DataFrame):
    feats = df["url"].apply(extract_features).apply(pd.Series)
    feats = feats[FEATURE_NAMES]
    return feats, df["label"].values


def build_hybrid_model() -> StackingClassifier:
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1,
    )

    if _HAS_XGB:
        boosted = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        boosted_name = "xgboost"
    else:
        boosted = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=300, random_state=RANDOM_STATE,
        )
        boosted_name = "hist_gradient_boosting"

    meta = LogisticRegression(max_iter=1000)

    hybrid = StackingClassifier(
        estimators=[("random_forest", rf), (boosted_name, boosted)],
        final_estimator=meta,
        passthrough=False,
        cv=5,
        n_jobs=-1,
    )
    return hybrid


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"])
    return metrics, cm, report


def main(data_path=None, n_samples=4000):
    os.makedirs(MODEL_DIR, exist_ok=True)

    if data_path and os.path.exists(data_path):
        print(f"[INFO] Loading real dataset from {data_path}")
        df = pd.read_csv(data_path)
        assert {"url", "label"}.issubset(df.columns), "CSV must have 'url' and 'label' columns"
    else:
        print("[INFO] No --data supplied — generating synthetic demo dataset.")
        print("[INFO] For research-grade results, supply a real benchmark via --data (see docstring).")
        df = generate_synthetic_dataset(n_samples=n_samples)

    print(f"[INFO] Dataset size: {len(df)} | Phishing: {int(df['label'].sum())} | Legit: {int((df['label']==0).sum())}")
    print(f"[INFO] Boosted base learner: {'XGBoost' if _HAS_XGB else 'HistGradientBoosting (sklearn fallback, xgboost not installed)'}")

    print("[INFO] Extracting features...")
    X, y = build_feature_matrix(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print("[INFO] Training hybrid stacking ensemble...")
    model = build_hybrid_model()
    model.fit(X_train, y_train)

    print("[INFO] Evaluating...")
    metrics, cm, report = evaluate(model, X_test, y_test)
    print("\n=== Evaluation Metrics ===")
    for k, v in metrics.items():
        print(f"{k:>10}: {v:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)

    joblib.dump(model, os.path.join(MODEL_DIR, "hybrid_model.joblib"))
    joblib.dump(FEATURE_NAMES, os.path.join(MODEL_DIR, "feature_names.joblib"))

    background = X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)
    background.to_csv(os.path.join(MODEL_DIR, "shap_background.csv"), index=False)

    print("\n[INFO] Building SHAP explainer (model-agnostic, wraps predict_proba)...")
    try:
        import shap
        explainer = shap.Explainer(model.predict_proba, background)
        joblib.dump(explainer, os.path.join(MODEL_DIR, "shap_explainer.joblib"))
        print("[INFO] SHAP explainer saved.")
    except ImportError:
        print("[WARN] `shap` is not installed in this environment — skipping explainer "
              "creation. Install shap and re-run train_model.py to enable SHAP plots in app.py.")

    with open(os.path.join(MODEL_DIR, "metrics.txt"), "w") as fh:
        fh.write("=== Evaluation Metrics ===\n")
        for k, v in metrics.items():
            fh.write(f"{k}: {v:.4f}\n")
        fh.write("\nConfusion Matrix:\n")
        fh.write(np.array2string(cm))
        fh.write("\n\nClassification Report:\n")
        fh.write(report)

    print(f"\n[INFO] Artifacts saved to '{MODEL_DIR}/':")
    for fname in ["hybrid_model.joblib", "feature_names.joblib", "shap_explainer.joblib",
                  "shap_background.csv", "metrics.txt"]:
        path = os.path.join(MODEL_DIR, fname)
        print(f"  - {fname}" + ("" if os.path.exists(path) else "  (NOT created)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train hybrid phishing URL detection model.")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV with columns: url,label")
    parser.add_argument("--n_samples", type=int, default=4000, help="Synthetic sample count if no --data given")
    args = parser.parse_args()
    main(data_path=args.data, n_samples=args.n_samples)