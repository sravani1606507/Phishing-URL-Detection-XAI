"""
feature_extraction.py
----------------------
Lexical, domain, and structural feature extraction for phishing URL
detection. Every feature is computed directly from the raw URL string
(no network calls, no WHOIS/DNS lookups) so extraction is instant and
works fully offline.

Author: Cybersecurity ML Research Team
"""

import re
import math
from collections import Counter
from urllib.parse import urlparse

# --------------------------------------------------------------------------
# Reference lists used by heuristic lexical features
# --------------------------------------------------------------------------
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update", "bank",
    "confirm", "password", "pay", "billing", "webscr", "ebayisapi",
    "suspend", "unlock", "recover", "wallet", "security", "auth", "gift",
]

SHORTENING_SERVICES = [
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "shorte.st", "cutt.ly", "rebrand.ly", "rb.gy",
]

SUSPICIOUS_TLDS = [
    "zip", "review", "country", "kim", "cricket", "science", "work",
    "party", "gq", "link", "xyz", "top", "click", "tk", "ml", "ga", "cf",
]

IP_PATTERN = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|[01]?\d?\d)$"
)

# Canonical, ordered feature schema. train_model.py and app.py both import
# this list so the feature vector fed to the model is always consistent.
FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "num_dots",
    "num_hyphens", "num_underscore", "num_slash", "num_question",
    "num_equal", "num_at", "num_and", "num_percent", "num_digits",
    "digit_ratio", "has_ip", "has_https", "has_port", "num_subdomains",
    "path_depth", "url_entropy", "domain_entropy", "num_suspicious_words",
    "has_suspicious_tld", "num_params", "has_shortening_service",
    "has_double_slash_redirect", "num_www", "has_hyphen_in_domain",
    "tld_length", "count_special_chars",
]


def _shannon_entropy(s: str) -> float:
    """Shannon entropy of a string — phishing URLs with random tokens
    tend to have higher entropy than natural-language brand domains."""
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _safe_parse(url: str):
    """Ensure the URL has a scheme so urlparse extracts hostname correctly."""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "http://" + url
    try:
        return urlparse(url)
    except Exception:
        return urlparse("http://invalid-url.local")


def extract_features(url: str) -> dict:
    """
    Extract a dictionary of lexical, domain, and structural features
    from a raw URL string.

    Parameters
    ----------
    url : str
        Raw URL, with or without scheme.

    Returns
    -------
    dict
        Feature name -> numeric value, keys match FEATURE_NAMES exactly.
    """
    url = (url or "").strip()
    parsed = _safe_parse(url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    domain_parts = hostname.split(".") if hostname else []
    tld = domain_parts[-1] if len(domain_parts) > 1 else ""

    f = {}
    f["url_length"] = len(url)
    f["hostname_length"] = len(hostname)
    f["path_length"] = len(path)
    f["num_dots"] = url.count(".")
    f["num_hyphens"] = url.count("-")
    f["num_underscore"] = url.count("_")
    f["num_slash"] = url.count("/")
    f["num_question"] = url.count("?")
    f["num_equal"] = url.count("=")
    f["num_at"] = url.count("@")
    f["num_and"] = url.count("&")
    f["num_percent"] = url.count("%")
    f["num_digits"] = sum(c.isdigit() for c in url)
    f["digit_ratio"] = f["num_digits"] / max(len(url), 1)
    f["has_ip"] = 1 if IP_PATTERN.match(hostname) else 0
    f["has_https"] = 1 if parsed.scheme == "https" else 0
    f["has_port"] = 1 if parsed.port else 0
    f["num_subdomains"] = max(len(domain_parts) - 2, 0)
    f["path_depth"] = len([p for p in path.split("/") if p])
    f["url_entropy"] = round(_shannon_entropy(url), 4)
    f["domain_entropy"] = round(_shannon_entropy(hostname), 4)
    f["num_suspicious_words"] = sum(1 for w in SUSPICIOUS_WORDS if w in url.lower())
    f["has_suspicious_tld"] = 1 if tld.lower() in SUSPICIOUS_TLDS else 0
    f["num_params"] = len(query.split("&")) if query else 0
    f["has_shortening_service"] = 1 if any(s in hostname.lower() for s in SHORTENING_SERVICES) else 0
    f["has_double_slash_redirect"] = 1 if url.rfind("//") > 7 else 0
    f["num_www"] = url.lower().count("www")
    f["has_hyphen_in_domain"] = 1 if "-" in hostname else 0
    f["tld_length"] = len(tld)
    f["count_special_chars"] = sum(
        url.count(c) for c in
        ["~", "`", "!", "$", "^", "*", "(", ")", "+", "{", "}", "[", "]", "|", "\\", ":", ";", "'", '"', "<", ">", ","]
    )
    return f


def features_to_vector(feat_dict: dict) -> list:
    """Convert a feature dict into an ordered numeric vector (FEATURE_NAMES order)."""
    return [feat_dict[name] for name in FEATURE_NAMES]


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login/verify-account.php?user=admin&pass=1234",
        "http://secure-paypal-login.tk/update/confirm",
        "https://bit.ly/3xR7z9K",
    ]
    for u in test_urls:
        feats = extract_features(u)
        print(f"\nURL: {u}")
        for k, v in feats.items():
            print(f"  {k:28s}: {v}")
