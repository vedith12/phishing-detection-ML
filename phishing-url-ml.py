# phish_url_detector_ml_conclusions.py
# Purpose: URL-focused phishing detector with heuristics + ML, and printed cybersecurity conclusions.

import re
import sys
import math
import urllib.parse as urlparse
from collections import Counter, defaultdict

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, precision_score, recall_score, f1_score
)

# ---------------------------
# Heuristic rules (URL only)
# ---------------------------

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "update", "secure", "bank", "account",
    "signin", "password", "confirm", "ebay", "paypal", "icloud"
}

COMMON_TLDS = {
    "com","org","net","in","co","gov","edu","io","ai","uk","de","jp","fr","ca","au","us"
}

IPV4_REGEX = re.compile(
    r"^(?:\d{1,3}\.){3}\d{1,3}$"
)

def is_ip_address(host):
    if not host:
        return False
    if IPV4_REGEX.match(host):
        parts = host.split(".")
        return all(0 <= int(p) <= 255 for p in parts)
    return False

def extract_host(netloc: str) -> str:
    # Strip potential userinfo and port
    if "@" in netloc:
        netloc = netloc.split("@", 1)[-1]
    if ":" in netloc:
        netloc = netloc.split(":", 1)[0]
    return netloc.lower()

def extract_url_features(u: str) -> dict:
    # Parse safely
    try:
        p = urlparse.urlparse(u)
    except Exception:
        p = urlparse.urlparse("")
    netloc = extract_host(p.netloc)
    path_q = (p.path or "") + ("?" + p.query if p.query else "")
    url_norm = u.strip()

    # Lexical counts
    features = {}
    features["length_url"] = len(url_norm)
    features["qty_slash_url"] = url_norm.count("/")
    features["qty_dot_url"] = url_norm.count(".")
    features["qty_hyphen_url"] = url_norm.count("-")
    features["qty_underline_url"] = url_norm.count("_")
    features["qty_equal_url"] = url_norm.count("=")
    features["qty_percent_url"] = url_norm.count("%")
    features["qty_questionmark_url"] = url_norm.count("?")
    features["qty_ampersand_url"] = url_norm.count("&")
    features["qty_at_url"] = url_norm.count("@")
    features["qty_dollar_url"] = url_norm.count("$")
    features["num_params"] = url_norm.count("=")  # rough proxy

    # Host and domain related
    features["has_https"] = int(url_norm.lower().startswith("https://"))
    features["is_ip_domain"] = int(is_ip_address(netloc))
    features["has_punycode"] = int("xn--" in netloc)
    features["digits_in_host"] = sum(c.isdigit() for c in netloc)
    features["host_length"] = len(netloc)
    features["subdomain_count"] = max(0, netloc.count(".") - 1)

    # TLD heuristic (very rough; not using PSL to keep it dependency-light)
    tld = netloc.rsplit(".", 1)[-1] if "." in netloc else ""
    features["tld_common"] = int(tld in COMMON_TLDS)
    features["tld_length"] = len(tld)

    # Keyword flags
    lw = url_norm.lower()
    features["has_phish_keyword"] = int(any(k in lw for k in SUSPICIOUS_KEYWORDS))

    return features

def heuristic_verdict(u: str):
    """Score URL with transparent reasons."""
    p = urlparse.urlparse(u)
    netloc = extract_host(p.netloc)
    reasons = []
    score = 0

    if is_ip_address(netloc):
        score += 2
        reasons.append("Uses IP address instead of domain")
    if "@" in u:
        score += 2
        reasons.append("'@' symbol present (can hide real host)")
    if len(u) > 75:
        score += 1
        reasons.append("Unusually long URL")
    if netloc.count(".") - 1 > 2:
        score += 1
        reasons.append("Too many subdomains")
    if any(k in u.lower() for k in SUSPICIOUS_KEYWORDS):
        score += 2
        reasons.append("Contains phishing-related keywords")
    if not u.lower().startswith("https://"):
        score += 1
        reasons.append("No HTTPS (unencrypted scheme)")
    if "xn--" in netloc:
        score += 2
        reasons.append("Punycode/homograph pattern found")

    verdict = "Phishy" if score >= 4 else ("Suspicious" if score >= 2 else "Legitimate")
    return verdict, reasons, score

# ---------------------------
# Data loading
# ---------------------------

DEFAULT_SAMPLES = [
    ("https://www.google.com/", 0),
    ("https://www.microsoft.com/", 0),
    ("https://github.com/", 0),
    ("https://www.icicibank.com/", 0),
    ("http://192.168.0.1/login/verify", 1),
    ("http://example.com@malicious-site.ru/verify", 1),
    ("https://xn--gooogle-qmc.com", 1),
    ("https://mybank.secure-login-update.com", 1),
    ("http://paypal.com.secure-update.info/login", 1),
    ("https://secure-paypal.com.account.update.info", 1),
]

def load_urls_labels(csv_path: str | None):
    if csv_path:
        df = pd.read_csv(csv_path)
        assert {"url", "label"}.issubset(df.columns), "CSV must have columns: url,label"
        return df["url"].tolist(), df["label"].astype(int).tolist()
    # Fall back to defaults if no CSV provided
    urls, labels = zip(*DEFAULT_SAMPLES)
    return list(urls), list(labels)

# ---------------------------
# Main pipeline
# ---------------------------

def run(csv_path: str | None = None, random_state: int = 42):
    urls, labels = load_urls_labels(csv_path)

    # 1) Heuristic pass per-URL
    print("\n=== Heuristic URL Analysis ===")
    heuristic_counts = Counter()
    reason_counter = Counter()
    scores = []
    verdicts = []
    for u, y in zip(urls, labels):
        v, rs, sc = heuristic_verdict(u)
        verdicts.append(v)
        scores.append(sc)
        heuristic_counts[v] += 1
        for r in rs:
            reason_counter[r] += 1
        print(f"- URL: {u}")
        print(f"  Verdict: {v}")
        if rs:
            for r in rs:
                print(f"   • {r}")

    # 2) Feature extraction for ML
    X = pd.DataFrame([extract_url_features(u) for u in urls])
    y = np.array(labels)

    # Avoid training if data is too small or single-class
    trainable = len(set(y)) > 1 and len(y) >= 8

    print("\n=== ML Training & Evaluation (RandomForest) ===")
    if trainable:
        X_train, X_test, y_train, y_test, u_train, u_test = train_test_split(
            X, y, urls, test_size=0.3, random_state=random_state, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=random_state, class_weight="balanced_subsample"
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print("Confusion Matrix (rows=true, cols=pred):")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, digits=3, zero_division=0))

        fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        top_fi = fi.head(10)

        # 3) Cybersecurity conclusions (printed)
        print("\n===CONCLUSIONS ===")
        # Heuristic landscape
        print(f"- Heuristics flagged {heuristic_counts.get('Phishy', 0)} phishy and {heuristic_counts.get('Suspicious', 0)} suspicious URLs; top red flags: {', '.join([f'{k} ({v})' for k,v in reason_counter.most_common(3)])}.")
        # Model performance interpretation
        print(f"- Model recall={rec:.2f} and precision={prec:.2f}; prioritize high recall to avoid missing real phish, while monitoring precision to reduce noise to users.")
        # Explainability
        print(f"- Most influential URL features (top 5): {', '.join([f'{k}' for k in top_fi.head(5).index])}; these are interpretable and can be taught to users.")
        # Generalization caution
        print("- Features may not generalize across datasets; combine multiple datasets and validate regularly to reduce bias and drift.")
        # Actionable guidance
        print("- Treat 'Phishy' verdicts as high risk; do not click; verify the domain spelling, avoid '@' and punycode traps, and prefer phishing-resistant MFA.")
        # Defense-in-depth
        print("- Use defense-in-depth: URL filtering, protective DNS, link isolation, and training aligned with recognized phishing difficulty scales (e.g., NIST Phish Scale).")
    else:
        print("Dataset too small or single-class; trained model skipped. Heuristic results above can still guide users.")

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    run(csv_path)
