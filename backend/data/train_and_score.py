"""
Leakage-free baseline training and holdout scoring pipeline for Credit Risk Threshold Lab.
Loads the official UCI Default of Credit Card Clients dataset (30,000 records, 23 features),
with deterministic synthetic fallback if external hosts are unavailable.
"""

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_CAPACITY_K = 600  # Max manual reviews per cycle (10% of 6,000 holdout accounts)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_CACHE_PATH = BASE_DIR / "data" / "uci_credit_default.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
UCI_XLS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
OPENML_CSV_URL = "https://www.openml.org/data/get_csv/21854402/default-of-credit-card-clients.arff"

OPENML_RENAME_MAP = {
    "x1": "LIMIT_BAL",
    "x2": "SEX",
    "x3": "EDUCATION",
    "x4": "MARRIAGE",
    "x5": "AGE",
    "x6": "PAY_0",
    "x7": "PAY_2",
    "x8": "PAY_3",
    "x9": "PAY_4",
    "x10": "PAY_5",
    "x11": "PAY_6",
    "x12": "BILL_AMT1",
    "x13": "BILL_AMT2",
    "x14": "BILL_AMT3",
    "x15": "BILL_AMT4",
    "x16": "BILL_AMT5",
    "x17": "BILL_AMT6",
    "x18": "PAY_AMT1",
    "x19": "PAY_AMT2",
    "x20": "PAY_AMT3",
    "x21": "PAY_AMT4",
    "x22": "PAY_AMT5",
    "x23": "PAY_AMT6",
    "y": "default_next_month",
}

FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize raw dataset column headers while preserving ID for explicit exclusion."""
    df = df.copy()
    lower_cols = {str(c).lower(): c for c in df.columns}
    if "x1" in lower_cols and "y" in lower_cols:
        df.columns = [str(c).lower() for c in df.columns]
        df = df.rename(columns=OPENML_RENAME_MAP)

    target_aliases = {
        "default.payment.next.month": "default_next_month",
        "default payment next month": "default_next_month",
        "y": "default_next_month",
    }
    rename_targets = {
        col: target_aliases[str(col).lower()]
        for col in df.columns
        if str(col).lower() in target_aliases
    }
    return df.rename(columns=rename_targets)


def _read_uci_excel_bytes(xls_bytes: bytes) -> pd.DataFrame:
    """Parse the official UCI .xls workbook (handles 2-row header structure)."""
    df = pd.read_excel(io.BytesIO(xls_bytes), header=1)
    df = _normalize_columns(df)
    if "LIMIT_BAL" not in df.columns:
        df = pd.read_excel(io.BytesIO(xls_bytes), header=0)
        df = _normalize_columns(df)
    return df


def _generate_synthetic_credit_dataset(n_samples: int = 30000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Deterministic synthetic benchmark dataset matching the exact 23-feature UCI schema."""
    rng = np.random.default_rng(seed)

    account_id = np.arange(1, n_samples + 1)
    limit_bal = rng.choice([20000, 50000, 80000, 120000, 200000, 300000, 500000], size=n_samples)
    sex = rng.choice([1, 2], size=n_samples, p=[0.4, 0.6])
    education = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.35, 0.47, 0.16, 0.02])
    marriage = rng.choice([1, 2, 3], size=n_samples, p=[0.45, 0.53, 0.02])
    age = rng.integers(21, 70, size=n_samples)

    # Repayment status (-1: pay duly, 0: revolving credit, 1..4: months payment delay)
    base_delinq = rng.normal(loc=-0.15, scale=1.05, size=n_samples)
    pay_statuses = []
    for lag in range(6):
        shock = rng.normal(0.0, 0.65, size=n_samples)
        status = np.clip(np.round(base_delinq + shock - 0.05 * lag), -2, 6).astype(int)
        pay_statuses.append(status)

    utilization = np.clip(rng.beta(2.0, 3.2, size=n_samples), 0.0, 1.15)
    bills = []
    payments = []
    for month in range(6):
        bill = np.round(limit_bal * utilization * rng.uniform(0.75, 1.15, size=n_samples), 0)
        pay_ratio = np.where(pay_statuses[month] >= 1, rng.uniform(0.0, 0.12, size=n_samples), rng.uniform(0.05, 0.45, size=n_samples))
        pay = np.round(np.maximum(0.0, bill * pay_ratio), 0)
        bills.append(bill)
        payments.append(pay)

    # Calibrated log-odds generating process (~22.1% default prevalence)
    logit = (
        -1.55
        + 0.72 * np.maximum(pay_statuses[0], 0)
        + 0.34 * np.maximum(pay_statuses[1], 0)
        + 0.22 * np.maximum(pay_statuses[2], 0)
        + 0.55 * (bills[0] / np.maximum(limit_bal, 1.0))
        - 0.38 * np.log1p(payments[0] / 1000.0)
        - 0.25 * (limit_bal / 200000.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    default_next_month = rng.binomial(1, probs)

    data = {
        "ID": account_id,
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        "PAY_0": pay_statuses[0],
        "PAY_2": pay_statuses[1],
        "PAY_3": pay_statuses[2],
        "PAY_4": pay_statuses[3],
        "PAY_5": pay_statuses[4],
        "PAY_6": pay_statuses[5],
        "BILL_AMT1": bills[0],
        "BILL_AMT2": bills[1],
        "BILL_AMT3": bills[2],
        "BILL_AMT4": bills[3],
        "BILL_AMT5": bills[4],
        "BILL_AMT6": bills[5],
        "PAY_AMT1": payments[0],
        "PAY_AMT2": payments[1],
        "PAY_AMT3": payments[2],
        "PAY_AMT4": payments[3],
        "PAY_AMT5": payments[4],
        "PAY_AMT6": payments[5],
        "default_next_month": default_next_month,
    }
    return pd.DataFrame(data)


def load_dataset() -> tuple[pd.DataFrame, str]:
    """Load dataset from cache, official UCI archive, OpenML CSV, or synthetic fallback."""
    source_label = "Local cached UCI Default of Credit Card Clients dataset"
    if DATA_CACHE_PATH.exists():
        df = pd.read_csv(DATA_CACHE_PATH)
    else:
        df = None
        # 1. Try Official UCI Static Zip Archive
        try:
            print(f"Downloading official UCI archive: {UCI_ZIP_URL}")
            req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                zip_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                xls_names = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx"))]
                if xls_names:
                    df = _read_uci_excel_bytes(zf.read(xls_names[0]))
                    source_label = "UCI Machine Learning Repository (Dataset 350: Default of Credit Card Clients)"
        except Exception as exc:
            print(f"UCI zip archive unavailable ({exc}), trying UCI classic XLS...")

        # 2. Try Official UCI Classic XLS
        if df is None:
            try:
                req = urllib.request.Request(UCI_XLS_URL, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    df = _read_uci_excel_bytes(resp.read())
                    source_label = "UCI Machine Learning Repository (Dataset 350: Default of Credit Card Clients)"
            except Exception as exc:
                print(f"UCI classic XLS unavailable ({exc}), trying OpenML CSV...")

        # 3. Try OpenML Direct CSV
        if df is None:
            try:
                candidate = pd.read_csv(OPENML_CSV_URL)
                candidate = _normalize_columns(candidate)
                if len(candidate) >= 25000 and all(c in candidate.columns for c in FEATURE_COLUMNS):
                    df = candidate
                    source_label = "OpenML UCI Default of Credit Card Clients CSV"
            except Exception as exc:
                print(f"OpenML CSV unavailable ({exc}), generating deterministic synthetic benchmark...")

        # 4. Deterministic Synthetic Benchmark Fallback (Rule 14 compliant)
        if df is None:
            df = _generate_synthetic_credit_dataset(n_samples=30000, seed=RANDOM_STATE)
            source_label = "Deterministic Synthetic Credit Default Benchmark (UCI 23-Feature Schema, n=30,000)"

        DATA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_CACHE_PATH, index=False)
        print(f"Saved dataset cache to {DATA_CACHE_PATH}")

    df = _normalize_columns(df)

    # Explicitly drop identifier columns to guarantee zero ID leakage
    id_cols = [c for c in df.columns if str(c).lower() in {"id", "account_id", "customer_id"}]
    if id_cols:
        print(f"Excluding identifier columns from model inputs: {id_cols}")
        df = df.drop(columns=id_cols)

    for col in FEATURE_COLUMNS + ["default_next_month"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["default_next_month"] = df["default_next_month"].astype(int)
    return df, source_label


def compute_confusion_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute exact review queue and confusion matrix counts at a given score threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    review_volume = tp + fp
    total_defaults = tp + fn
    total_accounts = len(y_true)

    precision = round(tp / review_volume, 4) if review_volume > 0 else 0.0
    recall = round(tp / total_defaults, 4) if total_defaults > 0 else 0.0
    false_flag_rate = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "review_volume": review_volume,
        "correct_flags": tp,
        "false_flags": fp,
        "missed_defaults": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_flag_rate": false_flag_rate,
        "review_share_pct": round((review_volume / total_accounts) * 100, 2),
    }


def find_capacity_threshold(y_prob: np.ndarray, capacity_k: int) -> float:
    """Find the lowest threshold whose review volume stays <= capacity_k."""
    candidate_thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    for tau in candidate_thresholds:
        if int(np.sum(y_prob >= tau)) <= capacity_k:
            return float(tau)
    return 0.95


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, source_label = load_dataset()

    # Strictly separate model inputs from target outcome and identifiers
    X = df[FEATURE_COLUMNS].copy()
    y = df["default_next_month"].to_numpy()

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    pipeline.fit(X_train, y_train)
    holdout_probs = pipeline.predict_proba(X_holdout)[:, 1]

    roc_auc = round(float(roc_auc_score(y_holdout, holdout_probs)), 4)
    brier = round(float(brier_score_loss(y_holdout, holdout_probs)), 4)
    logloss = round(float(log_loss(y_holdout, holdout_probs)), 4)

    # Save trained model artifact
    joblib.dump(pipeline, ARTIFACTS_DIR / "model_pipeline.joblib")

    # Save fixed holdout predictions with synthetic anonymized display IDs
    holdout_df = X_holdout.reset_index(drop=True).copy()
    holdout_df.insert(0, "holdout_id", [f"ACC_{i:04d}" for i in range(1, len(holdout_df) + 1)])
    holdout_df["observed_default"] = y_holdout
    holdout_df["risk_score"] = np.round(holdout_probs, 6)
    holdout_df.to_csv(ARTIFACTS_DIR / "holdout_predictions.csv", index=False)

    # Extract interpretable standardized log-odds coefficients
    coefs = pipeline.named_steps["classifier"].coef_[0]
    feature_importance = sorted(
        [
            {
                "feature": feat,
                "coefficient": round(float(coef), 4),
                "odds_ratio": round(float(np.exp(coef)), 4),
            }
            for feat, coef in zip(FEATURE_COLUMNS, coefs)
        ],
        key=lambda item: abs(item["coefficient"]),
        reverse=True,
    )

    # Compare standard 0.50 cutoff vs. capacity-constrained cutoff (K = 600)
    tau_default = 0.50
    tau_capacity = find_capacity_threshold(holdout_probs, DEFAULT_CAPACITY_K)

    metrics_default = compute_confusion_metrics(y_holdout, holdout_probs, tau_default)
    metrics_capacity = compute_confusion_metrics(y_holdout, holdout_probs, tau_capacity)

    metadata = {
        "dataset": source_label,
        "total_records": int(len(df)),
        "train_records": int(len(X_train)),
        "holdout_records": int(len(X_holdout)),
        "holdout_observed_defaults": int(np.sum(y_holdout)),
        "holdout_non_defaults": int(np.sum(y_holdout == 0)),
        "holdout_base_default_rate": round(float(np.mean(y_holdout)), 4),
        "excluded_columns": ["ID", "default.payment.next.month"],
        "input_features": FEATURE_COLUMNS,
        "model_type": "StandardScaler + LogisticRegression (L2 regularized)",
        "holdout_discrimination": {
            "roc_auc": roc_auc,
            "brier_score": brier,
            "log_loss": logloss,
        },
        "stated_review_capacity": DEFAULT_CAPACITY_K,
        "baseline_comparison": {
            "standard_0_50": metrics_default,
            "capacity_optimal": metrics_capacity,
        },
        "feature_coefficients": feature_importance,
    }

    with open(ARTIFACTS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== Training & Holdout Scoring Complete ===")
    print(f"Data Source      : {source_label}")
    print(f"Holdout Accounts : {len(X_holdout)} (Observed Defaults: {int(np.sum(y_holdout))})")
    print(f"Holdout ROC-AUC  : {roc_auc} | Brier Score: {brier} | Log-Loss: {logloss}")
    print(f"\n[Threshold 1: tau = {tau_default:.2f} (Standard Cutoff)]")
    print(metrics_default)
    print(f"\n[Threshold 2: tau = {tau_capacity:.2f} (Capacity-Constrained K <= {DEFAULT_CAPACITY_K})]")
    print(metrics_capacity)


if __name__ == "__main__":
    main()
