"""
Deterministic holdout threshold evaluation and capacity-constrained optimization engine.
Computes exact review volume, caught defaults, false flags, and missed defaults from
fixed holdout predictions without modifying model weights.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "artifacts"
HOLDOUT_CSV_PATH = ARTIFACTS_DIR / "holdout_predictions.csv"
METADATA_JSON_PATH = ARTIFACTS_DIR / "model_metadata.json"


@lru_cache(maxsize=1)
def load_holdout_dataframe() -> pd.DataFrame:
    """Load and cache the scored holdout dataset."""
    if not HOLDOUT_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Holdout predictions not found at {HOLDOUT_CSV_PATH}. Run backend/data/train_and_score.py first."
        )
    return pd.read_csv(HOLDOUT_CSV_PATH)


@lru_cache(maxsize=1)
def load_model_metadata() -> dict[str, Any]:
    """Load and cache training metadata and feature coefficients."""
    if not METADATA_JSON_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {METADATA_JSON_PATH}. Run backend/data/train_and_score.py first."
        )
    with open(METADATA_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_threshold(threshold: float, capacity_k: int | None = None) -> dict[str, Any]:
    """
    Evaluate confusion-matrix counts and queue utilization on the fixed holdout set
    for a score cutoff tau in [0.0, 1.0].
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0")

    df = load_holdout_dataframe()
    y_true = df["observed_default"].to_numpy(dtype=int)
    y_prob = df["risk_score"].to_numpy(dtype=float)

    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    review_volume = tp + fp
    total_defaults = tp + fn
    total_non_defaults = fp + tn
    total_accounts = len(y_true)

    precision = round(tp / review_volume, 4) if review_volume > 0 else 0.0
    recall = round(tp / total_defaults, 4) if total_defaults > 0 else 0.0
    false_flag_rate = round(fp / total_non_defaults, 4) if total_non_defaults > 0 else 0.0
    review_share_pct = round((review_volume / total_accounts) * 100.0, 2)

    result: dict[str, Any] = {
        "threshold": round(float(threshold), 4),
        "review_volume": review_volume,
        "correct_flags": tp,
        "false_flags": fp,
        "missed_defaults": fn,
        "true_negatives": tn,
        "total_accounts": total_accounts,
        "total_observed_defaults": total_defaults,
        "total_non_defaults": total_non_defaults,
        "precision": precision,
        "recall": recall,
        "false_flag_rate": false_flag_rate,
        "review_share_pct": review_share_pct,
    }

    if capacity_k is not None:
        if capacity_k < 0:
            raise ValueError("capacity_k must be non-negative")
        within_capacity = review_volume <= capacity_k
        overflow_count = max(0, review_volume - capacity_k)
        remaining_capacity = max(0, capacity_k - review_volume)
        utilization_pct = round((review_volume / capacity_k) * 100.0, 2) if capacity_k > 0 else 0.0

        result["capacity_analysis"] = {
            "capacity_k": int(capacity_k),
            "within_capacity": within_capacity,
            "overflow_count": overflow_count,
            "remaining_capacity": remaining_capacity,
            "utilization_pct": utilization_pct,
        }

    return result


def find_optimal_threshold_for_capacity(capacity_k: int) -> dict[str, Any]:
    """
    Find the lowest threshold tau in [0.01, 0.99] (maximizing default recall)
    whose manual review volume does not exceed capacity_k.
    """
    if capacity_k < 0:
        raise ValueError("capacity_k must be non-negative")

    df = load_holdout_dataframe()
    y_prob = df["risk_score"].to_numpy(dtype=float)

    candidate_thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    selected_tau = 0.99
    for tau in candidate_thresholds:
        if int(np.sum(y_prob >= tau)) <= capacity_k:
            selected_tau = float(tau)
            break

    metrics = evaluate_threshold(selected_tau, capacity_k=capacity_k)
    return {
        "capacity_k": int(capacity_k),
        "recommended_threshold": round(selected_tau, 2),
        "metrics": metrics,
    }


def compare_thresholds(
    threshold_a: float,
    threshold_b: float,
    capacity_k: int = 600,
) -> dict[str, Any]:
    """
    Compare two score thresholds side-by-side on the exact same holdout set
    and justify the preferred choice under stated manual review capacity K.
    """
    eval_a = evaluate_threshold(threshold_a, capacity_k=capacity_k)
    eval_b = evaluate_threshold(threshold_b, capacity_k=capacity_k)

    deltas = {
        "review_volume_diff": eval_b["review_volume"] - eval_a["review_volume"],
        "correct_flags_diff": eval_b["correct_flags"] - eval_a["correct_flags"],
        "false_flags_diff": eval_b["false_flags"] - eval_a["false_flags"],
        "missed_defaults_diff": eval_b["missed_defaults"] - eval_a["missed_defaults"],
        "recall_diff_pct": round((eval_b["recall"] - eval_a["recall"]) * 100.0, 2),
        "precision_diff_pct": round((eval_b["precision"] - eval_a["precision"]) * 100.0, 2),
    }

    a_valid = eval_a["capacity_analysis"]["within_capacity"]
    b_valid = eval_b["capacity_analysis"]["within_capacity"]

    if a_valid and b_valid:
        if eval_b["correct_flags"] > eval_a["correct_flags"]:
            recommended = "threshold_b"
            chosen_tau = eval_b["threshold"]
            justification = (
                f"Both thresholds fit within the {capacity_k}-account review limit, but "
                f"tau={eval_b['threshold']:.2f} catches {eval_b['correct_flags']} defaults "
                f"({eval_b['recall']*100:.2f}% recall) versus {eval_a['correct_flags']} defaults "
                f"at tau={eval_a['threshold']:.2f}, utilizing {eval_b['review_volume']}/{capacity_k} slots."
            )
        elif eval_a["correct_flags"] > eval_b["correct_flags"]:
            recommended = "threshold_a"
            chosen_tau = eval_a["threshold"]
            justification = (
                f"Both thresholds fit within the {capacity_k}-account review limit, and "
                f"tau={eval_a['threshold']:.2f} catches {eval_a['correct_flags']} defaults "
                f"({eval_a['recall']*100:.2f}% recall) versus {eval_b['correct_flags']} defaults "
                f"at tau={eval_b['threshold']:.2f}."
            )
        else:
            recommended = "threshold_a"
            chosen_tau = eval_a["threshold"]
            justification = (
                f"Both thresholds catch {eval_a['correct_flags']} defaults within capacity K={capacity_k}."
            )
    elif b_valid and not a_valid:
        recommended = "threshold_b"
        chosen_tau = eval_b["threshold"]
        justification = (
            f"tau={eval_a['threshold']:.2f} requires {eval_a['review_volume']} reviews, breaching "
            f"the K={capacity_k} queue cap by {eval_a['capacity_analysis']['overflow_count']} accounts. "
            f"tau={eval_b['threshold']:.2f} stays within capacity ({eval_b['review_volume']}/{capacity_k}) "
            f"while catching {eval_b['correct_flags']} observed defaults."
        )
    elif a_valid and not b_valid:
        recommended = "threshold_a"
        chosen_tau = eval_a["threshold"]
        justification = (
            f"tau={eval_b['threshold']:.2f} requires {eval_b['review_volume']} reviews, breaching "
            f"the K={capacity_k} queue cap by {eval_b['capacity_analysis']['overflow_count']} accounts. "
            f"tau={eval_a['threshold']:.2f} respects capacity ({eval_a['review_volume']}/{capacity_k}) "
            f"while catching {eval_a['correct_flags']} observed defaults."
        )
    else:
        optimal = find_optimal_threshold_for_capacity(capacity_k)
        recommended = "neither_within_capacity"
        chosen_tau = optimal["recommended_threshold"]
        justification = (
            f"Both tau={eval_a['threshold']:.2f} ({eval_a['review_volume']} reviews) and "
            f"tau={eval_b['threshold']:.2f} ({eval_b['review_volume']} reviews) exceed the K={capacity_k} cap. "
            f"Raise the threshold to at least tau={chosen_tau:.2f} ({optimal['metrics']['review_volume']} reviews)."
        )

    return {
        "capacity_k": int(capacity_k),
        "threshold_a": eval_a,
        "threshold_b": eval_b,
        "deltas_b_minus_a": deltas,
        "recommendation": {
            "preferred": recommended,
            "recommended_threshold": chosen_tau,
            "justification": justification,
        },
    }


def get_threshold_curve(capacity_k: int = 600) -> list[dict[str, Any]]:
    """Generate threshold sweep metrics from 0.05 to 0.95 in increments of 0.05."""
    thresholds = np.round(np.arange(0.05, 1.00, 0.05), 2)
    return [evaluate_threshold(float(tau), capacity_k=capacity_k) for tau in thresholds]


def get_sample_accounts(threshold: float, limit: int = 12) -> list[dict[str, Any]]:
    """
    Return a deterministic sample of holdout accounts near the decision boundary
    and high-risk tail so analysts can inspect concrete classification outcomes.
    """
    df = load_holdout_dataframe().copy()
    df["distance_to_cutoff"] = (df["risk_score"] - threshold).abs()
    sample_df = df.sort_values(by=["distance_to_cutoff", "holdout_id"]).head(limit)

    records = []
    for _, row in sample_df.iterrows():
        score = float(row["risk_score"])
        observed = int(row["observed_default"])
        flagged = score >= threshold

        if flagged and observed == 1:
            outcome = "Correct Flag (TP)"
        elif flagged and observed == 0:
            outcome = "False Flag (FP)"
        elif not flagged and observed == 1:
            outcome = "Missed Default (FN)"
        else:
            outcome = "Cleared Non-Default (TN)"

        records.append(
            {
                "holdout_id": str(row["holdout_id"]),
                "risk_score": round(score, 4),
                "observed_default": observed,
                "flagged_for_review": flagged,
                "classification_outcome": outcome,
                "limit_bal": int(row["LIMIT_BAL"]),
                "pay_0": int(row["PAY_0"]),
                "bill_amt1": int(row["BILL_AMT1"]),
                "pay_amt1": int(row["PAY_AMT1"]),
            }
        )

    return records
