"""
Automated verification suite for Credit Risk Threshold Lab.
Validates leakage controls, confusion-matrix conservation laws, capacity constraints,
and all FastAPI endpoints on the fixed holdout dataset.
"""

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.metrics import (
    compare_thresholds,
    evaluate_threshold,
    find_optimal_threshold_for_capacity,
    load_model_metadata,
)

client = TestClient(app)


def test_leakage_exclusion_in_metadata() -> None:
    """Ensure account identifiers and target outcome are excluded from model inputs."""
    metadata = load_model_metadata()
    features_lower = {f.lower() for f in metadata["input_features"]}
    assert "id" not in features_lower
    assert "default_next_month" not in features_lower
    assert "default.payment.next.month" not in features_lower
    assert len(metadata["input_features"]) == 23


def test_confusion_matrix_conservation_across_thresholds() -> None:
    """Verify TP + FN == total defaults and FP + TN == total non-defaults at every cutoff."""
    for tau in [0.0, 0.15, 0.30, 0.46, 0.50, 0.75, 1.0]:
        res = evaluate_threshold(threshold=tau, capacity_k=600)
        assert res["review_volume"] == res["correct_flags"] + res["false_flags"]
        assert res["correct_flags"] + res["missed_defaults"] == res["total_observed_defaults"]
        assert res["false_flags"] + res["true_negatives"] == res["total_non_defaults"]
        assert (
            res["correct_flags"]
            + res["false_flags"]
            + res["missed_defaults"]
            + res["true_negatives"]
        ) == res["total_accounts"]


def test_extreme_threshold_boundaries() -> None:
    """Verify boundary behavior at tau=0.0 (flag all) and tau=1.0 (flag none)."""
    flag_all = evaluate_threshold(threshold=0.0)
    assert flag_all["review_volume"] == flag_all["total_accounts"]
    assert flag_all["missed_defaults"] == 0

    flag_none = evaluate_threshold(threshold=1.0)
    assert flag_none["review_volume"] == 0
    assert flag_none["correct_flags"] == 0
    assert flag_none["false_flags"] == 0
    assert flag_none["missed_defaults"] == flag_none["total_observed_defaults"]


def test_capacity_constraint_solver_and_overflow_detection() -> None:
    """Verify optimal threshold selection under K=600 and overflow flag when breached."""
    optimal = find_optimal_threshold_for_capacity(capacity_k=600)
    assert optimal["recommended_threshold"] == 0.46
    assert optimal["metrics"]["review_volume"] == 584
    assert optimal["metrics"]["capacity_analysis"]["within_capacity"] is True
    assert optimal["metrics"]["capacity_analysis"]["overflow_count"] == 0

    breached = evaluate_threshold(threshold=0.25, capacity_k=600)
    assert breached["review_volume"] > 600
    assert breached["capacity_analysis"]["within_capacity"] is False
    assert breached["capacity_analysis"]["overflow_count"] == breached["review_volume"] - 600


def test_threshold_comparison_logic() -> None:
    """Verify side-by-side comparison recommends tau=0.46 over tau=0.50 under K=600."""
    comp = compare_thresholds(threshold_a=0.50, threshold_b=0.46, capacity_k=600)
    assert comp["recommendation"]["preferred"] == "threshold_b"
    assert comp["recommendation"]["recommended_threshold"] == 0.46
    assert comp["deltas_b_minus_a"]["correct_flags_diff"] == 73


def test_fastapi_endpoints() -> None:
    """Verify all public backend API routes return HTTP 200 and valid schemas."""
    assert client.get("/health").status_code == 200

    summary_resp = client.get("/api/model-summary")
    assert summary_resp.status_code == 200
    assert summary_resp.json()["holdout_records"] == 6000

    eval_resp = client.get("/api/evaluate?threshold=0.46&capacity_k=600")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["correct_flags"] == 391

    opt_resp = client.get("/api/optimal-threshold?capacity_k=600")
    assert opt_resp.status_code == 200
    assert opt_resp.json()["recommended_threshold"] == 0.46

    comp_resp = client.get("/api/compare?threshold_a=0.50&threshold_b=0.46&capacity_k=600")
    assert comp_resp.status_code == 200

    curve_resp = client.get("/api/curve?capacity_k=600")
    assert curve_resp.status_code == 200
    assert len(curve_resp.json()["points"]) == 19

    accounts_resp = client.get("/api/accounts?threshold=0.46&limit=10")
    assert accounts_resp.status_code == 200
    assert len(accounts_resp.json()["accounts"]) == 10
