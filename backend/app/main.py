"""
FastAPI backend for Credit Risk Threshold Lab.
Serves holdout threshold evaluation, capacity-constrained threshold optimization,
side-by-side threshold comparison, and model summary metadata.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.app.metrics import (
    compare_thresholds,
    evaluate_threshold,
    find_optimal_threshold_for_capacity,
    get_sample_accounts,
    get_threshold_curve,
    load_model_metadata,
)

app = FastAPI(
    title="Credit Risk Threshold Lab API",
    description="Holdout threshold validation and manual review capacity optimization service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/model-summary")
def model_summary() -> dict:
    try:
        return load_model_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/evaluate")
def api_evaluate(
    threshold: float = Query(0.46, ge=0.0, le=1.0, description="Decision threshold tau in [0, 1]"),
    capacity_k: int = Query(600, ge=0, le=6000, description="Maximum manual review queue capacity K"),
) -> dict:
    try:
        return evaluate_threshold(threshold=threshold, capacity_k=capacity_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/optimal-threshold")
def api_optimal_threshold(
    capacity_k: int = Query(600, ge=0, le=6000, description="Maximum manual review queue capacity K"),
) -> dict:
    try:
        return find_optimal_threshold_for_capacity(capacity_k=capacity_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/compare")
def api_compare(
    threshold_a: float = Query(0.50, ge=0.0, le=1.0, description="Baseline threshold A"),
    threshold_b: float = Query(0.46, ge=0.0, le=1.0, description="Alternative threshold B"),
    capacity_k: int = Query(600, ge=0, le=6000, description="Maximum manual review queue capacity K"),
) -> dict:
    try:
        return compare_thresholds(
            threshold_a=threshold_a,
            threshold_b=threshold_b,
            capacity_k=capacity_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/curve")
def api_curve(
    capacity_k: int = Query(600, ge=0, le=6000, description="Maximum manual review queue capacity K"),
) -> dict:
    return {
        "capacity_k": capacity_k,
        "points": get_threshold_curve(capacity_k=capacity_k),
    }


@app.get("/api/accounts")
def api_accounts(
    threshold: float = Query(0.46, ge=0.0, le=1.0, description="Decision threshold tau in [0, 1]"),
    limit: int = Query(12, ge=1, le=50, description="Number of boundary accounts to inspect"),
) -> dict:
    return {
        "threshold": threshold,
        "accounts": get_sample_accounts(threshold=threshold, limit=limit),
    }
