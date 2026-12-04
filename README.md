# Credit Risk Threshold Lab

An interactive model-validation and decision-threshold laboratory for evaluating credit card default classifiers under manual review capacity constraints.

## Overview
Standard classifiers default to a fixed `0.50` probability cutoff without accounting for operational review capacity. **Credit Risk Threshold Lab** pairs a leakage-free, calibrated Logistic Regression baseline with a deterministic FastAPI evaluation engine and an interactive analyst workbench to solve for the optimal threshold $\tau^*$ that maximizes default recall while keeping total flagged volume ($TP + FP$) within a stated manual review cap $K$.

### Holdout Validation Summary ($N = 6,000$ Stratified Accounts)
* **Discrimination & Calibration:** `ROC-AUC = 0.7076` | `Brier Score = 0.1467` | `Log-Loss = 0.4711`
* **Standard Cutoff ($\tau = 0.50$):** `463` reviews (`318` caught defaults, `145` false flags, `1,009` missed defaults; `23.96%` recall, `68.68%` precision)
* **Capacity-Optimal Cutoff ($\tau^* = 0.46$ under $K = 600$):** `584` reviews (`391` caught defaults, `193` false flags, `936` missed defaults; `29.46%` recall, `66.95%` precision) — catches **+73 additional defaults** within the 600-account review limit.

## Repository Structure
* `backend/app/` — FastAPI service & threshold evaluation engine
* `backend/artifacts/` — Trained model & holdout prediction scores
* `backend/data/` — Public dataset & preprocessing scripts
* `backend/requirements.txt` — Pinned Python dependencies
* `frontend/` — Analyst threshold & capacity comparison dashboard
* `tests/` — Automated unit & API verification tests

## Local Setup & Verification
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate
2. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
3. Run automated verification tests:
   ```bash
   pytest -v
4. Start the FastAPI backend:
   ```bash
   uvicorn backend.app.main:app --reload --port 8000
5. Start the React + Vite frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   Open http://localhost:5173 in your browser.

## Data, Libraries & Attribution
- **Dataset:** Public *UCI Default of Credit Card Clients* dataset (public benchmark records only; no private personal data)[cite: 6].
- **Open-Source Libraries:** `scikit-learn`, `pandas`, `numpy`, `joblib`, `FastAPI`, `uvicorn`, `pydantic`, `pytest`, `React`, `Vite`.

## AI Usage Disclosure
- **Models Used:** Gemini (Google)
- **Usage Scope:** Assisted with repository scaffolding, architectural planning, and documentation review. All modeling logic, threshold evaluation math, verification tests, and engineering trade-off analyses were implemented and validated by the project author.
