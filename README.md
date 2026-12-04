# Credit Risk Threshold Lab

An interactive model-validation and decision-threshold laboratory for evaluating credit card default classifiers under manual review capacity constraints.

## Repository Structure
- `backend/app/` — FastAPI service & threshold evaluation engine
- `backend/artifacts/` — Trained model & holdout prediction scores
- `backend/data/` — Public dataset & preprocessing scripts
- `backend/requirements.txt` — Pinned Python dependencies
- `frontend/` — Analyst threshold & capacity comparison dashboard
- `tests/` — Automated unit & API verification tests

## Local Setup & Verification
1. Create and activate a virtual environment:
   `python -m venv .venv`
2. Install dependencies:
   `pip install -r backend/requirements.txt`
3. Run automated verification tests:
   `pytest`

## Data, Libraries & Attribution
- **Dataset:** Public *UCI Default of Credit Card Clients* dataset (public benchmark records only; no private personal data)[cite: 6].
- **Open-Source Libraries:** `scikit-learn`, `pandas`, `numpy`, `FastAPI`, `uvicorn`, `pytest`[cite: 5].

## AI Usage Disclosure
- **Models Used:** Gemini (Google)[cite: 16]
- **Usage Scope:** Assisted with repository scaffolding, architectural planning, and documentation review[cite: 16]. All modeling logic, threshold evaluation math, verification tests, and engineering trade-off analyses were implemented and validated by the project author[cite: 16].
