# Credit Risk Threshold Lab

An interactive model-validation and decision-threshold laboratory for evaluating credit card default classifiers under manual review capacity constraints.

- **Live Workbench:** `https://credit-risk-threshold-lab.vercel.app`
- **Backend Health Check:** `https://credit-risk-threshold-lab.onrender.com/health`

## Overview
Standard binary classifiers default to a fixed `0.50` probability cutoff without accounting for manual review bandwidth or operational trade-offs. **Credit Risk Threshold Lab** pairs a leakage-free Logistic Regression pipeline with a deterministic FastAPI evaluation engine and an interactive React + Vite analyst workbench to identify the optimal threshold $\tau^*$ that maximizes default recall while keeping total flagged volume ($TP + FP$) within a review capacity limit $K$.

## System Architecture

```mermaid
flowchart LR
    A["UCI Credit Default Dataset - 30,000 Records"] --> B["Stratified Train and Holdout Split - N = 6,000 Holdout"]
    B --> C["Logistic Regression Pipeline - backend/artifacts/"]
    C --> D["FastAPI Evaluation Engine - backend/app/metrics.py and main.py"]
    D --> E["React and Vite Workbench - 4 Interactive Views"]
    D --> F["Automated pytest Suite - tests/test_metrics.py"]
```

## Holdout Validation Summary ($N = 6,000$ Stratified Accounts)

| Configuration | Flagged Reviews ($TP + FP$) | Caught Defaults ($TP$) | False Flags ($FP$) | Missed Defaults ($FN$) | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Cutoff ($\tau = 0.50$)** | `463` | `318` | `145` | `1,009` | `23.96%` | `68.68%` |
| **Capacity-Optimal ($\tau^* = 0.46$, $K = 600$)** | `584` | `391` | `193` | `936` | `29.46%` | `66.95%` |

- **Discrimination & Calibration:** `ROC-AUC = 0.7076` | `Brier Score = 0.1467` | `Log-Loss = 0.4711`
- **Operational Gain:** Switching from $\tau = 0.50$ to $\tau^* = 0.46$ under a $K = 600$ review cap catches **+73 additional defaults** while staying within capacity.

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `backend/data/train_and_score.py` | Leakage-free data preparation (dropping `ID` and target label), stratified training, and holdout scoring |
| `backend/artifacts/` | Persisted `model_pipeline.joblib`, `holdout_predictions.csv`, and `model_metadata.json` |
| `backend/app/metrics.py` | Deterministic confusion-matrix calculations, capacity-constrained threshold solver, and A/B comparison logic |
| `backend/app/main.py` | FastAPI service exposing health, evaluation, comparison, curve sweep, and audit endpoints |
| `frontend/` | React + Vite dashboard across four views (`Threshold Lab`, `A/B Threshold Duel`, `Holdout Account Audit`, `Model Spec & Coefficients`) |
| `tests/test_metrics.py` | Automated `pytest` checks verifying count conservation ($TP + FP + TN + FN = N$) and capacity bounds |

## API Endpoints & Dashboard Views

### FastAPI Service (`backend/app/main.py`)
| Endpoint / Capability | Method | Role |
| :--- | :---: | :--- |
| `/health` | `GET` | Verifies service availability, loaded model artifacts, and holdout record count |
| Threshold Evaluation | `POST` / `GET` | Computes confusion matrix ($TP, FP, TN, FN$), recall, precision, and review load at any cutoff $\tau$ |
| Capacity Solver | `GET` / `POST` | Finds the optimal threshold $\tau^*$ maximizing default recall subject to $TP + FP \le K$ |
| A/B Cutoff Duel | `GET` / `POST` | Compares two thresholds ($\tau_A$ vs. $\tau_B$) side by side across operational metrics |
| Sweep & Account Audit | `GET` | Returns threshold sweep curves and filterable holdout account predictions |

### React + Vite Analyst Workbench (`frontend/`)
Connected to the backend via `VITE_API_BASE_URL`, organized into four interactive views:
1. **Threshold Lab:** Live sliders for decision threshold $\tau$ and review capacity $K$ with real-time confusion matrix updates.
2. **A/B Threshold Duel:** Side-by-side comparison of standard ($\tau = 0.50$) vs. capacity-optimal ($\tau^* = 0.46$) policies.
3. **Holdout Account Audit:** Account-level inspection and filtering across the $N = 6,000$ holdout predictions.
4. **Model Spec & Coefficients:** Feature weight inspection, calibration metrics, and pipeline metadata.

## Engineering Trade-Offs & Limitations

- **Capacity vs. Precision Trade-Off:** Lowering the decision cutoff from $\tau = 0.50$ to $\tau^* = 0.46$ under a review cap of $K = 600$ increases recall from `23.96%` to `29.46%` (catching `+73` additional defaults) while shifting precision from `68.68%` to `66.95%` and increasing false flags from `145` to `193`.
- **Interpretable Baseline vs. Complex Models:** Logistic Regression provides clear feature weights, fast inference, and calibrated probabilities for threshold analysis, though non-linear ensemble models may capture higher-order feature interactions at added complexity cost.
- **Data & Hosting Constraints:** Evaluations reflect the historical *UCI Default of Credit Card Clients* holdout split ($N = 6,000$), and free-tier cloud hosting can introduce cold-start latency after idle periods.

## Local Setup & Verification

1. **Create a virtual environment and install backend dependencies:**
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate
   pip install -r backend/requirements.txt
2. **Run automated tests:**
   ```bash
   pytest -v
3. **Start the FastAPI backend:**
   ```bash
   uvicorn backend.app.main:app --reload --port 8000
4. **Start the React + Vite frontend:**
    ```bash
    cd frontend
    npm install
    npm run dev
5. **Open http://localhost:5173 in your browser.**

## Attribution

- **Dataset:** Public *UCI Default of Credit Card Clients* dataset (30,000 benchmark records; identifiers excluded prior to modeling).
- **Open-Source Stack:** `scikit-learn`, `pandas`, `numpy`, `joblib`, `FastAPI`, `uvicorn`, `pydantic`, `pytest`, `React`, `Vite`.
