# RiskShield — Real-Time Payment Fraud Scoring & Online Feature Store

> **Month 2 · Capstone 2 of 3** | Scale & MLOps Engineering

RiskShield eliminates training-serving skew in financial payment fraud detection by guaranteeing mathematically identical sliding-window velocity features across offline Parquet batch dumps and online Redis Sorted Sets (`ZSET`), paired with a calibrated XGBoost + LightGBM ensemble, synchronous SHAP TreeExplainer reason codes, and automated PSI drift telemetry.

## Architecture

```mermaid
flowchart LR
    A[Payment Event] --> B[Redis ZSET Velocity Engine]
    B --> C[XGBoost + LightGBM + Isotonic Calibrator]
    C --> D[SHAP TreeExplainer Top-3 Drivers]
    D --> E[ALLOW / STEP_UP_OTP / BLOCK + Audit DB]
    E --> F[PSI Drift Monitor + Analyst Triage UI]
```

## Key Engineering Highlights

- **Zero Point-in-Time Target Leakage**: Strictly enforces `t_prev < t_curr` window boundaries across both `compute_offline_point_in_time_features` and `OnlineRedisFeatureStore`, verified to `1e-9` tolerance via `tests/test_zero_leakage.py`.
- **Calibrated Cost-Sensitive Ensemble**: Handles extreme class imbalance (~2.4% fraud) via `scale_pos_weight`, Isotonic probability calibration, and Precision@Recall threshold optimization.
- **Sub-45ms p95 Inference + SHAP**: Pre-warmed `shap.TreeExplainer` produces top 3 human-readable risk drivers synchronously under 45 ms p95.
- **PSI Drift & Feedback Loop**: Computes Population Stability Index (`WARN >= 0.10`, `DRIFT_ALERT >= 0.25`) across live features & score distributions and supports analyst override labeling.

## Quickstart

```bash
cd backend
pip install -r requirements.txt
python -m app.ml.train
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8002
```

```bash
cd frontend
npm install
npm run dev
```

Or run the full stack with Redis via Docker:
```bash
docker compose up --build
```
