# RiskShield — Real-Time Payment Fraud Scoring & Online Feature Store Engine

> **Month 2 · Capstone 2 of 3** | Scheduled Start: **2027-01-16** (See [COMMIT_ROADMAP.md](../COMMIT_ROADMAP.md))

## Planned Scope
- **Zero-Skew Sliding-Window Feature Engine**: Identical point-in-time historical Parquet extraction & Redis Sorted-Set (`ZSET`) online velocity counters.
- **Cost-Sensitive Calibrated Ensemble**: XGBoost + LightGBM with Isotonic Calibration and Precision@Recall threshold optimization.
- **Real-Time SHAP Reason Codes**: Synchronous `TreeExplainer` top-3 risk drivers under 45 ms p95 latency.
- **PSI Drift & Analyst Triage UI**: Live feature distribution monitoring and analyst override feedback loops.
