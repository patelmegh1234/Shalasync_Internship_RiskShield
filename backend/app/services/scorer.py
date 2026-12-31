"""Real-Time Ensemble Scorer + Synchronous SHAP TreeExplainer Reason Codes."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import shap
import xgboost as xgb
from prometheus_client import Counter, Histogram

from app.core.config import get_settings
from app.features.engine import (
    FEATURE_NAMES,
    HUMAN_DRIVER_LABELS,
    OnlineRedisFeatureStore,
    PaymentEvent,
)

SCORE_LATENCY_SEC = Histogram(
    "riskshield_score_latency_seconds",
    "End-to-end Redis ZSET lookup + ensemble scoring + SHAP latency",
    buckets=(0.005, 0.01, 0.02, 0.03, 0.045, 0.075, 0.15, 0.5),
)
DECISION_COUNTER = Counter(
    "riskshield_decisions_total",
    "Total fraud scoring decisions issued",
    ["decision"],
)


class FraudScoringService:
    """Loads calibrated XGBoost + LightGBM + pre-warmed SHAP TreeExplainer."""

    def __init__(self, artifacts_dir: Path | None = None, redis_url: str | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.feature_store = OnlineRedisFeatureStore(redis_url or settings.redis_url)

        self.xgb_model: xgb.XGBClassifier | None = None
        self.lgb_booster: lgb.Booster | None = None
        self.cal_x: np.ndarray | None = None
        self.cal_y: np.ndarray | None = None
        self.xgb_explainer: shap.TreeExplainer | None = None
        self.meta: dict[str, Any] = {}
        self.baseline_stats: dict[str, Any] = {}

        self.step_up_threshold: float = 0.25
        self.block_threshold: float = 0.65

        self.load()

    def load(self) -> None:
        xgb_path = self.artifacts_dir / "xgb_model.json"
        lgb_path = self.artifacts_dir / "lgb_model.txt"
        cal_path = self.artifacts_dir / "calibrator.json"
        meta_path = self.artifacts_dir / "model_meta.json"
        base_path = self.artifacts_dir / "baseline_stats.json"

        if not (xgb_path.exists() and lgb_path.exists() and cal_path.exists()):
            return

        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(str(xgb_path))
        self.lgb_booster = lgb.Booster(model_file=str(lgb_path))
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        self.cal_x = np.asarray(cal_data["x_thresholds"], dtype=np.float64)
        self.cal_y = np.asarray(cal_data["y_thresholds"], dtype=np.float64)

        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            th = self.meta.get("thresholds", {})
            self.step_up_threshold = float(th.get("step_up_otp", 0.25))
            self.block_threshold = float(th.get("block", 0.65))

        if base_path.exists():
            self.baseline_stats = json.loads(base_path.read_text(encoding="utf-8"))

        # Pre-warm SHAP TreeExplainer for sub-45ms synchronous reason codes
        self.xgb_explainer = shap.TreeExplainer(self.xgb_model)

    @property
    def is_ready(self) -> bool:
        return self.xgb_model is not None and self.lgb_booster is not None

    def score_event(self, event: PaymentEvent, record_event: bool = True) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("Model artifacts missing. Run python -m app.ml.train first.")

        t0 = time.perf_counter()
        feat_vec = self.feature_store.compute_and_record(event, record_event=record_event)
        X = feat_vec.reshape(1, -1).astype(np.float32)

        assert self.xgb_model is not None and self.lgb_booster is not None
        p_xgb = float(self.xgb_model.predict_proba(X)[0, 1])
        p_lgb = float(self.lgb_booster.predict(X)[0])
        raw_prob = 0.5 * p_xgb + 0.5 * p_lgb
        assert self.cal_x is not None and self.cal_y is not None
        cal_prob = float(np.clip(np.interp(raw_prob, self.cal_x, self.cal_y), 0.0, 1.0))

        if cal_prob >= self.block_threshold:
            decision = "BLOCK"
        elif cal_prob >= self.step_up_threshold:
            decision = "STEP_UP_OTP"
        else:
            decision = "ALLOW"

        # Fast synchronous SHAP attribution
        assert self.xgb_explainer is not None
        shap_vals = np.asarray(self.xgb_explainer.shap_values(X)).reshape(-1)
        ranked_idx = np.argsort(np.abs(shap_vals))[::-1]

        contributions = []
        for idx in ranked_idx:
            fname = FEATURE_NAMES[int(idx)]
            val = float(feat_vec[int(idx)])
            sv = float(shap_vals[int(idx)])
            contributions.append(
                {
                    "feature": fname,
                    "label": HUMAN_DRIVER_LABELS.get(fname, fname),
                    "value": round(val, 4),
                    "shap_contribution": round(sv, 4),
                    "direction": "risk_up" if sv >= 0 else "risk_down",
                }
            )

        top_3_drivers = [
            (
                f"{c['label']} ({c['value']:g}) "
                f"{'increased' if c['shap_contribution'] >= 0 else 'reduced'} "
                f"risk ({c['shap_contribution']:+.2f})"
            )
            for c in contributions[:3]
        ]

        elapsed_sec = time.perf_counter() - t0
        SCORE_LATENCY_SEC.observe(elapsed_sec)
        DECISION_COUNTER.labels(decision=decision).inc()

        return {
            "tx_id": event.tx_id,
            "account_id": event.account_id,
            "timestamp_epoch": event.timestamp_epoch,
            "amount_usd": event.amount_usd,
            "country": event.country,
            "home_country": event.home_country,
            "device_id": event.device_id,
            "raw_ensemble_score": round(raw_prob, 4),
            "calibrated_probability": round(cal_prob, 4),
            "decision": decision,
            "latency_ms": round(elapsed_sec * 1000.0, 2),
            "top_3_reason_codes": top_3_drivers,
            "shap_waterfall": contributions[:8],
            "features": {name: round(float(feat_vec[i]), 4) for i, name in enumerate(FEATURE_NAMES)},
        }


_scorer_singleton: FraudScoringService | None = None


def get_scoring_service() -> FraudScoringService:
    global _scorer_singleton
    if _scorer_singleton is None:
        _scorer_singleton = FraudScoringService()
    return _scorer_singleton
