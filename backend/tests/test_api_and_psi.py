"""API latency SLO (<45ms p95), SHAP reason codes, PSI drift alerts, and analyst triage tests."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.drift import compute_psi, evaluate_live_drift
from app.services.scorer import get_scoring_service


def test_psi_alert_threshold_triggers_on_shifted_distribution():
    expected = np.array([0.1] * 10)
    # Stable distribution -> PSI near 0
    stable_counts = np.array([100] * 10)
    assert compute_psi(expected, stable_counts) < 0.01

    # Severe drift -> PSI >> 0.25
    drifted_counts = np.array([0, 0, 0, 0, 0, 10, 20, 70, 300, 600])
    psi_val = compute_psi(expected, drifted_counts)
    assert psi_val > 0.25

    svc = get_scoring_service()
    if svc.baseline_stats:
        fake_live = [
            {
                "calibrated_probability": 0.92,
                "features": {
                    "amount_usd": 22000.0,
                    "tx_count_5m": 6.0,
                    "tx_count_1h": 12.0,
                    "distinct_devices_1h": 4.0,
                    "is_cross_border": 1.0,
                },
            }
            for _ in range(40)
        ]
        drift_report = evaluate_live_drift(svc.baseline_stats, fake_live)
        assert drift_report["overall_status"] == "DRIFT_ALERT"
        assert len(drift_report["alerts"]) >= 1


def test_score_shap_triage_and_sub45ms_p95_latency():
    svc = get_scoring_service()
    if not svc.is_ready:
        pytest.skip("Model artifacts not trained yet.")

    client = TestClient(app)
    svc.feature_store.flush_all()

    base_ts = 1799000000.0
    latencies = []
    last_tx_id = None
    for i in range(25):
        resp = client.post(
            "/api/v1/score",
            json={
                "tx_id": f"TX_SLO_{i}",
                "account_id": "ACC_SLO_TEST",
                "timestamp_epoch": base_ts + i * 20.0,
                "amount_usd": 4500.0 if i > 18 else 180.0,
                "device_id": f"DEV_{i % 3}" if i > 18 else "DEV_0",
                "ip_address": "198.51.100.5" if i > 18 else "10.0.0.5",
                "country": "GB" if i > 18 else "IN",
                "home_country": "IN",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] in ("ALLOW", "STEP_UP_OTP", "BLOCK")
        assert len(body["top_3_reason_codes"]) == 3
        assert len(body["shap_waterfall"]) >= 3
        latencies.append(float(body["latency_ms"]))
        last_tx_id = body["tx_id"]

    # Exclude first cold call, check p95 < 45ms SLO
    warm_latencies = sorted(latencies[1:])
    p95_ms = warm_latencies[min(len(warm_latencies) - 1, int(0.95 * len(warm_latencies)))]
    assert p95_ms < 45.0, f"p95 scoring latency {p95_ms:.2f}ms exceeded 45ms SLO"

    # Analyst feedback override loop
    fb = client.post(
        f"/api/v1/triage/{last_tx_id}/feedback",
        json={"label": "CONFIRMED_FRAUD", "notes": "Velocity burst from foreign IP"},
    )
    assert fb.status_code == 200
    assert fb.json()["analyst_label"] == "CONFIRMED_FRAUD"
