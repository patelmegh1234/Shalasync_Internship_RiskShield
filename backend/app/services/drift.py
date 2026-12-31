"""Population Stability Index (PSI) & Prediction Drift Monitoring Worker."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.config import get_settings
from app.features.engine import FEATURE_NAMES


def compute_psi(expected_props: np.ndarray, actual_counts: np.ndarray) -> float:
    """Compute Population Stability Index: sum((actual - expected) * ln(actual / expected))."""
    total = float(np.sum(actual_counts))
    if total <= 0:
        return 0.0
    actual_props = np.clip(actual_counts / total, 1e-4, 1.0)
    actual_props = actual_props / np.sum(actual_props)
    exp_props = np.clip(expected_props, 1e-4, 1.0)
    exp_props = exp_props / np.sum(exp_props)
    return float(np.sum((actual_props - exp_props) * np.log(actual_props / exp_props)))


def evaluate_live_drift(
    baseline_stats: dict[str, Any],
    live_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare recent scored events against training quantile baselines."""
    settings = get_settings()
    if not baseline_stats or not live_rows:
        return {
            "sample_size": len(live_rows),
            "overall_status": "INSUFFICIENT_DATA",
            "alerts": [],
            "features": [],
        }

    monitored = [
        "amount_usd",
        "tx_count_5m",
        "tx_count_1h",
        "distinct_devices_1h",
        "is_cross_border",
        "__prediction_score__",
    ]
    feature_reports = []
    alerts = []

    for key in monitored:
        meta = baseline_stats.get(key)
        if not meta:
            continue
        edges = np.array(meta["bin_edges"], dtype=np.float64)
        exp_props = np.array(meta["expected_proportions"], dtype=np.float64)

        if key == "__prediction_score__":
            vals = np.array([float(r["calibrated_probability"]) for r in live_rows], dtype=np.float64)
            display_name = "Calibrated Fraud Score"
        else:
            vals = np.array([float(r["features"].get(key, 0.0)) for r in live_rows], dtype=np.float64)
            display_name = key

        counts, _ = np.histogram(vals, bins=edges)
        psi_val = compute_psi(exp_props, counts)
        actual_props = (counts / max(1, len(vals))).tolist()

        if psi_val >= settings.psi_alert_threshold:
            status_str = "DRIFT_ALERT"
            alerts.append({"feature": key, "psi": round(psi_val, 4), "severity": "CRITICAL"})
        elif psi_val >= settings.psi_warn_threshold:
            status_str = "WARN"
            alerts.append({"feature": key, "psi": round(psi_val, 4), "severity": "WARNING"})
        else:
            status_str = "OK"

        bins_viz = []
        for idx in range(len(exp_props)):
            bins_viz.append(
                {
                    "bin": f"B{idx + 1}",
                    "train_pct": round(float(exp_props[idx]) * 100.0, 2),
                    "live_pct": round(float(actual_props[idx]) * 100.0, 2),
                }
            )

        feature_reports.append(
            {
                "feature": key,
                "label": display_name,
                "psi": round(psi_val, 4),
                "status": status_str,
                "train_mean": round(float(meta["train_mean"]), 3),
                "live_mean": round(float(np.mean(vals)), 3),
                "histogram": bins_viz,
            }
        )

    overall = (
        "DRIFT_ALERT"
        if any(f["status"] == "DRIFT_ALERT" for f in feature_reports)
        else ("WARN" if any(f["status"] == "WARN" for f in feature_reports) else "OK")
    )
    return {
        "sample_size": len(live_rows),
        "overall_status": overall,
        "alerts": alerts,
        "features": feature_reports,
        "monitored_count": len(FEATURE_NAMES),
    }
