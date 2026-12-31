"""Cost-sensitive XGBoost + LightGBM training, Isotonic calibration, and PSI baselines."""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from app.core.config import get_settings
from app.features.engine import FEATURE_NAMES, compute_offline_point_in_time_features
from app.ml.dataset import generate_tuition_gateway_dataset


def _compute_baseline_histograms(X_train: np.ndarray, probs_train: np.ndarray) -> dict[str, dict]:
    """Compute quantile bin edges and expected densities for PSI drift monitoring."""
    stats: dict[str, dict] = {}
    for i, name in enumerate(FEATURE_NAMES):
        col = X_train[:, i]
        # Use 10 quantile bins; deduplicate edges cleanly
        quantiles = np.linspace(0.0, 1.0, 11)
        edges = np.unique(np.quantile(col, quantiles))
        if edges.size < 3:
            lo, hi = float(np.min(col)), float(np.max(col))
            if hi <= lo:
                hi = lo + 1.0
            edges = np.array([lo - 1e-6, (lo + hi) / 2.0, hi + 1e-6])
        else:
            edges[0] = -1e12
            edges[-1] = 1e12
        counts, _ = np.histogram(col, bins=edges)
        props = np.clip(counts / max(1, len(col)), 1e-4, 1.0)
        props = props / np.sum(props)
        stats[name] = {
            "bin_edges": edges.tolist(),
            "expected_proportions": props.tolist(),
            "train_mean": float(np.mean(col)),
            "train_std": float(np.std(col)),
        }

    # Prediction score baseline
    p_edges = np.linspace(0.0, 1.0, 11)
    p_counts, _ = np.histogram(probs_train, bins=p_edges)
    p_props = np.clip(p_counts / max(1, len(probs_train)), 1e-4, 1.0)
    p_props = p_props / np.sum(p_props)
    stats["__prediction_score__"] = {
        "bin_edges": p_edges.tolist(),
        "expected_proportions": p_props.tolist(),
        "train_mean": float(np.mean(probs_train)),
        "train_std": float(np.std(probs_train)),
    }
    return stats


def run_training_pipeline(
    artifacts_dir: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, object]:
    """Train calibrated XGBoost + LightGBM fraud ensemble with zero temporal leakage."""
    settings = get_settings()
    art_dir = artifacts_dir or settings.artifacts_dir
    d_dir = data_dir or settings.data_dir
    art_dir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    parquet_path = d_dir / "transactions.parquet"
    raw_df = generate_tuition_gateway_dataset(output_path=parquet_path)

    # Zero-leakage offline point-in-time feature extraction
    feat_df = compute_offline_point_in_time_features(raw_df)
    feat_df = feat_df.sort_values(["timestamp_epoch", "tx_id"]).reset_index(drop=True)

    n = len(feat_df)
    tr_end = int(0.60 * n)
    cal_end = int(0.80 * n)

    X_all = feat_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_all = feat_df["is_fraud"].to_numpy(dtype=np.int32)

    X_tr, y_tr = X_all[:tr_end], y_all[:tr_end]
    X_cal, y_cal = X_all[tr_end:cal_end], y_all[tr_end:cal_end]
    X_te, y_te = X_all[cal_end:], y_all[cal_end:]

    pos = max(1, int(np.sum(y_tr == 1)))
    neg = max(1, int(np.sum(y_tr == 0)))
    scale_pos_weight = float(neg / pos)

    # 1. Cost-sensitive XGBoost
    xgb_clf = xgb.XGBClassifier(
        n_estimators=140,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=2,
    )
    xgb_clf.fit(X_tr, y_tr)

    # 2. Cost-sensitive LightGBM
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=140,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
    lgb_clf.fit(X_tr, y_tr)

    # Ensemble raw probability blend -> Isotonic Calibration strictly on calibration split
    cal_raw = 0.5 * xgb_clf.predict_proba(X_cal)[:, 1] + 0.5 * lgb_clf.predict_proba(X_cal)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(cal_raw, y_cal)

    # Threshold tuning on calibration set (precision@recall & cost-sensitive cutoffs)
    cal_probs = calibrator.predict(cal_raw)
    precisions, recalls, thresholds = precision_recall_curve(y_cal, cal_probs)

    # Pick BLOCK threshold targeting >= 85% precision; STEP_UP targeting >= 85% recall
    block_threshold = 0.70
    step_up_threshold = 0.25
    for p, r, th in zip(precisions[:-1], recalls[:-1], thresholds):
        if p >= 0.85 and r >= 0.50:
            block_threshold = float(th)
            break
    for p, r, th in zip(precisions[:-1], recalls[:-1], thresholds):
        if r >= 0.88 and p >= 0.30:
            step_up_threshold = float(th)
    step_up_threshold = min(step_up_threshold, block_threshold * 0.65)
    block_threshold = float(np.clip(block_threshold, 0.35, 0.92))
    step_up_threshold = float(np.clip(step_up_threshold, 0.08, block_threshold - 0.05))

    # Held-out temporal test evaluation
    te_raw = 0.5 * xgb_clf.predict_proba(X_te)[:, 1] + 0.5 * lgb_clf.predict_proba(X_te)[:, 1]
    te_probs = calibrator.predict(te_raw)

    pr_auc = float(average_precision_score(y_te, te_probs))
    roc_auc = float(roc_auc_score(y_te, te_probs))
    brier_raw = float(brier_score_loss(y_te, te_raw))
    brier_cal = float(brier_score_loss(y_te, te_probs))

    te_pred_block = (te_probs >= block_threshold).astype(int)
    tp = int(np.sum((te_pred_block == 1) & (y_te == 1)))
    fp = int(np.sum((te_pred_block == 1) & (y_te == 0)))
    fn = int(np.sum((te_pred_block == 0) & (y_te == 1)))
    precision_at_block = tp / max(1, tp + fp)
    recall_at_block = tp / max(1, tp + fn)

    # Save artifacts (pure JSON isotonic curve — zero pickle deserialization surface)
    xgb_clf.save_model(str(art_dir / "xgb_model.json"))
    lgb_clf.booster_.save_model(str(art_dir / "lgb_model.txt"))
    cal_payload = {
        "x_thresholds": calibrator.X_thresholds_.tolist(),
        "y_thresholds": calibrator.y_thresholds_.tolist(),
    }
    (art_dir / "calibrator.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    tr_raw = 0.5 * xgb_clf.predict_proba(X_tr)[:, 1] + 0.5 * lgb_clf.predict_proba(X_tr)[:, 1]
    tr_cal_probs = calibrator.predict(tr_raw)
    baseline_stats = _compute_baseline_histograms(X_tr, tr_cal_probs)
    (art_dir / "baseline_stats.json").write_text(json.dumps(baseline_stats, indent=2), encoding="utf-8")

    meta = {
        "feature_names": FEATURE_NAMES,
        "dataset": {
            "total_rows": int(n),
            "fraud_rate": round(float(np.mean(y_all)), 4),
            "train_rows": int(len(y_tr)),
            "cal_rows": int(len(y_cal)),
            "test_rows": int(len(y_te)),
        },
        "thresholds": {
            "step_up_otp": round(step_up_threshold, 4),
            "block": round(block_threshold, 4),
        },
        "test_metrics": {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "brier_raw": round(brier_raw, 4),
            "brier_calibrated": round(brier_cal, 4),
            "precision_at_block": round(precision_at_block, 4),
            "recall_at_block": round(recall_at_block, 4),
        },
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    (art_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(json.dumps(run_training_pipeline(), indent=2))
