"""FastAPI endpoints for RiskShield scoring, triage queue, SHAP inspection, and PSI drift."""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import limiter, verify_api_key
from app.db.models import (
    get_session_factory,
    list_audit_transactions,
    save_scored_transaction,
    update_analyst_feedback,
)
from app.features.engine import PaymentEvent
from app.services.drift import evaluate_live_drift
from app.services.scorer import get_scoring_service

router = APIRouter()
SessionLocal = get_session_factory()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class PaymentScoreRequest(BaseModel):
    tx_id: str | None = Field(default=None, max_length=64)
    account_id: str = Field(..., min_length=2, max_length=64)
    timestamp_epoch: float | None = Field(default=None, gt=0)
    amount_usd: float = Field(..., gt=0, le=500000.0)
    device_id: str = Field(..., min_length=2, max_length=64)
    ip_address: str = Field(..., min_length=3, max_length=64)
    country: str = Field(..., min_length=2, max_length=8)
    home_country: str = Field(..., min_length=2, max_length=8)


class AnalystFeedbackRequest(BaseModel):
    label: str = Field(..., pattern="^(CONFIRMED_FRAUD|FALSE_POSITIVE|LEGITIMATE)$")
    notes: str | None = Field(default=None, max_length=500)


@router.get("/health")
def health() -> dict:
    svc = get_scoring_service()
    settings = get_settings()
    return {
        "status": "healthy" if svc.is_ready else "degraded_missing_model",
        "service": settings.app_name,
        "version": settings.app_version,
        "model_ready": svc.is_ready,
        "redis_connected": svc.feature_store.ping(),
    }


@router.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/v1/model/metrics")
def model_metrics() -> dict:
    svc = get_scoring_service()
    return {"model_ready": svc.is_ready, "metadata": svc.meta}


@router.post("/api/v1/score", dependencies=[Depends(verify_api_key)])
@limiter.limit(lambda: get_settings().rate_limit_score)
def score_payment(
    request: Request,
    payload: PaymentScoreRequest,
    db: Session = Depends(get_db),
) -> dict:
    svc = get_scoring_service()
    ev = PaymentEvent(
        tx_id=payload.tx_id or f"TX_{uuid.uuid4().hex[:12].upper()}",
        account_id=payload.account_id,
        timestamp_epoch=payload.timestamp_epoch or time.time(),
        amount_usd=float(payload.amount_usd),
        device_id=payload.device_id,
        ip_address=payload.ip_address,
        country=payload.country.upper(),
        home_country=payload.home_country.upper(),
    )
    try:
        res = svc.score_event(ev, record_event=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    save_scored_transaction(db, res)
    return res


@router.get("/api/v1/triage")
def get_triage_queue(
    decision: str = Query(default="ALL", pattern="^(ALL|ALLOW|STEP_UP_OTP|BLOCK)$"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict:
    items = list_audit_transactions(db, decision=decision, limit=limit)
    counts = {"ALLOW": 0, "STEP_UP_OTP": 0, "BLOCK": 0}
    latencies = []
    for item in items:
        d = item.get("decision")
        if d in counts:
            counts[d] += 1
        if "latency_ms" in item:
            latencies.append(float(item["latency_ms"]))
    p95 = 0.0
    if latencies:
        latencies_sorted = sorted(latencies)
        p95 = latencies_sorted[min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))]
    return {"items": items, "distribution": counts, "p95_latency_ms": round(p95, 2)}


@router.post("/api/v1/triage/{tx_id}/feedback", dependencies=[Depends(verify_api_key)])
def submit_analyst_feedback(
    tx_id: str,
    payload: AnalystFeedbackRequest,
    db: Session = Depends(get_db),
) -> dict:
    updated = update_analyst_feedback(db, tx_id, payload.label, payload.notes)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found.")
    return updated


@router.get("/api/v1/drift")
def get_drift_telemetry(
    limit: int = Query(default=200, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> dict:
    svc = get_scoring_service()
    rows = list_audit_transactions(db, decision="ALL", limit=limit)
    return evaluate_live_drift(svc.baseline_stats, rows)
