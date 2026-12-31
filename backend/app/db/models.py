"""SQLAlchemy models for RiskShield scored transaction audit & analyst feedback."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from sqlalchemy import DateTime, Float, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


class TransactionAuditRecord(Base):
    __tablename__ = "transaction_audit"

    tx_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    amount_usd: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String(24), index=True)
    calibrated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    analyst_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(String(512), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )


def get_session_factory():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, class_=Session)


def save_scored_transaction(session: Session, result: dict[str, Any]) -> None:
    existing = (
        session.query(TransactionAuditRecord).filter(TransactionAuditRecord.tx_id == result["tx_id"]).first()
    )
    if existing:
        existing.decision = result["decision"]
        existing.calibrated_probability = float(result["calibrated_probability"])
        existing.latency_ms = float(result["latency_ms"])
        existing.payload_json = json.dumps(result)
    else:
        rec = TransactionAuditRecord(
            tx_id=result["tx_id"],
            account_id=result["account_id"],
            amount_usd=float(result["amount_usd"]),
            decision=result["decision"],
            calibrated_probability=float(result["calibrated_probability"]),
            latency_ms=float(result["latency_ms"]),
            payload_json=json.dumps(result),
        )
        session.add(rec)
    session.commit()


def list_audit_transactions(
    session: Session, decision: str | None = None, limit: int = 100
) -> list[dict[str, Any]]:
    q = session.query(TransactionAuditRecord)
    if decision and decision != "ALL":
        q = q.filter(TransactionAuditRecord.decision == decision)
    rows = q.order_by(TransactionAuditRecord.created_at.desc()).limit(limit).all()
    out = []
    for r in rows:
        data = json.loads(r.payload_json)
        data["analyst_label"] = r.analyst_label
        data["analyst_notes"] = r.analyst_notes
        data["created_at"] = r.created_at.isoformat()
        out.append(data)
    return out


def update_analyst_feedback(
    session: Session, tx_id: str, label: str, notes: str | None
) -> dict[str, Any] | None:
    row = session.query(TransactionAuditRecord).filter(TransactionAuditRecord.tx_id == tx_id).first()
    if row is None:
        return None
    row.analyst_label = label
    row.analyst_notes = notes
    session.commit()
    data = json.loads(row.payload_json)
    data["analyst_label"] = row.analyst_label
    data["analyst_notes"] = row.analyst_notes
    return data
