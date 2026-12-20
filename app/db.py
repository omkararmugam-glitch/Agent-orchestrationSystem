"""Relational memory (PostgreSQL in production, SQLite locally).

Stores runs, the event timeline of each run, human escalations and the email outbox.
LangGraph's own checkpoints (short-term/thread memory) live in the same database.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from app.config import settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id() -> str:
    return uuid.uuid4().hex[:12]


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    task: Mapped[str] = mapped_column(Text)
    # queued | running | waiting_human | completed | failed
    status: Mapped[str] = mapped_column(String(32), default="queued")
    final_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    events: Mapped[list["Event"]] = relationship(back_populates="run", order_by="Event.id", cascade="all, delete-orphan")
    escalations: Mapped[list["Escalation"]] = relationship(back_populates="run", order_by="Escalation.created_at",
                                                           cascade="all, delete-orphan")

    def to_dict(self, full: bool = False) -> dict:
        d = {"id": self.id, "task": self.task, "status": self.status, "final_answer": self.final_answer,
             "error": self.error, "created_at": self.created_at.isoformat(), "updated_at": self.updated_at.isoformat()}
        if full:
            d["events"] = [e.to_dict() for e in self.events]
            d["escalations"] = [e.to_dict() for e in self.escalations]
        return d


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    node: Mapped[str] = mapped_column(String(64))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    run: Mapped[Run] = relationship(back_populates="events")

    def to_dict(self) -> dict:
        return {"id": self.id, "node": self.node, "content": self.content, "created_at": self.created_at.isoformat()}


class Escalation(Base):
    __tablename__ = "escalations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    kind: Mapped[str] = mapped_column(String(32))  # question | tool_approval
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending | resolved
    response: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    run: Mapped[Run] = relationship(back_populates="escalations")

    def to_dict(self) -> dict:
        return {"id": self.id, "run_id": self.run_id, "kind": self.kind, "payload": self.payload,
                "status": self.status, "response": self.response, "created_at": self.created_at.isoformat(),
                "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None}


class OutboxEmail(Base):
    """Emails 'sent' by agents (stubbed: stored here instead of really sent)."""
    __tablename__ = "outbox"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    to: Mapped[str] = mapped_column(String(255))
    subject: Mapped[str] = mapped_column(String(255))
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ModelCall(Base):
    """One LLM request: which free model served it, and whether it hit a quota. Shared by the API and
    Celery workers, so every process skips a model whose free quota ran out."""
    __tablename__ = "model_calls"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(160), index=True)  # "provider · model id"
    ok: Mapped[bool] = mapped_column(default=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    blocked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


_url = settings.database_url
if _url.startswith("postgresql://"):
    _url = _url.replace("postgresql://", "postgresql+psycopg://", 1)
engine = create_engine(_url, pool_pre_ping=True,
                       connect_args={"check_same_thread": False} if _url.startswith("sqlite") else {})
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)


def add_event(run_id: str, node: str, content: str) -> None:
    with SessionLocal.begin() as s:
        s.add(Event(run_id=run_id, node=node, content=content[:20000]))


def set_run(run_id: str, **fields) -> None:
    with SessionLocal.begin() as s:
        run = s.get(Run, run_id)
        for k, v in fields.items():
            setattr(run, k, v)


def pending_escalation(run_id: str) -> Escalation | None:
    with SessionLocal() as s:
        return s.scalars(select(Escalation).where(Escalation.run_id == run_id, Escalation.status == "pending")).first()
