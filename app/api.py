"""FastAPI backend: submit tasks, watch runs, answer escalations, browse memory."""
from __future__ import annotations

import threading
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import select

from app import vector_memory
from app.config import settings
from app.db import Escalation, OutboxEmail, Run, SessionLocal, init_db
from app.worker import resume_agents, run_agents

app = FastAPI(title="Agent Orchestration System", version="1.1")
init_db()


def _enqueue(task, *args):
    if settings.redis_url:
        task.delay(*args)
    else:  # no Redis: run in a background thread so the API returns immediately
        threading.Thread(target=task, args=args, daemon=True).start()


class RunIn(BaseModel):
    task: str


class ResolveIn(BaseModel):
    answer: str | None = None      # for kind=question
    approved: bool | None = None   # for kind=tool_approval
    note: str = ""


class MemoryIn(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"ok": True, "supervisor": settings.supervisor_provider, "workers": settings.worker_provider,
            "queue": "celery+redis" if settings.redis_url else "in-process",
            "db": "postgres" if settings.uses_postgres else "sqlite"}


@app.post("/runs")
def create_run(body: RunIn):
    if not body.task.strip():
        raise HTTPException(400, "task is empty")
    with SessionLocal.begin() as s:
        run = Run(task=body.task.strip())
        s.add(run)
        s.flush()
        data = run.to_dict()
    _enqueue(run_agents, data["id"])
    return data


@app.get("/runs")
def list_runs(limit: int = 50):
    with SessionLocal() as s:
        return [r.to_dict() for r in s.scalars(select(Run).order_by(Run.created_at.desc()).limit(limit))]


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    with SessionLocal() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "run not found")
        return run.to_dict(full=True)


@app.get("/escalations")
def list_escalations(status: str = "pending"):
    with SessionLocal() as s:
        q = select(Escalation).order_by(Escalation.created_at.desc())
        if status != "all":
            q = q.where(Escalation.status == status)
        out = []
        for e in s.scalars(q):
            d = e.to_dict()
            d["task"] = e.run.task
            out.append(d)
        return out


@app.post("/escalations/{esc_id}/resolve")
def resolve_escalation(esc_id: str, body: ResolveIn):
    with SessionLocal.begin() as s:
        esc = s.get(Escalation, esc_id)
        if not esc:
            raise HTTPException(404, "escalation not found")
        if esc.status != "pending":
            raise HTTPException(409, "already resolved")
        if esc.kind == "tool_approval":
            if body.approved is None:
                raise HTTPException(400, "'approved' is required for tool approvals")
            response = {"approved": body.approved, "note": body.note}
        else:
            if not (body.answer or "").strip():
                raise HTTPException(400, "'answer' is required for questions")
            response = {"answer": body.answer.strip()}
        esc.status, esc.response, esc.resolved_at = "resolved", response, datetime.now(timezone.utc)
        esc.run.status = "queued"
        run_id = esc.run_id
    _enqueue(resume_agents, run_id, response)
    return {"ok": True, "run_id": run_id}


@app.get("/memories")
def memories(q: str | None = None):
    return vector_memory.recall(q, k=10, max_distance=2.0) if q else vector_memory.list_memories()


@app.post("/memories")
def add_memory(body: MemoryIn):
    return {"id": vector_memory.remember(body.text, kind="manual")}


@app.delete("/memories/{mem_id}")
def delete_memory(mem_id: str):
    vector_memory.forget(mem_id)
    return {"ok": True}


@app.get("/outbox")
def outbox():
    with SessionLocal() as s:
        return [{"id": o.id, "run_id": o.run_id, "to": o.to, "subject": o.subject, "body": o.body,
                 "created_at": o.created_at.isoformat()}
                for o in s.scalars(select(OutboxEmail).order_by(OutboxEmail.id.desc()))]
