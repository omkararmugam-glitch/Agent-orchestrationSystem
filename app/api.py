"""FastAPI backend: submit tasks, watch runs, answer escalations, browse memory."""
from __future__ import annotations

import threading
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select

from app import vector_memory
from app.agents import WORKERS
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


def _model_label(provider: str, role: str) -> str:
    from app.llm import OPENAI_COMPATIBLE, model_name

    provider = provider.split(",")[0].strip().lower()
    if provider in OPENAI_COMPATIBLE:
        return f"{provider} · {model_name(provider, role)}"
    if provider == "ollama":
        return f"ollama · {settings.ollama_model}"
    return provider or "-"


@app.get("/system")
def system():
    """Read-only view of how the team is configured, for the dashboard."""
    return {
        "models": {"supervisor": _model_label(settings.supervisor_provider, "supervisor"),
                   "workers": _model_label(settings.worker_provider, "researcher"),
                   "fallback": settings.fallback_provider or "none"},
        "features": {"planner": settings.planning_enabled, "critic": settings.critic_enabled,
                     "reflection": settings.reflection_enabled, "json_mode": settings.json_mode},
        "limits": {"max_supervisor_steps": settings.max_supervisor_steps, "max_revisions": settings.max_revisions,
                   "max_human_questions": settings.max_human_questions},
        "risk_keywords": settings.risk_keywords,
        "sensitive_tools": sorted(settings.sensitive_tools),
        "workers": [{"name": w.name, "description": w.description, "tools": list(w.tool_names)}
                    for w in WORKERS.values()],
        "queue": "celery+redis" if settings.redis_url else "in-process",
        "db": "postgres" if settings.uses_postgres else "sqlite",
        "vector_store": f"chroma ({settings.chroma_host})" if settings.chroma_host else "chroma (embedded)",
        "embeddings": f"ollama · {settings.ollama_embed_model}" if settings.ollama_embed_model else "hash (built-in)",
    }


@app.get("/stats")
def stats():
    with SessionLocal() as s:
        by_status = dict(s.execute(select(Run.status, func.count()).group_by(Run.status)).all())
        pending = s.scalar(select(func.count()).select_from(Escalation).where(Escalation.status == "pending"))
        outbox_n = s.scalar(select(func.count()).select_from(OutboxEmail))
    mem_kinds: dict[str, int] = {}
    for m in vector_memory.list_memories(limit=10000):
        mem_kinds[m.get("kind", "fact")] = mem_kinds.get(m.get("kind", "fact"), 0) + 1
    return {"runs": by_status, "runs_total": sum(by_status.values()), "pending_escalations": pending or 0,
            "memories": mem_kinds, "memories_total": sum(mem_kinds.values()), "outbox": outbox_n or 0}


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


@app.post("/runs/{run_id}/rerun")
def rerun(run_id: str):
    with SessionLocal() as s:
        old = s.get(Run, run_id)
        if not old:
            raise HTTPException(404, "run not found")
        task = old.task
    return create_run(RunIn(task=task))


@app.delete("/runs/{run_id}")
def delete_run(run_id: str):
    with SessionLocal.begin() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "run not found")
        if run.status in ("queued", "running"):
            raise HTTPException(409, "run is still in progress")
        s.delete(run)
    return {"ok": True}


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
