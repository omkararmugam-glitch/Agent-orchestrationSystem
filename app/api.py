"""FastAPI backend: submit tasks, watch runs, answer escalations, browse memory."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select, update

from app import vector_memory
from app.agents import WORKERS
from app.auth import owner_only, viewer
from app.config import settings
from app.db import Escalation, ModelCall, OutboxEmail, Order, Refund, Run, SessionLocal, init_db
from app.payments import seed_demo_orders
from app.worker import recover_agents, resume_agents, run_agents

app = FastAPI(title="Agent Orchestration System", version="1.1")
init_db()
seed_demo_orders()


def _enqueue(task, *args):
    if settings.redis_url:
        task.delay(*args)
    else:  # no Redis: run in a background thread so the API returns immediately
        threading.Thread(target=task, args=args, daemon=True).start()


def recover_stale_runs() -> list[str]:
    """Continue the runs that a crash or restart left behind."""
    from app.runner import stale_runs

    ids = stale_runs()
    for run_id in ids:
        _enqueue(recover_agents, run_id)
    return ids


def _watch() -> None:
    while True:
        try:
            recover_stale_runs()
        except Exception:  # noqa: BLE001  (e.g. the database is restarting: try again in a minute)
            logging.getLogger(__name__).exception("looking for interrupted runs failed")
        time.sleep(60)


threading.Thread(target=_watch, daemon=True).start()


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


def _pool_size() -> str:
    from app import llm

    try:
        n = len(dict.fromkeys(llm.candidates("supervisor") + llm.candidates("researcher")))
    except ValueError:
        return "invalid"
    return f"{n} free model{'s' if n != 1 else ''}"


@app.get("/system")
def system():
    """Read-only view of how the team is configured, for the dashboard."""
    return {
        "models": {"supervisor": _model_label(settings.supervisor_provider, "supervisor"),
                   "workers": _model_label(settings.worker_provider, "researcher"),
                   "fallback": _pool_size()},
        "features": {"solver": settings.solver_enabled, "planner": settings.planning_enabled, "critic": settings.critic_enabled,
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


def _model_usage(run_id: str | None = None, since=None) -> dict[str, dict]:
    q = select(ModelCall.model, ModelCall.ok, func.count()).group_by(ModelCall.model, ModelCall.ok)
    if run_id:
        q = q.where(ModelCall.run_id == run_id)
    if since:
        q = q.where(ModelCall.created_at >= since)
    out: dict[str, dict] = {}
    with SessionLocal() as s:
        for name, ok, n in s.execute(q).all():
            d = out.setdefault(name, {"calls": 0, "errors": 0})
            d["calls" if ok else "errors"] += n
    return out


@app.get("/models")
def models():
    """The free model pool per role group, with today's usage and any quota that is running out."""
    from app import llm

    since = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    usage = _model_usage(since=since)
    blocked = llm.blocked_models()
    with SessionLocal() as s:
        last_ok = s.scalars(select(ModelCall).where(ModelCall.ok.is_(True)).order_by(ModelCall.id.desc()).limit(1)).first()
        last_err = {m.model: m.error for m in s.scalars(
            select(ModelCall).where(ModelCall.ok.is_(False)).order_by(ModelCall.id.desc()).limit(50))}
    pool: dict[str, dict] = {}
    for group, role in (("strong", "supervisor"), ("workers", "researcher")):
        try:
            cands = llm.candidates(role)
        except ValueError as e:
            raise HTTPException(500, str(e))
        for provider, model in cands:
            name = llm.label(provider, model)
            row = pool.setdefault(name, {"model": name, "provider": provider, "roles": [], **usage.get(name, {"calls": 0, "errors": 0}),
                                         "blocked_until": blocked[name].isoformat() if name in blocked else None,
                                         "last_error": (last_err.get(name) or "")[:300] or None})
            row["roles"].append(group)
    return {"pool": list(pool.values()), "in_use": last_ok.model if last_ok else None,
            "in_use_at": last_ok.created_at.isoformat() if last_ok else None,
            "blocked": len([p for p in pool.values() if p["blocked_until"]]), "total": len(pool)}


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


@app.get("/me")
def me(owner: bool = Depends(viewer)):
    """Who is asking: the dashboard uses this to check a password and to hide what a visitor can't do."""
    return {"owner": owner, "login_enabled": bool(settings.app_password)}


def _visitor_limit(owner: bool) -> None:
    """Visitors share a daily number of runs, so strangers can't use up the free AI quota."""
    if owner:
        return
    since = datetime.now(timezone.utc) - timedelta(days=1)
    with SessionLocal() as s:
        n = s.scalar(select(func.count()).select_from(Run).where(Run.created_at >= since))
    if n >= settings.visitor_runs_per_day:
        raise HTTPException(429, "The demo has reached its daily number of runs. Please try again tomorrow.")


@app.post("/runs")
def create_run(body: RunIn, owner: bool = Depends(viewer)):
    _visitor_limit(owner)
    if len(body.task) > 20_000:
        raise HTTPException(413, "the task is too long (at most 20,000 characters)")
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
        d = run.to_dict(full=True)
    d["models"] = _model_usage(run_id=run_id)
    return d


@app.post("/runs/{run_id}/rerun")
def rerun(run_id: str, owner: bool = Depends(viewer)):
    with SessionLocal() as s:
        old = s.get(Run, run_id)
        if not old:
            raise HTTPException(404, "run not found")
        task = old.task
    return create_run(RunIn(task=task), owner)


@app.delete("/runs/{run_id}", dependencies=[Depends(owner_only)])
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


@app.post("/escalations/{esc_id}/resolve", dependencies=[Depends(owner_only)])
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
        # One atomic step: of two clicks at the same moment, only the first counts.
        won = s.execute(update(Escalation).where(Escalation.id == esc_id, Escalation.status == "pending").values(
            status="resolved", response=response, resolved_at=datetime.now(timezone.utc))).rowcount
        if not won:
            raise HTTPException(409, "already resolved")
        esc.run.status = "queued"
        run_id = esc.run_id
    _enqueue(resume_agents, run_id, response)
    return {"ok": True, "run_id": run_id}


@app.get("/memories")
def memories(q: str | None = None):
    return vector_memory.recall(q, k=10, max_distance=2.0) if q else vector_memory.list_memories()


@app.post("/memories", dependencies=[Depends(owner_only)])
def add_memory(body: MemoryIn):
    return {"id": vector_memory.remember(body.text, kind="manual")}


@app.delete("/memories/{mem_id}", dependencies=[Depends(owner_only)])
def delete_memory(mem_id: str):
    vector_memory.forget(mem_id)
    return {"ok": True}


@app.get("/outbox")
def outbox():
    with SessionLocal() as s:
        return [{"id": o.id, "run_id": o.run_id, "to": o.to, "subject": o.subject, "body": o.body,
                 "created_at": o.created_at.isoformat()}
                for o in s.scalars(select(OutboxEmail).order_by(OutboxEmail.id.desc()))]


@app.get("/orders")
def orders():
    from app import payments

    with SessionLocal() as s:
        ids = [o.id for o in s.scalars(select(Order).order_by(Order.created_at.desc()))]
    return [payments.lookup(i) for i in ids]


@app.get("/refunds")
def refunds():
    with SessionLocal() as s:
        return [r.to_dict() for r in s.scalars(select(Refund).order_by(Refund.id.desc()))]
