"""Runs/resumes a graph for one run, logging every step and persisting escalations."""
from __future__ import annotations

import json
import logging
import re
import threading
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from sqlalchemy import func, select, update

from app.checkpoint import get_graph
from app.config import settings
from app.db import Escalation, Event, OutboxEmail, Refund, Run, SessionLocal, add_event, set_run

log = logging.getLogger(__name__)


def _describe(node: str, update: dict | None) -> list[str]:
    if not update:
        return []
    out = []
    if node == "recall":
        mems = update.get("memories") or []
        out.append(f"Recalled {len(mems)} memories" + ("".join(f"\n- {m[:200]}" for m in mems)))
    for m in update.get("scratch", []) or []:
        if isinstance(m, AIMessage) and m.tool_calls:
            out += [f"calls {c['name']}({json.dumps(c['args'])[:300]})" for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            out.append(f"{m.name} → {str(m.content)[:600]}")
    if node != "recall":
        for m in update.get("messages", []) or []:
            out.append(str(m.content))
    if node == "finish":
        out.append("Final answer:\n" + (update.get("final_answer") or ""))
    return out


def _fail(run_id: str, message: str) -> str:
    """End the run as failed, and say which real actions it had already done: starting it again could repeat them."""
    with SessionLocal() as s:
        done = [f"refund of {r.amount:.2f} for order {r.order_id}" for r in s.scalars(select(Refund).where(Refund.run_id == run_id))]
        done += [f"email to {m.to}" for m in s.scalars(select(OutboxEmail).where(OutboxEmail.run_id == run_id))]
    if done:
        message = (f"Already done before the run stopped: {'; '.join(done)}. Starting the task again could repeat this, so only ask "
                   f"for what is still missing.\n\n{message}")
    set_run(run_id, status="failed", error=message)
    return "failed"


def friendly_error(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    if "429" in text or "RateLimit" in type(e).__name__:
        wait = re.search(r"try again in ([\w.]+)", text)
        return ("The free AI quota is used up for now" + (f" (try again in {wait.group(1)})" if wait else "") +
                ". Groq's free tier allows about 100 requests a day per model, and one run takes 10-30. "
                "Add another free provider as a fallback, e.g. GEMINI_API_KEY or CEREBRAS_API_KEY with "
                "FALLBACK_PROVIDER=gemini,cerebras.\n\nDetails: " + text[:500])
    return text


# ------------------------------------------------------------------ who is working on a run
HEARTBEAT = 15          # seconds between "still alive" marks on a running run
STALE_AFTER = 90        # no mark for this long: the process that had the run is gone
MAX_RECOVERIES = 3      # a run that keeps crashing its process is failed instead of retried forever
_here: set[str] = set()  # runs this process is working on
_lock = threading.Lock()


def _claim(run_id: str, statuses: tuple[str, ...], older_than: datetime | None = None) -> bool:
    """Take the run in one atomic step, so two workers (or a task that the queue delivers twice) never run it together."""
    q = update(Run).where(Run.id == run_id, Run.status.in_(statuses))
    if older_than:
        q = q.where(Run.updated_at < older_than)
    with SessionLocal.begin() as s:
        return s.execute(q.values(status="running", error=None, updated_at=datetime.now(timezone.utc))).rowcount == 1


@contextmanager
def _alive(run_id: str):
    """Marks the run as alive every few seconds while this process works on it."""
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT):
            try:
                with SessionLocal.begin() as s:
                    s.execute(update(Run).where(Run.id == run_id, Run.status == "running")
                              .values(updated_at=datetime.now(timezone.utc)))
            except Exception:  # noqa: BLE001  (a busy database must not stop the run; the next beat tries again)
                log.warning("heartbeat for run %s failed", run_id)

    with _lock:
        _here.add(run_id)
    threading.Thread(target=beat, daemon=True).start()
    try:
        yield
    finally:
        stop.set()
        with _lock:
            _here.discard(run_id)


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 150}


def _drive(run_id: str, graph_input) -> str:
    graph = get_graph()
    config = _config(run_id)
    set_run(run_id, status="running", error=None)
    with _alive(run_id):
        try:
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                for node, update_ in chunk.items():
                    if node.startswith("__"):
                        continue
                    for line in _describe(node, update_):
                        add_event(run_id, node, line)
            return _settle(run_id, graph.get_state(config))
        except Exception as e:  # noqa: BLE001
            log.exception("run %s failed", run_id)
            add_event(run_id, "error", traceback.format_exc()[-3000:])
            return _fail(run_id, friendly_error(e))


def _settle(run_id: str, snap) -> str:
    """The graph stopped: either it waits for a human or it is finished."""
    if snap.interrupts:
        first = snap.interrupts[0]
        payload = {**first.value, "interrupt_id": getattr(first, "id", None)}
        with SessionLocal.begin() as s:
            # A run waits on one thing at a time: close any older open request so the inbox never
            # shows two drafts for the same run.
            for old in s.scalars(select(Escalation).where(Escalation.run_id == run_id,
                                                          Escalation.status == "pending")):
                old.status, old.response = "superseded", {"note": "replaced by a newer request"}
            s.add(Escalation(run_id=run_id, kind=payload.get("kind", "question"), payload=payload))
        add_event(run_id, "escalation", f"Waiting for a human: {json.dumps(first.value)[:800]}")
        set_run(run_id, status="waiting_human")
        return "waiting_human"
    set_run(run_id, status="completed", final_answer=snap.values.get("final_answer"))
    return "completed"


def start_run(run_id: str) -> str:
    if not _claim(run_id, ("queued",)):
        return recover_run(run_id)  # the queue delivered this run before
    with SessionLocal() as s:
        task = s.get(Run, run_id).task
    return _drive(run_id, {"task": task})


def resume_run(run_id: str, response: dict) -> str:
    if not _claim(run_id, ("queued", "waiting_human")):
        return recover_run(run_id)
    return _drive(run_id, Command(resume=response))


# ------------------------------------------------------------------ crash recovery
def stale_runs() -> list[str]:
    """Runs whose process is gone: they say "running" but show no sign of life. Without Redis, "queued" counts too, because the
    thread that should have picked them up died with the process. With Redis they are still safe in the queue."""
    statuses = ("running",) if settings.redis_url else ("running", "queued")
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=STALE_AFTER)
    with SessionLocal() as s:
        ids = s.scalars(select(Run.id).where(Run.status.in_(statuses), Run.updated_at < cutoff)).all()
    return [i for i in ids if i not in _here]


def recover_run(run_id: str) -> str:
    """Continue a run from its last checkpoint after a crash or restart. Does nothing if someone is working on it."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=STALE_AFTER)
    statuses = ("running",) if settings.redis_url else ("running", "queued")
    with SessionLocal() as s:
        run = s.get(Run, run_id)
        if run is None:
            return "deleted"
        status, task = run.status, run.task
        tries = s.scalar(select(func.count()).select_from(Event).where(Event.run_id == run_id, Event.node == "recovery"))
    if run_id in _here or not _claim(run_id, statuses, older_than=cutoff):
        return status
    if tries >= MAX_RECOVERIES:
        return _fail(run_id, f"The run was interrupted {tries + 1} times and was stopped. You can start it again with Rerun.")
    add_event(run_id, "recovery", "The app restarted while this run was working. It continues from its last saved step.")
    try:
        snap = get_graph().get_state(_config(run_id))
        if not snap.values:
            return _drive(run_id, {"task": task})
        if snap.interrupts:
            # Only reuse the human's answer if it was given to exactly this request, never an older approval.
            with SessionLocal() as s:
                mine = [e for e in s.scalars(select(Escalation).where(Escalation.run_id == run_id))
                        if e.payload.get("interrupt_id") == snap.interrupts[0].id]
            answered = next((e for e in mine if e.status == "resolved"), None)
            if answered:
                return _drive(run_id, Command(resume=answered.response))
            return _settle(run_id, snap)
        if not snap.next:
            return _settle(run_id, snap)
        return _drive(run_id, None)
    except Exception as e:  # noqa: BLE001
        log.exception("run %s could not be recovered", run_id)
        return _fail(run_id, f"The run was interrupted and could not continue: {friendly_error(e)}")
