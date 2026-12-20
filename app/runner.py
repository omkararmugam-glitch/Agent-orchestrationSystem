"""Runs/resumes a graph for one run, logging every step and persisting escalations."""
from __future__ import annotations

import json
import logging
import re
import traceback

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from sqlalchemy import select

from app.checkpoint import get_graph
from app.db import Escalation, Run, SessionLocal, add_event, set_run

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


def friendly_error(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    if "429" in text or "RateLimit" in type(e).__name__:
        wait = re.search(r"try again in ([\w.]+)", text)
        return ("The free AI quota is used up for now" + (f" (try again in {wait.group(1)})" if wait else "") +
                ". Groq's free tier allows about 100 requests a day per model, and one run takes 10-30. "
                "Add another free provider as a fallback, e.g. GEMINI_API_KEY or CEREBRAS_API_KEY with "
                "FALLBACK_PROVIDER=gemini,cerebras.\n\nDetails: " + text[:500])
    return text


def _drive(run_id: str, graph_input) -> str:
    graph = get_graph()
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 150}
    set_run(run_id, status="running", error=None)
    try:
        for chunk in graph.stream(graph_input, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node.startswith("__"):
                    continue
                for line in _describe(node, update):
                    add_event(run_id, node, line)
        snap = graph.get_state(config)
        if snap.interrupts:
            payload = snap.interrupts[0].value
            with SessionLocal.begin() as s:
                # A run waits on one thing at a time: close any older open request so the inbox never
                # shows two drafts for the same run.
                for old in s.scalars(select(Escalation).where(Escalation.run_id == run_id,
                                                              Escalation.status == "pending")):
                    old.status, old.response = "superseded", {"note": "replaced by a newer request"}
                s.add(Escalation(run_id=run_id, kind=payload.get("kind", "question"), payload=payload))
            add_event(run_id, "escalation", f"Waiting for a human: {json.dumps(payload)[:800]}")
            set_run(run_id, status="waiting_human")
            return "waiting_human"
        set_run(run_id, status="completed", final_answer=snap.values.get("final_answer"))
        return "completed"
    except Exception as e:  # noqa: BLE001
        log.exception("run %s failed", run_id)
        add_event(run_id, "error", traceback.format_exc()[-3000:])
        set_run(run_id, status="failed", error=friendly_error(e))
        return "failed"


def start_run(run_id: str) -> str:
    with SessionLocal() as s:
        task = s.get(Run, run_id).task
    return _drive(run_id, {"task": task})


def resume_run(run_id: str, response: dict) -> str:
    return _drive(run_id, Command(resume=response))
