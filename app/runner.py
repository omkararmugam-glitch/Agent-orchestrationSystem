"""Runs/resumes a graph for one run, logging every step and persisting escalations."""
from __future__ import annotations

import json
import logging
import traceback

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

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
                s.add(Escalation(run_id=run_id, kind=payload.get("kind", "question"), payload=payload))
            add_event(run_id, "escalation", f"Waiting for a human: {json.dumps(payload)[:800]}")
            set_run(run_id, status="waiting_human")
            return "waiting_human"
        set_run(run_id, status="completed", final_answer=snap.values.get("final_answer"))
        return "completed"
    except Exception as e:  # noqa: BLE001
        log.exception("run %s failed", run_id)
        add_event(run_id, "error", traceback.format_exc()[-3000:])
        set_run(run_id, status="failed", error=f"{type(e).__name__}: {e}")
        return "failed"


def start_run(run_id: str) -> str:
    with SessionLocal() as s:
        task = s.get(Run, run_id).task
    return _drive(run_id, {"task": task})


def resume_run(run_id: str, response: dict) -> str:
    return _drive(run_id, Command(resume=response))
