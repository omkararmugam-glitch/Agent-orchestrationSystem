"""Tools the worker agents can call. All free; no paid APIs."""
from __future__ import annotations

import ast
import operator
import re
from datetime import datetime, timezone

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app import vector_memory
from app.db import OutboxEmail, SessionLocal

_UA = {"User-Agent": "agent-orchestration-demo/1.0"}

# ---------------------------------------------------------------- safe calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def _run_id(config: RunnableConfig | None) -> str | None:
    return ((config or {}).get("configurable") or {}).get("thread_id")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '(12.5 * 4) / 3'. Supports + - * / ** % //."""
    try:
        return str(_eval(ast.parse(expression.replace("^", "**"), mode="eval").body))
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool
def current_datetime() -> str:
    """Return the current UTC date and time (ISO 8601)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia (free) and return short summaries of the top results."""
    try:
        r = httpx.get("https://en.wikipedia.org/w/api.php", headers=_UA, timeout=15, params={
            "action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json"})
        hits = r.json()["query"]["search"]
        if not hits:
            return "No results."
        out = []
        for h in hits:
            s = httpx.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + h["title"].replace(" ", "_"),
                          headers=_UA, timeout=15).json()
            out.append(f"## {h['title']}\n{s.get('extract', '')}")
        return "\n\n".join(out)[:4000]
    except Exception as e:  # noqa: BLE001
        return f"Search failed: {e}"


@tool
def fetch_url(url: str) -> str:
    """Download a web page and return its visible text (first 4000 characters)."""
    try:
        r = httpx.get(url, headers=_UA, timeout=20, follow_redirects=True)
        text = re.sub(r"(?s)<(script|style).*?</\1>", " ", r.text)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()[:4000]
    except Exception as e:  # noqa: BLE001
        return f"Fetch failed: {e}"


@tool
def search_memory(query: str) -> str:
    """Search long-term memory (facts and results from earlier runs) for anything relevant to the query."""
    hits = vector_memory.recall(query, k=4)
    if not hits:
        return "No relevant memories."
    return "\n".join(f"- ({h['id']}) {h['text']}" for h in hits)


@tool
def save_memory(fact: str, config: RunnableConfig) -> str:
    """Save an important, reusable fact to long-term memory so future runs can use it."""
    mem_id = vector_memory.remember(fact, kind="fact", run_id=_run_id(config))
    return f"Saved memory {mem_id}."


@tool
def delete_memory(memory_id: str) -> str:
    """Delete a long-term memory by id. SENSITIVE: requires human approval."""
    vector_memory.forget(memory_id)
    return f"Deleted memory {memory_id}."


@tool
def send_email(to: str, subject: str, body: str, config: RunnableConfig) -> str:
    """Send an email. SENSITIVE: requires human approval. (Demo: stored in the outbox table.)"""
    with SessionLocal.begin() as s:
        s.add(OutboxEmail(run_id=_run_id(config), to=to, subject=subject, body=body))
    return f"Email to {to} queued in outbox."


ALL_TOOLS = {t.name: t for t in [calculator, current_datetime, wikipedia_search, fetch_url,
                                 search_memory, save_memory, delete_memory, send_email]}
