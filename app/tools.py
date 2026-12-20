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


_ATOM = "{http://www.w3.org/2005/Atom}"


def parse_arxiv_feed(xml_text: str) -> list[dict]:
    """Parse an arXiv Atom feed into [{title, authors, published, summary, url}]."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall(f"{_ATOM}entry"):
        def txt(tag):
            el = e.find(f"{_ATOM}{tag}")
            return re.sub(r"\s+", " ", el.text or "").strip() if el is not None else ""
        out.append({"title": txt("title"), "published": txt("published")[:10], "summary": txt("summary"),
                    "url": txt("id"),
                    "authors": [re.sub(r"\s+", " ", a.findtext(f"{_ATOM}name") or "").strip()
                                for a in e.findall(f"{_ATOM}author")]})
    return out


@tool
def arxiv_search(query: str, max_results: int = 5) -> str:
    """Search arXiv (free) for research papers. Returns title, authors, date, link and abstract excerpt.
    Use for questions about research, papers, methods or the state of the art."""
    try:
        r = httpx.get("https://export.arxiv.org/api/query", headers=_UA, timeout=20, params={
            "search_query": f"all:{query}", "start": 0, "max_results": max(1, min(int(max_results), 10)),
            "sortBy": "relevance"})
        papers = parse_arxiv_feed(r.text)
        if not papers:
            return "No papers found."
        return "\n\n".join(
            f"## {p['title']} ({p['published']})\n{', '.join(p['authors'][:4])}{' et al.' if len(p['authors']) > 4 else ''}"
            f"\n{p['url']}\n{p['summary'][:600]}" for p in papers)[:6000]
    except Exception as e:  # noqa: BLE001
        return f"arXiv search failed: {e}"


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
    hits = vector_memory.recall(query, k=4, exclude_kinds={"lesson"})  # lessons are for the planner/supervisor
    if not hits:
        return "No relevant memories."
    return "\n".join(f"- ({h['id']}) {h['text']}" for h in hits)


@tool
def save_memory(fact: str, config: RunnableConfig) -> str:
    """Save an important, reusable fact to long-term memory so future runs can use it.
    Only save facts that a tool result or the user stated; never save guesses."""
    if re.search(r"\b(40[0-9]|50[0-9])\b|forbidden|failed|error|could not|couldn't|unable|hypothetical|no relevant",
                 fact, re.I):
        return "Not saved: memory is for facts, not tool failures or guesses."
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
    return f"Email to {to} sent (demo: stored in the outbox). It is done; do not send it again."


ALL_TOOLS = {t.name: t for t in [calculator, current_datetime, wikipedia_search, arxiv_search, fetch_url,
                                 search_memory, save_memory, delete_memory, send_email]}
