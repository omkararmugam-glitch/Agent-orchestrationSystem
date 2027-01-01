"""Tools the worker agents can call. All free; no paid APIs."""
from __future__ import annotations

import ast
import operator
import re
from datetime import datetime, timezone

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from sqlalchemy import select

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
def run_python(code: str) -> str:
    """Run a short Python program and return what it prints. Use it for exact maths (sympy), counting, brute-force
    search, simulations, dates and tables. Only standard maths modules and sympy; no files or network. Use print()."""
    from app.sandbox import run_code

    return run_code(code)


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


DDG_RESULT = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>', re.S)


def _strip_tags(html: str) -> str:
    import html as html_lib

    return html_lib.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html))).strip()


def parse_ddg_html(page: str) -> list[dict]:
    """Results from DuckDuckGo's no-JavaScript HTML page: [{title, url, snippet}]."""
    from urllib.parse import parse_qs, unquote, urlparse

    out = []
    for href, title, snippet in DDG_RESULT.findall(page):
        if "uddg=" in href:  # DuckDuckGo wraps links in a redirect
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        if href.startswith("//"):
            href = "https:" + href
        out.append({"title": _strip_tags(title), "url": href, "snippet": _strip_tags(snippet)})
    return out


def _tavily(query: str, n: int) -> list[dict]:
    from app.config import settings

    r = httpx.post("https://api.tavily.com/search", timeout=20, json={
        "api_key": settings.tavily_api_key, "query": query, "max_results": n})
    r.raise_for_status()
    return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
            for x in r.json().get("results", [])]


def _ddg(query: str, n: int) -> list[dict]:
    r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, timeout=20,
                   headers={**_UA, "Referer": "https://html.duckduckgo.com/"})
    if r.status_code != 200 or "anomaly" in r.text[:5000]:
        raise RuntimeError(f"DuckDuckGo refused the request (HTTP {r.status_code}); it limits automated "
                           "searches from some cloud servers")
    return parse_ddg_html(r.text)[:n]


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the whole web (free). Returns titles, links and snippets. Use for current events, companies,
    products, people and anything not on Wikipedia; then fetch_url a result to read it in full."""
    from app.config import settings

    n = max(1, min(int(max_results), 8))
    errors = []
    engines = ([("Tavily", _tavily)] if settings.tavily_api_key else []) + [("DuckDuckGo", _ddg)]
    for name, fn in engines:
        try:
            hits = fn(query, n)
            if hits:
                return "\n\n".join(f"## {h['title']}\n{h['url']}\n{h['snippet'][:400]}" for h in hits)[:5000]
            errors.append(f"{name}: no results")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
    return ("Web search unavailable (" + "; ".join(errors) + "). Use wikipedia_search or arxiv_search instead.")


@tool
def days_between(start_date: str, end_date: str, count_both_ends: bool = False) -> str:
    """Number of days between two dates in YYYY-MM-DD format. Set count_both_ends=true to count the
    first and the last day (e.g. a booking from the 1st to the 3rd covers 3 days)."""
    from datetime import date

    try:
        a, b = date.fromisoformat(start_date.strip()), date.fromisoformat(end_date.strip())
    except ValueError as e:
        return f"Error: {e}. Use YYYY-MM-DD."
    d = abs((b - a).days) + (1 if count_both_ends else 0)
    return f"{d} days ({'counting both ends' if count_both_ends else 'end minus start'}; {a.strftime('%A')} to {b.strftime('%A')})"


@tool
def lookup_order(order_id: str) -> str:
    """Look up orders in the shop's order system: customer, item, amount, age, and how much is already refunded.
    For several orders, pass all ids in one call, separated by commas."""
    from app import payments

    ids = [x for x in re.split(r"[\s,;]+", order_id.strip()) if x]
    if len(ids) > 1:
        return "\n".join(_describe_order(payments, i) for i in ids[:50])
    return _describe_order(payments, order_id)


def _describe_order(payments, order_id: str) -> str:
    o = payments.lookup(order_id)
    if o is None:
        return f"Order {order_id} not found."
    return (f"Order {o['id']}: {o['item']} for {o['customer']}, amount {o['amount']:.2f}, placed {o['age_days']} days ago, "
            f"status {o['status']}, already refunded {o['refunded']:.2f}. "
            + ("Within" if o["refundable"] else "OUTSIDE") + f" the {payments.settings.refund_window_days}-day refund window.")


@tool
def issue_refund(order_id: str, amount: float, reason: str, config: RunnableConfig) -> str:
    """Refund money for an order. SENSITIVE: requires human approval, and the refund policy is checked
    (order must exist, be within the refund window, and not be refunded beyond its amount)."""
    from app import payments

    return payments.refund(order_id, float(amount), reason, _run_id(config))


@tool
def fetch_url(url: str) -> str:
    """Download a web page and return its visible text (first 4000 characters)."""
    from app.safe_http import get_text

    try:
        text = re.sub(r"(?s)<(script|style).*?</\1>", " ", get_text(url, _UA))
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()[:4000]
    except Exception as e:  # noqa: BLE001
        return f"Fetch failed: {e}"


@tool
def search_memory(query: str) -> str:
    """Search long-term memory (facts and results from earlier runs) for anything relevant to the query."""
    hits = vector_memory.recall_linked(query, k=8, exclude_kinds={"lesson"})  # lessons are for the planner/supervisor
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
        # A run that continues after a crash may repeat its last step: the same email is never sent twice by one run.
        mine = select(OutboxEmail.id).where(OutboxEmail.run_id == _run_id(config), OutboxEmail.to == to,
                                            OutboxEmail.subject == subject, OutboxEmail.body == body)
        if s.scalar(mine.limit(1)) is None:
            s.add(OutboxEmail(run_id=_run_id(config), to=to, subject=subject, body=body))
    return f"Email to {to} sent (demo: stored in the outbox). It is done; do not send it again."


ALL_TOOLS = {t.name: t for t in [calculator, run_python, current_datetime, days_between, web_search, wikipedia_search,
                                 arxiv_search, fetch_url, lookup_order, issue_refund,
                                 search_memory, save_memory, delete_memory, send_email]}
