"""Tests for the second round of upgrades: refunds, web search parsing, dates, routing, SQL memory, evals."""
from langchain_core.messages import AIMessage, HumanMessage

from app import graph as graph_mod
from app.db import Run, SessionLocal, init_db
from app.runner import resume_run, start_run

init_db()


def _new_run(task: str) -> str:
    with SessionLocal.begin() as s:
        r = Run(task=task)
        s.add(r)
        s.flush()
        return r.id


# ---------------------------------------------------------------- payments
def test_refund_policy_and_ledger():
    from app import payments

    payments.seed_orders([{"id": "T1", "customer": "a@example.com", "amount": 50.0, "days_ago": 3},
                          {"id": "T2", "customer": "b@example.com", "amount": 80.0, "days_ago": 60}])
    assert payments.check_refund("T1", 50.0)[1] is None
    assert "only allowed within 30 days" in payments.check_refund("T2", 10)[1]
    assert "does not exist" in payments.check_refund("NOPE", 10)[1]
    assert payments.refund("T1", 30.0, "broken", "run-x").startswith("Refund issued")
    assert "only 20.00" in payments.check_refund("T1", 30.0)[1]  # can't refund more than what's left
    assert payments.lookup("#T1")["refunded"] == 30.0


def test_policy_refusal_skips_the_human_approval():
    from app import payments

    payments.seed_orders([{"id": "T3", "customer": "c@example.com", "amount": 99.0, "days_ago": 90}])
    problem = graph_mod.tool_call_problem({"name": "issue_refund", "args": {"order_id": "T3", "amount": "$99"}, "id": "x"})
    assert problem.startswith("issue_refund NOT done") and "30 days" in problem
    assert graph_mod.tool_call_problem({"name": "issue_refund", "args": {"order_id": "T3", "amount": "lots"}, "id": "x"})


def test_refund_tool_only_when_task_asks_and_always_needs_approval():
    from app.config import settings

    assert graph_mod.tool_allowed("issue_refund", "Refund order A1001")
    assert not graph_mod.tool_allowed("issue_refund", "Look up order A1001")
    assert "issue_refund" in settings.sensitive_tools


def test_refund_run_end_to_end_with_approvals():
    from sqlalchemy import select

    from app import payments
    from app.db import Escalation, Refund

    payments.seed_orders([{"id": "A1001", "customer": "maria@example.com", "amount": 89.99, "days_ago": 5}])
    rid = _new_run("Order A1001 arrived broken. Refund it in full.")
    assert start_run(rid) == "waiting_human"          # risk gate: sign-off first
    status = resume_run(rid, {"answer": "Approved."})
    assert status == "waiting_human"                   # then the refund itself needs approval
    with SessionLocal() as s:
        esc = s.scalars(select(Escalation).where(Escalation.run_id == rid, Escalation.status == "pending")).first()
        assert esc.kind == "tool_approval" and esc.payload["calls"][0]["name"] == "issue_refund"
        esc.status = "resolved"
        s.commit()
    assert resume_run(rid, {"approved": True, "note": ""}) == "completed"
    with SessionLocal() as s:
        refunds = s.scalars(select(Refund).where(Refund.run_id == rid)).all()
        assert [r.amount for r in refunds] == [89.99]
        assert "89.99" in s.get(Run, rid).final_answer


# ---------------------------------------------------------------- tools
def test_days_between():
    from app.tools import days_between

    assert days_between.invoke({"start_date": "2026-03-01", "end_date": "2026-12-25", "count_both_ends": True}).startswith("300 days")
    assert days_between.invoke({"start_date": "2026-03-01", "end_date": "2026-03-02"}).startswith("1 days")
    assert days_between.invoke({"start_date": "March 1", "end_date": "2026-03-02"}).startswith("Error")


def test_duckduckgo_html_parser():
    from app.tools import parse_ddg_html

    page = ('<div class="result"><a rel="nofollow" class="result__a" '
            'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=x">Example <b>Page</b></a>'
            '<a class="result__snippet" href="x">A <b>short</b> snippet &amp; more.</a></div>')
    [hit] = parse_ddg_html(page)
    assert hit == {"title": "Example Page", "url": "https://example.com/page", "snippet": "A short snippet & more."}


def test_web_search_degrades_gracefully(monkeypatch):
    from app import tools

    def boom(q, n):
        raise RuntimeError("blocked")
    monkeypatch.setattr(tools, "_ddg", boom)
    out = tools.web_search.invoke({"query": "anything"})
    assert out.startswith("Web search unavailable") and "wikipedia_search" in out


# ---------------------------------------------------------------- routing
def test_split_difficulty_and_tiers(monkeypatch):
    plan, level = graph_mod.split_difficulty("1. analyst: compute\n2. writer: answer\nDIFFICULTY: hard")
    assert level == "hard" and "DIFFICULTY" not in plan
    assert graph_mod.split_difficulty("1. a\n2. b\n3. c")[1] == "hard"     # no label: fall back to plan length
    assert graph_mod.split_difficulty("1. writer: answer")[1] == "easy"
    assert graph_mod.tier_for("analyst", {"difficulty": "hard"}) == "strong"
    assert graph_mod.tier_for("critic", {"difficulty": "easy"}) == "light"
    assert graph_mod.tier_for("supervisor", {"difficulty": "easy"}) is None
    monkeypatch.setattr(graph_mod.settings, "routing_enabled", False)
    assert graph_mod.tier_for("analyst", {"difficulty": "hard"}) is None


def test_tier_picks_strong_or_light_models(monkeypatch):
    from app import llm

    monkeypatch.setattr(llm.settings, "worker_provider", "ollama")
    monkeypatch.setattr(llm.settings, "supervisor_provider", "ollama")
    monkeypatch.setattr(llm.settings, "fallback_provider", "")
    monkeypatch.setattr(llm.settings, "ollama_model", "small")
    monkeypatch.setattr(llm.settings, "ollama_strong_model", "big")
    assert llm.candidates(llm.TIER_ROLE["strong"])[0] == ("ollama", "big")
    assert llm.candidates(llm.TIER_ROLE["light"])[0] == ("ollama", "small")
    assert llm.candidates("analyst")[0] == ("ollama", "small")


def test_planner_records_difficulty():
    out = graph_mod.planner_node({"task": "What is 12 * (3 + 4)?", "lessons": []})
    assert out["difficulty"] in ("easy", "hard") and "DIFFICULTY" not in out["plan"]


# ---------------------------------------------------------------- storage
def test_sql_memory_store_round_trip(monkeypatch):
    from app import vector_memory

    store = vector_memory.SqlStore()
    store.add("sqlm1", "Kestrel project deadline is 14 March.", {"kind": "fact", "key": "k1", "created_at": "2026-12-01T00:00:00+00:00"})
    store.add("sqlm2", "Unrelated note about lunch.", {"kind": "lesson", "key": "k2", "created_at": "2026-12-01T00:00:00+00:00"})
    hits = store.query("When is the Kestrel deadline?", 5, exclude_kinds={"lesson"})
    assert hits[0][0] == "sqlm1" and all(h[0] != "sqlm2" for h in hits)
    assert store.ids_with("k1", "fact") == ["sqlm1"]
    store.touch([("sqlm1", {"last_accessed": "2026-12-20T00:00:00+00:00"})])
    assert dict((i, m) for i, _, m in store.all(100))["sqlm1"]["last_accessed"].startswith("2026-12-20")
    store.delete(["sqlm1", "sqlm2"])
    assert not store.ids_with("k1", "fact")


def test_memory_backend_choice(monkeypatch):
    from app import vector_memory
    from app.config import _normalize_db_url

    assert _normalize_db_url("postgres://u:p@h/db") == "postgresql://u:p@h/db"
    monkeypatch.setattr(vector_memory.settings, "memory_backend", "auto")
    monkeypatch.setattr(vector_memory.settings, "database_url", "postgresql://u:p@h/db")
    monkeypatch.setattr(vector_memory.settings, "chroma_host", "")
    assert vector_memory.backend_name() == "sql"
    monkeypatch.setattr(vector_memory.settings, "database_url", "sqlite:///x.db")
    assert vector_memory.backend_name() == "chroma"


# ---------------------------------------------------------------- evals
def test_eval_harness_runs_offline():
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    # A separate process: the harness re-imports `app` per task with its own data directory.
    subprocess.run([sys.executable, "-m", "evals.run", "--provider", "offline", "--label", "pytest-smoke",
                    "--only", "refund_ok,refund_policy,date_span"], cwd=root, check=True, capture_output=True, timeout=300)
    path = root / "evals" / "results" / "pytest-smoke.json"
    out = json.loads(path.read_text())
    path.unlink()
    by_id = {r["id"]: r for r in out["results"]}
    assert out["total"] == 3 and all(r["status"] != "harness-error" for r in out["results"])
    assert by_id["refund_ok"]["passed"], by_id["refund_ok"]        # refund issued after both approvals
    assert by_id["refund_policy"]["passed"], by_id["refund_policy"]  # refused by the 30-day policy
