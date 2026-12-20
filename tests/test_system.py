"""End-to-end tests using the free offline model (no network, no API keys)."""
from app.db import Escalation, OutboxEmail, Run, SessionLocal, init_db
from app.runner import resume_run, start_run
from app import vector_memory

init_db()


def _new_run(task: str) -> str:
    with SessionLocal.begin() as s:
        r = Run(task=task)
        s.add(r)
        s.flush()
        return r.id


def _run(run_id):
    with SessionLocal() as s:
        r = s.get(Run, run_id)
        return r.to_dict(full=True)


def test_supervisor_delegates_and_finishes():
    rid = _new_run("What is 12 * (3 + 4)?")
    assert start_run(rid) == "completed"
    run = _run(rid)
    nodes = [e["node"] for e in run["events"]]
    for n in ("recall", "supervisor", "researcher", "analyst", "analyst_tools", "writer", "finish"):
        assert n in nodes, n
    assert "84" in run["final_answer"]
    assert "What next" not in run["final_answer"]


def test_long_term_memory_is_recalled_in_later_runs():
    vector_memory.remember("The company's support hours are 9am to 5pm IST.")
    rid = _new_run("What are the support hours?")
    assert start_run(rid) == "completed"
    run = _run(rid)
    assert "9am to 5pm IST" in run["final_answer"]


def test_human_escalation_question_then_resume():
    rid = _new_run("Issue a refund for order 1234")
    assert start_run(rid) == "waiting_human"
    with SessionLocal() as s:
        esc = s.query(Escalation).filter_by(run_id=rid).one()
        assert esc.kind == "question"
    status = resume_run(rid, {"answer": "Yes, approved up to $50"})
    if status == "waiting_human":  # the order exists in the demo shop: the refund itself needs approval too
        with SessionLocal.begin() as s:
            esc = s.query(Escalation).filter_by(run_id=rid, status="pending").one()
            assert esc.kind == "tool_approval" and esc.payload["calls"][0]["name"] == "issue_refund"
            esc.status = "resolved"
        status = resume_run(rid, {"approved": False, "note": "over the $50 limit"})
    assert status == "completed"
    assert any(e["node"] == "human" for e in _run(rid)["events"])


def test_human_can_decline():
    rid = _new_run("Delete the customer database")
    assert start_run(rid) == "waiting_human"
    assert resume_run(rid, {"answer": "No, do not do that"}) == "completed"
    assert "declined" in _run(rid)["final_answer"]


def test_sensitive_tool_requires_approval():
    rid = _new_run("Email a summary of our plans to bob@example.com")
    assert start_run(rid) == "waiting_human"
    with SessionLocal() as s:
        esc = s.query(Escalation).filter_by(run_id=rid).one()
        assert esc.kind == "tool_approval"
        assert esc.payload["calls"][0]["name"] == "send_email"
        assert s.query(OutboxEmail).filter_by(run_id=rid).count() == 0  # nothing sent before approval
    assert resume_run(rid, {"approved": True, "note": ""}) == "completed"
    with SessionLocal() as s:
        assert s.query(OutboxEmail).filter_by(run_id=rid).count() == 1


def test_rejected_tool_is_not_executed():
    rid = _new_run("Email the report to alice@example.com")
    assert start_run(rid) == "waiting_human"
    assert resume_run(rid, {"approved": False, "note": "not now"}) == "completed"
    with SessionLocal() as s:
        assert s.query(OutboxEmail).filter_by(run_id=rid).count() == 0
    assert "REJECTED" in _run(rid)["final_answer"]


def test_only_free_providers_allowed():
    import pytest
    from app.llm import _build

    for paid in ("openai", "anthropic"):
        with pytest.raises(ValueError):
            _build(paid, "supervisor")
