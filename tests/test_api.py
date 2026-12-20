import time

from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def _wait(run_id, want, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] == want:
            return run
        time.sleep(0.2)
    raise AssertionError(f"run stuck in {run['status']}")


def test_api_full_escalation_flow():
    assert client.get("/health").json()["ok"]
    run = client.post("/runs", json={"task": "Approve the payment of 200 + 50 dollars"}).json()
    _wait(run["id"], "waiting_human")
    pending = [e for e in client.get("/escalations").json() if e["run_id"] == run["id"]]
    assert len(pending) == 1
    r = client.post(f"/escalations/{pending[0]['id']}/resolve", json={"answer": "Yes, go ahead"})
    assert r.status_code == 200
    done = _wait(run["id"], "completed")
    assert "250" in done["final_answer"]
    # second resolve is rejected
    assert client.post(f"/escalations/{pending[0]['id']}/resolve", json={"answer": "x"}).status_code == 409
    assert any("Past task" in m["text"] for m in client.get("/memories").json())


def test_dashboard_endpoints_and_run_management():
    info = client.get("/system").json()
    assert {w["name"] for w in info["workers"]} == {"researcher", "analyst", "operations", "writer"}
    assert "send_email" in info["sensitive_tools"] and "planner" in info["features"]

    run = client.post("/runs", json={"task": "What is 6 * 7?"}).json()
    _wait(run["id"], "completed")
    stats = client.get("/stats").json()
    assert stats["runs"].get("completed", 0) >= 1 and stats["runs_total"] >= 1
    assert stats["memories_total"] >= 1

    again = client.post(f"/runs/{run['id']}/rerun").json()
    assert again["id"] != run["id"] and again["task"] == run["task"]
    _wait(again["id"], "completed")

    assert client.delete(f"/runs/{run['id']}").status_code == 200
    assert client.get(f"/runs/{run['id']}").status_code == 404
    assert client.delete("/runs/nope").status_code == 404


def test_ui_trace_parser_reads_real_run_events():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
    from uilib.ui import flow_dot, parse_events

    run = client.post("/runs", json={"task": "What is 15% of 2400?"}).json()
    full = _wait(run["id"], "completed")
    tr = parse_events(full["events"])
    assert tr.plan and tr.decisions and tr.verdicts
    assert tr.decisions[-1]["next"] == "FINISH"
    assert tr.path[0] == "recall" and tr.path[-1] == "finish"
    dot = flow_dot(tr.path, active=False)
    assert dot.startswith("digraph") and "supervisor -> critic" in dot



def test_new_request_supersedes_an_open_one_for_the_same_run():
    from app.db import Escalation, Run, SessionLocal

    with SessionLocal.begin() as s:
        r = Run(task="t", status="waiting_human")
        s.add(r)
        s.flush()
        rid = r.id
        s.add(Escalation(run_id=rid, kind="question", payload={"kind": "question", "question": "old?"}))
    from app import runner

    class Snap:
        interrupts = [type("I", (), {"value": {"kind": "question", "question": "new?"}})()]
        values = {}

    class G:
        def stream(self, *a, **k):
            return iter(())

        def get_state(self, *a, **k):
            return Snap()

    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(runner, "get_graph", lambda: G())
    try:
        assert runner._drive(rid, {}) == "waiting_human"
    finally:
        mp.undo()
    with SessionLocal() as s:
        rows = s.query(Escalation).filter_by(run_id=rid).all()
    assert sorted(e.status for e in rows) == ["pending", "superseded"]
    assert [e.payload["question"] for e in rows if e.status == "pending"] == ["new?"]
