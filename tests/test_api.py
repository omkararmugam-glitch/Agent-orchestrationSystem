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
