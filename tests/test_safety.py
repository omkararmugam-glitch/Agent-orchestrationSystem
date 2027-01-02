"""Login, crash recovery, double refunds and safe web access."""
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update

from app import payments, runner, safe_http
from app.api import app, recover_stale_runs
from app.config import settings
from app.db import Escalation, Event, OutboxEmail, Refund, Run, SessionLocal

client = TestClient(app)
OWNER = {"Authorization": "Bearer a-long-password"}


def _new_run(task, **kw):
    with SessionLocal.begin() as s:
        r = Run(task=task, **kw)
        s.add(r)
        s.flush()
        return r.id


def _get(run_id):
    with SessionLocal() as s:
        return s.get(Run, run_id).to_dict(full=True)


def _make_stale(run_id, status="running"):
    with SessionLocal.begin() as s:
        s.execute(update(Run).where(Run.id == run_id).values(
            status=status, updated_at=datetime.now(timezone.utc) - timedelta(minutes=10)))


# ---------------------------------------------------------------- login
@pytest.fixture
def password(monkeypatch):
    monkeypatch.setattr(settings, "app_password", "a-long-password")
    monkeypatch.setattr("app.auth.time.sleep", lambda s: None)


def test_visitors_can_look_but_not_approve_or_delete(password):
    rid = _new_run("t", status="completed")
    with SessionLocal.begin() as s:
        e = Escalation(run_id=rid, kind="tool_approval", payload={"kind": "tool_approval", "calls": []})
        s.add(e)
        s.flush()
        eid = e.id
    assert client.get("/me").json() == {"owner": False, "login_enabled": True}
    assert client.get("/runs").status_code == 200 and client.get("/escalations").status_code == 200
    for method, path, body in (("POST", f"/escalations/{eid}/resolve", {"approved": True}), ("DELETE", f"/runs/{rid}", None),
                               ("POST", "/memories", {"text": "x"}), ("DELETE", "/memories/abc", None)):
        assert client.request(method, path, json=body).status_code == 401, path
        assert client.request(method, path, json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401, path
    with SessionLocal() as s:
        assert s.get(Escalation, eid).status == "pending"
    assert client.get("/me", headers=OWNER).json()["owner"]
    assert client.delete(f"/runs/{rid}", headers=OWNER).status_code == 200


def test_every_changing_endpoint_needs_the_owner(password):
    """A new endpoint that changes something must be protected, or listed here on purpose."""
    open_to_visitors = {("POST", "/runs"), ("POST", "/runs/{run_id}/rerun")}
    changing = {(m, r.path) for r in app.routes for m in getattr(r, "methods", None) or () if m in ("POST", "PUT", "PATCH", "DELETE")}
    assert len(changing) >= 6
    for method, path in changing - open_to_visitors:
        url = path.replace("{run_id}", "x").replace("{esc_id}", "x").replace("{mem_id}", "x")
        assert client.request(method, url, json={"text": "x", "approved": True}).status_code == 401, (method, path)


def test_visitor_runs_are_limited(password, monkeypatch):
    monkeypatch.setattr(settings, "visitor_runs_per_day", 0)
    assert client.post("/runs", json={"task": "What is 1 + 1?"}).status_code == 429
    rid = _new_run("x", status="completed")
    assert client.post(f"/runs/{rid}/rerun").status_code == 429
    assert client.post("/runs", json={"task": "What is 1 + 1?"}, headers=OWNER).status_code == 200


def test_no_password_means_open():
    assert client.get("/me").json() == {"owner": True, "login_enabled": False}


# ---------------------------------------------------------------- double refunds
def test_simultaneous_refunds_pay_only_once():
    payments.seed_orders([{"id": "D1", "customer": "d@example.com", "amount": 100.0, "days_ago": 1}])
    gate, out = threading.Barrier(8), []

    def go(n):
        gate.wait()
        out.append(payments.refund("D1", 100.0, "broken", f"race-{n}"))
    threads = [threading.Thread(target=go, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(o.startswith("Refund issued") for o in out) == 1, out
    assert sum("only 0.00" in o for o in out) == 7
    assert payments.lookup("D1")["refunded"] == 100.0


def test_a_repeated_step_does_not_refund_or_email_twice():
    from app.tools import send_email

    payments.seed_orders([{"id": "D2", "customer": "d@example.com", "amount": 100.0, "days_ago": 1}])
    assert payments.refund("D2", 40.0, "a", "same-run").startswith("Refund issued")
    assert payments.refund("D2", 40.0, "a", "same-run").startswith("Refund issued")
    assert payments.lookup("D2")["refunded"] == 40.0
    assert payments.refund("D2", float("nan"), "a", "r").startswith("The refund amount")
    mail = {"to": "a@example.com", "subject": "s", "body": "b"}
    for _ in range(2):
        send_email.invoke(mail, {"configurable": {"thread_id": "mail-run"}})
    with SessionLocal() as s:
        assert s.scalar(select(func.count()).select_from(OutboxEmail).where(OutboxEmail.run_id == "mail-run")) == 1


def test_two_approvals_at_once_count_once(monkeypatch):
    monkeypatch.setattr("app.api._enqueue", lambda *a: None)
    rid = _new_run("t", status="waiting_human")
    with SessionLocal.begin() as s:
        e = Escalation(run_id=rid, kind="tool_approval", payload={"kind": "tool_approval"})
        s.add(e)
        s.flush()
        eid = e.id
    gate, codes = threading.Barrier(6), []

    def go():
        gate.wait()
        codes.append(client.post(f"/escalations/{eid}/resolve", json={"approved": True}).status_code)
    threads = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [200] + [409] * 5


# ---------------------------------------------------------------- crash recovery
class Crash(BaseException):
    """The process dies: nothing may catch this and tidy up."""


def _crash_in(monkeypatch, fn_name, after=False):
    from app import payments as p
    real = getattr(p, fn_name)

    def boom(*a, **k):
        if after:
            real(*a, **k)
        raise Crash
    monkeypatch.setattr(p, fn_name, boom)


@pytest.mark.parametrize("paid_before_crash", [False, True])
def test_crash_during_an_approved_refund_continues_and_pays_once(monkeypatch, paid_before_crash):
    oid = f"C{100 + paid_before_crash}"
    payments.seed_orders([{"id": oid, "customer": "c@example.com", "amount": 50.0, "days_ago": 1}])
    rid = _new_run(f"Order {oid} arrived broken. Refund it in full.")
    assert runner.start_run(rid) == "waiting_human"
    assert runner.resume_run(rid, {"answer": "Approved."}) == "waiting_human"
    with SessionLocal.begin() as s:  # what the API stores when the human clicks Approve
        e = s.scalars(select(Escalation).where(Escalation.run_id == rid, Escalation.status == "pending")).one()
        e.status, e.response = "resolved", {"approved": True, "note": ""}
    with monkeypatch.context() as m:
        _crash_in(m, "refund", after=paid_before_crash)
        with pytest.raises(Crash):
            runner.resume_run(rid, {"approved": True, "note": ""})
    assert _get(rid)["status"] == "running"                   # the bug: it used to stay like this forever
    assert runner.recover_run(rid) == "running"               # too fresh: someone may still be working on it
    _make_stale(rid)
    assert rid in runner.stale_runs()
    assert runner.recover_run(rid) == "completed"
    with SessionLocal() as s:
        assert [r.amount for r in s.scalars(select(Refund).where(Refund.run_id == rid))] == [50.0]
    assert "Refund issued: 50.00" in _get(rid)["final_answer"] and "refused" not in _get(rid)["final_answer"]


def test_recovery_never_reuses_an_older_approval():
    """Crash right after a new request was raised but before it was stored: the human must still be asked."""
    payments.seed_orders([{"id": "C200", "customer": "c@example.com", "amount": 50.0, "days_ago": 1}])
    rid = _new_run("Order C200 arrived broken. Refund it in full.")
    runner.start_run(rid)
    runner.resume_run(rid, {"answer": "Approved."})
    with SessionLocal.begin() as s:
        for e in s.scalars(select(Escalation).where(Escalation.run_id == rid)).all():
            if e.kind == "tool_approval":
                s.delete(e)  # never stored
            else:
                e.status, e.response = "resolved", {"answer": "Approved.", "approved": True}
    _make_stale(rid)
    assert runner.recover_run(rid) == "waiting_human"
    with SessionLocal() as s:
        assert not s.scalars(select(Refund).where(Refund.run_id == rid)).all()
        assert s.scalars(select(Escalation).where(Escalation.run_id == rid, Escalation.status == "pending")).one().kind == "tool_approval"


def test_runs_lost_before_they_started_are_picked_up():
    rid = _new_run("What is 20 + 22?")
    _make_stale(rid, "queued")
    assert rid in recover_stale_runs()
    for _ in range(100):
        if _get(rid)["status"] == "completed":
            break
        time.sleep(0.1)
    assert "42" in _get(rid)["final_answer"]


def test_recovery_gives_up_and_leaves_live_or_waiting_runs_alone():
    rid = _new_run("What is 1 + 1?")
    with SessionLocal.begin() as s:
        s.add_all([Event(run_id=rid, node="recovery", content="x") for _ in range(runner.MAX_RECOVERIES)])
    _make_stale(rid)
    assert runner.recover_run(rid) == "failed" and "interrupted" in _get(rid)["error"]
    waiting = _new_run("t")
    _make_stale(waiting, "waiting_human")
    live = _new_run("t")
    _make_stale(live)
    with runner._alive(live):
        assert not {waiting, live} & set(runner.stale_runs())
        assert runner.recover_run(live) == "running"
    _make_stale(live, "completed")


def test_the_same_queued_task_delivered_twice_runs_once():
    rid = _new_run("What is 2 + 3?")
    assert runner.start_run(rid) == "completed"
    n = len(_get(rid)["events"])
    assert runner.start_run(rid) == "completed" and len(_get(rid)["events"]) == n


def test_runs_that_start_together_open_the_storage_once(monkeypatch):
    from app import vector_memory

    opened = []

    class Slow:
        def __init__(self):
            opened.append(1)
            time.sleep(0.1)
    monkeypatch.setattr(vector_memory, "ChromaStore", Slow)
    monkeypatch.setattr(vector_memory, "SqlStore", Slow)
    vector_memory._open_store.cache_clear()
    try:
        threads = [threading.Thread(target=vector_memory._store) for _ in range(5)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(opened) == 1
    finally:
        vector_memory._open_store.cache_clear()


@pytest.mark.skipif(not settings.uses_postgres, reason="needs Postgres")
def test_runs_survive_a_database_that_closes_idle_connections():
    from sqlalchemy import text

    assert runner.start_run(_new_run("What is 3 + 4?")) == "completed"
    with SessionLocal.begin() as s:
        s.execute(text("select pg_terminate_backend(pid) from pg_stat_activity where pid <> pg_backend_pid() "
                       "and datname = current_database()"))
    assert runner.start_run(_new_run("What is 3 + 5?")) == "completed"


# ---------------------------------------------------------------- safe web access
@pytest.mark.parametrize("ip,ok", [
    ("93.184.216.34", True), ("2606:2800:220:1:248:1893:25c8:1946", True), ("127.0.0.1", False), ("10.0.0.5", False),
    ("192.168.1.1", False), ("172.16.0.1", False), ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("::1", False),
    ("fd00::1", False), ("fe80::1%eth0", False), ("::ffff:127.0.0.1", False), ("64:ff9b::a9fe:a9fe", False), ("2002:7f00:1::", False),
    ("224.0.0.1", False)])
def test_only_public_addresses(ip, ok):
    assert safe_http.is_public(ip) is ok


@pytest.mark.parametrize("url", [
    "http://localhost:8080/runs", "http://127.0.0.1/", "http://2130706433/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/",
    "file:///etc/passwd", "ftp://example.com/", "http://user:pw@example.com/", "not a url", "http://127.0.0.1:6379/"])
def test_private_addresses_are_refused(url):
    from app.tools import fetch_url

    assert fetch_url.invoke({"url": url}).startswith("Fetch failed")


@pytest.fixture
def web(monkeypatch):
    """A fake internet: names resolve to these addresses, and requests reach `handler`."""
    for var in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(var.upper(), raising=False)
    names = {"good.example": ["93.184.216.34"], "evil.example": ["10.0.0.5"], "mixed.example": ["93.184.216.34", "127.0.0.1"]}
    monkeypatch.setattr(safe_http, "_resolve", lambda host, port: names.get(host, [host]))


def test_page_is_read_from_the_checked_address(web):
    def handler(req):
        assert req.url.host == "93.184.216.34" and req.headers["host"] == "good.example"
        assert req.extensions["sni_hostname"] == "good.example"
        return httpx.Response(200, text="hello", headers={"content-type": "text/html; charset=utf-8"})
    assert safe_http.get_text("https://good.example/a", transport=httpx.MockTransport(handler)) == "hello"


@pytest.mark.parametrize("to", ["http://evil.example/", "http://169.254.169.254/", "http://mixed.example/", "file:///etc/passwd", "/loop"])
def test_redirects_are_checked_too(web, to):
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(302, headers={"location": to})
    with pytest.raises(safe_http.Blocked):
        safe_http.get_text("https://good.example/", transport=httpx.MockTransport(handler))
    assert set(seen) == {"93.184.216.34"}


def test_big_and_binary_pages(web):
    big = httpx.MockTransport(lambda r: httpx.Response(200, content=b"a" * 3_000_000, headers={"content-type": "text/plain"}))
    assert len(safe_http.get_text("https://good.example/", transport=big)) == safe_http.MAX_BYTES
    exe = httpx.MockTransport(lambda r: httpx.Response(200, content=b"MZ", headers={"content-type": "application/octet-stream"}))
    with pytest.raises(safe_http.Blocked):
        safe_http.get_text("https://good.example/", transport=exe)
