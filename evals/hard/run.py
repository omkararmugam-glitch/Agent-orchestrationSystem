"""Runs the hard question set through the real agent graph and grades it with code (no AI judge).

    python -m evals.hard.run --set dev  --label dev-v1 --provider groq --fallback gemini --workers 4
    python -m evals.hard.run --set test --label v1     --provider groq --fallback gemini

Free quotas are small, so a run is resumable: every finished question is appended to
evals/results/hard-<label>.jsonl, and the same command later continues with the questions still missing. A question that
only failed because every free quota was used up is left pending, never scored. Any other failure counts as wrong.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
HUMAN = "No further information is available. Please continue with your best judgement."


def _share_quota(task_db: str, shared: str, load: bool) -> None:
    """Models that hit a quota in one question are skipped in the next ones too (one row per model)."""
    try:
        with sqlite3.connect(shared, timeout=30) as con:
            con.execute("create table if not exists blocked (model text primary key, until text)")
            con.execute("attach database ? as task", (task_db,))
            if load:
                con.execute("insert into task.model_calls (role, model, ok, blocked_until, created_at) "
                            "select 'shared', model, 0, until, datetime('now') from blocked where until > datetime('now')")
            else:
                con.execute("insert into blocked select model, max(blocked_until) from task.model_calls "
                            "where blocked_until > datetime('now') group by model "
                            "on conflict(model) do update set until = max(until, excluded.until)")
        con.close()
    except sqlite3.Error as e:
        print("quota sharing skipped:", e, file=sys.stderr)


def answer_one(job: tuple[dict, dict]) -> dict:
    question, opt = job
    data_dir = tempfile.mkdtemp(prefix="hard_")
    os.environ.update({"DATA_DIR": data_dir, "DATABASE_URL": "", "REDIS_URL": "", "CHROMA_HOST": "", "MEMORY_BACKEND": "sql",
                       "SUPERVISOR_PROVIDER": opt["provider"], "WORKER_PROVIDER": opt["provider"], "FALLBACK_PROVIDER": opt["fallback"]})
    for mod in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        del sys.modules[mod]
    t0 = time.time()
    row = {"id": question["id"], "source": question["source"], "category": question["category"], "gold": question["answer"]}
    task_db = os.path.join(data_dir, "app.db")
    try:
        from sqlalchemy import text

        from app import vector_memory
        from app.db import Escalation, Run, SessionLocal, init_db
        from app.payments import seed_orders
        from app.runner import resume_run, start_run

        init_db()
        _share_quota(task_db, opt["quota_db"], load=True)
        setup = question.get("setup", {})
        for m in setup.get("memories", []):
            vector_memory.remember(m, kind="manual")
        if setup.get("orders"):
            seed_orders(setup["orders"])
        with SessionLocal.begin() as s:
            r = Run(task=question["task"])
            s.add(r)
            s.flush()
            rid = r.id
        status, asked = start_run(rid), 0
        while status == "waiting_human" and asked < 6:
            asked += 1
            with SessionLocal.begin() as s:
                esc = s.query(Escalation).filter_by(run_id=rid, status="pending").first()
                kind, esc.status = esc.kind, "resolved"
            status = resume_run(rid, {"approved": False, "note": "Not approved."} if kind == "tool_approval" else {"answer": HUMAN})
        with SessionLocal() as s:
            run = s.get(Run, rid).to_dict(full=True)
            calls = s.execute(text("select model, ok, role from model_calls where run_id=:r"), {"r": rid}).all()
        final = run.get("final_answer") or ""
        row.update(status=run["status"], asked_human=asked, final_answer=final[-3000:], error=(run.get("error") or "")[:600],
                   llm_calls=sum(1 for c in calls if c[1]), models=dict(collections.Counter(c[0] for c in calls if c[1])),
                   roles=[f"{c[2]}:{c[0]}" for c in calls if c[1]],
                   trace=[f"{e['node']}: {e['content']}"[:1200] for e in run.get("events", [])][-40:])
        from evals.hard.grade import grade

        row["correct"], row["got"] = grade(question, final)
        row["got"] = row["got"][:300]
        low = row["error"].lower()
        row["pending"] = run["status"] == "failed" and any(k in low for k in ("quota", "429", "503", "unavailable", "timed out", "rate limit", "high demand"))
    except Exception as e:  # noqa: BLE001
        row.update(status="harness-error", correct=False, got="", error=f"{type(e).__name__}: {e}"[:600], pending=False)
    _share_quota(task_db, opt["quota_db"], load=False)
    row["seconds"] = round(time.time() - t0, 1)
    shutil.rmtree(data_dir, ignore_errors=True)
    return row


def strong_models_left(quota_db: str) -> bool:
    """False once every strong solver model has used up its daily quota (per-minute limits don't count)."""
    from app.config import settings
    from app.llm import label

    names = {label(*x.split(":", 1)) for x in settings.strong_solver_models}
    try:
        with sqlite3.connect(quota_db, timeout=30) as con:
            blocked = {m for (m,) in con.execute("select model from blocked where until > datetime('now', '+10 minutes')")}
        con.close()
    except sqlite3.Error:
        return True
    return bool(names - blocked)


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def report(rows: list[dict], total: int) -> str:
    def line(name, rs):
        ok = sum(r["correct"] for r in rs)
        return f"| {name} | {ok}/{len(rs)} | {100 * ok / max(1, len(rs)):.1f}% |"

    out = ["| Group | Correct | Accuracy |", "|---|---|---|", line("**All**", rows)]
    for key in ("source", "category"):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["source"], r[key])].append(r)
        out += [line(f"{s}" if key == "source" else f"{s}: {c}", rs) for (s, c), rs in sorted(groups.items())]
    done = [r for r in rows if r.get("llm_calls")]
    out.append(f"\nAnswered {len(rows)} of {total}. Average {sum(r['llm_calls'] for r in done) / max(1, len(done)):.1f} model requests "
               f"and {sum(r['seconds'] for r in done) / max(1, len(done)):.0f} s per question.")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", default="dev", choices=["dev", "dev-tools", "dev2", "test", "test2"])
    p.add_argument("--label", required=True)
    p.add_argument("--provider", default="offline")
    p.add_argument("--fallback", default="")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (the order is already random)")
    p.add_argument("--ids", default="", help="comma-separated question ids")
    p.add_argument("--minutes", type=float, default=0, help="stop starting new questions after this long")
    p.add_argument("--keep-strong", action="store_true",
                   help="stop starting questions once the strong models' daily quota is gone, so every question gets the full setup")
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args(argv)
    questions = load(HERE / f"{a.set}.jsonl")
    if a.ids:
        questions = [x for x in questions if x["id"] in set(a.ids.split(","))]
    if a.limit:
        questions = questions[:a.limit]
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"hard-{a.label}.jsonl"
    done = {r["id"]: r for r in load(out)}
    todo = [x for x in questions if x["id"] not in done]
    if todo and not a.report_only:
        opt = {"provider": a.provider, "fallback": a.fallback, "quota_db": os.path.join(tempfile.gettempdir(), "hard_eval_quota.db")}
        t0, pending_streak = time.time(), 0
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool, out.open("a") as f:
            def jobs():
                for x in todo:
                    if not (a.minutes and time.time() - t0 > a.minutes * 60) and pending_streak < 6 \
                            and not (a.keep_strong and not strong_models_left(opt["quota_db"])):
                        yield (x, opt)

            it, running = jobs(), []
            while True:
                while len(running) < a.workers and (j := next(it, None)):
                    running.append(pool.apply_async(answer_one, (j,)))
                if not running:
                    break
                ready = [r for r in running if r.ready()]
                if not ready:
                    time.sleep(0.3)
                    continue
                for r in ready:
                    running.remove(r)
                    row = r.get()
                    if row.pop("pending"):
                        pending_streak += 1
                        print(f"PENDING {row['id']} {row['error'][:200]}", flush=True)
                        continue
                    pending_streak = 0
                    done[row["id"]] = row
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{'ok   ' if row['correct'] else 'WRONG'} {row['id']} got={row['got'][:60]!r} gold={row['gold'][:60]!r} "
                          f"calls={row.get('llm_calls')} {row['seconds']}s {row['status']} {row.get('models')}", flush=True)
    from evals.hard.grade import grade

    rows = [done[x["id"]] for x in questions if x["id"] in done]
    for x, r in zip([x for x in questions if x["id"] in done], rows):  # always score with the current grader
        r["correct"], r["got"] = grade(x, r.get("final_answer") or "")
    print("\n" + report(rows, len(questions)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
