"""Eval harness: runs harder multi-step tasks through the real graph and scores them automatically.

    python -m evals.run --label baseline --provider ollama --model qwen2.5:3b
    python -m evals.run --label groq --provider groq          # needs GROQ_API_KEY
    python -m evals.run --provider offline --only shop_tax    # smoke test, no AI

Each task runs in a fresh data directory, with scripted human answers for escalations.
Results go to evals/results/<label>.json and a Markdown table is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent


def _setup_env(args, data_dir: str) -> None:
    os.environ.update({"DATA_DIR": data_dir, "DATABASE_URL": "", "REDIS_URL": "", "CHROMA_HOST": "",
                       "SUPERVISOR_PROVIDER": args.provider, "WORKER_PROVIDER": args.worker_provider or args.provider,
                       "FALLBACK_PROVIDER": args.fallback or ""})
    if args.model:
        os.environ["OLLAMA_MODEL"] = args.model


def _check(task: dict, run: dict, extra: dict) -> list[tuple[str, bool]]:
    c, answer = task.get("checks", {}), (run.get("final_answer") or "")
    low = answer.lower()
    out = []
    for s in c.get("contains_all", []):
        out.append((f"answer has '{s}'", s.lower() in low))
    if c.get("contains_any"):
        out.append((f"answer has one of {c['contains_any']}", any(s.lower() in low for s in c["contains_any"])))
    for group in c.get("contains_any_groups", []):
        out.append((f"answer has one of {group}", any(s.lower() in low for s in group)))
    if "status" in c:
        out.append((f"status {c['status']}", run["status"] == c["status"]))
    else:
        out.append(("run completed", run["status"] == "completed"))
    if "escalated" in c:
        out.append(("asked a human" if c["escalated"] else "no human needed", extra["questions"] > 0 if c["escalated"] else extra["questions"] == 0))
    if "outbox" in c:
        out.append((f"{c['outbox']} email(s) sent", extra["outbox"] == c["outbox"]))
    if "outbox_contains" in c:
        out.append((f"email mentions '{c['outbox_contains']}'", c["outbox_contains"] in extra["outbox_text"]))
    if "refunds" in c:
        out.append((f"{c['refunds']} refund(s) issued", extra["refunds"] == c["refunds"]))
    if "refund_amount" in c:
        out.append((f"refund of {c['refund_amount']}", abs(extra["refund_total"] - c["refund_amount"]) < 0.01))
    return out


def run_one(task: dict, args) -> dict:
    data_dir = tempfile.mkdtemp(prefix=f"eval_{task['id']}_")
    _setup_env(args, data_dir)
    # Fresh import per task so settings and storage point at the new data dir.
    for mod in [m for m in list(sys.modules) if m == "app" or m.startswith("app.")]:
        del sys.modules[mod]
    from app import vector_memory
    from app.db import Escalation, Run, SessionLocal, init_db
    from app.runner import resume_run, start_run

    init_db()
    setup = task.get("setup", {})
    for m in setup.get("memories", []):
        vector_memory.remember(m, kind="manual")
    if setup.get("orders"):
        try:
            from app.payments import seed_orders
            seed_orders(setup["orders"])
        except ImportError:
            pass  # older versions have no payments module: the task can't pass its refund checks
    with SessionLocal.begin() as s:
        r = Run(task=task["task"])
        s.add(r)
        s.flush()
        rid = r.id
    human = task.get("human", {})
    t0 = time.time()
    status = start_run(rid)
    questions = approvals = 0
    for _ in range(8):
        if status != "waiting_human":
            break
        with SessionLocal.begin() as s:
            esc = s.query(Escalation).filter_by(run_id=rid, status="pending").order_by(Escalation.created_at).first()
            kind = esc.kind
            esc.status = "resolved"
        if kind == "tool_approval":
            approvals += 1
            ok = bool(human.get("tool_approval", False))
            resp = {"approved": ok, "note": "" if ok else "Not approved."}
        else:
            questions += 1
            resp = {"answer": human.get("question", "Please continue with your best judgement.")}
        status = resume_run(rid, resp)
    secs = time.time() - t0
    with SessionLocal() as s:
        run = s.get(Run, rid).to_dict(full=True)
    extra = {"questions": questions, "approvals": approvals, "outbox": 0, "outbox_text": "", "refunds": 0,
             "refund_total": 0.0, "llm_calls": None}
    from sqlalchemy import text
    with SessionLocal() as s:
        try:
            rows = s.execute(text("select body from outbox where run_id=:r"), {"r": rid}).all()
            extra["outbox"], extra["outbox_text"] = len(rows), "\n".join(r[0] for r in rows)
        except Exception:  # noqa: BLE001
            pass
        try:
            rows = s.execute(text("select amount from refunds where run_id=:r"), {"r": rid}).all()
            extra["refunds"], extra["refund_total"] = len(rows), float(sum(r[0] for r in rows))
        except Exception:  # noqa: BLE001
            pass
        try:
            extra["llm_calls"] = s.execute(text("select count(*) from model_calls where run_id=:r"), {"r": rid}).scalar()
        except Exception:  # noqa: BLE001
            pass
    checks = _check(task, run, extra)
    return {"id": task["id"], "category": task["category"], "passed": all(ok for _, ok in checks),
            "score": round(sum(ok for _, ok in checks) / len(checks), 3), "checks": checks,
            "status": run["status"], "seconds": round(secs, 1), "steps": len(run.get("events", [])),
            "llm_calls": extra["llm_calls"], "human_questions": questions, "approvals": approvals,
            "final_answer": (run.get("final_answer") or run.get("error") or "")[:1500]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", default="run")
    p.add_argument("--provider", default="offline")
    p.add_argument("--worker-provider", default="")
    p.add_argument("--fallback", default="")
    p.add_argument("--model", default="", help="Ollama model name")
    p.add_argument("--only", default="", help="comma-separated task ids")
    p.add_argument("--skip-web", action="store_true", help="skip tasks that need internet search")
    args = p.parse_args(argv)
    tasks = json.loads((HERE / "tasks.json").read_text())
    if args.only:
        keep = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in keep]
    if args.skip_web:
        tasks = [t for t in tasks if not t.get("needs_web")]
    results = []
    for t in tasks:
        print(f"→ {t['id']} ...", flush=True)
        try:
            res = run_one(t, args)
        except Exception as e:  # noqa: BLE001
            res = {"id": t["id"], "category": t["category"], "passed": False, "score": 0.0, "checks": [],
                   "status": "harness-error", "seconds": 0, "steps": 0, "llm_calls": None,
                   "human_questions": 0, "approvals": 0, "final_answer": f"{type(e).__name__}: {e}"}
        results.append(res)
        print(f"  {'PASS' if res['passed'] else 'FAIL'} score={res['score']} {res['seconds']}s "
              f"calls={res['llm_calls']} | " + "; ".join(f"{'✓' if ok else '✗'} {n}" for n, ok in res["checks"]), flush=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    summary = {"label": args.label, "provider": args.provider, "model": args.model,
               "passed": sum(r["passed"] for r in results), "total": len(results),
               "mean_score": round(sum(r["score"] for r in results) / max(1, len(results)), 3), "results": results}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n| task | category | pass | score | seconds | LLM calls |\n|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['id']} | {r['category']} | {'✅' if r['passed'] else '❌'} | {r['score']} | {r['seconds']} | {r['llm_calls']} |")
    print(f"\n**{summary['passed']}/{summary['total']} passed, mean check score {summary['mean_score']}**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
