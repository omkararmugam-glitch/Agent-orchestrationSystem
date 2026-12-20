"""Streamlit dashboard for the Agent Orchestration System."""
import os
import time

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8080").rstrip("/")
st.set_page_config(page_title="Agent Orchestration", page_icon="🤖", layout="wide")

STATUS_ICON = {"queued": "⏳", "running": "⚙️", "waiting_human": "🙋", "completed": "✅", "failed": "❌"}
NODE_ICON = {"recall": "🧠", "supervisor": "🧭", "researcher": "🔎", "analyst": "📊", "writer": "✍️",
             "human": "🙋", "finish": "🏁", "escalation": "🚨", "error": "❌"}


def api(method, path, **kw):
    try:
        r = httpx.request(method, API + path, timeout=30, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # noqa: BLE001
        st.error(f"API error on {path}: {e}")
        return None


health = api("GET", "/health") or {}
st.title("🤖 Agent Orchestration System")
st.caption(f"Supervisor: **{health.get('supervisor', '?')}** · Workers: **{health.get('workers', '?')}** · "
           f"Queue: **{health.get('queue', '?')}** · DB: **{health.get('db', '?')}** · free models only")

pending = api("GET", "/escalations") or []
tab_new, tab_runs, tab_inbox, tab_mem, tab_out = st.tabs(
    ["➕ New task", "📜 Runs", f"🙋 Human inbox ({len(pending)})", "🧠 Memory", "📤 Outbox"])

with tab_new:
    with st.form("new"):
        task = st.text_area("What should the team do?", height=120, placeholder=(
            "e.g. Research the history of the Eiffel Tower and compute how old it is in 2026"))
        if st.form_submit_button("Run agents", type="primary") and task.strip():
            run = api("POST", "/runs", json={"task": task})
            if run:
                st.session_state["selected_run"] = run["id"]
                st.success(f"Run {run['id']} queued. Open the Runs tab to watch it.")
    st.markdown("**Try:** `What is 15% of 2400?` · `Email a summary of LangGraph to me@example.com` "
                "(approval needed) · `Issue a refund for order 991` (escalates)")

with tab_runs:
    runs = api("GET", "/runs") or []
    if not runs:
        st.info("No runs yet.")
    else:
        ids = [r["id"] for r in runs]
        default = ids.index(st.session_state["selected_run"]) if st.session_state.get("selected_run") in ids else 0
        rid = st.selectbox("Run", ids, index=default, format_func=lambda i: next(
            f"{STATUS_ICON.get(r['status'], '')} {r['task'][:80]}  ({i})" for r in runs if r["id"] == i))
        run = api("GET", f"/runs/{rid}")
        if run:
            st.markdown(f"**Status:** {STATUS_ICON.get(run['status'], '')} `{run['status']}`")
            if run["status"] == "waiting_human":
                st.warning("This run is paused for a human. Answer it in the Human inbox tab.")
            if run.get("final_answer"):
                st.subheader("Final answer")
                st.markdown(run["final_answer"])
            if run.get("error"):
                st.error(run["error"])
            st.subheader("Timeline")
            for ev in run["events"]:
                with st.chat_message(ev["node"], avatar=NODE_ICON.get(ev["node"].split("_")[0], "🛠️")):
                    st.markdown(f"**{ev['node']}** · {ev['created_at'][11:19]}")
                    st.text(ev["content"])
            if run["status"] in ("queued", "running") and st.toggle("Auto-refresh", value=True):
                time.sleep(2)
                st.rerun()

with tab_inbox:
    if not pending:
        st.success("Nothing needs you right now.")
    for esc in pending:
        with st.container(border=True):
            st.markdown(f"**Run {esc['run_id']}** — {esc['task']}")
            p = esc["payload"]
            if esc["kind"] == "tool_approval":
                st.markdown(f"The **{p['worker']}** agent wants to run a sensitive tool:")
                for c in p["calls"]:
                    st.json({"tool": c["name"], "args": c["args"]})
                note = st.text_input("Note (optional)", key=f"note-{esc['id']}")
                c1, c2 = st.columns(2)
                if c1.button("✅ Approve", key=f"ok-{esc['id']}", type="primary"):
                    api("POST", f"/escalations/{esc['id']}/resolve", json={"approved": True, "note": note})
                    st.rerun()
                if c2.button("⛔ Reject", key=f"no-{esc['id']}"):
                    api("POST", f"/escalations/{esc['id']}/resolve", json={"approved": False, "note": note})
                    st.rerun()
            else:
                st.markdown(f"**Supervisor asks:** {p.get('question')}")
                ans = st.text_area("Your answer", key=f"ans-{esc['id']}")
                if st.button("Send answer", key=f"send-{esc['id']}", type="primary") and ans.strip():
                    api("POST", f"/escalations/{esc['id']}/resolve", json={"answer": ans})
                    st.rerun()

with tab_mem:
    q = st.text_input("Search long-term memory (ChromaDB)")
    mems = api("GET", "/memories", params={"q": q} if q else None) or []
    with st.form("addmem", clear_on_submit=True):
        new = st.text_input("Add a fact the agents should remember")
        if st.form_submit_button("Save") and new.strip():
            api("POST", "/memories", json={"text": new})
            st.rerun()
    for m in mems:
        c1, c2 = st.columns([10, 1])
        c1.markdown(f"`{m.get('kind', '')}` {m['text']}")
        if c2.button("🗑️", key=f"del-{m['id']}"):
            api("DELETE", f"/memories/{m['id']}")
            st.rerun()

with tab_out:
    st.caption("Emails agents 'sent' after human approval (demo outbox, nothing leaves the system).")
    for o in api("GET", "/outbox") or []:
        with st.expander(f"To {o['to']} — {o['subject']}"):
            st.text(o["body"])
