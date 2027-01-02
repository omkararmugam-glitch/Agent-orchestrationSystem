"""Run detail view, shared by the 'Run a task' and 'Runs' pages. Updates live while the run is active."""
from __future__ import annotations

import json

import streamlit as st

from uilib import api
from uilib.ui import ACTIVE, AGENTS, ago, duration, flow_dot, parse_events, pill, render_step, status_badge


def show_run(run_id: str, key: str = "rv") -> None:
    try:
        first = api.get(f"/runs/{run_id}")
    except api.ApiError as e:
        st.error(str(e))
        return
    every = "2s" if first["status"] in ACTIVE else None

    @st.fragment(run_every=every)
    def _live():
        try:
            run = api.get(f"/runs/{run_id}")
        except api.ApiError as e:
            st.error(str(e))
            return
        if every and run["status"] not in ACTIVE:
            st.rerun(scope="app")  # stop polling once the run settles
        _render(run, key)

    _live()


def _render(run: dict, key: str) -> None:
    tr = parse_events(run.get("events", []))
    status = run["status"]

    status_badge(status)
    st.markdown(f"### {run['task']}")
    meta, a1, a2 = st.columns([6, 1.3, 1.3], vertical_alignment="center")
    meta.caption(f"Run `{run['id']}` · started {ago(run['created_at'])} · "
                 f"{'running for' if status in ACTIVE else 'took'} {duration(run['created_at'], run['updated_at'])}")
    if a1.button("Rerun", icon="🔁", key=f"{key}-rerun", use_container_width=True, disabled=status in ACTIVE):
        try:
            new = api.post(f"/runs/{run['id']}/rerun")
        except api.ApiError as e:
            st.error(str(e))
            return
        st.session_state["selected_run"] = new["id"]
        if st.session_state.get("live_run") == run["id"]:
            st.session_state["live_run"] = new["id"]
        st.toast(f"Started run {new['id']}", icon="🚀")
        st.rerun(scope="app")
    if a2.button("Delete", icon="🗑️", key=f"{key}-del", use_container_width=True,
                 disabled=status in ACTIVE or not api.is_owner()):
        _confirm_delete(run["id"])

    if status == "waiting_human":
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.warning("The team paused and is waiting for you. Answer it in the Human inbox." if api.is_owner() else
                   "The team paused here: the owner has to approve this before it continues.", icon="🙋")
        if c2.button("Open inbox", type="primary", key=f"{key}-inbox", use_container_width=True):
            st.switch_page("views/inbox.py")
    elif status in ACTIVE:
        last = tr.steps[-1].agent if tr.steps else "queue"
        st.info(f"Working… currently at **{AGENTS.get(last, ('', last.title(), ''))[1]}**. "
                "This page updates by itself.", icon="⚙️")
    if run.get("error"):
        st.error(run["error"], icon="❌")

    used = run.get("models") or {}
    if used:
        parts = [f"`{name}` ×{u['calls']}" for name, u in sorted(used.items(), key=lambda kv: -kv[1]["calls"]) if u["calls"]]
        hit = [name for name, u in used.items() if u["errors"]]
        st.caption("🤖 Models used: " + (" · ".join(parts) or "none succeeded") +
                   (f"  \n⏳ Quota or errors on {', '.join(f'`{h}`' for h in hit)}; the team switched to the next "
                    "free model." if hit else ""))
    m = st.columns(5)
    workers_used = sum(1 for d in tr.decisions if d["next"] in ("researcher", "analyst", "operations", "writer"))
    m[0].metric("Steps", len(tr.decisions), help="Supervisor decisions")
    m[1].metric("Delegations", workers_used)
    m[2].metric("Tool calls", tr.tool_calls)
    revs = sum(not v["pass"] for v in tr.verdicts)
    m[3].metric("Critic reviews", len(tr.verdicts), delta=f"{revs} sent back" if revs else None, delta_color="off")
    answered = [e for e in run.get("escalations", []) if e.get("status") == "resolved"]
    approvals = sum(1 for e in answered if e.get("kind") == "tool_approval")
    m[4].metric("Human inputs", len(answered) or tr.human_turns,
                help="Answers and tool approvals you gave this run" + (f" ({approvals} approval"
                                                                        f"{'s' if approvals != 1 else ''})" if approvals else ""))

    t_ans, t_flow, t_time, t_review, t_raw = st.tabs(
        ["✨ Answer", "🕸️ Agent flow", "🧵 Timeline", "🗺️ Plan & review", "🧾 Raw"])

    with t_ans:
        if run.get("final_answer"):
            with st.container(key=f"answerbox-{key}"):
                st.markdown(run["final_answer"])
            st.download_button("Download answer (.md)", run["final_answer"], file_name=f"answer-{run['id']}.md",
                               icon="⬇️", key=f"{key}-dl")
        elif status in ACTIVE:
            st.caption("The answer appears here when the team finishes.")
        elif status == "waiting_human":
            st.caption("No answer yet: the run is waiting for a human.")
        else:
            st.caption("This run ended without an answer.")
        if tr.memories:
            with st.expander(f"🧠 {len(tr.memories)} memories recalled from earlier runs"):
                for mem in tr.memories:
                    st.caption(f"• {mem}")

    with t_flow:
        st.graphviz_chart(flow_dot(tr.path, status in ACTIVE, has_planner=bool(tr.plan)),
                          use_container_width=True)
        st.caption("Coloured boxes are the agents this run used; the bright outline is where it is now. "
                   "Numbers on arrows count repeated hand-offs.")
        if tr.path:
            st.markdown(" → ".join(pill(a) for a in tr.path if a in AGENTS), unsafe_allow_html=True)

    with t_time:
        agents_present = list(dict.fromkeys(s.agent for s in tr.steps))
        pick = st.pills("Show", agents_present, selection_mode="multi", default=agents_present,
                        format_func=lambda a: f"{AGENTS.get(a, ('🛠️', a, ''))[0]} {AGENTS.get(a, ('', a.title(), ''))[1]}",
                        key=f"{key}-filter")
        compact = st.toggle("Compact", value=False, key=f"{key}-compact")
        shown = [s for s in tr.steps if s.agent in (pick or [])]
        if not shown:
            st.caption("No steps yet." if not tr.steps else "No steps match the filter.")
        for s in shown:
            render_step(s, compact=compact)

    with t_review:
        left, right = st.columns(2)
        with left:
            st.markdown("#### 🗺️ Plan")
            st.markdown(tr.plan or "_No plan (planner disabled or not reached yet)._")
            st.markdown("#### 🧭 Supervisor decisions")
            if not tr.decisions:
                st.caption("None yet.")
            for i, d in enumerate(tr.decisions, 1):
                target = "🏁 FINISH" if d["next"] == "FINISH" else pill(d["next"])
                st.markdown(f"**{i}.** {target} {('— ' + d['instructions']) if d['instructions'] else ''}",
                            unsafe_allow_html=True)
                if d["reason"]:
                    st.caption(f"Why: {d['reason']}")
        with right:
            st.markdown("#### ⚖️ Critic verdicts")
            if not tr.verdicts:
                st.caption("The critic has not reviewed an answer yet.")
            for i, v in enumerate(tr.verdicts, 1):
                if v["pass"]:
                    st.success(f"Review {i}: approved", icon="✅")
                else:
                    st.warning(f"Review {i}: revision requested. {v['issues']}", icon="✏️")
                    if v["suggestion"]:
                        st.caption(f"Suggestion: {v['suggestion']}")
            esc = run.get("escalations", [])
            st.markdown("#### 🙋 Human escalations")
            if not esc:
                st.caption("None.")
            for e in esc:
                p = e["payload"]
                what = p.get("question") if e["kind"] == "question" else \
                    "Approve " + ", ".join(c.get("name", "?") for c in p.get("calls", []))
                resp = e.get("response") or {}
                answer = resp.get("answer") or ("approved" if resp.get("approved") else
                                                "rejected" if resp.get("approved") is False else "")
                st.markdown(f"- **{what}**  \n  {'➜ ' + answer if answer else '_pending_'}")

    with t_raw:
        st.download_button("Download run (.json)", json.dumps(run, indent=2), file_name=f"run-{run['id']}.json",
                           icon="⬇️", key=f"{key}-dljson")
        st.json(run, expanded=False)


@st.dialog("Delete this run?")
def _confirm_delete(run_id: str) -> None:
    st.write("This removes the run, its timeline and its escalations. Memories it saved stay.")
    c1, c2 = st.columns(2)
    if c1.button("Delete", type="primary", use_container_width=True):
        api.delete(f"/runs/{run_id}")
        for k in ("selected_run", "live_run"):
            if st.session_state.get(k) == run_id:
                st.session_state.pop(k)
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()
