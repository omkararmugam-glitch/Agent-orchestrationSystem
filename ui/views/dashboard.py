import streamlit as st

from uilib import api
from uilib.ui import AGENTS, ago, chips, hero, status_text

hero("Agent Orchestration System",
     "A supervisor plans, delegates to specialist agents, gets every answer reviewed by a critic, "
     "and asks you when it needs a human.")

stats = api.safe_get("/stats", {}) or {}
runs = stats.get("runs", {})
c = st.columns(5)
c[0].metric("Total runs", stats.get("runs_total", 0))
c[1].metric("Completed", runs.get("completed", 0))
c[2].metric("In progress", runs.get("running", 0) + runs.get("queued", 0))
c[3].metric("Waiting for you", stats.get("pending_escalations", 0))
c[4].metric("Memories", stats.get("memories_total", 0))

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("#### 🚀 Quick task")
    with st.form("quick", clear_on_submit=True, border=True):
        task = st.text_area("What should the team do?", height=90, label_visibility="collapsed",
                            placeholder="e.g. What is 15% of 2400, and explain the steps?")
        if st.form_submit_button("Run agents", type="primary", icon="▶️") and task.strip():
            try:
                run = api.post("/runs", {"task": task})
            except api.ApiError as e:
                st.error(str(e))
                st.stop()
            st.session_state["selected_run"] = st.session_state["live_run"] = run["id"]
            st.switch_page("views/new_task.py")

    st.markdown("#### 📜 Recent runs")
    recent = api.safe_get("/runs", [], limit=8) or []
    if not recent:
        st.info("No runs yet. Start one above.", icon="✨")
    for r in recent:
        with st.container(border=True):
            a, b, cc = st.columns([6, 2, 1.3], vertical_alignment="center")
            a.markdown(f"**{r['task'][:110]}**  \n<span class='muted'>{ago(r['created_at'])} · `{r['id']}`</span>",
                       unsafe_allow_html=True)
            b.markdown(status_text(r["status"]))
            if cc.button("Open", key=f"open-{r['id']}", use_container_width=True):
                st.session_state["selected_run"] = r["id"]
                st.switch_page("views/runs.py")

with right:
    st.markdown("#### 🧑‍🤝‍🧑 The team")
    info = api.system_info() or {}
    for w in ["solver", "planner", "supervisor", "researcher", "analyst", "operations", "writer", "critic"]:
        icon, label, color = AGENTS[w]
        spec = next((x for x in info.get("workers", []) if x["name"] == w), None)
        desc = spec["description"] if spec else {
            "solver": "Answers self-contained questions directly. A second model re-solves them, and a judge settles any disagreement.",
            "planner": "Writes a short numbered plan before any work starts.",
            "supervisor": "Routes each step to one agent, or asks the human.",
            "critic": "Checks the final answer and sends it back if something is wrong.",
        }[w]
        with st.container(border=True):
            st.markdown(f"<span style='color:{color};font-weight:700'>{icon} {label}</span>  \n"
                        f"<span class='muted'>{desc}</span>", unsafe_allow_html=True)
            if spec:
                st.markdown(chips(spec["tools"]), unsafe_allow_html=True)
    feats = info.get("features", {})
    if feats:
        st.caption("Features: " + " · ".join(f"{'✅' if v else '⛔'} {k.replace('_', ' ')}" for k, v in feats.items()))
