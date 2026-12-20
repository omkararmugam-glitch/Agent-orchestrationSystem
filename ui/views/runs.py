import streamlit as st

from uilib import api
from uilib.run_view import show_run
from uilib.ui import STATUS, ago, status_text

st.title("📜 Runs")

runs = api.safe_get("/runs", [], limit=200) or []
if not runs:
    st.info("No runs yet. Start one from **Run a task**.", icon="✨")
    st.stop()

qp = st.query_params.get("run")
if qp and not st.session_state.get("selected_run"):
    st.session_state["selected_run"] = qp  # deep link: /runs?run=<id>

search = st.text_input("Search tasks", placeholder="Filter by words in the task…", label_visibility="collapsed")
statuses = st.pills("Status", list(STATUS), selection_mode="multi", format_func=status_text,
                    label_visibility="collapsed", key="status-filter")
shown = [r for r in runs if (not search or search.lower() in r["task"].lower())
         and (not statuses or r["status"] in statuses)]

left, right = st.columns([2, 5], gap="large")
with left:
    st.caption(f"{len(shown)} of {len(runs)} runs")
    sel = st.session_state.get("selected_run")
    if sel not in [r["id"] for r in runs]:
        sel = shown[0]["id"] if shown else None
        st.session_state["selected_run"] = sel
    with st.container(height=640, border=False):
        for r in shown:
            active = r["id"] == sel
            label = f"{status_text(r['status']).split(' ')[0]}  {r['task'][:60]}{'…' if len(r['task']) > 60 else ''}"
            if st.button(label, key=f"pick-{r['id']}", use_container_width=True,
                         type="primary" if active else "secondary", help=f"{r['id']} · {ago(r['created_at'])}"):
                st.session_state["selected_run"] = r["id"]
                st.query_params["run"] = r["id"]
                st.rerun()
if sel and st.query_params.get("run") != sel:
    st.query_params["run"] = sel
with right:
    if sel:
        show_run(sel, key="runs")
    else:
        st.caption("No run matches the filter.")
