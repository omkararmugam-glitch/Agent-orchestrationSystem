import time

import streamlit as st

from uilib import api
from uilib.run_view import show_run
from uilib.ui import hero

hero("Run a task", "Describe what you need. Watch the team plan, delegate, use tools and review its answer live.")

EXAMPLES = {
    "🧮 Quick maths": "What is 15% of 2400? Show the calculation.",
    "🔎 Research": "Research the history of the Eiffel Tower and compute how old it is in 2026.",
    "📚 Papers": "Find two recent arXiv papers on multi-agent LLM orchestration and summarise them.",
    "✉️ Email (needs approval)": "Email a short summary of LangGraph to me@example.com",
    "💸 Refund (escalates)": "Issue a refund for order 991",
}

pick = st.pills("Try an example", list(EXAMPLES), selection_mode="single", key="example")
if pick and st.session_state.get("_last_example") != pick:
    st.session_state["task_text"] = EXAMPLES[pick]
    st.session_state["_last_example"] = pick

with st.form("new-task", border=True):
    task = st.text_area("Task", key="task_text", height=130,
                        placeholder="e.g. Compare the populations of Paris and Berlin and write a two-line summary.")
    c1, c2 = st.columns([1, 4], vertical_alignment="center")
    go = c1.form_submit_button("Run agents", type="primary", icon="▶️", use_container_width=True)
    c2.caption("Risky tasks (refunds, payments, deletes…) pause for your sign-off. "
               "Sensitive tools such as send_email wait for your approval.")
    if go:
        if not task.strip():
            st.warning("Write a task first.")
        else:
            last = st.session_state.get("_last_submit", ("", 0.0))
            if last[0] == task.strip() and time.time() - last[1] < 15:
                st.info("That task was just started. It's running below.", icon="⏳")
                st.stop()
            st.session_state["_last_submit"] = (task.strip(), time.time())
            try:
                run = api.post("/runs", {"task": task})
            except api.ApiError as e:  # e.g. the daily number of visitor runs is used up
                st.error(str(e))
                st.stop()
            st.session_state["selected_run"] = st.session_state["live_run"] = run["id"]
            st.toast(f"Run {run['id']} started", icon="🚀")

rid = st.session_state.get("live_run")
if rid:
    st.divider()
    show_run(rid, key="live")
