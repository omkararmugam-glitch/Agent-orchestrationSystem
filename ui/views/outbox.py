import streamlit as st

from uilib import api
from uilib.ui import ago, hero

hero("Outbox", "Emails the agents sent after you approved them. This is a demo stub: nothing leaves the system.")

mails = api.safe_get("/outbox", []) or []
if not mails:
    st.info("No emails yet. Try a task like “Email a summary of LangGraph to me@example.com”.", icon="📭")
for o in mails:
    with st.container(border=True):
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.markdown(f"**{o['subject']}**  \n<span class='muted'>To {o['to']} · {ago(o['created_at'])}</span>",
                   unsafe_allow_html=True)
        if o.get("run_id") and b.button("View run", key=f"run-{o['id']}", use_container_width=True):
            st.session_state["selected_run"] = o["run_id"]
            st.switch_page("views/runs.py")
        with st.expander("Show email"):
            st.text(o["body"])
