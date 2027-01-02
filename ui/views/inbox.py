import json

import streamlit as st

from uilib import api
from uilib.ui import ago, hero

hero("Human inbox", "The team pauses here when it needs your answer, sign-off, or approval for a sensitive tool.")

visitor = not api.is_owner()
if visitor:
    st.info("You can see the requests, but only the owner can answer them. Log in from the sidebar.", icon="🔒")

tab_p, tab_h = st.tabs(["Waiting for you", "History"])

with tab_p:
    pending = api.safe_get("/escalations", [], status="pending") or []
    if not pending:
        st.success("Nothing needs you right now. 🎉", icon="✅")
    for esc in pending:
        p = esc["payload"]
        with st.container(border=True):
            top, link = st.columns([5, 1], vertical_alignment="center")
            top.markdown(f"**{esc['task']}**  \n<span class='muted'>Run `{esc['run_id']}` · "
                         f"{ago(esc['created_at'])}</span>", unsafe_allow_html=True)
            if link.button("View run", key=f"view-{esc['id']}", use_container_width=True):
                st.session_state["selected_run"] = esc["run_id"]
                st.switch_page("views/runs.py")

            if esc["kind"] == "tool_approval":
                st.markdown(f"🔐 The **{p.get('worker', 'agent')}** wants to run a sensitive tool:")
                for c in p.get("calls", []):
                    if c.get("name") == "send_email":
                        a = c.get("args", {})
                        with st.container(border=True):
                            st.markdown(f"**To:** {a.get('to', '')}  \n**Subject:** {a.get('subject', '')}")
                            st.text(a.get("body", ""))
                    else:
                        st.code(f"{c.get('name')}({json.dumps(c.get('args', {}), indent=2)})", language="python")
                note = st.text_input("Note for the team (optional)", key=f"note-{esc['id']}")
                c1, c2, _ = st.columns([1, 1, 3])
                if c1.button("Approve", icon="✅", key=f"ok-{esc['id']}", type="primary", use_container_width=True, disabled=visitor):
                    api.post(f"/escalations/{esc['id']}/resolve", {"approved": True, "note": note})
                    st.toast("Approved. The run continues.", icon="✅")
                    st.rerun()
                if c2.button("Reject", icon="⛔", key=f"no-{esc['id']}", use_container_width=True, disabled=visitor):
                    api.post(f"/escalations/{esc['id']}/resolve", {"approved": False, "note": note})
                    st.toast("Rejected. The team will continue without it.", icon="⛔")
                    st.rerun()
            else:
                st.info(p.get("question", "Please advise."), icon="🧭")
                with st.form(f"ans-{esc['id']}", clear_on_submit=True, border=False):
                    ans = st.text_area("Your answer", height=90, key=f"ans-text-{esc['id']}")
                    q1, q2, q3, _ = st.columns([1, 1, 1, 2])
                    send = q1.form_submit_button("Send answer", type="primary", use_container_width=True, disabled=visitor)
                    yes = q2.form_submit_button("👍 Yes, go ahead", use_container_width=True, disabled=visitor)
                    no = q3.form_submit_button("👎 No, stop", use_container_width=True, disabled=visitor)
                    reply = ans.strip() if send else "Yes, go ahead." if yes else \
                        "No. Do not do it; stop and explain what you would have done." if no else ""
                    if (send or yes or no) and reply:
                        api.post(f"/escalations/{esc['id']}/resolve", {"answer": reply})
                        st.toast("Answer sent. The run continues.", icon="📨")
                        st.rerun()
                    elif send:
                        st.warning("Write an answer first.")

with tab_h:
    done = [e for e in (api.safe_get("/escalations", [], status="all") or []) if e["status"] != "pending"]
    if not done:
        st.caption("No resolved escalations yet.")
    for e in done:
        p, r = e["payload"], e.get("response") or {}
        if e["status"] == "superseded":
            what = p.get("question") or "Approve " + ", ".join(c.get("name", "?") for c in p.get("calls", []))
            ans = "↪ replaced by a newer request"
        elif e["kind"] == "tool_approval":
            what = "Approve " + ", ".join(c.get("name", "?") for c in p.get("calls", []))
            ans = ("✅ approved" if r.get("approved") else "⛔ rejected") + (f" — {r['note']}" if r.get("note") else "")
        else:
            what, ans = p.get("question", ""), r.get("answer", "")
        with st.container(border=True):
            st.markdown(f"**{what}**  \n➜ {ans}  \n<span class='muted'>{e['task'][:100]} · "
                        f"{ago(e.get('resolved_at'))}</span>", unsafe_allow_html=True)
