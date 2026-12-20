import streamlit as st

from uilib import api
from uilib.ui import ago, hero

hero("Outbox", "What the agents actually did after you approved it: emails sent and refunds issued. "
               "Both are demo stubs: no email leaves the system and no real money moves.")

tab_mail, tab_refunds, tab_orders = st.tabs(["Emails", "Refunds", "Demo orders"])

with tab_mail:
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

with tab_refunds:
    refunds = api.safe_get("/refunds", []) or []
    if not refunds:
        st.info("No refunds yet. Try “Order A1001 arrived broken, refund it in full”.", icon="💸")
    for r in refunds:
        with st.container(border=True):
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.markdown(f"**{r['amount']:.2f} refunded on order {r['order_id']}**  \n"
                       f"<span class='muted'>{r['reason'] or 'no reason given'} · {ago(r['created_at'])}</span>",
                       unsafe_allow_html=True)
            if r.get("run_id") and b.button("View run", key=f"refund-run-{r['id']}", use_container_width=True):
                st.session_state["selected_run"] = r["run_id"]
                st.switch_page("views/runs.py")

with tab_orders:
    st.caption("The demo shop's orders. Refunds are allowed within the refund window (default 30 days).")
    orders = [o for o in (api.safe_get("/orders", []) or []) if o]
    if orders:
        st.dataframe([{"order": o["id"], "item": o["item"], "customer": o["customer"], "amount": o["amount"],
                       "days old": o["age_days"], "refunded": o["refunded"],
                       "refundable": "yes" if o["refundable"] else "no (too old)"} for o in orders],
                     hide_index=True, use_container_width=True)
