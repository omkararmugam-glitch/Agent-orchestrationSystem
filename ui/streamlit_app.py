"""Agent Orchestration System — Streamlit frontend.

Run:  streamlit run ui/streamlit_app.py      (API_URL defaults to http://localhost:8080)
"""
import streamlit as st

from uilib import api
from uilib.ui import inject_css

st.set_page_config(page_title="Agent Orchestration", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

try:
    me = api.get("/me")
    stats = api.get("/stats")
    online = True
except Exception as e:  # noqa: BLE001
    me, stats, online = {}, {}, False
    st.session_state["backend_error"] = f"{type(e).__name__}: {e}"
pending = stats.get("pending_escalations", 0)
st.session_state["backend_online"] = online
st.session_state["owner"] = me.get("owner", False)

pages = {
    "Workspace": [
        st.Page("views/dashboard.py", title="Dashboard", icon="🏠", default=True),
        st.Page("views/new_task.py", title="Run a task", icon="🚀"),
        st.Page("views/runs.py", title="Runs", icon="📜"),
        st.Page("views/inbox.py", title=f"Human inbox ({pending})" if pending else "Human inbox", icon="🙋"),
    ],
    "Knowledge": [
        st.Page("views/memory.py", title="Memory", icon="🧠"),
        st.Page("views/outbox.py", title="Outbox", icon="📤"),
    ],
    "Setup": [
        st.Page("views/system.py", title="System", icon="⚙️"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    if online:
        info = api.system_info() or {}
        models = info.get("models", {})
        if api.mode() == "embedded":
            st.markdown("🟢 **Agents running in this app**  \n<span class='muted'>built-in mode, no separate "
                        "backend</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"🟢 **Backend online**  \n<span class='muted'>{api.API}</span>", unsafe_allow_html=True)
        pool = api.models_info() or {}
        in_use = pool.get("in_use") or models.get("supervisor", "?")
        st.caption(f"Model in use: **{in_use}**  \nFree model pool: {pool.get('total', '?')} models")
        if pool.get("blocked"):
            st.warning(f"{pool['blocked']} of {pool['total']} free models hit their quota and are resting. "
                       "The team uses the others.", icon="⏳")
        if me.get("login_enabled") and me.get("owner"):
            st.markdown("🔓 **Logged in as owner**")
            if st.button("Log out", icon="🚪"):
                st.session_state.pop("password", None)
                st.rerun()
        elif me.get("login_enabled"):
            with st.expander("🔒 Owner login"):
                with st.form("login", border=False):
                    given = st.text_input("Password", type="password", label_visibility="collapsed", placeholder="Password")
                    if st.form_submit_button("Log in", use_container_width=True) and given:
                        if api.log_in(given):
                            st.rerun()
                        st.error("Wrong password.")
            st.caption("You're visiting: look around and start a run. Only the owner can approve or delete.")
        elif api.mode() == "embedded":
            st.warning("No password is set, so anyone with this link can approve actions. Add `APP_PASSWORD` in the "
                       "app's secrets.", icon="🔓")
        if pending and me.get("owner"):
            st.warning(f"{pending} run{'s' if pending != 1 else ''} waiting for you", icon="🙋")
    else:
        st.markdown(f"🔴 **Backend offline**  \n<span class='muted'>{api.API}</span>", unsafe_allow_html=True)
        st.caption("Start it with `uvicorn app.api:app --port 8080`.")
    st.caption("Free models only: Groq, Cerebras, Gemini, OpenRouter :free, Ollama.")

if not online and nav.title not in ("System",):
    st.error(f"The agent backend failed to start: {st.session_state.get('backend_error', 'unknown error')}",
             icon="🔌")
    if st.button("Retry", icon="🔄"):
        st.rerun()
    st.stop()

nav.run()
