import streamlit as st

from uilib import api
from uilib.ui import AGENTS, chips, hero

hero("System", "How the team is configured. Change these in your .env file and restart the backend.")

if not st.session_state.get("backend_online"):
    st.error(f"The backend at {api.API} is offline.", icon="🔌")
    st.markdown("""
**Start it locally**
```bash
pip install -r requirements.txt
cp .env.example .env          # add a free Groq key, or use SUPERVISOR_PROVIDER=offline
uvicorn app.api:app --port 8080
streamlit run ui/streamlit_app.py
```
Or run everything with `docker compose up --build`.""")
    st.stop()

api.system_info.clear()
info = api.system_info() or {}
m = info.get("models", {})
c = st.columns(3)
c[0].metric("Supervisor, planner, critic", m.get("supervisor", "?"))
c[1].metric("Workers", m.get("workers", "?"))
c[2].metric("Fallback chain", m.get("fallback", "none"))
if "offline" in (m.get("supervisor", "") + m.get("workers", "")):
    st.info("You're on the **offline** rule-based model (no AI). For real answers, set a free provider such "
            "as Groq (`GROQ_API_KEY`, free at console.groq.com) or a local Ollama model.", icon="💡")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### 🧪 Reasoning features")
    for k, v in info.get("features", {}).items():
        st.markdown(f"{'✅' if v else '⛔'} **{k.replace('_', ' ').title()}**")
    st.markdown("#### 📏 Limits")
    for k, v in info.get("limits", {}).items():
        st.markdown(f"- {k.replace('_', ' ')}: **{v}**")
    st.markdown("#### 🏗️ Infrastructure")
    st.markdown(f"- Queue: **{info.get('queue')}**\n- Database: **{info.get('db')}**\n"
                f"- Vector store: **{info.get('vector_store')}**\n- Embeddings: **{info.get('embeddings')}**")
with right:
    st.markdown("#### 🛡️ Guardrails")
    st.markdown("Tasks with these words need your sign-off before any work:")
    st.markdown(chips(info.get("risk_keywords", [])) or "_none_", unsafe_allow_html=True)
    st.markdown("Tools that wait for your approval:")
    st.markdown(chips(info.get("sensitive_tools", [])) or "_none_", unsafe_allow_html=True)
    st.markdown("#### 🧑‍🤝‍🧑 Workers and tools")
    for w in info.get("workers", []):
        icon, label, color = AGENTS.get(w["name"], ("🛠️", w["name"], "#64748B"))
        with st.container(border=True):
            st.markdown(f"<span style='color:{color};font-weight:700'>{icon} {label}</span>  \n"
                        f"<span class='muted'>{w['description']}</span>", unsafe_allow_html=True)
            st.markdown(chips(w["tools"]), unsafe_allow_html=True)
