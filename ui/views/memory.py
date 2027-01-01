import streamlit as st

from uilib import api
from uilib.ui import ago, hero

KIND = {"lesson": ("💡", "Lesson", "violet"), "manual": ("📌", "Taught by you", "blue"),
        "fact": ("📗", "Fact", "green"), "run_summary": ("🗂️", "Run summary", "gray")}
PLURAL = {"lesson": "Lessons", "manual": "Taught by you", "fact": "Facts", "run_summary": "Run summaries"}

hero("Long-term memory", "What the agents remember across runs (ChromaDB). Lessons are written by the "
     "reflector after each run; facts by the researcher; summaries by the finish step.")

stats = api.safe_get("/stats", {}) or {}
kinds = stats.get("memories", {})
cols = st.columns(len(KIND) + 1)
cols[0].metric("All memories", stats.get("memories_total", 0))
for col, (k, (icon, label, _)) in zip(cols[1:], KIND.items()):
    col.metric(f"{icon} {PLURAL[k]}", kinds.get(k, 0))

with st.expander("➕ Teach the agents a fact" + ("" if api.is_owner() else " (owner only)"), expanded=False):
    with st.form("addmem", clear_on_submit=True, border=False):
        new = st.text_area("Fact", height=70, placeholder="e.g. Our support email is help@example.com",
                           label_visibility="collapsed")
        if st.form_submit_button("Save to memory", type="primary", disabled=not api.is_owner()) and new.strip():
            api.post("/memories", {"text": new})
            st.toast("Saved.", icon="🧠")
            st.rerun()

q = st.text_input("Semantic search", placeholder="Search by meaning, e.g. 'Eiffel Tower age'",
                  label_visibility="collapsed")
filt = st.pills("Kind", list(KIND), selection_mode="multi", format_func=lambda k: f"{KIND[k][0]} {KIND[k][1]}",
                label_visibility="collapsed")

mems = api.safe_get("/memories", [], q=q or None) or []
if filt:
    mems = [m for m in mems if m.get("kind") in filt]
if not q:
    mems.sort(key=lambda m: m.get("created_at", ""), reverse=True)
st.caption(f"{len(mems)} {'matches (ranked by relevance + recency + importance)' if q else 'memories'}")

for m in mems:
    icon, label, color = KIND.get(m.get("kind", ""), ("•", m.get("kind", "memory"), "gray"))
    with st.container(border=True):
        a, b = st.columns([12, 1], vertical_alignment="top")
        with a:
            meta = [f":{color}-badge[{icon} {label}]", ago(m.get("created_at"))]
            if m.get("run_id"):
                meta.append(f"run `{m['run_id']}`")
            if "score" in m:
                meta.append(f"score **{m['score']:.2f}**")
            st.markdown(" · ".join(x for x in meta if x))
            st.markdown(m["text"])
        if b.button("🗑️", key=f"del-{m['id']}", help="Forget this memory", disabled=not api.is_owner()):
            api.delete(f"/memories/{m['id']}")
            st.toast("Forgotten.", icon="🗑️")
            st.rerun()
