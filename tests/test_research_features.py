"""Tests for the research-backed features: planning, critic loop, Reflexion lessons,
memory re-ranking, transcript compaction, free-provider guard and the arXiv tool."""
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app import graph as graph_mod
from app import vector_memory
from app.db import Run, SessionLocal, init_db
from app.runner import start_run

init_db()


def _new_run(task: str) -> str:
    with SessionLocal.begin() as s:
        r = Run(task=task)
        s.add(r)
        s.flush()
        return r.id


def _run(run_id):
    with SessionLocal() as s:
        return s.get(Run, run_id).to_dict(full=True)


def test_planner_and_critic_run_in_order():
    rid = _new_run("What is 7 * 6?")
    assert start_run(rid) == "completed"
    nodes = [e["node"] for e in _run(rid)["events"]]
    assert nodes.index("planner") < nodes.index("supervisor") < nodes.index("critic") < nodes.index("finish")
    assert "42" in _run(rid)["final_answer"]


def test_reflexion_lesson_is_saved_and_recalled():
    rid = _new_run("What is 9 * 9?")
    assert start_run(rid) == "completed"
    lessons = [m for m in vector_memory.list_memories(500) if m.get("kind") == "lesson" and m["run_id"] == rid]
    assert lessons and lessons[0]["text"].startswith("When")
    state = graph_mod.recall_node({"task": "What is 9 * 9?"})
    assert any("9 * 9" in lesson for lesson in state["lessons"])
    assert all(not m.startswith("When a task") for m in state["memories"])  # lessons kept separate


class _AlwaysRevise:
    def invoke(self, _):
        return AIMessage(content='{"verdict": "revise", "issues": "too short", "suggestion": "add detail"}')


def test_critic_revisions_are_bounded(monkeypatch):
    real = graph_mod._model
    monkeypatch.setattr(graph_mod, "_model", lambda role, tools=None: _AlwaysRevise() if role == "critic" else real(role, tools))
    monkeypatch.setattr(graph_mod.settings, "max_revisions", 2)
    g = graph_mod.build_graph()
    out = g.invoke({"task": "What is 2 + 2?"}, {"configurable": {"thread_id": "critic-test"}, "recursion_limit": 100})
    critic_msgs = [m for m in out["messages"] if getattr(m, "name", "") == "critic"]
    assert len(critic_msgs) == 2 and out["revisions"] == 2
    assert "4" in out["final_answer"]


def test_parse_helpers_handle_think_blocks():
    d = graph_mod.parse_decision('<think>maybe {"next": "x"}</think>{"next": "finish", "final_answer": "ok"}')
    assert d["next"] == "FINISH"
    assert graph_mod.parse_verdict("garbage")["verdict"] == "pass"
    assert graph_mod.parse_verdict('{"verdict": "Revise"}')["verdict"] == "revise"
    assert graph_mod.text_of(AIMessage(content="<think>hmm</think> Hello")) == "Hello"


def test_transcript_is_compacted_but_keeps_task_and_latest():
    msgs = [HumanMessage(content="TASK TEXT", name="user")] + [
        AIMessage(content=f"msg{i} " + "x" * 3000, name="researcher") for i in range(6)]
    t = graph_mod.transcript({"messages": msgs}, budget=5000)
    assert "TASK TEXT" in t and "[shortened]" in t
    assert t.endswith("x" * 3000)  # latest entry verbatim
    assert len(t) < 3000 * 6


def test_memory_score_prefers_recent_and_important():
    now = datetime.now(timezone.utc)
    old = (now - timedelta(days=120)).isoformat()
    new = now.isoformat()
    assert vector_memory.score(0.3, {"kind": "fact", "created_at": new}, now) > \
        vector_memory.score(0.3, {"kind": "fact", "created_at": old}, now)
    assert vector_memory.score(0.3, {"kind": "lesson", "created_at": new}, now) > \
        vector_memory.score(0.3, {"kind": "run_summary", "created_at": new}, now)
    # relevance still dominates
    assert vector_memory.score(0.1, {"kind": "run_summary", "created_at": old}, now) > \
        vector_memory.score(0.7, {"kind": "lesson", "created_at": new}, now)


def test_openrouter_only_free_models(monkeypatch):
    from app.llm import FREE_PROVIDERS, _build

    assert {"groq", "cerebras", "gemini", "openrouter", "ollama", "offline"} <= FREE_PROVIDERS
    monkeypatch.setattr(graph_mod.settings, "openrouter_api_key", "test")
    monkeypatch.setattr(graph_mod.settings, "openrouter_supervisor_model", "openai/gpt-5")
    with pytest.raises(ValueError, match="free"):
        _build("openrouter", "supervisor")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        _build("gemini", "supervisor")


def test_arxiv_feed_parser():
    from app.tools import parse_arxiv_feed

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2303.11366v4</id>
    <published>2023-03-20T22:48:45Z</published>
    <title>Reflexion: Language Agents with
      Verbal Reinforcement Learning</title>
    <summary>  Large language models are increasingly used ...  </summary>
    <author><name>Noah Shinn</name></author>
    <author><name>Federico Cassano</name></author>
  </entry>
</feed>"""
    [p] = parse_arxiv_feed(xml)
    assert p["title"] == "Reflexion: Language Agents with Verbal Reinforcement Learning"
    assert p["published"] == "2023-03-20" and p["authors"] == ["Noah Shinn", "Federico Cassano"]
    assert p["url"].endswith("2303.11366v4")
