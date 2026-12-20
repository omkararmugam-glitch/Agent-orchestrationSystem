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
    monkeypatch.setattr(graph_mod, "_model", lambda role, tools=None, **kw: _AlwaysRevise() if role == "critic" else real(role, tools, **kw))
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


# ---------------------------------------------------------------- fixes from the first real-model run
def test_parse_decision_tolerates_small_model_output():
    text = 'Sure! {"note": 1} then {"next": "Researcher: go", "instructions": "x"} and {"other": 2}'
    assert graph_mod.parse_decision(text)["next"] == "researcher"
    assert graph_mod.parse_decision('{"next": "nobody"}') is None


def test_side_effect_tools_only_when_task_asks():
    assert not graph_mod.tool_allowed("send_email", "What is 15% of 2400?")
    assert graph_mod.tool_allowed("send_email", "Email the report to bob@example.com")
    assert not graph_mod.tool_allowed("delete_memory", "Delete the customer database")
    assert graph_mod.tool_allowed("delete_memory", "Forget the memory about support hours")
    assert graph_mod.tool_allowed("calculator", "anything")


def test_worker_output_drops_invented_team_turns():
    out = graph_mod._clean_worker_output("Found nothing.\n\n[supervisor] → researcher: try again")
    assert out == "Found nothing."


def test_fallback_decision_never_asks_human():
    from langchain_core.messages import AIMessage as A
    base = {"task": "t", "messages": []}
    assert graph_mod._fallback_decision(base)["next"] == "researcher"
    assert graph_mod._fallback_decision({**base, "messages": [A(content="x", name="analyst")]})["next"] == "writer"
    assert graph_mod._fallback_decision({**base, "messages": [A(content="x", name="writer")]})["next"] == "FINISH"


def test_duplicate_tool_call_is_not_executed_twice():
    from langchain_core.messages import ToolMessage
    call = {"name": "calculator", "args": {"expression": "1+1"}, "id": "a", "type": "tool_call"}
    scratch = [AIMessage(content="", tool_calls=[call]), ToolMessage(content="2", tool_call_id="a", name="calculator"),
               AIMessage(content="", tool_calls=[{**call, "id": "b"}])]
    out = graph_mod.make_tool_node("analyst")({"scratch": scratch}, {})
    assert "Duplicate call skipped" in out["scratch"][0].content and "Result was: 2" in out["scratch"][0].content


def test_supervisor_loop_breaker(monkeypatch):
    replies = iter(['{"next": "researcher", "instructions": "find order 1234"}',
                    '{"next": "writer", "instructions": "answer with what is known"}'])

    class Fake:
        def invoke(self, _):
            return AIMessage(content=next(replies))
    monkeypatch.setattr(graph_mod, "_model", lambda role, tools=None, **kw: Fake())
    state = {"task": "look up order 1234", "steps": 1, "messages": [
        HumanMessage(content="look up order 1234", name="user"),
        AIMessage(content="→ researcher: find order 1234  (reason: r)", name="supervisor"),
        AIMessage(content="No order database available.", name="researcher")]}
    assert graph_mod.supervisor_node(state)["next"] == "writer"


def test_repeat_detection_covers_alternating_loops():
    past = [("writer", "draft"), ("human", "ok?"), ("writer", "draft"), ("human", "else?")]
    assert graph_mod._is_repeat({"next": "writer", "instructions": "draft"}, past)      # third time
    assert graph_mod._is_repeat({"next": "human", "question": "ok?"}, past)            # same question twice
    assert not graph_mod._is_repeat({"next": "analyst", "instructions": "draft"}, past)
    assert not graph_mod._is_repeat({"next": "FINISH"}, past)


def test_grounding_flags_invented_papers():
    evidence = "arxiv_search: ## Reflexion: Language Agents with Verbal Reinforcement Learning (2023-03-20)\nhttp://arxiv.org/abs/2303.11366v4"
    good = 'Title: "Reflexion: Language Agents with Verbal Reinforcement Learning"\nhttp://arxiv.org/abs/2303.11366v4'
    bad = 'Title: "Adaptive Learning in Large Language Models: A Survey"\nAuthors: Lee, H.'
    assert graph_mod.ungrounded_sources(good, evidence) == []
    assert graph_mod.ungrounded_sources(bad, evidence) == ["Adaptive Learning in Large Language Models: A Survey"]
    assert graph_mod.ungrounded_sources("The answer is 390.", evidence) == []


def test_critic_rejects_invented_source_without_calling_a_model(monkeypatch):
    monkeypatch.setattr(graph_mod, "_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM call")))
    state = {"task": "summarise a paper", "evidence": ["arxiv_search: arXiv search failed: 403"],
             "draft": "Here is a summary of https://example.org/fake-paper", "messages": []}
    out = graph_mod.critic_node(state)
    assert out["next"] == "revise" and "example.org/fake-paper" in out["messages"][0].content


def test_human_decision_without_question_does_not_crash():
    assert not graph_mod._is_repeat({"next": "human"}, [("writer", "x")])


def test_risk_gate_requires_signoff_once():
    task = "Issue a refund of 40 dollars for order 1234"
    assert graph_mod._needs_signoff({"task": task, "messages": []})
    assert not graph_mod._needs_signoff({"task": task, "messages": [HumanMessage(content="ok", name="human_operator")]})
    assert not graph_mod._needs_signoff({"task": "What is 2 + 2?", "messages": []})


def test_save_memory_refuses_failures():
    from app.tools import save_memory
    out = save_memory.invoke({"fact": "arXiv search failed with 403 Forbidden"})
    assert out.startswith("Not saved")


def test_human_question_cap(monkeypatch):
    replies = iter(['{"next": "human", "question": "new question?"}', '{"next": "writer", "instructions": "wrap up"}'])

    class Fake:
        def invoke(self, _):
            return AIMessage(content=next(replies))
    monkeypatch.setattr(graph_mod, "_model", lambda role, tools=None, **kw: Fake())
    monkeypatch.setattr(graph_mod.settings, "max_human_questions", 2)
    msgs = [HumanMessage(content="look up order 1234", name="user")]
    for q in ("a?", "b?"):
        msgs += [AIMessage(content=f"→ human: {q}", name="supervisor"), HumanMessage(content="yes", name="human_operator")]
    assert graph_mod.supervisor_node({"task": "look up order 1234", "steps": 1, "messages": msgs})["next"] == "writer"


def test_grounding_ignores_quotes_when_nothing_is_cited():
    from app.graph import ungrounded_sources

    calc = 'Steps: "Convert the percentage to a decimal first" then multiply. 15% of 2400 is 360.'
    assert ungrounded_sources(calc, "calculator: 360") == []
    paper = 'See the paper "Imaginary Agents Improve Everything Forever" (arXiv 2501.99999).'
    assert ungrounded_sources(paper, "")  # still flags invented papers


def test_flatten_scratch_drops_tool_call_structure():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from app.graph import flatten_scratch

    scratch = [AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "c1"}]),
               ToolMessage(content="4", tool_call_id="c1", name="calculator")]
    out = flatten_scratch(scratch)
    assert len(out) == 1 and isinstance(out[0], HumanMessage)
    assert "calculator" in out[0].content and "result: 4" in out[0].content
    assert flatten_scratch([]) == []


def test_free_model_pool_order(monkeypatch):
    from app import llm
    from app.config import settings

    monkeypatch.setattr(settings, "supervisor_provider", "groq")
    monkeypatch.setattr(settings, "worker_provider", "groq")
    monkeypatch.setattr(settings, "fallback_provider", "")
    monkeypatch.setattr(settings, "groq_api_key", "test-key")
    monkeypatch.setattr(settings, "groq_extra_models", ["qwen/qwen3.8-27b"])
    monkeypatch.setattr(settings, "cerebras_api_key", "c-key")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    sup = llm.candidates("supervisor")
    assert sup[:2] == [("groq", settings.groq_supervisor_model), ("groq", settings.groq_worker_model)]
    assert sup.index(("cerebras", settings.cerebras_supervisor_model)) < sup.index(("groq", "qwen/qwen3.8-27b"))
    assert ("cerebras", settings.cerebras_supervisor_model) in sup      # keyed providers join automatically
    assert not any(p == "gemini" for p, _ in sup)                       # no key, not used
    assert llm.candidates("analyst")[0] == ("groq", settings.groq_worker_model)
    assert [m.model_name for m in llm.get_fallback_models("supervisor")][0] == settings.groq_worker_model
    assert llm.candidates("supervisor")[-1] == ("groq", "qwen/qwen3.8-27b")   # extras go last


def test_offline_mode_never_calls_cloud_models(monkeypatch):
    from app import llm
    from app.config import settings

    monkeypatch.setattr(settings, "supervisor_provider", "offline")
    monkeypatch.setattr(settings, "worker_provider", "offline")
    monkeypatch.setattr(settings, "fallback_provider", "")
    monkeypatch.setattr(settings, "groq_api_key", "test-key")
    assert llm.candidates("supervisor") == [("offline", "rules")]


def test_quota_cooldown_parsing():
    from app.llm import QUOTA_HINT, cooldown_seconds

    assert cooldown_seconds("429 ... Please try again in 14m24s.") == 14 * 60 + 24
    assert cooldown_seconds("Rate limit ... try again in 2.5s") == 5.0
    assert cooldown_seconds("Rate limit ... try again in 1h2m3s") == 3723
    assert cooldown_seconds("quota exceeded for requests per day") == 3600
    assert QUOTA_HINT.search("Error code: 429 - Rate limit reached") and not QUOTA_HINT.search("400 bad request")


def test_blocked_model_moves_to_the_back_and_is_recorded(monkeypatch):
    from datetime import datetime, timedelta, timezone

    from langchain_core.messages import HumanMessage

    from app import llm
    from app.db import ModelCall, SessionLocal

    monkeypatch.setattr(llm, "candidates", lambda role: [("offline", "a"), ("offline", "b")])
    monkeypatch.setattr(llm, "label", lambda p, m: f"test · {m}")
    with SessionLocal.begin() as s:
        s.add(ModelCall(role="supervisor", model="test · a", ok=False, error="429",
                        blocked_until=datetime.now(timezone.utc) + timedelta(minutes=5)))
    assert "test · a" in llm.blocked_models()
    chain = llm.build_chain("reflector", lambda m: m)
    chain.invoke([HumanMessage(content="TASK: x\n\nTRANSCRIPT:\n[writer] y\n\nFINAL ANSWER:\ny")])
    with SessionLocal() as s:
        last = s.query(ModelCall).order_by(ModelCall.id.desc()).first()
    assert last.model == "test · b" and last.ok   # the unblocked model served the call



def test_already_sent_recipients_are_detected():
    from app.graph import already_sent

    ev = ["send_email: Email to Me@Example.com sent (demo: stored in the outbox). It is done; do not send it again.",
          "calculator: 4"]
    assert already_sent(ev) == {"me@example.com"}


def test_rate_limit_errors_are_explained():
    from app.runner import friendly_error

    class OpenAIRateLimitError(Exception):
        pass

    msg = friendly_error(OpenAIRateLimitError("Error code: 429 - Rate limit reached ... Please try again in 14m24s."))
    assert "quota is used up" in msg and "14m24s" in msg and "FALLBACK_PROVIDER" in msg
    assert friendly_error(ValueError("boom")) == "ValueError: boom"


def test_waits_for_per_minute_limits_but_not_daily_ones(monkeypatch):
    from datetime import datetime, timedelta, timezone

    import pytest
    from langchain_core.runnables import RunnableLambda

    from app import llm

    calls, slept = [], []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))

    def flaky(_):
        calls.append(1)
        if len(calls) < 2:
            raise RuntimeError("Error code: 429 - Rate limit reached ... requests per minute")
        return "ok"

    soon = {"groq · m": datetime.now(timezone.utc) + timedelta(seconds=20)}
    monkeypatch.setattr(llm, "blocked_models", lambda: soon)
    assert llm._invoke_waiting(RunnableLambda(flaky), "x", None) == "ok" and len(slept) == 1

    later = {"groq · m": datetime.now(timezone.utc) + timedelta(hours=3)}
    monkeypatch.setattr(llm, "blocked_models", lambda: later)
    calls.clear()
    with pytest.raises(RuntimeError):
        llm._invoke_waiting(RunnableLambda(flaky), "x", None)


def test_busy_provider_rests_for_a_minute():
    from datetime import datetime, timezone

    from app import llm
    from app.db import ModelCall, SessionLocal

    llm._record("critic", "gemini · busy-model", False, "Error code: 503 - model is experiencing high demand", None)
    with SessionLocal() as s:
        row = s.query(ModelCall).filter_by(model="gemini · busy-model").one()
    until = row.blocked_until if row.blocked_until.tzinfo else row.blocked_until.replace(tzinfo=timezone.utc)
    assert 30 < (until - datetime.now(timezone.utc)).total_seconds() <= 60


def test_gemini_gets_tool_history_as_text():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from app.llm import tool_turns_as_text

    msgs = [SystemMessage(content="sys"), HumanMessage(content="task"),
            AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}]),
            ToolMessage(content="42", tool_call_id="c1", name="calculator")]
    out = tool_turns_as_text(msgs)
    assert [type(m).__name__ for m in out] == ["SystemMessage", "HumanMessage", "HumanMessage"]
    assert "calculator" in out[-1].content and "42" in out[-1].content



def test_email_bodies_become_plain_text():
    from app.graph import to_plain_text

    md = "Hi,\n\n**What is LangGraph?**\n## Use cases\n* **Stateful graphs:** nodes and `edges`\n" \
         "See [docs](https://example.com/x).\n\nBest,\nTeam"
    out = to_plain_text(md)
    assert "**" not in out and "#" not in out and "`" not in out
    assert "What is LangGraph?" in out and "- Stateful graphs: nodes and edges" in out
    assert "docs (https://example.com/x)" in out


def test_cut_off_email_is_bounced_back_before_approval():
    from app.graph import tool_call_problem

    def call(body):
        return {"name": "send_email", "args": {"to": "a@b.c", "subject": "s", "body": body}, "id": "x"}

    long = "Hi,\n\n" + "LangGraph does many things well. " * 25
    assert tool_call_problem(call(long + "- Agentic RAG ("))
    assert tool_call_problem(call(long + "self-correction,讓"))
    assert tool_call_problem(call(long + "and multi agent workflows where"))
    assert tool_call_problem(call(""))
    assert tool_call_problem(call(long + "\n\nBest regards,\nYour AI Team")) is None
    assert tool_call_problem(call("Hi, here it is. Thanks!")) is None
    assert tool_call_problem({"name": "calculator", "args": {"expression": "1+"}, "id": "y"}) is None


def test_memories_are_not_duplicated():
    from app import vector_memory

    task = "Past task: Email a summary of Dedupe Widgets to x@example.com"
    vector_memory.remember(task + "\nOutcome: first", kind="run_summary", run_id="r1")
    vector_memory.remember(task + "\nOutcome: second", kind="run_summary", run_id="r2")
    vector_memory.remember("Dedupe Widgets are blue.", kind="fact")
    vector_memory.remember("Dedupe Widgets are blue.", kind="fact")
    stored = [m for m in vector_memory.list_memories(10000) if "Dedupe Widgets" in m["text"]]
    assert len(stored) == 2 and any("second" in m["text"] for m in stored)
    # recall also collapses copies stored before de-duplication existed
    vector_memory._collection().add(ids=["legacy1", "legacy2"], documents=[task + "\nOutcome: old"] * 2,
                                    metadatas=[{"kind": "run_summary", "created_at": "2026-01-01T00:00:00+00:00"}] * 2)
    hits = vector_memory.recall("Email a summary of Dedupe Widgets", k=5, max_distance=2.0)
    assert sum(h["text"].startswith(task) for h in hits) == 1
