"""Solver route: two independent answers, a judge on disagreement, a hand-off to the team, and the Python sandbox."""
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import graph as g
from app import llm
from app.db import init_db
from app.sandbox import NO_OUTPUT, computes, run_code
from app.solver import JUDGE_RULE, SOLVER_PROMPT, final_line, same_answer, was_computed, without_tools

init_db()


class Script:
    """Hands out fixed replies per role and records which models were to be avoided."""

    def __init__(self, **replies):
        self.replies, self.calls = {k: list(v) for k, v in replies.items()}, []

    def __call__(self, role, tools, avoid):
        def reply(_messages):
            self.calls.append((role, bool(tools), list(avoid)))
            r = self.replies[role].pop(0)
            if isinstance(r, Exception):
                raise r
            m = r if isinstance(r, AIMessage) else AIMessage(content=r)
            m.response_metadata = {"model_name": f"{role}-model"}
            return m
        return RunnableLambda(reply)


def run(monkeypatch, task="What is 2+3?", **replies):
    script = Script(**replies)
    monkeypatch.setattr(g, "_solver_model", script)
    script.strong_roles = []
    monkeypatch.setattr(g, "_strong_solver_model", lambda role, *a: script.strong_roles.append(role) or script(role, *a))
    out = g.build_graph().invoke({"task": task}, {"configurable": {"thread_id": "t"}})
    return out, script


def test_agreeing_answers_finish_without_a_judge(monkeypatch):
    out, script = run(monkeypatch, solver=["It is five.\nFinal answer: 5"], verifier=["Final answer: 5.0"])
    assert out["final_answer"].endswith("Final answer: 5")
    assert [c[0] for c in script.calls] == ["solver", "verifier"]
    assert script.calls[1][2] == ["solver-model"]  # the second opinion avoids the first model


def test_disagreement_goes_to_the_judge(monkeypatch):
    out, script = run(monkeypatch, solver=["Final answer: 6"], verifier=["Final answer: 5"], judge=["Final answer: 5"])
    assert final_line(out["final_answer"]) == "5"
    assert [c[0] for c in script.calls] == ["solver", "verifier", "judge"]


def test_solver_runs_python_and_stops_after_two_successful_programs(monkeypatch):
    def call(i):
        return AIMessage(content="", tool_calls=[{"name": "run_python", "args": {"code": f"print({i}+2)"}, "id": f"c{i}"}])
    out, script = run(monkeypatch, solver=[call(1), call(2), "Final answer: 5"], verifier=["Final answer: 5"])
    assert script.calls[2][1] is False  # no tools offered any more: it has to answer
    assert any("run_python → 3" in str(m.content) for m in out["messages"])
    assert script.strong_roles == []  # a program checked it, so the scarce strong models are not spent
    assert script.calls[3][1] is True  # and the verifier can compute too


def test_answers_no_program_checked_get_the_strong_models(monkeypatch):
    _, script = run(monkeypatch, solver=["Final answer: A"], verifier=["Final answer: B"], judge=["Final answer: B"])
    assert script.strong_roles == ["verifier", "judge"]
    assert [c[1] for c in script.calls] == [True, False, False]  # one request each: no tools offered


def test_prompt_without_tools_does_not_mention_them():
    text = without_tools(SOLVER_PROMPT + JUDGE_RULE)
    assert "run_python" not in text and "multiple choice" in text and "Two solvers disagreed" in text


@pytest.mark.parametrize("code,real", [
    ("print('Kant: a good will')", False), ("o = {'A': 'x'}\nfor k, v in o.items():\n    print(f'{k}: {v}')", False),
    ("print('a' + 'b')", False), ("x = (", False), ("```python\nprint(3 * 1.9)\n```", True), ("print(sorted(['b', 'a']))", True),
    ("from itertools import permutations\nprint(list(permutations('ab')))", True)])
def test_only_real_computation_counts(code, real):
    assert computes(code) is real


def test_failed_programs_do_not_count_as_computed():
    assert was_computed(["run_python: 3"])
    assert not was_computed(["run_python: Error: x", f"run_python: {NO_OUTPUT}", "run_python (nothing computed): A", "web_search: 3"]) and not was_computed(None)


def test_solver_hands_over_to_the_team(monkeypatch):
    out, _ = run(monkeypatch, task="Find news about LangGraph", solver=["NEEDS_TEAM"])
    names = [m.name for m in out["messages"]]
    assert "planner" in names and "verifier" not in names and out["final_answer"]


def test_a_missing_second_opinion_keeps_the_first_answer(monkeypatch):
    out, _ = run(monkeypatch, solver=["Final answer: 5"], verifier=[RuntimeError("429 quota")])
    assert final_line(out["final_answer"]) == "5"


def test_action_tasks_skip_the_solver():
    assert g.entry_route({"task": "Email the summary to a@b.com"}) == "team"
    assert g.entry_route({"task": "Refund order A1001"}) == "team"
    assert g.entry_route({"task": "Today is 3 May. What date is it in 10 days?"}) == "solver"


@pytest.mark.parametrize("a,b,same", [
    ("(B)", "B", True), ("<C>", "C", True), ("<", "<", True), ("B) 12 m", "b", True), ("1,000", "1000", True), ("\\frac{1}{2}", "$\\dfrac{1}{2}$", True),
    ("12", "13", False), ("A", "B", False), ("", "", False), ("√3", "\\sqrt{3}", True)])
def test_same_answer(a, b, same):
    assert same_answer(f"Final answer: {a}", f"**Final answer:** {b}") is same


def test_sandbox_computes_but_cannot_touch_the_system(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret")
    assert run_code("sum(range(5))") == "10"
    assert run_code("from sympy import *\nprint(sqrt(8))") == "2*sqrt(2)"
    for bad in ("import os", "open('x')", "().__class__", "import json\njson.codecs.open('x')", "import subprocess",
                "import enum\nenum.bltns.eval('1')", "from sympy import sympify", "__import__('os')"):
        assert "not allowed" in run_code(bad), bad
    assert "MemoryError" in run_code("x = [0] * 10**10")


def test_second_opinion_prefers_another_model(monkeypatch):
    monkeypatch.setattr(llm.settings, "supervisor_provider", "groq")
    monkeypatch.setattr(llm.settings, "groq_api_key", "k")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "k")
    assert llm.solver_candidates()[0] == ("groq", "openai/gpt-oss-120b")
    second = llm.solver_candidates(["openai/gpt-oss-120b"])
    best = llm.solver_candidates(strong=True)
    assert best[0] == ("gemini", "gemini-4-helium") and llm.solver_candidates()[-1][1] == "gemini-3-flash-preview"
    assert set(best) == set(llm.solver_candidates())
    assert second[0][0] == "gemini" and second[-1] == ("groq", "openai/gpt-oss-120b")


def test_gemini_daily_quota_is_read_from_its_list_shaped_error():
    class Resp:
        text = json.dumps([{"error": {"code": 429, "message": "Generate content requests per day limit exceeded on Free Tier. "
                                                              "Please retry in 11h46m41.39s."}}])

    class Err(Exception):
        response = Resp()

    def boom(_):
        raise Err("Error code: 429")
    with pytest.raises(llm.ProviderError) as e:
        llm._with_details(RunnableLambda(boom)).invoke("x")
    assert "per day" in str(e.value) and llm.cooldown_seconds(str(e.value)) > 40000


def test_gemini_requests_carry_thought_signatures(monkeypatch):
    monkeypatch.setattr(llm.settings, "gemini_api_key", "k")
    m = llm._build("gemini", "solver", "gemini-3.5-flash-lite")
    call = {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "SIG"}}}
    m._create_chat_result({"model": "x", "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [call]}}]})
    msgs = [AIMessage(content="", tool_calls=[{"name": "run_python", "args": {}, "id": i}]) for i in ("c1", "other")]
    sent = [x["tool_calls"][0]["extra_content"]["google"]["thought_signature"] for x in m._get_request_payload(msgs)["messages"]]
    assert sent == ["SIG", llm.NO_SIGNATURE]


def test_required_last_line_is_restored():
    from app.solver import with_final_line

    task = "Sort these.\nEnd with:\nFinal answer: <words>"
    assert with_final_line("a b c", task, "Sorted.\nFinal answer: a b c").endswith("\n\nFinal answer: a b c")
    assert with_final_line("The total is 5.", task, "Final answer: 7") == "Final answer: The total is 5."
    assert with_final_line("a b c", "Sort these.", "x") == "a b c"


def test_comment_only_programs_end_the_tool_loop(monkeypatch):
    talk = AIMessage(content="", tool_calls=[{"name": "run_python", "args": {"code": "# let me think\n# option B"}, "id": "c"}])
    _, script = run(monkeypatch, solver=[talk, "Final answer: 5"], verifier=["Final answer: 5"])
    assert script.calls[1][1] is False


def test_timeouts_wait_like_quota_errors(monkeypatch):
    from datetime import datetime, timedelta, timezone

    n = []

    def flaky(_):
        n.append(1)
        if len(n) == 1:
            raise llm.ProviderError("OpenAITimeoutError: Request timed out.")
        return "ok"
    monkeypatch.setattr(llm, "blocked_models", lambda: {"m": datetime.now(timezone.utc) + timedelta(seconds=1)})
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm._invoke_waiting(RunnableLambda(flaky), "x", None) == "ok"


def test_linked_recall_follows_names(monkeypatch, tmp_path):
    from app import vector_memory as vm

    facts = ["Zara reports to Milo and works on the Falcon project.", "Milo approved an hourly rate of $41 for the Falcon project.",
             "Falcon overtime: hours above 35 are paid at 1.5 times the rate."]
    for f in facts:
        vm.remember(f, kind="manual")
    got = {h["text"] for h in vm.recall_linked("What is the total pay of Zara for 30 hours?")}
    assert set(facts) <= got


def test_lookup_order_takes_several_ids():
    from app.payments import seed_orders
    from app.tools import lookup_order

    seed_orders([{"id": "Z1", "customer": "a", "amount": 5, "days_ago": 1}, {"id": "Z2", "customer": "b", "amount": 7, "days_ago": 50}])
    out = lookup_order.invoke({"order_id": "Z1, Z2, Z9"})
    assert "amount 5.00" in out and "OUTSIDE" in out and "Z9 not found" in out


def test_human_is_not_asked_before_memory_is_searched():
    state = {"task": "Using long-term memory: what is the pay of Asha?", "evidence": []}
    assert g._memory_unsearched(state)
    assert not g._memory_unsearched({**state, "evidence": ["search_memory: none"]})
    assert not g._memory_unsearched({"task": "Refund order 1", "evidence": []})


def test_grader_mixed_numbers():
    pytest.importorskip("math_verify")
    from evals.hard.grade import grade

    q = {"kind": "math", "answer": "1\\frac{4}{5}"}
    for right in ("1 4/5", "9/5", "1.8", "$1\\frac{4}{5}$"):
        assert grade(q, f"Final answer: {right}")[0], right
    for wrong in ("4/5", "14/5", "1 3/5", "-1 4/5"):
        assert not grade(q, f"Final answer: {wrong}")[0], wrong
