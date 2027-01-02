"""Direct route for self-contained questions (maths, logic, exam questions, data in the prompt).

A full team run (plan, delegate, write, review) costs 5-10 requests and adds hand-offs where details get lost. For a
question that needs no outside action, this route is both cheaper and more accurate:

    solver ──► verifier ──(same answer)──► finish
      │            └──(different answers)──► judge ──► finish
      └─(needs research, memory, an action…)──► the full team (planner, supervisor, workers, critic)

  * solver and verifier answer independently, on DIFFERENT free models where possible, so they rarely share a mistake
    (self-consistency, Wang et al. 2022; multi-agent debate, Du et al. 2023);
  * each can run Python (program-aided reasoning, Gao et al. 2022);
  * the second answer normally comes from an everyday model. When no program could check the first one (exam knowledge,
    interpretation), it comes from the strongest free models instead: small models tend to share the same misconceptions;
  * only a disagreement costs a third opinion, from a judge that sees both solutions.
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.sandbox import NO_OUTPUT, ONLY_COMMENTS, computes

MAX_ROUNDS = 3

NEEDS_TEAM = "NEEDS_TEAM"
HANDOFF_RULE = f"""

First decide whether you can answer at all. If the task needs web or paper research, current information, long-term memory \
or something the user said before, an order or shop system, sending an email, a refund or another action, a long written \
document, or it is missing key information, then reply with only the word {NEEDS_TEAM}: a team with those tools takes over. \
Everything that is self-contained is yours, including exam questions about law, money or medicine."""

SOLVER_PROMPT = """You are an expert problem solver. Work out the correct answer to the task.

- Read the task twice. Note every condition, unit, and what exactly is asked (and the exact answer format it asks for).
- Use the run_python tool for anything that can be computed or checked: arithmetic, algebra (sympy), counting, dates, tables, \
simulations, running given code, sorting, brute-force search over all cases. Put the whole computation in one program and \
print the results. Do your thinking outside the code.
- Do not force code onto knowledge or interpretation questions: reason from the principles of the subject instead.
- For multiple choice, work out the answer first, then compare every option with it. If your result matches no option, find your \
mistake or the intended reading of the question. Always choose one option.
- For logic, use only what is stated, not what is usually true in the real world.
- Give exact values (fractions, roots, pi) unless the task asks for a decimal.

Finish with a short explanation. Then end with one line: "Final answer: <answer>", in the format the task asks for, \
with nothing after it."""

JUDGE_RULE = """

Two solvers disagreed on this task. Their solutions are given below the task. At least one is wrong, and both may be. First \
work out the answer yourself. Then find the exact step where the solutions differ and check it. Do not prefer a solution because it is longer or sounds more confident. In your reply, explain the answer to the \
user directly and do not mention the solvers."""

def without_tools(prompt: str) -> str:
    """The prompt for a call that offers no tools. Models return an empty reply when told to use a tool they don't have."""
    start, end = prompt.index("- Use the run_python tool"), prompt.index("- For multiple choice")
    return prompt[:start] + "- You have no tools here: reason from the principles of the subject.\n" + prompt[end:]


def was_computed(evidence: list[str] | None) -> bool:
    """True when a program really computed something for this task, so its answer doesn't rest on the model's memory alone."""
    return any(e.startswith("run_python: ") and "Error: " not in e and NO_OUTPUT not in e for e in evidence or [])


FINAL = re.compile(r"(?im)^[\s*_>#`]*final answer\s*[*_]*\s*:\s*[*_]*\s*(.+?)\s*$")


def final_line(text: str) -> str:
    hits = FINAL.findall(text or "")
    return hits[-1].strip().strip("*`").strip() if hits else ""


def with_final_line(draft: str, task: str, worker_text: str) -> str:
    """Supervisors sometimes drop a required last line when they copy the finished answer. Put it back, from the draft itself
    or from the worker's deliverable when both state the same answer."""
    if "final answer:" not in task.lower() or not draft.strip() or final_line(draft):
        return draft
    ans = final_line(worker_text)
    if ans and normalise(ans) and normalise(ans) in normalise(draft):
        return f"{draft.rstrip()}\n\nFinal answer: {ans}"
    return f"Final answer: {draft.strip()}" if "\n" not in draft.strip() else draft


def normalise(ans: str) -> str:
    s = ans.lower().strip().strip("$. ")
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    s = re.sub(r"\\frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = re.sub(r"\\(?:left|right|text|mathrm|,|!|;)", "", s)
    if m := re.match(r"<?\(?([a-j])\)?>?(?:[.):\s]|$)", s):
        return m.group(1)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"√\(?(\w+)\)?", r"sqrt\1", s)
    return re.sub(r"[\s{}$\\*`\"'°]|\^circ|degrees?", "", s)


def same_answer(a: str, b: str) -> bool:
    x, y = normalise(final_line(a)), normalise(final_line(b))
    if not x or not y:
        return False
    if x == y:
        return True
    try:
        return abs(float(x) - float(y)) <= 1e-9 * max(1.0, abs(float(x)))
    except ValueError:
        return False


def solve(role: str, prompt: str, task: str, make_model, avoid: list[str] | None = None,
          use_tools: bool = True) -> tuple[str, str, list[str], list[str]]:
    """(answer text, model that wrote it, tool-call log lines, evidence). `make_model(role, tools, avoid)` returns a runnable."""
    from app.graph import text_of
    from app.llm import tool_turns_as_text
    from app.tools import run_python

    system, history, log, evidence = SystemMessage(content=prompt if use_tools else without_tools(prompt)), [HumanMessage(content=task)], [], []
    text = used = ""
    successes, settled = 0, False
    for i in range(MAX_ROUNDS + 1):
        last = i == MAX_ROUNDS or settled
        messages = [system, *history]
        if last:
            messages = tool_turns_as_text(messages)  # providers reject tool calls in the history when no tools are offered
            messages.append(HumanMessage(content="No more tool calls. Give your best answer now, ending with the line "
                                                 "'Final answer: <answer>'."))
        reply = make_model(role, [run_python] if use_tools and not last else [], avoid or []).invoke(messages)
        used = str((getattr(reply, "response_metadata", None) or {}).get("model_name") or used)
        calls = getattr(reply, "tool_calls", None) or []
        if calls and not last:
            history.append(reply)
            for c in calls:
                if c["name"] == "run_python":
                    out = str(run_python.invoke(c["args"]))
                else:
                    out = f"Unknown tool {c['name']}. Only run_python exists."
                log += [f"calls {c['name']}({str(c['args'].get('code', c['args']))[:300]})", f"{c['name']} → {out[:600]}"]
                real = computes(str(c["args"].get("code", "")))
                evidence.append(f"{c['name']}{'' if real else ' (nothing computed)'}: {out[:3000]}")
                if out == ONLY_COMMENTS or not (real or out.startswith("Error")):
                    settled = True
                elif not out.startswith("Error"):
                    # Some models keep re-checking a finished computation. Two successful programs are enough: the verifier
                    # re-solves the task independently anyway, and every extra round costs a free request.
                    successes += 1
                    settled = settled or successes >= 2
                    out += "\n(If this settles the task, give your final answer now instead of checking it again.)"
                history.append(ToolMessage(content=out, tool_call_id=c["id"], name=c["name"]))
            continue
        text = text_of(reply)
        if final_line(text) or text.strip("*`. \n").endswith(NEEDS_TEAM):
            break
        # Empty or unfinished reply (small models do this): ask once more for the closing line.
        history += [AIMessage(content=text or "(no answer yet)"),
                    HumanMessage(content="Finish the task now. End with the line 'Final answer: <answer>'.")]
    return text, used, log, evidence


def disagreement(task: str, a: str, b: str) -> str:
    return f"{task}\n\n=== SOLUTION 1 ===\n{a[:3500]}\n\n=== SOLUTION 2 ===\n{b[:3500]}\n=== END ==="
