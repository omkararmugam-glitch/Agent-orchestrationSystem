"""LangGraph supervisor/worker graph with memory, planning, self-critique and human-in-the-loop escalation.

      recall (ChromaDB: facts + lessons, re-ranked by relevance/recency/importance)
        ├──► solver ──► verifier ──► (judge) ──► finish     self-contained questions, see app/solver.py
        ▼   (tasks that need tools, memory, research or actions)
      planner (Plan-and-Solve: short numbered plan)
        ▼
  ┌─► supervisor ──► researcher ⇄ researcher_tools ─┐
  │        │     ──► analyst    ⇄ analyst_tools    ─┤   (*_tools pause for human approval
  │        │     ──► writer     ⇄ writer_tools     ─┤    before sensitive tools run)
  │        │     ──► human  (interrupt: question)   │
  │        └────► critic (Self-Refine / LLM-as-judge) ── revise ──┘
  │                  └── pass ──► finish ──► END (saves summary + Reflexion lesson to memory)
  └─────────────────────────────────────────────────┘
See RESEARCH.md for the papers behind each step.
"""
from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.types import interrupt
from pydantic import ValidationError

from app import actions, vector_memory
from app.agents import WORKERS
from app.config import settings
from app.tools import ALL_TOOLS
from app.llm import build_chain, solver_candidates
from app.solver import (HANDOFF_RULE, JUDGE_PROMPT, NEEDS_TEAM, SOLVER_PROMPT, disagreement, final_line, same_answer, solve,
                        with_final_line)

MAX_TOOL_ROUNDS = 4  # each round is one request against a free quota


class State(TypedDict, total=False):
    task: str
    messages: Annotated[list[AnyMessage], add_messages]  # shared team transcript
    scratch: Annotated[list[AnyMessage], add_messages]   # current worker's private tool loop
    memories: list[str]
    next: str
    instructions: str
    question: str
    steps: int
    final_answer: str
    lessons: list[str]   # Reflexion-style lessons recalled from earlier runs
    plan: str            # Plan-and-Solve plan written before delegation starts
    draft: str           # answer proposed by the supervisor, awaiting the critic
    revisions: int       # how many times the critic sent the answer back
    difficulty: str      # "easy" | "hard", rated by the planner; drives model routing
    route: str           # "solve" (direct answer, double-checked) | "team"
    solution: str        # the solver's answer, compared with the verifier's
    solved_by: list[str]  # model ids that already answered, so the next opinion uses another one
    evidence: Annotated[list[str], operator.add]  # every tool result of the run, for the grounding check


# ------------------------------------------------------------------ helpers
OLD_MSG_CHARS = 500


def transcript(state: State, budget: int | None = None) -> str:
    """Shared team transcript. When it grows past the character budget, older entries are shortened
    and the most recent ones stay verbatim: long contexts hurt small models ("Lost in the Middle",
    Liu et al., 2023) and burn free-tier token quotas."""
    budget = budget or settings.transcript_char_budget
    entries = [f"[{getattr(m, 'name', None) or m.type}] {m.content}" for m in state.get("messages", [])]
    if not entries:
        return "(nothing yet)"
    total = sum(len(e) for e in entries)
    i = 0
    while total > budget and i < len(entries) - 2:  # never shorten the task or the latest two entries
        if i > 0 and len(entries[i]) > OLD_MSG_CHARS:
            total -= len(entries[i]) - OLD_MSG_CHARS
            entries[i] = entries[i][:OLD_MSG_CHARS] + " …[shortened]"
        i += 1
    return "\n\n".join(entries)


THINK = re.compile(r"<think>.*?</think>", re.S)


def text_of(reply) -> str:
    """Message text without reasoning-model <think> blocks (Qwen3, DeepSeek-R1 on Ollama)."""
    content = reply.content if isinstance(reply.content, str) else str(reply.content)
    return THINK.sub("", content).strip()


def _prepare(model, tools=None, json_mode: bool = False):
    if tools:
        return model.bind_tools(tools)
    if json_mode and settings.json_mode and getattr(model, "_llm_type", "") != "offline-rules":
        # Constrained JSON output (supported by Ollama, Groq, Cerebras, Gemini's OpenAI endpoint):
        # removes most "unparseable output" failures of small models.
        return model.bind(response_format={"type": "json_object"})
    return model


def _model(role: str, tools=None, json_mode: bool = False, tier: str | None = None):
    """The role's model, falling back across every free model and provider (see app/llm.py)."""
    return build_chain(role, lambda m: _prepare(m, tools, json_mode), tier)


def tier_for(role: str, state: dict) -> str | None:
    """Difficulty-aware routing (RouteLLM, Ong et al. 2024; FrugalGPT): spend the strongest free model
    where the reasoning is hard and save quota on easy steps. None = the role's default tier."""
    if not settings.routing_enabled:
        return None
    hard = state.get("difficulty") == "hard"
    if role in ("analyst", "writer", "critic"):
        return "strong" if hard else "light"
    if role == "reflector":
        return "light"
    return None


DIFFICULTY = re.compile(r"(?im)^\W*difficulty\W*:\W*(easy|hard)\b.*$")


def split_difficulty(plan: str) -> tuple[str, str]:
    """(plan without the DIFFICULTY line, 'easy' | 'hard'). Falls back to the plan's length."""
    m = DIFFICULTY.search(plan or "")
    steps = len(re.findall(r"(?m)^\s*\d+[.)]", plan or ""))
    level = m.group(1).lower() if m else ("hard" if steps >= 3 else "easy")
    return DIFFICULTY.sub("", plan or "").strip(), level


_DECODER = json.JSONDecoder()


def parse_json(text: str, key: str | None = None) -> dict[str, Any] | None:
    """First JSON object in the text (preferring one that has `key`). Small models often wrap JSON in
    prose or emit several objects, so a greedy regex is not enough."""
    text = THINK.sub("", text or "")
    first = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            d, _ = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            if key is None or key in d:
                return d
            first = first or d
    return first


def parse_verdict(text: str) -> dict[str, Any]:
    d = parse_json(text, "verdict") or {}
    verdict = str(d.get("verdict", "pass")).strip().lower()
    d["verdict"] = "revise" if verdict.startswith("revis") else "pass"
    return d


def parse_decision(text: str) -> dict[str, Any] | None:
    d = parse_json(text, "next")
    if d is None:
        return None
    m = re.match(r"[a-z_]+", str(d.get("next", "")).strip().lower())
    nxt = m.group(0) if m else ""
    if nxt == "finish":
        nxt = "FINISH"
    if nxt not in set(WORKERS) | {"human", "FINISH"}:
        return None
    d["next"] = nxt
    return d


SUPERVISOR_PROMPT = """You are the Supervisor of a multi-agent team. You never do the work yourself: you delegate.

Team members:
{workers}
- human: a human operator. Escalate to them when the request is ambiguous and missing key information, \
when it involves money, legal, medical, security or irreversible decisions that need sign-off, \
or when workers have failed twice at the same thing. Never ask the human to "review" or "verify" an \
ordinary answer: a critic checks every final answer automatically.

Relevant long-term memories from earlier runs:
{memories}

Lessons learned from earlier runs (apply them):
{lessons}

Plan for this task (follow it, adapt if the transcript shows it is wrong):
{plan}

Rules:
- Pick exactly ONE next step. Give clear, specific instructions to the worker.
- Don't repeat work already in the transcript. Usually: research/analyse first, then writer produces the deliverable.
- Simple tasks need few steps: a calculation needs only the analyst, then FINISH.
- If a worker reports that a tool failed or the information is not available, do NOT send them to try \
the same thing again. Either ask the human for the missing information, or have the writer answer with what \
is known and say clearly what is missing.
- When the task asks for an email to be sent, delegate to the writer and tell them to call send_email. \
Never ask the human to send it or to approve or review a draft email or action: sensitive tools such as send_email \
pause for the human's approval automatically. When a worker reports "Done (with the human's approval)", \
that action is complete: do not repeat it.
- Orders live only in the order system, which only operations can read and change. Send order lookups and refunds to \
operations, never to the researcher. A refund exists only when operations reports "Done": until then, nobody may write \
that it was processed.
- A number computed by a tool is more reliable than one stated by the critic or by yourself.
- If the critic asked for a revision, fix exactly those issues (usually by delegating to the right worker) \
before choosing FINISH again.
- When the user's task is fully answered, choose FINISH and put the complete final answer in final_answer. Keep to every \
format instruction in the task, such as a required last line, and copy numbers exactly as the workers reported them.

Reply with ONLY a JSON object, no other text:
{{"next": "<{choices}>", "reason": "<why>", "instructions": "<for the worker>", \
"question": "<only if next=human>", "final_answer": "<only if next=FINISH>"}}"""


PLANNER_PROMPT = """You are the Planner of a multi-agent team (Plan-and-Solve prompting).
Before any work starts, write a short numbered plan (2-5 steps) for the task. Each step names the team member \
who should do it and what they must produce. Use as few steps as the task needs. Include a human step only \
if the task involves money, legal, security or irreversible actions, or is missing key information; \
never add a human step just to review or verify the answer.

Team members:
{workers}
- human: a human operator, for missing information or sign-off on risky/irreversible actions.

Relevant long-term memories (already found, treat them as known facts):
{memories}

Lessons learned from earlier runs:
{lessons}

Facts that are missing here may still be in long-term memory, an order system or on the web: plan a worker step to look \
there before any human step.

Reply with the numbered plan only, then one last line: "DIFFICULTY: easy" if one or two simple steps answer \
the task, or "DIFFICULTY: hard" if it needs several dependent steps, careful multi-step reasoning or research."""

CRITIC_PROMPT = """You are the Critic of a multi-agent team (Self-Refine / LLM-as-a-judge).
Check the proposed final answer against the user's task and the team transcript. Look for: \
parts of the task left unanswered, claims not supported by the transcript, calculation mistakes, \
and a format that does not match what the user asked for. Any paper, author, URL or number that the \
researcher or analyst did not actually find is a fabrication: always ask for a revision then. \
Do not nitpick style. Numbers and dates printed by a tool (calculator, run_python, days_between, lookup_order) are \
correct computations: never overrule them with arithmetic in your head. If you think the wrong thing was computed, ask \
for a new tool run and say what should change, but do not supply a number yourself.

Judge the answer's format only against what the user's TASK asks for. Plain text or Markdown is fine unless \
the task itself asks for another format. The JSON rule below applies to YOUR reply, not to the answer.

Reply with ONLY a JSON object:
{"verdict": "pass" | "revise", "issues": "<what is wrong, empty if pass>", "suggestion": "<how to fix it>"}"""

REFLECTOR_PROMPT = """You are reviewing a finished multi-agent run (Reflexion). Write ONE short, reusable lesson \
(max 2 sentences) that would help the team do a similar task better or faster next time: which worker or \
tool helped, what was missing, what the critic or human had to correct. Start with "When". \
Do not restate the answer itself."""


# ------------------------------------------------------------------ grounding
URL = re.compile(r"https?://[^\s)\]>\"']+")
ARXIV_ID = re.compile(r"\b\d{4}\.\d{4,5}\b")
TITLE_LINE = re.compile(r"(?im)^\W*title\W*:\s*[\"'“‘]?(.+?)[\"'”’]?\s*$")
QUOTED = re.compile(r"[\"“]([^\"”\n]{20,200})[\"”]")
CITING = re.compile(r"(?i)\b(paper|arxiv|et al\.?|journal|proceedings|doi|preprint|published in|cited)\b")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def ungrounded_sources(answer: str, evidence: str) -> list[str]:
    """Sources cited in the answer (URLs, arXiv ids, paper titles) that never appeared in a tool result
    or the task. Citation-recall idea from ALCE (Gao et al., 2023, arXiv:2305.14627); deterministic, so it
    still works when the critic model itself is too small to notice an invented paper."""
    ev = _norm(evidence)
    raw_ev = evidence.lower()
    cited = {u.rstrip(".,;:") for u in URL.findall(answer)} | set(ARXIV_ID.findall(answer))
    cited |= {t.strip() for t in TITLE_LINE.findall(answer)}
    if CITING.search(answer):  # a quoted string is a cited title only when the answer cites literature
        cited |= {q.strip() for q in QUOTED.findall(answer) if "\\n" not in q and not q.rstrip().endswith(":")}
    missing = []
    for c in sorted(cited):
        found = c.lower() in raw_ev if c.startswith("http") or ARXIV_ID.fullmatch(c) else _norm(c) in ev
        if not found and len(_norm(c)) >= 6:
            missing.append(c)
    return missing


def _evidence_text(state: State) -> str:
    return state.get("task", "") + "\n" + "\n".join(state.get("evidence", []) or []) + "\n" + \
        "\n".join(state.get("memories", []) or [])


# ------------------------------------------------------------------ nodes
ASKS_MEMORY = re.compile(r"(?i)\b(memory|remember|told you)\b")


def recall_node(state: State) -> dict:
    asks_memory = bool(ASKS_MEMORY.search(state["task"]))
    hits = (vector_memory.recall_linked(state["task"], k=8, exclude_kinds={"lesson"}) if asks_memory
            else vector_memory.recall(state["task"], k=4, exclude_kinds={"lesson"}))
    lessons = vector_memory.recall(state["task"], k=3, kinds={"lesson"})
    return {"memories": [h["text"] for h in hits], "lessons": [h["text"] for h in lessons],
            "steps": 0, "revisions": 0, "plan": "", "draft": "", "route": "team",
            "messages": [HumanMessage(content=state["task"], name="user")]}


def _bullets(items: list[str] | None) -> str:
    return "\n".join(f"- {x}" for x in items or []) or "(none)"


def _workers_text() -> str:
    return "\n".join(f"- {w.name}: {w.description}" for w in WORKERS.values())


ACTION_WORDS = re.compile(r"(?i)\b(e-?mail|refund|long-term memory|remember that|arxiv|search the web|look up orders?)\b")


def entry_route(state: State) -> str:
    """Tasks that plainly ask for an action, memory or research skip the solver, which would only hand them over."""
    return "team" if ACTION_WORDS.search(state["task"]) else "solver"


def _solver_model(role: str, tools: list, avoid: list[str]):
    return build_chain(role, lambda m: _prepare(m, tools), cands=solver_candidates(avoid))


def _with_context(state: State) -> str:
    known = state.get("memories") or []
    return state["task"] + (f"\n\n(Background from earlier runs, often irrelevant:\n{_bullets(known)[:1500]})" if known else "")


def solver_node(state: State) -> dict:
    """Answers a self-contained question, or hands the task to the team. It has no tool that acts on the outside world,
    so a wrong choice here can never send, refund or delete anything."""
    try:
        tried: list[str] = []
        for _ in range(2):  # a model that ends without an answer gets replaced once
            text, used, log, ev = solve("solver", SOLVER_PROMPT + HANDOFF_RULE, _with_context(state), _solver_model, tried)
            if NEEDS_TEAM in text or final_line(text):
                break
            tried.append(used)
    except Exception as e:  # noqa: BLE001  (the team has its own models and fallbacks)
        return {"route": "team", "messages": [AIMessage(content=f"Solver unavailable, the team takes over: {e}"[:300], name="solver")]}
    if NEEDS_TEAM in text or not final_line(text):
        why = "This task needs the team" if NEEDS_TEAM in text else "No clear answer from the solver"
        return {"route": "team", "messages": [AIMessage(content=f"{why} → planner", name="solver")]}
    return {"route": "solve", "solution": text, "draft": text, "solved_by": [used], "evidence": ev,
            "messages": [AIMessage(content=x, name="solver") for x in [*log, text]]}


def verifier_node(state: State) -> dict:
    """Answers the task again from scratch on another model, without seeing the first solution."""
    first = state.get("solution", "")
    try:
        text, used, log, ev = solve("verifier", SOLVER_PROMPT, _with_context(state), _solver_model, state.get("solved_by"))
    except Exception as e:  # noqa: BLE001  (the first answer still stands if every other model is out of quota)
        if not final_line(first):
            raise
        return {"next": "agree", "messages": [AIMessage(content=f"No second opinion available: {e}"[:300], name="verifier")]}
    agree = same_answer(first, text)
    verdict = "Both answers agree." if agree else "The answers differ → judge."
    return {"next": "agree" if agree else "differ", "solved_by": [*state.get("solved_by", []), used], "evidence": ev,
            "draft": first if agree else text,
            "messages": [AIMessage(content=x, name="verifier") for x in [*log, f"{text}\n\n{verdict}"]]}


def judge_node(state: State) -> dict:
    first, second = state.get("solution", ""), state.get("draft", "")
    try:
        text, used, log, ev = solve("judge", JUDGE_PROMPT, disagreement(_with_context(state), first, second), _solver_model,
                                    state.get("solved_by"))
    except Exception as e:  # noqa: BLE001
        text, log, ev = "", [f"Judge unavailable: {e}"[:300]], []
    answer = text if final_line(text) else first if final_line(first) else second
    return {"draft": answer, "evidence": ev, "messages": [AIMessage(content=x, name="judge") for x in [*log, answer]]}


def planner_node(state: State) -> dict:
    prompt = [SystemMessage(content=PLANNER_PROMPT.format(workers=_workers_text(), lessons=_bullets(state.get("lessons")),
                                                           memories=_bullets(state.get("memories")))),
              HumanMessage(content=f"TASK: {state['task']}")]
    plan, level = split_difficulty(text_of(_model("planner").invoke(prompt)) or "(no plan)")
    return {"plan": plan, "difficulty": level,
            "messages": [AIMessage(content=f"Plan ({level}):\n{plan}", name="planner")]}


ABOUT_AN_ACTION = re.compile(r"(?i)\b(?:refund|e-?mail|send|approv|reject|confirm|proceed|authori[sz])")


def supervisor_node(state: State) -> dict:
    steps = state.get("steps", 0) + 1
    clear = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
    if steps > settings.max_supervisor_steps:
        q = (f"The team used its budget of {settings.max_supervisor_steps} steps without finishing. "
             "Should it stop with what it has, or how should it proceed?")
        return {"steps": 0, "next": "human", "question": q, "scratch": clear,
                "messages": [AIMessage(content=f"→ human: {q}", name="supervisor")]}

    system = SUPERVISOR_PROMPT.format(workers=_workers_text(), memories=_bullets(state.get("memories")),
                                      lessons=_bullets(state.get("lessons")), plan=state.get("plan") or "(no plan)",
                                      choices="|".join([*WORKERS, "human", "FINISH"]))
    no = actions.rejection_note(state.get("evidence"))
    prompt = [SystemMessage(content=system),
              HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\n"
                                   f"{no + chr(10) * 2 if no else ''}What next? JSON only.")]
    model = _model("supervisor", json_mode=True)
    if _needs_signoff(state):
        q = (f"This task may involve money, legal, security or an irreversible action: '{state['task']}'. "
             "Do you approve it, and are there any limits the team should follow?")
        return {"steps": steps, "next": "human", "question": q, "scratch": clear,
                "messages": [AIMessage(content=f"→ human: {q}  (reason: risk gate, sign-off before any work)",
                                       name="supervisor")]}
    past = _past_decisions(state)
    decision = None
    for _ in range(3):
        reply = model.invoke(prompt)
        decision = parse_decision(text_of(reply))
        if decision is None:
            prompt += [reply, HumanMessage(content="That was not valid JSON with a valid 'next'. Reply with the JSON object only.")]
            continue
        if decision["next"] == "human" and \
                sum(1 for d in past if d[0] == "human") >= settings.max_human_questions:
            prompt += [reply, HumanMessage(content="You have asked the human enough questions. Do not ask again: "
                                                   "have the writer answer with what is known, or FINISH.")]
            decision = None
            continue
        if decision["next"] == "human" and no and ABOUT_AN_ACTION.search(decision.get("question") or decision.get("instructions") or ""):
            prompt += [reply, HumanMessage(content=no + " Do whatever else the task needs, or FINISH.")]
            decision = None
            continue
        if decision["next"] == "human" and _memory_unsearched(state):
            prompt += [reply, HumanMessage(content="The task refers to long-term memory and nobody has searched it for the "
                                                   "missing facts yet. Send the researcher to search memory for them first.")]
            decision = None
            continue
        if _is_repeat(decision, past):
            prompt += [reply, HumanMessage(content="You already chose exactly this step earlier and it did not help. "
                                                   "Choose a different step (another worker, or FINISH with what the "
                                                   "team has, saying clearly what is missing).")]
            decision = None
            continue
        break
    if decision is None:
        decision = _fallback_decision(state)
    if decision["next"] in WORKERS and decision["next"] != "operations" and (order := _order_work_left(state)):
        decision = order

    nxt = decision["next"]
    update: dict = {"steps": steps, "next": nxt, "scratch": clear}
    if nxt == "FINISH":
        worker = next((str(m.content) for m in reversed(state.get("messages", [])) if getattr(m, "name", "") in WORKERS), "")
        update["draft"] = with_final_line(decision.get("final_answer") or "", state["task"], worker)
        note = "→ FINISH (proposed answer)"
    elif nxt == "human":
        update["question"] = decision.get("question") or decision.get("instructions") or "Please advise."
        note = f"→ human: {update['question']}"
    else:
        update["instructions"] = decision.get("instructions") or state["task"]
        note = f"→ {nxt}: {update['instructions']}"
    if decision.get("reason"):
        note += f"  (reason: {decision['reason']})"
    update["messages"] = [AIMessage(content=note, name="supervisor")]
    return update


def _needs_signoff(state: State) -> bool:
    """Deterministic guardrail: risky tasks get human sign-off before any work, even when a small
    supervisor model forgets the escalation rule."""
    if not settings.risk_keywords:
        return False
    low = state["task"].lower()
    if not any(re.search(rf"\b{re.escape(k)}", low) for k in settings.risk_keywords):
        return False
    return not any(getattr(m, "name", "") == "human_operator" for m in state.get("messages", []))


def _order_work_left(state: State) -> dict | None:
    """Deterministic guardrail: a refund task that names an order goes to operations before anyone writes about it. Small
    supervisor models sent it to the researcher, who took an unrelated web page for the order."""
    task, msgs = state["task"], state.get("messages", [])
    no = {key for tool, key, _ in actions.rejected(state.get("evidence"), final_only=True) if tool == "issue_refund"}
    ids = [oid for oid in actions.order_ids(task) if oid.lower() not in no]
    if not ids or not actions.asks_for("refund", task):
        return None
    if any(getattr(m, "name", "") == "human_operator" and actions.DECLINED.search(str(m.content)) for m in msgs):
        return None
    names = [getattr(m, "name", "") for m in msgs]
    flagged = max((i for i, m in enumerate(msgs) if names[i] == "critic" and str(m.content).startswith(actions.NOTE)
                    and "refund was issued" in str(m.content)), default=-1)
    asked = [i for i, n in enumerate(names) if n == "operations"]
    if asked and asked[-1] > flagged:  # operations already worked on it (since the critic's complaint, if there was one)
        return None
    return {"next": "operations", "reason": "orders are handled in the order system",
            "instructions": f"Look up order {', '.join(ids)} in the order system. Then do what the task asks: call issue_refund if "
                            "the policy allows it. Report exactly what happened."}


def _memory_unsearched(state: State) -> bool:
    """The task points at long-term memory, and no worker has called search_memory in this run."""
    return bool(ASKS_MEMORY.search(state["task"])) and not any(
        e.startswith("search_memory:") for e in state.get("evidence", []) or [])


def _past_decisions(state: State) -> list[tuple[str, str]]:
    """(next, instructions-or-question) for every earlier supervisor step, oldest first."""
    out = []
    for m in state.get("messages", []):
        if getattr(m, "name", "") == "supervisor":
            hit = re.match(r"→ (\w+): (.*?)(?:  \(reason: .*)?$", str(m.content), re.S)
            if hit:
                out.append((hit.group(1), hit.group(2).strip()))
    return out


def _is_repeat(decision: dict, past: list[tuple[str, str]]) -> bool:
    """Loop detection (MAST "step repetition"): the same delegation right after itself, a third time
    overall, or the same question to the human twice."""
    nxt = decision["next"]
    if nxt == "FINISH":
        return False
    text = (decision.get("question") or decision.get("instructions")) if nxt == "human" else decision.get("instructions")
    sig = (nxt, str(text or "").strip())
    if not sig[1]:
        return False
    n = past.count(sig)
    return (nxt == "human" and n >= 1) or (bool(past) and past[-1] == sig) or n >= 2


def _fallback_decision(state: State) -> dict:
    """Deterministic next step when the supervisor model keeps producing unusable output,
    instead of bothering the human with "how should the team proceed?"."""
    said = {getattr(m, "name", "") for m in state.get("messages", [])}
    if "writer" in said:
        return {"next": "FINISH", "reason": "supervisor output unusable; finishing with the writer's deliverable"}
    if said & {"researcher", "analyst", "operations"}:
        return {"next": "writer", "reason": "supervisor output unusable; asking the writer to wrap up",
                "instructions": "Write the final answer from the team's findings. Say clearly what is unknown."}
    return {"next": "researcher", "reason": "supervisor output unusable; starting with research",
            "instructions": state["task"]}


TEAM_TAG = re.compile(r"^\[(supervisor|planner|critic|researcher|analyst|operations|writer|human_operator|user)\]", re.M)


def _clean_worker_output(text: str) -> str:
    """Small models sometimes continue the team transcript and invent other members' turns."""
    m = TEAM_TAG.search(text)
    return (text[:m.start()] if m and m.start() > 0 else text).strip()


def tool_allowed(tool_name: str, task: str) -> bool:
    """Least privilege: only expose side-effecting tools when the task asks for that kind of action.
    (The human approval gate still applies on top.)"""
    low = task.lower()
    if tool_name == "send_email":
        return bool(re.search(r"\b(e-?mail|mail)\b", low))
    if tool_name == "delete_memory":
        return bool(re.search(r"\b(delete|forget|remove)\b", low)) and "memor" in low
    if tool_name == "issue_refund":
        return "refund" in low
    return True


OLD_TOOL_RESULT_CHARS = 800


def compact_scratch(scratch: list) -> list:
    """Shorten all but the latest tool result. Free tiers cap tokens per minute (Groq: 8K), so a
    research loop that re-sends every fetched page soon becomes a request too large to ever succeed."""
    last_tool = max((i for i, m in enumerate(scratch) if isinstance(m, ToolMessage)), default=-1)
    out = []
    for i, m in enumerate(scratch):
        if isinstance(m, ToolMessage) and i != last_tool and len(str(m.content)) > OLD_TOOL_RESULT_CHARS:
            m = m.model_copy(update={"content": str(m.content)[:OLD_TOOL_RESULT_CHARS] + " …[shortened]"})
        out.append(m)
    return out


def flatten_scratch(scratch: list) -> list:
    """The tool loop as one plain-text message. Used when tools are no longer offered: hosted APIs
    (e.g. Groq) reject a request that has tool calls in its history but no tools, and models that still
    see tool calls tend to call another one ("Tool choice is none, but model called a tool")."""
    lines = []
    for m in scratch:
        if isinstance(m, AIMessage) and m.tool_calls:
            lines += [f"- called {c['name']}({json.dumps(c['args'])[:300]})" for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            lines.append(f"  result: {str(m.content)[:1000]}")
        elif str(m.content).strip():
            lines.append(str(m.content)[:1500])
    if not lines:
        return []
    return [HumanMessage(content="Your tool work so far:\n" + "\n".join(lines) +
                         "\n\nYou have no more tool calls. Reply now with your result as plain text.")]


def make_worker_node(name: str):
    spec = WORKERS[name]

    def worker_node(state: State) -> dict:
        context = HumanMessage(content=(
            f"TASK: {state['task']}\n\nTEAM TRANSCRIPT SO FAR:\n{transcript(state)}\n\n"
            f"YOUR ASSIGNMENT ({name}): {state.get('instructions', '')}"))
        scratch = state.get("scratch", [])
        rounds = sum(1 for m in scratch if isinstance(m, AIMessage))
        allowed = [t for t in spec.tools if tool_allowed(t.name, state["task"])]
        system = SystemMessage(content=spec.system_prompt)
        text, error = "", None
        try:
            # Tools stay bound even after the round limit: hosted APIs (Groq) reject a reply that calls a tool
            # when none are offered, and reasoning models (gpt-oss) sometimes call one anyway.
            reply = _model(name, allowed or None, tier=tier_for(name, state)).invoke(
                [system, context, *compact_scratch(scratch)])
            if getattr(reply, "tool_calls", None) and rounds < MAX_TOOL_ROUNDS:
                return {"scratch": [reply]}
            text = _clean_worker_output(text_of(reply))
        except Exception as e:  # noqa: BLE001  (e.g. a provider rejecting a malformed tool call)
            error = e
        if not text:  # out of tool rounds, or an unusable reply: ask for plain text, without any tool context
            nudge = HumanMessage(content="Reply now with your result as plain text. Do not call any tools.")
            try:
                text = _clean_worker_output(text_of(
                    _model(name, tier=tier_for(name, state)).invoke([system, context, *flatten_scratch(scratch), nudge])))
            except Exception as e:  # noqa: BLE001
                if not any(isinstance(m, ToolMessage) for m in scratch):
                    raise error or e  # nothing to salvage (e.g. every free quota is used up): fail visibly
                text = ""
        if not text:  # empty reply: fall back to the last tool result so the work isn't lost
            last = next((m for m in reversed(scratch) if isinstance(m, ToolMessage)), None)
            text = f"(no summary) Last tool result: {str(last.content)[:1500]}" if last else "(no output)"
        looked_up = [str(m.content) for m in scratch if isinstance(m, ToolMessage) and m.name == "lookup_order"
                     and not str(m.content).startswith(("Duplicate", "Tool error"))]
        if looked_up:  # a small model may report only a number: the team needs the records themselves
            text += "\n\nOrder records:\n" + "\n".join(looked_up)[:3000]
        done = [f"{m.name} → {m.content}" for m in scratch if isinstance(m, ToolMessage)
                and m.name in settings.sensitive_tools
                and not str(m.content).startswith(("REJECTED", "Duplicate", "Already", f"{m.name} NOT", f"{m.name} failed"))]
        if done:  # make side effects explicit, so the supervisor doesn't ask for them again
            text += "\n\nDone (with the human's approval): " + "; ".join(d[:200] for d in done)
        if any(isinstance(m, ToolMessage) and "REJECTED by human operator" in str(m.content) for m in scratch) and \
                (no := actions.rejection_note(state.get("evidence"))):
            text += "\n\n" + no  # models reported a rejection as a system error, or as open
        return {"messages": [AIMessage(content=text, name=name)]}

    return worker_node


def already_sent(evidence: list[str]) -> set[str]:
    """Recipients that send_email already reached in this run (so a confused model can't send twice)."""
    return {m.group(1).lower() for e in evidence if (m := re.match(r"send_email: Email to (\S+) sent", e))}


MD_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.S)
MD_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
MD_BULLET = re.compile(r"(?m)^(\s*)[*+]\s+")
MD_CODE = re.compile(r"`([^`\n]+)`")
MD_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")


def to_plain_text(text: str) -> str:
    """Email bodies are plain text: drop Markdown markers that would show up as raw ** and #."""
    text = MD_BOLD.sub(r"\2", text)
    text = MD_HEADING.sub("", text)
    text = MD_BULLET.sub(r"\1- ", text)
    text = MD_CODE.sub(r"\1", text)
    text = MD_LINK.sub(r"\1 (\2)", text)
    return re.sub(r"(?<![*\w])\*(?!\s)([^*\n]+?)\*(?![*\w])", r"\1", text)


def clean_tool_call(call: dict) -> dict:
    """Repairs small slips of a model, so they don't cost the human an extra approval."""
    args = dict(call.get("args") or {})
    if call["name"] == "send_email":
        if "to" not in args:
            other = next((k for k in ("recipient", "recipient_email", "to_email", "email", "address") if args.get(k)), None)
            if other:
                args["to"] = args.pop(other)
        if isinstance(args.get("body"), str):
            args["body"] = to_plain_text(args["body"])
    if call["name"] == "issue_refund" and isinstance(args.get("amount"), str):
        try:
            args["amount"] = float(args["amount"].strip().lstrip("$€£").replace(",", ""))
        except ValueError:
            pass  # tool_call_problem explains it to the model
    return {**call, "args": args}


EMAIL_ADDRESS = re.compile(r"[^\s@,;<>]+@[^\s@,;<>]+\.[^\s@,;<>]+")


def _bad_arguments(call: dict) -> str | None:
    """Missing or malformed arguments of a sensitive tool: such a call can't work, so nobody should have to approve it."""
    if call["name"] not in settings.sensitive_tools or call["name"] not in ALL_TOOLS:
        return None
    try:
        ALL_TOOLS[call["name"]].tool_call_schema.model_validate(call.get("args") or {})
    except ValidationError as e:
        what = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg'].lower()}" for x in e.errors()[:4])
        return f"{call['name']} NOT done: wrong arguments ({what}). Call it again with all arguments. Do not ask the human about this."
    if call["name"] == "send_email" and not EMAIL_ADDRESS.search(str(call["args"]["to"])):
        return (f"send_email NOT done: '{call['args']['to']}' is not an email address. Call it again with the address from the task "
                "or the order records.")
    return None


CJK = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]")


def tool_call_problem(call: dict, run_id: str | None = None) -> str | None:
    """Problems found before a human is asked to approve a call: a refund the policy forbids (no point asking),
    or an email body the model cut off mid-sentence (seen with some free models, whose tool arguments stop
    at ~1,000 characters), so the human never has to approve half an email."""
    if call["name"] == "issue_refund":
        from app.payments import check_refund

        args = call.get("args", {})
        try:
            amount = float(str(args.get("amount", "")).replace("$", "").replace(",", ""))
        except ValueError:
            return "issue_refund NOT done: the amount is not a number. Call it again with a numeric amount."
        _, problem = check_refund(str(args.get("order_id", "")), amount, run_id)
        return f"issue_refund NOT done. {problem}" if problem else _bad_arguments(call)
    if bad := _bad_arguments(call):
        return bad
    if call["name"] != "send_email":
        return None
    body = str(call.get("args", {}).get("body", "")).rstrip()
    if not body:
        return "send_email failed: the body is empty. Call send_email again with the complete email."
    tail = body[-1]
    cut = (CJK.search(tail) and len(CJK.findall(body)) <= 2) or tail in "(,:;-–—[{/&" or \
        (len(body) > 600 and tail.isalpha() and not re.search(r"(?i)(regards|thanks|thank you|best|cheers|sincerely)"
                                                              r"[\s,!.]*\n?.{0,60}$", body[-120:], re.S))
    if cut:
        limit = max(400, min(700, len(body) - 200))
        return ("send_email NOT sent: the email body came through cut off mid-sentence (it ends with "
                f"\"{body[-40:]}\"), which happens when a long body is generated in one tool call. Call send_email "
                f"again with a complete but more concise body of about {limit} characters: one short sentence per "
                "point, plain text, ending with a sign-off. Do not ask the human about this.")
    return None


def make_tool_node(name: str):
    tools = {t.name: t for t in WORKERS[name].tools}

    def tool_node(state: State, config: RunnableConfig) -> dict:
        calls = [clean_tool_call(c) for c in state["scratch"][-1].tool_calls]
        run_id = ((config or {}).get("configurable") or {}).get("thread_id")
        broken = {c["id"]: problem for c in calls if (problem := tool_call_problem(c, run_id))}
        final = {(tool, key): what for tool, key, what in actions.rejected(state.get("evidence"), final_only=True)}
        for c in calls:
            if c["id"] not in broken and (what := final.get((c["name"], actions.target(c["name"], c["args"])))):
                broken[c["id"]] = (f"{c['name']} NOT done: REJECTED by human operator earlier in this run ({what}). That is final. "
                                   "Do not try again. Report that the human rejected it.")
        earlier = {}
        for m in state["scratch"][:-1]:
            if isinstance(m, AIMessage):
                for ec in m.tool_calls or []:
                    earlier[ec["id"]] = (ec["name"], json.dumps(clean_tool_call(ec)["args"], sort_keys=True))
        results = {m.tool_call_id: m.content for m in state["scratch"] if isinstance(m, ToolMessage)}
        seen = {sig: results.get(cid, "") for cid, sig in earlier.items()}
        # A call that was already made in this loop is skipped below, so the human isn't asked about it again.
        calls_ok = [c for c in calls if c["id"] not in broken
                    and (c["name"], json.dumps(c["args"], sort_keys=True)) not in seen]
        already = already_sent(state.get("evidence", []) or [])
        repeats = {c["id"] for c in calls_ok if c["name"] == "send_email" and str(c["args"].get("to", "")).lower() in already}
        sensitive = [c for c in calls_ok if c["name"] in settings.sensitive_tools and c["id"] not in repeats]
        approved, note = True, ""
        if sensitive:
            # Pauses the graph. Resumed with Command(resume={"approved": bool, "note": str}).
            decision = interrupt({
                "kind": "tool_approval", "worker": name,
                "calls": [{"name": c["name"], "args": c["args"]} for c in sensitive],
            }) or {}
            approved, note = bool(decision.get("approved")), decision.get("note", "")
        out = []
        for c in calls:
            sig = (c["name"], json.dumps(c["args"], sort_keys=True))
            if c["id"] in broken:
                out.append(ToolMessage(content=broken[c["id"]], tool_call_id=c["id"], name=c["name"]))
            elif c["id"] in repeats:
                out.append(ToolMessage(content=f"Already sent to {c['args'].get('to')} earlier in this run; not sent "
                                               "again. The email task is done.", tool_call_id=c["id"], name=c["name"]))
            elif sig in seen:
                out.append(ToolMessage(content=f"Duplicate call skipped: you already called {c['name']} with these "
                                               f"arguments. Result was: {str(seen[sig])[:800]}. Do not repeat it; "
                                               "try something different or finish with what you have.",
                                       tool_call_id=c["id"], name=c["name"]))
            elif c["name"] not in tools:
                out.append(ToolMessage(content=f"Unknown tool {c['name']}", tool_call_id=c["id"], name=c["name"]))
            elif c in sensitive and not approved:
                out.append(ToolMessage(content=f"REJECTED by human operator. {note}".strip(),
                                       tool_call_id=c["id"], name=c["name"]))
            else:
                try:
                    out.append(tools[c["name"]].invoke({**c, "type": "tool_call"}, config))
                except Exception as e:  # noqa: BLE001
                    out.append(ToolMessage(content=f"Tool error: {e}", tool_call_id=c["id"], name=c["name"]))
        evidence = [f"{m.name}: {str(m.content)[:3000]}" for m in out
                    if isinstance(m, ToolMessage) and not str(m.content).startswith(("Duplicate call", "REJECTED", "Already sent"))]
        if not approved:
            evidence += [actions.rejection(c["name"], c["args"], note) for c in sensitive]
        return {"scratch": out, "evidence": evidence}

    return tool_node


def human_node(state: State) -> dict:
    # Pauses the graph. Resumed with Command(resume={"answer": str}).
    reply = interrupt({"kind": "question", "question": state.get("question", "Please advise.")}) or {}
    answer = reply.get("answer") if isinstance(reply, dict) else str(reply)
    return {"messages": [HumanMessage(content=answer or "(no answer)", name="human_operator")], "question": ""}


def _draft_answer(state: State) -> str:
    answer = state.get("draft") or ""
    if not answer:
        worker_msgs = [m for m in state.get("messages", []) if getattr(m, "name", "") in WORKERS]
        answer = worker_msgs[-1].content if worker_msgs else "No answer produced."
    return answer


def critic_node(state: State) -> dict:
    answer = _draft_answer(state)
    missing = ungrounded_sources(answer, _evidence_text(state))
    if missing:
        note = ("Revision needed: the answer cites sources that no tool returned, so they may be invented: "
                + "; ".join(missing[:5]) + "\nSuggestion: remove them, or have the researcher find real sources. "
                "If research failed, say so honestly instead of citing anything.")
        return {"next": "revise", "revisions": state.get("revisions", 0) + 1,
                "messages": [AIMessage(content=note, name="critic")]}
    false_claims = actions.unbacked_actions(answer, state["task"], state.get("evidence"))
    if false_claims:
        note = actions.NOTE + "; ".join(false_claims) + "\nSuggestion: " + (
            actions.rejection_note(state.get("evidence"))
            or "have the right worker do it with their tool now, or say plainly that it was not done. If the task did not ask for "
               "it, just remove the claim.")
        return {"next": "revise", "revisions": state.get("revisions", 0) + 1,
                "messages": [AIMessage(content=note, name="critic")]}
    prompt = [SystemMessage(content=CRITIC_PROMPT),
              HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\n"
                                   f"{actions.rejection_note(state.get('evidence'))}\n\n"
                                   f"PROPOSED FINAL ANSWER:\n{answer}\n\n"
                                   "Your verdict as a JSON object only.")]
    try:
        verdict = parse_verdict(text_of(_model("critic", json_mode=True, tier=tier_for("critic", state)).invoke(prompt)))
    except Exception as e:  # noqa: BLE001  (a failing critic must never sink a finished run)
        verdict = {"verdict": "pass", "issues": f"critic unavailable: {e}"}
    if verdict["verdict"] == "revise":
        note = f"Revision needed: {verdict.get('issues', '')}".strip()
        if verdict.get("suggestion"):
            note += f"\nSuggestion: {verdict['suggestion']}"
        return {"next": "revise", "revisions": state.get("revisions", 0) + 1,
                "messages": [AIMessage(content=note, name="critic")]}
    return {"next": "pass", "messages": [AIMessage(content="Approved the final answer.", name="critic")]}


def finish_node(state: State, config: RunnableConfig) -> dict:
    answer = _draft_answer(state)
    missing = ungrounded_sources(answer, _evidence_text(state))
    answer = actions.corrected(answer, state["task"], state.get("evidence"))
    last_critic = next((m for m in reversed(state.get("messages", [])) if getattr(m, "name", "") == "critic"), None)
    if last_critic is not None and str(last_critic.content).startswith("Revision needed") and not missing \
            and not str(last_critic.content).startswith(actions.NOTE):
        # Revisions ran out while the critic still had concerns: tell the user instead of hiding them.
        issue = str(last_critic.content).removeprefix("Revision needed:").split("\nSuggestion:")[0].strip()
        answer += f"\n\n⚠ Reviewer's unresolved concern: {issue[:500]}"
    if missing:  # revisions ran out: be honest with the user rather than silently pass it on
        answer += ("\n\n⚠ Unverified: these sources did not come from any tool result and may be inaccurate: "
                   + "; ".join(missing[:5]))
    run_id = config.get("configurable", {}).get("thread_id")
    vector_memory.remember(f"Past task: {state['task']}\nOutcome: {answer[:1500]}", kind="run_summary", run_id=run_id)
    if settings.reflection_enabled and state.get("route") != "solve":  # nothing to learn about delegation there
        try:
            prompt = [SystemMessage(content=REFLECTOR_PROMPT),
                      HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\n"
                                           f"FINAL ANSWER:\n{answer[:2000]}")]
            lesson = text_of(_model("reflector", tier=tier_for("reflector", state)).invoke(prompt))
            if lesson:
                vector_memory.remember(lesson[:600], kind="lesson", run_id=run_id)
        except Exception:  # noqa: BLE001  (lessons are a bonus, never fail the run over one)
            pass
    return {"final_answer": answer}


# ------------------------------------------------------------------ routing
def route_supervisor(state: State) -> str:
    nxt = state.get("next", "FINISH")
    if nxt != "FINISH":
        return nxt
    if settings.critic_enabled and state.get("revisions", 0) < settings.max_revisions:
        return "critic"
    return "finish"


def route_critic(state: State) -> str:
    return "supervisor" if state.get("next") == "revise" else "finish"


def make_worker_router(name: str):
    def route(state: State) -> str:
        scratch = state.get("scratch", [])
        if scratch and isinstance(scratch[-1], AIMessage) and scratch[-1].tool_calls:
            return f"{name}_tools"
        return "supervisor"
    return route


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("recall", recall_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("human", human_node)
    g.add_node("critic", critic_node)
    g.add_node("finish", finish_node)
    if settings.planning_enabled:
        g.add_node("planner", planner_node)
    for name in WORKERS:
        g.add_node(name, make_worker_node(name))
        g.add_node(f"{name}_tools", make_tool_node(name))
        g.add_conditional_edges(name, make_worker_router(name), [f"{name}_tools", "supervisor"])
        g.add_edge(f"{name}_tools", name)
    g.add_edge(START, "recall")
    team_entry = "planner" if settings.planning_enabled else "supervisor"
    if settings.planning_enabled:
        g.add_edge("planner", "supervisor")
    if settings.solver_enabled:
        for name, node in (("solver", solver_node), ("verifier", verifier_node), ("judge", judge_node)):
            g.add_node(name, node)
        g.add_conditional_edges("recall", lambda s: team_entry if entry_route(s) == "team" else "solver", ["solver", team_entry])
        g.add_conditional_edges("solver", lambda s: "verifier" if s.get("route") == "solve" else team_entry, ["verifier", team_entry])
        g.add_conditional_edges("verifier", lambda s: "finish" if s.get("next") == "agree" else "judge", ["finish", "judge"])
        g.add_edge("judge", "finish")
    else:
        g.add_edge("recall", team_entry)
    g.add_conditional_edges("supervisor", route_supervisor, [*WORKERS, "human", "critic", "finish"])
    g.add_conditional_edges("critic", route_critic, ["supervisor", "finish"])
    g.add_edge("human", "supervisor")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
