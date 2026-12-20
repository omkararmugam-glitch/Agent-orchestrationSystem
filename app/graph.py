"""LangGraph supervisor/worker graph with memory, planning, self-critique and human-in-the-loop escalation.

      recall (ChromaDB: facts + lessons, re-ranked by relevance/recency/importance)
        ▼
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
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.types import interrupt

from app import vector_memory
from app.agents import WORKERS
from app.config import settings
from app.llm import get_chat_model, get_fallback_models

MAX_TOOL_ROUNDS = 6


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


def _model(role: str, tools=None):
    model = get_chat_model(role)
    if tools:
        model = model.bind_tools(tools)
    fbs = get_fallback_models(role)
    if fbs:
        model = model.with_fallbacks([fb.bind_tools(tools) if tools else fb for fb in fbs])
    return model


def parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", THINK.sub("", text or ""), re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def parse_verdict(text: str) -> dict[str, Any]:
    d = parse_json(text) or {}
    verdict = str(d.get("verdict", "pass")).strip().lower()
    d["verdict"] = "revise" if verdict.startswith("revis") else "pass"
    return d


def parse_decision(text: str) -> dict[str, Any] | None:
    d = parse_json(text)
    if d is None:
        return None
    nxt = str(d.get("next", "")).strip()
    valid = set(WORKERS) | {"human", "FINISH"}
    if nxt.lower() == "finish":
        nxt = "FINISH"
    if nxt not in valid:
        return None
    d["next"] = nxt
    return d


SUPERVISOR_PROMPT = """You are the Supervisor of a multi-agent team. You never do the work yourself: you delegate.

Team members:
{workers}
- human: a human operator. Escalate to them when the request is ambiguous and missing key information, \
when it involves money, legal, medical, security or irreversible decisions that need sign-off, \
or when workers have failed twice at the same thing.

Relevant long-term memories from earlier runs:
{memories}

Lessons learned from earlier runs (apply them):
{lessons}

Plan for this task (follow it, adapt if the transcript shows it is wrong):
{plan}

Rules:
- Pick exactly ONE next step. Give clear, specific instructions to the worker.
- Don't repeat work already in the transcript. Usually: research/analyse first, then writer produces the deliverable.
- If the critic asked for a revision, fix exactly those issues (usually by delegating to the right worker) \
before choosing FINISH again.
- When the user's task is fully answered, choose FINISH and put the complete final answer in final_answer.

Reply with ONLY a JSON object, no other text:
{{"next": "<researcher|analyst|writer|human|FINISH>", "reason": "<why>", "instructions": "<for the worker>", \
"question": "<only if next=human>", "final_answer": "<only if next=FINISH>"}}"""


PLANNER_PROMPT = """You are the Planner of a multi-agent team (Plan-and-Solve prompting).
Before any work starts, write a short numbered plan (2-5 steps) for the task. Each step names the team member \
who should do it and what they must produce. Mention any step that needs human sign-off.

Team members:
{workers}
- human: a human operator, for missing information or sign-off on risky/irreversible actions.

Lessons learned from earlier runs:
{lessons}

Reply with the numbered plan only."""

CRITIC_PROMPT = """You are the Critic of a multi-agent team (Self-Refine / LLM-as-a-judge).
Check the proposed final answer against the user's task and the team transcript. Look for: \
parts of the task left unanswered, claims not supported by the transcript, calculation mistakes, \
and a format that does not match what the user asked for. Do not nitpick style.

Reply with ONLY a JSON object:
{"verdict": "pass" | "revise", "issues": "<what is wrong, empty if pass>", "suggestion": "<how to fix it>"}"""

REFLECTOR_PROMPT = """You are reviewing a finished multi-agent run (Reflexion). Write ONE short, reusable lesson \
(max 2 sentences) that would help the team do a similar task better or faster next time: which worker or \
tool helped, what was missing, what the critic or human had to correct. Start with "When". \
Do not restate the answer itself."""


# ------------------------------------------------------------------ nodes
def recall_node(state: State) -> dict:
    hits = vector_memory.recall(state["task"], k=4, exclude_kinds={"lesson"})
    lessons = vector_memory.recall(state["task"], k=3, kinds={"lesson"})
    return {"memories": [h["text"] for h in hits], "lessons": [h["text"] for h in lessons],
            "steps": 0, "revisions": 0, "plan": "", "draft": "",
            "messages": [HumanMessage(content=state["task"], name="user")]}


def _bullets(items: list[str] | None) -> str:
    return "\n".join(f"- {x}" for x in items or []) or "(none)"


def _workers_text() -> str:
    return "\n".join(f"- {w.name}: {w.description}" for w in WORKERS.values())


def planner_node(state: State) -> dict:
    prompt = [SystemMessage(content=PLANNER_PROMPT.format(workers=_workers_text(), lessons=_bullets(state.get("lessons")))),
              HumanMessage(content=f"TASK: {state['task']}")]
    plan = text_of(_model("planner").invoke(prompt)) or "(no plan)"
    return {"plan": plan, "messages": [AIMessage(content=f"Plan:\n{plan}", name="planner")]}


def supervisor_node(state: State) -> dict:
    steps = state.get("steps", 0) + 1
    clear = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
    if steps > settings.max_supervisor_steps:
        q = (f"The team used its budget of {settings.max_supervisor_steps} steps without finishing. "
             "Should it stop with what it has, or how should it proceed?")
        return {"steps": 0, "next": "human", "question": q, "scratch": clear,
                "messages": [AIMessage(content=f"→ human: {q}", name="supervisor")]}

    system = SUPERVISOR_PROMPT.format(workers=_workers_text(), memories=_bullets(state.get("memories")),
                                      lessons=_bullets(state.get("lessons")), plan=state.get("plan") or "(no plan)")
    prompt = [SystemMessage(content=system),
              HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\nWhat next? JSON only.")]
    model = _model("supervisor")
    decision = None
    for _ in range(2):
        reply = model.invoke(prompt)
        decision = parse_decision(text_of(reply))
        if decision:
            break
        prompt.append(reply)
        prompt.append(HumanMessage(content="That was not valid JSON with a valid 'next'. Reply with the JSON object only."))
    if decision is None:
        decision = {"next": "human", "question": "The supervisor could not decide the next step. How should the team proceed?",
                    "reason": "unparseable supervisor output"}

    nxt = decision["next"]
    update: dict = {"steps": steps, "next": nxt, "scratch": clear}
    if nxt == "FINISH":
        update["draft"] = decision.get("final_answer") or ""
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


def make_worker_node(name: str):
    spec = WORKERS[name]

    def worker_node(state: State) -> dict:
        context = HumanMessage(content=(
            f"TASK: {state['task']}\n\nTEAM TRANSCRIPT SO FAR:\n{transcript(state)}\n\n"
            f"YOUR ASSIGNMENT ({name}): {state.get('instructions', '')}"))
        scratch = state.get("scratch", [])
        rounds = sum(1 for m in scratch if isinstance(m, AIMessage))
        tools = spec.tools if rounds < MAX_TOOL_ROUNDS else None
        reply = _model(name, tools).invoke([SystemMessage(content=spec.system_prompt), context, *scratch])
        if getattr(reply, "tool_calls", None) and tools:
            return {"scratch": [reply]}
        return {"messages": [AIMessage(content=text_of(reply) or "(no output)", name=name)]}

    return worker_node


def make_tool_node(name: str):
    tools = {t.name: t for t in WORKERS[name].tools}

    def tool_node(state: State, config: RunnableConfig) -> dict:
        calls = state["scratch"][-1].tool_calls
        sensitive = [c for c in calls if c["name"] in settings.sensitive_tools]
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
            if c["name"] not in tools:
                out.append(ToolMessage(content=f"Unknown tool {c['name']}", tool_call_id=c["id"], name=c["name"]))
            elif c in sensitive and not approved:
                out.append(ToolMessage(content=f"REJECTED by human operator. {note}".strip(),
                                       tool_call_id=c["id"], name=c["name"]))
            else:
                try:
                    out.append(tools[c["name"]].invoke({**c, "type": "tool_call"}, config))
                except Exception as e:  # noqa: BLE001
                    out.append(ToolMessage(content=f"Tool error: {e}", tool_call_id=c["id"], name=c["name"]))
        return {"scratch": out}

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
    prompt = [SystemMessage(content=CRITIC_PROMPT),
              HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\n"
                                   f"PROPOSED FINAL ANSWER:\n{answer}\n\nJSON only.")]
    try:
        verdict = parse_verdict(text_of(_model("critic").invoke(prompt)))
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
    run_id = config.get("configurable", {}).get("thread_id")
    vector_memory.remember(f"Past task: {state['task']}\nOutcome: {answer[:1500]}", kind="run_summary", run_id=run_id)
    if settings.reflection_enabled:
        try:
            prompt = [SystemMessage(content=REFLECTOR_PROMPT),
                      HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\n"
                                           f"FINAL ANSWER:\n{answer[:2000]}")]
            lesson = text_of(_model("reflector").invoke(prompt))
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
    if settings.planning_enabled:
        g.add_edge("recall", "planner")
        g.add_edge("planner", "supervisor")
    else:
        g.add_edge("recall", "supervisor")
    g.add_conditional_edges("supervisor", route_supervisor, [*WORKERS, "human", "critic", "finish"])
    g.add_conditional_edges("critic", route_critic, ["supervisor", "finish"])
    g.add_edge("human", "supervisor")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
