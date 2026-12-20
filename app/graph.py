"""LangGraph supervisor/worker graph with memory and human-in-the-loop escalation.

            ┌──────────── recall (ChromaDB long-term memory)
            ▼
      ┌─► supervisor ──► researcher ⇄ researcher_tools ─┐
      │        │     ──► analyst    ⇄ analyst_tools    ─┤
      │        │     ──► writer     ⇄ writer_tools     ─┤   (*_tools pause for human approval
      │        │     ──► human  (interrupt: question)   │    before sensitive tools run)
      │        └────► finish ──► END (saves summary to memory)
      └─────────────────────────────────────────────────┘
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
from app.llm import get_chat_model, get_fallback_model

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


# ------------------------------------------------------------------ helpers
def transcript(state: State) -> str:
    lines = []
    for m in state.get("messages", []):
        who = getattr(m, "name", None) or m.type
        lines.append(f"[{who}] {m.content}")
    return "\n\n".join(lines) or "(nothing yet)"


def _model(role: str, tools=None):
    model = get_chat_model(role)
    if tools:
        model = model.bind_tools(tools)
    fb = get_fallback_model(role)
    if fb is not None:
        model = model.with_fallbacks([fb.bind_tools(tools) if tools else fb])
    return model


def parse_decision(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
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

Rules:
- Pick exactly ONE next step. Give clear, specific instructions to the worker.
- Don't repeat work already in the transcript. Usually: research/analyse first, then writer produces the deliverable.
- When the user's task is fully answered, choose FINISH and put the complete final answer in final_answer.

Reply with ONLY a JSON object, no other text:
{{"next": "<researcher|analyst|writer|human|FINISH>", "reason": "<why>", "instructions": "<for the worker>", \
"question": "<only if next=human>", "final_answer": "<only if next=FINISH>"}}"""


# ------------------------------------------------------------------ nodes
def recall_node(state: State) -> dict:
    hits = vector_memory.recall(state["task"], k=4)
    return {"memories": [h["text"] for h in hits], "steps": 0,
            "messages": [HumanMessage(content=state["task"], name="user")]}


def supervisor_node(state: State) -> dict:
    steps = state.get("steps", 0) + 1
    clear = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
    if steps > settings.max_supervisor_steps:
        q = (f"The team used its budget of {settings.max_supervisor_steps} steps without finishing. "
             "Should it stop with what it has, or how should it proceed?")
        return {"steps": 0, "next": "human", "question": q, "scratch": clear,
                "messages": [AIMessage(content=f"→ human: {q}", name="supervisor")]}

    workers = "\n".join(f"- {w.name}: {w.description}" for w in WORKERS.values())
    memories = "\n".join(f"- {m}" for m in state.get("memories", [])) or "(none)"
    prompt = [SystemMessage(content=SUPERVISOR_PROMPT.format(workers=workers, memories=memories)),
              HumanMessage(content=f"TASK: {state['task']}\n\nTRANSCRIPT:\n{transcript(state)}\n\nWhat next? JSON only.")]
    model = _model("supervisor")
    decision = None
    for _ in range(2):
        reply = model.invoke(prompt)
        decision = parse_decision(reply.content if isinstance(reply.content, str) else str(reply.content))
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
        update["final_answer"] = decision.get("final_answer") or ""
        note = "→ FINISH"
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
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        return {"messages": [AIMessage(content=content or "(no output)", name=name)]}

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


def finish_node(state: State, config: RunnableConfig) -> dict:
    answer = state.get("final_answer") or ""
    if not answer:
        worker_msgs = [m for m in state.get("messages", []) if getattr(m, "name", "") in WORKERS]
        answer = worker_msgs[-1].content if worker_msgs else "No answer produced."
    run_id = config.get("configurable", {}).get("thread_id")
    vector_memory.remember(f"Past task: {state['task']}\nOutcome: {answer[:1500]}", kind="run_summary", run_id=run_id)
    return {"final_answer": answer}


# ------------------------------------------------------------------ routing
def route_supervisor(state: State) -> str:
    nxt = state.get("next", "FINISH")
    return "finish" if nxt == "FINISH" else nxt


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
    g.add_node("finish", finish_node)
    for name in WORKERS:
        g.add_node(name, make_worker_node(name))
        g.add_node(f"{name}_tools", make_tool_node(name))
        g.add_conditional_edges(name, make_worker_router(name), [f"{name}_tools", "supervisor"])
        g.add_edge(f"{name}_tools", name)
    g.add_edge(START, "recall")
    g.add_edge("recall", "supervisor")
    g.add_conditional_edges("supervisor", route_supervisor, [*WORKERS, "human", "finish"])
    g.add_edge("human", "supervisor")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
