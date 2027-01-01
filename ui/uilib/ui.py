"""Shared look and feel: theme CSS, agent metadata, status badges, and turning run events into a readable trace."""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

import streamlit as st

# ------------------------------------------------------------------ agents & statuses
AGENTS = {
    "user":       ("👤", "User",       "#94A3B8"),
    "recall":     ("🧠", "Memory",     "#38BDF8"),
    "planner":    ("🗺️", "Planner",    "#A78BFA"),
    "supervisor": ("🧭", "Supervisor", "#7C6CFF"),
    "researcher": ("🔎", "Researcher", "#22C55E"),
    "analyst":    ("📊", "Analyst",    "#F59E0B"),
    "operations": ("🛒", "Operations", "#E879F9"),
    "writer":     ("✍️", "Writer",     "#EC4899"),
    "human":      ("🙋", "Human",      "#F97316"),
    "critic":     ("⚖️", "Critic",     "#14B8A6"),
    "solver":     ("🧮", "Solver",     "#60A5FA"),
    "verifier":   ("🔁", "Verifier",   "#2DD4BF"),
    "judge":      ("🧑‍⚖️", "Judge",      "#FBBF24"),
    "finish":     ("🏁", "Finish",     "#10B981"),
    "escalation": ("🚨", "Escalation", "#F97316"),
    "recovery":   ("♻️", "Recovery",   "#94A3B8"),
    "error":      ("❌", "Error",      "#EF4444"),
}
STATUS = {  # label, icon, streamlit badge color
    "queued":        ("Queued", "⏳", "gray"),
    "running":       ("Running", "⚙️", "blue"),
    "waiting_human": ("Needs you", "🙋", "orange"),
    "completed":     ("Completed", "✅", "green"),
    "failed":        ("Failed", "❌", "red"),
}
ACTIVE = {"queued", "running"}


def agent_of(node: str) -> str:
    base = node.removesuffix("_tools")
    return base if base in AGENTS else "error" if node == "error" else base


def agent_meta(node: str) -> tuple[str, str, str]:
    return AGENTS.get(agent_of(node), ("🛠️", node.title(), "#64748B"))


def status_badge(status: str) -> None:
    label, icon, color = STATUS.get(status, (status, "•", "gray"))
    st.badge(label, icon=icon, color=color)


def status_text(status: str) -> str:
    label, icon, _ = STATUS.get(status, (status, "•", "gray"))
    return f"{icon} {label}"


# ------------------------------------------------------------------ time helpers
def parse_time(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def ago(iso: str | None) -> str:
    t = parse_time(iso)
    if not t:
        return ""
    s = int((datetime.now(timezone.utc) - t).total_seconds())
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    return t.strftime("%d %b %Y")


def ago_future(iso: str | None) -> str:
    t = parse_time(iso)
    if not t:
        return ""
    s = int((t - datetime.now(timezone.utc)).total_seconds())
    if s <= 60:
        return "in under a minute"
    if s < 3600:
        return f"in {s // 60} min"
    return f"in {s // 3600} h {s % 3600 // 60:02d} min"


def duration(start: str | None, end: str | None) -> str:
    a, b = parse_time(start), parse_time(end)
    if not a or not b:
        return "-"
    s = max(0, int((b - a).total_seconds()))
    return f"{s}s" if s < 60 else f"{s // 60}m {s % 60:02d}s"


# ------------------------------------------------------------------ CSS
CSS = """
<style>
.block-container {padding-top: 3.4rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.02em;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(135deg, rgba(124,108,255,.28), rgba(56,189,248,.12) 60%, rgba(236,72,153,.10));
       border: 1px solid rgba(124,108,255,.35);}
.hero h1 {margin: 0; font-size: 2.0rem;}
.hero p {margin: .35rem 0 0; opacity: .85;}
.chip {display: inline-block; padding: 2px 10px; margin: 2px 4px 2px 0; border-radius: 999px;
       font-size: .78rem; border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.04);}
.agent-pill {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: .78rem;
             font-weight: 600; color: #0E1117;}
.step-head {display:flex; align-items:center; gap:.5rem; margin-bottom:.25rem;}
.step-time {opacity:.55; font-size:.75rem; margin-left:auto; font-variant-numeric: tabular-nums;}
.toolcall {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem;
           background: rgba(124,108,255,.10); border-left: 3px solid #7C6CFF; padding: .35rem .6rem;
           border-radius: 6px; margin: .25rem 0; white-space: pre-wrap; word-break: break-word;}
.toolres {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .78rem; opacity: .85;
          background: rgba(255,255,255,.03); border-left: 3px solid #334155; padding: .35rem .6rem;
          border-radius: 6px; margin: .25rem 0 .5rem; white-space: pre-wrap; word-break: break-word;
          max-height: 220px; overflow-y: auto;}
[class*="st-key-answerbox"] {padding: 1.1rem 1.3rem; border-radius: 14px; background: rgba(16,185,129,.07);
         border: 1px solid rgba(16,185,129,.35);}
.muted {opacity: .6; font-size: .85rem;}
div[data-testid="stMetric"] {background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.08);
                             padding: .7rem .9rem; border-radius: 14px;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='hero'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
                unsafe_allow_html=True)


def pill(node: str) -> str:
    icon, label, color = agent_meta(node)
    return f"<span class='agent-pill' style='background:{color}'>{icon} {html.escape(label)}</span>"


def chips(items) -> str:
    return "".join(f"<span class='chip'>{html.escape(str(i))}</span>" for i in items)


# ------------------------------------------------------------------ event parsing
SUP = re.compile(r"^→ (\w+)(?:: (.*?))?(?:\s+\(proposed answer\))?(?:  \(reason: (.*)\))?$", re.S)
CALL = re.compile(r"^calls (\w+)\((.*)\)$", re.S)
RESULT = re.compile(r"^(\w+) → (.*)$", re.S)


@dataclass
class Step:
    """One agent turn: consecutive events from the same agent, grouped for display."""
    agent: str
    time: str
    items: list[dict] = field(default_factory=list)  # {"type": text|call|result|decision|verdict|plan|answer|memory}


@dataclass
class Trace:
    steps: list[Step]
    plan: str = ""
    decisions: list[dict] = field(default_factory=list)
    verdicts: list[dict] = field(default_factory=list)
    tool_calls: int = 0
    human_turns: int = 0
    memories: list[str] = field(default_factory=list)
    path: list[str] = field(default_factory=list)  # agent sequence, for the flow graph


def parse_events(events: list[dict]) -> Trace:
    tr = Trace(steps=[])
    for ev in events:
        node, content, t = ev["node"], ev["content"], ev["created_at"]
        agent = agent_of(node)
        item: dict
        if node == "recall":
            mems = [ln[2:] for ln in content.splitlines()[1:] if ln.startswith("- ")]
            tr.memories = mems
            item = {"type": "memory", "text": content.splitlines()[0], "list": mems}
        elif node == "planner":
            tr.plan = content.removeprefix("Plan:").strip()
            item = {"type": "plan", "text": tr.plan}
        elif node == "supervisor" and (m := SUP.match(content)):
            d = {"next": m.group(1), "instructions": (m.group(2) or "").strip(), "reason": (m.group(3) or "").strip()}
            tr.decisions.append(d)
            item = {"type": "decision", **d}
        elif node == "critic":
            ok = content.startswith("Approved")
            body = content.removeprefix("Revision needed:").strip()
            issues, _, suggestion = body.partition("\nSuggestion:")
            v = {"pass": ok, "issues": "" if ok else issues.strip(), "suggestion": suggestion.strip()}
            tr.verdicts.append(v)
            item = {"type": "verdict", **v}
        elif node == "finish":
            item = {"type": "answer", "text": content.removeprefix("Final answer:").strip()}
        elif (m := CALL.match(content)) and not node.endswith("_tools"):
            tr.tool_calls += 1
            item = {"type": "call", "tool": m.group(1), "args": m.group(2)}
        elif (node.endswith("_tools") or node in ("solver", "verifier", "judge")) and (m := RESULT.match(content)):
            item = {"type": "result", "tool": m.group(1), "text": m.group(2)}
        elif node == "escalation":
            raw = content.removeprefix("Waiting for a human:").strip()
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"question": raw}
            item = {"type": "escalation", "payload": payload}
        else:
            if node == "human":
                tr.human_turns += 1
            item = {"type": "text", "text": content}
        if not tr.path or tr.path[-1] != agent:
            tr.path.append(agent)
        if tr.steps and tr.steps[-1].agent == agent:
            tr.steps[-1].items.append(item)
        else:
            tr.steps.append(Step(agent=agent, time=t, items=[item]))
    return tr


# ------------------------------------------------------------------ flow graph
FLOW_NODES = ["recall", "planner", "supervisor", "researcher", "analyst", "operations", "writer", "human", "critic", "finish"]
SOLVE_NODES = ["recall", "solver", "verifier", "judge", "finish"]
SOLVE_EDGES = [("recall", "solver"), ("solver", "verifier"), ("verifier", "finish"), ("verifier", "judge"), ("judge", "finish")]
STATIC_EDGES = [("recall", "planner"), ("planner", "supervisor"), ("supervisor", "researcher"),
                ("supervisor", "analyst"), ("supervisor", "operations"), ("supervisor", "writer"), ("supervisor", "human"),
                ("supervisor", "critic"), ("critic", "finish"), ("critic", "supervisor"),
                ("researcher", "supervisor"), ("analyst", "supervisor"), ("operations", "supervisor"), ("writer", "supervisor"),
                ("human", "supervisor"), ("supervisor", "finish")]


def flow_dot(path: list[str], active: bool, has_planner: bool = True) -> str:
    """Graphviz DOT of the agent graph, with the path this run actually took highlighted."""
    counts: dict[tuple[str, str], int] = {}
    solved = "verifier" in path  # answered directly by the solver route: show that part of the graph only
    if solved:
        nodes, static = SOLVE_NODES, SOLVE_EDGES
    elif "solver" in path:  # the solver looked at the task and handed it to the team
        nodes, static = ["recall", "solver", *FLOW_NODES[1:]], [e for e in STATIC_EDGES if e[0] != "recall"] + [("recall", "solver")]
    else:
        nodes, static = FLOW_NODES, STATIC_EDGES
    has_planner = has_planner or solved
    seq = [p for p in path if p in nodes]
    for a, b in zip(seq, seq[1:]):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    visits = {n: seq.count(n) for n in nodes}
    current = seq[-1] if active and seq else None
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent"; pad=0.2; nodesep=0.35; ranksep=0.55;',
             'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=14 penwidth=1.4 margin="0.22,0.1"];',
             'edge [fontname="Helvetica" fontsize=11 arrowsize=0.7];']
    for n in nodes:
        if n == "planner" and not has_planner and not visits[n]:
            continue
        icon, label, color = AGENTS[n]
        v = visits[n]
        if n == current:
            style = f'fillcolor="{color}" color="#FFFFFF" fontcolor="#0E1117" penwidth=3'
        elif v:
            style = f'fillcolor="{color}" color="{color}" fontcolor="#0E1117"'
        else:
            style = 'fillcolor="#1E2330" color="#334155" fontcolor="#64748B"'
        extra = f"\\n×{v}" if v > 1 else ""
        lines.append(f'{n} [label="{icon} {label}{extra}" {style}];')
    edges = set(static) | set(counts)
    for a, b in sorted(edges):
        if (a == "planner" or b == "planner") and not has_planner and not visits.get("planner"):
            if (a, b) == ("recall", "planner"):
                lines.append('recall -> supervisor [color="#334155" style=dashed];')
            continue
        c = counts.get((a, b), 0)
        if c:
            lab = f' label="{c}"' if c > 1 else ""
            lines.append(f'{a} -> {b} [color="#C4B5FD" fontcolor="#C4B5FD" penwidth={min(1.5 + c * 0.6, 4):.1f}{lab}];')
        else:
            lines.append(f'{a} -> {b} [color="#334155" style=dashed];')
    lines.append("}")
    return "\n".join(lines)


# ------------------------------------------------------------------ rendering
def _esc(s: str) -> str:
    return html.escape(s)


def render_step(step: Step, compact: bool = False) -> None:
    icon, label, color = agent_meta(step.agent)
    with st.container(border=True):
        st.markdown(f"<div class='step-head'>{pill(step.agent)}"
                    f"<span class='step-time'>{step.time[11:19]} UTC</span></div>", unsafe_allow_html=True)
        for it in step.items:
            kind = it["type"]
            if kind == "decision":
                target = it["next"]
                arrow = "🏁 proposes the final answer" if target == "FINISH" else f"delegates to {pill(target)}"
                st.markdown(f"**{arrow}**", unsafe_allow_html=True)
                if it["instructions"]:
                    st.markdown(f"> {it['instructions']}")
                if it["reason"]:
                    st.caption(f"Why: {it['reason']}")
            elif kind == "plan":
                st.markdown(it["text"])
            elif kind == "memory":
                st.markdown(f"**{it['text']}**")
                for m in it["list"]:
                    st.caption(f"• {m}")
            elif kind == "call":
                st.markdown(f"<div class='toolcall'>🔧 {_esc(it['tool'])}({_esc(it['args'])})</div>",
                            unsafe_allow_html=True)
            elif kind == "result":
                body = it["text"] if not compact else it["text"][:300]
                st.markdown(f"<div class='toolres'>↳ {_esc(it['tool'])}: {_esc(body)}</div>", unsafe_allow_html=True)
            elif kind == "verdict":
                if it["pass"]:
                    st.success("Approved the final answer.", icon="✅")
                else:
                    st.warning(f"**Revision requested:** {it['issues']}", icon="✏️")
                    if it["suggestion"]:
                        st.caption(f"Suggestion: {it['suggestion']}")
            elif kind == "answer":
                st.markdown("Final answer delivered ✔")
            elif kind == "escalation":
                p = it["payload"]
                if p.get("kind") == "tool_approval":
                    names = ", ".join(c.get("name", "?") for c in p.get("calls", []))
                    st.warning(f"Paused for approval to run **{names}**.", icon="🔐")
                else:
                    st.warning(f"Paused with a question: **{p.get('question', '')}**", icon="🙋")
            else:
                text = it["text"]
                if step.agent == "error":
                    st.code(text[-2500:], language="text")
                elif compact and len(text) > 600:
                    st.markdown(text[:600] + " …")
                else:
                    st.markdown(text)
