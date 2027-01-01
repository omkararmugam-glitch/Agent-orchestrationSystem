"""A deterministic, rule-based stand-in for an LLM.

It lets you run the whole system (queue, memory, escalations, UI) with zero AI cost and
no internet, and it powers the test-suite. Swap to `groq` or `ollama` for real intelligence.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

SENSITIVE_WORDS = ("refund", "delete", "legal", "contract", "payment", "transfer", "fire ", "terminate")
MATH = re.compile(r"\d[\d\.\s]*(?:[\+\-\*/\^%]\s*[\d\.\(\)\s]+)+")
ORDER = re.compile(r"\border\s+#?([A-Z]{0,3}\d{3,})\b", re.I)
EMAIL = re.compile(r"[\w\.\-+]+@[\w\-]+\.[\w\.]+")


def _call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_" + uuid.uuid4().hex[:8]}])


class OfflineChatModel(BaseChatModel):
    role: str = "supervisor"

    @property
    def _llm_type(self) -> str:
        return "offline-rules"

    def bind_tools(self, tools: Any, **kwargs: Any):  # tools are implied by role
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        fn = {"supervisor": self._supervisor, "planner": self._planner, "critic": self._critic,
              "reflector": self._reflector, "solver": lambda _: AIMessage(content="NEEDS_TEAM")}.get(self.role, self._worker)
        return ChatResult(generations=[ChatGeneration(message=fn(messages))])

    # ------------------------------------------------------------ planner / critic / reflector
    @staticmethod
    def _task(messages: list[BaseMessage]) -> str:
        text = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        m = re.search(r"TASK: (.*?)(?:\n\n|\Z)", text, re.S)
        return m.group(1).strip() if m else text

    def _planner(self, messages: list[BaseMessage]) -> AIMessage:
        task = self._task(messages)
        low = task.lower()
        steps = []
        if any(w in low for w in SENSITIVE_WORDS):
            steps.append("Human operator: confirm the request is approved and give constraints.")
        steps.append("Researcher: gather relevant facts from memory and the web.")
        if MATH.search(task):
            steps.append("Analyst: compute the numbers with the calculator.")
        steps.append("Writer: produce the final deliverable.")
        level = "hard" if len(steps) >= 3 else "easy"
        return AIMessage(content="\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\nDIFFICULTY: {level}")

    def _critic(self, messages: list[BaseMessage]) -> AIMessage:
        text = messages[-1].content
        answer = text.split("PROPOSED FINAL ANSWER:", 1)[-1].rsplit("JSON only.", 1)[0].strip()
        if not answer or answer == "No answer produced.":
            return AIMessage(content=json.dumps({"verdict": "revise", "issues": "The answer is empty.",
                                                 "suggestion": "Ask the writer to produce the deliverable."}))
        return AIMessage(content=json.dumps({"verdict": "pass", "issues": "", "suggestion": ""}))

    def _reflector(self, messages: list[BaseMessage]) -> AIMessage:
        text = messages[-1].content
        task = self._task(messages)
        route = []
        for who in re.findall(r"^\[(researcher|analyst|writer|human_operator|critic)\] ", text, re.M):
            if not route or route[-1] != who:
                route.append(who)
        return AIMessage(content=f"When a task resembles '{task[:80]}', the route {' -> '.join(route) or 'n/a'} worked.")

    # ------------------------------------------------------------ supervisor
    def _supervisor(self, messages: list[BaseMessage]) -> AIMessage:
        text = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        task = re.search(r"TASK: (.*?)\n\nTRANSCRIPT:", text, re.S).group(1)
        tr = text.split("TRANSCRIPT:", 1)[1].rsplit("\n\nWhat next?", 1)[0]
        done = set(re.findall(r"^\[(researcher|analyst|operations|writer)\] ", tr, re.M))
        human = "[human_operator]" in tr
        low = task.lower()

        def out(**d):
            return AIMessage(content=json.dumps(d))

        if any(w in low for w in SENSITIVE_WORDS) and not human:
            return out(next="human", reason="sensitive request needs sign-off",
                       question=f"This task looks sensitive: '{task}'. Do you approve, and are there constraints?")
        if human and re.search(r"\[human_operator\] (no|stop|reject|deny)\b", tr, re.I):
            return out(next="FINISH", reason="human declined", final_answer="Stopped: the human operator declined this task.")
        if "researcher" not in done:
            return out(next="researcher", reason="gather context first", instructions=f"Research: {task}")
        if "refund" in low and ORDER.search(task) and "operations" not in done:
            return out(next="operations", reason="task acts on an order",
                       instructions=f"Look up order {ORDER.search(task).group(1)} and do what the task asks.")
        if MATH.search(task) and "analyst" not in done:
            return out(next="analyst", reason="task has calculations", instructions="Compute the numbers in the task.")
        if "writer" not in done:
            return out(next="writer", reason="produce deliverable", instructions="Write the final answer for the user.")
        final = re.findall(r"^\[writer\] (.*?)(?=^\[|\Z)", tr, re.M | re.S)[-1].strip()
        return out(next="FINISH", reason="deliverable ready", final_answer=final)

    # ------------------------------------------------------------ workers
    def _worker(self, messages: list[BaseMessage]) -> AIMessage:
        ctx = next(m.content for m in messages if isinstance(m, HumanMessage))
        task = re.search(r"TASK: (.*?)\n\nTEAM TRANSCRIPT", ctx, re.S).group(1)
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        last_tool = tool_msgs[-1].content if tool_msgs else None

        if self.role == "researcher":
            if last_tool is None:
                return _call("search_memory", query=task)
            return AIMessage(content=f"Research notes for '{task}':\n- Memory lookup: {last_tool}")

        if self.role == "operations":
            order = ORDER.search(task)
            if not order:
                return AIMessage(content="No order id in the task.")
            calls = [m for m in messages if isinstance(m, AIMessage) and m.tool_calls]
            if not calls:
                return _call("lookup_order", order_id=order.group(1))
            if len(calls) == 1 and "refund" in task.lower() and last_tool and "amount" in last_tool:
                amount = float(re.search(r"amount ([\d.]+)", last_tool).group(1))
                return _call("issue_refund", order_id=order.group(1), amount=amount, reason=task[:120])
            return AIMessage(content=f"Operations result: {last_tool}")

        if self.role == "analyst":
            m = MATH.search(task)
            if m and last_tool is None:
                return _call("calculator", expression=m.group(0).strip())
            if m:
                return AIMessage(content=f"Calculation: {m.group(0).strip()} = {last_tool}")
            return AIMessage(content="No calculations needed.")

        # writer
        email = EMAIL.search(task)
        if email and "email" in task.lower() and last_tool is None:
            return _call("send_email", to=email.group(0), subject=f"Re: {task[:60]}",
                         body=f"Hello,\n\nHere is the summary you asked for regarding: {task}\n\nBest regards,\nAgent team")
        findings = re.findall(r"^\[(researcher|analyst|operations)\] (.*?)(?=^\[|\Z)", ctx, re.M | re.S)
        body = "\n".join(f"* {who}: {txt.strip()}" for who, txt in findings) or "* (no findings)"
        extra = f"\n\nEmail status: {last_tool}" if last_tool else ""
        return AIMessage(content=f"Final answer for: {task}\n\n{body}{extra}")
