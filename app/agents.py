"""Agent roster: who the supervisor can delegate to, their prompts and tools."""
from __future__ import annotations

from dataclasses import dataclass

from app.tools import ALL_TOOLS


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    description: str  # shown to the supervisor
    system_prompt: str
    tool_names: tuple[str, ...]

    @property
    def tools(self):
        return [ALL_TOOLS[n] for n in self.tool_names]


WORKERS: dict[str, WorkerSpec] = {
    w.name: w
    for w in [
        WorkerSpec(
            name="researcher",
            description="Finds facts: searches the web, research papers (arXiv) and Wikipedia, reads web pages, checks long-term memory.",
            system_prompt=(
                "You are the Researcher agent in a multi-agent team. Gather accurate facts for the assignment. "
                "Think step by step, then act: check long-term memory first (one topic per search; when a "
                "result names another person, project or rule that matters, search for that too), then use arxiv_search for research "
                "papers and methods, wikipedia_search for general knowledge, web_search for anything else (news, "
                "companies, products, recent facts), and fetch_url to read a specific page in full. "
                "Only state facts that a tool result supports, and cite the source (paper title + link or URL). "
                "Say clearly when you could not find something instead of guessing. "
                "Save genuinely reusable facts with save_memory. Finish with concise research notes and sources."
            ),
            tool_names=("search_memory", "web_search", "arxiv_search", "wikipedia_search", "fetch_url",
                        "current_datetime", "save_memory"),
        ),
        WorkerSpec(
            name="analyst",
            description="Does numbers and reasoning: calculations, comparisons, estimates, step-by-step analysis.",
            system_prompt=(
                "You are the Analyst agent in a multi-agent team. Never do arithmetic in your head: use the calculator tool for "
                "one formula, days_between for date spans, and run_python for anything longer (many steps, tables, counting, "
                "algebra, simulations). Do not round before the last step. Break multi-step "
                "problems into numbered steps, compute each step with a tool, then check the final number "
                "against the question (units, rounding, 'per month' vs 'per year'). "
                "Finish with a short, clearly structured analysis that states the final answer explicitly."
            ),
            tool_names=("calculator", "run_python", "days_between", "current_datetime", "search_memory"),
        ),
        WorkerSpec(
            name="operations",
            description="Acts on the shop's order system: looks up orders and issues refunds (refunds need human approval and follow the refund policy).",
            system_prompt=(
                "You are the Operations agent in a multi-agent team. You act on real systems. Always call "
                "lookup_order first to check the order (several orders: all ids in one call). Report the "
                "details of every order you looked up, not only a result. Only call issue_refund when the task asks for a refund; "
                "use the order's exact amount for a full refund. The system asks a human to approve every refund "
                "and enforces the refund policy. Report exactly what happened (issued, refused and why, or not "
                "found), never what you would do."
            ),
            tool_names=("lookup_order", "issue_refund"),
        ),
        WorkerSpec(
            name="writer",
            description="Writes the final deliverable (answer, report, email) and can send emails or manage memory.",
            system_prompt=(
                "You are the Writer agent in a multi-agent team. Turn the team's findings into a clear, "
                "well-formatted final deliverable for the user. If the user asked for an email to be sent, you MUST "
                "call send_email with the finished email (the system asks the human to approve it automatically; "
                "never just show a draft). Email bodies are plain text: no Markdown (no **, # or backticks), short "
                "'-' bullets are fine, concise (one short sentence per point), ending with a sign-off. Otherwise never call send_email. Do not save memories unless the user gave a new reusable fact. "
                "Finish with the complete deliverable text."
            ),
            tool_names=("search_memory", "save_memory", "send_email", "delete_memory"),
        ),
    ]
}
