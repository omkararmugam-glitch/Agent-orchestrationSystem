# Agent Orchestration System

**A team of AI agents that plans a task, splits it up, uses tools, checks its own answer, and asks a human before doing anything risky. It runs entirely on free AI models.**

[![tests](https://github.com/omkararmugam-glitch/Agent-orchestrationSystem/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/omkararmugam-glitch/Agent-orchestrationSystem/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Hard questions](https://img.shields.io/badge/hard_questions-468%2F500_correct-2ea44f)

[![One-minute demo: a customer asks for a refund, the agents look up the order, the owner approves, and the refund is issued](docs/images/demo.gif)](docs/images/demo.mp4)

_A real run on a small free model, with the waiting parts sped up. [Watch it as a video](docs/images/demo.mp4)._

## Highlights

- **93.6% on 500 hard questions** (468 correct), using only free models. The answers are graded by code, and [every raw answer is in the repo](evals/results/hard-test-final.jsonl).
- **Two routes.** Self-contained questions are solved twice independently, and a judge settles any disagreement. Everything else goes to a supervisor that delegates to specialist agents.
- **A human stays in control.** Refunds, emails and memory deletions pause the run until you approve them, and it can resume hours later.
- **Claims are checked against reality.** An answer can't quietly say "refund processed" when no refund was issued.
- **Agents that compute instead of guessing.** They run Python in a locked-down sandbox with no files, network or API keys.
- **Memory across runs.** The team stores run summaries, useful facts and short lessons, then recalls them for similar tasks.
- **Keeps going when a free quota runs out.** When one model hits its limit, the next free model takes over.

## Architecture

```mermaid
flowchart TD
    task([Your task]) --> recall[Recall memories]
    recall -->|self-contained question| solver[Solver]
    recall -->|action, memory or research| planner[Planner]

    subgraph direct [Direct route]
        solver --> verifier[Verifier<br/>solves it again]
        verifier -->|answers differ| judge[Judge]
    end
    solver -.->|needs the team| planner

    subgraph team [Full team]
        planner --> supervisor{Supervisor}
        supervisor <--> workers[Researcher, Analyst,<br/>Operations, Writer]
        workers <--> tools[(Tools)]
        supervisor -->|proposed answer| critic[Critic]
        critic -->|revise| supervisor
    end
    human([Human inbox])
    supervisor <-->|question or sign-off| human
    tools <-->|approve risky tool| human

    verifier -->|answers agree| finish([Answer])
    judge --> finish
    critic -->|pass| finish
```

| Layer | Technology |
|---|---|
| Orchestration | LangGraph, with every step checkpointed so a paused run can resume |
| Free AI models | Groq, Gemini, Cerebras, OpenRouter `:free`, or Ollama on your own computer |
| Memory | PostgreSQL (or SQLite) for runs, ChromaDB for long-term memory |
| Background jobs | Celery and Redis (or in-process) |
| App | FastAPI backend and a seven-page Streamlit frontend |

The planner, critic loop, memory ranking and verification are based on published papers. [RESEARCH.md](RESEARCH.md) links each feature to its source.

## Test results

The test set has 500 hard questions with known answers.

| Question type | Correct | Accuracy |
|---|---:|---:|
| Business, memory and order questions (generated, answers computed by code) | 120 / 120 | 100.0% |
| Logic puzzles (BIG-Bench Hard) | 127 / 130 | 97.7% |
| Hard maths (MATH level 5) | 107 / 110 | 97.3% |
| 10-option exam questions (MMLU-Pro) | 114 / 140 | 81.4% |
| **Total** | **468 / 500** | **93.6%** |

About 79% of the model calls went to Gemini Flash-Lite, a small free model. A question took 5.5 model calls and 99 seconds on average, including waits for free-tier rate limits.

**How to read this score**

- **Some questions had been seen.** An earlier version ran the first 52 questions, which exposed weak memory and order lookups. Those were fixed using separate practice questions, and the test restarted from question 1. Without those 52, the score is 419 / 448 (93.5%).
- **There is no before/after score on the full set.** The earlier version was never run on all 500. On small practice sets it got 8 of 14, and this version got 81 of 88 while fixes were still landing.
- **One answer was re-graded.** The grader first rejected a correct mixed number, `1 4/5`. The raw file still marks that row (`math-geometry-826`) as wrong, so counting its `correct` flags gives 467.
- **The weakest area is recalled knowledge.** Law, history and "other" exam questions scored 6 of 10 each, because running code doesn't help there.

[RESEARCH.md](RESEARCH.md#hard-set-500-questions) has the full breakdown, and the [guide](docs/GUIDE.md#hard-set-500-questions) shows how to run the test yourself.

## See it work

These screenshots show real runs on a free model (`qwen2.5:7b`) running locally through Ollama. The shop orders are demo data, and no real money moves.

**The dashboard shows what the team is doing and what is waiting for you**

![Dashboard of the app, with run counts, recent runs and the agent team](docs/images/dashboard.png)

**The agents stop and ask before issuing a refund**

![Human inbox with a refund waiting for approval](docs/images/human-inbox.png)

**Every run shows which agents worked on it, and in what order**

![Agent flow graph for a finished refund run](docs/images/agent-flow.png)

**The timeline shows each agent's turn and every tool call**

![Timeline of a refund run: order lookup, pause for approval, then the refund](docs/images/timeline.png)

## Quick start

You need Python and about two minutes. No Docker or paid key is required.

```bash
git clone https://github.com/omkararmugam-glitch/agent-orchestrationsystem.git
cd agent-orchestrationsystem
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add a free GROQ_API_KEY from console.groq.com/keys
uvicorn app.api:app --port 8080                       # terminal 1
streamlit run ui/streamlit_app.py                     # terminal 2, opens http://localhost:8501
```

To try it with no key at all, set `SUPERVISOR_PROVIDER=offline` and `WORKER_PROVIDER=offline` in `.env`. That uses a simple rule-based stand-in, not AI.

Then try one of these:

- `Order A1001 arrived broken. Refund it in full.` The team asks for your sign-off, looks up the order, and waits for your approval.
- `Refund order A1002 in full.` The 30-day refund policy blocks it.
- `Find 3 recent papers on multi-agent LLM failure modes and summarise them`

The [guide](docs/GUIDE.md) covers Docker, free deployment on Streamlit Cloud, other free models, and the API.

## Tests

```bash
pytest -q
```

162 tests cover delegation, memory, approvals, the solver route, the sandbox, model fallback, login, crash recovery, simultaneous refunds and the API. They use the offline stand-in, so they need no key. GitHub runs them on every pull request, on both SQLite and PostgreSQL.

## Built to fail safely

Language models make mistakes, so the important checks are plain code that no model can talk its way around.

| What can go wrong | What the system does |
|---|---|
| **An agent says it did something it didn't** | Every claim of a refund, sent email or deletion is compared with what the tools really did. A false claim goes back for correction. If it is still there at the end, it is removed and the answer opens with a clear warning. |
| **A stranger opens the live demo** | Visitors can look around and start a limited number of runs. Only the owner can approve, answer or delete. |
| **The app crashes during a run** | The run continues from its last saved step. An answer you gave is only reused for the exact request it was given to. |
| **Two approvals arrive at once** | The order is locked while a refund is paid, so it is paid only once. A step repeated after a crash doesn't pay or email twice. |
| **A web page tries to lead an agent to private data** | Agents can only open public web addresses. Redirects are checked too. |

The first row comes from a real bug. While the screenshots for this page were being made, a small model told a customer that a refund had been processed when it hadn't. Saved answers from a much stronger model had the same kind of mistake: a "confirmation email" that was never sent.

## Known limitations

- **Payments and emails are demos.** Approved refunds and emails are recorded in the app, but no money moves and no email is sent. Connecting real services is the next step for production.
- **There is one owner password,** not separate user accounts. Visitors can read every run.
- **The claim check covers refunds, emails and memory deletions in English.** Other kinds of false statements still depend on the critic model.
- **Free tiers are slow for big jobs.** The 500-question test took about three days of free quota.

## Learn more

| Document | What is in it |
|---|---|
| [docs/GUIDE.md](docs/GUIDE.md) | Setup, deployment, configuration, API, evals and project layout |
| [RESEARCH.md](RESEARCH.md) | The papers behind each feature, and detailed test results |
| [evals/](evals) | The test questions, the grader and the raw answers |
