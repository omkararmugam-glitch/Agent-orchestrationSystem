# Agent Orchestration System

A multi-agent system with **supervisor delegation, tool use, persistent memory and human-in-the-loop escalation**, using **free AI only** (no paid OpenAI / Anthropic).

| Layer | Tech |
|---|---|
| Orchestration | Python + **LangGraph** (supervisor → worker agents, checkpointed graph) |
| AI (free) | **Groq free tier** (Llama 3.3 70B / 3.1 8B) or **Ollama** (local, offline), with automatic fallback between them. An `offline` rule-based mode runs with no AI at all. |
| Memory | **PostgreSQL** (runs, timeline, escalations, LangGraph checkpoints) + **ChromaDB** (long-term semantic memory) |
| Queue | **Redis + Celery** (runs and resumes are background jobs) |
| Frontend | **Streamlit** dashboard over a **FastAPI** backend |

## How it works

```
             ┌──────── recall  (ChromaDB: memories from earlier runs)
             ▼
       ┌─► supervisor ──► researcher ⇄ tools (wikipedia_search, fetch_url, search/save_memory)
       │       │      ──► analyst    ⇄ tools (calculator, current_datetime)
       │       │      ──► writer     ⇄ tools (send_email*, save/delete_memory*)
       │       │      ──► human      ← pauses: supervisor asks the operator a question
       │       └──────► finish  → saves a run summary to ChromaDB
       └────── every worker reports back to the supervisor
   * sensitive tools pause the run for human approval before they execute
```

* **Supervisor delegation** – the supervisor LLM picks exactly one next step (a worker, `human`, or `FINISH`) and writes instructions. It never does the work itself. A step budget (`MAX_SUPERVISOR_STEPS`) escalates to a human instead of looping forever.
* **Tool use** – each worker runs its own tool loop with a private scratchpad, and only the result goes back into the shared team transcript.
* **Persistent memory**
  * *Short-term*: every graph step is checkpointed in Postgres, so a run paused for a human can resume hours later in a **different Celery worker**.
  * *Long-term*: facts and run summaries go into ChromaDB and are recalled at the start of every new run. Embeddings are free: a built-in hashing embedder, or a local Ollama model (`OLLAMA_EMBED_MODEL=nomic-embed-text`).
* **Human-in-the-loop escalation** (LangGraph `interrupt`):
  1. *Questions*: the supervisor escalates ambiguous, risky (money, legal, deletion…) or stuck tasks.
  2. *Tool approvals*: tools listed in `SENSITIVE_TOOLS` (`send_email`, `delete_memory`) never run until a human approves. Rejections are reported back to the agent.
  Both show up in the dashboard's **Human inbox**. Answering re-queues the run.

## Quick start (no Docker, about 2 minutes)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then edit it, see "Free AI setup" below
uvicorn app.api:app --port 8080          # terminal 1
streamlit run ui/streamlit_app.py        # terminal 2  → http://localhost:8501
```
Without `DATABASE_URL` / `REDIS_URL` / `CHROMA_HOST` it uses SQLite, in-process jobs and embedded Chroma under `./data`, so nothing else needs installing.

## Full stack with Docker (Postgres, Redis, Celery, Chroma)

```bash
cp .env.example .env   # add your free GROQ_API_KEY
docker compose up --build
```
Dashboard at http://localhost:8501, API docs at http://localhost:8080/docs.

## Free AI setup

Pick one or both (set `SUPERVISOR_PROVIDER`, `WORKER_PROVIDER`, `FALLBACK_PROVIDER` in `.env`):

* **Groq (free cloud, fastest)**: create a key at https://console.groq.com/keys (no credit card) and set `GROQ_API_KEY`. The free tier is rate-limited. With `FALLBACK_PROVIDER=ollama`, requests fall back to your local model when you hit the limit.
* **Ollama (free, local, private)**: install from https://ollama.com, then `ollama pull qwen2.5:7b`. Set providers to `ollama`. You need a model that supports tool calling (qwen2.5, llama3.1, mistral-nemo…).
* **offline**: no AI. A rule-based stand-in that shows the full flow (delegation, memory, escalations). It's used by the tests.

`openai` / `anthropic` are deliberately rejected by `app/llm.py`.

## Try these tasks
* `What is 15% of 2400?` → researcher → analyst (calculator) → writer
* `Email a summary of LangGraph to me@example.com` → writer asks approval for `send_email`
* `Issue a refund for order 991` → supervisor escalates with a question

## API
| Method | Path | |
|---|---|---|
| POST | `/runs` `{"task": "..."}` | start a run |
| GET | `/runs`, `/runs/{id}` | status, final answer, full timeline |
| GET | `/escalations?status=pending` | human inbox |
| POST | `/escalations/{id}/resolve` | `{"answer": "..."}` or `{"approved": true, "note": ""}` |
| GET/POST/DELETE | `/memories` | browse, search (`?q=`), add or delete long-term memory |
| GET | `/outbox` | emails sent after approval (demo stub) |

## Tests
```bash
pytest -q
```
End-to-end tests run on the free offline model: delegation, memory recall across runs, question escalation (approve and decline), tool approval and rejection, the API flow, and a check that paid providers are refused.

## Project layout
```
app/
  graph.py        LangGraph supervisor/worker graph, interrupts
  agents.py       worker roster, prompts, tool sets
  tools.py        calculator, wikipedia_search, fetch_url, memory, send_email…
  llm.py          free-provider factory (groq / ollama / offline) + fallback
  offline_llm.py  rule-based model for demos and tests
  vector_memory.py ChromaDB long-term memory
  db.py           SQLAlchemy models (Postgres/SQLite)
  checkpoint.py   LangGraph checkpointer (Postgres/SQLite)
  runner.py       runs/resumes a graph, logs events, records escalations
  worker.py       Celery app and tasks
  api.py          FastAPI backend
ui/streamlit_app.py  dashboard
```

## Ideas to extend it
* Add a worker: one `WorkerSpec` in `agents.py`. The supervisor picks it up automatically.
* Swap Streamlit for React and reuse the same API.
* Send real emails (SMTP) in `tools.send_email`. The approval gate already protects it.
