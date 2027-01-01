# Setup and reference guide

Everything beyond the [README](../README.md): configuration, deployment, the API, evals and how each part works.

## How it works

```
             ┌──────── recall  (ChromaDB: facts + lessons, ranked by relevance/recency/importance)
             ▼
           planner   (short numbered plan before any work)
             ▼
       ┌─► supervisor ──► researcher ⇄ tools (arxiv_search, wikipedia_search, fetch_url, search/save_memory)
       │       │      ──► analyst    ⇄ tools (calculator, current_datetime)
       │       │      ──► writer     ⇄ tools (send_email*, save/delete_memory*)
       │       │      ──► human      ← pauses: supervisor asks the operator a question
       │       └──────► critic  → "revise" sends issues back to the supervisor (max MAX_REVISIONS)
       │                  └─ "pass" → finish → saves a run summary + a Reflexion lesson to ChromaDB
       └────── every worker reports back to the supervisor
   * sensitive tools pause the run for human approval before they execute
```

Self-contained questions (maths, logic, exam questions, data in the prompt) take a shorter route first:

```
recall ─► solver ─► verifier (another free model, answers from scratch) ─ same answer ─► finish
             │            └─ different answers ─► judge ─► finish
             └─ needs research, memory, an order, an email… ─► planner and the full team above
```

* **Solver, verifier, judge** – each can run Python in a locked-down sandbox (`run_python`: maths modules only, no files, network or keys), \
so results are computed instead of guessed. Set `SOLVER_ENABLED=false` to always use the full team.
* **Supervisor delegation** – the supervisor LLM picks exactly one next step (a worker, `human`, or `FINISH`) and writes instructions. It never does the work itself. A step budget (`MAX_SUPERVISOR_STEPS`) escalates to a human instead of looping forever.
* **Planning and self-critique** – a planner writes a 2–5 step plan first, and a critic checks every proposed final answer before it is accepted. Both use the strongest free model. After each run, a reflector stores a one-sentence *lesson* that similar future runs recall. See [RESEARCH.md](../RESEARCH.md) for the papers.
* **Tool use** – each worker runs its own tool loop with a private scratchpad, and only the result goes back into the shared team transcript.
* **Persistent memory**
  * *Short-term*: every graph step is checkpointed in Postgres, so a run paused for a human can resume hours later in a **different Celery worker**.
  * *Long-term*: facts and run summaries go into ChromaDB and are recalled at the start of every new run. Embeddings are free: a built-in hashing embedder, or a local Ollama model (`OLLAMA_EMBED_MODEL=nomic-embed-text`).
* **Human-in-the-loop escalation** (LangGraph `interrupt`):
  1. *Questions*: the supervisor escalates ambiguous, risky (money, legal, deletion…) or stuck tasks.
  2. *Tool approvals*: tools listed in `SENSITIVE_TOOLS` (`send_email`, `delete_memory`, `issue_refund`) never run until a human approves. Rejections are reported back to the agent.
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

* **Groq (free cloud, fastest)**: create a key at https://console.groq.com/keys (no credit card) and set `GROQ_API_KEY`. The defaults are `openai/gpt-oss-120b` for the supervisor and `openai/gpt-oss-20b` for workers.
* **Cerebras / Gemini / OpenRouter (free cloud)**: set `CEREBRAS_API_KEY`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`. OpenRouter only accepts `:free` model ids. Using two providers, e.g. `SUPERVISOR_PROVIDER=groq` and `WORKER_PROVIDER=cerebras`, doubles your free quota.
* **Free model pool (runs all day)**: every free model you have a key for joins one pool: the configured provider's models first (Groq: gpt-oss-120b, gpt-oss-20b, then `GROQ_EXTRA_MODELS`), then `FALLBACK_PROVIDER`, then any other free provider with a key. When a model hits its quota (HTTP 429), the team moves to the next one and skips the tired model until its quota resets. Short per-minute limits are waited out. Groq's free tier gives about 100 requests a day per model, and a run takes 10 to 30. Each extra free key (Cerebras, Gemini, OpenRouter) adds more runs per day. The **System** page shows the pool, calls today and which models are resting, and each run lists the models it used.
* **Fallback chain**: `FALLBACK_PROVIDER=cerebras,gemini,ollama` tries each in order when the primary errors or hits a rate limit.
* **Ollama (free, local, private)**: install from https://ollama.com, then `ollama pull qwen3:8b`. Set providers to `ollama`. You need a model that supports tool calling (qwen3, qwen2.5, llama3.1…). `<think>` blocks from reasoning models are stripped automatically.
* **offline**: no AI. A rule-based stand-in that shows the full flow (delegation, memory, escalations). It's used by the tests.

`openai` / `anthropic` are deliberately rejected by `app/llm.py`.

## Deploy free on Streamlit Community Cloud

No server needed: when the Streamlit app can't reach a backend, it runs the agents **inside the app** (built-in mode: background threads, SQLite, embedded ChromaDB).

1. Merge the latest code into `main` (or pick this branch when you deploy).
2. On https://share.streamlit.io click **Create app**, then choose this repository and the branch.
3. **Main file path:** `ui/streamlit_app.py`. Streamlit installs `ui/requirements.txt` next to it, a smaller list without Postgres, Redis or uvicorn.
4. Under **Advanced settings → Secrets**, paste:
   ```toml
   GROQ_API_KEY = "gsk_..."   # free, no credit card: https://console.groq.com/keys
   APP_PASSWORD = "choose-a-long-password"   # only you can approve; visitors can look and try it
   ```
   With only this key, every role uses Groq. Without it, the app uses the offline rule-based model. See `.streamlit/secrets.toml.example` for the optional settings, such as extra free providers and a fallback chain.
5. Click **Deploy**. To change secrets later, open **App settings → Secrets**. The app restarts by itself.

Notes: in built-in mode, data lives on the app's temporary disk by default, which is wiped when Streamlit Cloud restarts or puts the app to sleep.

**To keep everything across restarts**, create a free Postgres database on [Neon](https://neon.com) (free plan: 1 GB per project) or Supabase, and add its connection string as the `DATABASE_URL` secret. Runs, paused runs waiting for a human, the outbox, refunds and long-term memory then all live in Postgres. Memory uses a `memories` table there (`MEMORY_BACKEND=auto` picks it whenever `DATABASE_URL` is Postgres). Or run `docker compose` for your own Postgres and Chroma. Set `API_URL` in secrets to use a separate backend instead, and set `EMBEDDED = "true"` to force built-in mode.

## Login

Set `APP_PASSWORD` before you share a link to the app, in `.env` or in Streamlit's secrets. Use a long one.

| | Visitor | Owner |
|---|---|---|
| Look at runs, requests, memory and the outbox | ✅ | ✅ |
| Start a run | ✅ up to `VISITOR_RUNS_PER_DAY` (default 20, shared by all visitors) | ✅ no limit |
| Approve, reject or answer a request | ❌ | ✅ |
| Delete runs, add or delete memories | ❌ | ✅ |

The owner logs in from the sidebar. Refreshing the page logs you out. API calls send the password as `Authorization: Bearer <password>`. Without `APP_PASSWORD` there is no login and everyone is the owner, which is only right on your own computer. Visitors can read every run, so don't put private information in a public demo.

## Crash recovery

A working run marks itself as alive every 15 seconds. When a run shows no sign of life for 90 seconds, the app continues it from its last saved step, so expect a wait of up to about two and a half minutes after a restart. After three recoveries the run is marked as failed. On Streamlit Cloud this needs a hosted `DATABASE_URL`, because the default disk is wiped on a restart.

## Frontend

The Streamlit app (`ui/`) has seven pages:

| Page | What it does |
|---|---|
| 🏠 Dashboard | Run counts, a quick-task box, recent runs and the team with each agent's tools |
| 🚀 Run a task | Example tasks, then a live view of the run that updates every 2 s while the team works |
| 📜 Runs | Search and filter every run. Each run has tabs: **Answer** (download as .md), **Agent flow** (graph of the path the run took through planner → supervisor → workers → critic), **Timeline** (each agent turn, tool calls and results, filter by agent), **Plan & review** (the plan, every supervisor decision with its reason, critic verdicts, human escalations) and **Raw** JSON. Rerun or delete from here. Deep link: `/runs?run=<id>` |
| 🙋 Human inbox | Answer questions (or one-click yes/no), approve or reject sensitive tools with an email preview, and see the history |
| 🧠 Memory | Counts by kind (lessons, facts, run summaries, taught by you), semantic search with relevance scores, add and forget memories |
| 📤 Outbox | Emails the agents "sent" after approval, linked to their runs |
| ⚙️ System | Which free model each role uses, reasoning features, limits, guardrails, workers and tools |

The theme is in `.streamlit/config.toml`. The UI only talks to the API (`API_URL`), so it can run on another machine.

## Try these tasks
* `Order A1001 arrived broken. Refund it in full.` → sign-off question → operations agent looks up the order → you approve `issue_refund` → it shows on the Outbox page's Refunds tab
* `Refund order A1002 in full.` → refused by the 30-day refund policy before you are even asked to approve
* `Find 3 recent papers on multi-agent LLM failure modes and summarise them` → researcher uses `arxiv_search`, writer cites them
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
| POST/DELETE | `/runs/{id}/rerun`, `/runs/{id}` | start the same task again, delete a finished run |
| GET | `/me` | owner or visitor, and whether a login is set |
| GET | `/system`, `/stats` | configuration and counts for the dashboard |

## Evals: measure every change

`evals/tasks.json` holds 11 harder, multi-step tasks, each scored automatically: multi-step maths, plan comparison, date spans, memory multi-hop, email with approval, refunds (allowed and refused by policy), ambiguous requests, and web research. Human answers to escalations are scripted.

```bash
python -m evals.run --label groq --provider groq                         # needs GROQ_API_KEY
python -m evals.run --label local --provider ollama --model qwen2.5:3b   # free, offline
python -m evals.run --provider offline --skip-web                        # smoke test, no AI
```
Each run prints a table and writes `evals/results/<label>.json` (pass/fail per check, seconds, LLM calls, human questions). See RESEARCH.md for before/after scores.

### Hard set: 500 questions

`evals/hard/test.jsonl` has 500 hard questions with known answers: MATH level 5 (110), MMLU-Pro 10-option exam questions in 14 subjects (140), BIG-Bench Hard logic tasks (130) and 120 generated business and tool questions (finance, working days, tables, memory, orders, routes, code tracing) whose answers are computed by code. `dev.jsonl` has 106 other questions and `dev-tools.jsonl` 20 more memory and order questions: develop on those, and use the 500 only to measure. Grading is done by code, never by a model.

```bash
pip install math-verify                                                       # only for grading
python -m evals.hard.run --set dev  --label my-change --provider groq --fallback gemini
python -m evals.hard.run --set test --label v1 --provider groq --fallback gemini   # run again to resume
```
**Result: 468 of 500 correct (93.6%)** on free models only; see RESEARCH.md for the breakdown and its limits.

A question takes about 5 model requests, so 500 questions need roughly 2 to 3 days of the free Groq + Gemini limits. The run saves after every question and continues where it stopped. Questions that could not run because the quotas were used up stay pending and are not scored.

## Tests
```bash
pytest -q
```
GitHub Actions runs the tests on every pull request, on SQLite and on PostgreSQL. To run them on your own PostgreSQL, set `TEST_DATABASE_URL` to an empty test database.

End-to-end tests run on the free offline model: delegation, memory recall across runs, question escalation (approve and decline), tool approval and rejection, the API flow, and a check that paid providers are refused. `tests/test_research_features.py` covers the planner, the bounded critic loop, Reflexion lessons, memory re-ranking, transcript compaction, the OpenRouter `:free` guard and the arXiv parser.

## Project layout
```
app/
  graph.py        LangGraph graph: planner, supervisor, workers, critic, interrupts
  agents.py       worker roster, prompts, tool sets
  solver.py       direct route for self-contained questions: solver, verifier, judge
  actions.py      checks that an answer only claims what the tools really did
  auth.py         owner password and visitor limits
  safe_http.py    opens public web pages only
  sandbox.py      locked-down process that runs the agents' Python
  payments.py     demo orders, refunds and the refund policy
  tools.py        calculator, wikipedia_search, fetch_url, memory, send_email…
  llm.py          free-provider factory (groq / cerebras / gemini / openrouter / ollama / offline) + fallback chain
  offline_llm.py  rule-based model for demos and tests
  vector_memory.py ChromaDB long-term memory
  db.py           SQLAlchemy models (Postgres/SQLite)
  checkpoint.py   LangGraph checkpointer (Postgres/SQLite)
  runner.py       runs/resumes a graph, logs events, records escalations, recovers runs after a crash
  worker.py       Celery app and tasks
  api.py          FastAPI backend
ui/streamlit_app.py  Streamlit entry point (navigation, sidebar)
ui/views/          one file per page
ui/uilib/          API client, theme, run-trace parser and run view
```

## Ideas to extend it
* Add a worker: one `WorkerSpec` in `agents.py`. The supervisor picks it up automatically.
* Swap Streamlit for React and reuse the same API.
* Send real emails (SMTP) in `tools.send_email`. The approval gate already protects it.
