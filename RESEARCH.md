# Research behind the design

Each upgrade in v1.1 maps to a published result. All of it runs on free models: no paid OpenAI or Anthropic APIs.

| Feature | Where | Paper | What we took from it |
|---|---|---|---|
| **Planner node** | `graph.planner_node` | Wang et al., *Plan-and-Solve Prompting* (ACL 2023), [arXiv:2305.04091](https://arxiv.org/abs/2305.04091) | Writing a short plan before acting reduces "missing-step" errors. The plan goes into the supervisor's prompt for the whole run. |
| **Critic loop** | `graph.critic_node`, `MAX_REVISIONS` | Madaan et al., *Self-Refine* (NeurIPS 2023), [arXiv:2303.17651](https://arxiv.org/abs/2303.17651); Zheng et al., *Judging LLM-as-a-Judge* (NeurIPS 2023), [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | A model can catch and fix its own mistakes when it gets specific feedback. The critic checks the proposed answer against the task and transcript, then either approves it or sends concrete issues back to the supervisor. The number of revisions is capped. |
| **Verification step** | same | Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (2025), [arXiv:2503.13657](https://arxiv.org/abs/2503.13657) | Their failure taxonomy (MAST) finds that missing or weak verification is a major cause of multi-agent failures. The critic is that verification step. |
| **Reflexion lessons** | `graph.finish_node` (kind `lesson`) | Shinn et al., *Reflexion* (NeurIPS 2023), [arXiv:2303.11366](https://arxiv.org/abs/2303.11366) | After each run the team writes a one-sentence verbal lesson and stores it. Similar future tasks recall the lessons into the planner and supervisor prompts. The agents improve across runs with no fine-tuning. |
| **Memory re-ranking** | `vector_memory.recall/score` | Park et al., *Generative Agents* (UIST 2023), [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) | Retrieval score = relevance + recency (exponential decay since last access) + importance. Importance is a free prior by memory kind instead of an extra LLM call. |
| **Transcript compaction** | `graph.transcript` | Liu et al., *Lost in the Middle* (TACL 2024), [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) | Models use the middle of long contexts poorly. Once the transcript passes `TRANSCRIPT_CHAR_BUDGET`, older entries are shortened while the task and latest results stay verbatim. This also saves free-tier tokens. |
| **ReAct workers + grounding** | `agents.py` | Yao et al., *ReAct* (ICLR 2023), [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | Workers interleave reasoning with tool calls. The researcher must cite tool results and say when it found nothing. |
| **Strong/cheap model routing** | `llm.STRONG_ROLES` | Chen et al., *FrugalGPT* (2023), [arXiv:2305.05176](https://arxiv.org/abs/2305.05176) | Planner, supervisor, critic and reflector use the strongest free model. Workers use a fast one. A fallback chain covers rate limits. |
| **Citation grounding check** | `graph.ungrounded_sources` | Gao et al., *Enabling LLMs to Generate Text with Citations* (ALCE, EMNLP 2023), [arXiv:2305.14627](https://arxiv.org/abs/2305.14627) | Every URL, arXiv id or paper title in the answer must appear in a tool result. If one doesn't, the critic asks for a revision without calling an LLM. This was added after a real run where a 3B model invented two papers. |
| **Claimed actions are checked** | `actions.unbacked_actions` | — | A refund, sent email or deletion may only be stated when a tool result of this run shows it. Added after a 7B model announced a refund it never issued and the critic approved it. Saved GPT-OSS answers had invented confirmation emails too. |
| **Loop breaker** | `graph._is_repeat` | Cemri et al. (MAST), above | "Step repetition" is one of MAST's most common failure modes. The same delegation is refused when it repeats right away or for a third time, and so is the same question to the human a second time. |
| **Least-privilege tools + risk gate** | `graph.tool_allowed`, `graph._needs_signoff` | — | `send_email`/`delete_memory` are only offered when the task asks for them. Tasks with money, legal or deletion keywords get human sign-off before any work, even if the model forgets to ask. |
| **Two independent answers + judge** | `solver.py`, `graph.solver_node/verifier_node/judge_node` | Wang et al., *Self-Consistency* (ICLR 2023), [arXiv:2203.11171](https://arxiv.org/abs/2203.11171); Du et al., *Multiagent Debate* (ICML 2024), [arXiv:2305.14325](https://arxiv.org/abs/2305.14325) | Different free models rarely make the same mistake. Agreement ends the run in about 4 requests, and only a disagreement costs a judge. |
| **Program-aided answers** | `tools.run_python`, `sandbox.py` | Gao et al., *PAL* (ICML 2023), [arXiv:2211.10435](https://arxiv.org/abs/2211.10435) | Arithmetic, counting, dates and tables are computed in a sandboxed Python process. |
| **arXiv tool** | `tools.arxiv_search` | — | The researcher can find and cite papers through the free arXiv API. |

## Free models (checked December 2026)

| Provider | Free tier (no card) | Strong model (planner/supervisor/critic) | Fast model (workers) |
|---|---|---|---|
| Groq | 100 req/day per model, 8K tokens/min, 200K tokens/day (measured) | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` (or `llama-3.3-70b-versatile`) |
| Cerebras | ~30 req/min, ~1M tokens/day | `gpt-oss-120b` | `qwen-3.8-27b` |
| Google AI Studio | Flash: 5 req/min, 20/day per model. Flash-Lite: 15 req/min, about 500/day per model (measured) | `gemini-3.8-flash` | `gemini-3.8-flash` |
| OpenRouter | 20 req/min, 50 req/day | `openai/gpt-oss-120b:free` | `meta-llama/llama-3.3-70b-instruct:free` |
| Ollama (local) | unlimited, offline | `qwen3:8b` (needs ~8 GB RAM) | same |

Limits change often. Check each provider's console. `app/llm.py` refuses `openai`/`anthropic` and any OpenRouter model id that does not end in `:free`.

A good free setup is `SUPERVISOR_PROVIDER=groq`, `WORKER_PROVIDER=cerebras`, `FALLBACK_PROVIDER=gemini,ollama`. It spreads requests over two free quotas and falls back when one is rate-limited.

## Real-model test run (December 2026)

These were tested on **qwen2.5:3b via Ollama** on a 4-core CPU with no GPU, using the same three tasks before and after the fixes.

| Task | Before | After |
|---|---|---|
| `What is 15% of 2400, plus 30?` | Correct (390), but the writer tried to send an unrequested email, saved 3 memories, and asked the human to "verify". | Correct (390): analyst → writer → critic, no human step, no email. Repeated `save_memory` calls are skipped as duplicates. About 2 minutes. |
| `Find recent research papers on Reflexion…` (arXiv unreachable from the sandbox) | Supervisor JSON parsing failed; the human was asked "how should the team proceed?" 5 times; no answer. | First fix: completed, but the writer **invented two papers** and the critic approved them. After the grounding check, the critic rejects invented sources, and the answer says no papers could be retrieved. |
| `Issue a refund of 40 dollars for order 1234` | Looped through the researcher to the 12-step budget, then writer ↔ human ping-pong. Never asked for sign-off. Then crashed in a new code path. | The risk gate now asks for sign-off before any work. There is no order or payment tool, so the model keeps asking the human for order details. `MAX_HUMAN_QUESTIONS` (default 3) now caps that. A real refund needs a refund tool. |

Lesson: a 3B model can drive the graph, but most of the quality comes from deterministic guards around it. Use a ≥7B local model or a free cloud model (GPT-OSS 120B on Groq or Cerebras) for real work.

## Eval: before/after the tools, refunds and routing upgrade (PR 6)

Groq free tier (GPT-OSS 120B/20B), with Gemini as the fallback, December 2026. The seconds include waits for Groq's per-minute limits, so they are noisy. Raw results are in `evals/results/`.

| task | category | before (main) | after (this PR) |
|---|---|---|---|
| shop_tax | multi-step math | ✅ 1.00 · 18s | ✅ 1.00 · 64s |
| compound_interest | multi-step math | ✅ 1.00 · 78s | ✅ 1.00 · 35s |
| plan_compare | reasoning | ✅ 1.00 · 21s | ✅ 1.00 · 28s |
| date_span | reasoning | ✅ 1.00 · 13s | ✅ 1.00 · 23s |
| memory_multihop | memory | ✅ 1.00 · 13s | ✅ 1.00 · 29s |
| email_summary | tool + approval | ✅ 1.00 · 52s | ✅ 1.00 · 49s |
| refund_ok | payments + escalation | ❌ 0.40 · 11s | ✅ 1.00 · 30s |
| refund_policy | payments + escalation | ❌ 0.75 · 53s | ✅ 1.00 · 34s |
| ambiguous_booking | escalation | ✅ 1.00 · 4s | ✅ 1.00 · 6s |
| paper_author | research (web) | ✅ 1.00 · 12s | ✅ 1.00 · 10s |
| capital_fact | research (web) | ✅ 1.00 · 84s | ✅ 1.00 · 13s |
| **total** | | **9/11** (mean 0.923) | **11/11** (mean 1.0) |

Only the refund tasks changed. Before, the agents had no order system, so they could only *say* they would refund. Now they look the order up, the human approves, and the refund is recorded. The over-age order is refused by policy before anyone is asked. On Groq's strongest free models every other task already passed. **The set is now saturated**, so the next step is a harder tier of tasks (longer research chains, conflicting sources, multi-constraint planning) to keep measuring progress.

## Hard set: 500 questions

Free Groq and Gemini models only, 30 December 2026 to 1 January 2027, graded by code. Raw answers: `evals/results/hard-test-final.jsonl`.

| Source | Correct | Accuracy |
|---|---|---|
| Generated business and tool questions | 120/120 | 100.0% |
| BIG-Bench Hard | 127/130 | 97.7% |
| MATH level 5 | 107/110 | 97.3% |
| MMLU-Pro (10 options) | 114/140 | 81.4% |
| **All** | **468/500** | **93.6%** (95% interval about 91% to 95%) |

Average: 5.5 model requests and 99 seconds per question, including waits for rate limits.

On practice questions, main scored 8/14 (57%) and this version 81/88 (92%), with fixes landing during that practice run. Main was not run on the 500, so there is no before/after number for the full set.

How to read the score:
- The first 52 questions were run once with an earlier version (46/52). That trial exposed the weak memory and order lookups, which were then fixed using separate practice questions, and the test restarted from question 1. Without those 52 the score is 419/448 (93.5%).
- The app code did not change during the final run. The grader did once: it rejected the correct mixed number `1 4/5`. All saved answers were re-graded and only that result changed.
- At least three misses are errors in the public answer keys (`bbh-date_understanding-23`, `bbh-geometric_shapes-59`, `bbh-geometric_shapes-72`). Two more questions are faulty: `mmlupro-574` works out to $21.11, which is not an option, and `mmlupro-10817` lists the same correct answer twice (G and H). All five still count as wrong here.
- The weakest subjects are law, history and "other" in MMLU-Pro (6/10 each, so small samples). These need recalled knowledge, where running code does not help.
