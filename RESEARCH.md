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
| **arXiv tool** | `tools.arxiv_search` | — | The researcher can find and cite papers through the free arXiv API. |

## Free models (checked December 2026)

| Provider | Free tier (no card) | Strong model (planner/supervisor/critic) | Fast model (workers) |
|---|---|---|---|
| Groq | ~30 req/min, ~1,000 req/day | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` (or `llama-3.3-70b-versatile`) |
| Cerebras | ~30 req/min, ~1M tokens/day | `gpt-oss-120b` | `qwen-3.8-27b` |
| Google AI Studio | ~5–15 req/min | `gemini-3.8-flash` | `gemini-3.8-flash` |
| OpenRouter | 20 req/min, 50 req/day | `openai/gpt-oss-120b:free` | `meta-llama/llama-3.3-70b-instruct:free` |
| Ollama (local) | unlimited, offline | `qwen3:8b` (needs ~8 GB RAM) | same |

Limits change often. Check each provider's console. `app/llm.py` refuses `openai`/`anthropic` and any OpenRouter model id that does not end in `:free`.

A good free setup is `SUPERVISOR_PROVIDER=groq`, `WORKER_PROVIDER=cerebras`, `FALLBACK_PROVIDER=gemini,ollama`. It spreads requests over two free quotas and falls back when one is rate-limited.
