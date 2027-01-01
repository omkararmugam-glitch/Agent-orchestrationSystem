"""Central configuration, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader so we don't need python-dotenv."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #")[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


_load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip() and x.strip().lower() != "none"]


def _normalize_db_url(url: str) -> str:
    """Hosted Postgres providers (Neon, Supabase, Heroku-style) often give postgres:// URLs."""
    return "postgresql://" + url[len("postgres://"):] if url.startswith("postgres://") else url


@dataclass
class Settings:
    supervisor_provider: str = field(default_factory=lambda: _env("SUPERVISOR_PROVIDER", "offline"))
    worker_provider: str = field(default_factory=lambda: _env("WORKER_PROVIDER", "offline"))
    fallback_provider: str = field(default_factory=lambda: _env("FALLBACK_PROVIDER", ""))

    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_base_url: str = field(default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    groq_supervisor_model: str = field(default_factory=lambda: _env("GROQ_SUPERVISOR_MODEL", "openai/gpt-oss-120b"))
    groq_worker_model: str = field(default_factory=lambda: _env("GROQ_WORKER_MODEL", "openai/gpt-oss-20b"))

    # Other free, no-credit-card, OpenAI-compatible providers
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    openrouter_supervisor_model: str = field(default_factory=lambda: _env("OPENROUTER_SUPERVISOR_MODEL", "openai/gpt-oss-120b:free"))
    openrouter_worker_model: str = field(default_factory=lambda: _env("OPENROUTER_WORKER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_supervisor_model: str = field(default_factory=lambda: _env("GEMINI_SUPERVISOR_MODEL", "gemini-3.5-flash"))
    gemini_worker_model: str = field(default_factory=lambda: _env("GEMINI_WORKER_MODEL", "gemini-3.5-flash-lite"))
    cerebras_api_key: str = field(default_factory=lambda: _env("CEREBRAS_API_KEY"))
    cerebras_supervisor_model: str = field(default_factory=lambda: _env("CEREBRAS_SUPERVISOR_MODEL", "gpt-oss-120b"))
    cerebras_worker_model: str = field(default_factory=lambda: _env("CEREBRAS_WORKER_MODEL", "qwen-3.8-27b"))

    # Extra free models per provider, tried after the two above. Free tiers count quotas per model,
    # so every model in the pool adds daily capacity (Groq: ~100 requests/day per model).
    groq_extra_models: list[str] = field(default_factory=lambda: _list("GROQ_EXTRA_MODELS", "qwen/qwen3.8-27b"))
    cerebras_extra_models: list[str] = field(default_factory=lambda: _list("CEREBRAS_EXTRA_MODELS", ""))
    gemini_extra_models: list[str] = field(default_factory=lambda: _list("GEMINI_EXTRA_MODELS", "gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemma-4-31b-it"))
    openrouter_extra_models: list[str] = field(default_factory=lambda: _list("OPENROUTER_EXTRA_MODELS", ""))

    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen3:8b"))
    ollama_strong_model: str = field(default_factory=lambda: _env("OLLAMA_STRONG_MODEL"))  # optional bigger local model for hard steps
    ollama_embed_model: str = field(default_factory=lambda: _env("OLLAMA_EMBED_MODEL"))

    database_url: str = field(default_factory=lambda: _normalize_db_url(_env("DATABASE_URL", f"sqlite:///{DATA_DIR / 'app.db'}")))
    chroma_host: str = field(default_factory=lambda: _env("CHROMA_HOST"))
    chroma_port: int = field(default_factory=lambda: int(_env("CHROMA_PORT", "8000")))
    chroma_path: str = field(default_factory=lambda: _env("CHROMA_PATH", str(DATA_DIR / "chroma")))

    # Where long-term memory lives: chroma | sql | auto (sql when DATABASE_URL is Postgres and no CHROMA_HOST,
    # so a free hosted Postgres keeps memories on hosts that wipe local files, like Streamlit Cloud).
    memory_backend: str = field(default_factory=lambda: _env("MEMORY_BACKEND", "auto").lower())
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL"))
    max_supervisor_steps: int = field(default_factory=lambda: int(_env("MAX_SUPERVISOR_STEPS", "12")))
    # Research-backed reasoning features (see RESEARCH.md)
    planning_enabled: bool = field(default_factory=lambda: _env("PLANNING_ENABLED", "true").lower() == "true")
    critic_enabled: bool = field(default_factory=lambda: _env("CRITIC_ENABLED", "true").lower() == "true")
    max_revisions: int = field(default_factory=lambda: int(_env("MAX_REVISIONS", "1")))
    reflection_enabled: bool = field(default_factory=lambda: _env("REFLECTION_ENABLED", "true").lower() == "true")
    risk_keywords: list[str] = field(default_factory=lambda: [k.strip().lower() for k in _env(
        "RISK_KEYWORDS", "refund,payment,transfer,wire,delete,legal,contract,terminate").split(",")
        if k.strip() and k.strip().lower() != "none"])
    max_human_questions: int = field(default_factory=lambda: int(_env("MAX_HUMAN_QUESTIONS", "3")))
    # Difficulty-aware routing: the planner rates each task easy/hard; hard tasks get the strong model for
    # analysis and writing, easy ones use the light model for the critic too (saves free quota).
    routing_enabled: bool = field(default_factory=lambda: _env("ROUTING_ENABLED", "true").lower() == "true")
    # Self-contained questions go to two independent solvers (plus a judge if they disagree) instead of the full team.
    solver_enabled: bool = field(default_factory=lambda: _env("SOLVER_ENABLED", "true").lower() == "true")
    # Everyday models for the solvers, best first ("provider:model"). Models without a key are skipped, and the rest of the
    # pool follows as a fallback.
    solver_models: list[str] = field(default_factory=lambda: _list(
        "SOLVER_MODELS", "groq:openai/gpt-oss-120b,cerebras:gpt-oss-120b,gemini:gemini-3.5-flash-lite,"
                         "gemini:gemini-3.1-flash-lite,groq:openai/gpt-oss-20b,gemini:gemma-4-31b-it"))
    # The strongest free models allow only ~20 requests a day each. They are kept for answers that no program could check
    # (exam knowledge, interpretation) and for settling disagreements.
    strong_solver_models: list[str] = field(default_factory=lambda: _list(
        "STRONG_SOLVER_MODELS", "gemini:gemini-4-helium,gemini:gemini-helium,gemini:gemini-4-hydrogen,gemini:gemini-3.8-flash,"
                                "gemini:gemini-3.7-flash,gemini:gemini-3.6-flash,gemini:gemini-3.5-flash,gemini:gemini-3-flash-preview"))
    solver_reasoning_effort: str = field(default_factory=lambda: _env("SOLVER_REASONING_EFFORT", "high"))
    json_mode: bool = field(default_factory=lambda: _env("JSON_MODE", "true").lower() == "true")
    transcript_char_budget: int = field(default_factory=lambda: int(_env("TRANSCRIPT_CHAR_BUDGET", "8000")))
    sensitive_tools: set[str] = field(
        default_factory=lambda: {t.strip() for t in _env("SENSITIVE_TOOLS", "send_email,delete_memory,issue_refund").split(",") if t.strip()} | {"issue_refund"}  # refunds always need approval
    )
    refund_window_days: int = field(default_factory=lambda: int(_env("REFUND_WINDOW_DAYS", "30")))
    # Optional free search API with a free tier (no card). Without it, web_search uses DuckDuckGo's HTML page.
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY"))

    @property
    def uses_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


settings = Settings()
