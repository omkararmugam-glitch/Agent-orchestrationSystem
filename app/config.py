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


@dataclass
class Settings:
    supervisor_provider: str = field(default_factory=lambda: _env("SUPERVISOR_PROVIDER", "offline"))
    worker_provider: str = field(default_factory=lambda: _env("WORKER_PROVIDER", "offline"))
    fallback_provider: str = field(default_factory=lambda: _env("FALLBACK_PROVIDER", ""))

    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_base_url: str = field(default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    groq_supervisor_model: str = field(default_factory=lambda: _env("GROQ_SUPERVISOR_MODEL", "llama-3.3-70b-versatile"))
    groq_worker_model: str = field(default_factory=lambda: _env("GROQ_WORKER_MODEL", "llama-3.1-8b-instant"))

    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b"))
    ollama_embed_model: str = field(default_factory=lambda: _env("OLLAMA_EMBED_MODEL"))

    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{DATA_DIR / 'app.db'}"))
    chroma_host: str = field(default_factory=lambda: _env("CHROMA_HOST"))
    chroma_port: int = field(default_factory=lambda: int(_env("CHROMA_PORT", "8000")))
    chroma_path: str = field(default_factory=lambda: _env("CHROMA_PATH", str(DATA_DIR / "chroma")))

    redis_url: str = field(default_factory=lambda: _env("REDIS_URL"))
    max_supervisor_steps: int = field(default_factory=lambda: int(_env("MAX_SUPERVISOR_STEPS", "12")))
    sensitive_tools: set[str] = field(
        default_factory=lambda: {t.strip() for t in _env("SENSITIVE_TOOLS", "send_email,delete_memory").split(",") if t.strip()}
    )

    @property
    def uses_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


settings = Settings()
