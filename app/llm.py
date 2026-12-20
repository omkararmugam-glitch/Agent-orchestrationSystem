"""Free-only LLM factory.

Supported providers (all free):
  * groq    - Groq Cloud free tier (OpenAI-compatible endpoint, free API key, no card)
  * ollama  - local models via Ollama's OpenAI-compatible endpoint (fully free, offline)
  * offline - deterministic rule-based model shipped with this repo (no AI, for demos/tests)

Paid OpenAI / Anthropic APIs are intentionally NOT used.
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from app.config import settings

FREE_PROVIDERS = {"groq", "ollama", "offline"}


def _build(provider: str, role: str) -> BaseChatModel:
    provider = provider.lower()
    if provider not in FREE_PROVIDERS:
        raise ValueError(f"Provider '{provider}' is not allowed. Use one of {sorted(FREE_PROVIDERS)} (free only).")

    if provider == "offline":
        from app.offline_llm import OfflineChatModel

        return OfflineChatModel(role=role)

    from langchain_openai import ChatOpenAI  # generic OpenAI-compatible client, no OpenAI account needed

    if provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is empty. Get a free key at https://console.groq.com/keys")
        model = settings.groq_supervisor_model if role == "supervisor" else settings.groq_worker_model
        return ChatOpenAI(model=model, api_key=settings.groq_api_key, base_url=settings.groq_base_url,
                          temperature=0, max_retries=2, timeout=60)

    # ollama
    return ChatOpenAI(model=settings.ollama_model, api_key="ollama",
                      base_url=settings.ollama_base_url.rstrip("/") + "/v1", temperature=0, timeout=300)


def get_chat_model(role: str) -> BaseChatModel:
    """role = 'supervisor' or a worker name."""
    provider = settings.supervisor_provider if role == "supervisor" else settings.worker_provider
    return _build(provider, role)


def get_fallback_model(role: str) -> BaseChatModel | None:
    fb = settings.fallback_provider
    primary = settings.supervisor_provider if role == "supervisor" else settings.worker_provider
    if not fb or fb == primary:
        return None
    try:
        return _build(fb, role)
    except Exception:
        return None
