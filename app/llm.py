"""Free-only LLM factory.

Supported providers (all free, no credit card):
  * groq       - Groq Cloud free tier (fast; GPT-OSS 120B, Llama 3.3 70B)
  * cerebras   - Cerebras Cloud free tier (very fast; GPT-OSS 120B, Qwen)
  * gemini     - Google AI Studio free tier via its OpenAI-compatible endpoint
  * openrouter - OpenRouter, restricted to ":free" model variants only
  * ollama     - local models via Ollama (fully free, offline)
  * offline    - deterministic rule-based model shipped with this repo (no AI, for demos/tests)

Paid OpenAI / Anthropic APIs are intentionally NOT used. FALLBACK_PROVIDER may list several
providers, comma-separated; they are tried in order when the primary errors (e.g. a rate limit).
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from app.config import settings

# provider -> (base_url, api-key attribute, supervisor-model attribute, worker-model attribute, signup url)
OPENAI_COMPATIBLE = {
    "groq": (lambda: settings.groq_base_url, "groq_api_key", "groq_supervisor_model", "groq_worker_model",
             "https://console.groq.com/keys"),
    "cerebras": (lambda: "https://api.cerebras.ai/v1", "cerebras_api_key", "cerebras_supervisor_model",
                 "cerebras_worker_model", "https://cloud.cerebras.ai"),
    "gemini": (lambda: "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key",
               "gemini_supervisor_model", "gemini_worker_model", "https://aistudio.google.com/apikey"),
    "openrouter": (lambda: "https://openrouter.ai/api/v1", "openrouter_api_key", "openrouter_supervisor_model",
                   "openrouter_worker_model", "https://openrouter.ai/keys"),
}
FREE_PROVIDERS = {*OPENAI_COMPATIBLE, "ollama", "offline"}
# Roles that need the strongest model: routing, planning and judging (see RESEARCH.md).
STRONG_ROLES = {"supervisor", "planner", "critic", "reflector"}


def model_name(provider: str, role: str) -> str:
    _, _, sup_attr, wrk_attr, _ = OPENAI_COMPATIBLE[provider]
    return getattr(settings, sup_attr if role in STRONG_ROLES else wrk_attr)


def _build(provider: str, role: str) -> BaseChatModel:
    provider = provider.lower().strip()
    if provider not in FREE_PROVIDERS:
        raise ValueError(f"Provider '{provider}' is not allowed. Use one of {sorted(FREE_PROVIDERS)} (free only).")

    if provider == "offline":
        from app.offline_llm import OfflineChatModel

        return OfflineChatModel(role=role)

    from langchain_openai import ChatOpenAI  # generic OpenAI-compatible client, no OpenAI account needed

    if provider == "ollama":
        return ChatOpenAI(model=settings.ollama_model, api_key="ollama",
                          base_url=settings.ollama_base_url.rstrip("/") + "/v1", temperature=0, timeout=300)

    base_url, key_attr, _, _, signup = OPENAI_COMPATIBLE[provider]
    key = getattr(settings, key_attr)
    if not key:
        raise RuntimeError(f"{key_attr.upper()} is empty. Get a free key at {signup}")
    model = model_name(provider, role)
    if provider == "openrouter" and not model.endswith(":free"):
        raise ValueError(f"OpenRouter model '{model}' is not a free variant. Use a model id ending in ':free'.")
    return ChatOpenAI(model=model, api_key=key, base_url=base_url(), temperature=0, max_retries=2, timeout=60)


def _provider_for(role: str) -> str:
    return settings.worker_provider if role not in STRONG_ROLES else settings.supervisor_provider


def get_chat_model(role: str) -> BaseChatModel:
    """role = 'supervisor' | 'planner' | 'critic' | 'reflector' | a worker name."""
    return _build(_provider_for(role), role)


def _sibling_model(provider: str, role: str) -> BaseChatModel | None:
    """The same provider's other configured model. Free tiers count quotas per model (Groq: 100
    requests/day each for gpt-oss-120b and gpt-oss-20b), so switching model often gets past a 429."""
    provider = provider.lower().strip()
    if provider not in OPENAI_COMPATIBLE:
        return None
    other = "researcher" if role in STRONG_ROLES else "supervisor"
    if model_name(provider, other) == model_name(provider, role):
        return None
    try:
        return _build(provider, other)
    except Exception:  # noqa: BLE001
        return None


def get_fallback_models(role: str) -> list[BaseChatModel]:
    primary = _provider_for(role)
    sibling = _sibling_model(primary, role)
    out = [sibling] if sibling else []
    for fb in (p.strip() for p in settings.fallback_provider.split(",")):
        if not fb or fb == primary:
            continue
        try:
            out.append(_build(fb, role))
        except Exception:  # noqa: BLE001  (missing key etc.: skip that fallback)
            continue
    return out
