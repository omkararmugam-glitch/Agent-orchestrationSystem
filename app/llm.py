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

import re
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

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
STRONG_ROLES = {"supervisor", "planner", "critic", "reflector", "solver", "verifier", "judge"}
SOLVER_ROLES = {"solver", "verifier", "judge"}


def model_name(provider: str, role: str) -> str:
    _, _, sup_attr, wrk_attr, _ = OPENAI_COMPATIBLE[provider]
    return getattr(settings, sup_attr if role in STRONG_ROLES else wrk_attr)


EXTRA_MODELS_ATTR = {p: f"{p}_extra_models" for p in OPENAI_COMPATIBLE}
PROVIDER_ORDER = ["groq", "cerebras", "gemini", "openrouter"]  # free providers added automatically when keyed


def _build(provider: str, role: str, model: str | None = None) -> BaseChatModel:
    provider = provider.lower().strip()
    if provider not in FREE_PROVIDERS:
        raise ValueError(f"Provider '{provider}' is not allowed. Use one of {sorted(FREE_PROVIDERS)} (free only).")

    if provider == "offline":
        from app.offline_llm import OfflineChatModel

        return OfflineChatModel(role=role)

    from langchain_openai import ChatOpenAI  # generic OpenAI-compatible client, no OpenAI account needed

    if provider == "gemini":
        ChatOpenAI = _gemini_class()  # noqa: N806

    if provider == "ollama":
        return ChatOpenAI(model=model or settings.ollama_model, api_key="ollama",
                          base_url=settings.ollama_base_url.rstrip("/") + "/v1", temperature=0, timeout=300)

    base_url, key_attr, _, _, signup = OPENAI_COMPATIBLE[provider]
    key = getattr(settings, key_attr)
    if not key:
        raise RuntimeError(f"{key_attr.upper()} is empty. Get a free key at {signup}")
    model = model or model_name(provider, role)
    if provider == "openrouter" and not model.endswith(":free"):
        raise ValueError(f"OpenRouter model '{model}' is not a free variant. Use a model id ending in ':free'.")
    # One quick retry only: on a quota error it is faster to move on to the next free model.
    extra = {}
    if role in SOLVER_ROLES:
        # Think properly before answering. Without this, Gemini Flash-Lite barely reasons on hard questions.
        if provider == "gemini" or "gpt-oss" in model:
            extra["reasoning_effort"] = settings.solver_reasoning_effort
        return ChatOpenAI(model=model, api_key=key, base_url=base_url(), temperature=0, max_retries=0, timeout=150, **extra)
    return ChatOpenAI(model=model, api_key=key, base_url=base_url(), temperature=0, max_retries=1, timeout=60)


_SIGNATURES: dict[str, str] = {}  # tool-call id -> Gemini's thought signature, needed to send that call back
NO_SIGNATURE = "skip_thought_signature_validator"  # documented placeholder for calls made by another model


def _gemini_class():
    """ChatOpenAI that keeps Gemini's thought signatures. Without them Gemini rejects its own earlier tool calls, and when
    they are sent as plain text instead it tends to run the same tool again and again."""
    from langchain_openai import ChatOpenAI

    class GeminiChat(ChatOpenAI):
        def _create_chat_result(self, response, generation_info=None):
            d = response if isinstance(response, dict) else response.model_dump()
            for ch in d.get("choices") or []:
                for tc in (ch.get("message") or {}).get("tool_calls") or []:
                    sig = ((tc.get("extra_content") or {}).get("google") or {}).get("thought_signature")
                    if sig and tc.get("id"):
                        if len(_SIGNATURES) > 2000:
                            _SIGNATURES.clear()
                        _SIGNATURES[tc["id"]] = sig
            return super()._create_chat_result(response, generation_info)

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            for m in payload.get("messages") or []:
                for tc in m.get("tool_calls") or []:
                    tc["extra_content"] = {"google": {"thought_signature": _SIGNATURES.get(tc.get("id"), NO_SIGNATURE)}}
            return payload

    return GeminiChat


class ProviderError(RuntimeError):
    """A failed model call, with the provider's own explanation (e.g. which quota ran out and for how long)."""


def _with_details(runnable: Runnable) -> Runnable:
    def call(inp, config):
        try:
            return runnable.invoke(inp, config)
        except Exception as e:  # noqa: BLE001
            body, cause = "", e
            while cause is not None and not body:
                body = str(getattr(getattr(cause, "response", None), "text", "") or "")
                cause = cause.__cause__
            # Gemini wraps its errors in a list, which the client library drops: "Error code: 429" and nothing else.
            quota = "; ".join(re.findall(r"per (?:day|minute) limit exceeded[^\\.]*", body))
            retry = re.search(r"retry in [\w.]+", body)
            extra = " ".join(x for x in (quota, retry.group(0) if retry else "") if x)
            raise ProviderError(f"{type(e).__name__}: {str(e)[:600]}" + (f" ({extra})" if extra else "")) from e
    return RunnableLambda(call, name="model-call")


def _provider_for(role: str) -> str:
    return settings.worker_provider if role not in STRONG_ROLES else settings.supervisor_provider


def _provider_models(provider: str, role: str) -> list[str]:
    """The provider's models for this role, best first: its role model, its other model, then extras."""
    if provider == "ollama":
        strong = settings.ollama_strong_model or settings.ollama_model
        return list(dict.fromkeys([strong, settings.ollama_model] if role in STRONG_ROLES else [settings.ollama_model]))
    if provider == "offline":
        return ["rules"]
    other = "researcher" if role in STRONG_ROLES else "supervisor"
    names = [model_name(provider, role), model_name(provider, other), *getattr(settings, EXTRA_MODELS_ATTR[provider])]
    return list(dict.fromkeys(names))


def _has_key(provider: str) -> bool:
    return provider in OPENAI_COMPATIBLE and bool(getattr(settings, OPENAI_COMPATIBLE[provider][1]))


def candidates(role: str) -> list[tuple[str, str]]:
    """Every free (provider, model) this role may use, in order: the configured provider's models, then
    FALLBACK_PROVIDER, then any other free provider that has a key. One quota running out never blocks a run."""
    primary = _provider_for(role).lower().strip()
    providers = [primary, *(p.strip().lower() for p in settings.fallback_provider.split(",") if p.strip())]
    if primary != "offline":
        providers += [p for p in PROVIDER_ORDER if _has_key(p)]
    core: list[tuple[str, str]] = []
    extras: list[tuple[str, str]] = []
    for p in dict.fromkeys(providers):
        if p in OPENAI_COMPATIBLE and not _has_key(p) and p != primary:
            continue  # a fallback without a key is skipped (the primary still errors loudly)
        if p not in FREE_PROVIDERS:
            raise ValueError(f"Provider '{p}' is not allowed. Use one of {sorted(FREE_PROVIDERS)} (free only).")
        models = _provider_models(p, role)
        core += [(p, m) for m in models[:2]]
        extras += [(p, m) for m in models[2:]]
    # Every provider's main models before any extra model: extras are capacity, not first choices
    # (e.g. Groq's qwen cuts long tool arguments such as email bodies at ~1,000 characters).
    return list(dict.fromkeys(core + extras))


def solver_candidates(avoid: list[str] | None = None, strong: bool = False) -> list[tuple[str, str]]:
    """Models for the solver route. `strong` puts the scarce strongest models first; otherwise they are the last resort, so
    they are not used up on questions that a program already checks. `avoid` holds model ids that already answered this question:
    they move to the back, so the second opinion comes from a different model whenever one is free."""
    pool = candidates("supervisor")
    if _provider_for("supervisor").lower().strip() in OPENAI_COMPATIBLE:
        everyday, best = ([tuple(x.split(":", 1)) for x in names if ":" in x]
                          for names in (settings.solver_models, settings.strong_solver_models))
        # OpenRouter ids end in ":free", which split(":", 1) keeps with the model. _build still refuses paid ones.
        rest = [c for c in pool if c not in best]
        order = best + everyday + rest if strong else everyday + rest + best
        pool = list(dict.fromkeys(c for c in order if _has_key(c[0])))
    family = {a.split("/")[-1] for a in avoid or []}
    return [c for c in pool if c[1].split("/")[-1] not in family] + [c for c in pool if c[1].split("/")[-1] in family]


def label(provider: str, model: str) -> str:
    return provider if provider == "offline" else f"{provider} · {model}"


def get_chat_model(role: str) -> BaseChatModel:
    """role = 'supervisor' | 'planner' | 'critic' | 'reflector' | a worker name."""
    provider, model = candidates(role)[0]
    return _build(provider, role, model)


def get_fallback_models(role: str) -> list[BaseChatModel]:
    out = []
    for provider, model in candidates(role)[1:]:
        try:
            out.append(_build(provider, role, model))
        except Exception:  # noqa: BLE001  (missing key etc.: skip that fallback)
            continue
    return out


# ------------------------------------------------------------------ quota tracking
QUOTA_HINT = re.compile(r"(?i)\b(429|rate.?limit|quota|resource.?exhausted|too many requests)")
BUSY_HINT = re.compile(r"(?i)\b(503|unavailable|overloaded|high demand|timed out|timeout)\b")  # provider busy: rest a minute
WAIT = re.compile(r"(?i)(?:try again|retry) in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?")


def cooldown_seconds(error: str) -> float:
    """How long to skip a model after a quota error: the wait the provider names, else a guess."""
    m = WAIT.search(error or "")
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0.0 for x in m.groups())
        return max(5.0, h * 3600 + mi * 60 + se)
    if re.search(r"(?i)per day|daily|RPD|TPD", error or ""):
        return 3600.0
    return 60.0


def blocked_models() -> dict[str, datetime]:
    """label -> time its quota frees up, for models that hit a quota recently."""
    from sqlalchemy import func, select

    from app.db import ModelCall, SessionLocal

    now = datetime.now(timezone.utc)
    try:
        with SessionLocal() as s:
            rows = s.execute(select(ModelCall.model, func.max(ModelCall.blocked_until))
                             .where(ModelCall.blocked_until.is_not(None)).group_by(ModelCall.model)).all()
    except Exception:  # noqa: BLE001  (table not created yet)
        return {}
    out = {}
    for name, until in rows:
        until = until if until is None or until.tzinfo else until.replace(tzinfo=timezone.utc)
        if until and until > now:
            out[name] = until
    return out


def _record(role: str, name: str, ok: bool, error: str | None, config) -> None:
    from app.db import ModelCall, SessionLocal

    run_id = ((config or {}).get("configurable") or {}).get("thread_id")
    blocked = None
    if not ok and error and QUOTA_HINT.search(error):
        blocked = datetime.now(timezone.utc) + timedelta(seconds=cooldown_seconds(error))
    elif not ok and error and BUSY_HINT.search(error):
        blocked = datetime.now(timezone.utc) + timedelta(seconds=60)
    try:
        with SessionLocal.begin() as s:
            s.add(ModelCall(run_id=run_id, role=role, model=name, ok=ok, error=(error or "")[:1000] or None,
                            blocked_until=blocked))
    except Exception:  # noqa: BLE001  (tracking must never break a run)
        pass


TIER_ROLE = {"strong": "supervisor", "light": "writer"}  # a role that already uses each tier's models


def build_chain(role: str, prepare: Callable[[BaseChatModel], Runnable], tier: str | None = None,
                cands: list[tuple[str, str]] | None = None) -> Runnable:
    """The role's model with every other free model as a fallback. Models whose quota ran out are moved
    to the back (not dropped, in case every model is limited). Each call is recorded for the dashboard.
    `tier` ("strong" | "light") overrides the role's default model tier (difficulty-aware routing)."""
    blocked = blocked_models()
    cands = cands or candidates(TIER_ROLE.get(tier or "", role))
    cands = [c for c in cands if label(*c) not in blocked] + [c for c in cands if label(*c) in blocked]
    chain = []
    for i, (provider, model) in enumerate(cands):
        try:
            llm = _build(provider, role, model)
        except Exception:  # noqa: BLE001
            if i == 0 and len(cands) == 1:
                raise
            continue
        name = label(provider, model)
        runnable = prepare(llm)
        chain.append(_with_details(runnable).with_listeners(
            on_end=lambda run, config, n=name: _record(role, n, True, None, config),
            on_error=lambda run, config, n=name: _record(role, n, False, str(run.error), config)))
    if not chain:
        provider, model = cands[0]
        _build(provider, role, model)  # raises the real configuration error
    full = chain[0].with_fallbacks(chain[1:]) if len(chain) > 1 else chain[0]
    if all(p in ("offline",) for p, _ in cands):
        return full
    return RunnableLambda(lambda inp, config: _invoke_waiting(full, inp, config), name=f"free-models:{role}")


def tool_turns_as_text(messages):
    """Gemini's OpenAI-compatible endpoint rejects earlier tool calls that lack Gemini's own "thought
    signature", which OpenAI-style clients don't keep. So for Gemini, earlier tool calls and their results
    are passed as plain text; the model can still call new tools."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    if not isinstance(messages, list):
        return messages
    out, buf = [], []

    def flush():
        if buf:
            out.append(HumanMessage(content="Tool calls you already made and their results:\n" + "\n".join(buf)))
            buf.clear()

    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            if str(m.content).strip():
                buf.append(str(m.content)[:500])
            buf.extend(f"- called {c['name']}({str(c['args'])[:300]})" for c in m.tool_calls)
        elif isinstance(m, ToolMessage):
            buf.append(f"  result of {m.name}: {str(m.content)[:2000]}")
        else:
            flush()
            out.append(m)
    flush()
    return out


MAX_WAIT_SECONDS = 70  # per-minute limits clear within a minute; daily ones don't, so fail fast on those
WAIT_ROUNDS = 3


def _invoke_waiting(runnable: Runnable, inp, config):
    """Every model in the pool failed. If the soonest quota frees up within a minute or so (per-minute
    limits: Groq allows ~10 requests and 8K tokens a minute), wait for it and try again."""
    for attempt in range(WAIT_ROUNDS + 1):
        try:
            return runnable.invoke(inp, config)
        except Exception as e:  # noqa: BLE001
            # The error raised is the first model's; a timeout or an overloaded provider clears just like a quota does.
            text = f"{type(e).__name__} {e}"
            if attempt == WAIT_ROUNDS or not (QUOTA_HINT.search(text) or BUSY_HINT.search(text)):
                raise
            blocked = blocked_models()
            if not blocked:
                raise
            wait = (min(blocked.values()) - datetime.now(timezone.utc)).total_seconds()
            if wait > MAX_WAIT_SECONDS:
                raise
            time.sleep(max(1.0, wait + 1))
