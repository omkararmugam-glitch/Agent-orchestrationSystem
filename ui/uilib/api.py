"""Client for the agent backend.

Two modes, picked once per server process:
  * remote   - talk to the FastAPI backend at API_URL over HTTP (docker compose, local dev).
  * embedded - no backend reachable (e.g. Streamlit Community Cloud): load the same FastAPI app
               inside this Streamlit process and call it in memory. Runs execute in background
               threads, storage is SQLite + embedded ChromaDB. Set EMBEDDED=true to force it.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]  # repo root (holds the `app` package)


def _secrets_to_env() -> None:
    """Copy Streamlit secrets (top-level strings) into env vars so app.config sees them."""
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001  (no secrets file)
        return
    for k, v in items.items():
        if isinstance(v, (str, int, float, bool)) and not os.environ.get(k):
            os.environ[k] = str(v).lower() if isinstance(v, bool) else str(v)


_secrets_to_env()
API = (os.getenv("API_URL") or "http://localhost:8080").rstrip("/")


class ApiError(RuntimeError):
    pass


def _prepare_embedded_env() -> None:
    os.environ.setdefault("DATA_DIR", str(Path(tempfile.gettempdir()) / "agent-orchestration"))
    # A free Groq key alone is enough: use it for every role unless providers were set explicitly.
    for role in ("SUPERVISOR_PROVIDER", "WORKER_PROVIDER"):
        if not os.environ.get(role):
            os.environ[role] = "groq" if os.environ.get("GROQ_API_KEY") else "offline"
    for var in ("REDIS_URL", "CHROMA_HOST"):  # no queue or Chroma server in this mode
        os.environ[var] = ""
    # A free hosted Postgres (Neon, Supabase…) in DATABASE_URL keeps runs, paused runs and memories across
    # Streamlit Cloud restarts. Anything else (or nothing) means SQLite on the app's temporary disk.
    if not os.environ.get("DATABASE_URL", "").startswith(("postgres://", "postgresql://", "postgresql+psycopg://")):
        os.environ["DATABASE_URL"] = ""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


@st.cache_resource(show_spinner="Starting the agent team…")
def _backend() -> dict:
    force = os.getenv("EMBEDDED", "").lower() in ("1", "true", "yes")
    if not force:
        try:
            if httpx.get(API + "/health", timeout=2).json().get("ok"):
                return {"mode": "remote", "client": None}
        except Exception:  # noqa: BLE001
            pass
    _prepare_embedded_env()
    from fastapi.testclient import TestClient

    from app.api import app as fastapi_app

    return {"mode": "embedded", "client": TestClient(fastapi_app)}


def mode() -> str:
    return _backend()["mode"]


def _request(method: str, path: str, **kw):
    be = _backend()
    if password := st.session_state.get("password"):
        kw["headers"] = {"Authorization": f"Bearer {password}"}
    try:
        if be["mode"] == "embedded":
            r = be["client"].request(method, path, **kw)
        else:
            r = httpx.request(method, API + path, timeout=30, **kw)
    except httpx.HTTPError as e:
        raise ApiError(f"Cannot reach the backend at {API} ({type(e).__name__}). "
                       "Restart the app to switch to the built-in mode.") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(detail if r.status_code == 429 else f"{method} {path} failed ({r.status_code}): {detail}")
    return r.json()


def get(path: str, **params):
    return _request("GET", path, params={k: v for k, v in params.items() if v is not None} or None)


def post(path: str, json: dict | None = None):
    return _request("POST", path, json=json or {})


def delete(path: str):
    return _request("DELETE", path)


def safe_get(path: str, default=None, **params):
    """GET that shows a friendly error instead of crashing the page."""
    try:
        return get(path, **params)
    except ApiError as e:
        st.error(str(e), icon="🔌")
        return default


@st.cache_data(ttl=30, show_spinner=False)
def system_info() -> dict | None:
    try:
        return get("/system")
    except ApiError:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def models_info() -> dict | None:
    try:
        return get("/models")
    except ApiError:
        return None


def log_in(password: str) -> bool:
    """Keep the password for this browser session if the backend accepts it."""
    st.session_state["password"] = password.strip()
    try:
        if get("/me")["owner"]:
            return True
    except ApiError:
        pass
    st.session_state.pop("password", None)
    return False


def is_owner() -> bool:
    """Visitors can look around and start runs; the owner can also approve, answer and delete (see app/auth.py)."""
    return bool(st.session_state.get("owner"))


def where() -> str:
    return "built into this app" if mode() == "embedded" else API
