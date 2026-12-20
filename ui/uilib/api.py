"""Thin HTTP client for the FastAPI backend, with short-lived caching for read calls."""
from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8080").rstrip("/")


class ApiError(RuntimeError):
    pass


def _request(method: str, path: str, **kw):
    try:
        r = httpx.request(method, API + path, timeout=30, **kw)
    except httpx.HTTPError as e:
        raise ApiError(f"Cannot reach the backend at {API} ({type(e).__name__}). Is `uvicorn app.api:app` running?") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"{method} {path} failed ({r.status_code}): {detail}")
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


def backend_up() -> bool:
    try:
        return bool(get("/health").get("ok"))
    except ApiError:
        return False
