"""One owner password (APP_PASSWORD). Visitors may look around and start a limited number of runs; only the owner can
approve or answer requests, delete anything or change the memory. With no APP_PASSWORD set, everyone is the owner, which is
only right on your own computer."""
from __future__ import annotations

import hmac
import time

from fastapi import Header, HTTPException

from app.config import settings


def is_owner(authorization: str | None) -> bool:
    if not settings.app_password:
        return True
    scheme, _, given = (authorization or "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(given.strip().encode(), settings.app_password.encode())


def viewer(authorization: str | None = Header(default=None)) -> bool:
    """True for the owner, False for a visitor. A wrong password is refused, slowly, so guessing takes long."""
    if is_owner(authorization):
        return True
    if authorization:
        time.sleep(1)
        raise HTTPException(401, "wrong password")
    return False


def owner_only(authorization: str | None = Header(default=None)) -> None:
    if not viewer(authorization):
        raise HTTPException(401, "log in as the owner to do this")
