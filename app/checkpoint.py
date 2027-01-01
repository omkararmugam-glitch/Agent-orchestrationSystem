"""LangGraph checkpointer: Postgres in production, SQLite locally. Gives every run durable
short-term memory, which is what lets a paused run resume later in a different worker process."""
from __future__ import annotations

import sqlite3
import threading
from functools import lru_cache

from app.config import DATA_DIR, settings


@lru_cache
def get_checkpointer():
    if settings.uses_postgres:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
        # A pool that checks each connection first: hosted databases (Neon) close idle ones, and a single connection that
        # was closed would make every later run fail until a restart.
        pool = ConnectionPool(url, min_size=1, max_size=5, check=ConnectionPool.check_connection, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
    else:
        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(sqlite3.connect(str(DATA_DIR / "checkpoints.db"), check_same_thread=False))
    saver.setup()
    return saver


@lru_cache
def _build():
    from app.graph import build_graph

    return build_graph(get_checkpointer())


_build_lock = threading.Lock()


def get_graph():
    with _build_lock:  # two runs that start together must share one graph and one database connection
        return _build()
