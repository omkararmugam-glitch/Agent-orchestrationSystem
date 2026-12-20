"""LangGraph checkpointer: Postgres in production, SQLite locally. Gives every run durable
short-term memory, which is what lets a paused run resume later in a different worker process."""
from __future__ import annotations

import sqlite3
from functools import lru_cache

from app.config import DATA_DIR, settings


@lru_cache
def get_checkpointer():
    if settings.uses_postgres:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg import Connection
        from psycopg.rows import dict_row

        url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
        conn = Connection.connect(url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
    else:
        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(sqlite3.connect(str(DATA_DIR / "checkpoints.db"), check_same_thread=False))
    saver.setup()
    return saver


@lru_cache
def get_graph():
    from app.graph import build_graph

    return build_graph(get_checkpointer())
