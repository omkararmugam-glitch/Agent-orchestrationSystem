import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.update({"DATA_DIR": _tmp, "SUPERVISOR_PROVIDER": "offline", "WORKER_PROVIDER": "offline",
                   "FALLBACK_PROVIDER": "", "DATABASE_URL": os.getenv("TEST_DATABASE_URL", ""), "APP_PASSWORD": "", "MEMORY_BACKEND": "chroma", "REDIS_URL": "", "CHROMA_HOST": ""})

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _empty_memory():
    """Every test starts without memories, so the order of the tests doesn't matter."""
    from app import vector_memory

    for m in vector_memory.list_memories(limit=10000):
        vector_memory.forget(m["id"])
