"""Celery app + tasks. With REDIS_URL unset, tasks run in-process (eager mode)."""
from __future__ import annotations

from celery import Celery

from app.config import settings
from app.db import init_db

broker = settings.redis_url or "memory://"
celery_app = Celery("agents", broker=broker, backend=settings.redis_url or None)
celery_app.conf.update(
    task_always_eager=not settings.redis_url,
    task_acks_late=True,            # a crashed worker's run gets re-delivered
    worker_prefetch_multiplier=1,   # agent runs are long; take one at a time
    task_serializer="json",
)

init_db()


@celery_app.task(name="agents.run")
def run_agents(run_id: str) -> str:
    from app.runner import start_run

    return start_run(run_id)


@celery_app.task(name="agents.resume")
def resume_agents(run_id: str, response: dict) -> str:
    from app.runner import resume_run

    return resume_run(run_id, response)


@celery_app.task(name="agents.recover")
def recover_agents(run_id: str) -> str:
    from app.runner import recover_run

    return recover_run(run_id)
