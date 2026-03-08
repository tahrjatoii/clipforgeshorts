"""
ClipForge AI — Job Storage

In-memory store for development.
Swap `jobs` dict → Redis or PostgreSQL for production multi-worker deployments.

Production swap example (Redis):
    import redis, json
    r = redis.Redis()
    def update_job(job_id, **kwargs):
        data = json.loads(r.get(f"job:{job_id}") or "{}")
        data.update(kwargs)
        r.setex(f"job:{job_id}", 3600, json.dumps(data))  # expire after 1h
"""

from typing import Any

# Simple in-memory store: { job_id: { status, progress, current_step, clips, error } }
jobs: dict[str, dict] = {}


def update_job(job_id: str, **kwargs: Any):
    """Merge kwargs into the job record."""
    if job_id not in jobs:
        jobs[job_id] = {}
    jobs[job_id].update(kwargs)


def get_job(job_id: str) -> dict | None:
    return jobs.get(job_id)
