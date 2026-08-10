"""Background ingest jobs.

Ingesting a large PDF takes tens of seconds and is CPU-bound, so it runs in a
worker thread while the request returns immediately with a job id to poll.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio

from .. import ingest


@dataclass
class Job:
    """One ingest run tracked for UI polling."""

    id: str
    subject: str
    status: str = "running"  # running | done | failed
    log: list[str] = field(default_factory=list)
    error: str | None = None
    result: dict[str, Any] | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize job state for JSON API responses."""
        return {
            "id": self.id,
            "subject": self.subject,
            "status": self.status,
            "log": self.log,
            "error": self.error,
            "result": self.result,
            "elapsed": round((self.finished_at or time.time()) - self.started_at, 1),
        }


class JobManager:
    """In-memory registry of recent ingest jobs."""

    def __init__(self, keep: int = 50) -> None:
        """Create a job manager that retains at most `keep` completed jobs."""
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._keep = keep

    def get(self, job_id: str) -> Job | None:
        """Look up a job by id."""
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the newest jobs as JSON-ready dictionaries."""
        with self._lock:
            return [self._jobs[i].to_dict() for i in reversed(self._order[-limit:])]

    def _add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._keep:
                self._jobs.pop(self._order.pop(0), None)

    async def run_ingest(
        self,
        *,
        subject: str,
        sources: list[Path],
        db_dir: Path,
        title: str | None,
        description: str | None,
        with_embeddings: bool,
        on_success: Callable[[str], Any | Awaitable[Any]] | None = None,
    ) -> Job:
        """Run ingest in a worker thread and optionally invoke a success callback.

        Args:
            subject: Subject slug being indexed.
            sources: Source files to ingest.
            db_dir: Directory that will hold `index.sqlite3`.
            title: Optional corpus title override.
            description: Optional expertise description override.
            with_embeddings: Whether to embed chunks when available.
            on_success: Optional sync or async callback invoked with the subject name.

        Returns:
            The completed job record.
        """
        job = Job(id=uuid.uuid4().hex[:12], subject=subject)
        self._add(job)

        def work() -> None:
            def log(message: str) -> None:
                job.log.append(message)

            try:
                summary = ingest.build(
                    sources,
                    db_path=db_dir / "index.sqlite3",
                    subject=subject,
                    title=title,
                    description=description,
                    with_embeddings=with_embeddings,
                    verbose=False,
                    on_progress=log,
                )
                job.result = summary
                job.status = "done"
            except Exception as exc:  # surfaced to the UI rather than the console
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.log.append(traceback.format_exc(limit=3))
            finally:
                job.finished_at = time.time()

        await anyio.to_thread.run_sync(work)
        if job.status == "done" and on_success is not None:
            outcome = on_success(subject)
            if hasattr(outcome, "__await__"):
                await outcome
        return job
