"""The generation queue.

FIFO, one job at a time, in the *server* process -- the worker only ever sees
the job it is running, so a wedged worker can be killed without losing the
queue behind it.

Semantics, matching the three buttons Phase 1 defined:

* **Interrupt** stops the running job. The queue keeps going.
* **Stop & Unload All** stops the running job *and* drops everything queued,
  because the user's intent there is "stop, now, all of it".
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.log import get_logger

log = get_logger(__name__)

QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
ERROR = "error"
INTERRUPTED = "interrupted"
CANCELLED = "cancelled"

#: finished jobs kept for the UI to read back
HISTORY_LIMIT = 100


@dataclass
class Job:
    id: str
    kind: str
    params: dict[str, Any]
    status: str = QUEUED
    result: Any = None
    error: str | None = None
    queued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def position(self, pending: list[str]) -> int | None:
        try:
            return pending.index(self.id)
        except ValueError:
            return None

    def as_dict(self, pending: list[str] | None = None) -> dict[str, Any]:
        out = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "queued_at": self.queued_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "result": self.result,
        }
        if self.status == QUEUED and pending is not None:
            out["queue_position"] = self.position(pending)
        return out


class JobQueue:
    """One background thread, one job at a time."""

    def __init__(
        self,
        runner: Callable[[Job], Any],
        on_event: Callable[[dict], None] | None = None,
        limit: int = 32,
    ) -> None:
        self._runner = runner
        self._on_event = on_event
        self._limit = max(1, int(limit))

        self._queue: queue.Queue[str] = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.RLock()
        self._current: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="lunar-jobs", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._queue.put("")  # wake the loop
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    # -- submitting --------------------------------------------------------
    def submit(self, kind: str, params: dict[str, Any]) -> Job:
        with self._lock:
            pending = self._pending_ids()
            if len(pending) >= self._limit:
                raise RuntimeError(
                    f"the queue is full ({self._limit} waiting); "
                    "wait for it to drain or press Stop & Unload All"
                )
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=dict(params))
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._trim()
        self._queue.put(job.id)
        self._emit({"type": "job_queued", "job": job.as_dict(self._pending_ids())})
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pending = self._pending_ids()
            return {
                "running": self._current,
                "pending": pending,
                "jobs": [
                    self._jobs[job_id].as_dict(pending)
                    for job_id in self._order[-25:]
                ],
            }

    def clear_pending(self, reason: str = "cancelled") -> int:
        """Drop everything waiting. The running job is not touched here."""
        dropped = 0
        with self._lock:
            while True:
                try:
                    job_id = self._queue.get_nowait()
                except queue.Empty:
                    break
                job = self._jobs.get(job_id)
                if job is not None and job.status == QUEUED:
                    job.status = CANCELLED
                    job.error = reason
                    job.finished_at = time.time()
                    dropped += 1
        if dropped:
            log.info("dropped %s queued job(s): %s", dropped, reason)
            self._emit({"type": "queue_cleared", "dropped": dropped})
        return dropped

    # -- internals ---------------------------------------------------------
    def _pending_ids(self) -> list[str]:
        return [
            job_id
            for job_id in self._order
            if self._jobs[job_id].status == QUEUED
        ]

    def _trim(self) -> None:
        finished = [
            job_id
            for job_id in self._order
            if self._jobs[job_id].status
            in (COMPLETED, ERROR, INTERRUPTED, CANCELLED)
        ]
        while len(finished) > HISTORY_LIMIT:
            oldest = finished.pop(0)
            self._order.remove(oldest)
            self._jobs.pop(oldest, None)

    def _emit(self, event: dict) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:  # pragma: no cover
            log.exception("job event callback failed")

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if not job_id or self._stop.is_set():
                continue

            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != QUEUED:
                    continue
                job.status = RUNNING
                job.started_at = time.time()
                self._current = job_id

            self._emit({"type": "job_running", "job": job.as_dict()})
            try:
                result = self._runner(job)
                status = (result or {}).get("status") if isinstance(result, dict) else None
                job.result = result
                job.status = INTERRUPTED if status == "interrupted" else (
                    ERROR if status == "error" else COMPLETED
                )
                if job.status == ERROR and isinstance(result, dict):
                    job.error = result.get("error")
            except Exception as exc:
                log.error("job %s failed: %s", job_id, exc)
                job.status = ERROR
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.finished_at = time.time()
                with self._lock:
                    self._current = None
                    self._trim()
                self._emit({"type": "job_finished", "job": job.as_dict()})
