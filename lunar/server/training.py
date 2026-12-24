"""LunarTrain inside Lunar's server.

The trainer lives in ``trainer/`` as its own FastAPI app with its own page,
presets, runs and Python environment. It is mounted whole at ``/train``; this
module is the seam between the two: it hooks the trainer's job runner up to
the VRAM guard and to the WebSocket, and takes both down together.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from ..core import paths
from ..core.log import get_logger

log = get_logger(__name__)

MOUNT = "/train"
TRAINER_DIR = paths.ROOT / "trainer"


class Training:
    """The mounted trainer, or a stand-in that is never active."""

    def __init__(self) -> None:
        self.app: Any = None
        self.runner: Any = None
        self._tools: Any = None
        self._save_run_state: Callable[[dict], None] = lambda job: None
        try:
            from trainer.app import server, tools
            from trainer.app.runner import RUNNER
        except Exception as exc:  # generation must work without the trainer
            log.error("the trainer could not be loaded: %s", exc)
            return
        self.app = server.app
        self.runner = RUNNER
        self._tools = tools
        self._save_run_state = server._sync_run_state

    def set_port(self, port: int) -> None:
        """The trainer checks the Host header against the port it is served on."""
        if self.app is not None:
            self.app.state.port = port

    def set_closing(self, closing: Callable[[], bool]) -> None:
        """How the trainer's event streams learn that the server is going down."""
        if self.app is not None:
            self.app.state.closing = closing

    def connect(
        self, emit: Callable[[dict], None], before_training: Callable[[], None]
    ) -> None:
        if self.runner is None:
            return

        def on_state(job: dict[str, Any]) -> None:
            self._save_run_state(job)
            emit({"type": "training_state", "training": self.status()})

        def before_start(job: Any) -> None:
            if job.kind == "train":
                before_training()

        self.runner.on_state = on_state
        self.runner.before_start = before_start

    # -- state -------------------------------------------------------------
    def _job(self) -> dict[str, Any] | None:
        job = self.runner.status()["active"] if self.runner is not None else None
        if job is None or job["state"] not in ("queued", "running"):
            return None
        return job

    def active(self) -> bool:
        """A training run is on the card. Tools do not count."""
        job = self._job()
        return job is not None and job["kind"] == "train"

    def running(self) -> bool:
        """Anything a restart would kill: a run or a tool."""
        return self._job() is not None

    def status(self) -> dict[str, Any]:
        job = self._job()
        return {
            "available": self.app is not None,
            # written by Install-Update.bat once every step has succeeded
            "installed": (TRAINER_DIR / "venv" / ".lunar-ready").is_file(),
            "active": job is not None and job["kind"] == "train",
            "name": job["name"] if job else None,
            "percent": (job.get("progress") or {}).get("pct") if job else None,
        }

    def shutdown(self, timeout: float = 10.0) -> None:
        """Leave no training process behind holding the card."""
        if self.runner is None:
            return
        self._tools.TB.stop()
        if self.running():
            log.warning("stopping the active training job")
            self.runner.stop()
            deadline = time.time() + timeout
            # run.json is written before the runner lets go of the job
            while self.runner.status()["active"] and time.time() < deadline:
                time.sleep(0.1)
        self.runner.before_start = None
        self.runner.on_state = self._save_run_state
