"""Training comes first on a shared card.

Training runs in its own process (see ``trainer/``), so nothing in torch or
comfy knows it is there. This is the one place that does: it watches the card
through NVML and moves the generation and tagger models out of the way.

* **A run starts** -- idle generation/tagger models are unloaded before the
  training process is spawned. A busy worker is left to finish, with a warning.
* **A generation or tagger job starts during a run** -- it is told to leave
  extra VRAM free, and refused when there is next to nothing left for it.
* **The card fills up during a run** -- idle models are unloaded. A running
  job gets a warning first, and is stopped if the card stays full.

``training.vram_policy: warn`` keeps the warnings and drops every action.
The training process itself is never touched from here.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from ..core.log import get_logger
from ..core.settings import get_settings
from .worker_client import WorkerError

log = get_logger(__name__)

GB = 1024**3

#: JoyCaption's weights alone (see lunar/tagger/joycaption.py). They go on the
#: card whole, so unlike a checkpoint they either fit or they do not.
CAPTION_GB = 18.0

#: seconds between two automatic unloads, so a card that stays full for other
#: reasons does not turn into an unload every tick
UNLOAD_COOLDOWN = 10.0

TAGGER_JOBS = frozenset({"tag_batch", "tag_preview"})
SCOPE_LABEL = {"gen": "generation", "tagger": "tagger"}


class VramRefused(RuntimeError):
    """A job that would have taken VRAM the training run needs."""


def _names(scopes) -> str:
    return " and ".join(SCOPE_LABEL[s] for s in ("gen", "tagger") if s in scopes)


class VramGuard:
    def __init__(
        self,
        worker: Any,
        read_vram: Callable[[], tuple[int, int] | None],
        training_active: Callable[[], bool],
        emit: Callable[[dict], None],
        clear_queue: Callable[[str], int] = lambda reason: 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """*read_vram* returns ``(used, total)`` in bytes, or None."""
        self.worker = worker
        self.read_vram = read_vram
        self.training_active = training_active
        self.emit = emit
        self.clear_queue = clear_queue
        self.clock = clock

        self._busy_since: float | None = None
        self._warned_alone = False
        self._last_unload = float("-inf")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- settings ----------------------------------------------------------
    @staticmethod
    def _setting(key: str, default: float) -> float:
        return max(0.0, get_settings().get_float(f"training.{key}", default))

    @staticmethod
    def may_unload() -> bool:
        return get_settings().get_str("training.vram_policy", "unload") != "warn"

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="vram-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self.tick()
            except Exception:  # pragma: no cover - the watch must outlive a hiccup
                log.exception("VRAM guard tick failed")

    # -- helpers -----------------------------------------------------------
    def _say(self, level: str, message: str) -> None:
        (log.info if level == "info" else log.warning)("training VRAM: %s", message)
        self.emit({"type": "training_vram", "level": level, "message": message})

    def _free(self) -> int | None:
        reading = self.read_vram()
        return None if reading is None else max(0, reading[1] - reading[0])

    def _unload(self, scope: str = "all") -> bool:
        self._last_unload = self.clock()
        try:
            self.worker.unload(scope=scope)
            return True
        except WorkerError as exc:
            log.warning("could not unload for training: %s", exc)
            return False

    def reserve_gb(self) -> float | None:
        """Extra VRAM the engine must leave alone. None when nothing trains."""
        return self._setting("gen_reserve_gb", 2.0) if self.training_active() else None

    # -- a training run is about to start ----------------------------------
    def before_training(self) -> None:
        self._busy_since = None
        busy = self.worker.busy_scopes()
        if busy:
            self._say(
                "warn",
                f"Training is starting while a {_names(busy)} job is still running. "
                + (
                    "If VRAM runs out, that job gets stopped."
                    if self.may_unload()
                    else "Stop it if VRAM runs out."
                ),
            )
            return
        held = set(self.worker.holding)
        if not held:
            return
        if not self.may_unload():
            self._say("warn", f"The {_names(held)} models are still using VRAM.")
        elif self._unload():
            self._say("info", f"Unloaded the {_names(held)} models to make room for training.")

    # -- a generation or tagger job is about to start ----------------------
    def before_job(self, kind: str, params: dict[str, Any] | None = None) -> None:
        """Make room among our own models, then refuse what cannot fit."""
        if not self.training_active():
            return
        scope = "tagger" if kind in TAGGER_JOBS else "gen"
        other = "gen" if scope == "tagger" else "tagger"
        if self.may_unload() and other in self.worker.holding and not self.worker.busy_scopes():
            self._unload(other)

        # Models already resident are part of what this job will use.
        if scope in self.worker.holding:
            return

        config = (params or {}).get("config")
        mode = str(config.get("mode", "")) if isinstance(config, dict) else ""
        needed = self._setting("min_job_vram_gb", 4.0)
        if scope == "tagger" and "caption" in mode:
            needed = max(needed, CAPTION_GB)
        free = self._free()
        if free is None or free >= needed * GB:
            return
        message = (
            f"Training is using the card: {free / GB:.1f} GB of VRAM is free and "
            f"this job needs about {needed:.0f} GB."
        )
        if self.may_unload():
            raise VramRefused(message + " It was not started.")
        self._say("warn", message + " It may slow training down.")

    # -- while a run is going ----------------------------------------------
    def tick(self) -> None:
        if not self.training_active():
            self._busy_since = None
            self._warned_alone = False
            return
        free = self._free()
        if free is None or free >= self._setting("min_free_vram_gb", 1.0) * GB:
            self._busy_since = None
            return

        now = self.clock()
        busy = self.worker.busy_scopes()
        if busy:
            self._tick_busy(busy, now)
            return
        self._busy_since = None

        held = set(self.worker.holding)
        if held and self.may_unload():
            if now - self._last_unload >= UNLOAD_COOLDOWN and self._unload():
                self._say(
                    "info", f"VRAM was full: unloaded the {_names(held)} models for training."
                )
            return

        if not self._warned_alone:
            self._warned_alone = True
            self._say(
                "warn",
                f"VRAM is full while training, and the {_names(held)} models are still loaded."
                if held
                else "VRAM is full while training and Lunar has nothing left to unload. "
                "Close other GPU apps or use a lighter preset if it slows down.",
            )

    def _tick_busy(self, busy: set[str], now: float) -> None:
        grace = self._setting("stop_job_after_s", 8.0)
        if self._busy_since is None:
            # counted from the warning, not from when the card filled up: a job
            # started on a card that was already full gets the whole notice
            self._busy_since = now
            self._say(
                "warn",
                f"VRAM is full while training. The {_names(busy)} job "
                + (
                    f"will be stopped in {grace:.0f} s unless it eases off."
                    if self.may_unload()
                    else "may be slowing it down."
                ),
            )
        if not self.may_unload() or now - self._busy_since < grace:
            return
        self._last_unload = now
        self._busy_since = None
        # The queue too, or the next job would only fill the card again.
        self.clear_queue("VRAM was needed for training")
        self.worker.stop_unload()
        self._say(
            "error",
            f"Stopped the {_names(busy)} job and unloaded its models: training needed the VRAM.",
        )
