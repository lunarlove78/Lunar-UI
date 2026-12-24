"""Owns the GPU worker process.

The server process never imports torch. It spawns a worker, talks to it over a
pipe, forwards the worker's events to the WebSocket layer, and -- crucially --
can kill the worker outright when it stops responding. Killing the process is
what makes "Stop & Unload All" always work: the driver reclaims the VRAM no
matter what state torch was in.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from enum import Enum
from typing import Any, Callable

from ..core.log import get_logger

log = get_logger(__name__)

DEFAULT_TIMEOUT = 30.0
#: how long "Stop & Unload All" waits for a clean unload before killing
STOP_ACK_TIMEOUT = 3.0


#: which set of models a command leaves on the card
MODEL_SCOPES: dict[str, str] = {
    "dummy_job": "gen",
    "load_checkpoint": "gen",
    "txt2img": "gen",
    "img2img": "gen",
    "xyz": "gen",
    "extras": "gen",
    "resize_batch": "gen",
    "tag_preview": "tagger",
    "tag_batch": "tagger",
}


class WorkerState(str, Enum):
    STARTING = "starting"
    IDLE = "idle"
    BUSY = "busy"
    STOPPING = "stopping"
    DEAD = "dead"


class WorkerError(RuntimeError):
    """The worker refused, failed or vanished."""


class WorkerClient:
    """Lifecycle + RPC for the worker process."""

    def __init__(
        self,
        on_event: Callable[[dict], None] | None = None,
        heartbeat_interval: float = 15.0,
        log_level: str = "INFO",
    ) -> None:
        self._ctx = mp.get_context("spawn")
        self._on_event = on_event
        self._heartbeat_interval = heartbeat_interval
        self._log_level = log_level

        self._lock = threading.RLock()
        self._process: mp.process.BaseProcess | None = None
        self._conn = None
        self._event_queue: Any = None
        self._interrupt: Any = None
        self._skip: Any = None

        self._pending: dict[str, Future] = {}
        self._reader: threading.Thread | None = None
        self._drainer: threading.Thread | None = None
        self._heartbeat: threading.Thread | None = None
        self._generation = 0  # bumped on every (re)spawn
        self._stopping_threads = threading.Event()

        self._state = WorkerState.DEAD
        self._state_event = threading.Event()
        self._last_seen = 0.0
        self._restarts = 0

        #: "gen" / "tagger": what may still be resident in the worker
        self.holding: set[str] = set()
        #: request id -> command, for the model commands in flight
        self._running: dict[str, str] = {}
        #: extra VRAM to leave free, asked before each command. None = no run
        self.training_reserve: Callable[[], float | None] = lambda: None

    # -- state -------------------------------------------------------------
    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def pid(self) -> int | None:
        process = self._process
        return process.pid if process is not None else None

    def is_alive(self) -> bool:
        process = self._process
        return bool(process is not None and process.is_alive())

    def _set_state(self, state: WorkerState) -> None:
        if self._state == state:
            return
        self._state = state
        self._last_seen = time.time()
        if state in (WorkerState.IDLE, WorkerState.DEAD):
            self._state_event.set()
        self._emit({"type": "worker_state", "state": state.value, "pid": self.pid})

    def _emit(self, event: dict) -> None:
        callback = self._on_event
        if callback is None:
            return
        try:
            callback(event)
        except Exception:  # pragma: no cover - an event sink must not break us
            log.exception("event callback failed")

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "pid": self.pid,
            "alive": self.is_alive(),
            "restarts": self._restarts,
            "last_seen": self._last_seen,
            "pending": len(self._pending),
        }

    # -- lifecycle ---------------------------------------------------------
    def start(self, timeout: float = 60.0) -> bool:
        """Spawn the worker and wait until it reports idle."""
        with self._lock:
            if self.is_alive():
                return True
            self._spawn()
        return self.wait_idle(timeout)

    def _spawn(self) -> None:
        from ..worker.main import worker_main

        # Fresh channels every time: a killed process can leave the old queue
        # and pipe in an unusable state.
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        event_queue = self._ctx.Queue()
        interrupt = self._ctx.Event()
        skip = self._ctx.Event()

        self._conn = parent_conn
        self._event_queue = event_queue
        self._interrupt = interrupt
        self._skip = skip
        self._generation += 1
        generation = self._generation
        self._state_event.clear()
        self._state = WorkerState.STARTING
        self._emit({"type": "worker_state", "state": self._state.value, "pid": None})

        process = self._ctx.Process(
            target=worker_main,
            args=(child_conn, event_queue, interrupt, self._log_level, skip),
            name=f"lunar-worker-{generation}",
            daemon=True,
        )
        process.start()
        child_conn.close()  # the parent keeps only its own end
        self._process = process

        self._reader = threading.Thread(
            target=self._read_loop,
            args=(generation, parent_conn),
            name=f"worker-reader-{generation}",
            daemon=True,
        )
        self._reader.start()

        self._drainer = threading.Thread(
            target=self._drain_loop,
            args=(generation, event_queue),
            name=f"worker-events-{generation}",
            daemon=True,
        )
        self._drainer.start()

        if self._heartbeat is None or not self._heartbeat.is_alive():
            self._stopping_threads.clear()
            self._heartbeat = threading.Thread(
                target=self._heartbeat_loop, name="worker-heartbeat", daemon=True
            )
            self._heartbeat.start()

        log.info("worker spawned (pid %s, generation %s)", process.pid, generation)

    def wait_idle(self, timeout: float = 30.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._state == WorkerState.IDLE:
                return True
            if self._state == WorkerState.DEAD and not self.is_alive():
                return False
            self._state_event.wait(0.05)
            self._state_event.clear()
        return self._state == WorkerState.IDLE

    def stop(self, timeout: float = 5.0) -> None:
        """Ask the worker to exit; kill it if it will not."""
        with self._lock:
            if not self.is_alive():
                self._cleanup_process()
                return
            self._set_state(WorkerState.STOPPING)
            try:
                self._send_raw({"id": uuid.uuid4().hex, "cmd": "shutdown"})
            except Exception:
                pass
        process = self._process
        if process is not None:
            process.join(timeout)
        if self.is_alive():
            self.kill()
        else:
            with self._lock:
                self._cleanup_process()

    def kill(self) -> None:
        """terminate -> kill. Used when the worker is wedged."""
        with self._lock:
            process = self._process
            if process is None:
                return
            log.warning("killing worker pid %s", process.pid)
            self._set_state(WorkerState.STOPPING)
            try:
                process.terminate()
            except Exception:  # pragma: no cover
                pass
            process.join(3.0)
            if process.is_alive():
                try:
                    process.kill()
                except Exception:  # pragma: no cover
                    pass
                process.join(3.0)
            self._cleanup_process()

    def _cleanup_process(self) -> None:
        """Tear down channels and fail every in-flight request."""
        self._generation += 1  # orphan the old reader/drainer threads
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:  # pragma: no cover
            pass
        try:
            if self._event_queue is not None:
                self._event_queue.close()
        except Exception:  # pragma: no cover
            pass
        self._conn = None
        self._event_queue = None
        self._process = None
        self._fail_pending("worker stopped")
        self.holding.clear()  # the VRAM went with the process
        self._set_state(WorkerState.DEAD)

    def restart(self, timeout: float = 60.0) -> bool:
        with self._lock:
            if self.is_alive():
                self.kill()
            self._restarts += 1
            self._spawn()
        return self.wait_idle(timeout)

    def _fail_pending(self, reason: str) -> None:
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(WorkerError(reason))

    # -- channel threads ---------------------------------------------------
    def _read_loop(self, generation: int, conn) -> None:
        while generation == self._generation:
            try:
                if not conn.poll(0.2):
                    continue
                message = conn.recv()
            except (EOFError, OSError, BrokenPipeError):
                break
            except Exception:  # pragma: no cover
                break
            if not isinstance(message, dict):
                continue
            future = self._pending.pop(message.get("id", ""), None)
            if future is None or future.done():
                continue
            if message.get("ok"):
                future.set_result(message.get("result"))
            else:
                future.set_exception(
                    WorkerError(str(message.get("error", "unknown worker error")))
                )

        if generation == self._generation:
            # Expected while we are shutting the worker down; otherwise it
            # died on its own and someone needs to know.
            if self._state is WorkerState.STOPPING:
                log.debug("worker pipe closed during shutdown")
            else:
                log.warning("worker pipe closed unexpectedly")
            with self._lock:
                if generation == self._generation:
                    self._fail_pending("worker died")
                    self._set_state(WorkerState.DEAD)

    def _drain_loop(self, generation: int, event_queue) -> None:
        while generation == self._generation:
            try:
                event = event_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            except (OSError, ValueError, EOFError):
                break
            except Exception:  # pragma: no cover
                break
            if not isinstance(event, dict):
                continue
            self._last_seen = time.time()
            if event.get("type") == "state":
                mapping = {
                    "idle": WorkerState.IDLE,
                    "busy": WorkerState.BUSY,
                    "dead": WorkerState.DEAD,
                }
                state = mapping.get(str(event.get("state")))
                if state is not None and generation == self._generation:
                    self._set_state(state)
                continue
            self._emit(event)

    def _heartbeat_loop(self) -> None:
        last_ping = time.time()
        while not self._stopping_threads.wait(1.0):
            process = self._process
            if process is None:
                continue
            if not process.is_alive() and self._state not in (
                WorkerState.DEAD,
                WorkerState.STOPPING,
            ):
                log.warning("worker pid %s is gone", process.pid)
                with self._lock:
                    self._cleanup_process()
                continue
            if (
                self._state == WorkerState.IDLE
                and time.time() - last_ping >= self._heartbeat_interval
            ):
                last_ping = time.time()
                try:
                    self.call("ping", timeout=5.0)
                except Exception:
                    log.warning("worker heartbeat failed")

    # -- RPC ---------------------------------------------------------------
    def _send_raw(self, message: dict) -> None:
        conn = self._conn
        if conn is None:
            raise WorkerError("worker is not running")
        conn.send(message)

    def submit(self, cmd: str, **args: Any) -> Future:
        """Send a command without waiting for its result."""
        request_id = uuid.uuid4().hex
        future: Future = Future()
        with self._lock:
            if not self.is_alive():
                raise WorkerError("worker is not running")
            self._pending[request_id] = future
            self._note_models(request_id, cmd, args, future)
            message = {
                "id": request_id,
                "cmd": cmd,
                "args": args,
                "training_reserve_gb": self.training_reserve(),
            }
            try:
                self._send_raw(message)
            except Exception as exc:
                self._pending.pop(request_id, None)
                error = WorkerError(f"could not send {cmd}: {exc}")
                future.set_exception(error)
                raise error from exc
        return future

    def _note_models(self, request_id: str, cmd: str, args: dict, future: Future) -> None:
        """Keep :attr:`holding` in step, in the order the worker will run things."""
        if cmd == "unload":
            scope = args.get("scope", "all")
            dropped = {s for s in self.holding if scope in ("all", s)}
            self.holding -= dropped

            def unloaded(done: Future) -> None:
                if done.exception() is not None:
                    self.holding |= dropped

            future.add_done_callback(unloaded)
            return

        scope = MODEL_SCOPES.get(cmd)
        if scope is None:
            return
        self.holding.add(scope)
        self._running[request_id] = cmd

        def finished(_done: Future) -> None:
            self._running.pop(request_id, None)
            # A tag batch drops its own models on the way out.
            if cmd == "tag_batch" and scope not in self.busy_scopes():
                self.holding.discard(scope)

        future.add_done_callback(finished)

    def busy_scopes(self) -> set[str]:
        """Which kinds of model work are running or waiting in the worker."""
        return {MODEL_SCOPES[cmd] for cmd in list(self._running.values())}

    def call(self, cmd: str, timeout: float = DEFAULT_TIMEOUT, **args: Any) -> Any:
        """Send a command and wait for its result."""
        future = self.submit(cmd, **args)
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            raise WorkerError(f"{cmd} timed out after {timeout}s") from exc

    # -- the three buttons -------------------------------------------------
    def interrupt(self) -> bool:
        """Soft interrupt: the worker notices at its next step boundary."""
        interrupt = self._interrupt
        if interrupt is None:
            return False
        interrupt.set()
        self._emit({"type": "interrupt"})
        return True

    def skip(self) -> bool:
        """End the sampling pass in hand and keep its picture as it stands."""
        skip = self._skip
        if skip is None:
            return False
        skip.set()
        self._emit({"type": "skip"})
        return True

    def unload(self, timeout: float = DEFAULT_TIMEOUT, scope: str = "all") -> Any:
        """Drop the "gen" models, the "tagger" models, or all of them."""
        return self.call("unload", timeout=timeout, scope=scope)

    def stop_unload(self, ack_timeout: float = STOP_ACK_TIMEOUT) -> dict[str, Any]:
        """Stop & Unload All.

        Soft interrupt, then unload. If the worker does not acknowledge within
        *ack_timeout*, kill the process and respawn it -- the driver frees the
        VRAM either way, and the UI never hangs.
        """
        started = time.time()
        self.interrupt()

        try:
            future = self.submit("unload")
        except WorkerError:
            ok = self.restart()
            return {
                "path": "hard",
                "reason": "worker was not running",
                "respawned": ok,
                "elapsed": time.time() - started,
            }

        try:
            result = future.result(timeout=ack_timeout)
        except Exception as exc:
            log.warning("unload not acknowledged in %.1fs (%s), killing", ack_timeout, exc)
            respawned = self.restart()
            return {
                "path": "hard",
                "reason": "no ack within timeout",
                "respawned": respawned,
                "state": self._state.value,
                "elapsed": time.time() - started,
            }

        return {
            "path": "soft",
            "result": result,
            "state": self._state.value,
            "elapsed": time.time() - started,
        }
