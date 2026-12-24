"""Job runner: one active training job, a FIFO queue behind it.

Output handling: every stdout/stderr line is appended to ``train.log`` and
pushed to in-process subscribers (the SSE endpoint). tqdm progress lines and
loss values are additionally parsed into ``metrics.jsonl``.

Two things are watched for beyond the step progress:

* **The epoch boundary.** sd-scripts prints ``epoch 2/10`` when it *starts*
  an epoch, so when that number moves the previous epoch has just ended and
  a row ``{t, epoch, epoch_loss, step}`` is appended, where ``epoch_loss``
  is the last ``avr_loss`` that epoch printed. ``avr_loss`` is sd-scripts'
  own running mean: ``LossRecorder.moving_average`` in
  ``library/logging_util.py``, a mean over one slot per step of the epoch,
  so the last reading of an epoch is the mean over that whole epoch. It is
  the same number sd-scripts logs as ``loss/epoch_average``.
* **A saved model.** Every save path in this checkout prints
  ``saving checkpoint: <file>``, from ``train_network.py`` for LoRA and from
  ``library/checkpoint_io.py`` for the fine-tune and Anima scripts, for
  per-step, per-epoch and final saves alike. Each one is appended to
  ``checkpoints.jsonl``.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .paths import clean_env

ROOT = Path(__file__).resolve().parent.parent

STATES = ("queued", "running", "done", "failed", "stopped")

# ---------------------------------------------------------------- parsing

# tqdm: "steps:  12%|#####     | 120/1000 [01:23<09:12,  1.59it/s, avr_loss=0.0821]"
_TQDM_RE = re.compile(
    r"(?P<done>\d+)\s*/\s*(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[0-9:]+)<(?P<eta>[0-9:?]+)\s*,\s*"
    r"(?P<rate>[0-9.]+)\s*(?P<unit>it/s|s/it)"
)
_KV_RE = re.compile(r"\b(avr_loss|loss|lr)\s*=\s*(-?[0-9]*\.?[0-9]+(?:e[-+]?\d+)?)", re.I)
_EPOCH_RE = re.compile(r"\bepoch\s+(\d+)\s*/\s*(\d+)", re.I)
# "saving checkpoint: D:\train\mylora-000002.safetensors"
_CKPT_RE = re.compile(r"saving checkpoint:\s*(?P<path>\S.*?)\s*$", re.I)


def parse_checkpoint_line(line: str) -> str | None:
    """The file a "saving checkpoint" line names, or None."""
    m = _CKPT_RE.search(line)
    return m.group("path") if m else None


_NUMBERED_RE = re.compile(r"-(?:\d{3,6}|step\d{8})$")


def number_final_checkpoint(ckpt_path: Path, epoch: int | None) -> Path | None:
    """Give the end-of-training save the same numbered name as the others.

    sd-scripts skips the numbered save on the last epoch and writes
    ``<name>.safetensors`` instead, so the run ends with ``-001`` up to
    ``-012`` plus one unnumbered file. That file becomes ``-013``.
    Nothing is renamed when the numbered name is already taken. The row in
    ``checkpoints.jsonl`` is updated to match. Returns the new path.
    """
    if not epoch or epoch < 1:
        return None
    try:
        lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rows: list[Any] = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            rows.append(ln)
    idx = next((i for i in range(len(rows) - 1, -1, -1)
                if isinstance(rows[i], dict) and rows[i].get("path")), None)
    if idx is None:
        return None
    row = rows[idx]
    src = Path(str(row["path"]))
    if _NUMBERED_RE.search(src.stem) or not src.is_file():
        return None
    dst = src.with_name(f"{src.stem}-{int(epoch):03d}{src.suffix}")
    if dst.exists():
        return None
    try:
        src.rename(dst)
    except OSError:
        return None
    row.update(file=dst.name, path=str(dst))
    if row.get("epoch") is None:
        row["epoch"] = int(epoch)
    out = [json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else r for r in rows]
    ckpt_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dst


def _to_seconds(stamp: str) -> float | None:
    if not stamp or "?" in stamp:
        return None
    parts = stamp.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def parse_progress_line(line: str) -> dict[str, Any] | None:
    """Extract progress/metric fields from one log line, or None."""
    out: dict[str, Any] = {}

    m = _TQDM_RE.search(line)
    if m:
        done = int(m.group("done"))
        total = int(m.group("total"))
        rate = float(m.group("rate"))
        if m.group("unit") == "s/it":
            rate = 1.0 / rate if rate else 0.0
        out.update(
            step=done,
            total=total,
            it_per_s=round(rate, 4),
            elapsed_s=_to_seconds(m.group("elapsed")),
            eta_s=_to_seconds(m.group("eta")),
        )
        if total:
            out["pct"] = round(100.0 * done / total, 2)

    for key, val in _KV_RE.findall(line):
        out[key.lower()] = float(val)

    e = _EPOCH_RE.search(line)
    if e:
        out["epoch"] = int(e.group(1))
        out["epochs_total"] = int(e.group(2))

    return out or None


# ---------------------------------------------------------------- epoch watch


class EpochWatch:
    """Turns a stream of parsed progress rows into one row per finished epoch.

    Kept apart from the runner so it can be driven by log text in a test.
    """

    def __init__(self) -> None:
        self.epoch: int | None = None
        self.loss: float | None = None
        self.step: int | None = None

    def _row(self) -> dict[str, Any] | None:
        if self.epoch is None or self.loss is None:
            return None
        return {
            "t": round(time.time(), 3),
            "epoch": self.epoch,
            "epoch_loss": self.loss,
            "step": self.step,
        }

    def feed(self, parsed: dict[str, Any]) -> dict[str, Any] | None:
        """Take one parsed row. Returns the epoch row it just completed."""
        done: dict[str, Any] | None = None
        epoch = parsed.get("epoch")
        if epoch is not None and epoch != self.epoch:
            done = self._row()
            self.epoch = int(epoch)
            self.loss = None
        loss = parsed.get("avr_loss")
        if loss is None:
            loss = parsed.get("loss")
        if loss is not None:
            self.loss = float(loss)
        if parsed.get("step") is not None:
            self.step = int(parsed["step"])
        return done

    def finish(self) -> dict[str, Any] | None:
        """The last epoch, which no later epoch line will close."""
        row = self._row()
        self.loss = None
        return row


# ---------------------------------------------------------------- job


@dataclass
class Job:
    name: str
    mode: str
    run_dir: str
    command: list[str] = field(default_factory=list)
    # "train" for a training run, "tool" for a Tools-panel subprocess. Events
    # carry it so the UI can route a tool's log to the tool's own panel.
    kind: str = "train"
    state: str = "queued"
    exit_code: int | None = None
    queued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    env_extra: dict[str, str] = field(default_factory=dict, repr=False)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("env_extra", None)
        return d


def _terminate_tree(proc: subprocess.Popen) -> None:
    """Kill the whole process tree -- accelerate launches a child python."""
    if proc.poll() is not None:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass


class Runner:
    """Single active job plus a FIFO queue. Thread-safe."""

    def __init__(self, tail: int = 400) -> None:
        # Called with the job dict on every state change, regardless of whether
        # anyone is subscribed to the event stream. server.py uses it to keep
        # run.json in step even when no browser is connected.
        self.on_state: Any = None
        # Called with the Job right before its process is spawned. Lunar uses
        # it to clear its own models off the card first.
        self.before_start: Any = None
        self._lock = threading.RLock()
        self._queue: deque[Job] = deque()
        self._active: Job | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._subscribers: list[queue.Queue] = []
        self._tail: deque[str] = deque(maxlen=tail)
        # Which kind of job produced the lines in _tail. A new subscriber gets
        # the tail replayed, and a finished tool's output must not arrive
        # labelled as training output.
        self._tail_kind = "train"
        self._stop_requested = False
        self.history: list[Job] = []

    # ----------------------------------------------------------- pub/sub

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.append(q)
            kind = self._tail_kind
            for line in list(self._tail):
                try:
                    q.put_nowait({"type": "log", "line": line, "kind": kind})
                except queue.Full:
                    break
            if self._active:
                q.put_nowait({"type": "state", "job": self._active.public()})
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _emit(self, event: dict[str, Any]) -> None:
        if event.get("type") == "state" and self.on_state is not None:
            try:
                self.on_state(event.get("job") or {})
            except Exception:  # a bookkeeping failure must not kill the job
                pass
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

    # ----------------------------------------------------------- status

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active.public() if self._active else None,
                "queue": [j.public() for j in self._queue],
                "history": [j.public() for j in self.history[-20:]],
            }

    def tail(self) -> list[str]:
        with self._lock:
            return list(self._tail)

    # ----------------------------------------------------------- control

    def enqueue(self, job: Job) -> dict[str, Any]:
        with self._lock:
            job.state = "queued"
            self._queue.append(job)
            self._pump_locked()
            return job.public()

    def stop(self) -> dict[str, Any]:
        """Stop the active job and clear the queue."""
        with self._lock:
            self._queue.clear()
            if self._active is None:
                return {"stopped": False, "reason": "no active job"}
            self._stop_requested = True
            if self._proc is None:  # not spawned yet; _run checks the flag
                return {"stopped": True, "name": self._active.name}
            proc = self._proc
            name = self._active.name
        _terminate_tree(proc)
        return {"stopped": True, "name": name}

    # ----------------------------------------------------------- internals

    def _pump_locked(self) -> None:
        if self._active is not None or not self._queue:
            return
        job = self._queue.popleft()
        self._active = job
        self._stop_requested = False
        self._tail.clear()
        self._tail_kind = job.kind
        self._thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self._thread.start()

    def _write_metric(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _epoch_row(self, job: Job, metrics_path: Path, row: dict[str, Any] | None) -> None:
        if not row:
            return
        self._write_metric(metrics_path, row)
        self._emit({
            "type": "epoch",
            "epoch": row["epoch"],
            "loss": row["epoch_loss"],
            "step": row["step"],
            "kind": job.kind,
            "name": job.name,
        })

    def _checkpoint_row(self, job: Job, path: Path, raw: str,
                        watch: EpochWatch) -> None:
        """Record a saved model. The size is read from the file on disk."""
        f = Path(raw)
        if not f.is_absolute():
            f = (ROOT / "sd-scripts" / f).resolve()
        size = None
        try:
            size = f.stat().st_size
        except OSError:
            # sd-scripts prints the line before the write finishes, so a
            # missing file here is normal. The epochs endpoint re-reads every
            # row against the disk, which is where the size is reported from.
            size = None
        row = {
            "t": round(time.time(), 3),
            "epoch": watch.epoch,
            "step": watch.step,
            "file": f.name,
            "path": str(f),
            "size": size,
        }
        self._write_metric(path, row)
        self._emit({"type": "checkpoint", **row, "kind": job.kind, "name": job.name})

    def _run(self, job: Job) -> None:
        run_dir = Path(job.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        metrics_path = run_dir / "metrics.jsonl"
        ckpt_path = run_dir / "checkpoints.jsonl"
        watch = EpochWatch()

        env = clean_env()
        env.update(
            {
                "PYTHONUTF8": "1",
                "PYTHONUNBUFFERED": "1",
                "HF_HOME": str(ROOT / "cache" / "hf"),
                "TORCH_HOME": str(ROOT / "cache" / "torch"),
                "UV_CACHE_DIR": str(ROOT / "cache" / "uv"),
            }
        )
        env.update(job.env_extra)

        job.state = "running"
        job.started_at = time.time()
        self._emit({"type": "state", "job": job.public()})

        if self.before_start is not None:
            try:
                self.before_start(job)
            except Exception:  # making room is best effort, the run is not
                pass
        with self._lock:
            stopped = self._stop_requested
        if stopped:
            job.state = "stopped"
            job.finished_at = time.time()
            self._finish(job)
            return

        try:
            proc = subprocess.Popen(
                job.command,
                cwd=str(ROOT / "sd-scripts"),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except OSError as exc:
            job.state = "failed"
            job.exit_code = -1
            job.message = f"could not start: {exc}"
            job.finished_at = time.time()
            self._finish(job)
            return

        with self._lock:
            self._proc = proc
            stopped = self._stop_requested
        if stopped:  # Stop landed between the check above and the spawn
            _terminate_tree(proc)

        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(job.command)}\n")
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                log.write(line + "\n")
                with self._lock:
                    self._tail.append(line)
                self._emit({"type": "log", "line": line, "kind": job.kind, "name": job.name})
                parsed = parse_progress_line(line)
                if parsed:
                    parsed["t"] = round(time.time(), 3)
                    job.progress = {**job.progress, **parsed}
                    self._write_metric(metrics_path, parsed)
                    self._emit({
                        "type": "progress",
                        "progress": job.progress,
                        "kind": job.kind,
                        "name": job.name,
                    })
                    if job.kind == "train":
                        self._epoch_row(job, metrics_path, watch.feed(parsed))
                if job.kind == "train":
                    saved = parse_checkpoint_line(line)
                    if saved:
                        self._checkpoint_row(job, ckpt_path, saved, watch)

        code = proc.wait()
        job.exit_code = code
        job.finished_at = time.time()
        with self._lock:
            stopped = self._stop_requested
        if job.kind == "train" and code == 0 and not stopped:
            self._epoch_row(job, metrics_path, watch.finish())
            try:
                number_final_checkpoint(
                    ckpt_path, job.progress.get("epochs_total") or watch.epoch)
            except Exception:  # a rename failure must not fail a finished run
                pass
        if stopped:
            job.state = "stopped"
        elif code == 0:
            job.state = "done"
        else:
            job.state = "failed"
            job.message = f"exited with code {code}"
        self._finish(job)

    def _finish(self, job: Job) -> None:
        self._emit({"type": "state", "job": job.public()})
        with self._lock:
            self._proc = None
            self._active = None
            self.history.append(job)
            self._pump_locked()


RUNNER = Runner()
