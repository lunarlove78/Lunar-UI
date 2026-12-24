"""The Image Browser's background indexer.

One service, three threads:

* the **worker** thread drains a queue of scan jobs, one root at a time;
* the **watcher** thread turns filesystem events into single-file updates;
* the **ticker** thread queues a full rescan every ``browser.rescan_minutes``.

A scan is a generation: every row it sees gets ``seen_gen`` stamped with the
pass number, and only a pass that *completed* deletes the rows it did not see.
An aborted or errored pass therefore never loses anything, which matters when
the root is a network drive that went away halfway through. The same goes for
one folder that could not be listed: its rows stay until it can be.

Nothing here holds the event loop: the API calls into it through
``asyncio.to_thread``, and it only ever touches sqlite and PIL headers.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from ..core import paths
from ..core.log import get_logger
from ..core.settings import get_settings
from . import metadata, thumbs
from .store import BrowserStore

log = get_logger(__name__)

#: Rows written per transaction while scanning.
BATCH = 500

#: How long a watcher event waits for its neighbours before being applied.
DEBOUNCE = 0.75

#: Folder names never worth walking into.
_SKIP_DIRS = frozenset({".git", "__pycache__", "$RECYCLE.BIN", "System Volume Information"})


class BrowserService:
    """Owns the index and the threads that keep it current."""

    def __init__(
        self,
        store: BrowserStore | None = None,
        thumbs_dir: Path | None = None,
    ) -> None:
        self.store = store if store is not None else BrowserStore(paths.BROWSER_DB_FILE)
        self.thumbs_dir = Path(
            thumbs_dir if thumbs_dir is not None else paths.BROWSER_THUMBS_DIR
        )
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)

        self._jobs: queue.Queue[int | None] = queue.Queue()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._ticker: threading.Thread | None = None

        self._watch_stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._watch_lock = threading.Lock()

        self._state_lock = threading.Lock()
        self._current: str | None = None
        self._seen = 0
        self._parsed = 0
        self._queued: set[int] = set()
        # Counted on from the last run. Starting at 0 again would leave every row
        # with a higher number than the new passes, and deleted files listed.
        self._generation = self.store.max_gen()

    # -- lifecycle ----------------------------------------------------------
    def start(self, rescan: bool = True) -> None:
        """Start the threads. Returns immediately; nothing blocks startup."""
        if self._worker is not None:
            return
        self._stop.clear()
        self._worker = threading.Thread(
            target=self._run, name="browser-index", daemon=True
        )
        self._worker.start()
        self._ticker = threading.Thread(
            target=self._tick, name="browser-tick", daemon=True
        )
        self._ticker.start()
        self.restart_watcher()
        if rescan:
            self.rescan(None)

    def stop(self, timeout: float = 5.0) -> None:
        """Signal every thread and wait briefly. Never raises."""
        self._stop.set()
        self._watch_stop.set()
        self._jobs.put(None)
        for thread in (self._worker, self._ticker, self._watcher):
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
        self._worker = None
        self._ticker = None
        self._watcher = None
        self.store.close()

    # -- queueing -----------------------------------------------------------
    def rescan(self, root_id: int | None = None) -> None:
        """Queue one root, or every enabled root when *root_id* is None."""
        if root_id is None:
            targets = [row["id"] for row in self.store.roots(enabled_only=True)]
        else:
            targets = [int(root_id)]
        with self._state_lock:
            for target in targets:
                if target not in self._queued:
                    self._queued.add(target)
                    self._jobs.put(target)

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            current = self._current
            seen = self._seen
            parsed = self._parsed
            queued = len(self._queued)
        return {
            "total": self.store.total(),
            "scanning": current is not None,
            "current": current,
            "seen": seen,
            "parsed": parsed,
            "queued": queued,
            "roots": self.roots(),
        }

    def roots(self) -> list[dict[str, Any]]:
        """Every root, with the state the UI shows next to it."""
        with self._state_lock:
            current = self._current
            queued = set(self._queued)
        out = []
        for row in self.store.roots():
            if row["path"] == current:
                state = "scanning"
            elif row["id"] in queued:
                state = "queued"
            elif row["error"]:
                state = "error"
            else:
                state = "idle"
            out.append({**row, "state": state})
        return out

    # -- root management ----------------------------------------------------
    def add_root(self, path: str) -> dict[str, Any]:
        """Register a folder. Raises :class:`ValueError` with a reason."""
        candidate = Path(path).expanduser()
        try:
            candidate = candidate.resolve()
        except OSError as exc:
            raise ValueError(f"cannot resolve that path: {exc}") from exc
        if not candidate.is_dir():
            raise ValueError("that is not a folder that exists")

        for row in self.store.roots():
            existing = Path(row["path"])
            if existing == candidate:
                raise ValueError("that folder is already in the browser")
            if _inside(candidate, existing):
                raise ValueError(f"already covered by {row['path']}")
            if _inside(existing, candidate):
                raise ValueError(f"that folder contains {row['path']}")

        root_id = self.store.add_root(str(candidate))
        self.restart_watcher()
        self.rescan(root_id)
        for row in self.roots():
            if row["id"] == root_id:
                return row
        raise ValueError("could not add that folder")  # pragma: no cover

    def delete_root(self, root_id: int) -> bool:
        if self.store.root(root_id) is None:
            return False
        rows = self.store.delete_root(root_id)
        for row in rows:
            thumbs.delete(self.thumbs_dir, row)
        with self._state_lock:
            self._queued.discard(root_id)
        self.restart_watcher()
        return True

    # -- single files -------------------------------------------------------
    def root_for(self, path: Path) -> tuple[int, str] | None:
        """``(root_id, relpath)`` for a file under a registered root."""
        for row in self.store.roots():
            base = Path(row["path"])
            if _inside(path, base):
                return row["id"], str(path.relative_to(base)).replace("\\", "/")
        return None

    def resolve(self, row: Any) -> Path | None:
        """The on-disk path of an image row, re-verified against its root."""
        root = self.store.root(int(row["root_id"]))
        if root is None:
            return None
        base = Path(root["path"])
        candidate = (base / row["relpath"]).resolve()
        if not _inside(candidate, base):
            log.warning("browser: %s escapes its root, refusing", row["relpath"])
            return None
        return candidate

    def reachable(self, root_id: int) -> bool:
        """Whether a missing file means anything: not while its root is away."""
        root = self.store.root(root_id)
        return root is not None and Path(root["path"]).is_dir()

    def index_file(self, path: Path) -> None:
        """Re-read one file, or drop its row when it is gone."""
        path = Path(path)
        if path.suffix.lower() == ".txt":
            # A sidecar changed: what actually needs re-reading is its image.
            for suffix in sorted(metadata.SUFFIXES):
                sibling = path.with_suffix(suffix)
                if sibling.is_file():
                    self.index_file(sibling)
            return
        if path.suffix.lower() not in metadata.SUFFIXES:
            return
        found = self.root_for(path)
        if found is None:
            return
        root_id, relpath = found
        try:
            stat = path.stat()
        except OSError:
            if self.reachable(root_id):
                self.forget(root_id, relpath)
            return
        record = self._parse(path, relpath, stat.st_size, stat.st_mtime_ns)
        # Read after the parse: a scan that started meanwhile must not find
        # this row stamped with the pass before it and drop it as unseen.
        with self._state_lock:
            gen = self._generation
        # An existing thumbnail was keyed on the old mtime; the new key is
        # simply a different name, and the old file is cleaned up here.
        previous = self.store.by_relpath(root_id, relpath)
        if previous is not None and previous["mtime_ns"] != stat.st_mtime_ns:
            thumbs.delete(self.thumbs_dir, previous)
        self.store.upsert(root_id, [record], gen)

    def forget(self, root_id: int, relpath: str) -> None:
        """Drop one row and its thumbnail."""
        row = self.store.by_relpath(root_id, relpath)
        if row is None:
            return
        thumbs.delete(self.thumbs_dir, row)
        self.store.delete([row["id"]])

    def drop(self, row: Any) -> None:
        """Drop a row we already have in hand, thumbnail included."""
        thumbs.delete(self.thumbs_dir, row)
        self.store.delete([row["id"]])

    def prune_missing(self, within: Path | None = None) -> int:
        """Drop every row whose file is gone, thumbnail included.

        Run after something outside the browser deleted pictures in bulk (the
        Clear cache button): the watcher may miss those, and a scan is queued
        behind whatever else is running. *within* limits the check to roots
        that overlap that folder, so an unrelated 100,000 image library is not
        stat-ed for nothing. Returns how many rows went.
        """
        dropped = 0
        for root in self.store.roots():
            base = Path(root["path"])
            if within is not None and not (_inside(base, within) or _inside(within, base)):
                continue
            # An unreachable root says nothing about its files: a network drive
            # that dropped out must not lose its index to this.
            if not base.is_dir():
                continue
            gone = []
            for row in self.store.rows_of(int(root["id"])):
                try:
                    present = (base / row["relpath"]).is_file()
                except OSError:
                    continue
                if not present:
                    gone.append(row)
            for row in gone:
                thumbs.delete(self.thumbs_dir, row)
            dropped += self.store.delete([row["id"] for row in gone])
        return dropped

    def thumb(self, row: Any) -> Path | None:
        source = self.resolve(row)
        if source is None or not source.is_file():
            return None
        return thumbs.thumb(self.thumbs_dir, row, source)

    # -- the scan -----------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            if job is None:
                break
            with self._state_lock:
                self._queued.discard(job)
            try:
                self.scan(job)
            except Exception as exc:  # pragma: no cover - a scan must not die
                log.warning("browser: scan of root %s failed: %s", job, exc)
                self.store.set_root_state(job, error=str(exc))
            finally:
                with self._state_lock:
                    self._current = None
        self.store.close()

    def _tick(self) -> None:
        while not self._stop.is_set():
            minutes = get_settings().get_int("browser.rescan_minutes", 10)
            if minutes <= 0:
                if self._stop.wait(60.0):
                    return
                continue
            if self._stop.wait(minutes * 60.0):
                return
            self.rescan(None)

    def scan(self, root_id: int) -> dict[str, int]:
        """Walk one root and bring its rows up to date. Blocking; thread-safe."""
        root = self.store.root(root_id)
        with self._state_lock:
            # A pass that is starting now satisfies any queued request for it.
            self._queued.discard(root_id)
        if root is None:
            return {"seen": 0, "parsed": 0}
        base = Path(root["path"])
        with self._state_lock:
            self._generation += 1
            gen = self._generation
            self._current = root["path"]
            self._seen = 0
            self._parsed = 0

        if not base.is_dir():
            self.store.set_root_state(root_id, error="folder is not reachable")
            with self._state_lock:
                self._current = None
            return {"seen": 0, "parsed": 0}

        existing = self.store.existing(root_id)
        unchanged: list[int] = []
        changed: list[tuple[Path, str, int, int]] = []
        seen = 0
        aborted = False
        unread: list[str] = []

        for path, relpath, size, mtime_ns in self._walk(base, unread):
            if self._stop.is_set():
                aborted = True
                break
            seen += 1
            with self._state_lock:
                self._seen = seen
            previous = existing.get(relpath)
            if previous is not None and previous[1] == size and previous[2] == mtime_ns:
                unchanged.append(previous[0])
                if len(unchanged) >= BATCH:
                    self.store.touch(unchanged, gen)
                    unchanged = []
                continue
            changed.append((path, relpath, size, mtime_ns))

        if unchanged:
            self.store.touch(unchanged, gen)

        parsed = self._parse_all(root_id, changed, gen) if changed else 0
        if self._stop.is_set():
            aborted = True

        if not aborted:
            stale = [
                row
                for row in self.store.stale(root_id, gen)
                if not _under(row["relpath"], unread)
            ]
            if unread:
                log.info(
                    "browser: could not read %d places under %s, keeping their images",
                    len(unread),
                    base,
                )
            for row in stale:
                thumbs.delete(self.thumbs_dir, row)
            self.store.delete([row["id"] for row in stale])
            self.store.set_root_state(root_id, last_scan=time.time(), clear_error=True)
        with self._state_lock:
            self._current = None
        return {"seen": seen, "parsed": parsed}

    def _walk(
        self, base: Path, unread: list[str] | None = None
    ) -> Iterable[tuple[Path, str, int, int]]:
        """Every indexable file under *base*, depth first, errors skipped.

        What could not be read is added to *unread*, relative to *base*.
        """

        def skip(path: Path) -> None:
            if unread is not None:
                unread.append(path.relative_to(base).as_posix())

        stack = [base]
        while stack:
            if self._stop.is_set():
                return
            directory = stack.pop()
            try:
                entries = list(os.scandir(directory))
            except OSError as exc:
                log.debug("browser: cannot list %s: %s", directory, exc)
                skip(directory)
                continue
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name in _SKIP_DIRS or entry.name.startswith("."):
                            continue
                        stack.append(Path(entry.path))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if Path(entry.name).suffix.lower() not in metadata.SUFFIXES:
                        continue
                    stat = entry.stat(follow_symlinks=False)
                except OSError:
                    skip(Path(entry.path))
                    continue
                path = Path(entry.path)
                relpath = str(path.relative_to(base)).replace("\\", "/")
                yield path, relpath, stat.st_size, stat.st_mtime_ns

    def _parse_all(
        self,
        root_id: int,
        changed: list[tuple[Path, str, int, int]],
        gen: int,
    ) -> int:
        workers = max(1, min(get_settings().get_int("browser.threads", 4), 16))
        parsed = 0
        batch: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(lambda item: self._parse(*item), changed):
                batch.append(record)
                parsed += 1
                with self._state_lock:
                    self._parsed = parsed
                if len(batch) >= BATCH:
                    self.store.upsert(root_id, batch, gen)
                    batch = []
                if self._stop.is_set():
                    break
        if batch:
            self.store.upsert(root_id, batch, gen)
        return parsed

    def _parse(self, path: Path, relpath: str, size: int, mtime_ns: int) -> dict[str, Any]:
        record = metadata.read(path)
        record["relpath"] = relpath
        record["size"] = size
        record["mtime_ns"] = mtime_ns
        return record

    # -- the watcher --------------------------------------------------------
    def restart_watcher(self) -> None:
        """Rebuild the watch set. Called whenever the roots change."""
        with self._watch_lock:
            if self._watcher is not None and self._watcher.is_alive():
                self._watch_stop.set()
                self._watcher.join(timeout=3.0)
            self._watcher = None
            if self._stop.is_set():
                return
            if not get_settings().get_bool("browser.watch", True):
                return
            targets = [
                row["path"]
                for row in self.store.roots(enabled_only=True)
                if Path(row["path"]).is_dir()
            ]
            if not targets:
                return
            self._watch_stop = threading.Event()
            stop_event = self._watch_stop
            self._watcher = threading.Thread(
                target=self._watch,
                args=(targets, stop_event),
                name="browser-watch",
                daemon=True,
            )
            self._watcher.start()

    def _watch(self, targets: list[str], stop_event: threading.Event) -> None:
        try:
            from watchfiles import watch
        except Exception as exc:  # pragma: no cover - dependency missing
            log.info("browser: no watcher available (%s); relying on rescans", exc)
            return
        try:
            for changes in watch(
                *targets, stop_event=stop_event, debounce=int(DEBOUNCE * 1000)
            ):
                if stop_event.is_set() or self._stop.is_set():
                    return
                for _change, raw in changes:
                    path = Path(raw)
                    suffix = path.suffix.lower()
                    if suffix not in metadata.SUFFIXES and suffix != ".txt":
                        continue
                    try:
                        self.index_file(path)
                    except Exception as exc:  # pragma: no cover - keep watching
                        log.debug("browser: cannot index %s: %s", path, exc)
        except Exception as exc:
            # A network drive that refuses to be watched is a known case: say so
            # once, then let the periodic rescan carry the folder.
            log.info("browser: watching failed (%s); relying on rescans", exc)


def _under(relpath: str, places: list[str]) -> bool:
    """Whether *relpath* is one of *places* or inside one. "." is the root."""
    return any(
        place == "." or relpath == place or relpath.startswith(place + "/")
        for place in places
    )


def _inside(path: Path, base: Path) -> bool:
    try:
        Path(path).relative_to(Path(base))
    except ValueError:
        return False
    return True
