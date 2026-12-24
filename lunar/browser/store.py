"""The Image Browser's sqlite index.

One database, two tables and one FTS5 mirror:

* ``roots``  -- the folders the user registered, one row each.
* ``images`` -- one row per file found under a root, keyed by (root, relpath).
* ``images_fts`` -- a contentless FTS5 index over the searchable text, kept in
  sync by triggers so a bulk upsert cannot leave it stale.

Threading: sqlite connections are not shareable between threads, so every
thread gets its own through :class:`threading.local`. Writes additionally take
a process-wide lock, because WAL allows one writer at a time and a
``database is locked`` error in the middle of a scan batch is not worth the
retry loop it would need.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..core.log import get_logger

log = get_logger(__name__)

#: Never hand back more than this many rows in one page, whatever is asked for.
MAX_LIMIT = 500

#: ``sort`` values the search accepts, and the ORDER BY each one means.
SORTS: dict[str, str] = {
    "newest": "i.mtime_ns DESC, i.id DESC",
    "oldest": "i.mtime_ns ASC, i.id ASC",
    "name": "i.relpath COLLATE NOCASE ASC, i.id ASC",
}

#: The columns one image row exposes, in the order the schema declares them.
_IMAGE_COLUMNS: tuple[str, ...] = (
    "id",
    "root_id",
    "relpath",
    "size",
    "mtime_ns",
    "width",
    "height",
    "format",
    "source",
    "prompt",
    "negative",
    "model",
    "sampler",
    "scheduler",
    "steps",
    "cfg",
    "seed",
    "params_json",
    "infotext",
    "raw_json",
    "tags",
    "seen_gen",
    "indexed_at",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS roots (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    path      TEXT NOT NULL UNIQUE,
    enabled   INTEGER NOT NULL DEFAULT 1,
    last_scan REAL,
    error     TEXT
);

CREATE TABLE IF NOT EXISTS images (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id    INTEGER NOT NULL,
    relpath    TEXT NOT NULL,
    size       INTEGER NOT NULL DEFAULT 0,
    mtime_ns   INTEGER NOT NULL DEFAULT 0,
    width      INTEGER,
    height     INTEGER,
    format     TEXT,
    source     TEXT NOT NULL DEFAULT 'none',
    prompt     TEXT,
    negative   TEXT,
    model      TEXT,
    sampler    TEXT,
    scheduler  TEXT,
    steps      INTEGER,
    cfg        REAL,
    seed       INTEGER,
    params_json TEXT,
    infotext   TEXT,
    raw_json   TEXT,
    tags       TEXT,
    seen_gen   INTEGER NOT NULL DEFAULT 0,
    indexed_at REAL NOT NULL DEFAULT 0,
    UNIQUE(root_id, relpath)
);

CREATE INDEX IF NOT EXISTS images_root   ON images(root_id);
CREATE INDEX IF NOT EXISTS images_mtime  ON images(mtime_ns DESC);
CREATE INDEX IF NOT EXISTS images_source ON images(source);
CREATE INDEX IF NOT EXISTS images_model  ON images(model);
CREATE INDEX IF NOT EXISTS images_seen   ON images(root_id, seen_gen);

CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    prompt, negative, model, tags,
    content='images', content_rowid='id', tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS images_fts_ins AFTER INSERT ON images BEGIN
    INSERT INTO images_fts(rowid, prompt, negative, model, tags)
    VALUES (new.id, new.prompt, new.negative, new.model, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS images_fts_del AFTER DELETE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, prompt, negative, model, tags)
    VALUES ('delete', old.id, old.prompt, old.negative, old.model, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS images_fts_upd AFTER UPDATE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, prompt, negative, model, tags)
    VALUES ('delete', old.id, old.prompt, old.negative, old.model, old.tags);
    INSERT INTO images_fts(rowid, prompt, negative, model, tags)
    VALUES (new.id, new.prompt, new.negative, new.model, new.tags);
END;
"""

#: Everything FTS5 treats as syntax. Stripped rather than escaped, because the
#: search box is a search box, not a query language.
_FTS_STRIP = re.compile(r"[^\w\s]+", re.UNICODE)


def fts_query(text: str) -> str:
    """Turn arbitrary user text into an FTS5 MATCH expression that cannot fail.

    Every token is stripped of punctuation and requoted as a prefix term, so
    ``"(*`` searches for nothing rather than raising a syntax error, and
    ``portrait, red hair`` finds rows carrying both words.
    """
    cleaned = _FTS_STRIP.sub(" ", text or "")
    terms = [term for term in cleaned.split() if term]
    if not terms:
        return ""
    return " AND ".join(f'"{term}"*' for term in terms)


def search_terms(text: str) -> list[str]:
    """The words of a search, with the punctuation the box does not mean."""
    return [term for term in _FTS_STRIP.sub(" ", text or "").split() if term]


#: What one word of a search is looked for in. The file's path is among them,
#: so a search finds a picture by name as well as by what it shows.
_SEARCHED = ("relpath", "prompt", "negative", "model", "tags")

#: Weights and brackets around a prompt's tag: "(red hair:1.2)" is "red hair".
_TAG_TRIM = re.compile(r"^[\s(\[{<]+|[\s)\]}>]+$")
_TAG_WEIGHT = re.compile(r":\s*-?\d+(\.\d+)?\s*$")


def split_tags(text: str | None) -> list[str]:
    """The comma-separated tags of a caption or prompt, tidied and lowercased."""
    out: list[str] = []
    # A LoRA or embedding call is not a tag, wherever in the line it sits.
    text = re.sub(r"<[^<>]*>", ",", text or "")
    for piece in text.replace("\n", ",").split(","):
        tag = _TAG_TRIM.sub("", piece)
        tag = _TAG_WEIGHT.sub("", tag)
        tag = _TAG_TRIM.sub("", tag).lower()
        # A sentence is not a tag anyone browses by.
        if not tag or len(tag) > 60:
            continue
        out.append(tag)
    return out


class BrowserStore:
    """The index. Thread-safe; cheap to construct, opens lazily per thread."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        # Create the schema up front so a reader can never meet an empty file.
        with self._write_lock:
            self._connect().executescript(_SCHEMA)

    # -- connections --------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path), timeout=30.0, isolation_level=None
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        """Close this thread's connection. Other threads keep theirs."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # pragma: no cover - already broken
                pass
            self._local.conn = None

    # -- roots --------------------------------------------------------------
    def roots(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT r.id, r.path, r.enabled, r.last_scan, r.error, "
            "  (SELECT COUNT(*) FROM images i WHERE i.root_id = r.id) AS count "
            "FROM roots r"
        )
        if enabled_only:
            sql += " WHERE r.enabled = 1"
        sql += " ORDER BY r.id"
        rows = self._connect().execute(sql).fetchall()
        return [
            {
                "id": row["id"],
                "path": row["path"],
                "enabled": bool(row["enabled"]),
                "count": int(row["count"]),
                "error": row["error"],
                "last_scan": row["last_scan"],
            }
            for row in rows
        ]

    def root(self, root_id: int) -> dict[str, Any] | None:
        for row in self.roots():
            if row["id"] == root_id:
                return row
        return None

    def add_root(self, path: str) -> int:
        with self._write_lock:
            cursor = self._connect().execute(
                "INSERT INTO roots(path, enabled) VALUES (?, 1)", (str(path),)
            )
        return int(cursor.lastrowid)

    def delete_root(self, root_id: int) -> list[sqlite3.Row]:
        """Drop a root and its rows. Returns the rows, so thumbs can follow."""
        with self._write_lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT id, root_id, relpath, mtime_ns FROM images WHERE root_id = ?",
                (root_id,),
            ).fetchall()
            conn.execute("BEGIN")
            try:
                conn.execute("DELETE FROM images WHERE root_id = ?", (root_id,))
                conn.execute("DELETE FROM roots WHERE id = ?", (root_id,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return rows

    def set_root_state(
        self,
        root_id: int,
        *,
        last_scan: float | None = None,
        error: str | None = None,
        clear_error: bool = False,
    ) -> None:
        with self._write_lock:
            conn = self._connect()
            if last_scan is not None:
                conn.execute(
                    "UPDATE roots SET last_scan = ? WHERE id = ?", (last_scan, root_id)
                )
            if clear_error:
                conn.execute("UPDATE roots SET error = NULL WHERE id = ?", (root_id,))
            elif error is not None:
                conn.execute(
                    "UPDATE roots SET error = ? WHERE id = ?", (error[:500], root_id)
                )

    # -- images -------------------------------------------------------------
    def existing(self, root_id: int) -> dict[str, tuple[int, int, int]]:
        """``relpath -> (id, size, mtime_ns)`` for one root, in one query."""
        rows = self._connect().execute(
            "SELECT id, relpath, size, mtime_ns FROM images WHERE root_id = ?",
            (root_id,),
        )
        return {
            row["relpath"]: (row["id"], row["size"], row["mtime_ns"]) for row in rows
        }

    def upsert(self, root_id: int, records: Sequence[dict[str, Any]], gen: int) -> int:
        """Insert or replace a batch of parsed files. One transaction."""
        if not records:
            return 0
        now = time.time()
        payload = [
            (
                root_id,
                record["relpath"],
                int(record.get("size") or 0),
                int(record.get("mtime_ns") or 0),
                record.get("width"),
                record.get("height"),
                record.get("format"),
                record.get("source") or "none",
                record.get("prompt"),
                record.get("negative"),
                record.get("model"),
                record.get("sampler"),
                record.get("scheduler"),
                record.get("steps"),
                record.get("cfg"),
                record.get("seed"),
                _dump(record.get("params")),
                record.get("infotext"),
                _dump(record.get("raw")),
                record.get("tags"),
                gen,
                now,
            )
            for record in records
        ]
        with self._write_lock:
            conn = self._connect()
            conn.execute("BEGIN")
            try:
                conn.executemany(
                    """
                    INSERT INTO images(
                        root_id, relpath, size, mtime_ns, width, height, format,
                        source, prompt, negative, model, sampler, scheduler,
                        steps, cfg, seed, params_json, infotext, raw_json, tags,
                        seen_gen, indexed_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(root_id, relpath) DO UPDATE SET
                        size=excluded.size, mtime_ns=excluded.mtime_ns,
                        width=excluded.width, height=excluded.height,
                        format=excluded.format, source=excluded.source,
                        prompt=excluded.prompt, negative=excluded.negative,
                        model=excluded.model, sampler=excluded.sampler,
                        scheduler=excluded.scheduler, steps=excluded.steps,
                        cfg=excluded.cfg, seed=excluded.seed,
                        params_json=excluded.params_json,
                        infotext=excluded.infotext, raw_json=excluded.raw_json,
                        tags=excluded.tags, seen_gen=excluded.seen_gen,
                        indexed_at=excluded.indexed_at
                    """,
                    payload,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return len(payload)

    def touch(self, ids: Sequence[int], gen: int) -> None:
        """Bump ``seen_gen`` for rows a scan found unchanged."""
        if not ids:
            return
        with self._write_lock:
            conn = self._connect()
            conn.execute("BEGIN")
            try:
                for start in range(0, len(ids), 500):
                    chunk = ids[start : start + 500]
                    marks = ",".join("?" * len(chunk))
                    conn.execute(
                        f"UPDATE images SET seen_gen = ? WHERE id IN ({marks})",
                        (gen, *chunk),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def max_gen(self) -> int:
        """The highest pass number any row carries, from this run or an earlier one."""
        row = self._connect().execute("SELECT MAX(seen_gen) AS gen FROM images").fetchone()
        return int(row["gen"] or 0)

    def stale(self, root_id: int, gen: int) -> list[sqlite3.Row]:
        """Rows a completed pass did not see. Callers delete their thumbs."""
        return self._connect().execute(
            "SELECT id, root_id, relpath, mtime_ns FROM images "
            "WHERE root_id = ? AND seen_gen < ?",
            (root_id, gen),
        ).fetchall()

    def delete(self, ids: Iterable[int]) -> int:
        ids = [int(value) for value in ids]
        if not ids:
            return 0
        with self._write_lock:
            conn = self._connect()
            conn.execute("BEGIN")
            try:
                for start in range(0, len(ids), 500):
                    chunk = ids[start : start + 500]
                    marks = ",".join("?" * len(chunk))
                    conn.execute(f"DELETE FROM images WHERE id IN ({marks})", chunk)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return len(ids)

    def rows_of(self, root_id: int) -> list[sqlite3.Row]:
        """Every row of one root, with what a thumbnail's name is made from."""
        return self._connect().execute(
            "SELECT id, root_id, relpath, mtime_ns FROM images WHERE root_id = ?",
            (root_id,),
        ).fetchall()

    def get(self, image_id: int) -> sqlite3.Row | None:
        columns = ", ".join(_IMAGE_COLUMNS)
        return self._connect().execute(
            f"SELECT {columns} FROM images WHERE id = ?", (image_id,)
        ).fetchone()

    def by_relpath(self, root_id: int, relpath: str) -> sqlite3.Row | None:
        return self._connect().execute(
            "SELECT id, root_id, relpath, mtime_ns FROM images "
            "WHERE root_id = ? AND relpath = ?",
            (root_id, relpath),
        ).fetchone()

    def lora_rows(self) -> list[sqlite3.Row]:
        """Every picture whose metadata mentions a LoRA, newest first."""
        return self._connect().execute(
            "SELECT id, infotext, prompt FROM images "
            "WHERE infotext LIKE '%lora%' OR prompt LIKE '%<lora:%' "
            "OR prompt LIKE '%<lyco:%' ORDER BY mtime_ns DESC"
        ).fetchall()

    def total(self) -> int:
        row = self._connect().execute("SELECT COUNT(*) AS n FROM images").fetchone()
        return int(row["n"]) if row else 0

    # -- search -------------------------------------------------------------
    def _filters(
        self,
        q: str,
        root: int | None,
        source: str | None,
        model: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        terms = search_terms(q)
        if (q or "").strip() and not terms:
            # The query was all punctuation: nothing can match it.
            clauses.append("1 = 0")
        # Every word has to be somewhere in the row, anywhere inside a word:
        # "hous" finds "lighthouse", which a prefix index never would.
        for term in terms:
            # The only LIKE wildcard a stripped word can still carry is "_".
            like = "%" + term.replace("_", "!_") + "%"
            clauses.append(
                "("
                + " OR ".join(f"i.{column} LIKE ? ESCAPE '!'" for column in _SEARCHED)
                + ")"
            )
            args.extend([like] * len(_SEARCHED))
        if root is not None:
            clauses.append("i.root_id = ?")
            args.append(int(root))
        if source:
            clauses.append("i.source = ?")
            args.append(source)
        if model:
            clauses.append("i.model = ?")
            args.append(model)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, args

    def search(
        self,
        q: str = "",
        root: int | None = None,
        source: str | None = None,
        model: str | None = None,
        sort: str = "newest",
        offset: int = 0,
        limit: int = 200,
    ) -> tuple[int, list[dict[str, Any]]]:
        where, args = self._filters(q, root, source, model)
        order = SORTS.get(sort, SORTS["newest"])
        limit = max(1, min(int(limit or 1), MAX_LIMIT))
        offset = max(0, int(offset or 0))
        conn = self._connect()
        total_row = conn.execute(
            f"SELECT COUNT(*) AS n FROM images i{where}", args
        ).fetchone()
        total = int(total_row["n"]) if total_row else 0
        rows = conn.execute(
            "SELECT i.id, i.root_id, i.relpath, i.width, i.height, i.mtime_ns, "
            f"i.source, i.model FROM images i{where} ORDER BY {order} "
            "LIMIT ? OFFSET ?",
            [*args, limit, offset],
        ).fetchall()
        items = [
            {
                "id": row["id"],
                "name": row["relpath"].replace("\\", "/").rsplit("/", 1)[-1],
                "relpath": row["relpath"],
                "root_id": row["root_id"],
                "width": row["width"],
                "height": row["height"],
                "mtime": (row["mtime_ns"] or 0) / 1e9,
                "source": row["source"] or "none",
                "model": row["model"],
            }
            for row in rows
        ]
        return total, items

    def tags(self, root: int | None = None, limit: int = 400) -> list[dict[str, Any]]:
        """Every tag the index has read, most used first.

        A picture's tags are its caption file when it has one and its prompt
        otherwise, so a folder of generations and a folder of tagged training
        images both have something to list.
        """
        where = " WHERE root_id = ?" if root is not None else ""
        args: list[Any] = [int(root)] if root is not None else []
        counts: dict[str, int] = {}
        for row in self._connect().execute(
            f"SELECT tags, prompt FROM images{where}", args
        ):
            for tag in set(split_tags(row["tags"] or row["prompt"])):
                counts[tag] = counts.get(tag, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [
            {"value": tag, "count": count}
            for tag, count in ranked[: max(1, int(limit))]
        ]

    def facets(self, root: int | None = None) -> dict[str, list[dict[str, Any]]]:
        conn = self._connect()
        where = " WHERE i.root_id = ?" if root is not None else ""
        args: list[Any] = [int(root)] if root is not None else []
        sources = conn.execute(
            "SELECT i.source AS value, COUNT(*) AS n FROM images i"
            f"{where} GROUP BY i.source ORDER BY n DESC",
            args,
        ).fetchall()
        model_where = where or " WHERE 1 = 1"
        models = conn.execute(
            "SELECT i.model AS value, COUNT(*) AS n FROM images i"
            f"{model_where} AND i.model IS NOT NULL AND i.model != '' "
            "GROUP BY i.model ORDER BY n DESC LIMIT 500",
            args,
        ).fetchall()
        return {
            "sources": [
                {"value": row["value"] or "none", "count": int(row["n"])}
                for row in sources
            ],
            "models": [
                {"value": row["value"], "count": int(row["n"])} for row in models
            ],
        }


def _dump(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def load_json(value: Any) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):  # pragma: no cover - corrupt row
        return None
