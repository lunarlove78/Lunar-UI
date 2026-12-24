"""Tag autocomplete: the tables behind ``/api/tags/search``.

A port of a1111-sd-webui-tagcomplete's data side. The booru tag dumps in
``models/tags`` are big -- the merged danbooru+e621 file is 322k rows and
8 MB of text -- so nothing here builds a dict per row. One table is a handful
of parallel lists:

* ``keys``   lowercase names, **sorted**, so a prefix match is two bisects;
* ``names``  the name as written (the same string object as the key whenever
             the name is already lowercase, which is nearly always);
* ``cats``   / ``counts`` in :mod:`array`, two machine words per row;
* ``descs``  sparse: only the rows whose count column held prose instead;
* ``alias_keys`` / ``alias_rows`` a second sorted list, alias -> row index.

Tables are cached by ``(path, mtime, size)``, so a file that changes on disk
is re-read on the next search and one that does not is never read twice. The
cache holds a couple of entries only: two of these files resident is already
more memory than the feature is worth.

Three sources answer a query, in this order: the user's own file, the tag file
(with the extra-quality file before or after it, per setting), then the English
dictionary. Ranking inside the tag sources is the tag's own count, boosted by
how often this install has actually used it (``config/tag-usage.json``).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import threading
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..core import paths
from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

#: how many prefix matches one table will look at before it stops caring.
#: Ranking needs every match, but "ab" against 322k rows is a few hundred and
#: a cap keeps a one-character-over-the-minimum query from walking the file.
SCAN_CAP = 20_000

#: hard ceiling on what one request may return, whatever it asks for
MAX_LIMIT = 100

#: one recorded use is worth this much count -- more than any real tag has, so
#: a tag you have typed once beats the biggest tag you never have, and twice
#: beats once. That is the point of "frequency sort": your habits outrank the
#: dump.
USAGE_WEIGHT = 1_000_000_000

#: names kept in config/tag-usage.json. Past this the rarest are dropped.
USAGE_CAP = 4000

#: how many parsed CSV tables stay resident
TABLE_CACHE = 3

_lock = threading.RLock()
#: held across every read-modify-write of my-tags.txt, so two requests at once
#: cannot undo each other's change or race on the shared .tmp file
_user_write = threading.RLock()


# ---------------------------------------------------------------------------
# where things live (looked up per call, so tests can move the folders)
# ---------------------------------------------------------------------------
def tags_dir() -> Path:
    """The primary tags folder. Everything written goes here."""
    return paths.TAGS_DIR


def tags_dirs() -> list[Path]:
    """Every folder searched for tag files, the primary one first.

    ``paths.models_root``, when set, contributes its ``tags`` subfolder as a
    second place to look, exactly as it does for the model kinds.
    """
    from ..engine import models  # noqa: PLC0415 - lazy: keeps imports light

    found = [tags_dir()]
    extra = models.models_root_subfolder("tags")
    if extra is not None:
        try:
            same = extra.resolve() == found[0].resolve()
        except OSError:  # pragma: no cover - an unresolvable path is still one
            same = extra == found[0]
        if not same:
            found.append(extra)
    return found


def user_file() -> Path:
    return paths.CONFIG_DIR / "my-tags.txt"


def usage_file() -> Path:
    return paths.CONFIG_DIR / "tag-usage.json"


def _stamp(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)``, or None when there is no such file."""
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    enabled: bool = True
    tag_file: str = "danbooru.csv"
    extra_file: str = "extra-quality-tags.csv"
    extra_mode: str = "before"
    use_dictionary: bool = True
    dictionary_file: str = "EnglishDictionary.csv"
    chant_file: str = ""
    max_results: int = 5
    min_chars: int = 2
    frequency_sort: bool = True


def config() -> Config:
    s = get_settings()
    mode = s.get_str("tagcomplete.extra_mode", "before").strip().lower()
    return Config(
        enabled=s.get_bool("tagcomplete.enabled", True),
        tag_file=s.get_str("tagcomplete.tag_file", "danbooru.csv").strip(),
        extra_file=s.get_str("tagcomplete.extra_file", "").strip(),
        extra_mode="after" if mode == "after" else "before",
        use_dictionary=s.get_bool("tagcomplete.use_dictionary", True),
        dictionary_file=s.get_str("tagcomplete.dictionary_file", "").strip(),
        chant_file=s.get_str("tagcomplete.chant_file", "").strip(),
        max_results=max(1, s.get_int("tagcomplete.max_results", 5)),
        min_chars=max(1, s.get_int("tagcomplete.min_chars", 2)),
        frequency_sort=s.get_bool("tagcomplete.frequency_sort", True),
    )


# ---------------------------------------------------------------------------
# one CSV file
# ---------------------------------------------------------------------------
@dataclass
class EditorIndex:
    keys: list[str] = field(default_factory=list)
    rows: array = field(default_factory=lambda: array("i"))
    alias_keys: list[str] = field(default_factory=list)
    alias_rows: array = field(default_factory=lambda: array("i"))
    alias_positions: array = field(default_factory=lambda: array("i"))
    alias_offsets: array = field(default_factory=lambda: array("i"))


@dataclass
class Table:
    """Parallel lists, not rows. See the module docstring."""

    keys: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    cats: array = field(default_factory=lambda: array("i"))
    counts: array = field(default_factory=lambda: array("q"))
    descs: dict[int, str] = field(default_factory=dict)
    alias_keys: list[str] = field(default_factory=list)
    alias_rows: array = field(default_factory=lambda: array("i"))
    editor: EditorIndex | None = None

    def __len__(self) -> int:
        return len(self.keys)


def _to_int(text: str) -> int | None:
    text = text.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:  # a few dumps write 1.2e6
        return int(float(text))
    except ValueError:
        return None


def parse_csv(path: Path) -> Table:
    """Read ``name,category,count,"a,b,c"``, forgiving every missing column.

    The extra-quality file writes prose where the count goes
    (``masterpiece,5,Quality tag,,``): a count that is not a number reads as
    0 and the text is kept as the row's description.
    """
    # Read flat, sort once by a permutation. Building a tuple (or an alias
    # list) per row would double the peak for a file this size, and the peak
    # is what a user notices.
    raw_keys: list[str] = []
    raw_names: list[str] = []
    raw_cats = array("i")
    raw_counts = array("q")
    raw_descs: dict[int, str] = {}
    aliases: list[tuple[str, int]] = []

    with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        for parts in csv.reader(handle):
            if not parts:
                continue
            name = parts[0].strip()
            if not name or name.startswith("#"):
                continue
            key = name.lower()
            index = len(raw_keys)
            raw_keys.append(key)
            # One string for both when the name is already lowercase, which is
            # the common case: it halves the lists' share of the memory.
            raw_names.append(key if name == key else name)
            raw_cats.append(_to_int(parts[1]) or 0 if len(parts) > 1 else 0)
            raw_count = parts[2] if len(parts) > 2 else ""
            count = _to_int(raw_count)
            raw_counts.append(count or 0)
            if count is None and raw_count.strip():
                raw_descs[index] = raw_count.strip()
            if len(parts) > 3 and parts[3]:
                for alias in parts[3].split(","):
                    alias = alias.strip()
                    if alias:
                        aliases.append((alias.lower(), index))

    order = sorted(range(len(raw_keys)), key=raw_keys.__getitem__)
    moved = array("i", bytes(4 * len(order)))
    for new, old in enumerate(order):
        moved[old] = new

    table = Table()
    table.keys = [raw_keys[i] for i in order]
    table.names = [raw_names[i] for i in order]
    table.cats = array("i", (raw_cats[i] for i in order))
    table.counts = array("q", (raw_counts[i] for i in order))
    table.descs = {moved[i]: text for i, text in raw_descs.items()}

    aliases.sort(key=lambda pair: pair[0])
    table.alias_keys = [alias for alias, _ in aliases]
    table.alias_rows = array("i", (moved[row] for _, row in aliases))
    return table


_tables: dict[tuple[str, int, int], Table] = {}


def table_for(path: Path) -> Table | None:
    """The parsed table for *path*, re-read when the file has changed."""
    stamp = _stamp(path)
    if stamp is None:
        return None
    key = (str(path), stamp[0], stamp[1])
    with _lock:
        cached = _tables.get(key)
        if cached is not None:
            return cached
    table = parse_csv(path)
    with _lock:
        _tables[key] = table
        # Drop any other generation of this same file first, then the oldest.
        for other in [k for k in _tables if k[0] == key[0] and k != key]:
            del _tables[other]
        while len(_tables) > TABLE_CACHE:
            del _tables[next(iter(_tables))]
    log.info("tag file loaded: %s (%d rows)", path.name, len(table))
    return table


def _named(filename: str) -> Path | None:
    """Resolve a settings filename in one of the tags folders, or None.

    The primary folder wins when both hold the name.
    """
    name = (filename or "").strip()
    if not name:
        return None
    # A filename, never a path: a setting is not a way out of models/tags.
    if "/" in name or "\\" in name or name in (".", ".."):
        return None
    for folder in tags_dirs():
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# usage counts
# ---------------------------------------------------------------------------
_usage: dict[str, int] = {}
_usage_stamp: tuple[int, int] | None = None
_usage_loaded = False


def usage() -> dict[str, int]:
    """``name -> times used``, re-read when the file changes underneath us."""
    global _usage, _usage_stamp, _usage_loaded
    path = usage_file()
    stamp = _stamp(path)
    with _lock:
        if _usage_loaded and stamp == _usage_stamp:
            return _usage
        counts: dict[str, int] = {}
        if stamp is not None:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, dict):
                for name, value in data.items():
                    if isinstance(name, str) and isinstance(value, int):
                        counts[name] = max(0, value)
        _usage = counts
        _usage_stamp = stamp
        _usage_loaded = True
        return _usage


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def record_use(name: str) -> int:
    """Count one use of *name* and return its new total."""
    name = (name or "").strip()
    if not name:
        return 0
    with _lock:
        counts = dict(usage())
        total = counts.get(name, 0) + 1
        counts[name] = total
        if len(counts) > USAGE_CAP:
            # The name just used is kept whatever its count, so the cap can
            # never throw away the write that caused it.
            others = [
                pair
                for pair in sorted(counts.items(), key=lambda pair: -pair[1])
                if pair[0] != name
            ]
            counts = dict(others[: USAGE_CAP - 1])
            counts[name] = total
        _write_atomic(usage_file(), json.dumps(counts, indent=0, sort_keys=True))
        global _usage_stamp, _usage, _usage_loaded
        _usage = counts
        _usage_stamp = _stamp(usage_file())
        _usage_loaded = True
        return total


# ---------------------------------------------------------------------------
# the user's own file
# ---------------------------------------------------------------------------
@dataclass
class UserRow:
    name: str
    category: int | str | None = None
    aliases: list[str] = field(default_factory=list)
    replacement: str | None = None
    hidden: bool = False


def parse_user_text(text: str) -> tuple[list[UserRow], list[dict[str, Any]]]:
    """Parse ``config/my-tags.txt``. Errors are per line, never fatal.

    Supported lines::

        # a comment
        tag
        tag, category, alias1|alias2
        mq => masterpiece, best quality, highres
        -hidden_tag
    """
    rows: list[UserRow] = []
    errors: list[dict[str, Any]] = []

    for number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("-"):
            name = line[1:].strip()
            if not name or "," in name or "=>" in name:
                errors.append({"line": number, "message": "expected -tagname"})
                continue
            rows.append(UserRow(name=name, hidden=True))
            continue

        if "=>" in line:
            left, _, right = line.partition("=>")
            name = left.strip()
            replacement = right.strip()
            if not name:
                errors.append({"line": number, "message": "no tag before =>"})
                continue
            if not replacement:
                errors.append({"line": number, "message": "nothing after =>"})
                continue
            rows.append(UserRow(name=name, replacement=replacement))
            continue

        parts = [part.strip() for part in line.split(",")]
        if len(parts) > 3:
            errors.append(
                {"line": number, "message": "expected tag, category, aliases"}
            )
            continue
        name = parts[0]
        if not name:
            errors.append({"line": number, "message": "no tag name"})
            continue
        category: int | str | None = None
        if len(parts) > 1 and parts[1]:
            number_value = _to_int(parts[1])
            category = number_value if number_value is not None else parts[1]
        aliases: list[str] = []
        if len(parts) > 2 and parts[2]:
            aliases = [a.strip() for a in parts[2].split("|") if a.strip()]
        rows.append(UserRow(name=name, category=category, aliases=aliases))

    return rows, errors


_user_rows: list[UserRow] = []
_user_stamp: tuple[int, int] | None = None
_user_loaded = False


def user_rows() -> list[UserRow]:
    """The user's rows, re-parsed whenever the file's mtime moves."""
    global _user_rows, _user_stamp, _user_loaded
    path = user_file()
    stamp = _stamp(path)
    with _lock:
        if _user_loaded and stamp == _user_stamp:
            return _user_rows
        rows: list[UserRow] = []
        if stamp is not None:
            try:
                rows, _ = parse_user_text(path.read_text(encoding="utf-8"))
            except OSError:
                rows = []
        _user_rows = rows
        _user_stamp = stamp
        _user_loaded = True
        return _user_rows


def read_user_text() -> str:
    path = user_file()
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def write_user_text(text: str) -> list[dict[str, Any]]:
    """Save the file and hand back the lines that did not parse."""
    with _user_write:
        _, errors = parse_user_text(text)
        if text and not text.endswith("\n"):
            text += "\n"
        _write_atomic(user_file(), text)
        with _lock:
            global _user_loaded
            _user_loaded = False
        return errors


def append_user_line(tag: str, replacement: str | None = None) -> str:
    """Add one line for *tag*, unless an identical one is already there."""
    with _user_write:
        tag = (tag or "").strip()
        if not tag:
            raise ValueError("no tag given")
        line = f"{tag} => {replacement.strip()}" if (replacement or "").strip() else tag
        current = read_user_text()
        if line in [existing.strip() for existing in current.splitlines()]:
            return line
        if current and not current.endswith("\n"):
            current += "\n"
        _write_atomic(user_file(), f"{current}{line}\n")
        with _lock:
            global _user_loaded
            _user_loaded = False
        return line


def append_user_lines(tags: list[str]) -> int:
    """Add a line per tag in *tags*, in one write. Returns how many landed.

    Blanks are dropped, a tag whose line is already in the file is skipped,
    and a tag repeated inside *tags* is only added once. The file is written
    once and the cache invalidated once, however long the list is.
    """
    with _user_write:
        current = read_user_text()
        seen = {existing.strip() for existing in current.splitlines()}
        fresh: list[str] = []
        for tag in tags or []:
            line = (tag or "").strip()
            if not line or line in seen:
                continue
            seen.add(line)
            fresh.append(line)
        if not fresh:
            return 0
        if current and not current.endswith("\n"):
            current += "\n"
        _write_atomic(user_file(), current + "".join(f"{line}\n" for line in fresh))
        with _lock:
            global _user_loaded
            _user_loaded = False
        return len(fresh)


def remove_user_tags(tags: list[str]) -> int:
    """Take the rows naming any of *tags* out of the file. Returns how many went.

    A row matches by its tag name, case-insensitive, with ``_`` the same as a
    space; what a row replaces its tag with never counts as a name. Every other
    line, comments and blanks included, stays as it was.
    """

    def key(name: str) -> str:
        return name.strip().casefold().replace("_", " ")

    wanted = {(row.hidden, key(row.name)) for line in tags or [] for row in parse_user_text(line)[0]}
    if not wanted:
        return 0
    with _user_write:
        kept: list[str] = []
        removed = 0
        for line in read_user_text().splitlines(keepends=True):
            rows, _ = parse_user_text(line)
            if rows and (rows[0].hidden, key(rows[0].name)) in wanted:
                removed += 1
            else:
                kept.append(line)
        if removed:
            write_user_text("".join(kept))
        return removed


# ---------------------------------------------------------------------------
# chants
# ---------------------------------------------------------------------------
@dataclass
class Chant:
    name: str
    terms: str = ""
    content: str = ""
    color: int | str | None = None


_chants: list[Chant] = []
_chant_stamp: tuple[str, int, int] | None = None


def chants() -> list[Chant]:
    global _chants, _chant_stamp
    path = _named(config().chant_file)
    stamp = _stamp(path) if path is not None else None
    key = None if path is None or stamp is None else (str(path), stamp[0], stamp[1])
    with _lock:
        if key == _chant_stamp:
            return _chants
        found: list[Chant] = []
        if path is not None:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, list):
                for entry in data:
                    if not isinstance(entry, dict):
                        continue
                    name = str(entry.get("name") or "").strip()
                    if not name:
                        continue
                    found.append(
                        Chant(
                            name=name,
                            terms=str(entry.get("terms") or ""),
                            content=str(entry.get("content") or ""),
                            color=entry.get("color"),
                        )
                    )
        _chants = found
        _chant_stamp = key
        return _chants


# ---------------------------------------------------------------------------
# searching
# ---------------------------------------------------------------------------
def _prefix_range(keys: list[str], prefix: str) -> Iterable[int]:
    """Indices of every key in the sorted *keys* starting with *prefix*."""
    start = bisect_left(keys, prefix)
    end = min(len(keys), start + SCAN_CAP)
    for index in range(start, end):
        if not keys[index].startswith(prefix):
            return
        yield index


def _score(count: int, name: str, boost: dict[str, int]) -> int:
    used = boost.get(name, 0)
    return count + used * USAGE_WEIGHT


def _table_hits(
    table: Table,
    query: str,
    source: str,
    boost: dict[str, int],
    want: int,
    hidden: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Name matches ranked, then alias matches ranked. Never interleaved."""
    by_name: list[tuple[int, int]] = []
    for index in _prefix_range(table.keys, query):
        if hidden and _editor_key(table.names[index]) in hidden:
            continue
        by_name.append((-_score(table.counts[index], table.names[index], boost), index))
    by_name.sort()

    seen = {index for _, index in by_name}
    by_alias: list[tuple[int, int, str]] = []
    for position in _prefix_range(table.alias_keys, query):
        index = table.alias_rows[position]
        if hidden and _editor_key(table.names[index]) in hidden:
            continue
        if index in seen:
            continue
        by_alias.append(
            (
                -_score(table.counts[index], table.names[index], boost),
                index,
                table.alias_keys[position],
            )
        )
    by_alias.sort()

    out: list[dict[str, Any]] = []
    for _, index in by_name[:want]:
        out.append(_item(table, index, source))
    for _, index, alias in by_alias[: max(0, want - len(out))]:
        item = _item(table, index, source)
        item["alias"] = alias
        out.append(item)
    return out


def _item(table: Table, index: int, source: str) -> dict[str, Any]:
    item: dict[str, Any] = {
        "name": table.names[index],
        "category": table.cats[index],
        "count": table.counts[index],
        "source": source,
    }
    desc = table.descs.get(index)
    if desc:
        item["description"] = desc
    return item


def _user_hits(query: str, want: int, hidden: set[str] | None = None) -> list[dict[str, Any]]:
    named: list[dict[str, Any]] = []
    aliased: list[dict[str, Any]] = []
    for row in user_rows():
        if row.hidden or (hidden and _editor_key(row.name) in hidden):
            continue
        item: dict[str, Any] = {
            "name": row.name,
            "category": row.category if row.category is not None else 0,
            "count": 0,
            "source": "user",
        }
        if row.replacement:
            item["replacement"] = row.replacement
        if row.name.lower().startswith(query):
            named.append(item)
            continue
        alias = next(
            (a for a in row.aliases if a.lower().startswith(query)),
            None,
        )
        if alias is not None:
            aliased.append({**item, "alias": alias})
    return (named + aliased)[:want]


def _chant_hits(query: str, want: int, hidden: set[str] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chant in chants():
        if hidden and _editor_key(chant.name) in hidden:
            continue
        haystack = f"{chant.name} {chant.terms}".lower()
        if not any(word.startswith(query) for word in haystack.split()):
            continue
        item: dict[str, Any] = {
            "name": chant.name,
            "category": chant.color if chant.color is not None else 0,
            "count": 0,
            "source": "chant",
            "replacement": chant.content,
        }
        if chant.terms:
            item["description"] = chant.terms
        out.append(item)
        if len(out) >= want:
            break
    return out


def search(query: str, limit: int | None = None) -> list[dict[str, Any]]:
    """The completion list for *query*, best first, at most *limit* long."""
    settings = config()
    if not settings.enabled:
        return []

    raw = (query or "").strip()
    if len(raw) < settings.min_chars:
        return []

    want = settings.max_results if limit is None else limit
    want = max(1, min(MAX_LIMIT, want))

    word = raw.lower()
    tag_query = word.replace(" ", "_")
    boost = usage() if settings.frequency_sort else {}

    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    hidden = {_editor_key(row.name) for row in user_rows() if row.hidden}

    def add(items: list[dict[str, Any]]) -> None:
        for item in items:
            if len(out) >= want:
                return
            key = str(item["name"]).lower()
            if key in taken:
                continue
            taken.add(key)
            out.append(item)

    add(_user_hits(word, want, hidden))
    add(_chant_hits(word, want, hidden))

    extra = _named(settings.extra_file)
    main = _named(settings.tag_file)
    blocks: list[tuple[Path, str]] = []
    if extra is not None and settings.extra_mode == "before":
        blocks.append((extra, "extra"))
    if main is not None:
        blocks.append((main, "tag"))
    if extra is not None and settings.extra_mode == "after":
        blocks.append((extra, "extra"))

    for path, source in blocks:
        if len(out) >= want:
            break
        table = table_for(path)
        if table is not None:
            add(_table_hits(table, tag_query, source, boost, want, hidden))

    if settings.use_dictionary and len(out) < want:
        words = _named(settings.dictionary_file)
        table = table_for(words) if words is not None else None
        if table is not None:
            # The dictionary matches the word as typed, not the tag spelling,
            # and any word that is already a tag above is not worth a row. Its
            # third column is a corpus frequency, not an image count: nothing
            # would read "3.4 billion" as anything but wrong, so it goes.
            words_found = _table_hits(table, word, "dict", {}, want, hidden)
            for item in words_found:
                item["count"] = 0
            add(words_found)

    return out[:want]


def _editor_key(name: str) -> str:
    return name.strip().casefold().replace(" ", "_")


def _editor_index(table: Table) -> EditorIndex:
    """Build compact normalized indexes once, keeping the tables' parallel-list layout."""
    with _lock:
        if table.editor is None:
            index = EditorIndex()
            names = [_editor_key(name) for name in table.names]
            order = sorted(range(len(names)), key=names.__getitem__)
            index.keys = [names[row] for row in order]
            index.rows = array("i", order)
            aliases = [_editor_key(alias) for alias in table.alias_keys]
            order = sorted(range(len(aliases)), key=aliases.__getitem__)
            index.alias_keys = [aliases[position] for position in order]
            index.alias_rows = array("i", (table.alias_rows[position] for position in order))
            # A reverse index gives a row's aliases without scanning the alias table.
            index.alias_positions = array("i", sorted(
                range(len(table.alias_rows)), key=table.alias_rows.__getitem__,
            ))
            offsets = array("i", [0]) * (len(table) + 1)
            for row in table.alias_rows:
                offsets[row + 1] += 1
            for row in range(len(table)):
                offsets[row + 1] += offsets[row]
            index.alias_offsets = offsets
            table.editor = index
        return table.editor


def _row_aliases(table: Table, index: EditorIndex, row: int) -> list[str]:
    start, end = index.alias_offsets[row], index.alias_offsets[row + 1]
    return [table.alias_keys[index.alias_positions[position]] for position in range(start, end)]


def _editor_tables() -> Iterable[Table]:
    settings = config()
    for filename in dict.fromkeys((settings.tag_file, settings.extra_file)):
        path = _named(filename)
        table = table_for(path) if path is not None else None
        if table is not None:
            yield table


def check(text: str) -> list[dict[str, str]]:
    """All exact conflicts, including hidden entries, regardless of completion settings."""
    key = _editor_key(text)
    if not key:
        return []
    conflicts: list[dict[str, str]] = []

    def add(kind: str, name: str, detail: str = "") -> None:
        item = {"kind": kind, "name": name, "detail": detail}
        if item not in conflicts:
            conflicts.append(item)

    for table in _editor_tables():
        index = _editor_index(table)
        for position in range(bisect_left(index.keys, key), bisect_right(index.keys, key)):
            add("tag", table.names[index.rows[position]])
        matched_rows = dict.fromkeys(index.alias_rows[position] for position in range(
            bisect_left(index.alias_keys, key), bisect_right(index.alias_keys, key),
        ))
        for row in matched_rows:
            for alias in _row_aliases(table, index, row):
                if _editor_key(alias) == key:
                    add("alias", alias, table.names[row])
    for row in user_rows():
        if _editor_key(row.name) == key:
            kind = "hidden" if row.hidden else "conversion" if row.replacement else "user_tag"
            add(kind, row.name, row.replacement or "")
        for alias in row.aliases:
            if _editor_key(alias) == key:
                add("user_alias", alias, row.name)
    return conflicts


def lookup(query: str, limit: int = 50) -> list[dict[str, Any]]:
    """Built-in name/alias prefix matches, including hidden tags for the editor."""
    key = _editor_key(query)
    if not key:
        return []
    want = max(1, min(MAX_LIMIT, limit))
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for table in _editor_tables():
        index = _editor_index(table)
        matched_rows = [index.rows[position] for position in _prefix_range(index.keys, key)]
        matched_rows.extend(index.alias_rows[position] for position in _prefix_range(index.alias_keys, key))
        for row in dict.fromkeys(matched_rows):
            name = table.names[row]
            identity = _editor_key(name)
            if identity in seen:
                continue
            seen.add(identity)
            items.append({"name": name, "category": table.cats[row],
                          "aliases": _row_aliases(table, index, row)})
            if len(items) >= want:
                return items
    return items


def files() -> list[str]:
    """The csv and json files in the tags folders, for the settings dropdowns.

    Both folders are merged under one flat list of names, deduped the way
    :func:`_named` resolves them: a name in the primary folder wins.
    """
    found: dict[str, None] = {}
    for folder in tags_dirs():
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if entry.is_file() and entry.suffix.lower() in (".csv", ".json"):
                found.setdefault(entry.name, None)
    return sorted(found)


# The file editor keeps CSV records in disk order, independently of the sorted
# autocomplete table. Only one page ever leaves this cache for the browser.
@dataclass
class FileTable:
    records: list[list[str]]
    positions: list[int]
    rows: list[dict[str, Any]]
    search: list[str]
    exact: dict[str, list[tuple[int, str, str]]]
    mtime: float
    size: int


class FileChanged(ValueError):
    pass


_file_tables: dict[tuple[str, int, int], FileTable] = {}
_file_write = threading.RLock()


def _csv_file(filename: str) -> Path:
    if not isinstance(filename, str) or any(c in filename for c in '/\\:\x00'):
        raise ValueError("Choose a CSV filename, never a path")
    if Path(filename).suffix.lower() != ".csv":
        raise ValueError("Choose a CSV file")
    path = _named(filename)
    if path is None or path.resolve().parent != path.parent.resolve():
        raise ValueError("Tag CSV file not found")
    return path


def _file_table(path: Path) -> FileTable:
    info = path.stat()
    key = (str(path), info.st_mtime_ns, info.st_size)
    with _lock:
        if key in _file_tables:
            return _file_tables[key]
        with path.open(encoding="utf-8", newline="") as handle:
            records = list(csv.reader(handle))
        positions: list[int] = []
        rows: list[dict[str, Any]] = []
        search_keys: list[str] = []
        exact: dict[str, list[tuple[int, str, str]]] = {}
        for position, parts in enumerate(records):
            if not parts or not parts[0].strip() or (len(parts) == 1 and parts[0].startswith("#")):
                continue
            name = parts[0].strip().lstrip("\ufeff")
            # Common Danbooru export headers are metadata, not editable tags.
            if not rows and name.casefold() in ("name", "tag", "tag_name") and len(parts) > 1 and parts[1].strip().casefold() in ("category", "type"):
                continue
            row_id = len(rows)
            aliases = [a.strip() for a in parts[3].split(",") if a.strip()] if len(parts) > 3 else []
            row = {"id": row_id, "name": name,
                   "category": (_to_int(parts[1]) or 0) if len(parts) > 1 else 0,
                   "count": (_to_int(parts[2]) or 0) if len(parts) > 2 else 0,
                   "aliases": aliases}
            rows.append(row)
            positions.append(position)
            search_keys.append("\x00".join(_editor_key(s) for s in [name, *aliases]))
            for kind, text in [("tag", name), *(("alias", a) for a in aliases)]:
                exact.setdefault(_editor_key(text), []).append((row_id, kind, text))
        table = FileTable(records, positions, rows, search_keys, exact, info.st_mtime, info.st_size)
        # Do not publish a table carrying a stamp from a different generation.
        if _stamp(path) != (info.st_mtime_ns, info.st_size):
            raise FileChanged("File changed on disk, reload")
        for old in list(_file_tables):
            if old[0] == key[0]:
                del _file_tables[old]
        _file_tables[key] = table
        while len(_file_tables) > TABLE_CACHE:
            del _file_tables[next(iter(_file_tables))]
        return table


def file_rows(filename: str, query: str = "", offset: str = "0", limit: str = "100") -> dict[str, Any]:
    try:
        start, amount = int(offset), int(limit)
    except (ValueError, TypeError) as exc:
        raise ValueError("offset and limit must be integers") from exc
    if start < 0 or amount < 1 or amount > MAX_LIMIT:
        raise ValueError("offset must be nonnegative and limit must be 1 to 100")
    table = _file_table(_csv_file(filename))
    key = _editor_key(query)
    matched = [i for i, text in enumerate(table.search) if key in text] if key else range(len(table.rows))
    return {"file": filename, "total": len(table.rows), "matched": len(matched),
            "offset": start, "rows": [table.rows[i] for i in matched[start:start + amount]],
            "mtime": table.mtime, "size": table.size}


def file_check(filename: str, text: str, skip_id: str = "") -> dict[str, Any]:
    try:
        skip = int(skip_id) if skip_id != "" else None
    except (ValueError, TypeError) as exc:
        raise ValueError("skip_id must be a row index") from exc
    table = _file_table(_csv_file(filename))
    if skip is not None and not 0 <= skip < len(table.rows):
        raise ValueError("skip_id must be a row index")
    conflicts = []
    for row_id, kind, name in table.exact.get(_editor_key(text), []):
        if row_id != skip:
            item = {"kind": kind, "name": name,
                    "detail": table.rows[row_id]["name"] if kind == "alias" else ""}
            if item not in conflicts:
                conflicts.append(item)
    return {"conflicts": conflicts}


def _file_record(row: Any) -> list[str]:
    if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
        raise ValueError("Tag name must not be empty")
    category, count, aliases = row.get("category"), row.get("count"), row.get("aliases")
    if type(category) is not int or not 0 <= category <= 99:
        raise ValueError("Category must be a number from 0 to 99")
    if type(count) is not int or count < 0:
        raise ValueError("Count must be an integer of at least 0")
    if not isinstance(aliases, list) or any(not isinstance(a, str) for a in aliases):
        raise ValueError("Aliases must be a list of strings")
    return [row["name"].strip(), str(category), str(count), ",".join(a.strip() for a in aliases if a.strip())]


def file_save(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Expected file, changes and expect")
    path = _csv_file(body.get("file"))
    changes, expect = body.get("changes"), body.get("expect")
    if not isinstance(changes, dict) or not isinstance(expect, dict):
        raise ValueError("Expected changes and a file stamp")
    if type(expect.get("mtime")) not in (int, float) or type(expect.get("size")) is not int:
        raise ValueError("Expected mtime and size")
    edit, add, delete = (changes.get(k, []) for k in ("edit", "add", "delete"))
    if any(not isinstance(items, list) for items in (edit, add, delete)):
        raise ValueError("edit, add and delete must be lists")
    with _file_write:
        table = _file_table(path)
        if (expect["mtime"], expect["size"]) != (table.mtime, table.size):
            raise FileChanged("File changed on disk, reload")
        def row_id(value: Any) -> int:
            if type(value) is not int or not 0 <= value < len(table.rows):
                raise ValueError("Invalid row id")
            return value
        removed = {row_id(value) for value in delete}
        edited: dict[int, list[str]] = {}
        for row in edit:
            record = _file_record(row)
            identity = row_id(row.get("id"))
            if identity in edited or identity in removed:
                raise ValueError("Row edited or deleted more than once")
            edited[identity] = record
        added = [_file_record(row) for row in add]
        replacements = {table.positions[i]: record for i, record in edited.items()}
        deleted_positions = {table.positions[i] for i in removed}
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
                temp_path = Path(handle.name)
                writer = csv.writer(handle, lineterminator="\n")
                for position, record in enumerate(table.records):
                    if position not in deleted_positions:
                        writer.writerow(replacements.get(position, record))
                writer.writerows(added)
                handle.flush()
                os.fsync(handle.fileno())
            current = path.stat()
            if (current.st_mtime, current.st_size) != (table.mtime, table.size):
                raise FileChanged("File changed on disk, reload")
            try:
                with path.with_name(path.name + ".bak").open("xb") as backup, path.open("rb") as original:
                    shutil.copyfileobj(original, backup)
            except FileExistsError:
                pass
            os.replace(temp_path, path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        info = path.stat()
        return {"ok": True, "total": len(table.rows) - len(removed) + len(added),
                "mtime": info.st_mtime, "size": info.st_size}


def reset_cache() -> None:
    """Forget everything loaded. For tests, and for a settings change."""
    global _usage_loaded, _user_loaded, _chant_stamp
    with _lock:
        _tables.clear()
        _file_tables.clear()
        _usage_loaded = False
        _user_loaded = False
        _chant_stamp = None
