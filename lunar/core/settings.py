"""Layered settings.

``config/defaults.yaml`` ships with Lunar and is read-only as far as the app is
concerned. ``config/user.yaml`` holds only the keys the user actually changed,
so upgrading Lunar picks up new defaults automatically.

Keys are dotted paths into the nested YAML, e.g. ``server.port``.
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

from . import paths

ChangeListener = Callable[[str, Any, Any], None]

_MISSING = object()


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge *overlay* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _dig(data: dict, key: str, default: Any = _MISSING) -> Any:
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _plant(data: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


class Settings:
    """Merged view over the default and user configuration files."""

    def __init__(
        self,
        defaults_file: Path | None = None,
        user_file: Path | None = None,
    ) -> None:
        self.defaults_file = Path(defaults_file or paths.DEFAULTS_FILE)
        self.user_file = Path(user_file or paths.USER_CONFIG_FILE)
        self._lock = threading.RLock()
        self._defaults: dict = {}
        self._user: dict = {}
        self._merged: dict = {}
        self._listeners: list[ChangeListener] = []
        self.reload()

    # -- loading / saving --------------------------------------------------
    def reload(self) -> None:
        with self._lock:
            self._defaults = _load_yaml(self.defaults_file)
            self._user = _load_yaml(self.user_file)
            self._merged = _deep_merge(self._defaults, self._user)

    def save(self) -> None:
        """Persist the user overlay. Never touches ``defaults.yaml``."""
        with self._lock:
            self.user_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.user_file.with_suffix(self.user_file.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(
                    self._user, handle, sort_keys=True, allow_unicode=True
                )
            tmp.replace(self.user_file)

    # -- reading -----------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            value = _dig(self._merged, key, _MISSING)
        return copy.deepcopy(default) if value is _MISSING else copy.deepcopy(value)

    def get_str(self, key: str, default: str = "") -> str:
        return str(self.get(key, default))

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(self.get(key, default))
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.get(key, default))
        except (TypeError, ValueError):
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        value = self.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def get_path(self, key: str, default: str = "") -> Path:
        """Resolve a configured path relative to the project root."""
        return paths.resolve(self.get_str(key, default))

    def has(self, key: str) -> bool:
        with self._lock:
            return _dig(self._merged, key, _MISSING) is not _MISSING

    def as_dict(self) -> dict:
        """The fully merged configuration."""
        with self._lock:
            return copy.deepcopy(self._merged)

    def defaults(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._defaults)

    def overrides(self) -> dict:
        """Only what the user changed (what gets written to user.yaml)."""
        with self._lock:
            return copy.deepcopy(self._user)

    # -- writing -----------------------------------------------------------
    def set(self, key: str, value: Any, persist: bool = True) -> None:
        self.update({key: value}, persist=persist)

    def update(self, values: dict[str, Any], persist: bool = True) -> None:
        """Apply a batch of dotted-key updates and notify listeners once."""
        changes: list[tuple[str, Any, Any]] = []
        with self._lock:
            for key, value in values.items():
                old = _dig(self._merged, key, None)
                if old == value:
                    continue
                _plant(self._user, key, value)
                _plant(self._merged, key, value)
                changes.append((key, old, value))
            if changes and persist:
                self.save()
        for key, old, new in changes:
            self._notify(key, old, new)

    def reset(self, key: str, persist: bool = True) -> None:
        """Drop a user override so the default applies again."""
        with self._lock:
            parts = key.split(".")
            node = self._user
            for part in parts[:-1]:
                node = node.get(part) if isinstance(node, dict) else None
                if not isinstance(node, dict):
                    return
            if parts[-1] not in node:
                return
            old = _dig(self._merged, key, None)
            del node[parts[-1]]
            self._merged = _deep_merge(self._defaults, self._user)
            new = _dig(self._merged, key, None)
            if persist:
                self.save()
        self._notify(key, old, new)

    def prune_empty(self) -> int:
        """Drop now-empty branches from the user overlay.

        Resetting ``performance.max_vram_gb`` leaves ``performance: {}`` behind,
        which is noise in ``user.yaml`` and reads as "something is overridden
        here" when nothing is. Does not save; the caller decides when to.
        Returns how many branches were removed.
        """

        def walk(node: dict) -> int:
            removed = 0
            for key in list(node.keys()):
                child = node[key]
                if isinstance(child, dict):
                    removed += walk(child)
                    if not child:
                        del node[key]
                        removed += 1
            return removed

        with self._lock:
            return walk(self._user)

    # -- change listeners --------------------------------------------------
    def on_change(self, listener: ChangeListener) -> ChangeListener:
        with self._lock:
            self._listeners.append(listener)
        return listener

    def remove_listener(self, listener: ChangeListener) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _notify(self, key: str, old: Any, new: Any) -> None:
        with self._lock:
            listeners: Iterable[ChangeListener] = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(key, old, new)
            except Exception:  # pragma: no cover - a listener must never break a set()
                from .log import get_logger

                get_logger(__name__).exception(
                    "settings listener failed for key %s", key
                )


_settings: Settings | None = None
_settings_lock = threading.Lock()


def get_settings() -> Settings:
    """Process-wide settings singleton."""
    global _settings
    with _settings_lock:
        if _settings is None:
            _settings = Settings()
        return _settings
