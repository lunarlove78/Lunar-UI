"""Extension points.

Lunar has no "Extensions" tab and no installer. A plugin is a folder in
``plugins/`` containing ``plugin.py`` with a module-level function::

    def setup(registry):
        registry.sampler("my_sampler")(my_sampler_fn)

Folders whose name starts with ``_`` or ``.``, or that contain a ``DISABLED``
marker file, are skipped. A plugin that raises during import or ``setup()`` is
logged and skipped -- it can never take the app down.
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from ..core import paths
from ..core.log import get_logger

log = get_logger(__name__)

T = TypeVar("T")

#: the registries a plugin may contribute to
REGISTRY_NAMES = (
    "model_archs",
    "samplers",
    "schedulers",
    "scripts",
    "ui_panels",
    "api_routes",
)


@dataclass
class PluginInfo:
    """Bookkeeping for one discovered plugin folder."""

    name: str
    path: Path
    loaded: bool = False
    error: str | None = None
    contributions: dict[str, list[str]] = field(default_factory=dict)


class Registry:
    """Named registries plus plugin discovery."""

    def __init__(self) -> None:
        self._tables: dict[str, dict[str, Any]] = {
            name: {} for name in REGISTRY_NAMES
        }
        self.plugins: dict[str, PluginInfo] = {}
        self._current: PluginInfo | None = None

    # -- generic access ----------------------------------------------------
    def table(self, kind: str) -> dict[str, Any]:
        if kind not in self._tables:
            raise KeyError(f"unknown registry {kind!r}")
        return self._tables[kind]

    def names(self, kind: str) -> list[str]:
        return list(self.table(kind))

    def get(self, kind: str, name: str, default: Any = None) -> Any:
        return self.table(kind).get(name, default)

    def add(self, kind: str, name: str, value: Any, *, replace: bool = False) -> Any:
        table = self.table(kind)
        if name in table and not replace:
            raise ValueError(f"{kind} {name!r} is already registered")
        table[name] = value
        if self._current is not None:
            self._current.contributions.setdefault(kind, []).append(name)
        return value

    def register(
        self, kind: str, name: str, *, replace: bool = False
    ) -> Callable[[T], T]:
        """Decorator form: ``@registry.register("samplers", "euler")``."""

        def decorator(value: T) -> T:
            self.add(kind, name, value, replace=replace)
            return value

        return decorator

    # -- convenience decorators, one per registry --------------------------
    def model_arch(self, name: str, *, replace: bool = False):
        return self.register("model_archs", name, replace=replace)

    def sampler(self, name: str, *, replace: bool = False):
        return self.register("samplers", name, replace=replace)

    def scheduler(self, name: str, *, replace: bool = False):
        return self.register("schedulers", name, replace=replace)

    def script(self, name: str, *, replace: bool = False):
        return self.register("scripts", name, replace=replace)

    def ui_panel(self, name: str, *, replace: bool = False):
        return self.register("ui_panels", name, replace=replace)

    def api_route(self, name: str, *, replace: bool = False):
        return self.register("api_routes", name, replace=replace)

    # -- discovery ---------------------------------------------------------
    def discover(self, plugins_dir: Path | None = None) -> list[PluginInfo]:
        """Import every plugin in *plugins_dir* and run its ``setup()``."""
        root = Path(plugins_dir or paths.PLUGINS_DIR)
        if not root.is_dir():
            return []

        found: list[PluginInfo] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith((".", "_")):
                continue
            if (entry / "DISABLED").exists():
                log.info("plugin %s skipped (DISABLED marker)", entry.name)
                continue
            module_file = entry / "plugin.py"
            if not module_file.is_file():
                continue
            found.append(self._load_one(entry.name, module_file))
        return found

    def _load_one(self, name: str, module_file: Path) -> PluginInfo:
        info = PluginInfo(name=name, path=module_file.parent)
        self.plugins[name] = info
        previous, self._current = self._current, info
        try:
            module_name = f"lunar_plugin_{name}"
            spec = importlib.util.spec_from_file_location(module_name, module_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load {module_file}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            setup = getattr(module, "setup", None)
            if not callable(setup):
                raise AttributeError("plugin.py has no callable setup(registry)")
            setup(self)
        except Exception as exc:
            info.loaded = False
            info.error = f"{type(exc).__name__}: {exc}"
            log.error("plugin %s failed to load: %s", name, info.error)
            log.debug("%s", traceback.format_exc())
            self._rollback(info)
        else:
            info.loaded = True
            log.info("plugin %s loaded", name)
        finally:
            self._current = previous
        return info

    def _rollback(self, info: PluginInfo) -> None:
        """Remove whatever a failing plugin managed to register."""
        for kind, names in info.contributions.items():
            for name in names:
                self._tables[kind].pop(name, None)
        info.contributions.clear()

    # -- reporting ---------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "registries": {k: sorted(v) for k, v in self._tables.items()},
            "plugins": {
                name: {
                    "loaded": info.loaded,
                    "error": info.error,
                    "path": str(info.path),
                    "contributions": info.contributions,
                }
                for name, info in self.plugins.items()
            },
        }


#: process-wide registry
registry = Registry()


def discover_plugins(plugins_dir: Path | None = None) -> list[PluginInfo]:
    return registry.discover(plugins_dir)
