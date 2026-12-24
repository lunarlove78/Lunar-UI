"""Logging: console + rotating file in ``logs/lunar.log``."""

from __future__ import annotations

import logging
import logging.handlers
import sys

from . import paths

_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
_DATEFMT = "%H:%M:%S"

_configured = False


def setup_logging(level: str | int = "INFO", tag: str = "server") -> logging.Logger:
    """Configure the root logger once per process.

    *tag* distinguishes the server and worker processes in the log line.
    """
    global _configured
    root = logging.getLogger()
    if _configured:
        return root

    paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(level)

    fmt = logging.Formatter(
        _FORMAT.replace("%(name)s", f"{tag}:%(name)s"), datefmt=_DATEFMT
    )

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    try:
        file_handler = logging.handlers.RotatingFileHandler(
            paths.LOG_FILE,
            maxBytes=4 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:  # pragma: no cover - e.g. log file locked
        root.warning("could not open %s, logging to console only", paths.LOG_FILE)

    # uvicorn installs its own noisy handlers; let them propagate to ours.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
