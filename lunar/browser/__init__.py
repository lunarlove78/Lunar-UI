"""The Image Browser's index: a sqlite catalogue of the user's image folders.

Nothing here touches the GPU or the worker. A background thread walks the
registered roots, reads each file's generation metadata with PIL (headers only,
never pixels) and writes it into a sqlite database under ``data/browser``.
The API layer only ever reads that database.

The index is derived data. Deleting ``data/browser`` loses nothing: the next
scan rebuilds it from the images themselves.
"""

from __future__ import annotations

from .scanner import BrowserService
from .store import BrowserStore

__all__ = ["BrowserService", "BrowserStore"]
