"""Taggerine model code, from ``lodestones/taggerine`` on Hugging Face.

``inference_tagger_standalone.py`` is the upstream script, unedited. Lunar uses
its network definition and its checkpoint helpers and nothing else: the CLI,
the URL input and the PCA view are never called.

See ``VENDOR.md``.
"""

from __future__ import annotations
