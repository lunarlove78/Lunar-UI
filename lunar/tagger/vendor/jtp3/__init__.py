"""JTP-3 Hydra model code, from ``RedRocket/JTP-3`` on Hugging Face.

``hydra/`` is the upstream package, unedited. Its internal imports are
relative, so it works as a subpackage here; the two upstream modules that use
absolute imports (``inference.py`` and ``utils/``) are a CLI and a
multiprocessing data loader, neither of which Lunar uses.

See ``VENDOR.md``.
"""

from __future__ import annotations
