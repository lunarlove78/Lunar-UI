"""Model code copied verbatim from the tagger model repos.

Nothing here is Lunar's own work and nothing here is edited: the files are the
upstream sources, byte for byte, so that the weights can be loaded without
``trust_remote_code=True`` -- which would execute whatever the repo happens to
contain on the day it is fetched. See each subfolder's ``VENDOR.md``.
"""

from __future__ import annotations
