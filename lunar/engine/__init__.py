"""The engine adapter.

Everything torch- or ComfyUI-shaped lives behind this package. The server
process, the REST layer and (from Phase 3) the UI only ever see the plain
dataclasses and dicts defined here -- never a comfy object.
"""

from __future__ import annotations

from .comfy_boot import boot, boot_info, is_booted

__all__ = ["boot", "boot_info", "is_booted"]
