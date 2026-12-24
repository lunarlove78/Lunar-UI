"""One native folder dialog at a time, available only on this computer."""

from __future__ import annotations

import asyncio
import os
from threading import Lock

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/pick-folder", tags=["folders"])
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_dialog_lock = Lock()


def _is_local(request: Request) -> bool:
    return request.client is not None and request.client.host in LOCAL_HOSTS


def _tk_available() -> bool:
    try:
        import tkinter  # noqa: F401
        from tkinter import filedialog  # noqa: F401
    except ImportError:
        return False
    return True


def _dialog(start: str) -> str | None:
    import tkinter
    from tkinter import filedialog

    try:
        return _show_dialog(tkinter, filedialog, start)
    except tkinter.TclError as exc:
        raise RuntimeError(str(exc)) from exc


def _show_dialog(tkinter, filedialog, start: str) -> str | None:
    root = tkinter.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            parent=root, initialdir=start if os.path.isdir(start) else None,
            mustexist=True,
        )
        return os.path.normpath(selected) if selected else None
    finally:
        root.destroy()


class PickBody(BaseModel):
    start: str = ""


@router.get("")
async def availability(request: Request):
    return {"available": _is_local(request) and _tk_available()}


async def _pick(start: str) -> str | None:
    try:
        return await asyncio.to_thread(_dialog, start)
    finally:
        _dialog_lock.release()


@router.post("")
async def pick_folder(body: PickBody, request: Request):
    if not _is_local(request):
        raise HTTPException(403, "Folder dialogs are only allowed from this computer")
    if not _dialog_lock.acquire(blocking=False):
        raise HTTPException(409, "A folder dialog is already open")
    # Shield keeps the lock held until the window closes, even if the client leaves.
    try:
        path = await asyncio.shield(_pick(body.start))
    except (ImportError, RuntimeError, OSError) as exc:
        raise HTTPException(503, f"Could not open a folder dialog: {exc}") from exc
    return {"path": os.path.normpath(path) if path else None}


def _save_dialog(start: str, filename: str) -> str | None:
    import tkinter
    from tkinter import filedialog

    try:
        root = tkinter.Tk()
        try:
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.asksaveasfilename(
                parent=root, initialdir=start if os.path.isdir(start) else None,
                initialfile=filename, defaultextension=".jpg",
                filetypes=[("JPEG image", "*.jpg *.jpeg")], confirmoverwrite=True,
            )
            return os.path.normpath(selected) if selected else None
        finally:
            root.destroy()
    except tkinter.TclError as exc:
        raise RuntimeError(str(exc)) from exc


async def _ask_save(start: str, filename: str) -> str | None:
    try:
        return await asyncio.to_thread(_save_dialog, start, filename)
    finally:
        _dialog_lock.release()


async def ask_save_path(start: str, filename: str) -> str | None:
    """A native "Save as" dialog on this computer; None when cancelled.

    Shares the folder picker's lock, so only one dialog is ever open.
    Callers check that the request is local first.
    """
    if not _dialog_lock.acquire(blocking=False):
        raise HTTPException(409, "A file dialog is already open")
    try:
        return await asyncio.shield(_ask_save(start, filename))
    except (ImportError, RuntimeError, OSError) as exc:
        raise HTTPException(503, f"Could not open a save dialog: {exc}") from exc
