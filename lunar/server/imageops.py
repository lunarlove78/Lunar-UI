"""Routes for the dataset image operations (``/api/imageops``).

Thin wrappers around :mod:`lunar.tagger.imageops`. Every route reads or writes
files in a folder the user names, so every route is localhost only, and the
PIL work runs on a thread so a big image never holds the event loop.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..tagger import imageops as ops

router = APIRouter(prefix="/api/imageops", tags=["imageops"])

#: same rule as ``_is_local`` in api.py
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

#: edits must show at once, so the browser revalidates every time
NO_CACHE = "no-cache"

#: an address that names the image's version only ever means that version
VERSIONED = "private, max-age=86400"

#: how many thumbnails stay in memory
THUMB_CACHE_SIZE = 512


def _is_local(request: Request) -> bool:
    client = request.client
    return client is not None and client.host in LOCAL_HOSTS


def _local_only(request: Request) -> None:
    if not _is_local(request):
        raise HTTPException(403, "Image operations are only allowed from this computer")


async def _run(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return await asyncio.to_thread(fn, *args)
    except ValueError as exc:  # ImageOpsError, TaggerPathError
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(400, f"could not read or write the image: {exc}") from exc


# ---------------------------------------------------------------------------
# bodies
# ---------------------------------------------------------------------------
class Box(BaseModel):
    left: float
    top: float
    right: float
    bottom: float


class DirBody(BaseModel):
    dir: str = ""


class BucketCropBody(BaseModel):
    dir: str = ""
    rel: str = ""
    box: Box
    width: int
    height: int


class CropBody(BaseModel):
    dir: str = ""
    rel: str = ""
    box: Box
    duplicate: bool = False


class RelsBody(BaseModel):
    dir: str = ""
    rels: list[str] = Field(default_factory=list)


class FlipBody(RelsBody):
    duplicate: bool = False
    vertical: bool = False


class RotateBody(RelsBody):
    degrees: float = 0


class CaptionsBody(RelsBody):
    add: list[str] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@router.post("/list")
async def list_images(body: DirBody, request: Request):
    _local_only(request)
    return await _run(lambda: ops.list_images(ops.folder(body.dir)))


@router.post("/bucket-crop")
async def bucket_crop(body: BucketCropBody, request: Request):
    _local_only(request)
    return await _run(
        lambda: ops.bucket_crop(
            ops.folder(body.dir), body.rel, body.box.model_dump(), body.width, body.height
        )
    )


@router.post("/crop")
async def crop(body: CropBody, request: Request):
    _local_only(request)
    return await _run(
        lambda: ops.crop(ops.folder(body.dir), body.rel, body.box.model_dump(), body.duplicate)
    )


@router.post("/flip")
async def flip(body: FlipBody, request: Request):
    _local_only(request)
    return await _run(
        lambda: ops.flip(ops.folder(body.dir), body.rels, body.duplicate, body.vertical)
    )


@router.post("/rotate")
async def rotate(body: RotateBody, request: Request):
    _local_only(request)
    return await _run(lambda: ops.rotate(ops.folder(body.dir), body.rels, body.degrees))


@router.post("/duplicate")
async def duplicate(body: RelsBody, request: Request):
    _local_only(request)
    return await _run(lambda: ops.duplicate(ops.folder(body.dir), body.rels))


@router.post("/delete")
async def delete(body: RelsBody, request: Request):
    _local_only(request)
    return await _run(lambda: ops.delete(ops.folder(body.dir), body.rels))


@router.post("/undo")
async def undo(body: DirBody, request: Request):
    _local_only(request)
    return await _run(lambda: ops.undo(ops.folder(body.dir)))


@router.post("/captions")
async def captions(body: CaptionsBody, request: Request):
    _local_only(request)
    return await _run(
        lambda: ops.edit_captions(ops.folder(body.dir), body.rels, body.add, body.remove)
    )


# ---------------------------------------------------------------------------
# serving
# ---------------------------------------------------------------------------
_thumbs: OrderedDict[tuple[str, int, int, int], bytes] = OrderedDict()
_thumbs_lock = Lock()


def _thumb(dir: str, rel: str, size: int) -> bytes:
    path = ops.image_path(ops.folder(dir), rel)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, size)
    with _thumbs_lock:
        data = _thumbs.get(key)
        if data is not None:
            _thumbs.move_to_end(key)
            return data
    data = ops.thumbnail(path, size)
    with _thumbs_lock:
        _thumbs[key] = data
        while len(_thumbs) > THUMB_CACHE_SIZE:
            _thumbs.popitem(last=False)
    return data


@router.get("/thumb")
async def thumb(
    request: Request,
    dir: str = Query(""),
    rel: str = Query(""),
    size: int = Query(256, ge=16, le=1024),
    v: str = Query(""),  # the image's mtime, so an edit gets a new address
):
    _local_only(request)
    data = await _run(_thumb, dir, rel, size)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": VERSIONED if v else NO_CACHE})


@router.get("/file")
async def file(request: Request, dir: str = Query(""), rel: str = Query("")):
    _local_only(request)
    path: Path = await _run(lambda: ops.image_path(ops.folder(dir), rel))
    return FileResponse(path, headers={"Cache-Control": NO_CACHE})
