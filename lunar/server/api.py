"""REST API.

Everything that touches the GPU is delegated to the worker process and awaited
off the event loop, so a wedged worker can never block the UI.
"""

from __future__ import annotations

import asyncio
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Body, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .. import version
from ..core import gen_presets as gen_presets_module
from ..core import paths, settings_schema
from ..core import resize_presets as resize_presets_module
from ..core import tagger_presets as tagger_presets_module
from ..core import theme as theme_module
from ..core.log import get_logger
from ..core.settings import get_settings
from ..plugins.registry import registry

# Pure pydantic and pathlib: the Tagger's schemas and path checks are safe to
# import here. Its backends are not, and are never imported in this process.
from ..tagger import dataset as tagger_dataset_module
from ..tagger.dataset import EditBody as TaggerEditBody
from ..tagger.dataset import ListBody as TaggerListBody
from ..tagger.dataset import RemoveTagBody as TaggerRemoveTagBody
from ..tagger.dataset import TextBody as TaggerTextBody
from ..tagger.dataset import UndoBody as TaggerUndoBody
from ..tagger.resize import PlanBody as ResizePlanBody
from ..tagger.schemas import PreviewBody as TaggerPreviewBody
from ..tagger.schemas import ScanBody as TaggerScanBody
from ..tagger.schemas import StartBody as TaggerStartBody
from . import clear_cache as clear_cache_module
from . import image_info as image_info_module
from . import networks as networks_module
from . import lora_defaults as lora_defaults_module
from . import lorasets as lorasets_module
from . import prompts as prompts_module
from . import tags as tags_module
from . import tokens as tokens_module
from . import wildcards as wildcards_module
from .worker_client import WorkerClient, WorkerError

log = get_logger(__name__)

router = APIRouter(prefix="/api")

_STARTED_AT = time.time()

#: New every process, so the UI can tell a restarted server from this one
#: answering again. A reconnect keeps the token; a restart changes it.
_BOOT = uuid.uuid4().hex

_nvml_ready: bool | None = None


def _worker(request: Request) -> WorkerClient:
    worker: WorkerClient | None = getattr(request.app.state, "worker", None)
    if worker is None:
        raise HTTPException(status_code=503, detail="worker is not configured")
    return worker


def _jobs(request: Request):
    queue = getattr(request.app.state, "jobs", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="job queue is not running")
    return queue


async def _call(request: Request, command: str, timeout: float = 120.0, **args):
    worker = _worker(request)
    try:
        return await asyncio.to_thread(worker.call, command, timeout, **args)
    except WorkerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# GPU / host stats (no torch in the server process)
# ---------------------------------------------------------------------------
def _nvml():
    global _nvml_ready
    try:
        import pynvml
    except Exception:
        _nvml_ready = False
        return None
    if _nvml_ready is None:
        try:
            pynvml.nvmlInit()
            _nvml_ready = True
        except Exception:
            _nvml_ready = False
    return pynvml if _nvml_ready else None


def gpu_stats(worker_vram: dict[str, Any] | None = None) -> dict[str, Any]:
    """Card-wide numbers from NVML, plus the worker's own peak and cap.

    NVML sees the whole card (including the desktop); only the worker knows
    what *it* reserved and what ceiling it is under, and the server has no
    torch, so that half arrives over the event channel.
    """
    pynvml = _nvml()
    if pynvml is None:
        return {"available": False, **_worker_vram_fields(worker_vram)}
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total = int(memory.total)
        used = int(memory.used)
        return {
            "available": True,
            "name": name,
            "vram_total": total,
            "vram_used": used,
            "vram_free": total - used,
            "vram_percent": round(100.0 * used / max(1, total), 1),
            **_worker_vram_fields(worker_vram),
        }
    except Exception as exc:  # pragma: no cover - driver hiccup
        return {"available": False, "error": str(exc)}


def _worker_vram_fields(worker_vram: dict[str, Any] | None) -> dict[str, Any]:
    usage = worker_vram or {}
    return {
        "worker_reserved": usage.get("reserved"),
        "worker_peak": usage.get("peak_reserved"),
        "vram_cap": usage.get("cap"),
        "warn_percent": get_settings().get_float("performance.vram_warn_percent", 90.0),
    }


def host_stats() -> dict[str, Any]:
    try:
        import psutil

        memory = psutil.virtual_memory()
        return {
            "ram_total": int(memory.total),
            "ram_used": int(memory.total - memory.available),
            "cpu_percent": psutil.cpu_percent(interval=None),
        }
    except Exception:  # pragma: no cover
        return {}


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": version.__version__,
        "phase": version.PHASE,
        "uptime": round(time.time() - _STARTED_AT, 3),
        "boot": _BOOT,
    }


@router.get("/system")
async def system(request: Request) -> dict[str, Any]:
    worker = getattr(request.app.state, "worker", None)
    return {
        "worker": worker.status() if worker is not None else {"state": "dead"},
        "gpu": gpu_stats(getattr(request.app.state, "vram", None)),
        "vram_warning": getattr(request.app.state, "vram_warning", None),
        "training": request.app.state.training.status(),
        "host": host_stats(),
        "platform": {
            "system": platform.system(),
            "python": platform.python_version(),
        },
        "root": str(paths.ROOT),
        "plugins": registry.summary()["plugins"],
        "version": version.__version__,
    }


@router.get("/settings")
async def read_settings() -> dict[str, Any]:
    settings = get_settings()
    values = settings.as_dict()
    # "dark" was the name of the only theme there used to be; it is "warm" now.
    # An old user.yaml keeps working: the stored value is read as warm rather
    # than reaching the UI as a choice it has never heard of.
    ui = values.get("ui")
    if isinstance(ui, dict) and "theme" in ui:
        ui["theme"] = settings_schema.normalise_theme(ui["theme"])
    return {
        "settings": values,
        "overrides": settings.overrides(),
    }


@router.get("/settings/schema")
async def settings_schema_route() -> dict[str, Any]:
    """Which keys the Settings tab shows, and how each one is edited."""
    return settings_schema.payload()


@router.post("/settings")
async def write_settings(values: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Apply dotted-key updates, e.g. ``{"server.port": 7861}``."""
    if not isinstance(values, dict) or not values:
        raise HTTPException(status_code=400, detail="expected a non-empty object")
    settings = get_settings()
    settings.update(values)
    return {"ok": True, "overrides": settings.overrides()}


class ResetSettingsBody(BaseModel):
    keys: list[str] = Field(default_factory=list)


@router.post("/settings/reset")
async def reset_settings(body: ResetSettingsBody) -> dict[str, Any]:
    """Drop user overrides so the shipped defaults apply again.

    Keys that are not in the schema are ignored rather than rejected: the UI
    sends whatever the section it is resetting contains, and a key that was
    retired between versions must not turn that into a 400.
    """
    settings = get_settings()
    known = set(settings_schema.keys())
    wanted = [key for key in body.keys if key in known]

    before = settings.overrides()
    changed = {key for key in wanted if _has_override(before, key)}
    for key in wanted:
        settings.reset(key, persist=False)
    settings.prune_empty()
    after = settings.overrides()
    if after != before:
        settings.save()

    restart = sorted(
        item["key"]
        for item in settings_schema.ITEMS
        if item["key"] in changed and item.get("restart")
    )
    return {"ok": True, "overrides": after, "restart": restart}


# ---------------------------------------------------------------------------
# themes
#
# The colour set is settings data, but it is not settings *presentation*: the
# generic Settings list cannot render eighteen swatches and fifty named sets,
# and POST /settings would take any rubbish the browser sent. So the editor
# gets its own four routes, and every value that lands in user.yaml has been
# through lunar.core.theme.
# ---------------------------------------------------------------------------
class ThemeColorsBody(BaseModel):
    colors: dict[str, Any] = Field(default_factory=dict)


def _theme_state(settings) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    return (
        theme_module.colors_from_settings(
            settings.get("ui.theme_colors"), settings.get("ui.theme")
        ),
        theme_module.user_presets(settings.get("ui.theme_presets")),
    )


@router.get("/themes")
async def read_themes() -> dict[str, Any]:
    """The colours in force, the user's presets, and the ones that ship."""
    settings = get_settings()
    colors, presets = _theme_state(settings)
    return {"colors": colors, "presets": presets, "builtins": theme_module.BUILTINS}


@router.put("/themes/colors")
async def write_theme_colors(body: ThemeColorsBody) -> dict[str, Any]:
    """Replace the colours in force. A partial set is filled in from Warm."""
    try:
        colors = theme_module.clean_colors(body.colors)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    settings = get_settings()
    settings.update({"ui.theme_colors": colors})
    return {"ok": True, "colors": colors}


@router.put("/themes/presets/{name}")
async def write_theme_preset(name: str, body: ThemeColorsBody) -> dict[str, Any]:
    """Save (or overwrite) one user preset. Built-in names are refused."""
    settings = get_settings()
    try:
        clean = theme_module.clean_name(name)
        colors = theme_module.clean_colors(body.colors)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    presets = theme_module.user_presets(settings.get("ui.theme_presets"))
    if clean not in presets and len(presets) >= theme_module.MAX_PRESETS:
        raise HTTPException(
            status_code=422,
            detail=f"there is room for {theme_module.MAX_PRESETS} presets",
        )
    presets[clean] = colors
    # Written whole rather than as a dotted key: a preset name may contain a
    # dot, and Settings.update would read that as a branch.
    settings.update({"ui.theme_presets": presets})
    return {"ok": True, "presets": presets}


@router.delete("/themes/presets/{name}")
async def delete_theme_preset(name: str) -> dict[str, Any]:
    settings = get_settings()
    presets = theme_module.user_presets(settings.get("ui.theme_presets"))
    clean = name.strip()
    if clean not in presets:
        raise HTTPException(status_code=404, detail=f"no preset named {clean}")
    del presets[clean]
    settings.update({"ui.theme_presets": presets})
    return {"ok": True, "presets": presets}


# ---------------------------------------------------------------------------
# generation presets
#
# The same shape as the theme routes above, and for the same reason: this is
# settings data that no generic settings row could edit, and POST /settings
# would take whatever the browser sent. The snapshot's *contents* belong to
# the browser; what is enforced here is the name, the tab, the count and the
# size. See lunar/core/gen_presets.py.
# ---------------------------------------------------------------------------
class GenPresetBody(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class GenPresetDefaultBody(BaseModel):
    name: str | None = None


def _gen_preset_state(settings) -> dict[str, Any]:
    presets = gen_presets_module.user_presets(settings.get("ui.gen_presets"))
    return {
        "presets": presets,
        "defaults": gen_presets_module.defaults(
            settings.get("ui.gen_preset_default"), presets
        ),
    }


@router.get("/gen-presets")
async def read_gen_presets() -> dict[str, Any]:
    """Every saved preset, per tab, and which one each tab starts from."""
    return _gen_preset_state(get_settings())


# Declared before /gen-presets/{tab}/{name} so a preset literally named
# "default" cannot shadow it: the tab is the last segment here, not the name.
@router.put("/gen-presets/default/{tab}")
async def write_gen_preset_default(tab: str, body: GenPresetDefaultBody) -> dict[str, Any]:
    """Point a tab at one of its presets, or at nothing."""
    settings = get_settings()
    try:
        clean_tab = gen_presets_module.clean_tab(tab)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    presets = gen_presets_module.user_presets(settings.get("ui.gen_presets"))
    stored = gen_presets_module.defaults(settings.get("ui.gen_preset_default"), presets)

    wanted = body.name.strip() if isinstance(body.name, str) else None
    if wanted:
        if wanted not in presets[clean_tab]:
            raise HTTPException(
                status_code=404, detail=f"no {clean_tab} preset named {wanted}"
            )
        stored[clean_tab] = wanted
    else:
        stored[clean_tab] = None

    settings.update({"ui.gen_preset_default": stored})
    return {"ok": True, "presets": presets, "defaults": stored}


@router.put("/gen-presets/{tab}/{name}")
async def write_gen_preset(tab: str, name: str, body: GenPresetBody) -> dict[str, Any]:
    """Save (or overwrite) one preset on one tab."""
    settings = get_settings()
    try:
        clean_tab = gen_presets_module.clean_tab(tab)
        clean = gen_presets_module.clean_name(name)
        snapshot = gen_presets_module.clean_snapshot(body.params)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    presets = gen_presets_module.user_presets(settings.get("ui.gen_presets"))
    bucket = presets[clean_tab]
    if clean not in bucket and len(bucket) >= gen_presets_module.MAX_PRESETS:
        raise HTTPException(
            status_code=422,
            detail=f"there is room for {gen_presets_module.MAX_PRESETS} presets",
        )
    bucket[clean] = snapshot
    # Written whole rather than as a dotted key: a preset name may contain a
    # dot, and Settings.update would read that as a branch.
    settings.update({"ui.gen_presets": presets})
    defaults = gen_presets_module.defaults(
        settings.get("ui.gen_preset_default"), presets
    )
    return {"ok": True, "presets": presets, "defaults": defaults}


@router.delete("/gen-presets/{tab}/{name}")
async def delete_gen_preset(tab: str, name: str) -> dict[str, Any]:
    """Delete one preset. A tab pointing at it stops pointing anywhere."""
    settings = get_settings()
    try:
        clean_tab = gen_presets_module.clean_tab(tab)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    presets = gen_presets_module.user_presets(settings.get("ui.gen_presets"))
    clean = name.strip()
    if clean not in presets[clean_tab]:
        raise HTTPException(
            status_code=404, detail=f"no {clean_tab} preset named {clean}"
        )
    del presets[clean_tab][clean]

    written: dict[str, Any] = {"ui.gen_presets": presets}
    stored = gen_presets_module.defaults(settings.get("ui.gen_preset_default"))
    if stored.get(clean_tab) == clean:
        stored[clean_tab] = None
        written["ui.gen_preset_default"] = stored
    settings.update(written)

    defaults = gen_presets_module.defaults(
        settings.get("ui.gen_preset_default"), presets
    )
    return {"ok": True, "presets": presets, "defaults": defaults}


def _has_override(overrides: dict[str, Any], key: str) -> bool:
    node: Any = overrides
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


@router.post("/skip")
async def skip(request: Request) -> dict[str, Any]:
    """Stop sampling the batch in hand and save it as it stands.

    Unlike ``/interrupt`` the job goes on: the partial pictures are decoded
    and written, and any batches still to come run in full.
    """
    worker = _worker(request)
    return {"ok": worker.skip(), "state": worker.state.value}


@router.post("/interrupt")
async def interrupt(request: Request) -> dict[str, Any]:
    worker = _worker(request)
    return {"ok": worker.interrupt(), "state": worker.state.value}


def _remember_vram(request: Request, result: Any) -> None:
    """Cache the snapshot the worker sends back with an unload.

    ``/api/system`` reports whatever the worker last told us it was holding.
    An unload frees the card but emits no job event, so without this the
    readout would keep the pre-unload figure until the next job.
    """
    usage = result.get("vram") if isinstance(result, dict) else None
    if isinstance(usage, dict) and usage.get("available"):
        request.app.state.vram = usage


@router.post("/unload")
async def unload(
    request: Request, scope: Literal["all", "gen", "tagger"] = "all"
) -> dict[str, Any]:
    """Unload everything, or only the generation / tagger models."""
    worker = _worker(request)
    if scope != "all" and worker.busy_scopes():
        raise HTTPException(
            status_code=409,
            detail="A job is still running. Stop it first, then unload.",
        )
    try:
        if scope == "all":
            result = await asyncio.to_thread(worker.unload)
        else:
            result = await asyncio.to_thread(worker.unload, scope=scope)
    except WorkerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _remember_vram(request, result)
    return {"ok": True, "result": result, "state": worker.state.value}


@router.post("/stop_unload")
async def stop_unload(request: Request) -> dict[str, Any]:
    """Stop & Unload All. Always returns; says which path it took.

    Unlike ``/interrupt``, this also empties the queue: "stop everything"
    would be a lie if the next five jobs started a second later.
    """
    worker = _worker(request)
    queue = getattr(request.app.state, "jobs", None)
    dropped = queue.clear_pending("stop & unload all") if queue is not None else 0
    result = await asyncio.to_thread(worker.stop_unload)
    if result.get("path") == "hard":
        # The process was killed and respawned: it holds nothing at all, and
        # the numbers from the dead one describe a process that is gone.
        request.app.state.vram = None
    else:
        _remember_vram(request, result.get("result"))
    result["ok"] = True
    result["queue_dropped"] = dropped
    return result


async def _stop_server(server: Any) -> None:
    """Ask uvicorn to come down, a beat after the reply went out."""
    await asyncio.sleep(0.25)
    server.should_exit = True


@router.post("/restart")
async def restart(request: Request, background: BackgroundTasks) -> dict[str, Any]:
    """Stop this process so the launcher starts a fresh one.

    Not localhost-only: like /unload and /stop_unload, someone running Lunar
    over the LAN behind --auth has the same claim on restarting it. The reply
    is sent first and the shutdown runs as a background task, so the browser
    hears "ok" before the socket goes away.
    """
    server = getattr(request.app.state, "server", None)
    if server is None:
        # create_app used on its own: nothing is watching for us to exit, so
        # going down would just be going down. 200, because a 404 would read
        # to the UI as "this build has no restart route".
        return {"ok": False, "reason": "this server was not started by the launcher"}
    if request.app.state.training.running():
        return {
            "ok": False,
            "training": True,
            "reason": "A training job is running and a restart would end it. "
            "Stop it on the Train tab first.",
        }

    request.app.state.restart_requested = True
    background.add_task(_stop_server, server)
    return {"ok": True}


@router.post("/debug/job")
async def debug_job(
    request: Request, spec: dict[str, Any] = Body(default={})
) -> dict[str, Any]:
    """Phase-1 test hook: runs the worker's dummy job."""
    worker = _worker(request)
    args = {
        "job_id": str(spec.get("job_id", f"job-{int(time.time() * 1000)}")),
        "steps": int(spec.get("steps", 20)),
        "sleep": float(spec.get("sleep", 0.1)),
        "alloc_mb": int(spec.get("alloc_mb", 0)),
        "hang": bool(spec.get("hang", False)),
        "oom": bool(spec.get("oom", False)),
    }
    wait = bool(spec.get("wait", True))
    timeout = float(spec.get("timeout", 300.0))

    try:
        if not wait:
            worker.submit("dummy_job", **args)
            return {"ok": True, "submitted": True, "job_id": args["job_id"]}
        result = await asyncio.to_thread(worker.call, "dummy_job", timeout, **args)
    except WorkerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True, "result": result}


# ---------------------------------------------------------------------------
# engine: models, samplers, schedulers
# ---------------------------------------------------------------------------
@router.get("/engine")
async def engine_info(request: Request) -> dict[str, Any]:
    """Boot decisions, performance flags and the full name lists."""
    return await _call(request, "engine_info", timeout=300.0)


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    return await _call(request, "list_models", timeout=300.0)


@router.post("/models/refresh")
async def refresh_models(request: Request) -> dict[str, Any]:
    return await _call(request, "list_models", timeout=300.0, refresh=True)


@router.post("/checkpoint")
async def set_checkpoint(
    request: Request, body: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    name = str(body.get("name", "")).strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    # A ``diffusion_models/...`` name also needs a text encoder; the worker
    # says so plainly when one is missing.
    text_encoder = str(body.get("text_encoder", "") or "").strip()
    result = await _call(
        request,
        "load_checkpoint",
        timeout=900.0,
        name=name,
        text_encoder=text_encoder,
    )
    return {"ok": True, "checkpoint": result}


@router.post("/vae")
async def set_vae(
    request: Request, body: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    name = str(body.get("name", "Automatic")).strip() or "Automatic"
    result = await _call(request, "set_vae", timeout=300.0, name=name)
    return {"ok": True, **result}


@router.get("/samplers")
async def list_samplers(request: Request) -> dict[str, Any]:
    info = await _call(request, "engine_info", timeout=300.0)
    return {"samplers": info.get("samplers", [])}


@router.get("/schedulers")
async def list_schedulers(request: Request) -> dict[str, Any]:
    info = await _call(request, "engine_info", timeout=300.0)
    return {"schedulers": info.get("schedulers", [])}


@router.get("/upscalers")
async def list_upscalers(request: Request) -> dict[str, Any]:
    listing = await _call(request, "list_models", timeout=300.0)
    return {"upscalers": listing.get("upscalers", [])}


@router.post("/infotext/parse")
async def parse_infotext(
    request: Request, body: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    # Read here rather than by the worker: there is no GPU work in a parameter
    # blob, and a Send pressed while a generation runs must not wait for it.
    from ..engine import infotext as infotext_module

    text = str(body.get("text", ""))
    result = await asyncio.to_thread(infotext_module.parse, text)
    return {"ok": True, "params": result}


@router.post("/image_info")
async def image_info(request: Request) -> dict[str, Any]:
    """Read an image's own generation metadata. The body is the raw file.

    Raw bytes rather than multipart: a drag-and-drop only ever carries one
    file, and a form encoding would pull in a dependency to unwrap something
    that was never wrapped. Parsing happens here, not in the worker -- there is
    no GPU work in it, and dropping an image must not queue behind a job.
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > image_info_module.MAX_BYTES:
        raise HTTPException(status_code=413, detail="image is too large")

    data = await request.body()
    if len(data) > image_info_module.MAX_BYTES:
        raise HTTPException(status_code=413, detail="image is too large")
    if not data:
        raise HTTPException(status_code=400, detail="no image in the request body")

    try:
        return await asyncio.to_thread(image_info_module.read, data)
    except image_info_module.ImageInfoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# txt2img
# ---------------------------------------------------------------------------
class UpscaleBody(BaseModel):
    """Extras' upscale, attached to a generation job.

    Same field names, ranges and defaults as :class:`ExtrasBody` minus the
    ones that make no sense here (there is no image to send, and the saving
    decision belongs to the generation). ``enabled`` off is the default and
    means the job runs exactly as it did before this field existed.
    """

    enabled: bool = False

    #: 0 scale by a factor, 1 scale to an exact size
    resize_mode: int = Field(default=0, ge=0, le=1)
    upscaling_resize: float = Field(default=2.0, ge=1.0, le=8.0)
    #: ceiling on the longest side, "scale by" only. 0 = none.
    max_side: int = Field(default=0, ge=0, le=16384)
    upscaling_resize_w: int = Field(default=1024, ge=64, le=8192)
    upscaling_resize_h: int = Field(default=1024, ge=64, le=8192)
    upscaling_crop: bool = True

    upscaler_1: str = "Lanczos"
    upscaler_2: str = "None"
    extras_upscaler_2_visibility: float = Field(default=0.0, ge=0.0, le=1.0)


async def _check_upscale_block(block: UpscaleBody) -> None:
    """422 on an upscaler name we do not have -- but only when it is on.

    A disabled block is never looked at by the worker, so a stale name in one
    must not stop a job that does not use it.
    """
    if not block.enabled:
        return
    known = await asyncio.to_thread(_extras_upscaler_names)
    _check_upscaler(block.upscaler_1, "upscale.upscaler_1", known)
    _check_upscaler(block.upscaler_2, "upscale.upscaler_2", known)


class Txt2ImgBody(BaseModel):
    """Every txt2img field, with A1111's defaults."""

    prompt: str = ""
    negative_prompt: str = ""

    checkpoint: str | None = None
    #: only for a ``diffusion_models/...`` checkpoint, which carries no text
    #: encoder of its own
    text_encoder: str = ""
    vae: str = "Automatic"

    sampler: str = "euler"
    scheduler: str = "normal"
    steps: int = Field(default=20, ge=1, le=1000)
    cfg_scale: float = Field(default=7.0, ge=0.0, le=100.0)
    rescale_cfg: float = Field(default=0.0, ge=0.0, le=1.0)

    width: int = Field(default=1024, ge=64, le=8192)
    height: int = Field(default=1024, ge=64, le=8192)

    seed: int = Field(default=-1, ge=-1)
    subseed: int = Field(default=-1, ge=-1)
    subseed_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    seed_resize_from_w: int = Field(default=0, ge=0, le=8192)
    seed_resize_from_h: int = Field(default=0, ge=0, le=8192)

    batch_size: int = Field(default=1, ge=1, le=32)
    batch_count: int = Field(default=1, ge=1, le=1000)

    clip_skip: int = Field(default=2, ge=1, le=12)
    rng: str = ""
    ensd: int = 0
    emphasis: str = ""

    enable_hr: bool = False
    hr_upscaler: str = "Latent"
    hr_steps: int = Field(default=0, ge=0, le=1000)
    hr_denoising_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    hr_scale: float = Field(default=2.0, ge=1.0, le=8.0)
    hr_resize_x: int = Field(default=0, ge=0, le=8192)
    hr_resize_y: int = Field(default=0, ge=0, le=8192)
    hr_checkpoint: str = ""
    hr_sampler: str = ""
    hr_scheduler: str = ""
    hr_cfg_scale: float = Field(default=0.0, ge=0.0, le=100.0)
    hr_rescale_cfg: float = Field(default=-1.0, ge=-1.0, le=1.0)
    hr_prompt: str = ""
    hr_negative_prompt: str = ""

    #: character reference, off without an image (see lunar/engine/reference.py)
    reference_image: str = Field(default="", max_length=16_000_000)
    reference_character: float = Field(default=.95, ge=0, le=1)
    reference_style: float = Field(default=.25, ge=0, le=1)
    reference_color: float = Field(default=.12, ge=0, le=1)
    reference_medium: str = Field(default="prompt", max_length=48, pattern="^[a-z0-9-]+$")
    reference_follow: bool = False
    reference_detail: float = Field(default=0., ge=0., le=1.)
    reference_box: tuple[float, float, float, float] | None = None

    @field_validator("reference_box")
    @classmethod
    def valid_reference_box(cls, box):
        if box is not None and not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("Reference box needs ordered normalized left, top, right, bottom coordinates")
        return box

    reference_layout: float = Field(default=0.0, ge=0, le=.6)
    reference_start: float = Field(default=0.0, ge=0, le=.8)

    #: post-generation upscale, off unless ``upscale.enabled`` is true
    upscale: UpscaleBody = Field(default_factory=UpscaleBody)

    save: bool = True


@router.post("/txt2img")
async def txt2img(request: Request, body: Txt2ImgBody) -> dict[str, Any]:
    """Enqueue a job. Progress and previews arrive on ``/ws``."""
    await _check_upscale_block(body.upscale)
    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it
    params = body.model_dump()
    if params.get("reference_image"):
        params["reference_image"] = await asyncio.to_thread(
            _decode_image_field, params["reference_image"], "reference_image"
        )
    # The word lists come from the server's own file, never the browser.
    params["wildcards"] = await asyncio.to_thread(wildcards_module.lists)
    try:
        job = queue.submit("txt2img", params)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"ok": True, "job_id": job.id, "job": job.as_dict()}


# ---------------------------------------------------------------------------
# img2img
# ---------------------------------------------------------------------------
class Img2ImgBody(Txt2ImgBody):
    """txt2img's body plus the picture to start from.

    The image arrives as base64 (with or without a ``data:`` prefix) inside
    the JSON body rather than as multipart: the rest of the job is JSON, and
    a mask makes it two files, which multipart would only complicate.
    """

    init_image: str = ""
    mask: str | None = None

    denoising_strength: float = Field(default=0.75, ge=0.0, le=1.0)
    resize_mode: int = Field(default=0, ge=0, le=2)

    mask_blur: int = Field(default=4, ge=0, le=64)
    inpainting_mask_invert: bool = False
    inpainting_fill: int = Field(default=1, ge=0, le=3)
    inpaint_full_res: bool = False
    inpaint_full_res_padding: int = Field(default=32, ge=0, le=256)


def _decode_image_field(raw: str, what: str) -> str:
    """Validate one base64 image and hand back the bare base64 text.

    Decoded here so a broken paste is a 400 from the API rather than a job
    that fails minutes later in the worker, and so the 50 MB ceiling
    ``/api/image_info`` enforces applies to this path too.
    """
    import base64
    import binascii
    import io

    text = (raw or "").strip()
    if text.startswith("data:"):
        _, _, text = text.partition(",")
    text = "".join(text.split())  # a pasted data URL may be wrapped
    if not text:
        raise HTTPException(status_code=400, detail=f"{what} is required")

    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"{what} is not valid base64"
        ) from exc
    if not data:
        raise HTTPException(status_code=400, detail=f"{what} is empty")
    if len(data) > image_info_module.MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"{what} is too large")

    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"{what} is not an image we can read"
        ) from exc
    return text


def _decode_image_bytes(raw: str, what: str) -> bytes:
    """The bytes behind a data URL, under the same ceiling an init image is.

    Everything that keeps a picture rather than queueing one wants the bytes,
    not the base64: the checks are the same, so they are made in one place.
    """
    import base64

    return base64.b64decode(_decode_image_field(raw, what), validate=True)


@router.post("/img2img")
async def img2img(request: Request, body: Img2ImgBody) -> dict[str, Any]:
    """Enqueue an img2img/inpainting job. Progress arrives on ``/ws``."""
    # The pictures are checked before the queue is, so a broken paste is a
    # 400 about the paste rather than a 503 about the worker.
    await _check_upscale_block(body.upscale)
    params = body.model_dump()
    if params.get("reference_image"):
        params["reference_image"] = await asyncio.to_thread(
            _decode_image_field, params["reference_image"], "reference_image"
        )
    params["init_image"] = await asyncio.to_thread(
        _decode_image_field, body.init_image, "init_image"
    )
    if body.mask is not None and str(body.mask).strip():
        params["mask"] = await asyncio.to_thread(
            _decode_image_field, body.mask, "mask"
        )
    else:
        params["mask"] = None
    params["wildcards"] = await asyncio.to_thread(wildcards_module.lists)

    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it

    try:
        job = queue.submit("img2img", params)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"ok": True, "job_id": job.id, "job": job.as_dict()}


# ---------------------------------------------------------------------------
# X/Y/Z plot
# ---------------------------------------------------------------------------
class AxisBody(BaseModel):
    """One axis: which thing it varies, and the values, as typed."""

    type: str = "none"
    values: str = ""


class XyzOptionsBody(BaseModel):
    draw_legend: bool = True
    keep_random_seeds: bool = False
    save_cells: bool = True
    include_subgrids: bool = False
    lora_axis_weight: float | None = Field(default=None, ge=-5, le=5, allow_inf_nan=False)
    # The Validation tab's keys; at these defaults a plot runs as it always
    # has. See lunar.engine.xyz.normalise_options.
    lora_folder: str | None = None
    lora_major: bool = False
    preload: str = "off"


class XyzBody(BaseModel):
    """A txt2img or img2img request, plus up to three axes to sweep."""

    mode: str = "txt2img"
    request: dict[str, Any] = Field(default_factory=dict)
    x: AxisBody = Field(default_factory=AxisBody)
    y: AxisBody = Field(default_factory=AxisBody)
    z: AxisBody = Field(default_factory=AxisBody)
    options: XyzOptionsBody = Field(default_factory=XyzOptionsBody)


def _axis_error(message: str, axis: str | None = None) -> HTTPException:
    return HTTPException(status_code=422, detail={"axis": axis, "error": message})


async def _xyz_context(request: Request) -> dict[str, Any]:
    """The name lists the enum axes are checked against.

    Best effort on purpose: without a worker there is no model list, and a
    plot whose axes are otherwise fine should fail on the missing worker
    (503) rather than on a checkpoint name we simply could not look up.
    """
    # The LoRA names are the one list the server can read for itself: they are
    # filenames, and the card grid already lists them without a worker.
    loras = await asyncio.to_thread(_lora_names)

    worker: WorkerClient | None = getattr(request.app.state, "worker", None)
    if worker is None:
        return {"loras": loras}
    try:
        listing = await asyncio.to_thread(worker.call, "list_models", 300.0)
    except Exception:  # pragma: no cover - a busy or wedged worker
        return {"loras": loras}
    if not isinstance(listing, dict):
        return {"loras": loras}
    return {
        "checkpoints": listing.get("checkpoints"),
        "vaes": listing.get("vae"),
        "upscalers": listing.get("upscalers"),
        "loras": listing.get("loras") or loras,
    }


def _lora_names() -> list[str]:
    """Every LoRA file, by the name a ``<lora:...>`` tag would use."""
    try:
        return [item["name"] for item in networks_module.listing("lora")]
    except Exception:  # pragma: no cover - an unreadable models folder
        return []


@router.post("/xyz")
async def xyz_plot(request: Request, body: XyzBody) -> dict[str, Any]:
    """Enqueue an X/Y/Z plot. One job, one grid, many images."""
    from ..engine import xyz as xyz_module

    if body.mode not in ("txt2img", "img2img"):
        raise _axis_error(f"mode must be txt2img or img2img, not {body.mode!r}")

    model = Img2ImgBody if body.mode == "img2img" else Txt2ImgBody
    try:
        inner = model(**body.request)
    except Exception as exc:
        raise _axis_error(f"the request is not valid: {exc}") from exc

    # An enabled upscale applies to every cell, so an unknown name is worth a
    # 422 here rather than a failure many cells into the plot.
    await _check_upscale_block(inner.upscale)

    params = inner.model_dump()
    if params.get("reference_image"):
        params["reference_image"] = await asyncio.to_thread(
            _decode_image_field, params["reference_image"], "reference_image"
        )
    if body.mode == "img2img":
        params["init_image"] = await asyncio.to_thread(
            _decode_image_field, inner.init_image, "init_image"
        )
        if inner.mask is not None and str(inner.mask).strip():
            params["mask"] = await asyncio.to_thread(
                _decode_image_field, inner.mask, "mask"
            )
        else:
            params["mask"] = None
    # Carried in the base request, so every cell the worker builds has them.
    params["wildcards"] = await asyncio.to_thread(wildcards_module.lists)

    ctx = await _xyz_context(request)
    axes = {slot: getattr(body, slot).model_dump() for slot in ("x", "y", "z")}
    options = _xyz_options(body.options)
    # The folder becomes a place full-path LoRAs may be loaded from, so only
    # this machine may name one, as with the folder scan.
    if options.get("lora_folder") and not _is_local(request):
        raise HTTPException(status_code=403, detail="a LoRA folder can only be set on localhost")
    try:
        # Full-path LoRAs are checked against their folders here too, so a
        # path outside them is a 422 now rather than a failed job later.
        plan = xyz_module.build_plan(
            body.mode,
            params,
            axes["x"],
            axes["y"],
            axes["z"],
            options,
            ctx=ctx,
        )
    except xyz_module.AxisError as exc:
        raise _axis_error(str(exc), getattr(exc, "axis", None)) from exc

    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it

    try:
        job = queue.submit(
            "xyz",
            {
                "mode": body.mode,
                "request": params,
                **axes,
                "options": options,
            },
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {
        "ok": True,
        "job_id": job.id,
        "job": job.as_dict(),
        "cells": len(plan.cells),
    }


#: the Validation tab's option keys and the values that mean "not asked for"
_VALIDATION_OPTION_DEFAULTS: dict[str, Any] = {
    "lora_folder": None,
    "lora_major": False,
    "preload": "off",
}


def _xyz_options(body: XyzOptionsBody) -> dict[str, Any]:
    """The options as the worker gets them: the Validation tab's keys only
    when they were set, so a normal plot's job is exactly what it was."""
    options = body.model_dump()
    for key, default in _VALIDATION_OPTION_DEFAULTS.items():
        if options.get(key) in (default, ""):
            options.pop(key, None)
    return options


# ---------------------------------------------------------------------------
# Validation tab: LoRAs from any folder
# ---------------------------------------------------------------------------
@router.get("/validation/loras")
async def validation_loras(request: Request, folder: str = "") -> dict[str, Any]:
    """Every LoRA file under *folder*, recursive, for the Validation tab.

    Local only, like saving My tags: it lists any folder on the machine the
    server runs on, which a browser elsewhere on the LAN does not get to do.
    """
    from . import validation as validation_module

    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")
    try:
        return await asyncio.to_thread(validation_module.scan_folder, folder)
    except validation_module.FolderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# extras (single image upscale)
# ---------------------------------------------------------------------------
class ExtrasBody(BaseModel):
    """One image and what to make of it. No prompt, no seed, no sampler."""

    image: str = ""

    #: 0 scale by a factor, 1 scale to an exact size
    resize_mode: int = Field(default=0, ge=0, le=1)
    upscaling_resize: float = Field(default=2.0, ge=1.0, le=8.0)
    #: ceiling on the longest side, "scale by" only. 0 = none.
    max_side: int = Field(default=0, ge=0, le=16384)
    upscaling_resize_w: int = Field(default=1024, ge=64, le=8192)
    upscaling_resize_h: int = Field(default=1024, ge=64, le=8192)
    upscaling_crop: bool = True

    upscaler_1: str = "Lanczos"
    upscaler_2: str = "None"
    extras_upscaler_2_visibility: float = Field(default=0.0, ge=0.0, le=1.0)

    save: bool = True


def _extras_upscaler_names() -> set[str]:
    """Every name Extras will accept: the hires list minus the latent modes.

    Resizing a latent needs a VAE and a sampler; Extras has neither, so those
    entries are not a slow path here, they are a category error.
    """
    from ..engine import upscalers as upscalers_module

    return {
        item["id"]
        for item in upscalers_module.upscaler_list()
        if item.get("kind") != "latent"
    }


def _check_upscaler(name: str, what: str, known: set[str]) -> str:
    text = (name or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail=f"{what} is required")
    if text not in known:
        raise HTTPException(
            status_code=422, detail=f"{what}: no upscaler called {text!r}"
        )
    return text


@router.post("/extras")
async def extras(request: Request, body: ExtrasBody) -> dict[str, Any]:
    """Enqueue a single-image upscale. Progress arrives on ``/ws``."""
    # The picture and the names are checked before the queue is, so a broken
    # paste is a 400 about the paste rather than a 503 about the worker.
    params = body.model_dump()
    params["image"] = await asyncio.to_thread(_decode_image_field, body.image, "image")

    known = await asyncio.to_thread(_extras_upscaler_names)
    params["upscaler_1"] = _check_upscaler(body.upscaler_1, "upscaler_1", known)
    params["upscaler_2"] = _check_upscaler(body.upscaler_2, "upscaler_2", known)

    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it

    try:
        job = queue.submit("extras", params)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"ok": True, "job_id": job.id, "job": job.as_dict()}


# ---------------------------------------------------------------------------
# tagger
#
# The only part of Lunar that reads and writes a folder the user names, rather
# than one inside the project root -- captioning a dataset that lives
# elsewhere is the whole point. Every path goes through lunar.tagger.files
# first, and a bad one is a 400 here rather than a job that dies later.
#
# There is no cancel route of its own: POST /api/interrupt stops the running
# batch at its next image boundary, and POST /api/stop_unload does that and
# empties the queue behind it.
# ---------------------------------------------------------------------------
#: a first preview may have to fetch a model, which is measured in gigabytes
TAG_PREVIEW_TIMEOUT = 60 * 60.0


def _tagger_path_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


class TaggerPresetBody(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)
    drafts: dict[str, Any] = Field(default_factory=dict)


class TaggerPresetDefaultBody(BaseModel):
    name: str | None = None


def _tagger_preset_state(settings) -> dict[str, Any]:
    presets = tagger_presets_module.user_presets(settings.get("ui.tagger_presets"))
    return {
        "presets": presets,
        "default": tagger_presets_module.default_name(
            settings.get("ui.tagger_preset_default"), presets
        ),
    }


@router.get("/tagger/presets")
async def read_tagger_presets() -> dict[str, Any]:
    """Every saved Tagger preset, and which one the tab starts from."""
    return _tagger_preset_state(get_settings())


@router.put("/tagger/presets-default")
async def write_tagger_preset_default(body: TaggerPresetDefaultBody) -> dict[str, Any]:
    """Point the tab at one of its presets, or at nothing.

    Its own path rather than ``/tagger/presets/default``, so a preset named
    "default" cannot shadow it.
    """
    settings = get_settings()
    presets = tagger_presets_module.user_presets(settings.get("ui.tagger_presets"))

    wanted = body.name.strip() if isinstance(body.name, str) else None
    if wanted and wanted not in presets:
        raise HTTPException(status_code=404, detail=f"no preset named {wanted}")

    settings.update({"ui.tagger_preset_default": wanted or None})
    return {"ok": True, "presets": presets, "default": wanted or None}


@router.put("/tagger/presets/{name}")
async def write_tagger_preset(name: str, body: TaggerPresetBody) -> dict[str, Any]:
    """Save (or overwrite) one preset."""
    settings = get_settings()
    try:
        clean = tagger_presets_module.clean_name(name)
        snapshot = tagger_presets_module.clean_snapshot(body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    presets = tagger_presets_module.user_presets(settings.get("ui.tagger_presets"))
    if clean not in presets and len(presets) >= tagger_presets_module.MAX_PRESETS:
        raise HTTPException(
            status_code=422,
            detail=f"there is room for {tagger_presets_module.MAX_PRESETS} presets",
        )
    presets[clean] = snapshot
    # Written whole rather than as a dotted key: a preset name may contain a
    # dot, and Settings.update would read that as a branch.
    settings.update({"ui.tagger_presets": presets})
    return {"ok": True, **_tagger_preset_state(settings)}


@router.delete("/tagger/presets/{name}")
async def delete_tagger_preset(name: str) -> dict[str, Any]:
    """Delete one preset. A tab pointing at it stops pointing anywhere."""
    settings = get_settings()
    presets = tagger_presets_module.user_presets(settings.get("ui.tagger_presets"))
    clean = name.strip()
    if clean not in presets:
        raise HTTPException(status_code=404, detail=f"no preset named {clean}")
    del presets[clean]

    written: dict[str, Any] = {"ui.tagger_presets": presets}
    stored = tagger_presets_module.default_name(settings.get("ui.tagger_preset_default"))
    if stored == clean:
        written["ui.tagger_preset_default"] = None
    settings.update(written)
    return {"ok": True, **_tagger_preset_state(settings)}


@router.get("/tagger/options")
async def tagger_options() -> dict[str, Any]:
    """Everything the Tagger tab needs before the user touches anything."""
    from ..tagger import joycaption as joycaption_module
    from ..tagger import schemas as tagger_schemas
    from ..tagger import store as tagger_store
    from ..tagger.jtp3 import available as furry_available

    usable, reason = await asyncio.to_thread(furry_available)
    models = await asyncio.to_thread(tagger_store.status)
    models["furry"] = {**models["furry"], "usable": usable, "unusable_reason": reason}
    for name in ("anime", "taggerine", "caption"):
        models[name] = {**models[name], "usable": True, "unusable_reason": ""}

    return {
        "modes": list(tagger_schemas.MODES),
        "mode_backends": {
            mode: list(names)
            for mode, names in tagger_schemas.MODE_BACKENDS.items()
        },
        "existing_txt": ["skip", "overwrite", "merge"],
        "sort_modes": ["none", "alpha", "confidence"],
        "combine_orders": ["tags_first", "caption_first"],
        "image_extensions": sorted(_tagger_extensions()),
        "defaults": tagger_schemas.defaults_payload(),
        "models": models,
        "caption": joycaption_module.options_payload(),
        "furry": {
            "calibrations": list(tagger_schemas.FURRY_CALIBRATIONS),
            "implications": list(tagger_schemas.FURRY_IMPLICATIONS),
            "categories": list(tagger_schemas.FURRY_CATEGORIES),
        },
    }


def _tagger_extensions() -> set[str]:
    from ..tagger.files import IMAGE_EXTENSIONS

    return set(IMAGE_EXTENSIONS)


@router.post("/tagger/scan")
async def tagger_scan(body: TaggerScanBody) -> dict[str, Any]:
    """Find the numbered folders and count their images. No worker, no torch."""
    from ..tagger import runner as tagger_runner
    from ..tagger.files import TaggerPathError

    try:
        result = await asyncio.to_thread(
            tagger_runner.scan, body.input_dir
        )
    except TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


#: thumbnails of dataset images. Under tmp, so the exit cleanup takes them.
TAGGER_THUMBS_DIR = paths.TMP_DIR / "tagger-thumbs"


@router.post("/tagger/dataset")
async def tagger_dataset(body: TaggerListBody) -> dict[str, Any]:
    """Every image in a folder beside the text of its tag file."""
    try:
        result = await asyncio.to_thread(
            tagger_dataset_module.listing, body.input_dir
        )
    except tagger_dataset_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


@router.get("/tagger/dataset/thumb")
async def tagger_dataset_thumb(dir: str, rel: str) -> FileResponse:
    try:
        thumb = await asyncio.to_thread(
            tagger_dataset_module.thumbnail, dir, rel, TAGGER_THUMBS_DIR
        )
    except tagger_dataset_module.TaggerPathError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if thumb is None:
        raise HTTPException(status_code=404, detail="no thumbnail for that image")
    return FileResponse(
        thumb,
        media_type="image/webp",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.get("/tagger/dataset/file")
async def tagger_dataset_file(dir: str, rel: str) -> FileResponse:
    try:
        path = await asyncio.to_thread(tagger_dataset_module.image_file, dir, rel)
    except tagger_dataset_module.TaggerPathError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


@router.put("/tagger/dataset/text")
async def tagger_dataset_text(body: TaggerTextBody) -> dict[str, Any]:
    """Save one tag file the user edited by hand."""
    try:
        result = await asyncio.to_thread(
            tagger_dataset_module.save_text,
            body.input_dir,
            body.rel,
            body.text,
        )
    except tagger_dataset_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


@router.post("/tagger/dataset/edit")
async def tagger_dataset_edit(body: TaggerEditBody) -> dict[str, Any]:
    """One edit across many tag files. A dry run reports and writes nothing."""
    try:
        result = await asyncio.to_thread(
            tagger_dataset_module.bulk_edit,
            body.input_dir,
            body.edit,
            body.rels,
            body.dry_run,
        )
    except tagger_dataset_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


@router.post("/tagger/dataset/remove-tag")
async def tagger_dataset_remove_tag(body: TaggerRemoveTagBody) -> dict[str, Any]:
    """Take one tag out of every tag file in the folder. The last one can be undone."""
    try:
        result = await asyncio.to_thread(
            tagger_dataset_module.remove_tag,
            body.input_dir,
            body.tag,
        )
    except tagger_dataset_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


@router.post("/tagger/dataset/remove-tag/undo")
async def tagger_dataset_undo_remove(body: TaggerUndoBody) -> dict[str, Any]:
    try:
        result = await asyncio.to_thread(tagger_dataset_module.undo_remove, body.token)
    except tagger_dataset_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


# ---------------------------------------------------------------------------
# tagger: dataset resize
#
# The same folder rules as the rest of the Tagger. A run overwrites the images
# in place; the plan route is what says so before one is started.
# ---------------------------------------------------------------------------
def _resize_upscalers() -> list[str]:
    """Lanczos, then every model file in ``models/upscale``."""
    from ..engine import upscalers as upscalers_module
    from ..tagger import resize as resize_module

    names = [
        item["id"]
        for item in upscalers_module.upscaler_list()
        if item.get("kind") == "model"
    ]
    return [resize_module.LANCZOS, *names]


def _resize_preset_state(settings) -> dict[str, Any]:
    presets = resize_presets_module.user_presets(settings.get("ui.resize_presets"))
    return {
        "presets": presets,
        "default": resize_presets_module.default_name(
            settings.get("ui.resize_preset_default"), presets
        ),
    }


@router.get("/tagger/resize/options")
async def resize_options() -> dict[str, Any]:
    """Everything the Resize form needs. No worker involved."""
    from ..tagger import resize as resize_module

    return {
        "defaults": resize_module.ResizeSettings().model_dump(),
        "upscalers": await asyncio.to_thread(_resize_upscalers),
        "formats": list(resize_module.FORMATS),
        **_resize_preset_state(get_settings()),
    }


@router.put("/tagger/resize/presets-default")
async def write_resize_preset_default(body: TaggerPresetDefaultBody) -> dict[str, Any]:
    settings = get_settings()
    presets = resize_presets_module.user_presets(settings.get("ui.resize_presets"))
    wanted = (body.name or "").strip()
    if wanted and wanted not in presets:
        raise HTTPException(status_code=404, detail=f"no preset named {wanted!r}")
    settings.update({"ui.resize_preset_default": wanted or None})
    return {"ok": True, **_resize_preset_state(settings)}


@router.put("/tagger/resize/presets/{name}")
async def write_resize_preset(
    name: str, body: dict[str, Any] = Body(default_factory=dict)
) -> dict[str, Any]:
    try:
        clean = resize_presets_module.clean_name(name)
        snapshot = resize_presets_module.clean_snapshot(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    settings = get_settings()
    presets = resize_presets_module.user_presets(settings.get("ui.resize_presets"))
    if clean not in presets and len(presets) >= resize_presets_module.MAX_PRESETS:
        raise HTTPException(
            status_code=422,
            detail=f"there is room for {resize_presets_module.MAX_PRESETS} presets",
        )
    presets[clean] = snapshot
    settings.update({"ui.resize_presets": presets})
    return {"ok": True, **_resize_preset_state(settings)}


@router.delete("/tagger/resize/presets/{name}")
async def delete_resize_preset(name: str) -> dict[str, Any]:
    settings = get_settings()
    presets = resize_presets_module.user_presets(settings.get("ui.resize_presets"))
    clean = name.strip()
    if clean not in presets:
        raise HTTPException(status_code=404, detail=f"no preset named {clean!r}")
    del presets[clean]
    written: dict[str, Any] = {"ui.resize_presets": presets}
    if resize_presets_module.default_name(settings.get("ui.resize_preset_default")) == clean:
        written["ui.resize_preset_default"] = None
    settings.update(written)
    return {"ok": True, **_resize_preset_state(settings)}


@router.post("/tagger/resize/plan")
async def resize_plan(body: ResizePlanBody) -> dict[str, Any]:
    """What a run would do, read from the image headers. Writes nothing."""
    from ..tagger import resize as resize_module

    try:
        result = await asyncio.to_thread(resize_module.plan, body.config)
    except resize_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    return {"ok": True, **result}


@router.post("/tagger/resize/start")
async def resize_start(request: Request, body: ResizePlanBody) -> dict[str, Any]:
    """Enqueue a folder. Progress arrives on ``/ws``, like any other job."""
    from ..tagger import files as tagger_files
    from ..tagger import resize as resize_module

    try:
        root = await asyncio.to_thread(tagger_files.input_dir, body.config.input_dir)
        await asyncio.to_thread(tagger_files.dataset_images, root)
    except resize_module.TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc
    known = await asyncio.to_thread(_resize_upscalers)
    if body.config.upscaler not in known:
        raise HTTPException(
            status_code=422, detail=f"no upscaler called {body.config.upscaler!r}"
        )

    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it

    try:
        job = queue.submit("resize_batch", {"config": body.config.model_dump()})
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"ok": True, "job_id": job.id, "job": job.as_dict()}


@router.post("/tagger/preview")
async def tagger_preview(request: Request, body: TaggerPreviewBody) -> dict[str, Any]:
    """Tag one pasted image and return the text it would have written."""
    image = await asyncio.to_thread(_decode_image_field, body.image, "image")
    guard = request.app.state.vram_guard
    if guard is not None:
        try:
            await asyncio.to_thread(
                guard.before_job, "tag_preview", {"config": body.config.model_dump()}
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    result = await _call(
        request,
        "tag_preview",
        timeout=TAG_PREVIEW_TIMEOUT,
        image=image,
        config=body.config.model_dump(),
    )
    return {"ok": True, **(result if isinstance(result, dict) else {})}


@router.post("/tagger/start")
async def tagger_start(request: Request, body: TaggerStartBody) -> dict[str, Any]:
    """Enqueue a folder. Progress arrives on ``/ws``, like any other job."""
    from ..tagger import files as tagger_files
    from ..tagger.files import TaggerPathError

    # Checked before the queue is, so a mistyped folder is a 400 about the
    # folder rather than a job that fails once a model has been loaded.
    try:
        root = await asyncio.to_thread(tagger_files.input_dir, body.config.input_dir)
        await asyncio.to_thread(tagger_files.dataset_images, root)
    except TaggerPathError as exc:
        raise _tagger_path_error(exc) from exc

    queue = _jobs(request)
    _worker(request)  # 503 early if there is nothing to run it

    try:
        job = queue.submit("tag_batch", {"config": body.config.model_dump()})
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"ok": True, "job_id": job.id, "job": job.as_dict()}


@router.get("/jobs")
async def list_jobs(request: Request) -> dict[str, Any]:
    return _jobs(request).snapshot()


@router.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    queue = _jobs(request)
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return job.as_dict(queue.snapshot()["pending"])


# ---------------------------------------------------------------------------
# extra networks
# ---------------------------------------------------------------------------
def _network_kind(kind: str) -> str:
    if kind not in networks_module.KINDS:
        raise HTTPException(status_code=404, detail=f"no such network kind: {kind}")
    return kind


@router.get("/networks/lora/{rel_path:path}/metadata")
async def lora_metadata(rel_path: str) -> dict[str, Any]:
    """The safetensors ``__metadata__`` header only; no tensor is read."""
    try:
        path = networks_module.resolve_inside("lora", rel_path)
    except networks_module.NetworkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no lora named {rel_path!r}")
    try:
        metadata = networks_module.safetensors_metadata(path)
    except networks_module.NetworkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:  # pragma: no cover - unreadable file
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"name": rel_path, "metadata": metadata}


@router.get("/networks/{kind}/preview/{rel_path:path}")
async def network_preview(kind: str, rel_path: str) -> FileResponse:
    _network_kind(kind)
    try:
        path = networks_module.resolve_inside(kind, rel_path)
    except networks_module.NetworkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if path.suffix.lower() not in networks_module.PREVIEW_SUFFIXES:
        raise HTTPException(status_code=400, detail="not an image")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no such preview")
    return FileResponse(
        path,
        media_type=networks_module.PREVIEW_MEDIA_TYPES[path.suffix.lower()],
        headers={"Cache-Control": "max-age=3600"},
    )


#: how long one reading of the index's LoRA pictures is reused, in seconds
LORA_PREVIEW_TTL = 30.0
_lora_previews: dict[str, Any] = {"at": 0.0, "map": {}}


def _borrowed_lora_previews(request: Request) -> dict[str, int]:
    """LoRA stem -> the indexed picture that stands in for its preview."""
    service = getattr(request.app.state, "browser", None)
    if service is None:
        return {}
    now = time.monotonic()
    if now - _lora_previews["at"] > LORA_PREVIEW_TTL or not _lora_previews["at"]:
        from ..browser import lorapreview

        try:
            _lora_previews["map"] = lorapreview.latest_single(service.store.lora_rows())
        except Exception as exc:  # the index is a convenience here, never a blocker
            log.debug("networks: no borrowed previews: %s", exc)
            _lora_previews["map"] = {}
        _lora_previews["at"] = now
    return _lora_previews["map"]


@router.get("/networks/{kind}")
async def list_networks(request: Request, kind: str) -> dict[str, Any]:
    _network_kind(kind)
    items = networks_module.listing(kind)
    if kind == "lora" and any(item.get("preview") is None for item in items):
        from ..browser import lorapreview

        # A LoRA with no preview of its own borrows the newest indexed picture
        # that was made with it and nothing else.
        borrowed = await asyncio.to_thread(_borrowed_lora_previews, request)
        if borrowed:
            filled = []
            for item in items:
                image_id = borrowed.get(lorapreview.key(item["stem"]))
                if item.get("preview") is None and image_id is not None:
                    item = {**item, "preview": f"/api/browser/thumb/{image_id}"}
                filled.append(item)
            items = filled
    return {"items": items}


# ---------------------------------------------------------------------------
# token counter
# ---------------------------------------------------------------------------
class TokenBody(BaseModel):
    text: str = ""
    steps: int = Field(default=20, ge=1, le=1000)
    #: tokens per chunk, for the chunk offsets; 0 asks for no chunking
    chunk: int = Field(default=tokens_module.CHUNK_TOKENS, ge=0, le=1000)


@router.post("/tokens")
async def count_tokens(body: TokenBody) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            tokens_module.count, body.text, body.steps, body.chunk
        )
    except RuntimeError as exc:  # no tokenizer on disk
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# open the outputs folder in the host's file manager
# ---------------------------------------------------------------------------
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_local(request: Request) -> bool:
    client = request.client
    return client is not None and client.host in LOCAL_HOSTS


# ---------------------------------------------------------------------------
# tag autocomplete
#
# The tables are read off disk in the server process and kept; the first search
# after a restart pays for the parse, which is why every route here goes
# through a thread rather than holding the loop.
# ---------------------------------------------------------------------------
class TagUsedBody(BaseModel):
    name: str = ""


class TagUserBody(BaseModel):
    text: str = ""


class TagAddBody(BaseModel):
    tag: str = ""
    replacement: str | None = None


#: how many tags one bulk add or removal may carry. A selection is a handful;
#: this is only here so a stray body cannot make the server write forever.
TAG_ADD_MANY_LIMIT = 500


@router.get("/tags/search")
async def search_tags(q: str = "", limit: int | None = None) -> dict[str, Any]:
    items = await asyncio.to_thread(tags_module.search, q, limit)
    return {"items": items}


@router.get("/tags/check")
async def check_tags(text: str = "") -> dict[str, Any]:
    return {"conflicts": await asyncio.to_thread(tags_module.check, text)}


@router.get("/tags/lookup")
async def lookup_tags(q: str = "", limit: int = 50) -> dict[str, Any]:
    return {"items": await asyncio.to_thread(tags_module.lookup, q, limit)}


@router.post("/tags/used")
async def tag_used(body: TagUsedBody) -> dict[str, Any]:
    used = await asyncio.to_thread(tags_module.record_use, body.name)
    return {"ok": True, "used": used}


@router.get("/tags/files")
async def tag_files() -> dict[str, Any]:
    return {"files": await asyncio.to_thread(tags_module.files)}


async def _tag_file_run(request: Request, fn: Any, *args: Any) -> dict[str, Any]:
    if not _is_local(request):
        raise HTTPException(403, "Tag file editing is only allowed from this computer")
    try:
        return await asyncio.to_thread(fn, *args)
    except tags_module.FileChanged as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, OSError, OverflowError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/tags/file/rows")
async def tag_file_rows(request: Request, file: str = "", q: str = "", offset: str = "0", limit: str = "100") -> dict[str, Any]:
    return await _tag_file_run(request, tags_module.file_rows, file, q, offset, limit)


@router.get("/tags/file/check")
async def tag_file_check(request: Request, file: str = "", text: str = "", skip_id: str = "") -> dict[str, Any]:
    return await _tag_file_run(request, tags_module.file_check, file, text, skip_id)


@router.post("/tags/file/save")
async def tag_file_save(request: Request) -> dict[str, Any]:
    if not _is_local(request):
        raise HTTPException(403, "Tag file editing is only allowed from this computer")
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Expected a JSON body") from exc
    return await _tag_file_run(request, tags_module.file_save, body)


@router.get("/tags/user")
async def read_my_tags() -> dict[str, Any]:
    return {"text": await asyncio.to_thread(tags_module.read_user_text)}


@router.put("/tags/user")
async def write_my_tags(request: Request, body: TagUserBody) -> dict[str, Any]:
    """Save ``config/my-tags.txt``.

    Local only, like clearing the cache: writing a file on the machine the
    server runs on is not something a browser elsewhere on the LAN gets to do.
    """
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")
    errors = await asyncio.to_thread(tags_module.write_user_text, body.text)
    return {"ok": True, "errors": errors}


@router.post("/tags/user/add")
async def add_my_tag(body: TagAddBody) -> dict[str, Any]:
    try:
        line = await asyncio.to_thread(
            tags_module.append_user_line, body.tag, body.replacement
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "line": line}


@router.post("/tags/user/add-many")
async def add_my_tags(body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """Add several tags to ``config/my-tags.txt`` in one write."""
    raw = body.get("tags")
    if not isinstance(raw, list) or not all(isinstance(tag, str) for tag in raw):
        raise HTTPException(status_code=400, detail="tags must be a list of strings")
    if len(raw) > TAG_ADD_MANY_LIMIT:
        raise HTTPException(
            status_code=400, detail=f"at most {TAG_ADD_MANY_LIMIT} tags at a time"
        )
    added = await asyncio.to_thread(tags_module.append_user_lines, raw)
    return {"added": added}


@router.post("/tags/user/remove-many")
async def remove_my_tags(body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """Take tags out of ``config/my-tags.txt`` in one write."""
    raw = body.get("tags")
    if not isinstance(raw, list) or not all(isinstance(tag, str) for tag in raw):
        raise HTTPException(status_code=400, detail="tags must be a list of strings")
    if len(raw) > TAG_ADD_MANY_LIMIT:
        raise HTTPException(
            status_code=400, detail=f"at most {TAG_ADD_MANY_LIMIT} tags at a time"
        )

    return {"removed": await asyncio.to_thread(tags_module.remove_user_tags, raw)}


# ---------------------------------------------------------------------------
# saved prompts
#
# Named pieces of prompt text for pasting back in, in config/saved-prompts.json.
# See lunar/server/prompts.py.
# ---------------------------------------------------------------------------
class SavedPromptBody(BaseModel):
    text: str = ""


@router.get("/prompts")
async def read_saved_prompts() -> dict[str, Any]:
    return await asyncio.to_thread(prompts_module.state)


@router.put("/prompts/{name}")
async def write_saved_prompt(name: str, body: SavedPromptBody) -> dict[str, Any]:
    """Save one prompt, or overwrite the one already under that name."""
    try:
        items = await asyncio.to_thread(prompts_module.save, name, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"ok": True, "prompts": items}


@router.delete("/prompts/{name}")
async def delete_saved_prompt(name: str) -> dict[str, Any]:
    try:
        items = await asyncio.to_thread(prompts_module.delete, name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"no saved prompt named {name}") from exc
    return {"ok": True, "prompts": items}


# ---------------------------------------------------------------------------
# Wildcards
#
# Named word lists for __Name__ in a prompt, in config/wildcards.json.
# See lunar/server/wildcards.py.
# ---------------------------------------------------------------------------
class WildcardsBody(BaseModel):
    wildcards: list[Any] = []


@router.get("/wildcards")
async def read_wildcards() -> dict[str, Any]:
    return await asyncio.to_thread(wildcards_module.state)


@router.put("/wildcards")
async def write_wildcards(body: WildcardsBody) -> dict[str, Any]:
    """Replace the whole list. Nothing is written when any entry is bad."""
    try:
        items = await asyncio.to_thread(wildcards_module.replace, body.wildcards)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"ok": True, "wildcards": items}


# ---------------------------------------------------------------------------
# LoRA sets
#
# Named groups of LoRAs and weights, in config/lora-sets.json.
# See lunar/server/lorasets.py.
# ---------------------------------------------------------------------------
class LoraSetBody(BaseModel):
    loras: list[Any] = []


@router.get("/lora-sets")
async def read_lora_sets() -> dict[str, Any]:
    return await asyncio.to_thread(lorasets_module.state)


@router.put("/lora-sets/{name}")
async def write_lora_set(name: str, body: LoraSetBody) -> dict[str, Any]:
    """Save one set, or overwrite the one already under that name."""
    try:
        items = await asyncio.to_thread(lorasets_module.save, name, body.loras)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"ok": True, "sets": items}


@router.delete("/lora-sets/{name}")
async def delete_lora_set(name: str) -> dict[str, Any]:
    try:
        items = await asyncio.to_thread(lorasets_module.delete, name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"no LoRA set named {name}") from exc
    return {"ok": True, "sets": items}


# ---------------------------------------------------------------------------
# LoRA default weights
#
# One weight per LoRA, in config/lora-defaults.json. The model folder's
# sidecar files are never written. See lunar/server/lora_defaults.py.
# ---------------------------------------------------------------------------
class LoraDefaultBody(BaseModel):
    name: str = ""
    #: null removes the default
    weight: float | None = None


@router.get("/lora-defaults")
async def read_lora_defaults() -> dict[str, Any]:
    return await asyncio.to_thread(lora_defaults_module.state)


@router.put("/lora-defaults")
async def write_lora_default(body: LoraDefaultBody) -> dict[str, Any]:
    """Store one LoRA's default weight, or remove it when the weight is null."""
    try:
        items = await asyncio.to_thread(lora_defaults_module.set_default, body.name, body.weight)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"ok": True, "defaults": items}


def _outputs_root() -> Path:
    return get_settings().get_path("paths.outputs", "outputs").resolve()


def _outputs_saved_root() -> Path:
    return get_settings().get_path("paths.outputs_saved", "outputs-saved").resolve()


def _default_outputs_folder() -> Path:
    """Today's day folder, or the outputs root if nothing was written yet."""
    root = _outputs_root()
    today = root / date.today().strftime("%y%m%d")
    return today if today.is_dir() else root


def explorer_select_command(select: Path) -> str:
    """The Explorer command line that opens a folder with *select* picked out.

    Explorer wants one ``/select,"C:\\some path\\file.png"`` argument, quotes
    and all. Handed a list, Popen quotes the whole ``/select,...`` token when
    the path has a space in it, and Explorer then drops the selection and just
    opens the user's documents folder. So the command goes over as a string --
    without a shell, which would want its own quoting on top.
    """
    return f'explorer /select,"{os.path.normpath(str(select))}"'


def _reveal(path: Path, select: Path | None = None) -> None:
    """Show *path* in the host's file manager. Never blocks the loop for long."""
    if sys.platform == "win32":
        # A file that went away since the UI listed it: the folder is still
        # the honest answer.
        if select is not None and select.exists():
            subprocess.Popen(explorer_select_command(select))  # noqa: S603
            return
        os.startfile(str(path))  # noqa: S606 - a directory inside outputs
    elif sys.platform == "darwin":
        if select is not None:
            subprocess.Popen(["open", "-R", str(select)])
            return
        subprocess.Popen(["open", str(path)])
    else:
        # No portable "select" on Linux; opening the folder is the honest move.
        subprocess.Popen(["xdg-open", str(path)])


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_outputs_path(raw: str, root: Path) -> Path:
    """Interpret a caller-supplied path, which may be written three ways.

    The UI has a gallery-style path that starts with ``outputs/`` (``outputs/
    260922/t2i-...png``, which is also what a gallery URL carries), a path
    relative to the outputs folder itself, or an absolute one. All three
    are accepted; what is *not* accepted is anything that lands outside the
    outputs folder. The ``outputs/`` prefix names the static mount, not a
    folder under the project root, so it resolves against *root* -- which is
    how an outputs folder on another drive keeps working.
    """
    candidate = Path(raw)
    if candidate.is_absolute():
        target = candidate.resolve()
        if not _inside(target, root):
            raise HTTPException(
                status_code=400, detail="path is outside the outputs folder"
            )
        return target

    options = [(paths.ROOT / raw).resolve(), (root / raw).resolve()]
    stripped = raw.replace("\\", "/")
    if stripped.startswith("outputs/"):
        options.insert(0, (root / stripped[len("outputs/") :]).resolve())
    inside = [option for option in options if _inside(option, root)]
    if not inside:
        raise HTTPException(
            status_code=400, detail="path is outside the outputs folder"
        )
    for option in inside:
        if option.exists():
            return option
    return inside[0]


@router.post("/open_folder")
async def open_folder(
    request: Request, body: dict[str, Any] = Body(default={})
) -> dict[str, Any]:
    """Open an outputs folder on the machine the server runs on.

    Only for a browser on that same machine: opening a window on someone
    else's desktop is not a feature, it is a prank.
    """
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")

    body = body or {}
    # The saved folder is asked for by name, not by path: it is outside the
    # outputs folder, so _resolve_outputs_path would rightly refuse it. It is
    # created on demand, because the button is there before the first save.
    if str(body.get("target") or "").strip() == "saved":
        saved = _outputs_saved_root()
        saved.mkdir(parents=True, exist_ok=True)
        target = saved
    else:
        root = _outputs_root()
        raw = str(body.get("path") or "").strip()
        if raw:
            target = _resolve_outputs_path(raw, root)
        else:
            target = _default_outputs_folder()

    select: Path | None = None
    if target.is_file():
        select = target
        target = target.parent
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="no such folder")

    try:
        await asyncio.to_thread(_reveal, target, select)
    except OSError as exc:  # pragma: no cover - no file manager
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"ok": True, "path": str(target), "selected": str(select) if select else None}


# ---------------------------------------------------------------------------
# keep an image: copy it out of outputs, which gets emptied, into outputs-saved
# ---------------------------------------------------------------------------
class SaveImagesBody(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=500)


def _copy_saved(sources: list[Path], root: Path, saved_root: Path) -> tuple[int, int]:
    """Copy each source under *saved_root*, mirroring its place under *root*."""
    written = already = 0
    for source in sources:
        destination = saved_root / source.relative_to(root)
        if destination.exists():
            already += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        written += 1
    return written, already


@router.post("/save-image")
async def save_image(body: SaveImagesBody) -> dict[str, Any]:
    """Copy finished images into the saved folder, day folder and all.

    Every path is checked before anything is written: a batch that names one
    file outside the outputs folder is refused whole, rather than half done.
    """
    root = _outputs_root()
    sources = [_resolve_outputs_path(raw, root) for raw in body.paths]
    for source in sources:
        if not source.is_file():
            raise HTTPException(status_code=404, detail=f"no such image: {source.name}")

    saved_root = _outputs_saved_root()
    try:
        written, already = await asyncio.to_thread(
            _copy_saved, sources, root, saved_root
        )
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        folder = saved_root.relative_to(paths.ROOT).as_posix()
    except ValueError:
        folder = str(saved_root)
    return {"saved": written, "already": already, "folder": folder}


# ---------------------------------------------------------------------------
# save a picture that was never generated: the Sketch tab's sheet
# ---------------------------------------------------------------------------
class SaveUploadBody(BaseModel):
    image: str = ""
    infotext: str = ""
    #: the filename prefix, i.e. which tab drew it
    kind: str = "sketch"
    jpeg: bool = False


def _write_upload(
    data: bytes, infotext: str, kind: str, jpeg: bool = False
) -> tuple[dict[str, Any], Path, Path, Path]:
    """Write one picture into outputs and copy it to the saved folder.

    The write goes through :func:`lunar.engine.output.save_image`, so a drawn
    picture is named, foldered and ``always_jpg``-ed exactly like a generated
    one: there is one naming rule in this product and this is not the place to
    grow a second. Seed 0, because there was no sampling and the last group of
    the name has nothing else to say.

    The outputs root comes from ``output`` rather than from this module, so
    the copy is read from the folder that was actually just written to.
    """
    import io

    from PIL import Image

    from ..engine import output as output_module

    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        picture = opened.copy()
    written = output_module.save_image(picture, infotext, 0, kind=kind, jpeg=jpeg)

    root = output_module.outputs_root().resolve()
    source = Path(written["path"]).resolve()
    saved_root = _outputs_saved_root()
    _copy_saved([source], root, saved_root)
    return written, source, root, saved_root


@router.post("/save-upload")
async def save_upload(body: SaveUploadBody) -> dict[str, Any]:
    """Keep a picture the user made rather than generated.

    Sketch sheets and validation snapshots have no job behind them,
    so there is no outputs file for ``/api/save-image`` to copy. This writes
    one and then keeps it, in that order, which is what Save means on every
    other tab.
    """
    data = await asyncio.to_thread(_decode_image_bytes, body.image, "image")
    kind = (body.kind or "sketch").strip() or "sketch"
    try:
        written, _source, _root, saved_root = await asyncio.to_thread(
            _write_upload, data, body.infotext or "", kind, body.jpeg
        )
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        folder = saved_root.relative_to(paths.ROOT).as_posix()
    except ValueError:
        folder = str(saved_root)
    # The same shape /api/save-image answers with, so one caller can report
    # either, plus the path the picture now has under outputs.
    return {
        "saved": 1,
        "already": 0,
        "folder": folder,
        "relative": written["relative"],
        "name": written["name"],
        "url": written["url"],
    }


# ---------------------------------------------------------------------------
# the last image written: its parameters, for the form
# ---------------------------------------------------------------------------
_OUTPUT_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _newest_output(root: Path) -> Path | None:
    """The most recently written image under the outputs folder, or None.

    Day folders are named YYMMDD, so their names sort the way the days do: the
    newest one with a picture in it answers, without walking a year of them.
    Folders named anything else are looked at after those, then loose files.
    """
    if not root.is_dir():
        return None
    folders = [entry for entry in root.iterdir() if entry.is_dir()]
    days = sorted(
        (folder for folder in folders if folder.name.isdigit()),
        key=lambda folder: folder.name,
        reverse=True,
    )
    others = [folder for folder in folders if not folder.name.isdigit()]
    for folder in [*days, *others, root]:
        # an old layout kept a folder per tab under the day, so look below it
        pool = folder.iterdir() if folder == root else folder.rglob("*")
        images = [
            entry
            for entry in pool
            if entry.suffix.lower() in _OUTPUT_SUFFIXES and entry.is_file()
        ]
        if images:
            return max(images, key=lambda entry: entry.stat().st_mtime)
    return None


def _read_last_output(root: Path) -> dict[str, Any] | None:
    newest = _newest_output(root)
    if newest is None:
        return None
    return {**image_info_module.read(newest.read_bytes()), "name": newest.name}


@router.get("/last-output")
async def last_output() -> dict[str, Any]:
    """What the newest image in the outputs folder says about itself.

    Read off the disk rather than out of the session, so it still answers
    after a restart, which is when it is wanted most. Nothing is written.
    """
    try:
        found = await asyncio.to_thread(_read_last_output, _outputs_root())
    except image_info_module.ImageInfoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    # An empty folder is an answer, not an error: a 404 here would read to the
    # page as "this server has no such route".
    return found if found is not None else {"ok": False}


# ---------------------------------------------------------------------------
# clear the cache: the scratch folder, and every image nobody kept
# ---------------------------------------------------------------------------
class ClearCacheBody(BaseModel):
    #: the default is the harmless half on purpose: a body that failed to
    #: parse, or a caller that forgot the flag, must never delete anything
    dry_run: bool = True


def _generation_in_flight(request: Request) -> bool:
    queue = getattr(request.app.state, "jobs", None)
    if queue is None:
        return False
    snapshot = queue.snapshot()
    return bool(snapshot.get("running") or snapshot.get("pending"))


@router.post("/clear-cache")
async def clear_cache(
    request: Request, body: ClearCacheBody | None = None
) -> dict[str, Any]:
    """Delete the scratch folder and every unsaved image, or count them.

    Local only, the same way opening a folder is: emptying someone's disk from
    another machine is not a feature. It is also refused while anything is
    generating, because the job writing into ``outputs`` is about to produce
    exactly the files this would be deleting underneath it.
    """
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")
    if _generation_in_flight(request):
        raise HTTPException(
            status_code=409, detail="a generation is running; try again after it"
        )

    dry_run = True if body is None else body.dry_run
    report = await asyncio.to_thread(
        clear_cache_module.clear,
        outputs_root=_outputs_root(),
        saved_root=_outputs_saved_root(),
        tmp_root=paths.TMP_DIR.resolve(),
        dry_run=dry_run,
    )
    if not dry_run:
        # The browser index still lists what was just deleted; drop those rows
        # and their thumbnails now rather than whenever the next scan comes.
        service = getattr(request.app.state, "browser", None)
        outputs = _outputs_root()
        if service is not None and outputs is not None:
            try:
                await asyncio.to_thread(service.prune_missing, Path(outputs).resolve())
            except Exception as exc:  # noqa: BLE001 - the clear itself succeeded
                log.warning("image browser: could not prune after clear: %s", exc)
        log.info(
            "cleared cache: %s image(s), %s temp file(s), %s byte(s), %s skipped",
            report.images,
            report.temp_files,
            report.bytes,
            report.skipped,
        )
    return report.as_dict()


# ---------------------------------------------------------------------------
# image browser
#
# Every route here is a read of the sqlite index the background service keeps,
# so nothing waits on the worker and nothing waits on a disk walk. sqlite and
# PIL are both blocking, which is why each handler hands its work to a thread.
# ---------------------------------------------------------------------------
class BrowserRootBody(BaseModel):
    path: str = ""


class BrowserRescanBody(BaseModel):
    root_id: int | None = None


def _browser(request: Request):
    service = getattr(request.app.state, "browser", None)
    if service is None:
        raise HTTPException(status_code=503, detail="the image browser is not running")
    return service


async def _browser_row(request: Request, image_id: int):
    """One image row, or 404. A row whose file is gone is dropped on the way."""
    service = _browser(request)
    row = await asyncio.to_thread(service.store.get, image_id)
    if row is None:
        raise HTTPException(status_code=404, detail="no such image")
    path = await asyncio.to_thread(service.resolve, row)
    if path is None or not await asyncio.to_thread(path.is_file):
        # A drive that is away for a moment has not deleted anything.
        if path is not None and not await asyncio.to_thread(
            service.reachable, int(row["root_id"])
        ):
            raise HTTPException(status_code=503, detail="that folder cannot be reached right now")
        await asyncio.to_thread(service.drop, row)
        raise HTTPException(status_code=404, detail="that image is no longer there")
    return service, row, path


@router.get("/browser/roots")
async def browser_roots(request: Request) -> dict[str, Any]:
    service = _browser(request)
    return {"roots": await asyncio.to_thread(service.roots)}


@router.post("/browser/roots")
async def browser_add_root(
    request: Request, body: BrowserRootBody
) -> dict[str, Any]:
    service = _browser(request)
    raw = (body.path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="give a folder to add")
    try:
        root = await asyncio.to_thread(service.add_root, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    log.info("image browser: added root %s", root["path"])
    return {"ok": True, "root": root}


@router.delete("/browser/roots/{root_id}")
async def browser_delete_root(request: Request, root_id: int) -> dict[str, Any]:
    service = _browser(request)
    removed = await asyncio.to_thread(service.delete_root, root_id)
    if not removed:
        raise HTTPException(status_code=404, detail="no such folder")
    return {"ok": True}


@router.post("/browser/roots/{root_id}/open")
async def browser_open_root(request: Request, root_id: int) -> dict[str, Any]:
    """Show one indexed folder in the host's file manager. Localhost only."""
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")
    service = _browser(request)
    root = await asyncio.to_thread(service.store.root, root_id)
    if root is None:
        raise HTTPException(status_code=404, detail="no such folder")
    folder = Path(root["path"])
    if not await asyncio.to_thread(folder.is_dir):
        raise HTTPException(status_code=404, detail="that folder is no longer there")
    try:
        await asyncio.to_thread(_reveal, folder)
    except OSError as exc:  # pragma: no cover - no file manager
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"ok": True}


@router.get("/browser/tags")
async def browser_tags(
    request: Request, root: int | None = None, limit: int = 400
) -> dict[str, Any]:
    """The tags the index has read, most used first."""
    service = _browser(request)
    limit = max(1, min(int(limit), 2000))
    return {"tags": await asyncio.to_thread(service.store.tags, root, limit)}


@router.post("/browser/rescan")
async def browser_rescan(
    request: Request, body: BrowserRescanBody | None = None
) -> dict[str, Any]:
    service = _browser(request)
    root_id = body.root_id if body is not None else None
    await asyncio.to_thread(service.rescan, root_id)
    return {"ok": True}


@router.get("/browser/status")
async def browser_status(request: Request) -> dict[str, Any]:
    service = _browser(request)
    return await asyncio.to_thread(service.status)


@router.get("/browser/search")
async def browser_search(
    request: Request,
    q: str = "",
    root: int | None = None,
    source: str = "",
    model: str = "",
    sort: str = "newest",
    offset: int = 0,
    limit: int = 200,
) -> dict[str, Any]:
    service = _browser(request)
    total, items = await asyncio.to_thread(
        service.store.search,
        q,
        root,
        source or None,
        model or None,
        sort,
        offset,
        limit,
    )
    return {"total": total, "items": items}


@router.get("/browser/facets")
async def browser_facets(request: Request, root: int | None = None) -> dict[str, Any]:
    service = _browser(request)
    return await asyncio.to_thread(service.store.facets, root)


@router.get("/browser/image/{image_id}")
async def browser_image(request: Request, image_id: int) -> dict[str, Any]:
    from ..browser import store as browser_store

    _service, row, path = await _browser_row(request, image_id)
    return {
        "id": row["id"],
        "path": str(path),
        "name": Path(row["relpath"]).name,
        "root_id": row["root_id"],
        "width": row["width"],
        "height": row["height"],
        "size": row["size"],
        "mtime": (row["mtime_ns"] or 0) / 1e9,
        "format": row["format"],
        "source": row["source"] or "none",
        "prompt": row["prompt"],
        "negative": row["negative"],
        "model": row["model"],
        "sampler": row["sampler"],
        "scheduler": row["scheduler"],
        "steps": row["steps"],
        "cfg": row["cfg"],
        "seed": row["seed"],
        "params": browser_store.load_json(row["params_json"]),
        "infotext": row["infotext"],
        "tags": row["tags"],
        "raw": browser_store.load_json(row["raw_json"]) or {},
    }


@router.post("/browser/image/{image_id}/clean-jpg")
async def browser_clean_jpg(request: Request, image_id: int) -> dict[str, Any]:
    """Save a metadata-free JPG copy where the user picks in a "Save as" dialog.

    The dialog opens on this computer, so it is local only. The original is
    never written to.
    """
    from . import cleanjpg, pickfolder  # noqa: PLC0415 - lazy: tkinter/ImageCms

    if not _is_local(request):
        raise HTTPException(status_code=403, detail="Save as JPG is only available on this computer")
    _service, _row, path = await _browser_row(request, image_id)
    chosen = await pickfolder.ask_save_path(str(path.parent), f"{path.stem}-clean.jpg")
    if not chosen:
        return {"path": None}
    target = Path(chosen)
    if target.suffix.lower() not in (".jpg", ".jpeg"):
        target = target.with_name(target.name + ".jpg")
    try:
        same = target.resolve() == path.resolve()
    except OSError:
        same = False
    if same:
        raise HTTPException(status_code=400, detail="Pick a new name: the original is never overwritten")
    try:
        await asyncio.to_thread(cleanjpg.write_clean_jpg, path, target)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not save the JPG: {exc}") from exc
    return {"path": str(target)}


@router.post("/browser/image/{image_id}/template")
async def browser_save_template(request: Request, image_id: int) -> dict[str, Any]:
    """Copy one image into Lunar's templates folder, and list that folder."""
    from ..browser import templates  # noqa: PLC0415

    service, _row, path = await _browser_row(request, image_id)

    def run() -> Path:
        folder = paths.TEMPLATES_DIR
        target = templates.save(path, folder)
        if service.root_for(target) is None:
            try:
                service.add_root(str(folder))
            except ValueError as exc:  # it holds a folder that is already listed
                log.warning("image browser: templates folder not listed: %s", exc)
        service.index_file(target)
        return target

    try:
        target = await asyncio.to_thread(run)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "name": target.name}


@router.get("/browser/thumb/{image_id}")
async def browser_thumb(request: Request, image_id: int) -> FileResponse:
    service, row, _path = await _browser_row(request, image_id)
    thumb = await asyncio.to_thread(service.thumb, row)
    if thumb is None:
        raise HTTPException(status_code=404, detail="no thumbnail for that image")
    return FileResponse(
        thumb,
        media_type="image/webp",
        # Revalidated every time (a 304 is nearly free): a long max-age
        # kept showing a thumbnail for a picture that had since been deleted.
        headers={"Cache-Control": "private, no-cache"},
    )


@router.get("/browser/file/{image_id}")
async def browser_file(request: Request, image_id: int) -> FileResponse:
    _service, row, path = await _browser_row(request, image_id)
    return FileResponse(
        path,
        filename=Path(row["relpath"]).name,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.post("/browser/open/{image_id}")
async def browser_open(request: Request, image_id: int) -> dict[str, Any]:
    """Show one indexed image in the host's file manager.

    Localhost only, exactly like /api/open_folder: opening a window on someone
    else's desktop is not a feature.
    """
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="only available on localhost")
    _service, _row, path = await _browser_row(request, image_id)
    try:
        await asyncio.to_thread(_reveal, path.parent, path)
    except OSError as exc:  # pragma: no cover - no file manager
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"ok": True}
