"""The GPU worker process.

All torch work happens here, in a process the server can kill outright. The
server talks to it over a duplex :class:`multiprocessing.Pipe` (request /
response) and receives asynchronous progress on a :class:`multiprocessing.Queue`.

Interrupts are delivered through a shared :class:`multiprocessing.Event`, not
through the pipe, so they land even while the worker is busy and not reading
commands.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import time
import traceback
from typing import Any, Callable

# NOTE: torch is imported lazily (see _torch()). Importing it costs several
# seconds and must happen only after the environment has been redirected.
_torch_module: Any = None

#: whatever the worker is currently holding on the GPU
_held: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------
def _torch():
    """Import torch on first use and apply Lunar's performance defaults."""
    global _torch_module
    if _torch_module is not None:
        return _torch_module

    import torch  # noqa: PLC0415 - deliberately lazy

    # Phase 2 relies on these being in place; Phase 1 just sets them.
    # cudnn.benchmark is deliberately NOT set here -- perf.apply() owns it.
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:  # pragma: no cover - older/CPU-only builds
        pass

    _torch_module = torch
    return torch


def torch_info() -> dict[str, Any]:
    torch = _torch()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": None,
        "capability": None,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    if info["cuda_available"]:
        info["device_name"] = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        info["capability"] = f"sm_{major}{minor}"
        info["vram_total"] = torch.cuda.get_device_properties(0).total_memory
    return info


def _empty_cache() -> None:
    torch = _torch()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_ping(_emit, _interrupt, **_kwargs) -> dict[str, Any]:
    return {"pong": True, "pid": os.getpid()}


def cmd_info(_emit, _interrupt, **_kwargs) -> dict[str, Any]:
    return torch_info()


def cmd_unload(emit, _interrupt, scope: str = "all", **_kwargs) -> dict[str, Any]:
    """Drop every model / tensor and hand the VRAM back to the driver.

    *scope* narrows it to one side: ``"gen"`` or ``"tagger"``.
    """
    freed = 0
    if scope != "tagger":
        freed = len(_held)
        _held.clear()

    import sys

    if scope != "tagger" and "lunar.engine.models" in sys.modules:
        from lunar.engine import models, preview, upscalers

        models.unload_all()
        preview.unload()
        upscalers.unload_models()

    # The taggers are loaded by their own commands, not by the engine, so they
    # are held even when nothing ever booted comfy.
    if scope != "gen" and "lunar.tagger.registry" in sys.modules:
        from lunar.tagger import registry as tagger_registry

        freed += tagger_registry.unload_all()

    if _torch_module is not None or _has_torch_loaded():
        _empty_cache()
    else:
        gc.collect()

    result: dict[str, Any] = {"unloaded": freed}

    # The server has no torch and caches whatever VRAM numbers the worker
    # last sent, so without this the readout keeps the pre-unload figure
    # until the next job. The peak goes with it: it belonged to the model
    # that is no longer resident.
    usage = _vram_snapshot(reset_peak=True)
    if usage is not None:
        result["vram"] = usage
        emit({"type": "vram", "vram": usage})
    return result


def _vram_snapshot(reset_peak: bool = False) -> dict[str, Any] | None:
    """A fresh VRAM reading, or ``None`` when torch was never loaded."""
    import sys

    if "torch" not in sys.modules:
        return None
    try:
        from lunar.engine import vram

        if reset_peak:
            vram.reset_peak()
        usage = vram.snapshot()
    except Exception:  # pragma: no cover - a readout is never worth failing on
        return None
    return usage if usage.get("available") else None


def _has_torch_loaded() -> bool:
    import sys

    return "torch" in sys.modules


def cmd_dummy_job(
    emit: Callable[[dict], None],
    interrupt,
    job_id: str = "dummy",
    steps: int = 10,
    sleep: float = 0.05,
    alloc_mb: int = 0,
    hang: bool = False,
    oom: bool = False,
    **_kwargs,
) -> dict[str, Any]:
    """Phase-1 stand-in for a real generation job.

    Emits per-step progress and checks the interrupt flag every step, which is
    exactly the contract a real sampler loop will follow in Phase 2.
    """
    emit({"type": "job_start", "job_id": job_id, "steps": steps})

    if oom:
        return _do_oom(emit, job_id)

    if alloc_mb:
        torch = _torch()
        if torch.cuda.is_available():
            elements = (alloc_mb * 1024 * 1024) // 2
            _held[f"{job_id}:alloc"] = torch.empty(
                elements, dtype=torch.float16, device="cuda"
            )

    if hang:
        # Deliberately ignores the interrupt flag: simulates a stall inside a
        # native call. The server must fall back to killing this process.
        emit({"type": "job_hang", "job_id": job_id})
        deadline = time.time() + 600.0
        while time.time() < deadline:
            time.sleep(0.5)
        return {"status": "completed", "job_id": job_id, "steps_done": steps}

    for step in range(1, steps + 1):
        if interrupt.is_set():
            emit({"type": "job_interrupted", "job_id": job_id, "step": step - 1})
            return {
                "status": "interrupted",
                "job_id": job_id,
                "steps_done": step - 1,
            }
        time.sleep(sleep)
        emit(
            {
                "type": "progress",
                "job_id": job_id,
                "step": step,
                "steps": steps,
                "progress": step / steps,
            }
        )

    emit({"type": "job_end", "job_id": job_id, "status": "completed"})
    return {"status": "completed", "job_id": job_id, "steps_done": steps}


def _do_oom(emit: Callable[[dict], None], job_id: str) -> dict[str, Any]:
    """Allocate until CUDA OOM, then recover and report the error."""
    torch = _torch()
    if not torch.cuda.is_available():
        return {"status": "error", "job_id": job_id, "error": "no CUDA device"}

    blocks: list[Any] = []
    chunk_elements = (512 * 1024 * 1024) // 2  # 512 MiB of fp16
    try:
        for _ in range(512):
            blocks.append(
                torch.empty(chunk_elements, dtype=torch.float16, device="cuda")
            )
        message = "allocation cap reached without OOM"
        status = "error"
    except torch.cuda.OutOfMemoryError as exc:
        message = str(exc).splitlines()[0]
        status = "error"
    except RuntimeError as exc:  # older torch raises plain RuntimeError
        if "out of memory" not in str(exc).lower():
            raise
        message = str(exc).splitlines()[0]
        status = "error"
    finally:
        blocks.clear()
        _empty_cache()

    emit({"type": "job_end", "job_id": job_id, "status": status, "error": message})
    return {"status": status, "job_id": job_id, "error": message, "oom": True}


# ---------------------------------------------------------------------------
# engine commands (Phase 2)
# ---------------------------------------------------------------------------
def _engine():
    """Import and boot the engine on first use.

    Deliberately lazy: spawning the worker must stay fast, and a machine with
    no models on it should still come up and answer ``/api/system``.
    """
    from lunar.engine import comfy_boot, vram

    if not comfy_boot.is_booted():
        comfy_boot.boot()
        from lunar.engine import perf

        perf.apply()
        perf.bind_skip(_SKIP_EVENT)
        # The VRAM ceiling has to be in force before any model is loaded.
        vram.apply_cap()
    vram.share_with_training(_training_reserve_gb)
    return comfy_boot


def cmd_engine_info(_emit, _interrupt, **_kwargs) -> dict[str, Any]:
    from lunar.engine import perf, samplers, vram

    _engine()
    return {
        "boot": _engine().boot_info(),
        "perf": perf.applied(),
        "vram": vram.snapshot(),
        "vram_cap": vram.apply_cap(),
        "samplers": samplers.sampler_list(),
        "schedulers": samplers.scheduler_list(),
    }


def cmd_vram(_emit, _interrupt, **_kwargs) -> dict[str, Any]:
    """Cheap VRAM readout. The server has no torch, so it asks us."""
    import sys

    if "torch" not in sys.modules:
        return {"available": False, "reason": "torch not loaded yet"}
    from lunar.engine import vram

    return {**vram.snapshot(), "cap_setting": vram.apply_cap()}


def cmd_list_models(_emit, _interrupt, refresh: bool = False, **_kwargs):
    _engine()
    from lunar.engine import models

    return models.listing(refresh=bool(refresh))


def cmd_load_checkpoint(
    _emit, _interrupt, name: str = "", text_encoder: str = "", **_kwargs
):
    _engine()
    from lunar.engine import models

    loaded = models.load_checkpoint(name, text_encoder=text_encoder)
    _held["checkpoint"] = loaded.name
    return loaded.summary()


def cmd_set_vae(_emit, _interrupt, name: str = "Automatic", **_kwargs):
    _engine()
    from lunar.engine import models

    return {"vae": models.set_vae(name)}


def cmd_parse_infotext(_emit, _interrupt, text: str = "", **_kwargs):
    # No GPU work and no comfy import needed beyond the name tables.
    _engine()
    from lunar.engine import infotext

    return infotext.parse(text)


def cmd_txt2img(emit, interrupt, **kwargs) -> dict[str, Any]:
    _engine()
    from lunar.engine import pipeline

    known = {f.name for f in dataclasses.fields(pipeline.Txt2ImgRequest)}
    unknown = sorted(set(kwargs) - known)
    if unknown:
        log_unknown(unknown)
    request = pipeline.Txt2ImgRequest(
        **{k: v for k, v in kwargs.items() if k in known}
    )
    _held["job"] = request.job_id
    try:
        return pipeline.generate(request, emit=emit, interrupt=interrupt)
    finally:
        _held.pop("job", None)


def cmd_img2img(emit, interrupt, **kwargs) -> dict[str, Any]:
    _engine()
    from lunar.engine import pipeline

    known = {f.name for f in dataclasses.fields(pipeline.Img2ImgRequest)}
    unknown = sorted(set(kwargs) - known)
    if unknown:
        log_unknown(unknown, "img2img")
    request = pipeline.Img2ImgRequest(
        **{k: v for k, v in kwargs.items() if k in known}
    )
    _held["job"] = request.job_id
    try:
        return pipeline.generate(request, emit=emit, interrupt=interrupt)
    finally:
        _held.pop("job", None)


def cmd_xyz(emit, interrupt, **kwargs) -> dict[str, Any]:
    """The X/Y/Z plot: one job that runs many, then draws the grid.

    The axes arrive as the text the user typed and are parsed here rather
    than trusted from the server, so the cell list the worker runs is the one
    :mod:`lunar.engine.xyz` defines -- the server's copy only decides whether
    the request is worth queueing at all.
    """
    _engine()
    from lunar.engine import models, pipeline

    mode = str(kwargs.get("mode", "txt2img") or "txt2img")
    listing = models.listing()
    ctx = {
        "checkpoints": listing.get("checkpoints"),
        "vaes": listing.get("vae"),
        "upscalers": listing.get("upscalers"),
    }

    request_class = (
        pipeline.Img2ImgRequest if mode == "img2img" else pipeline.Txt2ImgRequest
    )
    known = {f.name for f in dataclasses.fields(request_class)}

    def run_cell(params: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(params) - known)
        if unknown:
            log_unknown(unknown, "xyz")
        request = request_class(**{k: v for k, v in params.items() if k in known})
        _held["job"] = request.job_id
        try:
            return pipeline.generate(
                request, emit=emit, interrupt=interrupt, keep_pil=True
            )
        finally:
            _held.pop("job", None)

    return run_xyz(emit, interrupt, run_cell, ctx=ctx, **kwargs)


def run_xyz(
    emit,
    interrupt,
    run_cell: Callable[[dict[str, Any]], dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    job_id: str = "xyz",
    mode: str = "txt2img",
    request: dict[str, Any] | None = None,
    x: Any = None,
    y: Any = None,
    z: Any = None,
    options: Any = None,
    **_kwargs,
) -> dict[str, Any]:
    """Drive the cells and assemble the grids.

    Split out from :func:`cmd_xyz` so the loop can be tested without a GPU:
    everything that needs torch is behind *run_cell*.
    """
    from lunar.engine import grid as grid_module
    from lunar.engine import output, xyz

    started = time.time()
    plan = xyz.build_plan(mode, request or {}, x, y, z, options, ctx=ctx)
    total = len(plan.cells)
    matrix = grid_module.cell_matrix(plan.shape)

    cell_images: list[dict[str, Any]] = []
    cell_infotexts: list[str] = []
    cell_seeds: list[int] = []
    #: where each cell image sits in the grid, in the order of cell_images
    cell_positions: list[dict[str, int]] = []
    status = "completed"

    # The Validation tab's job-scoped LoRA state: full-path LoRAs under their
    # aliases, and the preload cache. Neither exists for a normal plot.
    preload = str(plan.options.get("preload", "off") or "off")
    overrides = plan.lora_overrides
    lora_job = bool(overrides) or preload != "off"
    preload_note: str | None = None
    if lora_job:
        from lunar.engine import lora_cache

        lora_cache.set_overrides(overrides)

    try:
        if preload != "off":
            preload_note = lora_cache.preload(
                _job_lora_files(plan), preload, reserve=_working_bytes(plan.request)
            )

        for position, cell in enumerate(plan.cells, start=1):
            if interrupt is not None and interrupt.is_set():
                status = "interrupted"
                break
            emit(
                {"type": "xyz_progress", "job_id": job_id, "cell": position, "cells": total}
            )

            params = plan.apply(cell)
            params["job_id"] = job_id
            params["batch_count"] = 1
            params["batch_size"] = 1
            params["save"] = bool(plan.options.get("save_cells", True))

            result = run_cell(params) or {}
            frames = result.get("_pil") or []
            images = result.get("images") or []
            infotexts = result.get("infotexts") or []
            seeds = result.get("seeds") or []

            if frames:
                column, row, plane = cell.coords
                matrix[plane][row][column] = frames[0]
                cell_infotexts.append(infotexts[0] if infotexts else "")
                cell_seeds.append(int(seeds[0]) if seeds else -1)
                cell_images.append(
                    images[0]
                    if images
                    else {"path": "", "relative": "", "url": "", "name": ""}
                )
                cell_positions.append({"x": column, "y": row, "z": plane})

            if result.get("status") == "interrupted":
                status = "interrupted"
                break
            if result.get("status") == "error":
                return {
                    "status": "error",
                    "job_id": job_id,
                    "error": result.get("error", "a cell failed"),
                    "images": cell_images,
                    "infotexts": cell_infotexts,
                    "seeds": cell_seeds,
                    "grid_count": 0,
                    "cell_positions": cell_positions,
                    "preload_note": preload_note,
                    "elapsed": time.time() - started,
                }
    finally:
        # Also on an error or an interrupt: the cache can hold gigabytes.
        if lora_job:
            lora_cache.clear()
            _forget_job_loras(force=preload == "vram")

    grids = grid_module.assemble(
        matrix,
        plan.x.labels,
        plan.y.labels,
        plan.z.labels,
        draw_legend=bool(plan.options.get("draw_legend", True)),
    )

    base_infotext = cell_infotexts[0] if cell_infotexts else ""
    suffix = plan.script_suffix()
    grid_infotext = f"{base_infotext}, {suffix}" if base_infotext else suffix
    grid_seed = cell_seeds[0] if cell_seeds else -1

    kind = "img2img-grids" if mode == "img2img" else "txt2img-grids"

    grid_images = [grids.grid]
    if plan.options.get("include_subgrids") and len(grids.subgrids) > 1:
        grid_images += list(grids.subgrids)

    saved_grids = [
        output.save_image(image, grid_infotext, grid_seed, kind=kind, jpeg=True)
        for image in grid_images
    ]

    images = list(saved_grids)
    infotexts = [grid_infotext] * len(saved_grids)
    seeds = [grid_seed] * len(saved_grids)
    positions: list[dict[str, int]] = []
    if plan.options.get("save_cells", True):
        images += cell_images
        infotexts += cell_infotexts
        seeds += cell_seeds
        positions = cell_positions

    elapsed = time.time() - started
    result = {
        "status": status,
        "job_id": job_id,
        "images": images,
        "infotexts": infotexts,
        "seeds": seeds,
        "grid_count": len(saved_grids),
        "cells": total,
        "cells_done": len(cell_infotexts),
        "cell_positions": positions,
        "preload_note": preload_note,
        "elapsed": elapsed,
    }
    emit(
        {
            "type": "job_end",
            "job_id": job_id,
            "status": status,
            "images": images,
            "cell_positions": positions,
            "preload_note": preload_note,
            "elapsed": round(elapsed, 2),
        }
    )
    return result


def _job_lora_files(plan) -> list:
    """The files behind every LoRA the plot's cells can use, for preload."""
    from lunar.core.log import get_logger
    from lunar.engine import models

    files = []
    for name in plan.lora_refs():
        try:
            files.append(models.lora_path(name))
        except Exception:
            get_logger("worker").warning("preload: lora %r not found, skipped", name)
    return files


def _working_bytes(request: dict[str, Any]) -> int:
    """What one cell's sampling is estimated to need on the card, so a VRAM
    preload leaves room for it."""
    try:
        from lunar.engine import vram

        scale = 1.0
        if request.get("enable_hr"):
            scale = float(request.get("hr_scale", 1.0) or 1.0)
        return vram.estimate_job(
            int(request.get("width", 1024) or 1024),
            int(request.get("height", 1024) or 1024),
            1,
            scale,
            include_weights=False,
        )
    except Exception:
        return 0


def _forget_job_loras(force: bool) -> None:
    try:
        from lunar.engine import models

        models.forget_job_loras(force=force)
    except Exception:  # pragma: no cover - never fail a finished job on this
        from lunar.core.log import get_logger

        get_logger("worker").debug("could not drop the job LoRA patches", exc_info=True)


def cmd_extras(emit, interrupt, **kwargs) -> dict[str, Any]:
    """Upscale one image. No checkpoint, no VAE, no sampler.

    The engine still has to be booted, because the model upscalers go through
    comfy's tiling and device handling, but nothing here loads a checkpoint.
    """
    _engine()
    from lunar.engine import extras

    known = {f.name for f in dataclasses.fields(extras.ExtrasRequest)}
    unknown = sorted(set(kwargs) - known)
    if unknown:
        log_unknown(unknown, "extras")
    request = extras.ExtrasRequest(**{k: v for k, v in kwargs.items() if k in known})
    _held["job"] = request.job_id
    try:
        return extras.process(request, emit=emit, interrupt=interrupt)
    finally:
        _held.pop("job", None)


# ---------------------------------------------------------------------------
# tagger commands
# ---------------------------------------------------------------------------
def _tagger_config(config: Any):
    from lunar.tagger.schemas import TaggerConfig

    return TaggerConfig(**(config or {}))


def _tagger_logger(emit: Callable[[dict], None]) -> Callable[[str], None]:
    """Backend chatter, on the socket as well as in the log.

    Loading a tagger can mean a 17 GB download; the UI has to be able to say
    so rather than looking hung.
    """
    from lunar.core.log import get_logger

    logger = get_logger("tagger")

    def say(message: str) -> None:
        logger.info("%s", message)
        emit({"type": "tagger_log", "message": message})

    return say


def _free_for_tagger(emit: Callable[[dict], None], config) -> None:
    """Hand the card back before a tagger model goes onto it.

    The caption backend alone is ~17 GB of weights, which does not fit beside
    an SDXL checkpoint on most cards. Nothing about a tagger run needs the
    generation models resident, so they always go first.
    """
    import sys

    if "caption" not in config.backends():
        return

    if "lunar.engine.models" in sys.modules:
        from lunar.engine import models, preview, upscalers

        models.unload_all()
        preview.unload()
        upscalers.unload_models()
        emit({"type": "tagger_log", "message": "[caption] unloaded the generation models"})

    if _torch_module is not None or _has_torch_loaded():
        _empty_cache()


def cmd_tag_preview(emit, _interrupt, image: Any = "", config: Any = None, **_kwargs):
    """Tag one image and return everything. Writes nothing."""
    from lunar.engine.extras import _as_pil
    from lunar.tagger import runner

    request = _tagger_config(config)
    _free_for_tagger(emit, request)
    source = _as_pil(image).convert("RGB")
    return runner.preview(request, source, log_fn=_tagger_logger(emit))


def cmd_tag_batch(
    emit, interrupt, job_id: str = "tag_batch", config: Any = None, **_kwargs
):
    """Tag a whole folder, writing one .txt per image."""
    from lunar.tagger import registry as tagger_registry
    from lunar.tagger import runner

    request = _tagger_config(config)
    _free_for_tagger(emit, request)
    _held["job"] = job_id
    try:
        return runner.batch(
            request,
            emit=emit,
            interrupt=interrupt,
            job_id=job_id,
            log_fn=_tagger_logger(emit),
        )
    finally:
        _held.pop("job", None)
        # A batch is the end of the job, not the start of another one: the
        # tagger models are dropped here whether it finished, failed or was
        # interrupted, so the card is free for the next generation. Preview
        # keeps its models loaded, because the next press is seconds away.
        tagger_registry.unload_all()
        if _torch_module is not None or _has_torch_loaded():
            _empty_cache()


def cmd_resize_batch(
    emit, interrupt, job_id: str = "resize_batch", config: Any = None, **_kwargs
):
    """Resize a dataset in place.

    The engine is only booted when a model upscaler is named: a Lanczos run is
    PIL from end to end and has no reason to touch the card.
    """
    from lunar.tagger import resize

    request = resize.ResizeConfig(**(config or {}))
    upscale = None
    if request.upscaler != resize.LANCZOS:
        _engine()
        from lunar.engine import extras

        def upscale(image, width, height):
            return extras.upscale_one(image, request.upscaler, width, height)

    _held["job"] = job_id
    try:
        return resize.run(
            request, emit=emit, interrupt=interrupt, job_id=job_id, upscale=upscale
        )
    finally:
        _held.pop("job", None)
        if upscale is not None:
            from lunar.engine import upscalers

            upscalers.unload_models()
            if _torch_module is not None or _has_torch_loaded():
                _empty_cache()


def log_unknown(names, kind: str = "txt2img") -> None:
    from lunar.core.log import get_logger

    get_logger("worker").warning(
        "%s ignored unknown fields: %s", kind, ", ".join(names)
    )


COMMANDS: dict[str, Callable[..., dict[str, Any]]] = {
    "ping": cmd_ping,
    "info": cmd_info,
    "unload": cmd_unload,
    "dummy_job": cmd_dummy_job,
    "engine_info": cmd_engine_info,
    "list_models": cmd_list_models,
    "load_checkpoint": cmd_load_checkpoint,
    "set_vae": cmd_set_vae,
    "parse_infotext": cmd_parse_infotext,
    "txt2img": cmd_txt2img,
    "img2img": cmd_img2img,
    "xyz": cmd_xyz,
    "extras": cmd_extras,
    "vram": cmd_vram,
    "tag_preview": cmd_tag_preview,
    "tag_batch": cmd_tag_batch,
    "resize_batch": cmd_resize_batch,
}

#: commands that start fresh work and therefore clear the interrupt flag
JOB_COMMANDS = (
    "dummy_job",
    "txt2img",
    "img2img",
    "xyz",
    "extras",
    "tag_preview",
    "tag_batch",
    "resize_batch",
)


def refresh_settings() -> None:
    """Re-read defaults.yaml and user.yaml before a job starts.

    The worker builds its settings once, at import, and the server is the
    process that writes user.yaml -- so without this a Settings change only
    reached the GPU side after a restart. Two small YAML reads under a lock,
    once per job, is not worth caching around, and a failure here must never
    stop the job: the previous values are still perfectly usable.
    """
    try:
        from lunar.core.settings import get_settings

        get_settings().reload()
    except Exception:  # pragma: no cover - a half-written user.yaml
        from lunar.core.log import get_logger

        get_logger("worker").warning("could not re-read settings", exc_info=True)


#: VRAM to leave for a training run, sent with every command. None = no run.
_training_reserve_gb: float | None = None

#: the server's Skip flag, kept until the engine is booted and can take it
_SKIP_EVENT = None


def _interrupt_exceptions() -> tuple:
    """comfy's InterruptProcessingException, if comfy is loaded at all."""
    import sys

    module = sys.modules.get("comfy.model_management")
    if module is None:
        return (KeyboardInterrupt,)
    return (module.InterruptProcessingException, KeyboardInterrupt)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def worker_main(
    conn, event_queue, interrupt_event, log_level: str = "INFO", skip_event=None
) -> None:
    """Process entry point. Must stay importable for spawn-based start."""
    # Redirect every cache before torch (or anything else) can touch one.
    from lunar.core.env import setup_env

    setup_env()

    from lunar.core.log import get_logger, setup_logging

    setup_logging(log_level, tag="worker")
    log = get_logger("worker")

    global _SKIP_EVENT, _training_reserve_gb
    _SKIP_EVENT = skip_event

    def emit(event: dict) -> None:
        try:
            event_queue.put(event)
        except Exception:  # pragma: no cover - queue closed during shutdown
            pass

    emit({"type": "state", "state": "idle", "pid": os.getpid()})
    log.info("worker ready (pid %s)", os.getpid())

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError, KeyboardInterrupt):
            break

        if not isinstance(message, dict):
            continue

        command = message.get("cmd")
        request_id = message.get("id")

        if command == "shutdown":
            try:
                conn.send({"id": request_id, "ok": True, "result": {"bye": True}})
            except Exception:  # pragma: no cover
                pass
            break

        handler = COMMANDS.get(command)
        if handler is None:
            conn.send(
                {"id": request_id, "ok": False, "error": f"unknown command {command!r}"}
            )
            continue

        # A fresh job always starts with a clear interrupt flag, and with
        # whatever the Settings tab last wrote.
        if command in (*JOB_COMMANDS, "load_checkpoint"):
            _training_reserve_gb = message.get("training_reserve_gb")
        if command in JOB_COMMANDS:
            interrupt_event.clear()
            if skip_event is not None:
                skip_event.clear()
            refresh_settings()

        # Bare heartbeats and VRAM polls must not look like work, or the UI
        # flickers between busy and idle every time the server asks.
        noisy = command not in ("ping", "vram")
        if noisy:
            emit({"type": "state", "state": "busy", "cmd": command})
        try:
            result = handler(emit, interrupt_event, **(message.get("args") or {}))
            response = {"id": request_id, "ok": True, "result": result}
        except _interrupt_exceptions() as exc:
            # comfy raises this from BaseException so that nothing swallows a
            # stop request. It is a clean cancellation, not a failure.
            log.info("command %s interrupted", command)
            response = {
                "id": request_id,
                "ok": True,
                "result": {"status": "interrupted", "reason": str(exc) or command},
            }
        except Exception as exc:
            log.error("command %s failed: %s", command, exc)
            log.debug("%s", traceback.format_exc())
            try:
                _empty_cache()
            except Exception:  # pragma: no cover
                pass
            response = {
                "id": request_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            interrupt_event.clear()
            if noisy:
                emit({"type": "state", "state": "idle"})

        try:
            conn.send(response)
        except (BrokenPipeError, OSError):  # pragma: no cover
            break

    log.info("worker exiting (pid %s)", os.getpid())
    emit({"type": "state", "state": "dead", "pid": os.getpid()})
