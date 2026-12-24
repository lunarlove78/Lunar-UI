"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import version
from ..core import paths
from ..core.log import get_logger
from ..core.settings import get_settings
from ..plugins.registry import registry
from . import api, auth, imageops, pickfolder, savedbatches, ws
from .jobs import JobQueue
from .training import MOUNT as TRAIN_MOUNT
from .training import Training
from .vram_guard import VramGuard
from .worker_client import WorkerClient

log = get_logger(__name__)

#: how long one generation job may run before the RPC gives up
JOB_TIMEOUT = 60 * 60.0

#: Vite writes content-hashed names into assets/, so they can be cached for
#: a year. index.html points at them and must never be, or an update would
#: only arrive after a hard refresh.
IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
NO_CACHE = "no-cache"


class WebStatic(StaticFiles):
    """``web/dist`` with the two cache policies the build needs."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        path = str(scope.get("path", "")).lstrip("/")
        if path.startswith("assets/"):
            response.headers["Cache-Control"] = IMMUTABLE_CACHE
        elif path in ("", "index.html") or path.endswith(".html"):
            response.headers["Cache-Control"] = NO_CACHE
        return response


def create_app(start_worker: bool = True, auth_credentials: str | None = None) -> FastAPI:
    settings = get_settings()
    manager = ws.WSManager()
    training = Training()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await manager.start()
        registry.discover()

        def relay(event: dict) -> None:
            """Cache the worker's VRAM numbers on the way to the socket.

            The server has no torch, so ``/api/system`` cannot ask the card
            what *the worker* reserved or what cap it is under. Every progress
            and job_end event already carries it; we keep the last one.
            """
            usage = event.get("vram")
            if isinstance(usage, dict) and usage.get("available"):
                app.state.vram = usage
            if event.get("type") == "vram_warning":
                app.state.vram_warning = {
                    "level": event.get("level"),
                    "message": event.get("message"),
                    "at": time.time(),
                }
                log.warning("VRAM: %s", event.get("message"))
            elif event.get("type") == "job_end":
                app.state.vram_warning = None
            manager.push(event)

        if start_worker:
            worker = WorkerClient(
                on_event=relay,
                heartbeat_interval=settings.get_float("worker.heartbeat_interval", 15.0),
                log_level=settings.get_str("logging.level", "INFO"),
            )
            app.state.worker = worker
            ready = worker.start(
                timeout=settings.get_float("worker.start_timeout", 60.0)
            )
            if not ready:
                log.error("worker did not become ready")

            def read_vram() -> tuple[int, int] | None:
                stats = api.gpu_stats()
                if not stats.get("available"):
                    return None
                return stats["vram_used"], stats["vram_total"]

            guard = VramGuard(
                worker,
                read_vram=read_vram,
                training_active=training.active,
                emit=manager.push,
                clear_queue=lambda reason: app.state.jobs.clear_pending(reason),
            )
            worker.training_reserve = guard.reserve_gb
            app.state.vram_guard = guard

            def run(job) -> object:
                guard.before_job(job.kind, job.params)
                # The job's kind *is* the worker command ("txt2img",
                # "img2img", "xyz"); the routes only ever submit those.
                return worker.call(job.kind, JOB_TIMEOUT, job_id=job.id, **job.params)

            queue = JobQueue(
                runner=run,
                on_event=relay,
                limit=settings.get_int("engine.queue_limit", 32),
            )
            queue.start()
            app.state.jobs = queue
            guard.start()
            training.connect(manager.push, guard.before_training)
        else:
            app.state.worker = None
            app.state.jobs = None

        # The image browser is independent of the worker: it only reads image
        # headers off disk, so it runs even with --no-worker. start() spawns its
        # own threads and returns at once, so an unreachable network root can
        # never hold up the server coming up.
        try:
            from ..browser import BrowserService

            browser = BrowserService()
            browser.start()
            app.state.browser = browser
        except Exception as exc:  # pragma: no cover - a broken index is not fatal
            log.error("image browser did not start: %s", exc)
            app.state.browser = None
        try:
            yield
        finally:
            if app.state.vram_guard is not None:
                app.state.vram_guard.stop()
            await asyncio.to_thread(training.shutdown)
            browser = getattr(app.state, "browser", None)
            if browser is not None:
                try:
                    browser.stop(timeout=3.0)
                except Exception as exc:  # pragma: no cover - shutdown is best effort
                    log.warning("image browser did not stop cleanly: %s", exc)
            queue = getattr(app.state, "jobs", None)
            if queue is not None:
                queue.clear_pending("server shutting down")
                queue.stop()
            worker = getattr(app.state, "worker", None)
            if worker is not None:
                worker.stop()
            await manager.stop()

    app = FastAPI(
        title="Lunar WebUI",
        version=version.__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.ws = manager
    app.state.worker = None
    app.state.jobs = None
    app.state.training = training
    #: moves models out of a training run's way, set up with the worker
    app.state.vram_guard = None
    #: the Image Browser's index service, set up by the lifespan
    app.state.browser = None
    #: last VRAM readout the worker sent, and the last warning it raised
    app.state.vram = None
    app.state.vram_warning = None

    credentials = auth.parse_credentials(auth_credentials or "")
    if credentials:
        app.add_middleware(
            auth.BasicAuthMiddleware, user=credentials[0], password=credentials[1]
        )
        log.info("HTTP basic auth is enabled for user %r", credentials[0])
    elif auth_credentials:
        log.error("--auth must look like user:password; ignoring %r", auth_credentials)

    app.include_router(api.router)
    app.include_router(imageops.router)
    app.include_router(pickfolder.router)
    app.include_router(savedbatches.router)
    app.include_router(ws.router)

    index = paths.WEB_DIST / "index.html"

    @app.get("/", include_in_schema=False)
    async def root():
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": NO_CACHE})
        return JSONResponse(
            {"error": "web/dist/index.html is missing"}, status_code=500
        )

    # Generated images, read-only. Mounted before the UI so that a file called
    # "outputs" in web/dist could never shadow it.
    outputs = settings.get_path("paths.outputs", "outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    app.mount("/outputs", StaticFiles(directory=str(outputs)), name="outputs")

    if training.app is not None:
        app.mount(TRAIN_MOUNT, training.app, name="train")

    if paths.WEB_DIST.is_dir():
        app.mount(
            "/", WebStatic(directory=str(paths.WEB_DIST), html=True), name="web"
        )
    else:  # pragma: no cover
        log.warning("web/dist does not exist; UI will not be served")

    return app
