"""LunarTrain HTTP server. Loopback only, starting at port 7870."""

from __future__ import annotations

import json
import queue
import subprocess
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import dataset as dataset_mod
from . import presets as presets_mod
from . import runconfig as runconfig_mod
from . import runs as runs_mod
from . import settings as settings_mod
from . import tools as tools_mod
from .builder import SD_SCRIPTS, VENV_PYTHON, build
from .runner import RUNNER, Job
from .schema import MODES, modes_summary, schema_for
from .schema.common import SECRET_KEYS

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
VERSION = "0.1.0"

HOST = "127.0.0.1"
PORT = 7870

_ALLOWED_HOSTS = {
    "127.0.0.1",
    "localhost",
    "[::1]",
}

app = FastAPI(title="LunarTrain", version=VERSION, docs_url=None, redoc_url=None)
# Whoever runs the server replaces this with a check for "shutting down".
app.state.closing = lambda: False


@app.middleware("http")
async def _loopback_only(request: Request, call_next):
    host = (request.headers.get("host") or "").lower()
    port = getattr(app.state, "port", PORT)
    allowed = _ALLOWED_HOSTS | {f"{name}:{port}" for name in _ALLOWED_HOSTS}
    if host not in allowed:
        return JSONResponse({"detail": "forbidden host"}, status_code=403)
    client = request.client.host if request.client else ""
    if client and client not in ("127.0.0.1", "::1"):
        return JSONResponse({"detail": "loopback only"}, status_code=403)
    # A page on another site can still make the browser send a request here
    # (a form post needs no CORS preflight). Anything that can change state
    # must come from LunarTrain's own page.
    if request.method not in _SAFE_METHODS and not _same_origin(request, allowed):
        return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
    return await call_next(request)


_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _same_origin(request: Request, allowed_hosts: set[str]) -> bool:
    if (request.headers.get("sec-fetch-site") or "").lower() == "cross-site":
        return False
    origin = (request.headers.get("origin") or "").lower()
    if not origin:
        # No Origin: not a browser cross-site request (curl, tests, scripts).
        return True
    return any(origin == f"{scheme}://{h}" for h in allowed_hosts
               for scheme in ("http", "https"))


# ---------------------------------------------------------------- meta


@app.get("/api/modes")
def api_modes() -> dict[str, Any]:
    return {"modes": modes_summary()}


@app.get("/api/schema/{mode}")
def api_schema(mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise HTTPException(404, f"unknown mode: {mode}")
    return schema_for(mode)


@app.get("/api/version")
def api_version() -> dict[str, Any]:
    sd_commit = None
    try:
        sd_commit = subprocess.run(
            ["git", "-C", str(SD_SCRIPTS), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip() or None
    except OSError:
        pass
    torch_version = None
    try:
        torch_version = subprocess.run(
            [str(VENV_PYTHON), "-c", "import torch;print(torch.__version__)"],
            capture_output=True, text=True, timeout=120, check=False,
        ).stdout.strip() or None
    except OSError:
        pass
    return {
        "lunartrain": VERSION,
        "sd_scripts_commit": sd_commit,
        "torch": torch_version,
    }


@app.get("/api/gpu")
def api_gpu() -> dict[str, Any]:
    fields = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except OSError as exc:
        return {"available": False, "error": str(exc), "gpus": []}
    if proc.returncode != 0:
        return {"available": False, "error": proc.stderr.strip(), "gpus": []}
    gpus = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue

        def _num(x: str) -> float | None:
            try:
                return float(x)
            except ValueError:
                return None

        gpus.append(
            {
                "name": parts[0],
                "vram_used_mb": _num(parts[1]),
                "vram_total_mb": _num(parts[2]),
                "util_pct": _num(parts[3]),
                "temp_c": _num(parts[4]),
            }
        )
    return {"available": bool(gpus), "gpus": gpus}


@app.get("/api/fs")
def api_fs(path: str = Query("")) -> dict[str, Any]:
    """Local filesystem listing for the path picker."""
    if not path:
        drives = []
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            d = Path(f"{letter}:\\")
            if d.exists():
                drives.append({"name": f"{letter}:", "path": str(d), "dir": True})
        return {"path": "", "parent": None, "entries": drives}

    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not p.is_dir():
        raise HTTPException(400, f"not a folder: {p}")
    entries: list[dict[str, Any]] = []
    try:
        for child in sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
            try:
                is_dir = child.is_dir()
            except OSError:
                continue
            entries.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "dir": is_dir,
                    "size": None if is_dir else child.stat().st_size,
                }
            )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else None,
        "entries": entries,
    }


# ---------------------------------------------------------------- settings


@app.get("/api/settings")
def api_settings() -> dict[str, Any]:
    return settings_mod.read_settings()


@app.post("/api/settings")
def api_settings_save(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return settings_mod.write_settings(payload or {})


# ---------------------------------------------------------------- run configs


@app.post("/api/runconfig/export")
def api_runconfig_export(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    mode = payload.get("mode", "")
    if mode not in MODES:
        raise HTTPException(400, f"unknown mode: {mode}")
    try:
        return runconfig_mod.export_run_config(
            payload.get("path"), mode, payload.get("values") or {})
    except runconfig_mod.RunConfigError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/runconfig/import")
def api_runconfig_import(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return runconfig_mod.import_run_config(payload.get("path"))
    except runconfig_mod.RunConfigError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------------------------------------------------------------- presets


@app.get("/api/presets")
def api_presets(mode: str | None = Query(None)) -> dict[str, Any]:
    return {"presets": presets_mod.list_presets(mode)}


@app.get("/api/presets/{name}")
def api_preset_get(name: str) -> dict[str, Any]:
    try:
        return presets_mod.load_preset(name)
    except presets_mod.PresetError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/presets")
def api_preset_save(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return presets_mod.save_preset(
            payload.get("name", ""),
            payload.get("mode", ""),
            payload.get("values") or {},
        )
    except presets_mod.PresetError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/presets/{name}")
def api_preset_delete(name: str) -> dict[str, Any]:
    try:
        return presets_mod.delete_preset(name)
    except presets_mod.PresetError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------------------------------------------------------------- build / train


def _preview_dir(name: str) -> Path:
    d = ROOT / "cache" / "preview" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.post("/api/preview")
def api_preview(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    mode = payload.get("mode", "")
    if mode not in MODES:
        raise HTTPException(400, f"unknown mode: {mode}")
    values = payload.get("values") or {}
    name = runs_mod.slug(str(values.get("run_name") or values.get("output_name") or "preview"))
    result = build(mode, values, _preview_dir(name or "preview"))
    result.pop("files", None)
    return result


@app.post("/api/dataset")
def api_dataset(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Text-only numbers for the Dataset preview.

    Declared as a plain ``def``, so FastAPI runs it in its worker threadpool
    rather than on the event loop: a 5,000 image folder reads image headers
    without blocking anything else.
    """
    if payload.get("force"):
        dataset_mod.clear_cache()
    return dataset_mod.dataset_stats(payload.get("values") or {})


@app.post("/api/train")
def api_train(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    mode = payload.get("mode", "")
    if mode not in MODES:
        raise HTTPException(400, f"unknown mode: {mode}")
    values = dict(payload.get("values") or {})

    requested = values.get("run_name") or values.get("output_name") or "run"
    name = runs_mod.new_run_name(str(requested))
    target = runs_mod.new_run_dir(name, values.get("train_dir"))

    result = build(mode, values, target)
    if result["errors"]:
        return {"ok": False, **result}

    try:
        saved = runconfig_mod.write_for_run(mode, values)
    except runconfig_mod.RunConfigError as exc:
        return {"ok": False, **result, "errors": [str(exc)]}
    settings_mod.remember_train_dir(values.get("train_dir"))
    runs_mod.create_run(name, mode, values, result["command"], target=target)

    env_extra: dict[str, str] = {}
    for key in SECRET_KEYS:
        val = values.get(key)
        if val:
            env_extra["WANDB_API_KEY" if key == "wandb_api_key" else key.upper()] = str(val)

    job = Job(
        name=name,
        mode=mode,
        run_dir=str(target),
        command=result["command"],
        env_extra=env_extra,
    )
    RUNNER.enqueue(job)
    return {"ok": True, "run": name, "run_config": saved, **result}


@app.post("/api/stop")
def api_stop() -> dict[str, Any]:
    return RUNNER.stop()


@app.post("/api/unload")
def api_unload() -> dict[str, Any]:
    """Free the VRAM this side holds.

    Nothing stays resident between runs here: the models live in the process
    of the active job, so unloading them means ending that job and its queue.
    """
    return RUNNER.stop()


@app.get("/api/job")
def api_job() -> dict[str, Any]:
    return RUNNER.status()


@app.get("/api/events")
def api_events() -> StreamingResponse:
    q = RUNNER.subscribe()

    def gen():
        try:
            yield "retry: 2000\n\n"
            quiet = 0
            # The stream has to end itself when the server is closing: one that
            # is still open is cut off, with a traceback, after a wait.
            while not app.state.closing():
                try:
                    event = q.get(timeout=0.5)
                except queue.Empty:
                    quiet += 1
                    if quiet % 10 == 0:
                        yield ": keepalive\n\n"
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            RUNNER.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sync_run_state(job: dict[str, Any]) -> None:
    name = job.get("name")
    if not name:
        return
    if job.get("kind") == "tool":
        return  # tool jobs have no run folder under runs/
    try:
        runs_mod.update_run(
            name,
            target=Path(job["run_dir"]) if job.get("run_dir") else None,
            state=job.get("state"),
            exit_code=job.get("exit_code"),
            started_at=job.get("started_at"),
            finished_at=job.get("finished_at"),
        )
    except runs_mod.RunError:
        pass


# Keep run.json in step with the job state even with no browser connected.
RUNNER.on_state = _sync_run_state


# ---------------------------------------------------------------- runs


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    return {"runs": runs_mod.list_runs()}


@app.get("/api/runs/{name}")
def api_run(name: str) -> dict[str, Any]:
    try:
        data = runs_mod.read_run(name)
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc
    data["log_tail"] = runs_mod.read_log(name, tail=300)
    data["samples"] = runs_mod.list_samples(name)
    # A snapshot from before the dataset became a single folder still has to
    # refill the form. run.json itself is left exactly as it was written.
    values, notes = presets_mod.migrate_values(data.get("values") or {})
    data["values"] = values
    data["value_notes"] = notes
    return data


@app.get("/api/runs/{name}/metrics")
def api_run_metrics(name: str, limit: int = Query(2000, ge=1, le=100000)) -> dict[str, Any]:
    try:
        return {"metrics": runs_mod.read_metrics(name, limit=limit)}
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/runs/{name}/samples")
def api_run_samples(name: str) -> dict[str, Any]:
    try:
        return {"samples": runs_mod.list_samples(name)}
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/runs/{name}/epochs")
def api_run_epochs(name: str) -> dict[str, Any]:
    try:
        return runs_mod.epochs_for(name)
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/runs/{name}/continue")
def api_run_continue(name: str) -> dict[str, Any]:
    try:
        return runs_mod.continue_plan(name)
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/runs/{name}/samples/{rel:path}")
def api_run_sample_file(name: str, rel: str) -> FileResponse:
    try:
        return FileResponse(runs_mod.sample_path(name, rel))
    except runs_mod.RunError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/runs/{name}")
def api_run_delete(name: str) -> dict[str, Any]:
    active = RUNNER.status()["active"]
    if active and active.get("name") == name:
        raise HTTPException(409, "cannot delete the run that is currently training")
    try:
        return runs_mod.delete_run(name)
    except runs_mod.RunError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------------------------------------------------------------- tools

# The literal paths are declared before the ``{tool_id}`` ones so a tool whose
# id matches a literal segment cannot shadow them.


@app.get("/api/tools")
def api_tools() -> dict[str, Any]:
    return {
        "tools": tools_mod.tools_summary(),
        "packages": {
            "tensorboard": tools_mod.has_module("tensorboard"),
        },
    }


def _tool_error(exc: tools_mod.ToolError) -> HTTPException:
    return HTTPException(400, str(exc))


@app.post("/api/tools/dataset_check")
def api_tool_dataset_check(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return tools_mod.dataset_check(payload.get("values") or {})
    except tools_mod.ToolError as exc:
        raise _tool_error(exc) from exc


@app.post("/api/tools/lora_inspect")
def api_tool_lora_inspect(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return tools_mod.inspect_lora(payload.get("model"))
    except tools_mod.ToolError as exc:
        raise _tool_error(exc) from exc


@app.get("/api/tools/tensorboard")
def api_tool_tb_status() -> dict[str, Any]:
    status = tools_mod.TB.status()
    status["installed"] = tools_mod.has_module("tensorboard")
    return status


@app.post("/api/tools/tensorboard/start")
def api_tool_tb_start(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return tools_mod.TB.start(payload.get("logdir"))
    except tools_mod.ToolError as exc:
        raise _tool_error(exc) from exc


@app.post("/api/tools/tensorboard/stop")
def api_tool_tb_stop() -> dict[str, Any]:
    return tools_mod.TB.stop()


@app.post("/api/tools/stop")
def api_tool_stop() -> dict[str, Any]:
    """Stop the active job only when it is a tool, never a training run."""
    active = RUNNER.status()["active"]
    if not active or active.get("kind") != "tool":
        return {"stopped": False, "reason": "no tool is running"}
    return RUNNER.stop()


@app.post("/api/tools/{tool_id}/preview")
def api_tool_preview(tool_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    if tool_id not in tools_mod.TOOLS:
        raise HTTPException(404, f"unknown tool: {tool_id}")
    return tools_mod.build_command(tool_id, payload.get("values") or {})


@app.post("/api/tools/{tool_id}/run")
def api_tool_run(tool_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    spec = tools_mod.TOOLS.get(tool_id)
    if spec is None:
        raise HTTPException(404, f"unknown tool: {tool_id}")
    result = tools_mod.build_command(tool_id, payload.get("values") or {})
    if result["errors"]:
        return {"ok": False, **result}
    job = Job(
        name=tool_id,
        mode=spec.title,
        kind="tool",
        run_dir=str(tools_mod.tool_run_dir(tool_id)),
        command=result["command"],
    )
    RUNNER.enqueue(job)
    return {"ok": True, "tool": tool_id, **result, "job": RUNNER.status()}


@app.on_event("shutdown")
def _stop_side_processes() -> None:
    tools_mod.TB.stop()


# ---------------------------------------------------------------- static

class _FreshStatic(StaticFiles):
    """The web files, sent with Cache-Control: no-cache.

    Without it the browser reuses a stale app.js or style.css after an
    update until a hard refresh. no-cache still lets it keep the file and
    revalidate it (a 304 when unchanged), so a reload costs almost nothing.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


WEB_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", _FreshStatic(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    from .launcher import main as launch

    launch(app, HOST, PORT)


if __name__ == "__main__":
    main()
