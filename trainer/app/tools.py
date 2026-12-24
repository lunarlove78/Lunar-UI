"""Dataset and LoRA tools.

Three kinds of work live here:

* **Command builders** for the sd-scripts helpers that have to run as a
  subprocess (LoRA extract / merge / resize, the Anima to ComfyUI
  converter). ``build_command`` returns the argv list; ``server.py`` hands
  it to the same :mod:`app.runner` the trainer uses, so a tool and a
  training run never execute at once; the runner queues whichever came
  second. Every flag below was taken from the real script's ``--help`` in
  this checkout.
* **Pure-Python tools** that are fast enough to answer inside the request:
  the dataset check and the LoRA metadata reader. The dataset check is a
  thin wrapper over :mod:`app.dataset`, the same resolver and stats the
  Dataset preview uses, so the two can never disagree.
* **TensorBoard**, a long-lived side process with its own start/stop.

No tool here reads or writes a caption, and none of them produces an image.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import struct
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .dataset import dataset_stats

ROOT = Path(__file__).resolve().parent.parent
SD_SCRIPTS = ROOT / "sd-scripts"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
CACHE = ROOT / "cache"
TOOL_RUNS = CACHE / "tools"

TENSORBOARD_PORT = 6006


class ToolError(Exception):
    pass


# ---------------------------------------------------------------- field schema


@dataclass
class Field:
    """One control in a tool panel.

    ``type`` uses the same vocabulary as the training schema so the UI can
    render tool fields with the controls it already has.
    """

    key: str
    type: str = "str"
    label: str = ""
    help: str = ""
    default: Any = None
    choices: list[Any] | None = None
    free_text: bool = False
    required: bool = False

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["choices"]:
            d.pop("choices")
        return d


@dataclass
class ToolSpec:
    id: str
    title: str
    blurb: str
    kind: str  # "job" (subprocess through the runner) or "panel" (in-request)
    fields: list[Field] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "blurb": self.blurb,
            "kind": self.kind,
            "fields": [f.public() for f in self.fields],
        }


PRECISION = [None, "float", "fp16", "bf16"]


TOOLS: dict[str, ToolSpec] = {
    "dataset_check": ToolSpec(
        id="dataset_check",
        title="Dataset check",
        blurb="Counts, sizes, missing captions, steps per epoch and bucket sizes.",
        kind="panel",
        fields=[
            Field("train_dir", "path", "Train folder",
                  help="Leave empty to check the folder in the form."),
            Field("num_repeats", "int", "Repeats",
                  help="Empty takes the value from the form. A subfolder with a "
                       "numeric prefix uses its own number."),
            Field("batch_size", "int", "Batch size",
                  help="Empty takes the value from the form."),
            Field("resolution", "str", "Resolution",
                  help="Empty takes the value from the form."),
            Field("caption_extension", "str", "Caption extension",
                  help="Empty takes the value from the form."),
        ],
    ),
    "lora_extract": ToolSpec(
        id="lora_extract",
        title="Extract LoRA",
        blurb="Make a LoRA from the difference between two SDXL checkpoints.",
        kind="job",
        fields=[
            Field("model_org", "path", "Original model", required=True,
                  help="The checkpoint the tuned one started from."),
            Field("model_tuned", "path", "Tuned model", required=True,
                  help="The LoRA is the difference from original to tuned."),
            Field("save_to", "path", "Save to", required=True,
                  help="Destination .safetensors file."),
            Field("dim", "int", "Rank", default=4,
                  help="Rank of the LoRA that comes out."),
            Field("conv_dim", "int", "Conv rank",
                  help="Rank for Conv2d 3x3. Leave empty to skip them."),
            Field("device", "str", "Device", default="cuda",
                  help="Where the decomposition runs. cpu works and is slow."),
            Field("save_precision", "choice", "Save precision", default=None,
                  choices=PRECISION, help="Precision of the written file."),
            Field("load_precision", "choice", "Load precision", default=None,
                  choices=PRECISION, help="Empty keeps whatever the files hold."),
            Field("clamp_quantile", "float", "Clamp quantile", default=0.99,
                  help="Outlier values above this quantile are clamped."),
            Field("min_diff", "float", "Minimum difference", default=0.01,
                  help="Layers that differ by less than this are skipped."),
            Field("load_original_model_to", "str", "Load original to", default="cpu",
                  help="cpu or cuda. cpu needs less VRAM."),
            Field("load_tuned_model_to", "str", "Load tuned to", default="cpu",
                  help="cpu or cuda. cpu needs less VRAM."),
            Field("no_metadata", "bool", "Skip modelspec metadata", default=False,
                  help="The minimum LoRA metadata is written either way."),
        ],
    ),
    "lora_merge": ToolSpec(
        id="lora_merge",
        title="Merge LoRA",
        blurb="Merge LoRAs into one LoRA, or bake them into an SDXL checkpoint.",
        kind="job",
        fields=[
            Field("loras", "loras", "LoRAs", required=True,
                  help="Paste a path into a row (quoted or not) or Browse for the file. "
                       "Pasting several paths adds a row for each. "
                       "Each LoRA has its own strength; empty means 1."),
            Field("sd_model", "path", "Base checkpoint",
                  help="Optional. Empty merges the LoRAs into one LoRA; set it to "
                       "bake them into this checkpoint."),
            Field("vpred", "bool", "V-pred checkpoint", default=False,
                  help="Keeps the v_pred / ztsnr markers ComfyUI and Forge read and "
                       "writes prediction_type: v. A plain merge drops both."),
            Field("save_to", "path", "Save to", required=True,
                  help="Destination .safetensors file."),
            Field("precision", "choice", "Merge precision", default="float",
                  choices=["float", "fp16", "bf16"],
                  help="Precision of the arithmetic. float is recommended."),
            Field("save_precision", "choice", "Save precision", default=None,
                  choices=PRECISION,
                  help="Empty saves at the merge precision (fp16 for a v-pred "
                       "checkpoint)."),
            Field("concat", "bool", "Concatenate instead of merge", default=False,
                  help="LoRAs only. The output rank becomes the sum of the input ranks."),
            Field("shuffle", "bool", "Shuffle weights", default=False,
                  help="LoRAs only. Shuffles the LoRA weights before merging."),
            Field("no_metadata", "bool", "Skip modelspec metadata", default=False,
                  help="The minimum LoRA metadata is written either way."),
        ],
    ),
    "lora_resize": ToolSpec(
        id="lora_resize",
        title="Resize LoRA",
        blurb="Rebuild a LoRA at a smaller rank.",
        kind="job",
        fields=[
            Field("model", "path", "LoRA file", required=True,
                  help="The LoRA to rebuild."),
            Field("save_to", "path", "Save to", required=True,
                  help="Destination file for the resized LoRA."),
            Field("new_rank", "int", "New rank", default=4,
                  help="Rank of the output. Smaller means a smaller file."),
            Field("new_conv_rank", "int", "New conv rank",
                  help="Leave empty to use the new rank."),
            Field("save_precision", "choice", "Save precision", default=None,
                  choices=PRECISION, help="Empty writes float."),
            Field("device", "str", "Device", default="cuda",
                  help="Where the decomposition runs. cpu works and is slow."),
            Field("dynamic_method", "choice", "Dynamic method", default=None,
                  choices=[None, "sv_ratio", "sv_fro", "sv_cumulative"],
                  help="New rank becomes an upper limit when this is set."),
            Field("dynamic_param", "float", "Dynamic parameter",
                  help="Target for the dynamic method above."),
            Field("verbose", "bool", "Verbose", default=True,
                  help="Print what each layer was reduced to."),
        ],
    ),
    "lora_inspect": ToolSpec(
        id="lora_inspect",
        title="Inspect LoRA",
        blurb="Rank, alpha, module count and training metadata from the file.",
        kind="panel",
        fields=[
            Field("model", "path", "LoRA file", required=True,
                  help="Nothing is loaded onto the GPU; only the file header is read."),
        ],
    ),
    "anima_comfy": ToolSpec(
        id="anima_comfy",
        title="Anima LoRA to ComfyUI",
        blurb="Convert an Anima LoRA between sd-scripts and ComfyUI layouts.",
        kind="job",
        fields=[
            Field("src_path", "path", "Source LoRA", required=True,
                  help="An Anima LoRA in sd-scripts layout, or ComfyUI with the box below on."),
            Field("dst_path", "path", "Save to", required=True,
                  help="Destination file for the converted LoRA."),
            Field("reverse", "bool", "ComfyUI back to sd-scripts", default=False,
                  help="Only works on LoRAs this tool converted."),
        ],
    ),
    "tensorboard": ToolSpec(
        id="tensorboard",
        title="TensorBoard",
        blurb="Serve the training logs on loopback.",
        kind="panel",
        fields=[
            Field("logdir", "path", "Log folder", default="",
                  help="A run folder's logs, or the whole runs folder."),
        ],
    ),
}


def tools_summary() -> list[dict[str, Any]]:
    return [t.public() for t in TOOLS.values()]


# ---------------------------------------------------------------- helpers


def _num(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _int(val: Any) -> int | None:
    n = _num(val)
    return None if n is None else int(n)


def _text(val: Any) -> str:
    return "" if val is None else str(val).strip()


# ---------------------------------------------------------------- commands


def _script(rel: str) -> Path:
    p = SD_SCRIPTS / rel
    if not p.is_file():
        raise ToolError(f"{rel} is missing from sd-scripts. Run install.bat.")
    return p


@lru_cache(maxsize=16)
def has_module(name: str) -> bool:
    """Is ``name`` importable by the venv python?

    Memoised: it costs an interpreter start, and the venv does not change
    while the server is up.
    """
    if not VENV_PYTHON.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(VENV_PYTHON), "-c", f"import {name}"],
            capture_output=True, text=True, timeout=120, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        return False
    return proc.returncode == 0


def _opt(out: list[str], flag: str, value: Any) -> None:
    if value is None or str(value).strip() == "":
        return
    out.extend([flag, str(value)])


def _flag(out: list[str], flag: str, value: Any) -> None:
    if value:
        out.append(flag)


def _require(values: dict[str, Any], spec: ToolSpec, errors: list[str]) -> None:
    for f in spec.fields:
        if f.required and _text(values.get(f.key)) == "":
            errors.append(f"{f.label or f.key} is required.")


def _must_exist(values: dict[str, Any], keys: tuple[str, ...], errors: list[str],
                spec: ToolSpec, want_dir: bool = False) -> None:
    labels = {f.key: (f.label or f.key) for f in spec.fields}
    for key in keys:
        raw = _text(values.get(key))
        if not raw:
            continue
        p = Path(raw)
        ok = p.is_dir() if want_dir else p.exists()
        if not ok:
            what = "folder" if want_dir else "path"
            errors.append(f"{labels.get(key, key)}: {what} does not exist: {raw}")


def _path(val: Any) -> str:
    """A pasted path: whitespace and one pair of surrounding quotes removed."""
    s = _text(val)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    return s


def _lora_rows(val: Any) -> list[tuple[str, Any]]:
    """The LoRA list as (path, strength) pairs; blank rows are dropped."""
    rows: list[tuple[str, Any]] = []
    if isinstance(val, list):
        for item in val:
            if isinstance(item, dict):
                path = _path(item.get("path"))
                if path:
                    rows.append((path, item.get("strength")))
    return rows


def _lora_merge(v: dict[str, Any], spec: ToolSpec, cmd: list[str],
                errors: list[str], warnings: list[str]) -> None:
    rows = _lora_rows(v.get("loras"))
    if not rows and not any(e.startswith("LoRAs") for e in errors):
        errors.append("LoRAs is required.")
    _must_exist(v, ("sd_model",), errors, spec)

    base = _text(v.get("sd_model"))
    save_to = _text(v.get("save_to"))
    vpred = bool(v.get("vpred"))
    if save_to and not save_to.lower().endswith(".safetensors"):
        errors.append("Save to must end in .safetensors.")
    if base and save_to and Path(base).resolve() == Path(save_to).resolve():
        errors.append("Save to must be a different file from the checkpoint.")
    elif save_to and Path(save_to).exists():
        warnings.append("Save to already exists and will be overwritten.")

    ratios: list[str] = []
    for path, strength in rows:
        name = Path(path).name
        if not Path(path).is_file():
            errors.append(f"LoRA file does not exist: {path}")
        s = 1.0 if strength is None or _text(strength) == "" else _num(strength)
        if s is None:
            errors.append(f"{name}: strength must be a number.")
        else:
            ratios.append(f"{s:g}")
            if s == 0:
                warnings.append(f"{name} is at strength 0 and changes nothing.")

    if not base:
        if vpred:
            warnings.append("V-pred only applies when baking into a checkpoint; "
                            "it is ignored when merging LoRAs together.")
        if len(rows) == 1:
            warnings.append("Only one LoRA and no checkpoint: the output is that "
                            "LoRA rescaled by its strength.")
    else:
        if v.get("concat") or v.get("shuffle"):
            warnings.append("Concatenate and shuffle only apply when merging "
                            "LoRAs together, not into a checkpoint.")
        p = Path(base)
        keys: set[str] = set()
        if p.is_file() and p.suffix.lower() == ".safetensors":
            try:
                keys = set(_safetensors_header(p))
            except (ToolError, OSError):
                keys = set()
        if keys and vpred and "v_pred" not in keys:
            warnings.append("The checkpoint has no v_pred marker, so it may not be "
                            "v-pred. The output is marked v-pred either way.")
        if keys and not vpred and "v_pred" in keys:
            warnings.append("The checkpoint is marked v-pred. Turn on V-pred "
                            "checkpoint, or the output loses the marker.")

    script = _script("networks/sdxl_merge_lora.py")
    use_vpred = vpred and bool(base)
    if use_vpred:
        if v.get("no_metadata"):
            warnings.append("Skip modelspec metadata is ignored for a v-pred "
                            "checkpoint: the metadata is what marks it v-pred.")
        cmd.append(str(ROOT / "app" / "vpred_merge.py"))
    else:
        cmd.append(str(script))
    _opt(cmd, "--sd_model", base)
    _opt(cmd, "--save_to", save_to)
    if rows:
        cmd.append("--models")
        cmd.extend(path for path, _ in rows)
        cmd.append("--ratios")
        cmd.extend(ratios)
    _opt(cmd, "--precision", _text(v.get("precision")))
    if use_vpred:
        _opt(cmd, "--save_precision", _text(v.get("save_precision")) or "fp16")
        return
    _opt(cmd, "--save_precision", _text(v.get("save_precision")))
    if not base:
        _flag(cmd, "--concat", v.get("concat"))
        _flag(cmd, "--shuffle", v.get("shuffle"))
    _flag(cmd, "--no_metadata", v.get("no_metadata"))


def build_command(tool_id: str, values: dict[str, Any]) -> dict[str, Any]:
    """Build one tool's argv. Returns command, errors and warnings."""
    spec = TOOLS.get(tool_id)
    if spec is None:
        return {"command": [], "errors": [f"Unknown tool: {tool_id}"], "warnings": []}
    if spec.kind != "job":
        return {"command": [], "errors": [f"{spec.title} does not run as a job."],
                "warnings": []}

    v = dict(values or {})
    for f in spec.fields:
        if f.type == "path" and v.get(f.key) is not None:
            v[f.key] = _path(v[f.key])
    errors: list[str] = []
    warnings: list[str] = []
    _require(v, spec, errors)

    cmd: list[str] = [str(VENV_PYTHON)]

    try:
        if tool_id == "lora_extract":
            _must_exist(v, ("model_org", "model_tuned"), errors, spec)
            cmd.append(str(_script("networks/extract_lora_from_models.py")))
            cmd.append("--sdxl")
            _opt(cmd, "--model_org", _text(v.get("model_org")))
            _opt(cmd, "--model_tuned", _text(v.get("model_tuned")))
            _opt(cmd, "--save_to", _text(v.get("save_to")))
            _opt(cmd, "--dim", _int(v.get("dim")))
            _opt(cmd, "--conv_dim", _int(v.get("conv_dim")))
            _opt(cmd, "--device", _text(v.get("device")))
            _opt(cmd, "--save_precision", _text(v.get("save_precision")))
            _opt(cmd, "--load_precision", _text(v.get("load_precision")))
            _opt(cmd, "--clamp_quantile", _num(v.get("clamp_quantile")))
            _opt(cmd, "--min_diff", _num(v.get("min_diff")))
            _opt(cmd, "--load_original_model_to", _text(v.get("load_original_model_to")))
            _opt(cmd, "--load_tuned_model_to", _text(v.get("load_tuned_model_to")))
            _flag(cmd, "--no_metadata", v.get("no_metadata"))

        elif tool_id == "lora_merge":
            _lora_merge(v, spec, cmd, errors, warnings)

        elif tool_id == "lora_resize":
            _must_exist(v, ("model",), errors, spec)
            method = _text(v.get("dynamic_method"))
            if method and _num(v.get("dynamic_param")) is None:
                errors.append("A dynamic method needs a dynamic parameter.")
            cmd.append(str(_script("networks/resize_lora.py")))
            _opt(cmd, "--model", _text(v.get("model")))
            _opt(cmd, "--save_to", _text(v.get("save_to")))
            _opt(cmd, "--new_rank", _int(v.get("new_rank")))
            _opt(cmd, "--new_conv_rank", _int(v.get("new_conv_rank")))
            _opt(cmd, "--save_precision", _text(v.get("save_precision")))
            _opt(cmd, "--device", _text(v.get("device")))
            _opt(cmd, "--dynamic_method", method)
            _opt(cmd, "--dynamic_param", _num(v.get("dynamic_param")))
            _flag(cmd, "--verbose", v.get("verbose"))

        elif tool_id == "anima_comfy":
            _must_exist(v, ("src_path",), errors, spec)
            cmd.append(str(_script("networks/convert_anima_lora_to_comfy.py")))
            _flag(cmd, "--reverse", v.get("reverse"))
            cmd.append(_text(v.get("src_path")))
            cmd.append(_text(v.get("dst_path")))

        else:  # pragma: no cover - guarded by spec.kind above
            errors.append(f"Unknown tool: {tool_id}")
    except ToolError as exc:
        errors.append(str(exc))

    if errors:
        cmd = []
    return {"command": cmd, "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------- dataset check


def dataset_check(values: dict[str, Any]) -> dict[str, Any]:
    """The Dataset check tool.

    Exactly the same resolver and stats the Dataset preview calls, with the
    aspect buckets added, so the panel and the preview can never report
    different numbers. ``values`` carries the tool's own fields merged over
    the form's, which the UI does before it posts.
    """
    return dataset_stats(values or {}, buckets=True)


# ---------------------------------------------------------------- LoRA metadata


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ToolError("File is too short to be a safetensors file.")
        (length,) = struct.unpack("<Q", raw)
        if length <= 0 or length > 200_000_000:
            raise ToolError("This does not look like a safetensors file.")
        body = fh.read(length)
    if len(body) != length:
        raise ToolError("The safetensors header is truncated.")
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ToolError("The safetensors header is not valid JSON.") from exc


def inspect_lora(model: Any) -> dict[str, Any]:
    """Read a LoRA's shape and training metadata straight from the file.

    Nothing is loaded onto a device: only the safetensors JSON header is read,
    so this answers inside the request even for a large file.
    """
    raw = _text(model)
    if not raw:
        raise ToolError("Choose a LoRA file.")
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ToolError(f"File does not exist: {raw}")
    if path.suffix.lower() != ".safetensors":
        raise ToolError("Only .safetensors files can be inspected.")

    header = _safetensors_header(path)
    meta = header.pop("__metadata__", {}) or {}

    ranks: dict[int, int] = {}
    alphas: dict[str, int] = {}
    modules: set[str] = set()
    dtypes: dict[str, int] = {}
    n_tensors = 0

    for key, info in header.items():
        if not isinstance(info, dict):
            continue
        n_tensors += 1
        dt = str(info.get("dtype", "?"))
        dtypes[dt] = dtypes.get(dt, 0) + 1
        shape = info.get("shape") or []
        if key.endswith(".alpha"):
            modules.add(key[: -len(".alpha")])
            continue
        if ".lora_down" in key or ".lora_A" in key:
            modules.add(re.split(r"\.lora_(?:down|A)", key)[0])
            if shape:
                ranks[int(shape[0])] = ranks.get(int(shape[0]), 0) + 1
        elif ".lora_up" in key or ".lora_B" in key:
            modules.add(re.split(r"\.lora_(?:up|B)", key)[0])
            if len(shape) > 1:
                ranks[int(shape[1])] = ranks.get(int(shape[1]), 0) + 1

    alpha_meta = meta.get("ss_network_alpha")
    if alpha_meta is not None:
        alphas[str(alpha_meta)] = len(modules)

    training = {k: v for k, v in meta.items() if k.startswith("ss_")}
    modelspec = {k: v for k, v in meta.items() if k.startswith("modelspec.")}

    return {
        "file": str(path),
        "size": path.stat().st_size,
        "tensors": n_tensors,
        "modules": len(modules),
        "ranks": [{"rank": r, "tensors": n} for r, n in sorted(ranks.items())],
        "alpha": None if alpha_meta is None else str(alpha_meta),
        "dim": meta.get("ss_network_dim"),
        "network_module": meta.get("ss_network_module"),
        "base_model": (
            meta.get("ss_sd_model_name")
            or modelspec.get("modelspec.architecture")
            or None
        ),
        "dtypes": [{"dtype": d, "tensors": n} for d, n in sorted(dtypes.items())],
        "training": training,
        "modelspec": modelspec,
    }


# ---------------------------------------------------------------- tensorboard


class TensorBoard:
    """One TensorBoard process, started and stopped from the Tools panel."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._logdir: str = ""
        self._port = TENSORBOARD_PORT

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive:
                self._proc = None
            return {
                "running": alive,
                "logdir": self._logdir if alive else "",
                "url": f"http://127.0.0.1:{self._port}/" if alive else "",
                "installed": None,
            }

    def start(self, logdir: Any) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {**self.status(), "started": False,
                        "message": "TensorBoard is already running."}
        from .paths import runs_root
        from .settings import current_train_dir
        target = _text(logdir) or str(runs_root(current_train_dir()))
        if not Path(target).is_dir():
            raise ToolError(f"Log folder does not exist: {target}")
        if not has_module("tensorboard"):
            raise ToolError(
                "tensorboard is not installed in the venv. Run install.bat "
                "again to add it."
            )
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
        try:
            proc = subprocess.Popen(
                [str(VENV_PYTHON), "-m", "tensorboard.main",
                 "--logdir", target, "--host", "127.0.0.1", "--port", str(self._port)],
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except OSError as exc:
            raise ToolError(f"Could not start TensorBoard: {exc}") from exc
        with self._lock:
            self._proc = proc
            self._logdir = target
        return {**self.status(), "started": True}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._logdir = ""
        if proc is None or proc.poll() is not None:
            return {"running": False, "stopped": False, "logdir": "", "url": ""}
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:  # pragma: no cover
            try:
                proc.kill()
            except OSError:
                pass
        return {"running": False, "stopped": True, "logdir": "", "url": ""}


TB = TensorBoard()
atexit.register(TB.stop)


def tool_run_dir(tool_id: str) -> Path:
    d = TOOL_RUNS / tool_id
    d.mkdir(parents=True, exist_ok=True)
    return d
