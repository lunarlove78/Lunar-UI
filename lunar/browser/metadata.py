"""Read one image file's generation metadata, whoever wrote it.

:func:`read` returns a flat, normalised dict. The ``params`` entry is
deliberately in the exact key shape :func:`lunar.engine.infotext.parse` returns
(``prompt``, ``negative_prompt``, ``steps``, ``cfg_scale``, ``seed``,
``sampler``, ``scheduler``, ``width``, ``height``, ``model``), so the UI can
hand it straight to the same "send to txt2img" path it already uses for PNG
Info, no matter which tool produced the image.

Nothing here decodes pixels: ``Image.open`` reads the header, ``.info`` and
``getexif()`` are metadata only, and the file is closed straight away. One
8000x8000 PNG costs the same as an 8x8 one.

Supported writers, in the order they are tried:

* ``a1111``   -- A1111, Forge, Lunar, and anything else writing an infotext.
* ``comfyui`` -- the ``prompt`` node graph, walked back from the sampler.
* ``novelai`` -- the ``Comment`` JSON blob.
* ``invokeai``-- ``invokeai_metadata``, with the older ``sd-metadata`` fallback.
* ``swarmui`` -- ``parameters`` JSON carrying ``sui_image_params``.
* ``fooocus`` -- ``parameters`` JSON in Fooocus' own key names.
* ``none``    -- a readable image with nothing we recognise.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.log import get_logger
from ..server import image_info as image_info_module

log = get_logger(__name__)

#: File extensions the browser indexes. Video and animation are out of scope.
SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

#: One raw metadata value is truncated to this many characters. A ComfyUI
#: workflow can be megabytes; the detail view only ever shows the head of it.
MAX_RAW = 64 * 1024

#: A sidecar .txt bigger than this is not a tag file, it is a document.
MAX_SIDECAR = 64 * 1024

#: Container bookkeeping: never interesting as "raw metadata".
_SKIP_RAW = frozenset(
    {
        "icc_profile",
        "exif",
        "jfif",
        "jfif_version",
        "jfif_unit",
        "jfif_density",
        "dpi",
        "adobe",
        "adobe_transform",
        "photoshop",
        "progression",
        "progressive",
        "transparency",
        "gamma",
        "chromaticity",
        "srgb",
        "aspect",
        "interlace",
        "compression",
        "bits",
        "loop",
        "duration",
        "background",
    }
)


def _blank() -> dict[str, Any]:
    return {
        "source": "none",
        "prompt": None,
        "negative": None,
        "model": None,
        "sampler": None,
        "scheduler": None,
        "steps": None,
        "cfg": None,
        "seed": None,
        "width": None,
        "height": None,
        "format": None,
        "params": None,
        "infotext": None,
        "raw": {},
        "tags": None,
    }


def _as_int(value: Any) -> int | None:
    try:
        if isinstance(value, bool):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        if isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    return text or None


def _loads(value: Any) -> Any:
    """JSON, or None. Never raises: any writer may have written garbage."""
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8", "replace")
        except Exception:  # pragma: no cover - defensive
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return None
    return parsed


# ---------------------------------------------------------------------------
# the public entry point
# ---------------------------------------------------------------------------
def read(path: str | Path) -> dict[str, Any]:
    """Describe one image file. Never raises for a bad or odd image."""
    from PIL import Image

    path = Path(path)
    out = _blank()

    info: dict[str, Any] = {}
    exif_comment = ""
    try:
        with Image.open(path) as img:
            out["width"] = img.width
            out["height"] = img.height
            out["format"] = (img.format or "").upper() or None
            info = dict(img.info)
            text, used = image_info_module.extract_infotext(img)
            # SwarmUI and Fooocus also use the ``parameters`` chunk, but write
            # JSON into it. An infotext is never JSON, so this is the cheapest
            # way to hand those two on to their own readers.
            if text and isinstance(_loads(text), dict):
                text = ""
            if text:
                out["infotext"] = text
                out["source"] = "a1111"
                out["params"] = _parse_infotext(text)
                _from_params(out, out["params"])
                exif_comment = text if used == "exif" else ""
    except Exception as exc:
        log.debug("browser: cannot read %s: %s", path, exc)
        return out

    out["raw"] = _raw(info, exif_comment)

    if out["source"] == "none":
        _detect(out, info)

    # A missing Size in the infotext is normal; the container always knows.
    if out["params"] is not None:
        out["params"].setdefault("width", out["width"])
        out["params"].setdefault("height", out["height"])

    out["tags"] = _sidecar(path)
    return out


def _parse_infotext(text: str) -> dict[str, Any] | None:
    from ..engine import infotext as infotext_module

    try:
        parsed = infotext_module.parse(text)
    except Exception as exc:  # pragma: no cover - a parse must never break a scan
        log.warning("browser: infotext parse failed: %s", exc)
        return None
    return parsed or None


def _from_params(out: dict[str, Any], params: dict[str, Any] | None) -> None:
    """Copy the handful of columns the index filters and sorts on."""
    if not params:
        return
    out["prompt"] = _text(params.get("prompt"))
    out["negative"] = _text(params.get("negative_prompt"))
    out["model"] = _text(params.get("model"))
    out["sampler"] = _text(params.get("sampler"))
    out["scheduler"] = _text(params.get("scheduler"))
    out["steps"] = _as_int(params.get("steps"))
    out["cfg"] = _as_float(params.get("cfg_scale"))
    out["seed"] = _as_int(params.get("seed"))
    if params.get("width"):
        out["width"] = _as_int(params.get("width")) or out["width"]
    if params.get("height"):
        out["height"] = _as_int(params.get("height")) or out["height"]


def _params_from(out: dict[str, Any]) -> dict[str, Any]:
    """Build a ``parse()``-shaped dict from the normalised columns."""
    params: dict[str, Any] = {
        "prompt": out["prompt"] or "",
        "negative_prompt": out["negative"] or "",
        "extra": {},
    }
    for source, target in (
        ("steps", "steps"),
        ("cfg", "cfg_scale"),
        ("seed", "seed"),
        ("sampler", "sampler"),
        ("scheduler", "scheduler"),
        ("model", "model"),
        ("width", "width"),
        ("height", "height"),
    ):
        value = out.get(source)
        if value is not None and value != "":
            params[target] = value
    return params


def _raw(info: dict[str, Any], exif_comment: str) -> dict[str, str]:
    raw: dict[str, str] = {}
    for key, value in info.items():
        name = str(key)
        if name.lower() in _SKIP_RAW:
            continue
        if isinstance(value, (bytes, bytearray)):
            try:
                value = bytes(value).decode("utf-8", "replace")
            except Exception:  # pragma: no cover - defensive
                continue
        elif not isinstance(value, str):
            value = str(value)
        raw[name] = value[:MAX_RAW]
    if exif_comment:
        raw.setdefault("UserComment", exif_comment[:MAX_RAW])
    return raw


def _sidecar(path: Path) -> str | None:
    """The Tagger's ``image.txt`` next to the image, when there is one."""
    sidecar = path.with_suffix(".txt")
    try:
        if not sidecar.is_file() or sidecar.stat().st_size > MAX_SIDECAR:
            return None
        return sidecar.read_text(encoding="utf-8", errors="replace").strip() or None
    except OSError:
        return None


# ---------------------------------------------------------------------------
# the non-A1111 writers
# ---------------------------------------------------------------------------
def _detect(out: dict[str, Any], info: dict[str, Any]) -> None:
    """Try each known writer in turn. The first that fills anything wins."""
    for reader in (
        _read_invokeai,
        _read_novelai,
        _read_swarmui,
        _read_fooocus,
        _read_comfyui,
    ):
        try:
            source = reader(out, info)
        except Exception as exc:  # pragma: no cover - tolerate any writer
            log.debug("browser: %s failed: %s", reader.__name__, exc)
            continue
        if source:
            out["source"] = source
            out["params"] = _params_from(out)
            return


def _read_novelai(out: dict[str, Any], info: dict[str, Any]) -> str | None:
    comment = _loads(info.get("Comment") or info.get("comment"))
    software = str(info.get("Software") or "")
    if not isinstance(comment, dict):
        return None
    if "NovelAI" not in software and not {"uc", "sampler"} & set(comment):
        return None
    out["prompt"] = _text(comment.get("prompt")) or _text(info.get("Description"))
    out["negative"] = _text(comment.get("uc"))
    out["steps"] = _as_int(comment.get("steps"))
    out["cfg"] = _as_float(comment.get("scale"))
    out["seed"] = _as_int(comment.get("seed"))
    out["sampler"] = _text(comment.get("sampler"))
    out["scheduler"] = _text(comment.get("noise_schedule"))
    out["model"] = _text(software) or "NovelAI"
    return "novelai"


def _read_invokeai(out: dict[str, Any], info: dict[str, Any]) -> str | None:
    data = _loads(info.get("invokeai_metadata"))
    if isinstance(data, dict):
        out["prompt"] = _text(data.get("positive_prompt"))
        out["negative"] = _text(data.get("negative_prompt"))
        model = data.get("model")
        if isinstance(model, dict):
            out["model"] = _text(model.get("name") or model.get("model_name"))
        else:
            out["model"] = _text(model)
        out["seed"] = _as_int(data.get("seed"))
        out["steps"] = _as_int(data.get("steps"))
        out["cfg"] = _as_float(data.get("cfg_scale"))
        out["scheduler"] = _text(data.get("scheduler"))
        out["width"] = _as_int(data.get("width")) or out["width"]
        out["height"] = _as_int(data.get("height")) or out["height"]
        return "invokeai"

    # Pre-3.0 InvokeAI: sd-metadata JSON, or a bare Dream command line.
    legacy = _loads(info.get("sd-metadata"))
    if isinstance(legacy, dict):
        image = legacy.get("image") if isinstance(legacy.get("image"), dict) else {}
        prompt = image.get("prompt")
        if isinstance(prompt, list) and prompt:
            first = prompt[0] if isinstance(prompt[0], dict) else {}
            out["prompt"] = _text(first.get("prompt"))
        else:
            out["prompt"] = _text(prompt)
        out["model"] = _text(legacy.get("model_weights") or legacy.get("model"))
        out["seed"] = _as_int(image.get("seed"))
        out["steps"] = _as_int(image.get("steps"))
        out["cfg"] = _as_float(image.get("cfg_scale"))
        out["sampler"] = _text(image.get("sampler"))
        out["width"] = _as_int(image.get("width")) or out["width"]
        out["height"] = _as_int(image.get("height")) or out["height"]
        return "invokeai"

    dream = _text(info.get("Dream"))
    if dream:
        out["prompt"] = dream
        return "invokeai"
    return None


def _read_swarmui(out: dict[str, Any], info: dict[str, Any]) -> str | None:
    data = _loads(info.get("parameters") or info.get("sui_image_params"))
    if not isinstance(data, dict):
        return None
    params = data.get("sui_image_params")
    if not isinstance(params, dict):
        if "sui_image_params" not in data:
            return None
        params = {}
    out["prompt"] = _text(params.get("prompt"))
    out["negative"] = _text(params.get("negativeprompt"))
    out["model"] = _text(params.get("model"))
    out["steps"] = _as_int(params.get("steps"))
    out["cfg"] = _as_float(params.get("cfgscale"))
    out["seed"] = _as_int(params.get("seed"))
    out["sampler"] = _text(params.get("sampler"))
    out["scheduler"] = _text(params.get("scheduler"))
    out["width"] = _as_int(params.get("width")) or out["width"]
    out["height"] = _as_int(params.get("height")) or out["height"]
    return "swarmui"


def _read_fooocus(out: dict[str, Any], info: dict[str, Any]) -> str | None:
    data = _loads(info.get("parameters") or info.get("fooocus_scheme"))
    if not isinstance(data, dict):
        return None
    marker = {"fooocus_scheme", "base_model", "full_prompt", "styles"} & set(data)
    if not marker and str(data.get("version", "")).lower().find("fooocus") < 0:
        return None
    out["prompt"] = _text(data.get("prompt"))
    out["negative"] = _text(data.get("negative_prompt"))
    out["model"] = _text(data.get("base_model") or data.get("base_model_name"))
    out["steps"] = _as_int(data.get("steps"))
    out["cfg"] = _as_float(data.get("guidance_scale") or data.get("cfg"))
    out["seed"] = _as_int(data.get("seed"))
    out["sampler"] = _text(data.get("sampler"))
    out["scheduler"] = _text(data.get("scheduler"))
    return "fooocus"


# -- ComfyUI ----------------------------------------------------------------
#: Node class names that sample, and where their prompts hang.
_SAMPLER_CLASSES = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "KSampler (Efficient)",
)

#: Node classes carrying the text we want, and the input that holds it.
_TEXT_INPUTS = ("text", "text_g", "prompt", "populated_text")

#: How far a link is followed through reroutes and conditioning wrappers.
_MAX_DEPTH = 12


def _read_comfyui(out: dict[str, Any], info: dict[str, Any]) -> str | None:
    graph = _loads(info.get("prompt"))
    if not isinstance(graph, dict) or not graph:
        graph = None
    if graph is None:
        workflow = _loads(info.get("workflow"))
        if not isinstance(workflow, dict):
            return None
        # A saved workflow has no resolved inputs; name it and stop.
        return "comfyui"

    nodes = {
        str(key): value for key, value in graph.items() if isinstance(value, dict)
    }
    if not nodes:
        return "comfyui"

    sampler_id = None
    for node_id, node in nodes.items():
        class_type = str(node.get("class_type") or "")
        if class_type in _SAMPLER_CLASSES or class_type.startswith("KSampler"):
            sampler_id = node_id
            break
    if sampler_id is None:
        return "comfyui"

    inputs = nodes[sampler_id].get("inputs")
    inputs = inputs if isinstance(inputs, dict) else {}

    out["steps"] = _as_int(inputs.get("steps"))
    out["cfg"] = _as_float(inputs.get("cfg"))
    out["seed"] = _as_int(inputs.get("seed"))
    if out["seed"] is None:
        out["seed"] = _as_int(inputs.get("noise_seed"))
    out["sampler"] = _text(inputs.get("sampler_name"))
    out["scheduler"] = _text(inputs.get("scheduler"))
    out["prompt"] = _walk_text(nodes, inputs.get("positive"), 0)
    out["negative"] = _walk_text(nodes, inputs.get("negative"), 0)
    out["model"] = _walk_model(nodes)
    return "comfyui"


def _link(value: Any) -> str | None:
    """A Comfy input is either a literal or ``[node_id, slot]``."""
    if isinstance(value, (list, tuple)) and value:
        return str(value[0])
    return None


def _walk_text(nodes: dict[str, Any], value: Any, depth: int) -> str | None:
    """Follow a conditioning link back to the text that produced it."""
    if depth > _MAX_DEPTH:
        return None
    node_id = _link(value)
    if node_id is None or node_id not in nodes:
        return _text(value) if isinstance(value, str) else None
    inputs = nodes[node_id].get("inputs")
    inputs = inputs if isinstance(inputs, dict) else {}
    for name in _TEXT_INPUTS:
        if name in inputs:
            candidate = inputs[name]
            if isinstance(candidate, str):
                return _text(candidate)
            found = _walk_text(nodes, candidate, depth + 1)
            if found:
                return found
    # Not a text node: try whatever conditioning it wraps.
    for name in ("conditioning", "conditioning_1", "positive", "negative", "input"):
        if name in inputs:
            found = _walk_text(nodes, inputs[name], depth + 1)
            if found:
                return found
    for candidate in inputs.values():
        if _link(candidate) is not None:
            found = _walk_text(nodes, candidate, depth + 1)
            if found:
                return found
    return None


def _walk_model(nodes: dict[str, Any]) -> str | None:
    for node in nodes.values():
        class_type = str(node.get("class_type") or "")
        if "Checkpoint" not in class_type and "UNETLoader" not in class_type:
            continue
        inputs = node.get("inputs")
        inputs = inputs if isinstance(inputs, dict) else {}
        for name in ("ckpt_name", "unet_name", "model_name"):
            found = _text(inputs.get(name))
            if found:
                return found
    return None
