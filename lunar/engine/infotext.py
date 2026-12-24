"""A1111 "infotext": the parameter blob stored in every PNG.

Written into the PNG's ``parameters`` tEXt chunk, and read back by PNG Info,
by civitai, and by every other WebUI. The shape is fixed by convention:

    <prompt>
    Negative prompt: <negative>
    Steps: 20, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 7, ...

The third block is comma-separated ``Key: value`` pairs, except that some
values (``Lora hashes``, ``TI hashes``) are quoted and contain commas
themselves -- so it cannot be split naively, and the splitter below tracks
quotes.

:func:`parse` accepts what A1111 writes, what Forge writes, and what we write,
including the pre-1.7 style where the schedule was part of the sampler name
(``Sampler: DPM++ 2M Karras``).
"""

from __future__ import annotations

import re
from typing import Any

from .. import version
from ..core.log import get_logger
from . import samplers

log = get_logger(__name__)

NEGATIVE_MARKER = "Negative prompt:"

#: infotext key -> our field name. Order here is the order we write in.
FIELD_ORDER: tuple[tuple[str, str], ...] = (
    ("Steps", "steps"),
    ("Sampler", "sampler"),
    ("Schedule type", "scheduler"),
    ("CFG scale", "cfg_scale"),
    ("CFG rescale", "rescale_cfg"),
    ("Seed", "seed"),
    ("Size", "size"),
    ("Model hash", "model_hash"),
    ("Model", "model"),
    ("Text encoder", "text_encoder"),
    ("VAE", "vae"),
    ("Clip skip", "clip_skip"),
    ("Denoising strength", "denoising_strength"),
    ("Mask blur", "mask_blur"),
    ("Masked content", "masked_content"),
    ("Inpaint area", "inpaint_area"),
    ("Masked area padding", "masked_area_padding"),
    ("Hires upscale", "hires_upscale"),
    ("Hires steps", "hires_steps"),
    ("Hires upscaler", "hires_upscaler"),
    ("Hires resize", "hires_resize"),
    ("Hires CFG Scale", "hires_cfg_scale"),
    ("Hires checkpoint", "hires_checkpoint"),
    ("Hires sampler", "hires_sampler"),
    ("Hires prompt", "hires_prompt"),
    ("Hires negative prompt", "hires_negative_prompt"),
    ("Variation seed", "subseed"),
    ("Variation seed strength", "subseed_strength"),
    ("Seed resize from", "seed_resize_from"),
    ("RNG", "rng"),
    ("Emphasis", "emphasis"),
    ("ENSD", "ensd"),
    ("Lora hashes", "lora_hashes"),
    ("Version", "app_version"),
)

_KEY_TO_FIELD = {key.lower(): field for key, field in FIELD_ORDER}

#: alternative spellings other UIs use
_KEY_ALIASES = {
    "sampler name": "sampler",
    "schedule": "scheduler",
    "scheduler": "scheduler",
    "cfg": "cfg_scale",
    "hires cfg scale": "hires_cfg_scale",
    "hires checkpoint": "hires_checkpoint",
    "hires sampler": "hires_sampler",
    "hires upscaler": "hires_upscaler",
    "denoising": "denoising_strength",
    "variation seed": "subseed",
    "variation seed strength": "subseed_strength",
    "clip skip": "clip_skip",
    "text encoder": "text_encoder",
    "rng": "rng",
    "ensd": "ensd",
    "eta noise seed delta": "ensd",
}

_INT_FIELDS = {
    "steps",
    "seed",
    "subseed",
    "clip_skip",
    "hires_steps",
    "ensd",
    "mask_blur",
    "masked_area_padding",
}
_FLOAT_FIELDS = {
    "cfg_scale",
    "rescale_cfg",
    "denoising_strength",
    "hires_upscale",
    "hires_cfg_scale",
    "subseed_strength",
}


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
def _number(value: Any) -> str:
    """Numbers the way A1111 writes them: ``7`` not ``7.0``."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value == int(value):
            return str(int(value))
        return f"{value:g}"
    return str(value)


def _quote(value: str) -> str:
    return '"{}"'.format(str(value).replace('"', '\\"'))


def format_lora_hashes(pairs) -> str:
    """``[("style", "ab12cd34ef56")]`` -> ``"style: ab12cd34ef56"``."""
    inner = ", ".join(f"{name}: {digest}" for name, digest in pairs if digest)
    return inner


def build(params: dict[str, Any]) -> str:
    """Render one image's parameters as an A1111 infotext block."""
    prompt = str(params.get("prompt", "") or "").strip()
    negative = str(params.get("negative_prompt", "") or "").strip()

    lines = [prompt]
    if negative:
        lines.append(f"{NEGATIVE_MARKER} {negative}")

    pairs: list[str] = []
    for key, field in FIELD_ORDER:
        if field == "size":
            width = params.get("width")
            height = params.get("height")
            if width and height:
                pairs.append(f"Size: {int(width)}x{int(height)}")
            continue
        if field == "seed_resize_from":
            width = params.get("seed_resize_from_w") or 0
            height = params.get("seed_resize_from_h") or 0
            if width and height:
                pairs.append(f"Seed resize from: {int(width)}x{int(height)}")
            continue
        if field == "hires_resize":
            width = params.get("hires_resize_x") or 0
            height = params.get("hires_resize_y") or 0
            if width and height:
                pairs.append(f"Hires resize: {int(width)}x{int(height)}")
            continue
        if field == "app_version":
            pairs.append(f"Version: Lunar-webui {version.__version__}")
            continue

        value = params.get(field)
        if value is None or value == "" or value is False:
            continue
        if field == "sampler":
            value = samplers.sampler_display_name(str(value))
        elif field == "scheduler":
            value = samplers.scheduler_display_name(str(value))
        elif field == "hires_sampler" and value:
            value = samplers.sampler_display_name(str(value))
        elif field == "rng":
            value = str(value).upper()
        elif field == "lora_hashes":
            if not isinstance(value, str):
                value = format_lora_hashes(value)
            if not value:
                continue
            pairs.append(f"Lora hashes: {_quote(value)}")
            continue
        elif field in {"hires_prompt", "hires_negative_prompt"}:
            pairs.append(f"{key}: {_quote(value)}")
            continue

        pairs.append(f"{key}: {_number(value)}")

    lines.append(", ".join(pairs))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def split_pairs(line: str) -> list[str]:
    """Split on commas that are not inside double quotes."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\" and in_quotes and index + 1 < len(line):
            current.append(line[index + 1])
            index += 2
            continue
        if char == '"':
            in_quotes = not in_quotes
            index += 1
            continue
        if char == "," and not in_quotes:
            parts.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


_PAIR_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 _+/.-]*?)\s*:\s*(.*)$")


def _looks_like_params(line: str) -> bool:
    pairs = split_pairs(line)
    if len(pairs) < 3:
        return False
    matched = sum(1 for pair in pairs if _PAIR_RE.match(pair))
    return matched >= max(3, len(pairs) // 2)


def parse(text: str) -> dict[str, Any]:
    """Infotext -> a parameter dict. Unknown keys land in ``extra``."""
    result: dict[str, Any] = {
        "prompt": "",
        "negative_prompt": "",
        "extra": {},
    }
    if not text or not text.strip():
        return result

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    params_index = -1
    for index in range(len(lines) - 1, -1, -1):
        if _looks_like_params(lines[index]):
            params_index = index
            break

    if params_index < 0:
        body = lines
        params_line = ""
    else:
        body = lines[:params_index]
        params_line = lines[params_index]

    negative_index = next(
        (i for i, line in enumerate(body) if line.strip().startswith(NEGATIVE_MARKER)),
        None,
    )
    if negative_index is None:
        result["prompt"] = "\n".join(body).strip()
    else:
        result["prompt"] = "\n".join(body[:negative_index]).strip()
        first = body[negative_index].strip()[len(NEGATIVE_MARKER) :].strip()
        rest = body[negative_index + 1 :]
        result["negative_prompt"] = "\n".join([first, *rest]).strip()

    for pair in split_pairs(params_line):
        match = _PAIR_RE.match(pair)
        if not match:
            continue
        key = match.group(1).strip()
        value = match.group(2).strip()
        _store(result, key, value)

    _post_process(result)
    return result


def _store(result: dict[str, Any], key: str, value: str) -> None:
    lowered = key.lower()
    field = _KEY_TO_FIELD.get(lowered) or _KEY_ALIASES.get(lowered)

    if field is None:
        result["extra"][key] = value
        return

    if field == "size" or field in {"seed_resize_from", "hires_resize"}:
        match = re.match(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$", value)
        if not match:
            return
        width, height = int(match.group(1)), int(match.group(2))
        if field == "size":
            result["width"], result["height"] = width, height
        elif field == "seed_resize_from":
            result["seed_resize_from_w"] = width
            result["seed_resize_from_h"] = height
        else:
            result["hires_resize_x"] = width
            result["hires_resize_y"] = height
        return

    if field == "app_version":
        result["app_version"] = value
        return

    if field in _INT_FIELDS:
        try:
            result[field] = int(float(value))
        except ValueError:
            result["extra"][key] = value
        return

    if field in _FLOAT_FIELDS:
        try:
            result[field] = float(value)
        except ValueError:
            result["extra"][key] = value
        return

    if field == "lora_hashes":
        result["lora_hashes"] = _parse_lora_hashes(value)
        return

    result[field] = value


def _parse_lora_hashes(value: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in value.split(","):
        if ":" not in item:
            continue
        name, digest = item.rsplit(":", 1)
        out.append((name.strip(), digest.strip()))
    return out


def _post_process(result: dict[str, Any]) -> None:
    """Normalise names and fill in what older infotext left implicit."""
    sampler = result.get("sampler")
    if sampler:
        base, embedded = samplers.split_embedded_schedule(str(sampler))
        resolved = samplers.resolve_sampler(base, default=None)
        if resolved:
            result["sampler"] = resolved
        if embedded and not result.get("scheduler"):
            result["scheduler"] = embedded

    scheduler = result.get("scheduler")
    if scheduler:
        resolved = samplers.resolve_scheduler(str(scheduler), default=None)
        if resolved:
            result["scheduler"] = resolved
    elif sampler:
        result["scheduler"] = "normal"

    hires_sampler = result.get("hires_sampler")
    if hires_sampler and str(hires_sampler).lower() not in {"use same sampler", "use same"}:
        resolved = samplers.resolve_sampler(str(hires_sampler), default=None)
        if resolved:
            result["hires_sampler"] = resolved

    rng = result.get("rng")
    if rng:
        result["rng"] = str(rng).strip().lower()

    # "Hires upscale: 2" on its own implies hires fix was on.
    if result.get("hires_upscale") or result.get("hires_resize_x"):
        result["enable_hr"] = True
