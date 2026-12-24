"""X/Y/Z plot: three axes of values turned into an ordered list of jobs.

Pure python -- no torch, no comfy, nothing that touches the GPU. The server
imports it to validate a request before it is queued, and the worker imports
it again to build the same cell list it will actually run, so there is one
implementation of "what does ``5-9 (+2)`` mean" rather than two.

The value syntax is A1111's:

    1, 2, 3            three values
    "a, b", c          CSV quoting, so a value may contain a comma
    1-5                inclusive range, step 1
    1-9 (+2)           explicit step, counting up
    9-1 (-2)           explicit step, counting down
    0.0-1.0 [5]        five evenly spaced values, both ends included

A lone ``-1`` is the value minus one, not a range: a range needs a number on
both sides of the dash.

Enum axes (sampler, scheduler, checkpoint, VAE, hires upscaler) match
case-insensitively against either the engine's id or the label the UI shows,
so "Euler a" and "euler_ancestral" both work.
"""

from __future__ import annotations

import csv
import io
import itertools
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import samplers

#: the most cells one plot may have. 400 is 20x20: past that the grid is
#: unreadable and the job runs for hours.
MAX_CELLS = 400

#: the slots, outermost loop first. The checkpoint axis is hoisted in front
#: of these so that each checkpoint is loaded exactly once.
SLOTS = ("x", "y", "z")


class AxisError(ValueError):
    """One axis could not be understood. ``axis`` is "x", "y", "z" or None."""

    def __init__(self, message: str, axis: str | None = None) -> None:
        super().__init__(message)
        self.axis = axis


@dataclass(frozen=True)
class AxisDef:
    """One thing a plot axis can vary."""

    id: str
    label: str
    #: "none" | "int" | "float" | "enum" | "text"
    kind: str
    #: the request field this writes to ("" for none / prompt_sr)
    field: str = ""
    modes: tuple[str, ...] = ("txt2img", "img2img")
    minimum: float | None = None
    maximum: float | None = None
    #: enum axes: which list in the context they are checked against
    options: str = ""
    #: hires-fix axes turn ``enable_hr`` on for the cells they touch
    hires: bool = False

    @property
    def numeric(self) -> bool:
        return self.kind in ("int", "float")


AXES: tuple[AxisDef, ...] = (
    AxisDef("none", "Nothing", "none"),
    AxisDef("seed", "Seed", "int", "seed", minimum=-1, maximum=2**32 - 1),
    AxisDef("steps", "Steps", "int", "steps", minimum=1, maximum=1000),
    AxisDef("cfg_scale", "CFG scale", "float", "cfg_scale", minimum=0.0, maximum=100.0),
    AxisDef(
        "rescale_cfg", "CFG rescale", "float", "rescale_cfg", minimum=0.0, maximum=1.0
    ),
    AxisDef("sampler", "Sampler", "enum", "sampler", options="samplers"),
    AxisDef("scheduler", "Schedule type", "enum", "scheduler", options="schedulers"),
    AxisDef("checkpoint", "Checkpoint", "enum", "checkpoint", options="checkpoints"),
    AxisDef("vae", "VAE", "enum", "vae", options="vaes"),
    AxisDef("clip_skip", "Clip skip", "int", "clip_skip", minimum=1, maximum=12),
    AxisDef("prompt_sr", "Prompt S/R", "text"),
    AxisDef("lora", "LoRA", "enum", options="loras"),
    AxisDef("lora_weight", "LoRA weight", "float"),
    AxisDef("lora_weight_tab", "LoRA weight (tab)", "float"),
    AxisDef("width", "Width", "int", "width", minimum=64, maximum=8192),
    AxisDef("height", "Height", "int", "height", minimum=64, maximum=8192),
    AxisDef("subseed", "Variation seed", "int", "subseed", minimum=-1, maximum=2**32 - 1),
    AxisDef(
        "subseed_strength",
        "Variation strength",
        "float",
        "subseed_strength",
        minimum=0.0,
        maximum=1.0,
    ),
    AxisDef(
        "hr_steps",
        "Hires steps",
        "int",
        "hr_steps",
        modes=("txt2img",),
        minimum=0,
        maximum=1000,
        hires=True,
    ),
    AxisDef(
        "hr_denoising_strength",
        "Hires denoising strength",
        "float",
        "hr_denoising_strength",
        modes=("txt2img",),
        minimum=0.0,
        maximum=1.0,
        hires=True,
    ),
    AxisDef(
        "hr_scale",
        "Hires upscale",
        "float",
        "hr_scale",
        modes=("txt2img",),
        minimum=1.0,
        maximum=8.0,
        hires=True,
    ),
    AxisDef(
        "hr_upscaler",
        "Hires upscaler",
        "enum",
        "hr_upscaler",
        modes=("txt2img",),
        options="upscalers",
        hires=True,
    ),
    AxisDef(
        "denoising_strength",
        "Denoising strength",
        "float",
        "denoising_strength",
        modes=("img2img",),
        minimum=0.0,
        maximum=1.0,
    ),
)

AXES_BY_ID: dict[str, AxisDef] = {axis.id: axis for axis in AXES}

NONE_AXIS = AXES_BY_ID["none"]


def axis_listing(mode: str = "txt2img") -> list[dict[str, str]]:
    """What the axis dropdown should contain for *mode*."""
    return [
        {"id": axis.id, "label": axis.label, "kind": axis.kind}
        for axis in AXES
        if mode in axis.modes or axis.id == "none"
    ]


# ---------------------------------------------------------------------------
# value parsing
# ---------------------------------------------------------------------------
_UNSIGNED = r"(?:\d+(?:\.\d*)?|\.\d+)"
_NUM = rf"[+-]?{_UNSIGNED}"
# An explicit step must carry its sign: that is what says whether the range
# counts up or down, and it keeps "1-5 (2)" from quietly meaning something.
_STEP = rf"[+-]{_UNSIGNED}"
_RANGE_COUNT = re.compile(rf"^({_NUM})\s*-\s*({_NUM})\s*\[\s*(\d+)\s*\]$")
_RANGE_STEP = re.compile(rf"^({_NUM})\s*-\s*({_NUM})\s*\(\s*({_STEP})\s*\)$")
_RANGE_PLAIN = re.compile(rf"^({_NUM})\s*-\s*({_NUM})$")


def split_items(text: str) -> list[str]:
    """Comma-separated, CSV-quoted, trimmed, empties dropped."""
    out: list[str] = []
    for row in csv.reader(io.StringIO(text or ""), skipinitialspace=True):
        for item in row:
            item = item.strip()
            if item:
                out.append(item)
    return out


def _to_float(text: str, axis: AxisDef) -> float:
    try:
        return float(text)
    except ValueError as exc:
        raise AxisError(f"{axis.label}: {text!r} is not a number") from exc


def expand_numeric(item: str, axis: AxisDef) -> list[float]:
    """One item -> one value, or the values of a range."""
    match = _RANGE_COUNT.match(item)
    if match:
        start, stop = _to_float(match[1], axis), _to_float(match[2], axis)
        count = int(match[3])
        if count < 1:
            raise AxisError(f"{axis.label}: {item!r} asks for no values")
        if count == 1:
            return [start]
        span = stop - start
        return [start + span * index / (count - 1) for index in range(count)]

    match = _RANGE_STEP.match(item)
    if match:
        start, stop = _to_float(match[1], axis), _to_float(match[2], axis)
        step = _to_float(match[3], axis)
        if step == 0:
            raise AxisError(f"{axis.label}: {item!r} has a step of zero")
        if (stop - start) * step < 0:
            raise AxisError(
                f"{axis.label}: {item!r} steps away from the end of the range"
            )
        return _walk(start, stop, step)

    match = _RANGE_PLAIN.match(item)
    if match:
        start, stop = _to_float(match[1], axis), _to_float(match[2], axis)
        return _walk(start, stop, 1.0 if stop >= start else -1.0)

    return [_to_float(item, axis)]


def _walk(start: float, stop: float, step: float) -> list[float]:
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    return [start + step * index for index in range(max(1, count))]


def _option_names(entry: Any) -> tuple[str, str]:
    """An option list holds bare names or ``{"id": .., "label": ..}``."""
    if isinstance(entry, dict):
        name = str(entry.get("id", entry.get("label", "")))
        return name, str(entry.get("label", name))
    return str(entry), str(entry)


def resolve_enum(axis: AxisDef, item: str, ctx: dict[str, Any] | None) -> str:
    """Match *item* against the ids and labels the engine knows."""
    ctx = ctx or {}
    if axis.id == "sampler":
        resolved = samplers.resolve_sampler(item, default=None)
        if resolved is None:
            raise AxisError(f"{axis.label}: there is no sampler called {item!r}")
        return resolved
    if axis.id == "scheduler":
        resolved = samplers.resolve_scheduler(item, default=None)
        if resolved is None:
            raise AxisError(f"{axis.label}: there is no scheduler called {item!r}")
        return resolved

    if axis.id == "lora":
        # The baseline: the cell that has none of them, so a plot can say what
        # the LoRA is actually doing rather than only how much of it there is.
        if item.casefold() == NO_LORA.casefold():
            return NO_LORA
        # A full path (the Validation tab's folder scan) is not in the LoRA
        # list; build_plan checks where it points before anything runs.
        if is_lora_path(item):
            return item
        options = ctx.get(axis.options)
        if options is None:
            return item
        wanted = _lora_key(item)
        for entry in options:
            name, label = _option_names(entry)
            if wanted in (_lora_key(name), _lora_key(label)):
                return name
        raise AxisError(f"{axis.label}: there is no LoRA called {item!r}")

    options = ctx.get(axis.options)
    if options is None:
        # The list could not be read (no worker yet). Take the value on
        # trust rather than reject something that may well be right.
        return item

    wanted = item.casefold()
    for entry in options:
        name, label = _option_names(entry)
        if wanted in (name.casefold(), label.casefold()):
            return name
    raise AxisError(f"{axis.label}: {item!r} is not one of the available options")


def _clamp_check(value: float, axis: AxisDef) -> None:
    if axis.minimum is not None and value < axis.minimum:
        raise AxisError(f"{axis.label}: {format_value(axis, value)} is below the minimum")
    if axis.maximum is not None and value > axis.maximum:
        raise AxisError(f"{axis.label}: {format_value(axis, value)} is above the maximum")


def parse_values(
    axis: AxisDef | str, text: str, ctx: dict[str, Any] | None = None
) -> list[Any]:
    """Every value one axis stands for, typed the way the request wants it."""
    if isinstance(axis, str):
        definition = AXES_BY_ID.get(axis)
        if definition is None:
            raise AxisError(f"there is no axis called {axis!r}")
        axis = definition

    if axis.id == "none":
        return []

    items = split_items(text)
    if not items:
        raise AxisError(f"{axis.label}: no values given")

    if axis.kind == "text":
        return items

    if axis.kind == "enum":
        return [resolve_enum(axis, item, ctx) for item in items]

    values: list[Any] = []
    for item in items:
        for number in expand_numeric(item, axis):
            if axis.kind == "int":
                number = int(round(number))
            else:
                number = float(number)
            _clamp_check(number, axis)
            values.append(number)
    return values


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------
def format_value(axis: AxisDef, value: Any) -> str:
    if axis.kind == "int":
        return str(int(value))
    if axis.kind == "float":
        text = f"{float(value):.4f}".rstrip("0").rstrip(".")
        return text or "0"
    if axis.id == "sampler":
        return samplers.sampler_display_name(str(value))
    if axis.id == "scheduler":
        return samplers.scheduler_display_name(str(value))
    if axis.id == "lora":
        text = str(value)
        return NO_LORA if text.casefold() == NO_LORA.casefold() else _lora_stem(text)
    return str(value)


def label(axis: AxisDef, value: Any) -> str:
    """The text that goes above a column or beside a row."""
    if axis.id == "none":
        return ""
    return f"{axis.label}: {format_value(axis, value)}"


# ---------------------------------------------------------------------------
# LoRA weights
# ---------------------------------------------------------------------------
#: the LoRA axis's baseline value: the cell with no LoRA at all.
NO_LORA = "None"


def is_lora_path(value: Any) -> bool:
    """True when a LoRA axis value is a path to a file, not a listed name.

    Absolute, or anything with a drive or a leading slash: such a value is
    never a name from the LoRA folder, so it has to pass the folder check in
    :func:`build_plan` rather than be looked up by its stem.
    """
    from pathlib import PurePosixPath, PureWindowsPath

    text = str(value or "").strip()
    if not text:
        return False
    if text.startswith(("/", "\\")):
        return True
    return bool(PureWindowsPath(text).drive) or PurePosixPath(text).is_absolute()


def _lora_stem(name: str) -> str:
    """A LoRA name without its folder or its extension, as written."""
    from .models import MODEL_SUFFIXES

    text = (name or "").strip().replace("\\", "/").rsplit("/", 1)[-1].strip()
    folded = text.casefold()
    for suffix in MODEL_SUFFIXES:
        if folded.endswith(suffix) and len(folded) > len(suffix):
            return text[: -len(suffix)].strip()
    return text


def _lora_key(name: str) -> str:
    """The identity of a LoRA tag's name: its filename stem, folded.

    The engine resolves ``<lora:NAME>`` by relative path first and by stem
    after, so ``style/foo.safetensors``, ``foo.safetensors``, ``foo`` and
    ``FOO`` all name the same file. The weight axis has to see them as one
    name too, or a plot written with a path would leave the tag alone.
    """
    return _lora_stem(name).casefold()


def lora_names(text: str) -> list[str]:
    """Every LoRA name mentioned by a ``<lora:...>`` tag in *text*, in order."""
    from .prompt import LORA_TAG_RE

    out: list[str] = []
    seen: set[str] = set()
    for match in LORA_TAG_RE.finditer(text or ""):
        name = match.group(2).strip()
        key = _lora_key(name)
        if key and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def _format_weight(value: Any) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def set_lora_weights(text: str, names: Iterable[str], value: Any) -> str:
    """Set every weight of the named LoRAs' tags in *text* to *value*.

    ``<lora:name>`` gains a weight, ``<lora:name:1>`` keeps its single weight
    and ``<lora:name:1:0.5>`` keeps both -- all of them set to *value*. Tags
    for LoRAs that are not in *names* are left exactly as they are.
    """
    from .prompt import LORA_TAG_RE

    wanted = {_lora_key(name) for name in names}
    if not wanted:
        return text or ""
    weight = _format_weight(value)

    def replace(match: re.Match) -> str:
        if _lora_key(match.group(2)) not in wanted:
            return match.group(0)
        parts = [p for p in match.group(3).split(":") if p != ""]
        count = max(1, len(parts))
        weights = ":".join([weight] * count)
        return f"<{match.group(1)}:{match.group(2)}:{weights}>"

    return LORA_TAG_RE.sub(replace, text or "")


def strip_loras(text: str, keys: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Take the named LoRAs' tags out of *text*, keeping what they weighed.

    The weights come back as they were written (``":0.8"``, ``":1:0.5"``) so
    that the LoRA axis can put the cell's own file in at the weight the one it
    replaced was carrying, rather than resetting it to 1 behind your back.
    """
    from .prompt import LORA_TAG_RE

    wanted = {_lora_key(key) for key in keys}
    found: dict[str, str] = {}
    if not wanted:
        return text or "", found

    def replace(match: re.Match) -> str:
        key = _lora_key(match.group(2))
        if key not in wanted:
            return match.group(0)
        found.setdefault(key, match.group(3).strip() or ":1")
        return ""

    cleaned = LORA_TAG_RE.sub(replace, text or "")
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip(), found


def _append_tag(text: str, tag: str) -> str:
    base = (text or "").strip()
    return f"{base} {tag}" if base else tag


# ---------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------
#: which axes must be applied before or after the rest. Prompt S/R rewrites
#: the prompt and the LoRA axis puts a tag in it, so the LoRA weight axis has
#: to run after both of them whatever slot each of them sits on.
_APPLY_ORDER: dict[str, int] = {
    "prompt_sr": 0,
    "lora": 1,
    "lora_weight": 2,
    "lora_weight_tab": 2,
}


@dataclass
class AxisPlan:
    """One slot: which axis it is on, and every value it runs through."""

    slot: str
    axis: AxisDef
    values: list[Any] = field(default_factory=list)
    text: str = ""
    #: lora_weight / lora_weight_tab only: the LoRA names its cells rewrite,
    #: bound when the plan is built (plot LoRAs for the one, the LoRA tab's
    #: for the other).
    lora_names: tuple[str, ...] = ()
    #: None preserves the weight from the prompt for older requests.
    lora_axis_weight: float | None = None
    #: lora only: full-path values -> the alias their tag carries, and each
    #: alias -> the file. A tag cannot hold a Windows path (the colon reads
    #: as a weight), so the worker maps the alias back (see lora_cache).
    lora_aliases: dict[str, str] = field(default_factory=dict)
    lora_paths: dict[str, str] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return max(1, len(self.values))

    @property
    def used(self) -> bool:
        return self.axis.id != "none" and bool(self.values)

    @property
    def labels(self) -> list[str]:
        if not self.used:
            return []
        return [label(self.axis, value) for value in self.values]

    def apply_to(self, params: dict[str, Any], index: int) -> None:
        if not self.used:
            return
        value = self.values[index]
        if self.axis.id == "prompt_sr":
            term = str(self.values[0])
            replacement = str(value)
            for key in ("prompt", "negative_prompt"):
                current = str(params.get(key, ""))
                params[key] = current.replace(term, replacement)
            return
        if self.axis.id == "lora":
            # Every file the axis names comes out of both prompts first, so a
            # cell holds exactly one of them: the one it is for. What the
            # removed tag weighed is the fallback for older requests. New
            # requests set one axis weight, before any weight-axis override.
            weights: dict[str, str] = {}
            for key in ("prompt", "negative_prompt"):
                text, found = strip_loras(str(params.get(key, "")), self.values)
                params[key] = text
                for name, weight in found.items():
                    weights.setdefault(name, weight)
            if str(value).casefold() == NO_LORA.casefold():
                return
            weight = (
                f":{_format_weight(self.lora_axis_weight)}"
                if self.lora_axis_weight is not None
                else weights.get(_lora_key(value), ":1")
            )
            name = self.lora_aliases.get(str(value)) or _lora_stem(str(value))
            tag = f"<lora:{name}{weight}>"
            params["prompt"] = _append_tag(str(params.get("prompt", "")), tag)
            return
        if self.axis.id in ("lora_weight", "lora_weight_tab"):
            for key in ("prompt", "negative_prompt"):
                current = str(params.get(key, ""))
                params[key] = set_lora_weights(current, self.lora_names, value)
            return
        params[self.axis.field] = value
        if self.axis.hires:
            params["enable_hr"] = True


@dataclass
class Cell:
    """One image to make. ``coords`` is (x index, y index, z index)."""

    index: int
    coords: tuple[int, int, int]


@dataclass
class Plan:
    mode: str
    request: dict[str, Any]
    x: AxisPlan
    y: AxisPlan
    z: AxisPlan
    options: dict[str, Any]
    cells: list[Cell] = field(default_factory=list)

    @property
    def axes(self) -> tuple[AxisPlan, AxisPlan, AxisPlan]:
        return (self.x, self.y, self.z)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x.count, self.y.count, self.z.count)

    @property
    def lora_overrides(self) -> dict[str, str]:
        """Alias -> file for every full-path LoRA the plot names."""
        out: dict[str, str] = {}
        for plan in self.axes:
            out.update(plan.lora_paths)
        return out

    def lora_refs(self) -> list[str]:
        """Every LoRA tag name the job's cells can carry, each once.

        The LoRA axis's values (aliases for full paths), the tags in the base
        prompts and the tags a Prompt S/R axis writes. What preload reads.
        """
        names: list[str] = []
        seen: set[str] = set()

        def add(name: str) -> None:
            folded = name.strip().casefold()
            if folded and folded not in seen:
                seen.add(folded)
                names.append(name.strip())

        for plan in self.axes:
            if plan.axis.id == "lora":
                for value in plan.values:
                    if str(value).casefold() == NO_LORA.casefold():
                        continue
                    add(plan.lora_aliases.get(str(value)) or _lora_stem(str(value)))
            elif plan.axis.id == "prompt_sr":
                for value in plan.values:
                    for name in lora_names(str(value)):
                        add(name)
        for key in ("prompt", "negative_prompt"):
            for name in lora_names(str(self.request.get(key, ""))):
                add(name)
        return names

    def apply(self, cell: Cell) -> dict[str, Any]:
        """The request dict for one cell."""
        params = dict(self.request)
        steps = sorted(
            zip(self.axes, cell.coords),
            key=lambda step: _APPLY_ORDER.get(step[0].axis.id, 1),
        )
        for plan, index in steps:
            plan.apply_to(params, index)
        return params

    def script_suffix(self) -> str:
        """What gets appended to the grid's infotext."""
        parts = ["Script: X/Y/Z plot"]
        for plan in self.axes:
            if not plan.used:
                continue
            slot = plan.slot.upper()
            # The label is for people; the id is what an import trusts, since
            # the labels are not the same words the picker shows.
            text = " ".join(plan.text.split("\n")).replace("\r", "")
            text = text.replace("\\", "\\\\").replace('"', '\\"')
            parts.append(f"{slot} Type: {plan.axis.label}")
            parts.append(f'{slot} Values: "{text}"')
            parts.append(f"{slot} Type Id: {plan.axis.id}")
            if plan.axis.id == "lora" and plan.lora_axis_weight not in (None, 1):
                parts.append(f"LoRA axis weight: {_format_weight(plan.lora_axis_weight)}")
        return ", ".join(parts)


def _axis_spec(raw: Any) -> tuple[str, str]:
    if not isinstance(raw, dict):
        return "none", ""
    return str(raw.get("type", "none") or "none"), str(raw.get("values", "") or "")


def _plan_for(slot: str, raw: Any, mode: str, ctx: dict[str, Any] | None) -> AxisPlan:
    axis_id, text = _axis_spec(raw)
    definition = AXES_BY_ID.get(axis_id)
    if definition is None:
        raise AxisError(f"there is no axis called {axis_id!r}", axis=slot)
    if definition.id != "none" and mode not in definition.modes:
        raise AxisError(
            f"{definition.label} is not available in {mode}", axis=slot
        )
    try:
        values = parse_values(definition, text, ctx)
    except AxisError as exc:
        raise AxisError(str(exc), axis=slot) from exc
    return AxisPlan(slot=slot, axis=definition, values=values, text=text)


def _check_prompt_sr(plan: AxisPlan, request: dict[str, Any]) -> None:
    if plan.axis.id != "prompt_sr":
        return
    term = str(plan.values[0])
    haystack = f"{request.get('prompt', '')}\n{request.get('negative_prompt', '')}"
    if term not in haystack:
        raise AxisError(
            f"Prompt S/R: {term!r} is not in the prompt or the negative prompt",
            axis=plan.slot,
        )


#: the errors the two LoRA weight axes can raise, spelled out once.
LORA_WEIGHT_ERROR = (
    "LoRA weight needs a LoRA axis or a Prompt S/R axis with <lora:...> tags; "
    "for the LoRA tab's LoRAs use LoRA weight (tab)"
)
LORA_WEIGHT_TAB_ERROR = "LoRA weight (tab) needs a LoRA in the LoRA tab that the plot does not name"


def plot_lora_names(plans: Iterable[AxisPlan]) -> list[str]:
    """The plot's own LoRAs: what a LoRA axis names and Prompt S/R tags carry."""
    names: list[str] = []
    seen: set[str] = set()
    for plan in plans:
        if plan.axis.id == "lora":
            found = [
                str(value)
                for value in plan.values
                if str(value).casefold() != NO_LORA.casefold()
            ]
        elif plan.axis.id == "prompt_sr":
            found = [name for value in plan.values for name in lora_names(str(value))]
        else:
            continue
        for name in found:
            key = _lora_key(name)
            if key and key not in seen:
                seen.add(key)
                names.append(name)
    return names


def tab_lora_names(
    request: dict[str, Any] | None, plot: Iterable[str] = ()
) -> list[str]:
    """The LoRA tab's LoRAs: the tags the base request carries.

    The page folds the LoRA tab into the prompt as tags before posting, so
    whatever the base prompts name is the tab's. A LoRA the plot also names
    is left out: on the plot it is the plot's, and the plot wins that cell.
    """
    if request is None:
        return []
    skip = {_lora_key(name) for name in plot}
    names: list[str] = []
    seen: set[str] = set()
    for key in ("prompt", "negative_prompt"):
        for name in lora_names(str(request.get(key, ""))):
            folded = _lora_key(name)
            if folded and folded not in skip and folded not in seen:
                seen.add(folded)
                names.append(name)
    return names


def _bind_lora_weights(
    plans: list[AxisPlan], request: dict[str, Any] | None = None
) -> None:
    """Hand the two LoRA weight axes the names each is to rewrite.

    LoRA weight covers the plot's LoRAs only: the files a LoRA axis names and
    the tags a Prompt S/R axis carries. The LoRA tab's LoRAs ride along in
    every cell at their own weight, unless LoRA weight (tab) varies them.
    A LoRA in both places belongs to the plot.
    """
    plot = plot_lora_names(plans)
    for plan in plans:
        if plan.axis.id == "lora_weight":
            if not plot:
                raise AxisError(LORA_WEIGHT_ERROR, axis=plan.slot)
            plan.lora_names = tuple(plot)
        elif plan.axis.id == "lora_weight_tab":
            tab = tab_lora_names(request, plot)
            if not tab:
                raise AxisError(LORA_WEIGHT_TAB_ERROR, axis=plan.slot)
            plan.lora_names = tuple(tab)


def _ordered_cells(
    x: AxisPlan, y: AxisPlan, z: AxisPlan, lora_major: bool = False
) -> list[Cell]:
    """Generation order: z, then y, then x -- checkpoint hoisted outermost.

    A checkpoint load is the most expensive thing in a plot, so whichever
    slot carries it becomes the outer loop and each model is loaded once.

    ``lora_major`` (the Validation tab) makes X the outermost loop instead:
    every Y/Z cell of one X value runs before the next, so each LoRA is
    patched once. Only the run order changes, never the grid.
    """
    plans = {"x": x, "y": y, "z": z}
    order = ["z", "y", "x"]
    hoisted = [slot for slot in order if plans[slot].axis.id == "checkpoint"]
    order = hoisted + [slot for slot in order if slot not in hoisted]
    if lora_major:
        order = ["x"] + [slot for slot in order if slot != "x"]

    ranges = [range(plans[slot].count) for slot in order]
    cells: list[Cell] = []
    for combination in itertools.product(*ranges):
        position = dict(zip(order, combination))
        cells.append(
            Cell(
                index=len(cells),
                coords=(position["x"], position["y"], position["z"]),
            )
        )
    return cells


def fix_seeds(
    request: dict[str, Any],
    options: dict[str, Any] | None = None,
    rng: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Pin a random seed once, so the grid varies only along its axes.

    ``keep_random_seeds`` turns this off: then every cell re-rolls, which is
    what you want when the point of the plot is to see the spread.
    """
    options = options or {}
    params = dict(request)
    if options.get("keep_random_seeds", False):
        return params
    roll = rng or (lambda: random.randint(0, 2**32 - 1))
    for key in ("seed", "subseed"):
        try:
            current = int(params.get(key, -1))
        except (TypeError, ValueError):
            current = -1
        if current == -1:
            params[key] = roll()
    return params


DEFAULT_OPTIONS: dict[str, Any] = {
    "draw_legend": True,
    "keep_random_seeds": False,
    "save_cells": True,
    "include_subgrids": False,
}


def normalise_options(raw: Any) -> dict[str, Any]:
    options = dict(DEFAULT_OPTIONS)
    if isinstance(raw, dict):
        for key in DEFAULT_OPTIONS:
            if key in raw:
                options[key] = bool(raw[key])
        weight = raw.get("lora_axis_weight")
        if weight is not None:
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or not -5 <= weight <= 5
            ):
                raise AxisError("LoRA axis weight must be a number from -5 to 5")
            options["lora_axis_weight"] = float(weight)
        # The Validation tab's keys. Absent (or at their defaults) they
        # change nothing, which is what every normal X/Y plot sends.
        folder = raw.get("lora_folder")
        if folder is not None and not isinstance(folder, str):
            raise AxisError("LoRA folder must be a path")
        if folder and folder.strip():
            options["lora_folder"] = folder.strip()
        if raw.get("lora_major"):
            options["lora_major"] = True
        preload = raw.get("preload")
        if preload is not None:
            preload = str(preload).strip().lower() or "off"
            if preload not in PRELOAD_MODES:
                raise AxisError("preload must be off, ram or vram")
            if preload != "off":
                options["preload"] = preload
    return options


#: what ``options.preload`` may be.
PRELOAD_MODES = ("off", "ram", "vram")


def _lora_roots(options: dict[str, Any], ctx: dict[str, Any] | None) -> list[Any]:
    """The folders a full-path LoRA may live in: the job's folder and the
    configured LoRA folders (``ctx["lora_roots"]`` when the caller has them)."""
    from pathlib import Path

    roots: list[Any] = []
    folder = options.get("lora_folder")
    if folder:
        roots.append(Path(folder))
    configured = (ctx or {}).get("lora_roots")
    if configured is None:
        try:
            from . import models

            configured = models.folders("lora")
        except Exception:  # pragma: no cover - no settings to read
            configured = []
    roots.extend(Path(root) for root in configured)
    return roots


def _bind_lora_paths(
    plans: list[AxisPlan],
    options: dict[str, Any],
    ctx: dict[str, Any] | None,
    request: dict[str, Any] | None = None,
) -> None:
    """Check every full-path LoRA value and give each one a tag alias.

    A path is accepted only when it resolves (symlinks and ``..`` included)
    to a model file inside the job's ``lora_folder`` or a configured LoRA
    folder; anything else fails the plan, so no cell ever runs with it.
    """
    from pathlib import Path

    from .models import MODEL_SUFFIXES

    for plan in plans:
        if plan.axis.id != "lora":
            continue
        if not any(is_lora_path(value) for value in plan.values):
            continue

        folder = options.get("lora_folder")
        if folder and not Path(folder).is_dir():
            raise AxisError(f"LoRA folder {folder!r} is not a folder", axis=plan.slot)
        roots = []
        for root in _lora_roots(options, ctx):
            try:
                roots.append(root.resolve())
            except OSError:
                continue

        # Aliases must not collide with a listed name on the same axis (or
        # with each other), or one tag would stand for two files.
        used = {
            _lora_key(str(value))
            for value in plan.values
            if not is_lora_path(value) and str(value).casefold() != NO_LORA.casefold()
        }
        # The alias is mapped for the whole job, so it must not take the name
        # of a LoRA the prompts (or a Prompt S/R axis) already use either.
        texts = [str((request or {}).get(key, "")) for key in ("prompt", "negative_prompt")]
        texts += [str(v) for other in plans if other.axis.id == "prompt_sr" for v in other.values]
        used |= {_lora_key(name) for text in texts for name in lora_names(text)}
        resolved_values: list[Any] = []
        for value in plan.values:
            if not is_lora_path(value):
                resolved_values.append(value)
                continue
            text = str(value).strip()
            try:
                target = Path(text).resolve()
            except OSError as exc:
                raise AxisError(f"LoRA: {text!r} cannot be read", axis=plan.slot) from exc
            if not any(target.is_relative_to(root) for root in roots):
                raise AxisError(
                    f"LoRA: {text!r} is not inside the LoRA folder or a configured "
                    "LoRA folder",
                    axis=plan.slot,
                )
            if not target.is_file() or target.suffix.lower() not in MODEL_SUFFIXES:
                raise AxisError(f"LoRA: {text!r} is not a LoRA file", axis=plan.slot)
            key = str(target)
            if key not in plan.lora_aliases:
                stem = _lora_stem(key)
                alias = stem
                number = 2
                while alias.casefold() in used:
                    alias = f"{stem}~{number}"
                    number += 1
                used.add(alias.casefold())
                plan.lora_aliases[key] = alias
                plan.lora_paths[alias] = key
            resolved_values.append(key)
        plan.values = resolved_values


def build_plan(
    mode: str,
    request: dict[str, Any],
    x: Any = None,
    y: Any = None,
    z: Any = None,
    options: Any = None,
    ctx: dict[str, Any] | None = None,
    rng: Callable[[], int] | None = None,
) -> Plan:
    """Validate everything and hand back the cells, in the order to run them."""
    if mode not in ("txt2img", "img2img"):
        raise AxisError(f"mode must be txt2img or img2img, not {mode!r}")

    chosen = normalise_options(options)
    plans = [
        _plan_for(slot, raw, mode, ctx)
        for slot, raw in (("x", x), ("y", y), ("z", z))
    ]
    _bind_lora_paths(plans, chosen, ctx, request)

    seen: dict[str, str] = {}
    for plan in plans:
        if plan.axis.id == "none":
            continue
        if plan.axis.id in seen:
            raise AxisError(
                f"{plan.axis.label} is already on the "
                f"{seen[plan.axis.id].upper()} axis",
                axis=plan.slot,
            )
        seen[plan.axis.id] = plan.slot

    params = fix_seeds(request, chosen, rng)
    for plan in plans:
        _check_prompt_sr(plan, params)
    _bind_lora_weights(plans, params)
    for axis_plan in plans:
        if axis_plan.axis.id == "lora":
            axis_plan.lora_axis_weight = chosen.get("lora_axis_weight")

    total = plans[0].count * plans[1].count * plans[2].count
    if total > MAX_CELLS:
        raise AxisError(
            f"that is {total} images; an X/Y/Z plot is capped at {MAX_CELLS}"
        )

    plan = Plan(
        mode=mode,
        request=params,
        x=plans[0],
        y=plans[1],
        z=plans[2],
        options=chosen,
    )
    plan.cells = _ordered_cells(*plans, lora_major=bool(chosen.get("lora_major")))
    return plan


def count_cells(plan: Plan) -> int:
    return len(plan.cells)


def iter_requests(plan: Plan) -> Iterable[tuple[Cell, dict[str, Any]]]:
    for cell in plan.cells:
        yield cell, plan.apply(cell)
