"""Samplers and schedulers, under the names A1111 users already know.

Comfy's internal ids (``dpmpp_2m``, ``sgm_uniform``) are what the engine runs;
A1111's display names (``DPM++ 2M``, ``SGM Uniform``) are what the UI shows and
what goes into infotext, so that an image generated here pastes cleanly into
A1111 / Forge and vice versa.

The lists come from the vendored comfy core at runtime, not from a hardcoded
copy, so bumping the vendor pin picks up new samplers automatically. Anything
upstream adds that has no entry in :data:`SAMPLER_DISPLAY` still shows up --
under an auto-generated label, with a log line asking for a real one.

Extra schedulers (Lunar's own ``align_your_steps``, and anything a plugin
adds) go through the Phase-1 plugin registry, so a plugin can contribute one
with ``registry.scheduler("my_sched")(fn)``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

from ..core.log import get_logger
from ..plugins.registry import registry

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# display names
# ---------------------------------------------------------------------------
#: comfy id -> A1111 display name
SAMPLER_DISPLAY: dict[str, str] = {
    "euler": "Euler",
    "euler_cfg_pp": "Euler CFG++",
    "euler_ancestral": "Euler a",
    "euler_ancestral_cfg_pp": "Euler a CFG++",
    "heun": "Heun",
    "heunpp2": "Heun++ 2",
    "exp_heun_2_x0": "Exp Heun 2 x0",
    "exp_heun_2_x0_sde": "Exp Heun 2 x0 SDE",
    "dpm_2": "DPM2",
    "dpm_2_ancestral": "DPM2 a",
    "lms": "LMS",
    "dpm_fast": "DPM fast",
    "dpm_adaptive": "DPM adaptive",
    "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_2s_ancestral_cfg_pp": "DPM++ 2S a CFG++",
    "dpmpp_sde": "DPM++ SDE",
    "dpmpp_sde_gpu": "DPM++ SDE GPU",
    "dpmpp_2m": "DPM++ 2M",
    "dpmpp_2m_cfg_pp": "DPM++ 2M CFG++",
    "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_2m_sde_gpu": "DPM++ 2M SDE GPU",
    "dpmpp_2m_sde_heun": "DPM++ 2M SDE Heun",
    "dpmpp_2m_sde_heun_gpu": "DPM++ 2M SDE Heun GPU",
    "dpmpp_3m_sde": "DPM++ 3M SDE",
    "dpmpp_3m_sde_gpu": "DPM++ 3M SDE GPU",
    "ddpm": "DDPM",
    "lcm": "LCM",
    "ipndm": "iPNDM",
    "ipndm_v": "iPNDM_V",
    "deis": "DEIS",
    "cfgpp_ud10_ab": "CFG++ UD10 AB",
    "res_multistep": "Res Multistep",
    "res_multistep_cfg_pp": "Res Multistep CFG++",
    "res_multistep_ancestral": "Res Multistep a",
    "res_multistep_ancestral_cfg_pp": "Res Multistep a CFG++",
    "gradient_estimation": "Gradient Estimation",
    "gradient_estimation_cfg_pp": "Gradient Estimation CFG++",
    "er_sde": "ER SDE",
    "seeds_2": "SEEDS 2",
    "seeds_3": "SEEDS 3",
    "sa_solver": "SA Solver",
    "sa_solver_pece": "SA Solver PECE",
    "ddim": "DDIM",
    "uni_pc": "UniPC",
    "uni_pc_bh2": "UniPC BH2",
}

#: comfy id -> A1111 "Schedule type"
SCHEDULER_DISPLAY: dict[str, str] = {
    "normal": "Normal",
    "simple": "Simple",
    "karras": "Karras",
    "exponential": "Exponential",
    "sgm_uniform": "SGM Uniform",
    "ddim_uniform": "DDIM Uniform",
    "beta": "Beta",
    "linear_quadratic": "Linear Quadratic",
    "kl_optimal": "KL Optimal",
    "align_your_steps": "Align Your Steps",
}

#: names other UIs write that mean one of ours. Lower-cased on both sides.
SAMPLER_ALIASES: dict[str, str] = {
    "euler a": "euler_ancestral",
    "euler ancestral": "euler_ancestral",
    "dpm++ 2m karras": "dpmpp_2m",  # A1111 <1.7 folded the schedule into the name
    "dpm++ 2m sde karras": "dpmpp_2m_sde",
    "dpm++ 2m sde exponential": "dpmpp_2m_sde",
    "dpm++ 3m sde karras": "dpmpp_3m_sde",
    "dpm++ 3m sde exponential": "dpmpp_3m_sde",
    "dpm++ sde karras": "dpmpp_sde",
    "dpm++ 2s a karras": "dpmpp_2s_ancestral",
    "dpm2 karras": "dpm_2",
    "dpm2 a karras": "dpm_2_ancestral",
    "lms karras": "lms",
    "heun++2": "heunpp2",
    "restart": "euler",  # A1111-only sampler; Euler is the closest honest match
    "plms": "ddim",
    "unipc": "uni_pc",
    "unipc bh2": "uni_pc_bh2",
}

#: schedule types other UIs write. "Automatic" is A1111's word for comfy's
#: "normal", which is what you get when the user picked nothing.
SCHEDULER_ALIASES: dict[str, str] = {
    "automatic": "normal",
    "uniform": "normal",
    "ays": "align_your_steps",
    "align your steps": "align_your_steps",
    "alignyoursteps": "align_your_steps",
    "sgm uniform": "sgm_uniform",
    "ddim": "ddim_uniform",
    "polyexponential": "exponential",
}

#: schedules A1111 <1.7 baked into the sampler name
_NAME_EMBEDDED_SCHEDULE: dict[str, str] = {
    "karras": "karras",
    "exponential": "exponential",
}


def _auto_display(name: str) -> str:
    """A readable label for a sampler upstream added and we have not named."""
    return name.replace("_", " ").title()


# ---------------------------------------------------------------------------
# extra schedulers
# ---------------------------------------------------------------------------
#: NVIDIA's Align Your Steps noise levels, ported from the paper's how-to page
#: (https://research.nvidia.com/labs/toronto-ai/AlignYourSteps/howto.html).
#: Ten intervals -> eleven sigmas; other step counts are log-linearly
#: interpolated between them.
AYS_NOISE_LEVELS: dict[str, list[float]] = {
    "SD1": [
        14.6146412293, 6.4745760956, 3.8636745985, 2.6946151520, 1.8841921177,
        1.3943805092, 0.9642583904, 0.6523686016, 0.3977456272, 0.1515232662,
        0.0291671582,
    ],
    "SDXL": [
        14.6146412293, 6.3184485287, 3.7681790315, 2.1811480769, 1.3405244945,
        0.8620721141, 0.5550693289, 0.3798540708, 0.2332364134, 0.1114188177,
        0.0291671582,
    ],
}


def loglinear_interp(values: Iterable[float], count: int) -> list[float]:
    """Resample a decreasing sigma table to *count* points, in log space."""
    values = list(values)
    if count == len(values):
        return list(values)
    ascending = list(reversed(values))
    logs = [math.log(v) for v in ascending]
    last = len(values) - 1
    out: list[float] = []
    for index in range(count):
        position = (index / (count - 1)) * last if count > 1 else 0.0
        low = min(int(position), last)
        high = min(low + 1, last)
        fraction = position - low
        out.append(math.exp(logs[low] * (1 - fraction) + logs[high] * fraction))
    return list(reversed(out))


def align_your_steps_sigmas(model_sampling: Any, steps: int, family: str = "SDXL"):
    """``align_your_steps`` as a Lunar scheduler.

    Signature matches comfy's ``use_ms`` scheduler handlers so it can be
    dropped straight into :func:`sigmas_for`.
    """
    import torch

    table = AYS_NOISE_LEVELS.get(family, AYS_NOISE_LEVELS["SDXL"])
    sigmas = loglinear_interp(table, steps + 1)
    sigmas[-1] = 0.0
    return torch.FloatTensor(sigmas)


def register_builtin_schedulers() -> None:
    """Put Lunar's own schedulers in the plugin registry. Idempotent."""
    if registry.get("schedulers", "align_your_steps") is None:
        registry.add("schedulers", "align_your_steps", align_your_steps_sigmas)


# ---------------------------------------------------------------------------
# the lists
# ---------------------------------------------------------------------------
def comfy_sampler_names() -> list[str]:
    import comfy.samplers

    return list(comfy.samplers.SAMPLER_NAMES)


def comfy_scheduler_names() -> list[str]:
    import comfy.samplers

    return list(comfy.samplers.SCHEDULER_NAMES)


def sampler_names() -> list[str]:
    """Every sampler id we can run: comfy's, plus anything a plugin added."""
    names = comfy_sampler_names()
    names += [n for n in registry.names("samplers") if n not in names]
    return names


def scheduler_names() -> list[str]:
    register_builtin_schedulers()
    names = comfy_scheduler_names()
    names += [n for n in registry.names("schedulers") if n not in names]
    return names


def _listing(names: list[str], display: dict[str, str]) -> list[dict[str, str]]:
    out = []
    for name in names:
        label = display.get(name)
        if label is None:
            label = _auto_display(name)
            log.debug("no A1111 display name for %r, showing %r", name, label)
        out.append({"id": name, "label": label})
    return out


def sampler_list() -> list[dict[str, str]]:
    """``[{"id": "dpmpp_2m", "label": "DPM++ 2M"}, ...]`` for the API."""
    return _listing(sampler_names(), SAMPLER_DISPLAY)


def scheduler_list() -> list[dict[str, str]]:
    return _listing(scheduler_names(), SCHEDULER_DISPLAY)


# ---------------------------------------------------------------------------
# name mapping
# ---------------------------------------------------------------------------
def _reverse(display: dict[str, str]) -> dict[str, str]:
    return {label.lower(): name for name, label in display.items()}


def sampler_display_name(name: str) -> str:
    """comfy id (or an alias) -> the name that goes into infotext."""
    resolved = resolve_sampler(name, default=None)
    if resolved is None:
        return name
    return SAMPLER_DISPLAY.get(resolved, _auto_display(resolved))


def scheduler_display_name(name: str) -> str:
    resolved = resolve_scheduler(name, default=None)
    if resolved is None:
        return name
    return SCHEDULER_DISPLAY.get(resolved, _auto_display(resolved))


def resolve_sampler(name: str, default: str | None = "euler") -> str | None:
    """Accept a comfy id, an A1111 display name or a known alias.

    Returns the comfy id, or *default* when nothing matches.
    """
    if not name:
        return default
    raw = str(name).strip()
    lowered = raw.lower()

    known = set(sampler_names()) if _engine_ready() else set(SAMPLER_DISPLAY)
    if raw in known:
        return raw
    if lowered in known:
        return lowered

    reverse = _reverse(SAMPLER_DISPLAY)
    if lowered in reverse:
        return reverse[lowered]
    if lowered in SAMPLER_ALIASES:
        return SAMPLER_ALIASES[lowered]

    # "DPM++ 2M Karras" -> sampler "DPM++ 2M" with a Karras schedule
    base, _ = split_embedded_schedule(raw)
    if base != raw:
        return resolve_sampler(base, default)

    # an auto-generated label for a sampler we have not named yet
    for candidate in known:
        if _auto_display(candidate).lower() == lowered:
            return candidate
    return default


def resolve_scheduler(name: str, default: str | None = "normal") -> str | None:
    if not name:
        return default
    raw = str(name).strip()
    lowered = raw.lower()

    known = set(scheduler_names()) if _engine_ready() else set(SCHEDULER_DISPLAY)
    if raw in known:
        return raw
    if lowered in known:
        return lowered

    reverse = _reverse(SCHEDULER_DISPLAY)
    if lowered in reverse:
        return reverse[lowered]
    if lowered in SCHEDULER_ALIASES:
        return SCHEDULER_ALIASES[lowered]
    for candidate in known:
        if _auto_display(candidate).lower() == lowered:
            return candidate
    return default


def split_embedded_schedule(name: str) -> tuple[str, str | None]:
    """``"DPM++ 2M Karras"`` -> ``("DPM++ 2M", "karras")``.

    A1111 before 1.7 had no separate "Schedule type" field and encoded it in
    the sampler name; plenty of infotext in the wild still looks like that.
    """
    raw = str(name).strip()
    for suffix, scheduler in _NAME_EMBEDDED_SCHEDULE.items():
        if raw.lower().endswith(" " + suffix):
            return raw[: -(len(suffix) + 1)].strip(), scheduler
    return raw, None


def _engine_ready() -> bool:
    """True once the vendored core is importable in this process."""
    import sys

    return "comfy.samplers" in sys.modules


# ---------------------------------------------------------------------------
# sigmas
# ---------------------------------------------------------------------------
def is_cfgpp(sampler: str) -> bool:
    """CFG++ samplers want a much lower CFG scale; the UI warns about it."""
    return (resolve_sampler(sampler, default="") or "").endswith(
        ("_cfg_pp", "cfgpp_ud10_ab")
    )


def sigmas_for(
    model,
    sampler: str,
    scheduler: str,
    steps: int,
    denoise: float = 1.0,
):
    """The sigma schedule for one sampling pass.

    Mirrors ``comfy.samplers.KSampler.set_steps``: a denoise below 1 computes
    a longer schedule and keeps its tail, which is what makes hires fix and
    img2img land on the same sigmas A1111 uses.
    """
    import torch

    import comfy.samplers

    register_builtin_schedulers()
    sampler_name = resolve_sampler(sampler)
    scheduler_name = resolve_scheduler(scheduler)

    if denoise <= 0.0:
        return torch.FloatTensor([])
    total = steps if denoise > 0.9999 else int(steps / denoise)

    discard_penultimate = (
        sampler_name in comfy.samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS
    )
    request = total + 1 if discard_penultimate else total

    model_sampling = model.get_model_object("model_sampling")
    extra: Callable | None = registry.get("schedulers", scheduler_name)
    if extra is not None:
        sigmas = extra(model_sampling, request)
    else:
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler_name, request)

    if discard_penultimate:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    if denoise <= 0.9999:
        sigmas = sigmas[-(steps + 1):]
    return sigmas
