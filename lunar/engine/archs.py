"""Which model family a checkpoint is, and how to sample it.

Detection is comfy's -- it already reads ``v_pred`` and ``ztsnr`` out of the
state dict and picks the right ``model_sampling`` -- so Lunar does not
second-guess it. What this module adds is:

* a **name** for what was detected, logged on load and shown in the UI,
* the two **settings overrides** A1111 users expect ("Force prediction type",
  "ZTSNR"), applied by patching ``model_sampling`` after the load,
* an **arch registry** (the Phase-1 ``model_archs`` table) so that a future
  plugin can add e.g. Flux by registering one entry here rather than by
  touching the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..core.log import get_logger
from ..plugins.registry import registry

log = get_logger(__name__)

#: what the user may force. "flow" is reported, never forced: a rectified-flow
#: model has no eps/v-pred marker keys to override.
PREDICTION_CHOICES = ("auto", "eps", "v_pred")
ZTSNR_CHOICES = ("auto", "on", "off")


@dataclass(frozen=True)
class ArchInfo:
    """What Lunar knows about a loaded checkpoint."""

    name: str
    label: str
    prediction: str
    ztsnr: bool
    latent_channels: int = 4
    #: native training resolution, used only for "resize seed from" defaults
    base_size: int = 1024
    #: lowest CLIP layer this family may be skipped to. SDXL's text encoders
    #: are trained on the penultimate layer, so "clip skip 1" there still
    #: means layer -2 -- the same minimum Forge Classic applies.
    min_clip_skip: int = 1
    #: tokens per text-encoder chunk, for the prompt box's chunk marks and its
    #: "N/75" readout. None when this family does not chunk its prompt.
    chunk_tokens: int | None = 75
    #: False for families whose text encoder is not CLIP at all, so there are
    #: no layers to stop short of and the clip-skip number means nothing.
    supports_clip_skip: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "prediction": self.prediction,
            "ztsnr": self.ztsnr,
            "latent_channels": self.latent_channels,
            "base_size": self.base_size,
            "min_clip_skip": self.min_clip_skip,
            "chunk_tokens": self.chunk_tokens,
            "supports_clip_skip": self.supports_clip_skip,
        }


@dataclass(frozen=True)
class ArchSpec:
    """A registered model family.

    ``matches(model)`` gets the loaded comfy ``ModelPatcher`` and says whether
    this family owns it. ``describe(model, prediction, ztsnr)`` turns it into
    an :class:`ArchInfo`.
    """

    name: str
    label: str
    matches: Callable[[Any], bool]
    base_size: int = 1024
    latent_channels: int = 4
    #: see :attr:`ArchInfo.min_clip_skip`
    min_clip_skip: int = 1
    #: see :attr:`ArchInfo.chunk_tokens`
    chunk_tokens: int | None = 75
    #: see :attr:`ArchInfo.supports_clip_skip`
    supports_clip_skip: bool = True


# ---------------------------------------------------------------------------
# detection helpers
# ---------------------------------------------------------------------------
def _config_name(model: Any) -> str:
    try:
        return type(model.model.model_config).__name__
    except Exception:  # pragma: no cover - defensive
        return ""


def _base_name(model: Any) -> str:
    try:
        return type(model.model).__name__
    except Exception:  # pragma: no cover
        return ""


def prediction_type(model: Any) -> str:
    """``"eps"``, ``"v_pred"`` or ``"flow"``, read off ``model_sampling``.

    ``CONST`` is comfy's rectified-flow parameterisation (Flux, Wan, Anima and
    every other ``ModelType.FLOW`` model). It is checked first, and it is not
    a subclass of either of the other two, so calling such a model "eps" --
    which is what this returned before -- was simply wrong.
    """
    import comfy.model_sampling

    sampling = model.get_model_object("model_sampling")
    if isinstance(sampling, comfy.model_sampling.CONST):
        return "flow"
    if isinstance(sampling, comfy.model_sampling.V_PREDICTION):
        return "v_pred"
    return "eps"


#: sigma_max above this means the schedule was rescaled to zero terminal SNR.
#: comfy's rescale lands at ~4518; an ordinary SDXL schedule tops out near 157.
ZTSNR_SIGMA_TELL = 1000.0


def has_ztsnr(model: Any) -> bool:
    """True when the sigma table has been rescaled to zero terminal SNR.

    ``ModelSamplingDiscrete`` records the decision on itself, so read that
    first -- it is the fact rather than an inference. The sigma tell is the
    fallback for sampling classes that do not keep the flag.
    """
    try:
        sampling = model.get_model_object("model_sampling")
    except Exception:  # pragma: no cover - defensive
        return False

    flag = getattr(sampling, "zsnr", None)
    if flag is not None:
        return bool(flag)

    try:
        sigmas = sampling.sigmas
        return bool(
            float(sigmas[-1]) > ZTSNR_SIGMA_TELL or not bool(sigmas.isfinite().all())
        )
    except Exception:  # pragma: no cover - defensive
        return False


# ---------------------------------------------------------------------------
# built-in families
# ---------------------------------------------------------------------------
def _is_sdxl(model: Any) -> bool:
    return _base_name(model) in {"SDXL", "SDXL_instructpix2pix"} or _config_name(
        model
    ).startswith("SDXL")


def _is_sdxl_refiner(model: Any) -> bool:
    return _base_name(model) == "SDXLRefiner" or _config_name(model) == "SDXLRefiner"


def _is_sd15(model: Any) -> bool:
    return _config_name(model) in {"SD15", "SD20", "SD21UnclipL", "SD21UnclipH"}


def _unet_config(model: Any) -> dict:
    try:
        return dict(model.model.model_config.unet_config or {})
    except Exception:  # pragma: no cover - defensive
        return {}


def _is_anima(model: Any) -> bool:
    """Anima: a split diffusion model with a Qwen3-0.6B text encoder.

    Both tells come from comfy itself -- the ``Anima`` config class and the
    ``image_model: "anima"`` key ``model_detection`` writes -- so a checkpoint
    comfy recognises is recognised here, and one it does not is not guessed at.
    """
    if _config_name(model) == "Anima" or _base_name(model) == "Anima":
        return True
    return str(_unet_config(model).get("image_model", "")).lower() == "anima"


BUILTIN_ARCHS: tuple[ArchSpec, ...] = (
    ArchSpec("sdxl", "SDXL", _is_sdxl, base_size=1024, min_clip_skip=2),
    ArchSpec(
        "sdxl_refiner",
        "SDXL Refiner",
        _is_sdxl_refiner,
        base_size=1024,
        min_clip_skip=2,
    ),
    ArchSpec("sd15", "SD 1.x / 2.x", _is_sd15, base_size=512, min_clip_skip=1),
    # A 16-channel, 3-dimensional (Wan 2.1) latent, a rectified-flow schedule
    # and a Qwen3 text encoder that is not CLIP: no clip skip, and no 75-token
    # chunking, so BREAK means nothing to it.
    ArchSpec(
        "anima",
        "Anima",
        _is_anima,
        base_size=1024,
        latent_channels=16,
        chunk_tokens=None,
        supports_clip_skip=False,
    ),
)


def register_builtin_archs() -> None:
    """Populate the ``model_archs`` registry. Idempotent."""
    for spec in BUILTIN_ARCHS:
        if registry.get("model_archs", spec.name) is None:
            registry.add("model_archs", spec.name, spec)


def describe(model: Any) -> ArchInfo:
    """Identify a loaded model. Falls back to an honest "unknown"."""
    register_builtin_archs()

    prediction = prediction_type(model)
    ztsnr = has_ztsnr(model)

    for name in registry.names("model_archs"):
        spec = registry.get("model_archs", name)
        try:
            if spec.matches(model):
                return ArchInfo(
                    name=spec.name,
                    label=spec.label,
                    prediction=prediction,
                    ztsnr=ztsnr,
                    latent_channels=spec.latent_channels,
                    base_size=spec.base_size,
                    min_clip_skip=getattr(spec, "min_clip_skip", 1),
                    chunk_tokens=getattr(spec, "chunk_tokens", 75),
                    supports_clip_skip=getattr(spec, "supports_clip_skip", True),
                )
        except Exception:  # pragma: no cover - a bad plugin matcher
            log.exception("arch matcher %r failed", name)

    fallback = _config_name(model) or _base_name(model) or "unknown"
    return ArchInfo(
        name=fallback.lower(),
        label=fallback,
        prediction=prediction,
        ztsnr=ztsnr,
    )


# ---------------------------------------------------------------------------
# overrides
# ---------------------------------------------------------------------------
def apply_overrides(
    model: Any,
    prediction: str = "auto",
    ztsnr: str = "auto",
) -> Any:
    """Force the prediction type and/or ZTSNR, A1111-style.

    Returns a patched clone when anything changed, otherwise *model* itself.
    Some v-pred checkpoints ship without the ``v_pred`` key (or with it, but
    without ``ztsnr`` when they were in fact trained with it), and the
    symptom -- washed-out or solid-grey images -- is unhelpful, so the user
    needs a switch.
    """
    prediction = (prediction or "auto").strip().lower()
    ztsnr = (ztsnr or "auto").strip().lower()
    if prediction not in PREDICTION_CHOICES:
        prediction = "auto"
    if ztsnr not in ZTSNR_CHOICES:
        ztsnr = "auto"
    if prediction == "auto" and ztsnr == "auto":
        return model

    import comfy.model_sampling

    current_prediction = prediction_type(model)
    current_ztsnr = has_ztsnr(model)
    target_prediction = current_prediction if prediction == "auto" else prediction
    target_ztsnr = current_ztsnr if ztsnr == "auto" else ztsnr == "on"

    if target_prediction == current_prediction and target_ztsnr == current_ztsnr:
        return model

    existing = model.get_model_object("model_sampling")
    base = type(existing).__mro__
    discrete = comfy.model_sampling.ModelSamplingDiscrete
    if not any(issubclass(cls, discrete) for cls in base if isinstance(cls, type)):
        log.warning(
            "prediction/ZTSNR override is only supported on discrete-sigma "
            "models; leaving %s alone",
            type(existing).__name__,
        )
        return model

    sampling_type = (
        comfy.model_sampling.V_PREDICTION
        if target_prediction == "v_pred"
        else comfy.model_sampling.EPS
    )

    class ModelSamplingOverride(discrete, sampling_type):
        pass

    # zsnr=False builds the plain schedule; we then rescale (or not) below, so
    # that turning ZTSNR *off* on a checkpoint that had it also works.
    patched = ModelSamplingOverride(model.model.model_config, zsnr=False)
    if target_ztsnr:
        patched.set_sigmas(
            comfy.model_sampling.rescale_zero_terminal_snr_sigmas(patched.sigmas)
        )
    # Keep the flag truthful: has_ztsnr() and anything downstream read it.
    patched.zsnr = target_ztsnr

    clone = model.clone()
    clone.add_object_patch("model_sampling", patched)
    log.info(
        "arch override applied: prediction %s -> %s, ztsnr %s -> %s",
        current_prediction,
        target_prediction,
        current_ztsnr,
        target_ztsnr,
    )
    return clone
