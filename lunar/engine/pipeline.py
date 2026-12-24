"""txt2img, with hires fix.

The shape of a job:

    prompt -> conditioning -> noise -> sample -> [hires] -> VAE
    -> PNG + infotext

Everything a Forge Classic user can set on the txt2img tab is a field on
:class:`Txt2ImgRequest`, and every field that ends up in the image is written
into its infotext, so a result can always be reproduced from the file alone.

Interrupts are checked by comfy itself on every op (``comfy.ops.run_every_op``
calls ``throw_exception_if_processing_interrupted``), so a soft stop lands
inside a step rather than after it -- including part-way through a VAE decode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.log import get_logger
from ..core.settings import get_settings
from . import (
    archs,
    img2img_ops,
    infotext as infotext_module,
    models,
    noise as noise_module,
    output,
    perf,
    preview,
    prompt as prompt_module,
    samplers,
    upscalers,
    vram,
    wildcards as wildcards_module,
)

log = get_logger(__name__)


class Interrupted(RuntimeError):
    """The user pressed stop. Not an error, just an early exit."""


def upscale_request(request) -> Any:
    """The finished-frame upscale as an ``ExtrasRequest``, or ``None``.

    ``None`` whenever the block is absent, malformed, or simply not enabled,
    which is the case that has to stay byte-for-byte what it always was.
    """
    block = getattr(request, "upscale", None)
    if not isinstance(block, dict) or not block.get("enabled"):
        return None

    import dataclasses

    from . import extras as extras_module

    skip = {"image", "save", "job_id", "extra", "enabled"}
    known = {f.name for f in dataclasses.fields(extras_module.ExtrasRequest)} - skip
    return extras_module.ExtrasRequest(
        **{k: v for k, v in block.items() if k in known}, save=False
    )


@dataclass
class Txt2ImgRequest:
    """One txt2img job, all Forge Classic fields."""

    prompt: str = ""
    negative_prompt: str = ""

    checkpoint: str | None = None
    #: only for a ``diffusion_models/...`` checkpoint, which has no text
    #: encoder of its own. A file under ``paths.text_encoders``.
    text_encoder: str = ""
    vae: str = "Automatic"

    sampler: str = "euler"
    scheduler: str = "normal"
    steps: int = 20
    cfg_scale: float = 7.0
    rescale_cfg: float = 0.0

    width: int = 1024
    height: int = 1024

    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    seed_resize_from_w: int = 0
    seed_resize_from_h: int = 0

    batch_size: int = 1
    batch_count: int = 1

    clip_skip: int = 2
    rng: str = ""
    ensd: int = 0
    emphasis: str = ""

    # --- hires fix ---
    enable_hr: bool = False
    hr_upscaler: str = "Latent"
    hr_steps: int = 0  # 0 = same as the first pass
    hr_denoising_strength: float = 0.5
    hr_scale: float = 2.0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint: str = ""
    hr_sampler: str = ""  # "" = use same
    hr_scheduler: str = ""
    hr_cfg_scale: float = 0.0  # 0 = same
    hr_rescale_cfg: float = -1.0  # <0 = same
    hr_prompt: str = ""
    hr_negative_prompt: str = ""

    #: wildcard name to its words, read from config/wildcards.json by the
    #: server when it built the job. ``__Name__`` in any prompt field draws
    #: one word per image (see :mod:`lunar.engine.wildcards`). A card with
    #: its own seed comes as ``{"words": [...], "seed": n}``.
    wildcards: dict[str, Any] = field(default_factory=dict)

    # --- post-generation upscale (Extras, run on the finished frame) ---
    #: ``None`` or a dict of :class:`lunar.engine.extras.ExtrasRequest` fields
    #: plus ``enabled``. Off unless ``enabled`` is true.
    upscale: dict[str, Any] | None = None

    # --- character reference (SDXL, first pass only; see reference.py) ---
    #: base64 text; empty means off
    reference_image: str = field(default="", repr=False)
    reference_character: float = .95
    reference_style: float = .25
    reference_color: float = .12
    reference_start: float = 0.0
    reference_layout: float = 0.0
    reference_medium: str = "prompt"
    reference_follow: bool = False
    reference_detail: float = 0.0
    #: left, top, right, bottom of the picture, 0 to 1
    reference_box: tuple[float, float, float, float] | None = None

    save: bool = True
    job_id: str = "txt2img"

    def hr_target(self) -> tuple[int, int]:
        """Final size after hires fix, always a multiple of 8."""
        if self.hr_resize_x and self.hr_resize_y:
            width, height = int(self.hr_resize_x), int(self.hr_resize_y)
        else:
            width = int(self.width * self.hr_scale)
            height = int(self.height * self.hr_scale)
        return (width // 8) * 8, (height // 8) * 8


@dataclass
class Img2ImgRequest(Txt2ImgRequest):
    """One img2img or inpainting job.

    Everything txt2img takes, plus the picture to start from. The hires-fix
    fields are inherited but ignored: a second pass at a higher resolution is
    exactly what img2img already is, and A1111 does not offer it here either.
    """

    #: the picture to work from: a PIL image, PNG/JPEG bytes, or base64 text
    init_image: Any = None
    #: optional mask, same formats. White is what gets repainted.
    mask: Any = None

    denoising_strength: float = 0.75
    resize_mode: int = 0

    mask_blur: int = 4
    inpainting_mask_invert: bool = False
    #: 0 fill, 1 original, 2 latent noise, 3 latent nothing
    inpainting_fill: int = 1
    inpaint_full_res: bool = False
    inpaint_full_res_padding: int = 32

    job_id: str = "img2img"


# ---------------------------------------------------------------------------
# CFG
# ---------------------------------------------------------------------------
def apply_rescale_cfg(model: Any, multiplier: float) -> Any:
    """RescaleCFG: pull the CFG result's variance back towards the cond's.

    High CFG over-saturates and burns highlights; rescaling to the
    conditional's standard deviation and blending back by *multiplier* is the
    standard fix (Lin et al., "Common Diffusion Noise Schedules"). Implemented
    here rather than imported from ``comfy_extras`` so the vendored tree stays
    node-free.
    """
    if not multiplier or multiplier <= 0:
        return model

    import torch

    import comfy.model_sampling

    model_sampling = model.get_model_object("model_sampling")
    is_flow = isinstance(model_sampling, comfy.model_sampling.CONST)

    def rescale(args):
        x_orig = args["input"]
        cond_scale = args["cond_scale"]

        if is_flow:
            x0_cond = args["cond_denoised"]
            x0_uncond = args["uncond_denoised"]
            x0_cfg = x0_uncond + cond_scale * (x0_cond - x0_uncond)
            dims = tuple(range(1, x0_cond.ndim))
            ro_pos = x0_cond.std(dim=dims, keepdim=True)
            ro_cfg = x0_cfg.std(dim=dims, keepdim=True).clamp(min=1e-8)
            rescaled = x0_cfg * (ro_pos / ro_cfg)
            final = multiplier * rescaled + (1.0 - multiplier) * x0_cfg
            return x_orig - final

        cond = args["cond"]
        uncond = args["uncond"]
        sigma = args["sigma"].view(
            args["sigma"].shape[:1] + (1,) * (cond.ndim - 1)
        )

        # The rescale is defined on v-prediction output, so convert first.
        x = x_orig / (sigma * sigma + 1.0)
        cond_v = ((x - (x_orig - cond)) * (sigma**2 + 1.0) ** 0.5) / sigma
        uncond_v = ((x - (x_orig - uncond)) * (sigma**2 + 1.0) ** 0.5) / sigma

        x_cfg = uncond_v + cond_scale * (cond_v - uncond_v)
        ro_pos = torch.std(cond_v, dim=(1, 2, 3), keepdim=True)
        ro_cfg = torch.std(x_cfg, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        rescaled = x_cfg * (ro_pos / ro_cfg)
        final = multiplier * rescaled + (1.0 - multiplier) * x_cfg
        return x_orig - (x - final * sigma / (sigma * sigma + 1.0) ** 0.5)

    clone = model.clone()
    clone.set_model_sampler_cfg_function(rescale)
    return clone


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
@dataclass
class _Progress:
    """Turns comfy's per-step callback into Lunar events."""

    emit: Callable[[dict], None] | None
    job_id: str
    previews: preview.PreviewEmitter | None
    total: int
    offset: int = 0
    grand_total: int = 0
    interrupt: Any = None
    watch: Any = None
    started: float = field(default_factory=time.time)
    #: set when a Skip ended a pass early, so no further pass is run on it
    skipped: bool = False

    def __call__(self, step: int, denoised, x, total_steps: int) -> None:
        # This is the one place inside sampling that runs Lunar's own code, so
        # it is where a pending stop gets handed to comfy. comfy checks its
        # flag on every op (comfy.ops.run_every_op), so the abort lands part
        # way through the *next* step rather than at the end of the job.
        if self.interrupt is not None and self.interrupt.is_set():
            perf.raise_if_interrupted(self.interrupt)
        # Skip ends the pass here and keeps the sampler's current estimate.
        if perf.skip_requested() and denoised is not None:
            raise perf.SkipSampling(denoised)

        done = self.offset + step + 1
        overall = self.grand_total or self.total
        elapsed = max(1e-6, time.time() - self.started)
        rate = done / elapsed
        usage = vram.snapshot()
        if self.emit is not None:
            self.emit(
                {
                    "type": "progress",
                    "job_id": self.job_id,
                    "step": done,
                    "steps": overall,
                    "progress": min(1.0, done / max(1, overall)),
                    "it_s": round(rate, 3),
                    "eta": round(max(0.0, (overall - done) / rate), 1),
                    "vram": usage,
                }
            )
        if self.watch is not None:
            self.watch.check()
        if self.previews is not None and self.previews.should_send(step, total_steps):
            self.previews.send(self.job_id, done, overall, denoised)


def _sample(
    model,
    noise,
    latent,
    positive,
    negative,
    sigmas,
    sampler_name: str,
    cfg: float,
    seed: int,
    callback,
    noise_mask=None,
):
    """One sampling pass.

    *noise_mask* is inpainting's: comfy calls it ``denoise_mask`` and reads it
    as "1 = free to change, 0 = hold the input latent", reshaping whatever it
    is given to the latent's size (``comfy.utils.reshape_mask``), so a
    pixel-resolution ``[B, 1, H, W]`` float tensor is fine. txt2img passes
    ``None`` and nothing about its path changes.
    """
    import comfy.sample
    import comfy.samplers

    sampler = comfy.samplers.sampler_object(sampler_name)
    try:
        return comfy.sample.sample_custom(
            model,
            noise,
            cfg,
            sampler,
            sigmas,
            positive,
            negative,
            latent,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=True,
            seed=seed,
        )
    except perf.SkipSampling as stop:
        return _skipped_latent(model, stop.denoised, callback)


def _skipped_latent(model, denoised, callback):
    """What a pass that was skipped hands on: its estimate so far.

    The callback's ``denoised`` is in the model's own scaling, where a finished
    pass returns the latent already converted back, so the same conversion is
    applied here. The flag is cleared on the way out: one press of Skip ends
    one pass, and the next batch runs in full.
    """
    import comfy.model_management as mm
    import torch

    perf.clear_skip()
    if callback is not None:
        callback.skipped = True
    log.info("sampling skipped; keeping the picture as it stands")
    latent = model.model.process_latent_out(denoised.to(torch.float32))
    return latent.to(mm.intermediate_device())


def _end_of_job_cleanup() -> None:
    """Hand back what the job itself leaked, and nothing else.

    A job builds conditioning, latents, a sampler and -- with hires or an
    upscale -- a second set of all three, and the blocks those used stay in
    torch's caching allocator afterwards. None of this touches the resident
    model: ``cleanup_models_gc`` only collects patchers comfy is already the
    last holder of, and ``soft_empty_cache`` returns free blocks to the
    driver. Cheap enough to run after every job, and it must never be what
    turns a finished generation into an error.
    """
    import gc

    try:
        import comfy.model_management as mm

        gc.collect()
        collect = getattr(mm, "cleanup_models_gc", None)
        if collect is not None:
            collect()
        mm.soft_empty_cache()
    except Exception:  # pragma: no cover - a cleanup must not fail a job
        log.debug("end-of-job cleanup did not finish", exc_info=True)


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------
def generate(
    request: Txt2ImgRequest,
    emit: Callable[[dict], None] | None = None,
    interrupt: Any = None,
    keep_pil: bool = False,
) -> dict[str, Any]:
    """Run one txt2img job and return paths plus infotext.

    ``keep_pil`` adds the finished PIL images under the private ``_pil`` key.
    Only an in-process caller may ask for it -- the X/Y/Z script needs the
    pixels to build its grid, and a saved file is not enough when the cells
    are not being saved at all. The key never crosses the IPC boundary: the
    command that sets the flag strips it before answering the server.
    """
    import comfy.model_management as mm

    settings = get_settings()
    perf.apply()
    perf.clear_interrupt()
    vram.apply_cap()
    vram.reset_peak()

    started = time.time()
    request = _normalise(request, settings)

    vram.preflight(
        request.width,
        request.height,
        request.batch_size,
        request.hr_scale if request.enable_hr else 1.0,
        emit=emit,
        job_id=request.job_id,
    )

    vram.stage("job start")
    loaded = _prepare_checkpoint(request)
    vram.stage("checkpoint ready")

    images: list[dict[str, Any]] = []
    infotexts: list[str] = []
    seeds: list[int] = []
    pil: list[Any] = []
    # Seconds each batch-count iteration took, for the generation log.
    batch_times: list[float] = []

    base_spec = noise_module.SeedSpec(
        seed=request.seed,
        subseed=request.subseed,
        subseed_strength=request.subseed_strength,
        seed_resize_from_w=request.seed_resize_from_w,
        seed_resize_from_h=request.seed_resize_from_h,
    ).resolved()

    if emit is not None:
        emit(
            {
                "type": "job_start",
                "job_id": request.job_id,
                "steps": _total_steps(request),
                "batch_count": request.batch_count,
                "batch_size": request.batch_size,
            }
        )

    # Unknown wildcard names already reported, so a batch count of 50 says so once.
    warned: list[list[str]] = []
    try:
        for batch_index in range(max(1, request.batch_count)):
            _check_interrupt(interrupt)
            batch_started = time.time()
            spec = noise_module.SeedSpec(**vars(base_spec))
            spec.seed = base_spec.seed + batch_index * request.batch_size
            spec.subseed = base_spec.subseed + batch_index * request.batch_size
            image_seed = spec.seed
            spec = noise_module.apply_ensd(spec, request.ensd)

            # Wildcards draw per image, so each image needs its own text and
            # its own conditioning. The batch first tries one sampler pass
            # with each image's conditioning stacked along the batch; when
            # that is not safe (see "a wildcard batch in one sampler pass")
            # it runs one image at a time, each on exactly the seed it would
            # have had in the batch.
            # A prompt without wildcards keeps the single run and the single
            # encode.
            runs = wildcards_module.split_batch(request, spec, image_seed)
            if len(runs) > 1 and _wildcard_batch_allowed(request, loaded):
                for _, _, unknown in runs:
                    if unknown and emit is not None and unknown not in warned:
                        warned.append(unknown)
                        emit(
                            {
                                "type": "wildcard_warning",
                                "job_id": request.job_id,
                                "names": unknown,
                                "message": "no wildcard called "
                                + ", ".join(f"__{name}__" for name in unknown)
                                + "; left as written",
                            }
                        )
                batch = _run_batch(
                    request,
                    loaded,
                    spec,
                    emit,
                    interrupt,
                    keep_pil,
                    per_image=[run_request for run_request, _, _ in runs],
                )
                if batch is not None:
                    images.extend(batch["images"])
                    infotexts.extend(batch["infotexts"])
                    seeds.extend(batch["seeds"])
                    pil.extend(batch.get("pil", []))
                    batch_times.append(round(time.time() - batch_started, 3))
                    continue
            for run_request, run_spec, unknown in runs:
                if unknown and emit is not None and unknown not in warned:
                    warned.append(unknown)
                    emit(
                        {
                            "type": "wildcard_warning",
                            "job_id": request.job_id,
                            "names": unknown,
                            "message": "no wildcard called "
                            + ", ".join(f"__{name}__" for name in unknown)
                            + "; left as written",
                        }
                    )
                batch = _run_batch(
                    run_request, loaded, run_spec, emit, interrupt, keep_pil
                )
                images.extend(batch["images"])
                infotexts.extend(batch["infotexts"])
                seeds.extend(batch["seeds"])
                pil.extend(batch.get("pil", []))
            batch_times.append(round(time.time() - batch_started, 3))
    except mm.InterruptProcessingException as exc:
        log.info("job %s interrupted", request.job_id)
        if emit is not None:
            emit({"type": "job_end", "job_id": request.job_id, "status": "interrupted"})
        return _with_pil(
            {
                "status": "interrupted",
                "job_id": request.job_id,
                "images": images,
                "infotexts": infotexts,
                "seeds": seeds,
                "elapsed": time.time() - started,
            },
            pil,
            keep_pil,
        )
    except Interrupted:
        if emit is not None:
            emit({"type": "job_end", "job_id": request.job_id, "status": "interrupted"})
        return _with_pil(
            {
                "status": "interrupted",
                "job_id": request.job_id,
                "images": images,
                "infotexts": infotexts,
                "seeds": seeds,
                "elapsed": time.time() - started,
            },
            pil,
            keep_pil,
        )
    except mm.OOM_EXCEPTION as exc:
        log.error("out of memory: %s", str(exc).splitlines()[0])
        models.unload_all()
        preview.unload()
        upscalers.unload_models()
        mm.soft_empty_cache(force=True)
        message = str(exc).splitlines()[0]
        if emit is not None:
            emit(
                {
                    "type": "job_end",
                    "job_id": request.job_id,
                    "status": "error",
                    "error": message,
                    "oom": True,
                }
            )
        return _with_pil(
            {
                "status": "error",
                "job_id": request.job_id,
                "error": message,
                "oom": True,
                "images": images,
                "infotexts": infotexts,
                "seeds": seeds,
                "elapsed": time.time() - started,
            },
            pil,
            keep_pil,
        )
    finally:
        perf.clear_interrupt()
        if upscale_request(request) is not None:
            # A spandrel upscaler is only wanted for the length of the job,
            # and it is the one model here the sampler will never reuse.
            upscalers.unload_models()
        _end_of_job_cleanup()

    elapsed = time.time() - started
    usage = vram.snapshot()
    if emit is not None:
        emit(
            {
                "type": "job_end",
                "job_id": request.job_id,
                "status": "completed",
                "images": images,
                "elapsed": round(elapsed, 2),
                "batch_times": batch_times,
                "vram": usage,
            }
        )
    log.info(
        "job %s done: %s image(s) in %.1fs%s",
        request.job_id,
        len(images),
        elapsed,
        (
            ", peak VRAM %.1f GB" % (usage["peak_reserved"] / vram.GB)
            if usage.get("available")
            else ""
        ),
    )
    return _with_pil(
        {
            "status": "completed",
            "job_id": request.job_id,
            "images": images,
            "infotexts": infotexts,
            "seeds": seeds,
            "elapsed": elapsed,
            "batch_times": batch_times,
            "vram": usage,
        },
        pil,
        keep_pil,
    )


def _with_pil(result: dict[str, Any], pil: list, keep_pil: bool) -> dict[str, Any]:
    """Attach the PIL images, under a key that must not leave this process."""
    if keep_pil:
        result["_pil"] = pil
    return result


def _normalise(request: Txt2ImgRequest, settings) -> Txt2ImgRequest:
    request.width = max(64, (int(request.width) // 8) * 8)
    request.height = max(64, (int(request.height) // 8) * 8)
    request.steps = max(1, int(request.steps))
    request.batch_size = max(1, int(request.batch_size))
    request.batch_count = max(1, int(request.batch_count))
    request.sampler = samplers.resolve_sampler(request.sampler) or "euler"
    request.scheduler = samplers.resolve_scheduler(request.scheduler) or "normal"
    if not request.rng:
        request.rng = settings.get_str("engine.rng_source", "gpu")
    if not request.emphasis:
        request.emphasis = settings.get_str("engine.emphasis", "original")
    if not request.ensd:
        request.ensd = settings.get_int("engine.ensd", 0)
    if isinstance(request, Img2ImgRequest):
        # Hires fix is a second img2img pass; offering it *inside* img2img
        # would just be two denoises with one set of controls.
        request.enable_hr = False
        request.denoising_strength = min(
            1.0, max(0.0, float(request.denoising_strength))
        )
        request.resize_mode = int(request.resize_mode)
        request.mask_blur = max(0, int(request.mask_blur))
        request.inpainting_fill = int(request.inpainting_fill)
        request.inpaint_full_res_padding = max(0, int(request.inpaint_full_res_padding))
    return request


def _total_steps(request: Txt2ImgRequest) -> int:
    per_image = request.steps
    if request.enable_hr:
        per_image += request.hr_steps or request.steps
    return per_image * request.batch_count


def _check_interrupt(interrupt) -> None:
    if interrupt is not None and interrupt.is_set():
        raise Interrupted()


# ---------------------------------------------------------------------------
# latent shape
#
# Not every family samples a 4-channel BCHW latent. comfy's ``latent_format``
# is the authority on both numbers: ``latent_channels`` (16 for Anima's Wan 2.1
# format) and ``latent_dimensions``, which is 3 for the video-shaped formats
# that expect [B, C, T, H, W] even when there is only one frame to make. Both
# are read off the loaded model rather than hardcoded, so a family Lunar has
# no arch entry for still gets a latent of the right shape.
# ---------------------------------------------------------------------------
def latent_format_of(loaded) -> Any:
    try:
        return loaded.model.model.latent_format
    except Exception:  # pragma: no cover - defensive
        return None


def empty_latent_shape(loaded, width: int, height: int, batch_size: int) -> tuple:
    """The shape of the all-zero latent this model starts from."""
    fmt = latent_format_of(loaded)
    channels = getattr(fmt, "latent_channels", None) or getattr(
        loaded.arch, "latent_channels", 4
    )
    dimensions = int(getattr(fmt, "latent_dimensions", 2) or 2)
    spatial = (max(1, height // 8), max(1, width // 8))
    if dimensions >= 3:
        # One frame: a still image is a one-frame video to these models.
        return (batch_size, int(channels), 1, *spatial)
    return (batch_size, int(channels), *spatial)


def _starting_noise(latent, spec: noise_module.SeedSpec, rng: str):
    """The per-image starting noise, in whatever shape the latent has.

    ``make_noise`` works in BCHW because that is what the seed-resize and
    variation-seed rules are defined on. A [B, C, T, H, W] latent is noised
    frame by frame and folded back, so image *n* still gets ``seed + n``.
    """
    import torch

    shape = tuple(latent.shape)
    if len(shape) != 5:
        return noise_module.make_noise(
            shape, spec, rng, device="cpu", dtype=torch.float32
        )

    batch, channels, frames, height, width = shape
    flat = noise_module.make_noise(
        (batch * frames, channels, height, width),
        spec,
        rng,
        device="cpu",
        dtype=torch.float32,
    )
    return flat.reshape(batch, frames, channels, height, width).movedim(1, 2).contiguous()


def _frames_of(pixels):
    """A BHWC pixel tensor, whatever the decode handed back.

    A VAE with a 3-dimensional latent decodes to [B, T, H, W, C]; with one
    frame per image that is the same pictures with a size-1 axis in the way.
    """
    if pixels.ndim == 5:
        return pixels.reshape(-1, *tuple(pixels.shape[2:]))
    return pixels


def _prepare_checkpoint(request: Txt2ImgRequest):
    name = request.checkpoint or models.current_name()
    if not name:
        available = models.scan("checkpoints")
        if not available:
            raise RuntimeError(
                "no checkpoints found in models/checkpoints -- put a "
                ".safetensors file there and hit Refresh"
            )
        name = available[0]

    # A split diffusion model needs both of its companions named, and saying
    # which one is missing is the whole difference between a fixable message
    # and a puzzle.
    loaded = models.load_checkpoint(name, text_encoder=request.text_encoder)
    models.set_vae(request.vae)
    return loaded


def _run_batch(
    request: Txt2ImgRequest,
    loaded,
    spec: noise_module.SeedSpec,
    emit,
    interrupt,
    keep_pil: bool = False,
    per_image: list | None = None,
) -> dict[str, Any] | None:
    """One batch, inside the no-grad mode comfy expects.

    *per_image* is the wildcard case: one request per image of the batch,
    each with its own resolved prompts (from ``wildcards.split_batch``). The
    batch then samples once with each image's conditioning stacked along the
    batch, and each image gets its own infotext. ``None`` comes back, with
    nothing sampled, when the conditionings cannot be stacked safely; the
    caller then runs the images one by one as before.

    ComfyUI runs every node inside ``torch.inference_mode()``; Lunar drives
    the same code directly, so it has to establish that mode itself. Two
    things go wrong without it. The VAE decode builds an autograd graph it
    will never use -- on a 1024x1024 SDXL image that alone was 11 GB of the
    peak -- and comfy's tiled helpers, which *do* enter inference mode on
    their own, hand back tensors that the code around them may not then
    update in place.
    """
    import torch

    with torch.inference_mode():
        return _run_batch_inner(
            request, loaded, spec, emit, interrupt, keep_pil, per_image
        )


def _run_batch_inner(
    request: Txt2ImgRequest,
    loaded,
    spec: noise_module.SeedSpec,
    emit,
    interrupt,
    keep_pil: bool = False,
    per_image: list | None = None,
) -> dict[str, Any] | None:
    import torch

    import comfy.model_management as mm

    settings = get_settings()

    if per_image:
        # Every image must want the same LoRAs: they are patched onto the
        # one model the whole batch samples with.
        if len({_lora_set(one) for one in per_image}) != 1:
            log.info("wildcard batch: the images use different LoRAs, one at a time")
            return None
        source = per_image[0]
    else:
        source = request
    positive_text, positive_loras = prompt_module.extract_loras(source.prompt)
    negative_text, negative_loras = prompt_module.extract_loras(
        source.negative_prompt
    )
    models.apply_loras(loaded, positive_loras + negative_loras)
    vram.stage("loras applied")

    perf.bind_interrupt(interrupt)
    _check_interrupt(interrupt)

    model = perf.prepare_model(loaded.model)
    model = apply_rescale_cfg(model, request.rescale_cfg)

    base_min_clip_skip = getattr(loaded.arch, "min_clip_skip", 1)
    base_clip_skippable = getattr(loaded.arch, "supports_clip_skip", True)
    hr_prepared = None
    if per_image:
        stacked = _encode_per_image(request, loaded, per_image)
        if stacked is None:
            return None
        positive, negative, hr_prepared = stacked
    else:
        positive = prompt_module.encode(
            loaded.clip,
            positive_text,
            request.steps,
            request.emphasis,
            request.clip_skip,
            min_clip_skip=base_min_clip_skip,
            supports_clip_skip=base_clip_skippable,
        )
        negative = prompt_module.encode(
            loaded.clip,
            negative_text,
            request.steps,
            request.emphasis,
            request.clip_skip,
            min_clip_skip=base_min_clip_skip,
            supports_clip_skip=base_clip_skippable,
        )
    vram.stage("prompt encoded")

    init: dict[str, Any] | None = None
    noise_mask = None
    denoise = 1.0
    if isinstance(request, Img2ImgRequest):
        init = _img2img_start(request, loaded, spec)
        latent = init["latent"]
        noise_mask = init["noise_mask"]
        denoise = request.denoising_strength
        vram.stage("init image encoded")
    else:
        latent = torch.zeros(
            empty_latent_shape(loaded, request.width, request.height, request.batch_size),
            device=mm.intermediate_device(),
        )
    starting_noise = _starting_noise(latent, spec, request.rng)

    previews = preview.PreviewEmitter(
        emit,
        loaded.model.model.latent_format,
        settings.get_str("ui.live_preview", "taesd"),
        settings.get_int("ui.live_preview_every", 1),
    )
    callback = _Progress(
        emit=emit,
        job_id=request.job_id,
        previews=previews,
        total=request.steps,
        grand_total=_total_steps(request) // max(1, request.batch_count),
        interrupt=interrupt,
        watch=vram.VramWatch(emit, request.job_id),
    )

    sigmas = samplers.sigmas_for(
        model, request.sampler, request.scheduler, request.steps, denoise
    ).to(mm.get_torch_device())

    cfg = _effective_cfg(request.cfg_scale, request.sampler)

    if len(sigmas) <= 1:  # denoising strength 0: the input comes back unchanged
        samples = latent
    else:
        first_model = model
        if request.reference_image and any(
            (
                request.reference_character,
                request.reference_style,
                request.reference_color,
                request.reference_layout,
                request.reference_detail,
            )
        ):
            from .reference import attach
            first_model = attach(model, loaded, request, sigmas)
        samples = _sample(
            first_model,
            starting_noise,
            latent,
            positive,
            negative,
            sigmas,
            request.sampler,
            cfg,
            spec.seed,
            callback,
            noise_mask=noise_mask,
        )

    _check_interrupt(interrupt)
    vram.stage("first pass sampled")

    final_width, final_height = request.width, request.height
    # A skipped first pass is the picture: there is nothing finished for a
    # second pass to refine.
    if request.enable_hr and not callback.skipped:
        samples, final_width, final_height = _hires(
            request,
            loaded,
            model,
            samples,
            spec,
            positive_text,
            negative_text,
            callback,
            emit,
            interrupt,
            prepared=hr_prepared,
        )

    _check_interrupt(interrupt)
    pixels = _vae_pass(loaded.vae, samples, "decode", "final")
    del samples
    frames = output.tensor_to_images(_frames_of(pixels))
    del pixels
    vram.stage("after the final decode")

    kind = "txt2img"
    if init is not None:
        frames = [_img2img_paste(init, frame) for frame in frames]
        kind = "inpaint" if request.mask is not None else "img2img"

    # The post-generation upscale sits here: after hires and after the
    # img2img paste-back, so it sees exactly the picture that would have been
    # saved, and before the save loop, so the file on disk is the upscaled
    # one and its infotext says so.
    from . import extras as extras_module

    upscale = upscale_request(request)
    upscale_lines: list[str] = []
    if upscale is not None:
        _check_interrupt(interrupt)
        upscaled = []
        for frame in frames:
            image, line = extras_module.upscale_image(frame, upscale)
            upscaled.append(image)
            upscale_lines.append(line)
            _check_interrupt(interrupt)
        frames = upscaled
        vram.stage("after the post-generation upscale")

    seeds = noise_module.batch_seeds(spec, request.batch_size)
    results: list[dict[str, Any]] = []
    infotexts: list[str] = []
    for index, image in enumerate(frames):
        # A wildcard batch writes each image's own resolved prompts.
        own = per_image[index] if per_image and index < len(per_image) else request
        text = _infotext_for(
            own, loaded, spec, seeds[index], final_width, final_height
        )
        if index < len(upscale_lines):
            text = extras_module.append_infotext(text, upscale_lines[index])
        text += _reference_infotext(request)
        infotexts.append(text)
        if request.save:
            results.append(output.save_image(image, text, seeds[index], kind=kind))
        else:
            results.append({"path": "", "relative": "", "url": "", "name": ""})

    return {
        "images": results,
        "infotexts": infotexts,
        "seeds": seeds,
        "pil": list(frames) if keep_pil else [],
    }


# ---------------------------------------------------------------------------
# a wildcard batch in one sampler pass
#
# Each image of a wildcard batch has its own text, so its own conditioning.
# Rather than sampling the images one at a time, the conditionings are stacked
# along the batch (``wildcards.stack_conditioning``) and the batch samples
# once. The starting noise is the same either way (``noise.make_noise`` draws
# image i from seed + i), so the result is the per-image one as long as
# nothing else in sampling depends on the batch. That rules out:
#
# * stochastic samplers: comfy draws their per-step noise for the whole batch
#   from one seed, so image i would not get what a one-image run on seed + i
#   gets (any sampler that takes a ``noise_sampler``, and ddim, whose comfy
#   wrapper adds random inpaint noise);
# * a different hires checkpoint, whose text encoder is only loaded mid-run;
# * images that want different LoRAs (checked in _run_batch_inner);
# * conditionings that do not stack (schedules that do not line up, unknown
#   extras, token lengths that cannot be padded).
#
# Any of these, and the batch runs one image at a time exactly as before.
# ---------------------------------------------------------------------------
#: comfy samplers that are not k-diffusion functions but add no per-step noise
_DETERMINISTIC_EXTRA = frozenset({"uni_pc", "uni_pc_bh2"})


def _deterministic_sampler(name: str) -> bool:
    """True when sampler *name* adds no noise of its own after the start."""
    import inspect

    if not name:
        return False
    if name in _DETERMINISTIC_EXTRA:
        return True
    try:
        import comfy.k_diffusion.sampling as k_sampling
    except Exception:  # pragma: no cover - no comfy, no batching
        return False
    function = getattr(k_sampling, f"sample_{name}", None)
    if function is None:
        return False
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return "noise_sampler" not in parameters


def _wildcard_batch_allowed(request: Txt2ImgRequest, loaded) -> bool:
    """Whether a wildcard batch may try the single stacked sampler pass."""
    if not _deterministic_sampler(request.sampler):
        return False
    if request.enable_hr:
        if request.hr_checkpoint and request.hr_checkpoint != loaded.name:
            return False
        hr_sampler = samplers.resolve_sampler(request.hr_sampler or request.sampler)
        if not _deterministic_sampler(hr_sampler or ""):
            return False
    return True


def _lora_set(request: Txt2ImgRequest) -> tuple:
    """The LoRAs a request's prompts ask for, in the form apply_loras compares."""
    _, positive = prompt_module.extract_loras(request.prompt)
    _, negative = prompt_module.extract_loras(request.negative_prompt)
    return tuple(sorted(spec.key() for spec in positive + negative))


def _pads_by_repeat(loaded) -> bool:
    """True when comfy feeds this model's text through ``CONDCrossAttn``.

    That is every model that keeps ``BaseModel.extra_conds`` (SD 1.x, SD 2.x,
    SDXL): plain cross-attention, where repeating the tokens to a common
    length does not change the result. Models that override it (Flux, SD3,
    Anima and the rest) use ``CONDRegular`` and joint attention, where it
    would.
    """
    try:
        import comfy.model_base as model_base

        inner = loaded.model.model
    except Exception:  # pragma: no cover - defensive
        return False
    return type(inner).extra_conds is model_base.BaseModel.extra_conds


def _encode_per_image(request: Txt2ImgRequest, loaded, per_image: list):
    """``(positive, negative, hires (positive, negative) or None)`` stacked
    for the whole batch, or ``None`` when any of them cannot be stacked.

    Each distinct text is encoded once, so a negative prompt without
    wildcards is encoded once and comes back as the plain batch-1
    conditioning it always was.
    """
    min_clip_skip = getattr(loaded.arch, "min_clip_skip", 1)
    clip_skippable = getattr(loaded.arch, "supports_clip_skip", True)
    repeat_ok = _pads_by_repeat(loaded)
    cache: dict[tuple[str, int], Any] = {}

    def encoded(text: str, steps: int):
        key = (text, steps)
        if key not in cache:
            cache[key] = prompt_module.encode(
                loaded.clip,
                text,
                steps,
                request.emphasis,
                request.clip_skip,
                min_clip_skip=min_clip_skip,
                supports_clip_skip=clip_skippable,
            )
        return cache[key]

    def stacked(texts: list[str], steps: int):
        return wildcards_module.stack_conditioning(
            [encoded(text, steps) for text in texts], repeat_ok
        )

    positive_texts = [prompt_module.extract_loras(one.prompt)[0] for one in per_image]
    negative_texts = [
        prompt_module.extract_loras(one.negative_prompt)[0] for one in per_image
    ]
    positive = stacked(positive_texts, request.steps)
    negative = stacked(negative_texts, request.steps) if positive is not None else None
    if positive is None or negative is None:
        log.info("wildcard batch: conditioning does not stack, one at a time")
        return None

    hires = None
    if request.enable_hr:
        # The same texts _hires would encode, on the same text encoder (a
        # different hires checkpoint never gets here).
        hr_steps = int(request.hr_steps or request.steps)
        hr_positive = stacked(
            [one.hr_prompt or text for one, text in zip(per_image, positive_texts)],
            hr_steps,
        )
        hr_negative = stacked(
            [
                one.hr_negative_prompt or text
                for one, text in zip(per_image, negative_texts)
            ],
            hr_steps,
        )
        if hr_positive is None or hr_negative is None:
            log.info("wildcard batch: hires conditioning does not stack, one at a time")
            return None
        hires = (hr_positive, hr_negative)
    return positive, negative, hires

# ---------------------------------------------------------------------------
# the VAE passes
# ---------------------------------------------------------------------------
def _vae_pass(vae, tensor, op: str, label: str):
    """One VAE decode or encode, with the tiling decision taken up front.

    Three things happen before the pass rather than after a failure:

    * the size is measured and compared with
      ``performance.tiled_vae_threshold_px``,
    * comfy's own memory estimate is compared with the free VRAM,
    * and, if a whole-image pass would not fit, the UNet and text encoders
      are pushed back to system RAM to make room.

    Only then, if it still would not fit, does it go tiled. comfy's own
    tiled retry runs on an OOM exception, and on Windows with the default
    "CUDA - Sysmem Fallback Policy" a decode that does not fit never raises:
    it spills into system RAM over PCIe and the job appears to hang.
    """
    from ..core.settings import get_settings

    settings = get_settings()

    if op == "decode":
        shape = tuple(tensor.shape)  # BCHW latent
        pixels = (shape[-1] * 8) * (shape[-2] * 8)
    else:
        b, h, w, c = tuple(tensor.shape)  # BHWC pixels
        shape = (b, c, h, w)  # what comfy measures
        pixels = h * w

    tiled, why = vram.should_tile_vae(vae, shape, op, pixels)

    if not tiled:
        needed = vram.vae_memory_required(vae, shape, op)
        if needed and needed > vram.free_vram() * vram.VAE_HEADROOM:
            if settings.get_bool("performance.free_unet_for_vae", True):
                freed = vram.free_for_vae()
                log.info(
                    "freed %.1f GB before the VAE %s", freed / vram.GB, op
                )
            if needed > vram.free_vram() * vram.VAE_HEADROOM:
                tiled = True
                why = (
                    f"needs about {needed / vram.GB:.1f} GB, only "
                    f"{vram.free_vram() / vram.GB:.1f} GB free"
                )

    vram.stage(f"before vae {op} ({label})")
    if tiled:
        log.info("tiled VAE %s (%s): %s", op, label, why)
        out = vae.decode_tiled(tensor) if op == "decode" else vae.encode_tiled(tensor)
    else:
        out = vae.decode(tensor) if op == "decode" else vae.encode(tensor)
    vram.stage(f"after vae {op} ({label})")
    return out


def _effective_cfg(cfg: float, sampler: str) -> float:
    """CFG 1 means "no guidance", and comfy skips the uncond pass entirely.

    That is nearly a 2x speedup, so it is worth being exact about: anything
    within float noise of 1.0 is snapped to 1.0 so the optimisation fires.
    """
    if abs(float(cfg) - 1.0) < 1e-4:
        return 1.0
    return float(cfg)


def _load_extra_checkpoint(name: str, request: Txt2ImgRequest) -> dict[str, Any]:
    """Load a second checkpoint (UNet + CLIP only) alongside the resident one.

    Used by the hires pass when ``hr_checkpoint`` names a different model.
    """
    import comfy.sd

    path = models.resolve("checkpoints", name)
    model, clip, _, _ = comfy.sd.load_checkpoint_guess_config(
        str(path),
        output_vae=False,
        output_clip=True,
        # every embeddings folder, not just the primary one: comfy's load_embed
        # takes a list as happily as a string
        embedding_directory=[str(p) for p in models.folders("embeddings")],
    )
    model = apply_rescale_cfg(model, request.rescale_cfg)
    log.info("extra checkpoint loaded: %s", name)
    try:
        arch = archs.describe(model)
    except Exception:  # pragma: no cover - defensive; never fail a load on this
        arch = None
    return {"name": name, "model": model, "clip": clip, "arch": arch}


# ---------------------------------------------------------------------------
# img2img
# ---------------------------------------------------------------------------
def _as_pil(data):
    """A PIL image out of a PIL image, raw bytes, or base64 text."""
    import base64
    import binascii
    import io

    from PIL import Image

    if data is None:
        raise ValueError("img2img needs an init image")
    if hasattr(data, "convert") and hasattr(data, "size"):
        return data
    if isinstance(data, str):
        text = data.strip()
        if text.startswith("data:"):
            _, _, text = text.partition(",")
        try:
            data = base64.b64decode(text)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"could not decode that image: {exc}") from exc
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"cannot read an image from {type(data).__name__}")

    try:
        image = Image.open(io.BytesIO(bytes(data)))
        image.load()
    except Exception as exc:
        raise ValueError(f"could not read that image: {exc}") from exc
    return image


def _img2img_start(
    request: Img2ImgRequest, loaded, spec: noise_module.SeedSpec
) -> dict[str, Any]:
    """Everything that happens before the sampler on the img2img path.

    Resize (or crop, for "only masked"), apply the masked-content choice,
    encode to a latent, and build the noise mask the sampler holds the
    unmasked latent with. What comes back is also what
    :func:`_img2img_paste` needs afterwards to put the result back.
    """
    import numpy as np
    import torch

    import comfy.model_management as mm

    width, height = request.width, request.height
    original = _as_pil(request.init_image).convert("RGB")

    mask = None  # at width x height, next to the latent
    full_mask = None  # at the original's size, for the paste back
    crop = None

    if request.mask is not None:
        raw = _as_pil(request.mask)
        if request.inpaint_full_res:
            full_mask = img2img_ops.prepare_mask(
                raw,
                original.width,
                original.height,
                request.resize_mode,
                request.mask_blur,
                request.inpainting_mask_invert,
            )
            crop = img2img_ops.masked_bbox(
                full_mask, request.inpaint_full_res_padding, width, height
            )
            if crop is None:  # nothing masked: fall back to the whole picture
                full_mask = None
        if crop is not None:
            base = img2img_ops.resize_image(
                original.crop(crop), width, height, img2img_ops.RESIZE_FILL
            )
            mask = img2img_ops.resize_image(
                full_mask.crop(crop), width, height, img2img_ops.RESIZE_FILL
            )
        else:
            base = img2img_ops.resize_image(
                original, width, height, request.resize_mode
            )
            mask = img2img_ops.prepare_mask(
                raw,
                width,
                height,
                request.resize_mode,
                request.mask_blur,
                request.inpainting_mask_invert,
            )
            if not np.any(np.asarray(mask) > 0):
                mask = None
    else:
        base = img2img_ops.resize_image(original, width, height, request.resize_mode)

    work = base
    if mask is not None and request.inpainting_fill == img2img_ops.FILL_FILL:
        work = img2img_ops.fill_masked(base, mask)

    pixels = torch.from_numpy(np.asarray(work).astype(np.float32) / 255.0)[None, ...]
    latent = _vae_pass(loaded.vae, pixels, "encode", "img2img")
    latent = latent.to(mm.intermediate_device())
    if request.batch_size > 1:
        # Anima's VAE returns BCTHW, including a one-frame axis for stills.
        latent = latent.repeat((request.batch_size,) + (1,) * (latent.ndim - 1))

    noise_mask = None
    if mask is not None:
        noise_mask = torch.from_numpy(np.asarray(mask).astype(np.float32) / 255.0)
        # Keep batch and frame axes separate for Comfy's mask resampling.
        noise_mask = noise_mask.reshape(
            (1, 1) + (1,) * (latent.ndim - 4) + tuple(noise_mask.shape)
        ).to(latent.device)
        if request.batch_size > 1:
            noise_mask = noise_mask.repeat(
                (request.batch_size,) + (1,) * (noise_mask.ndim - 1)
            )
        latent = _apply_latent_fill(request, latent, noise_mask, spec)

    log.info(
        "img2img: %sx%s -> %sx%s, denoise %.2f%s",
        original.width,
        original.height,
        width,
        height,
        request.denoising_strength,
        (
            ""
            if mask is None
            else ", masked (%s)"
            % ("only masked" if crop is not None else "whole picture")
        ),
    )
    return {
        "original": original,
        "base": base,
        "mask": mask,
        "full_mask": full_mask,
        "crop": crop,
        "latent": latent,
        "noise_mask": noise_mask,
    }


def _apply_latent_fill(
    request: Img2ImgRequest, latent, noise_mask, spec: noise_module.SeedSpec
):
    """"Masked content" for the two options that act on the latent.

    ``fill`` and ``original`` are decided in pixel space before the encode;
    ``latent noise`` and ``latent nothing`` replace the masked latent here.
    """
    import torch

    if request.inpainting_fill not in (
        img2img_ops.FILL_LATENT_NOISE,
        img2img_ops.FILL_LATENT_NOTHING,
    ):
        return latent

    latent_mask = torch.nn.functional.interpolate(
        noise_mask.float(),
        size=latent.shape[2:],
        mode="trilinear" if latent.ndim == 5 else "bilinear",
    ).to(latent.dtype)

    if request.inpainting_fill == img2img_ops.FILL_LATENT_NOISE:
        # One stream per image, seed + index like every other noise here, so
        # image n of a batch is the image seed + n makes on its own.
        single = (1, *latent.shape[1:])
        filler = torch.cat(
            [
                torch.randn(
                    single,
                    generator=torch.Generator(device="cpu").manual_seed(
                        (int(spec.seed) + index) & 0xFFFFFFFF
                    ),
                    dtype=torch.float32,
                )
                for index in range(latent.shape[0])
            ]
        ).to(device=latent.device, dtype=latent.dtype)
    else:
        filler = torch.zeros_like(latent)

    return latent * (1.0 - latent_mask) + filler * latent_mask


def _img2img_paste(init: dict[str, Any], frame):
    """Put one decoded frame back where it came from."""
    crop = init["crop"]
    if crop is not None:
        out = init["original"].copy()
        piece = img2img_ops.resize_image(
            frame, crop[2] - crop[0], crop[3] - crop[1], img2img_ops.RESIZE_CROP
        )
        out.paste(piece, (crop[0], crop[1]), init["full_mask"].crop(crop))
        return out
    if init["mask"] is not None:
        return img2img_ops.composite(init["base"], frame, init["mask"])
    return frame


# ---------------------------------------------------------------------------
# hires fix
# ---------------------------------------------------------------------------
def _hires(
    request: Txt2ImgRequest,
    loaded,
    model,
    samples,
    spec: noise_module.SeedSpec,
    positive_text: str,
    negative_text: str,
    callback: _Progress,
    emit,
    interrupt,
    prepared: tuple[Any, Any] | None = None,
):
    """The hires pass. *prepared* is ``(positive, negative)`` already encoded
    for it, which a wildcard batch hands in (stacked per image); otherwise the
    hires prompts are encoded here as always."""
    import torch

    import comfy.model_management as mm

    target_w, target_h = request.hr_target()
    upscaler = request.hr_upscaler or "Latent"
    kind = upscalers.kind_of(upscaler)

    log.info(
        "hires fix: %sx%s -> %sx%s via %s (denoise %.2f)",
        request.width,
        request.height,
        target_w,
        target_h,
        upscaler,
        request.hr_denoising_strength,
    )
    if emit is not None:
        emit(
            {
                "type": "hires_start",
                "job_id": request.job_id,
                "width": target_w,
                "height": target_h,
                "upscaler": upscaler,
            }
        )

    vram.stage("hires start")
    if kind == "latent":
        upscaled = upscalers.upscale_latent(samples, target_w, target_h, upscaler)
    else:
        pixels = _vae_pass(loaded.vae, samples, "decode", "hires")
        if kind == "model":
            pixels = upscalers.upscale_with_model(
                pixels, upscaler, target_w, target_h
            )
        else:
            pixels = upscalers.upscale_pixels(pixels, target_w, target_h, upscaler)
        upscaled = _vae_pass(loaded.vae, pixels[:, :, :, :3], "encode", "hires")
        del pixels

    _check_interrupt(interrupt)
    vram.stage("hires upscaled")

    hr_model = model
    hr_clip = loaded.clip
    hr_min_clip_skip = getattr(loaded.arch, "min_clip_skip", 1)
    hr_clip_skippable = getattr(loaded.arch, "supports_clip_skip", True)
    if request.hr_checkpoint and request.hr_checkpoint != loaded.name:
        bundle = _load_extra_checkpoint(request.hr_checkpoint, request)
        hr_model = bundle["model"]
        hr_clip = bundle["clip"]
        hr_min_clip_skip = getattr(bundle.get("arch"), "min_clip_skip", 1)
        hr_clip_skippable = getattr(bundle.get("arch"), "supports_clip_skip", True)

    hr_steps = int(request.hr_steps or request.steps)
    hr_sampler = samplers.resolve_sampler(request.hr_sampler or request.sampler)
    hr_scheduler = samplers.resolve_scheduler(
        request.hr_scheduler or request.scheduler
    )
    hr_cfg = _effective_cfg(request.hr_cfg_scale or request.cfg_scale, hr_sampler)
    if request.hr_rescale_cfg >= 0:
        hr_model = apply_rescale_cfg(hr_model, request.hr_rescale_cfg)

    if prepared is not None:
        positive, negative = prepared
    else:
        positive = prompt_module.encode(
            hr_clip,
            request.hr_prompt or positive_text,
            hr_steps,
            request.emphasis,
            request.clip_skip,
            min_clip_skip=hr_min_clip_skip,
            supports_clip_skip=hr_clip_skippable,
        )
        negative = prompt_module.encode(
            hr_clip,
            request.hr_negative_prompt or negative_text,
            hr_steps,
            request.emphasis,
            request.clip_skip,
            min_clip_skip=hr_min_clip_skip,
            supports_clip_skip=hr_clip_skippable,
        )

    sigmas = samplers.sigmas_for(
        hr_model,
        hr_sampler,
        hr_scheduler,
        hr_steps,
        request.hr_denoising_strength,
    ).to(mm.get_torch_device())

    if len(sigmas) <= 1:  # denoise 0: nothing to do
        return upscaled, target_w, target_h

    hr_noise = noise_module.make_noise(
        tuple(upscaled.shape), spec, request.rng, device="cpu", dtype=torch.float32
    )

    callback.offset = request.steps
    callback.total = hr_steps

    samples = _sample(
        hr_model,
        hr_noise,
        upscaled,
        positive,
        negative,
        sigmas,
        hr_sampler,
        hr_cfg,
        spec.seed,
        callback,
    )
    vram.stage("hires sampled")
    return samples, target_w, target_h


# ---------------------------------------------------------------------------
# infotext
# ---------------------------------------------------------------------------
def _reference_infotext(request: Txt2ImgRequest) -> str:
    """Record conditioning settings without embedding the source photo."""
    text = ""
    if request.reference_image:
        text += (f", Reference character: {request.reference_character}, Reference style: {request.reference_style}"
                 f", Reference color: {request.reference_color}, Reference start: {request.reference_start}"
                 f", Reference layout: {request.reference_layout}")
        text += f", Reference medium: {request.reference_medium}"
        if request.reference_detail and request.reference_box:
            coords = " ".join(f"{v:.4f}" for v in request.reference_box)
            text += ", Reference mode: " + ("Free" if request.reference_follow else "Fixed")
            text += f", Reference detail: {request.reference_detail}, Reference box: {coords}"
    return text


def _infotext_for(
    request: Txt2ImgRequest,
    loaded,
    spec: noise_module.SeedSpec,
    seed: int,
    width: int,
    height: int,
) -> str:
    lora_pairs = [
        (name, models.lora_hash(name)) for name, _, _ in loaded.loras
    ]

    params: dict[str, Any] = {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "steps": request.steps,
        "sampler": request.sampler,
        "scheduler": request.scheduler,
        "cfg_scale": request.cfg_scale,
        "rescale_cfg": request.rescale_cfg or None,
        "seed": seed,
        "width": request.width,
        "height": request.height,
        "model_hash": models.ensure_hash(loaded),
        "model": _stem(loaded.name),
        # Only a split diffusion model has one; for a checkpoint the text
        # encoder came out of the same file and naming it would be noise.
        "text_encoder": _stem(loaded.text_encoder_name) or None,
        "vae": loaded.vae_name if loaded.vae_name != "Automatic" else None,
        "clip_skip": request.clip_skip,
        "rng": request.rng,
        "ensd": request.ensd or None,
        "emphasis": request.emphasis if request.emphasis != "original" else None,
        "lora_hashes": lora_pairs,
    }

    if isinstance(request, Img2ImgRequest):
        params["denoising_strength"] = request.denoising_strength
        if request.mask is not None:
            params["mask_blur"] = request.mask_blur
            params["masked_content"] = img2img_ops.describe_fill(
                request.inpainting_fill
            )
            params["inpaint_area"] = (
                "Only masked" if request.inpaint_full_res else "Whole picture"
            )
            if request.inpaint_full_res:
                params["masked_area_padding"] = request.inpaint_full_res_padding

    if request.enable_hr:
        params.update(
            {
                "denoising_strength": request.hr_denoising_strength,
                "hires_upscaler": request.hr_upscaler,
                "hires_steps": request.hr_steps or None,
            }
        )
        if request.hr_resize_x and request.hr_resize_y:
            params["hires_resize_x"] = width
            params["hires_resize_y"] = height
        else:
            params["hires_upscale"] = request.hr_scale
        if request.hr_checkpoint:
            params["hires_checkpoint"] = _stem(request.hr_checkpoint)
        if request.hr_sampler:
            params["hires_sampler"] = request.hr_sampler
        if request.hr_cfg_scale:
            params["hires_cfg_scale"] = request.hr_cfg_scale
        if request.hr_prompt:
            params["hires_prompt"] = request.hr_prompt
        if request.hr_negative_prompt:
            params["hires_negative_prompt"] = request.hr_negative_prompt

    if request.subseed_strength > 0:
        params["subseed"] = spec.subseed + (seed - spec.seed)
        params["subseed_strength"] = request.subseed_strength
    if request.seed_resize_from_w and request.seed_resize_from_h:
        params["seed_resize_from_w"] = request.seed_resize_from_w
        params["seed_resize_from_h"] = request.seed_resize_from_h

    return infotext_module.build(params)


def _stem(name: str) -> str:
    from pathlib import Path

    return Path(name).stem if name else ""
