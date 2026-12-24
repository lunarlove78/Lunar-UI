"""The furry backend: JTP-3 Hydra and Hydra 3.5, by Project RedRocket.

A SigLIP2 So400m NaFlex backbone with a multi-head classifier over some 8,900
e621 tags. The network is built by the vendored upstream code
(:mod:`lunar.tagger.vendor.jtp3`) and the weights are loaded straight from the
repo's safetensors, so nothing is executed that did not come with Lunar.

The model's own forward pass already applies the sigmoid, so a tag is kept
when its probability clears the threshold -- the same rule the upstream CSV
output uses. Asked for more (a calibration, implications, exclusions), the
pick goes through upstream's own Calibration instead, so the options mean
exactly what they mean in RedRocket's tools.
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.log import get_logger
from . import store
from .base import TagItem, TagResult
from .dataset import dedupe_key
from .schemas import FurryConfig

log = get_logger(__name__)

#: the three meta-tags that are a rating rather than a tag. Only the highest
#: scoring one is ever kept, and only when include_rating is on.
RATING_TAGS: frozenset[str] = frozenset({"safe", "questionable", "explicit"})

_PYVIPS_HELP = (
    "the furry backend (JTP-3 Hydra) needs pyvips, which is not installed. "
    "Its vendored model code decodes images through libvips. Install it into "
    "Lunar's venv with: uv pip install --python .venv\\Scripts\\python.exe \"pyvips[binary]\""
)


class JTP3Backend:
    def __init__(self, config: FurryConfig, device: str = "cuda") -> None:
        self.config = config
        self.device = device
        self._model: Any = None
        self._labels: list[Any] = []
        #: the last calibration built, and the metric it was built for
        self._calibration: Any = None
        self._calibration_key: tuple | None = None

    # -- lifecycle ---------------------------------------------------------
    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        if self._model is not None:
            return
        say = log_fn or (lambda message: log.info("%s", message))

        folder = store.ensure("furry", log_fn, variant=self.config.model_file)
        model_path = folder / "models" / self.config.model_file
        if not model_path.exists():
            raise FileNotFoundError(f"furry model file not found: {model_path}")

        say(f"[furry] loading {self.config.model_file} onto {self.device} ...")
        load_model = _load_model()
        # The legacy JTP-3 checkpoints keep their tag table beside them rather
        # than in the file's own metadata, hence legacy_metadata_dir. Hydra
        # 3.5 carries its own and never looks there.
        model = load_model(
            str(model_path), legacy_metadata_dir=str(folder / "data")
        )
        model.image_config.max_seqlen = int(self.config.max_seqlen)
        if self.device != "cpu":
            model = model.to(device=self.device)

        self._model = model
        self._labels = list(model.labels)
        say(f"[furry] ready ({len(self._labels)} tags)")

    def unload(self) -> None:
        self._model = None
        self._labels = []
        self._calibration = None
        self._calibration_key = None

    # -- inference ---------------------------------------------------------
    def tag_one(self, image) -> TagResult:
        if self._model is None:
            raise RuntimeError("the furry backend was not loaded")

        import torch  # noqa: PLC0415 - lazy

        from .vendor.jtp3.hydra import image as hydra_image  # noqa: PLC0415
        from .vendor.jtp3.hydra.model import load_image  # noqa: PLC0415

        model = self._model
        config = model.image_config
        with torch.inference_mode():
            tensor = load_image(_as_vips_source(image), config)
            patches, sizes = hydra_image.stack(
                [tensor], 16, config.max_seqlen, device=self.device
            )
            output = model.forward(model.from_srgb(patches), sizes)[0].float().cpu()

        if self.config.plain():
            items = self._pick(output.tolist())
        else:
            items = pick_calibrated(self._calibrated(), output, self.config)
        return TagResult(items=format_items(items, self.config))

    def _calibrated(self) -> Any:
        """Upstream's Calibration for the metric asked for, built once per metric.

        A checkpoint without validation counts cannot be calibrated; the plain
        threshold is used instead, and the log says so.
        """
        key = metric_key(self.config)
        if self._calibration is not None and self._calibration_key == key:
            return self._calibration
        try:
            calibration = self._model.calibrate(build_metric(self.config))
        except ValueError as exc:
            log.warning(
                "[furry] %s cannot be calibrated (%s); using the plain threshold %.3f",
                self.config.model_file, exc, self.config.threshold,
            )
            calibration = self._model.calibrate(float(self.config.threshold))
        self._calibration = calibration
        self._calibration_key = key
        return calibration

    def _pick(self, probabilities: list[float]) -> list[TagItem]:
        """Threshold the raw probabilities and order them by confidence."""
        threshold = float(self.config.threshold)
        items: list[TagItem] = []
        ratings: list[TagItem] = []

        for label, probability in zip(self._labels, probabilities):
            name = label.label
            category = getattr(label, "category", "general") or "general"
            if category == "rating" or name in RATING_TAGS:
                ratings.append(TagItem(tag=name, score=probability, category="rating"))
                continue
            if probability >= threshold:
                items.append(TagItem(tag=name, score=probability, category=category))

        items.sort(key=lambda item: item.score, reverse=True)
        if self.config.include_rating and ratings:
            items.append(max(ratings, key=lambda item: item.score))
        return items


# ---------------------------------------------------------------------------
# the calibrated pick: pure, given upstream's Calibration
# ---------------------------------------------------------------------------
def metric_key(config: FurryConfig) -> tuple:
    """What a calibration depends on; equal keys can share one."""
    if config.calibration == "threshold":
        return ("threshold", float(config.threshold))
    if config.calibration == "confidence":
        return ("confidence", float(config.confidence), float(config.precision_floor))
    return (config.calibration, float(config.beta), float(config.precision_floor))


def build_metric(config: FurryConfig) -> Any:
    """The metric upstream's Calibration is built from.

    A float is one plain probability for every tag. The rest are callables
    that pick each tag's cut-off from its validation counts, with
    ``precision_floor`` as a hard lower bound on that tag's precision.
    """
    if config.calibration == "threshold":
        return float(config.threshold)

    from .vendor.jtp3.hydra import classification  # noqa: PLC0415 - torch

    floor = float(config.precision_floor)
    if config.calibration == "confidence":
        return classification.simple_slider(float(config.confidence), floor)
    inner = (
        classification.f_score(float(config.beta))
        if config.calibration == "f"
        else classification.csi(float(config.beta))
    )
    return classification.min_precision(inner, floor)


def split_entries(text: str) -> list[str]:
    """A comma or line separated box, trimmed, blanks dropped."""
    return [
        entry.strip()
        for line in text.splitlines()
        for entry in line.split(",")
        if entry.strip()
    ]


def _is_rating(label: Any) -> bool:
    category = getattr(label, "category", "general") or "general"
    return category == "rating" or label.label in RATING_TAGS


def pick_calibrated(calibration: Any, output: Any, config: FurryConfig) -> list[TagItem]:
    """Upstream's classify_output, with Lunar's rating rule kept beside it.

    The excluded tags are matched the way dedupe matches, so "long hair" in
    the box drops the model's "long_hair". They are handed over as a set:
    upstream reads the string form differently (it drops each plain tag's
    first character, expecting e621's "-tag" syntax).
    """
    import torch  # noqa: PLC0415 - lazy

    wanted = {dedupe_key(entry) for entry in split_entries(config.exclude_tags)}
    exclude_labels = {name for name in calibration if dedupe_key(name) in wanted}
    # The rating is Lunar's to pick: the single best one, below.
    exclude_labels |= {label.label for label in calibration.labels() if _is_rating(label)}
    groups = config.exclusive_groups.strip()
    scores = torch.as_tensor(output, dtype=torch.float32)
    try:
        results = calibration.classify_output(
            scores,
            implications=config.implications,
            exclude_labels=exclude_labels,
            exclude_categories=set(config.exclude_categories),
            exclusive_groups=groups,
        )
    except ValueError as exc:
        if groups and "line" in str(exc).lower():
            raise ValueError(f"furry exclusive groups: {exc}") from exc
        raise

    items = [
        TagItem(
            tag=name,
            score=float(score),
            category=getattr(calibration[name][0], "category", "general") or "general",
        )
        for name, score in results.items()
    ]
    if config.include_rating:
        ratings = [
            TagItem(tag=label.label, score=probability, category="rating")
            for label, probability in zip(calibration.labels(), scores.tolist())
            if _is_rating(label)
        ]
        if ratings:
            items.append(max(ratings, key=lambda item: item.score))
    return items


def format_items(items: list[TagItem], config: FurryConfig) -> list[TagItem]:
    """Spaces for underscores, then the prefix in front, never repeated after it."""
    if config.spaces:
        items = [
            TagItem(tag=item.tag.replace("_", " "), score=item.score, category=item.category)
            for item in items
        ]
    prefix = split_entries(config.prefix)
    if not prefix:
        return items
    taken = {dedupe_key(tag) for tag in prefix}
    head = [TagItem(tag=tag, score=1.0, category="general") for tag in prefix]
    return head + [item for item in items if dedupe_key(item.tag) not in taken]


def _load_model():
    """Import the vendored loader, turning a missing pyvips into advice.

    ``hydra.image`` imports pyvips at module scope, so the ImportError lands
    here, before any download or allocation, and the message says what to do
    about it rather than naming a module the user has never heard of.
    """
    try:
        from .vendor.jtp3.hydra.model import load_model  # noqa: PLC0415
    except ImportError as exc:
        if "pyvips" in str(exc):
            raise RuntimeError(_PYVIPS_HELP) from exc
        raise
    return load_model


def _as_vips_source(image):
    """Hand the vendored loader something it accepts.

    It takes a path, a bytes-like object or a pyvips image -- not a PIL one --
    so a PIL image is re-encoded to an in-memory PNG. Lossless, and the cost
    is nothing next to the forward pass.
    """
    import io

    if isinstance(image, (str, bytes, bytearray, memoryview)):
        return image
    from pathlib import Path

    if isinstance(image, Path):
        return str(image)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def available() -> tuple[bool, str]:
    """Whether the backend can run at all, and why not when it cannot."""
    import importlib.util

    if importlib.util.find_spec("pyvips") is None:
        return False, _PYVIPS_HELP
    return True, ""
