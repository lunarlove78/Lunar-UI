"""The anime backend: PixAI Tagger v1.0.

A SAM3 ViTDet backbone finetuned into a 30,877-label classifier, in six
categories (general, character, copyright, style, meta, rating) with a
separate threshold for each. Images are resized to fit 1008x1008 with the
aspect ratio kept and the remainder padded.

The network class comes from the vendored upstream file and the weights are
loaded with plain safetensors, so ``trust_remote_code`` is never involved.
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.log import get_logger
from . import store
from .base import TagItem, TagResult
from .schemas import AnimeConfig

log = get_logger(__name__)


class PixaiBackend:
    def __init__(self, config: AnimeConfig, device: str = "cuda") -> None:
        self.config = config
        self.device = device
        self._model: Any = None
        self._tags: list[str] = []
        #: [(category, how many labels it owns)], in logit order
        self._split: list[tuple[str, int]] = []
        self._size = 1008

    # -- lifecycle ---------------------------------------------------------
    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        if self._model is not None:
            return
        say = log_fn or (lambda message: log.info("%s", message))

        folder = store.ensure("anime", log_fn)
        say(f"[anime] loading PixAI Tagger v1.0 onto {self.device} ...")

        import json

        from safetensors.torch import load_file  # noqa: PLC0415 - lazy

        # Imported here, not at module scope: the upstream file registers
        # itself with transformers' auto classes on import.
        from .vendor.pixai.tagger_pipeline import (  # noqa: PLC0415
            ViTDetCls,
            ViTDetClsConfig,
        )

        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config = ViTDetClsConfig(**raw)

        # Built on the CPU and only then moved: safetensors memory-maps the
        # file, so the weights never cost a second committed copy, and the
        # card sees the model once, at its final size.
        model = ViTDetCls(config)
        state = load_file(str(folder / "model.safetensors"), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        del state
        if missing:
            raise RuntimeError(
                f"PixAI weights are missing {len(missing)} tensor(s), "
                f"first: {missing[0]}"
            )
        if unexpected:
            log.warning(
                "PixAI weights carry %s tensor(s) the model does not use, first: %s",
                len(unexpected),
                unexpected[0],
            )

        model.eval()
        model.requires_grad_(False)
        if self.device != "cpu":
            model = model.to(device=self.device)

        self._model = model
        self._tags = list(config.tags or [])
        self._split = [(str(name), int(count)) for name, count in (config.tags_split or [])]
        self._size = int(getattr(config, "img_size", 1008) or 1008)
        say(f"[anime] ready ({len(self._tags)} tags)")

    def unload(self) -> None:
        self._model = None
        self._tags = []
        self._split = []

    # -- inference ---------------------------------------------------------
    def tag_one(self, image) -> TagResult:
        if self._model is None:
            raise RuntimeError("the anime backend was not loaded")

        import torch  # noqa: PLC0415

        with torch.inference_mode():
            pixels = self._preprocess(image).to(
                device=self.device, dtype=self._model.dtype
            )
            probabilities = self._model(pixels).sigmoid()[0].float().cpu()

        return TagResult(items=self._pick(probabilities))

    def _preprocess(self, image):
        """One RGB image -> ``(1, 3, size, size)``, scaled to [-1, 1].

        The same two steps the upstream image processor does: composite onto
        white if there is alpha, resize-and-pad to the square, normalise.
        """
        from PIL import Image  # noqa: PLC0415
        import torchvision.transforms.functional as functional  # noqa: PLC0415

        from .vendor.pixai.tagger_pipeline import rescale_pad  # noqa: PLC0415

        if image.mode != "RGB":
            image = image.convert("RGBA")
            canvas = Image.new("RGBA", image.size, (255, 255, 255))
            canvas.alpha_composite(image)
            image = canvas.convert("RGB")

        tensor = functional.to_tensor(image)
        tensor = functional.normalize(
            rescale_pad(tensor, self._size), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        )
        return tensor.unsqueeze(0)

    def _pick(self, probabilities) -> list[TagItem]:
        """Threshold each category on its own, then order by confidence."""
        thresholds = self.config.thresholds()
        excluded = {name.strip().lower() for name in self.config.exclude_categories}
        items: list[TagItem] = []
        ratings: list[TagItem] = []

        start = 0
        for category, count in self._split:
            end = start + count
            if category in excluded or (category == "rating" and not self.config.include_rating):
                start = end
                continue

            threshold = float(thresholds.get(category, 0.2))
            for index in range(start, end):
                score = float(probabilities[index])
                if score <= threshold:
                    continue
                item = TagItem(tag=self._tags[index], score=score, category=category)
                (ratings if category == "rating" else items).append(item)
            start = end

        items.sort(key=lambda item: item.score, reverse=True)
        if ratings:
            items.append(max(ratings, key=lambda item: item.score))
        return items
