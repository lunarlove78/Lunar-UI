"""The Taggerine backend: a DINOv3 ViT-H/16+ tagger by lodestones.

One linear head over 74,625 tags drawn from both e621 and Danbooru, so it
covers furry and anime pictures with one vocabulary. The network is built by
the vendored upstream code (:mod:`lunar.tagger.vendor.taggerine`) and the
weights are loaded straight from the repo's safetensors, so nothing is
executed that did not come with Lunar.

The model returns raw logits. A tag is kept when its sigmoid clears the
threshold, and its category -- e621's numbering -- decides whether it is
wanted at all: an artist guess is rarely something a caption should carry.
Artists, when they are wanted, have a lower threshold of their own, since the
model is seldom confident about any one of them.

Images go in at their own aspect ratio, long edge capped and both sides
snapped down to the 16 pixel patch, which is what the upstream script does.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ..core.log import get_logger
from . import store
from .base import TagItem, TagResult
from .schemas import TaggerineConfig

log = get_logger(__name__)

CHECKPOINT = "tagger_proto.safetensors"
VOCAB = "tagger_vocab_with_categories_and_alias_updated.json"

#: the vocabulary's category numbers, which are e621's
CATEGORIES: dict[int, str] = {
    0: "general",
    1: "artist",
    2: "contributor",
    3: "copyright",
    4: "character",
    5: "species",
    6: "invalid",
    7: "meta",
    8: "lore",
}

PATCH = 16


# ---------------------------------------------------------------------------
# pure: sizes and the pick
# ---------------------------------------------------------------------------
def _snap(value: int, multiple: int = PATCH) -> int:
    return max(multiple, (value // multiple) * multiple)


def target_size(width: int, height: int, max_size: int) -> tuple[int, int]:
    """The size an image is fed at: aspect kept, long edge capped, both on the patch grid."""
    long_edge = max(width, height, 1)
    target_long = _snap(min(long_edge, max_size))
    scale = target_long / long_edge
    return (
        _snap(max(PATCH, round(width * scale))),
        _snap(max(PATCH, round(height * scale))),
    )


def read_vocab(data: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """``(tags, categories, written names)``, index for index.

    The alias table maps a tag to the name the two sites agree on now, which is
    the one worth writing; a vocabulary without categories or aliases still
    loads, as all-general tags under their own names.
    """
    tags = [str(tag) for tag in data["idx2tag"]]
    by_category = data.get("tag2category") or {}
    by_alias = data.get("tag2alias") or {}
    categories = [
        CATEGORIES.get(_as_int(by_category.get(tag, 0)), "general") for tag in tags
    ]
    names = [str(by_alias.get(tag) or tag) for tag in tags]
    return tags, categories, names


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


#: The lowest score a preview hands back for counting, and how many at most.
#: Below 0.01 the list is long and nothing a sane threshold would keep.
CANDIDATE_FLOOR = 0.01
CANDIDATE_LIMIT = 2000


def candidates(
    scored: list[tuple[int, float]],
    tags: list[str],
    categories: list[str],
    names: list[str],
    config: TaggerineConfig,
) -> list[TagItem]:
    """Everything at or above CANDIDATE_FLOOR, best first, with no threshold
    and no category left out, so the form can re-count it at any setting."""
    wide = config.model_copy(
        update={
            "threshold": CANDIDATE_FLOOR,
            "artist_threshold": CANDIDATE_FLOOR,
            "exclude_categories": [],
        }
    )
    return pick(scored, tags, categories, names, wide)[:CANDIDATE_LIMIT]


def pick(
    scored: list[tuple[int, float]],
    tags: list[str],
    categories: list[str],
    names: list[str],
    config: TaggerineConfig,
) -> list[TagItem]:
    """Turn ``(index, probability)`` pairs into the tag list, best first.

    Two tags that share an alias are one tag in the output, at the higher of
    their scores.
    """
    excluded = {name.lower() for name in config.exclude_categories}
    best: dict[str, TagItem] = {}
    for index, score in scored:
        category = categories[index]
        if category in excluded:
            continue
        limit = config.artist_threshold if category == "artist" else config.threshold
        if score < limit:
            continue
        name = names[index] if config.use_aliases else tags[index]
        held = best.get(name)
        if held is None or score > held.score:
            best[name] = TagItem(tag=name, score=float(score), category=category)
    return sorted(best.values(), key=lambda item: item.score, reverse=True)


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------
class TaggerineBackend:
    def __init__(self, config: TaggerineConfig, device: str = "cuda") -> None:
        self.config = config
        self.device = device
        self._model: Any = None
        self._tags: list[str] = []
        self._categories: list[str] = []
        self._names: list[str] = []

    # -- lifecycle ---------------------------------------------------------
    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        if self._model is not None:
            return
        say = log_fn or (lambda message: log.info("%s", message))

        folder = store.ensure("taggerine", log_fn)
        with open(folder / VOCAB, encoding="utf-8") as handle:
            tags, categories, names = read_vocab(json.load(handle))

        import torch  # noqa: PLC0415 - lazy
        from safetensors.torch import load_file  # noqa: PLC0415

        upstream = _upstream()
        say(f"[taggerine] loading {CHECKPOINT} onto {self.device} ...")
        state = load_file(str(folder / CHECKPOINT), device="cpu")
        backbone_state, head_state = upstream._split_and_clean_state_dict(state)
        del state
        if not head_state:
            raise RuntimeError("the Taggerine checkpoint has no classifier head")

        model = upstream.DINOv3Tagger()
        head, head_state = upstream._build_head_from_checkpoint(
            head_state, in_dim=upstream.FEATURE_DIM, num_tags=len(tags)
        )
        model.head = head
        # strict: a checkpoint that does not fit should say so, not half-load
        model.backbone.load_state_dict(backbone_state, strict=True)
        model.head.load_state_dict(head_state, strict=True)
        del backbone_state, head_state

        # The backbone runs in bfloat16 on a card, as it was trained; the head
        # stays in float32, and so does everything on the CPU.
        on_card = self.device != "cpu"
        model.backbone = model.backbone.to(
            device=self.device, dtype=torch.bfloat16 if on_card else torch.float32
        )
        model.head = model.head.to(device=self.device, dtype=torch.float32)
        model.eval()
        model.requires_grad_(False)

        self._model = model
        self._tags, self._categories, self._names = tags, categories, names
        say(f"[taggerine] ready ({len(tags)} tags)")

    def unload(self) -> None:
        self._model = None
        self._tags, self._categories, self._names = [], [], []

    # -- inference ---------------------------------------------------------
    def tag_one(self, image, with_candidates: bool = False) -> TagResult:
        if self._model is None:
            raise RuntimeError("the taggerine backend was not loaded")

        import torch  # noqa: PLC0415 - lazy

        pixels = _pixels(image, int(self.config.max_size)).to(self.device)
        with torch.inference_mode():
            scores = torch.sigmoid(self._model(pixels)[0].float())
            # Only what clears the threshold leaves the card: 74,625 numbers
            # per image is a lot to copy for the forty that matter.
            floor = float(self.config.floor())
            if with_candidates:
                floor = min(floor, CANDIDATE_FLOOR)
            kept = (scores >= floor).nonzero(as_tuple=True)[0]
            scored = list(zip(kept.tolist(), scores[kept].tolist()))

        lists = (self._tags, self._categories, self._names)
        return TagResult(
            items=pick(scored, *lists, self.config),
            candidates=(
                candidates(scored, *lists, self.config) if with_candidates else None
            ),
        )


def _pixels(image, max_size: int):
    """A PIL image as the ``[1, 3, H, W]`` float tensor the model was trained on."""
    import numpy as np  # noqa: PLC0415 - lazy
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    upstream = _upstream()
    rgb = image.convert("RGB")
    size = target_size(rgb.width, rgb.height, max_size)
    if size != rgb.size:
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1)
    mean = torch.tensor(upstream._IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(upstream._IMAGENET_STD).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


_UPSTREAM: Any = None


def _upstream():
    """The vendored script, imported once.

    It imports ``requests`` at module scope for a URL input Lunar never calls,
    and ``requests`` is not one of Lunar's dependencies. When it is absent an
    empty stand-in is put in place for the import alone and taken out again
    straight afterwards, so nothing else in the process ever sees it.
    """
    global _UPSTREAM
    if _UPSTREAM is not None:
        return _UPSTREAM

    import importlib  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415

    stand_in = None
    if "requests" not in sys.modules and importlib.util.find_spec("requests") is None:
        stand_in = types.ModuleType("requests")
        sys.modules["requests"] = stand_in
    try:
        _UPSTREAM = importlib.import_module(
            ".vendor.taggerine.inference_tagger_standalone", __package__
        )
    finally:
        if stand_in is not None and sys.modules.get("requests") is stand_in:
            del sys.modules["requests"]
    return _UPSTREAM
