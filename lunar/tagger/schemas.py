"""The shape of a Tagger job.

One model, filled by the browser, validated by the route, and handed to the
worker as a plain dict. Every default here is a fallback only: the route seeds
the form from ``config/defaults.yaml`` (see :func:`defaults_payload`), and the
values the UI sends are what actually run.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .operators import TagOperators

#: which backend(s) a job runs
Mode = Literal[
    "furry",
    "anime",
    "taggerine",
    "caption",
    "furry+caption",
    "anime+caption",
    "taggerine+caption",
]
ExistingTxt = Literal["skip", "overwrite", "merge"]
Device = Literal["cuda", "cpu"]
CombineOrder = Literal["tags_first", "caption_first"]
#: where the new tags land when an existing .txt is merged into
MergePosition = Literal["append", "prepend"]

MODES: tuple[str, ...] = (
    "furry",
    "anime",
    "taggerine",
    "caption",
    "furry+caption",
    "anime+caption",
    "taggerine+caption",
)

#: mode -> the backends it needs, in the order they run
MODE_BACKENDS: dict[str, tuple[str, ...]] = {
    "furry": ("furry",),
    "anime": ("anime",),
    "caption": ("caption",),
    "furry+caption": ("furry", "caption"),
    "anime+caption": ("anime", "caption"),
    "taggerine": ("taggerine",),
    "taggerine+caption": ("taggerine", "caption"),
}


#: how the furry backend sets each tag's cut-off. "threshold" is one plain
#: probability for every tag; the other three are upstream's calibrations,
#: which pick a cut-off per tag from the model's own validation counts.
FurryCalibration = Literal["threshold", "confidence", "f", "csi"]
#: upstream's implication modes, in its order
FurryImplications = Literal[
    "preserve",
    "inherit",
    "constrain",
    "enforce",
    "remove",
    "constrain-remove",
    "enforce-inherit",
    "enforce-constrain",
    "enforce-remove",
    "off",
]
FURRY_CALIBRATIONS: tuple[str, ...] = ("threshold", "confidence", "f", "csi")
FURRY_IMPLICATIONS: tuple[str, ...] = (
    "preserve",
    "inherit",
    "constrain",
    "enforce",
    "remove",
    "constrain-remove",
    "enforce-inherit",
    "enforce-constrain",
    "enforce-remove",
    "off",
)
#: the e621 categories (and the one subcategory, color) a tag can be dropped by
FURRY_CATEGORIES: tuple[str, ...] = (
    "general",
    "artist",
    "contributor",
    "copyright",
    "character",
    "species",
    "invalid",
    "meta",
    "lore",
    "color",
)
#: the longest a free-text furry box may be
FURRY_TEXT_CHARS = 8_000


class FurryConfig(BaseModel):
    """JTP-3 Hydra or Hydra 3.5, by Project RedRocket.

    Every default reproduces the backend as it was before the calibration
    options existed -- one plain threshold, no implications, nothing dropped,
    names as the model writes them -- so an older preset tags the same way.
    """

    threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    include_rating: bool = True
    #: which file in the repo's models/ folder to run
    model_file: str = "jtp-3-hydra.safetensors"
    #: NaFlex sequence length. Higher sees more detail and costs more VRAM.
    max_seqlen: int = Field(default=1024, ge=64, le=2048)

    calibration: FurryCalibration = "threshold"
    #: "confidence": 0 keeps the most speculative tags, 1 only the surest.
    #: Upstream maps it to an F score beta between 4 and 0.25.
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    #: "f": the F score's beta. "csi": the weight of a false positive.
    beta: float = Field(default=1.0, gt=0.0, le=16.0)
    #: the calibrated modes' hard floor on each tag's precision
    precision_floor: float = Field(default=0.1, ge=0.0, le=1.0)
    implications: FurryImplications = "off"
    exclude_categories: list[str] = Field(default_factory=list)
    #: tags never written, comma or line separated
    exclude_tags: str = Field(default="", max_length=FURRY_TEXT_CHARS)
    #: upstream's format: one group per line, tags space separated, the
    #: highest scoring tag of a group is the only one kept
    exclusive_groups: str = Field(default="", max_length=FURRY_TEXT_CHARS)
    #: write "long hair" rather than "long_hair"
    spaces: bool = False
    #: tags put before the rest and never repeated after it, comma separated
    prefix: str = Field(default="", max_length=FURRY_TEXT_CHARS)

    def plain(self) -> bool:
        """True when nothing beyond the one threshold is asked for."""
        return (
            self.calibration == "threshold"
            and self.implications == "off"
            and not self.exclude_categories
            and not self.exclude_tags.strip()
            and not self.exclusive_groups.strip()
        )


class AnimeConfig(BaseModel):
    """PixAI Tagger v1.0. Six categories, each with its own threshold.

    The defaults are the per-category macro-F1 operating points from the model
    card, which are also what the model's own config ships.
    """

    general_threshold: float = Field(default=0.17, ge=0.0, le=1.0)
    character_threshold: float = Field(default=0.27, ge=0.0, le=1.0)
    copyright_threshold: float = Field(default=0.24, ge=0.0, le=1.0)
    style_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    meta_threshold: float = Field(default=0.17, ge=0.0, le=1.0)
    rating_threshold: float = Field(default=0.41, ge=0.0, le=1.0)
    include_rating: bool = True
    #: categories dropped from the output entirely, e.g. ["meta"]
    exclude_categories: list[str] = Field(default_factory=list)

    def thresholds(self) -> dict[str, float]:
        return {
            "general": self.general_threshold,
            "character": self.character_threshold,
            "copyright": self.copyright_threshold,
            "style": self.style_threshold,
            "meta": self.meta_threshold,
            "rating": self.rating_threshold,
        }


class TaggerineConfig(BaseModel):
    """Taggerine. One threshold over 74,625 e621 and Danbooru tags.

    The model card names no operating point; 0.4 is the one its own script
    uses as an example.
    """

    threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    #: Artist tags have a threshold of their own. There are some twenty
    #: thousand of them, each seen on few images, so the model is rarely sure
    #: of one: at the general threshold almost none would ever come out.
    artist_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    #: long edge the image is fed at, in pixels. Trained at 512; higher sees
    #: more detail and costs more VRAM and time.
    max_size: int = Field(default=1024, ge=256, le=2048)
    #: e621 category names dropped from the output. An artist guess, a lore
    #: tag and an "invalid" tag are not things a picture shows.
    exclude_categories: list[str] = Field(
        default_factory=lambda: ["artist", "contributor", "invalid", "lore"]
    )
    #: write the name the two sites agree on now rather than an older alias
    use_aliases: bool = True

    def floor(self) -> float:
        """The lowest score any wanted tag could be kept at."""
        excluded = {name.lower() for name in self.exclude_categories}
        if "artist" in excluded:
            return self.threshold
        return min(self.threshold, self.artist_threshold)


class CaptionConfig(BaseModel):
    """JoyCaption Beta One."""

    caption_type: str = "Descriptive"
    caption_length: str = "long"
    extra_options: list[str] = Field(default_factory=list)
    name_input: str = ""
    system_prompt: str = "You are a helpful image captioner."
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=16, le=2048)
    #: greedy decoding ignores temperature and top_p
    greedy: bool = False


class CombineConfig(BaseModel):
    """How a tag list and a caption share one .txt."""

    order: CombineOrder = "tags_first"
    separator: str = "\n\n"
    #: split the caption on commas and treat it as more tags
    caption_as_taglist: bool = False


class TaggerConfig(BaseModel):
    mode: Mode = "anime"
    #: the folder that holds the numbered folders, as in Train
    input_dir: str = ""
    existing_txt: ExistingTxt = "overwrite"
    #: only read when ``existing_txt`` is ``merge``
    merge_position: MergePosition = "append"
    device: Device = "cuda"

    furry: FurryConfig = Field(default_factory=FurryConfig)
    anime: AnimeConfig = Field(default_factory=AnimeConfig)
    taggerine: TaggerineConfig = Field(default_factory=TaggerineConfig)
    caption: CaptionConfig = Field(default_factory=CaptionConfig)
    combine: CombineConfig = Field(default_factory=CombineConfig)
    operators: TagOperators = Field(default_factory=TagOperators)

    def backends(self) -> tuple[str, ...]:
        return MODE_BACKENDS[self.mode]


class ScanBody(BaseModel):
    input_dir: str = ""


class PreviewBody(BaseModel):
    """One pasted image plus the job it would run under."""

    image: str = ""
    config: TaggerConfig = Field(default_factory=TaggerConfig)


class StartBody(BaseModel):
    config: TaggerConfig = Field(default_factory=TaggerConfig)


# ---------------------------------------------------------------------------
# defaults from settings
# ---------------------------------------------------------------------------
def defaults_payload() -> dict[str, Any]:
    """A :class:`TaggerConfig` seeded from ``config/defaults.yaml``.

    Only the keys the ``tagger:`` block actually names are overridden, so a
    default that is not a setting still comes from the model above.
    """
    from ..core.settings import get_settings

    settings = get_settings()
    config = TaggerConfig(
        mode=_mode(settings.get_str("tagger.mode", "anime")),
        existing_txt=_existing(settings.get_str("tagger.existing_txt", "overwrite")),
        merge_position=_merge_position(
            settings.get_str("tagger.merge_position", "append")
        ),
        furry=FurryConfig(
            threshold=settings.get_float("tagger.furry.threshold", 0.4),
            include_rating=settings.get_bool("tagger.furry.include_rating", True),
            max_seqlen=settings.get_int("tagger.furry.max_seqlen", 1024),
        ),
        anime=AnimeConfig(
            general_threshold=settings.get_float("tagger.anime.general_threshold", 0.17),
            character_threshold=settings.get_float(
                "tagger.anime.character_threshold", 0.27
            ),
            copyright_threshold=settings.get_float(
                "tagger.anime.copyright_threshold", 0.24
            ),
            style_threshold=settings.get_float("tagger.anime.style_threshold", 0.15),
            meta_threshold=settings.get_float("tagger.anime.meta_threshold", 0.17),
            rating_threshold=settings.get_float("tagger.anime.rating_threshold", 0.41),
            include_rating=settings.get_bool("tagger.anime.include_rating", True),
        ),
        taggerine=TaggerineConfig(
            threshold=settings.get_float("tagger.taggerine.threshold", 0.4),
            max_size=settings.get_int("tagger.taggerine.max_size", 1024),
            artist_threshold=settings.get_float(
                "tagger.taggerine.artist_threshold", 0.15
            ),
        ),
        caption=CaptionConfig(
            caption_type=settings.get_str("tagger.caption.type", "Descriptive"),
            caption_length=settings.get_str("tagger.caption.length", "long"),
            max_new_tokens=settings.get_int("tagger.caption.max_new_tokens", 256),
            temperature=settings.get_float("tagger.caption.temperature", 0.6),
            top_p=settings.get_float("tagger.caption.top_p", 0.9),
            greedy=settings.get_bool("tagger.caption.greedy", False),
        ),
        operators=TagOperators(
            underscores_to_spaces=settings.get_bool(
                "tagger.operators.underscores_to_spaces", True
            ),
            lowercase=settings.get_bool("tagger.operators.lowercase", False),
            dedupe=settings.get_bool("tagger.operators.dedupe", True),
            sort=_sort(settings.get_str("tagger.operators.sort", "none")),
        ),
        combine=CombineConfig(
            order=_order(settings.get_str("tagger.combine.order", "tags_first")),
        ),
    )
    return config.model_dump()


def _mode(value: str) -> str:
    return value if value in MODES else "anime"


def _existing(value: str) -> str:
    return value if value in ("skip", "overwrite", "merge") else "overwrite"


def _merge_position(value: str) -> str:
    return value if value in ("append", "prepend") else "append"


def _sort(value: str) -> str:
    return value if value in ("none", "alpha", "confidence") else "none"


def _order(value: str) -> str:
    return value if value in ("tags_first", "caption_first") else "tags_first"
