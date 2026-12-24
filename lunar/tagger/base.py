"""What a tagger backend hands back, and the protocol it satisfies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class TagItem:
    """One predicted tag: the name, the model's confidence, its category."""

    tag: str
    score: float = 0.0
    category: str = "general"

    def as_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "score": round(float(self.score), 4),
            "category": self.category,
        }


@dataclass
class TagResult:
    """The union of what the backends produce for one image.

    A tag backend fills *items*; a caption backend fills *caption*. A combined
    mode ("furry+caption") gets both, from two backends, merged here.
    """

    items: list[TagItem] = field(default_factory=list)
    caption: str | None = None
    #: Every score above a low floor, before the threshold and the category
    #: filter, so a preview can count what another threshold would keep
    #: without running the model again. Only a backend that can say this
    #: cheaply fills it; None otherwise.
    candidates: list[TagItem] | None = None

    @property
    def tags(self) -> list[str]:
        return [item.tag for item in self.items]

    def merge(self, other: "TagResult") -> "TagResult":
        return TagResult(
            items=self.items + other.items,
            caption=other.caption if other.caption is not None else self.caption,
            candidates=(
                other.candidates if other.candidates is not None else self.candidates
            ),
        )


class Backend(Protocol):
    """Loaded lazily, unloaded together with everything else on the card."""

    def load(self, log) -> None:
        """Fetch what is missing and put the weights on the device."""
        ...

    def unload(self) -> None:
        ...

    def tag_one(self, image) -> TagResult:
        """*image* is a PIL image, already RGB."""
        ...
