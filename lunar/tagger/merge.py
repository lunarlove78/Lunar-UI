"""Turning a :class:`~lunar.tagger.base.TagResult` into the text on disk."""

from __future__ import annotations

from .base import TagResult
from .operators import TagOperators, apply_operators
from .schemas import CombineConfig


def _split_caption_as_tags(caption: str) -> list[str]:
    return [t.strip() for t in caption.split(",") if t.strip()]


def build_output_text(
    result: TagResult, combine: CombineConfig, ops: TagOperators
) -> str:
    """The final text for one image: tags, caption, or both in order."""
    tags = list(result.tags)
    caption = result.caption

    if caption and combine.caption_as_taglist:
        tags = tags + _split_caption_as_tags(caption)
        caption = None

    final_tags = apply_operators(tags, ops)
    tag_line = ", ".join(final_tags)

    if caption is None:
        return tag_line

    if not final_tags:
        return caption

    if combine.order == "tags_first":
        return f"{tag_line}{combine.separator}{caption}"
    return f"{caption}{combine.separator}{tag_line}"


def merge_with_existing(
    existing_text: str,
    new_text: str,
    ops: TagOperators,
    position: str = "append",
) -> str:
    """``existing_txt: merge``.

    A file that looks like one comma-separated tag line is merged tag by tag,
    so the operators can dedupe across the two. Anything else -- a caption, a
    multi-line file -- is left intact and the new text is joined onto it,
    because there is no safe way to interleave prose.

    ``position`` says which side the new text goes on: ``append`` after the old
    text, ``prepend`` in front of it. On a tag line the order also decides
    which of two duplicate tags the dedupe keeps.
    """
    existing_text = existing_text.strip()
    if not existing_text:
        return new_text

    if "," in existing_text and "\n" not in existing_text:
        existing_tags = [t.strip() for t in existing_text.split(",") if t.strip()]
        new_tags = [
            t.strip() for t in new_text.split("\n", 1)[0].split(",") if t.strip()
        ]
        order = (
            new_tags + existing_tags
            if position == "prepend"
            else existing_tags + new_tags
        )
        combined = apply_operators(order, ops)
        rest = new_text.split("\n", 1)[1] if "\n" in new_text else ""
        merged = ", ".join(combined)
        return f"{merged}\n{rest}" if rest else merged

    if position == "prepend":
        return f"{new_text}\n\n{existing_text}"
    return f"{existing_text}\n\n{new_text}"
