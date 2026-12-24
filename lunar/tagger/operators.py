"""Post-processing applied to the tag list of every image.

The operators run after the backends and before the text is written, so the
same rules apply whichever model produced the tags. Pure python: no torch, no
PIL, nothing that would stop the server process importing this.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class ReplaceRule(BaseModel):
    """One find/replace pass over every tag."""

    find: str = ""
    replace: str = ""
    regex: bool = False
    case_sensitive: bool = False


class TagOperators(BaseModel):
    underscores_to_spaces: bool = True
    lowercase: bool = False
    dedupe: bool = True
    #: none keeps the model's own order, which is by confidence
    sort: str = "none"  # none | alpha | confidence
    #: 0 or None means "no ceiling"
    max_tags: int | None = None

    remove_tags: list[str] = Field(default_factory=list)
    remove_regex: bool = False
    remove_case_sensitive: bool = False

    replace_rules: list[ReplaceRule] = Field(default_factory=list)

    add_tags_prepend: list[str] = Field(default_factory=list)
    add_tags_append: list[str] = Field(default_factory=list)


def _matches_any(
    tag: str, patterns: list[str], regex: bool, case_sensitive: bool
) -> bool:
    """True when *tag* matches any pattern, as a substring or as a regex."""
    if not patterns:
        return False
    hay = tag if case_sensitive else tag.lower()
    for pat in patterns:
        needle = pat if case_sensitive else pat.lower()
        if regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                if re.search(pat, tag, flags):
                    return True
            except re.error:
                # A half-typed pattern must not fail the whole job; it simply
                # matches nothing until the user finishes it.
                continue
        elif needle == hay or needle in hay:
            return True
    return False


def apply_operators(tags: list[str], ops: TagOperators) -> list[str]:
    """Run every operator, in the order the UI lists them."""
    result = list(tags)

    if ops.underscores_to_spaces:
        result = [t.replace("_", " ") for t in result]
    if ops.lowercase:
        result = [t.lower() for t in result]

    for rule in ops.replace_rules:
        if not rule.find:
            continue
        rewritten = []
        for t in result:
            if rule.regex:
                flags = 0 if rule.case_sensitive else re.IGNORECASE
                try:
                    t = re.sub(rule.find, rule.replace, t, flags=flags)
                except re.error:
                    pass
            elif rule.case_sensitive:
                t = t.replace(rule.find, rule.replace)
            else:
                pattern = re.compile(re.escape(rule.find), re.IGNORECASE)
                t = pattern.sub(rule.replace, t)
            rewritten.append(t)
        result = rewritten

    if ops.remove_tags:
        result = [
            t
            for t in result
            if not _matches_any(
                t, ops.remove_tags, ops.remove_regex, ops.remove_case_sensitive
            )
        ]

    result = [t.strip() for t in result if t.strip()]

    if ops.dedupe:
        seen: set[str] = set()
        deduped = []
        for t in result:
            key = t.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(t)
        result = deduped

    if ops.sort == "alpha":
        result = sorted(result, key=str.lower)

    if ops.add_tags_prepend:
        result = list(ops.add_tags_prepend) + result
    if ops.add_tags_append:
        result = result + list(ops.add_tags_append)

    if ops.max_tags is not None and ops.max_tags > 0:
        result = result[: ops.max_tags]

    return result
